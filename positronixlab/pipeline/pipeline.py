from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

from parallelazy import PluginManager, is_debugpy_attached

from positronixlab.pipeline.pipeline_config import PipelineConfig, PipelineOptions

logger = logging.getLogger(__name__)

HEARTBEAT_ENV_KEY = "heartbeat"


class StalledError(TimeoutError):
    """A run made no progress (unchanged heartbeat) for ``PipelineOptions.heartbeat_sec``."""


class Heartbeat:
    """Plugin-side progress signal for ``PipelineOptions.heartbeat_sec``.

    Call ``beat()`` on every unit of progress (a batch, an epoch); it writes a fresh marker to
    the shared env at most once per ``min_interval`` seconds (non-blocking), so it is cheap to
    call per batch. ``plugin`` is anything with ``env_set(name, value, wait=...)``.
    """

    def __init__(self, plugin: Any, min_interval: float = 1.0, key: str = HEARTBEAT_ENV_KEY):
        self.plugin = plugin
        self.min_interval = float(min_interval)
        self.key = key
        self._last = -float("inf")

    def beat(self, force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self._last >= self.min_interval:
            self._last = now
            self.plugin.env_set(self.key, time.time_ns(), wait=False)


class Pipeline(ABC):
    """
    Generic base class for `parallelazy`-backed pipelines.

    Separates `config` (`PipelineConfig`: shared hyperparameters published to
    the plugin environment as `"pipeline_config"`) from `options`
    (`PipelineOptions(ManagerOptions)`: `PluginManager` & pipeline runtime controls).
    """

    def __init__(
        self,
        config: PipelineConfig,
        options: PipelineOptions | None = None,
    ):
        self.config = config
        self.options = options or PipelineOptions()

        self.plugin_manager = PluginManager(**self.options.to_manager_kwargs())
        self.plugin_manager.worker_pydebug = is_debugpy_attached()
        self.plugin_manager.env_set("pipeline_config", self.config)

        self._closed: bool = False

    @property
    def work_dir(self) -> str:
        return self.plugin_manager.work_dir

    @property
    def log_dir(self) -> str:
        return self.plugin_manager.log_dir

    @property
    def run_log_dir(self) -> str:
        return self.plugin_manager.run_log_dir

    def enable_monitoring(self, hotkey: str | None = "m") -> None:
        """Enable `parallelazy` runtime monitoring (and optional report hotkey)."""
        self.plugin_manager.enable_monitoring()
        if hotkey:
            self.plugin_manager.enable_report_hotkey(hotkey)

    def run(self, parallel: bool | None = None) -> None:
        """Start all loaded plugins."""
        use_parallel = self.options.parallel_plugins if parallel is None else parallel
        self.plugin_manager.start_all_plugins(parallel=use_parallel)

    def get_env(self, key: str | None = None) -> Any:
        """Read a key (or the full dict when `key=None`) from the shared plugin environment."""
        return self.plugin_manager.env_get(key) if key is not None else self.plugin_manager.env_get()

    def progress_marker(self) -> Any:
        """Value that changes whenever the run makes progress (default: the shared env's
        ``HEARTBEAT_ENV_KEY``). Override for another progress signal."""
        return self.get_env(HEARTBEAT_ENV_KEY)

    def all_plugins_terminated(self) -> bool:
        """Return True if plugins were loaded and none are alive anymore."""
        statuses = self.plugin_manager.plugin_status_all()
        return bool(statuses) and not any(s.process_alive for s in statuses.values())

    @abstractmethod
    def is_complete(self) -> bool:
        """Check whether this pipeline has finished executing."""
        pass

    def is_error(self) -> bool:
        """Return True if any loaded plugin worker is in an error state or died abruptly."""
        statuses = self.plugin_manager.plugin_status_all()
        for status in statuses.values():
            if status.worker_status and status.worker_status.state == "error":
                return True
            if (
                not status.process_alive
                and status.worker_status is not None
                and status.worker_status.state == "running"
            ):
                return True
        return False

    def get_errors(self) -> dict[str, list[str]]:
        """
        Collect error messages across all loaded plugins.

        Reads `worker_status.errors` from `plugin_status_all()` first (fast and
        works even if the worker process already died), falling back to
        `plugin_errors(plugin_id)` when alive.
        """
        errors: dict[str, list[str]] = {}
        statuses = self.plugin_manager.plugin_status_all()
        for plugin_id, status in statuses.items():
            errs: list[str] = []
            raw_errs = getattr(status.worker_status, "errors", None) if status.worker_status else None
            if isinstance(raw_errs, (list, tuple)) and raw_errs:
                errs = [str(e) for e in raw_errs]
            elif status.process_alive:
                try:
                    fetched = self.plugin_manager.plugin_errors(plugin_id)
                    if fetched:
                        errs = [str(e) for e in fetched]
                except Exception:
                    logger.debug("Failed to fetch plugin_errors for %s", plugin_id, exc_info=True)
            if not errs and isinstance(raw_errs, int) and raw_errs > 0:
                errs = [f"Worker reported {raw_errs} error(s)"]
            if errs:
                errors[plugin_id] = errs
        return errors

    def wait(
        self,
        timeout_sec: float | None = None,
        poll_interval: float | None = None,
        terminate_on_error: bool | None = None,
        status_log_interval: float | None = None,
        verbose: bool | None = None,
    ) -> None:
        """
        Block until `is_complete()` is True, an error occurs, or `timeout_sec` elapses.
        With `options.heartbeat_sec`, raise `StalledError` (a `TimeoutError`) once
        `progress_marker()` has not changed for that long (counted from the start of `wait`).

        All arguments default to the corresponding fields on `self.options`.
        `timeout_sec=None` waits indefinitely (useful for long runs; set for debugging).
        """
        timeout = self.options.timeout_sec if timeout_sec is None else timeout_sec
        interval = self.options.poll_interval if poll_interval is None else poll_interval
        stop_on_err = self.options.terminate_on_error if terminate_on_error is None else terminate_on_error
        log_interval = self.options.status_log_interval if status_log_interval is None else status_log_interval
        is_verbose = self.options.verbose if verbose is None else verbose

        t0 = time.monotonic()
        last_log = t0
        heartbeat = self.options.heartbeat_sec
        hb_check_every = max(interval, min(1.0, heartbeat / 10.0)) if heartbeat else 0.0
        hb_last_check = t0
        hb_last_progress = t0
        hb_marker = self.progress_marker() if heartbeat else None
        logged_error_detail: str | None = None
        self._last_errors: dict[str, list[str]] = {}

        while True:
            now = time.monotonic()
            if log_interval is not None and (now - last_log) >= log_interval:
                self._log_status_snapshot(elapsed=now - t0, verbose=is_verbose)
                last_log = now

            if self.is_error():
                errors = self.get_errors()
                self._last_errors = errors
                flat = [msg for msgs in errors.values() for msg in msgs]
                detail = "\n".join(flat) if flat else "Plugin worker entered error state."
                if stop_on_err:
                    self.shutdown()
                    raise RuntimeError(detail)
                if detail != logged_error_detail:
                    logger.error("Plugin error detected (terminate_on_error=False): %s", detail)
                    logged_error_detail = detail

            if self.is_complete():
                return

            if heartbeat and (now - hb_last_check) >= hb_check_every:
                hb_last_check = now
                marker = self.progress_marker()
                if marker != hb_marker:
                    hb_marker = marker
                    hb_last_progress = now
                elif (now - hb_last_progress) >= heartbeat:
                    self._last_errors = self.get_errors()
                    self.shutdown()
                    raise StalledError(f"Pipeline made no progress for {now - hb_last_progress:.0f}s (heartbeat {heartbeat}s)")

            if timeout is not None and (now - t0) >= timeout:
                self._last_errors = self.get_errors()
                self.shutdown()
                raise TimeoutError(f"Pipeline exceeded timeout of {timeout}s")

            sleep_for = interval if timeout is None else min(interval, max(0.0, timeout - (time.monotonic() - t0)))
            time.sleep(sleep_for)

    def _log_status_snapshot(self, elapsed: float, verbose: bool) -> None:
        statuses = self.plugin_manager.plugin_status_all()
        if verbose:
            logger.info("Pipeline status check (%.1fs):", elapsed)
        for plugin_id, status in statuses.items():
            has_problem = False
            if status.worker_status:
                if getattr(status.worker_status, "errors", None):
                    has_problem = True
                    msg = f"[{plugin_id}] ERRORS: {status.worker_status.errors}"
                else:
                    msg = f"[{plugin_id}] STATE: {status.worker_status.state}"
            elif status.process_alive:
                has_problem = True
                msg = f"[{plugin_id}] ALIVE (status unknown)"
            else:
                msg = f"[{plugin_id}] Terminated"

            if has_problem:
                logger.error(msg)
            elif verbose:
                logger.info(msg)

    def shutdown(self) -> None:
        """Stop all running plugins and release manager resources (idempotent)."""
        if not self._closed:
            try:
                self.plugin_manager.stop_all_plugins()
            except Exception:
                logger.debug("Error stopping plugins during shutdown", exc_info=True)
            self.close()

    def close(self) -> None:
        """Unload all plugins and release manager resources (idempotent)."""
        if not self._closed:
            self._closed = True
            self.plugin_manager.close()

    def __enter__(self) -> Pipeline:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.shutdown()
