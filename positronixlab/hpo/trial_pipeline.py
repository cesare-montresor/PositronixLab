from __future__ import annotations

import logging
import time
from abc import abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

from positronixlab.hpo.trial_config import TrialConfig
from positronixlab.pipeline.pipeline import Pipeline, StalledError
from positronixlab.pipeline.pipeline_options import PipelineOptions
from positronixlab.utils.telemetry import ResourceMonitor
from positronixlab.utils.utils import atomic_write_json

logger = logging.getLogger(__name__)

MetricValue = float | tuple[float, float]

_OOM_MARKERS = (
    "out of memory",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
    "outofmemoryerror",
)


def is_oom_error(message: str) -> bool:
    """Detect CUDA/GPU out-of-memory errors from exception text or plugin logs."""
    low = message.lower()
    return any(marker in low for marker in _OOM_MARKERS)


@dataclass
class TrialResult:
    """
    Standardized outcome of executing a single HPO trial.

    - `status`: `"completed"`, `"early_stopped"` (stopped by the experiment's early-stopping
      strategy; `metrics` = the last partial values), `"oom"`, `"timeout"`, `"stalled"` (no
      heartbeat for `PipelineOptions.heartbeat_sec`), or `"error"`.
    - `metrics`: Raw Ax metrics (`float` or `(mean, sem)`). Never pre-negated.
    - `metadata`: Observed bookkeeping (e.g. `epochs_trained`, `best_epoch`, `peak_vram_gb`).
    - `effective_overrides`: Optional post-trial config overrides (e.g. `{"train_epochs": 44}`)
      written to `effective_config.yaml` without mutating the immutable Ax input `config.yaml`.
    """

    status: str = "completed"
    metrics: dict[str, MetricValue] = field(default_factory=dict)
    duration_sec: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    effective_overrides: dict[str, Any] = field(default_factory=dict)
    errors: dict[str, list[str]] = field(default_factory=dict)
    reason: str | None = None

    @property
    def is_completed(self) -> bool:
        return self.status == "completed"

    @property
    def is_oom(self) -> bool:
        return self.status == "oom"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, filepath: str) -> None:
        atomic_write_json(filepath, self.to_dict())


class TrialPipeline(Pipeline):
    """
    Standardized `parallelazy`-backed pipeline for Ax HPO trials.

    Owns trial-specific concerns on top of generic `Pipeline`:
    - Binds `ManagerOptions.work_dir` to `config.trial_dir` (so `parallelazy`
      places logs under `<trial_dir>/logs/<run_id>/` and artifacts under `<trial_dir>/`).
    - Extracts Ax metrics (`METRICS_ENV_KEY = "metrics"` by default), metadata,
      and optional post-trial `effective_overrides`.
    - Returns a standardized `TrialResult` classifying completion, OOM, timeout,
      and plugin errors.
    """

    METRICS_ENV_KEY: str = "metrics"

    def __init__(
        self,
        config: TrialConfig,
        options: PipelineOptions | None = None,
    ):
        resolved_options = options or PipelineOptions()
        if config.trial_dir and resolved_options.work_dir is None:
            resolved_options = resolved_options.with_updates(work_dir=config.trial_dir)
        super().__init__(config=config, options=resolved_options)
        self.config: TrialConfig = config

    @abstractmethod
    def setup(self) -> None:
        """Load plugins and initialize shared environment before `run()`."""
        pass

    def extract_metrics(self, env: dict[str, Any]) -> dict[str, MetricValue]:
        """
        Extract Ax objective/constraint/tracking metrics from the shared plugin
        environment. By default reads `env[self.METRICS_ENV_KEY]`; override for
        custom metric layouts.
        """
        raw = env.get(self.METRICS_ENV_KEY, {})
        if not isinstance(raw, dict):
            return {}
        out: dict[str, MetricValue] = {}
        for k, v in raw.items():
            if isinstance(v, bool):
                continue
            if isinstance(v, (tuple, list)) and len(v) == 2:
                mean_v, sem_v = v
                if isinstance(mean_v, bool) or isinstance(sem_v, bool):
                    continue
                if sem_v is None:
                    out[str(k)] = float(mean_v)
                else:
                    out[str(k)] = (float(mean_v), float(sem_v))
            elif isinstance(v, (int, float)):
                out[str(k)] = float(v)
            elif callable(item_fn := getattr(v, "item", None)):
                try:
                    scalar = item_fn()
                    if not isinstance(scalar, bool) and isinstance(scalar, (int, float)):
                        out[str(k)] = float(scalar)
                except (TypeError, ValueError):
                    pass
        return out

    def extract_metadata(self, env: dict[str, Any]) -> dict[str, Any]:
        """Optional hook to record non-Ax trial metadata in `result.json`."""
        return {}

    def extract_effective_overrides(self, env: dict[str, Any]) -> dict[str, Any]:
        """
        Optional hook returning post-trial config overrides (e.g. actual
        `train_epochs` after early stopping) saved to `effective_config.yaml`
        without mutating the immutable input `config.yaml`.
        """
        return {}

    def execute(
        self,
        timeout_sec: float | None = None,
        poll_interval: float | None = None,
        parallel_plugins: bool | None = None,
        terminate_on_error: bool | None = None,
    ) -> TrialResult:
        """
        Run the full trial lifecycle: `setup()` -> `run()` -> `wait()` ->
        extract metrics -> always `shutdown()`.
        """
        t0 = time.monotonic()
        device_hint = getattr(self.config, "device", None)
        monitor = ResourceMonitor(device=device_hint)
        try:
            with monitor:
                self.setup()
                self.run(parallel=parallel_plugins)
                self.wait(
                    timeout_sec=timeout_sec,
                    poll_interval=poll_interval,
                    terminate_on_error=terminate_on_error,
                )

            env = self.get_env() or {}
            duration = time.monotonic() - t0
            snap = monitor.snapshot
            peak_rss = snap.peak_rss_mb
            peak_vram = snap.peak_vram_mb

            # Aggregate optional per-worker peaks reported via shared env
            worker_telemetry = env.get("telemetry") or env.get("worker_telemetry")
            if isinstance(worker_telemetry, dict):
                for entry in worker_telemetry.values():
                    if isinstance(entry, dict):
                        if isinstance(entry.get("peak_rss_mb"), (int, float)):
                            peak_rss = max(peak_rss, float(entry["peak_rss_mb"]))
                        if isinstance(entry.get("peak_vram_mb"), (int, float)):
                            peak_vram = max(peak_vram, float(entry["peak_vram_mb"]))

            metadata = dict(self.extract_metadata(env))
            metadata.setdefault("trial_duration_sec", duration)
            metadata.setdefault("trial_peak_rss_mb", peak_rss)
            metadata.setdefault("trial_peak_vram_mb", peak_vram)

            return TrialResult(
                status="completed",
                metrics=self.extract_metrics(env),
                duration_sec=duration,
                metadata=metadata,
                effective_overrides=self.extract_effective_overrides(env),
            )

        except TimeoutError as exc:
            errors = self.get_errors() if not self._closed else getattr(self, "_last_errors", {})
            return TrialResult(
                status="stalled" if isinstance(exc, StalledError) else "timeout",
                duration_sec=time.monotonic() - t0,
                errors=errors,
                reason=str(exc),
            )
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            errors = self.get_errors() if not self._closed else getattr(self, "_last_errors", {})
            if not errors:
                errors = {"pipeline": [msg]}
            combined = "\n".join([msg, *[m for msgs in errors.values() for m in msgs]])
            return TrialResult(
                status="oom" if is_oom_error(combined) else "error",
                duration_sec=time.monotonic() - t0,
                errors=errors,
                reason=msg,
            )
        finally:
            self.shutdown()
