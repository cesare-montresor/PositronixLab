"""Async ActivationBus, per-layer LayerPorts, CUDA side-stream draining, and backpressure policies."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch

logger = logging.getLogger(__name__)

ActivationCallback = Callable[[str, torch.Tensor, int], Any]


@dataclass(frozen=True)
class ActivationFrame:
    """Single detached activation frame emitted by a tap onto the :class:`ActivationBus`."""

    layer_name: str
    tensor: torch.Tensor
    step: int
    event: Any | None = None  # torch.cuda.Event when captured on CUDA


@dataclass(frozen=True)
class BusStats:
    """Snapshot of :class:`ActivationBus` throughput and backpressure telemetry."""

    emitted: int
    delivered: int
    dropped: int
    errors: int
    queue_depth: int
    avg_drain_ms: float


# =====================================================================
# Backpressure Policies
# =====================================================================


class BackpressurePolicy:
    """Base marker for :class:`ActivationBus` backpressure strategies."""


@dataclass(frozen=True)
class UnboundedPolicy(BackpressurePolicy):
    """Never drops frames and never blocks the producer."""


@dataclass(frozen=True)
class BoundedPolicy(BackpressurePolicy):
    """Fixed-capacity queue with explicit overflow semantics."""

    max_queue: int = 64
    overflow: Literal["drop_oldest", "drop_newest", "block"] = "drop_oldest"

    def __post_init__(self) -> None:
        if self.max_queue < 1:
            raise ValueError(f"max_queue must be >= 1, got {self.max_queue}")
        if self.overflow not in ("drop_oldest", "drop_newest", "block"):
            raise ValueError(f"Invalid overflow policy: {self.overflow!r}")


@dataclass(frozen=True)
class ExternalPacingPolicy(BackpressurePolicy):
    """Never stalls mid-forward; throttling happens only when ``pace()`` is called."""

    high_watermark: int = 64
    low_watermark: int = 16

    def __post_init__(self) -> None:
        if self.high_watermark < 1:
            raise ValueError(f"high_watermark must be >= 1, got {self.high_watermark}")
        if not (0 <= self.low_watermark <= self.high_watermark):
            raise ValueError(
                f"low_watermark ({self.low_watermark}) must satisfy "
                f"0 <= low_watermark <= high_watermark ({self.high_watermark})"
            )


# =====================================================================
# Virtual Per-Layer LayerPort
# =====================================================================


class LayerPort:
    """Virtual per-layer subscription endpoint living outside ``model.state_dict()``."""

    def __init__(self, layer_name: str) -> None:
        self.layer_name = layer_name
        self._callbacks: list[ActivationCallback] = []
        self._lock = threading.Lock()

    def on_activation(self, callback: ActivationCallback | None) -> None:
        """Replace this port's callback (or clear all callbacks when ``None``)."""
        with self._lock:
            self._callbacks.clear()
            if callback is not None:
                self._callbacks.append(callback)

    def add_callback(self, callback: ActivationCallback) -> None:
        """Append a callback without clearing existing subscribers."""
        with self._lock:
            self._callbacks.append(callback)

    def remove_callback(self, callback: ActivationCallback) -> None:
        with self._lock:
            self._callbacks = [cb for cb in self._callbacks if cb is not callback]

    def clear(self) -> None:
        with self._lock:
            self._callbacks.clear()

    def snapshot_callbacks(self) -> tuple[ActivationCallback, ...]:
        with self._lock:
            return tuple(self._callbacks)


# =====================================================================
# ActivationBus (Async Worker + Side CUDA Stream + Pinned D2H Staging)
# =====================================================================


class ActivationBus:
    """Decoupled delivery bus routing activation frames to per-layer and global subscribers."""

    def __init__(
        self,
        backpressure: BackpressurePolicy | None = None,
        *,
        async_drain: bool = True,
        use_side_stream: bool = True,
        transfer_to_cpu: bool = False,
        device: torch.device | None = None,
    ) -> None:
        self.backpressure: BackpressurePolicy = backpressure or BoundedPolicy()
        self.async_drain = async_drain
        self.transfer_to_cpu = transfer_to_cpu

        self._stream: torch.cuda.Stream | None = None
        if use_side_stream and torch.cuda.is_available():
            if device is None or device.type == "cuda":
                self._stream = torch.cuda.Stream(device=device)

        self._ports: dict[str, LayerPort] = {}
        self._global_callbacks: list[ActivationCallback] = []
        self._cb_lock = threading.Lock()

        # Queue & worker synchronization
        self._cond = threading.Condition()
        self._queue: deque[ActivationFrame] = deque()
        self._in_flight: int = 0
        self._closed: bool = False
        self._paused: bool = False
        # Wake-up bookkeeping so producers and the drain worker only notify when
        # someone is actually waiting on the opposite side of the queue.
        self._worker_idle: bool = False
        self._drain_waiters: int = 0

        # Telemetry
        self._emitted: int = 0
        self._delivered: int = 0
        self._dropped: int = 0
        self._errors: int = 0
        self._last_error: BaseException | None = None
        self._total_drain_ns: int = 0

        # Pinned CPU buffer pool keyed by (shape, dtype)
        self._pinned_pool: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] = {}

        self._worker: threading.Thread | None = None
        if self.async_drain:
            self._worker = threading.Thread(
                target=self._drain_loop,
                name="ModelProbe-ActivationBus",
                daemon=True,
            )
            self._worker.start()

    @property
    def stream(self) -> torch.cuda.Stream | None:
        """Dedicated CUDA side-stream used by this bus (or ``None`` on CPU)."""
        return self._stream

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def last_error(self) -> BaseException | None:
        """Most recent exception raised by a subscriber callback (if any)."""
        with self._cond:
            return self._last_error

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def port(self, layer_name: str) -> LayerPort:
        """Return (creating if needed) the virtual :class:`LayerPort` for ``layer_name``."""
        with self._cb_lock:
            p = self._ports.get(layer_name)
            if p is None:
                p = LayerPort(layer_name)
                self._ports[layer_name] = p
            return p

    def on_activation(self, callback: ActivationCallback | None) -> None:
        """Set (or clear when ``None``) the global activation callback for all layers."""
        with self._cb_lock:
            self._global_callbacks.clear()
            if callback is not None:
                self._global_callbacks.append(callback)

    def add_global_callback(self, callback: ActivationCallback) -> None:
        with self._cb_lock:
            self._global_callbacks.append(callback)

    def clear_callbacks(self) -> None:
        with self._cb_lock:
            self._global_callbacks.clear()
            for p in self._ports.values():
                p.clear()

    def emit(self, frame: ActivationFrame) -> bool:
        """Enqueue ``frame`` according to the active :class:`BackpressurePolicy`.

        Returns ``True`` if accepted, ``False`` if dropped or paused/closed.
        """
        if self._paused or self._closed:
            return False

        if not self.async_drain:
            with self._cond:
                self._emitted += 1
            self._process_frame(frame)
            return True

        policy = self.backpressure
        with self._cond:
            if self._closed:
                return False
            self._emitted += 1

            if isinstance(policy, BoundedPolicy):
                if len(self._queue) >= policy.max_queue:
                    if policy.overflow == "drop_newest":
                        self._dropped += 1
                        return False
                    if policy.overflow == "drop_oldest":
                        self._queue.popleft()
                        self._dropped += 1
                    elif policy.overflow == "block":
                        self._drain_waiters += 1
                        try:
                            while len(self._queue) >= policy.max_queue and not self._closed:
                                self._cond.wait()
                        finally:
                            self._drain_waiters -= 1
                        if self._closed:
                            return False

            self._queue.append(frame)
            if self._worker_idle:
                self._cond.notify_all()
            return True

    def pace(self, timeout: float | None = None) -> bool:
        """Externally-controlled backpressure barrier for batch/step boundaries.

        When using :class:`ExternalPacingPolicy`, blocks if the queue depth exceeds
        ``high_watermark`` until it drains to ``low_watermark`` (or ``timeout`` expires).
        Returns ``True`` if within watermark, ``False`` on timeout.
        """
        if not self.async_drain or not isinstance(self.backpressure, ExternalPacingPolicy):
            return True

        high = self.backpressure.high_watermark
        low = self.backpressure.low_watermark
        deadline = None if timeout is None else (time.monotonic() + timeout)

        with self._cond:
            if len(self._queue) <= high:
                return True
            self._drain_waiters += 1
            try:
                while len(self._queue) > low and not self._closed:
                    remaining = None if deadline is None else (deadline - time.monotonic())
                    if remaining is not None and remaining <= 0:
                        return False
                    self._cond.wait(timeout=remaining)
            finally:
                self._drain_waiters -= 1
            return True

    def flush(self, timeout: float | None = None, *, raise_on_error: bool = False) -> bool:
        """Wait until all queued and in-flight frames finish draining.

        If ``raise_on_error=True`` and any callback raised an exception, raises
        ``RuntimeError`` chained from :attr:`last_error`.
        """
        if not self.async_drain:
            if self._stream is not None:
                self._stream.synchronize()
            if raise_on_error:
                self._check_errors()
            return True

        deadline = None if timeout is None else (time.monotonic() + timeout)
        with self._cond:
            self._drain_waiters += 1
            try:
                while (self._queue or self._in_flight > 0) and not self._closed:
                    remaining = None if deadline is None else (deadline - time.monotonic())
                    if remaining is not None and remaining <= 0:
                        return False
                    self._cond.wait(timeout=remaining)
            finally:
                self._drain_waiters -= 1

        if self._stream is not None:
            self._stream.synchronize()
        if raise_on_error:
            self._check_errors()
        return True

    def _check_errors(self) -> None:
        with self._cond:
            err = self._last_error
            count = self._errors
        if err is not None:
            raise RuntimeError(
                f"ActivationBus encountered {count} callback error(s): {err}"
            ) from err

    def stats(self) -> BusStats:
        with self._cond:
            delivered = self._delivered
            avg_ms = (self._total_drain_ns / delivered / 1e6) if delivered > 0 else 0.0
            return BusStats(
                emitted=self._emitted,
                delivered=delivered,
                dropped=self._dropped,
                errors=self._errors,
                queue_depth=len(self._queue),
                avg_drain_ms=avg_ms,
            )

    def close(self, *, flush: bool = True, timeout: float = 5.0) -> None:
        """Shut down the background worker thread cleanly."""
        if flush and self.async_drain:
            self.flush(timeout=timeout)
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=timeout)
            if self._worker.is_alive():
                # The drain thread may still be copying into a pinned buffer:
                # leak the pool rather than free memory that is still in use.
                logger.warning(
                    "ActivationBus worker did not stop within %.1fs; "
                    "keeping the pinned staging pool alive",
                    timeout,
                )
                return
        self._pinned_pool.clear()

    def __enter__(self) -> ActivationBus:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close(flush=True)

    # -----------------------------------------------------------------
    # Internal Worker & Dispatch
    # -----------------------------------------------------------------

    def _drain_loop(self) -> None:
        while True:
            with self._cond:
                self._worker_idle = True
                try:
                    while not self._queue and not self._closed:
                        self._cond.wait()
                finally:
                    self._worker_idle = False
                if not self._queue and self._closed:
                    return
                frame = self._queue.popleft()
                self._in_flight += 1
                if self._drain_waiters:
                    self._cond.notify_all()

            try:
                self._process_frame(frame)
            finally:
                with self._cond:
                    self._in_flight -= 1
                    if self._drain_waiters:
                        self._cond.notify_all()

    def _stage_to_cpu(self, tensor: torch.Tensor) -> torch.Tensor:
        if not tensor.is_cuda:
            return tensor
        key = (tuple(tensor.shape), tensor.dtype)
        buf = self._pinned_pool.get(key)
        if buf is None:
            buf = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
            self._pinned_pool[key] = buf
        buf.copy_(tensor, non_blocking=True)
        if self._stream is not None:
            self._stream.synchronize()
        else:
            torch.cuda.current_stream(tensor.device).synchronize()
        return buf.clone()

    def _process_frame(self, frame: ActivationFrame) -> None:
        t0 = time.perf_counter_ns()
        tensor = frame.tensor

        if self._stream is not None and tensor.is_cuda:
            with torch.cuda.stream(self._stream):
                if frame.event is not None:
                    self._stream.wait_event(frame.event)
                out_tensor = self._stage_to_cpu(tensor) if self.transfer_to_cpu else tensor
                self._dispatch_callbacks(frame.layer_name, out_tensor, frame.step)
        else:
            out_tensor = tensor.cpu() if (self.transfer_to_cpu and tensor.is_cuda) else tensor
            self._dispatch_callbacks(frame.layer_name, out_tensor, frame.step)

        elapsed = time.perf_counter_ns() - t0
        with self._cond:
            self._delivered += 1
            self._total_drain_ns += elapsed

    def _dispatch_callbacks(self, layer_name: str, tensor: torch.Tensor, step: int) -> None:
        with self._cb_lock:
            globals_snap = tuple(self._global_callbacks)
            port = self._ports.get(layer_name)
        port_cbs = port.snapshot_callbacks() if port is not None else ()

        for cb in (*globals_snap, *port_cbs):
            try:
                cb(layer_name, tensor, step)
            except Exception as exc:
                logger.exception("ActivationBus callback failed for layer %s", layer_name)
                with self._cond:
                    self._errors += 1
                    self._last_error = exc
