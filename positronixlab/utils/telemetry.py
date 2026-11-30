from __future__ import annotations

import resource
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass
class ResourceSnapshot:
    """Captured wall-clock duration, CPU peak RSS, and CUDA VRAM usage."""

    wall_time_sec: float = 0.0
    peak_rss_mb: float = 0.0
    peak_vram_mb: float = 0.0
    current_vram_mb: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _get_peak_rss_mb() -> float:
    """Return process peak RSS in megabytes (Linux: KiB -> MB, macOS: bytes -> MB)."""
    ru_maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru_maxrss / (1024.0 * 1024.0)
    return ru_maxrss / 1024.0


def _resolve_cuda_device(device: torch.device | str | None) -> torch.device | None:
    if not torch.cuda.is_available():
        return None
    if device is None:
        return None
    dev = torch.device(device)
    return dev if dev.type == "cuda" else None


class ResourceMonitor:
    """Zero-dependency context manager measuring wall-clock time, peak CPU RSS, and peak CUDA VRAM."""

    def __init__(
        self,
        device: torch.device | str | None = None,
        reset_cuda_peak: bool = True,
    ) -> None:
        self._device = _resolve_cuda_device(device)
        self._reset_cuda_peak = bool(reset_cuda_peak)
        self._t0: float = 0.0
        self._snapshot = ResourceSnapshot()

    def __enter__(self) -> ResourceMonitor:
        if self._device is not None and self._reset_cuda_peak:
            try:
                torch.cuda.reset_peak_memory_stats(self._device)
            except Exception:
                pass
        self._t0 = time.monotonic()
        return self

    def __exit__(self, *exc: Any) -> None:
        elapsed = max(0.0, time.monotonic() - self._t0)
        peak_rss = _get_peak_rss_mb()
        peak_vram = 0.0
        current_vram = 0.0
        if self._device is not None:
            try:
                peak_vram = float(torch.cuda.max_memory_allocated(self._device)) / (1024.0**2)
                current_vram = float(torch.cuda.memory_allocated(self._device)) / (1024.0**2)
            except Exception:
                peak_vram = 0.0
                current_vram = 0.0
        self._snapshot = ResourceSnapshot(
            wall_time_sec=elapsed,
            peak_rss_mb=peak_rss,
            peak_vram_mb=peak_vram,
            current_vram_mb=current_vram,
        )

    @property
    def snapshot(self) -> ResourceSnapshot:
        """Return the latest recorded resource snapshot."""
        return self._snapshot
