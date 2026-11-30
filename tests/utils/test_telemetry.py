from __future__ import annotations

import torch

from positronixlab.utils import ResourceMonitor, ResourceSnapshot


def test_resource_monitor_cpu_snapshot():
    with ResourceMonitor(device="cpu") as mon:
        _ = torch.randn(128, 128) @ torch.randn(128, 128)

    snap = mon.snapshot
    assert isinstance(snap, ResourceSnapshot)
    assert snap.wall_time_sec >= 0.0
    assert snap.peak_rss_mb > 0.0
    assert snap.peak_vram_mb == 0.0
    assert snap.current_vram_mb == 0.0
    d = snap.to_dict()
    assert set(d.keys()) == {"wall_time_sec", "peak_rss_mb", "peak_vram_mb", "current_vram_mb"}
