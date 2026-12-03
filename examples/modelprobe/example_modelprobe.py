"""Runnable example comparing ModelProbe modes (FX, AsyncHook, Blocking)."""

from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from positronixlab.modelprobe import (
    BoundedPolicy,
    ExternalPacingPolicy,
    GraphFormatter,
    ModelProbe,
    make_2d_reducer,
)


class DemoResNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.branch_a = nn.Conv2d(16, 16, kernel_size=3, padding=1)
        self.branch_b = nn.Conv2d(16, 16, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.stem(x))
        h = h + F.gelu(self.branch_a(h)) + F.silu(self.branch_b(h))
        return self.head(self.pool(h).flatten(1))


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DemoResNet().to(device)
    x = torch.randn(8, 3, 16, 16, device=device)

    # 1. True dataflow DAG mapping + read-only FX side-tap mode
    print("=== 1. Mode='fx' (Zero-Mutation Side-Taps + Fused 2D Pre-Reduction) ===")
    shapes: dict[str, tuple[int, ...]] = {}
    with ModelProbe(
        model,
        mode="fx",
        tap_transform=make_2d_reducer,
        backpressure=BoundedPolicy(max_queue=64, overflow="drop_oldest"),
    ) as probe:
        graph = probe.map(sample_input=x)
        print("  nodes:", [(n.name, f"depth={n.depth}", n.layer_type) for n in graph.nodes.values()])
        print("  DAG edges:", [(e.source, e.target) for e in sorted(graph.edges, key=lambda e: (e.source, e.target))])
        print("  cytoscape elements:", len(GraphFormatter.to_cytoscape(graph)["elements"]))

        probe.on_activation(lambda name, t, _step: shapes.__setitem__(name, tuple(t.shape)))
        wrapped = probe.wrap(compile=False)

        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(20):
                _ = wrapped(x)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        probe.flush()
        print(f"  20 forward passes: {dt_ms:.2f} ms | stats={probe.stats()} | captured shapes={shapes}")

    # 2. Mode='async_hook' with ExternalPacingPolicy
    print("\n=== 2. Mode='async_hook' (External Pacing at Batch Boundaries) ===")
    with ModelProbe(
        model,
        mode="async_hook",
        tap_transform=make_2d_reducer,
        backpressure=ExternalPacingPolicy(high_watermark=16, low_watermark=4),
    ) as probe:
        probe.port("head").on_activation(lambda _n, _t, _s: None)
        with probe.observe() as m, torch.no_grad():
            for _ in range(10):
                _ = m(x)
                probe.pace()
        print("  stats:", probe.stats())

    # 3. Mode='blocking' (Activation steering)
    print("\n=== 3. Mode='blocking' (Synchronous Activation Steering) ===")
    with ModelProbe(model, mode="blocking", target_layers=["head"]) as probe:
        probe.on_forward(lambda _m, _inp, out: out * 0.0)
        with probe.observe() as m, torch.no_grad():
            steered = m(x)
        print("  steered head max abs value:", float(steered.abs().max()))


if __name__ == "__main__":
    main()
