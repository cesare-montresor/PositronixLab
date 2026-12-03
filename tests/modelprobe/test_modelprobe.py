"""Unit tests for positronixlab.modelprobe (topology, ActivationBus, taps, and ModelProbe)."""

from __future__ import annotations

import io
import threading
import time

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from positronixlab.modelprobe import (
    ActivationBus,
    ActivationFrame,
    BoundedPolicy,
    ExternalPacingPolicy,
    FXTraceError,
    GraphFormatter,
    LayerFilter,
    ModelProbe,
    ModelTopology,
    ProbeNode,
    UnboundedPolicy,
    extract_layer_metrics,
    make_2d_reducer,
    per_node_transform,
)

# =====================================================================
# Test Models
# =====================================================================


class ResidualBranchNet(nn.Module):
    """Model with a residual skip and two parallel branches for true DAG verification."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(8, 8)
        self.branch_a = nn.Linear(8, 8)
        self.branch_b = nn.Linear(8, 8)
        self.head = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.stem(x))
        a = F.gelu(self.branch_a(h))
        b = F.silu(self.branch_b(h))
        return self.head(h + a + b)


class InplaceConvNet(nn.Module):
    """Conv model with an in-place ReLU immediately after conv1."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(6, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = F.relu(h, inplace=True)
        h = self.pool(h).flatten(1)
        return self.fc(h)


class DynamicControlFlowNet(nn.Module):
    """Model with data-dependent control flow (not traceable by torch.fx.symbolic_trace)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 8)
        self.fc2 = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        if h.sum().item() > 0:
            h = F.relu(h)
        else:
            h = torch.tanh(h)
        return self.fc2(h)


# =====================================================================
# 1. Topology & Dataflow DAG Tests
# =====================================================================


def test_topology_true_dag_residual_and_parallel_branches() -> None:
    model = ResidualBranchNet()
    topo = ModelTopology(model)
    graph = topo.map(sample_input=torch.randn(2, 8))

    edges = {(e.source, e.target) for e in graph.edges}
    # True dataflow edges: stem feeds branch_a, branch_b, and head (residual skip)
    assert ("stem", "branch_a") in edges
    assert ("stem", "branch_b") in edges
    assert ("stem", "head") in edges
    assert ("branch_a", "head") in edges
    assert ("branch_b", "head") in edges
    # Crucial: NO phantom sequential edge between parallel sibling branches!
    assert ("branch_a", "branch_b") not in edges
    assert ("branch_b", "branch_a") not in edges

    # Topological depths: stem=0, branch_a=1, branch_b=1, head=2
    assert graph.nodes["stem"].depth == 0
    assert graph.nodes["branch_a"].depth == 1
    assert graph.nodes["branch_b"].depth == 1
    assert graph.nodes["head"].depth == 2

    # Functional activation attribution by tensor lineage
    assert graph.nodes["stem"].activation_fn is F.relu
    assert graph.nodes["branch_a"].activation_fn is F.gelu
    assert graph.nodes["branch_b"].activation_fn is F.silu
    assert graph.nodes["head"].activation_fn is None

    # Cytoscape formatting omits blank activation_fn line when None
    cyto_head = GraphFormatter.node_to_cytoscape(graph.nodes["head"])
    assert "activation_fn:" not in cyto_head["data"]["label"]


def test_topology_detects_inplace_consumer_and_prunes_on_remap() -> None:
    model = InplaceConvNet()
    topo = ModelTopology(model)
    graph = topo.map(sample_input=torch.randn(2, 3, 8, 8))

    assert graph.nodes["conv1"].has_inplace_consumer is True
    assert graph.nodes["fc"].has_inplace_consumer is False

    # Remapping to a different model cleanly prunes stale nodes/edges
    other = ResidualBranchNet()
    graph2 = topo.map(other, sample_input=torch.randn(2, 8))
    assert "conv1" not in graph2.nodes
    assert set(graph2.nodes.keys()) == {"stem", "branch_a", "branch_b", "head"}


def test_extract_layer_metrics_extended_types() -> None:
    assert extract_layer_metrics(nn.ConvTranspose3d(2, 4, 3))["out_units"] == 4
    assert extract_layer_metrics(nn.BatchNorm3d(8))["out_units"] == 8
    assert extract_layer_metrics(nn.InstanceNorm2d(5))["out_units"] == 5
    assert extract_layer_metrics(nn.GroupNorm(2, 6))["out_units"] == 6
    assert extract_layer_metrics(nn.LayerNorm(10))["out_units"] == 10
    assert extract_layer_metrics(nn.LazyLinear(12))["out_units"] == 12
    assert extract_layer_metrics(nn.Bilinear(3, 4, 7))["out_units"] == 7
    assert extract_layer_metrics(nn.Embedding(20, 16))["out_units"] == 16
    assert extract_layer_metrics(nn.LSTM(8, 12))["out_units"] == 12
    assert extract_layer_metrics(nn.MultiheadAttention(16, 4))["out_units"] == 16


# =====================================================================
# 2. ActivationBus & Backpressure Policy Tests
# =====================================================================


def test_bus_bounded_drop_oldest_and_drop_newest() -> None:
    gate = threading.Event()
    started = threading.Event()
    seen: list[int] = []

    def slow_cb(_name: str, _t: torch.Tensor, step: int) -> None:
        started.set()
        gate.wait(timeout=2.0)
        seen.append(step)

    # drop_oldest
    with ActivationBus(BoundedPolicy(max_queue=2, overflow="drop_oldest"), async_drain=True) as bus:
        bus.on_activation(slow_cb)
        bus.emit(ActivationFrame("l", torch.zeros(1), step=0))
        started.wait(timeout=1.0)
        for s in range(1, 6):
            bus.emit(ActivationFrame("l", torch.zeros(1), step=s))
        gate.set()
        bus.flush(timeout=2.0)
        stats = bus.stats()
        assert stats.emitted == 6
        assert stats.dropped >= 2
        assert seen[-1] == 5  # newest frame preserved

    # drop_newest
    gate.clear()
    started.clear()
    seen.clear()
    with ActivationBus(BoundedPolicy(max_queue=2, overflow="drop_newest"), async_drain=True) as bus:
        bus.on_activation(slow_cb)
        bus.emit(ActivationFrame("l", torch.zeros(1), step=0))
        started.wait(timeout=1.0)
        for s in range(1, 6):
            bus.emit(ActivationFrame("l", torch.zeros(1), step=s))
        gate.set()
        bus.flush(timeout=2.0)
        stats = bus.stats()
        assert stats.dropped >= 2
        assert seen[:3] == [0, 1, 2]  # oldest frames preserved


def test_bus_bounded_block_and_unbounded_lossless() -> None:
    seen: list[int] = []

    def slow_cb(_name: str, _t: torch.Tensor, step: int) -> None:
        time.sleep(0.002)
        seen.append(step)

    with ActivationBus(BoundedPolicy(max_queue=2, overflow="block"), async_drain=True) as bus:
        bus.on_activation(slow_cb)
        for s in range(8):
            assert bus.emit(ActivationFrame("l", torch.zeros(1), step=s)) is True
        bus.flush(timeout=2.0)
        assert seen == list(range(8))
        assert bus.stats().dropped == 0

    seen.clear()
    with ActivationBus(UnboundedPolicy(), async_drain=True) as bus:
        bus.on_activation(lambda _n, _t, s: seen.append(s))
        for s in range(10):
            bus.emit(ActivationFrame("l", torch.zeros(1), step=s))
        bus.flush(timeout=2.0)
        assert seen == list(range(10))


def test_bus_external_pacing_and_error_isolation() -> None:
    delivered: list[int] = []

    def flaky_cb(_name: str, _t: torch.Tensor, step: int) -> None:
        time.sleep(0.002)
        if step == 1:
            raise ValueError("boom")
        delivered.append(step)

    policy = ExternalPacingPolicy(high_watermark=3, low_watermark=1)
    with ActivationBus(policy, async_drain=True) as bus:
        bus.on_activation(flaky_cb)
        for s in range(6):
            bus.emit(ActivationFrame("l", torch.zeros(1), step=s))
        assert bus.pace(timeout=2.0) is True
        assert bus.stats().queue_depth <= 1
        bus.flush(timeout=2.0)
        assert bus.stats().errors == 1
        assert delivered == [0, 2, 3, 4, 5]


# =====================================================================
# 3. ModelProbe Modes (FX, AsyncHook, Blocking) & Serialization Safety
# =====================================================================


def test_fx_mode_zero_mutation_serialization_and_weight_sharing() -> None:
    torch.manual_seed(0)
    model = ResidualBranchNet()
    x = torch.randn(4, 8)
    expected_out = model(x).detach().clone()
    orig_state_keys = list(model.state_dict().keys())

    captured: dict[str, torch.Tensor] = {}

    with ModelProbe(model, mode="fx", backpressure=UnboundedPolicy()) as probe:
        probe.map(sample_input=x)
        probe.on_activation(lambda name, t, _step: captured.__setitem__(name, t.clone()))

        wrapped = probe.wrap()
        assert probe.active_mode == "fx"

        # Output matches original model exactly
        out = wrapped(x)
        assert torch.allclose(out, expected_out, atol=1e-6)
        probe.flush(timeout=2.0)

        assert set(captured.keys()) == {"stem", "branch_a", "branch_b", "head"}
        assert captured["head"].shape == (4, 4)

        # Original model is 100% untouched: state_dict & full pickle work cleanly
        assert list(model.state_dict().keys()) == orig_state_keys
        buf = io.BytesIO()
        torch.save(model, buf)
        buf.seek(0)
        reloaded = torch.load(buf, weights_only=False)
        assert list(reloaded.state_dict().keys()) == orig_state_keys
        assert torch.allclose(reloaded(x), expected_out, atol=1e-6)

        # Training via wrapped updates original model's parameters in place (shared refs)
        before_w = model.head.weight.detach().clone()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        opt.zero_grad()
        wrapped(x).sum().backward()
        opt.step()
        assert not torch.allclose(model.head.weight, before_w)


def test_fx_mode_pre_reduce_2d_and_inplace_protection() -> None:
    torch.manual_seed(0)
    model = InplaceConvNet()
    x = torch.randn(3, 3, 8, 8)
    # Reference pre-ReLU conv1 output (has negative entries)
    with torch.no_grad():
        ref_conv1 = model.conv1(x)
    assert (ref_conv1 < 0).any(), "Expected negative pre-ReLU activations in conv1"

    captured: dict[str, torch.Tensor] = {}
    with ModelProbe(model, mode="fx", tap_transform=make_2d_reducer, backpressure=UnboundedPolicy()) as probe:
        probe.map(sample_input=x)
        probe.port("conv1").on_activation(lambda name, t, _step: captured.__setitem__(name, t.clone()))
        probe.port("fc").on_activation(lambda name, t, _step: captured.__setitem__(name, t.clone()))

        wrapped = probe.wrap(return_activations=True)
        out, activations = wrapped(x)
        probe.flush(timeout=2.0)

        assert out.shape == (3, 4)
        # 4D conv1 (3, 6, 8, 8) fused-reduced to 2D (3, 6)
        assert captured["conv1"].shape == (3, 6)
        assert activations["conv1"].shape == (3, 6)
        # In-place ReLU must NOT have zeroed out the pre-ReLU tapped conv1 activations
        assert torch.allclose(captured["conv1"], ref_conv1.mean(dim=(2, 3)), atol=1e-5)


def test_fx_fallback_to_async_hook_on_dynamic_model() -> None:
    model = DynamicControlFlowNet()
    x = torch.randn(2, 8)
    seen: list[str] = []

    with ModelProbe(model, mode="fx", fallback_to_async_hook=True) as probe:
        probe.on_activation(lambda name, _t, _s: seen.append(name))
        with pytest.warns(RuntimeWarning, match="falling back to mode='async_hook'"):
            callable_model = probe.wrap()
        assert probe.active_mode == "async_hook"
        _ = callable_model(x)
        probe.flush(timeout=2.0)
        assert set(seen) == {"fc1", "fc2"}

    # With fallback disabled, FXTraceError is raised
    with ModelProbe(model, mode="fx", fallback_to_async_hook=False) as probe:
        with pytest.raises(FXTraceError):
            probe.wrap()


def test_async_hook_sample_every_pause_and_observe_cleanup() -> None:
    model = DynamicControlFlowNet()
    x = torch.randn(2, 8)
    steps_seen: list[int] = []

    with ModelProbe(
        model,
        mode="async_hook",
        target_layers=["fc1"],
        sample_every=2,
        backpressure=UnboundedPolicy(),
    ) as probe:
        probe.on_activation(lambda _n, _t, s: steps_seen.append(s))
        with probe.observe() as m:
            for _ in range(4):
                _ = m(x)
            probe.pause()
            _ = m(x)
            probe.resume()
            _ = m(x)
        # After observe() exits, no hooks remain on the model
        assert len(model._forward_pre_hooks) == 0
        assert len(model.fc1._forward_hooks) == 0

    assert steps_seen == [0, 2]


def test_blocking_mode_forward_steering_and_backward_grads() -> None:
    torch.manual_seed(0)
    model = ResidualBranchNet()
    x = torch.randn(2, 8)
    base_out = model(x).detach().clone()

    grad_layers: list[str] = []
    weight_grad_seen: list[str] = []

    with ModelProbe(model, mode="blocking", layer_filter=LayerFilter(target_layers={"head"})) as probe:
        # Scale head output by 2x via blocking forward intervention
        probe.on_forward(lambda _m, _inp, out: out * 2.0)
        probe.on_backward(lambda m, _gin, _gout: grad_layers.append(type(m).__name__))
        probe.on_weight_grad(lambda _m, p, g: (weight_grad_seen.append(str(tuple(p.shape))), g * 0.5)[1])

        with probe.observe() as m:
            steered_out = m(x)
            assert torch.allclose(steered_out, base_out * 2.0, atol=1e-6)
            steered_out.sum().backward()

        assert grad_layers == ["Linear"]
        assert len(weight_grad_seen) == 2  # weight + bias

    # Non-blocking probe rejects blocking intervention registration
    with ModelProbe(model, mode="async_hook") as nb_probe:
        with pytest.raises(RuntimeError, match="mode='blocking'"):
            nb_probe.on_forward(lambda _m, _i, o: o)


def test_fx_mode_with_torch_compile_and_rewrap() -> None:
    torch.manual_seed(0)
    model = ResidualBranchNet()
    x = torch.randn(4, 8)
    expected = model(x).detach().clone()
    captured: dict[str, torch.Tensor] = {}

    with ModelProbe(model, mode="fx", backpressure=UnboundedPolicy()) as probe:
        probe.map(sample_input=x)
        probe.on_activation(lambda name, t, _step: captured.__setitem__(name, t.clone()))

        compiled = probe.wrap(compile=True, compile_kwargs={"backend": "eager"})
        out = compiled(x)
        probe.flush(timeout=2.0)

        assert torch.allclose(out, expected, atol=1e-6)
        assert set(captured.keys()) == {"stem", "branch_a", "branch_b", "head"}

        # Detach and re-wrap cleanly
        probe.detach()
        assert probe.is_attached is False
        wrapped2 = probe.wrap()
        assert probe.is_attached is True
        assert torch.allclose(wrapped2(x), expected, atol=1e-6)


def test_shared_module_nodes_and_sync_bus_port_callbacks() -> None:
    class SharedLinearNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            shared = nn.Linear(8, 8)
            self.first = shared
            self.second = shared
            self.out = nn.Linear(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out(F.relu(self.second(F.relu(self.first(x)))))

    model = SharedLinearNet()
    seen_a: list[str] = []
    seen_b: list[str] = []

    with ModelProbe(model, mode="async_hook", async_drain=False) as probe:
        probe.map(sample_input=torch.randn(2, 8))
        # named_modules deduplicates by default, and nodes_for_module returns a list
        assert len(probe.nodes_for_module(model.first)) >= 1

        port = probe.port("out")
        cb_a = lambda n, _t, _s: seen_a.append(n)  # noqa: E731
        cb_b = lambda n, _t, _s: seen_b.append(n)  # noqa: E731
        port.add_callback(cb_a)
        port.add_callback(cb_b)

        with probe.observe() as m:
            _ = m(torch.randn(2, 8))
            port.remove_callback(cb_a)
            _ = m(torch.randn(2, 8))

    assert seen_a == ["out"]
    assert seen_b == ["out", "out"]


def test_blocking_mode_pre_forward_and_pause() -> None:
    torch.manual_seed(0)
    model = ResidualBranchNet()
    x = torch.randn(2, 8)
    base_out = model(x).detach().clone()

    with ModelProbe(model, mode="blocking", target_layers=["stem"]) as probe:
        # Zero out stem's input via pre-forward hook
        probe.on_pre_forward(lambda _m, inp: (torch.zeros_like(inp[0]),))
        with probe.observe() as m:
            zeroed_out = m(x)
            assert not torch.allclose(zeroed_out, base_out)
            probe.pause()
            resumed_out = m(x)
            assert torch.allclose(resumed_out, base_out, atol=1e-6)
            probe.resume()
            zeroed_again = m(x)
            assert torch.allclose(zeroed_again, zeroed_out, atol=1e-6)


def test_tap_transform_callable_dict_and_per_node_factory() -> None:
    torch.manual_seed(0)
    model = ResidualBranchNet()
    x = torch.randn(3, 8)

    # 1. Uniform callable (cast to float16)
    captured_f16: dict[str, torch.Tensor] = {}
    with ModelProbe(
        model,
        mode="fx",
        tap_transform=lambda t: t.to(torch.float16),
        backpressure=UnboundedPolicy(),
    ) as probe:
        probe.on_activation(lambda n, t, _s: captured_f16.__setitem__(n, t))
        wrapped = probe.wrap()
        _ = wrapped(x)
        probe.flush(timeout=2.0)
    assert all(t.dtype == torch.float16 for t in captured_f16.values())

    # 2. Dict per-layer override (only head is squared; others untouched)
    captured_dict: dict[str, torch.Tensor] = {}
    with ModelProbe(
        model,
        mode="fx",
        tap_transform={"head": lambda t: t * t},
        backpressure=UnboundedPolicy(),
    ) as probe:
        probe.on_activation(lambda n, t, _s: captured_dict.__setitem__(n, t))
        wrapped = probe.wrap()
        out = wrapped(x)
        probe.flush(timeout=2.0)
    assert torch.allclose(captured_dict["head"], out.detach() ** 2, atol=1e-6)

    # 3. @per_node_transform factory
    @per_node_transform
    def scale_by_out_units(node: ProbeNode):
        scale = float(node.out_units or 1)
        return lambda t, s=scale: t / s

    captured_factory: dict[str, torch.Tensor] = {}
    with ModelProbe(
        model,
        mode="async_hook",
        tap_transform=scale_by_out_units,
        backpressure=UnboundedPolicy(),
    ) as probe:
        probe.on_activation(lambda n, t, _s: captured_factory.__setitem__(n, t))
        with probe.observe() as m:
            out = m(x)
    assert torch.allclose(captured_factory["head"], out.detach() / 4.0, atol=1e-6)


def test_fx_static_inplace_detection_without_map_and_conv1d_reduce() -> None:
    torch.manual_seed(0)
    # 1. FXTap protects against in-place ReLU even when probe.map(sample_input) was NOT called
    conv_model = InplaceConvNet()
    x = torch.randn(3, 3, 8, 8)
    with torch.no_grad():
        ref_conv1 = conv_model.conv1(x)
    assert (ref_conv1 < 0).any()

    with ModelProbe(conv_model, mode="fx", backpressure=UnboundedPolicy()) as probe:
        wrapped = probe.wrap(return_activations=True)
        _, acts = wrapped(x)
        assert torch.allclose(acts["conv1"], ref_conv1, atol=1e-5)

    # 2. Conv1d (B, C, L) reduces along dim=2 to (B, C), not dim=1
    class Conv1dNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(3, 7, kernel_size=3, padding=1)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.conv(inp)

    c1d = Conv1dNet()
    x1d = torch.randn(4, 3, 11)
    with ModelProbe(c1d, mode="fx", tap_transform=make_2d_reducer, backpressure=UnboundedPolicy()) as probe:
        wrapped = probe.wrap(return_activations=True)
        out, acts = wrapped(x1d)
        assert acts["conv"].shape == (4, 7)
        assert torch.allclose(acts["conv"], out.detach().mean(dim=2), atol=1e-5)


def test_bus_raise_on_error_surfaces_original_exception() -> None:
    model = ResidualBranchNet()
    x = torch.randn(2, 8)

    def failing_cb(_name: str, _t: torch.Tensor, _s: int) -> None:
        raise ValueError("callback exploded")

    with ModelProbe(model, mode="fx", backpressure=UnboundedPolicy()) as probe:
        probe.on_activation(failing_cb)
        with pytest.raises(RuntimeError, match="callback exploded") as exc_info:
            with probe.observe(flush_on_exit=True, raise_on_error=True) as m:
                _ = m(x)
        assert isinstance(exc_info.value.__cause__, ValueError)
        assert isinstance(probe.last_error, ValueError)


def test_async_fallback_clones_inplace_and_honors_return_activations() -> None:
    class DynamicInplaceNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(8, 8)
            self.fc2 = nn.Linear(8, 4)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            h = self.fc1(inp)
            if h.sum().item() > -1e9:
                h = F.relu(h, inplace=True)
            return self.fc2(h)

    torch.manual_seed(0)
    model = DynamicInplaceNet()
    x = torch.randn(4, 8)
    with torch.no_grad():
        ref_fc1 = model.fc1(x)
    assert (ref_fc1 < 0).any(), "Expected negative pre-ReLU activations in fc1"

    # Without calling probe.map(), FX fails -> falls back to async_hook,
    # must BOTH clone pre-ReLU fc1 AND return (out, acts) for return_activations=True!
    with ModelProbe(
        model,
        mode="fx",
        backpressure=UnboundedPolicy(),
        fallback_to_async_hook=True,
        warn_on_fallback=False,
    ) as probe:
        with probe.observe(return_activations=True) as probed_model:
            assert probe.active_mode == "async_hook"
            out, acts = probed_model(x)
            assert out.shape == (4, 4)
            assert set(acts.keys()) == {"fc1", "fc2"}
            assert torch.allclose(acts["fc1"], ref_fc1, atol=1e-5)


def test_explicit_target_layers_includes_non_leaf_composite_module() -> None:
    class BlockNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = nn.Sequential(nn.Linear(8, 8), nn.ReLU())
            self.head = nn.Linear(8, 4)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.head(self.block(inp))

    model = BlockNet()
    x = torch.randn(2, 8)
    with ModelProbe(model, mode="async_hook", target_layers=["block"]) as probe:
        assert probe.layer_names() == ["block"]
        with probe.observe(return_activations=True) as m:
            out, acts = m(x)
            assert out.shape == (2, 4)
            assert "block" in acts and acts["block"].shape == (2, 8)



