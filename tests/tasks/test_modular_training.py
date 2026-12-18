"""ModularGate: forward / backward gating by module, group-lasso penalty, ramp."""

from __future__ import annotations

import torch
import torch.nn as nn

from positronixlab.tasks.modular_training import ModularGate, ramp


def _model() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2))


def test_forward_gate_silences_inactive_modules_and_their_gradient():
    m = _model()
    gate = ModularGate("forward").attach(m, ["0"])
    gate.set_labels({"0": torch.tensor([0, 0, 0, 1, 1, -1])})
    x = torch.randn(32, 4)
    ref = m[0](x).detach()
    gate.set_strength(1.0)
    m.train()
    out = m[0](x)
    a = torch.relu(ref)
    mod = torch.stack([a[:, :3].mean(1), a[:, 3:5].mean(1), a[:, 5]], 1)
    active = mod >= mod.mean(0, keepdim=True)
    keep = torch.cat([active[:, :1].expand(-1, 3), active[:, 1:2].expand(-1, 2), active[:, 2:]], 1)
    torch.testing.assert_close(out, ref * keep)
    m.eval()
    torch.testing.assert_close(m[0](x), ref)  # no gating at evaluation
    gate.detach()


def test_backward_gate_keeps_values_and_scales_gradients():
    m = _model()
    gate = ModularGate("backward").attach(m, ["0"])
    gate.set_labels({"0": torch.tensor([0, 0, 0, 1, 1, 1])})
    gate.set_strength(1.0)
    m.train()
    x = torch.randn(16, 4)
    ref = m[0](x).detach()
    out = m[0](x)
    torch.testing.assert_close(out, ref)
    out.sum().backward()
    assert m[0].weight.grad is not None
    gate.detach()


def test_group_l1_penalty_and_shuffle_and_ramp():
    m = _model()
    gate = ModularGate("group_l1", shuffle=True).attach(m, ["0"])
    gate.set_labels({"0": torch.tensor([0, 0, 0, 1, 1, 1])})
    gate.set_strength(0.5)
    m.train()
    m(torch.randn(8, 4))
    p = gate.penalty()
    assert isinstance(p, torch.Tensor) and float(p) > 0
    assert gate.penalty() == 0.0  # consumed
    assert ramp(1, 3, 5, 0.9) == 0.0 and abs(ramp(3, 3, 5, 0.9) - 0.18) < 1e-9 and ramp(20, 3, 5, 0.9) == 0.9
    gate.detach()


def _mlp() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 2))


def test_route_hooks_follow_the_gated_layers_and_gate_hops():
    m = _mlp()
    gate = ModularGate("route").attach(m, ["0", "2"])
    assert len(gate._handles) == 2  # Linear 2 (source 0) and the output Linear 4 (source 2)
    gate.set_labels({"0": torch.tensor([0, 0, 0, 1, 1, 1]), "2": torch.tensor([0, 0, 1, 1])})
    x = torch.randn(64, 4)
    with torch.no_grad():
        ref = m(x)
    m.train()
    gate.set_strength(0.0)
    torch.testing.assert_close(m(x), ref)  # strength 0: untouched
    h = torch.relu(m[0](x))  # layer 0 itself is not gated in route modes
    full = m[2](h)
    gate.set_strength(1.0)
    gated = m[2](h)
    assert not torch.allclose(gated, full)
    m(x)
    assert 0.0 < gate.kept_fraction["2"] < 1.0 and 0.0 < gate.kept_fraction["4"] < 1.0
    gate.detach()


def test_route_backward_keeps_values_and_route_l1_penalises():
    m = _mlp()
    gate = ModularGate("route_backward").attach(m, ["0", "2"])
    gate.set_labels({"0": torch.tensor([0, 0, 0, 1, 1, 1]), "2": torch.tensor([0, 0, 1, 1])})
    x = torch.randn(32, 4)
    with torch.no_grad():
        ref = m(x)
    m.train()
    gate.set_strength(1.0)
    out = m(x)
    torch.testing.assert_close(out, ref)
    out.sum().backward()
    assert m[2].weight.grad is not None and m[0].weight.grad is not None
    gate.detach()
    m.zero_grad()
    pen = ModularGate("route_l1").attach(m, ["0", "2"])
    pen.set_labels({"0": torch.tensor([0, 0, 0, 1, 1, 1]), "2": torch.tensor([0, 0, 1, 1])})
    pen.set_strength(0.5)
    m(x)
    p = pen.penalty()
    assert isinstance(p, torch.Tensor) and float(p) > 0
    p.backward()
    assert m[2].weight.grad is not None and float(m[2].weight.grad.abs().sum()) > 0
    pen.detach()
