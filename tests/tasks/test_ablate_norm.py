"""MaskApplier on conv + BN: weight masks are weight-only by default (BN channel silenced on
request with ``ablate_norm``); unit masks silence the channel after the BN."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from positronixlab.tasks import MaskApplier, SubnetworkMask


def _conv_bn() -> nn.Module:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1, bias=False), nn.BatchNorm2d(4), nn.ReLU())
    with torch.no_grad():
        bn = model[1]
        bn.running_mean.copy_(torch.tensor([0.5, -0.2, 0.1, 0.3]))
        bn.running_var.copy_(torch.tensor([1.5, 0.8, 1.2, 2.0]))
        bn.weight.copy_(torch.tensor([1.2, 0.7, 0.9, 1.1]))
        bn.bias.copy_(torch.tensor([0.4, 0.6, -0.1, 0.2]))
    return model.eval()


def _pre_relu(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model[1](model[0](x))


def _bn_shift(bn: nn.BatchNorm2d, c: int) -> float:
    return float(bn.bias[c] - bn.weight[c] * bn.running_mean[c] / torch.sqrt(bn.running_var[c] + bn.eps))


def _params(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _unit_rows(units: list[bool]) -> torch.Tensor:
    return torch.tensor(units).reshape(-1, 1, 1, 1).expand(len(units), 3, 3, 3).clone()


@pytest.mark.parametrize("ablate_norm", [False, True])
def test_zero_ablate_with_and_without_norm(ablate_norm: bool) -> None:
    model = _conv_bn()
    before = _params(model)
    x = torch.randn(2, 3, 5, 5)
    mask = SubnetworkMask(name="m", granularity="weight", masks={"0": _unit_rows([True, False, False, False])})
    with MaskApplier(model, mask, mode="zero_ablate", ablate_norm=ablate_norm):
        out = _pre_relu(model, x)
    ref = _pre_relu(model, x)
    expected = 0.0 if ablate_norm else _bn_shift(model[1], 0)
    assert torch.allclose(out[:, 0], torch.full_like(out[:, 0], expected), atol=1e-6)
    assert torch.allclose(out[:, 1:], ref[:, 1:], atol=1e-6)
    after = _params(model)
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_retain_silences_units_outside_mask() -> None:
    model = _conv_bn()
    x = torch.randn(2, 3, 5, 5)
    keep = torch.tensor([True, False, True, False])
    mask = SubnetworkMask(name="m", granularity="weight", masks={"0": _unit_rows(keep.tolist())})
    with MaskApplier(model, mask, mode="retain", ablate_norm=True):
        out = _pre_relu(model, x)
        assert torch.equal(model[1].weight[~keep], torch.zeros(2))
    assert torch.equal(out[:, ~keep], torch.zeros_like(out[:, ~keep]))
    assert torch.allclose(out[:, keep], _pre_relu(model, x)[:, keep], atol=1e-6)


@pytest.mark.parametrize("mode", ["retain", "zero_ablate"])
def test_unit_mask_silences_after_norm(mode: str) -> None:
    model = _conv_bn()
    before = _params(model)
    x = torch.randn(2, 3, 5, 5)
    keep = torch.tensor([True, False, True, False])
    mask = SubnetworkMask(name="m", granularity="unit", masks={"0": keep})
    off = ~keep if mode == "retain" else keep
    with MaskApplier(model, mask, mode=mode, ablate_norm=False):
        out = _pre_relu(model, x)
        full = model(x)
        assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert torch.equal(out[:, off], torch.zeros_like(out[:, off]))
    assert torch.equal(full[:, off], torch.zeros_like(full[:, off]))
    assert torch.allclose(out[:, ~off], _pre_relu(model, x)[:, ~off], atol=1e-6)


def test_partially_masked_unit_keeps_its_norm() -> None:
    model = _conv_bn()
    w = torch.zeros_like(model[0].weight, dtype=torch.bool)
    w[0, 0] = True  # only part of unit 0's weights
    mask = SubnetworkMask(name="m", granularity="weight", masks={"0": w})
    bn_w = model[1].weight.detach().clone()
    with MaskApplier(model, mask, mode="zero_ablate", ablate_norm=True):
        assert torch.equal(model[1].weight, bn_w)


def test_random_ablate_does_not_touch_norm() -> None:
    model = _conv_bn()
    mask = SubnetworkMask(name="m", granularity="unit", masks={"0": torch.tensor([True, True, False, False])})
    bn_w = model[1].weight.detach().clone()
    with MaskApplier(model, mask, mode="random_ablate", ablate_norm=True, seed=0):
        assert torch.equal(model[1].weight, bn_w)


def test_restored_after_exception() -> None:
    model = _conv_bn()
    before = _params(model)
    mask = SubnetworkMask(name="m", granularity="unit", masks={"0": torch.tensor([True, False, True, False])})
    with pytest.raises(RuntimeError), MaskApplier(model, mask, mode="zero_ablate", ablate_norm=True):
        raise RuntimeError("boom")
    after = _params(model)
    assert all(torch.equal(before[k], after[k]) for k in before)
