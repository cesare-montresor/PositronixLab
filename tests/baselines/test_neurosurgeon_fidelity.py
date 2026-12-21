"""Fidelity tests: our SubnetworkMask + MaskApplier must reproduce NeuroSurgeon's own masked forward."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from positronixlab.baselines.neurosurgeon.adapter import is_neurosurgeon_available, wrap_with_neurosurgeon
from positronixlab.tasks.masks import NATIVE_SHAPES_KEY, MaskApplier, SubnetworkMask

needs_ns = pytest.mark.skipif(not is_neurosurgeon_available(), reason="NeuroSurgeon not installed")


class _MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(6, 10)
        self.fc2 = nn.Linear(10, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


class _ConvNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 5, kernel_size=3, padding=1)
        self.fc = nn.Linear(5, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.relu(self.conv(x)).mean(dim=(2, 3)))


def _randomize_mask_params(wrapped: nn.Module, seed: int = 0) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for mod in wrapped.modules():
            p = getattr(mod, "weight_mask_params", None)
            if isinstance(p, torch.Tensor):
                p.copy_(torch.randn(p.shape, generator=gen))


def _library_vs_ours(model: nn.Module, x: torch.Tensor, mask_unit: str) -> tuple[float, SubnetworkMask]:
    model = model.cpu().eval()
    wrapped = wrap_with_neurosurgeon(model, mask_unit=mask_unit)
    _randomize_mask_params(wrapped)
    wrapped.eval()
    with torch.no_grad():
        lib_out = wrapped(x)
    mask = wrapped.extract_subnetwork_mask("ns")
    with torch.no_grad(), MaskApplier(model, mask, mode="retain", bias_mode="keep"):
        our_out = model(x)
    return float((lib_out - our_out).abs().max()), mask


@needs_ns
@pytest.mark.parametrize("mask_unit", ["weight", "neuron"])
def test_linear_masks_match_library_forward(mask_unit: str) -> None:
    torch.manual_seed(0)
    diff, mask = _library_vs_ours(_MLP(), torch.randn(8, 6), mask_unit)
    assert diff < 1e-6
    assert mask.granularity == "weight"
    if mask_unit == "neuron":
        assert tuple(mask.metadata[NATIVE_SHAPES_KEY]["fc1"]) == (10, 1)


@needs_ns
@pytest.mark.parametrize("mask_unit", ["weight", "neuron"])
def test_conv_masks_match_library_forward(mask_unit: str) -> None:
    """Conv neuron masks are (out, 1, kh, kw) in the library; collapsing them per channel is wrong."""
    torch.manual_seed(0)
    diff, mask = _library_vs_ours(_ConvNet(), torch.randn(2, 3, 6, 6), mask_unit)
    assert diff < 1e-6
    if mask_unit == "neuron":
        assert mask.granularity == "weight"
        assert tuple(mask.metadata[NATIVE_SHAPES_KEY]["conv"]) == (5, 1, 3, 3)


@needs_ns
def test_hf_conv1d_neuron_mask_uses_output_axis() -> None:
    transformers = pytest.importorskip("transformers")
    conv1d_cls = transformers.pytorch_utils.Conv1D

    class _GPTLike(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c_fc = conv1d_cls(12, 6)  # nf=12 outputs, nx=6 inputs (non-square)
            self.head = nn.Linear(12, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(torch.relu(self.c_fc(x)))

    torch.manual_seed(0)
    diff, mask = _library_vs_ours(_GPTLike(), torch.randn(4, 6), "neuron")
    assert diff < 1e-6
    assert mask.masks["c_fc"].shape == (6, 12)
    assert tuple(mask.metadata[NATIVE_SHAPES_KEY]["c_fc"]) == (1, 12)


@needs_ns
def test_magnitude_pruning_rejects_neuron_unit() -> None:
    with pytest.raises(ValueError, match="magnitude_pruning"):
        wrap_with_neurosurgeon(_MLP(), mask_method="magnitude_pruning", mask_unit="neuron")


@pytest.mark.parametrize("mode", ["randomly_sampled", "complement_sampled"])
def test_unit_mask_random_controls_silence_whole_units(mode: str) -> None:
    model = _MLP().eval()
    keep = torch.zeros(10, dtype=torch.bool)
    keep[:3] = True
    mask = SubnetworkMask(name="u", granularity="unit", masks={"fc1": keep})
    original = model.fc1.weight.detach().clone()
    x = torch.randn(16, 6)
    with MaskApplier(model, mask, mode=mode, seed=1) as m:
        out = m.fc1(x)
        assert torch.equal(model.fc1.weight, original)  # silencing leaves weights alone
    silent = (out == 0).all(dim=0)
    assert int(silent.sum()) == 3
    if mode == "complement_sampled":
        assert not bool(silent[:3].any())
    assert not bool((model.fc1(x) == 0).all(dim=0).any())  # hooks removed on exit


@needs_ns
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("mask_unit", ["weight", "neuron"])
def test_masks_follow_the_model_device(mask_unit: str) -> None:
    """NeuroSurgeon creates mask parameters on the CPU; the wrapper moves them to the model's device."""
    from positronixlab.baselines.neurosurgeon.discoverer import NeuroSurgeonDiscoverer

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)).cuda()
    wrapped = wrap_with_neurosurgeon(model, mask_unit=mask_unit)
    assert all(p.device.type == "cuda" for p in wrapped.parameters())
    x, y = torch.randn(64, 8, device="cuda"), torch.randint(0, 4, (64,), device="cuda")
    mask = NeuroSurgeonDiscoverer(mask_unit=mask_unit, epochs=1).discover(model, [(x, y)])
    assert mask.masks
