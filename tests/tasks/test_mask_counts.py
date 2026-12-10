"""Weight counting as Csordás et al. / Lepori et al., and exactness of unit silencing."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from positronixlab.tasks.benchmarks import _mask_counts
from positronixlab.tasks.masks import MaskApplier, SubnetworkMask


def _mlp() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 3)
    ).eval()


def _keep(n: int, k: int) -> torch.Tensor:
    m = torch.zeros(n, dtype=torch.bool)
    m[:k] = True
    return m


def test_unit_mask_counts_incoming_rows_and_outgoing_columns() -> None:
    mask = SubnetworkMask(name="u", granularity="unit", masks={"0": _keep(6, 4), "2": _keep(5, 2)})
    c = _mask_counts(mask, _mlp())
    # total: every Linear weight incl. the output layer, no biases
    assert c["total_weights"] == 4 * 6 + 6 * 5 + 5 * 3
    # layer 0: 4 rows x 4 inputs; layer 2: 2 rows x 4 live inputs; output: 3 rows x 2 live inputs
    assert c["active_weights"] == 4 * 4 + 2 * 4 + 3 * 2
    assert c["weight_sparsity"] == pytest.approx(1 - 30 / 69)
    assert (c["active_units"], c["total_units"]) == (6, 11)


def test_weight_mask_counts_ones_and_unmasked_layers_in_full() -> None:
    model = _mlp()
    w0 = torch.zeros(6, 4, dtype=torch.bool)
    w0.view(-1)[:10] = True
    mask = SubnetworkMask(name="w", granularity="weight", masks={"0": w0, "2": torch.ones(5, 6, dtype=torch.bool)})
    c = _mask_counts(mask, model)
    assert c["total_weights"] == 69
    assert c["active_weights"] == 10 + 30 + 15  # output layer unmasked: counted in full


def test_conv_flatten_linear_counts_channel_columns() -> None:
    model = nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.Flatten(), nn.Linear(16, 2)
    ).eval()
    mask = SubnetworkMask(name="u", granularity="unit", masks={"0": _keep(4, 1)})
    c = _mask_counts(mask, model)
    assert c["total_weights"] == 4 * 27 + 2 * 16
    assert c["active_weights"] == 1 * 27 + 2 * 4  # one channel = 4 flattened features (2x2)


class _Residual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Linear(4, 4)
        self.l2 = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l2(torch.relu(self.l1(x) + x))


def test_residual_add_keeps_outgoing_columns() -> None:
    mask = SubnetworkMask(name="u", granularity="unit", masks={"l1": _keep(4, 2)})
    c = _mask_counts(mask, _Residual())
    assert c["active_weights"] == 2 * 4 + 2 * 4  # the skip path still feeds l2


def test_silencing_equals_pruning_rows_columns_and_biases() -> None:
    """Silencing a hidden unit is exactly removing its row, its bias and its outgoing column."""
    model = _mlp()
    keep0, keep2 = _keep(6, 4), _keep(5, 2)
    mask = SubnetworkMask(name="u", granularity="unit", masks={"0": keep0, "2": keep2})
    x = torch.randn(32, 4)
    with torch.no_grad(), MaskApplier(model, mask, mode="retain"):
        silenced = model(x)
    pruned = _mlp()
    with torch.no_grad():
        for idx, keep in (("0", keep0), ("2", keep2)):
            layer = pruned.get_submodule(idx)
            layer.weight[~keep] = 0
            layer.bias[~keep] = 0
        pruned.get_submodule("2").weight[:, ~keep0] = 0
        pruned.get_submodule("4").weight[:, ~keep2] = 0
        ref = pruned(x)
    assert torch.allclose(silenced, ref, atol=1e-6)
    with torch.no_grad():
        assert not torch.allclose(model(x), silenced)  # hooks removed on exit
