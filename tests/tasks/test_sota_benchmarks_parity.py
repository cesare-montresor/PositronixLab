from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from positronixlab.baselines.neurosurgeon.adapter import (
    is_neurosurgeon_available,
    wrap_with_neurosurgeon,
)
from positronixlab.baselines.neurosurgeon.discoverer import NeuroSurgeonDiscoverer
from positronixlab.tasks import (
    AtlasDiscoverer,
    CompositionalAblationBenchmark,
    RandomMaskDiscoverer,
    SubnetworkMask,
    UntrainedModelBaseline,
    compute_confusion_delta,
    compute_mask_sharing,
    evaluate_half_mask_control,
    evaluate_stability,
)


def _tiny_mlp() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(8, 12),
        nn.ReLU(),
        nn.Linear(12, 12),
        nn.ReLU(),
        nn.Linear(12, 4),
    )


def _tiny_loader(seed: int = 0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(24, 8, generator=g)
    y = torch.randint(0, 4, (24,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


def test_compute_mask_sharing_disjoint_and_identical():
    m1 = SubnetworkMask(
        name="a",
        granularity="unit",
        masks={"l1": torch.tensor([True, True, False, False])},
    )
    m2 = SubnetworkMask(
        name="b",
        granularity="unit",
        masks={"l1": torch.tensor([False, False, True, True])},
    )
    full = m1 | m2

    res_disjoint = compute_mask_sharing({"a": m1, "b": m2}, full_mask=full)
    assert res_disjoint["mean_sharing"] == 0.0
    assert res_disjoint["remaining_vs_full"]["a"] == pytest.approx(0.5)

    res_same = compute_mask_sharing({"a": m1, "b": m1})
    assert res_same["mean_sharing"] == pytest.approx(1.0)


def test_evaluate_stability_and_half_mask_control():
    model = _tiny_mlp()
    orig_sd = copy.deepcopy(model.state_dict())
    loader = _tiny_loader()

    stab = evaluate_stability(
        lambda s: RandomMaskDiscoverer(density=0.5, granularity="unit", seed=s),
        model,
        loader,
        seeds=(0, 1, 2),
    )
    assert 0.0 <= stab["min_iou"] <= stab["mean_iou"] <= 1.0
    assert stab["std_iou"] >= 0.0

    mask = RandomMaskDiscoverer(density=0.5, granularity="unit", seed=0).discover(model, loader)
    hm = evaluate_half_mask_control(model, mask, loader, mode="retain")
    assert set(hm.keys()) == {"full", "first_half", "second_half"}
    # Original weights preserved
    for k, v in orig_sd.items():
        assert torch.equal(model.state_dict()[k], v)


def test_compute_confusion_delta_zero_row_safe():
    cm0 = torch.tensor(
        [
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 0.0],  # zero-count row
        ]
    )
    cm1 = torch.tensor(
        [
            [2.0, 8.0, 0.0],
            [1.0, 9.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    delta = compute_confusion_delta(cm0, cm1, removed_class=0)
    assert delta["target_recall_drop"] == pytest.approx(0.8)
    assert delta["off_target_leakage"] >= 0.0
    assert delta["frobenius_norm"] > 0.0
    assert all(torch.isfinite(torch.tensor(v)) for v in delta.values())


def test_untrained_model_baseline_does_not_mutate_model():
    model = _tiny_mlp()
    orig_sd = copy.deepcopy(model.state_dict())
    loader = _tiny_loader()

    baseline = UntrainedModelBaseline(
        RandomMaskDiscoverer(density=0.5, granularity="unit", seed=5),
        seed=99,
    )
    mask = baseline.discover(model, loader)
    assert mask.metadata["untrained_control"] is True
    assert mask.metadata["reinit_seed"] == 99
    for k, v in orig_sd.items():
        assert torch.equal(model.state_dict()[k], v)


def test_compositional_ablation_benchmark_six_splits():
    model = _tiny_mlp()

    class _FakeCompositionalDP:
        name = "synthetic_6split"

        def __init__(self) -> None:
            self._splits = {
                "base": SimpleNamespace(val=_tiny_loader(0)),
                "subtask_A": SimpleNamespace(val=_tiny_loader(1)),
                "subtask_B": SimpleNamespace(val=_tiny_loader(2)),
                "both_ooo": SimpleNamespace(val=_tiny_loader(3)),
                "ablate_A": SimpleNamespace(val=_tiny_loader(4)),
                "ablate_B": SimpleNamespace(val=_tiny_loader(5)),
            }

        def list_subtasks(self):
            return list(self._splits.keys())

        def get_subtask(self, name: str):
            return self._splits[name]

        def eval_matrix_spec(self):
            return {
                "subtask_A": ["base", "subtask_A", "subtask_B", "both_ooo", "ablate_A", "ablate_B"],
                "subtask_B": ["base", "subtask_A", "subtask_B", "both_ooo", "ablate_A", "ablate_B"],
            }

    dp = _FakeCompositionalDP()
    bench = CompositionalAblationBenchmark(modes=("retain", "zero_ablate"))
    discoverers = {
        "atlas": AtlasDiscoverer(atlas_epochs=1, top_cluster_fraction=0.5),
        "random": RandomMaskDiscoverer(density=0.5, granularity="unit", seed=0),
        "untrained": UntrainedModelBaseline(
            RandomMaskDiscoverer(density=0.5, granularity="unit", seed=0), seed=7
        ),
    }
    report = bench.run(model, dp, discoverers, model_arch="tiny_mlp")
    assert report.dataset_name == "synthetic_6split"
    # 3 discoverers * 6 algebra masks * 6 splits = 108 evaluation rows
    assert len(report.results) == 3 * 6 * 6
    summary = report.metadata["compositional_summary"]
    assert set(summary.keys()) == {"atlas", "random", "untrained"}
    for m_info in summary.values():
        assert "selectivity_A_vs_B" in m_info
        assert "mean_double_dissociation" in m_info
        assert m_info["peak_rss_mb"] > 0.0


@pytest.mark.skipif(not is_neurosurgeon_available(), reason="NeuroSurgeon not installed")
def test_neurosurgeon_multi_arg_forward_and_methods():
    class _TwoArgModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 4)

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return self.fc(a + b)

    two_arg = _TwoArgModel()
    wrapped = wrap_with_neurosurgeon(two_arg, target_layers=["fc"])
    a = torch.randn(4, 8)
    b = torch.randn(4, 8)
    out = wrapped(a, b)
    assert out.shape == (4, 4)

    # Also test hard_concrete & magnitude_pruning discoverers
    mlp = _tiny_mlp()
    loader = _tiny_loader()
    for method in ("hard_concrete", "magnitude_pruning"):
        disc = NeuroSurgeonDiscoverer(mask_method=method, epochs=1, lr=1e-2)
        m = disc.discover(mlp, loader)
        assert m.l0() >= 0 and m.max_l0() > 0
