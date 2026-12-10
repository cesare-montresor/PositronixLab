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
    ModularityBenchmark,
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
                "base": SimpleNamespace(train=_tiny_loader(0), test=_tiny_loader(10)),
                "subtask_A": SimpleNamespace(train=_tiny_loader(1), test=_tiny_loader(11)),
                "subtask_B": SimpleNamespace(train=_tiny_loader(2), test=_tiny_loader(12)),
                "both_ooo": SimpleNamespace(train=_tiny_loader(3), test=_tiny_loader(13)),
                "ablate_A": SimpleNamespace(train=_tiny_loader(4), test=_tiny_loader(14)),
                "ablate_B": SimpleNamespace(train=_tiny_loader(5), test=_tiny_loader(15)),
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
    assert report.metadata["discover_split"] == "train"
    assert report.metadata["eval_split"] == "test"
    summary = report.metadata["compositional_summary"]
    assert set(summary.keys()) == {"atlas", "random", "untrained"}
    # Lepori Random_Configs: untrained-control masks are scored on the untrained model
    assert summary["untrained"]["evaluated_on_untrained_model"] is True
    assert summary["atlas"]["evaluated_on_untrained_model"] is False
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


def test_compositional_benchmark_on_real_cvr_provider():
    """Real providers expose ``*_loader()`` methods, not ``.val`` attributes (regression)."""
    from positronixlab.dataprovider.cvr_oddoneout_dataprovider import CVROddOneOutDataProvider

    class _OOOScorer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(3 * 8 * 8, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 4, 3, 8, 8) -> (B, 4)
            return self.fc(x.flatten(start_dim=2)).squeeze(-1)

    dp = CVROddOneOutDataProvider(n_train=16, n_val=8, n_test=8, image_size=8, batch_size=8, num_workers=0)
    bench = CompositionalAblationBenchmark(modes=("retain", "zero_ablate"))
    report = bench.run(_OOOScorer(), dp, {"random": RandomMaskDiscoverer(density=0.5, seed=0)})
    summary = report.metadata["compositional_summary"]["random"]
    assert summary["chance_level"] == pytest.approx(0.25)
    assert len(report.results) == 6 * len(dp.list_subtasks())


def test_complement_sampled_over_half_coverage_is_recorded_not_raised():
    model = _tiny_mlp()
    full = SubnetworkMask(
        name="full",
        granularity="unit",
        masks={"0": torch.ones(12, dtype=torch.bool)},
    )
    bench = ModularityBenchmark(modes=("retain", "complement_sampled"))
    res = bench.evaluate_mask(model, full, _tiny_loader(0), method="m", subtask="s")
    assert res.complement_sampled_accuracy is None
    assert "complement_sampled" in res.metadata["mode_errors"]
    assert res.retain_accuracy is not None


def test_csordas_max_steps_cycles_loader():
    from positronixlab.baselines.csordas.discoverer import CsordasGumbelDiscoverer

    loader = _tiny_loader(0)  # 3 batches per epoch
    disc = CsordasGumbelDiscoverer(max_steps=7, epochs=1, seed=0)
    disc.discover(_tiny_mlp(), loader)
    assert disc.last_stats["steps_run"] == 7
    assert disc.last_stats["epochs_run"] == 3
    with pytest.raises(ValueError):
        CsordasGumbelDiscoverer(max_steps=0)


def test_sampled_controls_match_the_ablated_set_and_are_summarised(monkeypatch):
    """Random controls zero as many units as the ablation removes (the split part, not the
    whole mask), and the summary reports them next to each method's own retention."""
    import positronixlab.tasks.benchmarks as bm

    seen: dict[str, int] = {}
    real_applier = bm.MaskApplier

    class _Spy(real_applier):  # type: ignore[misc, valid-type]
        def __init__(self, model, mask, mode="retain", **kw):
            seen[mode] = int(mask.masks["0"].sum())
            super().__init__(model, mask, mode=mode, **kw)

    monkeypatch.setattr(bm, "MaskApplier", _Spy)
    model = _tiny_mlp()
    keep = torch.zeros(12, dtype=torch.bool)
    keep[:6] = True
    part = torch.zeros(12, dtype=torch.bool)
    part[:2] = True
    mask = SubnetworkMask(name="m", granularity="unit", masks={"0": keep})
    ablate = SubnetworkMask(name="m_x", granularity="unit", masks={"0": part})
    bench = ModularityBenchmark(modes=("retain", "zero_ablate", "randomly_sampled", "complement_sampled"))
    res = bench.evaluate_mask(model, mask, _tiny_loader(0), method="atlas", subtask="s", ablate_mask=ablate)
    assert seen == {"retain": 6, "zero_ablate": 2, "randomly_sampled": 2, "complement_sampled": 2}
    assert res.randomly_sampled_accuracy is not None and res.complement_sampled_accuracy is not None

    # one mask over half its layer: no complement control, recorded as not run
    full = SubnetworkMask(name="f", granularity="unit", masks={"0": torch.ones(12, dtype=torch.bool)})
    res_full = bench.evaluate_mask(model, full, _tiny_loader(0), method="atlas", subtask="t")
    report = bm.BenchmarkReport(dataset_name="d", model_arch="mlp", baselines={"s": 1.0}, results=[res, res_full])
    summary = report.summary_metrics()
    assert summary["atlas_complement_sampled_run_frac"] == pytest.approx(0.5)
    assert summary["atlas_ablate_vs_random"] == pytest.approx(
        ((res.randomly_sampled_accuracy - res.zero_ablate_accuracy)
         + (res_full.randomly_sampled_accuracy - res_full.zero_ablate_accuracy)) / 2
    )
    ratios = [r.retain_accuracy / r.baseline_accuracy for r in (res, res_full) if r.baseline_accuracy > 0]
    assert summary["atlas_retention_ratio"] == pytest.approx(sum(ratios) / len(ratios))
