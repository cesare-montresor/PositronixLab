"""Edge readout (positronixlab.tasks.edge_masks): gates, candidates, calibration, reports."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn

from positronixlab.tasks import (
    SubnetworkMask,
    collect_edge_activity,
    edge_readout,
    prune_mask_to_retention,
    removal_report,
)
from positronixlab.tasks.edge_masks import edge_gates, subnet_candidates


def _setup() -> tuple[nn.Module, dict[str, list[tuple[torch.Tensor, torch.Tensor]]]]:
    """Two labels on disjoint input pairs; the identity-like model routes each pair to its own
    hidden units and output."""
    torch.manual_seed(0)
    first, last = nn.Linear(4, 4), nn.Linear(4, 2)
    with torch.no_grad():
        first.weight.copy_(torch.eye(4))
        first.bias.zero_()
        last.weight.copy_(torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]))
        last.bias.zero_()
    model = nn.Sequential(first, nn.ReLU(), last)
    xa = torch.zeros(64, 4)
    xa[:, :2] = torch.rand(64, 2) + 0.5
    xb = torch.zeros(64, 4)
    xb[:, 2:] = torch.rand(64, 2) + 0.5
    loaders = {"a": [(xa, torch.zeros(64, dtype=torch.long))], "b": [(xb, torch.ones(64, dtype=torch.long))]}
    return model, loaders


def _acc(model: nn.Module, loader: Iterable[Any]) -> float:
    with torch.no_grad():
        accs = [float((model(x).argmax(1) == y).float().mean()) for x, y in loader]
    return sum(accs) / len(accs)


def test_unit_gates_keep_each_labels_own_path():
    model, loaders = _setup()
    masks = edge_readout(model, loaders, _acc, target_retention_ratio=1.0)
    assert set(masks) == {"a", "b"}
    a = masks["a"].masks
    assert set(a) == {"0", "2"}  # the output layer is masked too
    assert not a["0"][:, 2:].any()  # label a never needs b's inputs
    assert a["2"][0].any() and masks["a"].metadata["calibration_reached"]
    rep = removal_report(masks["a"], model)
    assert rep["layers"]["0"]["inputs_removed"] >= 2
    assert 0.0 < rep["weights_removed_frac"] < 1.0


def test_hybrid_alpha_zero_is_unit_and_clusters_average():
    model, loaders = _setup()
    act = collect_edge_activity(model, loaders)
    clusters = {"0": torch.tensor([0, 0, 1, 1])}
    unit = edge_gates(act, "a")
    hyb0 = edge_gates(act, "a", clusters_by_layer=clusters, gate="hybrid", alpha=0.0)
    hyb1 = edge_gates(act, "a", clusters_by_layer=clusters, gate="hybrid", alpha=1.0)
    torch.testing.assert_close(unit["0"][1], hyb0["0"][1])
    out_gate = hyb1["0"][1]  # layer 0's output units, gated by their cluster's mean lift
    assert torch.allclose(out_gate[0], out_gate[1]) and torch.allclose(out_gate[2], out_gate[3])
    cand = subnet_candidates(act, "a", clusters, tau=1.0)
    assert cand["0"][:2].any() and not cand["0"][2:].any()


def test_prune_mask_to_retention_stays_inside_the_mask():
    model, loaders = _setup()
    full = {"0": torch.ones(4, 4, dtype=torch.bool), "2": torch.ones(2, 4, dtype=torch.bool)}
    scores = {"0": torch.rand(4, 4), "2": torch.rand(2, 4)}
    scores["0"][:2, :2] += 10.0  # label a's path scores highest
    scores["2"][0, :2] += 10.0
    m = SubnetworkMask(name="base", granularity="weight", masks=full, scores=scores)
    pruned = prune_mask_to_retention(model, m, loaders["a"], _acc, 1.0)
    assert pruned.metadata["retention_pruned"]
    kept = pruned.masks["0"]
    assert 0 < int(kept.sum()) < 16 and not kept[2:].any() and not kept[:, 2:].any()  # inside a's top-scored path


def test_calibrate_warm_start_matches_cold_with_fewer_evals():
    from positronixlab.tasks.edge_masks import calibrate_edge_mask

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 8))
    with torch.no_grad():
        for m in model:
            if isinstance(m, nn.Linear):
                m.weight.copy_(torch.rand_like(m.weight) + 0.1)
    rank = {"0": model[0].weight.detach().clone(), "2": model[2].weight.detach().clone()}
    total = {k: float(r.sum()) for k, r in rank.items()}

    def eval_fn(mdl: nn.Module, _loader: object) -> float:  # "accuracy" = weight mass kept, worst layer
        return min(float(mdl[0].weight.sum()) / total["0"], float(mdl[2].weight.sum()) / total["2"])

    cold, frac, ok = calibrate_edge_mask(model, rank, [None], eval_fn, 0.6, name="cold")
    warm, wfrac, wok = calibrate_edge_mask(model, rank, [None], eval_fn, 0.6, name="warm", start=frac)
    assert ok and wok and wfrac == frac
    assert warm.metadata["calibration_evals"] < cold.metadata["calibration_evals"]
    far, ffrac, fok = calibrate_edge_mask(model, rank, [None], eval_fn, 0.6, name="far", start={"0": 0.01, "2": 1.0})
    assert fok
    with torch.no_grad():
        from positronixlab.tasks.masks import MaskApplier

        with MaskApplier(model, far, mode="retain"):
            assert eval_fn(model, None) >= 0.6
    _, _, bad = calibrate_edge_mask(model, rank, [None], eval_fn, 1.01, name="never", start=frac)
    assert not bad


def test_grow_mask_to_retention_adds_back_only_where_needed():
    from positronixlab.tasks import MaskApplier, grow_mask_to_retention

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 8))
    with torch.no_grad():
        for m in model:
            if isinstance(m, nn.Linear):
                m.weight.copy_(torch.rand_like(m.weight) + 0.1)
    total = float(model[0].weight.sum())

    def eval_fn(mdl: nn.Module, _loader: object) -> float:  # "accuracy" = layer 0's weight mass kept
        return float(mdl[0].weight.sum()) / total

    half = {"0": torch.zeros(64, 32, dtype=torch.bool), "2": torch.zeros(8, 64, dtype=torch.bool)}
    half["0"][:, :16] = True
    half["2"][:, :32] = True
    scores = {k: torch.rand(v.shape) for k, v in half.items()}
    m = SubnetworkMask(name="half", granularity="weight", masks=half, scores=scores)
    grow = {"0": model[0].weight.detach().clone(), "2": model[2].weight.detach().clone()}
    g = grow_mask_to_retention(model, m, grow, [None], eval_fn, 0.8)
    assert g.metadata["retention_grow_reached"]
    assert g.metadata["retention_grow_fractions"]["2"] == 0.0  # layer 2 never mattered
    assert torch.equal(g.masks["2"], half["2"])
    assert bool((g.masks["0"] & half["0"]).eq(half["0"]).all())  # the original weights stay
    assert 0.0 < g.metadata["retention_grow_fractions"]["0"] < 1.0
    with MaskApplier(model, g, mode="retain"):
        assert eval_fn(model, None) >= 0.8
    added = g.masks["0"] & ~half["0"]
    assert float(g.scores["0"][half["0"]].min()) > float(g.scores["0"][added].max())  # pruned first
    same = grow_mask_to_retention(model, g, grow, [None], eval_fn, 0.8)
    assert same.metadata["retention_grown"] == 0.0
