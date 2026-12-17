"""SOTA protocol metrics (Lepori, Csordás, class removal), atom masks and calibration search."""

from __future__ import annotations

import random

import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from positronixlab.dataprovider.addmul_dataprovider import AddMulDataProvider
from positronixlab.dataprovider.class_removal_dataprovider import ClassRemovalDataProvider
from positronixlab.tasks import (
    ModularityBenchmark,
    SubnetworkEvalResult,
    SubnetworkMask,
    compose_masks,
    majority_rate,
    protocol_metrics,
    removed_atom_masks,
)
from positronixlab.tasks.benchmarks import atom_chance
from positronixlab.tasks.cluster_readout import _search_threshold


def _row(subtask: str, ret: dict[str, float], abl: dict[str, float]) -> SubnetworkEvalResult:
    return SubnetworkEvalResult(
        method="m", subtask=subtask, mask_name=subtask, granularity="unit", baseline_accuracy=1.0,
        retain_by_label=ret, zero_ablate_by_label=abl,
    )


def test_pair_metrics_lepori_clamped_and_csordas_layout() -> None:
    rows = [_row("add", {"add": 0.95, "mul": 0.30}, {"add": 0.05, "mul": 0.80})]
    proto = {"kind": "pair", "atoms": ["add", "mul"]}
    out = protocol_metrics(rows, proto, {"add": 1.0, "mul": 1.0}, {"add": 0.10, "mul": 0.20})
    # ablated: other 0.80 (above chance), target 0.05 clamped up to chance 0.10
    assert out["lepori_score"] == pytest.approx(0.80 - 0.10)
    assert out["subnet_diff"] == pytest.approx(0.95 - 0.30)
    assert out["lepori_valid_frac"] == 1.0
    assert (out["csordas_target_retain"], out["csordas_other_retain"]) == (0.95, 0.30)
    assert (out["csordas_target_ablate"], out["csordas_other_ablate"]) == (0.05, 0.80)


def test_pair_metrics_skip_composite_rows_and_invalid_subnetworks() -> None:
    rows = [
        _row("full", {"add": 0.9, "mul": 0.9}, {"add": 0.1, "mul": 0.1}),
        _row("mul", {"add": 0.5, "mul": 0.85}, {"add": 0.9, "mul": 0.4}),
    ]
    out = protocol_metrics(rows, {"kind": "pair", "atoms": ["add", "mul"]}, {}, {})
    assert out["lepori_valid_frac"] == 0.0  # 0.85 < 90%
    assert out["subnet_diff"] == pytest.approx(0.35)  # only the "mul" row counts


def test_class_removal_relative_drops() -> None:
    proto = {"kind": "class_removal", "removed": {"without_0": "class_0"}}
    base = {"class_0": 0.9, "class_1": 0.8, "class_2": 1.0}
    rows = [_row("without_0", {"class_0": 0.45, "class_1": 0.72, "class_2": 1.0}, {})]
    out = protocol_metrics(rows, proto, base, {})
    assert out["cr_target_drop"] == pytest.approx(0.5)
    assert out["cr_other_max_drop"] == pytest.approx(0.1)
    assert out["cr_drop_ratio"] == pytest.approx(0.2)


def _u(name: str, bits: list[int]) -> SubnetworkMask:
    return SubnetworkMask(name=name, granularity="unit", masks={"0": torch.tensor(bits)})


def test_compose_and_removed_atom_masks() -> None:
    atoms = {"class_0": _u("c0", [1, 0, 0, 0]), "class_1": _u("c1", [0, 1, 1, 0]), "class_2": _u("c2", [0, 0, 1, 1])}
    comp = compose_masks(atoms, {"all": ("class_0", "class_1", "class_2"), "without_0": ("class_1", "class_2")})
    assert comp["all"].masks["0"].tolist() == [True, True, True, True]
    assert comp["without_0"].masks["0"].tolist() == [False, True, True, True]
    derived = removed_atom_masks(comp, {"without_0": "class_0"})
    assert derived["class_0"].masks["0"].tolist() == [True, False, False, False]


@pytest.mark.parametrize("seed", range(20))
def test_binary_search_equals_linear_walk_on_monotone_accuracy(seed: int) -> None:
    rng = random.Random(seed)
    n = rng.randint(1, 40)
    cands = sorted((rng.random() for _ in range(n)), reverse=True)
    # accuracy rises as the threshold falls (more clusters kept)
    acc = dict(zip(cands, sorted(rng.random() for _ in range(n)), strict=True))
    target = rng.random()
    linear = next((i for i, t in enumerate(cands) if acc[t] >= target), n - 1)
    pick, mask, evals, reached = _search_threshold(
        lambda t: _u(f"{t}", [1]), lambda m: acc[float(m.name)], cands, target
    )
    assert pick == linear
    assert reached == any(acc[t] >= target for t in cands)
    assert evals <= max(2, n.bit_length() + 2)


def test_majority_rate_rows_and_classes() -> None:
    y = torch.tensor([[1, 2], [1, 2], [0, 3], [1, 2]])
    assert majority_rate([(torch.zeros(4, 1), y)]) == pytest.approx(0.75)
    assert majority_rate([(torch.zeros(3, 1), torch.tensor([2, 2, 1]))]) == pytest.approx(2 / 3)


def test_provider_protocols() -> None:
    proto = AddMulDataProvider(n_digits=1, n_train=16, n_val=8, n_test=8, batch_size=8, seed=0).subtask_protocol()
    assert proto.kind == "pair" and proto.atom_names == ["add", "mul"]
    assert proto.composites == {"full": ("add", "mul")}

    x, y = torch.randn(30, 2), torch.arange(30) % 3
    cr = ClassRemovalDataProvider(TensorDataset(x, y), TensorDataset(x, y), TensorDataset(x, y), num_classes=3, batch_size=4)
    p = cr.subtask_protocol()
    assert p.kind == "class_removal" and p.atom_names == ["class_0", "class_1", "class_2"]
    assert p.composites["without_1"] == ("class_0", "class_2")
    assert p.removed["without_2"] == "class_2"
    assert "class_0" not in cr.list_subtasks()  # no baseline mask trained per class
    test_y = torch.cat([b[1] for b in p.atoms["class_1"].test_loader()])
    assert test_y.tolist() == [1] * 10


def test_compare_methods_scores_every_mask_on_every_atom() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 2)).eval()
    x = torch.randn(16, 2)
    loaders = {"a": [(x, torch.zeros(16, dtype=torch.long))], "b": [(x, torch.ones(16, dtype=torch.long))]}
    full = {"full": [(torch.cat([x, x]), torch.cat([torch.zeros(16), torch.ones(16)]).long())]}
    atoms = {"a": _u("a", [1, 1, 0, 0]), "b": _u("b", [0, 0, 1, 1])}
    masks = {"atlas": {**atoms, **compose_masks(atoms, {"full": ("a", "b")})}}
    report = ModularityBenchmark(mask_policy="both", primary_policy="single").compare_methods(
        model, masks, full, label_loaders=loaders, protocol={"kind": "pair", "atoms": ["a", "b"]}
    )
    rows = {(r.subtask, r.mask_policy): r for r in report.results}
    assert set(rows[("a", "single")].retain_by_label) == {"a", "b"}
    assert set(rows[("a", "single")].off_target_zero_ablate) == {"b"}
    assert rows[("full", "single")].off_target_zero_ablate == {}
    assert set(rows[("full", "single")].retain_by_label) == {"a", "b"}
    assert report.chance == {"full": 0.5, "a": 1.0, "b": 1.0}
    summary = report.summary_metrics()
    assert "atlas_lepori_score" in summary and "atlas_split_lepori_score" in summary
    assert summary["atlas_atom_iou"] == 0.0


def test_class_removal_atoms_get_the_lepori_score() -> None:
    """Class masks (atoms) are scored like a pair protocol: ablate class c's mask, others vs c."""
    proto = {"kind": "class_removal", "atoms": ["class_0", "class_1"], "removed": {}}
    rows = [_row("class_0", {"class_0": 0.95, "class_1": 0.5}, {"class_0": 0.1, "class_1": 0.9})]
    out = protocol_metrics(rows, proto, {}, {})
    assert out["lepori_score"] == pytest.approx(0.9 - 0.1)
    assert "cr_target_drop" not in out


def test_class_removal_atom_chance_is_the_pooled_task_rate() -> None:
    """A class split holds one class (own majority rate 1.0, which would clamp every Lepori
    score to 0); class_removal atoms take the whole task's rate, pair atoms keep their own."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 3)).eval()
    x = torch.randn(30, 2)
    loaders = {f"class_{c}": [(x[: 10 * (c + 1)], torch.full((10 * (c + 1),), c))] for c in range(2)}
    assert atom_chance(loaders, "class_removal") == {"class_0": pytest.approx(2 / 3), "class_1": pytest.approx(2 / 3)}
    assert atom_chance(loaders, "pair") == {}

    atoms = {"class_0": _u("c0", [1, 1, 0, 0]), "class_1": _u("c1", [0, 0, 1, 1])}
    full = {"all": [(x, torch.cat([torch.zeros(10), torch.ones(20)]).long())]}
    report = ModularityBenchmark(mask_policy="single").compare_methods(
        model, {"atlas": atoms}, full, label_loaders=loaders,
        protocol={"kind": "class_removal", "atoms": ["class_0", "class_1"], "removed": {}},
    )
    assert report.chance["class_0"] == pytest.approx(2 / 3)
    assert report.chance["all"] == pytest.approx(2 / 3)  # composites keep their own split's rate
