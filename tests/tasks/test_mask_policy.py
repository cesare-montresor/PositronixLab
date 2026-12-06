"""Split mask policy: retain the task mask, ablate only its exclusive part (every method)."""

import torch
import torch.nn as nn

from positronixlab.tasks import ModularityBenchmark, SubnetworkMask, exclusive_masks


def _unit(name, bits, layer="0"):
    return SubnetworkMask(name=name, granularity="unit", masks={layer: torch.tensor(bits)})


def test_exclusive_masks_removes_shared_and_keeps_layers_others_lack():
    a = SubnetworkMask(name="a", granularity="unit", masks={"0": torch.tensor([1, 1, 0]), "2": torch.tensor([1, 0])})
    b = _unit("b", [0, 1, 1])
    out = exclusive_masks({"a": a, "b": b})
    assert out["a"].masks["0"].tolist() == [True, False, False]
    assert out["a"].masks["2"].tolist() == [True, False]  # b has no layer "2"
    assert out["b"].masks["0"].tolist() == [False, False, True]


def test_split_policy_ablates_exclusive_part_and_reports_both():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 3))
    masks = {"m": {"a": _unit("a", [1, 1, 0]), "b": _unit("b", [0, 1, 1])}}
    seen = []

    def eval_fn(m, loader):
        seen.append(int((m[0].weight.abs().sum(dim=1) > 0).sum()))
        return 1.0

    loaders = {"a": [None], "b": [None]}
    report = ModularityBenchmark(eval_fn=eval_fn, mask_policy="both").compare_methods(model, masks, loaders)
    rows = {(r.subtask, r.mask_policy): r for r in report.results}
    assert rows[("a", "split")].active_units == 2
    assert rows[("a", "split")].ablate_active_units == 1
    assert rows[("a", "single")].ablate_active_units == 2
    summary = report.summary_metrics()
    assert "m_selectivity" in summary and "m_single_selectivity" in summary
    assert report.metadata["mask_policy"] == "both"
