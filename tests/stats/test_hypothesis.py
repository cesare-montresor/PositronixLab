from __future__ import annotations

import math

import torch
import torch.nn as nn

from positronixlab.baselines import DataProviderLoader
from positronixlab.stats import (
    mean_std_ci95,
    paired_cohens_d,
    paired_ttest_p,
    pearson_r,
)
from positronixlab.tasks import (
    AtlasDiscoverer,
    SubnetworkMask,
    pairwise_mask_stability_iou,
)


def test_hypothesis_stats_helpers():
    m, s, ci = mean_std_ci95([1.0, 2.0, 3.0, 4.0])
    assert m is not None and math.isclose(m, 2.5)
    assert s > 0.0 and ci > 0.0
    assert mean_std_ci95([]) == (None, 0.0, 0.0)
    assert mean_std_ci95([5.0]) == (5.0, 0.0, 0.0)

    p = paired_ttest_p([1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0])
    assert p is not None and p == 0.0
    p_same = paired_ttest_p([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert p_same is not None and math.isclose(p_same, 1.0)

    d = paired_cohens_d([2.0, 4.0, 6.0, 8.0], [1.0, 2.0, 3.0, 4.0])
    assert d is not None and d > 0.0

    r = pearson_r([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])
    assert r is not None and math.isclose(r, 1.0, rel_tol=1e-6)
    assert pearson_r([1.0, 2.0], [1.0, 2.0]) is None


def test_pairwise_mask_stability_iou():
    m1 = SubnetworkMask(name="s1", masks={"fc1": torch.tensor([1.0, 1.0, 0.0, 0.0])}, granularity="unit")
    m2 = SubnetworkMask(name="s2", masks={"fc1": torch.tensor([1.0, 1.0, 0.0, 0.0])}, granularity="unit")
    m3 = SubnetworkMask(name="s3", masks={"fc1": torch.tensor([0.0, 1.0, 1.0, 0.0])}, granularity="unit")

    assert pairwise_mask_stability_iou([{"add": m1}]) is None
    assert pairwise_mask_stability_iou([{"add": m1}, {"add": m2}]) == 1.0
    iou = pairwise_mask_stability_iou([{"add": m1}, {"add": m3}])
    assert iou is not None and math.isclose(iou, 1.0 / 3.0, rel_tol=1e-5)


def test_atlas_discoverer_calibrate_masks_for_retention():
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2))
    clusters = {"0": torch.tensor([0, 0, 1, 1, 2, 2]), "2": torch.tensor([0, 1])}
    raw = SubnetworkMask(
        name="sub",
        masks={"0": torch.ones(6), "2": torch.ones(2)},
        scores={"0": torch.tensor([3.0, 2.5, 1.5, 1.0, 0.2, 0.1]), "2": torch.tensor([1.0, 0.5])},
        granularity="unit",
    )
    discoverer = AtlasDiscoverer(top_cluster_fraction=0.5)
    loaders: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {"sub": [(torch.randn(4, 4), torch.zeros(4, dtype=torch.long))]}

    # Fake eval_fn that always returns 1.0 -> should pick the sparsest candidate fraction
    calibrated, fracs = discoverer.calibrate_masks_for_retention(
        model,
        clusters,
        {"sub": raw},
        loaders,
        lambda _m, _l: 1.0,
        target_retention_ratio=0.95,
        candidate_fractions=(0.35, 0.70, 1.0),
        exclude_output_layer=True,
    )
    assert fracs == [0.35]
    assert "2" not in calibrated["sub"].masks
    assert calibrated["sub"].metadata["calibrated_top_cluster_fraction"] == 0.35


def test_dataprovider_loader_supports_digits_target_mode():
    dp_am = DataProviderLoader.create(
        "csordas:add_mul",
        n_digits=1,
        n_train=32,
        n_val=16,
        n_test=16,
        target_mode="digits",
        batch_size=16,
    )
    assert getattr(dp_am, "target_mode", None) == "digits"

    dp_ta = DataProviderLoader.create(
        "csordas:tuple_arithmetic",
        n_digits=1,
        n_tuples=2,
        n_train=32,
        n_val=16,
        n_test=16,
        target_mode="digits",
        batch_size=16,
    )
    assert getattr(dp_ta, "target_mode", None) == "digits"
