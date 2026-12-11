import math

import pytest
import torch
import torch.nn as nn

from positronixlab.tasks.cluster_readout import (
    ClusterActivationCounts,
    cluster_activity,
    count_cluster_activity,
)


def _counts(counts, n_samples, labels=("a", "b")):
    counts = torch.tensor(counts)
    k = counts.shape[0]
    return ClusterActivationCounts(
        label_names=list(labels),
        n_samples=torch.tensor(n_samples),
        counts={"l": counts},
        cluster_ids={"l": torch.arange(k)},
        unit_labels={"l": torch.tensor([u for i in range(k) for u in (i, i)] + [-1])},
    )


def test_cluster_activity_any_unit_and_noise_excluded():
    active = torch.tensor(
        [[True, False, False, False, True], [False, False, True, False, False]]
    )
    labels = torch.tensor([0, 0, 1, 1, -1])
    ids, act = cluster_activity(active, labels)
    assert ids.tolist() == [0, 1]
    assert act.tolist() == [[True, False], [False, True]]  # unit 4 (noise) ignored


def test_cluster_activity_fraction_threshold():
    active = torch.tensor([[True, False, False, True, True, True]])
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    assert cluster_activity(active, labels)[1].tolist() == [[True, True]]
    assert cluster_activity(active, labels, 0.5)[1].tolist() == [[False, True]]
    assert cluster_activity(active, labels, 1.0)[1].tolist() == [[False, True]]


def test_share_rate_specialization():
    # cluster 0 only on a, cluster 1 on both equally, cluster 2 never fires
    c = _counts([[10, 0], [5, 5], [0, 0]], [10, 10])
    assert c.share("l")[0].tolist() == [1.0, 0.0]
    assert c.rate("l")[1].tolist() == [0.5, 0.5]
    s = c.specialization("l")
    assert s[0] == pytest.approx(1 - math.exp(-math.log(2)))  # 0.5 for two labels
    assert s[1] == pytest.approx(0.0)
    assert s[2] == 0.0
    assert c.supervised_modularity() == pytest.approx(
        0.25
    )  # mean over fired clusters only


def test_readouts_select_clusters_and_map_to_units():
    # K0 add-only, K1 shared, K2 mul-only (the example from the design discussion)
    c = _counts([[9, 1], [8, 7], [0, 9]], [10, 10])
    assert c.cluster_selection("rate", 0.5)["a"]["l"].tolist() == [True, True, False]
    assert c.cluster_selection("share", 0.6)["a"]["l"].tolist() == [True, False, False]
    mask = c.readout("rate", 0.5)["a"]
    # unit_labels = [0,0,1,1,2,2,-1]: noise unit never selected
    assert mask.masks["l"].tolist() == [True, True, True, True, False, False, False]
    assert mask.metadata["readout_mode"] == "rate"


def test_split_of_rate_masks_equals_cluster_level_exclusivity():
    from positronixlab.tasks.masks import exclusive_masks

    c = _counts([[9, 1], [8, 7], [0, 9]], [10, 10])
    excl = exclusive_masks(c.readout("rate", 0.5))
    assert excl["a"].masks["l"].tolist() == [True, True, False, False, False, False, False]
    assert excl["b"].masks["l"].tolist() == [False, False, False, False, True, True, False]


def test_calibration_picks_sparsest_threshold_meeting_retention():
    from positronixlab.tasks.cluster_readout import calibrate_readout_for_retention

    model = nn.Sequential(nn.Linear(2, 7))
    c = _counts([[9, 1], [8, 7], [0, 9]], [10, 10])
    c.counts = {"0": c.counts["l"]}
    c.cluster_ids = {"0": c.cluster_ids["l"]}
    c.unit_labels = {"0": c.unit_labels["l"]}

    def eval_fn(m, _loader):
        # "accuracy" = share of output units of the add cluster pair (0..3) left unsilenced
        with torch.no_grad():
            out = m(torch.ones(1, 2))[0]
        return float((out[:4] != 0).float().mean())

    torch.manual_seed(0)
    masks, chosen = calibrate_readout_for_retention(
        c, model, {"a": [None], "b": [None]}, eval_fn, mode="rate", target_retention_ratio=1.0
    )
    assert chosen["a"] == pytest.approx(0.8)  # K0 and K1 needed; 0.85 keeps only K0
    assert masks["a"].metadata["calibrated_readout_threshold"] == pytest.approx(0.8)
    assert masks["a"].metadata["calibration_reached"] is True


def test_calibration_falls_back_to_the_whole_layer_when_noise_carries_accuracy():
    """Unit 6 is noise (never in a readout); if accuracy needs it, the target is unreachable
    with clusters only and the label gets the whole layer instead of the densest readout."""
    from positronixlab.tasks.cluster_readout import calibrate_readout_for_retention

    model = nn.Sequential(nn.Linear(2, 7))
    c = _counts([[9, 1], [8, 7], [0, 9]], [10, 10])
    c.counts = {"0": c.counts["l"]}
    c.cluster_ids = {"0": c.cluster_ids["l"]}
    c.unit_labels = {"0": c.unit_labels["l"]}

    def eval_fn(m, _loader):  # "accuracy" = output unit 6 (the noise unit) not silenced
        with torch.no_grad():
            return float(m(torch.ones(1, 2))[0, 6] != 0)

    torch.manual_seed(0)
    masks, _ = calibrate_readout_for_retention(
        c, model, {"a": [None], "b": [None]}, eval_fn, mode="rate", target_retention_ratio=0.95
    )
    assert masks["a"].masks["0"].all() and masks["a"].metadata["calibration_reached"] is False
    assert masks["a"].metadata["calibration_fallback"] == "full_layer"
    kept, _ = calibrate_readout_for_retention(
        c, model, {"a": [None], "b": [None]}, eval_fn, mode="rate", target_retention_ratio=0.95,
        full_layer_fallback=False,
    )
    assert not kept["a"].masks["0"][6]  # the earlier rule: densest readout, noise left out


def test_count_pass_on_tiny_model():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2))
    layer = "1"
    clusters = {layer: torch.tensor([0, 0, 1, 1, 2, -1])}
    loaders = {"a": [torch.randn(8, 4), torch.randn(8, 4)], "b": [torch.randn(5, 4)]}

    def always(act):
        return torch.ones_like(act, dtype=torch.bool)

    out = count_cluster_activity(
        model, clusters, loaders, active_fn=always, keep_patterns=True
    )
    assert out.n_samples.tolist() == [16, 5]
    assert out.counts[layer].tolist() == [[16, 5]] * 3
    assert out.patterns["a"][layer].shape == (16, 3)
    assert out.unit_counts[layer].tolist() == [[16, 5]] * 6
    assert out.unit_rate(layer).tolist() == [[1.0, 1.0]] * 6
