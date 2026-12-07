import pytest
import torch

from positronixlab.spacemath import cluster_scores, cluster_values
from positronixlab.tasks.cluster_readout import cluster_activity


def test_active_fraction_sign_matches_readout_rule():
    torch.manual_seed(0)
    scores = torch.rand(64, 12) * 2 - 1
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, -1])
    for frac in (0.0, 0.25, 0.5, 1.0):
        ids, values = cluster_values(scores, labels, "active_fraction", active_fraction=frac)
        ref_ids, active = cluster_activity(scores > 0, labels, frac)
        assert ids.tolist() == ref_ids.tolist() == [0, 1, 2]
        assert torch.equal(values > 0, active)
        assert values.abs().max() <= 1.0


def test_reducers_on_a_known_case():
    scores = torch.tensor([[1.0, -1.0, 0.5, 0.5]])
    labels = torch.tensor([0, 0, 1, 1])
    assert cluster_values(scores, labels, "mean")[1].tolist() == [[0.0, 0.5]]
    assert cluster_values(scores, labels, "energy")[1].tolist() == [[0.5, 0.5]]
    assert cluster_values(scores, labels, "max")[1].tolist() == [[1.0, 0.5]]


def test_noise_units_are_ignored():
    scores = torch.tensor([[1.0, 1.0, -1.0]])
    ids, values = cluster_values(scores, torch.tensor([0, 0, -1]), "mean")
    assert ids.tolist() == [0] and values.tolist() == [[1.0]]


def test_energy_needs_a_scorer():
    s = {"a": torch.rand(4, 6)}
    lab = {"a": torch.tensor([0, 0, 1, 1, 2, 2])}
    with pytest.raises(ValueError, match="not signed"):
        cluster_scores(s, lab, reduce="energy")
    out = cluster_scores(s, lab, reduce="energy", scoring="top_k", scoring_kwargs={"active_q": 0.5})
    assert out.scores.shape == (4, 3)


def test_layer_scope_scores_each_layer_separately():
    # Layer "b" is ten times louder: with a model-wide top-1 it wins every sample,
    # with per-layer scoring each layer has its own on-cluster.
    a = torch.tensor([[1.0, 1.0, 0.2, 0.2]])
    b = torch.tensor([[10.0, 10.0, 2.0, 2.0]])
    lab = {"a": torch.tensor([0, 0, 1, 1]), "b": torch.tensor([0, 0, 1, 1])}
    kw = {"top_k_factor": 0.0, "top_k_min": "one"}
    per_layer = cluster_scores({"a": a, "b": b}, lab, reduce="energy", scoring="top_k", scope="layer", scoring_kwargs=kw)
    per_model = cluster_scores({"a": a, "b": b}, lab, reduce="energy", scoring="top_k", scope="model", scoring_kwargs=kw)
    assert per_layer.columns() == [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
    assert (per_layer.scores > 0).tolist() == [[True, False, True, False]]
    assert (per_model.scores > 0).tolist() == [[False, False, True, False]]


def test_layers_must_share_the_batch():
    with pytest.raises(ValueError, match="batch"):
        cluster_scores(
            {"a": torch.rand(4, 2), "b": torch.rand(5, 2)},
            {"a": torch.tensor([0, 1]), "b": torch.tensor([0, 1])},
            reduce="mean",
        )
