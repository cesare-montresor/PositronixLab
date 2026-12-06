import torch

from positronixlab.tasks.cluster_readout import ClusterActivationCounts, top_k_active_fn
from positronixlab.tasks.coactivation import coactivation_affinity, mask_set_iou, participation_coefficient


def _two_modules(n: int = 400) -> torch.Tensor:
    """Units 0-3 fire together, units 4-7 fire together, unit 8 joins either module."""
    g = torch.Generator().manual_seed(0)
    which = torch.rand(n, generator=g) < 0.5
    a = torch.zeros(n, 9, dtype=torch.bool)
    a[which, 0:4] = True
    a[~which, 4:8] = True
    a[:, 8] = True
    return a


def test_affinity_and_participation_find_hub():
    a = _two_modules().float()
    aff = coactivation_affinity((a.T @ a).long(), a.shape[0])
    assert torch.allclose(aff.diagonal(), torch.zeros(9))
    assert aff[0, 1] > 0.99 and aff[0, 4] == 0.0
    # unit 8 fires always: zero variance -> no affinity, NaN participation
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, -1])
    p = participation_coefficient(aff, labels)
    assert torch.allclose(p[:8], torch.zeros(8), atol=1e-6) and torch.isnan(p[8])
    # a unit correlated with both modules is a hub
    aff2 = aff.clone()
    aff2[0, 4:8] = 0.9
    aff2[4:8, 0] = 0.9
    p2 = participation_coefficient(aff2, labels)
    assert p2[0] > 0.4


def test_top_k_active_fn_and_mask_iou():
    x = torch.tensor([[3.0, 2.0, 1.0, 0.0], [0.0, 0.0, 5.0, 0.0]])
    on = top_k_active_fn(2)(x)
    assert on[0].tolist() == [True, True, False, False]
    assert on[1].tolist() == [False, False, True, False]  # silent ReLU units never on
    counts = ClusterActivationCounts(
        label_names=["a", "b"],
        n_samples=torch.tensor([10, 10]),
        counts={"l": torch.tensor([[9, 1], [5, 5]])},
        cluster_ids={"l": torch.tensor([0, 1])},
        unit_labels={"l": torch.tensor([0, 0, 1, 1])},
    )
    m = counts.readout("rate", 0.5)
    assert mask_set_iou(m, m) == 1.0
    lift = counts.lift("l")
    assert abs(float(lift[0, 0]) - 1.8) < 1e-9 and abs(float(lift[1, 0]) - 1.0) < 1e-9
    sel = counts.readout("lift", 1.2)
    assert sel["a"].masks["l"].tolist() == [True, True, False, False]
    assert sel["b"].masks["l"].tolist() == [False, False, False, False]
