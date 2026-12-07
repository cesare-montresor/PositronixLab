import pytest
import torch
import torch.nn as nn

from positronixlab.tasks.coactivation import coactivation_partition
from positronixlab.tasks.model_readout import (
    bypassable_layers,
    model_module_masks,
    module_membership,
    module_unit_masks,
)


class _Residual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.Linear(4, 8)
        self.branch = nn.Linear(8, 8)
        self.out = nn.Linear(8, 2)

    def forward(self, x):
        h = torch.relu(self.inp(x))
        h = h + torch.relu(self.branch(h))
        return self.out(h)


class _Untraceable(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(2, 2)

    def forward(self, x):
        if x.sum() > 0:  # data-dependent control flow: fx cannot trace it
            return self.fc(x)
        return x


def test_fc_layers_cannot_be_bypassed():
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
    assert bypassable_layers(model, ["0", "2", "4"]) == {"0": False, "2": False, "4": False}


def test_residual_branch_can_be_bypassed():
    assert bypassable_layers(_Residual(), ["inp", "branch", "out"]) == {"inp": False, "branch": True, "out": False}


def test_untraceable_model_assumes_no_bypass():
    assert bypassable_layers(_Untraceable(), ["fc"]) == {"fc": False}


# Points: l1 c0, l1 c1, l2 c0, l2 c1, l3 c0. Module 0 = {l1 c0, l3 c0}; module 1 = {l1 c1, l2 c1}.
_POS = torch.tensor(
    [
        [1.0, 0.0],
        [0.0, 1.0],
        [0.6, 0.8],  # l2 c0: unlabelled, between the two modules but nearer to module 0
        [0.1, 1.0],
        [1.0, 0.1],
    ]
)
_LAYERS = ("l1", "l1", "l2", "l2", "l3")
_LABELS = torch.tensor([0, 1, -1, 1, 0])


def test_hard_membership_with_graph_coverage_fills_the_skipped_layer():
    bypass = {"l1": False, "l2": False, "l3": False}
    ids, member = module_membership(_POS, _LABELS, _LAYERS, coverage="graph", bypassable=bypass)
    assert ids.tolist() == [0, 1]
    # Module 0 has no point in l2: the l2 point nearest to its centroid is l2 c0.
    assert member[0].tolist() == [True, False, True, False, True]
    # Module 1 has no point in l3: the only l3 point is added.
    assert member[1].tolist() == [False, True, False, True, True]


def test_bypassable_layers_are_left_alone():
    bypass = {"l1": False, "l2": True, "l3": True}
    _, member = module_membership(_POS, _LABELS, _LAYERS, coverage="graph", bypassable=bypass)
    assert member[0].tolist() == [True, False, False, False, True]
    assert member[1].tolist() == [False, True, False, True, False]
    _, none = module_membership(_POS, _LABELS, _LAYERS, coverage="none")
    assert torch.equal(none, member)


def test_graph_coverage_requires_the_bypass_map():
    with pytest.raises(ValueError, match="bypassable"):
        module_membership(_POS, _LABELS, _LAYERS, coverage="graph")


def test_radius_membership_lets_a_shared_cluster_join_several_modules():
    _, hard = module_membership(_POS, _LABELS, _LAYERS, coverage="none")
    _, soft = module_membership(_POS, _LABELS, _LAYERS, mode="radius", radius=2.5, coverage="none")
    assert not hard[:, 2].any()
    assert soft[:, 2].all()  # l2 c0 within reach of both modules
    assert (soft | hard).equal(soft)  # members are never dropped


def test_unit_masks_are_the_union_of_member_clusters():
    layer_labels = {"l1": torch.tensor([0, 0, 1, -1]), "l2": torch.tensor([1, 0, 1]), "l3": torch.tensor([0, 0])}
    member = torch.tensor([[True, False, False, True, False]])
    masks = module_unit_masks(member, _LAYERS, torch.tensor([0, 1, 0, 1, 0]), layer_labels)
    assert masks[0]["l1"].tolist() == [True, True, False, False]
    assert masks[0]["l2"].tolist() == [True, False, True]
    assert masks[0]["l3"].tolist() == [False, False]  # skipped layer: present, empty


def test_model_module_masks_returns_unit_subnetworks():
    layer_labels = {"l1": torch.tensor([0, 1]), "l2": torch.tensor([0, 1]), "l3": torch.tensor([0])}
    out = model_module_masks(
        _POS, _LABELS, _LAYERS, torch.tensor([0, 1, 0, 1, 0]), layer_labels, coverage="all"
    )
    assert set(out) == {"module_0", "module_1"}
    mask = out["module_1"]
    assert mask.granularity == "unit"
    assert mask.metadata["clusters"] == [("l1", 1), ("l2", 1), ("l3", 0)]


def test_coactivation_partition_recovers_planted_groups():
    gen = torch.Generator().manual_seed(0)
    which = torch.randint(0, 3, (400,), generator=gen)
    active = torch.zeros(400, 12, dtype=torch.bool)
    for g in range(3):
        active[which == g, 4 * g : 4 * g + 4] = True
    active ^= torch.rand(400, 12, generator=gen) < 0.05
    labels = coactivation_partition(active, k_max=6)
    groups = [set(labels[4 * g : 4 * g + 4].tolist()) for g in range(3)]
    assert all(len(g) == 1 for g in groups)
    assert len({next(iter(g)) for g in groups}) == 3


def test_radius_is_a_ratio_of_distances():
    with pytest.raises(ValueError, match="radius"):
        module_membership(_POS, _LABELS, _LAYERS, mode="radius", radius=0.5, coverage="none")
    _, nearest_only = module_membership(_POS, _LABELS, _LAYERS, mode="radius", radius=1.0, coverage="none")
    assert nearest_only[:, 2].sum() == 1  # the unlabelled point joins only its nearest module
