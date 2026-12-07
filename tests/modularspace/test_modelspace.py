import pytest
import torch
import torch.nn.functional as F

from positronixlab.modularspace import ModelSpace, ModelSpaceConfig, model_space_step_spec


def _labels():
    # Two layers, two clusters each (6 units per cluster).
    return {
        "l1": torch.tensor([0] * 6 + [1] * 6),
        "l2": torch.tensor([0] * 6 + [1] * 6),
    }


def _planted_batch(batch: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
    """Module A = cluster 0 of both layers, module B = cluster 1 of both layers."""
    which = torch.randint(0, 2, (batch,), generator=gen)
    out = {}
    for layer in ("l1", "l2"):
        s = -torch.ones(batch, 12)
        s[which == 0, :6] = 1.0
        s[which == 1, 6:] = 1.0
        s += 0.1 * torch.randn(batch, 12, generator=gen)
        out[layer] = s.clamp(-1, 1)
    return out


def _cos(space: ModelSpace, a: tuple[str, int], b: tuple[str, int]) -> float:
    pts = space.points()
    idx = {(lay, int(c)): i for i, (lay, c) in enumerate(zip(pts.layers, pts.cluster_ids.tolist(), strict=True))}
    return float(F.cosine_similarity(pts.positions[idx[a]], pts.positions[idx[b]], dim=0))


def test_config_maps_to_step_spec_and_skips_cluster_score_fields():
    cfg = ModelSpaceConfig(model_space_distance="euclidean", model_space_contrast="margin", model_space_loss_sigreg=0.3)
    spec = model_space_step_spec(cfg)
    assert spec.space_type == "euclidean"
    assert spec.contrast_method == "margin"
    assert spec.loss_sigreg == pytest.approx(0.3)
    assert spec.sigreg_target == "positions"


def test_frequency_weightings_are_refused():
    with pytest.raises(ValueError, match="weighting"):
        ModelSpace(ModelSpaceConfig(model_space_weighting="ema_freq"), _labels())


def test_one_point_per_cluster_in_layer_order():
    space = ModelSpace(ModelSpaceConfig(), _labels(), seed=0)
    pts = space.points()
    assert space.num_points == 4
    assert pts.layers == ("l1", "l1", "l2", "l2")
    assert pts.cluster_ids.tolist() == [0, 1, 0, 1]
    assert pts.positions.shape == (4, 8)


def test_cross_layer_modules_attract():
    torch.manual_seed(0)
    cfg = ModelSpaceConfig(model_space_size=4, model_space_lr=0.05, model_space_loss_cluster=0.0)
    space = ModelSpace(cfg, _labels(), seed=0)
    gen = torch.Generator().manual_seed(1)
    for _ in range(300):
        space.step(_planted_batch(64, gen))
    same = min(_cos(space, ("l1", 0), ("l2", 0)), _cos(space, ("l1", 1), ("l2", 1)))
    cross = max(_cos(space, ("l1", 0), ("l2", 1)), _cos(space, ("l1", 1), ("l2", 0)))
    assert same > cross


def test_cluster_loss_uses_model_labels_over_points():
    space = ModelSpace(ModelSpaceConfig(), _labels(), seed=0)
    gen = torch.Generator().manual_seed(1)
    metrics = space.step(_planted_batch(16, gen), model_labels=torch.tensor([0, 1, 0, 1]))
    assert "loss_cluster" in metrics
    with pytest.raises(ValueError, match="model labels"):
        space.step(_planted_batch(16, gen), model_labels=torch.tensor([0, 1]))


def _train_a_bit(space: ModelSpace, steps: int = 5) -> None:
    gen = torch.Generator().manual_seed(2)
    for _ in range(steps):
        space.step(_planted_batch(16, gen))


def _moments(space: ModelSpace) -> torch.Tensor:
    return space.optimizer.state[space.positions]["exp_avg"]


def test_split_child_starts_at_parent_and_survivors_keep_their_moments():
    cfg = ModelSpaceConfig(model_space_split_noise=1e-3)
    space = ModelSpace(cfg, _labels(), seed=0)
    _train_a_bit(space)
    before = space.points()
    parent_slot = int(before.slots[0])  # l1 cluster 0
    other_slot = int(before.slots[1])  # l1 cluster 1
    parent_pos = space.positions.detach()[parent_slot].clone()
    other_moment = _moments(space)[other_slot].clone()

    # Two units leave l1 cluster 0 as a new cluster 2.
    tr = space.update_labels("l1", torch.tensor([0, 0, 0, 0, 2, 2] + [1] * 6))
    assert tr.kind == ("survive", "survive", "split")
    assert space.num_points == 5
    after = space.points()
    child = [i for i, (lay, c) in enumerate(zip(after.layers, after.cluster_ids.tolist(), strict=True)) if (lay, c) == ("l1", 2)][0]
    child_slot = int(after.slots[child])
    assert torch.allclose(after.positions[child], parent_pos, atol=1e-2)
    assert not torch.equal(after.positions[child], parent_pos)
    assert torch.equal(space.positions.detach()[parent_slot], parent_pos)  # survivor unmoved
    assert torch.count_nonzero(_moments(space)[child_slot]) == 0  # new point: fresh moments
    assert torch.equal(_moments(space)[other_slot], other_moment)  # survivor: moments kept


def test_merge_moves_carrier_to_size_weighted_mean_and_frees_the_other():
    cfg = ModelSpaceConfig(model_space_distance="euclidean")
    space = ModelSpace(cfg, {"l1": torch.tensor([0] * 8 + [1] * 4)}, seed=0)
    pts = space.points()
    p0, p1 = pts.positions[0], pts.positions[1]
    tr = space.update_labels("l1", torch.zeros(12, dtype=torch.long))
    assert tr.kind == ("merge",)
    assert space.num_points == 1
    expected = (8 * p0 + 4 * p1) / 12
    assert torch.allclose(space.points().positions[0], expected, atol=1e-6)
    assert int(space.points().slots[0]) == int(pts.slots[0])  # the larger lineage carries on


def test_table_grows_and_keeps_existing_state():
    space = ModelSpace(ModelSpaceConfig(), {"l1": torch.tensor([0, 0, 1, 1])}, seed=0)
    _train_a_bit_single = torch.Generator().manual_seed(3)
    for _ in range(3):
        s = torch.rand(8, 4, generator=_train_a_bit_single) * 2 - 1
        space.step({"l1": s})
    cap = space.capacity
    pos = space.positions.detach()[:2].clone()
    mom = _moments(space)[:2].clone()
    space.update_labels("l2", torch.arange(3 * cap))  # many new clusters in a new layer
    assert space.capacity >= 2 + 3 * cap
    assert torch.equal(space.positions.detach()[:2], pos)
    assert torch.equal(_moments(space)[:2], mom)
    space.step({"l1": torch.rand(8, 4) * 2 - 1, "l2": torch.rand(8, 3 * cap) * 2 - 1})


def test_empty_slots_never_move():
    space = ModelSpace(ModelSpaceConfig(), {"l1": torch.tensor([0, 0, 1, 1, 2, 2])}, seed=0)
    space.update_labels("l1", torch.tensor([0, 0, 0, 0, 2, 2]))  # cluster 1 merges into 0
    free = (~space.active).nonzero().flatten()
    assert free.numel() >= 1
    before = space.positions.detach()[free].clone()
    _gen = torch.Generator().manual_seed(4)
    for _ in range(5):
        space.step({"l1": torch.rand(8, 6, generator=_gen) * 2 - 1})
    assert torch.equal(space.positions.detach()[free], before)


def test_unknown_cluster_needs_update_labels():
    space = ModelSpace(ModelSpaceConfig(), {"l1": torch.tensor([0, 0, 1, 1])}, seed=0)
    space.labels["l1"] = torch.tensor([0, 0, 1, 5])  # bypassing update_labels
    with pytest.raises(KeyError, match="update_labels"):
        space.step({"l1": torch.rand(4, 4)})
