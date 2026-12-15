"""WP5: bounded forces, spacing scales, anchor, level regularisers and their LayerSpace wiring."""

from __future__ import annotations

import math

import pytest
import torch

from positronixlab.modularspace import LayerSpace, LayerSpaceConfig
from positronixlab.modularspace.layerspace import dim_from_range
from positronixlab.spacemath.contrast import get_contrast
from positronixlab.spacemath.forces import (
    centroid_push,
    cluster_spacing,
    contrast_bounded,
    pull_energy,
    push_energy,
    sphere_spacing,
)
from positronixlab.spacemath.losses import loss_between_clusters, loss_within_radius


def _value_and_grad(fn, x: float, p: float) -> tuple[float, float]:
    d = torch.tensor([x], dtype=torch.float64, requires_grad=True)
    e = fn(d, p).sum()
    (g,) = torch.autograd.grad(e, d)
    return float(e.detach()), float(g)


@pytest.mark.parametrize("fn", [push_energy, pull_energy])
@pytest.mark.parametrize("p", [0.3, 1.0, 1.7])
def test_forces_continuous_with_continuous_derivative(fn, p):
    eps = 1e-6
    v_lo, g_lo = _value_and_grad(fn, p - eps, p)
    v_hi, g_hi = _value_and_grad(fn, p + eps, p)
    assert v_lo == pytest.approx(v_hi, abs=1e-5)
    assert g_lo == pytest.approx(g_hi, abs=1e-4)


def test_push_energy_is_bounded_and_monotone():
    sd = 0.8
    d = torch.tensor([0.1, sd, 2.0, 1e3, 1e6], dtype=torch.float64)
    e = push_energy(d, sd)
    assert torch.all(e[1:] < e[:-1])  # pushing further always lowers the energy
    assert float(e[-1]) == pytest.approx(-2.0 * sd, rel=1e-5)
    assert torch.all(e >= -2.0 * sd)


def test_pull_energy_soft_core():
    r = 0.5
    d = torch.tensor([0.0, 0.25, r, 1.0], dtype=torch.float64)
    e = pull_energy(d, r)
    assert float(e[0]) == 0.0
    assert float(e[1]) == pytest.approx(0.25**3 / (3 * r * r))
    assert float(e[3]) == pytest.approx(1.0 - 2 * r / 3)


def test_sphere_spacing_small_k():
    assert sphere_spacing(2, 8) == pytest.approx(2.0)
    assert sphere_spacing(3, 8) == pytest.approx(math.sqrt(3.0))
    assert sphere_spacing(4, 3) == pytest.approx(math.sqrt(8.0 / 3.0))
    # beyond the simplex: cap packing, decreasing in K and below the simplex chord
    s5, s50 = sphere_spacing(5, 3), sphere_spacing(50, 3)
    assert s50 < s5 < math.sqrt(8.0 / 3.0)
    # S^2: a cap of angular radius a covers (1 - cos a) / 2 of the sphere -> a = acos(1 - 2/K)
    assert sphere_spacing(1000, 3) == pytest.approx(2.0 * math.sin(math.acos(1 - 2 / 1000)), rel=1e-6)


def test_cluster_spacing_euclidean_scales_by_sqrt_d():
    assert cluster_spacing(3, 16, "euclidean") == pytest.approx(math.sqrt(3.0) * 4.0)
    assert cluster_spacing(3, 16, "cosine") == pytest.approx(math.sqrt(3.0))


def test_anchor_stops_off_gradient_into_active_units():
    torch.manual_seed(0)
    pos = torch.randn(6, 4, requires_grad=True)
    w_on = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    w_off = 1.0 - w_on
    scope = torch.ones(1, 6)

    def off_grad(anchor: bool) -> torch.Tensor:
        res = contrast_bounded(
            pos, w_on, w_off, scope, weight_on=0.0, weight_off=1.0, safe_distance=1.0, horizon=0.25, anchor=anchor
        )
        (g,) = torch.autograd.grad(res.loss, pos)
        return g

    g_anchor, g_free = off_grad(True), off_grad(False)
    assert torch.allclose(g_anchor[:3], torch.zeros(3, 4))
    assert g_anchor[3:].abs().sum() > 0
    assert g_free[:3].abs().sum() > 0  # without the anchor the push drags the active group


@pytest.mark.parametrize("method", ["softmax_ce", "simclr"])
def test_anchor_in_softmax_contrasts(method):
    torch.manual_seed(1)
    pos = torch.randn(8, 4, requires_grad=True)
    w_on = torch.zeros(2, 8)
    w_on[0, :4] = 1.0
    w_on[1, 4:] = 1.0
    w_off = 1.0 - w_on
    scope = torch.ones(1, 8)
    fn = get_contrast(method)
    for anchor in (True, False):
        res = fn(pos, w_on, w_off, scope, anchor=anchor)
        assert torch.isfinite(res.loss)


def test_bounded_registered():
    assert get_contrast("bounded") is not None


def test_centroid_push_separates():
    c = torch.tensor([[1.0, 0.0, 0.0], [0.99, 0.1, 0.0]], requires_grad=True)
    loss = centroid_push(c, safe_distance=math.sqrt(2.0), space_type="cosine")
    loss.backward()
    assert c.grad is not None and c.grad.abs().sum() > 0


def test_between_clusters_bounded_push_finite():
    torch.manual_seed(2)
    pos = torch.randn(30, 5, requires_grad=True)
    labels = torch.arange(30) % 3
    loss = loss_between_clusters(pos, labels, "bounded_push", safe_distance=1.5)
    loss.backward()
    assert torch.isfinite(loss) and pos.grad is not None


def test_within_radius_targets_the_radius():
    """Members spread at the target radius score lower than a collapsed or an over-spread cluster."""
    torch.manual_seed(3)
    d, n = 16, 256
    mean = torch.zeros(d)
    mean[0] = 1.0
    radius = 0.3

    def cluster(spread: float) -> torch.Tensor:
        tangent = torch.randn(n, d)
        tangent[:, 0] = 0.0
        tangent = tangent / math.sqrt(d - 1) * spread
        return mean + tangent

    labels = torch.zeros(n, dtype=torch.long)
    losses = {
        s: float(loss_within_radius(cluster(s), labels, radius=radius, space_type="euclidean", min_members=8))
        for s in (0.03, radius, 3.0)
    }
    assert losses[radius] < losses[0.03]
    assert losses[radius] < losses[3.0]


def test_within_radius_skips_small_clusters():
    pos = torch.randn(10, 4)
    labels = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 1, 1])
    assert float(loss_within_radius(pos, labels, radius=0.3, min_members=8)) == 0.0


def test_dim_from_range():
    # n = 256: d_min = 8, d_max = 32
    assert dim_from_range(256, 0.0) == 8
    assert dim_from_range(256, 1.0) == 32
    assert dim_from_range(256, 0.5) == 16
    assert dim_from_range(256, 1.0, max_factor=4.0) == 64
    assert dim_from_range(256, 0.0, max_factor=4.0) == 8
    # tiny layer: d_max = min(n - 1, ceil(2 sqrt n)) < d_min -> d_max
    assert dim_from_range(4, 0.5) == 3


def _obs(units: dict[str, int]):
    return {k: {"out_units": v, "layer_type": "linear"} for k, v in units.items()}


def test_layerspace_range_rule_lr_rule_and_sphere_init():
    cfg = LayerSpaceConfig(
        modular_space_dim_rule="range",
        modular_space_dim_t=1.0,
        modular_space_distance="cosine",
        modular_space_project_sphere=True,
        modular_space_lr=0.08,
        modular_space_lr_rule="coordinate",
    )
    ls = LayerSpace(cfg, _obs({"l0": 256}), device=torch.device("cpu"))
    pos = ls.positions["l0"]
    assert pos.shape == (256, 32)
    assert torch.allclose(pos.detach().norm(dim=-1), torch.ones(256), atol=1e-5)
    assert ls.optimizers["l0"].param_groups[0]["lr"] == pytest.approx(0.08 / math.sqrt(32))


def test_layerspace_bounded_and_level_regs_run():
    torch.manual_seed(4)
    cfg = LayerSpaceConfig(
        modular_space_size=8,
        modular_space_distance="cosine",
        modular_space_contrast="bounded",
        modular_space_anchor=True,
        modular_space_loss_cluster=1.0,
        modular_space_loss_cluster_off=0.5,
        modular_space_stimulus_reg="sigreg_weak",
        modular_space_loss_stimulus_reg=0.1,
        modular_space_between_reg="bounded_push",
        modular_space_loss_between_reg=0.1,
        modular_space_within_reg="radius_sigreg",
        modular_space_loss_within_reg=0.1,
        modular_space_within_min_members=2,
    )
    ls = LayerSpace(cfg, _obs({"l0": 24}), device=torch.device("cpu"))
    assert ls._step_spec.loss_cluster_off == 0.5
    assert ls.track_coherence
    labels = torch.arange(24) % 3
    for _ in range(3):
        scores = torch.randn(16, 24)
        losses, pos, _ = ls.process_scores("l0", scores, clusters_labels=labels)
        assert all(math.isfinite(float(v)) for v in losses.values())
    assert ls._n_clusters["l0"] == 3
    assert "space_spacing" in losses
    assert float(losses["space_spacing"]) == pytest.approx(sphere_spacing(3, 8))


def test_coherence_tracks_on_given_cluster_active():
    cfg = LayerSpaceConfig(
        modular_space_size=4,
        modular_space_within_reg="radius_sigreg",
        modular_space_loss_within_reg=0.1,
    )
    ls = LayerSpace(cfg, _obs({"l0": 4}), device=torch.device("cpu"))
    labels = torch.tensor([0, 0, 0, 0])
    # units 0-2 fire with the cluster; unit 3 never does
    scores = torch.tensor([[1.0, 1.0, 1.0, -1.0]] * 5 + [[-1.0, -1.0, -1.0, -1.0]] * 5)
    coherent = ls.update_coherence("l0", labels, scores)
    assert coherent.tolist() == [True, True, True, False]
    # a label change resets the running state
    ls._cluster_state("l0", labels, scores)
    n, _ = ls._cluster_state("l0", torch.tensor([0, 0, 1, 1]), scores)
    assert n == 2 and "l0" in ls._coh_num


def test_layerspace_tracks_coactivation_q_in_the_first_epoch():
    cfg = LayerSpaceConfig(modular_space_size=4)
    ls = LayerSpace(cfg, _obs({"l0": 4}), device=torch.device("cpu"))
    ls.track_coactivation = True
    # units {0, 1} fire together, {2, 3} together, never across
    scores = torch.tensor([[1.0, 1.0, -1.0, -1.0], [-1.0, -1.0, 1.0, 1.0]] * 8)
    ls.process_scores("l0", scores)
    assert ls.coactivation_samples["l0"] == 16
    assert ls.modularity("l0", torch.tensor([0, 0, 1, 1])) == pytest.approx(0.5)
    assert ls.modularity("l0", torch.tensor([0, 1, 0, 1])) < 0.0
    ls.on_epoch_end(0)
    ls.process_scores("l0", scores)
    assert ls.coactivation_samples["l0"] == 16  # first epoch only
