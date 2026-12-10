"""Signed power, running unit scale, EMA horizons in samples, phi ramp (Phase 2 step 2A)."""

from __future__ import annotations

import pytest
import torch

from positronixlab.modularspace.config import LayerSpaceConfig
from positronixlab.modularspace.layerspace import LayerSpace
from positronixlab.spacemath.scoring import (
    activations_to_scores,
    batch_decay,
    score_sign_preserving_unit,
    score_sign_preserving_unit_running,
    signed_power_transform,
)
from positronixlab.spacemath.weighting import weight_phi, weight_raw


@pytest.mark.parametrize("method", ["top_k", "sign_preserving_row", "sign_preserving_batch"])
def test_signed_power_keeps_on_off(method: str) -> None:
    torch.manual_seed(0)
    x = torch.randn(32, 20)
    plain = activations_to_scores(x, score_method=method, top_k_factor=0.5)
    power = activations_to_scores(x, score_method=method, top_k_factor=0.5, signed_power=True)
    assert torch.equal(plain > 0, power > 0)
    assert not torch.allclose(plain, power)  # magnitudes change
    assert power.abs().max() <= 1.0 + 1e-6
    assert torch.equal(signed_power_transform(torch.tensor([-2.0, 0.5])), torch.tensor([-4.0, 0.25]))


def test_running_scale_converges_to_unit_max_and_seeds_from_first_batch() -> None:
    torch.manual_seed(0)
    unit_max = torch.tensor([1.0, 4.0, 0.5])
    state: dict[str, torch.Tensor] = {}
    first = torch.rand(256, 3) * unit_max * 0.5
    score_sign_preserving_unit_running(first, state=state)
    assert torch.allclose(state["pos"], first.amax(dim=0))  # seeded, not from 0
    for _ in range(600):
        batch = torch.rand(256, 3) * unit_max
        batch[0] = unit_max  # every batch reaches the unit's max
        scores = score_sign_preserving_unit_running(batch, state=state, scale_decay=0.99)
    assert torch.allclose(state["pos"], unit_max, rtol=5e-3)
    assert scores.max() <= 1.0 and scores.min() >= -1.0
    # without state: the per-batch unit scale (sign_preserving_unit)
    assert torch.equal(score_sign_preserving_unit_running(batch), score_sign_preserving_unit(batch))


def test_running_scale_score_does_not_depend_on_batch_mates() -> None:
    state = {"pos": torch.tensor([2.0, 2.0]), "neg": torch.tensor([1.0, 1.0])}
    x = torch.tensor([[1.0, -0.5]])
    s1 = score_sign_preserving_unit_running(x, state=dict(state), scale_decay=1.0)
    s2 = score_sign_preserving_unit_running(
        torch.cat([x, torch.tensor([[1.9, -0.9]])]), state=dict(state), scale_decay=1.0
    )[:1]
    assert torch.allclose(s1, s2)


def test_batch_decay_is_defined_in_samples() -> None:
    assert batch_decay(0.99, 256) == pytest.approx(0.99)
    # two batches of 128 decay as much as one of 256
    assert batch_decay(0.99, 128) ** 2 == pytest.approx(0.99)
    assert batch_decay(0.99, 64) ** 4 == pytest.approx(batch_decay(0.99, 256))


def test_phi_ramp_endpoints() -> None:
    torch.manual_seed(0)
    scores = torch.rand(16, 6) * 2 - 1
    p = torch.full((6,), 0.3)
    raw = weight_raw(scores)
    phi = weight_phi(scores, ema_freq=p)
    start = weight_phi(scores, ema_freq=p, phi_lambda=0.0)
    end = weight_phi(scores, ema_freq=p, phi_lambda=1.0)
    mid = weight_phi(scores, ema_freq=p, phi_lambda=0.5)
    for i in range(2):
        assert torch.allclose(start[i], raw[i]) and torch.allclose(end[i], phi[i])
        assert torch.allclose(mid[i], 0.5 * raw[i] + 0.5 * phi[i])


def test_layerspace_progress_and_state() -> None:
    cfg = LayerSpaceConfig(
        space_epochs=2,
        modular_space_scoring="sign_preserving_unit_running",
        modular_space_weighting="phi",
        modular_space_phi_ramp=True,
        modular_space_loss_cluster=0.0,
    )
    space = LayerSpace(cfg, {"l": {"out_units": 6}}, device=torch.device("cpu"))
    seen = []
    for epoch in range(2):
        for _ in range(4):
            seen.append(space.progress("l"))
            space.process_activations("l", torch.randn(8, 6))
        space.on_epoch_end(epoch)
    assert seen[:4] == [0.0] * 4  # no batch count yet in the first epoch
    assert seen[4:] == [0.5, 0.625, 0.75, 0.875]
    assert space.progress("l") == 1.0
    assert set(space.scorer_state["l"]) == {"pos", "neg"}
