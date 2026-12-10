import torch
import torch.nn.functional as F

from positronixlab.modularspace import ModelSpace, ModelSpaceConfig
from positronixlab.modularspace.space_step import SpaceStep, SpaceStepSpec
from positronixlab.spacemath.weighting import (
    get_weighter,
    stats_update_ema_,
    weight_phi,
)


def _binary_scores(gen: torch.Generator, batch: int = 256, units: int = 6) -> torch.Tensor:
    return torch.where(torch.rand(batch, units, generator=gen) < 0.3, 1.0, -1.0)


def test_phi_weights_reproduce_the_phi_correlation():
    s = _binary_scores(torch.Generator().manual_seed(0))
    w_on, w_off = weight_phi(s)  # batch on-rates
    z = w_on - w_off
    phi = z.T @ z / s.shape[0]
    expected = torch.corrcoef((s > 0).float().T)
    assert torch.allclose(phi, expected, atol=1e-5)
    assert torch.all((w_on == 0) | (w_off == 0))


def test_always_on_units_lose_their_on_weight_and_rare_units_gain():
    s = torch.ones(4, 2)
    w_on, _ = weight_phi(s, ema_freq=torch.tensor([0.99, 0.01]))
    assert w_on[0, 0] < 0.11  # sqrt(0.01 / 0.99)
    assert w_on[0, 1] > 9.0  # sqrt(0.99 / 0.01)
    raw_on, _ = get_weighter("raw")(s)
    assert torch.equal(raw_on, torch.ones(4, 2))  # raw keeps the hub at full weight


def test_running_rate_takes_precedence_over_the_batch():
    s = torch.tensor([[1.0, -1.0], [1.0, -1.0]])
    w_batch, _ = weight_phi(s)  # batch rate 1.0 / 0.0, clamped
    w_ema, _ = weight_phi(s, ema_freq=torch.tensor([0.5, 0.5]))
    assert torch.allclose(w_ema[:, 0], torch.ones(2))
    assert not torch.allclose(w_batch, w_ema)


def _planted(gen: torch.Generator, batch: int = 64) -> torch.Tensor:
    """Modules A (units 0-3) and B (4-7) alternate; hubs (8-11) are on 95% of the time, independently."""
    which = torch.randint(0, 2, (batch,), generator=gen)
    s = -torch.ones(batch, 12)
    s[which == 0, 0:4] = 1.0
    s[which == 1, 4:8] = 1.0
    s[:, 8:12] = torch.where(torch.rand(batch, 4, generator=gen) < 0.95, 1.0, -1.0)
    return s


def _train(weighting: str, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    spec = SpaceStepSpec(weight_method=weighting, contrast_method="xclr", loss_cluster=0.0, loss_sigreg=0.0)
    step = SpaceStep(spec)
    pos = torch.randn(12, 8, requires_grad=True)
    opt = torch.optim.Adam([pos], lr=0.05)
    ema = torch.full((12,), 0.5)
    gen = torch.Generator().manual_seed(seed + 100)
    for i in range(300):
        s = _planted(gen)
        stats_update_ema_(ema, s, decay=0.0 if i == 0 else 0.99)
        loss, _ = step.compute_loss(pos, s, ema_freq=ema)
        opt.zero_grad()
        loss.backward()
        opt.step()
    p = F.normalize(pos.detach(), dim=1)
    return p @ p.T


def _hub_to_modules(cos: torch.Tensor) -> float:
    return float(cos[8:12, 0:8].mean())


def _a_to_b(cos: torch.Tensor) -> float:
    return float(cos[0:4, 4:8].mean())


def test_phi_detaches_hubs_and_separates_modules():
    for seed in range(3):
        raw, phi = _train("raw", seed), _train("phi", seed)
        assert _hub_to_modules(phi) < _hub_to_modules(raw) - 0.1
        assert _a_to_b(phi) < _a_to_b(raw) - 0.1


def test_layerspace_seeds_the_phi_rate_from_the_first_batch():
    from positronixlab.modularspace.config import LayerSpaceConfig
    from positronixlab.modularspace.layerspace import LayerSpace

    cfg = LayerSpaceConfig(modular_space_weighting="phi", modular_space_freq_ema_decay=0.9)
    space = LayerSpace(cfg, {"l0": {"out_units": 4, "layer_type": "linear"}}, device=torch.device("cpu"))
    first = torch.tensor([[1.0, -1.0, -1.0, -1.0]] * 3 + [[1.0, 1.0, -1.0, -1.0]])
    space.process_scores("l0", first)
    assert torch.allclose(space.ema_freq["l0"], torch.tensor([1.0, 0.25, 0.0, 0.0]))
    second = -torch.ones(4, 4)
    space.process_scores("l0", second)  # later batches: the running average
    d = 0.9 ** (4 / 256)  # the decay is per 256 samples; this batch has 4
    assert torch.allclose(space.ema_freq["l0"], torch.tensor([1.0, 0.25, 0.0, 0.0]) * d)


def test_model_space_accepts_phi():
    labels = {"l1": torch.tensor([0, 0, 1, 1]), "l2": torch.tensor([0, 1, 1, 1])}
    space = ModelSpace(ModelSpaceConfig(model_space_weighting="phi"), labels, seed=0)
    metrics = space.step({"l1": torch.rand(16, 4) * 2 - 1, "l2": torch.rand(16, 4) * 2 - 1})
    assert metrics["loss"] == metrics["loss"]  # finite, not NaN
