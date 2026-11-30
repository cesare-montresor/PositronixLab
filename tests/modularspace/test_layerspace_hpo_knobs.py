from __future__ import annotations

import math

import torch

from positronixlab.modularspace import (
    LayerSpace,
    LayerSpaceConfig,
    SpaceEarlyStopConfig,
    SpaceEarlyStopper,
    get_preset,
)


def _obs(units: dict[str, int]):
    return {k: {"out_units": v, "layer_type": "linear"} for k, v in units.items()}


def test_per_layer_dim_rules_sqrt_and_log2():
    cfg_sqrt = LayerSpaceConfig(
        modular_space_dim_rule="sqrt",
        modular_space_dim_factor=1.0,
        modular_space_dim_min=4,
        modular_space_dim_max=16,
    )
    ls = LayerSpace(cfg_sqrt, _obs({"small": 9, "mid": 64, "big": 1024}), device=torch.device("cpu"))
    assert ls.positions["small"].shape == (9, 4)   # sqrt(9)=3 -> clamped to 4
    assert ls.positions["mid"].shape == (64, 8)    # sqrt(64)=8
    assert ls.positions["big"].shape == (1024, 16) # sqrt(1024)=32 -> clamped to 16

    cfg_log2 = LayerSpaceConfig(
        modular_space_dim_rule="log2",
        modular_space_dim_factor=1.0,
        modular_space_dim_min=4,
        modular_space_dim_max=32,
    )
    ls2 = LayerSpace(cfg_log2, _obs({"l1": 64}), device=torch.device("cpu"))
    assert ls2.positions["l1"].shape == (64, 6)  # log2(64)=6


def test_project_sphere_normalizes_after_step():
    cfg = LayerSpaceConfig(
        modular_space_size=6,
        modular_space_distance="cosine",
        modular_space_project_sphere=True,
        modular_space_loss_vicreg=0.5,
        modular_space_loss_sigreg=0.0,
    )
    ls = LayerSpace(cfg, _obs({"l0": 16}), device=torch.device("cpu"))
    scores = torch.randn(8, 16).clamp(-1.0, 1.0)
    ls.process_scores("l0", scores)
    norms = ls.positions["l0"].detach().norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_lr_scaling_and_on_epoch_end_decay():
    cfg = LayerSpaceConfig(
        space_epochs=4,
        modular_space_size=16,
        modular_space_lr=0.04,
        modular_space_lr_scale_by_dim=True,
        modular_space_lr_schedule="exp",
        modular_space_lr_gamma=0.5,
    )
    ls = LayerSpace(cfg, _obs({"l0": 16}), device=torch.device("cpu"))
    init_lr = ls.optimizers["l0"].param_groups[0]["lr"]
    assert math.isclose(init_lr, 0.04 / math.sqrt(16), rel_tol=1e-6)
    ls.on_epoch_end(0)
    next_lr = ls.optimizers["l0"].param_groups[0]["lr"]
    assert math.isclose(next_lr, init_lr * 0.5, rel_tol=1e-6)


def test_cluster_warmup_and_silhouette_gate():
    cfg = LayerSpaceConfig(
        modular_space_size=6,
        modular_space_loss_global=1.0,
        modular_space_loss_cluster=1.0,
        modular_space_cluster_warmup_epochs=2,
        modular_space_cluster_min_silhouette=0.3,
    )
    ls = LayerSpace(cfg, _obs({"l0": 12}), device=torch.device("cpu"))
    scores = torch.randn(8, 12).clamp(-1.0, 1.0)
    labels = torch.tensor([0] * 6 + [1] * 6)

    # Epoch 0 < warmup=2 -> cluster loss gated to 0
    losses0, _, _ = ls.process_scores("l0", scores, clusters_labels=labels)
    assert float(losses0["loss_cluster"]) == 0.0

    # After 2 epochs with low silhouette -> still gated
    ls.on_epoch_end(0, silhouettes={"l0": 0.1})
    ls.on_epoch_end(1, silhouettes={"l0": 0.1})
    losses_low, _, _ = ls.process_scores("l0", scores, clusters_labels=labels)
    assert float(losses_low["loss_cluster"]) == 0.0

    # With silhouette >= 0.3 -> cluster loss active
    ls.on_epoch_end(2, silhouettes={"l0": 0.5})
    losses_ok, _, _ = ls.process_scores("l0", scores, clusters_labels=labels)
    assert "frac_mixed_cluster" in losses_ok


def test_space_early_stopper_collapse_detection_and_restore():
    stopper = SpaceEarlyStopper(
        SpaceEarlyStopConfig(enabled=True, min_erank=2.0, min_std=1e-3, restore_best=True)
    )
    torch.manual_seed(0)
    healthy = torch.randn(32, 6)
    dec0 = stopper.check_epoch("l0", healthy, loss=1.0)
    assert not dec0.should_stop and not dec0.collapsed

    # Rank-1 collapsed embeddings
    collapsed = torch.randn(32, 1).repeat(1, 6)
    dec1 = stopper.check_epoch("l0", collapsed, loss=0.5)
    assert dec1.should_stop and dec1.collapsed
    assert dec1.restored_positions is not None
    assert torch.allclose(dec1.restored_positions, healthy)
    assert stopper.is_frozen("l0")
    summary = stopper.summary()
    assert summary["collapsed_layers"] == ["l0"]
    assert summary["collapse_rate"] == 1.0


def test_new_phase2_presets_run():
    for name in ("vicreg_positions", "vicreg_centers", "simclr_vicreg", "softmax_ce_ema"):
        cfg = LayerSpaceConfig.from_dict(get_preset(name))
        ls = LayerSpace(cfg, _obs({"l0": 16}), device=torch.device("cpu"))
        losses, pos, _ = ls.process_scores("l0", torch.randn(6, 16).clamp(-1.0, 1.0))
        assert torch.isfinite(pos).all()
        assert "loss" in losses
