from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from positronixlab.baselines.csordas.discoverer import CsordasGumbelDiscoverer


def _make_mlp(widths=(16, 32, 4)) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(widths) - 1):
        layers.append(nn.Linear(widths[i], widths[i + 1]))
        if i < len(widths) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _make_loader(n: int = 32, in_dim: int = 16, n_classes: int = 4) -> DataLoader:
    g = torch.Generator().manual_seed(7)
    x = torch.randn(n, in_dim, generator=g)
    y = torch.randint(0, n_classes, (n,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


def test_csordas_seed_reproducibility():
    torch.manual_seed(0)
    model = _make_mlp()
    loader = _make_loader()

    d1 = CsordasGumbelDiscoverer(mask_loss_weight=1e-2, lr=0.1, epochs=3, seed=123)
    d2 = CsordasGumbelDiscoverer(mask_loss_weight=1e-2, lr=0.1, epochs=3, seed=123)
    m1 = d1.discover(model, loader)
    m2 = d2.discover(model, loader)

    assert m1.masks.keys() == m2.masks.keys()
    for k in m1.masks:
        assert torch.equal(m1.masks[k], m2.masks[k])
    assert m1.metadata["seed"] == 123
    assert m1.metadata["peak_rss_mb"] > 0.0


def test_csordas_multi_sample_linear_and_conv2d():
    torch.manual_seed(1)
    mlp = _make_mlp()
    loader = _make_loader()
    disc = CsordasGumbelDiscoverer(mask_loss_weight=1e-3, epochs=2, n_mask_samples=3, seed=42)
    mask_mlp = disc.discover(mlp, loader)
    assert mask_mlp.l0() > 0
    assert disc.last_stats["n_mask_samples"] == 3

    cnn = nn.Sequential(
        nn.Conv2d(3, 6, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(6, 4),
    )
    g = torch.Generator().manual_seed(9)
    imgs = torch.randn(16, 3, 8, 8, generator=g)
    labels = torch.randint(0, 4, (16,), generator=g)
    cnn_loader = DataLoader(TensorDataset(imgs, labels), batch_size=8, shuffle=False)
    mask_cnn = disc.discover(cnn, cnn_loader)
    assert "0" in mask_cnn.masks and "4" in mask_cnn.masks
    assert mask_cnn.scores is not None
    for s in mask_cnn.scores.values():
        assert torch.isfinite(s).all()


def test_csordas_grad_norm_balancing_unbalanced_mlp():
    torch.manual_seed(2)
    model = _make_mlp(widths=(16, 64, 8, 64, 4))
    loader = _make_loader(n=32, in_dim=16, n_classes=4)
    disc = CsordasGumbelDiscoverer(
        mask_loss_weight=1e-3,
        lr=0.05,
        epochs=3,
        seed=11,
        balance_grad_norm=True,
        grad_norm_ema=0.9,
        n_mask_samples=2,
    )
    mask = disc.discover(model, loader)
    assert "grad_norm_ema" in disc.last_stats
    ema_map = disc.last_stats["grad_norm_ema"]
    assert set(ema_map.keys()) == set(mask.masks.keys())
    assert all(v > 0.0 for v in ema_map.values())
    assert mask.l0() > 0


def test_csordas_sparsity_increases_with_training():
    """The logit sparsity penalty shrinks the kept-weight fraction as training goes on,
    while the task loss keeps the weights a solved task needs."""
    torch.manual_seed(0)
    model = _make_mlp()
    g = torch.Generator().manual_seed(7)
    x = torch.randn(64, 16, generator=g)
    y = x[:, :4].argmax(dim=1)  # learnable task, so the task gradient resists pruning
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(200):
        opt.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)

    def density(max_steps: int) -> float:
        disc = CsordasGumbelDiscoverer(
            mask_loss_weight=1e-2, lr=0.1, init_logit=2.0, max_steps=max_steps, seed=0
        )
        mask = disc.discover(model, loader)
        kept = sum(int(m.sum()) for m in mask.masks.values())
        total = sum(m.numel() for m in mask.masks.values())
        return kept / total

    d_short, d_mid, d_long = density(2), density(40), density(160)
    assert d_short == 1.0  # init_logit=2.0 cannot cross 0 in two Adam steps at lr=0.1
    assert 0.0 < d_long < d_mid < d_short
