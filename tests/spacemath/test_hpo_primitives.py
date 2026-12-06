from __future__ import annotations

import torch
from torch import nn

from positronixlab.spacemath import (
    CONTRASTS,
    LOSSES,
    SCORERS,
    WEIGHTERS,
    activations_to_scores,
    contrast_margin,
    contrast_simclr,
    get_loss,
    loss_batch_repulsion,
    loss_centers_repulsion,
    loss_vicreg,
    loss_vicreg_centers,
    mask_global_scope,
    score_quantile,
    score_top_k,
    score_zscore_batch,
    score_zscore_row,
    sigreg,
    sigreg_strong,
    sigreg_weak,
    stats_update_ema_,
    weight_ema_freq,
    weight_inv_freq_both,
)
from positronixlab.spacemath.common import is_layer


def test_new_scorers_bounds_and_registration():
    assert {"zscore_row", "zscore_batch", "firing_row", "firing_batch"}.issubset(SCORERS)
    assert "abs_max_row" not in SCORERS
    x = torch.randn(8, 16)
    for fn in (score_zscore_row, score_zscore_batch):
        s = fn(x)
        assert s.shape == x.shape
        assert torch.isfinite(s).all()
        assert float(s.min()) >= -1.0 - 1e-5
        assert float(s.max()) <= 1.0 + 1e-5


def test_relu_zero_guard_on_sparse_zeros():
    # 90% exact zeros, 10% positive activations
    vals = torch.zeros(4, 20)
    vals[:, :2] = torch.tensor([1.0, 2.0])
    s_q = score_quantile(vals, active_q=0.5, relu_zero_guard=True)
    # Only the strictly positive units should be >= 0
    assert (s_q[:, 2:] < 0).all()
    assert (s_q[:, :2] >= 0).all()

    s_topk = score_top_k(vals, active_q=0.5, relu_zero_guard=True)
    assert (s_topk[:, 2:] < 0).all()
    assert (s_topk[:, :2] >= 0).all()

    # All-zero tensor with relu_zero_guard: no zero units placed in active set
    all_zero = torch.zeros(4, 10)
    s_zero = score_quantile(all_zero, active_q=0.8, relu_zero_guard=True)
    assert (s_zero < 0).all()


def test_activations_to_scores_softmax_respects_apply_activation():
    vals = torch.randn(4, 8)
    s_raw = activations_to_scores(
        vals,
        score_method="zscore_row",
        activation_fn=nn.Softmax(dim=-1),
        apply_activation=False,
    )
    # Without apply_activation, it should use zscore_row (continuous in (-1, 1)), not +/-1 softmax
    assert (s_raw.abs() < 1.0).any()

    s_soft = activations_to_scores(
        vals,
        score_method="zscore_row",
        activation_fn=nn.Softmax(dim=-1),
        apply_activation=True,
    )
    assert torch.all((s_soft == 1.0) | (s_soft == -1.0))


def test_ema_freq_and_inv_freq_both_weighters():
    assert {"ema_freq", "inv_freq_both"}.issubset(WEIGHTERS)
    ema = torch.full((6,), 0.5)
    scores = torch.tensor(
        [
            [1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0, -1.0, 1.0, -1.0],
        ]
    )
    stats_update_ema_(ema, scores, decay=0.5)
    assert torch.allclose(ema[0], torch.tensor(0.75))
    assert torch.allclose(ema[2], torch.tensor(0.25))

    w_on, w_off = weight_ema_freq(scores, ema_freq=ema, freq_alpha=0.5)
    assert w_on.shape == scores.shape and w_off.shape == scores.shape
    # Always-on unit 0 should be down-weighted relative to less frequent unit 1
    assert w_on[0, 0] < w_on[0, 1]

    w_on2, w_off2 = weight_inv_freq_both(scores, ema_freq=ema, freq_alpha=0.5)
    assert w_on2.shape == scores.shape and w_off2.shape == scores.shape
    assert torch.isfinite(w_on2).all() and torch.isfinite(w_off2).all()


def test_contrast_simclr_and_margin_gradients():
    assert {"simclr", "margin"}.issubset(CONTRASTS)
    torch.manual_seed(0)
    pos = torch.randn(12, 6, requires_grad=True)
    scores = torch.randn(4, 12)
    w_on = scores.clamp_min(0.0)
    w_off = (-scores).clamp_min(0.0)
    scope = mask_global_scope(12, pos.device, pos.dtype)

    res_simclr = contrast_simclr(pos, w_on, w_off, scope, space_type="cosine", tau=0.1)
    assert torch.isfinite(res_simclr.loss)
    res_simclr.loss.backward()
    assert pos.grad is not None and torch.isfinite(pos.grad).all()

    pos2 = torch.randn(12, 6, requires_grad=True)
    res_margin = contrast_margin(pos2, w_on, w_off, scope, space_type="euclidean", margin=1.0)
    assert torch.isfinite(res_margin.loss)
    assert float(res_margin.loss) >= 0.0
    res_margin.loss.backward()
    assert pos2.grad is not None and torch.isfinite(pos2.grad).all()


def test_vicreg_and_damped_repulsion():
    assert {"vicreg", "vicreg_centers"}.issubset(LOSSES)
    assert get_loss("vicreg") is loss_vicreg

    torch.manual_seed(0)
    iso = torch.randn(512, 8)
    collapsed = torch.randn(512, 1).repeat(1, 8)
    l_iso = loss_vicreg(iso, space_type="euclidean")
    l_col = loss_vicreg(collapsed, space_type="euclidean")
    assert torch.isfinite(l_iso) and torch.isfinite(l_col)
    assert float(l_col) > float(l_iso) + 0.5

    centers = torch.randn(4, 2, 8)
    mixed = torch.ones(4, 2)
    l_vc = loss_vicreg_centers(centers, mixed, space_type="cosine")
    assert torch.isfinite(l_vc)

    # Damped Euclidean repulsion stays bounded in (0, 1] for large coordinates
    c_on = torch.randn(4, 1, 8) * 100.0
    c_off = -c_on
    rep_exp = loss_centers_repulsion(c_on, c_off, space_type="euclidean", repulsion_mode="exp")
    assert 0.0 <= float(rep_exp) <= 1.0
    rep_log = loss_batch_repulsion(c_on, space_type="euclidean", repulsion_mode="log")
    assert torch.isfinite(rep_log)


def test_sigreg_empty_and_is_layer_bilinear():
    empty = torch.empty(0, 8)
    assert float(sigreg_weak(empty)) == 0.0
    assert float(sigreg_strong(empty)) == 0.0
    assert float(sigreg(empty, method="WEAK")) == 0.0
    assert not is_layer(nn.Bilinear(4, 4, 2))
    assert is_layer(nn.Linear(4, 2))
