"""Scoring on ReLU outputs: a silent unit is never active."""

import torch
import torch.nn.functional as F
from torch import nn

from positronixlab.modularobserver import infer_activation_types
from positronixlab.spacemath import (
    SCORERS,
    relative_k,
    score_batch_top_k,
    score_quantile,
    score_sign_preserving_batch,
    score_sign_preserving_row,
    score_sign_preserving_unit,
    score_top_k,
)
from positronixlab.spacemath.reducers import (
    reduce_conv_active_fraction,
    reduce_conv_gem,
)
from positronixlab.tasks.cluster_readout import count_cluster_activity, scorer_active_fn


def _relu_batch() -> torch.Tensor:
    torch.manual_seed(0)
    x = F.relu(torch.randn(16, 20) - 1.0)  # most units silent
    x[0] = 0.0  # one all-silent sample
    x[:, 3] = 0.0  # one unit silent on the whole batch
    return x


def test_silent_units_are_off_for_every_scorer():
    x = _relu_batch()
    for name, fn in SCORERS.items():
        if name == "softmax":
            continue
        s = fn(x, active_q=0.5)
        assert (s[x == 0] < 0).all(), name


def test_quantile_and_topk_never_mark_zero_on_relu_rows():
    x = _relu_batch()
    for fn in (score_quantile, score_top_k, score_batch_top_k):
        on = fn(x, active_q=0.5) >= 0
        assert not on[x == 0].any()
        assert not on[0].any()  # all-silent sample: nobody is on


def test_quantile_keeps_signed_rows_unguarded():
    x = torch.tensor([[-3.0, -2.0, -1.0, -0.5]])  # pre-activation logits: the top one is on
    assert (score_quantile(x, active_q=0.7) >= 0).sum() == 1


def test_sign_preserving_on_relu_output_is_firing():
    x = torch.tensor([[0.0, 1.0, 2.0], [0.0, 0.0, 4.0]])
    r = score_sign_preserving_row(x)
    assert torch.allclose(r, torch.tensor([[-1.0, 0.5, 1.0], [-1.0, -1.0, 1.0]]), atol=1e-6)
    b = score_sign_preserving_batch(x)
    assert torch.allclose(b, torch.tensor([[-1.0, 0.25, 0.5], [-1.0, -1.0, 1.0]]), atol=1e-6)
    u = score_sign_preserving_unit(x)
    assert torch.allclose(u, torch.tensor([[-1.0, 1.0, 0.5], [-1.0, -1.0, 1.0]]), atol=1e-6)
    assert SCORERS["firing_row"] is score_sign_preserving_row


def test_sign_preserving_on_pre_activations():
    x = torch.tensor([[-2.0, 1.0], [-1.0, 4.0]])
    assert torch.allclose(score_sign_preserving_row(x), torch.tensor([[-1.0, 1.0], [-1.0, 1.0]]), atol=1e-6)
    # per unit: each column against its own range (BatchNorm-like)
    assert torch.allclose(score_sign_preserving_unit(x), torch.tensor([[-1.0, 0.25], [-0.5, 1.0]]), atol=1e-6)


def test_relative_k():
    assert relative_k(128, 0.0) == 7  # ceil(log2 128)
    assert relative_k(128, 1.0) == 64  # U / 2
    assert 7 < relative_k(128, 0.5) < 64
    assert relative_k(128, 0.5) == round((7 * 64) ** 0.5)  # geometric midpoint
    assert relative_k(100, 0.0, "sqrt") == 10 and relative_k(100, 0.0, "one") == 1
    assert relative_k(100, 0.0, 0.1) == 10


def test_top_k_factor_and_batch_top_k():
    torch.manual_seed(0)
    x = torch.randn(32, 64)
    on = score_top_k(x, top_k_factor=0.0) >= 0  # K = log2(64) = 6 per sample
    assert (on.sum(1) == 6).all()
    onb = score_batch_top_k(x, top_k_factor=0.0) >= 0
    assert onb.sum() == 6 * 32 and onb.sum(1).float().std() > 0  # same budget, variable per sample


def test_conv_literature_reducers():
    x = torch.zeros(2, 3, 4, 4)
    x[0, 0, :2] = 1.0  # fires on half the positions
    x[0, 1] = -1.0  # silent everywhere
    x[1, 2, 0, 0] = 8.0  # one strong position
    frac = reduce_conv_active_fraction(x)
    assert torch.allclose(frac[0], torch.tensor([0.5, 0.0, 0.0]))
    gem = reduce_conv_gem(x)
    assert gem[0, 1] == 0 and gem[1, 2] > x[1, 2].mean() and gem[1, 2] < 8.0


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 6)
        self.drop = nn.Dropout(0.1)
        self.b = nn.Linear(6, 5)
        self.bn = nn.BatchNorm1d(5)
        self.c = nn.Linear(5, 3)

    def forward(self, x):
        h = F.relu(self.drop(self.a(x)))  # dropout between layer and ReLU
        h = torch.relu(self.bn(self.b(h)))  # BatchNorm between: the ReLU does not act on b's output
        return self.c(h)


def test_infer_activation_types():
    types = infer_activation_types(_MLP(), ["a", "b", "c"])
    assert types == {"a": "relu", "b": None, "c": None}
    seq = nn.Sequential(nn.Linear(4, 4), nn.LeakyReLU(), nn.Linear(4, 2))
    assert infer_activation_types(seq, ["0", "2"]) == {"0": "leakyrelu", "2": None}


def test_readout_counts_post_relu():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].bias.copy_(torch.tensor([-5.0, -4.0, -3.0, 1.0]))  # only unit 3 ever fires
    loaders = {"t": [(torch.randn(8, 3), torch.zeros(8))]}
    labels = {"0": torch.tensor([0, 0, 1, 1])}
    act = scorer_active_fn("quantile", 0.5)
    raw = count_cluster_activity(model, labels, loaders, active_fn=act)
    post = count_cluster_activity(
        model, labels, loaders, active_fn=act, activation_types=infer_activation_types(model, ["0"])
    )
    assert post.unit_counts["0"][:3].sum() == 0 and post.unit_counts["0"][3, 0] == 8
    assert raw.unit_counts["0"][:3].sum() > 0  # pre-activation quantile marks silent unit 2 on


def test_unit_top_k_equal_firing_rates_and_dead_units_off():
    from positronixlab.spacemath import score_unit_top_k

    torch.manual_seed(0)
    x = torch.relu(torch.randn(40, 10)) * torch.linspace(0.1, 5.0, 10)  # very different scales
    x[:, 3] = 0.0  # dead unit
    on = score_unit_top_k(x, top_k_factor=0.0, top_k_min=0.2) > 0  # K = 2 -> M = 8 per unit
    per_unit = on.sum(dim=0)
    assert per_unit[3] == 0
    alive = torch.arange(10) != 3
    assert bool((per_unit[alive] <= 8).all()) and int(per_unit[alive].max()) == 8


def test_participation_k_counts_equal_responders():
    from positronixlab.spacemath import participation_k, score_participation_k

    x = torch.zeros(3, 16)
    x[0, :4] = 1.0  # 4 equal -> K = 4
    x[1, 0] = 5.0  # one dominant -> K = 1
    x[2, :8] = 2.0  # 8 equal -> K = 8
    assert participation_k(x).tolist() == [4, 1, 8]
    on = score_participation_k(x) > 0
    assert on.sum(dim=1).tolist() == [4, 1, 8]
    # pre-activation: negatives don't count; zero guard keeps an all-negative row off
    neg = -torch.rand(2, 16)
    assert int((score_participation_k(neg, relu_zero_guard=True) > 0).sum()) == 0
