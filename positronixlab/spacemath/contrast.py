from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from positronixlab.spacemath.common import torch_compile
from positronixlab.spacemath.space_type import (
    SpaceType,
    distance_pairwise,
    space_is_cosine,
    space_normalize,
)


class ContrastResult(NamedTuple):
    """Unified output of any contrastive step over (K, U) scopes."""

    loss: Tensor          # scalar total contrastive loss
    loss_on: Tensor       # scalar active attraction term (or total CE)
    loss_off: Tensor      # scalar inactive repulsion term (0 for CE)
    centers_on: Tensor    # (bs, K, D) weighted centers of active units per scope
    centers_off: Tensor   # (bs, K, D) weighted centers of inactive units per scope
    mixed: Tensor         # (bs, K) 1.0 where scope has both active & inactive mass


def _scoped_weights_and_centers(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    eps: float = 1e-8,
):
    """Normalize active/inactive weights within each scope (K, U) and compute weighted centers (bs, K, D)."""
    M = scope_mask.unsqueeze(0)  # (1, K, U)
    w_on_k = w_on.unsqueeze(1) * M
    w_off_k = w_off.unsqueeze(1) * M

    mass_on = w_on_k.sum(dim=-1)
    mass_off = w_off_k.sum(dim=-1)
    mixed = ((mass_on > eps) & (mass_off > eps)).to(positions.dtype)

    w_on_norm = w_on_k / mass_on.clamp_min(eps).unsqueeze(-1)
    w_off_norm = w_off_k / mass_off.clamp_min(eps).unsqueeze(-1)

    centers_on = torch.matmul(w_on_norm, positions)    # (bs, K, D)
    centers_off = torch.matmul(w_off_norm, positions)  # (bs, K, D)
    return w_on_norm, w_off_norm, centers_on, centers_off, mixed


@torch_compile
def _distance_contrast_core(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    use_cosine: bool,
    use_log: bool,
    weight_on: float,
    weight_off: float,
    eps: float,
    anchor: bool = False,
) -> ContrastResult:
    """Compiled static-shape core for distance-based on/off contrast."""
    pos = F.normalize(positions, dim=-1, eps=eps) if use_cosine else positions
    w_on_norm, w_off_norm, centers_on, centers_off, mixed = _scoped_weights_and_centers(
        pos, w_on, w_off, scope_mask, eps=eps
    )
    space = SpaceType.COSINE if use_cosine else SpaceType.EUCLIDEAN
    ref = centers_on.detach() if anchor else centers_on
    d = distance_pairwise(ref, pos, space_type=space, eps=eps)  # (bs, K, U)

    dist_on = (w_on_norm * d).sum(dim=-1)
    dist_off = (w_off_norm * d).sum(dim=-1)

    m_count = mixed.sum().clamp_min(1.0)
    mean_on = (dist_on * mixed).sum() / m_count
    mean_off = (dist_off * mixed).sum() / m_count

    if use_log:
        loss_on = torch.log(1.0 + mean_on) * weight_on
        loss_off = torch.log(1.0 + mean_off) * weight_off
    else:
        loss_on = mean_on * weight_on
        loss_off = mean_off * weight_off

    loss = loss_on - loss_off
    return ContrastResult(loss, loss_on, loss_off, centers_on, centers_off, mixed)


def contrast_distance_log(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    *,
    space_type: str = SpaceType.COSINE,
    weight_on: float = 1.0,
    weight_off: float = 1.0,
    eps: float = 1e-8,
    anchor: bool = False,
    **kwargs,
) -> ContrastResult:
    """
    Vectorized distance-based on/off contrast with log damping (``anchor``: the active centre
    is a fixed point, stop-gradient, so the push moves only inactive units):
      loss = weight_on * log(1 + d_on) - weight_off * log(1 + d_off)
    """
    return _distance_contrast_core(
        positions,
        w_on,
        w_off,
        scope_mask,
        space_is_cosine(space_type),
        True,
        float(weight_on),
        float(weight_off),
        float(eps),
        bool(anchor),
    )


def contrast_distance_linear(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    *,
    space_type: str = SpaceType.COSINE,
    weight_on: float = 1.0,
    weight_off: float = 1.0,
    eps: float = 1e-8,
    anchor: bool = False,
    **kwargs,
) -> ContrastResult:
    """
    Vectorized distance-based on/off contrast without log damping (``anchor`` as above):
      loss = weight_on * d_on - weight_off * d_off
    """
    return _distance_contrast_core(
        positions,
        w_on,
        w_off,
        scope_mask,
        space_is_cosine(space_type),
        False,
        float(weight_on),
        float(weight_off),
        float(eps),
        bool(anchor),
    )


@torch_compile
def _softmax_ce_contrast_core(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    use_cosine: bool,
    tau: float,
    eps: float,
    anchor: bool = False,
) -> ContrastResult:
    """Compiled static-shape core for temperature-scaled softmax cross-entropy contrast."""
    space = SpaceType.COSINE if use_cosine else SpaceType.EUCLIDEAN
    P = space_normalize(positions, space_type=space, eps=eps)
    q, w_off_norm, centers_on, centers_off, mixed = _scoped_weights_and_centers(
        P, w_on, w_off, scope_mask, eps=eps
    )
    ref = centers_on.detach() if anchor else centers_on

    if use_cosine:
        C = F.normalize(ref, p=2, dim=-1, eps=eps)
        logits = torch.matmul(C, P.T) / tau
    else:
        d2 = (
            ref.pow(2).sum(dim=-1, keepdim=True)
            - 2.0 * torch.matmul(ref, P.T)
            + P.pow(2).sum(dim=-1)
        )
        logits = -d2.clamp_min(0.0) / tau

    neg = -torch.finfo(logits.dtype).max / 2.0
    logits = logits.masked_fill(scope_mask.unsqueeze(0) == 0, neg)
    logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    ce = -(q * logp).sum(dim=-1)  # (bs, K)

    loss = (ce * mixed).sum() / mixed.sum().clamp_min(1.0)
    zero = loss.new_zeros(())
    return ContrastResult(loss, loss, zero, centers_on, centers_off, mixed)


def contrast_softmax_ce(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    *,
    space_type: str = SpaceType.COSINE,
    tau: float = 0.1,
    eps: float = 1e-8,
    anchor: bool = False,
    **kwargs,
) -> ContrastResult:
    """
    Temperature-scaled softmax cross-entropy contrast per scope:
    pulls active units toward their scope center while pushing inactive units in the scope away.
    ``anchor``: the centre is a fixed prototype (stop-gradient).
    """
    return _softmax_ce_contrast_core(
        positions,
        w_on,
        w_off,
        scope_mask,
        space_is_cosine(space_type),
        float(tau),
        float(eps),
        bool(anchor),
    )


@torch_compile
def _simclr_contrast_core(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    use_cosine: bool,
    tau: float,
    eps: float,
    anchor: bool = False,
) -> ContrastResult:
    """Compiled static-shape core for temperature-scaled NT-Xent (SimCLR) contrast."""
    space = SpaceType.COSINE if use_cosine else SpaceType.EUCLIDEAN
    P = space_normalize(positions, space_type=space, eps=eps)
    q_on, q_off, centers_on, centers_off, mixed = _scoped_weights_and_centers(
        P, w_on, w_off, scope_mask, eps=eps
    )
    ref_on = centers_on.detach() if anchor else centers_on
    ref_off = centers_off.detach() if anchor else centers_off

    if use_cosine:
        C_on = F.normalize(ref_on, p=2, dim=-1, eps=eps)
        sim_pos = torch.matmul(C_on, P.T) / tau  # (bs, K, U)
        C_off = F.normalize(ref_off, p=2, dim=-1, eps=eps)
        sim_neg = torch.matmul(C_off, P.T) / tau
    else:
        d2_on = (
            ref_on.pow(2).sum(dim=-1, keepdim=True)
            - 2.0 * torch.matmul(ref_on, P.T)
            + P.pow(2).sum(dim=-1)
        )
        sim_pos = -d2_on.clamp_min(0.0) / tau
        d2_off = (
            ref_off.pow(2).sum(dim=-1, keepdim=True)
            - 2.0 * torch.matmul(ref_off, P.T)
            + P.pow(2).sum(dim=-1)
        )
        sim_neg = -d2_off.clamp_min(0.0) / tau

    neg_fill = -torch.finfo(sim_pos.dtype).max / 2.0
    in_scope = scope_mask.unsqueeze(0) > 0
    sim_pos_masked = sim_pos.masked_fill(~in_scope, neg_fill)
    sim_neg_masked = sim_neg.masked_fill(~in_scope, neg_fill)

    logp_on = sim_pos_masked - torch.logsumexp(sim_pos_masked, dim=-1, keepdim=True)
    logp_off = sim_neg_masked - torch.logsumexp(sim_neg_masked, dim=-1, keepdim=True)

    ce_on = -(q_on * logp_on).sum(dim=-1)
    ce_off = -(q_off * logp_off).sum(dim=-1)

    m_count = mixed.sum().clamp_min(1.0)
    loss_on = (ce_on * mixed).sum() / m_count
    loss_off = (ce_off * mixed).sum() / m_count
    loss = 0.5 * (loss_on + loss_off)
    return ContrastResult(loss, loss_on, loss_off, centers_on, centers_off, mixed)


def contrast_simclr(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    *,
    space_type: str = SpaceType.COSINE,
    tau: float = 0.1,
    eps: float = 1e-8,
    anchor: bool = False,
    **kwargs,
) -> ContrastResult:
    """Symmetric NT-Xent (SimCLR-style) contrast pulling active/inactive units to their centers
    (``anchor``: both centres are fixed prototypes, stop-gradient)."""
    return _simclr_contrast_core(
        positions,
        w_on,
        w_off,
        scope_mask,
        space_is_cosine(space_type),
        float(tau),
        float(eps),
        bool(anchor),
    )


@torch_compile
def _margin_contrast_core(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    use_cosine: bool,
    margin: float,
    weight_on: float,
    weight_off: float,
    eps: float,
    anchor: bool = False,
) -> ContrastResult:
    """Compiled static-shape core for bounded hinge/triplet margin contrast."""
    pos = F.normalize(positions, dim=-1, eps=eps) if use_cosine else positions
    w_on_norm, w_off_norm, centers_on, centers_off, mixed = _scoped_weights_and_centers(
        pos, w_on, w_off, scope_mask, eps=eps
    )
    space = SpaceType.COSINE if use_cosine else SpaceType.EUCLIDEAN
    ref = centers_on.detach() if anchor else centers_on
    d = distance_pairwise(ref, pos, space_type=space, eps=eps)  # (bs, K, U)

    dist_on = (w_on_norm * d).sum(dim=-1)
    dist_off = (w_off_norm * d).sum(dim=-1)

    hinge = (weight_on * dist_on - weight_off * dist_off + margin).clamp_min(0.0)
    m_count = mixed.sum().clamp_min(1.0)
    loss = (hinge * mixed).sum() / m_count
    loss_on = (dist_on * mixed).sum() / m_count * weight_on
    loss_off = (dist_off * mixed).sum() / m_count * weight_off
    return ContrastResult(loss, loss_on, loss_off, centers_on, centers_off, mixed)


def contrast_margin(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    *,
    space_type: str = SpaceType.EUCLIDEAN,
    margin: float = 1.0,
    weight_on: float = 1.0,
    weight_off: float = 1.0,
    eps: float = 1e-8,
    anchor: bool = False,
    **kwargs,
) -> ContrastResult:
    """Bounded hinge/triplet margin contrast preventing unbounded repulsion in Euclidean space
    (``anchor``: the active centre is a fixed point)."""
    return _margin_contrast_core(
        positions,
        w_on,
        w_off,
        scope_mask,
        space_is_cosine(space_type),
        float(margin),
        float(weight_on),
        float(weight_off),
        float(eps),
        bool(anchor),
    )


@torch_compile
def _spectral_contrast_core(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    use_cosine: bool,
    weight_on: float,
    weight_off: float,
    eps: float,
) -> ContrastResult:
    """Compiled static-shape core for the spectral contrastive loss on per-scope co-activation graphs."""
    P = F.normalize(positions, dim=-1, eps=eps) if use_cosine else positions
    _, _, centers_on, centers_off, mixed = _scoped_weights_and_centers(P, w_on, w_off, scope_mask, eps=eps)

    W = w_on.unsqueeze(1) * scope_mask.unsqueeze(0)  # (bs, K, U) in-scope active weights
    mass = W.sum(dim=-1)  # (bs, K)
    total = mass.pow(2).sum(dim=0)  # (K,) = sum_ij of the unnormalised in-scope graph
    valid = (total > eps).to(P.dtype)
    total_safe = total.clamp_min(eps)

    # trace(F^T A F) = sum_b ||sum_i W_bi f_i||^2 / total
    G = torch.matmul(W, P)  # (bs, K, D)
    attract = G.pow(2).sum(dim=-1).sum(dim=0) / total_safe  # (K,)

    # marginal p_i = sum_j A_ij ; repulsion ||F^T diag(p) F||_F^2
    p = (W * mass.unsqueeze(-1)).sum(dim=0) / total_safe.unsqueeze(-1)  # (K, U)
    M = torch.matmul(P.T.unsqueeze(0) * p.unsqueeze(1), P)  # (K, D, D)
    repel = M.pow(2).sum(dim=(-1, -2))  # (K,)

    n_valid = valid.sum().clamp_min(1.0)
    loss_on = -2.0 * weight_on * (attract * valid).sum() / n_valid
    loss_off = weight_off * (repel * valid).sum() / n_valid
    loss = loss_on + loss_off
    return ContrastResult(loss, loss_on, loss_off, centers_on, centers_off, mixed)


def contrast_spectral(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    *,
    space_type: str = SpaceType.COSINE,
    weight_on: float = 1.0,
    weight_off: float = 1.0,
    eps: float = 1e-8,
    **kwargs,
) -> ContrastResult:
    """
    Spectral contrastive loss (HaoChen et al., NeurIPS 2021) on the batch co-activation graph,
    one graph per scope k: A^k = W_k^T W_k / sum(W_k^T W_k), W_k = w_on restricted to scope k
    (cluster scope -> only within-cluster pairs), p^k = A^k 1:

        L_k = -2 * weight_on * trace(F^T A^k F) + weight_off * ||F^T diag(p^k) F||_F^2
            = -2 sum_ij A_ij f_i^T f_j + sum_ij p_i p_j (f_i^T f_j)^2   (weights = 1),

    averaged over scopes with active mass. Never materialises A (O(bs K U D + K U D^2)).
    The self-pairs (A_ii = sum_b w_bi^2) are kept, as in the population objective.
    Euclidean: the minimiser is `spacemath.spectral.spectral_embedding` (top eigenvectors of
    D^{-1/2} A D^{-1/2}). Cosine: f is L2-normalised, so the loss becomes a bounded
    co-activation-weighted cosine attraction plus a squared-cosine (degree-2) repulsion
    between frequently active units; the closed form is then only a reference, not the optimum.
    `loss_on` is the (negative) attraction term, `loss_off` the repulsion term, loss = sum.
    `w_off` only enters the reported scope centres.
    """
    return _spectral_contrast_core(
        positions,
        w_on,
        w_off,
        scope_mask,
        space_is_cosine(space_type),
        float(weight_on),
        float(weight_off),
        float(eps),
    )


@torch_compile
def _xclr_contrast_core(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    use_cosine: bool,
    tau: float,
    eps: float,
) -> ContrastResult:
    """Compiled static-shape core for X-CLR soft-target InfoNCE over unit pairs."""
    space = SpaceType.COSINE if use_cosine else SpaceType.EUCLIDEAN
    P = space_normalize(positions, space_type=space, eps=eps)
    _, _, centers_on, centers_off, mixed = _scoped_weights_and_centers(P, w_on, w_off, scope_mask, eps=eps)

    n_units = P.shape[0]
    eye = torch.eye(n_units, device=P.device, dtype=torch.bool)
    allowed = (torch.matmul(scope_mask.T, scope_mask) > 0) & ~eye  # same scope, j != i

    A = torch.matmul(w_on.T, w_on) * allowed.to(P.dtype)  # (U, U) in-scope co-activation
    row = A.sum(dim=1)
    q = A / row.clamp_min(eps).unsqueeze(1)

    if use_cosine:
        logits = torch.matmul(P, P.T) / tau
    else:
        sq = P.pow(2).sum(dim=-1)
        d2 = sq.unsqueeze(1) - 2.0 * torch.matmul(P, P.T) + sq.unsqueeze(0)
        logits = -d2.clamp_min(0.0) / tau
    neg = -torch.finfo(logits.dtype).max / 2.0
    logits = logits.masked_fill(~allowed, neg)
    logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    ce = -(q * logp).sum(dim=1)  # (U,)

    valid = (row > eps).to(P.dtype)
    per_scope_n = torch.matmul(scope_mask, valid)  # (K,)
    per_scope = torch.matmul(scope_mask, ce * valid) / per_scope_n.clamp_min(1.0)
    scope_valid = (per_scope_n > 0).to(P.dtype)
    loss = (per_scope * scope_valid).sum() / scope_valid.sum().clamp_min(1.0)
    zero = loss.new_zeros(())
    return ContrastResult(loss, loss, zero, centers_on, centers_off, mixed)


def contrast_xclr(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    *,
    space_type: str = SpaceType.COSINE,
    tau: float = 0.1,
    eps: float = 1e-8,
    **kwargs,
) -> ContrastResult:
    """
    X-CLR soft-target InfoNCE (Sobal et al., arXiv 2407.18134) over units. For each unit i
    with co-activation mass, target q_ij = A_ij / sum_{j != i} A_ij (A = w_on^T w_on, j in the
    scope of i, diagonal excluded) and

        CE_i = -sum_{j != i} q_ij log softmax_{j != i}(sim(f_i, f_j) / tau),

    sim = cosine (cosine geometry) or -||f_i - f_j||^2 (euclidean). Averaged over units within a
    scope, then over scopes. Scopes are assumed disjoint (global or cluster membership).
    O(U^2) memory. DCL decoupling (dropping the positive from the denominator) is not applied:
    with a soft target every j is partly positive, so there is no single positive to remove.
    """
    return _xclr_contrast_core(
        positions,
        w_on,
        w_off,
        scope_mask,
        space_is_cosine(space_type),
        float(tau),
        float(eps),
    )


CONTRASTS: dict[str, Callable[..., ContrastResult]] = {
    "distance_log": contrast_distance_log,
    "distance_linear": contrast_distance_linear,
    "softmax_ce": contrast_softmax_ce,
    "simclr": contrast_simclr,
    "margin": contrast_margin,
    "spectral": contrast_spectral,
    "xclr": contrast_xclr,
}


def get_contrast(name: str) -> Callable[..., ContrastResult]:
    """Look up a contrastive step function by name from `CONTRASTS` (``"bounded"``:
    ``spacemath.forces.contrast_bounded``, registered on first use: it imports this module)."""
    key = str(name).strip().lower()
    if key == "bounded" and key not in CONTRASTS:
        from positronixlab.spacemath.forces import contrast_bounded

        CONTRASTS["bounded"] = contrast_bounded
    if key not in CONTRASTS:
        raise KeyError(f"Unknown contrast '{name}'. Available: {sorted(CONTRASTS)}")
    return CONTRASTS[key]
