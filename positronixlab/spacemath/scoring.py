from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn

from positronixlab.spacemath.reducers import DEFAULT_REDUCER_BY_LAYER, get_reducer


def score_normalize_by_threshold(values: Tensor, threshold: Tensor, eps: float = 1e-8) -> Tensor:
    """
    Split `values` around `threshold` and scale:
      values >= threshold  ->  [0, 1]
      values <  threshold  -> [-1, 0)
    """
    idxs_on = values >= threshold
    idxs_off = ~idxs_on

    zeros = torch.zeros_like(values)
    scores_on = torch.where(idxs_on, values - threshold + eps, zeros)
    scores_off = torch.where(idxs_off, (values - threshold) - eps, zeros)

    scores_max = scores_on.amax(dim=1, keepdim=True).abs() + eps
    scores_min = scores_off.amin(dim=1, keepdim=True).abs() + eps
    return (scores_on / scores_max) + (scores_off / scores_min)


def score_quantile(
    values: Tensor,
    active_q: float = 0.8,
    eps: float = 1e-8,
    relu_zero_guard: bool = False,
    **kwargs,
) -> Tensor:
    """Per-sample quantile threshold normalization to [-1, 1]."""
    q = torch.quantile(values, active_q, interpolation="higher", dim=1, keepdim=True).detach()
    if relu_zero_guard:
        q = q.clamp_min(eps)
    return score_normalize_by_threshold(values, q, eps=eps)


def score_top_k(
    values: Tensor,
    active_q: float = 0.8,
    eps: float = 1e-8,
    relu_zero_guard: bool = False,
    **kwargs,
) -> Tensor:
    """
    Fast per-sample top-k threshold normalization to [-1, 1].
    Selects roughly the top `(1 - active_q)` fraction of units as active.
    """
    num_units = values.shape[1]
    k = max(1, min(num_units - 1, round((1.0 - active_q) * num_units)))
    topk_vals = torch.topk(values, k=k, dim=1, largest=True, sorted=True).values
    threshold = topk_vals[:, -1:].detach()
    if relu_zero_guard:
        threshold = threshold.clamp_min(eps)
    return score_normalize_by_threshold(values, threshold, eps=eps)


def score_zscore_row(
    values: Tensor,
    scale: float = 2.0,
    eps: float = 1e-8,
    **kwargs,
) -> Tensor:
    """Per-sample standardization across units mapped smoothly to (-1, 1) via tanh."""
    mean = values.mean(dim=1, keepdim=True)
    std = values.std(dim=1, keepdim=True, correction=0)
    z = (values - mean) / (std + eps)
    return torch.tanh(z / max(float(scale), eps))


def score_zscore_batch(
    values: Tensor,
    scale: float = 2.0,
    eps: float = 1e-8,
    **kwargs,
) -> Tensor:
    """Per-unit standardization across the batch mapped smoothly to (-1, 1) via tanh."""
    mean = values.mean(dim=0, keepdim=True)
    std = values.std(dim=0, keepdim=True, correction=0)
    z = (values - mean) / (std + eps)
    return torch.tanh(z / max(float(scale), eps))


def score_abs_max_row(
    values: Tensor,
    active_q: float = 0.8,
    eps: float = 1e-8,
    relu_zero_guard: bool = False,
    **kwargs,
) -> Tensor:
    """Unsigned magnitude quantile scoring for pre-activation / signed linear layers."""
    return score_quantile(
        values.abs(),
        active_q=active_q,
        eps=eps,
        relu_zero_guard=relu_zero_guard,
    )


def score_sign_preserving_row(
    values: Tensor,
    eps: float = 1e-8,
    **kwargs,
) -> Tensor:
    """
    Per-sample sign-preserving normalization around 0.0:
      positive values / max_row(pos)  in [0, 1]
      negative values / max_row(-neg) in [-1, 0)
    """
    pos = values.clamp_min(0.0)
    neg = (-values).clamp_min(0.0)
    pos_scale = pos.amax(dim=1, keepdim=True) + eps
    neg_scale = neg.amax(dim=1, keepdim=True) + eps
    return (pos / pos_scale) - (neg / neg_scale)


def score_sign_preserving_batch(
    values: Tensor,
    eps: float = 1e-8,
    **kwargs,
) -> Tensor:
    """
    Batch-level sign-preserving normalization around 0.0:
      positive values / max_batch(pos)  in [0, 1]
      negative values / max_batch(-neg) in [-1, 0)
    """
    pos = values.clamp_min(0.0)
    neg = (-values).clamp_min(0.0)
    pos_scale = pos.amax() + eps
    neg_scale = neg.amax() + eps
    return (pos / pos_scale) - (neg / neg_scale)


def score_softmax(values: Tensor, **kwargs) -> Tensor:
    """Argmax unit(s) = +1.0, all others = -1.0."""
    q = values.amax(dim=1, keepdim=True).detach()
    return torch.where(values >= q, torch.ones_like(values), -torch.ones_like(values))


SCORERS: dict[str, Callable[..., Tensor]] = {
    "quantile": score_quantile,
    "top_k": score_top_k,
    "sign_preserving_row": score_sign_preserving_row,
    "sign_preserving_batch": score_sign_preserving_batch,
    "softmax": score_softmax,
    "zscore_row": score_zscore_row,
    "zscore_batch": score_zscore_batch,
    "abs_max_row": score_abs_max_row,
}


def get_scorer(name: str) -> Callable[..., Tensor]:
    """Look up a scoring function by name from `SCORERS`."""
    key = str(name).strip().lower()
    if key not in SCORERS:
        raise KeyError(f"Unknown scorer '{name}'. Available: {sorted(SCORERS)}")
    return SCORERS[key]


def activations_to_scores(
    activations: Tensor,
    *,
    layer_type: str = "linear",
    score_method: str = "quantile",
    reducer: str | None = None,
    activation_fn: nn.Module | None = None,
    apply_activation: bool = False,
    active_q: float = 0.8,
    cnn_locality_weight: float = 0.5,
    spatial_radius: int = 3,
    numerosity_gamma: float = 0.25,
    score_scale: float = 2.0,
    relu_zero_guard: bool = False,
    eps: float = 1e-8,
) -> Tensor:
    """Convert raw layer activations into standardized [-1, 1] unit scores (bs, U)."""
    x = activations
    if apply_activation and activation_fn is not None:
        x = activation_fn(x)

    reducer_name = reducer or DEFAULT_REDUCER_BY_LAYER.get(str(layer_type).lower(), "linear")
    reducer_fn = get_reducer(reducer_name)
    values = reducer_fn(
        x,
        locality_weight=cnn_locality_weight,
        spatial_radius=spatial_radius,
        active_q=active_q,
        gamma=numerosity_gamma,
        eps=eps,
    )

    effective_method = (
        "softmax" if (apply_activation and isinstance(activation_fn, nn.Softmax)) else score_method
    )
    scorer_fn = get_scorer(effective_method)
    return scorer_fn(
        values,
        active_q=active_q,
        scale=score_scale,
        relu_zero_guard=relu_zero_guard,
        eps=eps,
    )
