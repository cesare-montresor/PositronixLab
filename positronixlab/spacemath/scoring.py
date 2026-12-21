from __future__ import annotations

import math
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


def _guard_threshold(values: Tensor, threshold: Tensor, eps: float, relu_zero_guard: bool) -> Tensor:
    """Keep the on-threshold above zero where zero means "silent".

    Always on rows with no negative value (post-ReLU activations: a unit that outputs 0 is
    off, whatever the quantile says); everywhere with ``relu_zero_guard`` (pre-activations of
    a ReLU layer, where <= 0 means the unit will output 0).
    """
    if relu_zero_guard:
        return threshold.clamp_min(eps)
    nonneg = values.amin(dim=1, keepdim=True) >= 0
    return torch.where(nonneg, threshold.clamp_min(eps), threshold)


def _quantile_higher(values: Tensor, q: float) -> Tensor:
    """Per-row ``torch.quantile(values, q, interpolation="higher", dim=1, keepdim=True)``.

    Bit-identical (same element selected) via ``kthvalue``: no full sort and no 16M-element
    input limit. The rank replicates ``torch.quantile`` exactly: ``q`` rounded to the input
    dtype, then ``ceil(q * (n - 1))`` in double precision. Rows with a NaN return NaN.
    """
    n = values.shape[1]
    q_cast = float(torch.tensor(float(q), dtype=values.dtype))
    if not 0.0 <= q_cast <= 1.0:
        raise ValueError(f"quantile q must be in [0, 1], got {q}")
    k = int(math.ceil(q_cast * (n - 1))) + 1
    out = values.detach().kthvalue(k, dim=1, keepdim=True).values
    has_nan = values.detach().isnan().any(dim=1, keepdim=True)
    return torch.where(has_nan, torch.full_like(out, float("nan")), out)


def score_quantile(
    values: Tensor,
    active_q: float = 0.8,
    eps: float = 1e-8,
    relu_zero_guard: bool = False,
    **kwargs,
) -> Tensor:
    """Per-sample quantile threshold normalization to [-1, 1]."""
    q = _quantile_higher(values, active_q)
    q = _guard_threshold(values, q, eps, relu_zero_guard)
    return score_normalize_by_threshold(values, q, eps=eps)


TOP_K_MIN_RULES: tuple[str, ...] = ("one", "log2", "sqrt")


def relative_k(
    num_units: int,
    factor: float,
    k_min: str | float = "log2",
    k_max: float = 0.5,
) -> int:
    """Number of on-units per sample, relative to the layer width ``U``.

    ``K = K_min * (K_max / K_min) ** factor`` (geometric interpolation, ``factor`` in [0, 1]):
    ``factor`` keeps the same meaning across widths. ``K_min``: ``"one"`` (1), ``"log2"``
    (ceil(log2 U), about the fewest units of a distributed code), ``"sqrt"`` (ceil(sqrt U)) or a
    fraction of ``U``; ``K_max``: fraction of ``U`` (default half the layer). Clamped to
    [1, U - 1].
    """
    U = max(2, int(num_units))
    if isinstance(k_min, str):
        rule = k_min.strip().lower()
        if rule == "one":
            lo = 1.0
        elif rule == "log2":
            lo = float(math.ceil(math.log2(U)))
        elif rule == "sqrt":
            lo = float(math.ceil(math.sqrt(U)))
        else:
            lo = float(rule) * U  # numeric string, e.g. from a YAML
    else:
        lo = float(k_min) * U
    hi = max(float(k_max) * U, 1.0)
    lo = min(max(lo, 1.0), hi)
    t = min(max(float(factor), 0.0), 1.0)
    return max(1, min(U - 1, int(round(lo * (hi / lo) ** t))))


def score_top_k(
    values: Tensor,
    active_q: float = 0.8,
    eps: float = 1e-8,
    relu_zero_guard: bool = False,
    top_k_factor: float | None = None,
    top_k_min: str | float = "log2",
    top_k_max: float = 0.5,
    **kwargs,
) -> Tensor:
    """
    Fast per-sample top-k threshold normalization to [-1, 1] (``torch.topk``; cheaper than the
    quantile's sort). ``K``: from ``top_k_factor`` relative to the width (``relative_k``), or,
    when it is None, the top ``(1 - active_q)`` fraction of units.
    """
    num_units = values.shape[1]
    if top_k_factor is not None:
        k = relative_k(num_units, top_k_factor, top_k_min, top_k_max)
    else:
        k = max(1, min(num_units - 1, round((1.0 - active_q) * num_units)))
    topk_vals = torch.topk(values, k=k, dim=1, largest=True, sorted=True).values
    threshold = topk_vals[:, -1:].detach()
    threshold = _guard_threshold(values, threshold, eps, relu_zero_guard)
    return score_normalize_by_threshold(values, threshold, eps=eps)


def score_batch_top_k(
    values: Tensor,
    active_q: float = 0.8,
    eps: float = 1e-8,
    relu_zero_guard: bool = False,
    top_k_factor: float | None = None,
    top_k_min: str | float = "log2",
    top_k_max: float = 0.5,
    **kwargs,
) -> Tensor:
    """
    BatchTopK (Bussmann et al. 2024): one threshold for the batch, the (K x B)-th largest value,
    so samples average K on-units but each gets its own count (a sample with a strong response
    can have more on-units than a weak one). ``K`` as in ``score_top_k``.
    """
    B, num_units = values.shape
    if top_k_factor is not None:
        k = relative_k(num_units, top_k_factor, top_k_min, top_k_max)
    else:
        k = max(1, min(num_units - 1, round((1.0 - active_q) * num_units)))
    flat = values.reshape(-1)
    kth = torch.topk(flat, k=max(1, min(flat.numel(), k * B)), largest=True, sorted=False).values.min()
    threshold = kth.detach().reshape(1, 1).expand(B, 1)
    threshold = _guard_threshold(values, threshold, eps, relu_zero_guard)
    return score_normalize_by_threshold(values, threshold, eps=eps)


def score_unit_top_k(
    values: Tensor,
    active_q: float = 0.8,
    eps: float = 1e-8,
    relu_zero_guard: bool = False,
    top_k_factor: float | None = None,
    top_k_min: str | float = "log2",
    top_k_max: float = 0.5,
    **kwargs,
) -> Tensor:
    """
    Feature Choice (Ayonrinde 2024): each unit picks its top ``M = round(K x B / U)`` samples of
    the batch (one threshold per unit), so every unit fires at the same rate ``K / U`` and the
    batch still holds ``K x B`` on-entries, as in ``top_k``. Frequent units can no longer look
    co-active with everything; a unit that never fires stays off (zero guard). ``K`` as in
    ``score_top_k``.
    """
    B, num_units = values.shape
    if top_k_factor is not None:
        k = relative_k(num_units, top_k_factor, top_k_min, top_k_max)
    else:
        k = max(1, min(num_units - 1, round((1.0 - active_q) * num_units)))
    m = max(1, min(B, round(k * B / num_units)))
    threshold = torch.topk(values, k=m, dim=0, largest=True, sorted=True).values[-1:].detach()  # (1, U)
    if relu_zero_guard or bool(values.amin() >= 0):
        threshold = threshold.clamp_min(eps)
    return score_normalize_by_threshold(values, threshold, eps=eps)


def participation_k(values: Tensor, eps: float = 1e-8) -> Tensor:
    """Per-sample number of on-units, the participation ratio of the positive part:
    ``K_i = (sum a+)^2 / sum (a+)^2`` (= m when m units share the response equally, about 1
    when one unit dominates). Parameter-free, as AdaptiveK (Yao et al. 2025) sets K from each
    input's own complexity. Returns a (B,) long tensor in [1, U - 1]."""
    pos = values.clamp_min(0.0)
    pr = pos.sum(dim=1).square() / (pos.square().sum(dim=1) + eps)
    return pr.round().long().clamp(1, max(1, values.shape[1] - 1))


def score_participation_k(
    values: Tensor,
    eps: float = 1e-8,
    relu_zero_guard: bool = False,
    **kwargs,
) -> Tensor:
    """Per-sample top-K with ``K_i = participation_k`` (no K to tune): the sample's effective
    number of responding units is on."""
    k = participation_k(values, eps).unsqueeze(1)  # (B, 1)
    sorted_vals = torch.sort(values, dim=1, descending=True).values
    threshold = sorted_vals.gather(1, k - 1).detach()
    threshold = _guard_threshold(values, threshold, eps, relu_zero_guard)
    return score_normalize_by_threshold(values, threshold, eps=eps)


def _silent_off(values: Tensor, scores: Tensor, eps: float) -> Tensor:
    """On non-negative (post-ReLU) input a silent unit is off, even when its z-score is 0
    (e.g. a unit silent on the whole batch): the on/off split counts a score of 0 as on."""
    if values.amin() < 0:
        return scores
    return torch.where(values <= eps, scores.clamp_max(-eps), scores)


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
    return _silent_off(values, torch.tanh(z / max(float(scale), eps)), eps)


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
    return _silent_off(values, torch.tanh(z / max(float(scale), eps)), eps)


def _sign_preserving(values: Tensor, pos_scale: Tensor, neg_scale: Tensor, eps: float) -> Tensor:
    pos = values.clamp_min(0.0)
    if values.amin() >= 0:
        # ReLU output: no negative side; a silent unit is off, all silent units alike.
        return torch.where(pos > eps, pos / (pos_scale + eps), torch.full_like(pos, -1.0))
    neg = (-values).clamp_min(0.0)
    return pos / (pos_scale + eps) - neg / (neg_scale + eps)


def score_sign_preserving_row(values: Tensor, eps: float = 1e-8, **kwargs) -> Tensor:
    """
    Sign-preserving normalization around 0.0, scaled per sample (LayerNorm-like):
      positive values / max_row(pos)  in [0, 1]
      negative values / max_row(-neg) in [-1, 0)

    On pre-activations the off side is how strongly a unit is driven below its threshold.
    On ReLU outputs (no negative value) firing units are scaled the same way and every silent
    unit scores -1 (registered as ``firing_row``).
    """
    pos = values.clamp_min(0.0).amax(dim=1, keepdim=True)
    neg = (-values).clamp_min(0.0).amax(dim=1, keepdim=True)
    return _sign_preserving(values, pos, neg, eps)


def score_sign_preserving_unit(values: Tensor, eps: float = 1e-8, **kwargs) -> Tensor:
    """As ``sign_preserving_row``, scaled per unit across the batch (BatchNorm-like): each unit
    is measured against its own range, so units of large scale do not dominate."""
    pos = values.clamp_min(0.0).amax(dim=0, keepdim=True)
    neg = (-values).clamp_min(0.0).amax(dim=0, keepdim=True)
    return _sign_preserving(values, pos, neg, eps)


EMA_REFERENCE_BATCH = 256
"""EMA horizons are defined in samples: a decay ``d`` is the per-batch decay at this batch
size, and a batch of ``B`` samples decays by ``d ** (B / EMA_REFERENCE_BATCH)``."""


def batch_decay(decay: float, batch_size: int, reference: int = EMA_REFERENCE_BATCH) -> float:
    """Per-batch EMA decay for ``batch_size`` samples, from the decay at ``reference`` samples."""
    return float(decay) ** (max(1, int(batch_size)) / float(reference))


def score_sign_preserving_unit_running(
    values: Tensor,
    eps: float = 1e-8,
    state: dict[str, Tensor] | None = None,
    scale_decay: float = 0.99,
    **kwargs,
) -> Tensor:
    """As ``sign_preserving_unit``, but each unit's positive / negative scale is a running EMA
    of its per-batch maxima, kept across batches and epochs in ``state`` (seeded from the first
    batch; ``scale_decay`` per 256 samples, see ``batch_decay``). The unit is measured against
    its own habits over the data seen so far, not against the current batch, so a sample's
    score does not depend on which other samples share its batch. On/off is the sign (firing on
    ReLU output) as in every sign-preserving scorer; scores are clipped to [-1, 1].
    Without ``state`` it is ``sign_preserving_unit``.
    """
    pos_b = values.detach().clamp_min(0.0).amax(dim=0)
    neg_b = (-values.detach()).clamp_min(0.0).amax(dim=0)
    if state is None:
        pos, neg = pos_b, neg_b
    else:
        with torch.no_grad():
            if "pos" not in state:
                state["pos"], state["neg"] = pos_b.clone(), neg_b.clone()
            else:
                d = batch_decay(scale_decay, values.shape[0])
                state["pos"].mul_(d).add_(pos_b, alpha=1.0 - d)
                state["neg"].mul_(d).add_(neg_b, alpha=1.0 - d)
        pos, neg = state["pos"], state["neg"]
    return _sign_preserving(values, pos.unsqueeze(0), neg.unsqueeze(0), eps).clamp(-1.0, 1.0)


def score_minmax_top_k(
    values: Tensor,
    active_q: float = 0.8,
    eps: float = 1e-8,
    relu_zero_guard: bool = False,
    top_k_factor: float | None = None,
    top_k_min: str | float = "log2",
    top_k_max: float = 0.5,
    state: dict[str, Tensor] | None = None,
    scale_decay: float = 0.99,
    **kwargs,
) -> Tensor:
    """Each unit rescaled to its own range, then the per-sample top-k (``score_top_k``).

    A unit's value becomes ``(x - lo) / (hi - lo)`` with ``lo`` / ``hi`` its running minimum and
    maximum (EMA of the per-batch extremes in ``state``, ``scale_decay`` per 256 samples; per batch
    without state), clipped to [0, 1]: a rare, strong unit counts as much as a weak one when it is
    near its own peak, and a sample's winners are the units closest to their own peaks. On ReLU
    output a silent unit stays 0 (its minimum is 0).
    """
    lo_b = values.detach().amin(dim=0)
    hi_b = values.detach().amax(dim=0)
    if state is None:
        lo, hi = lo_b, hi_b
    else:
        with torch.no_grad():
            if "lo" not in state:
                state["lo"], state["hi"] = lo_b.clone(), hi_b.clone()
            else:
                d = batch_decay(scale_decay, values.shape[0])
                state["lo"].mul_(d).add_(lo_b, alpha=1.0 - d)
                state["hi"].mul_(d).add_(hi_b, alpha=1.0 - d)
        lo, hi = state["lo"], state["hi"]
    rescaled = ((values - lo.unsqueeze(0)) / (hi - lo).clamp_min(eps).unsqueeze(0)).clamp(0.0, 1.0)
    return score_top_k(rescaled, active_q=active_q, eps=eps, relu_zero_guard=relu_zero_guard,
                       top_k_factor=top_k_factor, top_k_min=top_k_min, top_k_max=top_k_max)


def signed_power_transform(values: Tensor) -> Tensor:
    """x -> x |x|: monotone, so the order of units (top-k, sign) is kept while large responses
    are stretched relative to small ones."""
    return values * values.abs()


def score_sign_preserving_batch(values: Tensor, eps: float = 1e-8, **kwargs) -> Tensor:
    """As ``sign_preserving_row``, one scale for the whole batch: samples with stronger
    responses weigh more."""
    pos = values.clamp_min(0.0).amax()
    neg = (-values).clamp_min(0.0).amax()
    return _sign_preserving(values, pos, neg, eps)


def score_softmax(values: Tensor, **kwargs) -> Tensor:
    """Argmax unit(s) = +1.0, all others = -1.0."""
    q = values.amax(dim=1, keepdim=True).detach()
    return torch.where(values >= q, torch.ones_like(values), -torch.ones_like(values))


SCORERS: dict[str, Callable[..., Tensor]] = {
    "quantile": score_quantile,
    "top_k": score_top_k,
    "sign_preserving_row": score_sign_preserving_row,
    "sign_preserving_batch": score_sign_preserving_batch,
    "sign_preserving_unit": score_sign_preserving_unit,
    "sign_preserving_unit_running": score_sign_preserving_unit_running,
    "batch_top_k": score_batch_top_k,
    "unit_top_k": score_unit_top_k,
    "minmax_top_k": score_minmax_top_k,
    "participation_k": score_participation_k,
    # ReLU-output names of the same scorers (they score silent units -1 on non-negative input)
    "firing_row": score_sign_preserving_row,
    "firing_unit": score_sign_preserving_unit,
    "firing_unit_running": score_sign_preserving_unit_running,
    "firing_batch": score_sign_preserving_batch,
    "softmax": score_softmax,
    "zscore_row": score_zscore_row,
    "zscore_batch": score_zscore_batch,
}


def get_scorer(name: str) -> Callable[..., Tensor]:
    """Look up a scoring function by name from `SCORERS`."""
    key = str(name).strip().lower()
    if key not in SCORERS:
        raise KeyError(f"Unknown scorer '{name}'. Available: {sorted(SCORERS)}")
    return SCORERS[key]


def scorer_reducer_kwargs(
    *,
    active_q: float = 0.8,
    cnn_locality_weight: float = 0.5,
    spatial_radius: int = 3,
    numerosity_gamma: float = 0.25,
    gem_p: float = 3.0,
    eps: float = 1e-8,
    **_ignored: object,
) -> dict[str, float | int]:
    """Reducer keyword arguments derived from scorer settings, as ``activations_to_scores``
    passes them (``locality_weight``, ``spatial_radius``, ``active_q``, ``gamma``, ``gem_p``,
    ``eps``).
    Extra scorer-only keys (``top_k_factor``, ``relu_zero_guard``...) are ignored, so a full
    scorer kwargs dict can be passed through."""
    return {
        "locality_weight": cnn_locality_weight,
        "spatial_radius": spatial_radius,
        "active_q": active_q,
        "gamma": numerosity_gamma,
        "gem_p": gem_p,
        "eps": eps,
    }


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
    gem_p: float = 3.0,
    score_scale: float = 2.0,
    relu_zero_guard: bool = False,
    top_k_factor: float | None = None,
    top_k_min: str | float = "log2",
    top_k_max: float = 0.5,
    eps: float = 1e-8,
    pre_reduced: bool = False,
    signed_power: bool = False,
    scorer_state: dict[str, Tensor] | None = None,
    scale_decay: float = 0.99,
) -> Tensor:
    """Convert raw layer activations into standardized [-1, 1] unit scores (bs, U).

    ``signed_power``: score ``x |x|`` instead of ``x`` (after the activation and reducer).
    ``scorer_state`` / ``scale_decay``: running state of stateful scorers
    (``sign_preserving_unit_running``, ``minmax_top_k``), owned by the caller, one dict per layer.

    ``pre_reduced=True``: ``activations`` are already the (bs, U) unit values of a readout
    (``modularobserver.make_readout_transform``: norm, activation and spatial reducer applied
    at capture), so neither ``activation_fn`` nor a reducer is applied again; only the scorer
    runs. ``layer_type`` and ``reducer`` are then ignored.
    """
    x = activations
    if pre_reduced:
        if x.ndim != 2:
            raise ValueError(f"pre_reduced activations must be (bs, U), got shape {tuple(x.shape)}")
        values = x
    else:
        if apply_activation and activation_fn is not None:
            x = activation_fn(x)

        reducer_name = reducer or DEFAULT_REDUCER_BY_LAYER.get(str(layer_type).lower(), "linear")
        reducer_fn = get_reducer(reducer_name)
        values = reducer_fn(
            x,
            **scorer_reducer_kwargs(
                active_q=active_q,
                cnn_locality_weight=cnn_locality_weight,
                spatial_radius=spatial_radius,
                numerosity_gamma=numerosity_gamma,
                gem_p=gem_p,
                eps=eps,
            ),
        )

    if signed_power:
        values = signed_power_transform(values)

    effective_method = (
        "softmax"
        if (not pre_reduced and apply_activation and isinstance(activation_fn, nn.Softmax))
        else score_method
    )
    scorer_fn = get_scorer(effective_method)
    return scorer_fn(
        values,
        active_q=active_q,
        scale=score_scale,
        relu_zero_guard=relu_zero_guard,
        top_k_factor=top_k_factor,
        top_k_min=top_k_min,
        top_k_max=top_k_max,
        eps=eps,
        state=scorer_state,
        scale_decay=scale_decay,
    )
