from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor


def split_active_group(scores: Tensor, threshold: float = 0.0) -> tuple[Tensor, Tensor]:
    """Split unit scores (bs, U) into boolean (idxs_on, idxs_off) masks."""
    idxs_on = scores >= threshold
    idxs_off = ~idxs_on
    return idxs_on, idxs_off


@torch.no_grad()
def stats_update_(stats: Tensor, scores: Tensor, threshold: float = 0.0) -> Tensor:
    """
    In-place update of running per-unit stats (U, 4):
      [:, 0] count_on
      [:, 1] count_off
      [:, 2] sum of positive scores (above threshold)
      [:, 3] sum of negative score magnitudes (below threshold)
    """
    idxs_on, idxs_off = split_active_group(scores, threshold=threshold)
    stats[:, 0] += idxs_on.sum(dim=0)
    stats[:, 1] += idxs_off.sum(dim=0)
    if threshold == 0.0:
        stats[:, 2] += (scores * idxs_on).clamp_min(0.0).sum(dim=0)
        stats[:, 3] += (-(scores * idxs_off)).clamp_min(0.0).sum(dim=0)
    else:
        stats[:, 2] += ((scores - threshold) * idxs_on).clamp_min(0.0).sum(dim=0)
        stats[:, 3] += ((threshold - scores) * idxs_off).clamp_min(0.0).sum(dim=0)
    return stats


@torch.no_grad()
def stats_update_ema_(
    ema_freq: Tensor,
    scores: Tensor,
    decay: float = 0.99,
    threshold: float = 0.0,
) -> Tensor:
    """In-place EMA update of per-unit activation rate `ema_freq: (U,)`."""
    idxs_on, _ = split_active_group(scores, threshold=threshold)
    batch_freq = idxs_on.to(dtype=ema_freq.dtype).mean(dim=0)
    ema_freq.mul_(float(decay)).add_(batch_freq, alpha=1.0 - float(decay))
    return ema_freq


def stats_activation_frequency(stats: Tensor) -> Tensor:
    """Per-unit activation frequency in [0, 1] from (U, 4) stats."""
    total = (stats[:, 0] + stats[:, 1]).clamp_min(1.0)
    return (stats[:, 0] / total).detach()


def mask_global_scope(
    num_units: int,
    device: torch.device,
    dtype: torch.dtype,
    unit_mask: Tensor | None = None,
) -> Tensor:
    """
    Build the global (1, U) scope mask.
    If `unit_mask` (U,) is provided (e.g. active cluster slots in OverSpace),
    inactive slots are masked to 0.
    """
    if unit_mask is not None:
        return unit_mask.to(device=device, dtype=dtype).reshape(1, num_units)
    return torch.ones(1, num_units, device=device, dtype=dtype)


def mask_cluster_membership(
    labels: Tensor | None,
    num_units: int | None = None,
    *,
    device: torch.device,
    dtype: torch.dtype,
    unit_mask: Tensor | None = None,
) -> Tensor | None:
    """
    Build a (K, U) one-hot cluster membership mask from integer labels (U,).
    Negative labels (e.g. -1 noise) are excluded. Returns None if K < 2.
    """
    if labels is None:
        return None
    lab = torch.as_tensor(labels, device=device).long().reshape(-1)
    if num_units is not None and lab.numel() != num_units:
        raise ValueError(f"Expected {num_units} cluster labels, got {lab.numel()}.")
    if lab.numel() == 0:
        return None
    valid_mask = lab >= 0
    unique_ids = torch.unique(lab[valid_mask])
    K = int(unique_ids.numel())
    if K < 2:
        return None
    mapped = torch.searchsorted(unique_ids, lab.clamp_min(int(unique_ids[0].item())))
    mapped = torch.where(valid_mask, mapped, torch.zeros_like(mapped))
    M = F.one_hot(mapped, K).T.to(dtype)  # (K, U)
    valid = valid_mask.to(dtype).unsqueeze(0)
    if unit_mask is not None:
        valid = valid * unit_mask.to(device=device, dtype=dtype).unsqueeze(0)
    return M * valid


def weight_raw(
    scores: Tensor,
    *,
    threshold: float = 0.0,
    **kwargs,
) -> tuple[Tensor, Tensor]:
    """Use raw score magnitudes for active/inactive weights (bs, U)."""
    if threshold == 0.0:
        w_on = scores.clamp_min(0.0)
        w_off = (-scores).clamp_min(0.0)
    else:
        idxs_on, idxs_off = split_active_group(scores, threshold=threshold)
        w_on = ((scores - threshold) * idxs_on).clamp_min(0.0)
        w_off = ((threshold - scores) * idxs_off).clamp_min(0.0)
    return w_on, w_off


def weight_inv_freq(
    scores: Tensor,
    *,
    stats: Tensor | None = None,
    freq: Tensor | None = None,
    freq_alpha: float = 0.5,
    threshold: float = 0.0,
    min_freq: float = 1e-3,
    **kwargs,
) -> tuple[Tensor, Tensor]:
    """IDF-like inverse-frequency weighting on active units so hubs don't dominate centers."""
    w_on, w_off = weight_raw(scores, threshold=threshold)
    if freq is None and stats is not None:
        freq = stats_activation_frequency(stats)
    if freq is not None and freq_alpha > 0.0:
        g = freq.clamp_min(min_freq).pow(-freq_alpha)
        w_on = w_on * (g / g.mean().clamp_min(1e-8))
    return w_on, w_off


def weight_ema_freq(
    scores: Tensor,
    *,
    ema_freq: Tensor | None = None,
    freq: Tensor | None = None,
    freq_alpha: float = 0.5,
    threshold: float = 0.0,
    min_freq: float = 1e-3,
    **kwargs,
) -> tuple[Tensor, Tensor]:
    """IDF-like inverse-frequency weighting on active units using EMA activation rates."""
    w_on, w_off = weight_raw(scores, threshold=threshold)
    effective_freq = ema_freq if ema_freq is not None else freq
    if effective_freq is not None and freq_alpha > 0.0:
        g = effective_freq.clamp_min(min_freq).pow(-freq_alpha)
        w_on = w_on * (g / g.mean().clamp_min(1e-8))
    return w_on, w_off


def weight_inv_freq_both(
    scores: Tensor,
    *,
    stats: Tensor | None = None,
    freq: Tensor | None = None,
    ema_freq: Tensor | None = None,
    freq_alpha: float = 0.5,
    threshold: float = 0.0,
    min_freq: float = 1e-3,
    **kwargs,
) -> tuple[Tensor, Tensor]:
    """Apply inverse-frequency scaling to `w_on` and complementary `(1 - f)^-alpha` scaling to `w_off`."""
    w_on, w_off = weight_raw(scores, threshold=threshold)
    effective_freq = ema_freq if ema_freq is not None else freq
    if effective_freq is None and stats is not None:
        effective_freq = stats_activation_frequency(stats)
    if effective_freq is not None and freq_alpha > 0.0:
        g_on = effective_freq.clamp_min(min_freq).pow(-freq_alpha)
        w_on = w_on * (g_on / g_on.mean().clamp_min(1e-8))
        g_off = (1.0 - effective_freq).clamp_min(min_freq).pow(-freq_alpha)
        w_off = w_off * (g_off / g_off.mean().clamp_min(1e-8))
    return w_on, w_off


def weight_uniform(
    scores: Tensor,
    *,
    threshold: float = 0.0,
    **kwargs,
) -> tuple[Tensor, Tensor]:
    """Binary uniform weights (1.0 for active/inactive units, ignoring magnitude)."""
    idxs_on, idxs_off = split_active_group(scores, threshold=threshold)
    return idxs_on.to(scores.dtype), idxs_off.to(scores.dtype)


def weight_phi(
    scores: Tensor,
    *,
    stats: Tensor | None = None,
    freq: Tensor | None = None,
    ema_freq: Tensor | None = None,
    threshold: float = 0.0,
    min_freq: float = 1e-3,
    phi_lambda: float | None = None,
    **kwargs,
) -> tuple[Tensor, Tensor]:
    """Chance-corrected (phi) weights: standardised on/off activity, split by sign.

    ``phi_lambda`` (ramp, ``LayerSpace`` passes the training progress): the weights are
    ``(1 - lambda) raw + lambda phi``, so training starts from the raw magnitudes, while the
    on-rates are still being estimated, and ends on pure phi. None: pure phi.

    With x_bi = 1[unit i on in sample b] and p_i its on-rate, z_bi = (x_bi - p_i) / sqrt(p_i (1 - p_i))
    and mean_b z_bi z_bj = phi_ij, the phi correlation of units i and j (the statistic the
    co-activation control clusters). Returns w_on = max(z, 0), w_off = max(-z, 0):

    - on:  sqrt((1 - p) / p)  -> a rarely active unit that fires is informative; an always-on
      unit gets ~0, so shared hubs no longer pull towards every module (raw and IDF weightings
      keep them at full weight);
    - off: sqrt(p / (1 - p))  -> a usually active unit that is silent is informative; a rare
      unit being off carries ~0.

    Pair terms: w_on^T w_on is the on/on part of phi's numerator (spectral, xclr), and the centre
    contrasts attract on/on and repel on/off pairs, phi's positive and negative parts.
    p_i: ``ema_freq`` (running rate), else ``freq``, else ``stats`` (cumulative counts), else the
    batch rate. Clamped to [min_freq, 1 - min_freq].
    """
    idxs_on, _ = split_active_group(scores, threshold=threshold)
    x = idxs_on.to(scores.dtype)
    p = ema_freq if ema_freq is not None else freq
    if p is None and stats is not None:
        p = stats_activation_frequency(stats)
    if p is None:
        p = x.mean(dim=0)
    p = p.detach().to(device=scores.device, dtype=scores.dtype).clamp(min_freq, 1.0 - min_freq)
    z = (x - p) / torch.sqrt(p * (1.0 - p))
    w_on, w_off = z.clamp_min(0.0), (-z).clamp_min(0.0)
    if phi_lambda is None:
        return w_on, w_off
    lam = min(max(float(phi_lambda), 0.0), 1.0)
    r_on, r_off = weight_raw(scores, threshold=threshold)
    return (1.0 - lam) * r_on + lam * w_on, (1.0 - lam) * r_off + lam * w_off


WEIGHTERS: dict[str, Callable[..., tuple[Tensor, Tensor]]] = {
    "raw": weight_raw,
    "inv_freq": weight_inv_freq,
    "ema_freq": weight_ema_freq,
    "inv_freq_both": weight_inv_freq_both,
    "uniform": weight_uniform,
    "phi": weight_phi,
}


def get_weighter(name: str) -> Callable[..., tuple[Tensor, Tensor]]:
    """Look up a weighting function by name from `WEIGHTERS`."""
    key = str(name).strip().lower()
    if key not in WEIGHTERS:
        raise KeyError(f"Unknown weighter '{name}'. Available: {sorted(WEIGHTERS)}")
    return WEIGHTERS[key]
