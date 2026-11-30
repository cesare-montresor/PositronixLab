from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from positronixlab.spacemath.sigreg import sigreg
from positronixlab.spacemath.space_type import (
    SpaceType,
    distance_elementwise,
    distance_pairwise,
    space_sigreg_prepare,
)


def _apply_repulsion_mode(dist: Tensor, repulsion_mode: str = "linear") -> Tensor:
    mode = str(repulsion_mode).strip().lower()
    if mode == "linear":
        return -dist
    if mode == "log":
        return -torch.log1p(dist.clamp_min(0.0))
    if mode == "exp":
        return torch.exp(-dist.clamp_min(0.0))
    raise ValueError(
        f"Unknown repulsion_mode '{repulsion_mode}'. Expected 'linear', 'log', or 'exp'."
    )


def loss_centers_repulsion(
    centers_on: Tensor,
    centers_off: Tensor,
    mixed: Tensor | None = None,
    *,
    space_type: str = SpaceType.COSINE,
    repulsion_mode: str = "linear",
    eps: float = 1e-8,
) -> Tensor:
    """
    Break symmetry between active and inactive centers on the same sample/scope.
    Returns a repulsion objective (minimizing pushes center_on and center_off apart).
    """
    dist = distance_elementwise(centers_on, centers_off, space_type=space_type, dim=-1, eps=eps)
    rep = _apply_repulsion_mode(dist, repulsion_mode=repulsion_mode)
    if mixed is not None:
        return (rep * mixed).sum() / mixed.sum().clamp_min(1.0)
    return rep.mean()


def loss_batch_repulsion(
    centers_on: Tensor,
    mixed: Tensor | None = None,
    *,
    space_type: str = SpaceType.COSINE,
    repulsion_mode: str = "linear",
    eps: float = 1e-8,
) -> Tensor:
    """
    Encourage different samples in the batch to occupy distinct regions.
    Returns mean pairwise repulsion across active batch centers.
    """
    if centers_on.ndim == 3:
        if mixed is not None:
            pts = centers_on[mixed > 0]
        else:
            pts = centers_on.reshape(-1, centers_on.shape[-1])
    else:
        pts = centers_on[mixed > 0] if mixed is not None else centers_on

    if pts.shape[0] <= 1:
        return centers_on.new_zeros(())
    dist = distance_pairwise(pts, pts, space_type=space_type, eps=eps)
    return _apply_repulsion_mode(dist, repulsion_mode=repulsion_mode).mean()


def loss_vicreg(
    x: Tensor,
    *,
    space_type: str = SpaceType.COSINE,
    var_weight: float = 1.0,
    cov_weight: float = 1.0,
    target_std: float = 1.0,
    eps: float = 1e-4,
) -> Tensor:
    """Deterministic O(ND + D^2) VICReg variance + off-diagonal covariance regularizer."""
    if x.ndim != 2 or x.shape[0] <= 1 or x.shape[1] < 1:
        return x.new_zeros(())
    z = space_sigreg_prepare(x, space_type=space_type, eps=1e-8)
    z = z - z.mean(dim=0, keepdim=True)
    n, d = z.shape
    var = z.var(dim=0, unbiased=True)
    std = torch.sqrt(var + eps)
    l_var = torch.relu(float(target_std) - std).mean()
    cov = (z.T @ z) / max(n - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    l_cov = off_diag.pow(2).sum() / float(d)
    return float(var_weight) * l_var + float(cov_weight) * l_cov


def loss_vicreg_centers(
    centers: Tensor,
    mixed: Tensor,
    *,
    space_type: str = SpaceType.COSINE,
    var_weight: float = 1.0,
    cov_weight: float = 1.0,
    target_std: float = 1.0,
    eps: float = 1e-4,
) -> Tensor:
    """Dynamic-shape VICReg applied only to active (mixed > 0) scope centers."""
    active_mask = mixed > 0
    if active_mask.sum() <= 1:
        return centers.new_zeros(())
    return loss_vicreg(
        centers[active_mask],
        space_type=space_type,
        var_weight=var_weight,
        cov_weight=cov_weight,
        target_std=target_std,
        eps=eps,
    )


def loss_sigreg(
    x: Tensor,
    *,
    space_type: str = SpaceType.COSINE,
    method: str = "weak",
    sketch_dim: int = 64,
    eps: float = 1e-8,
) -> Tensor:
    """
    Isotropic Gaussian regularization (SIGReg) on (M, D) vectors.
    Automatically rescales unit-norm vectors by sqrt(D) for cosine geometry.
    """
    if x.shape[0] <= 1:
        return x.new_zeros(())
    x_prep = space_sigreg_prepare(x, space_type=space_type, eps=eps)
    return sigreg(x_prep, sketch_dim=int(sketch_dim), method=str(method))


def loss_sigreg_centers(
    centers: Tensor,
    mixed: Tensor,
    *,
    space_type: str = SpaceType.COSINE,
    method: str = "weak",
    sketch_dim: int = 64,
    eps: float = 1e-8,
) -> Tensor:
    """
    Dynamic-shape SIGReg applied only to active (mixed > 0) scope centers.
    Keep outside compiled regions to avoid dynamic-shape graph breaks.
    """
    active_mask = mixed > 0
    if active_mask.sum() <= 1:
        return centers.new_zeros(())
    active_centers = centers[active_mask]
    return loss_sigreg(
        active_centers,
        space_type=space_type,
        method=method,
        sketch_dim=sketch_dim,
        eps=eps,
    )


def loss_layer_alignment(
    centers_per_layer: Sequence[Tensor] | Tensor,
    *,
    space_type: str = SpaceType.COSINE,
    eps: float = 1e-8,
) -> Tensor:
    """
    Cross-layer alignment loss: pulls per-layer active centers toward the
    mean active center across layers for each sample.
    """
    if isinstance(centers_per_layer, Tensor):
        stacked = centers_per_layer  # (L, bs, D)
    else:
        if len(centers_per_layer) == 0:
            return torch.tensor(0.0)
        if len(centers_per_layer) < 2:
            ref = centers_per_layer[0]
            return ref.new_zeros(())
        stacked = torch.stack(list(centers_per_layer), dim=0)

    mean_center = stacked.mean(dim=0, keepdim=True).expand_as(stacked)
    dist = distance_elementwise(stacked, mean_center, space_type=space_type, dim=-1, eps=eps)
    return dist.mean()


LOSSES: dict[str, Callable[..., Tensor]] = {
    "centers": loss_centers_repulsion,
    "batch": loss_batch_repulsion,
    "sigreg": loss_sigreg,
    "sigreg_centers": loss_sigreg_centers,
    "vicreg": loss_vicreg,
    "vicreg_centers": loss_vicreg_centers,
    "alignment": loss_layer_alignment,
}


def get_loss(name: str) -> Callable[..., Tensor]:
    """Look up an auxiliary loss function by name from `LOSSES`."""
    key = str(name).strip().lower()
    if key not in LOSSES:
        raise KeyError(f"Unknown loss '{name}'. Available: {sorted(LOSSES)}")
    return LOSSES[key]
