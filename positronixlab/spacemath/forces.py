"""Bounded forces between unit positions and scope centres (``11_phase2_review_plan`` Step 2C).

Distances are chords on the sphere (``||x/|x| - c/|c|||``, in [0, 2]) and Euclidean
distances otherwise. With a force constant of 1 (the contrast weights scale it):

- **push** (inactive units, away from the active centre), safe distance ``sd``: constant force
  up to ``sd``, inverse-square beyond (gravity-like, repulsive), so the energy is bounded::

      L_off(d) = -d                     d <= sd
               = -sd (2 - sd / d)       d >  sd      (-> -2 sd as d -> inf)

- **pull** (active units, towards the active centre), inner horizon ``r``: constant force
  outside ``r``, fading as (d / r)^2 inside, so the centre is hard to reach and a module keeps
  a radius::

      L_on(d) = d - 2 r / 3             d >= r
              = d^3 / (3 r^2)           d <  r

Both are continuous with continuous first derivatives at ``sd`` and ``r``.

Scales: ``cluster_spacing(K, D)`` = distance between K roughly equidistant clusters in D
dimensions (sphere: the regular simplex chord for K <= D + 1, else cap packing); the
global scope uses ``sd = s`` and ``r = rho s``.
"""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F
from torch import Tensor

from positronixlab.spacemath.contrast import ContrastResult, _scoped_weights_and_centers
from positronixlab.spacemath.space_type import space_is_cosine


def push_energy(d: Tensor, safe_distance: float) -> Tensor:
    """Bounded repulsion energy ``L_off(d)`` (negative, >= -2 sd)."""
    sd = max(float(safe_distance), 1e-12)
    far = -sd * (2.0 - sd / d.clamp_min(sd))
    return torch.where(d <= sd, -d, far)


def pull_energy(d: Tensor, horizon: float) -> Tensor:
    """Attraction energy ``L_on(d)`` with a soft core of radius ``horizon``."""
    r = max(float(horizon), 1e-12)
    return torch.where(d >= r, d - 2.0 * r / 3.0, d.pow(3) / (3.0 * r * r))


def _cap_fraction(alpha: float, dim: int) -> float:
    """Fraction of the sphere S^{dim-1} inside a cap of angular radius ``alpha`` <= pi/2."""
    from scipy.special import betainc

    return 0.5 * float(betainc((dim - 1) / 2.0, 0.5, math.sin(alpha) ** 2))


@functools.lru_cache(maxsize=1024)
def sphere_spacing(n_clusters: int, dim: int) -> float:
    """Chord between neighbouring centres of ``n_clusters`` roughly equidistant points on the
    unit sphere in ``dim`` dimensions.

    K <= D + 1: the regular simplex, cos(theta) = -1 / (K - 1), chord = sqrt(2 K / (K - 1)).
    K > D + 1: cap packing, K caps of angular radius alpha cover the sphere's area
    (fraction 1 / K each), chord = 2 sin(alpha).
    """
    k, d = max(2, int(n_clusters)), max(1, int(dim))
    if d == 1:
        return 2.0
    if k <= d + 1:
        return math.sqrt(2.0 * k / (k - 1.0))
    target = 1.0 / k
    lo, hi = 0.0, math.pi / 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _cap_fraction(mid, d) < target:
            lo = mid
        else:
            hi = mid
    return 2.0 * math.sin(0.5 * (lo + hi))


def cluster_spacing(n_clusters: int, dim: int, space_type: str) -> float:
    """Spacing ``s(K, D)``: the sphere chord, or for Euclidean geometry the same chord at the
    radius sqrt(D) of N(0, I) points (the scale the Euclidean bound fixes)."""
    chord = sphere_spacing(n_clusters, dim)
    return chord if space_is_cosine(space_type) else chord * math.sqrt(dim)


def scope_distances(positions: Tensor, centers: Tensor, use_cosine: bool, eps: float) -> Tensor:
    """(bs, K, U) distances from scope centres (bs, K, D) to units (U, D): chord on the sphere."""
    if use_cosine:
        p = F.normalize(positions, dim=-1, eps=eps)
        c = F.normalize(centers, dim=-1, eps=eps)
        cos = torch.matmul(c, p.T).clamp(-1.0, 1.0)
        return torch.sqrt((2.0 - 2.0 * cos).clamp_min(eps * eps))
    return torch.cdist(centers, positions.unsqueeze(0).expand(centers.shape[0], -1, -1), p=2)


def contrast_bounded(
    positions: Tensor,
    w_on: Tensor,
    w_off: Tensor,
    scope_mask: Tensor,
    *,
    space_type: str = "cosine",
    weight_on: float = 1.0,
    weight_off: float = 1.0,
    safe_distance: float = 1.0,
    horizon: float = 0.25,
    anchor: bool = True,
    eps: float = 1e-8,
    **kwargs,
) -> ContrastResult:
    """On/off contrast with bounded forces (module docstring): active units are pulled to the
    weighted active centre of their scope, inactive ones pushed away from it.

    ``anchor``: the centre is a fixed point (stop-gradient), so the push moves only the
    inactive units and the active group is not dragged. ``loss_off`` is reported as a positive
    magnitude; ``loss = weight_on * on - weight_off * off``.
    """
    use_cosine = space_is_cosine(space_type)
    pos = F.normalize(positions, dim=-1, eps=eps) if use_cosine else positions
    w_on_norm, w_off_norm, centers_on, centers_off, mixed = _scoped_weights_and_centers(
        pos, w_on, w_off, scope_mask, eps=eps
    )
    c = centers_on.detach() if anchor else centers_on
    d = scope_distances(pos, c, use_cosine, eps)  # (bs, K, U)
    on = (w_on_norm * pull_energy(d, horizon)).sum(dim=-1)
    off = -(w_off_norm * push_energy(d, safe_distance)).sum(dim=-1)  # >= 0
    m_count = mixed.sum().clamp_min(1.0)
    loss_on = (on * mixed).sum() / m_count * float(weight_on)
    loss_off = (off * mixed).sum() / m_count * float(weight_off)
    return ContrastResult(loss_on - loss_off, loss_on, loss_off, centers_on, centers_off, mixed)


def centroid_push(centroids: Tensor, safe_distance: float, space_type: str, eps: float = 1e-8) -> Tensor:
    """Thomson-like spacing of cluster centroids (K, D): mean bounded push energy over pairs
    (negative; minimising spreads them to about ``safe_distance`` apart)."""
    k = centroids.shape[0]
    if k < 2:
        return centroids.new_zeros(())
    if space_is_cosine(space_type):
        c = F.normalize(centroids, dim=-1, eps=eps)
        d = torch.sqrt((2.0 - 2.0 * (c @ c.T).clamp(-1.0, 1.0)).clamp_min(eps * eps))
    else:
        d = torch.cdist(centroids, centroids, p=2)
    off_diag = ~torch.eye(k, dtype=torch.bool, device=centroids.device)
    return push_energy(d[off_diag], safe_distance).mean()


__all__ = [
    "centroid_push",
    "cluster_spacing",
    "contrast_bounded",
    "pull_energy",
    "push_energy",
    "scope_distances",
    "sphere_spacing",
]
