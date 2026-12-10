from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from positronixlab.spacemath.sigreg import sigreg
from positronixlab.spacemath.space_type import (
    SpaceType,
    distance_elementwise,
    distance_pairwise,
    space_is_cosine,
    space_normalize,
    space_sigreg_prepare,
)
from positronixlab.spacemath.uniformity import uniformity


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
    pts = centers_on.reshape(-1, centers_on.shape[-1]) if centers_on.ndim == 3 else centers_on
    if mixed is None:
        if pts.shape[0] <= 1:
            return centers_on.new_zeros(())
        dist = distance_pairwise(pts, pts, space_type=space_type, eps=eps)
        return _apply_repulsion_mode(dist, repulsion_mode=repulsion_mode).mean()

    # Static-shape masked mean over active pairs (no boolean indexing: no host sync,
    # compile-friendly). Equals the mean over ``pts[mixed > 0]`` pairs; 0 if <= 1 active.
    active = (mixed > 0).reshape(-1)
    count = active.sum().to(pts.dtype)
    dist = distance_pairwise(pts, pts, space_type=space_type, eps=eps)
    rep = _apply_repulsion_mode(dist, repulsion_mode=repulsion_mode)
    pair = active.unsqueeze(1) & active.unsqueeze(0)
    mean = torch.where(pair, rep, torch.zeros_like(rep)).sum() / (count * count).clamp_min(1.0)
    return torch.where(count > 1, mean, torch.zeros_like(mean))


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


def loss_sigreg_clusters(
    positions: Tensor,
    labels: Tensor | None,
    *,
    space_type: str = SpaceType.COSINE,
    method: str = "weak",
    sketch_dim: int = 64,
    min_cluster_size: int = 8,
    eps: float = 1e-8,
) -> Tensor:
    """
    Two-scope SIGReg on (U, D) positions given (U,) cluster labels (-1 = noise, ignored):

    - between: SIGReg on the K cluster centroids (needs K >= 2);
    - within: for every cluster with >= `min_cluster_size` members, SIGReg on its points centred on
      the cluster mean and rescaled to mean squared norm D, so only the *shape* (isotropy) of the
      cluster is regularised, not its spread (which would fight cluster tightness); averaged over
      clusters.

    Returns 0.5 * (between + mean within) when both exist, else the available one. Falls back to
    plain SIGReg on all positions when no label is valid or no term applies (e.g. before the
    first clustering). Cosine geometry works on L2-normalised positions. Eager (dynamic shapes).
    """
    if labels is None:
        return loss_sigreg(positions, space_type=space_type, method=method, sketch_dim=sketch_dim, eps=eps)
    lab = torch.as_tensor(labels, device=positions.device).long().reshape(-1)
    if lab.numel() != positions.shape[0]:
        raise ValueError(f"Expected {positions.shape[0]} cluster labels, got {lab.numel()}.")
    valid = lab >= 0
    if not bool(valid.any()):
        return loss_sigreg(positions, space_type=space_type, method=method, sketch_dim=sketch_dim, eps=eps)

    x = space_normalize(positions, space_type=space_type, eps=eps)[valid]
    _, inv, counts = torch.unique(lab[valid], return_inverse=True, return_counts=True)
    num_clusters, dim = int(counts.numel()), x.shape[1]
    sums = x.new_zeros(num_clusters, dim).index_add(0, inv, x)
    centroids = sums / counts.to(x.dtype).unsqueeze(1)

    between: Tensor | None = None
    if num_clusters >= 2:
        between = loss_sigreg(centroids, space_type=space_type, method=method, sketch_dim=sketch_dim, eps=eps)

    within_terms: list[Tensor] = []
    min_size = max(2, int(min_cluster_size))
    for k, n_k in enumerate(counts.tolist()):
        if n_k < min_size:
            continue
        r = x[inv == k] - centroids[k]
        r = r * torch.rsqrt(r.pow(2).sum(dim=1).mean() / dim + eps)
        within_terms.append(sigreg(r, sketch_dim=int(sketch_dim), method=str(method)))

    if between is not None and within_terms:
        return 0.5 * (between + torch.stack(within_terms).mean())
    if between is not None:
        return between
    if within_terms:
        return torch.stack(within_terms).mean()
    return loss_sigreg(positions, space_type=space_type, method=method, sketch_dim=sketch_dim, eps=eps)


def loss_uniformity(
    x: Tensor,
    *,
    kernel: str = "gaussian",
    t: float | None = None,
    degree: int = 2,
    eps: float = 1e-8,
    **kwargs,
) -> Tensor:
    """
    Deterministic kernel uniformity of the L2-normalised rows of x (M, D) on the sphere
    (exact over all pairs, both geometries): 'gaussian' = Wang-Isola log-mean-exp (t default 2),
    'heat' / 'bandlimited' = normalised zonal MMD to Unif(S^{D-1}) (see `spacemath.uniformity`).
    """
    if x.shape[0] <= 1:
        return x.new_zeros(())
    return uniformity(x, kernel=kernel, t=t, degree=degree, eps=eps)


def loss_uniformity_centers(
    centers: Tensor,
    mixed: Tensor,
    *,
    kernel: str = "gaussian",
    t: float | None = None,
    degree: int = 2,
    eps: float = 1e-8,
    **kwargs,
) -> Tensor:
    """Dynamic-shape kernel uniformity applied only to active (mixed > 0) scope centers."""
    active_mask = mixed > 0
    if active_mask.sum() <= 1:
        return centers.new_zeros(())
    return loss_uniformity(centers[active_mask], kernel=kernel, t=t, degree=degree, eps=eps)


STIMULUS_REGS: tuple[str, ...] = ("none", "sigreg_weak", "sigreg_strong", "susreg", "bandlimited")
BETWEEN_REGS: tuple[str, ...] = ("none", "bounded_push", "sigreg_weak", "uniformity")
WITHIN_REGS: tuple[str, ...] = ("none", "radius_sigreg")


def loss_stimulus_reg(
    centers: Tensor,
    mixed: Tensor,
    method: str,
    *,
    space_type: str = SpaceType.COSINE,
    sketch_dim: int = 64,
    degree: int = 2,
    eps: float = 1e-8,
) -> Tensor:
    """Stimulus level: spread the per-sample active centres (``centers`` (bs, K, D) where
    ``mixed``). ``sigreg_weak`` / ``sigreg_strong``: SIGReg to N(0, I) (sphere: rescaled by
    sqrt(D)); ``susreg``: SIGReg to the uniform sphere; ``bandlimited``: band-limited MMD to the
    uniform sphere (degree ``degree``). ``none``: 0."""
    key = str(method).strip().lower()
    if key == "none":
        return centers.new_zeros(())
    if key in ("sigreg_weak", "sigreg_strong", "susreg"):
        sig = {"sigreg_weak": "weak", "sigreg_strong": "strong", "susreg": "sphere"}[key]
        return loss_sigreg_centers(centers, mixed, space_type=space_type, method=sig, sketch_dim=sketch_dim, eps=eps)
    if key == "bandlimited":
        return loss_uniformity_centers(centers, mixed, kernel="bandlimited", degree=degree, eps=eps)
    raise ValueError(f"Unknown stimulus regulariser {method!r}; expected one of {STIMULUS_REGS}")


def cluster_centroids(positions: Tensor, labels: Tensor, space_type: str = SpaceType.COSINE, eps: float = 1e-8) -> Tensor:
    """(K, D) mean of each cluster's (normalised, on the sphere) positions, labels >= 0 in
    increasing order; carries gradients, so moving a centroid moves its cluster rigidly."""
    lab = torch.as_tensor(labels, device=positions.device).long().reshape(-1)
    valid = lab >= 0
    if not bool(valid.any()):
        return positions.new_zeros(0, positions.shape[1])
    x = space_normalize(positions, space_type=space_type, eps=eps)[valid]
    _, inv, counts = torch.unique(lab[valid], return_inverse=True, return_counts=True)
    sums = x.new_zeros(int(counts.numel()), x.shape[1]).index_add(0, inv, x)
    return sums / counts.to(x.dtype).unsqueeze(1)


def loss_between_clusters(
    positions: Tensor,
    labels: Tensor | None,
    method: str,
    *,
    space_type: str = SpaceType.COSINE,
    safe_distance: float = 1.0,
    sketch_dim: int = 64,
    kernel: str = "gaussian",
    t: float | None = None,
    degree: int = 2,
    eps: float = 1e-8,
) -> Tensor:
    """Between clusters: spread the cluster centroids. ``bounded_push``: Thomson-like bounded
    push at ``safe_distance`` (``spacemath.forces.centroid_push``); ``sigreg_weak``: SIGReg
    (covariance) on the centroids; ``uniformity``: kernel uniformity of the centroids on the
    sphere. 0 with fewer than two clusters or ``none``."""
    key = str(method).strip().lower()
    if key == "none" or labels is None:
        return positions.new_zeros(())
    cents = cluster_centroids(positions, labels, space_type=space_type, eps=eps)
    if cents.shape[0] < 2:
        return positions.new_zeros(())
    if key == "bounded_push":
        from positronixlab.spacemath.forces import centroid_push

        return centroid_push(cents, safe_distance, space_type, eps=eps)
    if key == "sigreg_weak":
        return loss_sigreg(cents, space_type=space_type, method="weak", sketch_dim=sketch_dim, eps=eps)
    if key == "uniformity":
        return loss_uniformity(cents, kernel=kernel, t=t, degree=degree, eps=eps)
    raise ValueError(f"Unknown between-cluster regulariser {method!r}; expected one of {BETWEEN_REGS}")


def _tangent_basis(mu: Tensor) -> Tensor:
    """(D, D - 1) orthonormal basis of the tangent space of the unit sphere at ``mu`` (D,)."""
    d = mu.shape[0]
    m = torch.cat([mu.unsqueeze(1), torch.eye(d, device=mu.device, dtype=mu.dtype)], dim=1)
    q, _ = torch.linalg.qr(m)
    return q[:, 1:d]


def loss_within_radius(
    positions: Tensor,
    labels: Tensor | None,
    *,
    radius: float,
    coherent: Tensor | None = None,
    space_type: str = SpaceType.COSINE,
    method: str = "weak",
    min_members: int = 8,
    sketch_dim: int = 64,
    eps: float = 1e-8,
) -> Tensor:
    """Within clusters: each cluster's (coherent) members as an isotropic Gaussian of radius
    ``radius`` around their mean (SIGReg ``method`` to N(0, I) of the scaled residuals).

    Residuals live in the tangent space at the mean direction on the sphere (D - 1 dims), in
    R^D otherwise, and are scaled by sqrt(dims) / radius, so the typical distance from the
    centre is ``radius``: the cluster neither collapses to a point nor spreads past its share of
    the space. Members: ``labels == k`` and ``coherent`` (units that are on when their cluster is
    active); clusters with fewer than ``min_members`` are skipped. Before the first clustering
    (no valid label): plain SIGReg on all positions. Mean over clusters; 0 if none qualifies.
    """
    if labels is None or not bool((torch.as_tensor(labels) >= 0).any()):
        return loss_sigreg(positions, space_type=space_type, method=method, sketch_dim=sketch_dim, eps=eps)
    lab = torch.as_tensor(labels, device=positions.device).long().reshape(-1)
    keep = lab >= 0
    if coherent is not None:
        keep = keep & coherent.to(device=positions.device, dtype=torch.bool).reshape(-1)
    use_cosine = space_is_cosine(space_type)
    x_all = space_normalize(positions, space_type=space_type, eps=eps)
    r = max(float(radius), 1e-6)
    terms: list[Tensor] = []
    for k in torch.unique(lab[keep]).tolist():
        members = keep & (lab == k)
        n_k = int(members.sum())
        if n_k < max(2, int(min_members)):
            continue
        x = x_all[members]
        mu = x.mean(dim=0)
        if use_cosine:
            mu_dir = F.normalize(mu, dim=0, eps=eps)
            z = x @ _tangent_basis(mu_dir.detach())
            z = z - z.mean(dim=0, keepdim=True)
        else:
            z = x - mu
        z = z * (math.sqrt(z.shape[1]) / r)
        terms.append(sigreg(z, sketch_dim=int(sketch_dim), method=str(method)))
    if not terms:
        return positions.new_zeros(())
    return torch.stack(terms).mean()


def loss_euclidean_bound(positions: Tensor, *, sketch_dim: int = 64) -> Tensor:
    """Euclidean geometry only: SIGReg (strong, Epps-Pulley) of the unit positions to N(0, I),
    which fixes the scale of the space both ways (no collapse, no runaway repulsion)."""
    return sigreg(positions, sketch_dim=int(sketch_dim), method="strong")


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
    "sigreg_clusters": loss_sigreg_clusters,
    "uniformity": loss_uniformity,
    "uniformity_centers": loss_uniformity_centers,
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
