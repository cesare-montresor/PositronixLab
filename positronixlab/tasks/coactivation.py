"""Co-activation statistics of a layer's units: affinity graph, hub units, readout stability.

From the pairwise counts ``C[i, j]`` (samples on which units i and j are both active, see
``count_cluster_activity(..., keep_coactivation=True)``):

- ``coactivation_affinity``: phi coefficient (Pearson correlation of the binary activity of
  two units), negative values clipped to 0, diagonal 0. Correlation rather than raw counts, so
  two frequently active units are not "similar" just because both fire often (Hod et al. 2021
  cluster the correlation graph of unit activity; MoEfication groups co-activated neurons).
- ``participation_coefficient`` (Guimerà & Amaral 2005): per unit, how evenly its affinity is
  spread over the clusters, ``P_j = 1 - sum_k (a_jk / a_j)^2``. Near 0: the unit talks to one
  module; high: a hub shared by several modules (a candidate polysemantic unit under
  superposition, Elhage et al. 2022), which a hard one-module-per-unit partition misplaces.
- ``mask_set_iou``: mean IoU between two sets of per-label masks, e.g. the readout at the
  configured activity rule vs at half / twice as many active units (stability across K).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch

from positronixlab.tasks.masks import SubnetworkMask


def coactivation_affinity(coactivation: torch.Tensor, n_samples: int, eps: float = 1e-12) -> torch.Tensor:
    """(U, U) phi coefficient of binary unit activity from co-activation counts, clipped at 0.

    ``coactivation[i, i]`` must hold unit i's active count (as ``a.T @ a`` does).
    """
    c = coactivation.double()
    n = float(max(int(n_samples), 1))
    ni = torch.diagonal(c)
    num = n * c - ni.unsqueeze(1) * ni.unsqueeze(0)
    var = (ni * (n - ni)).clamp_min(0.0)
    den = torch.sqrt(var.unsqueeze(1) * var.unsqueeze(0))
    phi = torch.where(den > eps, num / den.clamp_min(eps), torch.zeros_like(num))
    phi = phi.clamp(0.0, 1.0)
    phi.fill_diagonal_(0.0)
    return phi.float()


def participation_coefficient(affinity: torch.Tensor, labels: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """(U,) participation coefficient of each unit over the clusters of ``labels``.

    Only clustered units (label >= 0) count as partners; units without cluster or without any
    affinity get NaN.
    """
    labels = labels.to(affinity.device).long()
    ids = torch.unique(labels[labels >= 0])
    out = torch.full((affinity.shape[0],), float("nan"), dtype=torch.float32, device=affinity.device)
    if ids.numel() == 0:
        return out
    member = (labels.unsqueeze(1) == ids.unsqueeze(0)).to(affinity.dtype)  # (U, K)
    a_k = affinity @ member  # (U, K) affinity of unit j to cluster k
    total = a_k.sum(dim=1)
    p = 1.0 - ((a_k / total.clamp_min(eps).unsqueeze(1)) ** 2).sum(dim=1)
    valid = (total > eps) & (labels >= 0)
    out[valid] = p[valid].float()
    return out


def mask_set_iou(a: Mapping[str, SubnetworkMask], b: Mapping[str, SubnetworkMask]) -> float:
    """Mean over shared labels and layers of the unit-mask IoU (both empty = 1)."""
    ious: list[float] = []
    for name in set(a) & set(b):
        ma, mb = a[name].masks, b[name].masks
        for lid in set(ma) & set(mb):
            x, y = ma[lid].bool().flatten(), mb[lid].bool().flatten()
            union = int((x | y).sum())
            ious.append(1.0 if union == 0 else int((x & y).sum()) / union)
    return sum(ious) / len(ious) if ious else float("nan")


def eigengap_dim(affinity: torch.Tensor, k_min: int = 2, k_max: int | None = None, eps: float = 1e-12) -> int:
    """Number of groups suggested by the largest eigengap of the normalised affinity.

    Eigenvalues of D^{-1/2} A D^{-1/2} in decreasing order; returns the d in [k_min, k_max]
    maximising lambda_d - lambda_{d+1} (von Luxburg 2007, sec. 8.3). Used as the spectral
    embedding dimension: keeping more eigenvectors than groups adds within-group directions
    that row normalisation turns into spurious splits.
    """
    a = affinity.double()
    a = 0.5 * (a + a.T)
    deg = a.sum(dim=1)
    inv = torch.where(deg > eps, deg.clamp_min(eps).rsqrt(), torch.zeros_like(deg))
    evals = torch.linalg.eigvalsh(inv.unsqueeze(1) * a * inv.unsqueeze(0)).flip(0)
    n = int(evals.numel())
    hi = n - 1 if k_max is None else min(int(k_max), n - 1)
    lo = max(1, min(int(k_min), hi))
    gaps = evals[lo - 1 : hi] - evals[lo : hi + 1]
    return lo + int(gaps.argmax())


def coactivation_partition(
    active: torch.Tensor,
    *,
    k_min: int = 2,
    k_max: int | None = None,
    dim: int | str = "eigengap",
    n_init: int = 1,
) -> torch.Tensor:
    """Partition items by their co-activation graph alone (non-learned control, any level).

    ``active`` (B, N) bool: which items (units of a layer, or clusters of a whole model) are
    active on each sample. Affinity = ``coactivation_affinity``, closed-form spectral embedding
    with row-normalised eigenvectors (Ng-Jordan-Weiss) of dimension ``dim`` (``"eigengap"``:
    ``eigengap_dim``; an int: fixed), then the silhouette-selected cosine k-means used
    everywhere else. ``k_max`` defaults to clamp(round(sqrt N), 8, 32), capped at N // 2.
    Returns (N,) labels. At model level this is the baseline the model space must beat: if it
    does not, the learned embedding adds nothing over the statistics it is trained on.
    """
    from positronixlab.modularcluster.modularcluster_kmeans import ModularClusterKmeans
    from positronixlab.spacemath.spectral import spectral_embedding

    a = torch.as_tensor(active).float()
    n_samples, n_items = int(a.shape[0]), int(a.shape[1])
    if n_items < 4:
        return torch.zeros(n_items, dtype=torch.long)
    if k_max is None:
        k_max = min(32, max(8, round(math.sqrt(n_items))))
    k_max = max(int(k_min), min(int(k_max), max(2, n_items // 2), n_items - 1))
    aff = coactivation_affinity(a.T @ a, n_samples)
    if dim == "eigengap":
        emb_dim = eigengap_dim(aff, k_min, k_max)
    elif isinstance(dim, int):
        emb_dim = int(dim)
    else:
        raise ValueError(f"dim must be 'eigengap' or an int, got {dim!r}.")
    emb = spectral_embedding(aff, max(1, min(emb_dim, n_items - 1)), scale="rownorm").float()
    clusterer = ModularClusterKmeans(metric="cosine", k_min=int(k_min), k_max=k_max, n_init=n_init)
    return clusterer.fit_predict(emb).cpu().long()


__all__ = ["coactivation_affinity", "coactivation_partition", "eigengap_dim", "mask_set_iou", "participation_coefficient"]
