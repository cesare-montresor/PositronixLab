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


__all__ = ["coactivation_affinity", "mask_set_iou", "participation_coefficient"]
