"""
Co-activation graph helpers and the closed-form minimiser of the spectral contrastive loss
(HaoChen, Wei, Gaidon & Ma, NeurIPS 2021).
"""

from __future__ import annotations

import torch
from torch import Tensor


def coactivation_matrix(w_on: Tensor, *, normalize: bool = True, eps: float = 1e-12) -> Tensor:
    """
    Co-activation graph A = w_on^T w_on (U, U) from per-sample active weights (bs, U).
    With `normalize`, A sums to 1 (a joint distribution over unit pairs; its row sums are the
    marginal p). Accumulate unnormalised batches and normalise once for a dataset-level graph.
    """
    A = w_on.T @ w_on
    if normalize:
        A = A / A.sum().clamp_min(eps)
    return A


def spectral_embedding(
    coact: Tensor,
    dim: int,
    *,
    scale: str = "minimizer",
    drop_trivial: bool = False,
    eps: float = 1e-12,
) -> Tensor:
    """
    Closed-form spectral embedding (U, dim) of a symmetric non-negative co-activation matrix.

    Eigendecomposes the normalised adjacency A_bar = D^{-1/2} A D^{-1/2} (D = diag of row sums) and
    keeps the top-`dim` eigenpairs (V, Lambda). `scale`:
      - 'minimizer': F = D^{-1/2} V Lambda_+^{1/2} with D = diag(p), p = row sums of A / sum(A).
        This is the global minimiser of the spectral contrastive loss
        -2 sum_ij A_ij f_i^T f_j + sum_ij p_i p_j (f_i^T f_j)^2 for A normalised to sum 1
        (Eckart-Young on A_bar; HaoChen et al. 2021), unique up to a (dim x dim) rotation.
      - 'eigvec': F = V (orthonormal columns, the usual spectral-clustering embedding).
      - 'rownorm': rows of V normalised to unit length (Ng-Jordan-Weiss; for cosine geometry).
    `drop_trivial` skips the top eigenvector (∝ sqrt(degree), constant after D^{-1/2}).
    Units with zero degree get the zero vector.
    """
    if coact.ndim != 2 or coact.shape[0] != coact.shape[1]:
        raise ValueError(f"coact must be square (U, U), got {tuple(coact.shape)}.")
    A = coact.double()
    A = 0.5 * (A + A.T)
    A = A / A.sum().clamp_min(eps)
    deg = A.sum(dim=1)
    alive = deg > eps
    inv_sqrt = torch.where(alive, deg.clamp_min(eps).rsqrt(), torch.zeros_like(deg))
    A_bar = inv_sqrt.unsqueeze(1) * A * inv_sqrt.unsqueeze(0)
    evals, evecs = torch.linalg.eigh(A_bar)
    evals, evecs = evals.flip(0), evecs.flip(1)  # descending
    start = 1 if drop_trivial else 0
    k = int(dim)
    vals = evals[start : start + k]
    vecs = evecs[:, start : start + k]
    if vecs.shape[1] < k:  # pad when U - start < dim
        vecs = torch.cat([vecs, vecs.new_zeros(vecs.shape[0], k - vecs.shape[1])], dim=1)
        vals = torch.cat([vals, vals.new_zeros(k - vals.shape[0])])
    key = str(scale).strip().lower()
    if key == "minimizer":
        out = inv_sqrt.unsqueeze(1) * vecs * vals.clamp_min(0.0).sqrt().unsqueeze(0)
    elif key == "eigvec":
        out = vecs
    elif key == "rownorm":
        out = vecs / vecs.norm(dim=1, keepdim=True).clamp_min(eps)
    else:
        raise ValueError(f"Unknown scale '{scale}'. Expected 'minimizer', 'eigvec' or 'rownorm'.")
    out = out * alive.unsqueeze(1).to(out.dtype)
    return out.to(coact.dtype)


def spectral_contrastive_loss_dense(F_emb: Tensor, coact: Tensor, eps: float = 1e-12) -> Tensor:
    """
    Reference (dense) spectral contrastive loss for a given co-activation matrix:
    L = -2 sum_ij A_ij f_i^T f_j + || F^T diag(p) F ||_F^2, A normalised to sum 1, p = A 1.
    """
    A = coact / coact.sum().clamp_min(eps)
    p = A.sum(dim=1)
    term1 = (F_emb * (A @ F_emb)).sum()
    M = F_emb.T @ (p.unsqueeze(1) * F_emb)
    return -2.0 * term1 + M.pow(2).sum()
