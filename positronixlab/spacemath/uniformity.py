"""
Deterministic uniformity on the unit sphere S^{d-1}.

- `uniformity_gaussian`: Wang & Isola (ICML 2020) uniformity, log E_{i != j} exp(-t ||z_i - z_j||^2).
- `uniformity_mmd`: squared MMD to Unif(S^{d-1}) for a zonal (rotation-invariant) kernel
  k(x, y) = phi(x^T y) (SFRIK, Zheng et al. ICLR 2023; "Expanding SPHERE-JEPA", 2026).
  For zonal kernels the cross term with the uniform target is a constant, so
  MMD^2 = E_{i,j}[phi(z_i^T z_j)] - C_bias, exact over all rows (O(N^2 d)).
- `wasserstein_uniformity`: Fang et al. (ICLR 2024) closed-form W2 diagnostic.

All functions L2-normalise their input rows: uniformity is a property of directions.
"""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F
from torch import Tensor

UNIFORMITY_KERNELS = ("gaussian", "heat", "bandlimited")

_HEAT_MAX_DEGREE = 128
_HEAT_REL_TOL = 1e-10


def _sphere_harmonic_dim(degree: int, dim: int) -> float:
    """Dimension N(l, d) of the degree-l spherical harmonics on S^{d-1} (d >= 2)."""
    if degree == 0:
        return 1.0
    return (2 * degree + dim - 2) / degree * math.comb(degree + dim - 3, degree - 1)


def _zonal_coefficients(weights: list[float], dim: int) -> tuple[float, ...]:
    """
    Coefficients a_l of phi(c) = sum_l a_l P_l^{(d)}(c), with P_l^{(d)} the Gegenbauer
    polynomial normalised to P_l(1) = 1, a_l = w_l N(l, d) / Z and Z = sum_l w_l N(l, d)
    (so phi(1) = 1). Equivalent to sum_l w_l C~_l^{(alpha)}(c) / Z with
    C~_l = (l + alpha) / alpha * C_l^{(alpha)}, alpha = (d - 2) / 2.
    """
    raw = [w * _sphere_harmonic_dim(ell, dim) for ell, w in enumerate(weights)]
    z = sum(raw)
    return tuple(r / z for r in raw)


@functools.lru_cache(maxsize=128)
def zonal_kernel_coefficients(kernel: str, dim: int, t: float | None = None, degree: int = 2) -> tuple[float, ...]:
    """
    Normalised Gegenbauer coefficients of the zonal kernels of "Expanding SPHERE-JEPA":
      - 'heat':        w_l = exp(-t * l (l + d - 2)), t = t_scale / d (t_scale default 5, i.e. t = 5/d);
                       series truncated once a term falls below 1e-10 of the total (max degree 128).
      - 'bandlimited': w_l = 1 for l <= degree (default L = 2), 0 otherwise.
    The l = 0 coefficient is C_bias = E_{x,y ~ Unif}[phi(x^T y)].
    """
    key = str(kernel).strip().lower()
    if dim < 2:
        raise ValueError(f"Zonal kernels need dim >= 2, got {dim}.")
    if key == "heat":
        t_abs = (5.0 if t is None else float(t)) / dim
        if t_abs <= 0.0:
            raise ValueError(f"Heat kernel needs t > 0, got {t}.")
        weights: list[float] = []
        total = 0.0
        for ell in range(_HEAT_MAX_DEGREE + 1):
            w = math.exp(-t_abs * ell * (ell + dim - 2))
            term = w * _sphere_harmonic_dim(ell, dim)
            weights.append(w)
            total += term
            if ell >= 2 and term < _HEAT_REL_TOL * total:
                break
        return _zonal_coefficients(weights, dim)
    if key == "bandlimited":
        L = int(degree)
        if L < 1:
            raise ValueError(f"Bandlimited kernel needs degree >= 1, got {degree}.")
        return _zonal_coefficients([1.0] * (L + 1), dim)
    raise ValueError(f"Unknown zonal kernel '{kernel}'. Expected 'heat' or 'bandlimited'.")


def zonal_kernel(c: Tensor, coeffs: tuple[float, ...], dim: int) -> Tensor:
    """
    Evaluate phi(c) = sum_l a_l P_l^{(d)}(c) by the three-term recurrence
    P_l = [(2l + d - 4) c P_{l-1} - (l - 1) P_{l-2}] / (l + d - 3), P_0 = 1, P_1 = c.
    """
    out = torch.full_like(c, coeffs[0])
    if len(coeffs) == 1:
        return out
    p_prev, p_cur = torch.ones_like(c), c
    out = out + coeffs[1] * p_cur
    for ell in range(2, len(coeffs)):
        p_next = ((2 * ell + dim - 4) * c * p_cur - (ell - 1) * p_prev) / (ell + dim - 3)
        p_prev, p_cur = p_cur, p_next
        out = out + coeffs[ell] * p_cur
    return out


def uniformity_gaussian(x: Tensor, t: float = 2.0, eps: float = 1e-8) -> Tensor:
    """
    Wang & Isola (2020) uniformity: log mean_{i != j} exp(-t ||z_i - z_j||^2), z = x / ||x||.
    Lower = more uniform; ranges in [-4t, 0] (0 at full collapse). Exact over all N(N-1) pairs.
    """
    n = x.shape[0]
    if n <= 1:
        return x.new_zeros(())
    z = F.normalize(x, p=2, dim=-1, eps=eps)
    sq = (2.0 - 2.0 * (z @ z.T)).clamp_min(0.0)
    logits = (-float(t) * sq).masked_fill(torch.eye(n, dtype=torch.bool, device=x.device), float("-inf"))
    return torch.logsumexp(logits.reshape(-1), dim=0) - math.log(n * (n - 1))


def uniformity_mmd(
    x: Tensor,
    kernel: str = "heat",
    t: float | None = None,
    degree: int = 2,
    eps: float = 1e-8,
) -> Tensor:
    """
    Normalised squared MMD between the empirical distribution of z = x / ||x|| and Unif(S^{d-1})
    for a zonal kernel ("Expanding SPHERE-JEPA", Eq. 11 / 29):
        D = (mean_{i,j} phi(z_i^T z_j) - C_bias) / (1 - C_bias),  C_bias = a_0.
    V-statistic (diagonal included) as in the paper. D in [0, 1]: ~1/N for uniform samples,
    1 at full collapse. `t` is the heat time in units of 1/d (default 5 -> t = 5/d);
    `degree` is L for the bandlimited kernel.
    """
    n, d = x.shape
    if n <= 1 or d < 2:
        return x.new_zeros(())
    coeffs = zonal_kernel_coefficients(str(kernel).strip().lower(), int(d), None if t is None else float(t), int(degree))
    z = F.normalize(x, p=2, dim=-1, eps=eps)
    c = (z @ z.T).clamp(-1.0, 1.0)
    phi_mean = zonal_kernel(c, coeffs, int(d)).mean()
    c_bias = coeffs[0]
    return (phi_mean - c_bias) / max(1.0 - c_bias, 1e-12)


def uniformity(
    x: Tensor,
    kernel: str = "gaussian",
    t: float | None = None,
    degree: int = 2,
    eps: float = 1e-8,
) -> Tensor:
    """Dispatch: 'gaussian' (Wang-Isola, t default 2) | 'heat' | 'bandlimited' (normalised zonal MMD)."""
    key = str(kernel).strip().lower()
    if key == "gaussian":
        return uniformity_gaussian(x, t=2.0 if t is None else float(t), eps=eps)
    if key in ("heat", "bandlimited"):
        return uniformity_mmd(x, kernel=key, t=t, degree=degree, eps=eps)
    raise ValueError(f"Unknown uniformity kernel '{kernel}'. Expected one of {UNIFORMITY_KERNELS}.")


@torch.no_grad()
def wasserstein_uniformity(x: Tensor, eps: float = 1e-8) -> Tensor:
    """
    Fang et al. (ICLR 2024, Eq. 8) uniformity diagnostic: quadratic Wasserstein distance between
    a Gaussian fit N(mu, Sigma) of z = x / ||x|| and N(0, I/m), which approximates Unif(S^{m-1}):
        W2 = sqrt(||mu||^2 + 1 + tr(Sigma) - (2 / sqrt(m)) tr(Sigma^{1/2})).
    Lower = more uniform (the paper reports -W2); 0 for uniform rows as n, m grow, sqrt(2) at
    full collapse. Sigma is the unbiased sample covariance; tr(Sigma^{1/2}) from its eigenvalues.
    """
    n, m = x.shape
    if n <= 1 or m == 0:
        return x.new_zeros(())
    z = F.normalize(x.double(), p=2, dim=-1, eps=eps)
    mu = z.mean(dim=0)
    zc = z - mu
    cov = zc.T @ zc / (n - 1)
    evals = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    w2_sq = mu.pow(2).sum() + 1.0 + evals.sum() - 2.0 / math.sqrt(m) * evals.sqrt().sum()
    return w2_sq.clamp_min(0.0).sqrt().to(x.dtype)
