import functools
import math

import torch
import torch.nn.functional as F

SIGREG_METHODS = ("weak", "strong", "sphere")


def sigreg(pos: torch.Tensor, sketch_dim: int = 64, method: str = "weak") -> torch.Tensor:
    """
    Dispatch sketched distribution regularization:
    'weak' (covariance to I), 'strong' (Epps-Pulley to N(0, I)) or
    'sphere' (SUSReg: Epps-Pulley of the L2-normalised rows to Unif(S^{d-1})).
    """
    key = str(method).strip().lower()
    if key == "weak":
        return sigreg_weak(pos, sketch_dim)
    if key == "strong":
        return sigreg_strong(pos, sketch_dim)
    if key == "sphere":
        return sigreg_sphere(pos, sketch_dim)
    raise ValueError(f"Unknown method: {method}. Expected one of {SIGREG_METHODS}.")


def sigreg_weak(pos: torch.Tensor, sketch_dim: int = 64) -> torch.Tensor:
    """Frobenius distance between (optionally sketched) empirical covariance and identity."""
    # https://arxiv.org/abs/2603.05924v1
    N, D = pos.shape
    if N <= 1 or D == 0:
        return pos.new_zeros(())
    if D > sketch_dim:
        S = torch.randn(sketch_dim, D, device=pos.device, dtype=pos.dtype) / (D ** 0.5)
        pos = pos @ S.T
        D = sketch_dim
    pos = pos - pos.mean(0, keepdim=True)
    cov = pos.T @ pos / (N - 1 + 1e-6)
    eye = torch.eye(D, device=pos.device, dtype=pos.dtype)
    return torch.sqrt((cov - eye).pow(2).sum() + 1e-12)  # Frobenius, eps prevents NaN


def sigreg_strong(pos: torch.Tensor, sketch_dim: int = 64) -> torch.Tensor:
    """Sliced characteristic-function distance to standard normal N(0, I)."""
    # https://arxiv.org/abs/2511.08544
    N, D = pos.shape
    if N <= 1 or D == 0:
        return pos.new_zeros(())
    A = torch.randn(D, sketch_dim, device=pos.device, dtype=pos.dtype)
    A = A / (A.norm(dim=0, keepdim=True) + 1e-6)
    t = torch.linspace(-5, 5, 17, device=pos.device, dtype=pos.dtype)
    target = torch.exp(-0.5 * t ** 2)
    xt = (pos @ A).unsqueeze(2) * t  # (N, S, T)
    re, im = xt.cos().mean(0), xt.sin().mean(0)  # avoid complex ops for compile safety
    err = ((re - target) ** 2 + im ** 2) * target
    return (torch.trapezoid(err, t, dim=1) * N).mean()


_EP_T_MAX = 5.0
_EP_T_KNOTS = 17


@functools.lru_cache(maxsize=64)
def _sphere_projection_cf(dim: int, t_max: float = _EP_T_MAX, knots: int = _EP_T_KNOTS) -> tuple[float, ...]:
    """
    Characteristic function of sqrt(d) * <a, x>, x ~ Unif(S^{d-1}), on the Epps-Pulley t-grid.

    The 1-D marginal of the uniform sphere has density rho_d(v) ∝ (1 - v^2)^((d-3)/2) on (-1, 1)
    (SPHERE-JEPA, Eq. 3). With v = cos(theta) this is ∝ sin^(d-2)(theta) on (0, pi), a smooth
    integrand, so the (real, even) CF is computed once per d by float64 quadrature:
    phi(t) = ∫ cos(t sqrt(d) cos theta) sin^(d-2) theta dtheta / ∫ sin^(d-2) theta dtheta.
    For d = 1 the "sphere" is {-1, 1} and phi(t) = cos(t).
    """
    t = torch.linspace(-t_max, t_max, knots, dtype=torch.float64)
    if dim <= 1:
        return tuple(torch.cos(t).tolist())
    nodes, weights = _gauss_legendre(512)
    theta = 0.5 * math.pi * (nodes + 1.0)  # (0, pi)
    w = weights * torch.sin(theta).pow(dim - 2)
    v = torch.cos(theta) * math.sqrt(dim)
    cf = (torch.cos(t.unsqueeze(1) * v.unsqueeze(0)) * w).sum(dim=1) / w.sum()
    return tuple(cf.tolist())


@functools.lru_cache(maxsize=4)
def _gauss_legendre(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauss-Legendre nodes/weights on [-1, 1] (float64) via Golub-Welsch."""
    k = torch.arange(1, n, dtype=torch.float64)
    beta = k / torch.sqrt(4.0 * k * k - 1.0)
    J = torch.diag(beta, 1) + torch.diag(beta, -1)
    nodes, vecs = torch.linalg.eigh(J)
    weights = 2.0 * vecs[0].pow(2)
    return nodes, weights


def sigreg_sphere(pos: torch.Tensor, sketch_dim: int = 64) -> torch.Tensor:
    """
    SUSReg (Sketched Uniform Spherical Regularization, SPHERE-JEPA, arXiv 2605.26900, Eq. 2-4).

    Rows are L2-normalised onto S^{d-1}, projected on `sketch_dim` random unit directions
    (resampled at every call), and each 1-D projection is compared with the marginal of
    Unif(S^{d-1}) by the Epps-Pulley statistic N ∫ |phi_hat(t) - phi_d(t)|^2 w(t) dt,
    averaged over directions. Projections are rescaled by sqrt(d) (unit variance) so the
    same t-grid ([-5, 5], 17 knots) and Gaussian weight w(t) = exp(-t^2/2) as `sigreg_strong`
    apply in every dimension; phi_d is the exact CF (quadrature), not the N(0, 1/d)
    approximation the paper uses for d > 256. Under the null (uniform rows) the expected value
    is ∫ (1 - phi_d(t)^2) w(t) dt = O(1) and does not grow with N; non-uniform rows grow ∝ N.
    """
    N, D = pos.shape
    if N <= 1 or D == 0:
        return pos.new_zeros(())
    z = F.normalize(pos, p=2, dim=-1, eps=1e-8)
    A = torch.randn(D, sketch_dim, device=pos.device, dtype=pos.dtype)
    A = A / (A.norm(dim=0, keepdim=True) + 1e-6)
    t = torch.linspace(-_EP_T_MAX, _EP_T_MAX, _EP_T_KNOTS, device=pos.device, dtype=pos.dtype)
    target = torch.tensor(_sphere_projection_cf(int(D)), device=pos.device, dtype=pos.dtype)
    weight = torch.exp(-0.5 * t**2)
    xt = (z @ A * math.sqrt(D)).unsqueeze(2) * t  # (N, S, T)
    re, im = xt.cos().mean(0), xt.sin().mean(0)
    err = ((re - target) ** 2 + im**2) * weight
    return (torch.trapezoid(err, t, dim=1) * N).mean()
