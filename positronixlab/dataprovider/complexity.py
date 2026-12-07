"""Model-free dataset complexity profiling and NAS search-space priors.

Implements a 4-axis complexity profile (intrinsic dimensionality, linear vs.
non-linear separability gap, decision-boundary overlap, and structural/regime
priors) backed by extensible ``ModalityAdapter`` and ``TaskAdapter`` registries.

See ``docs/dataprovider/DATASET_COMPLEXITY_ANALYSIS.md`` for design details.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset

if TYPE_CHECKING:
    from positronixlab.dataprovider.dataprovider import DataProvider, SplitName

ModalityType = Literal[
    "flat",
    "spatial_1d",
    "spatial_2d",
    "spatial_3d",
    "seq_continuous",
    "seq_discrete",
]

TaskType = Literal[
    "classification",
    "multi_label",
    "regression",
    "forecasting",
    "language_modeling",
    "unsupervised",
]

_EPS = 1e-8


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskProbeResult:
    """Outputs produced by a :class:`TaskAdapter` for Axes 2 and 3."""

    linear_score: float | None = None
    nonlinear_score: float | None = None
    knn_disagreement: float | None = None
    intra_inter_ratio: float | None = None
    worst_class_disagreement: float | None = None
    label_entropy: float | None = None
    num_classes: int | None = None


@dataclass(frozen=True)
class DatasetComplexity:
    """Multi-axis complexity profile of a dataset for diagnostics and NAS guidance."""

    # Metadata
    modality: ModalityType
    task_type: TaskType
    n_train: int
    input_shape: tuple[int, ...]
    ambient_dim: int
    num_classes: int | None
    sample_size_used: int

    # Axis 1: Intrinsic dimensionality
    effective_rank: float
    participation_ratio: float
    pca_dim_95: int
    twonn_dim: float
    curvature_ratio: float

    # Axis 2: Linear vs. non-linear separability
    linear_score: float | None
    nonlinear_score: float | None
    nonlinearity_gap: float | None
    representation_gap: float | None

    # Axis 3: Decision boundary & overlap
    knn_disagreement: float | None
    intra_inter_ratio: float | None
    worst_class_disagreement: float | None

    # Axis 4: Structure & data regime
    spatial_autocorr: float | None
    sample_to_complexity: float
    label_entropy: float | None
    masked_predictability: float | None = None
    modality_probes: dict[str, float] = field(default_factory=dict)

    # Optional composite summary in [0, 1]
    composite_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain JSON/YAML-safe Python primitives."""
        return {
            "modality": self.modality,
            "task_type": self.task_type,
            "n_train": int(self.n_train),
            "input_shape": list(self.input_shape),
            "ambient_dim": int(self.ambient_dim),
            "num_classes": int(self.num_classes) if self.num_classes is not None else None,
            "sample_size_used": int(self.sample_size_used),
            "effective_rank": float(self.effective_rank),
            "participation_ratio": float(self.participation_ratio),
            "pca_dim_95": int(self.pca_dim_95),
            "twonn_dim": float(self.twonn_dim),
            "curvature_ratio": float(self.curvature_ratio),
            "linear_score": float(self.linear_score) if self.linear_score is not None else None,
            "nonlinear_score": (
                float(self.nonlinear_score) if self.nonlinear_score is not None else None
            ),
            "nonlinearity_gap": (
                float(self.nonlinearity_gap) if self.nonlinearity_gap is not None else None
            ),
            "representation_gap": (
                float(self.representation_gap) if self.representation_gap is not None else None
            ),
            "knn_disagreement": (
                float(self.knn_disagreement) if self.knn_disagreement is not None else None
            ),
            "intra_inter_ratio": (
                float(self.intra_inter_ratio) if self.intra_inter_ratio is not None else None
            ),
            "worst_class_disagreement": (
                float(self.worst_class_disagreement)
                if self.worst_class_disagreement is not None
                else None
            ),
            "spatial_autocorr": (
                float(self.spatial_autocorr) if self.spatial_autocorr is not None else None
            ),
            "sample_to_complexity": float(self.sample_to_complexity),
            "label_entropy": (
                float(self.label_entropy) if self.label_entropy is not None else None
            ),
            "masked_predictability": (
                float(self.masked_predictability)
                if self.masked_predictability is not None
                else None
            ),
            "modality_probes": {k: float(v) for k, v in self.modality_probes.items()},
            "composite_score": float(self.composite_score),
        }

    def summary(self) -> str:
        """Compact human-readable summary string."""
        parts = [
            f"modality={self.modality}",
            f"task={self.task_type}",
            f"n={self.n_train}",
            f"shape={self.input_shape}",
            f"eff_rank={self.effective_rank:.2f}",
            f"twonn={self.twonn_dim:.2f}",
            f"pca95={self.pca_dim_95}",
        ]
        if self.linear_score is not None:
            parts.append(f"lin={self.linear_score:.3f}")
        if self.nonlinear_score is not None:
            parts.append(f"nl={self.nonlinear_score:.3f}")
        if self.knn_disagreement is not None:
            parts.append(f"overlap={self.knn_disagreement:.3f}")
        if self.spatial_autocorr is not None:
            parts.append(f"spatial_ac={self.spatial_autocorr:.3f}")
        parts.append(f"composite={self.composite_score:.3f}")
        return f"DatasetComplexity({', '.join(parts)})"


# ---------------------------------------------------------------------------
# Protocols & Registries
# ---------------------------------------------------------------------------


@runtime_checkable
class ModalityAdapter(Protocol):
    """Projects raw modality tensors into metric space and computes structural probes."""

    def to_vectors(self, x: torch.Tensor) -> torch.Tensor:
        """Project raw batch ``x`` into a float tensor of shape ``[N, D]``."""
        ...

    def structural_probes(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None,
    ) -> dict[str, float]:
        """Compute cheap modality-specific structural probes."""
        ...


@runtime_checkable
class TaskAdapter(Protocol):
    """Computes task-appropriate separability and boundary-overlap probes."""

    def evaluate(
        self,
        z: torch.Tensor,
        x_raw: torch.Tensor,
        y: torch.Tensor | None,
        *,
        dist_matrix: torch.Tensor,
        k: int,
        seed: int,
    ) -> TaskProbeResult:
        """Evaluate Axes 2 and 3 given metric vectors ``z``, raw ``x_raw``, and ``y``."""
        ...


MODALITY_ADAPTERS: dict[str, ModalityAdapter] = {}
TASK_ADAPTERS: dict[str, TaskAdapter] = {}


def register_modality_adapter(name: str, adapter: ModalityAdapter) -> None:
    """Register a custom :class:`ModalityAdapter` under *name*."""
    MODALITY_ADAPTERS[name] = adapter


def register_task_adapter(name: str, adapter: TaskAdapter) -> None:
    """Register a custom :class:`TaskAdapter` under *name*."""
    TASK_ADAPTERS[name] = adapter


# ---------------------------------------------------------------------------
# Core mathematical primitives (pure PyTorch, no spacemath side effects)
# ---------------------------------------------------------------------------


def _standardize(z: torch.Tensor, *, per_feature: bool = True) -> torch.Tensor:
    """Zero-mean standardization (per-feature for tabular, global scalar for homogeneous modalities)."""
    z_f = z.float()
    mean = z_f.mean(dim=0, keepdim=True)
    centered = z_f - mean
    if per_feature:
        std = centered.std(dim=0, unbiased=False, keepdim=True)
        std = torch.where(std > _EPS, std, torch.ones_like(std))
        return centered / std
    global_std = float(centered.std(unbiased=False).item())
    return centered / max(global_std, _EPS)


def _spectral_metrics(z: torch.Tensor) -> tuple[float, float, int]:
    """Compute ``(effective_rank, participation_ratio, pca_dim_95)`` via SVD."""
    n, d = z.shape
    if n < 2 or d < 1:
        return 1.0, 1.0, 1
    centered = z.float() - z.float().mean(dim=0, keepdim=True)
    # Use Gram / covariance eigenvalues when one dimension is much larger for speed
    if d > n:
        gram = centered @ centered.T
        eigvals = torch.linalg.eigvalsh(gram).clamp(min=0.0).flip(0)
        s = torch.sqrt(eigvals)
    else:
        s = torch.linalg.svdvals(centered)

    s_sum = float(s.sum().item())
    if s_sum <= _EPS:
        return 1.0, 1.0, 1

    # Entropy-based effective rank (Roy & Vetterli, 2007)
    p = s / s_sum
    p_pos = p[p > _EPS]
    entropy = -float((p_pos * torch.log(p_pos)).sum().item())
    eff_rank = float(math.exp(entropy))

    # Participation ratio on eigenvalues (variance)
    lam = s * s
    lam_sum = float(lam.sum().item())
    lam_sq_sum = float((lam * lam).sum().item())
    pr = (lam_sum * lam_sum) / max(lam_sq_sum, _EPS)

    # Minimum components for 95% variance
    cumvar = torch.cumsum(lam, dim=0) / max(lam_sum, _EPS)
    idx = int(torch.searchsorted(cumvar, torch.tensor(0.95, device=cumvar.device)).item())
    pca_dim_95 = min(int(lam.numel()), idx + 1)

    return eff_rank, float(pr), max(1, pca_dim_95)


def _twonn_intrinsic_dim(dist_matrix: torch.Tensor, trim_fraction: float = 0.1) -> float:
    """TwoNN intrinsic dimensionality estimator (Facco et al., 2017).

    Uses the ratio ``mu = r2 / r1`` of 2nd-to-1st nearest-neighbor distances.
    """
    n = dist_matrix.shape[0]
    if n < 4:
        return 1.0

    # Clone diagonal to +inf so self-distance is excluded
    d = dist_matrix.clone()
    d.fill_diagonal_(float("inf"))
    nearest2, _ = torch.topk(d, k=2, dim=1, largest=False)
    r1 = nearest2[:, 0]
    r2 = nearest2[:, 1]

    valid = (r1 > _EPS) & (r2 > r1) & torch.isfinite(r1) & torch.isfinite(r2)
    if int(valid.sum().item()) < 3:
        return 1.0

    mu = r2[valid] / r1[valid]
    log_mu = torch.log(mu)
    # Trim top fraction of extreme ratios for robustness (Facco et al.)
    n_valid = log_mu.numel()
    sorted_log_mu, _ = torch.sort(log_mu)
    keep = max(2, int(round(n_valid * (1.0 - trim_fraction))))
    sorted_log_mu = sorted_log_mu[:keep]

    # Empirical CDF F_i = i / n_valid (using full n_valid denominator as in Facco et al.)
    idx = torch.arange(1, keep + 1, dtype=sorted_log_mu.dtype, device=sorted_log_mu.device)
    y_cdf = -torch.log(1.0 - (idx / (n_valid + 1.0)))

    # Least-squares slope through origin: y_cdf ≈ d * log(mu)
    denom = float((sorted_log_mu * sorted_log_mu).sum().item())
    if denom <= _EPS:
        return 1.0
    dim_est = float((sorted_log_mu * y_cdf).sum().item()) / denom
    return max(0.5, dim_est)


def _ridge_fit_predict(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    alphas: Sequence[float] = (1e-3, 1e-1, 1.0, 10.0),
) -> list[torch.Tensor]:
    """Closed-form L2-regularized least squares with intercept for a grid of ``alphas``."""
    n_tr, d = x_train.shape
    x_tr = x_train.float()
    x_va = x_val.float()
    y_tr = y_train.float()
    if y_tr.ndim == 1:
        y_tr = y_tr.unsqueeze(1)

    # Center X and Y to absorb intercept cleanly
    x_mean = x_tr.mean(dim=0, keepdim=True)
    y_mean = y_tr.mean(dim=0, keepdim=True)
    xc = x_tr - x_mean
    yc = y_tr - y_mean
    xv = x_va - x_mean

    preds: list[torch.Tensor] = []
    if n_tr >= d:
        xtx = xc.T @ xc
        xty = xc.T @ yc
        eye_d = torch.eye(d, device=xc.device, dtype=xc.dtype)
        for alpha in alphas:
            w = torch.linalg.solve(xtx + (alpha * n_tr) * eye_d, xty)
            preds.append(xv @ w + y_mean)
    else:
        # Dual / kernel trick when D > N_train
        xxt = xc @ xc.T
        eye_n = torch.eye(n_tr, device=xc.device, dtype=xc.dtype)
        k_val = xv @ xc.T
        for alpha in alphas:
            dual_w = torch.linalg.solve(xxt + (alpha * n_tr) * eye_n, yc)
            preds.append(k_val @ dual_w + y_mean)
    return preds


def _r2_score(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Compute clipped R^2 in [0, 1] across scalar or multi-output targets."""
    yt = y_true.float().reshape(y_true.shape[0], -1)
    yp = y_pred.float().reshape(y_pred.shape[0], -1)
    ss_res = float(((yt - yp) ** 2).sum().item())
    ss_tot = float(((yt - yt.mean(dim=0, keepdim=True)) ** 2).sum().item())
    if ss_tot <= _EPS:
        return 1.0 if ss_res <= _EPS else 0.0
    return float(max(0.0, min(1.0, 1.0 - ss_res / ss_tot)))


def _masked_predictability_probe(
    z_std: torch.Tensor,
    *,
    mask_fraction: float = 0.25,
    seed: int = 42,
) -> float | None:
    """Estimate input redundancy via ridge regression predicting masked features from context."""
    n, d = z_std.shape
    if n < 16 or d < 4:
        return None
    gen = torch.Generator(device="cpu").manual_seed(seed + 137)
    perm_feat = torch.randperm(d, generator=gen)
    n_target = max(1, min(d - 1, int(round(d * mask_fraction)), 64))
    n_ctx = min(d - n_target, 256)
    target_idx = perm_feat[:n_target].to(z_std.device)
    ctx_idx = perm_feat[n_target : n_target + n_ctx].to(z_std.device)

    perm_n = torch.randperm(n, generator=gen).to(z_std.device)
    split = max(4, int(round(n * 0.8)))
    tr_idx, va_idx = perm_n[:split], perm_n[split:]
    if va_idx.numel() < 2:
        return None

    x_tr = z_std.index_select(0, tr_idx).index_select(1, ctx_idx)
    y_tr = z_std.index_select(0, tr_idx).index_select(1, target_idx)
    x_va = z_std.index_select(0, va_idx).index_select(1, ctx_idx)
    y_va = z_std.index_select(0, va_idx).index_select(1, target_idx)

    preds = _ridge_fit_predict(x_tr, y_tr, x_va, alphas=(1e-2, 1e-1, 1.0))
    return max(_r2_score(y_va, p) for p in preds)


def _pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Global Pearson correlation between two equal-shaped tensors."""
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if af.numel() < 2:
        return 0.0
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = float((af.norm() * bf.norm()).item())
    if denom <= _EPS:
        return 0.0
    return float(max(-1.0, min(1.0, float((af * bf).sum().item()) / denom)))


# ---------------------------------------------------------------------------
# Built-in Modality Adapters
# ---------------------------------------------------------------------------


class FlatAdapter:
    """Adapter for flat tabular/vector inputs of shape ``(N, D)``."""

    def to_vectors(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], -1).float()

    def structural_probes(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None,
    ) -> dict[str, float]:
        del y
        xf = x.reshape(x.shape[0], -1).float()
        sparsity = float((xf.abs() <= _EPS).float().mean().item())
        stds = xf.std(dim=0, unbiased=False)
        pos_stds = stds[stds > _EPS]
        if pos_stds.numel() >= 2:
            scale_log_ratio = float(
                torch.log10(pos_stds.max() / pos_stds.min()).clamp(min=0.0).item()
            )
        else:
            scale_log_ratio = 0.0
        return {
            "feature_sparsity": sparsity,
            "feature_scale_log_ratio": scale_log_ratio,
        }


class SpatialAdapter:
    """Adapter for 2D ``(N, C, H, W)`` and 3D ``(N, C, D, H, W)`` spatial tensors."""

    def __init__(self, max_flat_dim: int = 2048) -> None:
        self.max_flat_dim = max_flat_dim

    def to_vectors(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        flat_dim = int(xf[0].numel())
        if flat_dim > self.max_flat_dim:
            if xf.ndim == 4:
                c = xf.shape[1]
                side = max(4, int(math.sqrt(self.max_flat_dim / max(1, c))))
                xf = F.adaptive_avg_pool2d(xf, (side, side))
            elif xf.ndim == 5:
                c = xf.shape[1]
                side = max(2, int(round((self.max_flat_dim / max(1, c)) ** (1.0 / 3.0))))
                xf = F.adaptive_avg_pool3d(xf, (side, side, side))
        return xf.reshape(xf.shape[0], -1)

    def _lag_autocorr(self, x: torch.Tensor, lag: int) -> float | None:
        corrs: list[float] = []
        if x.ndim == 4:
            if x.shape[2] > lag:
                corrs.append(_pearson_corr(x[:, :, :-lag, :], x[:, :, lag:, :]))
            if x.shape[3] > lag:
                corrs.append(_pearson_corr(x[:, :, :, :-lag], x[:, :, :, lag:]))
        elif x.ndim == 5:
            if x.shape[2] > lag:
                corrs.append(_pearson_corr(x[:, :, :-lag, :, :], x[:, :, lag:, :, :]))
            if x.shape[3] > lag:
                corrs.append(_pearson_corr(x[:, :, :, :-lag, :], x[:, :, :, lag:, :]))
            if x.shape[4] > lag:
                corrs.append(_pearson_corr(x[:, :, :, :, :-lag], x[:, :, :, :, lag:]))
        if not corrs:
            return None
        return float(sum(corrs) / len(corrs))

    def structural_probes(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None,
    ) -> dict[str, float]:
        del y
        xf = x.float()
        probes: dict[str, float] = {}
        lag1 = self._lag_autocorr(xf, 1)
        if lag1 is not None:
            probes["spatial_autocorr_lag1"] = lag1
        lag4 = self._lag_autocorr(xf, 4)
        if lag4 is not None:
            probes["spatial_autocorr_lag4"] = lag4
            if lag1 is not None and abs(lag1) > _EPS:
                probes["spatial_corr_decay"] = float(max(0.0, min(1.0, lag4 / max(lag1, _EPS))))

        # 2D spectral energy ratio (high-frequency vs total)
        if xf.ndim == 4 and xf.shape[2] >= 4 and xf.shape[3] >= 4:
            centered = xf - xf.mean(dim=(2, 3), keepdim=True)
            spec = torch.fft.rfft2(centered)
            power = (spec.real**2 + spec.imag**2).mean(dim=(0, 1))
            h, w_half = power.shape
            fy = torch.fft.fftfreq(h, device=power.device).abs().unsqueeze(1)
            fx = torch.linspace(0.0, 0.5, w_half, device=power.device).unsqueeze(0)
            radius = torch.sqrt(fy * fy + fx * fx)
            total_p = float(power.sum().item())
            if total_p > _EPS:
                high_p = float(power[radius > 0.25].sum().item())
                probes["spatial_high_freq_ratio"] = high_p / total_p
        return probes


class TimeSeriesAdapter:
    """Adapter for continuous 1D signals ``(N, C, T)`` or time series ``(N, T, C)``."""

    def __init__(self, channels_first: bool = False, max_fft_bins: int = 32) -> None:
        self.channels_first = channels_first
        self.max_fft_bins = max_fft_bins

    def _to_ntc(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if xf.ndim == 2:
            return xf.unsqueeze(-1)
        if xf.ndim == 3 and self.channels_first:
            return xf.transpose(1, 2)
        return xf

    def to_vectors(self, x: torch.Tensor) -> torch.Tensor:
        ntc = self._to_ntc(x)  # (N, T, C)
        n, t, _c = ntc.shape
        mean = ntc.mean(dim=1)
        std = ntc.std(dim=1, unbiased=False)
        xmin = ntc.amin(dim=1)
        xmax = ntc.amax(dim=1)
        feats = [mean, std, xmin, xmax]
        if t >= 2:
            diff_std = (ntc[:, 1:, :] - ntc[:, :-1, :]).std(dim=1, unbiased=False)
            feats.append(diff_std)
        if t >= 4:
            centered = ntc - mean.unsqueeze(1)
            fft_mag = torch.fft.rfft(centered, dim=1).abs()  # (N, F, C)
            bins = min(self.max_fft_bins, fft_mag.shape[1])
            log_fft = torch.log1p(fft_mag[:, :bins, :]).reshape(n, -1)
            feats.append(log_fft)
        return torch.cat(feats, dim=1)

    def structural_probes(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None,
    ) -> dict[str, float]:
        del y
        ntc = self._to_ntc(x)  # (N, T, C)
        _n, t, c = ntc.shape
        probes: dict[str, float] = {}
        if t < 3:
            return probes

        centered = ntc - ntc.mean(dim=1, keepdim=True)
        var = (centered * centered).mean(dim=1).clamp(min=_EPS)  # (N, C)

        # Autocorrelation across lags up to min(T // 2, 64)
        max_lag = min(t // 2, 64)
        lag_corrs: list[float] = []
        for lag in range(1, max_lag + 1):
            cov = (centered[:, :-lag, :] * centered[:, lag:, :]).mean(dim=1)
            ac = float((cov / var).clamp(-1.0, 1.0).mean().item())
            lag_corrs.append(ac)

        if lag_corrs:
            probes["ts_autocorr_lag1"] = lag_corrs[0]
            threshold = math.exp(-1.0)
            horizon = max_lag
            for idx, val in enumerate(lag_corrs, start=1):
                if val < threshold:
                    horizon = idx
                    break
            probes["ts_memory_horizon"] = float(horizon) / float(t)

        # Normalized spectral entropy
        spec = torch.fft.rfft(centered, dim=1)
        power = (spec.real**2 + spec.imag**2).mean(dim=(0, 2))
        if power.numel() > 1:
            p_sum = float(power.sum().item())
            if p_sum > _EPS:
                p = power / p_sum
                p_pos = p[p > _EPS]
                ent = -float((p_pos * torch.log(p_pos)).sum().item())
                probes["ts_spectral_entropy"] = ent / math.log(float(power.numel()))

        # Cross-channel effective rank
        if c > 1:
            flat_c = ntc.reshape(-1, c)
            eff_c, _, _ = _spectral_metrics(flat_c)
            probes["ts_channel_eff_rank"] = eff_c

        return probes


class DiscreteSeqAdapter:
    """Adapter for discrete token-ID sequences ``(N, T)`` with zero pretraining."""

    def __init__(self, hash_dim: int = 256, pad_token_id: int = 0) -> None:
        self.hash_dim = hash_dim
        self.pad_token_id = pad_token_id

    def to_vectors(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.long()
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(1)
        elif tokens.ndim > 2:
            tokens = tokens.reshape(tokens.shape[0], -1)
        n, t = tokens.shape
        dim = self.hash_dim
        device = tokens.device
        counts = torch.zeros((n, dim), dtype=torch.float32, device=device)
        mask = tokens != self.pad_token_id

        # Hashed unigrams
        uni_idx = torch.remainder(tokens * 2654435761, dim)
        counts.scatter_add_(1, uni_idx, mask.float())

        # Hashed bigrams
        if t >= 2:
            bi_mask = mask[:, :-1] & mask[:, 1:]
            bi_hash = torch.remainder(tokens[:, :-1] * 1000003 + tokens[:, 1:] * 9176 + 17, dim)
            counts.scatter_add_(1, bi_hash, bi_mask.float())

        # TF-IDF weighting + L2 normalization
        df = (counts > 0).float().sum(dim=0, keepdim=True)
        idf = torch.log((n + 1.0) / (df + 1.0)) + 1.0
        tfidf = torch.log1p(counts) * idf
        return F.normalize(tfidf, p=2, dim=1, eps=_EPS)

    @staticmethod
    def _pair_mi(a: torch.Tensor, b: torch.Tensor, h_a: float) -> float:
        if a.numel() < 2 or h_a <= _EPS:
            return 0.0
        # Map pairs to single 64-bit key
        max_b = int(b.max().item()) + 1
        keys = a * max_b + b
        _, joint_counts = torch.unique(keys, return_counts=True)
        p_ab = joint_counts.float() / float(a.numel())
        h_ab = -float((p_ab * torch.log2(p_ab.clamp(min=_EPS))).sum().item())

        _, b_counts = torch.unique(b, return_counts=True)
        p_b = b_counts.float() / float(b.numel())
        h_b = -float((p_b * torch.log2(p_b.clamp(min=_EPS))).sum().item())

        mi = max(0.0, h_a + h_b - h_ab)
        return float(min(1.0, mi / max(h_a, _EPS)))

    def structural_probes(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None,
    ) -> dict[str, float]:
        del y
        tokens = x.long()
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(1)
        elif tokens.ndim > 2:
            tokens = tokens.reshape(tokens.shape[0], -1)
        _n, t = tokens.shape
        mask = tokens != self.pad_token_id
        lengths = mask.sum(dim=1).float()
        valid_tokens = tokens[mask]

        probes: dict[str, float] = {
            "seq_len_mean": float(lengths.mean().item()),
            "seq_len_p95": float(torch.quantile(lengths, 0.95).item()) if lengths.numel() else 0.0,
        }
        if valid_tokens.numel() < 2:
            return probes

        uniq, counts = torch.unique(valid_tokens, return_counts=True)
        total = float(valid_tokens.numel())
        p = counts.float() / total
        h_uni_nat = -float((p * torch.log(p.clamp(min=_EPS))).sum().item())
        h_uni_bits = h_uni_nat / math.log(2.0)

        probes["seq_effective_vocab"] = float(math.exp(h_uni_nat))
        probes["seq_type_token_ratio"] = float(uniq.numel()) / total
        probes["seq_unigram_entropy"] = h_uni_bits

        if t >= 2:
            bi_mask = mask[:, :-1] & mask[:, 1:]
            a1 = tokens[:, :-1][bi_mask]
            b1 = tokens[:, 1:][bi_mask]
            if a1.numel() >= 2:
                mi_lag1 = self._pair_mi(a1, b1, h_uni_bits)
                probes["seq_mi_lag1"] = mi_lag1
                probes["seq_order_sensitivity"] = mi_lag1
                probes["seq_conditional_entropy"] = max(0.0, h_uni_bits * (1.0 - mi_lag1))

        if t >= 5:
            m4 = mask[:, :-4] & mask[:, 4:]
            a4 = tokens[:, :-4][m4]
            b4 = tokens[:, 4:][m4]
            if a4.numel() >= 2:
                probes["seq_mi_lag4"] = self._pair_mi(a4, b4, h_uni_bits)

        return probes


# Register built-in modality adapters
register_modality_adapter("flat", FlatAdapter())
register_modality_adapter("spatial_1d", TimeSeriesAdapter(channels_first=True))
register_modality_adapter("seq_continuous", TimeSeriesAdapter(channels_first=False))
register_modality_adapter("spatial_2d", SpatialAdapter())
register_modality_adapter("spatial_3d", SpatialAdapter())
register_modality_adapter("seq_discrete", DiscreteSeqAdapter())


# ---------------------------------------------------------------------------
# Built-in Task Adapters
# ---------------------------------------------------------------------------


def _eval_single_classification_target(
    z_std: torch.Tensor,
    y_1d: torch.Tensor,
    dist_matrix: torch.Tensor,
    *,
    k: int,
    seed: int,
) -> TaskProbeResult:
    """Evaluate classification Axes 2 & 3 on a 1D integer label vector."""
    n = z_std.shape[0]
    y_long = y_1d.long().reshape(-1)
    uniq, inv, counts = torch.unique(y_long, return_inverse=True, return_counts=True)
    num_classes = int(uniq.numel())
    if num_classes < 2 or n < 6:
        return TaskProbeResult(num_classes=num_classes)

    # Normalized label entropy
    p_cls = counts.float() / float(n)
    h_y = -float((p_cls * torch.log(p_cls.clamp(min=_EPS))).sum().item())
    label_entropy = h_y / math.log(float(num_classes))

    # Deterministic 80/20 split
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n, generator=gen).to(z_std.device)
    split = max(2, min(n - 2, int(round(n * 0.8))))
    tr_idx, va_idx = perm[:split], perm[split:]

    y_onehot = F.one_hot(inv, num_classes=num_classes).float()
    ridge_preds = _ridge_fit_predict(
        z_std.index_select(0, tr_idx),
        y_onehot.index_select(0, tr_idx),
        z_std.index_select(0, va_idx),
    )
    y_va = inv.index_select(0, va_idx)
    raw_lin_acc = max(float((p.argmax(dim=1) == y_va).float().mean().item()) for p in ridge_preds)

    # k-NN probe (train -> val)
    k_eff = max(1, min(k, int(tr_idx.numel())))
    d_va_tr = dist_matrix.index_select(0, va_idx).index_select(1, tr_idx)
    _, nn_pos = torch.topk(d_va_tr, k=k_eff, dim=1, largest=False)
    nn_labels = inv.index_select(0, tr_idx)[nn_pos]  # (N_va, k)
    votes = F.one_hot(nn_labels, num_classes=num_classes).sum(dim=1)
    raw_nl_acc = float((votes.argmax(dim=1) == y_va).float().mean().item())

    chance = 1.0 / float(num_classes)
    lin_norm = float(max(0.0, min(1.0, (raw_lin_acc - chance) / max(1.0 - chance, _EPS))))
    nl_norm = float(max(0.0, min(1.0, (raw_nl_acc - chance) / max(1.0 - chance, _EPS))))

    # Axis 3: k-NN label disagreement (full subsample leave-one-out)
    d_loo = dist_matrix.clone()
    d_loo.fill_diagonal_(float("inf"))
    k_loo = max(1, min(k, n - 1))
    _, loo_idx = torch.topk(d_loo, k=k_loo, dim=1, largest=False)
    loo_labels = inv[loo_idx]
    disagree_per_sample = (loo_labels != inv.unsqueeze(1)).float().mean(dim=1)
    knn_disagreement = float(disagree_per_sample.mean().item())

    # Worst-class disagreement (for classes with >= 2 samples)
    worst_disagree = knn_disagreement
    for c_idx in range(num_classes):
        c_mask = inv == c_idx
        if int(c_mask.sum().item()) >= 2:
            c_val = float(disagree_per_sample[c_mask].mean().item())
            if c_val > worst_disagree:
                worst_disagree = c_val

    # Intra-to-inter nearest-neighbor distance ratio (N2-like)
    same_mask = inv.unsqueeze(1) == inv.unsqueeze(0)
    same_mask.fill_diagonal_(False)
    diff_mask = ~same_mask
    diff_mask.fill_diagonal_(False)

    d_same = d_loo.masked_fill(~same_mask, float("inf")).amin(dim=1)
    d_diff = d_loo.masked_fill(~diff_mask, float("inf")).amin(dim=1)
    valid_n2 = torch.isfinite(d_same) & torch.isfinite(d_diff) & (d_diff > _EPS)
    if int(valid_n2.sum().item()) > 0:
        intra_inter = float(d_same[valid_n2].mean().item()) / float(d_diff[valid_n2].mean().item())
    else:
        intra_inter = 1.0

    return TaskProbeResult(
        linear_score=lin_norm,
        nonlinear_score=nl_norm,
        knn_disagreement=knn_disagreement,
        intra_inter_ratio=intra_inter,
        worst_class_disagreement=worst_disagree,
        label_entropy=label_entropy,
        num_classes=num_classes,
    )


class ClassificationTaskAdapter:
    """Task adapter for single-label and multi-digit discrete classification."""

    def evaluate(
        self,
        z: torch.Tensor,
        x_raw: torch.Tensor,
        y: torch.Tensor | None,
        *,
        dist_matrix: torch.Tensor,
        k: int,
        seed: int,
    ) -> TaskProbeResult:
        del x_raw
        if y is None:
            return TaskProbeResult()
        if y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1):
            return _eval_single_classification_target(
                z, y.reshape(-1), dist_matrix, k=k, seed=seed
            )
        # Multi-column discrete classification (e.g. AddMul/TupleArithmetic digit targets)
        y_2d = y.reshape(y.shape[0], -1)
        cols = min(int(y_2d.shape[1]), 8)
        results = [
            _eval_single_classification_target(
                z, y_2d[:, c], dist_matrix, k=k, seed=seed + c
            )
            for c in range(cols)
        ]
        valid = [r for r in results if r.linear_score is not None]
        if not valid:
            return TaskProbeResult()

        def _avg(vals: list[float | None]) -> float | None:
            clean = [v for v in vals if v is not None]
            return float(sum(clean) / len(clean)) if clean else None

        max_classes = max((r.num_classes or 0) for r in valid)
        return TaskProbeResult(
            linear_score=_avg([r.linear_score for r in valid]),
            nonlinear_score=_avg([r.nonlinear_score for r in valid]),
            knn_disagreement=_avg([r.knn_disagreement for r in valid]),
            intra_inter_ratio=_avg([r.intra_inter_ratio for r in valid]),
            worst_class_disagreement=max(
                r.worst_class_disagreement
                for r in valid
                if r.worst_class_disagreement is not None
            ),
            label_entropy=_avg([r.label_entropy for r in valid]),
            num_classes=max_classes if max_classes > 0 else None,
        )


class MultiLabelTaskAdapter:
    """Task adapter for multi-label binary targets ``(N, C)``."""

    def evaluate(
        self,
        z: torch.Tensor,
        x_raw: torch.Tensor,
        y: torch.Tensor | None,
        *,
        dist_matrix: torch.Tensor,
        k: int,
        seed: int,
    ) -> TaskProbeResult:
        del x_raw
        if y is None:
            return TaskProbeResult()
        y_bin = (y.float().reshape(y.shape[0], -1) > 0.5).float()
        n, c = y_bin.shape
        if n < 6 or c < 1:
            return TaskProbeResult(num_classes=c)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(n, generator=gen).to(z.device)
        split = max(2, min(n - 2, int(round(n * 0.8))))
        tr_idx, va_idx = perm[:split], perm[split:]

        preds = _ridge_fit_predict(
            z.index_select(0, tr_idx),
            y_bin.index_select(0, tr_idx),
            z.index_select(0, va_idx),
        )
        y_va = y_bin.index_select(0, va_idx)
        lin_acc = max(float(((p > 0.5).float() == y_va).float().mean().item()) for p in preds)

        k_eff = max(1, min(k, int(tr_idx.numel())))
        d_va_tr = dist_matrix.index_select(0, va_idx).index_select(1, tr_idx)
        _, nn_pos = torch.topk(d_va_tr, k=k_eff, dim=1, largest=False)
        nn_pred = (y_bin.index_select(0, tr_idx)[nn_pos].mean(dim=1) > 0.5).float()
        nl_acc = float((nn_pred == y_va).float().mean().item())

        # Normalize above majority baseline per label
        pos_rate = y_bin.mean(dim=0)
        chance = float(torch.maximum(pos_rate, 1.0 - pos_rate).mean().item())
        lin_norm = float(max(0.0, min(1.0, (lin_acc - chance) / max(1.0 - chance, _EPS))))
        nl_norm = float(max(0.0, min(1.0, (nl_acc - chance) / max(1.0 - chance, _EPS))))

        # Leave-one-out Hamming disagreement
        d_loo = dist_matrix.clone()
        d_loo.fill_diagonal_(float("inf"))
        k_loo = max(1, min(k, n - 1))
        _, loo_idx = torch.topk(d_loo, k=k_loo, dim=1, largest=False)
        nn_y = y_bin[loo_idx]  # (N, k, C)
        disagree = float((nn_y != y_bin.unsqueeze(1)).float().mean().item())

        return TaskProbeResult(
            linear_score=lin_norm,
            nonlinear_score=nl_norm,
            knn_disagreement=disagree,
            intra_inter_ratio=None,
            worst_class_disagreement=None,
            label_entropy=None,
            num_classes=c,
        )


class RegressionTaskAdapter:
    """Task adapter for scalar, vector, or dense continuous regression (and forecasting)."""

    def evaluate(
        self,
        z: torch.Tensor,
        x_raw: torch.Tensor,
        y: torch.Tensor | None,
        *,
        dist_matrix: torch.Tensor,
        k: int,
        seed: int,
    ) -> TaskProbeResult:
        del x_raw
        if y is None:
            return TaskProbeResult()
        yf = y.float().reshape(y.shape[0], -1)
        n = yf.shape[0]
        if n < 6:
            return TaskProbeResult()

        gen = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(n, generator=gen).to(z.device)
        split = max(2, min(n - 2, int(round(n * 0.8))))
        tr_idx, va_idx = perm[:split], perm[split:]

        preds = _ridge_fit_predict(
            z.index_select(0, tr_idx),
            yf.index_select(0, tr_idx),
            z.index_select(0, va_idx),
        )
        y_va = yf.index_select(0, va_idx)
        lin_r2 = max(_r2_score(y_va, p) for p in preds)

        k_eff = max(1, min(k, int(tr_idx.numel())))
        d_va_tr = dist_matrix.index_select(0, va_idx).index_select(1, tr_idx)
        _, nn_pos = torch.topk(d_va_tr, k=k_eff, dim=1, largest=False)
        nn_pred = yf.index_select(0, tr_idx)[nn_pos].mean(dim=1)
        nl_r2 = _r2_score(y_va, nn_pred)

        # Local target roughness: mean variance among k-NN normalized by global variance
        d_loo = dist_matrix.clone()
        d_loo.fill_diagonal_(float("inf"))
        k_loo = max(1, min(k, n - 1))
        _, loo_idx = torch.topk(d_loo, k=k_loo, dim=1, largest=False)
        local_var = float(((yf[loo_idx] - yf.unsqueeze(1)) ** 2).mean().item())
        global_var = float(((yf - yf.mean(dim=0, keepdim=True)) ** 2).mean().item())
        roughness = float(min(1.0, local_var / max(global_var, _EPS))) if global_var > _EPS else 0.0

        return TaskProbeResult(
            linear_score=lin_r2,
            nonlinear_score=nl_r2,
            knn_disagreement=roughness,
            intra_inter_ratio=None,
            worst_class_disagreement=None,
            label_entropy=None,
            num_classes=None,
        )


class LanguageModelingTaskAdapter:
    """Task adapter for discrete next-token / seq2seq language modeling."""

    def evaluate(
        self,
        z: torch.Tensor,
        x_raw: torch.Tensor,
        y: torch.Tensor | None,
        *,
        dist_matrix: torch.Tensor,
        k: int,
        seed: int,
    ) -> TaskProbeResult:
        del z, dist_matrix, k, seed
        target = y if y is not None else x_raw
        tokens = target.long()
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(1)
        elif tokens.ndim > 2:
            tokens = tokens.reshape(tokens.shape[0], -1)

        mask = tokens != 0
        valid = tokens[mask]
        if valid.numel() < 4:
            return TaskProbeResult()

        uniq, counts = torch.unique(valid, return_counts=True)
        vocab = int(uniq.numel())
        if vocab < 2:
            return TaskProbeResult(num_classes=vocab)

        p = counts.float() / float(valid.numel())
        h_uni = -float((p * torch.log2(p.clamp(min=_EPS))).sum().item())
        max_h = math.log2(float(vocab))
        label_entropy = float(min(1.0, h_uni / max(max_h, _EPS)))
        # Linear baseline = unigram predictability (1 - normalized entropy)
        lin_score = float(max(0.0, 1.0 - label_entropy))

        # Non-linear / contextual baseline = bigram predictability
        nl_score = lin_score
        if tokens.shape[1] >= 2:
            bi_mask = mask[:, :-1] & mask[:, 1:]
            a = tokens[:, :-1][bi_mask]
            b = tokens[:, 1:][bi_mask]
            if a.numel() >= 2:
                mi_norm = DiscreteSeqAdapter._pair_mi(a, b, h_uni)
                h_cond = max(0.0, h_uni * (1.0 - mi_norm))
                nl_score = float(max(lin_score, min(1.0, 1.0 - h_cond / max(max_h, _EPS))))

        return TaskProbeResult(
            linear_score=lin_score,
            nonlinear_score=nl_score,
            knn_disagreement=float(1.0 - nl_score),
            intra_inter_ratio=None,
            worst_class_disagreement=None,
            label_entropy=label_entropy,
            num_classes=vocab,
        )


class UnsupervisedTaskAdapter:
    """Task adapter for unlabeled / SSL / generative datasets."""

    def evaluate(
        self,
        z: torch.Tensor,
        x_raw: torch.Tensor,
        y: torch.Tensor | None,
        *,
        dist_matrix: torch.Tensor,
        k: int,
        seed: int,
    ) -> TaskProbeResult:
        del z, x_raw, y, dist_matrix, k, seed
        return TaskProbeResult()


# Register built-in task adapters
register_task_adapter("classification", ClassificationTaskAdapter())
register_task_adapter("multi_label", MultiLabelTaskAdapter())
register_task_adapter("regression", RegressionTaskAdapter())
register_task_adapter("forecasting", RegressionTaskAdapter())
register_task_adapter("language_modeling", LanguageModelingTaskAdapter())
register_task_adapter("unsupervised", UnsupervisedTaskAdapter())


# ---------------------------------------------------------------------------
# Inference & extraction helpers
# ---------------------------------------------------------------------------


def infer_modality(x: torch.Tensor) -> ModalityType:
    """Infer :data:`ModalityType` from input tensor rank and dtype."""
    is_int = not x.is_floating_point() and x.dtype != torch.bool
    if x.ndim == 2:
        return "seq_discrete" if is_int else "flat"
    if x.ndim == 3:
        return "seq_discrete" if is_int else "seq_continuous"
    if x.ndim == 4:
        return "spatial_2d"
    if x.ndim == 5:
        return "spatial_3d"
    return "flat"


def infer_task_type(
    y: torch.Tensor | None,
    modality: ModalityType,
    hint: str | None = None,
) -> TaskType:
    """Infer :data:`TaskType` from target tensor, modality, and optional provider hint."""
    if y is None:
        return "unsupervised"
    valid_hints: set[str] = {
        "classification",
        "multi_label",
        "regression",
        "forecasting",
        "language_modeling",
        "unsupervised",
    }
    if hint in valid_hints:
        return hint  # type: ignore[return-value]

    is_int = not y.is_floating_point() and y.dtype != torch.bool
    if y.ndim == 1:
        return "classification" if (is_int or y.dtype == torch.bool) else "regression"

    if y.ndim == 2:
        if y.shape[1] == 1:
            return "classification" if (is_int or y.dtype == torch.bool) else "regression"
        if is_int:
            if modality == "seq_discrete":
                return "language_modeling"
            return "classification"
        # Float 2D target: check if binary multi-label
        uniq = torch.unique(y)
        if uniq.numel() <= 2 and bool(((uniq == 0.0) | (uniq == 1.0)).all().item()):
            return "multi_label"
        if modality in ("spatial_1d", "seq_continuous"):
            return "forecasting"
        return "regression"

    if modality in ("spatial_1d", "seq_continuous") and y.is_floating_point():
        return "forecasting"
    return "classification" if is_int else "regression"


def _stack_or_pad(items: list[torch.Tensor]) -> torch.Tensor:
    """Stack equal-shaped tensors, or right-pad 1D sequences to max length."""
    first_shape = items[0].shape
    if all(t.shape == first_shape for t in items):
        return torch.stack(items, dim=0)
    if all(t.ndim == 1 for t in items):
        max_len = max(t.shape[0] for t in items)
        out = torch.zeros((len(items), max_len), dtype=items[0].dtype)
        for i, t in enumerate(items):
            out[i, : t.shape[0]] = t
        return out
    raise ValueError(
        f"Cannot collate heterogeneous sample shapes for complexity profiling: "
        f"{first_shape} vs {items[1].shape}"
    )


def _extract_from_dataset(
    dataset: Dataset,
    *,
    max_samples: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Deterministically extract ``(x, y, total_len)`` from a PyTorch Dataset."""
    total_len = len(dataset)  # type: ignore[arg-type]
    if total_len == 0:
        raise ValueError("Cannot compute complexity on an empty dataset.")
    n_take = min(total_len, max_samples)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx_t = torch.randperm(total_len, generator=gen)[:n_take]

    # Fast path: only when __getitem__ is BaseTensorDataset's unmodified tensor indexing
    from positronixlab.dataprovider.dataprovider import BaseTensorDataset

    if isinstance(dataset, Subset):
        base = dataset.dataset
        if (
            isinstance(base, BaseTensorDataset)
            and type(base).__getitem__ is BaseTensorDataset.__getitem__
            and getattr(base, "transforms", None) is None
        ):
            sub_idx = torch.as_tensor(dataset.indices, dtype=torch.long)[idx_t]
            x = base.x[sub_idx].clone()
            y = base.y[sub_idx].clone() if isinstance(base.y, torch.Tensor) else None
            return x, y, total_len

    if (
        isinstance(dataset, BaseTensorDataset)
        and type(dataset).__getitem__ is BaseTensorDataset.__getitem__
        and getattr(dataset, "transforms", None) is None
    ):
        x = dataset.x[idx_t].clone()
        y = dataset.y[idx_t].clone() if isinstance(dataset.y, torch.Tensor) else None
        return x, y, total_len

    # Generic dataset fallback
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    has_y = True
    for i in idx_t.tolist():
        item = dataset[i]
        if isinstance(item, (tuple, list)):
            x_item = item[0]
            y_item = item[1] if len(item) >= 2 else None
        elif isinstance(item, dict):
            x_item = item.get("x", item.get("input", item.get("inputs")))
            y_item = item.get("y", item.get("target", item.get("label")))
        else:
            x_item = item
            y_item = None

        xs.append(torch.as_tensor(x_item))
        if y_item is None:
            has_y = False
        else:
            ys.append(torch.as_tensor(y_item))

    x_tensor = _stack_or_pad(xs)
    y_tensor = _stack_or_pad(ys) if (has_y and len(ys) == len(xs)) else None
    return x_tensor, y_tensor, total_len


def _compute_composite_score(
    *,
    effective_rank: float,
    ambient_dim: int,
    representation_gap: float | None,
    nonlinearity_gap: float | None,
    knn_disagreement: float | None,
    masked_predictability: float | None,
) -> float:
    """Combine normalized axes into a bounded summary score in ``[0, 1]``."""
    # Normalized log dimensionality in [0, 1]
    dim_norm = math.log1p(max(0.0, effective_rank - 1.0)) / max(
        math.log1p(max(1.0, float(ambient_dim))), _EPS
    )
    dim_norm = max(0.0, min(1.0, dim_norm))

    components: list[tuple[float, float]] = [(0.25, dim_norm)]
    if representation_gap is not None:
        components.append((0.35, max(0.0, min(1.0, representation_gap))))
    if knn_disagreement is not None:
        components.append((0.25, max(0.0, min(1.0, knn_disagreement))))
    if nonlinearity_gap is not None:
        components.append((0.15, max(0.0, min(1.0, nonlinearity_gap))))
    if representation_gap is None and masked_predictability is not None:
        # Unsupervised fallback: lower masked predictability -> harder / less redundant
        components.append((0.50, max(0.0, min(1.0, 1.0 - masked_predictability))))

    w_sum = sum(w for w, _ in components)
    return float(sum(w * v for w, v in components) / max(w_sum, _EPS))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_complexity(
    source: DataProvider | Dataset | tuple[torch.Tensor, torch.Tensor | None] | torch.Tensor,
    *,
    split: SplitName = "train",
    max_samples: int = 2048,
    k: int = 5,
    seed: int = 42,
    modality: ModalityType | str | None = None,
    task_type: TaskType | str | None = None,
    encoder: Callable[[torch.Tensor], torch.Tensor] | None = None,
    compute_masked_predictability: bool | None = None,
    device: str | torch.device = "cpu",
) -> DatasetComplexity:
    """Compute a 4-axis :class:`DatasetComplexity` profile for a dataset or provider.

    Parameters
    ----------
    source:
        A :class:`DataProvider`, PyTorch ``Dataset``, ``(x, y)`` tensor tuple,
        or unlabeled ``x`` tensor.
    split:
        Split to sample when *source* is a ``DataProvider`` (default ``"train"``).
    max_samples:
        Maximum number of samples drawn deterministically for profiling.
    k:
        Number of nearest neighbors for k-NN separability and overlap probes.
    seed:
        Random seed for deterministic subsampling and train/val splitting.
    modality:
        Optional explicit modality key (registered in :data:`MODALITY_ADAPTERS`).
        Inferred automatically from tensor shape & dtype when ``None``.
    task_type:
        Optional explicit task key (registered in :data:`TASK_ADAPTERS`).
        Inferred automatically from target tensor & provider metadata when ``None``.
    encoder:
        Optional feature extractor ``x -> [N, D]`` overriding the modality
        adapter's default vectorization for the universal core.
    compute_masked_predictability:
        Whether to run the self-supervised masked predictability probe. Defaults
        to ``True`` for unsupervised tasks and ``False`` otherwise (can be set
        to ``True`` for any task).
    device:
        Torch device used for linear algebra and pairwise distances.
    """
    provider_hint: str | None = None
    if isinstance(source, torch.Tensor):
        total_len = int(source.shape[0])
        n_take = min(total_len, max_samples)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        idx = torch.randperm(total_len, generator=gen)[:n_take]
        x_raw = source[idx]
        y_raw: torch.Tensor | None = None
    elif isinstance(source, tuple) and len(source) == 2 and isinstance(source[0], torch.Tensor):
        total_len = int(source[0].shape[0])
        n_take = min(total_len, max_samples)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        idx = torch.randperm(total_len, generator=gen)[:n_take]
        x_raw = source[0][idx]
        y_raw = source[1][idx] if isinstance(source[1], torch.Tensor) else None
    elif hasattr(source, "dataset_train") or hasattr(source, "dataset"):
        split_map = {
            "train": getattr(source, "dataset_train", None),
            "val": getattr(source, "dataset_val", None),
            "test": getattr(source, "dataset_test", None),
        }
        ds = split_map.get(split) or getattr(source, "dataset", None)
        if ds is None:
            raise ValueError(f"DataProvider has no dataset for split={split!r}.")
        provider_hint = getattr(source, "task_type", None)
        x_raw, y_raw, total_len = _extract_from_dataset(ds, max_samples=max_samples, seed=seed)
    elif isinstance(source, Dataset):
        x_raw, y_raw, total_len = _extract_from_dataset(
            source, max_samples=max_samples, seed=seed
        )
    else:
        raise TypeError(
            "source must be a DataProvider, Dataset, (x, y) tensor tuple, or Tensor."
        )

    dev = torch.device(device)
    x_raw = x_raw.to(dev)
    if y_raw is not None:
        y_raw = y_raw.to(dev)

    resolved_modality: ModalityType = (
        modality  # type: ignore[assignment]
        if modality is not None
        else infer_modality(x_raw)
    )
    if resolved_modality not in MODALITY_ADAPTERS:
        raise KeyError(
            f"Unknown modality {resolved_modality!r}. Registered: {sorted(MODALITY_ADAPTERS)}"
        )

    resolved_task: TaskType = (
        task_type  # type: ignore[assignment]
        if task_type is not None
        else infer_task_type(y_raw, resolved_modality, hint=provider_hint)
    )
    if resolved_task not in TASK_ADAPTERS:
        raise KeyError(
            f"Unknown task_type {resolved_task!r}. Registered: {sorted(TASK_ADAPTERS)}"
        )

    modality_adapter = MODALITY_ADAPTERS[resolved_modality]
    task_adapter = TASK_ADAPTERS[resolved_task]

    with torch.no_grad():
        # Modality vectorization & structural probes
        z_raw = encoder(x_raw).float() if encoder is not None else modality_adapter.to_vectors(x_raw)
        if z_raw.ndim != 2:
            z_raw = z_raw.reshape(z_raw.shape[0], -1)
        use_per_feature_std = resolved_modality in ("flat", "spatial_1d", "seq_continuous")
        z_std = _standardize(z_raw, per_feature=use_per_feature_std)
        modality_probes = modality_adapter.structural_probes(x_raw, y_raw)

        # Pairwise Euclidean distance matrix (shared across TwoNN & TaskAdapter)
        dist_matrix = torch.cdist(z_std, z_std, p=2.0)

        # Axis 1: Intrinsic dimensionality
        eff_rank, pr, pca_dim_95 = _spectral_metrics(z_std)
        twonn_dim = _twonn_intrinsic_dim(dist_matrix)
        curvature_ratio = eff_rank / max(twonn_dim, _EPS)

        # Axes 2 & 3: Task-specific separability & overlap
        task_res = task_adapter.evaluate(
            z_std,
            x_raw,
            y_raw,
            dist_matrix=dist_matrix,
            k=k,
            seed=seed,
        )

        lin = task_res.linear_score
        nl = task_res.nonlinear_score
        nl_gap = max(0.0, nl - lin) if (lin is not None and nl is not None) else None
        rep_gap = (
            max(0.0, 1.0 - max(lin, nl))
            if (lin is not None and nl is not None)
            else (max(0.0, 1.0 - lin) if lin is not None else None)
        )

        # Axis 4: Structure & data regime
        spatial_autocorr = modality_probes.get("spatial_autocorr_lag1")
        n_classes = task_res.num_classes
        sample_to_complexity = float(total_len) / max(
            1.0, eff_rank * float(max(1, n_classes or 1))
        )

        run_masked = (
            compute_masked_predictability
            if compute_masked_predictability is not None
            else (resolved_task == "unsupervised")
        )
        masked_pred = (
            _masked_predictability_probe(z_std, seed=seed) if run_masked else None
        )

        ambient_dim = int(x_raw[0].numel())
        composite = _compute_composite_score(
            effective_rank=eff_rank,
            ambient_dim=max(ambient_dim, int(z_raw.shape[1])),
            representation_gap=rep_gap,
            nonlinearity_gap=nl_gap,
            knn_disagreement=task_res.knn_disagreement,
            masked_predictability=masked_pred,
        )

    return DatasetComplexity(
        modality=resolved_modality,
        task_type=resolved_task,
        n_train=total_len,
        input_shape=tuple(int(s) for s in x_raw.shape[1:]),
        ambient_dim=ambient_dim,
        num_classes=n_classes,
        sample_size_used=int(x_raw.shape[0]),
        effective_rank=eff_rank,
        participation_ratio=pr,
        pca_dim_95=pca_dim_95,
        twonn_dim=twonn_dim,
        curvature_ratio=curvature_ratio,
        linear_score=lin,
        nonlinear_score=nl,
        nonlinearity_gap=nl_gap,
        representation_gap=rep_gap,
        knn_disagreement=task_res.knn_disagreement,
        intra_inter_ratio=task_res.intra_inter_ratio,
        worst_class_disagreement=task_res.worst_class_disagreement,
        spatial_autocorr=spatial_autocorr,
        sample_to_complexity=sample_to_complexity,
        label_entropy=task_res.label_entropy,
        masked_predictability=masked_pred,
        modality_probes=modality_probes,
        composite_score=composite,
    )


def _next_pow2(value: float, *, low: int = 16, high: int = 2048) -> int:
    """Round *value* up to a power of 2 clamped to ``[low, high]``."""
    v = max(float(low), min(float(high), float(value)))
    p = 1 << int(math.ceil(math.log2(max(v, 1.0))))
    return max(low, min(high, p))


def suggest_nas_priors(complexity: DatasetComplexity) -> dict[str, Any]:
    """Translate a :class:`DatasetComplexity` profile into soft NAS search-space priors.

    Returns framework-agnostic bounds and center points suitable for seeding
    ``TemplateBase`` or ``hpo.Experiment`` (Ax) search spaces (``MetaModelV2`` is a
    proposed future consumer, not yet implemented).
    """
    # 1. Recommended architecture families
    families: list[str]
    pe_hint: str | None = None
    if complexity.modality in ("spatial_2d", "spatial_3d"):
        ac = complexity.spatial_autocorr or 0.0
        decay = complexity.modality_probes.get("spatial_corr_decay", 0.0)
        if ac < 0.15:
            families = ["mlp"]
        elif decay >= 0.5:
            families = ["cnn", "transformer", "mlp"]
        else:
            families = ["cnn", "mlp", "transformer"]
    elif complexity.modality in ("spatial_1d", "seq_continuous"):
        horizon = complexity.modality_probes.get("ts_memory_horizon", 0.1)
        spec_ent = complexity.modality_probes.get("ts_spectral_entropy", 0.5)
        pe_hint = "rope" if horizon >= 0.25 else "sincos"
        if horizon >= 0.25:
            families = ["transformer", "rnn", "cnn"]
        elif spec_ent < 0.4:
            families = ["cnn", "rnn", "transformer"]
        else:
            families = ["rnn", "cnn", "transformer"]
    elif complexity.modality == "seq_discrete":
        order_sens = complexity.modality_probes.get("seq_order_sensitivity", 0.0)
        mi4 = complexity.modality_probes.get("seq_mi_lag4", 0.0)
        pe_hint = "rope" if complexity.modality_probes.get("seq_len_p95", 0.0) > 64 else "sincos"
        if order_sens < 0.05 and mi4 < 0.03:
            families = ["mlp", "transformer", "rnn"]
        elif mi4 >= 0.1:
            families = ["transformer", "rnn"]
        else:
            families = ["rnn", "transformer"]
    else:
        families = ["mlp"]

    # 2. Layer width anchored around intrinsic dim + classes
    base_width = max(
        complexity.effective_rank * 2.0,
        float(complexity.pca_dim_95),
        float((complexity.num_classes or 1) * 4),
    )
    width_center = _next_pow2(base_width, low=32, high=1024)
    width_min = max(16, width_center // 2)
    width_max = min(2048, width_center * 4)

    # 3. Depth anchored around non-linearity gap + representation gap
    nl_gap = complexity.nonlinearity_gap or 0.0
    rep_gap = complexity.representation_gap or (complexity.composite_score * 0.5)
    depth_signal = 2.0 * nl_gap + 3.0 * rep_gap
    min_layers = max(1, min(6, 1 + int(round(depth_signal))))
    max_layers = max(min_layers + 2, min(16, min_layers * 2 + 2))
    center_layers = (min_layers + max_layers) // 2

    # 4. Regularization scaled by overlap and sample scarcity
    overlap = complexity.knn_disagreement or 0.0
    scarce = 1.0 if complexity.sample_to_complexity < 10.0 else (
        0.5 if complexity.sample_to_complexity < 50.0 else 0.0
    )
    reg_pressure = min(1.0, 0.6 * overlap + 0.4 * scarce)
    dropout_min = round(0.05 * reg_pressure, 3)
    dropout_max = round(min(0.6, 0.15 + 0.4 * reg_pressure), 3)
    wd_min = 1e-6 if reg_pressure < 0.2 else 1e-5
    wd_max = 1e-2 if reg_pressure >= 0.5 else 1e-3

    # 5. Latent bottleneck (AE/VAE/SSL) & PositronixLab modular_space_size
    latent_min = max(2, int(round(max(2.0, complexity.twonn_dim))))
    latent_max = max(latent_min * 2, _next_pow2(complexity.effective_rank * 2.0, low=8, high=512))
    modular_space_hint = (
        max(2, int(round(math.log2(max(4.0, complexity.effective_rank))))),
        max(8, min(64, int(round(complexity.effective_rank * 0.5)) + 4)),
    )

    priors: dict[str, Any] = {
        "recommended_families": families,
        "hidden_dim_range": (width_min, width_max),
        "hidden_dim_center": width_center,
        "num_layers_range": (min_layers, max_layers),
        "num_layers_center": center_layers,
        "dropout_range": (dropout_min, dropout_max),
        "weight_decay_range": (wd_min, wd_max),
        "latent_dim_range": (latent_min, latent_max),
        "modular_space_size_range": modular_space_hint,
        "positional_encoding_hint": pe_hint,
    }

    if complexity.masked_predictability is not None:
        # Higher redundancy -> higher MAE mask ratio
        mask_ratio = round(0.15 + 0.60 * max(0.0, min(1.0, complexity.masked_predictability)), 2)
        priors["mae_mask_ratio_hint"] = mask_ratio

    return priors
