"""Unit tests for dataset complexity profiling and NAS prior generation."""

from __future__ import annotations

import json
import math

import pytest
import torch
from torch.utils.data import Dataset

from positronixlab.dataprovider import (
    AddMulDataProvider,
    BaseTensorDataset,
    DataProvider,
    DatasetComplexity,
    IrisDataProvider,
    compute_complexity,
    infer_modality,
    infer_task_type,
    suggest_nas_priors,
)


class _DummyProvider(DataProvider, register=False):
    def __init__(self, x: torch.Tensor, y: torch.Tensor | None = None) -> None:
        super().__init__(batch_size=16, num_workers=0)
        ds = BaseTensorDataset(x, y if y is not None else torch.zeros(x.shape[0], dtype=torch.long))
        if y is None:
            ds._full_y = None  # type: ignore[assignment]
        self._split_dataset(ds, split=(0.8, 0.2), seed=42)


class _VarLenSeqDataset(Dataset):
    """Variable-length discrete token sequence dataset."""

    def __init__(self, n: int = 80, seed: int = 0) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.items: list[tuple[torch.Tensor, int]] = []
        for i in range(n):
            length = 6 + (i % 7)
            label = i % 2
            base = 2 if label == 0 else 10
            seq = base + torch.randint(0, 4, (length,), generator=gen)
            self.items.append((seq, label))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.items[idx]


# ---------------------------------------------------------------------------
# Axis 1: Intrinsic dimensionality
# ---------------------------------------------------------------------------


def test_low_rank_subspace_intrinsic_dim() -> None:
    """Rank-3 linear subspace embedded in R^48 should report low intrinsic dim."""
    gen = torch.Generator().manual_seed(0)
    z_latent = torch.randn(300, 3, generator=gen)
    proj = torch.randn(3, 48, generator=gen)
    x = z_latent @ proj + 0.01 * torch.randn(300, 48, generator=gen)
    y = (z_latent[:, 0] > 0).long()

    c = compute_complexity((x, y), max_samples=300, seed=0)
    assert c.modality == "flat"
    assert c.task_type == "classification"
    assert c.ambient_dim == 48
    assert c.pca_dim_95 <= 5
    assert c.effective_rank < 6.0
    assert c.twonn_dim < 6.0


# ---------------------------------------------------------------------------
# Axes 2 & 3: Separability, XOR non-linearity gap, and label-blindness fix
# ---------------------------------------------------------------------------


def test_linear_vs_xor_vs_random_labels() -> None:
    """Verify linear, non-linear (XOR), and random-label datasets separate cleanly."""
    gen = torch.Generator().manual_seed(7)
    n = 400
    x = torch.randn(n, 2, generator=gen)
    # 1. Linearly separable
    y_lin = (x[:, 0] + x[:, 1] > 0).long()
    # 2. XOR (non-linearly separable, linear = chance)
    y_xor = ((x[:, 0] > 0) ^ (x[:, 1] > 0)).long()
    # 3. Random labels (identical X, unlearnable)
    y_rand = torch.randint(0, 2, (n,), generator=gen)

    c_lin = compute_complexity((x, y_lin), max_samples=n, seed=7)
    c_xor = compute_complexity((x, y_xor), max_samples=n, seed=7)
    c_rand = compute_complexity((x, y_rand), max_samples=n, seed=7)

    # Identical X -> identical Axis 1
    assert math.isclose(c_lin.effective_rank, c_rand.effective_rank, rel_tol=1e-5)
    assert math.isclose(c_lin.twonn_dim, c_rand.twonn_dim, rel_tol=1e-5)

    # Linear task: high linear score, low overlap, low composite
    assert c_lin.linear_score is not None and c_lin.linear_score > 0.85
    assert c_lin.knn_disagreement is not None and c_lin.knn_disagreement < 0.15

    # XOR task: low linear score, high non-linear score -> large nonlinearity_gap
    assert c_xor.linear_score is not None and c_xor.linear_score < 0.25
    assert c_xor.nonlinear_score is not None and c_xor.nonlinear_score > 0.80
    assert c_xor.nonlinearity_gap is not None and c_xor.nonlinearity_gap > 0.55

    # Random labels: high representation gap, high overlap, highest composite
    assert c_rand.representation_gap is not None and c_rand.representation_gap > 0.70
    assert c_rand.knn_disagreement is not None and c_rand.knn_disagreement > 0.35
    assert c_rand.composite_score > c_lin.composite_score

    # NAS priors should suggest deeper network for XOR/random than linear
    priors_lin = suggest_nas_priors(c_lin)
    priors_xor = suggest_nas_priors(c_xor)
    assert priors_xor["num_layers_range"][0] >= priors_lin["num_layers_range"][0]


# ---------------------------------------------------------------------------
# Modalities: Spatial 2D/3D, Time Series, Discrete Language Sequences
# ---------------------------------------------------------------------------


def test_spatial_2d_smooth_vs_permuted_images() -> None:
    """Smooth images should have high spatial autocorr and prefer CNN; permuted prefer MLP."""
    gen = torch.Generator().manual_seed(11)
    n = 160
    # Smooth blobs via low-res upsampling
    low = torch.randn(n, 1, 4, 4, generator=gen)
    smooth = torch.nn.functional.interpolate(low, size=(16, 16), mode="bilinear", align_corners=False)
    y = (low.mean(dim=(1, 2, 3)) > 0).long()

    # Permute pixels identically across samples (PermutedMNIST-style)
    perm = torch.randperm(16 * 16, generator=gen)
    permuted = smooth.reshape(n, 1, -1)[:, :, perm].reshape(n, 1, 16, 16)

    c_smooth = compute_complexity((smooth, y), max_samples=n, seed=11)
    c_perm = compute_complexity((permuted, y), max_samples=n, seed=11)

    assert c_smooth.modality == "spatial_2d"
    assert c_smooth.spatial_autocorr is not None and c_smooth.spatial_autocorr > 0.75
    assert c_perm.spatial_autocorr is not None and abs(c_perm.spatial_autocorr) < 0.20

    assert suggest_nas_priors(c_smooth)["recommended_families"][0] == "cnn"
    assert suggest_nas_priors(c_perm)["recommended_families"][0] == "mlp"


def test_spatial_3d_modality() -> None:
    gen = torch.Generator().manual_seed(13)
    x = torch.randn(40, 2, 6, 6, 6, generator=gen)
    y = torch.randint(0, 3, (40,), generator=gen)
    c = compute_complexity((x, y), max_samples=40, seed=13)
    assert c.modality == "spatial_3d"
    assert c.spatial_autocorr is not None
    assert "spatial_autocorr_lag1" in c.modality_probes


def test_timeseries_periodic_vs_noise_and_forecasting() -> None:
    """Periodic sine waves have lower spectral entropy and longer memory than white noise."""
    gen = torch.Generator().manual_seed(17)
    n, t, c_dim = 120, 48, 2
    grid = torch.linspace(0, 4 * math.pi, t).unsqueeze(0).unsqueeze(-1)
    phases = torch.rand(n, 1, c_dim, generator=gen) * 2 * math.pi
    x_periodic = torch.sin(grid + phases)
    y_forecast = torch.sin(grid[:, :4, :] + phases)  # next-step style continuous target

    x_noise = torch.randn(n, t, c_dim, generator=gen)
    y_noise = torch.randn(n, 4, c_dim, generator=gen)

    c_per = compute_complexity((x_periodic, y_forecast), max_samples=n, seed=17)
    c_noi = compute_complexity((x_noise, y_noise), max_samples=n, seed=17)

    assert c_per.modality == "seq_continuous"
    assert c_per.task_type == "forecasting"
    assert c_per.modality_probes["ts_spectral_entropy"] < c_noi.modality_probes["ts_spectral_entropy"]
    assert c_per.modality_probes["ts_memory_horizon"] > c_noi.modality_probes["ts_memory_horizon"]
    assert suggest_nas_priors(c_per)["positional_encoding_hint"] in ("rope", "sincos")


def test_discrete_sequence_structured_vs_random_and_lm() -> None:
    """Structured Markov token sequences show higher order sensitivity than uniform noise."""
    gen = torch.Generator().manual_seed(23)
    n, t, vocab = 120, 24, 16

    # Deterministic cycle + tiny jitter: strong bigram & lag-4 mutual information
    starts = torch.randint(1, vocab, (n, 1), generator=gen)
    offsets = torch.arange(t).unsqueeze(0)
    x_struct = ((starts + offsets) % (vocab - 1)) + 1
    y_struct = x_struct.clone()

    x_rand = torch.randint(1, vocab, (n, t), generator=gen)
    y_rand = x_rand.clone()

    c_struct = compute_complexity((x_struct, y_struct), max_samples=n, seed=23)
    c_rand = compute_complexity((x_rand, y_rand), max_samples=n, seed=23)

    assert c_struct.modality == "seq_discrete"
    assert c_struct.task_type == "language_modeling"
    assert (
        c_struct.modality_probes["seq_order_sensitivity"]
        > c_rand.modality_probes["seq_order_sensitivity"] + 0.4
    )
    assert c_struct.nonlinearity_gap is not None and c_struct.nonlinearity_gap > 0.5


def test_variable_length_sequence_dataset() -> None:
    ds = _VarLenSeqDataset(n=80, seed=3)
    c = compute_complexity(ds, max_samples=80, seed=3)
    assert c.modality == "seq_discrete"
    assert c.task_type == "classification"
    assert c.linear_score is not None and c.linear_score > 0.85


# ---------------------------------------------------------------------------
# Tasks: Regression, Multi-label, Unsupervised (MAE redundancy probe)
# ---------------------------------------------------------------------------


def test_regression_and_multilabel_and_unsupervised() -> None:
    gen = torch.Generator().manual_seed(29)
    n = 200
    x = torch.randn(n, 8, generator=gen)

    # Regression
    w = torch.randn(8, 1, generator=gen)
    y_reg = (x @ w).squeeze(-1) + 0.05 * torch.randn(n, generator=gen)
    c_reg = compute_complexity((x, y_reg), max_samples=n, seed=29)
    assert c_reg.task_type == "regression"
    assert c_reg.linear_score is not None and c_reg.linear_score > 0.90

    # Multi-label
    y_ml = torch.stack([(x[:, 0] > 0), (x[:, 1] > 0), (x[:, 2] > 0)], dim=1).float()
    c_ml = compute_complexity((x, y_ml), max_samples=n, seed=29)
    assert c_ml.task_type == "multi_label"
    assert c_ml.num_classes == 3
    assert c_ml.linear_score is not None and c_ml.linear_score > 0.70

    # Unsupervised with redundant features -> high masked predictability
    x_red = torch.cat([x[:, :2], x[:, :2] * 2.0 + 0.01 * torch.randn(n, 2, generator=gen), x[:, :2] - 1.0], dim=1)
    c_unsup = compute_complexity(x_red, max_samples=n, seed=29)
    assert c_unsup.task_type == "unsupervised"
    assert c_unsup.linear_score is None
    assert c_unsup.masked_predictability is not None and c_unsup.masked_predictability > 0.85
    priors = suggest_nas_priors(c_unsup)
    assert "mae_mask_ratio_hint" in priors
    assert priors["mae_mask_ratio_hint"] > 0.6


# ---------------------------------------------------------------------------
# Provider integration, caching, real providers, and serialization
# ---------------------------------------------------------------------------


def test_provider_caching_and_serialization() -> None:
    gen = torch.Generator().manual_seed(31)
    x = torch.randn(100, 6, generator=gen)
    y = (x[:, 0] > 0).long()
    provider = _DummyProvider(x, y)

    c1 = provider.complexity(max_samples=80)
    c2 = provider.complexity(max_samples=80)
    c3 = provider.complexity(max_samples=80, force_recompute=True)

    assert isinstance(c1, DatasetComplexity)
    assert c1 is c2
    assert c1 is not c3
    assert c1 == c3

    # JSON roundtrip & summary
    serialized = json.dumps(c1.to_dict())
    assert json.loads(serialized)["modality"] == "flat"
    assert "DatasetComplexity(" in c1.summary()


def test_real_providers_iris_and_addmul() -> None:
    iris = IrisDataProvider(num_workers=0, seed=42)
    c_iris = iris.complexity(max_samples=200)
    assert c_iris.modality == "flat"
    assert c_iris.task_type == "classification"
    assert c_iris.num_classes == 3
    assert c_iris.linear_score is not None and c_iris.linear_score > 0.6

    addmul = AddMulDataProvider(n_digits=2, n_train=400, n_val=100, n_test=100, num_workers=0, seed=42)
    c_am = addmul.complexity(max_samples=400)
    assert c_am.modality == "flat"
    assert c_am.task_type == "classification"
    assert 0.0 <= c_am.composite_score <= 1.0

    sub_profiles = addmul.subtask_complexities(max_samples=200)
    assert len(sub_profiles) == len(addmul.list_subtasks())
    for profile in sub_profiles.values():
        assert isinstance(profile, DatasetComplexity)


def test_custom_encoder_and_inference_helpers() -> None:
    assert infer_modality(torch.randn(10, 4)) == "flat"
    assert infer_modality(torch.randint(0, 10, (10, 8))) == "seq_discrete"
    assert infer_modality(torch.randn(10, 16, 3)) == "seq_continuous"
    assert infer_modality(torch.randn(10, 1, 8, 8)) == "spatial_2d"
    assert infer_modality(torch.randn(10, 1, 4, 4, 4)) == "spatial_3d"
    assert infer_task_type(None, "flat") == "unsupervised"

    gen = torch.Generator().manual_seed(37)
    x = torch.randn(120, 1, 8, 8, generator=gen)
    y = (x.mean(dim=(1, 2, 3)) > 0).long()
    c = compute_complexity((x, y), max_samples=120, encoder=lambda t: t.mean(dim=(2, 3)))
    assert c.effective_rank <= 1.5
    assert c.linear_score is not None and c.linear_score > 0.85


def test_unknown_modality_or_task_raises() -> None:
    x = torch.randn(20, 4)
    y = torch.randint(0, 2, (20,))
    with pytest.raises(KeyError, match="Unknown modality"):
        compute_complexity((x, y), modality="nonexistent_modality")
    with pytest.raises(KeyError, match="Unknown task_type"):
        compute_complexity((x, y), task_type="nonexistent_task")
