# Dataset Complexity Profiling for DataProvider & NAS Guidance

> **Status:** Implemented (`positronixlab/dataprovider/complexity.py`, `tests/dataprovider/test_complexity.py`) — open for NAS integration & future expansion  
> **Target Modules:** `positronixlab/dataprovider/` (implemented), `positronixlab/nas/` & `positronixlab/template/` (future search-space integration)  
> **Related Docs:** [`DATAPROVIDER_SYSTEM.md`](DATAPROVIDER_SYSTEM.md), [`DATAPROVIDER_USAGE.md`](DATAPROVIDER_USAGE.md), [`NAS_SYSTEM.md`](../nas/NAS_SYSTEM.md) (`MetaModelV2` references below are proposed future work; no such module exists yet)

---

## 1. Motivation & Problem Statement

Datasets with identical tensor shapes and sample counts can have dramatically different learning difficulty. A canonical example in PositronixLab is **MNIST vs. Fashion-MNIST**:

- Both have shape `(1, 28, 28)`, 10 balanced classes, and 60k/10k train/test splits.
- Yet Fashion-MNIST requires substantially more representational capacity, spatial inductive bias, and regularization than MNIST to reach high accuracy.

Similarly, across PositronixLab's full provider catalog (vision, tabular, sequence, and compositional benchmarks such as `PermutedMnist`, `AddMul`, `TupleArithmetic`, `SCAN`, `CIFAR-10/100`, `HIGGS`, `CVR`), architecture search currently relies on manually authored search-space bounds in `TemplateBase` subclasses.

**Goal:** Equip `DataProvider` with a fast, model-free **complexity profiling** capability that characterizes *how* and *why* a dataset is hard, and translates that profile into actionable guidance for Neural Architecture Search (NAS) — such as suggested layer counts, layer widths, inductive bias (MLP vs. CNN), regularization strength, and `modular_space_size` priors.

---

## 2. Why a Single Metric (or PCA Alone) Is Insufficient

A natural first idea is to run PCA on the input tensor $X$ and summarize its spectrum (e.g., number of components for 95% variance, or effective rank). While PCA *does* capture meaningful signal between MNIST and Fashion-MNIST (Fashion-MNIST exhibits a flatter eigenvalue tail and higher effective rank), **unsupervised linear dimensionality has three blind spots**:

1. **Label blindness ($X$ without $Y$):**
   MNIST with *true labels* and MNIST with *randomly permuted labels* have identical PCA spectra, despite completely different learning difficulty.
2. **Non-linear & compositional tasks:**
   Tasks like `AddMul`, `TupleArithmetic`, or XOR have tiny ambient and PCA dimensionality, yet cannot be solved by linear or shallow models.
3. **Boundary geometry & class overlap:**
   Much of Fashion-MNIST's difficulty is not input spread, but **inter-class overlap** (e.g., *Shirt* vs. *T-shirt/top* vs. *Pullover* vs. *Coat*) and non-linear decision boundary curvature.

Therefore, instead of collapsing a dataset into a single opaque scalar, `DataProvider` should expose a **multi-axis complexity profile** (`DatasetComplexity`) alongside an optional composite summary score. Each axis maps cleanly to a distinct architectural decision in NAS.

---

## 3. Proposed 4-Axis Complexity Profile

All metrics are designed to be computed on a deterministic subsample (e.g., `max_samples=4096`, seeded) in **under 1 second** on CPU or GPU, using PyTorch primitives (and optionally FAISS when available).

### Axis 1: Intrinsic Input Dimensionality → *Guides Width & Bottleneck Size*

Measures the effective degrees of freedom of the input distribution $P(X)$:

- **Spectral Effective Rank ($d_{\text{eff}}$):**
  Given centered inputs $X \in \mathbb{R}^{N \times D}$ with singular values $\sigma_1, \dots, \sigma_r$ (and eigenvalues $\lambda_i = \sigma_i^2$):
  - **Entropy-based effective rank** (Roy & Vetterli, 2007 — already implemented as `effective_rank` in [`positronixlab/spacemath/common.py`](../../positronixlab/spacemath/common.py)):
    $$d_{\text{eff}} = \exp\!\left(-\sum_i p_i \log p_i\right), \quad p_i = \frac{\sigma_i}{\sum_j \sigma_j}$$
  - **Participation Ratio (PR):**
    $$\text{PR} = \frac{\left(\sum_i \lambda_i\right)^2}{\sum_i \lambda_i^2}$$
  - **PCA variance threshold ($d_{95}$):** Minimum components required to explain 95% of variance.
- **Non-linear Intrinsic Dimension — TwoNN** (Facco et al., 2017):
  Uses only the ratio $\mu_i = r_{i,2} / r_{i,1}$ of distances to the 2nd and 1st nearest neighbors. Parameter-free, $O(N^2)$ (trivial for $N \le 4096$), and captures **curved manifold dimension** where linear PCA overestimates (e.g., a 2D curved manifold embedded in $\mathbb{R}^{784}$ has large $d_{95}$ but TwoNN $\approx 2$).
- **Linear-to-Manifold Ratio ($d_{\text{eff}} / d_{\text{TwoNN}}$):**
  Indicates how strongly curved or folded the data manifold is in ambient space.

**NAS interpretation:** Sets a sensible lower/upper anchor for hidden layer **width**, bottleneck dimension, and `modular_space_size`.

---

### Axis 2: Linear vs. Non-Linear Separability Gap → *Guides Depth & Non-Linearity*

Measures how much non-linear transformation is needed to map $X \to Y$:

- **Fast Linear Probe ($A_{\text{lin}}$):**
  Closed-form L2-regularized least squares (ridge classifier on one-hot $Y$, or ridge regression for continuous $Y$) fit on a train split and evaluated on a held-out validation split.
  - Classification: accuracy (normalized above chance: $\tilde{A} = \max(0, \frac{A - 1/C}{1 - 1/C})$).
  - Regression: $R^2$ clipped to $[0, 1]$.
- **Fast Local / Non-Linear Probe ($A_{\text{nl}}$):**
  $k$-NN (e.g., $k=5$, cosine or Euclidean) or Random Fourier Features / RBF kernel ridge on the same split.
- **Derived Indicators:**
  - **Linear Residual Difficulty:** $R_{\text{lin}} = 1 - \tilde{A}_{\text{lin}}$ (how much a linear model leaves unsolved).
  - **Non-Linearity Gap:** $\Delta_{\text{nl}} = \max(0, \tilde{A}_{\text{nl}} - \tilde{A}_{\text{lin}})$ (gain from simple local non-linearity).
  - **Representation Gap:** $1 - \max(\tilde{A}_{\text{lin}}, \tilde{A}_{\text{nl}})$ (how much *learned hierarchical features* beyond raw input metric space are needed — e.g., high on CIFAR-10 and Fashion-MNIST, low on MNIST).

**NAS interpretation:** Directly informs **minimum depth** (number of layers), activation non-linearity, and whether residual/skip connections are likely needed.

---

### Axis 3: Decision Boundary & Overlap Complexity → *Guides Total Capacity & Regularization*

Adapts classic data complexity measures (Ho & Basu, 2002; Lorena et al., 2019) that are fast to compute from the same pairwise distance matrix used for TwoNN and $k$-NN:

- **Neighborhood Label Disagreement (N3 / $k$-NN Purity):**
  For classification, the fraction of each sample's $k$ nearest neighbors that belong to a *different* class:
  $$\text{overlap}_k = \frac{1}{N} \sum_{i=1}^N \frac{1}{k} \sum_{j \in \mathcal{N}_k(i)} \mathbb{I}[y_j \neq y_i]$$
  For regression, local target roughness (variance of $y$ among $k$ nearest neighbors normalized by global $\text{Var}(y)$).
- **Intra-to-Inter Class Distance Ratio (N2-like):**
  Ratio of average distance to nearest same-class neighbor vs. nearest different-class neighbor (or Fisher discriminant ratio / centroid silhouette).
- **Per-Class Difficulty Dispersion (Worst-Class Overlap):**
  Mean vs. max per-class $\text{overlap}_k$. On Fashion-MNIST, *Trouser* has near-zero overlap while *Shirt* has high overlap.

**NAS interpretation:**
- High overlap + high representation gap → requires **higher capacity** (depth × width) *and* **stronger regularization** (dropout, weight decay) to avoid memorizing boundary noise.
- High per-class difficulty dispersion is also directly relevant to **PositronixLab's modularity / Atlas research**: heavily overlapping classes tend to demand specialized subnetworks / more computation units (CUs).

---

### Axis 4: Structural & Data-Regime Priors → *Guides Inductive Bias & Overfitting Guardrails*

Captures structural properties of the input tensor and sample budget:

- **Spatial Autocorrelation (for `[C, H, W]` image tensors):**
  Mean Pearson correlation between adjacent pixels $(h, w)$ and $(h, w+1)$ / $(h+1, w)$, compared against randomly permuted pixel pairs.
  - High on MNIST, Fashion-MNIST, CIFAR-10/100 → favors **convolutional / local-receptive-field** inductive bias.
  - Near zero on `PermutedMnist` or tabular datasets → signals **MLP / permutation-invariant** architectures (where CNNs actively hurt).
- **Sample-to-Complexity Ratio:**
  $$\rho = \frac{N_{\text{train}}}{d_{\text{eff}} \cdot \max(1, C)}$$
  Flags data-scarce regimes where NAS should cap model parameter count and increase regularization.
- **Label Entropy / Class Imbalance:**
  Normalized entropy $H(Y) / \log C \in [0, 1]$ to flag imbalanced datasets.
- **Compositional Subtask Spread (for `CompositionalDataProvider`):**
  When profiling a `CompositionalDataProvider`, complexity can be computed both on the joint dataset and per `SubtaskSplit`, exposing whether subtasks are balanced in difficulty.

---

## 4. Expected Behavior Across PositronixLab Datasets

| Dataset | $d_{\text{eff}}$ / TwoNN | $A_{\text{lin}}$ | $\Delta_{\text{nl}}$ / Rep. Gap | Overlap | Spatial Autocorr. | Implied NAS Prior |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Iris** | Very low | Very high | Near 0 | Very low | N/A | Tiny MLP (1–2 layers, narrow) |
| **MNIST** | Low–Mid | High (~92%) | Small | Low | High | Shallow/narrow MLP or small CNN |
| **Fashion-MNIST** | Mid–High | Moderate (~84%) | Moderate–High | High (apparel) | High | Deeper/wider CNN + regularization |
| **PermutedMNIST** | Low–Mid | High (~92%) | Small | Low | ~0 | MLP only (disable CNN bias) |
| **CIFAR-10** | High | Low (~40%) | Very High | Very High | High | Deep CNN / ResNet + strong reg. |
| **AddMul / TupleArith.** | Very low | Near chance | High $\Delta_{\text{nl}}$ | Low–Mid | N/A | Narrow but deeper non-linear MLP |

*(Exact empirical values to be measured in a benchmark script once prototyped.)*

---

## 5. Proposed Software Architecture

### 5.1 Module Layout (`positronixlab/dataprovider/complexity.py`)

Keep the implementation self-contained and lazily exported from `positronixlab/dataprovider/__init__.py` (preserving zero heavyweight import overhead):

```python
@dataclass(frozen=True)
class DatasetComplexity:
    # Metadata
    modality: ModalityType  # "flat" | "spatial_1d" | "spatial_2d" | "spatial_3d" | "seq_continuous" | "seq_discrete"
    task_type: TaskType     # "classification" | "multi_label" | "regression" | "forecasting" | "language_modeling" | "unsupervised"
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

    # Axis 2: Separability & non-linearity
    linear_score: float | None          # normalized accuracy or R^2
    nonlinear_score: float | None       # k-NN / RBF score
    nonlinearity_gap: float | None      # max(0, nonlinear - linear)
    representation_gap: float | None    # 1 - max(linear, nonlinear)

    # Axis 3: Boundary & overlap
    knn_disagreement: float | None      # N3 / local target roughness
    intra_inter_ratio: float | None     # class separation ratio
    worst_class_disagreement: float | None

    # Axis 4: Structure & regime
    spatial_autocorr: float | None      # only for spatial tensors
    sample_to_complexity: float
    label_entropy: float | None
    masked_predictability: float | None = None
    modality_probes: dict[str, float] = field(default_factory=dict)

    # Optional composite summary in [0, 1]
    composite_score: float = 0.0

    def to_dict(self) -> dict[str, Any]: ...
```

### 5.2 DataProvider Integration

- Standalone function: `compute_complexity(source: DataProvider | Dataset | tuple[Tensor, Tensor | None] | Tensor, *, split: str = "train", max_samples: int = 2048, k: int = 5, seed: int = 42, modality: str | None = None, task_type: str | None = None, encoder: Callable[[Tensor], Tensor] | None = None, compute_masked_predictability: bool | None = None, device: str | torch.device = "cpu") -> DatasetComplexity`.
- Cached convenience method on `DataProvider` ([`dataprovider.py`](../../positronixlab/dataprovider/dataprovider.py)):
  ```python
  profile = provider.complexity(max_samples=2048)
  ```
  Caches by `(split, max_samples, k, seed, modality, task_type, compute_masked_predictability)` on the instance (`seed` defaults to `provider.seed`) so repeated queries during pipeline/NAS setup are free. The cache is bypassed (and not populated) when an `encoder` is given; `force_recompute=True` skips the cache lookup.
- **Sampling strategy:**
  - Fast path for `BaseTensorDataset`: direct indexed tensor slicing (zero DataLoader overhead).
  - Fallback for arbitrary PyTorch `Dataset`: deterministic `Subset` sampling via `torch.Generator(seed)`.
  - For sequence / variable-length datasets (e.g., `SCAN`, `Math`): support an optional feature-extractor hook or pooled token statistics, otherwise return graceful `None` for spatial/continuous-manifold fields.

---

## 6. Integration with NAS (`positronixlab/nas/` & `TemplateBase`)

A key design principle is **soft priors over hard cutoffs**: heuristics should *guide* search-space bounds and initial exploration without trapping Bayesian Optimization if a dataset behaves unusually.

### Three Progressive Integration Levels

1. **Level 1 — Logging & Telemetry (Zero Risk):**
   *(Planned — not implemented: `nas/experiment.py:_save_experiment_metadata` does not record complexity yet.)* Compute `provider.complexity()` once at `Experiment` startup and persist `dataset_complexity` into `experiment.yaml`. Over time, every NAS run automatically builds an empirical table of `(DatasetComplexity → Best Architecture & Metrics)`.
2. **Level 2 — Search-Space Priors & Warm-Starting:**
   Provide a pure-Python heuristic mapper `suggest_nas_priors(complexity: DatasetComplexity) -> dict[str, Any]` (implemented in `complexity.py`; not yet wired into NAS) that `TemplateBase` (or a future `MetaModelV2` search-space projector) can consume to:
   - Anchor `hidden_dim` bounds around `effective_rank`, `pca_dim_95`, and `num_classes`.
   - Set minimum `num_layers` floor from `nonlinearity_gap` and `representation_gap`.
   - Toggle / prioritize architectural families (`conv` vs. `mlp`) using `spatial_autocorr`.
   - Scale `dropout` / `weight_decay` ranges using `knn_disagreement` and `sample_to_complexity`.
   - Seed Ax's initial trial center (`initialize_with_center=True` in [`experiment.py`](../../positronixlab/nas/experiment.py)).
3. **Level 3 — Empirical Meta-Predictor (Long-Term):**
   Once enough `(complexity_profile, best_trial_config)` records exist across benchmarks, replace hand-tuned heuristic formulas with a lightweight meta-model (e.g., ridge/GP over complexity vectors) that predicts promising initial configurations for unseen datasets.

---

## 7. Multi-Modality & `MetaModelV2` Alignment

> **Note:** `MetaModelV2` is a proposed future model family and does not exist in the codebase; the modality/task adapters below are implemented in `complexity.py`, while the `MetaModelV2` columns and §7.3 describe intended future integration.

Because `MetaModelV2` (proposed) would generalize across **four architecture families** (`MLP`, `CNN`, `Transformer`, `RNN`), **five tensor layouts** (`flat`, `seq`, `spatial_1d`, `spatial_2d`, `spatial_3d`), and **supervised / generative / SSL regimes**, complexity profiling should avoid per-modality silos by splitting into two layers:

1. **Universal Core (Modality-Agnostic):** Runs Axes 1–3 (intrinsic dimensionality, separability gap, neighborhood overlap) on a flat metric matrix $Z \in \mathbb{R}^{N \times D}$.
2. **Modality & Task Adapter Registries:** Mirroring `MetaModelV2`'s registry pattern, adapters dispatch on layout + dtype + target type to (a) project raw samples into $Z$ and (b) compute 2–4 cheap modality-specific structural probes stored in `modality_probes`.

```python
class ModalityAdapter(Protocol):
    def to_vectors(self, x: torch.Tensor) -> torch.Tensor:
        """Project raw modality batch into [N, D] metric space for the universal core."""

    def structural_probes(self, x: torch.Tensor, y: torch.Tensor | None) -> dict[str, float]:
        """Compute modality-specific structural signals for family/stem/PE selection."""
```

### 7.1 Modality Adapter Matrix

| Modality & Layout | Vectorizer (`to_vectors`) | Modality-Specific Structural Probes | `MetaModelV2` NAS Signal |
| :--- | :--- | :--- | :--- |
| **Tabular / Flat** (`flat`, float) | Identity (standardized) | Feature skew, sparsity, categorical cardinality | `MLP` family, `layer_norm` vs. `batch_norm`, embedding stem |
| **Images / Volumetric** (`spatial_2d`, `spatial_3d`) | Flattened (or pooled/patched) pixels | Adjacent spatial autocorrelation, multi-lag decay ($\Delta = 1, 2, 4, 8$), high/low spatial FFT energy ratio | `CNN` vs. `ViT`/hybrid stem; short lag → local ConvNeXt/ResNet, long lag → deeper RF or attention |
| **Time Series** (`spatial_1d` or continuous `seq`, `(B, T, C)`) | Per-channel summary stats + FFT power spectrum (or downsampled windows) | **Autocorrelation memory horizon** ($\tau_{\text{mem}}$, lag where autocorr $< 1/e$), **spectral entropy** (periodicity vs. broadband), **cross-channel effective rank** | Short $\tau_{\text{mem}}$ → `conv1d_stem` / shallow `GRU`; long $\tau_{\text{mem}}$ → `Transformer` (`rope`/`alibi`) or dilated Conv1D / `LSTM`; low spectral entropy → `sincos`/`rope` PE |
| **Language / Discrete Sequences** (`seq`, integer token IDs `(B, T)`) | Zero-pretraining **TF-IDF / bag-of-n-grams + random projection / truncated SVD** (or optional frozen embedding) | **Effective vocab size** $\exp(H(\text{tokens}))$, sequence length $L_{95}$, **order sensitivity** (bigram vs. unigram linear probe & conditional entropy drop $H(w_t) - H(w_t \mid w_{t-1})$), **long-range MI decay** $I(w_t; w_{t+\Delta})$ | Sets `token_embed` width (`d_model`) & context window; low order sensitivity → shallow encoder + pooling neck; high order sensitivity / slow MI decay → `Transformer` or `BiLSTM`/`GRU` |

> **Note on Discrete Tokens:** Raw Euclidean distance and PCA on integer token IDs are meaningless because index proximity carries no semantic proximity. `DiscreteSeqAdapter` must therefore always project via frequency/n-gram/embedding space before invoking the universal core.

### 7.2 Task & Regime Adapter Matrix

A companion `TaskAdapter` dispatches Axes 2 & 3 across all `MetaModelV2` training regimes:

- **Classification / Multi-Label:** Ridge classifier vs. $k$-NN accuracy (normalized above chance) + $k$-NN label disagreement + worst-class overlap.
- **Regression / Dense Prediction:** Ridge $R^2$ vs. $k$-NN $R^2$ + local target variance ratio.
- **Time-Series Forecasting ($X_{1:t} \to X_{t+1:t+H}$):** Persistence baseline ($x_t$) vs. linear $\text{AR}(p)$ vs. $k$-NN MSE.
- **Language Modeling (Next-Token):** Unigram entropy vs. $n$-gram conditional entropy + compression ratio.
- **Unsupervised / Generative / SSL (`AE`, `VAE`, `MAE`, `SimCLR`, `VICReg`, `SIGReg`):**
  - Supervised Axes 2 & 3 remain `None`.
  - Axis 1 (`effective_rank`, `twonn_dim`, and curvature ratio $d_{\text{eff}} / d_{\text{TwoNN}}$) guides **AE/VAE latent bottleneck size** and **SSL projector width**.
  - **Masked predictability probe:** Ridge regression predicting masked patches, timesteps, or features from unmasked context measures **input redundancy** — high redundancy (images, smooth time series) favors high MAE mask ratios (e.g., 75%), while low redundancy (tabular, compressed tokens) favors lower mask ratios (15–30%).

### 7.3 Boundary Preservation

To respect `MetaModelV2`'s strict standalone packaging boundary, **`MetaModelV2` does not import `dataprovider.complexity`**. Instead, `positronixlab/dataprovider` (or `positronixlab/nas`) translates `DatasetComplexity` into soft priors over `MetaModelV2`'s framework-agnostic `SearchSpace` descriptors (family choices, stem type, depth/width bounds, positional encoding, latent dimension, and regularization ranges).

---

## 8. Open Questions & Future Expansion

- **Pre-embedded / Feature-Space Complexity:** *(Resolved)* For high-resolution images or text/sequence tasks, pixel-space distances degrade due to the curse of dimensionality; `compute_complexity` now accepts an optional `encoder: Callable[[Tensor], Tensor] | None = None` (e.g., random projections, scattering transform, or frozen pretrained backbone).
- **Composite Score Calibration:** How should the scalar `composite_score` weight the four axes — or should it remain secondary to the structured profile?
- **Modularity-Specific Complexity:** Can we measure *decomposability* directly on the dataset (e.g., block-diagonal structure in feature covariance or mutual information between input subspaces and label subsets) to predict whether a task will naturally induce **functional modularity** in Atlas?
- **Empirical Validation Plan:**
  1. Prototype `compute_complexity` and run it across all concrete providers in `positronixlab/dataprovider/`.
  2. Verify separation on key pairs: `MNIST` vs. `FashionMNIST`, `MNIST` vs. `PermutedMNIST`, `CIFAR10` vs. `CIFAR100`, `Iris` vs. `Covertype`, `AddMul` vs. `TupleArithmetic`.
  3. Correlate complexity axes against actual best-performing NAS architectures from existing `Experiment` runs.
