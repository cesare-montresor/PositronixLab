# SpaceMath System Architecture

`positronixlab.spacemath` implements the mathematical primitives for mapping neural network **Computation Units (CUs)** (neurons, channels, or clusters) into a decoupled embedding space where co-activating units attract and anti-correlating units repel.

For the conceptual intuition behind the pull/push dynamics, see [PARKING LOT PROBLEM.md](PARKING%20LOT%20PROBLEM.md).

---

## 1. Pipeline Overview

The v2 primitive architecture splits a single embedding-space update step into five composable, stateless stages:

```mermaid
flowchart LR
    A["Raw Activations<br/>(bs, U), (bs, T, U), (bs, C, L), or (bs, C, H, W)"] --> R["1. Reducer<br/>reducers.py"]
    R -->|"values (bs, U)"| S["2. Scorer<br/>scoring.py"]
    S -->|"scores in [-1, 1]<br/>(bs, U)"| W["3. Weighter & Masks<br/>weighting.py"]
    W -->|"w_on, w_off (bs, U)<br/>scope_mask (K, U)"| C["4. Contrastive Step<br/>contrast.py (compiled)"]
    C -->|"ContrastResult<br/>loss, centers_on/off, mixed"| L["5. Auxiliary Losses<br/>losses.py + sigreg.py"]
```

All stages are registry-backed so experiment configurations (e.g., `PipelineConfig` / Ax NAS) can select primitives by string name.

---

## 2. Module Breakdown

### 2.1 Space Geometry (`space_type.py`)

`SpaceType` defines the two supported embedding geometries:

| Geometry | Normalization (`space_normalize`) | Distance (`distance_elementwise` / `distance_pairwise`) | SIGReg Prep (`space_sigreg_prepare`) |
| :--- | :--- | :--- | :--- |
| `SpaceType.COSINE` (`"cosine"`) | $x / \|x\|_2$ (unit hypersphere $S^{D-1}$) | $1 - \hat{x} \cdot \hat{y} \in [0, 2]$ | $\sqrt{D} \cdot (x / \|x\|_2)$ so $\mathrm{Cov} \approx I_D$ |
| `SpaceType.EUCLIDEAN` (`"euclidean"`) | Identity $x$ | $\|x - y\|_2 \ge 0$ | Identity $x$ |

- `SpaceType.normalize_name(name)` canonicalizes the exact aliases in `SpaceType.ALIASES` (case/whitespace-insensitive: `"cos"` -> `"cosine"`, `"euc"` / `"euclid"` / `"l2"` -> `"euclidean"`) and raises `ValueError` on anything else.
- `distance_pairwise(x, y)` supports 2D `(M, D) x (U, D) -> (M, U)`, broadcast 3D `(bs, K, D) x (U, D) -> (bs, K, U)`, and batched 3D `(bs, K, D) x (bs, U, D) -> (bs, K, U)`.

### 2.2 Architecture Reducers (`reducers.py`)

Reducers collapse architecture-specific activations into per-unit scalar summaries `(bs, U)`:

| Registry Key (`REDUCERS`) | Function | Input Shape | Behavior |
| :--- | :--- | :--- | :--- |
| `"linear"` | `reduce_linear` | `(bs, U)`, `(bs, T, U)`, or `(bs, ...)` | Identity for 2D; `mean(dim=1)` for 3D; flattens trailing dims for 4D+ |
| `"conv_mean"` | `reduce_conv_mean` | `(bs, C)` or `(bs, C, ...)` | Per-channel spatial mean (global average pooling); pass-through for 2D. Default channel readout reducer |
| `"conv_locality"` | `reduce_conv_locality` | `(bs, C)`, `(bs, C, L)`, `(bs, C, H, W)`, or `(bs, C, D, H, W)` | Pass-through for 2D; L2 over `dim=2` for 3D; blend of per-channel L2 norm and local max-pool (of `\|x\|`) concentration for 4D/5D |
| `"conv_local_topk"` | `reduce_conv_local_topk` | `(bs, C)` or `(bs, C, ...)` (1D/2D/3D) | Local `avg_pool` patches (`spatial_radius`) $\to$ per-patch top-$N$ channels (`top_n` or `active_q`) $\to$ global aggregation with sublinear numerosity $\bar{P} \cdot n^\gamma$ (default $\gamma = 0.25$) |
| `"conv_l2"` | `reduce_conv_l2` | `(bs, C, ...)` | Per-channel spatial L2 norm |
| `"conv_mean_abs"` | `reduce_conv_mean_abs` | `(bs, C, ...)` | Per-channel spatial mean of `|x|` |
| `"conv_max"` | `reduce_conv_max` | `(bs, C, ...)` | Per-channel spatial maximum |
| `"seq_mean"` | `reduce_seq_mean` | `(bs, T, U)` | Mean over sequence dimension (`dim=1`) |
| `"seq_max"` | `reduce_seq_max` | `(bs, T, U)` | Max over sequence dimension (`dim=1`) |
| `"seq_cls"` | `reduce_seq_cls` | `(bs, T, U)` | First / CLS token slice (`activations[:, 0, :]`) |
| `"seq_energy"` | `reduce_seq_energy` | `(bs, T, U)` | L2 norm over sequence dimension (`dim=1`) |

`REDUCERS_BY_ARCH` groups the same reducers by architecture family (`"linear"`, `"conv"`, `"sequence"`), and `REDUCERS` is derived as their flat union. `DEFAULT_REDUCER_BY_LAYER` maps `"linear" -> "linear"`, `"conv" / "conv2d" / "conv1d" -> "conv_mean"` (was `conv_locality` / `conv_l2` before 2026-12-07), and `"rnn" / "lstm" / "transformer" -> "seq_mean"`. `resolve_channel_reducer(name)` returns `name` when it is a conv reducer, else `DEFAULT_CHANNEL_REDUCER = "conv_mean"` (used by the channel readout, where one reducer setting is shared with dense layers). The other conv reducers (`conv_max`, `conv_gem`, `conv_local_topk`, ...) are reached through `modularobserver.make_readout_transform(reducer=...)`.

### 2.3 Activation Scoring (`scoring.py`)

`activations_to_scores()` orchestrates optional activation application, reduction, and normalization into standardized `[-1, 1]` unit scores `(bs, U)`:

| Registry Key (`SCORERS`) | Function | Thresholding / Scaling Rule |
| :--- | :--- | :--- |
| `"quantile"` | `score_quantile` | Per-sample `torch.quantile(values, active_q, interpolation="higher")` (computed bit-identically with `kthvalue`, no sort / 16M-element limit); supports `relu_zero_guard=False` to clamp threshold `>= eps` |
| `"top_k"` | `score_top_k` | Fast per-sample `torch.topk`; K from `top_k_factor` via `relative_k` (between ⌈log₂ U⌉ and U/2), else the top `(1 - active_q)` fraction; supports `relu_zero_guard=False` |
| `"zscore_row"` | `score_zscore_row` | Per-sample z-score across units mapped smoothly to `(-1, 1)` via `tanh(z / scale)` (`scale=2.0`) |
| `"zscore_batch"` | `score_zscore_batch` | Per-unit z-score across the batch mapped smoothly to `(-1, 1)` via `tanh(z / scale)` (`scale=2.0`) |
| `"sign_preserving_row"` | `score_sign_preserving_row` | Scales positive/negative entries independently per row around `0.0` |
| `"sign_preserving_batch"` | `score_sign_preserving_batch` | Scales positive/negative entries independently across the whole batch around `0.0` |
| `"sign_preserving_unit"` | `score_sign_preserving_unit` | Positive/negative entries scaled per unit across the batch (BatchNorm-like) |
| `"firing_row"`, `"firing_unit"`, `"firing_batch"` | `score_sign_preserving_*` | Aliases: on non-negative (ReLU) input the sign-preserving scorers score silent units `-1` |
| `"batch_top_k"` | `score_batch_top_k` | BatchTopK: one threshold per batch keeping `K x B` values (K per sample on average) |
| `"unit_top_k"` | `score_unit_top_k` | Feature Choice: per-unit threshold, every unit on in its top `K B / U` samples (equal firing rates) |
| `"participation_k"` | `score_participation_k` | Per-sample K = participation ratio of the positive part (parameter-free) |
| `"softmax"` | `score_softmax` | Argmax unit(s) -> `+1.0`, all others -> `-1.0` |

`activations_to_scores()` forwards `score_scale: float = 2.0` (passed as `scale` to z-score scorers) and `relu_zero_guard: bool = False` (passed to quantile/top-k scorers to keep the threshold above zero on ReLU pre-activations). On rows with no negative value (ReLU outputs) the threshold is kept above zero regardless, and the z-score scorers force silent units off.

> [!NOTE]
> If `apply_activation=True` and `activation_fn` is an `nn.Softmax` instance, `activations_to_scores` forces `score_method="softmax"`.

**Pre-reduced scoring.** `activations_to_scores(..., pre_reduced=True)` takes `(bs, U)` values that a capture-time readout already produced (channel layers: BatchNorm, activation and spatial reducer applied by `modularobserver.make_readout_transform`) and runs only the scorer: `activation_fn`, `reducer` and `layer_type` are ignored (non-2D input raises). `SpaceStep.score_activations(pre_reduced=...)` forwards it; `LayerSpace` sets it from the `observed_layers` entry's `pre_reduced` key (absent for dense layers, so their scoring is unchanged). `scorer_reducer_kwargs(active_q=..., cnn_locality_weight=..., spatial_radius=..., numerosity_gamma=..., gem_p=..., eps=..., **ignored)` is the single mapping from scorer settings to reducer keyword arguments (`activations_to_scores(gem_p=)` too); `reducer_used_kwargs(name, kwargs)` keeps the ones a reducer names in its signature (e.g. to key a cache).

### 2.4 Weighting, Running Stats & Scope Masks (`weighting.py`)

- **Splitting**: `split_active_group(scores, threshold=0.0)` returns boolean `(idxs_on, idxs_off)` masks.
- **Running stats**:
  - `stats_update_(stats, scores, threshold=0.0)` updates an in-place `(U, 4)` buffer tracking `[count_on, count_off, sum_pos_scores, sum_neg_mag]`. `stats_activation_frequency(stats)` returns per-unit activation rate in `[0, 1]`.
  - `stats_update_ema_(ema_freq, scores, decay=0.99, threshold=0.0)` performs an in-place exponential moving average update of per-unit activation rates `ema_freq: (U,)`.
- **Weighters (`WEIGHTERS`)**:
  - `"raw"` (`weight_raw`): magnitude distance from `threshold`.
  - `"inv_freq"` (`weight_inv_freq`): IDF-like reweighting $w_{\text{on}} \cdot \frac{\text{freq}^{-\alpha}}{\overline{\text{freq}^{-\alpha}}}$ so always-on hub neurons do not dominate centers.
  - `"ema_freq"` (`weight_ema_freq`): IDF-like inverse-frequency reweighting on active units using `ema_freq` (or `freq`).
  - `"inv_freq_both"` (`weight_inv_freq_both`): applies inverse-frequency scaling $f^{-\alpha}$ to `w_on` and complementary $(1 - f)^{-\alpha}$ scaling to `w_off` (using `ema_freq`, `freq`, or `stats`).
  - `"uniform"` (`weight_uniform`): binary `1.0` / `0.0` weights ignoring score magnitude.
  - `"phi"` (`weight_phi`): chance-corrected. Binary activity standardised by the on-rate $p$, $z = (x - p)/\sqrt{p(1-p)}$, split by sign: $w_{\text{on}} = z^+$, $w_{\text{off}} = z^-$, so $\overline{z_i z_j}$ is the phi correlation of units $i, j$ (the statistic of the `coact_spectral` control). An always-on unit gets on-weight $\sqrt{(1-p)/p} \to 0$ (IDF weightings keep it at 1); a usually-on unit that is silent gets a large off-weight. $p$ from `ema_freq`, `freq`, `stats`, else the batch.
- **Scope masks**:
  - `mask_global_scope(U, device, dtype, unit_mask=None)` -> `(1, U)` mask (optionally masking out empty slots, e.g., in `ModelSpace`).
  - `mask_cluster_membership(labels, num_units, device, dtype, unit_mask=None)` -> `(K, U)` one-hot cluster mask excluding negative noise labels (`-1`); returns `None` when fewer than 2 clusters exist.

### 2.5 Contrastive Steps (`contrast.py`)

Every contrastive function takes `(positions, w_on, w_off, scope_mask, ...)` and returns a `ContrastResult(NamedTuple)`:

- `loss`: scalar total contrastive loss
- `loss_on`: scalar active attraction term (or total CE)
- `loss_off`: scalar inactive repulsion term (`0` for `softmax_ce`)
- `centers_on` / `centers_off`: `(bs, K, D)` weighted centroids per sample & scope
- `mixed`: `(bs, K)` binary indicator (`1.0` where a scope has both active and inactive mass)

| Registry Key (`CONTRASTS`) | Formulation |
| :--- | :--- |
| `"distance_log"` | $w_{\text{on}} \log(1 + \bar{d}_{\text{on}}) - w_{\text{off}} \log(1 + \bar{d}_{\text{off}})$ |
| `"distance_linear"` | $w_{\text{on}} \bar{d}_{\text{on}} - w_{\text{off}} \bar{d}_{\text{off}}$ |
| `"softmax_ce"` | Temperature-scaled ($\tau$) cross-entropy pulling active units toward `centers_on` within each scope |
| `"simclr"` | Symmetric temperature-scaled ($\tau$) NT-Xent pulling active units to `centers_on` and inactive units to `centers_off`, averaged as $0.5 (\mathcal{L}_{\text{on}} + \mathcal{L}_{\text{off}})$ |
| `"margin"` | Bounded hinge/triplet margin $\max(0,\; w_{\text{on}} \bar{d}_{\text{on}} - w_{\text{off}} \bar{d}_{\text{off}} + m)$ (default `space_type=SpaceType.EUCLIDEAN`, `margin=1.0`) preventing unbounded repulsion |

The inner cores (`_distance_contrast_core`, `_softmax_ce_contrast_core`, `_simclr_contrast_core`, `_margin_contrast_core`) are decorated with `@torch_compile` (`torch.compile(mode="default")`, disableable via `POSITRONIXLAB_COMPILE=0`; calls on CPU tensors run eagerly unless `POSITRONIXLAB_COMPILE_CPU=1`) and keep all tensor shapes static `(bs, K, U)`.

### 2.6 Auxiliary Losses & SIGReg (`losses.py`, `sigreg.py`)

`LOSSES` is exposed alongside `get_loss(name)` for case-insensitive lookup:

| Registry Key (`LOSSES`) | Function | Purpose |
| :--- | :--- | :--- |
| `"centers"` | `loss_centers_repulsion` | Repulsion between `centers_on` and `centers_off` (symmetry breaking); supports `repulsion_mode` (`"linear"`, `"log"`, `"exp"`) |
| `"batch"` | `loss_batch_repulsion` | Pairwise repulsion across active batch centers (anti-collapse); supports `repulsion_mode` (`"linear"`, `"log"`, `"exp"`) |
| `"sigreg"` | `loss_sigreg` | Isotropic Gaussian regularization (SIGReg) on `(M, D)` vectors |
| `"sigreg_centers"` | `loss_sigreg_centers` | Dynamic-shape SIGReg applied only to `mixed > 0` centers (kept eager outside `torch.compile`) |
| `"vicreg"` | `loss_vicreg` | Deterministic $O(ND + D^2)$ VICReg variance + off-diagonal covariance regularizer (`var_weight=1.0`, `cov_weight=1.0`, `target_std=1.0`, `eps=1e-4`) |
| `"vicreg_centers"` | `loss_vicreg_centers` | Dynamic-shape VICReg applied only to `mixed > 0` scope centers (kept eager outside `torch.compile`) |
| `"alignment"` | `loss_layer_alignment` | Pulls per-layer active centers toward their cross-layer mean |

`sigreg.py` provides two isotropic Gaussianity estimators:
- `sigreg_weak(pos, sketch_dim=64)`: Frobenius distance $\|\widehat{\mathrm{Cov}} - I_D\|_F$ (with optional random Gaussian projection when $D > \text{sketch\_dim}$).
- `sigreg_strong(pos, sketch_dim=64)`: Sliced characteristic-function distance to $\mathcal{N}(0, I_D)$ integrated over $t \in [-5, 5]$ via trapezoidal quadrature.

### 2.7 Shared Utilities (`common.py`), Type Enums (`types.py`) & Retired API (`spacemath.py`)

- `common.py` provides `zclamp`/`zclamp_`, `spow`/`spow_` (plain functions, also exported from `positronixlab.spacemath`; `torch.Tensor` is not patched), module predicates (`is_linear`, `is_conv`, `is_layer`, `is_activation`), `torch.compile` decorators (`torch_compile`, `staticmethod_compile`, `classmethod_compile` — disabled when `POSITRONIXLAB_COMPILE=0`), `clear_torch_compile_cache`, and `effective_rank(positions)` (spectral effective rank $\exp(H(\sigma_{\text{norm}}))$ of centered 2D embeddings for detecting collapse). Importing it has no global side effects: call `set_fast_matmul("high")` (exported from `positronixlab.spacemath`) at application startup to opt in to TF32 matmuls.
- `types.py` holds `LayerType` and `ActivationType` (exported from `positronixlab.spacemath`; `spacemath.spacemath` re-exports them for old imports).
- `spacemath.py` keeps the retired v1 `SpaceMath` class for the record (not exported; import by full path). Only the retired `modularspace/modularspace.py` and `tasks/compositionality/` use it.

---

## 3. Known Caveats

See [`reports/open/spacemath_analysis.md`](file:///home/cesare/Projects/PositronixLab/reports/open/spacemath_analysis.md) for the full defect audit. Key operational notes:
- `contrast_*` functions trigger `torch.compile` on their first non-CPU call unless `POSITRONIXLAB_COMPILE=0` is set (CPU calls stay eager unless `POSITRONIXLAB_COMPILE_CPU=1`); in read-only-home environments, set `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` to a writable directory (e.g., `/tmp`).
- Keep `loss_sigreg_centers` and `loss_vicreg_centers` outside compiled regions because `centers[mixed > 0]` has data-dependent shape.
