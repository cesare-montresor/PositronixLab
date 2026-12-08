# ModularSpace System Architecture

`positronixlab.modularspace` builds a decoupled vector-space "brain atlas" for mapping emergent functional modularity in neural networks. Each observed layer gets an independent embedding space where every computation unit (CU / neuron / conv kernel) has a learnable coordinate vector updated via contrastive learning on forward activations.

## Core Invariant: Decoupled Space Graph

`LayerSpace` (and the retired `ModularSpace`) **never** backpropagate into the observed neural network:
1. Raw forward activations are converted to detached `[-1, 1]` unit scores (active `>= 0`, inactive `< 0`).
2. Each layer owns its own `positions: Tensor[num_cus, modular_space_size]` (`requires_grad=True`), its own `torch.optim.Adam` optimizer, and an optional running `stats: Tensor[num_cus, 4]` buffer (`[count_on, count_off, sum_pos_scores, sum_neg_mag]`: on/off counts, sum of positive scores above the threshold, and sum of negative score magnitudes below the threshold; see `spacemath/weighting.py:stats_update_`).
3. Contrastive + regularization losses optimize only `positions`.

## Package Layout

```text
positronixlab/modularspace/
├── __init__.py            # Public exports
├── config.py              # LayerSpaceConfig (BaseConfig subclass, Ax-friendly flat fields)
├── presets.py             # named presets (distance_sigreg_*, softmax_ce*, vicreg_*, simclr_vicreg)
├── space_step.py          # SpaceStepSpec & stateless SpaceStep runner over spacemath primitives
├── early_stopping.py      # SpaceEarlyStopConfig, LayerStopDecision, SpaceEarlyStopper
├── layerspace.py          # Current per-layer CU embedding space (LayerSpace)
├── modularspace.py        # Retired V1 per-layer space (ModularSpace), full path only
├── cluster_identity.py    # Cluster lineages across re-clusterings (ClusterIdentityTracker, match_clusters)
└── modelspace.py          # Shared space of the clusters of every layer (ModelSpace, ModelSpaceConfig)

# Companion top-level directories:
# docs/modularspace/       # System/usage docs + design notes (layerloss.md, cluster_identity_tracking.md)
# tests/modularspace/      # Unit tests for LayerSpace, SpaceStep, config/presets, ModularSpace, cluster identity, ModelSpace
# examples/modularspace/   # Runnable CPU examples & Dash demos
```

## Components

### 1. `LayerSpaceConfig` (`config.py`)
A framework-independent `BaseConfig` dataclass containing flat, Ax-sweepable hyperparameters:
- **Geometry & optimization:** `modular_space_size`, `modular_space_lr`, `modular_space_active_q`, `modular_space_distance` (`"cosine"` | `"euclidean"`), `modular_modularize_decay`, `space_epochs`.
- **Stage selectors:** `modular_space_scoring`, `modular_space_reducer`, `modular_space_apply_activation`, `modular_space_weighting`, `modular_space_contrast`.
- **Conditional loss weights (`0.0` skips the term):** `modular_space_loss_global`, `modular_space_loss_on`, `modular_space_loss_off`, `modular_space_loss_cluster`, `modular_space_loss_batch`, `modular_space_loss_sigreg`, `modular_space_loss_vicreg`.
- **Method-specific knobs & spatial radius:** `modular_space_tau`, `modular_space_freq_alpha`, `modular_space_sigreg_method` (`"weak"` | `"strong"`), `modular_space_sigreg_target` (`"centers"` | `"positions"`), `modular_space_sigreg_dim`, `modular_cnn_locality`, `modular_space_spatial_radius` (`3`).
- **Per-layer space sizing (dim rule):** `modular_space_dim_rule` (`"fixed"` | `"sqrt"` | `"log2"`), `modular_space_dim_factor` (`1.0`), `modular_space_dim_min` (`4`), `modular_space_dim_max` (`32`).
- **Sphere projection:** `modular_space_project_sphere` (`False`; when `True` in cosine geometry, re-normalizes `positions` onto the unit sphere after each Adam step).
- **Scoring & weighting extras:** `modular_space_score_scale` (`2.0`), `modular_space_relu_zero_guard` (`False`), `modular_space_freq_ema_decay` (`0.99`).
- **Contrast & repulsion extras:** `modular_space_margin` (`1.0`), `modular_space_repulsion_mode` (`"linear"` | `"log"` | `"exp"`).
- **VICReg regularization:** `modular_space_loss_vicreg` (`0.0`), `modular_space_vicreg_var_weight` (`1.0`), `modular_space_vicreg_cov_weight` (`1.0`), `modular_space_vicreg_target` (`"positions"` | `"centers"`).
- **Cluster warmup & silhouette gate:** `modular_space_cluster_warmup_epochs` (`0`), `modular_space_cluster_min_silhouette` (`0.0`).
- **Per-layer LR schedule & dim scaling:** `modular_space_lr_schedule` (`"none"` | `"cosine"` | `"exp"`), `modular_space_lr_gamma` (`0.9`), `modular_space_lr_scale_by_dim` (`False`; scales base LR by `1 / sqrt(dim)`).
- **Collapse & convergence early stopping:** `modular_space_early_stop` (`False`), `modular_space_early_stop_patience` (`2`), `modular_space_early_stop_min_erank` (`1.5`), `modular_space_early_stop_disp_tol` (`1e-3`).

### 2. `PRESETS` (`presets.py`)
Eight named configurations covering the main space formulations:
- `distance_sigreg_centers`: Global + cluster `distance_log` + weak SIGReg on active centers.
- `distance_sigreg_positions`: Global + cluster `distance_log` + weak SIGReg directly on CU positions.
- `softmax_ce`: Inverse-frequency weighted `softmax_ce` (global + cluster) + weak SIGReg on positions.
- `vicreg_positions`: Global + cluster `distance_log` + deterministic VICReg on CU positions.
- `vicreg_centers`: Global + cluster `distance_log` + deterministic VICReg on active centers.
- `simclr_vicreg`: Cosine `zscore_row` + `ema_freq` + `simclr` NT-Xent + VICReg on positions + unit-sphere projection (`modular_space_project_sphere=True`).
- `softmax_ce_ema`: EMA inverse-frequency (`ema_freq`) weighted `softmax_ce` (global + cluster) + weak SIGReg on positions.

### 3. `SpaceStep` & `SpaceStepSpec` (`space_step.py`)
`SpaceStep` is a stateless, composable pipeline over generic unit tensors `positions: (U, D)` and `scores: (bs, U)` wired to `positronixlab.spacemath`:
1. **Scoring (`spacemath.scoring.activations_to_scores`):** Reduces architecture-specific activations (e.g., `linear`, `conv_l2`, using `cnn_locality_weight` and `spatial_radius`) and maps them to `[-1, 1]` scores (`quantile`, `top_k`, `firing_row`, `firing_batch`, `zscore_row`, `zscore_batch`, `sign_preserving_row`, `sign_preserving_batch`, `softmax`; with `apply_activation`, on each layer's activation output as inferred by `modularobserver.infer_activation_types`), forwarding `score_scale` and `relu_zero_guard`.
2. **Weighting (`spacemath.weighting`):** Produces `(w_on, w_off)` via `raw`, `inv_freq` (using running `stats`), `ema_freq` (using `ema_freq`), `inv_freq_both`, `uniform`, or `phi` (chance-corrected; see `SPACEMATH_SYSTEM.md`).
3. **Global contrast (`loss_global > 0`):** Runs registered contrast (`distance_log`, `distance_linear`, `softmax_ce`, `simclr`, `margin`) over all active unit slots (`mask_global_scope`).
4. **Cluster contrast (`loss_cluster > 0` and `enable_cluster=True`):** When `clusters_labels` has `K >= 2` clusters, runs contrast within each cluster (`mask_cluster_membership`), splitting mixed clusters.
5. **Auxiliary losses:**
   - `loss_batch > 0`: Inter-sample repulsion between active centers (`primary.centers_on`, also respecting `repulsion_mode`).
   - `loss_sigreg > 0`: Isotropic Gaussian regularization (`sigreg_weak` / `sigreg_strong`) on either `positions` or `primary.centers_on`.
   - `loss_vicreg > 0`: Deterministic VICReg variance + covariance regularization (`loss_vicreg` / `loss_vicreg_centers`, weighted by `vicreg_var_weight` and `vicreg_cov_weight`) on either `positions` or `primary.centers_on`.

`SpaceStep.compute_loss(positions, scores, *, stats=None, ema_freq=None, clusters_labels=None, unit_mask=None, enable_cluster=True)` accepts both `ema_freq` and `enable_cluster`. `SpaceStepSpec.from_dict()` and `SpaceStepSpec.from_config()` translate both short field names and flat `modular_space_*` config keys.

### 4. `SpaceEarlyStopper` (`early_stopping.py`)
Per-layer collapse guard and convergence detector for `LayerSpace`:
- `SpaceEarlyStopConfig(enabled=False, min_epochs=1, patience=2, min_erank=1.5, min_std=1e-3, displacement_tol=1e-3, restore_best=True)` configures thresholds and snapshot restoration.
- `SpaceEarlyStopper.check_epoch(layer_id, positions, loss=None, silhouette=None, *, epoch=None)` computes `effective_rank`, minimum per-dimension std, and RMS displacement from the previous epoch, returning a `LayerStopDecision(should_stop, collapsed, converged, erank, min_std, rms_displacement, restored_positions)`:
  - **Collapse guard:** If `erank < min_erank` or `min_std < min_std`, freezes the layer and optionally returns the best prior healthy snapshot in `restored_positions` (ranked by `silhouette` if provided, otherwise `-loss`).
  - **Convergence guard:** After `min_epochs`, if `rms_displacement < displacement_tol` for `patience` consecutive epochs, marks the layer converged and freezes it.
- `is_frozen(layer_id)` reports whether a layer is frozen (collapsed or converged); `summary()` returns `collapsed_layers`, `collapse_rate`, `stopped_epoch_by_layer`, and `erank_by_layer`.

### 5. `LayerSpace` (`layerspace.py`)
Manages per-layer `positions`, `optimizers`, optional `stats`, `ema_freq` (allocated when `weight_method` is `"ema_freq"`, `"inv_freq_both"` or `"phi"`; for `phi` it is seeded with the first batch's rates), `schedulers` (`CosineAnnealingLR` or `ExponentialLR`), and `early_stopper` (`SpaceEarlyStopper`). Tensors are marked with `torch._dynamo.mark_static_address` for `torch.compile` compatibility in `spacemath.contrast`.
- Resolves parameters from `LayerSpaceConfig` (or compatible config) with optional keyword overrides in `__init__`, and sizes each layer's embedding dimension via `_resolve_layer_dim(num_cus)` (`"fixed"`, `"sqrt"`, or `"log2"`).
- `get_space(layer_id)` returns the 4-tuple `(layer_info, positions, optimizer, stats)` (raising `ValueError` if `layer_id` is unknown).
- `score_activations(layer_id, activations)` and `compute_loss(positions, scores, *, stats=None, ema_freq=None, clusters_labels=None, unit_mask=None, enable_cluster=True)` expose the decoupled scoring and loss stages directly.
- `process_activations(layer_id, activations, clusters_labels=None, unit_mask=None)` scores activations and calls `process_scores(...)`.
- `process_scores(...)` updates `stats` and `ema_freq` in-place (if enabled), gates cluster contrast via `cluster_warmup_epochs` and `cluster_min_silhouette`, computes the composite loss, steps Adam (skipped if `not loss.requires_grad` or `early_stopper.is_frozen(layer_id)`), optionally projects `positions` onto the unit sphere (`project_sphere`), and returns `(losses_dict, positions.detach(), stats_copy)`. The loss and all metrics reach the host in one batched copy after the optimizer step (no sync before `backward()`).
- `on_epoch_end(epoch, silhouettes=None, losses=None)` advances `current_epoch`, records per-layer silhouettes for the cluster quality gate, steps non-frozen LR schedulers, runs `early_stopper.check_epoch(...)` per layer (restoring best healthy positions on collapse), and returns `dict[str, LayerStopDecision]`.

### 6. `ModularSpace` (`modularspace.py`)
Retired method, kept for the record (see `docs/methods/METHODS_GUIDE.md`): V1 implementation using the retired `SpaceMath` and `@staticmethod_compile`. Not exported; import `positronixlab.modularspace.modularspace.ModularSpace` and configure it with `positronixlab.pipeline.pipeline_config_v1.PipelineConfigV1`.

### 7. `ClusterIdentityTracker` (`cluster_identity.py`)
Persistent cluster identities (lineages) across re-clusterings of the same units, matched by shared members only (no geometry):
- `overlap_matrix(old, new)`: `[K_new, K_old]` shared-unit counts by one-hot matmul (`-1` = noise, ignored).
- `match_clusters(old, new, fraction=0.5)`: strict majorities on both sides (unique by construction) classify each new cluster as `survive`, `merge`, `split` or `new`, with the sources and weights to place it from; old clusters carried by none `ended`.
- `ClusterIdentityTracker.step(labels)` returns a `ClusterTransition` with lineage ids (never reused). It does not own positions. Specification: [cluster_identity_tracking.md](cluster_identity_tracking.md).

### 8. `ModelSpace` & `ModelSpaceConfig` (`modelspace.py`)
The clusters of every layer as points of one shared space, trained with the same `SpaceStep` losses one level up:
- `ModelSpaceConfig`: its own `model_space_*` settings (size, lr, distance, SpaceStep losses, cluster scores, identity fraction, readout membership and coverage); `model_space_step_spec(config)` maps them to a `SpaceStepSpec`. Weightings: `raw` / `uniform` only (no running stats).
- Per-sample cluster scores from unit scores: `spacemath.cluster_scores` (reducer `mean` / `active_fraction` / `energy` / `max`, then `none` or any scorer, per layer or model-wide).
- One slot per lineage in a fixed-capacity table masked by `unit_mask` (doubles when full). `update_labels(layer, labels)` applies a transition: survive untouched; merge = size-weighted mean; split = parent + `model_space_split_noise`; new = overlap-weighted mean + noise (random without sources); moved, created and freed slots get zero Adam moments.
- `step(unit_scores, model_labels=None)` runs one optimisation step; `points()` returns the occupied slots (layer, cluster id, lineage, position) for model-level clustering and `tasks.model_readout`.
