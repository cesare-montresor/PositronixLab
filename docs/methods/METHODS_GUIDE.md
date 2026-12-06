# Methods guide

Status: `implemented` (in the library), `candidate` (planned or under evaluation), `retired` (kept in the library, not used by default). Module paths are relative to `positronixlab/`.

The Artificial Atlas pipeline, per layer: activations → on/off scoring and weighting → unit embedding P (contrastive loss + anti-collapse) → clustering (fed back into a per-cluster loss) → attribution of clusters to labels → unit masks → weight masks.

## 1. Scoring and weighting (what counts as active)

| Method | Status | Where | Use for | Limits |
|---|---|---|---|---|
| `apply_activation` + `infer_activation_types` | implemented | `modularobserver/activation_cache.py` | Score pre-activations (False) or each layer's ReLU output (True); the activation after each layer is found by fx tracing (through dropout, max pooling, reshapes). The cluster readout uses the same rule. | Before 2026-12-06 the flag did nothing (`activation_type` was always None). Not applied when BatchNorm or a residual sits between layer and ReLU. Conv maps are mean-pooled before the ReLU. |
| `quantile` (threshold) | implemented | `spacemath/scoring.py` | Binary on/off split at a per-sample quantile (`active_q`). Original paper: quantile 0.9. | Sort per sample (slower than top-k). Forces a fixed share of on-units per sample. On ReLU output zero is never on. |
| `top_k`, `batch_top_k` (threshold) | implemented | `spacemath/scoring.py` | K on-units per sample (TopK) or on average over the batch (BatchTopK, Bussmann et al. 2024). K relative to the width: `relative_k` = K_min (K_max/K_min)^t, K_min = ⌈log₂ U⌉, K_max = U/2, `top_k_factor` t ∈ [0, 1]; without t, K = (1 − `active_q`) U. | Raw magnitudes are ranked across units (units of larger scale win more often). |
| `unit_top_k` (threshold) | implemented | `spacemath/scoring.py` | Feature Choice (Ayonrinde 2024): each unit is on in its top `round(K B / U)` samples of the batch, so every unit fires at rate K/U; same K × B on-entries as `top_k`. Zero guard keeps a never-firing unit off. | Equal firing rates by design: removes frequency as a signal (frequent units can no longer look co-active with everything, rare specialists are promoted). |
| `participation_k` (threshold) | implemented | `spacemath/scoring.py` | Per-sample K = participation ratio of the positive part, (Σa⁺)² / Σ(a⁺)² (m equal responders → m; one dominant → 1). Parameter-free; in the spirit of AdaptiveK (Yao et al. 2025). | Uses a sort (variable K per row); on pre-activations negatives do not count. |
| `sign_preserving_row`, `_unit`, `_batch` | implemented | `spacemath/scoring.py` | Positive and negative sides scaled separately: per sample (LayerNorm-like), per unit across the batch (BatchNorm-like), or one scale. On ReLU output (no negatives) silent units score −1; registered there also as `firing_row` / `firing_unit` / `firing_batch`. | No threshold: on-set = every positive unit. Scale set by the single largest value. |
| `zscore_row`, `zscore_batch` | implemented | `spacemath/scoring.py` | Graded scores; `zscore_batch` is unit-relative (removes each unit's baseline rate). | Off = below the mean, not below zero: an always-on unit is "off" about half the time under `zscore_batch`. Silent units forced off on ReLU output. |
| v1 `SpaceMath` scoring (`activations_to_scores`: per-sample quantile threshold, softmax arg-max, CNN kernel ranking with locality weight; cosine/Euclidean `distance`) | retired (2026-12-06), kept for the record | `spacemath/spacemath.py` (full path only, not exported) | Original-paper scoring used by the v1 `ModularSpace` and `AtlasCheck`. | Superseded by `spacemath/scoring.py` + `reducers.py` + `space_type.py`; hard-coded per-sample quantile, eager only. |
| ~~`abs_max_row`~~ | removed (2026-12-06) | — | — | Counted strongly inhibited (negative pre-activation) units as active. |
| CNN reducers `conv_local_topk`, `conv_active_fraction`, `conv_gem`, `conv_max` (`conv_locality`, `conv_l2`, `conv_mean_abs`) | implemented, not used by AtlasCompose probes | `spacemath/reducers.py` | Per-channel value from a feature map: local channel ranking with numerosity weight; share of positions firing (complement of APoZ); GeM of the ReLU output (p = 3); spatial max. | The last three are sign-blind on pre-activations. `conv_local_topk`: no zero gate, compares raw scales across channels. |
| `raw`, `uniform` weighting | implemented | `spacemath/weighting.py` | Weight units by score magnitude, or equally. | Always-on "hub" units dominate the active centroid. |
| `inv_freq`, `ema_freq`, `inv_freq_both` weighting | implemented | `spacemath/weighting.py` | Down-weight frequently active units (`freq_alpha`). | Frequencies clamped at 0.001: a very rare unit can weigh ~30× the average at α = 0.5. |

## 2. Contrastive objective (the embedding loss)

All contrasts act per sample on "mixed" scopes (whole layer, and each cluster for the cluster loss).

| Method | Status | Where | Use for | Limits |
|---|---|---|---|---|
| `distance_log` | implemented | `spacemath/contrast.py` | Original pull/push: log(1+d_on) − log(1+d_off). | Push is soft but unbounded in Euclidean space. |
| `distance_linear` | implemented | `spacemath/contrast.py` | Linear pull/push. | Unbounded push in Euclidean space. |
| `margin` | implemented | `spacemath/contrast.py` | Hinge that stops pushing at a margin. | Margin is an absolute distance. |
| `softmax_ce` | implemented | `spacemath/contrast.py` | Centroid softmax cross-entropy with temperature τ. | τ trades uniformity against tolerance to clusters (Wang & Liu 2021). |
| `simclr` | implemented | `spacemath/contrast.py` | NT-Xent towards on/off centroids, with τ. | Same τ trade-off. |
| Kernel uniformity (`loss_uniformity`): Wang–Isola Gaussian (log-mean-exp, t = 2), or normalised MMD to the uniform sphere with heat (t = 5/d) or band-limited (L = 2) Gegenbauer kernels ("Expanding SPHERE-JEPA" 2026; SFRIK 2023) | implemented (2026-12-06) | `spacemath/uniformity.py`, `spacemath/losses.py` | Deterministic, exact over all units; targets positions or centres. AtlasCompose: `hypersphere` approach. | Strong uniformity fights cluster structure: weights 0.01–0.5. Points always L2-normalised. Induced-SUSReg kernel, KSD and KL variants not implemented. |
| `spectral` contrast (HaoChen et al. 2021) | implemented (2026-12-06) | `spacemath/contrast.py`, `spacemath/spectral.py` | Per scope: A = normalised w_onᵀw_on, L = −2 tr(FᵀAF) + ‖Fᵀdiag(p)F‖²_F (A never built). Its quadratic repulsion is its own anti-collapse. `spectral_embedding` = closed-form optimum of a co-activation matrix. AtlasCompose: `spectral` approach. | With cosine geometry (normalised f) the eigenvector solution is a reference, not the exact optimum. |
| `xclr` contrast: soft-target InfoNCE (X-CLR, Sobal et al. 2024) | implemented (2026-12-06) | `spacemath/contrast.py` | Per unit, cross-entropy between the row-normalised co-activation (diagonal excluded) and softmax(sim/τ) over the other units in scope. AtlasCompose: `hypersphere` approach. | O(U²) memory. DCL decoupling does not apply to soft targets (every pair is partly positive); per-pair sigmoid (SigLIP) not implemented. |
| v1 `ModularSpace` (on/off centroid pull/push with inline centre and batch repulsion, per-layer Adam over P) | retired (2026-12-06), kept for the record | `modularspace/modularspace.py` (full path only; runs with `pipeline/pipeline_config_v1.py:PipelineConfigV1`) | Original method implementation, before `LayerSpace` + `SpaceStep`. | No clustering feedback, no anti-collapse beyond centre repulsion (see the retired centre-repulsion row). |

See [contrastive_objectives_survey.md](contrastive_objectives_survey.md) for sources.

## 3. Anti-collapse regularisers

| Method | Status | Where | Use for | Limits |
|---|---|---|---|---|
| SIGReg weak / strong (LeJEPA 2025) | implemented | `spacemath/sigreg.py`, `spacemath/losses.py` | Pull the point cloud towards N(0, I) (weak: covariance vs identity; strong: sliced characteristic function). Targets: unit positions or active centres. | Gaussian target is a loose fit for cosine geometry; `strong` is stochastic (random projections). Isotropy may be the wrong target (Das & Chaudhari 2026). |
| VICReg variance + covariance | implemented | `spacemath/losses.py` | Keep per-dimension variance up, decorrelate dimensions. | Overlaps with weak SIGReg (both second-moment). |
| Centre repulsion (`loss_centers`; unplugged from `SpaceStep`/`LayerSpace`, primitive only) and batch repulsion (`loss_batch`) | retired | `spacemath/losses.py` | Original symmetry breaker between on/off centroids of a zero-initialised embedding. | Costs retention (see ATTEMPTS_LOG); superseded by SIGReg/VICReg. |
| SUSReg (SPHERE-JEPA, Nicollier et al. 2026): `sigreg_method="sphere"` | implemented (2026-12-06) | `spacemath/sigreg.py` | Epps–Pulley test of random 1-D projections of the L2-normalised points against the exact marginal of the uniform sphere (CF by quadrature once per d). AtlasCompose: `hypersphere` approach. | ≈ 1 for uniform points, grows ∝ U for clustered ones: weights 0.01–0.2. Stochastic projections. |
| Two-scope SIGReg: `sigreg_target="clusters"` | implemented (2026-12-06) | `spacemath/losses.py` | ½ (SIGReg on cluster centroids + mean SIGReg on within-cluster residuals rescaled to unit spread, so only each cluster's shape is regularised). Clusters below `sigreg_min_cluster_size` (8) skipped; falls back to positions without labels. AtlasCompose: `distance` approach. | Needs clusters of ≥ 8 units for the within term. |
| Wasserstein uniformity (Fang et al. 2024): `wasserstein_uniformity` | implemented (diagnostic) | `spacemath/uniformity.py` | Closed-form W2 between a Gaussian fit of the normalised points and N(0, I/d): detects dimensional collapse (√2 at full collapse, < 0.03 uniform). | Diagnostic only, not logged by AtlasCompose yet. |

## 4. Clustering

| Method | Status | Where | Use for | Limits |
|---|---|---|---|---|
| k-means with silhouette-selected K | implemented | `modularcluster/modularcluster_kmeans.py` (FAISS) | Default clusterer; K scanned in [2, clamp(√n, 8, 32)]. Original paper used Euclidean k-means with an inertia elbow. | No outliers: dead units sit inside real clusters and keep them "mixed". Metric must match the embedding geometry. |
| HDBSCAN | implemented (2026-12-06) | `modularcluster/modularcluster_hdbscan.py` | No K search; noise points (−1) = dead units, never in a mask. Backends: sklearn (reference; `min_samples` counts the point itself, as in Campello et al. 2013) and `hdbscan` (same convention, checked). `fast_hdbscan` / `hdbscan-rs` not added: their `min_samples` offset must be measured first. Cosine → Euclidean on normalised positions. AtlasCompose: in-loop (`cluster_method`), post-hoc (`posthoc_hdbscan`, method `atlas_hdbscan`). | Density settings searched (silhouette over all points, noise = singletons, tie tolerance): close to k-means on well-separated clusters (ARI 0.915 vs 0.949), ~3× slower than k-means at 800 units; fails on overlapping clusters (0.37 vs 0.72, 30–50% noise) since there are no density gaps (attempts log 2026-12-06). |
| Bisecting k-means, G-means stopping (Steinbach et al. 2000; Hamerly & Elkan 2003) | implemented (2026-12-06) | `modularcluster/modularcluster_bisecting.py` | Largest-scatter leaf split by 2-means (PCA + k-means++ inits); split kept if Anderson–Darling rejects normality on the axis between the children (α = 1e-4) and both children ≥ 2% of n. Keeps the split tree (`labels_at_depth`). AtlasCompose: `cluster_method="bisecting"`. | Synthetic planted Gaussians: right K on separated data (k-means over-estimates), worse than k-means on heavily overlapping data (attempts log). Real embeddings are not Gaussian: may over-split. `silhouette` stopping rule under-splits (experimental). |

## 5. Attribution (clusters → masks)

| Method | Status | Where | Use for | Limits |
|---|---|---|---|---|
| Energy-based `selectivity`, `contrastive`, `raw`, `distribution` + top fraction of clusters | implemented, retired from AtlasCompose (2026-12-05) | `tasks/atlas_discoverer.py` | Earlier readout (Stage 2B v3). | Drifted from the original method (energies instead of activation counts); the kept fraction is an operating point, not a property of the embedding. |
| Compositionality prototype: `AtlasCheck` (cluster × class purity / KL modularity on v1 scores, per-cluster unit masks), `WeightmaskCheck` (per-class Gumbel-Sigmoid weight masks), `CompositionalityPipeline` | retired (2026-12-06), kept for the record | `tasks/compositionality/` (full path only) | First Atlas-vs-weight-mask comparison. | Superseded by `tasks/cluster_readout.py`, `ModularityBenchmark` and `baselines/csordas`. `AtlasCheck` now uses plain forward hooks + `infer_activation_types` instead of the removed `ModularObserver` (softmax outputs are no longer detected). |
| Count-based readout (original rule: a cluster is active if any unit in it is active, optionally a minimum active fraction; cluster × label count matrix) with `rate` r_k(c) ≥ τ or `share` p_k(c) ≥ τ; retention calibration sweeps τ | implemented (current) | `tasks/cluster_readout.py` | Restores the original method; supervised modularity score s_k = 1 − e^−KL(p_k‖u) as a byproduct; per-sample cluster activation pattern for continual-learning work. | Needs labels (Y, or Ŷ for classification); subtask ids partly reintroduce the "known question". |
| Coherent cluster activity + `lift` readout | implemented (2026-12-06) | `tasks/cluster_readout.py` | A cluster is active when ≥ `cluster_active_fraction` of its units are (AtlasCompose default 0.5). `lift` l_k(c) = r_k(c) / r_k (rate on c over the cluster's overall rate), threshold ≥ 1: a cluster that fires on every sample has lift 1 everywhere. | Fraction 0 made every mask 100% of the units (attempts log). |
| Co-activation reference clustering (`coact_spectral`) | implemented (AtlasCompose Phase 3) | `tasks/coactivation.py`, `spacemath/spectral.py` | Non-learned control: phi correlation of binary unit activity (Hod et al. 2021) → spectral embedding (Ng–Jordan–Weiss) → k-means → same readout. | If the Atlas does not beat it, the learned embedding adds nothing over its own training statistic. |

**Mask policy (every method, `ModularityBenchmark(mask_policy=...)`):** `split` retains a task's mask but ablates only its exclusive part (`tasks.masks.exclusive_masks`: what no other task's mask of the same method contains); `single` uses one mask for both tests; `both` logs both. For the Atlas, `split` on `rate` masks equals the cluster-level rule "remove clusters only this label uses".

## 6. Modularity scores

| Score | Status | Labels | Notes |
|---|---|---|---|
| `unsup_cluster_sparsity`, `unsup_active_purity` (original any-active rule), `unsup_coherence`, `unsup_r2_act`, `unsup_q_act` (Newman–Girvan on the co-activation graph) | implemented (AtlasCompose plugin) | none | Long-term goal: a label-free modularity measure that tracks weight-mask sparsity. Pooled correlations are inflated by between-preset differences; use within-preset statistics. |
| `atlas_unit_participation` (participation coefficient, Guimerà & Amaral 2005, on the phi co-activation graph) and `atlas_k_stability` (mask IoU vs half / twice the mean active units per sample) | implemented (AtlasCompose) | none | Hubs = units whose co-activation spreads over several modules (polysemantic candidates under superposition). Diagnostics only, never used for masks. |
| Supervised s_k (original KL specialization) | implemented, count-based (`ClusterActivationCounts.supervised_modularity`; `cluster_kl_spec` in AtlasCompose) | yes | Original: count matrix from the any-active rule. Before 2026-12-05 `cluster_kl_spec` used mean energies: not comparable. |
