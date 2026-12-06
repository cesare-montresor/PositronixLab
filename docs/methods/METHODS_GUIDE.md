# Methods guide

Status: `implemented` (in the library), `candidate` (planned or under evaluation), `retired` (kept in the library, not used by default). Module paths are relative to `positronixlab/`.

The Artificial Atlas pipeline, per layer: activations → on/off scoring and weighting → unit embedding P (contrastive loss + anti-collapse) → clustering (fed back into a per-cluster loss) → attribution of clusters to labels → unit masks → weight masks.

## 1. Scoring and weighting (what counts as active)

| Method | Status | Where | Use for | Limits |
|---|---|---|---|---|
| `quantile`, `top_k`, `abs_max_row` (threshold scorers) | implemented | `spacemath/scoring.py` | Binary on/off split at a per-sample quantile (`active_q`). Original paper: quantile 0.9. | Need `active_q`. `abs_max_row` counts strongly negative pre-activations as active. |
| `sign_preserving_*`, `zscore_*` (continuous scorers) | implemented | `spacemath/scoring.py` | Graded scores without a threshold. | Almost every unit gets a non-zero score, so almost every cluster counts as "mixed" for the cluster loss. |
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
| Alignment + uniformity on the sphere (Wang & Isola 2020; deterministic kernel/MMD uniformity: SFRIK 2023, "Expanding SPHERE-JEPA" 2026) | candidate | — | Cosine geometry; the uniformity term doubles as anti-collapse. Exact pairwise terms are cheap at n ≤ 4096 units. | Strong uniformity fights cluster structure: keep the weight or bandwidth weak. |
| Spectral contrastive loss (HaoChen et al. 2021) | candidate | — | Graded co-activation weights enter as graph weights; optimum = spectral embedding of the co-activation graph, with cluster-recovery theory. Closed-form version = a non-learned baseline. | Needs the n×n co-activation matrix accumulated over stimuli. |
| Soft-target InfoNCE (X-CLR 2025) with DCL decoupling (2022); optional per-pair sigmoid (SigLIP 2023) | candidate | — | Upgrade of `softmax_ce`/`simclr`: target ∝ co-activation weights; positive dropped from the denominator. | Sigmoid form needs a learnable bias for the few-positives imbalance. |

See [contrastive_objectives_survey.md](contrastive_objectives_survey.md) for sources.

## 3. Anti-collapse regularisers

| Method | Status | Where | Use for | Limits |
|---|---|---|---|---|
| SIGReg weak / strong (LeJEPA 2025) | implemented | `spacemath/sigreg.py`, `spacemath/losses.py` | Pull the point cloud towards N(0, I) (weak: covariance vs identity; strong: sliced characteristic function). Targets: unit positions or active centres. | Gaussian target is a loose fit for cosine geometry; `strong` is stochastic (random projections). Isotropy may be the wrong target (Das & Chaudhari 2026). |
| VICReg variance + covariance | implemented | `spacemath/losses.py` | Keep per-dimension variance up, decorrelate dimensions. | Overlaps with weak SIGReg (both second-moment). |
| Centre repulsion (`loss_centers`) and batch repulsion (`loss_batch`) | retired | `spacemath/losses.py` | Original symmetry breaker between on/off centroids of a zero-initialised embedding. | Costs retention (see ATTEMPTS_LOG); superseded by SIGReg/VICReg. |
| SPHERE-JEPA / SUSReg (2026) | candidate | — | SIGReg-style sliced test against the uniform distribution on the sphere: matches cosine geometry. | New (NeurIPS 2026). |
| Two-scope SIGReg: between clusters (on centroids) and within each cluster | candidate | — | Keep modules apart, and stop each module collapsing to a point. | An isotropy test on 3–5 points in d = 16 is noise: needs a minimum cluster size. |
| Wasserstein uniformity (Fang et al. 2024) | candidate (diagnostic) | — | Detects dimensional collapse, which the Wang–Isola uniformity value does not. | — |

## 4. Clustering

| Method | Status | Where | Use for | Limits |
|---|---|---|---|---|
| k-means with silhouette-selected K | implemented | `modularcluster/modularcluster_kmeans.py` (FAISS) | Default clusterer; K scanned in [2, clamp(√n, 8, 32)]. Original paper used Euclidean k-means with an inertia elbow. | No outliers: dead units sit inside real clusters and keep them "mixed". Metric must match the embedding geometry. |
| HDBSCAN | implemented (2026-12-06) | `modularcluster/modularcluster_hdbscan.py` | No K search; noise points (−1) = dead units, never in a mask. Backends: sklearn (reference; `min_samples` counts the point itself, as in Campello et al. 2013) and `hdbscan` (same convention, checked). `fast_hdbscan` / `hdbscan-rs` not added: their `min_samples` offset must be measured first. Cosine → Euclidean on normalised positions. AtlasCompose: in-loop (`cluster_method`), post-hoc (`posthoc_hdbscan`, method `atlas_hdbscan`). | Density settings searched (silhouette over all points, noise = singletons, tie tolerance): close to k-means on well-separated clusters (ARI 0.915 vs 0.949), ~3× slower than k-means at 800 units; fails on overlapping clusters (0.37 vs 0.72, 30–50% noise) since there are no density gaps (attempts log 2026-12-06). |
| Bisecting k-means with a local stopping rule (G-means Gaussianity test, or X-means BIC) | candidate | — | No global K search; each split sees only its subset; hierarchy out of the box (multi-level cluster loss). | Greedy, irreversible splits; local silhouette over K ∈ {2, 3, 5} leans towards 2. |

## 5. Attribution (clusters → masks)

| Method | Status | Where | Use for | Limits |
|---|---|---|---|---|
| Energy-based `selectivity`, `contrastive`, `raw`, `distribution` + top fraction of clusters | implemented, retired from AtlasCompose (2026-12-05) | `tasks/atlas_discoverer.py` | Earlier readout (Stage 2B v3). | Drifted from the original method (energies instead of activation counts); the kept fraction is an operating point, not a property of the embedding. |
| Count-based readout (original rule: a cluster is active if any unit in it is active, optionally a minimum active fraction; cluster × label count matrix) with `rate` r_k(c) ≥ τ or `share` p_k(c) ≥ τ; retention calibration sweeps τ | implemented (current) | `tasks/cluster_readout.py` | Restores the original method; supervised modularity score s_k = 1 − e^−KL(p_k‖u) as a byproduct; per-sample cluster activation pattern for continual-learning work. | Needs labels (Y, or Ŷ for classification); subtask ids partly reintroduce the "known question". |

**Mask policy (every method, `ModularityBenchmark(mask_policy=...)`):** `split` retains a task's mask but ablates only its exclusive part (`tasks.masks.exclusive_masks`: what no other task's mask of the same method contains); `single` uses one mask for both tests; `both` logs both. For the Atlas, `split` on `rate` masks equals the cluster-level rule "remove clusters only this label uses".

## 6. Modularity scores

| Score | Status | Labels | Notes |
|---|---|---|---|
| `unsup_cluster_sparsity`, `unsup_active_purity` (original any-active rule), `unsup_coherence`, `unsup_r2_act`, `unsup_q_act` (Newman–Girvan on the co-activation graph) | implemented (AtlasCompose plugin) | none | Long-term goal: a label-free modularity measure that tracks weight-mask sparsity. Pooled correlations are inflated by between-preset differences; use within-preset statistics. |
| Supervised s_k (original KL specialization) | implemented, count-based (`ClusterActivationCounts.supervised_modularity`; `cluster_kl_spec` in AtlasCompose) | yes | Original: count matrix from the any-active rule. Before 2026-12-05 `cluster_kl_spec` used mean energies: not comparable. |
