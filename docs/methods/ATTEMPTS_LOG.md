# Attempts log

Append-only history of what has been tried, with outcome and evidence. Newest last. Mark superseded entries instead of deleting them. Evidence paths are relative to the application repo named in each entry.

Format: **date — what** (repo) · setup · outcome · evidence · decision.

---

**2026 (original paper) — Original Artificial Atlas formulation** (Montresor & Sala 2026)
- Setup: observer embeddings trained during task training on MNIST / Fashion-MNIST; quantile threshold p = 0.9; log pull/push contrast; centre separation, layer alignment and batch diversity regularisers; Euclidean k-means with inertia elbow; KL specialization from cluster × class activation counts (cluster active if any unit active).
- Outcome: activation-based embeddings correlate with class specialization (observational, not causal).
- Evidence: `AtlasCompose/paper/latex/chapters/30_method_original.tex`; `AtlasCompose/sota_baselines/Functional_Modularity_from_Activation_Patterns_Only.pdf`.

**2026-11/12 — Staged multi-objective HPO, Stage 2B v3** (AtlasCompose)
- Setup: 29 hyperparameters, flat Ax search, 40 trials, selectivity vs sparsity under a retention constraint, 2 proxy presets.
- Outcome: winning config: `abs_max_row` scoring, `ema_freq` weighting, cosine space, `fixed` d = 16, `distance_log`, weak SIGReg on positions + VICReg on centres, centre repulsion 0.533, `contrastive` attribution, top-cluster fraction 0.752.
- Evidence: `AtlasCompose/paper/md/3_phase2_hpo_report.md`, `AtlasCompose/paper/latex/chapters/31_method_extensions.tex`.
- Decision: superseded by the hierarchical 5-phase tuning (2026-12-05 entry).

**2026-12 — Leave-one-out loss ablation, 5 seeds × 3 presets** (AtlasCompose)
- Setup: 8 variants around the Stage 2B v3 config, N = 15 paired runs per variant, paired t-tests against `full`.
- Outcome:
  - removing both SIGReg and VICReg collapses modularity (selectivity +0.080 → −0.001, p < 0.0001); either one alone keeps most of it;
  - d = 8 instead of 16 halves selectivity (p = 0.038);
  - removing centre repulsion raises retention by +0.073 (p = 0.003) with no significant selectivity loss (p = 0.41): it over-separates shared units;
  - cluster loss and `ema_freq` give small, non-significant selectivity lifts.
- Evidence: `AtlasCompose/paper/md/4_loss_ablation_report.md`.
- Decision: centre repulsion retired (2026-12-04 entry).

**2026-12-04 — Clustering metric mismatch** (AtlasCompose)
- Finding: `cluster_metric` was fixed to cosine even when the embedding was Euclidean, so Euclidean embeddings were clustered by angle, discarding the radial signal (e.g. dead units pushed to the outskirts).
- Decision: fixed; the clustering metric now follows the embedding distance. Earlier Euclidean trial results are not comparable.

**2026-12-04 — Centre repulsion retired** (AtlasCompose)
- Reason: it only broke the symmetry of the original zero-initialised embedding; the ablation shows it costs retention; SIGReg/VICReg cover anti-collapse.
- Decision: `loss_centers` fixed at 0 in tuning; `repulsion_mode` no longer searched. The loss stays in the library.
- 2026-12-06: unplugged entirely. `SpaceStep`, `LayerSpace`, `LayerSpaceConfig`, the presets (`v1_centers` removed) and the templates no longer know `loss_centers`; `spacemath.loss_centers_repulsion` stays as a primitive (legacy `ModularSpace` keeps its own inline version).

**2026-12-05 — Hierarchical search space** (AtlasCompose)
- Change: Ax dependent parameters so each setting is sampled only where it acts; option families where options share a child (Ax refuses a dependent under two values of one parent); embedding size width-relative only (`sqrt`/`log2` × `dim_factor`); 200 trials, 30 random.
- Reason: the flat space wasted trials on settings with no effect (τ with distance contrasts, SIGReg settings at weight 0, absolute size with relative rules).
- Outcome: pending the next server run.

**2026-12-05 — HDBSCAN implementations benchmarked** (scratch benchmark)
- Setup: blobs + 10% noise, N ∈ {64…4096}, d ∈ {8, 16, 32}, `min_cluster_size` = `min_samples` = 2% of N.
- Outcome: at FC sizes (N ≤ 512) all implementations take 0.2–5 ms. N = 4096, d = 16: sklearn 330 ms, fast_hdbscan 63 ms, hdbscan-rs 154 ms, hdbscan 750 ms. fast_hdbscan switches to an approximate path above d = 30 and pays a ~46 s numba compile per fresh process without a warm cache. `min_samples` conventions differ by one (sklearn counts the point itself, matching Campello et al. 2013).
- Decision: sklearn as the default backend, others optional.

**2026-12-05 — Count-based readout and split mask policy** (PositronixLab + AtlasCompose)
- Change: attribution back to the original activation counts (cluster active on a sample if any unit is active; threshold on the active fraction available, default any), masks from `rate` or `share` ≥ τ. The selectivity test now ablates only each task's exclusive part (what no other task's mask contains), for **every** method, Csordás and Lepori included, so the Atlas and the baselines are compared like for like; `single` stays available.
- Reason: the energy readouts had drifted from the original method; ablating a component shared with another task penalises selectivity for every method alike, and a two-mask Atlas against one-mask baselines would be an unfair comparison.
- Setup: Phase 2 objective = `rate` ≥ 0.5 with `split`; `rate`/`share` × τ ∈ {0.25, 0.5, 0.75} logged per trial (`atlas_<mode>_t<pct>`); Phase 3 retention points calibrate τ per subtask. Units labelled −1 (HDBSCAN noise) audited across the code: never a cluster, never in a mask.
- Outcome: pending the next server run. Earlier `cluster_kl_spec`, `atlas_selectivity` and baseline selectivity values (single mask, energy readout) are not comparable with these.

**2026-12-06 — HDBSCAN clusterer and k-means comparison** (PositronixLab + AtlasCompose; scratch benchmark)
- Change: `ModularClusterHDBSCAN` (backends sklearn = reference, `hdbscan`; same `min_samples` convention, checked empirically), same interface as `ModularClusterKmeans`; noise units labelled −1. AtlasCompose: `cluster_method` (in-loop; Phase 5 variant `hdbscan`) and `posthoc_hdbscan` (Phase 3, evaluated as method `atlas_hdbscan`).
- Setup: synthetic layer embeddings (unit directions + spread 0.15, random norms, 10% scattered units), n ∈ {64…800}, d ∈ {8, 16, 32}, cosine; k-means with the ClusterPlugin K bounds and `n_init=3`; HDBSCAN defaults `min_cluster_size = max(2, round(0.02 n))`, `min_samples = min_cluster_size`.
- Outcome: HDBSCAN 2.3–6.8× faster (k-means pays for the silhouette K search: 10 ms at n = 64, 120–160 ms at n = 800; HDBSCAN 4–52 ms). Agreement with planted clusters (ARI) equal up to n = 128; from n = 512 HDBSCAN over-flags noise (20–28% vs 10% planted) and merges clusters (ARI 0.52–0.81 vs k-means 0.89–1.00). With `min_samples` 3–5 the noise drops to 11–14% and ARI rises to 0.90–0.96 at the same speed.
- Decision: pending (default `min_samples` = `min_cluster_size`, the scikit-learn convention, or a small fixed `min_samples`). Synthetic data only: check on real Atlas embeddings.

**2026-12-06 — HDBSCAN density-setting search** (PositronixLab; scratch benchmark)
- Change: HDBSCAN is deterministic, so instead of k-means-style restarts the class searches `min_cluster_size` ∈ {1, 2, 4}% of n (≥ 2) × `min_samples` ∈ {1, 2, 3, 5, 8, min_cluster_size}, scored by the silhouette over all points with noise points as singletons (s = 0, Rousseeuw 1987) = clustered silhouette × clustered share; ties within 0.01 resolved towards the most conservative setting. Explicit settings disable the search.
- Criteria compared (same synthetic benchmark plus a harder variant, 30 cases, mean ARI): fixed default 0.498, DBCV (Moulavi et al. 2014) 0.537, silhouette on clustered points 0.547, silhouette over all points 0.645, best setting in hindsight 0.658. Without the tie rule, three nearby outliers became a cluster (score +0.001 over the correct answer).
- Outcome: well-separated clusters (spread 0.15, 10% scattered): k-means 0.949, HDBSCAN search 0.915, fixed 0.812. Overlapping clusters (spread 0.25, 20% scattered): k-means 0.721, HDBSCAN search 0.366, fixed 0.185, with 30–50% of points called noise: no density gaps, a structural limit of density clustering. Time at n = 800: k-means 138–158 ms, HDBSCAN search 450–510 ms, fixed 31–38 ms.
- Decision: search on by default (supersedes the open `min_samples` question above). HDBSCAN stays an alternative: k-means remains the default clusterer until real Atlas embeddings (Phase 3 `posthoc_hdbscan`) show how separated the clusters are; the HDBSCAN noise share is itself a separation diagnostic.

**2026-12-06 — Where rarely active units go: cosine vs Euclidean** (AtlasCompose, local pre-refactor models, seed 0; scratch analysis of saved `AtlasMap`s)
- Setup: Trial 23 configuration with λ_cent = 0, `abs_max_row` scoring (q = 0.79), cosine vs Euclidean geometry, `fc_add_mul_1d` and `fc_mnist_class_removal`. Per layer: least active 10% of units vs the rest.
- Outcome: no dead units (every unit active on ≥ 4% of samples: the quantile-type scorer marks a fixed share of units active on every sample, so a unit is "rarely active", never dead). Rarely active units sit slightly away from the activity-weighted centre (cosine alignment −0.03 to −0.12 vs +0.03 to +0.13 for the rest; Spearman activity ~ centrality +0.14 to +0.58; Euclidean similar), but form no antipodal cap and are not tight (mean pairwise cosine ≈ 0, as for all units): mildly displaced and blended in. More striking: the whole embedding is close to uniform (mean pairwise cosine ≈ 0, k-means silhouette ≈ 0.10 in every hidden layer, HDBSCAN calls 25–93% of units noise), i.e. weak cluster structure under this configuration (SIGReg weight 2.46).
- Decision: none yet; one seed on old models. Next: repeat on the new Phase 1 models across seeds, and check whether weaker anti-collapse sharpens clusters.

**2026-12-06 — Activity on ReLU outputs; scorer review** (PositronixLab `spacemath/scoring.py`, `modularobserver.infer_activation_types`, `tasks/cluster_readout.py`; AtlasCompose Phase 2 search)
- Finding: `apply_activation` had no effect (`activation_type` was always None), so every scorer ran on pre-activations; `abs_max_row` (the Trial 23 winner) counted strongly inhibited units as active, in the embedding and in the readout; `sign_preserving_*` used the inhibition size as the off side.
- Change: per-layer activation inferred by fx tracing; scoring, readout and activation metrics on ReLU outputs; on non-negative rows the threshold stays above 0 and z-scores force silent units off; `abs_max_row` removed; `firing_row`/`firing_batch` added (on = fires, scaled; off = silent, −1); `sign_preserving_*` out of the Phase 2 search; zero guard no longer searched. Activation cache format 4.
- Check (old local models, seed 0, Trial 23 settings, cosine): silhouette unchanged (≈ 0.07–0.10 for every scorer); HDBSCAN noise varies (add/mul 0.10–0.20, MNIST 0.17–0.61); no scorer gives cluster specialisation. Firing-rate-weighted k-means on the saved maps reshuffles partitions (ARI 0.06–0.30 vs unweighted) without better silhouette or specialisation: the embeddings have no stable structure to sharpen.
- Second finding: every run keeps 100% of units in the masks. Clusters have 10–35 units, ~20% of units are on per sample (~58% under `firing_row`), so with "any active unit" a cluster is active on 80–100% of samples and passes rate ≥ 0.5 for every subtask. The count readout needs a chance-corrected cluster activity rule (or `cluster_active_fraction` > 0) unless clusters are co-activation-coherent.
- Decision: keep the ReLU-output rule (semantic fix); readout rule and cluster structure to be discussed.

**2026-12-06 — Scoring design, second pass** (`spacemath/scoring.py`, `spacemath/reducers.py`; AtlasCompose Phase 2)
- Change: pre-activation vs ReLU output made a searched switch (the zero guard searched only on pre-activations). Sign-preserving family unified across both branches (row / unit (new, BatchNorm-like) / batch; on ReLU output silent = −1, the former `firing_*` now aliases). `top_k` K made width-relative (`relative_k`: ⌈log₂ U⌉ … U/2, geometric in t); BatchTopK (`batch_top_k`) added as the per-batch scope. CNN reducers `conv_active_fraction`, `conv_gem` added from the literature (unused by AtlasCompose probes). Hierarchical search checked by sampling 40 Ax trials.
- Outcome: not run on models yet (waits on the readout decision, see the previous entry).

**2026-12-06 — Scorers from the sparse-coding literature; search narrowed** (`spacemath/scoring.py`, `ActivationCache`; AtlasCompose Phase 2)
- Change: `unit_top_k` (Feature Choice, equal firing rates) and `participation_k` (per-sample K from the participation ratio, parameter-free) added. Phase 2 searches only: sign_preserving row / unit / batch; `top_k` with scope row / batch / unit (TopK / BatchTopK / Feature Choice, the same K × B on-entries); `participation_k`; each on pre-activation or ReLU output. Out of the search (kept in the library): quantile (= row top-k, slower), zscore_* (centring moves the zero that separates firing from silent). `scores` cache mode now gets the zero guard, the K settings and the per-layer activation (they were ignored), and keys the cache on them.
- Why: the method targets transformers next; these rules come from the sparse-autoencoder line that works at that scale and act on (B·T, U) token activations unchanged.
- Outcome: not run on models yet.

**2026-12-06 — Readout coherence, new objectives as approach presets** (PositronixLab `tasks/cluster_readout.py`, `tasks/coactivation.py`, `spacemath/{sigreg,uniformity,spectral,contrast,losses}.py`, `modularcluster/modularcluster_bisecting.py`; AtlasCompose Phase 2/3/5)
- Readout: the full-mask problem (any active unit ⇒ cluster active on 80–100% of samples) is addressed by requiring a fraction of a cluster's units to fire together (`cluster_active_fraction`, default 0.5, searched in [0.2, 0.8]) and by a chance-corrected `lift` mode (rate on c / overall rate ≥ τ, τ ∈ [1, 2]) next to `rate` (τ ∈ [0.25, 0.75]). Retention calibration has a lift grid.
- New objectives: SUSReg (`sigreg_method="sphere"`), kernel uniformity (Gaussian / heat / band-limited MMD), `spectral` and `xclr` contrasts, two-scope SIGReg (`sigreg_target="clusters"`), Wasserstein uniformity (diagnostic). Bisecting k-means with G-means stopping as a third clusterer.
- Phase 2 search: one `approach` choice — `distance` (distance_log / margin, SIGReg weak/strong/two-scope, VICReg), `hypersphere` (cosine sphere, softmax_ce / simclr / xclr + τ, anti-collapse none / SUSReg / uniformity, weak weights), `spectral` (its own repulsion, no regulariser) — plus clusterer and readout. `--approaches` restricts the search to some approaches.
- Controls and diagnostics: Phase 3 evaluates `coact_spectral` (co-activation graph clustered directly, same readout); every run logs `atlas_unit_participation` (hub units) and `atlas_k_stability`.
- Synthetic clusterer benchmark (planted Gaussians, d = 16, ARI): bisecting G-means 0.95–1.00 on separated data with the right K (k-means 0.78–0.90, over-estimates K; HDBSCAN 1.00); on overlapping data at n = 800 k-means is best (0.71–0.91 vs 0.57–0.60). Time ≈ k-means, 2–4× faster than HDBSCAN.
- Not done: per-unit threshold calibrated once on a calibration pass (the in-batch version, `unit_top_k`, is searched). Outcome: pending the server run.

**2026-12-06 — Legacy v1 code retired, kept for the record** (PositronixLab `spacemath/spacemath.py`, `modularspace/modularspace.py`, `tasks/compositionality/`)
- Change: v1 `SpaceMath` scoring, v1 `ModularSpace` (inline centre/batch losses) and the compositionality prototype (`AtlasCheck`, `WeightmaskCheck`, `CompositionalityPipeline`) unexported and marked retired; still importable by full path and tested. Plumbing removed: observer v1 (`ModelMapper`, `ModularObserver`, `LayerObserver`; `AtlasCheck` now uses plain forward hooks), `PipelineConfigV2`. `PipelineConfigV1` kept unexported as the config of the retired code.
- Why: superseded by `LayerSpace` + `SpaceStep`, `modelprobe`, `cluster_readout` and the Csordás/Lepori baselines; nothing live imported them.

**2026-12-07 — Per-layer unit readout for CNNs** (PositronixLab `modularobserver/readout.py`, `ActivationCache`, `spacemath/{scoring,reducers}.py`, `tasks/masks.py`; Stage 1, AtlasCompose not wired yet)
- Finding: both capture paths mean-pooled conv maps to (B, C) before scoring, so in activations mode the conv activation became ReLU(mean(x)) instead of mean(ReLU(x)) and the conv reducers (`conv_max`, `conv_gem`, `conv_local_topk`, ...) were unreachable; `infer_activation_types` stopped at BatchNorm, so on Csordás ResNet-110 and torchvision ResNet-18 every layer reported no activation.
- Change: `LayerReadout` per maskable layer (`unit_kind`, `norm`, `activation`, `residual`), inferred by one fx walk that also crosses one BatchNorm; channel layers captured as reducer(activation(BN_eval(x))) (`conv_mean` default, new), scored with `pre_reduced=True` (no second activation/reducer). `ActivationCache` uses it for conv layers (metadata keys only on conv entries; conv cache keys gain the readout settings via `channel_readout=True`; stale conv caches rejected); FC capture, scoring, metadata and cache paths unchanged (golden fixture `tests/modularobserver/test_fc_readout_golden.py`). `MaskApplier(ablate_norm=...)`.
- Decisions: D1 unit = conv output channel. D2 pre-residual readout: a conv whose output reaches a residual add before any activation is read as BN(conv(x)) with no activation (the unit belongs to the conv that produced it; `block_output` reserved). D3 masks stay weight-only by default (Csordás/Lepori protocol, BN re-adds its shift on removed channels); `ablate_norm=True` also zeroes the BN channel's affine parameters, opt-in.
- Outcome: not run on models yet (Stage 2 wires AtlasCompose).

**2026-12-07 — Model space, library side** (PositronixLab `modularspace/{cluster_identity,modelspace}.py`, `spacemath/cluster_scores.py`, `tasks/{model_readout,coactivation}.py`; AtlasCompose not wired)
- Goal: a general (any architecture) model-level atlas: the clusters of every layer become points of a new space, trained with the same contrastive process one level up; clustering it gives cross-layer subnetworks. FC is the proof of concept; out of scope for the current paper (compositionality needs only the layer level).
- Decisions: sequential freezes first (weights, then layer clusters, then model space); snapshot/live mode prepared (lineages, slot table, Adam moments reset on moved/new slots). Own `model_space_*` settings; the cluster score (reducer × scorer × scope) to be searched. Identity by strict member majorities on both sides (unique, no Hungarian); split = parent + ε; merge = size-weighted mean. Coverage derived from the fx graph (FC: no layer can be skipped; residual branches can). The `ClusterTracker`/`ModularOverSpace` prototypes (never used) removed.
- Checks: synthetic planted cross-layer modules (2 layers × 2 clusters) pull together in the model space (`tests/modularspace/test_modelspace.py`).
- Finding: spectral control with embedding dimension = k_max split planted groups (12 items, 3 groups → k = 6): the extra within-group eigenvectors become spurious splits after row normalisation. `coactivation_partition` uses the eigengap dimension (recovers the 3 groups). AtlasCompose's per-layer `coact_spectral` control used dimension = k_max and over-split, weakening the control (fixed in AtlasCompose 2026-12-08: eigengap dimension).
- Outcome: not run on models yet.

**2026-12-08 — Phi (chance-corrected) weighting** (PositronixLab `spacemath/weighting.py` `weight_phi`, `LayerSpace`, `ModelSpace`; not in AtlasCompose's search yet)
- Motivation: every contrast builds on raw co-occurrence (`w_on = max(score, 0)`; spectral and xclr use `A = w_onᵀ w_on`), so a unit that is on almost always co-occurs with everything and is pulled towards every module: shared hubs fuse modules. The `coact_spectral` control uses phi (co-activation beyond chance) instead. IDF weightings (`ema_freq`, ...) scale the on-weight by p^-α, which leaves an always-on unit at full weight.
- Change: `weighting="phi"`: z = (x − p)/√(p(1−p)) on binary activity, w_on = z⁺, w_off = z⁻ (mean z_i z_j = phi_ij). p = running on-rate (LayerSpace allocates `ema_freq`, seeded with the first batch), else cumulative `stats`, else the batch (ModelSpace: slots come and go, batch rate). Borrows the control's statistic, never its output.
- Check (planted: modules A, B alternate, 4 independent hubs on 95% of the time, 5 seeds, no SIGReg): xclr hub–module cosine 0.41 → 0.11, A–B 0.02 → −0.30 (within 0.43 → 0.28); spectral A–B 0.25 → 0.08, hubs stay attached (0.79 → 0.73); distance_log already separates, hubs closer to neutral (−0.14 → −0.01). Test: `tests/spacemath/test_weighting_phi.py`.
- Outcome: not run on models yet. Next: add `phi` to the Phase 2 weighting choices (after the current server run) and test on FC models in AtlasSubnetworks.

**2026-12-10 — Phase 2 review: method, metrics and search rebuilt** (PositronixLab + AtlasCompose; plan `AtlasCompose/paper/md/11_phase2_review_plan.md`, WP1–WP8)
- Motivation: the exploratory server run (2026-12-07/08) gave whole-layer Atlas masks (selectivity ≈ 0): with readout rate 0.25 and `cluster_active_fraction` 0.2 every cluster counted as active for every subtask, and the robust aggregate with MNIST ≈ 0 left the objective flat. Selectivity up to ~0.5 existed on add_mul_1d, never with retain drop < 0.05.
- Changes:
  - Masks: Atlas unit masks silence activations (a removed unit still emitted act(b) before); weights counted as Csordás / Lepori.
  - Scoring: atomic labels with composite masks, exact calibrated 95% retention, every mask scored on every atom; Lepori score, Csordás Table 1 layout, class-removal drops.
  - Objectives: unit sparsity + Q (phi co-activation graph), with the constraint Lepori score ≥ 0.5; per preset mean − std, then mean over presets.
  - Embedding: bounded forces + anchor; regularisers by level; running unit scale, signed power, phi ramp; `range` dim rule; coordinate lr.
  - Search: one hierarchical stage (screening removed). Out of the search, kept in the library: `batch_top_k`, `unit_top_k`, `sign_preserving_unit`, `quantile`, `zscore_*`, `distance_linear`, `uniform` / `inv_freq` / `inv_freq_both` weightings (batch-relative activity, or no evidence they help). `unsup_q_act` removed (replaced by `atlas_q`).
  - Runtime: heartbeat instead of wall-clock limits, Ax early stopping, `failures.csv`, final pick by re-running the top Pareto trials with other seeds.
  - Validation: Phases 3–5 at the tuned operating point; random controls (same-size `randomly_sampled` / `complement_sampled`) for every method; `random_ablate` not used (random values do not suit binary masks).
- Outcome: pending the re-run (fresh `output/phase2_tuning` … `phase5_ablation`).
- Decision: earlier retain / ablation / weight-sparsity numbers are not comparable with the new ones.

**2026-12-11 — Calibration fallback for noise-heavy clusterings** (PositronixLab `tasks/cluster_readout.py`; AtlasCompose Phase 2 smoke run on CPU)
- Finding: noise units (-1) are never in a mask, and calibration kept the densest readout when even every cluster missed 95%. A trial with 18–50% noise kept 62–82% of the accuracy yet scored unit sparsity 0.19–0.55 (MNIST: half the units discarded as noise), the best objective of the smoke run; only the Lepori constraint made it infeasible, and only indirectly (identical all-cluster atom masks, Lepori score 0).
- Decision: `full_layer_fallback=True` (default): such a label gets the whole layers, noise included; masks record `calibration_reached`. AtlasCompose adds the constraint `atlas_retention_ratio >= 0.93` and logs `atlas_calibration_reached_frac`.
