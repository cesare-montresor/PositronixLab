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
