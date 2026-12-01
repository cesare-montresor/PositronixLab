# Upstream Library Additions from `AtlasCompose`

During the `AtlasCompose` codebase cleanup, four general-purpose research utilities were found living inside application/experiment orchestration code (or working around minor API gaps in `positronixlab`). They have been upstreamed here so `positronixlab` remains the single source of reusable research primitives and downstream repos stay thin orchestration layers.

---

## 1. Statistical Summaries & Paired Hypothesis Testing (`positronixlab/stats/hypothesis.py`)

- **Added:** `mean_std_ci95`, `paired_ttest_p`, `paired_cohens_d`, `pearson_r` (exported from `positronixlab.stats`).
- **Motivation:** Multi-seed experiment aggregation and leave-one-out ablation studies repeatedly need Student-$t$ 95% confidence intervals, two-sided paired $t$-tests (with a pure-stdlib fallback when `scipy` is unavailable), paired Cohen's $d$ effect sizes, and Pearson correlation. Previously these were scattered across `AtlasCompose` phase scripts with cross-module private imports (`phase2_ablation` importing `_mean_std_ci95`/`_paired_ttest_p` from `phase4_benchmark`).
- **Scope:** Pure Python standard library (`math`, `statistics`, optional `scipy.stats`), zero extra dependencies.

## 2. Public Post-Hoc Retention Calibration & Output-Layer Stripping (`positronixlab/tasks/atlas_discoverer.py`)

- **Added:**
  - `AtlasDiscoverer.calibrate_masks_for_retention(...)`
  - `AtlasDiscoverer.strip_output_layer(model, masks)`
- **Motivation:** Post-hoc retention calibration (selecting the sparsest cluster fraction per subtask whose retained accuracy stays $\ge \rho \cdot \text{base\_acc}$, matching Csordás et al.'s $>95\%$ retention rule) is a core `AtlasDiscoverer` algorithmic operation, not pipeline glue. Previously, `AtlasCompose`'s `AtlasMaskEvalPlugin` had to reimplement this loop externally and reach into the private method `discoverer._clusters_to_unit_mask(...)`. Moving it onto `AtlasDiscoverer` eliminates private-API coupling and makes retention calibration reusable across any architecture (FC, CNN, ViT, Transformer) and any consumer script.

## 3. Cross-Seed Mask Stability IoU (`positronixlab/tasks/benchmarks.py`)

- **Added:** `pairwise_mask_stability_iou(masks_per_seed, *, use_unit_mask=True)` (exported from `positronixlab.tasks`).
- **Motivation:** Evaluating reproducibility across random seeds requires computing mean pairwise IoU over per-seed `SubnetworkMask` collections loaded from disk (e.g., Phase 3 multi-seed runs), without re-running discovery as `evaluate_stability` does. Placing this alongside `ModularityBenchmark` and `evaluate_stability` keeps all mask-evaluation metrics under `positronixlab.tasks`.

## 4. `target_mode` Forwarding on Csordás Arithmetic Wrappers (`positronixlab/baselines/csordas/datasets.py`)

- **Changed:** Added `target_mode: TargetMode = "integer"` (default unchanged) to `TupleArithmeticDataProvider.__init__`, `AddMulDataProvider.__init__`, `TupleArithmeticDataset.__init__`, and `AddMulDataset.__init__`.
- **Motivation:** Previously those wrappers hardcoded `target_mode="integer"` while forwarding `**kwargs` to `super().__init__`, causing `TypeError: got multiple values for keyword argument 'target_mode'` whenever a caller passed `target_mode="digits"` through `DataProviderLoader.create("csordas:add_mul", ...)` or `DataProviderLoader.create("csordas:tuple_arithmetic", ...)`. Downstream code had to maintain a special-case bypass (`fast_ops.py`) just to instantiate per-digit Csordás arithmetic datasets. Accepting `target_mode` with default `"integer"` is 100% backward-compatible and allows `DataProviderLoader.create(...)` to serve both integer and per-digit modes uniformly.
