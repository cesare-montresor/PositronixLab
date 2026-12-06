# `positronixlab/tasks` — Open Issues Analysis

> **Status (2026-12-06, v0.2.0):** trimmed to still-open items after re-checking the code. Resolved items: [solved/tasks_solved.md](../solved/tasks_solved.md).

---

## Open Issues in `tasks/` API

1. **Double dataloader pass (v0.1.3 D2):** `AtlasDiscoverer.discover*` runs `fit_atlas` and then `_collect_mean_unit_energy` as separate passes even when the loaders are identical (`atlas_discoverer.py:discover`, `discover_subtasks`).

## Retired `tasks/compositionality/` (kept for the record; fix only if revived)

1. **`AtlasCheck._on_prediction()` busy-wait (#5):** `while any(score is None ...)`: `time.sleep(0.01)` loops forever if a hooked layer never fires.
2. **`WeightMasksMetrics.compute_sparsity()` returns density (#13):** `weightmask_check.py` (active / total).
3. **Dead code (#15):** unused `compute_spatial_loss()` in `weightmask_check.py`.
