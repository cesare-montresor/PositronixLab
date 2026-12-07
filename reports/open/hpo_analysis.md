# `positronixlab/nas` — Open Issues Analysis

> **Status (2026-12-06, v0.2.0):** trimmed to still-open items after re-checking the code. Resolved items: [solved/nas_solved.md](../solved/nas_solved.md).

---

## Open Issues (Low)

1. **`eval_fn` returning `TrialResult` keeps its own `duration_sec` (#10):** `experiment.py:_run_single_trial` returns it unchanged, so a result built without timing reports `0.0`.
2. **Silent shadowing (#11 remaining):** when both `trial_pipeline_cls` and `eval_fn` are given, `eval_fn` is silently ignored.

## Open Design Notes

- Ax private API: `_ax_experiment()` still reads `client._experiment` (4 call sites); breaks if Ax renames it.
- `TrialResult` has no `.load()` counterpart to its JSON export.
- Ax's SQLAlchemy decoder emits deprecation warnings during tests.
