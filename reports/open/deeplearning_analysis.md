# `positronixlab/deeplearning` — Open Issues Analysis

> **Status (2026-12-06, v0.2.0):** trimmed to still-open items after re-checking the code. Resolved items: [solved/deeplearning_solved.md](../solved/deeplearning_solved.md).

---

## Open Design Notes

- **Unused constructor state:** `DeeplearningBase.dataloader` is stored but never read (`process_epoch` takes its loader argument).
- **Unweighted epoch average:** `process_epoch()` divides summed batch metrics by the batch count, not by samples (biased when the last batch is partial, i.e. `drop_last=False`).
