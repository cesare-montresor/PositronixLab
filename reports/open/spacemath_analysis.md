# `positronixlab.spacemath` — Open Issues Analysis

> **Status (2026-12-06, v0.2.0):** trimmed to still-open items after re-checking the code. Resolved items: [solved/spacemath_solved.md](../solved/spacemath_solved.md).

---

## Retired v1 `SpaceMath` (`spacemath.py`, kept for the record; fix only if revived)

1. **`SpaceMath.normalize_by_threshold` negative-row explosion:** `scores_on = scores * idxs_on` is unshifted, so all-negative rows blow up.
2. **`SpaceMath.activations_to_scores` thresholds `act(xd)` but normalises raw `xd`** (quantile and values on different scales when an activation is given).

## Hygiene

- Redundant `int(round(...))` in `scoring.py:relative_k` (`round` already returns `int`).
