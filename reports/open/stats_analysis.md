# `positronixlab/stats` — Open Issues Analysis

> **Status (2026-12-06, v0.2.0):** trimmed to still-open items after re-checking the code. Resolved items: [solved/stats_solved.md](../solved/stats_solved.md).

---

## Open Design Notes

- **Inconsistent locking:** `MeanReducer`, `UmapProcessor`, `OverallProcessor` lock internally; `LastReducer`/`EmaReducer`/`WindowReducer`/`DisplacementFilter` do not (callers must serialise).
- **Hygiene:** Italian docstrings left in `reducer.py` (`_after_drain`, drain lock).
