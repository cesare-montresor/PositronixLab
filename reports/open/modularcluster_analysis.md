# `positronixlab/modularcluster` — Open Issues Analysis

> **Status (2026-12-06, v0.2.0):** trimmed to still-open items after re-checking the code. Resolved items: [solved/modularcluster_solved.md](../solved/modularcluster_solved.md).

---

## Open Design & Performance Notes

- **Code duplication:** `ModularClusterKmeansStream` is still a near copy of `ModularClusterKmeans` (warm-start search on top); fold warm-start into `ModularClusterKmeans`.
- **Extra `assign()` after `train` (v0.1.3 D4):** `modularcluster_kmeans.py:174`; minor, but a host transfer if FAISS is GPU-backed.
- **`faiss-cpu` hard dependency (v0.1.3 E3):** `pyproject.toml` has no optional `gpu` extra.
