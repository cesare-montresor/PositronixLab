# `positronixlab/modularspace` — Open Issues

> **Status (2026-12-06, v0.2.0):** `tests/modularspace/` all pass. `LayerSpace` delegates to `SpaceStep`; the v1 `ModularSpace` is retired (kept unexported, full path only). Resolved items archived in [solved/modularspace_solved.md](../solved/modularspace_solved.md).

| ID | Sev. | Location | Open issue | Suggestion |
|---|---|---|---|---|
| **T1** (v0.1.3 B5) | Low | `custertracker.py:178, 239` | Matching uses precision only (`overlap / sizes_new`), and merge positions are weighted by `old.sizes` rather than by the overlap that moved. | Consider IoU/Jaccard matching and overlap-weighted merges (check against `cluster_identity_tracking.md`). |
| **T2** | Low | `modularoverspace.py:36, 51` | `observed_layers` is stored but never used; per-layer tracker seeds are `seed + len(self.trackers)`, so they depend on the order of `update()` calls. | Seed from a stable hash of `layer_id`; drop or validate `observed_layers`. |
| **C1** | Low | `config.py:19`; `layerspace.py:115` | `modular_modularize_decay` is not read by `LayerSpace`/`SpaceStep`; `LayerSpace` reads only `modular_space_distance`, while `SpaceStepSpec` also maps `modular_space_type` (`space_step.py:123-126`). | Drop the dead field; accept both keys in `LayerSpace`. |
