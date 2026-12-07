# `positronixlab/modularspace` — Open Issues

> **Status (2026-12-06, v0.2.0):** `tests/modularspace/` all pass. `LayerSpace` delegates to `SpaceStep`; the v1 `ModularSpace` is retired (kept unexported, full path only). Resolved items archived in [solved/modularspace_solved.md](../solved/modularspace_solved.md).

| ID | Sev. | Location | Open issue | Suggestion |
|---|---|---|---|---|
| **C1** | Low | `config.py:19`; `layerspace.py:115` | `modular_modularize_decay` is not read by `LayerSpace`/`SpaceStep`; `LayerSpace` reads only `modular_space_distance`, while `SpaceStepSpec` also maps `modular_space_type` (`space_step.py:123-126`). | Drop the dead field; accept both keys in `LayerSpace`. |
