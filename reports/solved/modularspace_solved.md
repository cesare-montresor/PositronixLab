# `positronixlab/modularspace` — Solved Issues Archive

> **Archived:** 2026-11-27.
> **Active open issues:** See [open/modularspace_analysis.md](file:///home/cesare/Projects/PositronixLab/reports/open/modularspace_analysis.md).

---

## Resolved Bugs & Cleanup

| ID | Summary | Resolution Evidence |
| :--- | :--- | :--- |
| **B1 (P1, 2026-11-27)** | `ModularSpace.get_space()` failed when `stats_enabled=False` | Guarded `self.stats_enabled and stats is None` (`modularspace.py:61`); xfail removed and passing. |
| **B3 (P1, 2026-11-27)** | `LayerSpace.process_scores()` called `loss.backward()` on detached zero tensor | Guarded optimizer step with `if loss.requires_grad:` (`layerspace.py:337-340`); xfail removed and passing. |
| **B4 (P1, 2026-11-27)** | `ClusterTracker._match_and_project()` crashed on `torch.argmax` when `k_old == 0` | Added `if k_old == 0: no_lineage.append(j); continue` (`custertracker.py:173-175`); xfail removed and passing. |
| **B5 (P1, 2026-11-27)** | `ClusterTracker._split_positions()` returned `parent_outer` unchanged when `m == 1` | Offsets single child along seeded unit direction (`custertracker.py:288-293`); xfail removed and passing. |
| **Cleanup** | Stale `layerspace_old.py` & `custertracking.example.py`; runtime `assert` (`C7`) | Stale files removed; `assert old is not None` replaced with `RuntimeError` (`custertracker.py:160-161`). |
| **B2 / B6 / B7 / B8 / max_history (2026-11-30)** | `ModularSpace` missing `pairwise=False` & `layer_type` fallback; in-place `observed_layers` mutation; `_one_hot` upper bound; unbounded `ClusterTracker.history` | Passed `pairwise=False` & `.get("layer_type", "linear")` in `modularspace.py`; copied `observed_layers` dicts in `modularspace.py` & `layerspace.py`; validated `assignment < k` and added `max_history` cap in `custertracker.py`. |

---

Archived 2026-12-06 (v0.2.0)

- **B2 / B7 / type hints (retired `ModularSpace`)**: centre distance uses `pairwise=False`; `ModularSpace` is retired (unexported, kept for the record).
- **B6**: `_init_layers()` copies each `observed_layers` entry before annotating (`layerspace.py:281`).
- **B8**: `_one_hot()` raises `ValueError` for ids `>= k`.
- **B9**: `PipelineConfig` imports in `modularspace.py` / `modularoverspace.py` are `TYPE_CHECKING`-only.
- **v0.1.3 B5 (history)**: `ClusterTracker(max_history=...)` bounds `history`.
- **Design 1**: `LayerSpace` builds a `SpaceStepSpec` and delegates to `SpaceStep.compute_loss` (no duplicated loss code); `layerspace_old.py` and `custertracking.example.py` removed.
- **Design 2**: centre repulsion unplugged from `SpaceStep`/`LayerSpace`/config/presets (retired primitive), so the `loss_centers` asymmetry is gone.
- **Design 3**: `modular_space_spatial_radius` in `LayerSpaceConfig`; `space_epochs` drives the cosine LR schedule.
- **Design 4**: `custertracker.py` typo kept on purpose (AGENTS.md); docstring now points to `examples/modularspace/example_custertracker.py`.
- **Design 7**: `torch.compile` wrappers skip CPU calls by default; cache dirs documented in AGENTS.md.

---

Archived 2026-12-07

- **T1 / v0.1.3 B5 (matching rule, merge weights)** and **T2 (`ModularOverSpace` seeds, unused `observed_layers`)**: `custertracker.py` and `modularoverspace.py` removed. `cluster_identity.py` matches by strict majorities on both sides (unique, size-independent); merges are weighted by old cluster sizes by design (the whole mass of a cluster votes, `docs/modularspace/cluster_identity_tracking.md`); positions moved to `ModelSpace` (one space, one seed).
