# `positronixlab/modularui` — Solved Issues Archive

> **Archived:** 2026-11-27.
> **Active open issues:** See [open/modularui_analysis.md](file:///home/cesare/Projects/PositronixLab/reports/open/modularui_analysis.md).

---

## Resolved Bugs & Improvements

| ID | Summary | Resolution Evidence |
| :--- | :--- | :--- |
| **Exports** | Empty `modularui/__init__.py` | Populated with PEP 562 lazy exports (`modularui/__init__.py`). |
| **#1 (P1, 2026-11-27)** | Broken relative `themes/*.css` paths in `external_stylesheets` | Cleared `HomeLayout.css = []` (`layouts.py:42`) so Dash serves `assets/` cleanly without 404s; xfail removed and passing. |
| **#2 (P1, 2026-11-27)** | `LayerBoardDisplay._filtered_layer_ids([])` returned all layers instead of `[]` | Changed `if not visible_layers:` to `if visible_layers is None:` (`plots.py:246`); xfail removed and passing. |
| **#11 (P1, 2026-11-27)** | `_position_offset_locked` assumed contiguous `+1` indices, misaligning cluster lookup on gaps | Tracked per-step absolute indices in `_position_indices` deque and used exact lookup in `get_cluster_for_index` (`modularui.py`); xfail removed and passing. |
| **#13 (P1, 2026-11-27)** | `HomeLayout._format_epoch()` crashed on scalar `int` and treated `0` as missing | Handled `None`, 2-tuples, and scalar values cleanly (`layouts.py:106-113`); xfail removed and passing. |
| **#14 (P1, 2026-11-27)** | `ModularUI.add_point()` raised `TypeError` on `None` / non-numeric scalar | Guarded `value is None` and caught `(TypeError, ValueError)` on float conversion (`modularui.py:264-275`); xfail removed and passing. |
| **#16 (P1, 2026-11-27)** | `VarsDisplay.render()` crashed on nested dicts with mixed key types | Sorted with `key=lambda kv: str(kv[0])` (`components.py:67-72`); xfail removed and passing. |
| **Defensive copy (P1, 2026-11-27)** | `ModularUI.get_model_graph()` returned internal mutable dict reference | Returned `copy.deepcopy(self.model_graph)` (`modularui.py:239`); xfail removed and passing. |
| **#19 (P1, 2026-11-27)** | `DashboardLayout.render()` silently dropped `top_panels[3:]` | Dynamically expanded grid columns/areas to render all `top_panels` (`docks.py:113-143`); xfail removed and passing. |
| **#3 / #18 (2026-11-30)** | `_update_panel_state` mutated `self.default_state` in-place, skipped `n_clicks` guard, and allowed `collapsed=True` + `maximized=True` | Deep-copied state, guarded falsy `ALL` clicks, and enforced mutual exclusion (`layouts.py:126-144`). |
| **#4 (2026-11-30)** | `get_observed_layer_ids` / `get_observed_layer_info` iterated outside `locks.observed_layers` | Performed copy/lookup inside `with self.locks.observed_layers:` (`modularui.py:436-451`). |
| **#6 / #10 / #12 (2026-11-30)** | Stale centroids/colors on backward scrub; 4 non-atomic position lock reads; `None` slider / non-2D shape crashes | Added atomic `ModularUI.get_position_frame()`, cleared centroids/colors when `cluster_snapshot is None`, and validated slider/`points`/`stats` shapes (`modularui.py`, `plots.py`). |
| **#8 (2026-11-30)** | `examples/modularui/example_ui.py` called 4 removed `ModularUI` methods | Updated to `set_var`, `add_position_step`, `add_spaceloss_point`, and `add_training_point`. |
| **#9 (2026-11-30)** | `_render_vars` never cleared stale vars after `ui.reset()` | Always renders `self.vars.render(snapshot)` (`layouts.py:177-180`). |
| **#14 (`add_spaceloss_point`, 2026-11-30)** | Dict of CUDA `torch.Tensor`s crashed `np.asarray` | Iterates `values.items()` directly into `add_point` (`modularui.py:293-298`). |
| **#17 (2026-11-30)** | `ModularUI.stop()` did not close server socket or clear `server`/`server_thread` | Calls `server.server_close()` and resets both attributes to `None` (`modularui.py:161-169`). |

---

Archived 2026-12-06 (v0.2.0)

- **E5 (v0.1.3)**: `modularui/__init__.py` lazy exports raise `ImportError` with `pip install 'positronixlab[ui]'`.
- **Dead code**: `UILocks.spaceloss`, `ModularUI.reloader`, `DashboardLayout.all_panels`, `PLOTS_SPACELOSS_KEYS`, unused imports/loggers removed; `docks.py` docstring no longer points to `assets/dashboard.css`.
- **Defensive copies**: observed-layer accessors copy under the lock; position frames read atomically (`get_position_frame`).
- **`get_training_groups`**: merges live series with the `metrics_history` fallback without truncation.
