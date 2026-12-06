# `positronixlab/modularui` — Open Issues

> **Status (2026-12-06, v0.2.0):** `tests/modularui/` all pass. Resolved items (incl. #1–#4, #6, #8–#14, #16–#19, lazy exports with `[ui]` install hint, dead code) archived in [solved/modularui_solved.md](../solved/modularui_solved.md).

| ID | Sev. | Location | Open issue | Suggestion |
|---|---|---|---|---|
| **#5** | Med | `plots.py:182-195` (`GroupedChartsDisplay._patch`) | `_patch` and `_refresh` both fire on the poll interval; when a new trace appears before `_refresh` rebuilds the graph, `_patch` writes `patched_fig["data"][i]` for a trace index the figure does not have yet (or the wrong trace when the new name sorts earlier). | Pass the rendered trace names/count as `State` and return `no_update` on mismatch. |
| **#7** | Med | `layouts.py:148-170` (`_render_layout`) | Any panel collapse/maximize re-renders `grid-root.children`, resetting Plotly zoom, DAG selection, layer-board sliders and open `<details>`. | Toggle CSS classes/styles per panel (or clientside callbacks) instead of rebuilding the grid. |
| **#15** | Low | `components.py:160, 273-276` | `ModelDAGDisplay._last_graph_version` is server-side instance state shared by all browser tabs (and desyncs after `reset()`). | Keep the version in a per-client `dcc.Store`. |
| **D1** | Low | `components.py:84, 140-146` | `ConfigOverlay` does not inherit `Widget`; `_refresh_picker` re-emits `(options, value)` every poll even when the config did not change. | Inherit `Widget`; return `no_update` when unchanged. |
| **D2** | Low | `components.py:183, 237` | `ModelDAGDisplay.render(checked=...)` ignores `checked`; inline `width: 260px` fights the grid's `1fr` sidebar column. | Drop the argument and the fixed width. |
| **D3** | Low | `layouts.py:27, 68-69` | `_BoundWidget` wraps already-bound widgets only to adapt `render()`; unnecessary layer. | Give the widgets a no-arg `render()`. |
| **D4** | Low | `modularui.py:255, 489` | `set_position_progress` / `get_pca_progress` are not used by any widget (no progress shown while `n_steps == 0`). | Surface in `LayerBoardDisplay` or remove. |
| **D5** | Low | `assets/css/main.css:26-30`; `plots.py:60, 110, 137` | `.card-body .dash-graph { height: 100% !important; min-height: 260px }` overrides the figures' 90–120 px heights. | Scope the rule to the layer board. |
| **D6** | Low | `settings.py:15, 30` | `DBC_HELPER_CSS` loads from `cdn.jsdelivr.net` (fails offline); `PLOTS_ROW_LABEL_STYLE` unused. | Vendor the CSS under `assets/`; drop the constant. |
