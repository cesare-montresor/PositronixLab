# `modelprobe` & `ActivationCache` Review Issues

> **Status (2026-12-02):** All 5 issues below have been resolved and covered by regression tests.

Issues identified while reviewing `positronixlab.modelprobe`, `ActivationCache.build()`, and downstream integration with `AtlasCompose`.

---

## 1. `ActivationCache.build()` silently ignores `ActivationBus` callback errors

- **Files:**
  - `positronixlab/modularobserver/activation_cache.py` (`build`, lines 220–248)
  - `positronixlab/modelprobe/bus.py` (`_dispatch_callbacks`, lines 395–401)
- **Problem:** `ActivationBus._dispatch_callbacks()` catches any exception raised inside `_on_activation` (e.g., inside `activations_to_scores()` or a CUDA/CPU OOM), logs it, and increments `self._errors` without re-raising. In `ActivationCache.build()`, `probe.stats().errors` is never checked after `probe.observe(flush_on_exit=True)` exits. If some batches fail while others succeed, `ActivationCache.build()` will silently concatenate the partial chunks and atomically persist a truncated/corrupted cache to disk.
- **Proposed fix:**
  1. In `ActivationCache.build()`, check `stats = probe.stats()` after `probe.observe(...)` exits and raise `RuntimeError` if `stats.errors > 0` (or `stats.dropped > 0`).
  2. Optionally store the first/last callback exception on `ActivationBus` (or add a `raise_on_error` / `last_error` helper) so `flush()` or callers can surface the original traceback instead of only a count.

---

## 2. `AsyncHookTap` fallback does not clone outputs on in-place consumers when `probe.map()` was not called

- **Files:**
  - `positronixlab/modelprobe/taps.py` (`AsyncHookTap.attach`, line 367; `FXTap.attach`, line 572)
  - `positronixlab/modelprobe/probe.py` (`ModelProbe.wrap`, lines 234–252)
  - `positronixlab/modularobserver/activation_cache.py` (`build`, lines 220–232)
- **Problem:** `FXTap` statically inspects `fx_node.users` via `_fx_node_has_inplace_user()` and inserts `.clone()` even when `probe.map(sample_input)` was not called. However, if `torch.fx.symbolic_trace` fails and `ModelProbe` falls back to `AsyncHookTap` (silently when `warn_on_fallback=False`, as in `ActivationCache.build()`), `AsyncHookTap` only checks `self.clone_always or node.has_inplace_consumer`. Because `probe.map(sample_input)` was never run, `node.has_inplace_consumer` is `False` for every node, and `clone_always` defaults to `False` (and is not exposed on `ModelProbe`). Any dynamic model with `nn.ReLU(inplace=True)` or trailing-`_` ops after a tapped layer will therefore risk capturing mutated/post-activation tensors without cloning.
- **Proposed fix:**
  - Track whether `ModelTopology` has been dynamically traced (e.g., `self.topology.has_dynamic_trace: bool`).
  - When attaching `AsyncHookTap` without a dynamic trace, default `clone_always=True` (or expose `clone_on_untraced_hook: bool = True` on `ModelProbe`) so fallback to `async_hook` remains as safe as `mode="fx"`.

---

## 3. `return_activations=True` breaks on `FXTap` → `AsyncHookTap` fallback (and in `mode="async_hook"`)

- **Files:**
  - `positronixlab/modelprobe/probe.py` (`ModelProbe.wrap`, lines 195–252; `ModelProbe.observe`, lines 254–275)
  - `positronixlab/modelprobe/taps.py` (`AsyncHookTap`, lines 334–410)
- **Problem:** `probe.wrap(return_activations=True)` / `probe.observe(return_activations=True)` returns `(main_out, activations_dict)` when `active_mode == "fx"`. If FX tracing fails and falls back to `AsyncHookTap` (or if `mode="async_hook"` is requested directly), `return_activations` is ignored and `callable_model(*args)` returns only `main_out`. Callers unpacking `out, acts = probed_model(x)` will crash with `ValueError`/`TypeError`.
- **Proposed fix:**
  - Either wrap `model` in a lightweight `_AsyncReturnWrapper(nn.Module)` when `return_activations=True` in `AsyncHookTap` so both `"fx"` and `"async_hook"` honor the same `(main_out, activations_dict)` contract, **or** raise a `ValueError` immediately if `return_activations=True` is combined with `mode="async_hook"` / `fallback_to_async_hook=True`.

---

## 4. `AtlasDiscoverer._collect_mean_unit_energy()` and `fit_atlas()` still use manual forward hooks

- **File:** `positronixlab/tasks/atlas_discoverer.py` (`fit_atlas`, lines 194–241; `_collect_mean_unit_energy`, lines 307–362; `attribute_from_clusters`, lines 522–547)
- **Problem:** `AtlasDiscoverer` still registers and tears down raw `register_forward_hook`s on every call to `_collect_mean_unit_energy()` (once per subtask + once for `reference_dataloader` on every trial in downstream pipelines such as `AtlasCompose`'s `AtlasMaskEvalPlugin`). This duplicates hook boilerplate, prevents FX side-tap fusion, and prevents reusing a single wrapped model across subtask passes.
- **Proposed fix:**
  - Migrate `_collect_mean_unit_energy()` and `fit_atlas()` onto `ModelProbe(mode="fx", pre_reduce="2d", backpressure=UnboundedPolicy(), fallback_to_async_hook=True, warn_on_fallback=False)`.
  - In `attribute_from_clusters()` and `discover_subtasks()`, create and wrap one `ModelProbe` per model and reuse it across `reference_dataloader` and all `subtask_dataloaders`.

---

## 5. `LayerFilter.leaf_only=True` can silently exclude explicit `target_layers`

- **Files:**
  - `positronixlab/modelprobe/topology.py` (`LayerFilter.matches`, lines 237–253)
  - `positronixlab/modelprobe/probe.py` (`ModelProbe.__init__`, lines 55–106)
- **Problem:** `LayerFilter.matches()` checks `self.leaf_only` *before* `self.target_layers`, and `ModelProbe.__init__()` exposes `target_layers` and `learnable_only` but not `leaf_only`. As a result, passing `ModelProbe(model, target_layers=...)` can silently drop a named target module if it happens to have child submodules (e.g., a wrapped/normed block), forcing callers like `ActivationCache.build()` to construct `LayerFilter(target_layers=..., learnable_only=False, leaf_only=False)` manually.
- **Proposed fix:**
  - Either expose `leaf_only: bool = True` on `ModelProbe.__init__()`, or make explicit `target_layers` take precedence over `leaf_only` in `LayerFilter.matches()`.
