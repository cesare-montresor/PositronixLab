# `positronixlab.modularobserver` — Solved Issues Archive

> **Archived:** 2026-11-27 (`v0.1.3` / `5740a0c` + working tree).
> **Active open issues:** See [modularobserver_analysis.md](file:///home/cesare/Projects/PositronixLab/reports/modularobserver_analysis.md).

---

## Resolved Bugs & Improvements

| ID | Summary | Resolution Evidence |
| :--- | :--- | :--- |
| **#1 / v0.1.3 A5** | Late-binding closure bug in `on_grad_weights` (`ModularObserver` & `LayerObserver`) | Fixed default-arg capture in `modularobserver.py:145` (`m=module_ref, p=param`) and `layerobserver.py:47` (`p=param`). *(Note: `test_modular_observer_on_grad_weights_closure_bug` still xfails only due to a test-callback tuple return bug.)* |
| **#2 / v0.1.3 A5** | `LayerObserver.on_grad_weights(None)` crashed & leaked handles | Tracks `_weight_grad_handles` and handles `callback is None` (`layerobserver.py:36, 39-48`); passing tests `test_modularobserver.py:530, 554`. |
| **#3 (ModularObserver)** | Re-registering callbacks leaked old hook handles | `ModularObserver.on_*` (`modularobserver.py:139-181`) removes old handles before overwriting; stale xfail removed. *(Still open in `LayerObserver.on_{pre_forward,forward,backward}_layer`.)* |
| **#4** | `ModularObserver.clear()` leaked pre-forward hooks | `modularobserver.py:189` now calls `self.on_pre_forward_layer(None)`; stale xfail removed. |
| **#6** | `ModelMapper.map()` crashed on standard `nn.Module` lacking `.device` | Falls back to `next(model.parameters(), None)` → CPU (`modelmapper.py:360-363`); stale xfail removed. |
| **#8 (`nn.Identity`)** | `nn.Identity` misclassified as linear layer | Fixed via `spacemath/common.py:64-65, 78-79` (`test_modularobserver.py:393`). *(`nn.Bilinear` still open.)* |
| **#14 (partial)** | Unused heavyweight imports (`graphviz`, `pymoo`, `ModelEdge`, `is_conv`, `spacemath`) | Removed; archived `layerobserver_old.py` deleted. *(Top-level `PipelineConfig` import still open.)* |
| **Design** | Linear-only `_is_observable_layer` & empty `__init__.py` | `ModularObserver.__init__` generalized with `observable_types`, `target_layers`, `exclude_patterns` (`modularobserver.py:25-45, 64-82`); `__init__.py` populated (`__init__.py:1-41`) with lazy `ModularObserver` export. |
| **Cleanup (2026-11-27)** | Dead `module_ref` (`F841`), missing `TRACE_ALWAYS` export, broken test callback in `test_modular_observer_on_grad_weights_closure_bug` | Removed unused `module_ref` (`modularobserver.py:97`); exported `TRACE_ALWAYS` in `__init__.py`; fixed test callback and removed stale `xfail` (`test_modularobserver.py:443`). |
| **#5 (P1, 2026-11-27)** | `ModelMapper` float `trace_samples` (probabilistic tracing) was never sampled and was decremented to `0` | Added probabilistic `random.random() >= self.trace_budget` check in `trace_context()` and guarded budget decrement to `int` only (`modelmapper.py`); xfail removed and passing. |
| **#7 (P1, 2026-11-27)** | `ModularObserver.map()` returned `None` instead of the mapped graph | Added `return self.graph()` and updated return type annotation (`modularobserver.py`); xfail removed and passing. |
| **#9 (P1, 2026-11-27)** | `ModelNode.to_dict()` crashed when `activation_fn` lacked `__name__` | Used `getattr(self.activation_fn, '__name__', type(self.activation_fn).__name__)` (`modelmapper.py`); xfail removed and passing. |
| **#10 (P1, 2026-11-27)** | `_MapperInterceptor.target_ops` omitted `F.leaky_relu`, `F.elu`, `F.selu`, `F.prelu`, `F.mish`, `F.hardswish`, `F.hardsigmoid` | Added all 7 activation ops to `target_ops` (`modelmapper.py`); xfail removed and passing. |
| **#13 (P1, 2026-11-27)** | `extract_layer_io_metrics()` missed `nn.GroupNorm` (`num_channels`) | Added `elif hasattr(module, 'num_channels'):` branch (`modelmapper.py`); xfail removed and passing. |
| **#3 (`LayerObserver`, 2026-11-30)** | `LayerObserver.on_{pre_forward,forward,backward}_layer` leaked handles on re-registration | Removed existing handle before registering new hook (`layerobserver.py:52-71`). |


---

## Archived 2026-12-06 (v0.2.0)

All remaining items (#3, #11–#12, B6, #14, #15, #16, layer-type coverage, hygiene, execution-order edges) concerned `ModelMapper` / `ModularObserver` / `LayerObserver`, which were **removed** in v0.2.0 (graph tracing lives in `modelprobe.ModelTopology`, true tensor-ID DAG). Last open list, for the record:

## 1. Open Bugs & Defects

### Medium Severity

1. **`LayerObserver.on_{pre_forward,forward,backward}_layer` leaks handles on re-registration (#3 remaining)**
   - **Location:** `layerobserver.py:55, 62, 69`
   - **Details:** Overwrites `self.<kind>_layer_hook` without calling `.remove()` on the existing handle first.

2. **Dynamic tracing never updates node depths & re-mapping never prunes removed layers (#11–#12)**
   - **Location:** `modelmapper.py:345, 378-381, 393, 441-458`; `modularobserver.py:91-100`
   - **Details:** Static depths are never overwritten during dynamic tracing, and `self._has_run_static = True` is irreversible so re-mapping a mutated/new model accumulates stale nodes/edges.

3. **Shared-module collisions in `nodes_by_layer` (v0.1.3 B6)**
   - **Location:** `modularobserver.py:91-101`
   - **Details:** Keying `self.nodes_by_layer[node.module_ref] = node` overwrites earlier nodes when a module is reused across multiple graph positions.

4. **Top-level `PipelineConfig` import couples `ModularObserver` to `parallelazy` (#14 remaining)**
   - **Location:** `modularobserver.py:8`
   - **Details:** `from positronixlab.pipeline import PipelineConfig` is only used as a type hint for unused `self.config`; move under `if TYPE_CHECKING:`.

### Low Severity & Hygiene

5. **Cytoscape label emits blank `activation_fn: ` line (#15):** `modelmapper.py:113, 200-202`.
6. **Redundant `__hash__`/`__eq__` on frozen dataclass `ModelEdge` (#16):** `modelmapper.py:133-142`.
7. **Additional layer types in `extract_layer_io_metrics`:** `ConvTranspose3d`, `BatchNorm3d`, `InstanceNorm*`, `LazyLinear`, `Bilinear` are unhandled.
8. **Minor hygiene:** one-line `if` (`E701`) at `modularobserver.py:88`; unused `forward_weights_hook`/`backward_weights_hook` attributes in `layerobserver.py:34-35`; orphaned `LayerObserver` & stale `ModularObserver` docstrings; coupling to legacy `spacemath.LayerType`.

---

## 2. Open Design Notes

- **Execution-order edge wiring vs true dataflow DAG (`modelmapper.py:486-498`):** Consecutive pre-hook wiring creates phantom edges across parallel branches and misses residual skip connections; tensor-ID tracking would yield a true DAG.
