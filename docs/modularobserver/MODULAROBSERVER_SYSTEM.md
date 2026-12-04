# PositronixLab ModularObserver System

`positronixlab.modularobserver` maps PyTorch `nn.Module` hierarchies into a serializable topology graph (nodes, edges, I/O unit metrics, and discovered functional activations) and manages forward, pre-forward, backward, and parameter-gradient hooks on observable layers.

It sits between a PyTorch model and downstream consumers such as `ModularSpace` / `LayerSpace` (activation harvesting), `ModularUI` (Dash Cytoscape visualization), and `tasks/compositionality` (post-hoc atlas evaluation).

---

## Architecture

```
                         PyTorch nn.Module
                                 │
          ┌──────────────────────┴──────────────────────┐
          │ Static walk (named_modules)                 │ Dynamic trace (forward pre-hooks
          │ one-time leaf discovery                     │ + TorchFunctionMode interceptor)
          ▼                                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                          ModelMapper                            │
│  • extract_layer_io_metrics(module) -> in/out units, param_ids  │
│  • _MapperInterceptor (TorchFunctionMode) -> F.relu, F.softmax… │
│  • trace_budget: 0 | N | TRACE_ALWAYS (-1) | float              │
└───────────────────────────────┬─────────────────────────────────┘
                                │ populates & updates
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                           ModelGraph                            │
│  • nodes: Dict[str, ModelNode]                                  │
│  • edges: Set[ModelEdge]  (self-loops rejected)                 │
└──────────────┬────────────────────────────────┬─────────────────┘
               │                                │ on_graph_changed
               ▼                                ▼
┌──────────────────────────┐     ┌────────────────────────────────┐
│      GraphFormatter      │     │        ModularObserver         │
│  • to_cytoscape(graph)   │     │  • filters observable layers   │
│  • to_dict(graph)        │     │    (target_layers / types /    │
│  • nodes_dict/nodes_list │     │     default learnable linear)  │
│  • edges_list/edges_dict │     │  • on_pre_forward_layer(cb)    │
└──────────────────────────┘     │  • on_forward_layer(cb)        │
                                 │  • on_backward_layer(cb)       │
                                 │  • on_grad_weights(cb)         │
                                 │  • clear()                     │
                                 └────────────────────────────────┘
```

### Two-Tier Layer Filtering

`ModularObserver` separates **graph visibility** from **hook observation**:

1. **Graph suitability (`_is_suitable_layer`)**: Passed to `ModelMapper.is_suitable_layer`. Accepts any module whose name is in `target_layers`, whose type matches `observable_types`, or for which `spacemath.common.is_layer(module)` is `True` (`torch.nn.modules.{linear,conv,rnn,transformer}`). Every matching leaf module becomes a `ModelNode` in `observer.graph()`.
2. **Hook observability (`_is_observable_layer`)**: Filters graph nodes synced into `nodes_list` / `nodes_by_name` / `nodes_by_layer`. Rejects zero-parameter modules and names containing any substring in `exclude_patterns`, then matches `target_layers` (if provided), else `observable_types` (if provided), else falls back to `is_linear(module)`. Only observable layers receive hooks from `on_*` methods.

---

## Module Layout

| File | Contents | Status |
| :--- | :--- | :--- |
| `positronixlab/modularobserver/__init__.py` | Eager exports (`ModelMapper`, `ModelGraph`, `ModelNode`, `ModelEdge`, `GraphFormatter`, `TRACE_ALWAYS`, `extract_layer_io_metrics`, `LayerObserver`) and PEP 562 lazy exports (`ModularObserver`, `ActivationCache`, `infer_layer_info`, `reduce_activation_2d`) | Active |
| `positronixlab/modularobserver/modelmapper.py` | `TRACE_ALWAYS`, `extract_layer_io_metrics`, `ModelNode`, `ModelEdge`, `ModelGraph`, `GraphFormatter`, `_MapperInterceptor`, `ModelMapper` | Active |
| `positronixlab/modularobserver/modularobserver.py` | `ModularObserver` and callback type aliases (`PreForwardCallback`, `ForwardCallback`, `WeightCallback`) | Active |
| `positronixlab/modularobserver/activation_cache.py` | `CACHE_FORMAT_VERSION`, `reduce_activation_2d`, `infer_layer_info`, `ActivationCache` (content-addressed disk cache for frozen-model activations and scores; no `parallelazy` dep; depends on `modelprobe` and `spacemath.scoring`, plus `baselines`/`tasks` imported lazily inside `build()`) | Active |
| `positronixlab/modularobserver/layerobserver.py` | `LayerObserver` standalone per-layer hook wrapper (not currently wired into `ModularObserver`) | Standalone |

---

## API Reference

### `modelmapper.py`

#### `TRACE_ALWAYS = -1`
Sentinel budget value instructing `ModelMapper` to trace every forward pass without decrementing the budget.

#### `extract_layer_io_metrics(module: nn.Module) -> Dict[str, Any]`
Inspects a single module (non-recursive `parameters(recurse=False)`) and returns:
```python
{
    "in_units": Optional[int],
    "out_units": Optional[int],
    "unit_type": str,       # 'neurons' | 'feature_maps' | 'embeddings' | 'hidden_states' |
                            # 'attention_dim' | 'normalized_channels' | 'normalized_features' | 'unknown'
    "param_ids": Set[int],  # id(p) for direct trainable parameters
}
```
Recognized module families: `nn.Linear`, `nn.Conv{1,2,3}d`, `nn.ConvTranspose{1,2}d`, `nn.Embedding`, `nn.RNNBase`/`RNN`/`LSTM`/`GRU`, `nn.MultiheadAttention`, `nn.BatchNorm{1,2}d`, `nn.LayerNorm`, `nn.GroupNorm`.

#### `ModelNode` (dataclass)
Represents one mapped leaf module:
- Structural fields: `name`, `class_name`, `module_ref`, `layer_type` (`LayerType.get_layer_type(module)`), `param_ids`, `in_units`, `out_units`, `unit_type`.
- Discovery fields: `activation_fn: Optional[Callable]`, `depth: Optional[int]`.
- `update_from(new: ModelNode) -> bool`: Merges structural changes in place without clobbering previously discovered `activation_fn` / `depth` when `new` has `None`. Returns `True` if any field changed.
- `to_dict() -> Dict[str, Any]`: JSON-friendly dictionary with stringified `module_ref` and `activation_fn.__name__`, and `param_ids` as `list[int]`.

#### `ModelEdge` (frozen dataclass)
Directed edge `(source: str, target: str)` with `name` property (`"{source}-{target}"`) and `to_dict() -> {'source': ..., 'target': ...}`.

#### `ModelGraph`
Container holding `nodes: Dict[str, ModelNode]` and `edges: Set[ModelEdge]`.
- `add_node(node: ModelNode) -> bool`: Inserts or updates in place; returns `True` if new or modified.
- `add_edge(source: str, target: str) -> bool`: Inserts directed edge; rejects self-loops (`source == target`) and duplicates.

#### `GraphFormatter`
Stateless serializer classmethods over `ModelGraph`:
- `to_cytoscape(graph) -> {'elements': [...]}`: Dash Cytoscape payload combining `node_to_cytoscape` and `edge_to_cytoscape`.
- `node_to_cytoscape(node) -> {'data': ..., 'classes': 'node-<classname> node-module'}`: Adds multiline `data['label']`.
- `edge_to_cytoscape(edge) -> {'data': {'source': ..., 'target': ...}}`.
- `to_dict(graph) -> {'nodes': Dict[str, dict], 'edges': List[dict]}`.
- `nodes_dict(graph)`, `nodes_list(graph)`, `edges_list(graph)`, `edges_dict(graph)`.

#### `ModelMapper`
```python
ModelMapper(
    model: nn.Module,
    trace_samples: Union[int, float] = 0,
    is_suitable_layer: Optional[Callable[[nn.Module, str], bool]] = None,
    on_graph_changed: Optional[Callable[['ModelMapper'], None]] = None,
)
```
- `map(model, data=None, trace_samples=None) -> ModelGraph`: Runs one-time static mapping, then (if `data` is provided and `trace_budget != 0`) runs a `torch.no_grad()` traced forward pass in `eval()` mode (restoring prior `training` flag afterward).
- `trace_context()`: Context manager for tracing an externally driven forward pass (attaches temporary forward pre-hooks and `_MapperInterceptor`, cleans them up on exit, decrements integer `trace_budget`, and fires `on_graph_changed` if the graph mutated).
- `nodes() -> Dict[str, Dict[str, Any]]` and `edges() -> List[Dict[str, Any]]`: Convenience delegators to `GraphFormatter`.

---

### `modularobserver.py`

#### `ModularObserver`
```python
ModularObserver(
    config: PipelineConfig,
    model: nn.Module,
    device: torch.device = None,
    observable_types: tuple[type[nn.Module], ...] | None = None,
    target_layers: List[str] | None = None,
    exclude_patterns: tuple[str, ...] = (),
)
```
When `device` is omitted, `ModularObserver` infers it from `model.device`, then `next(model.parameters()).device`, falling back to `torch.device("cpu")`.

- `map(dummy_data: torch.Tensor = None, trace_samples: int = 1)`: Delegates to `self.mapper.map(self.model, dummy_data, trace_samples=trace_samples)` and triggers `_on_graph_discovered` -> `_sync_observers_with_mapper`.
- `graph() -> ModelGraph`: Returns `self.mapper.graph`.
- `layer_names() -> List[str]`: Names of observable layers.
- `by_name(name: str) -> Optional[ModelNode]` / `by_layer(layer: nn.Module) -> Optional[ModelNode]`: Look up an observable `ModelNode`.
- `on_graph_update(callback)`: Registers a callback invoked with `ModelGraph` whenever `ModelMapper` reports a graph change.
- `on_pre_forward_layer(callback=None)`: Registers or removes (`callback=None`) `register_forward_pre_hook` on every observable layer (automatically removes any existing handles before re-registering).
- `on_forward_layer(callback=None)`: Registers or removes `register_forward_hook` on every observable layer (removes prior handles first).
- `on_backward_layer(callback=None)`: Registers or removes `register_full_backward_hook` on every observable layer (removes prior handles first).
- `on_grad_weights(callback=None)`: Registers or removes `Tensor.register_hook` on parameters of observable layers (removes prior handles first; captures `(module_ref, param)` via default arguments).
- `clear()`: Removes pre-forward, forward, backward, and weight-grad hooks and clears internal node registries.

---

### `activation_cache.py`

Content-addressed disk cache for frozen-model layer activations or `[-1, 1]` unit scores, lazily exported from `positronixlab.modularobserver` with zero `parallelazy` dependency. Imports `positronixlab.modelprobe` and `positronixlab.spacemath.scoring` at module level; `positronixlab.baselines.base` / `positronixlab.tasks.discoverer` are imported inside `build()` to avoid a circular import (`tasks.atlas_discoverer` imports this module).

- **`CACHE_FORMAT_VERSION = 3`**: Format version validated on `try_load()`.
- **`reduce_activation_2d(act: torch.Tensor, module: nn.Module | None = None) -> torch.Tensor`**: Reduces layer activations to 2D `(B, U)` (pass-through for 2D; spatial mean for `_ConvNd` / 4D; sequence mean over `dim=1` for 3D; flatten otherwise).
- **`infer_layer_info(name: str, module: nn.Module) -> dict[str, Any]`**: Builds an `observed_layers` metadata dict (`name`, `out_units`, `layer_type`, `activation_type=None`) compatible with `LayerSpace`.
- **`ActivationCache`**:
  ```python
  ActivationCache(
      cache_dir: str | Path,
      *,
      cache_mode: Literal["activations", "scores"] = "activations",
      cache_dtype: Literal["float16", "float32"] = "float32",
      scoring: str = "quantile",
      active_q: float = 0.80,
      reducer: str | None = None,
      apply_activation: bool = False,
      activation_fn: nn.Module | None = None,
  )
  ```
  - `compute_cache_path(cache_root, *, signature_fields, cache_mode="activations", cache_dtype="float32", prefix="cache", scoring="quantile", active_q=0.80, reducer=None, apply_activation=False) -> Path`: Deterministic SHA-1 content-addressed directory path under `cache_root`.
  - `try_load() -> tuple[dict[str, Any], dict[str, torch.Tensor]] | None`: Loads `(metadata, tensors)` from `metadata.pt` / `tensors.pt` with `weights_only=True` if format version and `cache_mode` match.
  - `build(model, dataloader, *, device=None, target_layers=None, extra_metadata=None) -> tuple[dict[str, Any], dict[str, torch.Tensor]]`: Runs a single `eval()` + `torch.no_grad()` pass over `dataloader`, detaches/reduces (or scores) activations onto CPU, and persists atomically via PID-scoped temp files and `os.replace`. Capture uses `ModelProbe(mode="fx", fallback_to_async_hook=True, warn_on_fallback=False, backpressure=UnboundedPolicy())`; raises `RuntimeError` (chained from `probe.last_error`) if any callback errored or any frame was dropped. `target_layers=None` defaults to `baselines.base.get_maskable_layer_names(model)`.
  - `load_or_build(model_and_loader_fn, *, force_rebuild=False, device=None, target_layers=None, extra_metadata=None) -> tuple[dict[str, Any], dict[str, torch.Tensor], bool]`: Returns `(meta, tensors, cache_hit)`, invoking `model_and_loader_fn()` only on a cache miss (or when `force_rebuild=True`).

---

### `layerobserver.py`

#### `LayerObserver`
Lightweight per-layer hook wrapper initialized with `(observer, layer_id, node)` exposing `on_pre_forward_layer`, `on_forward_layer`, `on_backward_layer`, and `on_grad_weights`. Each registration method removes any previously registered handle(s) before attaching a new callback (or clearing when `callback=None`), preventing hook leaks, and `on_grad_weights` captures each parameter via default argument binding. Currently standalone (not wired into `ModularObserver`).

---

## Known Limitations & Caveats

See [`reports/open/modularobserver_analysis.md`](file:///home/cesare/Projects/PositronixLab/reports/open/modularobserver_analysis.md) for the historical audit. Remaining caveat:

1. **Execution-order edges**: Dynamic edges reflect forward-hook invocation order (`sequence[-1] -> current`), not tensor dataflow, so parallel branches produce sequential edges and skip connections are omitted.
