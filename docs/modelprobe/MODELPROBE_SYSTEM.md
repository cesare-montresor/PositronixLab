# `positronixlab.modelprobe` — System Architecture

`positronixlab.modelprobe` is a zero-mutation observation and intervention subsystem for arbitrary PyTorch `nn.Module`s (Observer v2, coexisting alongside legacy `positronixlab.modularobserver`).

Its core design separates **topology discovery**, **zero-mutation capture/intervention taps**, and **asynchronous backpressured activation delivery** so read-only observation never stalls the model's forward pass and never pollutes `model.state_dict()` or checkpoints.

---

## 1. High-Level Architecture

```text
                      ┌─────────────────────────────────────────┐
                      │              ModelProbe                 │
                      │  mode = "fx" | "async_hook" | "blocking"│
                      └───────┬───────────────┬──────────────┬──┘
                              │               │              │
                ┌─────────────▼──┐   ┌────────▼────────┐  ┌──▼───────────────┐
                │ ModelTopology  │   │   TapBackend    │  │  ActivationBus   │
                │  (topology.py) │   │    (taps.py)    │  │     (bus.py)     │
                ├────────────────┤   ├─────────────────┤  ├──────────────────┤
                │ • LayerFilter  │   │ • FXTap (compile│  │ • LayerPort (per │
                │ • Static scan  │   │   native, zero  │  │   layer virtual  │
                │ • Tensor-ID    │   │   graph breaks) │  │   subscribers)   │
                │   dataflow DAG │   │ • AsyncHookTap  │  │ • Backpressure   │
                │ • In-place op  │   │   (O(1) eager)  │  │   (Unbounded /   │
                │   detection    │   │ • BlockingHook  │  │   Bounded /      │
                │ • GraphFormat  │   │   Tap (mutating)│  │   ExternalPacing)│
                └────────────────┘   └─────────────────┘  │ • Side CUDA      │
                                                          │   Stream + D2H   │
                                                          └──────────────────┘
```

---

## 2. Package Modules

### 2.1 `topology.py` — Pure Model Introspection & Dataflow DAG
- **`LayerFilter`**: Single unified layer-selection predicate (`target_layers`, `observable_types`, `exclude_patterns`, `learnable_only`, `leaf_only`, `predicate`). Precedence: `exclude_patterns` always applies first; a `predicate` then overrides every other field; otherwise `target_layers` (if set) short-circuits `leaf_only`, `learnable_only`, and `observable_types`.
- **`extract_layer_metrics(module)`**: Unified I/O & unit extractor covering `Linear`, `Bilinear`, `LazyLinear`, `Conv{1,2,3}d`, `ConvTranspose{1,2,3}d`, `Embedding`, `RNN`/`LSTM`/`GRU`, `MultiheadAttention`, `BatchNorm{1,2,3}d`, `InstanceNorm{1,2,3}d`, `GroupNorm`, `LayerNorm`, and HuggingFace `Conv1D`.
- **`ProbeNode` / `ProbeEdge` / `ProbeGraph`**:
  - `ProbeGraph.prune_except()` cleanly removes stale nodes/edges when remapping a mutated or swapped model.
  - `ProbeGraph.nodes_for_module(module)` supports shared/tied modules without key collisions.
  - `ProbeGraph.compute_topological_depths()` assigns 0-indexed longest-path DAG depths.
- **`ModelTopology`**:
  - `scan_static()`: Walks `named_modules()` without executing a forward pass.
  - `map(model, sample_input)` / `trace_context()`: Runs a single `eval()` + `torch.no_grad()` forward pass under `_DataflowInterceptor` (`TorchFunctionMode`), propagating producer tensor identities (`id(tensor)`) across intermediate ops. This yields a **true dataflow DAG** (accurately capturing residual skips and parallel branches with zero phantom sequential edges), attributes functional activations (`F.relu`, `F.gelu`, etc.) by lineage, and sets `node.has_inplace_consumer = True` whenever an in-place op (`inplace=True` or trailing `_`) immediately consumes a layer's output.
- **`GraphFormatter`**: Stateless exporters (`to_dict`, `to_cytoscape`, `nodes_dict`, `nodes_list`, `edges_list`, `edges_dict`).

### 2.2 `bus.py` — `ActivationBus`, `LayerPort`, & Backpressure
- **`ActivationFrame`**: Immutable payload `(layer_name, tensor, step, event)`.
- **`LayerPort`**: Virtual per-layer subscription endpoint (`on_activation`, `add_callback`, `remove_callback`, `clear`) living inside `ActivationBus` rather than on `nn.Module`.
- **`BackpressurePolicy`**:
  - `UnboundedPolicy()`: Never drops, never blocks producer.
  - `BoundedPolicy(max_queue=64, overflow="drop_oldest" | "drop_newest" | "block")`: Fixed-capacity queue with explicit overflow semantics.
  - `ExternalPacingPolicy(high_watermark=64, low_watermark=16)`: Never stalls mid-forward; caller controls pacing at batch boundaries via `probe.pace()`.
- **`ActivationBus`**:
  - Optional background daemon worker (`async_drain=True`) backed by a `threading.Condition` + `collections.deque`.
  - On CUDA (`use_side_stream=True`), drains frames inside a dedicated `torch.cuda.Stream` using `stream.wait_event(frame.event)` (GPU-side synchronization only, zero CPU stall).
  - Optional `transfer_to_cpu=True` stages GPU tensors through a reusable pinned-memory buffer pool (`pin_memory=True`, `non_blocking=True`).
  - Exposes `flush()`, `pace()`, `pause()`, `resume()`, `stats() -> BusStats`, and context-manager cleanup (`close()`).
  - **Error surfacing:** subscriber callback exceptions are logged, counted, and swallowed so the drain worker keeps running; the latest one is exposed as `bus.last_error` / `probe.last_error`. Pass `flush(..., raise_on_error=True)` (or `probe.observe(raise_on_error=True)`, which flushes on exit) to raise a `RuntimeError` chained from `last_error`.

### 2.3 `taps.py` — Zero-Mutation Capture & Intervention Backends
All backends implement `TapBackend` (`attach(model, nodes) -> nn.Module`, `detach()`, `pause()`, `resume()`):

| Backend | Mode | Blocks Forward? | `torch.compile` Friendly? | Mutates `model.state_dict()`? |
| :--- | :--- | :--- | :--- | :--- |
| **`FXTap` / `FXTapWrapper`** | Read-only (`"fx"`) | **No** (single CUDA event post-forward + side stream) | **Yes** (zero graph breaks; `compile=True` compiles only the pure FX graph) | **No** (external `GraphModule` sharing parameter references) |
| **`AsyncHookTap`** | Read-only (`"async_hook"`) | **No** (O(1) detach + event + `record_stream` + queue push; plus a per-layer `clone()` in the untraced default, see invariant 2) | No (eager PyTorch, works on any dynamic control flow) | **No** (removable hooks only) |
| **`BlockingHookTap`** | Intervention (`"blocking"`) | **Yes** (synchronous by design) | No | **No** (removable hooks only) |

#### Key Safety Invariants
1. **Serialization immunity:** Original `model` is never mutated. Always save/load `model.state_dict()` or `model` (after `detach()` in hook modes), never `FXTapWrapper`. Note that with `return_activations=True` in `async_hook` mode, `wrap()` also returns a wrapper (`_AsyncReturnWrapper`), not `model` itself.
2. **In-place op protection:** `FXTap` statically inspects `fx_node.users` for `inplace=True` / trailing-`_` ops (even without `probe.map(sample_input)`), and `AsyncHookTap` uses `node.has_inplace_consumer` from `ModelTopology.map(sample_input)`, cloning tapped tensors before storage is mutated. Without a dynamic trace (`topology.has_dynamic_trace` is False, i.e. `probe.map()` was not called), `ModelProbe(clone_on_untraced_hook=True)` (default) conservatively passes `clone_always=True` to `AsyncHookTap`, so **every** tapped activation is cloned; call `map()` or set `clone_on_untraced_hook=False` to avoid the copies.
3. **CUDA allocator safety:** Both `FXTapWrapper` and `AsyncHookTap` call `act.record_stream(bus.stream)` so PyTorch's caching allocator never reuses activation memory while the side stream is still reading it.
4. **Domain-agnostic `tap_transform` hook:** Callers can plug any custom pure PyTorch transform (`Callable[[Tensor], Tensor]`, `dict[str, Callable]`, or `@per_node_transform` factory) directly onto the forked FX tap branch (fused by `torch.compile`) or into `AsyncHookTap`, keeping `modelprobe` completely decoupled from downstream scoring/caching logic. A module-aware 2D reducer factory (`make_2d_reducer`, handling `Conv1d` `(B, C, L)` vs `(B, T, D)`) is provided out of the box for `tap_transform=make_2d_reducer`.

### 2.4 `probe.py` — `ModelProbe` Facade
Composes `ModelTopology`, `TapBackend`, and `ActivationBus` behind one cohesive API:
- Automatically falls back from `mode="fx"` to `mode="async_hook"` (with a `RuntimeWarning`) if `torch.fx.symbolic_trace` encounters data-dependent control flow (configurable via `fallback_to_async_hook`; silence the warning with `warn_on_fallback=False`).
- Rejects blocking intervention registration (`on_pre_forward`, `on_forward`, `on_backward`, `on_weight_grad`) unless `mode="blocking"`.
- Zero `parallelazy`, `dash`, or `ax-platform` dependencies.
