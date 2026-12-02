# `positronixlab.modelprobe` — Architecture & Design Report (Observer v2)

> **Status:** Initial implementation alongside legacy `positronixlab.modularobserver` (which remains untouched for backward compatibility).

## 1. Motivation

`positronixlab.modularobserver` grew out of a static layer walker later split into `ModelMapper` + `ModularObserver` + orphaned `LayerObserver` + standalone `ActivationCache`. While functional, it has three fundamental limitations:

1. **Forward-pass blocking:** PyTorch's `register_forward_hook` runs synchronously on the main Python thread and on the default CUDA stream. Heavy observer callbacks (scoring, `LayerSpace` steps, `.cpu()` copies, `parallelazy` IPC) stall layer $i+1$ from even being enqueued.
2. **`torch.compile` incompatibility:** Python forward hooks trigger TorchDynamo graph breaks on every tapped layer, preventing operator fusion and CUDA Graph capture.
3. **Serialization pollution (from earlier layer-injection attempts):** Injecting custom `nn.Module` wrappers into a model's module tree mutates `named_modules()` and `state_dict()`, breaking checkpoint compatibility.

`positronixlab.modelprobe` solves all three by decoupling **topology discovery**, **zero-mutation tapping**, and **async/backpressured activation delivery**.

---

## 2. Core Concept: Zero-Mutation External Side-Taps

The mental model is *"fork `x` like a residual connection without reconciling it back into the main forward path, and subscribe to the side-taps"*:

- **Read-only fast path (`mode="fx"`):** Builds an external `torch.fx.GraphModule` wrapper (`FXTapWrapper`) that **shares all `nn.Parameter` and buffer tensors by reference** with the original `model`. The wrapper's graph forks tapped layer outputs into a tuple (optionally fusing lightweight GPU reductions such as 2D pooling directly onto the tap branch) and compiles cleanly under `torch.compile` with **zero graph breaks**. The original `model` is never mutated and remains 100% clean for `state_dict()` / `torch.save()`.
- **Read-only eager fallback (`mode="async_hook"`):** For dynamic models with data-dependent control flow where `torch.fx.symbolic_trace` does not apply, registers an **O(1) tap hook** that detaches the tensor, records a lightweight `torch.cuda.Event`, marks `act.record_stream(bus.stream)` (or `.clone()` if the node has an in-place consumer), and pushes to the `ActivationBus` without blocking the forward pass.
- **Blocking intervention path (`mode="blocking"`):** For use cases that must **alter** forward activations, backward gradients, or parameter gradients (steering, ablation, masking), runs synchronous PyTorch hooks directly on the model.

---

## 3. Package Layout

```text
positronixlab/modelprobe/
├── __init__.py     # Clean public API exports
├── topology.py     # LayerFilter, extract_layer_metrics, ProbeNode, ProbeEdge,
│                   # ProbeGraph, ModelTopology (static + tensor-ID DAG dynamic trace),
│                   # GraphFormatter (dict / Cytoscape)
├── bus.py          # BackpressurePolicy (Unbounded, Bounded, ExternalPacing),
│                   # LayerPort, ActivationFrame, ActivationBus (async worker + side CUDA stream + pinned D2H)
├── taps.py         # TapBackend protocol, BlockingHookTap, AsyncHookTap, FXTap / FXTapWrapper
└── probe.py        # ModelProbe facade (wrap(), observe(), port(), pace(), flush(), stats())
```

---

## 4. Key Design Decisions & Invariants

### 4.1 Topology (`topology.py`)
- **Single unified `LayerFilter`:** Replaces the split `_is_suitable_layer` / `_is_observable_layer` / `get_maskable_layer_names` predicates.
- **Unified `extract_layer_metrics()`:** Consolidates `extract_layer_io_metrics` and `infer_layer_info`, covering `Linear`, `Conv*`, `ConvTranspose*`, `BatchNorm*`, `InstanceNorm*`, `LayerNorm`, `GroupNorm`, `Embedding`, `RNN*`, `MultiheadAttention`, `LazyLinear`, `Bilinear`, and HuggingFace `Conv1D`.
- **True dataflow DAG:** Dynamic tracing tracks producer tensor identities (`id(tensor)`) rather than consecutive execution order, accurately capturing residual skip connections and parallel branches without phantom edges.
- **In-place consumer detection:** Dynamic tracing detects in-place ops (`relu_`, `add_`, `F.relu(..., inplace=True)`, etc.) immediately following a tapped node and sets `node.has_inplace_consumer = True`, telling `AsyncHookTap` and `FXTap` to `.clone()` only where needed.
- **Clean remapping & shared modules:** `map()` cleanly rebuilds/reconciles the graph when the model changes, computes topological depths from the DAG, and avoids shared-module key collisions by indexing nodes by `name` (with `nodes_for_module(mod) -> list[ProbeNode]`).

### 4.2 Backpressure (`bus.py`)
- **`UnboundedPolicy`**: Never drops, never blocks producer.
- **`BoundedPolicy(max_queue, overflow="drop_oldest" | "drop_newest" | "block")`**: Fixed capacity with explicit overflow handling.
- **`ExternalPacingPolicy(high_watermark, low_watermark)`**: Never stalls mid-forward; throttling happens only when the caller invokes `probe.pace()` (e.g., at batch boundaries or via a global post-forward hook).
- **Zero-sync GPU handoff**: On CUDA, `ActivationBus` drains frames on a dedicated `torch.cuda.Stream` using `stream.wait_event(frame.event)` (GPU-side sync only) and optional pinned-memory non-blocking CPU staging (`pin_memory=True`, `non_blocking=True`).

### 4.3 `FXTap` Ergonomics (`taps.py`)
- `wrapped = probe.wrap()` returns a callable `FXTapWrapper` whose `forward(*args, **kwargs)` returns the **exact same output `y`** as `model(*args, **kwargs)` — training loops do **not** need to unpack `(y, activations)`.
- Internally, the compiled FX graph returns `(y, tap_tensors)` (zero graph breaks under `torch.compile`), and a thin Python post-dispatch shell (`torch.compiler.disable`) emits `tap_tensors` into `ActivationBus` with a single `torch.cuda.Event` and returns `y`.
- `probe.wrap(return_activations=True)` is also available when a caller wants direct `(y, activations_dict)` access.

---

## 5. Future Follow-Ups
- Wire `ActivationCache` onto `ModelProbe(mode="fx", pre_reduce="2d", backpressure=BoundedPolicy(overflow="block"))`.
- Add a `parallelazy` sink adapter on `ActivationBus` for zero-stall streaming into `ModularSpace` / `ModularUI`.
- Explore PyTorch 2.x custom Dynamo backend tapping for dynamic models that cannot be traced by `torch.fx.symbolic_trace`.
