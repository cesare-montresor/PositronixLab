# `positronixlab.modelprobe` — Usage Guide

`positronixlab.modelprobe` provides fast, zero-mutation activation capture (including `torch.compile`-native FX side-taps) and synchronous forward/backward interventions for any PyTorch `nn.Module`.

---

## 1. Read-Only Fast Path (`mode="fx"` + `torch.compile`)

Use `mode="fx"` for maximum throughput on statically traceable models. `probe.wrap()` returns an external `FXTapWrapper` that **shares `model`'s parameters by reference** without mutating `model`:

```python
import torch
from positronixlab.modelprobe import BoundedPolicy, ModelProbe, make_2d_reducer

model = MyModel().cuda()
x = torch.randn(32, 3, 32, 32, device="cuda")

with ModelProbe(
    model,
    mode="fx",
    tap_transform=make_2d_reducer,  # fuses 4D/3D spatial/token mean pooling onto the tap branch
    backpressure=BoundedPolicy(max_queue=64, overflow="drop_oldest"),
    leaf_only=True,                # only tap leaf modules (default)
    warn_on_fallback=True,         # RuntimeWarning if FX tracing falls back to async_hook
    clone_on_untraced_hook=True,   # async_hook without map(): clone every tapped activation
) as probe:
    # Optional: trace dataflow DAG & detect in-place ops
    graph = probe.map(sample_input=x)

    # Subscribe globally or to a specific virtual LayerPort
    probe.on_activation(lambda name, act, step: ...)
    probe.port("conv1").on_activation(lambda name, act, step: ...)

    # Compile ONLY the pure FX graph (zero graph breaks); forward still returns `y`
    tapped_model = probe.wrap(compile=True)

    for batch_x, batch_y in loader:
        y = tapped_model(batch_x)  # updates `model` weights in-place during backward!
        loss = criterion(y, batch_y)
        loss.backward()
        optimizer.step()

    probe.flush()

# Original model is 100% untouched for checkpointing
torch.save(model.state_dict(), "model.pt")
```

> **Tip:** Pass `probe.wrap(return_activations=True)` if you also want `y, activations_dict = tapped_model(x)` returned directly. This works in `mode="fx"`, in `mode="async_hook"`, and after an FX → `async_hook` fallback (the hook path returns a small wrapper module rather than `model`).

### Customizing Side-Taps with `tap_transform` (Domain-Agnostic)

Instead of coupling `modelprobe` to domain logic (such as scoring or custom reductions), pass any pure tensor transform via `tap_transform` — in `mode="fx"`, it is inserted directly onto the forked FX branch and fused by `torch.compile`:

```python
from positronixlab.modelprobe import ModelProbe, ProbeNode, per_node_transform

@per_node_transform
def my_tap_transform(node: ProbeNode):
    if node.layer_type == "conv":
        return lambda t: t.mean(dim=tuple(range(2, t.ndim))).to(torch.float16)
    return lambda t: t.to(torch.float16)

with ModelProbe(model, mode="fx", tap_transform=my_tap_transform) as probe:
    wrapped = probe.wrap(compile=True)
    ...
```

You can also pass a single `Callable[[Tensor], Tensor]` (applied to all tapped layers) or a `dict[str, Callable[[Tensor], Tensor]]` for per-layer overrides.

---

## 2. Dynamic Models & External Pacing (`mode="async_hook"`)

For models with data-dependent Python control flow (`if x.sum() > 0:`), `mode="fx"` automatically falls back to `mode="async_hook"` (or you can select it directly). Pair with `ExternalPacingPolicy` to throttle only at batch boundaries instead of mid-forward:

```python
from positronixlab.modelprobe import ExternalPacingPolicy, ModelProbe

with ModelProbe(
    dynamic_model,
    mode="async_hook",
    target_layers=["fc1", "fc2"],
    sample_every=2,  # capture every 2nd forward pass
    backpressure=ExternalPacingPolicy(high_watermark=32, low_watermark=8),
) as probe:
    probe.on_activation(my_consumer)
    with probe.observe() as m:
        for batch_x, _ in loader:
            _ = m(batch_x)
            probe.pace()  # waits only if queue > high_watermark
```

---

## 3. Blocking Interventions (`mode="blocking"`)

When you need to **alter** activations (steering, masking, ablation) or modify gradients during training, use `mode="blocking"`:

```python
from positronixlab.modelprobe import ModelProbe

with ModelProbe(model, mode="blocking", target_layers=["head"]) as probe:
    # Return a modified tensor to replace the layer output
    probe.on_forward(lambda mod, inp, out: out * 0.5)

    # Inspect or modify backward / parameter gradients
    probe.on_backward(lambda mod, grad_in, grad_out: None)
    probe.on_weight_grad(lambda mod, param, grad: grad.clamp(-1.0, 1.0))

    with probe.observe() as m:
        out = m(x)
        out.sum().backward()
```

---

## 4. Choosing a Backpressure Policy

| Policy | Overflow Behavior | Recommended Use Case |
| :--- | :--- | :--- |
| `UnboundedPolicy()` | Never drops, never blocks | Short eval passes, unit tests |
| `BoundedPolicy(max_queue=64, overflow="drop_oldest")` | Keeps newest frames, **zero stall** | Live training + `ModularSpace` / `ModularUI` streaming |
| `BoundedPolicy(max_queue=64, overflow="drop_newest")` | Preserves contiguous older window | Windowed temporal stats |
| `BoundedPolicy(max_queue=64, overflow="block")` | Lossless backpressure | Large-dataset offline activation caching |
| `ExternalPacingPolicy(high_watermark=64, low_watermark=16)` | Never stalls mid-forward; throttles on `probe.pace()` | Compiled training loops & `parallelazy` IPC pacing |

> **Note:** `backpressure=None` (the default) means `BoundedPolicy(max_queue=64, overflow="drop_oldest")`, which is **lossy**: pass `UnboundedPolicy()` or `overflow="block"` when every frame must be delivered.

---

## 5. Standalone Topology Inspection & Cytoscape Export

```python
from positronixlab.modelprobe import GraphFormatter, LayerFilter, ModelTopology

topo = ModelTopology(
    model,
    layer_filter=LayerFilter(exclude_patterns=("dropout",), learnable_only=True),
)
graph = topo.map(sample_input=x)

print("Nodes:", [(n.name, n.depth, n.has_inplace_consumer) for n in graph.nodes.values()])
print("DAG Edges:", [(e.source, e.target) for e in graph.edges])
cyto_elements = GraphFormatter.to_cytoscape(graph)["elements"]  # returns {"elements": [...]}
```

---

## 6. Runnable Example

```bash
.venv/bin/python examples/modelprobe/example_modelprobe.py
```
