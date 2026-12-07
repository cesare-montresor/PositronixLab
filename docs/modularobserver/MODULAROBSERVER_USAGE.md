# ModularObserver Usage Guide

`positronixlab.modularobserver` provides the frozen-model activation cache. For live activation capture use `positronixlab.modelprobe.ModelProbe` (see `docs/modelprobe/`).

## Frozen-Model Activation & Score Disk Cache (`ActivationCache`)

For offline analysis, HPO, or standalone notebooks without `parallelazy`, `ActivationCache` persists detached 2D layer activations (`cache_mode="activations"`) or `[-1, 1]` unit scores (`cache_mode="scores"`) atomically to disk:

```python
from positronixlab.modularobserver import ActivationCache

cache_dir = ActivationCache.compute_cache_path(
    "/tmp/act_cache",
    signature_fields={"model": "mlp", "split": "val"},
    cache_mode="activations",
)
cache = ActivationCache(cache_dir, cache_mode="activations", cache_dtype="float32")
meta, tensors, hit = cache.load_or_build(lambda: (model, val_loader), device="cpu")
```

## Per-layer unit readout (CNNs)

Conv layers are read per channel through their BatchNorm and activation (pre-residual), then a spatial reducer:

```python
from positronixlab.modelprobe import ModelProbe, UnboundedPolicy
from positronixlab.modularobserver import infer_layer_readouts, make_readout_tap_transform
from positronixlab.spacemath import activations_to_scores

layers = ["conv1", "layer1.0.conv1", "layer1.0.conv2", "fc"]
readouts = infer_layer_readouts(model, layers)  # conv1: norm="bn1", activation="relu"; conv2: residual=True
tap = make_readout_tap_transform(model, layers, readouts, reducer="conv_mean", apply_activation=True)
with ModelProbe(model, mode="fx", target_layers=layers, tap_transform=tap, backpressure=UnboundedPolicy()) as probe:
    ...  # conv layers arrive as (B, C) readout values, dense layers as before

# channel values are already reduced: do not re-apply activation or reducer
scores = activations_to_scores(values, score_method="top_k", pre_reduced=True)
```

`ActivationCache` does this by itself for conv layers; key conv caches with `compute_cache_path(..., channel_readout=True)`.
