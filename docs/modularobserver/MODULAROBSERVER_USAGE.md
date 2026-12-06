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
