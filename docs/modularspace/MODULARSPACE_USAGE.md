# ModularSpace Usage Guide

## 1. Quickstart: `LayerSpace` with Presets

```python
import torch
from positronixlab.modularspace import LayerSpace, LayerSpaceConfig, get_preset, list_presets

print("Available presets:", list_presets())

cfg = LayerSpaceConfig.from_dict(
    get_preset("softmax_ce", modular_space_size=8, modular_space_lr=0.02)
)

observed_layers = {
    "fc1": {"out_units": 32, "layer_type": "linear", "activation_type": "relu"},
}

space = LayerSpace(
    cfg,
    observed_layers,
    device=torch.device("cpu"),
    stats_enabled=True,  # recommended for inv_freq weighting (used by softmax_ce)
)

activations = torch.randn(16, 32)
cluster_labels = torch.arange(32) % 4  # optional cluster feedback from t-1

losses, positions, stats = space.process_activations(
    "fc1", activations, clusters_labels=cluster_labels
)
print("Total loss:", float(losses["loss"]), "Positions:", positions.shape)
```

## 2. Keyword Overrides & Clean Ablations

Any stage selector or loss weight can be overridden directly in `LayerSpace(...)`. Setting any loss weight to `0.0` skips that term completely (it is neither computed nor added to the returned `losses` dict):

```python
space = LayerSpace(
    LayerSpaceConfig(),
    observed_layers,
    device=torch.device("cpu"),
    score_method="top_k",
    weight_method="uniform",
    contrast_method="distance_linear",
    loss_global=1.0,
    loss_cluster=0.0,
    loss_sigreg=0.0,
    loss_batch=0.25,
)
```

If all effective loss terms are disabled (so `loss.requires_grad` is `False`), `process_scores()` safely skips the backward/optimizer step.

## 3. Epoch Lifecycle: LR Scheduling, Warmup & Early Stopping

Call `space.on_epoch_end(epoch, silhouettes=..., losses=...)` after each space epoch to step per-layer LR schedulers, feed cluster silhouette scores into the cluster quality gate, and run collapse/convergence early stopping (`SpaceEarlyStopper`):

```python
cfg = LayerSpaceConfig.from_dict(
    get_preset(
        "simclr_vicreg",
        space_epochs=10,
        modular_space_lr_schedule="cosine",
        modular_space_cluster_warmup_epochs=2,
        modular_space_cluster_min_silhouette=0.15,
        modular_space_early_stop=True,
        modular_space_early_stop_patience=2,
        modular_space_early_stop_min_erank=1.5,
    )
)
space = LayerSpace(cfg, observed_layers, device=torch.device("cpu"))

for epoch in range(cfg.space_epochs):
    losses, positions, _ = space.process_activations("fc1", torch.randn(16, 32))
    decisions = space.on_epoch_end(epoch, silhouettes={"fc1": 0.25})
    if decisions["fc1"].should_stop:
        break

print(space.early_stopper.summary())
```

You can also use `SpaceEarlyStopper` and `SpaceEarlyStopConfig` directly in custom loops via `positronixlab.modularspace`.

## 4. Convolutional Layers & Dynamic `unit_mask`

For 4D conv feature maps `(B, C, H, W)`, set `layer_type="conv"` and choose a conv reducer (e.g. `"conv_l2"`):

```python
cfg = LayerSpaceConfig(modular_space_scoring="top_k", modular_space_reducer="conv_l2")
space = LayerSpace(
    cfg,
    {"conv1": {"out_units": 16, "layer_type": "conv", "activation_type": "relu"}},
    device=torch.device("cpu"),
)
unit_mask = torch.zeros(16)
unit_mask[:12] = 1.0  # mask out inactive unit slots
losses, positions, _ = space.process_activations("conv1", torch.randn(8, 16, 5, 5), unit_mask=unit_mask)
```

## 5. Using `SpaceStep` Standalone

`SpaceStep` is stateless and can be reused on custom unit tensors (e.g., an overspace of clusters):

```python
from positronixlab.modularspace import SpaceStep, get_preset_spec

spec = get_preset_spec("distance_sigreg_positions", active_q=0.75)
step = SpaceStep(spec)

positions = torch.randn(20, 6, requires_grad=True)
scores = step.score_activations(torch.randn(16, 20), layer_type="linear")
loss, metrics = step.compute_loss(positions, scores)
loss.backward()
```

## 6. Model Space (`ModelSpace`, `ClusterIdentityTracker`)

Sequential use: weights and layer clusters frozen, the clusters of every layer become points of one space.

```python
import torch
from positronixlab.modularspace import ModelSpace, ModelSpaceConfig
from positronixlab.tasks.model_readout import bypassable_layers, model_module_masks

labels = {"fc1": fc1_labels, "fc2": fc2_labels}  # final layer clusterings, (U_l,) each
space = ModelSpace(ModelSpaceConfig(model_space_size=8), labels, seed=0)
for unit_scores in batches:  # {"fc1": (B, U_1), "fc2": (B, U_2)} unit scores in [-1, 1]
    space.step(unit_scores)

pts = space.points()
model_labels = clusterer.fit_predict(pts.positions)  # any modularcluster clusterer
masks = model_module_masks(
    pts.positions, model_labels, pts.layers, pts.cluster_ids, labels,
    mode="hard", coverage="graph", bypassable=bypassable_layers(model, labels),
)  # {"module_<m>": unit-level SubnetworkMask}
```

Snapshot / live use: `space.update_labels("fc1", new_labels)` moves to a new clustering of a layer and returns the `ClusterTransition` (`survive` / `merge` / `split` / `new`, lineage ids); points and Adam moments follow it. The tracker alone:

```python
from positronixlab.modularspace import ClusterIdentityTracker

tracker = ClusterIdentityTracker(fraction=0.5)
t0 = tracker.step(torch.tensor([0, 0, 0, 0, 1, 1]))  # all "new", lineages [0, 1]
t1 = tracker.step(torch.tensor([0, 0, 0, 2, 1, 1]))  # kinds ("survive", "survive", "split")
```

## 7. Retired `ModularSpace` (V1)

Retired method, kept for the record. Not exported: import it by full path with the legacy `PipelineConfigV1`:

```python
from positronixlab.modularspace.modularspace import ModularSpace
from positronixlab.pipeline.pipeline_config_v1 import PipelineConfigV1

space = ModularSpace(
    PipelineConfigV1(),
    {"fc1": {"out_units": 16, "layer_type": "linear", "activation_type": "relu"}},
    device=torch.device("cpu"),
    stats_enabled=True,
)
losses, positions, stats = space.process_activations("fc1", torch.randn(8, 16))
```

## 8. Running Tests & Examples on CPU

`spacemath.contrast` uses `torch.compile`. In environments with a read-only home directory, set writable cache directories:

```bash
TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache \
  .venv/bin/pytest tests/modularspace -v

TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache \
  .venv/bin/python examples/modularspace/example_layerspace.py
```
