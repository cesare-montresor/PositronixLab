# Tasks Usage Guide

Practical recipes for discovering subnetworks (`AtlasDiscoverer`, `RandomMaskDiscoverer`), applying and manipulating `SubnetworkMask`s (`MaskApplier`), and running multi-method comparisons (`ModularityBenchmark`), plus the retired `compositionality` prototype.

---

## 1. Discovering Subnetworks with `AtlasDiscoverer`

```python
from positronixlab.baselines import ModelLoader, DataProviderLoader
from positronixlab.tasks import AtlasDiscoverer, MaskApplier, default_eval_accuracy

dp = DataProviderLoader.create("csordas:add_mul", batch_size=32, num_workers=0)
model = ModelLoader.create(
    "csordas:mlp",
    n_inputs=dp.num_features,
    n_outputs=dp.num_classes,
    layer_sizes=[64, 64],
)
target_layers = model.maskable_layers()

atlas = AtlasDiscoverer(atlas_epochs=3, space_dim=8, top_cluster_fraction=0.5)

# Discover masks for every subtask using one shared atlas fit
subtask_loaders = {name: dp.get_subtask(name).train_loader() for name in dp.list_subtasks()}
atlas_masks = atlas.discover_subtasks(
    model,
    reference_dataloader=dp.train,
    subtask_dataloaders=subtask_loaders,
    target_layers=target_layers,
)

# Evaluate with task-aware accuracy (supports both integer and multi-digit modes)
from positronixlab.tasks import make_accuracy_fn, resolve_subtask_criterion

add_mask = atlas_masks["add"]
acc_fn = make_accuracy_fn(dp, subtask="add")
criterion = resolve_subtask_criterion(dp, subtask="add")
with MaskApplier(model, add_mask, mode="retain", bias_mode="keep"):
    retained_acc = acc_fn(model, dp.get_subtask("add").test_loader())

with MaskApplier(model, add_mask, mode="zero_ablate"):
    ablated_acc = default_eval_accuracy(model, dp.get_subtask("add").test_loader())
```

On CNNs with BatchNorm, weight-only masks leave the BN shift on removed channels. To silence them too (opt-in, not the SOTA protocol):

```python
with MaskApplier(model, add_mask, mode="zero_ablate", ablate_norm=True):
    ablated_acc = default_eval_accuracy(model, dp.get_subtask("add").test_loader())
```

### Decoupled Attribution & Sparsity Sweeps

Fit the atlas once, then sweep `top_cluster_fraction` cheaply without re-fitting:

```python
positions, clusters = atlas.fit_atlas(model, dp.train, target_layers=target_layers)
masks = atlas.attribute_from_clusters(model, clusters, subtask_loaders, top_cluster_fraction=0.4)
```

### Retention Calibration & Seed Stability

Pick, per subtask, the sparsest cluster fraction that keeps retained accuracy within a target ratio of the unmasked model (the output layer is stripped by default), then measure seed-to-seed stability:

```python
from positronixlab.tasks import pairwise_mask_stability_iou

calibrated, chosen_fractions = atlas.calibrate_masks_for_retention(
    model,
    clusters,
    raw_masks=masks,
    subtask_dataloaders=subtask_loaders,  # must be re-iterable
    eval_fn=default_eval_accuracy,
    target_retention_ratio=0.9,
)

# masks_per_seed: one {subtask: SubnetworkMask} dict per seed
stability = pairwise_mask_stability_iou([masks_seed0, masks_seed1, masks_seed2])
```

---

## 2. Manipulating & Comparing `SubnetworkMask`s

```python
from positronixlab.tasks import SubnetworkMask

m_add = atlas_masks["add"]
m_mul = atlas_masks["mul"]

# Set algebra
shared = m_add & m_mul
union = m_add | m_mul
add_only = m_add - m_mul
complement = m_add.invert()

# Projection & metrics
weight_mask = m_add.to_weight_mask(model)
print("Sparsity:", m_add.sparsity(), "IoU:", m_add.iou(m_mul), "IoMin:", m_add.iomin(m_mul))

# Persistence
m_add.save("/tmp/add_mask.pt")
reloaded = SubnetworkMask.load("/tmp/add_mask.pt")
```

---

## 3. Multi-Method Benchmarking (`ModularityBenchmark`)

Compare `AtlasDiscoverer` against `CsordasGumbelDiscoverer`, `NeuroSurgeonDiscoverer`, and `RandomMaskDiscoverer` on the exact same model and subtasks:

```python
from positronixlab.baselines import CsordasGumbelDiscoverer, NeuroSurgeonDiscoverer
from positronixlab.tasks import ModularityBenchmark, RandomMaskDiscoverer

csordas = CsordasGumbelDiscoverer(epochs=5)
rand = RandomMaskDiscoverer(density=0.5, seed=42)

masks_by_method = {
    "atlas": atlas_masks,
    "csordas": {
        name: csordas.discover(model, loader, target_layers=target_layers, mask_name=f"csordas_{name}")
        for name, loader in subtask_loaders.items()
    },
    "random": {
        name: rand.discover(model, loader, target_layers=target_layers, mask_name=f"rand_{name}")
        for name, loader in subtask_loaders.items()
    },
}

test_loaders = {name: dp.get_subtask(name).test_loader() for name in dp.list_subtasks()}
bench = ModularityBenchmark(modes=("retain", "zero_ablate"), seed=42)
report = bench.compare_methods(
    model,
    masks_by_method,
    test_loaders,
    dataset_name="csordas:add_mul",
    model_arch="csordas:mlp",
    reference_method="atlas",
)

print(report.summary_metrics())
report.save_json("/tmp/benchmark_report.json")
report.save_csv("/tmp/benchmark_report.csv")
```

For Lepori-style 6-split compositional ablations, use `CompositionalAblationBenchmark` (and optionally wrap a discoverer in `UntrainedModelBaseline` for the `Random_Configs` control):

```python
from positronixlab.tasks import (
    CompositionalAblationBenchmark,
    UntrainedModelBaseline,
    compute_mask_sharing,
    evaluate_half_mask_control,
)

comp_bench = CompositionalAblationBenchmark(modes=("retain", "zero_ablate", "complement_sampled"))
comp_report = comp_bench.run(
    model,
    dp,
    discoverers={"atlas": atlas, "untrained_csordas": UntrainedModelBaseline(csordas, seed=0)},
)
sharing = compute_mask_sharing(atlas_masks)
half_ctrl = evaluate_half_mask_control(model, atlas_masks["add"], test_loaders["add"])
```

You can also run multi-method benchmarks directly from the CLI:

```bash
.venv/bin/python -m positronixlab.tasks.benchmark_cli \
  --dataset csordas:add_mul \
  --model csordas:mlp \
  --methods atlas,csordas,random \
  --modes retain,zero_ablate,complement_sampled \
  --output-dir /tmp/bench_out
```

---

## 4. Retired Compositionality Prototype (`tasks.compositionality`)

Retired method, kept for the record (not exported; full paths only). For confusion-matrix analysis with pre-computed cluster assignments:

```python
from positronixlab.pipeline.pipeline_config_v1 import PipelineConfigV1
from positronixlab.tasks.compositionality.atlas_check import AtlasCheck

atlas = AtlasCheck(config=PipelineConfigV1(), model=model, dataprovider=dp, clusters=clusters)
atlas.run()
scores = atlas.modularity_score(kld_target="y")
raw_masks = atlas.extract_weightmasks(threshold=0.05)  # hooks are detached by run()
```

---

## 5. Running Examples & Tests

```bash
# Head-to-head Atlas vs SOTA CPU benchmark
.venv/bin/python examples/tasks/example_atlas_vs_sota.py

# ModelLoader + discoverers + MaskApplier + set algebra walkthrough
.venv/bin/python examples/tasks/example_sota_benchmark.py

# Retired compositionality prototype example
.venv/bin/python examples/tasks/example_compositionality.py

# Run all tasks unit tests
TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache \
  .venv/bin/pytest tests/tasks -v
```
