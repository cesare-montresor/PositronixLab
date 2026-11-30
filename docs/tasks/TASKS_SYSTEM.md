# PositronixLab Tasks System

Downstream evaluation suite for discovering, manipulating, applying, and benchmarking modular subnetworks in trained PyTorch models.

`positronixlab.tasks` provides two layers:
1. **Unified Subnetwork & Benchmark Contract** (top-level `positronixlab/tasks/`): `SubnetworkMask`, `MaskApplier`, `SubnetworkDiscoverer`, `RandomMaskDiscoverer`, PositronixLab's `AtlasDiscoverer`, and `ModularityBenchmark` — enabling apples-to-apples comparisons between Atlas and external SOTA discoverers in `positronixlab.baselines` (Csordás Gumbel-Sigmoid, NeuroSurgeon).
2. **Earlier Compositionality Prototype** (`positronixlab/tasks/compositionality/`): confusion-matrix-based `AtlasCheck`, `WeightmaskCheck`, and `CompositionalityPipeline`.

---

## Architecture (Unified Contract)

```
                   ┌──────────────────────────────────┐
                   │   Trained Model + DataLoaders    │
                   └────────────────┬─────────────────┘
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          ▼                         ▼                         ▼
┌───────────────────┐    ┌─────────────────────┐   ┌───────────────────────┐
│ AtlasDiscoverer   │    │ RandomMaskDiscoverer│   │ baselines Discoverers │
│ (LayerSpace +     │    │ (random baseline)   │   │ • CsordasGumbel       │
│  FAISS K-Means +  │    │                     │   │ • NeuroSurgeon        │
│  unit energy)     │    │                     │   │                       │
└─────────┬─────────┘    └──────────┬──────────┘   └───────────┬───────────┘
          └─────────────────────────┼──────────────────────────┘
                                    ▼
                        ┌───────────────────────┐
                        │    SubnetworkMask     │
                        │  • unit / weight gran.│
                        │  • &, |, -, invert()  │
                        │  • sparsity, iou,     │
                        │    iomin, save/load   │
                        └───────────┬───────────┘
                                    │
                                    ▼
                        ┌───────────────────────┐
                        │      MaskApplier      │
                        │  5 ablation modes +   │
                        │  guaranteed restore   │
                        └───────────┬───────────┘
                                    │
                                    ▼
                        ┌───────────────────────┐
                        │  ModularityBenchmark  │
                        │  • SubnetworkEvalRes. │
                        │  • BenchmarkReport    │
                        │  • JSON/CSV + Ax HPO  │
                        └───────────────────────┘
```

---

## Module Layout

| File | Contents |
|---|---|
| `positronixlab/tasks/__init__.py` | Exports all 20 top-level unified contract symbols |
| `positronixlab/tasks/masks.py` | `Granularity`, `BiasMode`, `AblationMode`, `SubnetworkMask`, `MaskApplier` |
| `positronixlab/tasks/discoverer.py` | `unpack_batch`, `SubnetworkDiscoverer` (ABC), `RandomMaskDiscoverer`, `UntrainedModelBaseline` |
| `positronixlab/tasks/atlas_discoverer.py` | `AtlasDiscoverer` (decoupled `fit_atlas`, `discover`, `discover_subtasks`, `attribute_from_clusters`, `attribute_from_unit_energy`, `sweep_fractions`) |
| `positronixlab/tasks/benchmarks.py` | `default_eval_accuracy`, `make_accuracy_fn`, `resolve_subtask_criterion`, `SubnetworkEvalResult`, `BenchmarkReport`, `ModularityBenchmark`, `CompositionalAblationBenchmark`, `compute_mask_sharing`, `evaluate_stability`, `evaluate_half_mask_control`, `compute_confusion_delta` |
| `positronixlab/tasks/benchmark_cli.py` | CLI runner (`python -m positronixlab.tasks.benchmark_cli`, `build_arg_parser`, `run_benchmark_cli`) |
| `positronixlab/tasks/compositionality/` | Earlier prototype: `atlas_check.py`, `weightmask_check.py`, `compositionality.py` |
| `examples/tasks/example_atlas_vs_sota.py` | Head-to-head Atlas vs Csordás vs NeuroSurgeon CPU benchmark |
| `examples/tasks/example_sota_benchmark.py` | `ModularityBenchmark` multi-method comparison example |
| `examples/tasks/example_compositionality.py` | Synthetic CPU example for `compositionality/` |

---

## Unified API Reference

### `masks.py`
- **`Granularity`**: `Literal["unit", "weight"]`.
- **`BiasMode`**: `Literal["keep", "mask"]`.
- **`AblationMode`**: `Literal["retain", "zero_ablate", "random_ablate", "randomly_sampled", "complement_sampled"]`.
- **`SubnetworkMask`** (frozen dataclass: `name`, `granularity`, `masks: Dict[str, Tensor]`, `scores=None`, `metadata={}`):
  - Keyed by canonical dotted layer names (e.g. `"fc1"`, `"encoder.layers.0.linear1"`).
  - **Projection**: `to_weight_mask(model)`, `to_unit_mask(min_active_fraction=0.0, model=None)` (passing `model` handles transposed HuggingFace `Conv1D` weights).
  - **Set algebra**: `&`, `|`, `-`, `invert()`.
  - **Metrics**: `l0()`, `max_l0()`, `sparsity()`, `density()`, `iou(other)`, `per_layer_iou(other)`, `iomin(other)`, `per_layer_iomin(other)`, `overlap_fraction(other)`.
  - **Serialization**: `save(path, **kwargs)`, `load(path, **kwargs)`.
- **`MaskApplier(model, mask, mode="retain", exclude_layers=(), seed=None, bias_mode="keep")`**: Leak-free context manager applying any of the 5 `AblationMode`s and guaranteeing restoration of original weights (and biases when `bias_mode="mask"`) on exit (including on exceptions).

### `discoverer.py`
- **`unpack_batch(batch) -> Tuple[Tensor, Tensor]`**: Unpacks both `(x, y)` and `(x, y, idx)` batches.
- **`SubnetworkDiscoverer(ABC)`**: Abstract interface (`name = "base"`) with `discover(model, dataloader, target_layers=None, mask_name="subnetwork", **kwargs) -> SubnetworkMask`.
- **`RandomMaskDiscoverer(density=0.5, granularity="weight", seed=0)`**: Deterministic random baseline (`name = "random"`).
- **`UntrainedModelBaseline(inner_discoverer, seed=0)`**: Lepori et al. `Random_Configs` control (`name = f"untrained_{inner_discoverer.name}"`); runs `inner_discoverer` on a deterministically re-initialized deep copy of `model` without mutating the caller's model.

### `atlas_discoverer.py`
- **`AtlasDiscoverer(SubnetworkDiscoverer)`** (`name = "atlas"`):
  - `__init__(layer_space_config=None, atlas_epochs=3, space_dim=8, space_lr=5e-2, active_q=0.75, contrast_method="softmax_ce", cluster_metric="cosine", k_min=None, k_max=None, top_cluster_fraction=0.5, min_active_clusters=1, attribution_mode="selectivity", energy_mode="abs", forward_fn=None)`:
    - `attribution_mode`: `"selectivity" | "contrastive" | "raw"`.
    - `energy_mode`: `"abs" | "relu"`.
    - `forward_fn`: optional custom `(model, batch, device) -> output` forward hook for non-standard batch layouts (dict batches are also unpacked automatically).
    - Validates that dataloaders are re-iterable (raises `ValueError` on one-shot iterators/generators).
  - `fit_atlas(model, dataloader, target_layers=None) -> (positions_by_layer, clusters_by_layer)`: Fits `LayerSpace` + `ModularClusterKmeans` using leak-free direct `register_forward_hook` hooks (supports 2D Linear, 3D Sequence, and 4D Conv2d activations); caches `last_positions` and `last_clusters`.
  - `discover(model, dataloader, target_layers=None, mask_name="atlas", **kwargs) -> SubnetworkMask`.
  - `discover_subtasks(model, reference_dataloader, subtask_dataloaders, target_layers=None) -> Dict[str, SubnetworkMask]`.
  - Decoupled attribution & sparsity sweeps: `attribute_from_clusters(...)`, `attribute_from_unit_energy(...)`, `sweep_fractions(clusters_by_layer, unit_energy, fractions, ...) -> List[SubnetworkMask]`.

### `benchmarks.py`
- **`default_eval_accuracy(model, dataloader) -> float`**: Default classification accuracy evaluator.
- **`make_accuracy_fn(dp, subtask=None)`**: Returns a task-aware accuracy evaluator supporting both integer classification and multi-digit `AddMulDataProvider` / `TupleArithmeticDataProvider` (`target_mode="digits"`).
- **`resolve_subtask_criterion(dp, subtask=None) -> nn.Module`**: Returns the exact task loss criterion (including single-tuple `TupleArithmeticLoss` for `tuple_*` subtasks in `"digits"` mode).
- **`SubnetworkEvalResult`**: Dataclass recording accuracy across all 5 ablation modes, `off_target_zero_ablate`, active/total/masked unit & weight counts/sparsities, `selectivity` property, and `to_flat_dict()`.
- **`BenchmarkReport`**: Dataclass holding `dataset_name`, `model_arch`, `baselines`, `results`, `alignments`, and `metadata`, with `to_dict()`, `summary_metrics()` (for Ax HPO), `save_json(path)`, and `save_csv(path)`.
- **`ModularityBenchmark(eval_fn=default_eval_accuracy, modes=("retain", "zero_ablate"), bias_mode="keep", seed=42)`**:
  - `evaluate_mask(model, mask, target_loader, *, method, subtask, baseline_accuracy=None, off_target_loaders=None, bias_mode=None) -> SubnetworkEvalResult`.
  - `compare_methods(model, masks_by_method, subtask_loaders, *, dataset_name="unknown", model_arch="unknown", reference_method="atlas", metadata=None) -> BenchmarkReport`: Supports single masks or sparsity-sweep sequences and computes cross-method unit/weight IoU and overlap against `reference_method`.
- **`CompositionalAblationBenchmark(eval_fn=default_eval_accuracy, modes=("retain", "zero_ablate", "complement_sampled"), bias_mode="keep", seed=42)`**: Lepori et al. (NeurIPS 2023) 6-split compositional ablation matrix evaluator (`run(model, compositional_dp, discoverers, ...)` discovers masks on `subtask_A` and `subtask_B`, evaluates full set algebra `A`, `B`, `A & B`, `A | B`, `A - B`, `B - A` across all splits, and records double-dissociation selectivity & telemetry in `BenchmarkReport.metadata["compositional_summary"]`).
- **Structural & Control Metrics**:
  - `compute_mask_sharing(masks, full_mask=None) -> dict[str, Any]`: Csordás et al. multi-task mask sharing `|M_i & (OR_{j != i} M_j)| / |M_i|` and optional `remaining_vs_full`.
  - `evaluate_stability(discoverer_factory, model, dataloader, seeds=(0, 1, 2), target_layers=None) -> dict[str, Any]`: Seed-to-seed stability IoU (native, unit, and per-layer) across independent discovery runs.
  - `evaluate_half_mask_control(model, mask, target_loader, eval_fn=default_eval_accuracy, *, mode="retain", bias_mode="keep", seed=42) -> dict[str, float]`: Csordás half-mask control comparing `full`, `first_half`, and `second_half` masked layers.
  - `compute_confusion_delta(cm_untainted, cm_masked, removed_class) -> dict[str, float]`: Zero-row-safe class-removal confusion matrix delta metrics (`target_recall_drop`, `retained_acc_delta`, `off_target_leakage`, `frobenius_norm`).

### `benchmark_cli.py`
- **`python -m positronixlab.tasks.benchmark_cli`** (`build_arg_parser()`, `run_benchmark_cli(argv=None) -> BenchmarkReport`): Lightweight CLI runner for head-to-head Atlas vs. Csordás / NeuroSurgeon / Random benchmarks with `--dataset`, `--model`, `--checkpoint`, `--methods`, `--modes`, `--bias-mode`, `--epochs`, `--seed`, `--device`, and `--output-dir` (writes `report.json` and `report.csv`).

---

## Earlier Prototype (`compositionality/`)

Retained for confusion-matrix analysis and legacy experiments:
- **`atlas_check.py`**: `Distribution` ABC, `DiscreteDistribution`, `TensorDistribution`, `AtlasCheck` (`run()`, `extract_weightmasks(threshold=0.0)`, `modularity_score(kld_target='y')`).
- **`weightmask_check.py`**: `WeightmaskCheck`, `MultiClassWeightmaskManager`, `WeightMaskCriterion`, `WeightMasksMetrics`.
- **`compositionality.py`**: `StaticMaskApplier`, `CompositionalityCheck`, `CompositionalityPipeline`.

**Prototype caveats** (see [`reports/open/tasks_analysis.md`](file:///home/cesare/Projects/PositronixLab/reports/open/tasks_analysis.md)):
1. `AtlasCheck.extract_weightmasks()` returns dotted keys and 1D bool masks, whereas `StaticMaskApplier` expects underscore-sanitized keys and weight-broadcastable shapes.
2. `AtlasCheck` leaves `ModularObserver` forward hooks attached after `run()` — call `atlas.observer.on_forward_layer(None)`.
3. `WeightmaskCheck` runs 1 pass (`num_epochs` ignored), produces `NaN` on empty class slices, and leaves `requires_grad=False`. Prefer `CsordasGumbelDiscoverer` in `positronixlab.baselines` for new work.
