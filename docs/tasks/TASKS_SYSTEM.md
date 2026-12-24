# PositronixLab Tasks System

Downstream evaluation suite for discovering, manipulating, applying, and benchmarking modular subnetworks in trained PyTorch models.

`positronixlab.tasks` provides two layers:
1. **Unified Subnetwork & Benchmark Contract** (top-level `positronixlab/tasks/`): `SubnetworkMask`, `MaskApplier`, `SubnetworkDiscoverer`, `RandomMaskDiscoverer`, PositronixLab's `AtlasDiscoverer`, and `ModularityBenchmark` — enabling apples-to-apples comparisons between Atlas and external SOTA discoverers in `positronixlab.baselines` (Csordás Gumbel-Sigmoid, NeuroSurgeon).
2. **Retired Compositionality Prototype** (kept for the record, not exported) (`positronixlab/tasks/compositionality/`): confusion-matrix-based `AtlasCheck`, `WeightmaskCheck`, and `CompositionalityPipeline`.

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
| `positronixlab/tasks/__init__.py` | Exports the unified contract symbols (`__all__`; `Granularity`/`BiasMode` stay in `masks.py`) |
| `positronixlab/tasks/masks.py` | `Granularity`, `BiasMode`, `AblationMode`, `SubnetworkMask`, `MaskApplier` |
| `positronixlab/tasks/discoverer.py` | `unpack_batch`, `SubnetworkDiscoverer` (ABC), `RandomMaskDiscoverer`, `UntrainedModelBaseline` |
| `positronixlab/tasks/atlas_discoverer.py` | `AtlasDiscoverer` (decoupled `fit_atlas`, `discover`, `discover_subtasks`, `attribute_from_clusters`, `attribute_from_unit_energy`, `sweep_fractions`, `strip_output_layer`, `calibrate_masks_for_retention`) |
| `positronixlab/tasks/benchmarks.py` | `resolve_split_loader`, `default_eval_accuracy`, `make_accuracy_fn`, `resolve_subtask_criterion`, `SubnetworkEvalResult`, `BenchmarkReport`, `ModularityBenchmark`, `CompositionalAblationBenchmark`, `compute_mask_sharing`, `evaluate_stability`, `pairwise_mask_stability_iou`, `evaluate_half_mask_control`, `compute_confusion_delta` |
| `positronixlab/tasks/grouping_eval.py` | Standard test battery for any grouping (`Grouping`, `EvalContext`, `BatteryConfig`, `NullStat`, `eval_masks` / `eval_lesions` / `eval_structure` / `eval_agreement` / `eval_stability` / `eval_location` / `eval_redundancy`, `run_battery`) |
| `positronixlab/tasks/benchmark_cli.py` | CLI runner (`python -m positronixlab.tasks.benchmark_cli`, `build_arg_parser`, `run_benchmark_cli`) |
| `positronixlab/tasks/compositionality/` | Retired prototype: `atlas_check.py`, `weightmask_check.py`, `compositionality.py` |
| `examples/tasks/example_atlas_vs_sota.py` | Head-to-head Atlas vs Csordás vs NeuroSurgeon CPU benchmark |
| `examples/tasks/example_sota_benchmark.py` | `ModelLoader` + discoverers + `MaskApplier` + mask set algebra walkthrough |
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
- **`MaskApplier(model, mask, mode="retain", exclude_layers=(), seed=None, bias_mode="keep", ablate_norm=False)`**: Leak-free context manager applying any of the 5 `AblationMode`s and guaranteeing restoration of original weights (and biases when `bias_mode="mask"`, and BatchNorm affine parameters when `ablate_norm=True`) on exit (including on exceptions).
  - `ablate_norm` (D3): masks are **weight-only by default**, like the Csordás/Lepori baselines, so a zeroed conv filter followed by BatchNorm still outputs the BN shift `beta - gamma * mean / sqrt(var + eps)`. With `True`, every unit whose weights are *all* removed (`retain`: units outside the mask; `zero_ablate`, `randomly_sampled`, `complement_sampled`: the ablated ones; `random_ablate` is skipped) also has its following BatchNorm channel's `weight` and `bias` zeroed for the duration of the context (BN found with `modularobserver.infer_layer_readouts`; non-affine BN is skipped with a warning). `ModularityBenchmark(ablate_norm=...)` forwards it. So does `cluster_readout.calibrate_readout_for_retention(ablate_norm=...)`; `count_cluster_activity(tap_transform=...)` takes `modularobserver.make_unit_capture(...)`'s transform so conv channels are counted as the embedding reads them.
  - `randomly_sampled` / `complement_sampled` sample at the mask's **native granularity** (as NeuroSurgeon does): whole output units for `granularity="unit"`; the method's own broadcast mask elements for weight masks carrying `metadata["native_mask_shapes"]` (`NATIVE_SHAPES_KEY`, e.g. NeuroSurgeon conv neuron masks `(out, 1, kh, kw)`; kept through `&`, `|`, `-`); individual weights otherwise. `complement_sampled` raises `ValueError` if the mask covers more than half a layer.

### `discoverer.py`
- **`unpack_batch(batch) -> Tuple[Tensor, Tensor]`**: Unpacks both `(x, y)` and `(x, y, idx)` batches.
- **`SubnetworkDiscoverer(ABC)`**: Abstract interface (`name = "base"`) with `discover(model, dataloader, target_layers=None, mask_name="subnetwork", **kwargs) -> SubnetworkMask` and `evaluation_model(model) -> nn.Module` (the model masks are evaluated on; default `model`).
- **`RandomMaskDiscoverer(density=0.5, granularity="weight", seed=0)`**: Deterministic random baseline (`name = "random"`).
- **`UntrainedModelBaseline(inner_discoverer, seed=0)`**: Lepori et al. `Random_Configs` control (`name = f"untrained_{inner_discoverer.name}"`); runs `inner_discoverer` on a deterministically re-initialized deep copy of `model` (via each module's `reset_parameters()`) without mutating the caller's model. As in the original, `evaluation_model(model)` returns that same re-initialized copy, so benchmarks score the masks on the untrained model.

### `atlas_discoverer.py`
- **`AtlasDiscoverer(SubnetworkDiscoverer)`** (`name = "atlas"`):
  - `__init__(layer_space_config=None, atlas_epochs=3, space_dim=8, space_lr=5e-2, active_q=0.75, contrast_method="softmax_ce", cluster_metric="cosine", k_min=None, k_max=None, top_cluster_fraction=0.5, min_active_clusters=1, attribution_mode="selectivity", energy_mode="abs", forward_fn=None)`:
    - `attribution_mode`: `"selectivity" | "contrastive" | "raw"`.
    - `energy_mode`: `"abs" | "relu"`.
    - `forward_fn`: optional custom `(model, batch, device) -> output` forward hook for non-standard batch layouts (dict batches are also unpacked automatically).
    - Raises `ValueError` on one-shot iterators/generators when a loader must be iterated more than once (`atlas_epochs > 1`, or the reference loader in `"selectivity"` mode).
  - `fit_atlas(model, dataloader, target_layers=None) -> (positions_by_layer, clusters_by_layer)`: Fits `LayerSpace` + `ModularClusterKmeans` on activations captured by a zero-mutation `ModelProbe` (`mode="fx"`, or `"async_hook"` when `forward_fn` is set; falls back to `async_hook` if FX tracing fails). Supports 2D Linear, 3D Sequence, and 4D Conv2d activations; caches `last_positions`, `last_clusters`, and the last epoch's unit energy, which `discover`/`discover_subtasks` reuse when passed the same loader object (saving one pass).
  - `discover(model, dataloader, target_layers=None, mask_name="atlas", **kwargs) -> SubnetworkMask`.
  - `discover_subtasks(model, reference_dataloader, subtask_dataloaders, target_layers=None) -> Dict[str, SubnetworkMask]`.
  - Decoupled attribution & sparsity sweeps: `attribute_from_clusters(...)`, `attribute_from_unit_energy(...)`, `sweep_fractions(clusters_by_layer, unit_energy, fractions, ...) -> List[SubnetworkMask]`.
  - `strip_output_layer(model, masks) -> str | None` (static): removes the last maskable layer from every mask (and its `scores`) in place; returns its name, or `None` if the model has ≤ 1 maskable layer.
  - `calibrate_masks_for_retention(model, clusters_by_layer, raw_masks, subtask_dataloaders, eval_fn, *, target_retention_ratio, candidate_fractions=(0.30, …, 1.00), exclude_output_layer=True) -> (masks, chosen_fractions)`: post-hoc calibration picking, per subtask, the sparsest cluster fraction whose retained accuracy is `>= target_retention_ratio * base_acc`. Fractions are tried in ascending order; if none reaches the target the largest is used; empty `candidate_fractions` raises `ValueError`. Masks with `scores=None` are copied (output layer stripped) and omitted from `chosen_fractions`. Subtask loaders must be re-iterable.

### `benchmarks.py`
- **`default_eval_accuracy(model, dataloader) -> float`**: Default classification accuracy evaluator.
- **`make_accuracy_fn(dp, subtask=None)`**: Returns a task-aware accuracy evaluator supporting both integer classification and multi-digit `AddMulDataProvider` / `TupleArithmeticDataProvider` (`target_mode="digits"`).
- **`resolve_subtask_criterion(dp, subtask=None) -> nn.Module`**: Returns the exact task loss criterion (including single-tuple `TupleArithmeticLoss` for `tuple_*` subtasks in `"digits"` mode).
- **`SubnetworkEvalResult`**: Dataclass recording accuracy across all 5 ablation modes, `off_target_zero_ablate`, active/total/masked unit & weight counts/sparsities, `selectivity` property, and `to_flat_dict()`.
- **`BenchmarkReport`**: Dataclass holding `dataset_name`, `model_arch`, `baselines`, `results`, `alignments`, and `metadata`, with `to_dict()`, `summary_metrics()` (for Ax HPO), `save_json(path)`, and `save_csv(path)`.
- **`ModularityBenchmark(eval_fn=default_eval_accuracy, modes=("retain", "zero_ablate"), bias_mode="keep", seed=42)`**:
  - `evaluate_mask(model, mask, target_loader, *, method, subtask, baseline_accuracy=None, off_target_loaders=None, bias_mode=None) -> SubnetworkEvalResult`. A `complement_sampled` that cannot be drawn (mask > 50 % of a layer) is recorded as `None` with the reason in `metadata["mode_errors"]` instead of aborting.
  - `compare_methods(model, masks_by_method, subtask_loaders, *, dataset_name="unknown", model_arch="unknown", reference_method="atlas", metadata=None, eval_models=None) -> BenchmarkReport`: Supports single masks or sparsity-sweep sequences and computes cross-method unit/weight IoU and overlap against `reference_method`. `eval_models` maps a method to the model its masks are scored on (e.g. an untrained control's `evaluation_model`).
- **`CompositionalAblationBenchmark(eval_fn=default_eval_accuracy, modes=("retain", "zero_ablate", "complement_sampled"), bias_mode="keep", seed=42, chance_level=None)`**: Lepori et al. (NeurIPS 2023) 6-split compositional ablation matrix evaluator. `run(model, compositional_dp, discoverers, *, target_layers=None, subtask_a=None, subtask_b=None, ablate_a=None, ablate_b=None, discover_split="train", eval_split="test", dataset_name=None, model_arch="unknown")` discovers masks on `subtask_A`/`subtask_B` **train** loaders, evaluates the full set algebra `A`, `B`, `A & B`, `A | B`, `A - B`, `B - A` on every split's **test** loader (on `disc.evaluation_model(model)`), and records double-dissociation selectivity & telemetry in `BenchmarkReport.metadata["compositional_summary"]`. Zero-ablation accuracies are clamped to `chance_level` before differencing (paper footnote 13; `None` → `1 / dp.num_classes`). `"zero_ablate"` must be in `modes`.
- **Structural & Control Metrics**:
  - `compute_mask_sharing(masks, full_mask=None) -> dict[str, Any]`: Csordás et al. multi-task mask sharing `|M_i & (OR_{j != i} M_j)| / |M_i|` and optional `remaining_vs_full`.
  - `evaluate_stability(discoverer_factory, model, dataloader, seeds=(0, 1, 2), target_layers=None) -> dict[str, Any]`: Seed-to-seed stability IoU (native, unit, and per-layer) across independent discovery runs.
  - `pairwise_mask_stability_iou(masks_per_seed, *, use_unit_mask=True) -> float | None`: mean pairwise IoU across seeds for subtask masks shared by every seed (projected to unit masks by default).
  - `evaluate_half_mask_control(model, mask, target_loader, eval_fn=default_eval_accuracy, *, mode="retain", bias_mode="keep", seed=42) -> dict[str, float]`: Csordás half-mask control comparing `full`, `first_half`, and `second_half` masked layers.
  - `compute_confusion_delta(cm_untainted, cm_masked, removed_class) -> dict[str, float]`: Zero-row-safe class-removal confusion matrix delta metrics (`target_recall_drop`, `retained_acc_delta`, `off_target_leakage`, `frobenius_norm`).

### `grouping_eval.py`
Standard test battery for module / grouping / clustering results on FC models (design: AtlasCompose `space/GROUPING_BATTERY_DESIGN.md`). A `Grouping` holds unit labels (layer -> `(out,)`) or weight labels (layer -> `(out, in)`), `-1` = noise, `scope="layer"` (group = `(layer, label)`) or `"model"` (one label across layers), optional `sample_usage` `(N, G)` + `sample_labels`. `EvalContext(model, fit_loaders, test_loaders, layers=None, eval_fn=default_eval_accuracy, protocol=None, max_eval_samples=2048, lesion_eval=None)`: fit = val split (masks, own labels), test = scoring; one capture pass is cached.
- Tests (one public function each): `eval_masks` (block masks by usage lift calibrated to `retention`, fine weight masks = block pruned by `|w| E|x|` via `prune_mask_to_retention`; scored by `ModularityBenchmark(mask_policy="both")`; keys `lepori_single` / `lepori_split`, headline `masks.fine.summary.lepori_single`; null = random masks of equal size per layer), `eval_lesions` (`sel` = mean own-label drop − mean other drop, own = lift ≥ `own_lift` on fit; `drop_range` secondary; random-set null; `sel_gain`, sign-flip `p_sign`), `eval_structure` (`coact_contrast`, `flow_conc`, `usage_ami` vs `n_shuffle` within-layer shuffles; `costly`: mask and lesion headlines vs `n_shuffle_costly` shuffles), `eval_agreement` (+ `eval_sample_agreement`; AMI/ARI per layer, permutation null, Fisher `p_combined`), `eval_stability` (pairwise AMI across method seeds, `pairwise_mask_stability_iou`), `eval_location`, `eval_redundancy` (unused, transitive co-occurrence merge, Jaccard minus chance). `run_battery(grouping, ctx, cfg, *, tests=None, references=None, seeds=None) -> dict` (JSON-serialisable; keys `grouping`, `config`, `noise`, one per test run).
- Rules: noise is in no group, never drawn by a control, reported under `noise`; random controls draw alive elements (unit mean |a| > 0; weight ≠ 0 reading an active input) outside the tested set (capped, shortfall in `null_short`); the output layer is never shuffled; every null is a `NullStat` with `z` and `p = (#{null ≥ value} + 1) / (n + 1)`. Defaults: 10 random masks / lesion draws, 100 shuffles, 3 costly shuffles, 200 permutations.
- Gotcha: with own labels chosen by lift, even a random grouping gains a little selectivity over the random-set lesion null (its own units lean to its own label by chance); the costly shuffle null is the one that separates groupings.

### `benchmark_cli.py`
- **`python -m positronixlab.tasks.benchmark_cli`** (`build_arg_parser()`, `run_benchmark_cli(argv=None) -> BenchmarkReport`): Lightweight CLI runner for head-to-head Atlas vs. Csordás / NeuroSurgeon / Random benchmarks with `--dataset`, `--model`, `--checkpoint`, `--methods`, `--modes`, `--bias-mode`, `--seed`, `--device`, and `--output-dir` (writes `report.json` and `report.csv`). Discovers per subtask on **train**, evaluates on **test** (`val` if absent). Budgets default to the papers: `--csordas-steps 20000`, `--ns-epochs 90`, `--ns-l0-lambda 1e-8`, `--ns-lr 1e-2`, `--atlas-epochs 3`; `--epochs N` overrides all of them (smoke runs only).

---

## Retired Prototype (`compositionality/`)

Retired method, kept for the record (see `docs/methods/METHODS_GUIDE.md`); import by full path. `AtlasCheck` observes layers with plain forward hooks (`_ForwardLayerHooks`: maskable layers + `infer_activation_types`) since `ModularObserver` was removed:
- **`atlas_check.py`**: `Distribution` ABC, `DiscreteDistribution`, `TensorDistribution`, `AtlasCheck` (`run()`, `extract_weightmasks(threshold=0.0)`, `modularity_score(kld_target='y')`).
- **`weightmask_check.py`**: `WeightmaskCheck`, `MultiClassWeightmaskManager`, `WeightMaskCriterion`, `WeightMasksMetrics`.
- **`compositionality.py`**: `StaticMaskApplier`, `CompositionalityCheck`, `CompositionalityPipeline`.

The earlier prototype bugs (key/shape mismatch with `StaticMaskApplier`, leaked `AtlasCheck` hooks, `WeightmaskCheck` epoch/NaN/`requires_grad` issues) are fixed; remaining low-priority items are in [`reports/open/tasks_analysis.md`](../../reports/open/tasks_analysis.md). Prefer the unified API (`AtlasDiscoverer`, `CsordasGumbelDiscoverer`) for new work.
