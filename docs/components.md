# PositronixLab Components

High-level overview of the core subsystems in `positronixlab`. For detailed architecture and usage guides, see the per-module `*_SYSTEM.md` and `*_USAGE.md` documents under `docs/<module>/`.

## Core Atlas Pipeline

### `modelprobe` *(Observer v2)*
Zero-mutation observation and intervention for arbitrary PyTorch `nn.Module`s (`docs/modelprobe/MODELPROBE_SYSTEM.md`, `MODELPROBE_USAGE.md`):
- `ModelTopology` & `LayerFilter`: unified layer discovery/metrics (`extract_layer_metrics`), true tensor-ID dataflow DAG tracing (residual skips, parallel branches, in-place op detection), and Cytoscape export.
- `FXTap` / `FXTapWrapper`, `AsyncHookTap`, & `BlockingHookTap`: `torch.compile`-native external FX side-taps (zero graph breaks, clean `state_dict()`), O(1) non-blocking eager hooks, and synchronous forward/backward intervention hooks.
- `ActivationBus` & `LayerPort`: async worker + dedicated CUDA side-stream + pinned D2H staging with pluggable backpressure (`UnboundedPolicy`, `BoundedPolicy`, `ExternalPacingPolicy`).

### `modularobserver` *(Legacy Observer v1)*
Non-invasive observation of arbitrary PyTorch models (`nn.Linear`, `nn.Conv*d`, `nn.RNN`/`LSTM`/`GRU`, attention/projection layers):
- `ModelMapper`: static + `TorchFunctionMode` dynamic computation-graph tracing and Cytoscape export.
- `ModularObserver` & `LayerObserver`: configurable forward/backward hook registration without modifying the base model's gradient graph.
- `ActivationCache`: disk-backed activation recording (`reduce_activation_2d`, `infer_layer_info`) for offline atlas training.

### `spacemath` & `modularspace`
Projects computation units (CUs — neurons, channels, or heads) into a decoupled embedding space where functional computational groups (CGs) emerge via contrastive learning:
- `spacemath`: modular primitives for functional scoring (`[-1, 1]`), weighting, contrastive kernels (InfoNCE, SimCLR, margin), regularization/repulsion losses (global, cluster, SIGReg, VICReg), and `torch.compile`-accelerated kernels.
- `modularspace`: `LayerSpace`, `LayerSpaceConfig`, `SpaceStep`, 8 presets (`PRESETS`), `SpaceEarlyStopper`, `ModularSpace`/`ModularOverSpace`, and `ClusterTracker` (`ClusterIdentityTracker`).

### `modularcluster`
Adaptive clustering and identity tracking over CU embeddings:
- `ModularClusterKmeans` & `ModularClusterKmeansStream`: FAISS-backed adaptive K-Means with silhouette-based `k` selection (supporting optional `silhouette_sample_size` subsampling).
- `StreamingClusterTracker`: Hungarian-matched persistent cluster IDs across streaming updates.

## Evaluation & SOTA Baselines

### `tasks` & `baselines`
Unified contract for discovering, applying, and benchmarking functional subnetworks:
- `tasks`: `SubnetworkMask`, non-destructive `MaskApplier` (`retain`, `zero_ablate`, `random_ablate`, `randomly_sampled`, `complement_sampled`), `AtlasDiscoverer` (incl. `calibrate_masks_for_retention`, `strip_output_layer`), `RandomMaskDiscoverer`, `UntrainedModelBaseline`, `ModularityBenchmark`, `CompositionalAblationBenchmark`, `pairwise_mask_stability_iou`, and `benchmark_cli`.
- `baselines`: SOTA adapters, models, datasets, and discoverers for **Csordás et al.** (`CsordasGumbelDiscoverer`), **Lepori et al.** (`ContinuousSparsificationDiscoverer`), and **NeuroSurgeon** (`NeuroSurgeonDiscoverer`), plus `ModelLoader`, `DataProviderLoader`, and `CheckpointStore`/`BaselineArtifactLoader`.

## Models, Datasets & Training

### `dataprovider`
`DataConfig`, `DataProvider`, `CompositionalDataProvider`, `DataProviderFactory`, `FastTensorLoader`, `DatasetComplexity` (`compute_complexity`, `suggest_nas_priors`), and 16 built-in datasets (MNIST, Fashion-MNIST, CIFAR-10/100, Iris, Covertype, Higgs, Add/Mul, Tuple Arithmetic, Permuted MNIST, SCAN, DeepMind Math, Class Removal, CVR Odd-One-Out, CVR SimCLR, SynEval).

### `metamodel` & `deeplearning`
- `metamodel`: `MetaModelConfig`, `BaseModel`/`MetaModel` (FC, CNN, DeCNN, RNN builders), `MetaCriterion`/`MetaMetric`, and `MetaTransform`.
- `deeplearning`: `TrainConfig`, `DeeplearningBase`, `DeeplearningTrain` (with `EarlyStopping` and phase-validated callbacks), and `DeeplearningEval`.

## Experiments, Orchestration & Visualization

### `pipeline`, `template`, & `nas`
- `pipeline`: `BaseConfig` (composable YAML/JSON dataclass configs), `PipelineConfig`/`V1`/`V2`, `PipelineOptions`, and `parallelazy`-backed `Pipeline` ABC.
- `template`: `TemplateBase`, `TemplateVariant`, `TemplateFactory`, dataset templates, `TemplateAtlasV2`, and SOTA templates (`TemplateSotaAddMul`, `TemplateSotaCVR`, `TemplateSotaSynEval`).
- `nas`: Ax 1.3+ multi-objective `Experiment` (with `max_consecutive_failures`), `TrialConfig`, and `TrialPipeline` (with `ResourceMonitor` telemetry).

### `stats`, `modularui`, & `utils`
- `stats`: streaming `Reducer`s (`Last`, `Ema`, `Mean`, `Window`, `Displacement`), `DisplacementFilter`, `UmapProcessor`, `OverallProcessor`, `Stream`, and paired/summary statistics (`hypothesis.py`: `mean_std_ci95`, `paired_ttest_p`, `paired_cohens_d`, `pearson_r`).
- `modularui`: thread-safe Dash/Plotly/Cytoscape live dashboard (`ModularUI`, `UILocks`, layouts, docks, components, plots).
- `utils`: seeding, `session_path`, `save_data`/`load_data`, `atomic_write_json`, `to_plain_python`, `ResourceMonitor` telemetry, and tensor helpers.
