## Keeping this file current
Last synced: d37f31c

At the start of every session:
1. Find commits since the last sync: `git log --oneline <Last synced hash>..HEAD`
   and `git diff --stat <Last synced hash>..HEAD`.
2. If those changes touched modules described below, check those sections against the
   code and fix anything stale. If nothing relevant changed, skip this.
3. Update `Last synced` only after a real review, not for unrelated edits.

Self-healing (any time during a session):
- If you find anything in this file that is wrong, outdated, or misleading, fix it
  immediately in the same session, even if unrelated to your current task.
- If you wasted effort rediscovering something a future agent would also have to
  rediscover (a gotcha, a hidden invariant, a command that needs special flags),
  add one concise line for it.
- Resolve `TODO(verify)` items when you can confirm them from code; otherwise leave
  them and ask the user.

At the end of every session:
- Review `git diff` of this session and propose edits to this file. Add only what
  meets the bar above. Remove stale or redundant lines. Prefer deleting or shortening
  over adding. Keep the file under ~150 lines.
- Do not log individual changes; git history does that.
- Commit AGENTS.md changes in their own commit: "docs: sync AGENTS.md".

---

## Purpose
`positronixlab` (Python `>=3.12`, PyTorch) is a research framework providing the math, datasets, models, SOTA baselines, and tools to build a vector-space "brain atlas" for mapping, isolating, and understanding emergent functional modularity in neural networks. It projects computation units (CUs/neurons) into a decoupled embedding space via contrastive learning on forward activations, clusters CUs into computational groups (CGs), tracks cluster identities over time, benchmarks against Csordás & Lepori/NeuroSurgeon weight-masking SOTA, and supports Ax 1.3+ multi-objective NAS and live Dash visualization.

## Role in the ecosystem
Split from a single monorepo into 4 sibling repos (plus SOTA reference symlinks under `libs/`):
- **`../parallelazy`** (installed editable in `.venv` as `0.2.1`): standalone multiprocess worker/plugin framework (spawn/pipes, topic pub/sub, shared env, logging). Do not reimplement plugin runtime or IPC here.
- **`../parallelazy-vscode`**: VS Code extension bridging `debugpy` for `spawn`ed worker processes.
- **`positronixlab` (this repo)**: reusable library only (spaces, math, observer, clustering, datasets, models, SOTA baselines, NAS, stats, UI components).
- **`../AtlasCompose`**: application repo combining `positronixlab` and `parallelazy`.
- **`libs/`**: reference symlinks (`are_neural_nets_modular`, `Compositional_Subnetworks`, `NeuroSurgeon`, `parallelazy`).

## Directory map
- `positronixlab/` — Pure library source code (no `tests/`, `docs/`, `examples/`, or `legacy/`):
  - `spacemath/` — Modular primitives (`scoring.py`, `contrast.py`, `forces.py` (bounded push/pull, cluster spacing), `weighting.py`, `losses.py` (incl. level regularisers), `reducers.py`, `space_type.py`, `sigreg.py`, `uniformity.py`, `spectral.py`), `types.py` (`LayerType`/`ActivationType`), `common.py` (`torch.compile` wrappers, tensor helpers, `effective_rank`), and the retired v1 `SpaceMath` (`spacemath.py`, full path only).
  - `modularspace/` — `LayerSpace`, `LayerSpaceConfig`, `SpaceStep`, `SpaceEarlyStopper` (`early_stopping.py`), `presets.py`, retired v1 `ModularSpace` (`modularspace.py`, full path only), `ClusterIdentityTracker` (`cluster_identity.py`) and the model space `ModelSpace`/`ModelSpaceConfig` (`modelspace.py`; cluster scores in `spacemath/cluster_scores.py`, readout in `tasks/model_readout.py`).
  - `modelprobe/` — Observer v2 (zero `parallelazy` dep): `ModelTopology` (unified `LayerFilter`/`extract_layer_metrics`, tensor-ID dataflow DAG + in-place op detection), `ActivationBus`/`LayerPort` (CUDA side-stream + `UnboundedPolicy`/`BoundedPolicy`/`ExternalPacingPolicy`), `FXTap` (`torch.compile`-native external FX wrapper), `AsyncHookTap`, `BlockingHookTap`, and `ModelProbe`.
  - `modularobserver/` — `ActivationCache` + `infer_activation_types`/`infer_layer_info` (`activation_cache.py`) and per-layer unit readouts `LayerReadout`/`infer_layer_readouts`/`make_readout_(tap_)transform` (`readout.py`); lazy-exported, no `parallelazy`. Observer v1 was removed; capture goes through `modelprobe`.
  - `modularcluster/` — Adaptive FAISS K-Means (`ModularClusterKmeans`), HDBSCAN (`ModularClusterHDBSCAN`), bisecting k-means with G-means stopping, streaming K-Means, `StreamingClusterTracker`.
  - `deeplearning/` — `TrainConfig`, `DeeplearningBase`, `DeeplearningTrain` (+ `EarlyStopping`), `DeeplearningEval`.
  - `metamodel/` — `MetaModelConfig`, `BaseModel`/`MetaModel`, `MetaCriterion`, `MetaTransform`.
  - `dataprovider/` — `DataConfig`, `DataReader`/`DataProvider`, `CompositionalDataProvider`, `DataProviderFactory`, `FastTensorLoader` (`fast_loader.py`), `DatasetComplexity`/`compute_complexity`/`suggest_nas_priors` (`complexity.py`), 16 concrete providers (incl. `ClassRemovalDataProvider`, `AddMul`, `TupleArithmetic`, `PermutedMnist`, `SCAN`, `Math`, `CVR`/`CVRSimCLR`/`SynEval`).
  - `tasks/` — Shared evaluation contract (`SubnetworkMask`, `MaskApplier`, `SubnetworkDiscoverer`, `RandomMaskDiscoverer`, `UntrainedModelBaseline`), PositronixLab's `AtlasDiscoverer` (incl. `calibrate_masks_for_retention`, `strip_output_layer`), count-based cluster readout + exact retention calibration (`cluster_readout.py`), FC edge (weight-mask) readout gated by unit/cluster activity lift + per-layer calibration, baseline pruning to a retention target, growing a mask that misses it (`grow_mask_to_retention`, per layer) and `removal_report`, warm-start calibration from the most similar calibrated label (`edge_masks.py`; the module is not named `edge_readout`, which would shadow the lazily exported function), composition readout: unit partitions (`build_partition`: Atlas, shuffled, bottom-up hierarchy, Rényi-2 routing-information refinement, lower-module combinations, NMF flow components) and per-label masks over the hops between modules of consecutive layers (`composition.py`), `ModularGate` forward/backward gating for Atlas-aided training (`modular_training.py`, on hold), co-activation graphs / Q / reference clustering (`coactivation.py`), `ModularityBenchmark` / `CompositionalAblationBenchmark` + SOTA protocol metrics (`protocol_metrics`: Lepori score, Csordás Table 1, class-removal drops), random-control and structural & stability metrics (`benchmarks.py`, incl. `pairwise_mask_stability_iou`), the standard grouping test battery (`grouping_eval.py`: `Grouping` → 7 tests with fixed nulls, `run_battery`), `benchmark_cli.py`, and `compositionality/` (retired prototype, full paths only).
  - `baselines/` — External SOTA works organized by paper (`csordas/`, `lepori/` (models, datasets), `neurosurgeon/` (the Lepori baseline, authors' NeuroSurgeon only)) + shared `ModelLoader` (`save`/`load_bundle`/`load`/`infer_kwargs`), `DataProviderLoader`, `CheckpointStore`/`BaselineArtifactLoader` (`artifacts.py`), `SOTAModel`, `CompositionalDataProvider`.
  - `pipeline/` — `BaseConfig` (`config.py`, YAML/JSON + tuple & PEP 604 optional coercion), `Pipeline` ABC (wraps `parallelazy.PluginManager`), `PipelineOptions` (`pipeline_options.py`, lazy; `heartbeat_sec` stall watchdog with `Heartbeat`/`StalledError`), `PipelineConfig` (zero `parallelazy` dep); legacy `pipeline_config_v1.py` kept unexported only for the retired `ModularSpace`/`AtlasCheck`.
  - `hpo/` — Ax 1.3+ hyperparameter (and architecture) search: `Experiment` (early stopping via `ProgressReporter`, `failures.csv`), `TrialConfig`, `TrialPipeline`.
  - `template/` — `TemplateBase`, `TemplateVariant`, `TemplateFactory`, dataset templates, `TemplateAtlasV2` + SOTA templates (`template_sota.py`).
  - `stats/` — `Reducer` (`Last`/`Ema`/`Mean`/`Window`/`Displacement`), `Processor` (`Umap`/`Overall`), `DisplacementFilter`, `Stream`, and paired/summary statistics (`hypothesis.py`: `mean_std_ci95`, `paired_ttest_p`, `paired_cohens_d`, `pearson_r`).
  - `modularui/` — Thread-safe Dash/Plotly/Cytoscape view store (`ModularUI`, `UILocks`, `layouts`, `docks`, `components`, `plots`).
  - `utils/` — Misc helpers (`process_start_spawn`, `seed_everything`, `session_path`, `save_data`/`load_data`, `atomic_write_json`, `to_plain_python`), `layers.py` (`MASKABLE_LAYER_TYPES`, `get_maskable_layer_names`, `unpack_batch`: shared low-level helpers, re-exported by `baselines`/`tasks`), and `ResourceMonitor` (`telemetry.py`).
- `.github/workflows/` — Release only, no CI: `publish.yml` (push to `release` branch) calls `release.yml` (GitHub release), then publishes missing releases to PyPI (trusted publishing); `sync-pypi.yml` is a manual-only copy of that sync. Run lint/type/tests locally.
- `PONNYTAIL_PLAYBOOK.md`, `PROFILING_PLAYBOOK.md` — generic agent playbooks (cleanliness refactoring, performance profiling); findings land in `reports/open/`.
- `tests/` — Unit tests mirroring `positronixlab/` (`pytest.ini` sets `testpaths = tests`).
- `docs/` — Per-module `*_SYSTEM.md` / `*_USAGE.md` docs, Ax guides, `components.md`, and media. `docs/methods/`: methods guide by mechanism (what to use for what, limits, status), append-only attempts log (every tried approach, including negative results), and literature surveys.
- `examples/` — Standalone runnable CPU examples per module (incl. `examples/tasks/example_atlas_vs_sota.py`).
- `reports/` — `reports/open/` (still-open per-module items, `code_cleanliness_analysis.md`, `performance_profiling_report.md`, `SOTA_fidelity_audit.md`) and `reports/solved/` (archived resolved issues, one `*_solved.md` per module).

## Key abstractions and invariants
- **Decoupled space graph**: `ModularSpace`/`LayerSpace` never backprop into the main model. Activations are detached, mapped to `[-1, 1]` scores, and optimized per-layer with dedicated Adam optimizers on `positions: [num_cus, modular_space_size]`.
- **Composable configs & lazy exports**: `pipeline/config.py:BaseConfig` underpins `DataConfig`, `TrainConfig`, `MetaModelConfig`, `LayerSpaceConfig`, and `TrialConfig`. `baselines`, `dataprovider`, `metamodel`, `modularobserver`, `modularspace`, `modularui`, `hpo`, `pipeline`, `tasks`, and `template` use PEP 562 lazy `__getattr__` (and `if TYPE_CHECKING:` for `PipelineConfig`) so standalone ML/SOTA imports never require `parallelazy`, `ax-platform`, `dash`, `torchsummary`, `pandas`, or `requests`.
- **Unified baselines contract**: `positronixlab.baselines` (`ModelLoader`, `DataProviderLoader`, `csordas/`, `lepori/`, `neurosurgeon/`) and `positronixlab.tasks` (`SubnetworkMask`, `MaskApplier`, `AtlasDiscoverer`) allow apples-to-apples comparison of Atlas, NeuroSurgeon, and Csordás Gumbel-Sigmoid on identical models and datasets.
- **NeuroSurgeon import quirk**: `libs/NeuroSurgeon` has an undeclared `torchmetrics` import in `Probing`; `baselines/neurosurgeon/adapter.py` automatically bypasses `Probing` so `Models` and `Masking` work without `torchmetrics`.
- **No import side effects**: importing does not set matmul precision or patch `torch.Tensor`; apps opt in to TF32 with `spacemath.set_fast_matmul()` and use `zclamp(_)`/`spow(_)` as functions. `torch.compile` wrappers compile lazily and only for non-CPU calls (`POSITRONIXLAB_COMPILE=0` disables, `POSITRONIXLAB_COMPILE_CPU=1` compiles on CPU; set `TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR` under `/tmp` in read-only-home environments).
- **CUDA multiprocessing**: `DataReader` selects `fork` only if CUDA is uninitialized, otherwise `spawn`; `utils.process_start_spawn()` enforces `spawn`.

## Commands
- Environment: `.venv/bin/python` (Python 3.12, editable install).
- Full test suite: `CUPY_CACHE_DIR=/tmp/cupy_cache TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache .venv/bin/pytest -q` (runs all suites under `tests/`; `CUPY_CACHE_DIR` is needed in read-only-home sandboxes when `cuml`/`cupy` is installed; requires access to sibling `../parallelazy` and `libs/NeuroSurgeon` for full pass).
- Baselines & Atlas tests only: `TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache .venv/bin/pytest tests/baselines tests/tasks/test_masks_and_discoverers.py tests/tasks/test_atlas_discoverer.py tests/tasks/test_sota_benchmarks.py -v`.
- Head-to-head Atlas vs SOTA CPU benchmark: `.venv/bin/python examples/tasks/example_atlas_vs_sota.py`.
- Lint & type checks: `ruff check positronixlab tests` (`ruff` is the user-level `~/.local/bin/ruff`, not in `.venv`), `.venv/bin/pyright` (0 errors; mypy was dropped).
- Archived pre-cleanup snapshot: git tag `archive/pre-cleanup`.

## Conventions and gotchas
- Keep `drop_last=True` as the default across `DataProvider`/`DataReader` splits (`drop_last=False` causes partial-batch crashes downstream).
- Importing anything under `modularcluster` (even `modularcluster.labels`) runs its `__init__`, which loads FAISS: low-level modules (`spacemath`, `modularspace`) inline the `-1` noise rule instead.
- Import layering: low-level modules (`dataprovider`, `modelprobe`, `modularobserver`, `spacemath`, `stats`, `utils`) must not import `baselines`/`tasks` at module level (cycle via `tasks.atlas_discoverer` → `activation_cache`); put shared helpers in `utils/layers.py`.
- Retired methods (v1 `SpaceMath`, `ModularSpace`, `tasks/compositionality/`, `loss_centers_repulsion`) stay in the library for the record: unexported, unused by presets/templates/pipelines, tested, listed as `retired` in `docs/methods/METHODS_GUIDE.md`. Only plumbing gets deleted.
- `SubtaskSplit` exposes `train_loader()`/`val_loader()`/`test_loader()` methods, not `.train`/`.val`/`.test` attributes; use `tasks.benchmarks.resolve_split_loader(obj, split)`. Test fakes with `SimpleNamespace(val=...)` once hid this.
- SOTA comparisons must discover masks on **train** and evaluate on **test**; remaining fidelity gaps vs the original Csordás/Lepori/NeuroSurgeon code are tracked in `reports/open/SOTA_fidelity_audit.md`.
- FC capture + scoring is pinned bit-for-bit by `tests/modularobserver/test_fc_readout_golden.py`: never regenerate the fixture to make a change pass. Dense layers capture raw output (activation applied by the scorer); conv layers are read per channel at capture (BN eval → activation → `conv_mean`/conv reducer) and scored with `pre_reduced=True`. `reduce_activation_2d`/`make_2d_reducer` still plain-mean conv maps (compat only).
- Unit masks (Atlas) silence activations through forward hooks at the readout point; `bias_mode` and `ablate_norm` act on weight masks only. Random controls (`randomly_sampled`/`complement_sampled`) sample as many elements as the ablated set (the exclusive part under `split`).
- `stats/common.py:_as_tensor()` may return a view over recycled IPC/cudagraph buffers; callers retaining values must `.clone()`.
- All 92 original `xfail` bugs are resolved (0 `xfail`s in `tests/`); remaining non-`xfail` items are tracked under `reports/open/`.

## Do not touch
- Non-code / generated / fixtures: `draft/`, `papers/`, `data/`, `positronixlab.egg-info/`, `.obsidian/`, `examples/modularui/dump/data.pickle`, `examples/tasks/compositionality/{all_vars.pkl,trained_model.pth}`.
