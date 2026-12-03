# PositronixLab Code Cleanliness & Simplification Analysis

> **Scope**: 129 Python files, **29,512 LOC** under `positronixlab/` (excluding vendored `baselines/lepori/_cvr_gen/`, 3,348 LOC), audited at commit `dac3f75` (`positronixlab 0.1.3`).
> **Baseline**: `ruff check positronixlab tests` (0 errors); `.venv/bin/mypy` (0 errors across 129 files); `.venv/bin/pyright` (0 errors, 18 warnings — mostly `reportUnsupportedDunderAll` on PEP 562 lazy `__init__.py` modules); `pytest -q` (622 passed, 3 failed in `tests/nas/test_nas.py` due to sandbox isolation from sibling `../parallelazy`).
> **Project Profile**: Research ML/PyTorch library (`requires-python = ">=3.12"`, SemVer `0.1.x`) consumed by sibling app repo `../AtlasCompose` (not mounted in this sandbox, so public API removals are treated as **Tier C** with PEP 562 deprecation shims).

---

## Executive Summary

PositronixLab is structurally healthy (0 lint/type errors, 0 `xfail`s, strong PEP 562 lazy isolation on most packages, and solid test coverage), but rapid evolution across v1→v2 architectures (`modularobserver` → `modelprobe`, `SpaceMath`/`ModularSpace` → `LayerSpace`/`SpaceStep`, `tasks/compositionality` → `tasks/masks` + `AtlasDiscoverer` + `baselines/`) has left **~3,100–3,800 LOC (~10–13% of the library)** of removable duplication, dead code, and superseded v1 scaffolding, plus **7 verified latent bugs** (including 4 high-severity issues).

- **Immediate safe savings (Phases 1–2, Tier A/B — zero public API breakage)**: **~1,200–1,450 LOC** via dead-code pruning, stdlib Python 3.12 modernization, and internal boilerplate consolidation (`ModularClusterKmeans` vs `Stream`, `LayerSpace.__init__` vs `SpaceStepSpec`, torchvision providers, `SubtaskSplit` builders, discoverer AMP/parametrize scaffolds, `complexity.py` k-NN helpers).
- **Structural retirement savings (Phase 3, Tier C — minor release with deprecation shims)**: **~1,900–2,350 LOC** by retiring superseded v1 layers (`tasks/compositionality/`, legacy `modularobserver` v1, legacy `SpaceMath`/`ModularSpace`) after verifying `../AtlasCompose` consumer imports.

### Module-by-Module Scorecard

| Module | Files | LOC | Cleanliness | Top Opportunity |
| :--- | ---: | ---: | :---: | :--- |
| `dataprovider` | 22 | 6,951 | B- | Consolidate 4 torchvision providers (~140 LOC), 6× `SubtaskSplit` kwargs, `complexity.py` k-NN/to_dict (~130 LOC), and fix lazy-norm bypass bug |
| `baselines` | 16 | 4,717 | B | Share `parametrize`+AMP loop across Csordás/Lepori (~75 LOC), collapse 7 CVR/SynEval dataset wrappers (~100 LOC), add PEP 562 lazy `__init__.py` |
| `tasks` | 10 | 3,246 | B- | Fix `CompositionalAblationBenchmark`/`benchmark_cli` `SubtaskSplit` bug; retire superseded `tasks/compositionality/` (836 LOC); dedupe `MaskApplier` weight/bias switch |
| `spacemath` | 10 | 1,993 | B+ | Retire/deprecate legacy `spacemath.py` (274 LOC); dedupe `reduce_linear`/`reduce_seq_mean` & contrast logit blocks; `StrEnum` + `torch.trapezoid` |
| `modelprobe` | 5 | 1,975 | A- | Unify `BlockingHookTap._wire_*` (~40 LOC); fix `ActivationBus.close()` pool-clear race; keep CUDA side-stream & FX guardrails intact |
| `modularspace` | 9 | 1,808 | B | Collapse `LayerSpace.__init__` 30-field duplication via `SpaceStepSpec.from_config` (~150 LOC); fix `modularspace/__init__.py` lazy cache; retire `ModularSpace` (169 LOC) |
| `modularui` | 7 | 1,691 | B | Delete dead `PLOTS_SPACELOSS_KEYS`, `UILocks.spaceloss`, `homedir()` (drops `flask` dep!), redundant `self.reset()`; dedupe bisect lookup |
| `modularobserver` | 5 | 1,162 | C+ | Superseded by `modelprobe` (keep `ActivationCache`); delete dead `LayerObserver` hook attrs & `latest_graph_dict`; replace `_DummyContext` with `nullcontext` |
| `nas` | 4 | 953 | A- | Fix transitive `PipelineOptions` import; reuse `utils.atomic_write_json` in `TrialResult.save` & `export_best` |
| `modularcluster` | 4 | 914 | C+ | Merge 95%-duplicated `ModularClusterKmeans` and `ModularClusterKmeansStream` (~250 LOC saved + reconciles diverged edge-case fixes) |
| `template` | 9 | 862 | B+ | Fix `TemplateHiggs` `'elu'` crash; fix transitive import in `template_mnist.py`; delete redundant `TemplateFC` range; `StrEnum` for `ParameterType` |
| `stats` | 7 | 767 | A- | Dedupe `DisplacementFilter` vs `DisplacementReducer` (~20 LOC); unify locking contract across reducers |
| `metamodel` | 4 | 670 | B- | Fix `BaseModel.save()` delete-before-write data loss bug, `'elu'` activation, and regression `f1_score` default; dedupe `last_{input,output}_layer` |
| `pipeline` | 7 | 604 | B | Dedupe 48-line config overlap in `PipelineConfigV1`/`V2` (already drifted from `LayerSpaceConfig`); add `if TYPE_CHECKING:` to `__init__.py` |
| `utils` | 3 | 602 | B+ | Audit 13 zero-internal-caller legacy helpers against `AtlasCompose`; remove pre-3.9 `hashlib` fallback & redundant inner imports |
| `deeplearning` | 5 | 588 | B | Fix `model.device` crash on plain `nn.Module` & missing `else:` in batch unpack; fix `tqdm.asyncio` import & root `logging.info` |

---

## 1. High-Impact Simplifications (Boilerplate & Duplication)

### 1.1 Merge `ModularClusterKmeans` and `ModularClusterKmeansStream` (~250 LOC saved)
- **Locations**: `positronixlab/modularcluster/modularcluster_kmeans.py:16-286` (293 LOC) vs `positronixlab/modularcluster/modularcluster_kmeans_stream.py:12-337` (337 LOC).
- **Evidence**: ~95% verbatim copy-paste (`_distance`, `_silhouette_score`, `_evaluate_k`, `_adaptive_search`, `predict`, `fit_predict`, `print_stats`, including identical typos `# added for eucledian` at `:88`/`:101` and `# not alwys >=0` at `:89`/`:102`). Worse, they have **diverged**: `ModularClusterKmeans._kmeans:125-139` supports `gpu=use_gpu` + `kmeans.assign(x_np)` while `Stream._kmeans:144-167` comments out GPU support and computes `_distance().argmin(dim=1)`; `Stream._compute_k_range:79-87` has `n < 2` and `k_min == 0` fixes missing from `ModularClusterKmeans:70-74`.
- **Simplification**: Fold warm-start options (`warm_start_k`, `k_search_radius`, `max_iter_override`, `_centroid_cache`) into `ModularClusterKmeans` and keep `ModularClusterKmeansStream` as a thin subclass/alias.

### 1.2 Collapse `LayerSpace.__init__` 30-Field Config Duplication (~150 LOC saved)
- **Locations**: `positronixlab/modularspace/layerspace.py:32-216` vs `positronixlab/modularspace/space_step.py:85-142`.
- **Evidence**: `LayerSpace.__init__` manually re-declares all 30 `SpaceStepSpec` fields as kwargs, calls `_pick(override, "modular_space_...", default)` 30 times (`:103-179`), duplicates `sigreg_target`/`vicreg_target` validation (`:153-161`, already validated in `space_step.py:318-320,347-349`), and manually re-packs all 30 fields into `SpaceStepSpec(...)` (`:181-213`), even though `SpaceStepSpec.from_config(config)` already exists.
- **Simplification**: Construct `base = SpaceStepSpec.from_config(config)` and apply only non-`None` keyword overrides via `dataclasses.replace(base, **overrides)`.

### 1.3 Unify 4 Near-Identical Torchvision Providers (~140 LOC saved)
- **Locations**: `dataprovider/cifar10_dataprovider.py:21-65`, `cifar100_dataprovider.py:21-65`, `mnist_dataprovider.py:21-65`, `fmnist_dataprovider.py:21-69`.
- **Evidence**: All four repeat the exact same `BaseTensorDataset` wrapping, 2-way `test_ds` split, and redundant `self.name = "..."` (already set from `plugin_name` in `DataProvider.__init__` at `dataprovider.py:397`).
- **Simplification**: Extract an internal `_TorchvisionDataProvider` base class while keeping all four public classes and module paths unchanged.

### 1.4 Consolidate `SubtaskSplit` Builders & `DataReader` Factories (~110 LOC saved)
- **Locations**:
  - 6× `SubtaskSplit` kwargs dict copy-pasted in `addmul_dataprovider.py:219-226`, `tuple_arithmetic_dataprovider.py:215-222`, `class_removal_dataprovider.py:90-97`, `cvr_oddoneout_dataprovider.py:237-244`, `syneval_oddoneout_dataprovider.py:212-219`, `math_dataprovider.py:741-749`.
  - 3× identical `DataReader(...)` builders in `SubtaskSplit.{train,val,test}_loader` (`dataprovider/dataprovider.py:573-635`) and 2× in `HIGGSDataProvider.get_loader` (`higgs_dataprovider.py:220-253`).
- **Simplification**: Lift `_make_subtask_split(...)` onto `CompositionalDataProvider` (`dataprovider.py:638`) and add a single private `_make_loader(ds, *, shuffle)` helper on `SubtaskSplit`.

### 1.5 Deduplicate `baselines/lepori/datasets.py` Wrappers & Discoverer Training Scaffolds (~175 LOC saved)
- **Locations**:
  - `baselines/lepori/datasets.py:65-143` (3 identical `cvr_*` wrappers) and `:179-308` (4 identical `syneval_*` wrappers) → delegate to `_build_cvr` / `_build_syneval` (~100 LOC saved).
  - `baselines/csordas/discoverer.py:173-222,239-305` vs `baselines/lepori/discoverer.py:103-185`: identical `copy.deepcopy`, parameter freezing, `parametrize.register_parametrization` loop, `torch.compile`, `Adam`, `amp_enabled`/`GradScaler` step (~75 LOC saved via internal helper in `baselines/_mask_train.py`).

### 1.6 Deduplicate `complexity.py` k-NN & Token-Reshape Skeletons (~85 LOC saved)
- **Locations**: `dataprovider/complexity.py:759-790,902-932,967-990` (80/20 split + `d_va_tr` top-k + leave-one-out `d_loo` top-k repeated 3×); `:625-629,676-680,1021-1025` (token reshape repeated 3×); `:1317-1330` (tensor subsampling duplicated for `Tensor` vs `(Tensor, Tensor)`).
- **Simplification**: Extract `_knn_split_and_loo_indices(...)` and `_normalize_token_tensor(...)`.

### 1.7 Consolidate Remaining Localized Boilerplate (~340 LOC saved total)
- **`MaskApplier._apply` & `SubnetworkMask` pairwise loops** (`tasks/masks.py:415-441` vs `:462-486`, and `:200-259` 5× loop): extract `_ablate_tensor(...)` and `_iter_common_masks(other)` (~65 LOC).
- **Streaming HTTP download-to-`.tmp`-and-rename** (`scan_dataprovider.py:172-187`, `math_dataprovider.py:340-369`, `higgs_dataprovider.py:331-344`, `baselines/lepori/_syneval_gen.py:126-134`): unify into one helper in `utils` with guaranteed `.tmp` cleanup on error (~45 LOC).
- **`MathVocab` vs `SCANVocab`** (`math_dataprovider.py:130-213`, `scan_dataprovider.py:83-148`): share `PAD/SOS/EOS/UNK` + `encode`/`decode` (~55 LOC).
- **`BlockingHookTap._wire_{pre_forward,forward,backward}`** (`modelprobe/taps.py:159-221`): collapse 3 identical 20-line methods into `_wire_module_hook(kind, cb, register_fn)` (~40 LOC).
- **`_model_device(model)`** copy-pasted **10×** across `modelprobe/probe.py:84-92`, `modelprobe/topology.py:595-599`, `modularobserver/modularobserver.py:38-45`, `activation_cache.py:165-170`, `tasks/atlas_discoverer.py:41-43`, `tasks/benchmarks.py:39-40,79-80,686-687`, `tasks/discoverer.py:108-113`, `baselines/neurosurgeon/{adapter,discoverer}.py`: unify into one `utils.infer_model_device(model)` (~35 LOC).
- **PEP 562 `__getattr__` boilerplate** repeated 8× across `__init__.py` files (~50 LOC via shared helper in `utils`).
- **`PipelineConfigV1`/`V2`** (`pipeline/pipeline_config_v{1,2}.py:13-60`): 48 duplicated lines; `V2` has already drifted out of sync with `LayerSpaceConfig`.
- **Small cleanups**: `DisplacementFilter` vs `DisplacementReducer` (`stats/{filter,reducer}.py`, ~20 LOC), `reduce_linear` == `reduce_seq_mean` (`spacemath/reducers.py:10-16,139-145`), `MetaModel.last_{input,output}_layer` (`metamodel.py:371-405`, ~15 LOC), `ModularUI` bisect lookup (`modularui.py:517-548`).

---

## 2. The "Delete List" (Verified Dead Code, Over-Scoped Deps & Superseded Scaffolding)

| # | Item | Location | Verification Evidence (Full-Repo Search) | Risk / Action |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `PLOTS_SPACELOSS_KEYS`, `PLOTS_ROW_LABEL_STYLE` | `modularui/settings.py:33-35` | 0 callers anywhere; line 33 literally says `# Deprecated, unused` | **Tier A**: Delete |
| 2 | `TReader = TypeVar(...)` | `dataprovider/dataprovider.py:267` | 0 callers anywhere in repo | **Tier A**: Delete |
| 3 | `ModularObserver.latest_graph_dict` | `modularobserver/modularobserver.py:55` | 0 reads/writes anywhere | **Tier A**: Delete |
| 4 | `LayerSpace._weight_fn`, `LayerSpace._contrast_fn` | `modularspace/layerspace.py:215-216` | Assigned in `__init__`, never read in `layerspace.py` | **Tier A**: Delete |
| 5 | `rand_ablate` / `comp_ablate` pre-declarations | `tasks/masks.py:412-413` | Assigned only inside `elif` branches, never read outside | **Tier A**: Delete |
| 6 | Dead `batch_indices` in `get_quantile_k_kernels_per_sample` | `spacemath/spacemath.py:266-268` | Only consumer is commented out on `:268` | **Tier A**: Delete |
| 7 | `LayerObserver.{forward,backward}_weights_hook` | `modularobserver/layerobserver.py:36-37` | 0 refs anywhere; `ModularObserver` never instantiates `LayerObserver` | **Tier A**: Delete attrs (**Tier C**: deprecate class) |
| 8 | Redundant `TemplateFC` range & `ModularUI.reset()` | `template/template_base.py:336`; `modularui/modularui.py:136` | Exact duplicate of `TemplateDL:280` / empty dict init at `:88-120` | **Tier A**: Delete |
| 9 | `AtlasCheck._cluster_output_attribution` & `MultiClassWeightmaskManager.compute_spatial_loss` | `tasks/compositionality/atlas_check.py:215-241`; `weightmask_check.py:143-148` | 0 callers anywhere; docstring says `WIP` | **Tier A**: Delete |
| 10 | `UILocks.spaceloss` | `modularui/modularui.py:44` | 0 callers in `positronixlab/` (only asserted in `tests/modularui/test_modularui.py`) | **Tier A/C**: Delete + update test |
| 11 | `ModularUI.homedir()` | `modularui/modularui.py:177-178` | 0 callers in `positronixlab/`; **sole reason `flask` is imported** (`modularui.py:12`) | **Tier C**: Deprecate/delete (drops `flask` dep) |
| 12 | Over-scoped core dep `torchsummary` | `pyproject.toml:43` | Only imported inside `try/except ImportError` in `metamodel/metamodel.py:102` | **Tier B**: Move to optional extra |
| 13 | Over-scoped core deps `pandas`, `requests`, `parallelazy` | `pyproject.toml:44-46` | `pandas`: 1 file (`higgs`); `requests`: 4 downloaders; `parallelazy`: 2 lazy files (`pipeline`) | **Tier B**: Consider `[datasets]` / `[pipeline]` extras |
| 14 | `tasks/compositionality/` prototype (836 LOC) | `tasks/compositionality/{atlas_check,compositionality,weightmask_check}.py` | 0 callers in `positronixlab/`; completely superseded by `SubnetworkMask`, `MaskApplier`, `AtlasDiscoverer`, `CsordasGumbelDiscoverer`, `ModularityBenchmark` | **Tier C**: Deprecate/archive & remove |
| 15 | Legacy `modularobserver` v1 (~838 LOC, excl. `ActivationCache`) | `modularobserver/{modelmapper,modularobserver,layerobserver}.py` | Superseded by `modelprobe/`; only internal caller is prototype `tasks/compositionality/atlas_check.py` | **Tier C**: Deprecate with PEP 562 shim |
| 16 | Legacy `SpaceMath` (274 LOC) & `ModularSpace` (169 LOC) | `spacemath/spacemath.py`; `modularspace/modularspace.py` | Superseded by `LayerSpace` + `presets["v1_centers"]`; only internal caller is `atlas_check.py` | **Tier C**: Deprecate with PEP 562 shim |
| 17 | Unused parameters (`tol`, `parameter_type`, `theme`, `checked`) | `modularcluster_kmeans*.py:29,33`; `template_base.py:140`; `modularui/layouts.py:42`; `components.py:183` | Stored/accepted but never read anywhere | **Tier C**: Document or deprecate |
| 18 | Zero-internal-caller `utils.py` & `spacemath/common.py` helpers | `utils/utils.py:126-294,379-398`; `spacemath/common.py:56-66,116-193` | Only referenced by unit tests / examples (not `positronixlab/`) | **Tier C**: Verify against `../AtlasCompose` before pruning |
| 19 | Stale docstrings & comments | `tasks/atlas_discoverer.py:68` (`discover_per_class` doesn't exist); `modelprobe/topology.py:642`; `metamodel.py:63,191,205,421,444`; `custertracker.py:4-5` | Verified mismatched against actual code | **Tier A**: Clean up |

---

## 3. Standard Library & Python 3.12 Modernization

All items below are native to Python `3.12` (`requires-python = ">=3.12"`) and PyTorch `>=2.0`:

1. **`dataclasses.asdict()` for `DatasetComplexity.to_dict()`** (`dataprovider/complexity.py:104-154`): Replaces a 51-line hand-rolled dict serializer with `d = asdict(self); d["input_shape"] = list(self.input_shape); return d` (**~45 LOC saved**, Tier A).
2. **`enum.StrEnum`** for manual string-constant classes & duplicate `Literal` + validation tuples:
   - `template/template_base.py:28-32` (`ParameterType(str, Enum)` → `StrEnum`).
   - `spacemath/space_type.py:10-30` (`SpaceType`), `spacemath/spacemath.py:11-62` (`LayerType`, `ActivationType`).
   - `tasks/masks.py:22-30,71,354-363` (`Granularity`, `BiasMode`, `AblationMode`), `tasks/atlas_discoverer.py:36-37,92-95` (`AttributionMode`, `EnergyMode`), `dataprovider/complexity.py:24-40,1119-1126` (`ModalityType`, `TaskType`).
3. **`contextlib.nullcontext()`**: Replace hand-rolled `_DummyContext` in `modularobserver/modelmapper.py:493-503` (Tier A).
4. **`contextlib.suppress(...)`**: Replace `try/except ...: pass` in `utils/telemetry.py:57-60`, `nas/trial_pipeline.py:127-132`, and `baselines/artifacts.py:48-51,73-79,307-311` (Tier A).
5. **Remove redundant `@dataclass(frozen=True)` dunders**: `ModelEdge.__key`/`__hash__`/`__eq__` (`modularobserver/modelmapper.py:137-146`) are auto-generated identically by `frozen=True` (Tier A).
6. **Remove dead pre-3.9 `hashlib` fallback & redundant inner imports**: `utils/utils.py:402-405` (`usedforsecurity=False` is stdlib since 3.9); `utils/utils.py:174-178` (`seed_everything` re-imports `os`, `numpy`, `torch`) (Tier A).
7. **`torch.trapezoid` over deprecated `torch.trapz`**: `spacemath/sigreg.py:43` (Tier A).
8. **`str.removeprefix` / `str.removesuffix`**: Replace slice-by-`len(...)` in `math_dataprovider.py:286`, `baselines/csordas/models.py:57`, `baselines/lepori/models.py:71,200,206`, `baselines/neurosurgeon/adapter.py:204,347,350` (Tier A).
9. **`time.perf_counter()` & `utils.atomic_write_json`**: Replace `time.time()` durations in `deeplearning/deeplearning_train.py:183,225`; reuse `atomic_write_json` in `nas/trial_pipeline.py:66-69` and `nas/experiment.py:620-629` (Tier A).

---

## 4. Architecture, Imports & Subtle Bugs / Sharp Edges

### 4.1 Module Coupling, Transitive Imports & PEP 562 Hygiene
- **Upward / cyclic cross-package imports**:
  - `dataprovider/fast_loader.py:13` imports `unpack_batch` from `tasks.discoverer` → move `unpack_batch` to `dataprovider` or `utils`.
  - `tasks/discoverer.py:13` and `tasks/atlas_discoverer.py:19` import `get_maskable_layer_names` from `baselines.base`, while `baselines/*` imports from `tasks/` → move `get_maskable_layer_names` to `tasks/masks.py` so dependency order is strictly `baselines → tasks → dataprovider`.
- **Transitive imports (Tier A)**:
  - `nas/trial_pipeline.py:13` & `nas/experiment.py:39`: import `PipelineOptions` from `pipeline.pipeline_options` (not `pipeline_config`).
  - `template/template_mnist.py:4`: import `TemplateCNN, TemplateFC` from `template.template_base` (not `template_fmnist`).
- **PEP 562 lazy export gaps**:
  - `modularspace/__init__.py:19-24` does **not** cache resolved symbols in `globals()[name] = value` (re-imports on every access).
  - `tasks/__init__.py` and `baselines/__init__.py` are **eager**, causing 4.4–4.5 s import latency even for lightweight dataclasses (see Performance Profiling Report).
  - 5 lazy `__init__.py` modules (`modularspace`, `modularobserver`, `pipeline`, `metamodel`, `modularui`) lack `if TYPE_CHECKING:` blocks, causing the 15 `reportUnsupportedDunderAll` pyright warnings.
- **Duplicate dataset registries & semantic drift**: `DataProviderFactory` (`dataprovider_factory.py:17-53`) and `DataProviderLoader` (`baselines/loader.py:469-536`) both register the same 13 `csordas:*`/`lepori:*` datasets, with a silent default mismatch on `csordas:add_mul` (`target_mode="digits"` vs `"integer"`).
- **Sibling API inconsistencies**:
  - `PermutedMnistDataProvider` sets `y_shape = (10,)` (`permuted_mnist_dataprovider.py:99`) despite yielding scalar `torch.long` targets (all other classification providers use `()`).
  - `ContinuousSparsificationDiscoverer` & `NeuroSurgeonDiscoverer` omit `ResourceMonitor` telemetry and `seed` support present in `CsordasGumbelDiscoverer` & `AtlasDiscoverer`.
  - `AtlasDiscoverer.strip_output_layer` / `calibrate_masks_for_retention` (`atlas_discoverer.py:583-585,644,667-669`) mutate `.masks`/`.scores` dicts in-place on `@dataclass(frozen=True)` `SubnetworkMask`.
  - `deeplearning/deeplearning_train.py:10` imports `tqdm.asyncio.tqdm` in a sync loop and uses root `logging.info` (`:272-277`) instead of `logger.info`.

### 4.2 Verified Subtle Bugs & Edge Cases

| Severity | Bug & Location | Root Cause & Impact |
| :---: | :--- | :--- |
| **HIGH** | `CompositionalAblationBenchmark.run()` & `benchmark_cli.py` broken on real `CompositionalDataProvider`s (`tasks/benchmarks.py:650-657`, `tasks/benchmark_cli.py:80-88`) | Calls `getattr(sub, "val", None)` on `SubtaskSplit`, which only defines `.val_loader()` / `.test_loader()` / `.train_loader()` **methods**. Raises `ValueError` in `run()` and silently drops all subtasks in `benchmark_cli.py` (masked in tests by `SimpleNamespace(val=...)`). |
| **HIGH** | Lazy normalization silently bypassed (`dataprovider/fast_loader.py:68-82`, `dataprovider/complexity.py:1188-1207`) | Fast-path reads `base.x` directly whenever `transforms is None`, skipping `BaseTensorDataset`'s lazy normalization (`self.normalize`, `mean`, `std`, `norm_cols` at `dataprovider.py:208-213`). Normalized datasets like `Covertype` receive raw unnormalized features. |
| **HIGH** | `TemplateHiggs` `'elu'` activation crashes `MetaModel` (`template/template_higgs.py:31` vs `metamodel/metamodel.py:163-174`) | `TemplateHiggs` includes `'elu'` in its Ax search space, but `MetaModel.block_activation()` does not handle `'elu'` → `ValueError` on any trial sampling `'elu'`. |
| **HIGH** | `BaseModel.save()` deletes existing checkpoint before writing (`metamodel/metamodel.py:36-42`) | Calls `os.remove(path)` before `torch.save(...)`; any OOM/disk-full/interrupt destroys the prior checkpoint. Fix: write temp file + `os.replace`. |
| **MED** | `DeeplearningBase` crashes on standard `nn.Module` & non-2/3-tuple batches (`deeplearning/deeplearning_base.py:29,72-78`, `_eval.py:19`, `_train.py:34`) | Assumes `model.device` attribute (only on `BaseModel`/`MetaModel`) and omits `else:` in batch length dispatch (`UnboundLocalError`). |
| **MED** | `MetaMetric` defaults regression to `'f1_score'` (`metamodel/metacriterion.py:57-58,66-68`) | `(2 * (y_hat * y).sum()) / ((y_hat + y).sum() + 1e-8)` divides by ~0 or explodes on signed regression targets. |
| **MED** | `make_fast_loader` / `compute_complexity` crash on empty inputs; `CVRSimCLRDataset` partial-disk crash (`fast_loader.py:169-174`, `complexity.py:1317-1330,1431`, `cvr_simclr_dataprovider.py:159-214`) | Unchecked empty `xs` (`torch.cat([])`), empty tensor (`x_raw[0]`), and mixed disk/synthetic CVR tasks (`self._synthetic is None`). |
| **LOW-MED** | `ActivationBus.close()` pool-clear race (`modelprobe/bus.py:323-325`) | If `_worker.join(timeout)` times out while `_stage_to_cpu` is active, `_pinned_pool.clear()` runs concurrently. Guard with `if not self._worker.is_alive():`. |
| **LOW** | `AtlasDiscoverer` `id(dataloader)` cache trap (`atlas_discoverer.py:248,698,732`); `std(unbiased=True)` `NaN` on 1-sample split (`dataprovider.py:152`, `higgs_dataprovider.py:434`); `SimCLR` `-1e9` float16 overflow (`baselines/lepori/models.py:380,422`) | Stale `id()` reuse on GC'd temp loaders; `NaN` std when `n == 1`; `-1e9` overflows fp16 min `-65504`. |

---

## 5. Guardrails — Complex Code That Earns Its Keep (Do NOT Over-Simplify)

1. **CUDA side-stream & async tap memory safety** (`modelprobe/bus.py:146-150,355-383`, `modelprobe/taps.py:305,398`): `torch.cuda.Event` + `wait_event`, `tensor.record_stream(stream)`, and `buf.clone()` after pinned D2H copy prevent silent CUDA use-after-free / data races.
2. **Dynamic DAG tensor-ID lifetime & in-place op tracking** (`modelprobe/topology.py:462-522,633-687`): Retaining `_pass_tensor_refs` for the traced pass prevents Python `id()` reuse from corrupting edges; in-place op flags trigger safe cloning before in-place ReLU overwrites activations.
3. **`FXTapWrapper` compile isolation** (`modelprobe/taps.py:366-410`): `@_compiler_disable` on `_emit_activations` and pure-graph `traced_graph` separation enable zero-graph-break `torch.compile` without mutating `model.state_dict()`.
4. **Dynamo static-address marking & eager dynamic-mask separation** (`modularspace/layerspace.py:268,273,278`, `space_step.py:294-351`): `torch._dynamo.mark_static_address` prevents recompilation storms.
5. **Data loading & split isolation** (`dataprovider/dataprovider.py:91-265,300-321`, `higgs_dataprovider.py:29-470`): Zero-copy index views, `drop_last=True` default, CUDA-aware `fork`/`spawn` selection, and HIGGS memmap + 3-seed `EpochSubsampleSampler`.
6. **`MaskApplier` transactional rollback & `Conv1D` handling** (`tasks/masks.py:48,123,373-403,488-505`): `try/except BaseException` restore, `data_ptr()` tied-weight dedup, and GPT-2 `Conv1D` transpose.
7. **SOTA paper-parity & crash-safety machinery**: `NeuroSurgeon` `torchmetrics` bypass (`baselines/neurosurgeon/adapter.py:27-73`), `CheckpointStore` `fcntl.flock` + `atomic_write_json` (`baselines/artifacts.py:46-101`), `CsordasGumbelDiscoverer` STE + 2-phase `GradNormTracker`, `MathDataProvider` cross-split dedup, `complexity.py` dual-trick ridge / Gram SVD, `utils.suppress_output` re-entrant `RLock` fd-redirection, `stats/common.py` `.clone()` against recycled IPC buffers, `nas/experiment.py` SQLAlchemy session restore & solo OOM retry, and `pipeline/config.py` PEP 604 coercion.

---

## 6. Backward Compatibility & Bug-Prevention Matrix

- **Consumer footprint**: `../AtlasCompose` is outside this sandbox; before executing **Tier C** deletions, grep `../AtlasCompose` for `ModularObserver`, `ModelMapper`, `SpaceMath`, `ModularSpace`, `tasks.compositionality`, `ModularClusterKmeansStream`, `ModularUI.homedir`, `MetaModel.nmum_fop`, and legacy `utils.py` helpers.
- **Risk tiers**:
  - **Tier A (Patch-safe, 100% drop-in)**: All 4 HIGH bug fixes, dead private code deletion, stdlib modernizations, transitive import fixes, internal helper extraction (`_make_loader`, `_TorchvisionDataProvider`, `LayerSpace.__init__` via `SpaceStepSpec.from_config`, `BlockingHookTap._wire_module_hook`).
  - **Tier B (Soft behavioral)**: Moving `torchsummary`/`pandas`/`requests` out of core deps, normalizing `PermutedMnist.y_shape` to `()`, switching `MetaMetric` regression default from `'f1_score'` to `'mse'`, `SubnetworkMask` non-mutating `strip_output_layer`.
  - **Tier C (Minor/Major with PEP 562 deprecation shims)**: Retiring `tasks/compositionality/`, legacy `modularobserver` v1, legacy `SpaceMath`/`ModularSpace`, `ModularUI.homedir()`, `nmum_fop`, unused public parameters.

| Refactor | Subtle Bug Risk If Done Carelessly | Guard / Required Invariant |
| :--- | :--- | :--- |
| Fix `CompositionalAblationBenchmark` & `benchmark_cli` `SubtaskSplit` lookup | Breaking tests/callers that pass mock objects with `.val` attribute instead of `.val_loader()` method | Support both: check `getattr(sub, f"{attr}_loader", None)` callable first, then fall back to `getattr(sub, attr, None)` |
| Fix `fast_loader.py` & `complexity.py` lazy-normalization bypass | Double-normalizing already-normalized tensors or mutating `base.x` in-place | Apply `(x[:, cols] - mean) / std` onto a cloned tensor only when `getattr(base, "normalize", False)` is `True` and `mean is not None` |
| Merge `ModularClusterKmeans` & `ModularClusterKmeansStream` | Losing `Stream`'s `n < 2` / `k_min == 0` guard or breaking `warm_start_k` centroid caching | Preserve `Stream`'s `_compute_k_range` guards, keep `gpu=use_gpu` + `kmeans.assign`, and run both `test_modularcluster*.py` suites |
| Refactor `LayerSpace.__init__` to use `SpaceStepSpec.from_config` | Losing explicit-kwarg-overrides-config precedence or `self.<attr>` backwards-compat attribute reads | Apply non-`None` kwargs via `dataclasses.replace(SpaceStepSpec.from_config(config), **overrides)` and mirror attributes from `self._step_spec` |
| Unify `MaskApplier._apply` weight/bias ablation switch | Breaking `bias_mode` vs `weight` RNG seeding order or `Conv1D` transpose | Keep separate RNG call order identical (or explicitly document) and pass already-broadcast boolean masks into `_ablate_tensor` |
| Replace `BaseModel.save()` `os.remove` + `torch.save` with atomic replace | Cross-device `EXDEV` error if temp file is in `/tmp` | Create temp file in `os.path.dirname(path)` (`path + ".tmp"`), flush, then `os.replace(tmp, path)` with `unlink` in `except` |
| Unify HTTP download helper across 4 providers | Dropping `higgs` gzip streaming or leaving partial `.tmp` files on `KeyboardInterrupt` | Use `try/except BaseException: unlink(tmp); raise` and `os.replace(tmp, dst)` |
| Add PEP 562 lazy `__getattr__` to `baselines/__init__.py` & `tasks/__init__.py` | Breaking `pyright` / IDE completion or `import positronixlab.baselines.csordas` submodule resolution | Include `if TYPE_CHECKING:` imports matching `__all__` and cache in `globals()[name] = val` |

---

## 7. Phased Refactoring Roadmap

**Pre-flight Checkpoint**: Tag/commit current clean state (`dac3f75`) before starting edits for a clean `git bisect` boundary.

### Phase 1 — Bug Fixes & Zero-Risk Quick Wins (Patch Release, Tier A)
1. Fix the 4 HIGH bugs with focused regression tests:
   - `tasks/benchmarks.py:650-657` & `tasks/benchmark_cli.py:80-88` (`SubtaskSplit.*_loader()` resolution).
   - `dataprovider/fast_loader.py:68-82` & `dataprovider/complexity.py:1188-1207` (respect `BaseTensorDataset.normalize`).
   - `metamodel/metamodel.py:163-174` (add `'elu'` activation for `TemplateHiggs`).
   - `metamodel/metamodel.py:36-42` (atomic temp-file + `os.replace` in `BaseModel.save()`).
2. Fix MEDIUM edge cases (`DeeplearningBase` `infer_model_device` + batch unpack `else:`, `make_fast_loader`/`compute_complexity` empty input guards, `ActivationBus.close()` alive check).
3. Delete verified Tier A dead code (#1–#9 in Delete List) and apply Python 3.12 stdlib cleanups (`DatasetComplexity.to_dict` via `asdict`, `nullcontext`, `suppress`, `torch.trapezoid`, `modularspace/__init__.py` lazy cache, transitive import fixes, `if TYPE_CHECKING:` blocks to clear pyright's 15 `reportUnsupportedDunderAll` warnings).

### Phase 2 — Internal Boilerplate Consolidation (Patch Release, Tier A/B)
1. Merge `ModularClusterKmeans` and `ModularClusterKmeansStream` (~250 LOC saved).
2. Simplify `LayerSpace.__init__` via `SpaceStepSpec.from_config` + `dataclasses.replace` (~150 LOC saved).
3. Consolidate 4 torchvision providers (~140 LOC), `SubtaskSplit` builders (~110 LOC), `baselines/lepori/datasets.py` wrappers (~100 LOC), Csordás/Lepori AMP+parametrize scaffold (~75 LOC), `complexity.py` k-NN helpers (~85 LOC), `MaskApplier` switch (~65 LOC), `BlockingHookTap._wire_*` (~40 LOC), HTTP downloader (~45 LOC), and `infer_model_device` (~35 LOC).
4. Break upward package cycles (`unpack_batch` → `dataprovider`, `get_maskable_layer_names` → `tasks/masks.py`) and convert `baselines/__init__.py` & `tasks/__init__.py` to PEP 562 lazy exports.
5. Move `torchsummary` out of core `dependencies` in `pyproject.toml`.

### Phase 3 — Structural & Public API Polish (Minor Release, Tier C)
1. Audit `../AtlasCompose` imports against the Tier C candidates.
2. Retire `tasks/compositionality/` (836 LOC), legacy `modularobserver` v1 (~838 LOC, keeping `ActivationCache`), and legacy `SpaceMath`/`ModularSpace` (~443 LOC) behind 1-release PEP 562 `DeprecationWarning` shims.
3. Align `DataProviderFactory` and `DataProviderLoader` registries (resolve `csordas:add_mul` `target_mode` divergence), add `ResourceMonitor` + `seed` parity to Lepori/NeuroSurgeon discoverers, and deprecate `ModularUI.homedir()` to drop the `flask` dependency.

### Mandatory Verification Gate (Run After Every Atomic Commit)
```bash
ruff check positronixlab tests
.venv/bin/mypy
.venv/bin/pyright
CUPY_CACHE_DIR=/tmp/cupy_cache TRITON_CACHE_DIR=/tmp/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache .venv/bin/pytest -q
```
