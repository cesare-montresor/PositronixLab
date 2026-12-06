# PositronixLab Code Cleanliness & Simplification Analysis — Open Items

> **Baseline (2026-12-06, v0.2.0)**: 135 Python files, **32,255 LOC** under `positronixlab/` (excluding vendored `baselines/lepori/_cvr_gen/`); 819 tests collected.
> **Gate**: `ruff check positronixlab tests` and `.venv/bin/pyright` (0 errors; remaining warnings are `reportUnsupportedDunderAll` on PEP 562 lazy `__init__.py` files and unresolved optional imports). No mypy.
> **Consumer**: `../AtlasCompose` (grep it before removing any public symbol).
> Only still-open items are listed; see "Resolved since audit" at the end.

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
- **`_model_device(model)`** copy-pasted across `modelprobe/probe.py:84-92`, `modelprobe/topology.py:595-599`, `activation_cache.py:165-170`, `tasks/atlas_discoverer.py:41-43`, `tasks/benchmarks.py:39-40,79-80,686-687`, `tasks/discoverer.py:108-113`, `baselines/neurosurgeon/{adapter,discoverer}.py`: unify into one `utils.infer_model_device(model)` (~35 LOC).
- **PEP 562 `__getattr__` boilerplate** repeated ~10× across `__init__.py` files (~50 LOC via shared helper in `utils`).
- **Small cleanups**: `DisplacementFilter` vs `DisplacementReducer` (`stats/{filter,reducer}.py`, ~20 LOC), `reduce_linear` == `reduce_seq_mean` (`spacemath/reducers.py:10-16,139-145`), `MetaModel.last_{input,output}_layer` (`metamodel.py:371-405`, ~15 LOC), `ModularUI` bisect lookup (`modularui.py:517-548`).

---

## 2. Delete List (Verified Dead Code & Over-Scoped Deps)

| # | Item | Location | Evidence | Action |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `PLOTS_ROW_LABEL_STYLE` | `modularui/settings.py:30` | 0 callers | Delete |
| 2 | `TReader = TypeVar(...)` | `dataprovider/dataprovider.py:269` | 0 callers | Delete |
| 3 | `LayerSpace._weight_fn`, `_contrast_fn` | `modularspace/layerspace.py:249-250` | Assigned, never read | Delete |
| 4 | Redundant `TemplateFC` range; `ModularUI.reset()` in `__init__` | `template/template_base.py:342`; `modularui/modularui.py:133` | Duplicate of `TemplateDL` range / fields already initialised | Delete |
| 5 | `ModularUI.homedir()` | `modularui/modularui.py:174` | 0 callers; sole reason `flask` is imported | Deprecate/delete (drops `flask`) |
| 6 | Over-scoped core deps `torchsummary`, `pandas`, `requests`, `parallelazy` | `pyproject.toml:43-46` | `torchsummary` only in a `try` import; `pandas` 1 file; `requests` 4 downloaders; `parallelazy` 2 lazy files | Move to extras |
| 7 | Unused parameters (`tol`, `theme`, `checked`) | `modularcluster_kmeans*.py`; `modularui/layouts.py:42`; `modularui/components.py:183` | Accepted, never read | Document or deprecate |
| 8 | Zero-internal-caller helpers | `utils/utils.py`, `spacemath/common.py` | Only tests/examples use them | Check AtlasCompose, then prune |

---

## 3. Standard Library & Python 3.12 Modernization

1. `dataclasses.asdict()` for `DatasetComplexity.to_dict()` (`dataprovider/complexity.py:104`, ~45 LOC).
2. `enum.StrEnum` for string-constant classes: `ParameterType` (`template/template_base.py:28`), `SpaceType` (`spacemath/space_type.py:10`), `LayerType`/`ActivationType` (`spacemath/types.py`), `Granularity`/`BiasMode`/`AblationMode` (`tasks/masks.py`), `ModalityType`/`TaskType` (`dataprovider/complexity.py`).
3. `contextlib.suppress(...)` for `try/except: pass` (`utils/telemetry.py`, `nas/trial_pipeline.py`, `baselines/artifacts.py`).
4. Redundant inner imports in `seed_everything` (`utils/utils.py:183-187`).
5. `str.removeprefix` over slice-by-`len` (`math_dataprovider.py:286`, `csordas/models.py:57`, `lepori/models.py:200,206`, `neurosurgeon/adapter.py:202,409`).
6. `time.perf_counter()` for durations (`deeplearning/deeplearning_train.py:187,233`).

---

## 4. Architecture & Imports

- **PEP 562 gaps**: `modularspace/__init__.py` `__getattr__` does not cache in `globals()`; `modularspace`, `modularobserver`, `pipeline`, `metamodel`, `modularui` lack `if TYPE_CHECKING:` blocks (pyright `reportUnsupportedDunderAll` warnings).
- **Duplicate dataset registries**: `DataProviderFactory` (`dataprovider_factory.py`) and `DataProviderLoader` (`baselines/loader.py`) both register the `csordas:*`/`lepori:*` datasets; check the `csordas:add_mul` `target_mode` default for drift.
- **Sibling API parity**: `ContinuousSparsificationDiscoverer` and `NeuroSurgeonDiscoverer` lack `ResourceMonitor` telemetry and `seed` support.
- **Frozen-dataclass mutation**: `AtlasDiscoverer.strip_output_layer` / `calibrate_masks_for_retention` pop entries from `.masks`/`.scores` of a frozen `SubnetworkMask` in place (`tasks/atlas_discoverer.py:606-608`).

## 5. Remaining Edge Cases

| Sev. | Location | Issue |
| :---: | :--- | :--- |
| LOW | `tasks/atlas_discoverer.py:254,721,762` | Fit cache keyed by `id(dataloader)`: stale hit if a GC'd temp loader's id is reused. |
| LOW | `dataprovider/dataprovider.py:154`, `higgs_dataprovider.py:437` | `std()` (unbiased) is NaN on a 1-sample split. |
| LOW | `dataprovider/fast_loader.py:204-209` | `torch.cat([])` on an empty loader. |

### Open items carried over from the v0.1.3 review

| ID | Location | Issue |
| :--- | :--- | :--- |
| B5 | `modularspace/custertracker.py:77-82,239` | Matching uses raw overlap counts (no recall/IoU normalisation); merge positions weighted by `old.sizes`. Design choice to confirm. |
| D2 | `tasks/atlas_discoverer.py:545-556` | `discover*` runs a second forward pass (`_collect_mean_unit_energy`) after `fit_atlas`; collect energy in the fit pass when the loader is the same. |
| D4 | `modularcluster/modularcluster_kmeans.py:174` | Extra `kmeans.assign(x_np)` after `train`. |
| E3 | `pyproject.toml:42` | `faiss-cpu` only: add a `gpu` extra or document. |
| E4 | `pyproject.toml:12` | `requires-python >=3.12`: check whether 3.10/3.11 work. |
| E7 | `pyproject.toml:35` | `torch>=2.0` lower bound vs `kaiming_uniform_(..., generator=)` (`tasks/masks.py`). |

---

## 6. Guardrails — Complex Code That Earns Its Keep (Do NOT Over-Simplify)

1. **CUDA side-stream & async tap memory safety** (`modelprobe/bus.py:146-150,355-383`, `modelprobe/taps.py:305,398`): `torch.cuda.Event` + `wait_event`, `tensor.record_stream(stream)`, and `buf.clone()` after pinned D2H copy prevent silent CUDA use-after-free / data races.
2. **Dynamic DAG tensor-ID lifetime & in-place op tracking** (`modelprobe/topology.py:462-522,633-687`): Retaining `_pass_tensor_refs` for the traced pass prevents Python `id()` reuse from corrupting edges; in-place op flags trigger safe cloning before in-place ReLU overwrites activations.
3. **`FXTapWrapper` compile isolation** (`modelprobe/taps.py:366-410`): `@_compiler_disable` on `_emit_activations` and pure-graph `traced_graph` separation enable zero-graph-break `torch.compile` without mutating `model.state_dict()`.
4. **Dynamo static-address marking & eager dynamic-mask separation** (`modularspace/layerspace.py:268,273,278`, `space_step.py:294-351`): `torch._dynamo.mark_static_address` prevents recompilation storms.
5. **Data loading & split isolation** (`dataprovider/dataprovider.py:91-265,300-321`, `higgs_dataprovider.py:29-470`): Zero-copy index views, `drop_last=True` default, CUDA-aware `fork`/`spawn` selection, and HIGGS memmap + 3-seed `EpochSubsampleSampler`.
6. **`MaskApplier` transactional rollback & `Conv1D` handling** (`tasks/masks.py:48,123,373-403,488-505`): `try/except BaseException` restore, `data_ptr()` tied-weight dedup, and GPT-2 `Conv1D` transpose.
7. **SOTA paper-parity & crash-safety machinery**: `NeuroSurgeon` `torchmetrics` bypass (`baselines/neurosurgeon/adapter.py:27-73`), `CheckpointStore` `fcntl.flock` + `atomic_write_json` (`baselines/artifacts.py:46-101`), `CsordasGumbelDiscoverer` STE + 2-phase `GradNormTracker`, `MathDataProvider` cross-split dedup, `complexity.py` dual-trick ridge / Gram SVD, `utils.suppress_output` re-entrant `RLock` fd-redirection, `stats/common.py` `.clone()` against recycled IPC buffers, `nas/experiment.py` SQLAlchemy session restore & solo OOM retry, and `pipeline/config.py` PEP 604 coercion.

---

## 7. Roadmap

1. Delete List #1–#4 and §3 stdlib items (patch-safe).
2. Boilerplate consolidation §1 (k-means merge, `LayerSpace.__init__` via `SpaceStepSpec.from_config`, torchvision providers, `SubtaskSplit` builders, Lepori wrappers + shared mask-training scaffold, `complexity.py` helpers, `infer_model_device`).
3. §4 PEP 562 fixes, registry unification, discoverer parity; move over-scoped deps to extras; drop `flask` via `homedir()`.

Run the gate (ruff, pyright, full pytest) after each step.

---

## Resolved since audit (2026-12-06)

All 4 HIGH bugs (`SubtaskSplit` loader resolution, lazy-normalisation bypass, `'elu'` in `MetaModel`, atomic `BaseModel.save`) and the MED ones (`DeeplearningBase` device/batch unpack, `MetaMetric` regression default, `ActivationBus.close` race, CVRSimCLR buffer guard, Lepori fp16 fill) are fixed; upward import cycles broken (`utils/layers.py`), `tasks`/`baselines` lazy, transitive imports fixed, `PermutedMnist.y_shape`, `tqdm`/root logging, `trapezoid`, `hashlib` fallback, `atomic_write_json` reuse, `print()` → loggers, stale docstrings. Observer v1 (`ModelMapper`/`ModularObserver`/`LayerObserver`, incl. `_DummyContext`, `ModelEdge` dunders, dead hook attrs) and `PipelineConfigV2` were removed; `SpaceMath`, `ModularSpace` and `tasks/compositionality/` are retired, kept unexported for the record (their dead helpers are not tracked further). v0.1.3 review items A6 (stream), B4, B6–B8, C3, C5, C9, C10, D5, E5 and F are resolved.
