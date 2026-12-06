# PositronixLab v0.1.3 Code Review — Solved Issues Archive

> **Archived:** 2026-11-27 (resolved in `5740a0c` + working tree).
> **Remaining open items:** see `reports/open/code_cleanliness_analysis.md` (v0.1.3 carry-over section).

---

## Resolved Items Summary

| ID | Sev. | Resolved In | Location | Resolution Summary |
| :--- | :---: | :--- | :--- | :--- |
| **A1 / E8** | Med | `5740a0c` | `positronixlab/__init__.py:6` | `__version__` now reads `_package_version("positronixlab")`. |
| **A2** | High | `5740a0c` | `tasks/masks.py:11, 396-399` | `MaskApplier(seed=…)` uses deterministic `zlib.crc32(layer_name.encode("utf-8")) & 0x7FFFFFFF`. |
| **A3** | High | `5740a0c` | `tasks/masks.py:362-389, 479` | `__enter__` wraps `_apply()` in `try/except BaseException: self._restore()`, deduplicates tied weights by `data_ptr()`, restores in `reversed()` order. |
| **A4** | High | `5740a0c` | `tasks/atlas_discoverer.py:28-48` | `_reduce_activation_to_2d` dispatches on `nn.modules.conv._ConvNd` for Conv1d/2d/3d; both hook sites pass `module=mod_ref`. |
| **A5** | Med | `5740a0c` | `modularobserver/layerobserver.py:36-48` | `on_grad_weights` fixes late-binding closure (`p=param`), handles `callback=None`, tracks & removes `_weight_grad_handles`. |
| **A6 (`ModularClusterKmeans`)** | Med | `5740a0c` | `modularcluster/modularcluster_kmeans.py:96-98, 115, 129, 225-231` | 1-cluster fallback for `k_min > k_max` (A6a), `< 2` unique-label silhouette guard (A6b), `hasattr(faiss, "StandardGpuResources")` guard (A6c), unused `dists` discarded (A6d). *(A6a/A6b still open in `ModularClusterKmeansStream`.)* |
| **A7** | Med | `5740a0c` | `utils/utils.py:26-27, 40-69` | `suppress_output` now uses `_SUPPRESS_LOCK`, ref-counted nesting depth, and `stream.flush()` on entry/exit. |
| **A8** | Med | `5740a0c` | `utils/utils.py:24, 71-107` | `session_path()` caches per `(base, safe_name, uid_key)`, sanitizes `name`, supports `basedir`/`POSITRONIXLAB_OUTPUT_DIR`. |
| **A9** | Low-Med | `5740a0c` | `utils/utils.py:232-336`; `pipeline/config.py:24` | `load_data` raises `FileNotFoundError`/`ValueError` (with `default=`), validates YAML kwargs, documents `.pkl` warning; `signature_settings` adds `_json_default` & `usedforsecurity=False`; `pipeline/config.py:24` adds `usedforsecurity=False`. |
| **A10** | Med | `5740a0c` | `spacemath/common.py:82-186`, `contrast.py:8` | Fixed docstring (A10a), `_is_safe_cache_dir()` guard (A10b), `getpass.getuser()` (A10c), renamed `compile` → `torch_compile` (A10d), added `POSITRONIXLAB_COMPILE` env switch (A10e). |
| **B1** | High | *working tree* | `tasks/masks.py:22, 325-360, 432-488` | Added `bias_mode: Literal["keep", "mask"] = "keep"` with backup/restore & tied-bias dedup. |
| **B2** | High | *working tree* | `tasks/atlas_discoverer.py:106-107, 291-294, 393-481` | Added differential `attribution_mode` (`"selectivity"` default, `"contrastive"`, `"raw"`), `energy_mode` (`"abs"`, `"relu"`), and `pairwise_iou` metadata logging. |
| **B3** | High | `5740a0c` | `tasks/atlas_discoverer.py:56-61, 320-324, 369-372` | Rejects one-shot iterators and raises `ValueError` on empty energy or empty mask. |
| **C1** | Low-Med | `5740a0c` | `tasks/masks.py:405, 407, 420, 430` | Replaced `weight.data.mul_(mask)` with `masked_fill_(..., 0)` (safe against `inf*0`/`NaN*0`). |
| **C2 (`atlas_discoverer.py`)** | Low-Med | `5740a0c` | `tasks/atlas_discoverer.py:51-53` | `_model_device()` uses `next(model.parameters(), None)` with CPU fallback. *(Still open in `tasks/benchmarks.py:29`.)* |
| **D1** | Perf | `5740a0c` | `tasks/atlas_discoverer.py:290-299, 317-318` | Energy accumulates on-device; single `.cpu()` transfer after loop. |
| **F (partial)** | Hygiene | `5740a0c` + 2026-11-27 | `spacemath/`, `dataprovider/`, `deeplearning/`, `modularobserver/`, `modularui/` | Fixed `F601` (6 duplicate keys in `dataprovider/__init__.py`), `S110` (`C6`), `C7` (`assert`s in `nas`/`modularspace`/`cvr_simclr`), `C8` (`B028` `stacklevel=2`), `C4`, `C2` (`benchmarks.py`), `B009` (`class_removal`), `E712` (`== False`), `layouts.py` lambda, `deeplearning` `B007`/`F541`, `modularobserver` `F841`. |
| **A6 (stream)** | Med | 2026-11-27 | `modularcluster/modularcluster_kmeans_stream.py` | Ported A6a (`k_min > k_max` 1-cluster fallback) and A6b (`< 2` unique-label silhouette guard) + `try/finally` `_effective_max_iter` reset to `ModularClusterKmeansStream`. |
| **E1** | Packaging | 2026-11-27 | `README.md` | Converted relative links (`docs/`, `examples/`, `LICENSE`) to absolute GitHub URLs for PyPI and synced `[dev]` extra description with `pyproject.toml`. |
| **E2 (partial)** | Packaging | 2026-11-27 | `metamodel/metamodel.py`, `template/__init__.py` | Lazy-imported `torchsummary` inside `MetaModel.print()`; upgraded `template/__init__.py` to PEP 562 lazy exports so `TemplateVariant` doesn't pull `ax-platform`. |
| **E5 (partial)** | Packaging | 2026-11-27 | `nas/experiment.py`, `template/template_base.py`, `modularui/__init__.py` | Added friendly `ImportError("pip install 'positronixlab[<extra>]'")` hints for `[nas]` and `[ui]`. |
| **D3** | Perf | 2026-11-30 | `modularcluster/{modularcluster_kmeans,modularcluster_kmeans_stream}.py` | Added optional `silhouette_sample_size: int \| None = None` forwarded to `silhouette_score` and skipped O(n²) `distance_cache` when subsampling. |
| **E2 (complete)** | Packaging | 2026-11-30 | `dataprovider/{higgs,scan,math}_dataprovider.py` | Lazy-imported `pandas` and `requests` inside download/conversion helpers so standalone imports never pull them in. |

---

Archived 2026-12-06 (v0.2.0). Still-open items (B5, D2, D4, E3, E4, E7) moved to `reports/open/code_cleanliness_analysis.md`; the rest were fixed, or removed/retired with observer v1, `SpaceMath`, `ModularSpace` and `tasks/compositionality/`.

## PositronixLab v0.1.3 Code Review — Remaining Open Issues

> **Original Review:** 2026-11-26 against wheel `positronixlab-0.1.3-py3-none-any.whl`.
> **Status (2026-11-27 — `5740a0c` + working tree):** All P0/P1 confirmed bugs (**A1–A5, A6-batch, A7–A10, B1–B3, C1, C2-atlas, D1, E8**) have been **SOLVED** and archived in [solved/positronixlab_review_v0.1.3_solved.md](file:///home/cesare/Projects/PositronixLab/reports/solved/positronixlab_review_v0.1.3_solved.md).
> Only **actual open items** remain below.

---

## 1. Open Summary Table

| ID | Sev. | Conf. | Location | Remaining Open Issue |
| :--- | :--- | :---: | :--- | :--- |
| **A6 (stream)** | Med | C | `modularcluster/modularcluster_kmeans_stream.py:77-81, 99-110, 265-268` | A6a (empty K range for `n∈{2,3}`) & A6b (silhouette with 1 populated cluster) fixed in `ModularClusterKmeans` only — **still open** in `ModularClusterKmeansStream` |
| **B4** | Med | V | `spacemath/scoring.py:19-20, 55-86, 139` | Sign-preserving scorers with ReLU; unconditional Softmax override even when `apply_activation=False`; `inf * 0 = NaN` mask multiply |
| **B5** | Low | V | `modularspace/custertracker.py:147, 156, 161, 165, 223` | Precision-only overlap; merge weighted by `old.sizes`; unbounded `history`; `assert old is not None` |
| **B6** | Low | L | `modularobserver/modularobserver.py:91-101` | `nodes_by_layer` keyed by module identity (collisions on shared modules); unused `module_ref` (`F841`) |
| **B7** | Low | C | `tasks/compositionality/atlas_check.py:199-225` | Legacy WIP `_cluster_output_attribution` shadows arguments & has unvalidated shape broadcast |
| **B8 (partial)** | Med | V | `dataprovider/dataprovider.py:420, 428`; `class_removal_dataprovider.py:102, 112`; `cvr_simclr_dataprovider.py:287` | `seed` defaults to `42`, but explicit `seed=None` falls back to global RNG; `ClassRemoval` & `CVRSimCLR` alias `dataset_test = dataset_val` |
| **C2–C10** | Low-Med | mixed | various | Robustness / API hazards (§2) |
| **D2–D5** | — | mixed | various | Performance opportunities (§3) |
| **E1–E7** | — | mixed | `pyproject.toml`, `README.md`, various | Packaging & dependencies (§4) |
| **F** | — | C | various | Code hygiene — 112 `ruff` hits incl. 6 new `F601` duplicate keys in `dataprovider/__init__.py:144-149` (§5) |

---

## 2. Open Robustness / API Hazards (C-series)

| ID | Location | Issue | Suggestion |
| :--- | :--- | :--- | :--- |
| **C3** | `tasks/atlas_discoverer.py:217-221, 310-311` | `model(x.to(device))` assumes single tensor input (dict/tuple batches break) | Pluggable `forward_fn`/`input_adapter` |
| **C5** | `tasks/atlas_discoverer.py:239-249` | Silent `k_max <= 8` cap and `n_units < 4` single-cluster fallback | Log fallback at `INFO`; expose cap |
| **C9** | `utils/utils.py:150-161` (`seed_everything`) | Sets `cudnn.benchmark = True`, uses `manual_seed` instead of `manual_seed_all`, no `deterministic` option | Add `deterministic: bool = False`, use `manual_seed_all` |
| **C10** | `utils/utils.py:338-356` (`safe_tensor`) | Broad `except Exception`; `"nan"` strings silently coerced via `float(val)` | Narrow exceptions; document accepted types |

---

## 3. Open Performance Opportunities (D-series)

| ID | Location | Observation | Suggestion |
| :--- | :--- | :--- | :--- |
| **D2** | `tasks/atlas_discoverer.py:542-565` | `discover*` runs two forward passes (`fit_atlas` + `_collect_mean_unit_energy`) | Collect energy during fit pass when loader is identical |
| **D4** | `modularcluster/modularcluster_kmeans.py:129` | Extra `kmeans.assign(x_np)` after `train` | Minor; note transfer cost if GPU-backed |
| **D5** *(partial)* | `spacemath/common.py:82-106` | `POSITRONIXLAB_COMPILE=0` switch added, but still compiles on CPU by default | Skip `torch.compile` on CPU by default |

---

## 4. Open Packaging & Dependencies (E-series)

- **E3 — `faiss-cpu` only:** Add optional `gpu` extra or document choice.
- **E4 — `Requires-Python >=3.12`:** Verify whether 3.10/3.11 can be supported.
- **E5 (remaining):** `baselines/lepori/models.py` (`transformers`) and `_cvr_gen/{shape,utils}.py` (`cv2`, `PIL`) still lack `[baselines]` install hints (`[nas]` and `[ui]` hints are now in place).
- **E7 — `torch>=2.0` lower bound:** Verify `nn.init.kaiming_uniform_(..., generator=gen)` (`tasks/masks.py:412`) minimum PyTorch version.

---

## 5. Open Code Hygiene (F)

112 `ruff` hits across `F,B,PLE,PLW,RUF,S,E7,E9,A,PERF`:
- **Duplicate dict keys (`F601`, 6 — NEW):** `dataprovider/__init__.py:144-149`.
- **One-line `if` (`E701`, 40):** `metamodel.py`, `utils.py`, `_cvr_gen/subnetwork_tasks.py`, `modularspace.py`, `modularobserver.py`, `metacriterion.py`.
- **Implicit `Optional` (`RUF013`, 13):** `deeplearning/`, `metamodel/`, `modularui/docks.py`, `template/`.
- **Unused locals (`F841`, 10):** `_cvr_gen/{shape,utils}.py`, `metamodel.py:199, 297, 301`, `modularobserver.py:97`.
- **`zip()` without `strict=` (`B905`, 9+):** `baselines/csordas/models.py`, `modularspace/`, `modularui/`, `tasks/compositionality/`, `dataprovider/`.
- **Star import & `print()` in library code:** `_cvr_gen/subnetwork_tasks.py:4` (`from ...utils import *`), ~60 `print()` calls across library modules.
- **Misc:** `metamodel.py:213` (`input` shadowing), `modularui.py:76` (`== False`), `stats/reducer.py:25` (`B027`), `class_removal_dataprovider.py:26, 29` (`B009`).
