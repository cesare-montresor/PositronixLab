# `positronixlab/utils` — Solved Issues Archive

> **Archived:** 2026-11-27 (`v0.1.3` / `5740a0c` + working tree).
> **Active open issues:** See [utils_analysis.md](file:///home/cesare/Projects/PositronixLab/reports/utils_analysis.md).

---

## Resolved Bugs & Improvements

| ID | Summary | Resolution Evidence |
| :--- | :--- | :--- |
| **B1 / B12 / v0.1.3 A9a–b, A9e** | `load_data()` crashed on `.yaml` (PyYAML 6), rejected `.yml`/uppercase extensions, returned ambiguous `None`, dropped YAML kwargs, used root `logging.error` | Fixed in `utils.py:256-336`: defaults to `yaml.safe_load(f)`, lowercases extensions, supports `.yml`, uses `logger.error`, raises `FileNotFoundError`/`ValueError` (with optional `default=`), validates unexpected kwargs, documents `.pkl` trust warnings. Tested at `test_utils.py:456-504`. |
| **B6 / v0.1.3 A7** | `suppress_output()` was racy across threads and failed to flush Python stdio buffers | Fixed in `utils.py:26-27, 40-69`: `_SUPPRESS_LOCK`, ref-counted nesting depth, and `stream.flush()` on entry/exit. Tested at `test_utils.py:124-149`. |
| **B8 / v0.1.3 A8** | `session_path()` global cache ignored new `name`/`uid` and skipped `makedirs` | Fixed in `utils.py:24, 71-107`: caches per `(base, safe_name, uid_key)` in `_session_paths`, sanitizes `name`, supports `basedir`/`POSITRONIXLAB_OUTPUT_DIR`, creates dir on cache hit. Tested at `test_utils.py:157-184`. |
| **v0.1.3 A9c** | `signature_settings()` crashed on `Path`/NumPy/`dtype`/dataclasses and failed MD5 under FIPS | Fixed in `utils.py:232-252`: added `_json_default` encoder and `usedforsecurity=False`. |
| **Exports** | Empty `utils/__init__.py` | Populated (`utils/__init__.py:1-47`) exporting all 21 functions with `__all__`. |
| **Error-path & FIPS (2026-11-27)** | `suppress_output()` `KeyError`/FD leak if `os.open`/`os.dup2` raised; `model_hash()` missing `usedforsecurity=False` | Guarded `os.open`/`os.dup2` cleanup & `_SUPPRESS_STATE.get(fd)` (`utils.py:49-78`); added `usedforsecurity=False` fallback in `model_hash()` (`utils.py:371-375`). |
| **B3 / v0.1.3 C9 (P0, 2026-11-27)** | `seed_everything()` set `cudnn.benchmark = True` & used `manual_seed` instead of `manual_seed_all` | Fixed to `torch.cuda.manual_seed_all(seed)` and `torch.backends.cudnn.benchmark = False` (`utils.py:182-184`); xfail removed and passing. |
| **B2 (P1, 2026-11-27)** | `process_start_spawn(force=True)` ignored `force=True` when non-`spawn` was already set | Calls `mp.set_start_method('spawn', force=True)` when `force=True` (`utils.py:34-40`); xfail removed and passing. |
| **B4 (P1, 2026-11-27)** | `check_tensor()`/`info_tensor()` early-bound `debug`, dropped `debug` forwarding, and reported `"NaN detected"` for `Inf` | Changed default to `debug: bool \| None = None` resolving module `debug` at call time, forwarded `debug=is_debug`, and reported `"Inf detected"` accurately (`utils.py:164-175`); both xfails removed and passing. |
| **B5 (P1, 2026-11-27)** | `info_tensor()` crashed on integer, boolean, and empty tensors | Guarded `tensor.numel() == 0` and cast non-float/complex tensors via `.float()` before `.mean()` (`utils.py:176-195`); both xfails removed and passing. |
| **B10 / B11 (2026-11-30)** | `safe_tensor()` caught broad `Exception`; `model_hash()` crashed on non-tensor `state_dict()` entries | Narrowed `safe_tensor()` to `except (TypeError, ValueError)` and hashed `repr(entry)` for non-tensor `state_dict()` items (`utils.py:395, 412-415`). |


---

## Archived 2026-12-06 (v0.2.0)

- B7: `is_valid_tensor()` returns a bool (`tensor_invalid_reason()` gives the reason string).
- B11: `model_hash()` skips non-tensor `state_dict()` entries.
- B10/C10: `safe_tensor()` narrows exceptions to `ValueError`/`TypeError`.
- B9: `camel_to_kebab`/`camel_to_snake` share `_camel_split` (no double separators).
- Hygiene: no one-line `if`s or `print()` left in `utils.py`.
