# `positronixlab/pipeline` — Solved Issues Archive

> **Archived:** 2026-11-27 (`v0.1.3` / `5740a0c` + working tree).
> **Active open issues:** See [pipeline_analysis.md](file:///home/cesare/Projects/PositronixLab/reports/pipeline_analysis.md).

---

## Resolved Bugs

| ID | Summary | Resolution Evidence |
| :--- | :--- | :--- |
| **B5** | `Pipeline.get_errors()` did not guard against worker-exit race in `plugin_errors()` | Wrapped `plugin_errors(plugin_id)` in `try/except Exception` (`pipeline.py:100-106`). *(Note: introduced empty-list fallback regression tracked in active `pipeline_analysis.md`.)* |
| **v0.1.3 A9d** | `BaseConfig.signature()` MD5 failed under FIPS | Passes `usedforsecurity=False` to `hashlib.md5` (`config.py:24`). |
| **Regression (2026-11-27)** | `Pipeline.get_errors()` skipped `plugin_errors(plugin_id)` fallback when `worker_status.errors == []` | Fixed `pipeline.py:98` (`if isinstance(raw_errs, (list, tuple)) and raw_errs:`); `test_pipeline_is_error_and_get_errors` passes. |
| **v0.1.3 C6 / `S110` (2026-11-27)** | Silent `except Exception: pass` in `get_errors()` and `shutdown()` | Replaced with `logger.debug(..., exc_info=True)` (`pipeline.py:106, 187`). |
| **Cleanup (2026-11-27)** | `pipeline/__init__.py` did not cache lazy exports in `globals()` | Added `globals()[name] = value` caching (`pipeline/__init__.py:16`). |
| **B2 (`b414936`)** | `BaseConfig.from_dict()` skipped `Optional[T]` & PEP 604 `T \| None` union coercion and tuple coercion | Upgraded `pipeline/config.py` with `get_type_hints` / `Optional` unwrapping and tuple coercion; both B2 xfails removed and passing. |
| **B7 (`b414936`)** | `BaseConfig.load()` crashed on non-dict YAML/JSON root; `save()` used `yaml.dump` vs `safe_load` & case-sensitive `.json` | Switched to `yaml.safe_dump` + tuple/dict validation in `pipeline/config.py`; B7 xfail removed and passing. |
| **B1 (2026-11-27)** | `PipelineConfig` transitively imported `parallelazy` via `PipelineOptions(ManagerOptions)` | Moved `PipelineOptions` to `pipeline/pipeline_options.py` with lazy PEP 562 export in `pipeline/__init__.py` & `pipeline_config.py`; guarded `PipelineConfig` type hints under `if TYPE_CHECKING:` across `deeplearning`, `metamodel`, `modularobserver`, `modularspace`, and `tasks/compositionality`. Verified with `sys.modules['parallelazy'] = None`. |
| **B3 (2026-11-30)** | `Pipeline.wait()` spammed error logs when `terminate_on_error=False`, overslept past timeout, and lost errors after `shutdown()` | Deduplicated error logging, clamped `sleep_for` to remaining timeout, and cached `self._last_errors` before `shutdown()` (`pipeline.py:133-163`). |


---

Archived 2026-12-06 (v0.2.0)

# `positronixlab/pipeline` — Open Issues Analysis

> **Status (2026-11-27 — `b414936`):** **34 passed, 0 xfailed, 0 failed** (`tests/pipeline/`).
> **Solved issues archive:** Resolved B2, B5, B7, v0.1.3 A9d/C6, `get_errors()` empty-list regression, and lazy-export caching moved to [solved/pipeline_solved.md](file:///home/cesare/Projects/PositronixLab/reports/solved/pipeline_solved.md).

---

## 1. Open Bugs & Defects

### High / Medium Severity

1. **`Pipeline.is_error()` misses abrupt worker crashes (SIGKILL / OOM) (B4)**
   - **Location:** `positronixlab/pipeline/pipeline.py:77-83`
   - **Details:** Only checks `worker_status.state == "error"`, missing workers whose process died abruptly while `worker_status` is `None` or `"running"`.

### Low Severity

4. **`Pipeline.__init__` `_closed` init order & `close()` ordering (B6 remaining):** `pipeline.py:34-38, 192-194`.
5. **`_log_status_snapshot()` logs errors at `INFO` level (B8):** `pipeline.py:178-179`.

---

## 2. Open Design Issues

- Duplicate `epochs` vs `train_epochs` and inconsistent `input_reduce_every=0` vs `output_reduce_every=-1` in `PipelineConfigV1`/`V2`; stale `PipelineConfigV1` docstring.
- `PipelineOptions` does not share `BaseConfig` serialization API.
- `pipeline/__init__.py` lacks an `if TYPE_CHECKING:` block.
