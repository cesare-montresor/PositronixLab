# Utils System Architecture

## 1. Purpose

`positronixlab/utils` is the shared low-level utility module for `positronixlab`. It provides standalone helper functions for process/FD management, session paths, string and thread naming, tensor validation/inspection, RNG seeding, classification metrics, metric tracking, deterministic hashing, multi-format/atomic data serialization, and lightweight CPU/GPU resource telemetry.

## 2. Module Layout

```
positronixlab/utils/
├── __init__.py          # Re-exports all 25 public symbols (23 functions + 2 telemetry classes)
├── utils.py             # All 23 utility functions and module-level state
└── telemetry.py         # ResourceSnapshot and ResourceMonitor (wall-clock, RSS, CUDA VRAM)

docs/utils/
├── UTILS_SYSTEM.md      # Architecture and technical reference (this file)
└── UTILS_USAGE.md       # Practical usage guide and examples
tests/utils/test_utils.py
examples/utils/example_utils.py
reports/open/utils_analysis.md
```

## 3. Function & Class Inventory

### Utility Functions ([`positronixlab/utils/utils.py`](file:///home/cesare/Projects/PositronixLab/positronixlab/utils/utils.py))

| Category | Function | Signature | Notes |
|---|---|---|---|
| **Process & I/O Control** | `process_start_spawn` | `(force=False)` | Sets `multiprocessing` start method to `'spawn'` if unset; warns if non-`spawn`. |
| | `suppress_output` | `(stderr: bool = True)` | Thread-safe, re-entrant (`RLock` + ref-counted) context manager that flushes `sys.stderr`/`sys.stdout` and redirects fd `2` or `1` to `os.devnull`. |
| **Paths & Naming** | `session_path` | `(name: str, uid: Any \| None = None, createDirectory: bool = True, force: bool = False, basedir: str \| os.PathLike[str] \| None = None) -> str` | Sanitizes `name`, resolves `basedir` (`$POSITRONIXLAB_OUTPUT_DIR` or `"output"`), and caches paths per `(basedir, safe_name, uid)` in `_session_paths`. |
| | `camel_to_kebab` | `(text)` | Converts `CamelCase` to `kebab-case`. |
| | `camel_to_snake` | `(text)` | Converts `CamelCase` to `snake_case`. |
| | `get_thread_name` | `()` | Returns normalized lowercase current thread name (extracts `(...)` target if present). |
| | `module_name` | `(module)` | Returns `module.__class__.__module__` for an object instance. |
| | `class_name` | `(module)` | Returns `module.__class__.__name__` for an object instance. |
| **Tensor Validation & Debug** | `is_valid_tensor` | `(tensor) -> bool` | `True` for a non-empty, finite tensor, else `False`. |
| | `tensor_invalid_reason` | `(tensor) -> str \| None` | Reason (`"none"`, `"not_tensor"`, `"empty"`, `"nan"`, `"inf"`) or `None` when valid. |
| | `assert_tensor` | `(tensor: torch.Tensor, name="tensor")` | Raises `ValueError` with the reason if invalid. |
| | `check_tensor` | `(tensor, name="tensor", debug: bool \| None = None)` | Checks `debug` (defaulting dynamically to module `utils.debug`) and raises `ValueError` on NaN/Inf. |
| | `info_tensor` | `(tensor, name="tensor", threshold=1e-10, debug: bool \| None = None)` | Prints shape, min, max, mean, NaN/Inf flags, and near-zero count when enabled; safely handles empty (`numel == 0`), integer, and bool tensors. |
| | `safe_tensor` | `(val: Any) -> torch.Tensor` | Converts tensors, scalars, NumPy arrays, or iterables into a CPU 1D+ `torch.Tensor`. |
| **Reproducibility & Hashing** | `seed_everything` | `(seed: int)` | Seeds Python `random`, `PYTHONHASHSEED`, NumPy, PyTorch CPU & `torch.cuda.manual_seed_all`, and sets `cudnn.deterministic = True`, `cudnn.benchmark = False`. |
| | `signature_settings` | `(data: dict, algo: str = "md5") -> str` | Deterministic hash (`sort_keys=True`) supporting standard JSON types plus `Path`, `np.generic`, `np.ndarray`, `torch.dtype`, `torch.device`, dataclasses, and `set`/`frozenset`. |
| | `model_hash` | `(model: torch.nn.Module, algo: str = "sha256") -> str` | Deterministic hash of all sorted `state_dict()` keys, tensor shapes/dtypes/raw `uint8` bytes, and `repr()` for non-tensor entries. |
| **Metrics & Tracking** | `truth_table_from_cm` | `(confusion_matrix: np.ndarray)` | Computes per-class `(tp, fp, fn, tn)` rows from an `N x N` confusion matrix. |
| | `f1s_from_truth_table` | `(tt: np.ndarray)` | Computes per-class F1 scores from a `(N, 4)` truth table. |
| | `set_best` | `(bests, key, val, min=True)` | Tracks best (min or max) value per key in a dict; returns `(rel_improvement, old_val)` or `(-1, current_best)`. |
| **Data Serialization** | `save_data` | `(path: str, data: Any, **kwargs: Any) -> bool` | Saves `.json` (default `indent=2`), `.yaml`/`.yml` (`yaml.safe_dump`), `.pkl`/`.pickle`, or `.pt`/`.pth` (case-insensitive extensions); creates parent dirs; forwards `**kwargs`. |
| | `load_data` | `(path: str, *, default: Any = _UNSET, **kwargs: Any) -> Any` | Loads `.json`, `.yaml`/`.yml` (`yaml.safe_load`, or `yaml.load` if `'Loader'` in `kwargs`), `.pkl`/`.pickle`, or `.pt`/`.pth` (defaults `weights_only=True`); returns `default` if file is missing (else raises `FileNotFoundError`). |
| | `atomic_write_json` | `(path: str \| os.PathLike[str], payload: Any, *, indent: int = 2, sort_keys: bool = True) -> Path` | Atomically writes JSON via a PID-scoped temp file, `flush()`, `os.fsync()`, and `os.replace()`. |
| | `to_plain_python` | `(obj: Any) -> Any` | Recursively converts PyTorch tensors and NumPy arrays/scalars to plain Python `dict`/`list`/primitives. |

### Resource Telemetry ([`positronixlab/utils/telemetry.py`](file:///home/cesare/Projects/PositronixLab/positronixlab/utils/telemetry.py))

| Class | Signature / Fields | Notes |
|---|---|---|
| `ResourceSnapshot` | `wall_time_sec`, `peak_rss_mb`, `peak_vram_mb`, `current_vram_mb` (all `float = 0.0`); `to_dict()` | Dataclass holding captured wall-clock duration, process peak CPU RSS (MB), and CUDA VRAM (MB). |
| `ResourceMonitor` | `(device: torch.device \| str \| None = None, reset_cuda_peak: bool = True)` | Context manager recording a `ResourceSnapshot` (accessible via `.snapshot`) using `time.monotonic`, `resource.getrusage`, and `torch.cuda.*memory_allocated`. |

## 4. Module-Level State & Side Effects

`utils.py` defines module-level state:
- `debug = False`: Global debug flag read dynamically at call time by `check_tensor` and `info_tensor` when `debug=None`.
- `_session_paths` and `last_session_path`: Per-key `(basedir, safe_name, uid)` cache and most-recent path populated by `session_path()`.
- `_SUPPRESS_LOCK` (`threading.RLock`) and `_SUPPRESS_STATE`: Synchronization and nesting ref-count state for `suppress_output()`.
- `logger = logging.getLogger(__name__)`: Module logger used by `save_data` for error reporting.

### Dependency Profile
Importing `positronixlab.utils` eagerly imports `torch`, `numpy`, `yaml` (PyYAML), `pickle`, `multiprocessing`, `hashlib`, `json`, `re`, `resource`, and `threading`.

## 5. Operational Caveats

- **Process-wide FD redirection**: `suppress_output()` is thread-safe and re-entrant across nested/concurrent callers and flushes Python stdio on entry/exit, but OS-level fd `1`/`2` redirection still affects all threads while active.
- **`check_tensor()` / `info_tensor()`** log through the `positronixlab.utils.utils` logger (INFO; ERROR on NaN/Inf), not `print`; configure logging to see them.
- **`safe_tensor()`** raises `TypeError` for strings, ragged or non-numeric input (no silent fallback).
- **PyTorch `weights_only=True`**: `load_data()` defaults to `weights_only=True` for `.pt`/`.pth` files; pass `weights_only=False` (or `map_location=...`) via `**kwargs` when loading arbitrary checkpoints.
- See [`reports/open/utils_analysis.md`](file:///home/cesare/Projects/PositronixLab/reports/open/utils_analysis.md) for historical audit notes.
