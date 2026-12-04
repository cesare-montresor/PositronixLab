# PositronixLab Pipeline System

The `positronixlab.pipeline` package provides two layers:

1. **Composable Configuration (`BaseConfig`, `PipelineConfig`, `PipelineConfigV1`, `PipelineConfigV2`)** — flat, typed dataclasses with deterministic hashing, immutable updates, and JSON/YAML persistence.
2. **Multiprocess Execution Orchestration (`Pipeline`, `PipelineOptions`)** — a generic abstract base class wrapping `parallelazy.PluginManager` to manage plugin lifecycles, shared environment state, polling/timeouts, monitoring, and error collection.

---

## Architecture

```mermaid
classDiagram
    class BaseConfig {
        +str name
        +signature() str
        +to_dict() dict
        +to_yaml() str
        +with_updates(**overrides) Self
        +save(filepath) Path
        +load(filepath) Self
        +from_dict(data) Self
    }

    class PipelineConfig {
        +Optional~int~ seed
        +Optional~str~ device
    }

    class PipelineConfigV1 {
        +...V1 ModularSpace fields...
    }

    class PipelineConfigV2 {
        +...V2 LayerSpace/SpaceStep fields...
    }

    class ManagerOptions {
        <<parallelazy>>
    }

    class PipelineOptions {
        +bool terminate_on_error
        +Optional~float~ timeout_sec
        +float poll_interval
        +Optional~float~ status_log_interval
        +bool verbose
        +bool parallel_plugins
        +to_manager_kwargs() dict
        +with_updates(**overrides) PipelineOptions
    }

    class Pipeline {
        <<abstract>>
        +PipelineConfig config
        +PipelineOptions options
        +PluginManager plugin_manager
        +work_dir str
        +log_dir str
        +run_log_dir str
        +enable_monitoring(hotkey) None
        +run(parallel) None
        +get_env(key) Any
        +all_plugins_terminated() bool
        +is_complete()* bool
        +is_error() bool
        +get_errors() dict
        +wait(...) None
        +shutdown() None
        +close() None
    }

    BaseConfig <|-- PipelineConfig
    PipelineConfig <|-- PipelineConfigV1
    PipelineConfig <|-- PipelineConfigV2
    ManagerOptions <|-- PipelineOptions
    Pipeline --> PipelineConfig : publishes to env["pipeline_config"]
    Pipeline --> PipelineOptions : configures PluginManager & wait()
```

### Separation of Concerns

- **`config` (`PipelineConfig`)** holds *experiment/model hyperparameters* and is published into the `parallelazy` shared environment under the key `"pipeline_config"` so every spawned plugin worker receives the exact same configuration.
- **`options` (`PipelineOptions`)** holds *runtime execution controls* (directories, logging, polling interval, error termination, timeout, parallel startup) and stays on the host process to configure `PluginManager` and `Pipeline.wait()`.

---

## Module Layout

| File | Exports | Purpose |
|---|---|---|
| `positronixlab/pipeline/__init__.py` | `BaseConfig` (eager); `Pipeline`, `PipelineConfig`, `PipelineOptions`, `PipelineConfigV1`, `PipelineConfigV2` (lazy) | Package entry point using PEP 562 `__getattr__` so importing `BaseConfig` (or `PipelineConfig` / `V1` / `V2`) avoids loading `parallelazy`. |
| `positronixlab/pipeline/config.py` | `BaseConfig` | Framework-independent dataclass base used by all composable domain config mixins (`DataConfig`, `TrainConfig`, `MetaModelConfig`, `LayerSpaceConfig`, `PipelineConfig`). |
| `positronixlab/pipeline/pipeline_config.py` | `PipelineConfig` (eager); `PipelineOptions` (lazy) | Minimal `parallelazy`-free `PipelineConfig` base (`seed`, `device`), with a PEP 562 lazy re-export of `PipelineOptions` (guarded by `TYPE_CHECKING`). |
| `positronixlab/pipeline/pipeline_options.py` | `PipelineOptions` | `parallelazy.plugin_data.ManagerOptions` subclass for runtime execution controls. |
| `positronixlab/pipeline/pipeline.py` | `Pipeline` | Generic ABC wrapping `parallelazy.PluginManager`. Subclassed by `positronixlab.nas.trial_pipeline.TrialPipeline` and concrete pipelines in `AtlasCompose`. |
| `positronixlab/pipeline/pipeline_config_v1.py` | `PipelineConfigV1` | Flat monolithic config for `ModularSpace` (V1). |
| `positronixlab/pipeline/pipeline_config_v2.py` | `PipelineConfigV2` | Flat monolithic config for `LayerSpace` + `SpaceStep` (V2). |

---

## API Reference

### `BaseConfig` (`config.py`)

Minimal dataclass base with `name: str = "default_config"`.

| Method | Behavior |
|---|---|
| `signature() -> str` | Deterministic MD5 hex digest over `json.dumps(self.to_dict(), sort_keys=True, default=str)`. |
| `to_dict() -> dict[str, Any]` | Deep dictionary conversion via `dataclasses.asdict(self)`. |
| `to_yaml() -> str` | YAML string via `yaml.safe_dump(_yaml_safe(self.to_dict()), sort_keys=False)` (tuples are converted recursively to lists for safe YAML output). |
| `with_updates(**overrides) -> Self` | Returns a new instance via `dataclasses.replace()`, silently ignoring keys not defined on the dataclass. Never mutates `self`. |
| `save(filepath: str \| Path) -> Path` | Creates parent directories as needed; writes JSON if `path.suffix.lower() == ".json"`, otherwise safe YAML via `yaml.safe_dump(_yaml_safe(...))`; returns the `Path`. |
| `load(filepath: str \| Path) -> Self` | Reads JSON (`.json`) or YAML (`yaml.safe_load`), validates the root object is a mapping (raising `ValueError` otherwise), and constructs via `cls.from_dict(data or {})`. |
| `from_dict(data: dict[str, Any]) -> Self` | Filters out unknown keys, preserves `None`, unwraps `Optional[T]` and `T \| None` (both runtime types and string annotations), coerces `list` to `tuple` for tuple-typed fields, and performs best-effort primitive coercion (`bool`, `int`, `float`, `str`). |

### `PipelineOptions` (`pipeline_options.py`)

Defined in `pipeline_options.py` (and lazily re-exported by `pipeline_config.py` and `positronixlab.pipeline`). Extends `parallelazy.plugin_data.ManagerOptions` with pipeline-level controls:

| Field | Default | Description |
|---|---|---|
| `terminate_on_error` | `True` | If `True`, `wait()` calls `shutdown()` and raises `RuntimeError` when a plugin enters `"error"`. |
| `timeout_sec` | `None` | Maximum wall-clock seconds for `wait()`. `None` waits indefinitely. |
| `poll_interval` | `0.25` | Sleep duration (seconds) between `wait()` polls. |
| `status_log_interval` | `None` | Periodic status logging interval (seconds). `None` disables periodic snapshots. |
| `verbose` | `False` | When `True`, `_log_status_snapshot()` logs all plugins; when `False`, only plugins with problems. |
| `parallel_plugins` | `True` | Default `parallel` argument for `PluginManager.start_all_plugins()`. |

Helper methods:
- `to_manager_kwargs() -> Dict[str, Any]` — returns only the fields defined on `ManagerOptions` for passing to `PluginManager(**kwargs)`.
- `with_updates(**overrides) -> PipelineOptions` — returns a new `PipelineOptions` with valid overrides applied.

### `Pipeline` (`pipeline.py`)

Abstract base class wrapping `parallelazy.PluginManager`.

**Lifecycle flow:**
```
__init__(config, options)
   ├─ creates PluginManager(**options.to_manager_kwargs())
   ├─ sets plugin_manager.worker_pydebug = is_debugpy_attached()
   └─ publishes config to env["pipeline_config"]
        │
        ▼
  (subclass loads plugins)
        │
        ▼
  run(parallel=None)  ──► plugin_manager.start_all_plugins(...)
        │
        ▼
  wait(...)           ──► polls is_error(), is_complete(), timeout
        │
        ▼
  shutdown() / close() (idempotent; also invoked by __exit__)
```

**Abstract method:**
- `is_complete(self) -> bool` — subclasses define completion criteria (e.g., checking a shared env flag or `all_plugins_terminated()`).

**Key methods & properties:**
- `work_dir`, `log_dir`, `run_log_dir` — forwarded from `self.plugin_manager`.
- `enable_monitoring(hotkey="m")` — enables `parallelazy` runtime monitoring and optional report hotkey.
- `get_env(key=None)` — reads a single key or the entire shared environment dict.
- `all_plugins_terminated()` — `True` iff at least one plugin is loaded and none have `process_alive == True`.
- `is_error()` — `True` if any plugin's `worker_status.state == "error"`, or if a plugin process died abruptly (`not status.process_alive` while `worker_status.state == "running"`).
- `get_errors()` — returns `{plugin_id: [error_msgs]}` preferring `worker_status.errors` (stringifying list/tuple entries), falling back to `plugin_errors(plugin_id)` (wrapped in `try/except`) when alive, or formatting a positive integer error count as `["Worker reported N error(s)"]`.
- `wait(...)` — blocks until `is_complete()`, error, or `timeout_sec`. Records collected errors in `self._last_errors` on error or timeout; on timeout it calls `shutdown()` and raises `TimeoutError` (on error with `terminate_on_error=True` it shuts down and raises `RuntimeError`). Deduplicates repeated identical error logs when `terminate_on_error=False`.
- `shutdown()` / `close()` — idempotent teardown; `Pipeline` supports `with MyPipeline(...) as p:`.

---

## Further Reading

- See [`reports/open/pipeline_analysis.md`](file:///home/cesare/Projects/PositronixLab/reports/open/pipeline_analysis.md) for the historical design analysis and refactor notes.
