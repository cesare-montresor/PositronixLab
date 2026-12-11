from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

from parallelazy.plugin_data import ManagerOptions


@dataclass
class PipelineOptions(ManagerOptions):
    """
    Runtime execution options for `Pipeline`, extending `parallelazy.ManagerOptions`
    with pipeline-level polling, error-handling, and debug timeout controls.
    """

    # Plugin start (parallelazy default 10 s): a spawned worker imports torch and the plugin's
    # dependencies (FAISS, scikit-learn: ~3.5 s idle); with several pipelines starting at once
    # (AtlasCompose Phase 2 workers) 10 s was exceeded and runs failed at load.
    timeout_start: float = 60.0
    terminate_on_error: bool = True
    timeout_sec: float | None = None
    # Abort a run whose progress marker (shared env ``Pipeline.HEARTBEAT_ENV_KEY``, set by
    # plugins through ``Heartbeat``) has not changed for this many seconds (None = off). Unlike
    # ``timeout_sec`` it never stops a slow run that keeps making progress.
    heartbeat_sec: float | None = None
    poll_interval: float = 0.25
    status_log_interval: float | None = None
    verbose: bool = False
    parallel_plugins: bool = True

    def to_manager_kwargs(self) -> dict[str, Any]:
        """Return only the fields accepted by `parallelazy.PluginManager(...)`."""
        manager_field_names = {f.name for f in fields(ManagerOptions)}
        return {name: getattr(self, name) for name in manager_field_names}

    def with_updates(self, **overrides: Any) -> PipelineOptions:
        valid = {f.name for f in fields(self)}
        filtered = {k: v for k, v in overrides.items() if k in valid}
        return replace(self, **filtered)
