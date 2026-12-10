from typing import TYPE_CHECKING

from positronixlab.pipeline.config import BaseConfig

if TYPE_CHECKING:
    from positronixlab.pipeline.pipeline import Heartbeat, Pipeline, StalledError
    from positronixlab.pipeline.pipeline_config import PipelineConfig
    from positronixlab.pipeline.pipeline_options import PipelineOptions

_LAZY_EXPORTS = {
    "Heartbeat": ("positronixlab.pipeline.pipeline", "Heartbeat"),
    "Pipeline": ("positronixlab.pipeline.pipeline", "Pipeline"),
    "StalledError": ("positronixlab.pipeline.pipeline", "StalledError"),
    "PipelineConfig": ("positronixlab.pipeline.pipeline_config", "PipelineConfig"),
    "PipelineOptions": ("positronixlab.pipeline.pipeline_options", "PipelineOptions"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_path, attr = _LAZY_EXPORTS[name]
        module = __import__(module_path, fromlist=[attr])
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BaseConfig",
    "Heartbeat",
    "Pipeline",
    "PipelineConfig",
    "PipelineOptions",
    "StalledError",
]
