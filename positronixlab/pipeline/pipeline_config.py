from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from positronixlab.pipeline.config import BaseConfig

if TYPE_CHECKING:
    from positronixlab.pipeline.pipeline_options import PipelineOptions


@dataclass
class PipelineConfig(BaseConfig):
    """
    Base hyperparameter configuration for a `parallelazy`-backed `Pipeline`.

    Extend this (or compose with domain config mixins) for concrete pipelines.
    """

    seed: int | None = None
    device: str | None = None


def __getattr__(name: str) -> Any:
    if name == "PipelineOptions":
        from positronixlab.pipeline.pipeline_options import PipelineOptions

        globals()["PipelineOptions"] = PipelineOptions
        return PipelineOptions
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["PipelineConfig", "PipelineOptions"]
