"""External SOTA baselines organized by work (csordas, lepori, neurosurgeon).

Exports are lazy (PEP 562) so ``import positronixlab.baselines`` stays cheap; the per-paper
subpackages load on first attribute access.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from positronixlab.baselines import csordas, lepori, neurosurgeon
    from positronixlab.baselines.artifacts import (
        BaselineArtifact,
        BaselineArtifactLoader,
        CheckpointStore,
    )
    from positronixlab.baselines.base import (
        CompositionalDataProvider,
        SOTADatasetSpec,
        SOTAModel,
        SOTAModelSpec,
        SubtaskSplit,
    )
    from positronixlab.baselines.csordas import CsordasGumbelDiscoverer
    from positronixlab.baselines.lepori import (
        ContinuousSparsificationDiscoverer,
        OddOneOutHead,
    )
    from positronixlab.baselines.loader import DataProviderLoader, ModelLoader
    from positronixlab.baselines.neurosurgeon import (
        NeuroSurgeonDiscoverer,
        is_neurosurgeon_available,
        wrap_with_neurosurgeon,
    )
    from positronixlab.utils.layers import (
        MASKABLE_LAYER_TYPES,
        get_maskable_layer_names,
    )

_SUBPACKAGES = ("csordas", "lepori", "neurosurgeon")

_LAZY_EXPORTS: dict[str, str] = {
    **dict.fromkeys(
        ("BaselineArtifact", "BaselineArtifactLoader", "CheckpointStore"),
        "positronixlab.baselines.artifacts",
    ),
    **dict.fromkeys(
        ("CompositionalDataProvider", "SOTADatasetSpec", "SOTAModel", "SOTAModelSpec", "SubtaskSplit"),
        "positronixlab.baselines.base",
    ),
    "CsordasGumbelDiscoverer": "positronixlab.baselines.csordas",
    "ContinuousSparsificationDiscoverer": "positronixlab.baselines.lepori",
    "OddOneOutHead": "positronixlab.baselines.lepori",
    "DataProviderLoader": "positronixlab.baselines.loader",
    "ModelLoader": "positronixlab.baselines.loader",
    **dict.fromkeys(
        ("NeuroSurgeonDiscoverer", "is_neurosurgeon_available", "wrap_with_neurosurgeon"),
        "positronixlab.baselines.neurosurgeon",
    ),
    "MASKABLE_LAYER_TYPES": "positronixlab.utils.layers",
    "get_maskable_layer_names": "positronixlab.utils.layers",
}


def __getattr__(name: str) -> Any:
    if name in _SUBPACKAGES:
        value = importlib.import_module(f"{__name__}.{name}")
    elif name in _LAZY_EXPORTS:
        value = getattr(importlib.import_module(_LAZY_EXPORTS[name]), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "BaselineArtifact",
    "BaselineArtifactLoader",
    "CheckpointStore",
    "CompositionalDataProvider",
    "ContinuousSparsificationDiscoverer",
    "CsordasGumbelDiscoverer",
    "DataProviderLoader",
    "MASKABLE_LAYER_TYPES",
    "ModelLoader",
    "NeuroSurgeonDiscoverer",
    "OddOneOutHead",
    "SOTADatasetSpec",
    "SOTAModel",
    "SOTAModelSpec",
    "SubtaskSplit",
    "csordas",
    "get_maskable_layer_names",
    "is_neurosurgeon_available",
    "lepori",
    "neurosurgeon",
    "wrap_with_neurosurgeon",
]
