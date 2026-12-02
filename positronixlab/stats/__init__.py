from __future__ import annotations

from typing import TYPE_CHECKING, Any

from positronixlab.stats.hypothesis import (
    mean_std_ci95,
    paired_cohens_d,
    paired_ttest_p,
    pearson_r,
)

if TYPE_CHECKING:
    from positronixlab.stats.filter import DisplacementFilter
    from positronixlab.stats.processor import (
        PROCESSORS,
        OverallProcessor,
        Processor,
        UmapProcessor,
    )
    from positronixlab.stats.reducer import (
        REDUCERS,
        DisplacementReducer,
        EmaReducer,
        LastReducer,
        MeanReducer,
        Reducer,
        WindowReducer,
    )
    from positronixlab.stats.stream import Stream

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DisplacementFilter": ("positronixlab.stats.filter", "DisplacementFilter"),
    "PROCESSORS": ("positronixlab.stats.processor", "PROCESSORS"),
    "OverallProcessor": ("positronixlab.stats.processor", "OverallProcessor"),
    "Processor": ("positronixlab.stats.processor", "Processor"),
    "UmapProcessor": ("positronixlab.stats.processor", "UmapProcessor"),
    "REDUCERS": ("positronixlab.stats.reducer", "REDUCERS"),
    "DisplacementReducer": ("positronixlab.stats.reducer", "DisplacementReducer"),
    "EmaReducer": ("positronixlab.stats.reducer", "EmaReducer"),
    "LastReducer": ("positronixlab.stats.reducer", "LastReducer"),
    "MeanReducer": ("positronixlab.stats.reducer", "MeanReducer"),
    "Reducer": ("positronixlab.stats.reducer", "Reducer"),
    "WindowReducer": ("positronixlab.stats.reducer", "WindowReducer"),
    "Stream": ("positronixlab.stats.stream", "Stream"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_path, attr = _LAZY_EXPORTS[name]
        module = __import__(module_path, fromlist=[attr])
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "PROCESSORS",
    "REDUCERS",
    "DisplacementFilter",
    "DisplacementReducer",
    "EmaReducer",
    "LastReducer",
    "MeanReducer",
    "OverallProcessor",
    "Processor",
    "Reducer",
    "Stream",
    "UmapProcessor",
    "WindowReducer",
    "mean_std_ci95",
    "paired_cohens_d",
    "paired_ttest_p",
    "pearson_r",
]
