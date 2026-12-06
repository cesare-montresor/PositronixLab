"""PositronixLab tasks: canonical mask contract, ablation engine, benchmarks, and AtlasDiscoverer.

Exports are lazy (PEP 562) so ``import positronixlab.tasks`` stays cheap.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from positronixlab.tasks.atlas_discoverer import AtlasDiscoverer
    from positronixlab.tasks.benchmarks import (
        BenchmarkReport,
        CompositionalAblationBenchmark,
        MaskPolicy,
        ModularityBenchmark,
        SubnetworkEvalResult,
        compute_confusion_delta,
        compute_mask_sharing,
        default_eval_accuracy,
        evaluate_half_mask_control,
        evaluate_stability,
        make_accuracy_fn,
        pairwise_mask_stability_iou,
        resolve_subtask_criterion,
    )
    from positronixlab.tasks.discoverer import (
        RandomMaskDiscoverer,
        SubnetworkDiscoverer,
        UntrainedModelBaseline,
    )
    from positronixlab.tasks.masks import (
        AblationMode,
        Granularity,
        MaskApplier,
        SubnetworkMask,
        exclusive_masks,
    )
    from positronixlab.utils.layers import unpack_batch

_LAZY_EXPORTS: dict[str, str] = {
    "AtlasDiscoverer": "positronixlab.tasks.atlas_discoverer",
    **dict.fromkeys(
        (
            "BenchmarkReport",
            "CompositionalAblationBenchmark",
            "MaskPolicy",
            "ModularityBenchmark",
            "SubnetworkEvalResult",
            "compute_confusion_delta",
            "compute_mask_sharing",
            "default_eval_accuracy",
            "evaluate_half_mask_control",
            "evaluate_stability",
            "make_accuracy_fn",
            "pairwise_mask_stability_iou",
            "resolve_subtask_criterion",
        ),
        "positronixlab.tasks.benchmarks",
    ),
    **dict.fromkeys(
        ("RandomMaskDiscoverer", "SubnetworkDiscoverer", "UntrainedModelBaseline"),
        "positronixlab.tasks.discoverer",
    ),
    **dict.fromkeys(
        ("AblationMode", "Granularity", "MaskApplier", "SubnetworkMask", "exclusive_masks"),
        "positronixlab.tasks.masks",
    ),
    "unpack_batch": "positronixlab.utils.layers",
}


def __getattr__(name: str) -> Any:
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_path), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "AblationMode",
    "AtlasDiscoverer",
    "BenchmarkReport",
    "CompositionalAblationBenchmark",
    "Granularity",
    "MaskApplier",
    "MaskPolicy",
    "ModularityBenchmark",
    "RandomMaskDiscoverer",
    "SubnetworkDiscoverer",
    "SubnetworkEvalResult",
    "SubnetworkMask",
    "UntrainedModelBaseline",
    "compute_confusion_delta",
    "compute_mask_sharing",
    "default_eval_accuracy",
    "evaluate_half_mask_control",
    "evaluate_stability",
    "exclusive_masks",
    "make_accuracy_fn",
    "pairwise_mask_stability_iou",
    "resolve_subtask_criterion",
    "unpack_batch",
]
