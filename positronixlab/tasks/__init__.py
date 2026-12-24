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
        atom_mask_overlaps,
        compute_confusion_delta,
        compute_mask_sharing,
        default_eval_accuracy,
        evaluate_half_mask_control,
        evaluate_stability,
        majority_rate,
        make_accuracy_fn,
        pairwise_mask_stability_iou,
        protocol_metrics,
        resolve_subtask_criterion,
    )
    from positronixlab.tasks.composition import (
        LayerIO,
        build_partition,
        collect_layer_io,
        composition_masks,
        hop_concentration,
        route_information,
    )
    from positronixlab.tasks.discoverer import (
        RandomMaskDiscoverer,
        SubnetworkDiscoverer,
        UntrainedModelBaseline,
    )
    from positronixlab.tasks.edge_masks import (
        EdgeActivity,
        collect_edge_activity,
        edge_readout,
        grow_mask_to_retention,
        prune_mask_to_retention,
        removal_report,
    )
    from positronixlab.tasks.grouping_eval import (
        BatteryConfig,
        EvalContext,
        Grouping,
        NullStat,
        eval_agreement,
        eval_lesions,
        eval_location,
        eval_masks,
        eval_redundancy,
        eval_sample_agreement,
        eval_stability,
        eval_structure,
        label_masks,
        null_stat,
        random_like,
        run_battery,
        shuffle_grouping,
        shuffle_null,
        task_output_units,
        unit_view,
        usage_lift,
    )
    from positronixlab.tasks.masks import (
        AblationMode,
        Granularity,
        MaskApplier,
        SubnetworkMask,
        compose_masks,
        exclusive_masks,
        removed_atom_masks,
        union_masks,
    )
    from positronixlab.tasks.modular_training import ModularGate, ramp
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
            "atom_mask_overlaps",
    "compose_masks",
    "composition_masks",
    "compute_confusion_delta",
            "compute_mask_sharing",
            "default_eval_accuracy",
            "evaluate_half_mask_control",
            "evaluate_stability",
            "atom_mask_overlaps",
            "majority_rate",
            "make_accuracy_fn",
            "pairwise_mask_stability_iou",
            "protocol_metrics",
            "resolve_subtask_criterion",
        ),
        "positronixlab.tasks.benchmarks",
    ),
    **dict.fromkeys(
        ("RandomMaskDiscoverer", "SubnetworkDiscoverer", "UntrainedModelBaseline"),
        "positronixlab.tasks.discoverer",
    ),
    **dict.fromkeys(
        (
            "AblationMode",
            "Granularity",
            "MaskApplier",
            "SubnetworkMask",
            "compose_masks",
            "exclusive_masks",
            "removed_atom_masks",
            "union_masks",
        ),
        "positronixlab.tasks.masks",
    ),
    **dict.fromkeys(
        ("EdgeActivity", "collect_edge_activity", "edge_readout", "grow_mask_to_retention", "prune_mask_to_retention", "removal_report"),
        "positronixlab.tasks.edge_masks",
    ),
    **dict.fromkeys(
        (
            "BatteryConfig",
            "EvalContext",
            "Grouping",
            "NullStat",
            "eval_agreement",
            "eval_lesions",
            "eval_location",
            "eval_masks",
            "eval_redundancy",
            "eval_sample_agreement",
            "eval_stability",
            "eval_structure",
            "label_masks",
            "null_stat",
            "random_like",
            "run_battery",
            "shuffle_grouping",
            "shuffle_null",
            "task_output_units",
            "unit_view",
            "usage_lift",
        ),
        "positronixlab.tasks.grouping_eval",
    ),
    **dict.fromkeys(("ModularGate", "ramp"), "positronixlab.tasks.modular_training"),
    **dict.fromkeys(
        ("LayerIO", "build_partition", "collect_layer_io", "composition_masks", "hop_concentration", "route_information"),
        "positronixlab.tasks.composition",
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
    "BatteryConfig",
    "BenchmarkReport",
    "CompositionalAblationBenchmark",
    "EdgeActivity",
    "EvalContext",
    "Granularity",
    "Grouping",
    "LayerIO",
    "MaskApplier",
    "MaskPolicy",
    "ModularGate",
    "ModularityBenchmark",
    "NullStat",
    "RandomMaskDiscoverer",
    "SubnetworkDiscoverer",
    "SubnetworkEvalResult",
    "SubnetworkMask",
    "UntrainedModelBaseline",
    "atom_mask_overlaps",
    "build_partition",
    "collect_edge_activity",
    "collect_layer_io",
    "compose_masks",
    "composition_masks",
    "compute_confusion_delta",
    "compute_mask_sharing",
    "default_eval_accuracy",
    "edge_readout",
    "eval_agreement",
    "eval_lesions",
    "eval_location",
    "eval_masks",
    "eval_redundancy",
    "eval_sample_agreement",
    "eval_stability",
    "eval_structure",
    "evaluate_half_mask_control",
    "evaluate_stability",
    "exclusive_masks",
    "grow_mask_to_retention",
    "hop_concentration",
    "label_masks",
    "majority_rate",
    "make_accuracy_fn",
    "null_stat",
    "pairwise_mask_stability_iou",
    "protocol_metrics",
    "prune_mask_to_retention",
    "ramp",
    "random_like",
    "removal_report",
    "removed_atom_masks",
    "resolve_subtask_criterion",
    "route_information",
    "run_battery",
    "shuffle_grouping",
    "shuffle_null",
    "task_output_units",
    "union_masks",
    "unit_view",
    "unpack_batch",
    "usage_lift",
]
