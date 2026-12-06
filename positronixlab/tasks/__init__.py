"""PositronixLab tasks: canonical mask contract, ablation engine, benchmarks, and AtlasDiscoverer."""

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
    unpack_batch,
)
from positronixlab.tasks.masks import (
    AblationMode,
    Granularity,
    MaskApplier,
    SubnetworkMask,
    exclusive_masks,
)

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
