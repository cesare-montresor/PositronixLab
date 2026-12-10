"""Hyperparameter optimization (Ax BO; architecture search is one use) package with lazy exports so ``TrialConfig``/``TrialPipeline`` do not eagerly import Ax/BoTorch."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from positronixlab.hpo.experiment import Experiment, ProgressReporter
    from positronixlab.hpo.trial_config import TrialConfig
    from positronixlab.hpo.trial_pipeline import (
        MetricValue,
        TrialPipeline,
        TrialResult,
        is_oom_error,
    )

_LAZY_EXPORTS = {
    "Experiment": ("positronixlab.hpo.experiment", "Experiment"),
    "MetricValue": ("positronixlab.hpo.trial_pipeline", "MetricValue"),
    "ProgressReporter": ("positronixlab.hpo.experiment", "ProgressReporter"),
    "TrialConfig": ("positronixlab.hpo.trial_config", "TrialConfig"),
    "TrialPipeline": ("positronixlab.hpo.trial_pipeline", "TrialPipeline"),
    "TrialResult": ("positronixlab.hpo.trial_pipeline", "TrialResult"),
    "is_oom_error": ("positronixlab.hpo.trial_pipeline", "is_oom_error"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_path, attr = _LAZY_EXPORTS[name]
        module = __import__(module_path, fromlist=[attr])
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
