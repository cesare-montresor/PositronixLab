from __future__ import annotations

from typing import Any

from positronixlab.modularspace.space_step import SpaceStepSpec

PRESETS: dict[str, dict[str, Any]] = {
    # Reproduces ModularSpace v1: global distance_log + centers repulsion
    "v1_centers": {
        "modular_space_distance": "cosine",
        "modular_space_scoring": "quantile",
        "modular_space_weighting": "raw",
        "modular_space_contrast": "distance_log",
        "modular_space_loss_global": 1.0,
        "modular_space_loss_cluster": 0.0,
        "modular_space_loss_centers": 1.0,
        "modular_space_loss_batch": 0.0,
        "modular_space_loss_sigreg": 0.0,
    },
    # Reproduces layerspace_remixed.py: vectorized distance_log (global + cluster) + SIGReg on active centers
    "distance_sigreg_centers": {
        "modular_space_distance": "cosine",
        "modular_space_scoring": "quantile",
        "modular_space_weighting": "raw",
        "modular_space_contrast": "distance_log",
        "modular_space_loss_global": 1.0,
        "modular_space_loss_cluster": 1.0,
        "modular_space_loss_centers": 0.0,
        "modular_space_loss_batch": 0.0,
        "modular_space_loss_sigreg": 1.0,
        "modular_space_sigreg_method": "weak",
        "modular_space_sigreg_target": "centers",
    },
    # Reproduces layerspace_process_scores_simple.py: distance_log (global + cluster) + SIGReg on positions
    "distance_sigreg_positions": {
        "modular_space_distance": "cosine",
        "modular_space_scoring": "quantile",
        "modular_space_weighting": "raw",
        "modular_space_contrast": "distance_log",
        "modular_space_loss_global": 1.0,
        "modular_space_loss_cluster": 1.0,
        "modular_space_loss_centers": 0.0,
        "modular_space_loss_batch": 0.0,
        "modular_space_loss_sigreg": 1.0,
        "modular_space_sigreg_method": "weak",
        "modular_space_sigreg_target": "positions",
    },
    # Reproduces layerspace_process_scores.py: softmax CE + inverse-frequency weighting + SIGReg on positions
    "softmax_ce": {
        "modular_space_distance": "cosine",
        "modular_space_scoring": "quantile",
        "modular_space_weighting": "inv_freq",
        "modular_space_freq_alpha": 0.5,
        "modular_space_contrast": "softmax_ce",
        "modular_space_tau": 0.1,
        "modular_space_loss_global": 1.0,
        "modular_space_loss_cluster": 1.0,
        "modular_space_loss_centers": 0.0,
        "modular_space_loss_batch": 0.0,
        "modular_space_loss_sigreg": 1.0,
        "modular_space_sigreg_method": "weak",
        "modular_space_sigreg_target": "positions",
    },
    # Phase 2 HPO: distance_log + VICReg on positions (deterministic anti-collapse)
    "vicreg_positions": {
        "modular_space_distance": "cosine",
        "modular_space_scoring": "quantile",
        "modular_space_weighting": "raw",
        "modular_space_contrast": "distance_log",
        "modular_space_loss_global": 1.0,
        "modular_space_loss_cluster": 1.0,
        "modular_space_loss_centers": 0.0,
        "modular_space_loss_batch": 0.0,
        "modular_space_loss_sigreg": 0.0,
        "modular_space_loss_vicreg": 1.0,
        "modular_space_vicreg_target": "positions",
    },
    # Phase 2 HPO: distance_log + VICReg on active centers
    "vicreg_centers": {
        "modular_space_distance": "cosine",
        "modular_space_scoring": "quantile",
        "modular_space_weighting": "raw",
        "modular_space_contrast": "distance_log",
        "modular_space_loss_global": 1.0,
        "modular_space_loss_cluster": 1.0,
        "modular_space_loss_centers": 0.0,
        "modular_space_loss_batch": 0.0,
        "modular_space_loss_sigreg": 0.0,
        "modular_space_loss_vicreg": 1.0,
        "modular_space_vicreg_target": "centers",
    },
    # Phase 2 HPO: SimCLR NT-Xent + VICReg on positions + cosine sphere projection
    "simclr_vicreg": {
        "modular_space_distance": "cosine",
        "modular_space_scoring": "zscore_row",
        "modular_space_weighting": "ema_freq",
        "modular_space_freq_alpha": 0.5,
        "modular_space_contrast": "simclr",
        "modular_space_tau": 0.1,
        "modular_space_loss_global": 1.0,
        "modular_space_loss_cluster": 1.0,
        "modular_space_loss_centers": 0.0,
        "modular_space_loss_batch": 0.0,
        "modular_space_loss_sigreg": 0.0,
        "modular_space_loss_vicreg": 1.0,
        "modular_space_vicreg_target": "positions",
        "modular_space_project_sphere": True,
    },
    # Phase 2 HPO: softmax CE + EMA inverse-frequency weighting + SIGReg on positions
    "softmax_ce_ema": {
        "modular_space_distance": "cosine",
        "modular_space_scoring": "quantile",
        "modular_space_weighting": "ema_freq",
        "modular_space_freq_alpha": 0.5,
        "modular_space_contrast": "softmax_ce",
        "modular_space_tau": 0.1,
        "modular_space_loss_global": 1.0,
        "modular_space_loss_cluster": 1.0,
        "modular_space_loss_centers": 0.0,
        "modular_space_loss_batch": 0.0,
        "modular_space_loss_sigreg": 1.0,
        "modular_space_sigreg_method": "weak",
        "modular_space_sigreg_target": "positions",
    },
    # SUSReg (SPHERE-JEPA): spherical sliced Epps-Pulley on positions; weak weight (paper lambda = 0.05)
    "susreg_positions": {
        "modular_space_distance": "cosine",
        "modular_space_scoring": "quantile",
        "modular_space_weighting": "raw",
        "modular_space_contrast": "distance_log",
        "modular_space_loss_global": 1.0,
        "modular_space_loss_cluster": 1.0,
        "modular_space_loss_centers": 0.0,
        "modular_space_loss_batch": 0.0,
        "modular_space_loss_sigreg": 0.05,
        "modular_space_sigreg_method": "sphere",
        "modular_space_sigreg_target": "positions",
    },
    # Two-scope SIGReg: between cluster centroids + within-cluster isotropy
    "sigreg_two_scope": {
        "modular_space_distance": "cosine",
        "modular_space_scoring": "quantile",
        "modular_space_weighting": "raw",
        "modular_space_contrast": "distance_log",
        "modular_space_loss_global": 1.0,
        "modular_space_loss_cluster": 1.0,
        "modular_space_loss_centers": 0.0,
        "modular_space_loss_batch": 0.0,
        "modular_space_loss_sigreg": 1.0,
        "modular_space_sigreg_method": "weak",
        "modular_space_sigreg_target": "clusters",
    },
    # Distance contrast + weak deterministic heat-kernel MMD uniformity (Expanding SPHERE-JEPA)
    "uniformity_heat": {
        "modular_space_distance": "cosine",
        "modular_space_scoring": "quantile",
        "modular_space_weighting": "raw",
        "modular_space_contrast": "distance_log",
        "modular_space_loss_global": 1.0,
        "modular_space_loss_cluster": 1.0,
        "modular_space_loss_centers": 0.0,
        "modular_space_loss_batch": 0.0,
        "modular_space_loss_sigreg": 0.0,
        "modular_space_loss_uniformity": 0.1,
        "modular_space_uniformity_kernel": "heat",
        "modular_space_uniformity_target": "positions",
    },
    # Spectral contrastive loss on the co-activation graph (built-in repulsion, no extra regularizer).
    # Cosine like every preset (normalised f); override modular_space_distance="euclidean" for the
    # paper's unconstrained form, whose optimum is spacemath.spectral_embedding.
    "spectral": {
        "modular_space_distance": "cosine",
        "modular_space_scoring": "quantile",
        "modular_space_weighting": "raw",
        "modular_space_contrast": "spectral",
        "modular_space_loss_global": 1.0,
        "modular_space_loss_cluster": 1.0,
        "modular_space_loss_centers": 0.0,
        "modular_space_loss_batch": 0.0,
        "modular_space_loss_sigreg": 0.0,
    },
    # X-CLR soft-target InfoNCE over units (softmax denominator provides uniformity)
    "xclr": {
        "modular_space_distance": "cosine",
        "modular_space_scoring": "quantile",
        "modular_space_weighting": "raw",
        "modular_space_contrast": "xclr",
        "modular_space_tau": 0.1,
        "modular_space_loss_global": 1.0,
        "modular_space_loss_cluster": 1.0,
        "modular_space_loss_centers": 0.0,
        "modular_space_loss_batch": 0.0,
        "modular_space_loss_sigreg": 0.0,
    },
}


def list_presets() -> list[str]:
    """Return sorted names of all registered space loss presets."""
    return sorted(PRESETS.keys())


def get_preset(name: str, **overrides: Any) -> dict[str, Any]:
    """Return a copy of a preset config dict with optional overrides (ideal for ablations)."""
    key = str(name).strip().lower()
    if key not in PRESETS:
        available = ", ".join(list_presets())
        raise KeyError(f"Unknown preset '{name}'. Available: [{available}]")
    cfg = dict(PRESETS[key])
    cfg.update(overrides)
    return cfg


def get_preset_spec(name: str, **overrides: Any) -> SpaceStepSpec:
    """Return a `SpaceStepSpec` instantiated from a preset + optional overrides."""
    return SpaceStepSpec.from_dict(get_preset(name, **overrides))
