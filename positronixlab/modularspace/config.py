from __future__ import annotations

from dataclasses import dataclass

from positronixlab.pipeline.config import BaseConfig


@dataclass
class LayerSpaceConfig(BaseConfig):
    """Composable hyperparameter config for `LayerSpace` / `SpaceStep` (the model space has `ModelSpaceConfig`)."""

    space_epochs: int = 1

    # Core space geometry & optimization
    modular_space_size: int = 6
    modular_space_lr: float = 0.01
    modular_space_active_q: float = 0.80
    modular_space_distance: str = "cosine"
    modular_modularize_decay: float = 0.95

    # Composable SpaceStep stage selectors
    modular_space_scoring: str = "quantile"
    modular_space_reducer: str | None = None
    modular_space_apply_activation: bool = False
    modular_space_weighting: str = "raw"  # | inv_freq | ema_freq | inv_freq_both | uniform | phi
    modular_space_contrast: str = "distance_log"  # + "spectral" | "xclr"

    # Composable loss weights (0.0 = skipped)
    modular_space_loss_global: float = 1.0
    modular_space_loss_on: float = 1.0
    modular_space_loss_off: float = 1.0
    modular_space_loss_cluster: float = 1.0
    modular_space_loss_batch: float = 0.0
    modular_space_loss_sigreg: float = 1.0

    # Method-specific knobs
    modular_space_tau: float = 0.1
    modular_space_freq_alpha: float = 0.0
    modular_space_sigreg_method: str = "weak"
    modular_space_sigreg_target: str = "centers"
    modular_space_sigreg_dim: int = 64
    modular_cnn_locality: float = 0.5
    modular_space_spatial_radius: int = 3

    # Per-layer space sizing
    modular_space_dim_rule: str = "fixed"  # "fixed" | "range" | "sqrt" | "log2"
    modular_space_dim_factor: float = 1.0
    modular_space_dim_min: int = 4
    modular_space_dim_max: int = 32

    # Space geometry post-step projection
    modular_space_project_sphere: bool = False

    # Scoring / weighting extras
    modular_space_score_scale: float = 2.0
    modular_space_relu_zero_guard: bool = False
    # top_k scorer: K relative to the width (spacemath.scoring.relative_k); None -> 1 - active_q
    modular_space_top_k_factor: float | None = None
    modular_space_top_k_min: str = "log2"
    modular_space_top_k_max: float = 0.5
    modular_space_freq_ema_decay: float = 0.99  # per 256 samples (spacemath.scoring.batch_decay)
    # score x |x| instead of x (after the activation, before the scorer)
    modular_space_signed_power: bool = False
    # sign_preserving_unit_running: EMA decay of each unit's scale, per 256 samples
    modular_space_scale_ema_decay: float = 0.99
    # phi weighting: (1 - lambda) raw + lambda phi, lambda = training progress 0 -> 1
    modular_space_phi_ramp: bool = False

    # Contrast / repulsion extras
    modular_space_margin: float = 1.0
    modular_space_repulsion_mode: str = "linear"  # "linear" | "log" | "exp"

    # VICReg regularization (0.0 = disabled)
    modular_space_loss_vicreg: float = 0.0
    modular_space_vicreg_var_weight: float = 1.0
    modular_space_vicreg_cov_weight: float = 1.0
    modular_space_vicreg_target: str = "positions"  # "positions" | "centers"

    # SIGReg extras: sigreg_method "weak" | "strong" | "sphere" (SUSReg);
    # sigreg_target "centers" | "positions" | "clusters" (two-scope: between centroids + within clusters)
    modular_space_sigreg_min_cluster_size: int = 8

    # Deterministic kernel uniformity on the sphere (0.0 = disabled)
    modular_space_loss_uniformity: float = 0.0
    modular_space_uniformity_kernel: str = "gaussian"  # "gaussian" | "heat" | "bandlimited"
    modular_space_uniformity_t: float | None = None  # gaussian: t (None -> 2); heat: t*d (None -> 5)
    modular_space_uniformity_degree: int = 2  # bandlimited max degree L
    modular_space_uniformity_target: str = "positions"  # "positions" | "centers"

    # Cluster-loss warmup / quality gate
    modular_space_cluster_warmup_epochs: int = 0
    modular_space_cluster_min_silhouette: float = 0.0

    # Per-layer LR scaling & annealing
    modular_space_lr_schedule: str = "none"  # "none" | "cosine" | "exp"
    modular_space_lr_gamma: float = 0.9
    modular_space_lr_scale_by_dim: bool = False

    # Space size: dim_rule "range" -> d = round(d_min (d_max / d_min)^t), d_min = max(4, ceil(log2 n)),
    # d_max = min(n - 1, ceil(f sqrt n)), f = modular_space_dim_max_factor, t = modular_space_dim_t in [0, 1]
    modular_space_dim_t: float = 0.5
    modular_space_dim_max_factor: float = 2.0
    # lr rule: "fixed" (lr as given) | "coordinate" (lr x coordinate scale: sphere lr / sqrt(D),
    # Euclidean N(0, I) lr)
    modular_space_lr_rule: str = "fixed"

    # Forces and regularisers by level (spacemath.forces / losses; 0 or "none" = off)
    modular_space_loss_cluster_off: float | None = None  # None: modular_space_loss_off
    modular_space_anchor: bool = False
    modular_space_bounded_rho: float = 0.25
    modular_space_stimulus_reg: str = "none"  # none | sigreg_weak | sigreg_strong | susreg | bandlimited
    modular_space_loss_stimulus_reg: float = 0.0
    modular_space_between_reg: str = "none"  # none | bounded_push | sigreg_weak | uniformity
    modular_space_loss_between_reg: float = 0.0
    modular_space_within_reg: str = "none"  # none | radius_sigreg
    modular_space_loss_within_reg: float = 0.0
    modular_space_within_min_members: int = 8
    modular_space_within_sigreg_method: str = "weak"
    # coherent member: P(unit on | its cluster active) >= this; a cluster is active on a sample
    # when at least this fraction of its units is on (as the readout's cluster_active_fraction)
    modular_space_within_active_fraction: float = 0.5
    modular_space_loss_euclidean_bound: float = 0.0

    # Collapse early stopping
    modular_space_early_stop: bool = False
    modular_space_early_stop_patience: int = 2
    modular_space_early_stop_min_erank: float = 1.5
    modular_space_early_stop_disp_tol: float = 1e-3
