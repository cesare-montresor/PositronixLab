from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
from torch import Tensor, nn

from positronixlab.spacemath.contrast import ContrastResult, get_contrast
from positronixlab.spacemath.losses import (
    loss_batch_repulsion,
    loss_between_clusters,
    loss_euclidean_bound,
    loss_sigreg,
    loss_sigreg_centers,
    loss_sigreg_clusters,
    loss_stimulus_reg,
    loss_uniformity,
    loss_uniformity_centers,
    loss_vicreg,
    loss_vicreg_centers,
    loss_within_radius,
)
from positronixlab.spacemath.scoring import activations_to_scores
from positronixlab.spacemath.space_type import SpaceType
from positronixlab.spacemath.weighting import (
    get_weighter,
    mask_cluster_membership,
    mask_global_scope,
)


@dataclass
class SpaceStepSpec:
    """
    Flat, Ax-friendly specification of how a single space optimization step
    scores activations, weights units, runs contrast, and combines losses.
    Any loss weight set to 0.0 skips that term completely (clean ablations).
    """

    # Space geometry
    space_type: str = SpaceType.COSINE

    # Activation -> score stage
    score_method: str = "quantile"
    arch_reducer: str | None = None
    apply_activation: bool = False
    active_q: float = 0.80
    cnn_locality_weight: float = 0.5
    spatial_radius: int = 3
    score_scale: float = 2.0
    relu_zero_guard: bool = False
    top_k_factor: float | None = None
    top_k_min: str = "log2"
    top_k_max: float = 0.5
    signed_power: bool = False  # score x |x| instead of x
    scale_ema_decay: float = 0.99  # sign_preserving_unit_running, per 256 samples

    # Weighting stage
    weight_method: str = "raw"
    freq_alpha: float = 0.0
    freq_ema_decay: float = 0.99  # per 256 samples (spacemath.scoring.batch_decay)
    phi_ramp: bool = False  # phi weighting: raw -> phi over training (progress)

    # Contrast stage
    # "distance_log" | "distance_linear" | "softmax_ce" | "simclr" | "margin" | "spectral" | "xclr"
    contrast_method: str = "distance_log"
    loss_on: float = 1.0
    loss_off: float = 1.0
    tau: float = 0.1
    margin: float = 1.0
    repulsion_mode: str = "linear"

    # Scope & auxiliary loss weights (0.0 = disabled)
    loss_global: float = 1.0
    loss_cluster: float = 1.0
    # push weight of the cluster scope (None: loss_off): total = (on_g - loss_off off_g)
    # + loss_cluster (on_c - loss_cluster_off off_c)
    loss_cluster_off: float | None = None
    # the active centre is a fixed point (stop-gradient) in centre-based contrasts
    anchor: bool = False
    # "bounded" contrast: inner horizon = rho x spacing s(K, D) (cluster scope: sd = rho s,
    # horizon = rho^2 s)
    bounded_rho: float = 0.25

    # Regularisers by level (weight 0 or method "none" = off)
    stimulus_reg: str = "none"  # none | sigreg_weak | sigreg_strong | susreg | bandlimited
    loss_stimulus_reg: float = 0.0
    between_reg: str = "none"  # none | bounded_push | sigreg_weak | uniformity
    loss_between_reg: float = 0.0
    within_reg: str = "none"  # none | radius_sigreg
    loss_within_reg: float = 0.0
    within_min_members: int = 8
    within_sigreg_method: str = "weak"
    loss_euclidean_bound: float = 0.0  # Euclidean geometry: SIGReg of positions to N(0, I)
    loss_batch: float = 0.0
    loss_sigreg: float = 1.0
    loss_vicreg: float = 0.0
    loss_uniformity: float = 0.0

    # SIGReg options
    sigreg_method: str = "weak"  # "weak" | "strong" | "sphere" (SUSReg)
    sigreg_target: str = "centers"  # "centers" | "positions" | "clusters" (two-scope)
    sigreg_dim: int = 64
    sigreg_min_cluster_size: int = 8  # "clusters" target: min size for the within-cluster term

    # Sphere kernel uniformity options
    uniformity_kernel: str = "gaussian"  # "gaussian" (Wang-Isola) | "heat" | "bandlimited" (MMD)
    uniformity_t: float | None = None  # gaussian: t (default 2); heat: t * d (default 5 -> t = 5/d)
    uniformity_degree: int = 2  # bandlimited: max harmonic degree L
    uniformity_target: str = "positions"  # "positions" | "centers"

    # VICReg options
    vicreg_var_weight: float = 1.0
    vicreg_cov_weight: float = 1.0
    vicreg_target: str = "positions"  # "positions" | "centers"

    eps: float = 1e-8

    def to_dict(self) -> dict[str, Any]:
        """Serialize this spec to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpaceStepSpec:
        """Build from a dict using either short names or `modular_space_*` config keys."""
        valid = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for k, v in data.items():
            key = _CONFIG_KEY_MAP.get(k, k)
            if key in valid and v is not None:
                kwargs[key] = v
        return cls(**kwargs)

    @classmethod
    def from_config(cls, config: Any) -> SpaceStepSpec:
        """Extract SpaceStepSpec fields from any PipelineConfig-like object or dict."""
        if isinstance(config, cls):
            return config
        if isinstance(config, Mapping):
            return cls.from_dict(config)
        if hasattr(config, "to_dict"):
            return cls.from_dict(config.to_dict())
        data = {k: getattr(config, k) for k in dir(config) if not k.startswith("_")}
        return cls.from_dict(data)


# Maps flat `modular_space_*` config field names (e.g. LayerSpaceConfig) -> SpaceStepSpec field names
_CONFIG_KEY_MAP: dict[str, str] = {
    "modular_space_distance": "space_type",
    "modular_space_type": "space_type",
    "modular_space_scoring": "score_method",
    "modular_space_reducer": "arch_reducer",
    "modular_space_apply_activation": "apply_activation",
    "modular_space_active_q": "active_q",
    "modular_cnn_locality": "cnn_locality_weight",
    "modular_space_spatial_radius": "spatial_radius",
    "modular_space_score_scale": "score_scale",
    "modular_space_relu_zero_guard": "relu_zero_guard",
    "modular_space_top_k_factor": "top_k_factor",
    "modular_space_top_k_min": "top_k_min",
    "modular_space_top_k_max": "top_k_max",
    "modular_space_signed_power": "signed_power",
    "modular_space_scale_ema_decay": "scale_ema_decay",
    "modular_space_phi_ramp": "phi_ramp",
    "modular_space_weighting": "weight_method",
    "modular_space_freq_alpha": "freq_alpha",
    "modular_space_freq_ema_decay": "freq_ema_decay",
    "modular_space_contrast": "contrast_method",
    "modular_space_loss_on": "loss_on",
    "modular_space_loss_off": "loss_off",
    "modular_space_tau": "tau",
    "modular_space_margin": "margin",
    "modular_space_repulsion_mode": "repulsion_mode",
    "modular_space_loss_global": "loss_global",
    "modular_space_loss_cluster": "loss_cluster",
    "modular_space_loss_cluster_off": "loss_cluster_off",
    "modular_space_anchor": "anchor",
    "modular_space_bounded_rho": "bounded_rho",
    "modular_space_stimulus_reg": "stimulus_reg",
    "modular_space_loss_stimulus_reg": "loss_stimulus_reg",
    "modular_space_between_reg": "between_reg",
    "modular_space_loss_between_reg": "loss_between_reg",
    "modular_space_within_reg": "within_reg",
    "modular_space_loss_within_reg": "loss_within_reg",
    "modular_space_within_min_members": "within_min_members",
    "modular_space_within_sigreg_method": "within_sigreg_method",
    "modular_space_loss_euclidean_bound": "loss_euclidean_bound",
    "modular_space_loss_batch": "loss_batch",
    "modular_space_loss_sigreg": "loss_sigreg",
    "modular_space_sigreg_method": "sigreg_method",
    "modular_space_sigreg_target": "sigreg_target",
    "modular_space_sigreg_dim": "sigreg_dim",
    "modular_space_sigreg_min_cluster_size": "sigreg_min_cluster_size",
    "modular_space_loss_uniformity": "loss_uniformity",
    "modular_space_uniformity_kernel": "uniformity_kernel",
    "modular_space_uniformity_t": "uniformity_t",
    "modular_space_uniformity_degree": "uniformity_degree",
    "modular_space_uniformity_target": "uniformity_target",
    "modular_space_loss_vicreg": "loss_vicreg",
    "modular_space_vicreg_var_weight": "vicreg_var_weight",
    "modular_space_vicreg_cov_weight": "vicreg_cov_weight",
    "modular_space_vicreg_target": "vicreg_target",
}


class SpaceStep:
    """
    Composable, stateless runner that wires together registered `spacemath`
    primitives according to a `SpaceStepSpec`.

    Works on generic unit tensors `positions: (U, D)` and `scores: (bs, U)`,
    so it can be reused across `LayerSpace` (neurons) and recursive `OverSpace` (clusters).
    """

    def __init__(self, spec: SpaceStepSpec | None = None) -> None:
        self.spec = spec if spec is not None else SpaceStepSpec()
        self.space_type = SpaceType.normalize_name(self.spec.space_type)
        self._weight_fn = get_weighter(self.spec.weight_method)
        self._contrast_fn = get_contrast(self.spec.contrast_method)

    def score_activations(
        self,
        activations: Tensor,
        *,
        layer_type: str = "linear",
        activation_fn: nn.Module | None = None,
        pre_reduced: bool = False,
        scorer_state: dict[str, Tensor] | None = None,
    ) -> Tensor:
        """Convert raw layer activations into [-1, 1] unit scores using this spec
        (``pre_reduced``, ``scorer_state``: see ``activations_to_scores``)."""
        s = self.spec
        return activations_to_scores(
            activations,
            layer_type=layer_type,
            score_method=s.score_method,
            reducer=s.arch_reducer,
            activation_fn=activation_fn,
            apply_activation=s.apply_activation,
            active_q=s.active_q,
            cnn_locality_weight=s.cnn_locality_weight,
            spatial_radius=s.spatial_radius,
            score_scale=s.score_scale,
            relu_zero_guard=s.relu_zero_guard,
            top_k_factor=s.top_k_factor,
            top_k_min=s.top_k_min,
            top_k_max=s.top_k_max,
            eps=s.eps,
            pre_reduced=pre_reduced,
            signed_power=s.signed_power,
            scorer_state=scorer_state,
            scale_decay=s.scale_ema_decay,
        )

    def compute_loss(
        self,
        positions: Tensor,
        scores: Tensor,
        *,
        stats: Tensor | None = None,
        ema_freq: Tensor | None = None,
        clusters_labels: Tensor | None = None,
        unit_mask: Tensor | None = None,
        enable_cluster: bool = True,
        progress: float | None = None,
        n_clusters: int | None = None,
        coherent: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Compute the composite loss and per-component metrics dict for one batch.
        ``progress`` (training progress in [0, 1]) drives the phi ramp (``phi_ramp``).
        ``n_clusters``: clusters of the last clustering, for the spacing s(K, D) of the bounded
        forces (default round(sqrt U)). ``coherent``: (U,) bool, members counted by the
        within-cluster regulariser.

        Args:
            positions: (U, D) unit embeddings.
            scores: (bs, U) unit activation scores in [-1, 1].
            stats: Optional (U, 4) running stats for frequency-based weighting.
            ema_freq: Optional (U,) EMA activation frequency buffer.
            clusters_labels: Optional (U,) integer cluster IDs (-1 = noise).
            unit_mask: Optional (U,) binary mask of active unit slots (for dynamic OverSpace).

        Returns:
            (total_loss, metrics) where `metrics` maps component names to scalar tensors.
        """
        s = self.spec
        num_units = positions.shape[0]
        device, dtype = positions.device, positions.dtype
        zero = positions.new_zeros(())

        w_on, w_off = self._weight_fn(
            scores,
            stats=stats,
            ema_freq=ema_freq,
            freq_alpha=s.freq_alpha,
            phi_lambda=progress if (s.phi_ramp and progress is not None) else None,
        )

        total_loss = zero
        metrics: dict[str, Tensor] = {}

        from positronixlab.spacemath.forces import cluster_spacing

        k_space = int(n_clusters) if n_clusters and n_clusters >= 2 else max(2, round(math.sqrt(num_units)))
        spacing = cluster_spacing(k_space, positions.shape[1], self.space_type)
        rho = float(s.bounded_rho)
        contrast_kwargs = dict(
            space_type=self.space_type,
            weight_on=s.loss_on,
            weight_off=s.loss_off,
            tau=s.tau,
            margin=s.margin,
            eps=s.eps,
            anchor=bool(s.anchor),
            safe_distance=spacing,
            horizon=rho * spacing,
        )
        cluster_kwargs = {
            **contrast_kwargs,
            "weight_off": s.loss_off if s.loss_cluster_off is None else s.loss_cluster_off,
            "safe_distance": rho * spacing,
            "horizon": rho * rho * spacing,
        }
        metrics["space_spacing"] = positions.new_tensor(spacing)

        global_res: ContrastResult | None = None
        cluster_res: ContrastResult | None = None

        # 1) Global contrast
        if s.loss_global > 0.0:
            m_global = mask_global_scope(num_units, device, dtype, unit_mask=unit_mask)
            global_res = self._contrast_fn(positions, w_on, w_off, m_global, **contrast_kwargs)
            total_loss = total_loss + float(s.loss_global) * global_res.loss
            metrics["loss_global"] = global_res.loss
            metrics["loss_on"] = global_res.loss_on
            metrics["loss_off"] = global_res.loss_off
            metrics["frac_mixed_global"] = global_res.mixed.mean().detach()

        # 2) Cluster contrast
        if s.loss_cluster > 0.0 and enable_cluster:
            m_cluster = mask_cluster_membership(
                clusters_labels,
                num_units=num_units,
                device=device,
                dtype=dtype,
                unit_mask=unit_mask,
            )
            if m_cluster is not None:
                cluster_res = self._contrast_fn(positions, w_on, w_off, m_cluster, **cluster_kwargs)
                total_loss = total_loss + float(s.loss_cluster) * cluster_res.loss
                metrics["loss_cluster"] = cluster_res.loss
                metrics["frac_mixed_cluster"] = cluster_res.mixed.mean().detach()
            else:
                metrics["loss_cluster"] = zero
        elif s.loss_cluster > 0.0:
            metrics["loss_cluster"] = zero

        # Primary contrast result for center-based auxiliary losses
        primary = cluster_res if cluster_res is not None else global_res

        # 3) Batch separation (inter-sample center repulsion)
        if s.loss_batch > 0.0 and primary is not None:
            l_batch = loss_batch_repulsion(
                primary.centers_on,
                mixed=primary.mixed,
                space_type=self.space_type,
                repulsion_mode=s.repulsion_mode,
                eps=s.eps,
            )
            total_loss = total_loss + float(s.loss_batch) * l_batch
            metrics["loss_batch"] = l_batch

        # 4) SIGReg regularization (eager when dynamic masking is needed)
        if s.loss_sigreg > 0.0:
            target = str(s.sigreg_target).strip().lower()
            if target == "positions":
                pts = positions[unit_mask > 0] if unit_mask is not None else positions
                l_sigreg = loss_sigreg(
                    pts,
                    space_type=self.space_type,
                    method=s.sigreg_method,
                    sketch_dim=s.sigreg_dim,
                    eps=s.eps,
                )
            elif target == "clusters":
                labels = clusters_labels if enable_cluster else None
                if labels is not None:
                    labels = torch.as_tensor(labels, device=device).long().reshape(-1)
                    if unit_mask is not None:
                        labels = torch.where(unit_mask > 0, labels, torch.full_like(labels, -1))
                    if not bool((labels >= 0).any()):
                        labels = None
                if labels is None:
                    pts = positions[unit_mask > 0] if unit_mask is not None else positions
                    l_sigreg = loss_sigreg(
                        pts,
                        space_type=self.space_type,
                        method=s.sigreg_method,
                        sketch_dim=s.sigreg_dim,
                        eps=s.eps,
                    )
                else:
                    l_sigreg = loss_sigreg_clusters(
                        positions,
                        labels,
                        space_type=self.space_type,
                        method=s.sigreg_method,
                        sketch_dim=s.sigreg_dim,
                        min_cluster_size=s.sigreg_min_cluster_size,
                        eps=s.eps,
                    )
            elif target == "centers":
                if primary is not None:
                    l_sigreg = loss_sigreg_centers(
                        primary.centers_on,
                        primary.mixed,
                        space_type=self.space_type,
                        method=s.sigreg_method,
                        sketch_dim=s.sigreg_dim,
                        eps=s.eps,
                    )
                else:
                    l_sigreg = zero
            else:
                raise ValueError(
                    f"Unknown sigreg_target '{s.sigreg_target}'. Expected 'centers', 'positions' or 'clusters'."
                )
            total_loss = total_loss + float(s.loss_sigreg) * l_sigreg
            metrics["loss_sigreg"] = l_sigreg

        # 5) VICReg regularization
        if s.loss_vicreg > 0.0:
            v_target = str(s.vicreg_target).strip().lower()
            if v_target == "positions":
                pts = positions[unit_mask > 0] if unit_mask is not None else positions
                l_vicreg = loss_vicreg(
                    pts,
                    space_type=self.space_type,
                    var_weight=s.vicreg_var_weight,
                    cov_weight=s.vicreg_cov_weight,
                )
            elif v_target == "centers":
                if primary is not None:
                    l_vicreg = loss_vicreg_centers(
                        primary.centers_on,
                        primary.mixed,
                        space_type=self.space_type,
                        var_weight=s.vicreg_var_weight,
                        cov_weight=s.vicreg_cov_weight,
                    )
                else:
                    l_vicreg = zero
            else:
                raise ValueError(
                    f"Unknown vicreg_target '{s.vicreg_target}'. Expected 'centers' or 'positions'."
                )
            total_loss = total_loss + float(s.loss_vicreg) * l_vicreg
            metrics["loss_vicreg"] = l_vicreg

        # 6) Deterministic kernel uniformity on the sphere
        if s.loss_uniformity > 0.0:
            u_target = str(s.uniformity_target).strip().lower()
            u_kwargs: dict[str, Any] = dict(
                kernel=s.uniformity_kernel,
                t=s.uniformity_t,
                degree=s.uniformity_degree,
                eps=s.eps,
            )
            if u_target == "positions":
                pts = positions[unit_mask > 0] if unit_mask is not None else positions
                l_unif = loss_uniformity(pts, **u_kwargs)
            elif u_target == "centers":
                if primary is not None:
                    l_unif = loss_uniformity_centers(primary.centers_on, primary.mixed, **u_kwargs)
                else:
                    l_unif = zero
            else:
                raise ValueError(
                    f"Unknown uniformity_target '{s.uniformity_target}'. Expected 'centers' or 'positions'."
                )
            total_loss = total_loss + float(s.loss_uniformity) * l_unif
            metrics["loss_uniformity"] = l_unif

        # 7) Regularisers by level
        cluster_labels = clusters_labels if enable_cluster else None
        if s.loss_stimulus_reg > 0.0 and s.stimulus_reg != "none":
            stim = global_res if global_res is not None else primary
            l_stim = (
                loss_stimulus_reg(
                    stim.centers_on,
                    stim.mixed,
                    s.stimulus_reg,
                    space_type=self.space_type,
                    sketch_dim=s.sigreg_dim,
                    degree=s.uniformity_degree,
                    eps=s.eps,
                )
                if stim is not None
                else zero
            )
            total_loss = total_loss + float(s.loss_stimulus_reg) * l_stim
            metrics["loss_stimulus_reg"] = l_stim
        if s.loss_between_reg > 0.0 and s.between_reg != "none":
            l_between = loss_between_clusters(
                positions,
                cluster_labels,
                s.between_reg,
                space_type=self.space_type,
                safe_distance=spacing,
                sketch_dim=s.sigreg_dim,
                kernel=s.uniformity_kernel,
                t=s.uniformity_t,
                degree=s.uniformity_degree,
                eps=s.eps,
            )
            total_loss = total_loss + float(s.loss_between_reg) * l_between
            metrics["loss_between_reg"] = l_between
        if s.loss_within_reg > 0.0 and s.within_reg != "none":
            l_within = loss_within_radius(
                positions,
                cluster_labels,
                radius=rho * spacing,
                coherent=coherent,
                space_type=self.space_type,
                method=s.within_sigreg_method,
                min_members=s.within_min_members,
                sketch_dim=s.sigreg_dim,
                eps=s.eps,
            )
            total_loss = total_loss + float(s.loss_within_reg) * l_within
            metrics["loss_within_reg"] = l_within
        if s.loss_euclidean_bound > 0.0 and self.space_type == SpaceType.EUCLIDEAN:
            pts = positions[unit_mask > 0] if unit_mask is not None else positions
            l_bound = loss_euclidean_bound(pts, sketch_dim=s.sigreg_dim)
            total_loss = total_loss + float(s.loss_euclidean_bound) * l_bound
            metrics["loss_euclidean_bound"] = l_bound

        metrics["loss"] = total_loss
        return total_loss, metrics
