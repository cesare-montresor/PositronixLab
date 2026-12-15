from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from positronixlab.modularspace.config import LayerSpaceConfig
from positronixlab.modularspace.early_stopping import (
    LayerStopDecision,
    SpaceEarlyStopConfig,
    SpaceEarlyStopper,
)
from positronixlab.modularspace.space_step import SpaceStep, SpaceStepSpec
from positronixlab.spacemath.scoring import batch_decay
from positronixlab.spacemath.space_type import SpaceType
from positronixlab.spacemath.types import ActivationType
from positronixlab.spacemath.weighting import stats_update_, stats_update_ema_


class LayerSpace:
    """
    Per-layer decoupled embedding space for computation units (CUs).

    Directly parametrizes and conditionally enables each stage of the update
    (activation scoring, unit weighting, global/cluster contrast, and auxiliary
    losses) from `LayerSpaceConfig` (or any compatible config) plus optional
    explicit keyword overrides.
    """

    def __init__(
        self,
        config: LayerSpaceConfig,
        observed_layers: dict[str, dict[str, Any]],
        device: torch.device | None = None,
        stats_enabled: bool = False,
        *,
        # Space geometry
        space_type: str | None = None,
        project_sphere: bool | None = None,
        # Per-layer sizing
        dim_rule: str | None = None,
        dim_factor: float | None = None,
        dim_min: int | None = None,
        dim_max: int | None = None,
        # Activation -> scores options
        score_method: str | None = None,
        arch_reducer: str | None = None,
        apply_activation: bool | None = None,
        active_q: float | None = None,
        cnn_locality_weight: float | None = None,
        spatial_radius: int | None = None,
        score_scale: float | None = None,
        relu_zero_guard: bool | None = None,
        # Weighting options
        weight_method: str | None = None,
        freq_alpha: float | None = None,
        freq_ema_decay: float | None = None,
        # Contrast options
        contrast_method: str | None = None,
        loss_on: float | None = None,
        loss_off: float | None = None,
        tau: float | None = None,
        margin: float | None = None,
        repulsion_mode: str | None = None,
        # Conditional loss weights (0.0 = disabled / skipped)
        loss_global: float | None = None,
        loss_cluster: float | None = None,
        loss_batch: float | None = None,
        loss_sigreg: float | None = None,
        loss_vicreg: float | None = None,
        loss_uniformity: float | None = None,
        # SIGReg options
        sigreg_method: str | None = None,
        sigreg_target: str | None = None,
        sigreg_dim: int | None = None,
        sigreg_min_cluster_size: int | None = None,
        # Sphere kernel uniformity options
        uniformity_kernel: str | None = None,
        uniformity_t: float | None = None,
        uniformity_degree: int | None = None,
        uniformity_target: str | None = None,
        # VICReg options
        vicreg_var_weight: float | None = None,
        vicreg_cov_weight: float | None = None,
        vicreg_target: str | None = None,
        # Cluster warmup / quality gate
        cluster_warmup_epochs: int | None = None,
        cluster_min_silhouette: float | None = None,
        # Per-layer LR scaling & scheduling
        lr_schedule: str | None = None,
        lr_gamma: float | None = None,
        lr_scale_by_dim: bool | None = None,
        # Early stopping
        early_stop: bool | None = None,
        early_stop_patience: int | None = None,
        early_stop_min_erank: float | None = None,
        early_stop_disp_tol: float | None = None,
        eps: float = 1e-8,
    ) -> None:
        self.config = config
        self.observed_layers = observed_layers
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.stats_enabled = stats_enabled
        self.eps = float(eps)

        # Resolve parameters: explicit kwargs override config fields, falling back to defaults.
        def _pick(override: Any, attr: str, default: Any) -> Any:
            if override is not None:
                return override
            val = getattr(config, attr, default)
            return default if val is None else val

        self.space_type = SpaceType.normalize_name(_pick(space_type, "modular_space_distance", SpaceType.COSINE))
        self.project_sphere = bool(_pick(project_sphere, "modular_space_project_sphere", False))

        # Per-layer space sizing
        self.dim_rule = str(_pick(dim_rule, "modular_space_dim_rule", "fixed")).strip().lower()
        self.dim_factor = float(_pick(dim_factor, "modular_space_dim_factor", 1.0))
        self.dim_min = int(_pick(dim_min, "modular_space_dim_min", 4))
        self.dim_max = int(_pick(dim_max, "modular_space_dim_max", 32))

        # Scoring stage
        self.score_method = str(_pick(score_method, "modular_space_scoring", "quantile"))
        self.arch_reducer = arch_reducer if arch_reducer is not None else getattr(config, "modular_space_reducer", None)
        self.apply_activation = bool(_pick(apply_activation, "modular_space_apply_activation", False))
        self.active_q = float(_pick(active_q, "modular_space_active_q", 0.80))
        self.cnn_locality_weight = float(_pick(cnn_locality_weight, "modular_cnn_locality", 0.5))
        self.spatial_radius = int(_pick(spatial_radius, "modular_space_spatial_radius", 3))
        self.score_scale = float(_pick(score_scale, "modular_space_score_scale", 2.0))
        self.relu_zero_guard = bool(_pick(relu_zero_guard, "modular_space_relu_zero_guard", False))
        tkf = getattr(config, "modular_space_top_k_factor", None)
        self.top_k_factor = None if tkf is None else float(tkf)
        self.top_k_min = str(getattr(config, "modular_space_top_k_min", "log2"))
        self.top_k_max = float(getattr(config, "modular_space_top_k_max", 0.5))
        self.signed_power = bool(getattr(config, "modular_space_signed_power", False))
        self.scale_ema_decay = float(getattr(config, "modular_space_scale_ema_decay", 0.99))
        self.phi_ramp = bool(getattr(config, "modular_space_phi_ramp", False))
        self.dim_t = float(getattr(config, "modular_space_dim_t", 0.5))
        self.dim_max_factor = float(getattr(config, "modular_space_dim_max_factor", 2.0))
        self.lr_rule = str(getattr(config, "modular_space_lr_rule", "fixed")).strip().lower()
        if self.lr_rule not in ("fixed", "coordinate"):
            raise ValueError(f"Unknown modular_space_lr_rule {self.lr_rule!r}. Expected 'fixed' or 'coordinate'.")
        self.within_active_fraction = float(getattr(config, "modular_space_within_active_fraction", 0.5))
        def _cfg(name: str, default: Any) -> Any:
            return getattr(config, f"modular_space_{name}", default)

        lco = _cfg("loss_cluster_off", None)
        level: dict[str, Any] = {
            "loss_cluster_off": None if lco is None else float(lco),
            "anchor": bool(_cfg("anchor", False)),
            "bounded_rho": float(_cfg("bounded_rho", 0.25)),
            "stimulus_reg": str(_cfg("stimulus_reg", "none")),
            "loss_stimulus_reg": float(_cfg("loss_stimulus_reg", 0.0)),
            "between_reg": str(_cfg("between_reg", "none")),
            "loss_between_reg": float(_cfg("loss_between_reg", 0.0)),
            "within_reg": str(_cfg("within_reg", "none")),
            "loss_within_reg": float(_cfg("loss_within_reg", 0.0)),
            "within_min_members": int(_cfg("within_min_members", 8)),
            "within_sigreg_method": str(_cfg("within_sigreg_method", "weak")),
            "loss_euclidean_bound": float(_cfg("loss_euclidean_bound", 0.0)),
        }
        # coherent members are tracked only when the within-cluster regulariser is on
        self.track_coherence = level["within_reg"] != "none" and level["loss_within_reg"] > 0.0

        # Weighting stage
        self.weight_method = str(_pick(weight_method, "modular_space_weighting", "raw")).strip().lower()
        self.freq_alpha = float(_pick(freq_alpha, "modular_space_freq_alpha", 0.0))
        self.freq_ema_decay = float(_pick(freq_ema_decay, "modular_space_freq_ema_decay", 0.99))

        # Contrast stage
        self.contrast_method = str(_pick(contrast_method, "modular_space_contrast", "distance_log"))
        self.loss_on = float(_pick(loss_on, "modular_space_loss_on", 1.0))
        self.loss_off = float(_pick(loss_off, "modular_space_loss_off", 1.0))
        self.tau = float(_pick(tau, "modular_space_tau", 0.1))
        self.margin = float(_pick(margin, "modular_space_margin", 1.0))
        self.repulsion_mode = str(_pick(repulsion_mode, "modular_space_repulsion_mode", "linear")).strip().lower()

        # Conditional loss weights (0.0 disables the term completely)
        self.loss_global = float(_pick(loss_global, "modular_space_loss_global", 1.0))
        self.loss_cluster = float(_pick(loss_cluster, "modular_space_loss_cluster", 1.0))
        self.loss_batch = float(_pick(loss_batch, "modular_space_loss_batch", 0.0))
        self.loss_sigreg = float(_pick(loss_sigreg, "modular_space_loss_sigreg", 1.0))
        self.loss_vicreg = float(_pick(loss_vicreg, "modular_space_loss_vicreg", 0.0))
        self.loss_uniformity = float(_pick(loss_uniformity, "modular_space_loss_uniformity", 0.0))

        # SIGReg stage
        self.sigreg_method = str(_pick(sigreg_method, "modular_space_sigreg_method", "weak"))
        self.sigreg_target = str(_pick(sigreg_target, "modular_space_sigreg_target", "centers")).strip().lower()
        self.sigreg_dim = int(_pick(sigreg_dim, "modular_space_sigreg_dim", 64))
        self.sigreg_min_cluster_size = int(
            _pick(sigreg_min_cluster_size, "modular_space_sigreg_min_cluster_size", 8)
        )
        if self.sigreg_target not in ("centers", "positions", "clusters"):
            raise ValueError(
                f"Unknown sigreg_target '{self.sigreg_target}'. Expected 'centers', 'positions' or 'clusters'."
            )

        # Sphere kernel uniformity stage
        self.uniformity_kernel = str(_pick(uniformity_kernel, "modular_space_uniformity_kernel", "gaussian")).strip().lower()
        ut = uniformity_t if uniformity_t is not None else getattr(config, "modular_space_uniformity_t", None)
        self.uniformity_t = None if ut is None else float(ut)
        self.uniformity_degree = int(_pick(uniformity_degree, "modular_space_uniformity_degree", 2))
        self.uniformity_target = str(_pick(uniformity_target, "modular_space_uniformity_target", "positions")).strip().lower()
        if self.uniformity_target not in ("centers", "positions"):
            raise ValueError(
                f"Unknown uniformity_target '{self.uniformity_target}'. Expected 'centers' or 'positions'."
            )

        # VICReg stage
        self.vicreg_var_weight = float(_pick(vicreg_var_weight, "modular_space_vicreg_var_weight", 1.0))
        self.vicreg_cov_weight = float(_pick(vicreg_cov_weight, "modular_space_vicreg_cov_weight", 1.0))
        self.vicreg_target = str(_pick(vicreg_target, "modular_space_vicreg_target", "positions")).strip().lower()
        if self.vicreg_target not in ("centers", "positions"):
            raise ValueError(f"Unknown vicreg_target '{self.vicreg_target}'. Expected 'centers' or 'positions'.")

        # Cluster warmup / quality gate
        self.cluster_warmup_epochs = int(_pick(cluster_warmup_epochs, "modular_space_cluster_warmup_epochs", 0))
        self.cluster_min_silhouette = float(_pick(cluster_min_silhouette, "modular_space_cluster_min_silhouette", 0.0))

        # Per-layer LR scaling & scheduling
        self.lr_schedule = str(_pick(lr_schedule, "modular_space_lr_schedule", "none")).strip().lower()
        self.lr_gamma = float(_pick(lr_gamma, "modular_space_lr_gamma", 0.9))
        self.lr_scale_by_dim = bool(_pick(lr_scale_by_dim, "modular_space_lr_scale_by_dim", False))

        # Early stopping
        es_cfg = SpaceEarlyStopConfig(
            enabled=bool(_pick(early_stop, "modular_space_early_stop", False)),
            patience=int(_pick(early_stop_patience, "modular_space_early_stop_patience", 2)),
            min_erank=float(_pick(early_stop_min_erank, "modular_space_early_stop_min_erank", 1.5)),
            displacement_tol=float(_pick(early_stop_disp_tol, "modular_space_early_stop_disp_tol", 1e-3)),
        )
        self.early_stopper = SpaceEarlyStopper(es_cfg)

        self._step_spec = SpaceStepSpec(
            space_type=self.space_type,
            score_method=self.score_method,
            arch_reducer=self.arch_reducer,
            apply_activation=self.apply_activation,
            active_q=self.active_q,
            cnn_locality_weight=self.cnn_locality_weight,
            spatial_radius=self.spatial_radius,
            score_scale=self.score_scale,
            relu_zero_guard=self.relu_zero_guard,
            top_k_factor=self.top_k_factor,
            top_k_min=self.top_k_min,
            top_k_max=self.top_k_max,
            signed_power=self.signed_power,
            scale_ema_decay=self.scale_ema_decay,
            weight_method=self.weight_method,
            freq_alpha=self.freq_alpha,
            freq_ema_decay=self.freq_ema_decay,
            phi_ramp=self.phi_ramp,
            **level,
            contrast_method=self.contrast_method,
            loss_on=self.loss_on,
            loss_off=self.loss_off,
            tau=self.tau,
            margin=self.margin,
            repulsion_mode=self.repulsion_mode,
            loss_global=self.loss_global,
            loss_cluster=self.loss_cluster,
            loss_batch=self.loss_batch,
            loss_sigreg=self.loss_sigreg,
            loss_vicreg=self.loss_vicreg,
            loss_uniformity=self.loss_uniformity,
            sigreg_method=self.sigreg_method,
            sigreg_target=self.sigreg_target,
            sigreg_dim=self.sigreg_dim,
            sigreg_min_cluster_size=self.sigreg_min_cluster_size,
            uniformity_kernel=self.uniformity_kernel,
            uniformity_t=self.uniformity_t,
            uniformity_degree=self.uniformity_degree,
            uniformity_target=self.uniformity_target,
            vicreg_var_weight=self.vicreg_var_weight,
            vicreg_cov_weight=self.vicreg_cov_weight,
            vicreg_target=self.vicreg_target,
            eps=self.eps,
        )
        self._step = SpaceStep(self._step_spec)
        self._weight_fn = self._step._weight_fn
        self._contrast_fn = self._step._contrast_fn

        self.current_epoch: int = 0
        self._layer_silhouettes: dict[str, float] = {}
        self._last_losses: dict[str, float] = {}

        self.positions: dict[str, Tensor] = {}
        self.stats: dict[str, Tensor] = {}
        self.ema_freq: dict[str, Tensor] = {}
        self._ema_seeded: set[str] = set()  # phi: the running rate starts at the first batch's
        self.scorer_state: dict[str, dict[str, Tensor]] = {}  # stateful scorers, per layer
        # training progress (phi ramp): batches seen this epoch / in the previous epoch
        self._space_epochs = max(1, int(getattr(config, "space_epochs", 1)))
        self._batches_this_epoch: dict[str, int] = {}
        self._batches_per_epoch: dict[str, int] = {}
        # cluster state per layer: labels in use, their cluster count, and the running
        # P(unit on | its cluster active) (coherent members of the within-cluster regulariser)
        self._labels: dict[str, Tensor] = {}
        self._n_clusters: dict[str, int] = {}
        self._coh_num: dict[str, Tensor] = {}
        self._coh_den: dict[str, Tensor] = {}
        # opt-in (track_coactivation): unit co-activation counts from the first epoch's stream
        # (the training data's graph; later epochs replay the same data), for Q per epoch
        self.track_coactivation = False
        self.coactivation: dict[str, Tensor] = {}
        self.coactivation_samples: dict[str, int] = {}
        self.optimizers: dict[str, torch.optim.Optimizer] = {}
        self.schedulers: dict[str, torch.optim.lr_scheduler.LRScheduler] = {}

        self._init_layers()
        self._init_space()

    def _resolve_layer_dim(self, num_cus: int) -> int:
        """Compute embedding dimension for a layer based on `dim_rule`."""
        if self.dim_rule == "fixed":
            return int(self.config.modular_space_size)
        if self.dim_rule == "range":
            return dim_from_range(num_cus, self.dim_t, self.dim_max_factor)
        if self.dim_rule == "sqrt":
            raw = round(self.dim_factor * math.sqrt(max(1, num_cus)))
            return max(self.dim_min, min(self.dim_max, int(raw)))
        if self.dim_rule == "log2":
            raw = round(self.dim_factor * math.log2(max(2, num_cus)))
            return max(self.dim_min, min(self.dim_max, int(raw)))
        raise ValueError(
            f"Unknown modular_space_dim_rule '{self.dim_rule}'. Expected 'fixed', 'range', 'sqrt', or 'log2'."
        )

    def _init_layers(self) -> None:
        """Instantiate optional activation modules for each observed layer."""
        self.observed_layers = {layer_id: dict(info) for layer_id, info in self.observed_layers.items()}
        for layer_id, layer_info in self.observed_layers.items():
            act_type = layer_info.get("activation_type", None)
            act_fn = None if act_type is None else ActivationType.get_function(act_type)
            self.observed_layers[layer_id]["activation"] = act_fn

    def _init_space(self) -> None:
        """Allocate per-layer CU positions, optional running stats/EMA, optimizers, and schedulers."""
        space_epochs = max(1, int(getattr(self.config, "space_epochs", 1)))
        base_lr = float(self.config.modular_space_lr)

        for layer_id, layer_info in self.observed_layers.items():
            num_cus = int(layer_info["out_units"])
            dim = self._resolve_layer_dim(num_cus)

            positions = torch.randn(num_cus, dim, device=self.device)
            if self.project_sphere and self.space_type == SpaceType.COSINE:
                positions = F.normalize(positions, p=2, dim=-1, eps=self.eps)
            positions.requires_grad_(True)
            torch._dynamo.mark_static_address(positions)
            self.positions[layer_id] = positions

            if self.stats_enabled:
                stats = torch.zeros(num_cus, 4, device=self.device)
                torch._dynamo.mark_static_address(stats)
                self.stats[layer_id] = stats

            if self.weight_method in ("ema_freq", "inv_freq_both", "phi"):
                ema = torch.full((num_cus,), 0.5, device=self.device)
                torch._dynamo.mark_static_address(ema)
                self.ema_freq[layer_id] = ema

            # "coordinate": lr in units of a coordinate's scale (1/sqrt(D) on the unit sphere,
            # 1 for N(0, I) Euclidean positions); lr_scale_by_dim is the legacy form
            on_sphere = self.space_type == SpaceType.COSINE
            if self.lr_rule == "coordinate":
                layer_lr = base_lr / math.sqrt(max(1, dim)) if on_sphere else base_lr
            else:
                layer_lr = base_lr / math.sqrt(max(1, dim)) if self.lr_scale_by_dim else base_lr
            optimizer = torch.optim.Adam((positions,), lr=layer_lr)
            self.optimizers[layer_id] = optimizer

            if self.lr_schedule == "cosine":
                self.schedulers[layer_id] = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=space_epochs
                )
            elif self.lr_schedule == "exp":
                self.schedulers[layer_id] = torch.optim.lr_scheduler.ExponentialLR(
                    optimizer, gamma=self.lr_gamma
                )
            elif self.lr_schedule != "none":
                raise ValueError(
                    f"Unknown modular_space_lr_schedule '{self.lr_schedule}'. Expected 'none', 'cosine', or 'exp'."
                )

    def get_space(self, layer_id: str):
        """Return (layer_info, positions, optimizer, stats) for `layer_id`."""
        layer_info = self.observed_layers.get(layer_id, None)
        positions = self.positions.get(layer_id, None)
        optimizer = self.optimizers.get(layer_id, None)
        stats = self.stats.get(layer_id, None)
        if layer_info is None or positions is None or optimizer is None:
            raise ValueError(f"Layer {layer_id} not found in LayerSpace.")
        return layer_info, positions, optimizer, stats

    def score_activations(self, layer_id: str, activations: Tensor) -> Tensor:
        """Convert raw activations for `layer_id` into detached [-1, 1] unit scores."""
        layer_info = self.get_space(layer_id)[0]
        scores = self._step.score_activations(
            activations,
            layer_type=layer_info.get("layer_type", "linear"),
            activation_fn=layer_info.get("activation", None),
            pre_reduced=bool(layer_info.get("pre_reduced", False)),
            scorer_state=self.scorer_state.setdefault(layer_id, {}),
        )
        return scores.detach().clone()

    def process_activations(
        self,
        layer_id: str,
        activations: Tensor,
        clusters_labels: Tensor | None = None,
        unit_mask: Tensor | None = None,
    ) -> tuple[dict[str, Any], Tensor, Any | None]:
        """Score raw layer activations and run one space optimization step."""
        scores = self.score_activations(layer_id, activations)
        return self.process_scores(layer_id, scores, clusters_labels=clusters_labels, unit_mask=unit_mask)

    def _cluster_enabled_for_layer(self, layer_id: str) -> bool:
        if self.current_epoch < self.cluster_warmup_epochs:
            return False
        if self.cluster_min_silhouette > 0.0 and layer_id in self._layer_silhouettes:
            if self._layer_silhouettes[layer_id] < self.cluster_min_silhouette:
                return False
        return True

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
        """Conditionally compute all enabled contrast and auxiliary loss terms."""
        return self._step.compute_loss(
            positions,
            scores,
            stats=stats,
            ema_freq=ema_freq,
            clusters_labels=clusters_labels,
            unit_mask=unit_mask,
            enable_cluster=enable_cluster,
            progress=progress,
            n_clusters=n_clusters,
            coherent=coherent,
        )

    def _count_coactivation(self, layer_id: str, scores: Tensor) -> None:
        with torch.no_grad():
            on = (scores.detach() > 0).float()
            c = on.T @ on
            prev = self.coactivation.get(layer_id)
            self.coactivation[layer_id] = c if prev is None else prev + c
            self.coactivation_samples[layer_id] = self.coactivation_samples.get(layer_id, 0) + int(on.shape[0])

    def modularity(self, layer_id: str, labels: Tensor, graph: str = "phi") -> float:
        """Newman Q of ``labels`` on the layer's co-activation graph (``track_coactivation``;
        on = score > 0, the embedding's own rule). NaN when nothing was counted."""
        from positronixlab.tasks.coactivation import layer_modularity

        coact = self.coactivation.get(layer_id)
        if coact is None:
            return math.nan
        lab = torch.as_tensor(labels).long().reshape(-1).to(coact.device)
        return float(layer_modularity(coact, self.coactivation_samples[layer_id], lab, graph))  # type: ignore[arg-type]

    def _cluster_state(self, layer_id: str, labels: Tensor | None, scores: Tensor) -> tuple[int | None, Tensor | None]:
        """Cluster count of ``labels`` and the coherent members (see ``update_coherence``),
        refreshed when the labels change."""
        if labels is None:
            return None, None
        lab = torch.as_tensor(labels, device=scores.device).long().reshape(-1)
        prev = self._labels.get(layer_id)
        if prev is None or prev.shape != lab.shape or not torch.equal(prev, lab):
            self._labels[layer_id] = lab.clone()
            valid = lab[lab >= 0]
            self._n_clusters[layer_id] = int(valid.unique().numel()) if valid.numel() else 0
            self._coh_num.pop(layer_id, None)
            self._coh_den.pop(layer_id, None)
        n_clusters = self._n_clusters[layer_id] or None
        if not self.track_coherence or n_clusters is None:
            return n_clusters, None
        return n_clusters, self.update_coherence(layer_id, lab, scores)

    def update_coherence(self, layer_id: str, labels: Tensor, scores: Tensor) -> Tensor:
        """Accumulate, per unit, P(on | its cluster active) since the labels last changed and
        return the coherent units (P >= ``within_active_fraction``; units whose cluster was never
        active count as coherent). Per sample: a unit is on when its score is > 0; a cluster is
        active when at least ``within_active_fraction`` of its units are on."""
        with torch.no_grad():
            on = (scores.detach() > 0).float()  # (B, U)
            keep = labels >= 0
            k = int(labels.max().item()) + 1 if bool(keep.any()) else 0
            num = self._coh_num.get(layer_id)
            den = self._coh_den.get(layer_id)
            if num is None or den is None:
                num = torch.zeros(labels.numel(), device=scores.device)
                den = torch.zeros(labels.numel(), device=scores.device)
            if k > 0:
                idx = labels.clamp_min(0)
                onehot = F.one_hot(idx, k).float() * keep.unsqueeze(-1).float()  # (U, K)
                size = onehot.sum(0).clamp_min(1.0)
                frac = on @ onehot / size  # (B, K)
                active = (frac >= self.within_active_fraction).float() * (onehot.sum(0) > 0).float()
                unit_active = active @ onehot.T  # (B, U): the unit's cluster is active
                num = num + (on * unit_active).sum(0)
                den = den + unit_active.sum(0)
            self._coh_num[layer_id] = num
            self._coh_den[layer_id] = den
            rate = torch.where(den > 0, num / den.clamp_min(1.0), torch.ones_like(num))
            return rate >= self.within_active_fraction

    def progress(self, layer_id: str) -> float:
        """Training progress of ``layer_id`` in [0, 1]: (epoch + fraction of the epoch done) /
        ``space_epochs``. The fraction uses the previous epoch's batch count, so it is 0
        throughout the first epoch."""
        n_prev = self._batches_per_epoch.get(layer_id, 0)
        frac = self._batches_this_epoch.get(layer_id, 0) / n_prev if n_prev > 0 else 0.0
        return min(1.0, (self.current_epoch + min(frac, 1.0)) / self._space_epochs)

    def process_scores(
        self,
        layer_id: str,
        scores: Tensor,
        clusters_labels: Tensor | None = None,
        unit_mask: Tensor | None = None,
    ) -> tuple[dict[str, Any], Tensor, Any | None]:
        """Update stats, compute composite loss, step optimizer, and return (losses, positions, stats)."""
        _, positions, optimizer, stats = self.get_space(layer_id)
        if not self.stats_enabled:
            stats = None

        if stats is not None:
            stats_update_(stats, scores)

        ema = self.ema_freq.get(layer_id)
        if ema is not None:
            if self.weight_method == "phi" and layer_id not in self._ema_seeded:
                # Seed with the first batch: from 0.5, rare units would read as half-active
                # (weight ~1 instead of sqrt((1-p)/p)) for the ~1/(1-decay) warm-up steps.
                stats_update_ema_(ema, scores, decay=0.0)
                self._ema_seeded.add(layer_id)
            else:
                stats_update_ema_(ema, scores, decay=batch_decay(self.freq_ema_decay, scores.shape[0]))

        if self.track_coactivation and self.current_epoch == 0:
            self._count_coactivation(layer_id, scores)
        n_clusters, coherent = self._cluster_state(layer_id, clusters_labels, scores)
        loss, metrics = self.compute_loss(
            positions,
            scores,
            stats=stats,
            ema_freq=ema,
            clusters_labels=clusters_labels,
            unit_mask=unit_mask,
            enable_cluster=self._cluster_enabled_for_layer(layer_id),
            progress=self.progress(layer_id),
            n_clusters=n_clusters,
            coherent=coherent,
        )
        self._batches_this_epoch[layer_id] = self._batches_this_epoch.get(layer_id, 0) + 1

        if loss.requires_grad and not self.early_stopper.is_frozen(layer_id):
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if self.project_sphere and self.space_type == SpaceType.COSINE:
                with torch.no_grad():
                    positions.copy_(F.normalize(positions, p=2, dim=-1, eps=self.eps))

        # One batched device->host copy for the loss and every metric (instead of a sync
        # before backward plus one per metric); same values and types as before.
        loss_host, losses_dict = _metrics_to_host(loss, metrics)
        self._last_losses[layer_id] = loss_host
        stats_copy = None if stats is None else stats.detach().cpu().numpy()
        return losses_dict, positions.detach(), stats_copy

    def on_epoch_end(
        self,
        epoch: int,
        silhouettes: dict[str, float] | None = None,
        losses: dict[str, float] | None = None,
    ) -> dict[str, LayerStopDecision]:
        """Advance epoch state, step per-layer LR schedulers, and run collapse early stopping."""
        self.current_epoch = int(epoch) + 1
        for lid, n in self._batches_this_epoch.items():
            if n > 0:
                self._batches_per_epoch[lid] = n
        self._batches_this_epoch = {}
        if silhouettes:
            self._layer_silhouettes.update({k: float(v) for k, v in silhouettes.items()})

        decisions: dict[str, LayerStopDecision] = {}
        for layer_id, positions in self.positions.items():
            scheduler = self.schedulers.get(layer_id)
            if scheduler is not None and not self.early_stopper.is_frozen(layer_id):
                scheduler.step()

            layer_loss = (
                float(losses[layer_id])
                if losses is not None and layer_id in losses
                else self._last_losses.get(layer_id)
            )
            layer_sil = silhouettes.get(layer_id) if silhouettes is not None else None
            decision = self.early_stopper.check_epoch(
                layer_id,
                positions,
                loss=layer_loss,
                silhouette=layer_sil,
            )
            if decision.restored_positions is not None:
                with torch.no_grad():
                    positions.copy_(decision.restored_positions.to(device=positions.device, dtype=positions.dtype))
            decisions[layer_id] = decision
        return decisions


def dim_from_range(n_units: int, t: float, max_factor: float = 2.0) -> int:
    """Space size for a layer of ``n_units``: geometric interpolation, by ``t`` in [0, 1], between
    d_min = max(4, ceil(log2 n)) and d_max = min(n - 1, ceil(max_factor sqrt n)) (d_max when the
    range is empty, as for very small layers)."""
    n = max(2, int(n_units))
    d_min = max(4, math.ceil(math.log2(n)))
    d_max = max(1, min(n - 1, math.ceil(float(max_factor) * math.sqrt(n))))
    if d_max < d_min:
        return d_max
    t = min(1.0, max(0.0, float(t)))
    return int(round(d_min * (d_max / d_min) ** t))


def _metrics_to_host(loss: Tensor, metrics: dict[str, Tensor]) -> tuple[float, dict[str, Any]]:
    """Return ``(float(loss), {name: metric as numpy})`` with a single device->host copy
    when every value is a 0-d tensor of the loss's dtype/device (per-value copies otherwise)."""
    values = [loss.detach(), *(v.detach() for v in metrics.values())]
    if all(
        isinstance(v, Tensor) and v.ndim == 0 and v.dtype == values[0].dtype and v.device == values[0].device
        for v in values
    ):
        host = torch.stack(values).cpu()
        return float(host[0]), {name: host[i + 1].numpy() for i, name in enumerate(metrics)}
    return float(values[0].item()), {name: v.cpu().numpy() for name, v in zip(metrics, values[1:], strict=True)}
