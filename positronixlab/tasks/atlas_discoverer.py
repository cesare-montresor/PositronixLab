"""PositronixLab Atlas subnetwork discoverer implementing :class:`SubnetworkDiscoverer`.

Connects ``LayerSpace`` (contrastive CU embedding) + ``ModularClusterKmeans``
(adaptive functional clustering) + activation-based cluster attribution to the
canonical :class:`SubnetworkMask` contract so PositronixLab's Atlas method can
be benchmarked head-to-head against ``NeuroSurgeonDiscoverer`` and
``CsordasGumbelDiscoverer`` on identical models and datasets.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal

import torch
import torch.nn as nn

from positronixlab.baselines.base import get_maskable_layer_names
from positronixlab.modelprobe import ModelProbe, UnboundedPolicy, make_2d_reducer
from positronixlab.modularcluster.labels import cluster_ids, num_clusters
from positronixlab.modularcluster.modularcluster_kmeans import ModularClusterKmeans
from positronixlab.modularobserver.activation_cache import infer_layer_info
from positronixlab.modularobserver.activation_cache import (
    reduce_activation_2d as _reduce_activation_to_2d,  # noqa: F401 (re-exported for compat)
)
from positronixlab.modularspace.config import LayerSpaceConfig
from positronixlab.modularspace.layerspace import LayerSpace
from positronixlab.tasks.discoverer import SubnetworkDiscoverer
from positronixlab.tasks.discoverer import unpack_batch as _unpack_batch
from positronixlab.tasks.masks import MaskApplier, SubnetworkMask
from positronixlab.utils.telemetry import ResourceMonitor

logger = logging.getLogger(__name__)

AttributionMode = Literal["selectivity", "contrastive", "raw"]
EnergyMode = Literal["abs", "relu"]
ForwardFn = Callable[[nn.Module, Any, torch.device], Any]


def _model_device(model: nn.Module) -> torch.device:
    first_param = next(model.parameters(), None)
    return first_param.device if first_param is not None else torch.device("cpu")


def _ensure_reiterable(dataloader: Iterable[Any], name: str = "dataloader") -> None:
    if iter(dataloader) is dataloader:
        raise ValueError(
            f"{name} must be re-iterable (not a one-shot iterator/generator), "
            f"as AtlasDiscoverer iterates it multiple times."
        )


def _infer_out_units(module: nn.Module) -> int | None:
    out_units = infer_layer_info("", module)["out_units"]
    return out_units if out_units > 0 else None


class AtlasDiscoverer(SubnetworkDiscoverer):
    """Unsupervised functional-modularity discoverer powered by PositronixLab Atlas.

    Workflow:
    1. Captures ``target_layers`` activations via a zero-mutation :class:`ModelProbe`.
    2. Projects each layer's computation units (CUs) into a decoupled embedding
       space via :class:`LayerSpace` over ``atlas_epochs`` passes.
    3. Clusters CU embeddings into functional groups via :class:`ModularClusterKmeans`.
    4. Attributes clusters to a target dataloader (``discover``) or to multiple
       subtasks in one shared Atlas pass (``discover_subtasks``), emitting canonical ``SubnetworkMask(granularity="unit")``
       objects.
    """

    name = "atlas"

    def __init__(
        self,
        layer_space_config: LayerSpaceConfig | None = None,
        atlas_epochs: int = 3,
        space_dim: int = 8,
        space_lr: float = 5e-2,
        active_q: float = 0.75,
        contrast_method: str = "softmax_ce",
        cluster_metric: str = "cosine",
        k_min: int | None = None,
        k_max: int | None = None,
        top_cluster_fraction: float = 0.5,
        min_active_clusters: int = 1,
        attribution_mode: AttributionMode = "selectivity",
        energy_mode: EnergyMode = "abs",
        forward_fn: ForwardFn | None = None,
    ) -> None:
        if attribution_mode not in ("selectivity", "contrastive", "raw"):
            raise ValueError(f"Unsupported attribution_mode: {attribution_mode!r}")
        if energy_mode not in ("abs", "relu"):
            raise ValueError(f"Unsupported energy_mode: {energy_mode!r}")
        self.layer_space_config = layer_space_config
        self.atlas_epochs = atlas_epochs
        self.space_dim = space_dim
        self.space_lr = space_lr
        self.active_q = active_q
        self.contrast_method = contrast_method
        self.cluster_metric = cluster_metric
        self.k_min = k_min
        self.k_max = k_max
        self.top_cluster_fraction = top_cluster_fraction
        self.min_active_clusters = min_active_clusters
        self.attribution_mode: AttributionMode = attribution_mode
        self.energy_mode: EnergyMode = energy_mode
        self.forward_fn: ForwardFn | None = forward_fn

        # Populated after fit_atlas() for inspection / single-pass reuse
        self.last_positions: dict[str, torch.Tensor] = {}
        self.last_clusters: dict[str, torch.Tensor] = {}
        self._last_fit_energy: dict[str, torch.Tensor] = {}
        self._last_fit_loader_id: int | None = None

    def _make_probe(
        self,
        model: nn.Module,
        target_layers: list[str],
        device: torch.device,
    ) -> ModelProbe:
        """Construct a zero-mutation :class:`ModelProbe` for ``fit_atlas`` / energy collection."""
        mode: Literal["fx", "async_hook"] = "async_hook" if self.forward_fn is not None else "fx"
        return ModelProbe(
            model,
            mode=mode,
            target_layers=target_layers,
            tap_transform=make_2d_reducer,
            backpressure=UnboundedPolicy(),
            async_drain=False,
            use_side_stream=False,
            fallback_to_async_hook=True,
            warn_on_fallback=False,
            device=device,
        )

    def _run_forward(self, model: nn.Module, batch: Any, device: torch.device) -> Any:
        if self.forward_fn is not None:
            return self.forward_fn(model, batch, device)
        if isinstance(batch, dict):
            moved = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            return model(**moved)
        x, _ = _unpack_batch(batch)
        return model(x.to(device))

    def _build_config(self) -> LayerSpaceConfig:
        if self.layer_space_config is not None:
            return self.layer_space_config
        return LayerSpaceConfig(
            modular_space_size=self.space_dim,
            modular_space_lr=self.space_lr,
            modular_space_active_q=self.active_q,
            modular_space_contrast=self.contrast_method,
            modular_space_loss_global=1.0,
            modular_space_loss_cluster=0.0,
            modular_space_loss_centers=0.0,
            modular_space_loss_batch=0.0,
            modular_space_loss_sigreg=0.0,
        )

    def fit_atlas(
        self,
        model: nn.Module,
        dataloader: Iterable[Any],
        target_layers: list[str] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Fit per-layer ``LayerSpace`` embeddings and ``ModularClusterKmeans`` clusters.

        Returns:
            ``(positions_by_layer, cluster_labels_by_layer)`` where every cluster
            label tensor has ``dtype=torch.long`` and shape ``(out_units,)``.
        """
        layers = (
            list(target_layers)
            if target_layers is not None
            else get_maskable_layer_names(model)
        )
        modules = dict(model.named_modules())

        observed_layers: dict[str, dict[str, Any]] = {}
        valid_layers: list[str] = []
        for layer_name in layers:
            mod = modules.get(layer_name)
            if mod is None:
                continue
            out_units = _infer_out_units(mod)
            if out_units is None or out_units < 2:
                continue
            valid_layers.append(layer_name)
            observed_layers[layer_name] = {
                "out_units": out_units,
                "activation": "linear",
                "layer_type": "conv2d" if isinstance(mod, nn.Conv2d) else "linear",
            }

        if not valid_layers:
            raise ValueError("No observable target_layers with >= 2 units found.")

        if self.atlas_epochs > 1:
            _ensure_reiterable(dataloader, "dataloader")

        device = _model_device(model)
        cfg = self._build_config()
        layer_space = LayerSpace(
            config=cfg,
            observed_layers=observed_layers,
            device=device,
            stats_enabled=False,
        )

        # Capture 2D layer activations via ModelProbe (zero-mutation FX side-tap or async_hook fallback)
        captured: dict[str, torch.Tensor] = {}
        was_training = model.training
        model.eval()
        n_epochs = max(1, self.atlas_epochs)
        fit_sums: dict[str, torch.Tensor] = {}
        fit_counts: dict[str, int] = {k: 0 for k in valid_layers}
        try:
            with self._make_probe(model, valid_layers, device) as probe:
                probe.on_activation(lambda lname, act, _step: captured.__setitem__(lname, act))
                with probe.observe(flush_on_exit=True, raise_on_error=True) as probed_model:
                    for ep in range(n_epochs):
                        is_last_epoch = ep == n_epochs - 1
                        for batch in dataloader:
                            captured.clear()
                            with torch.no_grad():
                                self._run_forward(probed_model, batch, device)
                            for layer_name, act in captured.items():
                                if is_last_epoch:
                                    batch_sum = (
                                        act.clamp_min(0.0).sum(dim=0)
                                        if self.energy_mode == "relu"
                                        else act.abs().sum(dim=0)
                                    )
                                    fit_sums[layer_name] = (
                                        batch_sum
                                        if layer_name not in fit_sums
                                        else (fit_sums[layer_name] + batch_sum)
                                    )
                                    fit_counts[layer_name] += int(act.shape[0])
                                if act.shape[0] < 2:
                                    continue
                                layer_space.process_activations(layer_name, act)
        finally:
            model.train(was_training)

        self._last_fit_energy = {
            k: (fit_sums[k] / fit_counts[k]).cpu()
            for k in valid_layers
            if k in fit_sums and fit_counts[k] > 0
        }
        self._last_fit_loader_id = id(dataloader)

        # Cluster each layer's learned CU positions on CPU
        positions_by_layer: dict[str, torch.Tensor] = {}
        clusters_by_layer: dict[str, torch.Tensor] = {}

        for layer_name in valid_layers:
            pos = layer_space.positions[layer_name].detach().cpu()
            positions_by_layer[layer_name] = pos
            n_units = pos.shape[0]
            if n_units < 4:
                logger.info(
                    "Layer '%s' has %d units (< 4); assigning single cluster.",
                    layer_name,
                    n_units,
                )
                clusters_by_layer[layer_name] = torch.zeros(n_units, dtype=torch.long)
                continue

            k_min = self.k_min if self.k_min is not None else 2
            if self.k_max is None:
                k_max = min(max(2, n_units // 2), 8)
                if n_units // 2 > 8:
                    logger.info(
                        "Layer '%s' (%d units): capping default k_max to 8 (set k_max explicitly to override).",
                        layer_name,
                        n_units,
                    )
            else:
                k_max = self.k_max
            k_max = min(k_max, n_units - 1)
            k_min = min(k_min, k_max)
            if k_min < 2 or k_max < 2:
                logger.info(
                    "Layer '%s': degenerate k range [%d, %d]; assigning single cluster.",
                    layer_name,
                    k_min,
                    k_max,
                )
                clusters_by_layer[layer_name] = torch.zeros(n_units, dtype=torch.long)
                continue

            kmeans = ModularClusterKmeans(
                metric=self.cluster_metric,  # type: ignore[arg-type]
                k_min=k_min,
                k_max=k_max,
                device=torch.device("cpu"),
                verbose=False,
            )
            kmeans.fit(pos)
            if kmeans.labels is None:
                clusters_by_layer[layer_name] = torch.zeros(n_units, dtype=torch.long)
            else:
                clusters_by_layer[layer_name] = kmeans.labels.detach().cpu().long()

        self.last_positions = positions_by_layer
        self.last_clusters = clusters_by_layer
        return positions_by_layer, clusters_by_layer

    def _collect_mean_unit_energy(
        self,
        model: nn.Module,
        dataloader: Iterable[Any],
        target_layers: list[str],
        *,
        probe: ModelProbe | None = None,
        probed_model: nn.Module | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute per-unit mean absolute activation energy across *dataloader*."""
        device = _model_device(model)
        sums: dict[str, torch.Tensor] = {}
        counts: dict[str, int] = {k: 0 for k in target_layers}

        def _accumulate(name: str, act2d: torch.Tensor, _step: int) -> None:
            batch_sum = (
                act2d.clamp_min(0.0).sum(dim=0)
                if self.energy_mode == "relu"
                else act2d.abs().sum(dim=0)
            )
            if name not in sums:
                sums[name] = batch_sum
            else:
                sums[name] = sums[name] + batch_sum
            counts[name] += int(act2d.shape[0])

        was_training = model.training
        model.eval()
        try:
            if probe is not None and probed_model is not None:
                probe.on_activation(_accumulate)
                with torch.no_grad():
                    for batch in dataloader:
                        self._run_forward(probed_model, batch, device)
                probe.flush(raise_on_error=True)
            else:
                with self._make_probe(model, target_layers, device) as local_probe:
                    local_probe.on_activation(_accumulate)
                    with (
                        local_probe.observe(flush_on_exit=True, raise_on_error=True) as local_model,
                        torch.no_grad(),
                    ):
                        for batch in dataloader:
                            self._run_forward(local_model, batch, device)
        finally:
            model.train(was_training)

        result = {
            k: (sums[k] / counts[k]).cpu() for k in target_layers if k in sums and counts[k] > 0
        }
        if not result:
            raise ValueError(
                "Dataloader yielded no samples for any target layer "
                "(empty or exhausted iterator)."
            )
        return result

    def _clusters_to_unit_mask(
        self,
        clusters_by_layer: dict[str, torch.Tensor],
        unit_energy: dict[str, torch.Tensor],
        mask_name: str,
        extra_metadata: dict[str, Any] | None = None,
        top_cluster_fraction: float | None = None,
    ) -> SubnetworkMask:
        """Select top-attributed functional clusters per layer and build a ``SubnetworkMask``."""
        frac = self.top_cluster_fraction if top_cluster_fraction is None else float(top_cluster_fraction)
        masks: dict[str, torch.Tensor] = {}
        scores: dict[str, torch.Tensor] = {}
        selected_clusters: dict[str, list[int]] = {}

        for layer_name, labels in clusters_by_layer.items():
            energy = unit_energy.get(layer_name)
            if energy is None:
                continue
            labels_long = labels.detach().cpu().long()
            energy_cpu = energy.detach().cpu()
            unique_c = cluster_ids(labels_long)  # noise units (-1) are never selected
            cluster_scores = []
            for cid in unique_c:
                c_mask = labels_long == cid
                c_score = float(energy_cpu[c_mask].mean().item())
                cluster_scores.append((int(cid.item()), c_score))

            cluster_scores.sort(key=lambda item: item[1], reverse=True)
            k_select = max(
                self.min_active_clusters,
                int(round(len(cluster_scores) * frac)),
            )
            k_select = min(k_select, len(cluster_scores))
            chosen = {cid for cid, _ in cluster_scores[:k_select]}
            selected_clusters[layer_name] = sorted(chosen)

            unit_mask = torch.zeros_like(labels_long, dtype=torch.bool)
            for cid in chosen:
                unit_mask |= labels_long == cid
            masks[layer_name] = unit_mask
            scores[layer_name] = energy_cpu

        if not masks:
            raise ValueError(
                "No target layers matched unit_energy; cannot construct an empty SubnetworkMask."
            )

        meta = {
            "method": self.name,
            "top_cluster_fraction": frac,
            "selected_clusters": selected_clusters,
            "num_clusters": {
                k: num_clusters(v) for k, v in clusters_by_layer.items()
            },
        }
        if extra_metadata:
            meta.update(extra_metadata)

        return SubnetworkMask(
            name=mask_name,
            granularity="unit",
            masks=masks,
            scores=scores,
            metadata=meta,
        )

    def _compute_attribution_scores(
        self,
        energy_by_subtask: dict[str, dict[str, torch.Tensor]],
        reference_energy: dict[str, torch.Tensor] | None = None,
        eps: float = 1e-8,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Transform raw per-subtask unit energies according to ``self.attribution_mode``."""
        if self.attribution_mode == "raw":
            return energy_by_subtask

        subtasks = list(energy_by_subtask.keys())
        if len(subtasks) <= 1 and reference_energy is None:
            return energy_by_subtask

        scored: dict[str, dict[str, torch.Tensor]] = {}
        if self.attribution_mode == "contrastive" and len(subtasks) > 1:
            for name, e_sub in energy_by_subtask.items():
                scored[name] = {}
                for layer, val in e_sub.items():
                    others = [
                        energy_by_subtask[o][layer]
                        for o in subtasks
                        if o != name and layer in energy_by_subtask[o]
                    ]
                    if others:
                        ref = torch.stack(others, dim=0).mean(dim=0)
                        scored[name][layer] = (val - ref) / (ref.abs() + eps)
                    else:
                        scored[name][layer] = val
            return scored

        # Default: "selectivity" relative to reference_energy (or mean across subtasks)
        for name, e_sub in energy_by_subtask.items():
            scored[name] = {}
            for layer, val in e_sub.items():
                if reference_energy is not None and layer in reference_energy:
                    ref = reference_energy[layer]
                    scored[name][layer] = (val - ref) / (ref.abs() + eps)
                elif len(subtasks) > 1:
                    all_vals = [
                        energy_by_subtask[o][layer]
                        for o in subtasks
                        if layer in energy_by_subtask[o]
                    ]
                    ref = torch.stack(all_vals, dim=0).mean(dim=0)
                    scored[name][layer] = (val - ref) / (ref.abs() + eps)
                else:
                    scored[name][layer] = val
        return scored

    def attribute_from_unit_energy(
        self,
        clusters_by_layer: dict[str, torch.Tensor],
        energy_by_subtask: dict[str, dict[str, torch.Tensor]],
        *,
        reference_energy: dict[str, torch.Tensor] | None = None,
        top_cluster_fraction: float | None = None,
    ) -> dict[str, SubnetworkMask]:
        """Build per-subtask ``SubnetworkMask``s from pre-computed clusters and unit energies (zero model passes)."""
        scored_by_subtask = self._compute_attribution_scores(
            energy_by_subtask, reference_energy=reference_energy
        )
        results: dict[str, SubnetworkMask] = {}
        for subtask_name, energy in scored_by_subtask.items():
            results[subtask_name] = self._clusters_to_unit_mask(
                clusters_by_layer,
                energy,
                mask_name=f"atlas:{subtask_name}",
                extra_metadata={
                    "subtask": subtask_name,
                    "attribution_mode": self.attribution_mode,
                    "energy_mode": self.energy_mode,
                },
                top_cluster_fraction=top_cluster_fraction,
            )

        # Record pairwise IoU across subtasks to expose any mask collapse immediately
        if len(results) > 1:
            names = list(results.keys())
            for name in names:
                pairwise: dict[str, dict[str, Any]] = {}
                for other in names:
                    if other == name:
                        continue
                    pairwise[other] = {
                        "overall": results[name].iou(results[other]),
                        "per_layer": results[name].per_layer_iou(results[other]),
                    }
                results[name].metadata["pairwise_iou"] = pairwise

        return results

    def attribute_from_clusters(
        self,
        model: nn.Module,
        clusters_by_layer: dict[str, torch.Tensor],
        subtask_dataloaders: dict[str, Iterable[Any]],
        *,
        reference_dataloader: Iterable[Any] | None = None,
        top_cluster_fraction: float | None = None,
    ) -> dict[str, SubnetworkMask]:
        """Attribute pre-computed clusters (e.g. from ``ClusterPlugin``) to subtasks without re-fitting the Atlas."""
        layers = list(clusters_by_layer.keys())
        device = _model_device(model)
        with (
            self._make_probe(model, layers, device) as shared_probe,
            shared_probe.observe(flush_on_exit=True, raise_on_error=True) as probed_model,
        ):
            ref_energy = (
                self._collect_mean_unit_energy(
                    model,
                    reference_dataloader,
                    layers,
                    probe=shared_probe,
                    probed_model=probed_model,
                )
                if reference_dataloader is not None
                else None
            )
            energy_by_subtask = {
                subtask_name: self._collect_mean_unit_energy(
                    model,
                    loader,
                    layers,
                    probe=shared_probe,
                    probed_model=probed_model,
                )
                for subtask_name, loader in subtask_dataloaders.items()
            }
        return self.attribute_from_unit_energy(
            clusters_by_layer,
            energy_by_subtask,
            reference_energy=ref_energy,
            top_cluster_fraction=top_cluster_fraction,
        )

    def sweep_fractions(
        self,
        clusters_by_layer: dict[str, torch.Tensor],
        unit_energy: dict[str, torch.Tensor],
        fractions: Iterable[float],
        mask_name: str = "atlas",
        extra_metadata: dict[str, Any] | None = None,
    ) -> list[SubnetworkMask]:
        """Generate a sparsity sweep of ``SubnetworkMask``s from one attribution pass (zero retraining)."""
        return [
            self._clusters_to_unit_mask(
                clusters_by_layer,
                unit_energy,
                mask_name=f"{mask_name}@{float(f):.2f}",
                extra_metadata=extra_metadata,
                top_cluster_fraction=float(f),
            )
            for f in fractions
        ]

    @staticmethod
    def strip_output_layer(
        model: nn.Module,
        masks: Mapping[str, SubnetworkMask],
    ) -> str | None:
        """Remove the final maskable output head layer from ``masks`` in-place (if depth > 1).

        Returns the removed layer name, or ``None`` if no output layer was stripped.
        """
        maskable = get_maskable_layer_names(model)
        if len(maskable) <= 1:
            return None
        out_layer = maskable[-1]
        for smask in masks.values():
            smask.masks.pop(out_layer, None)
            if smask.scores is not None:
                smask.scores.pop(out_layer, None)
        return out_layer

    def calibrate_masks_for_retention(
        self,
        model: nn.Module,
        clusters_by_layer: Mapping[str, torch.Tensor],
        raw_masks: Mapping[str, SubnetworkMask],
        subtask_dataloaders: Mapping[str, Iterable[Any]],
        eval_fn: Callable[[nn.Module, Iterable[Any]], float],
        *,
        target_retention_ratio: float,
        candidate_fractions: Sequence[float] = (
            0.30,
            0.40,
            0.50,
            0.60,
            0.65,
            0.70,
            0.75,
            0.80,
            0.85,
            0.90,
            0.95,
            1.00,
        ),
        exclude_output_layer: bool = True,
    ) -> tuple[dict[str, SubnetworkMask], list[float]]:
        """Post-hoc retention calibration: pick the sparsest cluster fraction per subtask
        whose retained accuracy stays ``>= target_retention_ratio * base_acc``.

        ``candidate_fractions`` are evaluated in ascending order regardless of input order.
        Subtasks whose ``raw_mask.scores`` is ``None`` cannot be re-thresholded; they are
        copied (with the output layer stripped when ``exclude_output_layer=True``) and
        omitted from ``chosen_fractions``.

        Returns ``(calibrated_masks, chosen_fractions)``.
        """
        ordered_fractions = sorted(float(f) for f in candidate_fractions)
        if not ordered_fractions:
            raise ValueError("candidate_fractions must be non-empty.")

        ratio = float(target_retention_ratio)
        clusters_dict = dict(clusters_by_layer)
        maskable = get_maskable_layer_names(model)
        out_layer = maskable[-1] if (exclude_output_layer and len(maskable) > 1) else None

        calibrated_masks: dict[str, SubnetworkMask] = {}
        chosen_fracs: list[float] = []
        for subtask_name, raw_mask in raw_masks.items():
            if raw_mask.scores is None:
                passthrough = SubnetworkMask(
                    name=raw_mask.name,
                    masks=dict(raw_mask.masks),
                    scores=None,
                    granularity=raw_mask.granularity,
                    metadata=dict(raw_mask.metadata),
                )
                if out_layer is not None:
                    passthrough.masks.pop(out_layer, None)
                calibrated_masks[subtask_name] = passthrough
                continue

            loader = subtask_dataloaders[subtask_name]
            _ensure_reiterable(loader, f"subtask_dataloaders[{subtask_name!r}]")
            base_acc = float(eval_fn(model, loader))
            target_acc = ratio * base_acc
            chosen_mask: SubnetworkMask | None = None
            chosen_frac = ordered_fractions[-1]

            for cand_frac in ordered_fractions:
                cand_mask = self._clusters_to_unit_mask(
                    clusters_dict,
                    raw_mask.scores,
                    mask_name=subtask_name,
                    extra_metadata={
                        **raw_mask.metadata,
                        "calibrated_target_retention_ratio": ratio,
                    },
                    top_cluster_fraction=cand_frac,
                )
                if out_layer is not None:
                    cand_mask.masks.pop(out_layer, None)
                    if cand_mask.scores is not None:
                        cand_mask.scores.pop(out_layer, None)
                with MaskApplier(model, cand_mask, mode="retain"):
                    ret_acc = float(eval_fn(model, loader))
                chosen_mask = cand_mask
                chosen_frac = cand_frac
                if ret_acc >= target_acc:
                    break

            assert chosen_mask is not None
            chosen_mask.metadata["calibrated_top_cluster_fraction"] = chosen_frac
            calibrated_masks[subtask_name] = chosen_mask
            chosen_fracs.append(chosen_frac)

        return calibrated_masks, chosen_fracs

    def discover(
        self,
        model: nn.Module,
        dataloader: Iterable[Any],
        target_layers: list[str] | None = None,
        mask_name: str = "atlas",
        **kwargs: Any,
    ) -> SubnetworkMask:
        """Fit Atlas on *dataloader* and return the top-attributed unit subnetwork."""
        _ensure_reiterable(dataloader, "dataloader")
        monitor = ResourceMonitor(device=_model_device(model))
        with monitor:
            _, clusters_by_layer = self.fit_atlas(model, dataloader, target_layers=target_layers)
            layers = list(clusters_by_layer.keys())
            if self._last_fit_loader_id == id(dataloader) and all(
                k in self._last_fit_energy for k in layers
            ):
                energy = {k: self._last_fit_energy[k] for k in layers}
            else:
                energy = self._collect_mean_unit_energy(model, dataloader, layers)
        snap = monitor.snapshot
        return self._clusters_to_unit_mask(
            clusters_by_layer,
            energy,
            mask_name=mask_name,
            extra_metadata={
                "discovery_duration_sec": snap.wall_time_sec,
                "peak_rss_mb": snap.peak_rss_mb,
                "peak_vram_mb": snap.peak_vram_mb,
            },
        )

    def discover_subtasks(
        self,
        model: nn.Module,
        reference_dataloader: Iterable[Any],
        subtask_dataloaders: dict[str, Iterable[Any]],
        target_layers: list[str] | None = None,
    ) -> dict[str, SubnetworkMask]:
        """Fit ONE shared Atlas on *reference_dataloader* and attribute all subtasks at once."""
        if self.attribution_mode == "selectivity" or self.atlas_epochs > 1:
            _ensure_reiterable(reference_dataloader, "reference_dataloader")
        _, clusters_by_layer = self.fit_atlas(
            model, reference_dataloader, target_layers=target_layers
        )
        layers = list(clusters_by_layer.keys())
        device = _model_device(model)
        need_ref = self.attribution_mode == "selectivity" and not (
            self._last_fit_loader_id == id(reference_dataloader)
            and all(k in self._last_fit_energy for k in layers)
        )
        subtasks_needing_pass = [
            name
            for name, loader in subtask_dataloaders.items()
            if not (
                self._last_fit_loader_id == id(loader)
                and all(k in self._last_fit_energy for k in layers)
            )
        ]

        ref_energy: dict[str, torch.Tensor] | None = (
            {k: self._last_fit_energy[k] for k in layers}
            if (self.attribution_mode == "selectivity" and not need_ref)
            else None
        )
        energy_by_subtask: dict[str, dict[str, torch.Tensor]] = {
            name: {k: self._last_fit_energy[k] for k in layers}
            for name in subtask_dataloaders
            if name not in subtasks_needing_pass
        }

        if need_ref or subtasks_needing_pass:
            with (
                self._make_probe(model, layers, device) as shared_probe,
                shared_probe.observe(flush_on_exit=True, raise_on_error=True) as probed_model,
            ):
                if need_ref:
                    ref_energy = self._collect_mean_unit_energy(
                        model,
                        reference_dataloader,
                        layers,
                        probe=shared_probe,
                        probed_model=probed_model,
                    )
                for subtask_name in subtasks_needing_pass:
                    energy_by_subtask[subtask_name] = self._collect_mean_unit_energy(
                        model,
                        subtask_dataloaders[subtask_name],
                        layers,
                        probe=shared_probe,
                        probed_model=probed_model,
                    )

        return self.attribute_from_unit_energy(
            clusters_by_layer,
            energy_by_subtask,
            reference_energy=ref_energy,
        )
