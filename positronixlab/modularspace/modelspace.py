"""Model space: the clusters of every layer as points of one shared embedding, one level up.

Each layer space clusters its units; here every such cluster becomes a point of a new space
(its own dimension, optimiser and settings, unrelated to the layer spaces), trained with the
same ``SpaceStep`` losses on per-sample *cluster* scores (``spacemath.cluster_scores``).
Clustering the model space then gives cross-layer modules (``tasks.model_readout``).

Points are lineages (``ClusterIdentityTracker``), one per slot of a fixed-capacity table:
``unit_mask`` hides empty slots from every loss, so the parameter tensor and its optimiser
keep their identity while clusters come and go. ``update_labels`` moves to a new clustering
of one layer (snapshot / live mode):

- ``survive``: the slot is untouched (position and Adam moments);
- ``merge``:   the carrier slot moves to the size-weighted mean of the merged points;
- ``split``:   a new slot at the parent's position plus ``model_space_split_noise``;
- ``new``:     a new slot at the overlap-weighted mean of the clusters it drew units from
  plus noise, or a random point if it drew from none;
- ended lineages free their slots.

Every slot that moved or was created gets zero Adam moments: the moments of the old point
say nothing about the new one. The table grows (doubling) when full.

Sequential use (frozen weights, frozen layer clusters): build once from the final labels,
call ``step`` over the data, cluster ``points().positions``, read masks out.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from positronixlab.modularspace.cluster_identity import (
    ClusterIdentityTracker,
    ClusterTransition,
)
from positronixlab.modularspace.space_step import SpaceStep, SpaceStepSpec
from positronixlab.pipeline.config import BaseConfig
from positronixlab.spacemath.cluster_scores import ClusterScores, cluster_scores
from positronixlab.spacemath.space_type import SpaceType


@dataclass
class ModelSpaceConfig(BaseConfig):
    """Settings of the model space, independent of the layer spaces (``model_space_*``)."""

    # Geometry & optimisation
    model_space_size: int = 8
    model_space_lr: float = 0.01
    model_space_distance: str = "cosine"
    model_space_project_sphere: bool = False
    model_space_split_noise: float = 0.01

    # Cluster scores (spacemath.cluster_scores)
    model_space_cluster_reduce: str = "active_fraction"  # "mean" | "active_fraction" | "energy" | "max"
    model_space_cluster_active_fraction: float = 0.5
    model_space_cluster_scoring: str = "none"  # "none" or any spacemath scorer
    model_space_cluster_scope: str = "layer"  # "layer" | "model"
    model_space_cluster_active_q: float = 0.8
    model_space_cluster_top_k_factor: float | None = None
    model_space_cluster_relu_zero_guard: bool = False

    # SpaceStep stages (same meaning as the layer-space modular_space_* fields)
    # "raw" | "uniform" | "phi" (chance-corrected, on-rates from the batch: slots come and go, so
    # no running rate is kept). Frequency weightings (ema_freq, ...) need running stats: refused.
    model_space_weighting: str = "raw"
    model_space_contrast: str = "distance_log"
    model_space_loss_global: float = 1.0
    model_space_loss_cluster: float = 1.0
    model_space_loss_on: float = 1.0
    model_space_loss_off: float = 1.0
    model_space_loss_batch: float = 0.0
    model_space_tau: float = 0.1
    model_space_margin: float = 1.0
    model_space_repulsion_mode: str = "linear"
    model_space_loss_sigreg: float = 1.0
    model_space_sigreg_method: str = "weak"
    model_space_sigreg_target: str = "positions"
    model_space_sigreg_dim: int = 64
    model_space_sigreg_min_cluster_size: int = 4
    model_space_loss_vicreg: float = 0.0
    model_space_vicreg_var_weight: float = 1.0
    model_space_vicreg_cov_weight: float = 1.0
    model_space_vicreg_target: str = "positions"
    model_space_loss_uniformity: float = 0.0
    model_space_uniformity_kernel: str = "gaussian"
    model_space_uniformity_t: float | None = None
    model_space_uniformity_degree: int = 2
    model_space_uniformity_target: str = "positions"

    # Cluster identity (snapshot / live mode)
    model_space_identity_fraction: float = 0.5

    # Model-level readout (tasks.model_readout)
    model_space_membership: str = "hard"  # "hard" | "radius"
    model_space_membership_radius: float = 1.5  # ratio to the nearest module centroid (>= 1)
    model_space_coverage: str = "graph"  # "graph" | "all" | "none"


_PREFIX = "model_space_"
_RENAMES = {"distance": "space_type", "contrast": "contrast_method", "weighting": "weight_method"}
_WEIGHTINGS = ("raw", "uniform", "phi")


def model_space_step_spec(config: Any) -> SpaceStepSpec:
    """``SpaceStepSpec`` from the ``model_space_*`` fields of a config (other fields ignored)."""
    if isinstance(config, Mapping):
        data = dict(config)
    else:
        data = {f.name: getattr(config, f.name) for f in fields(config)} if hasattr(config, "__dataclass_fields__") else vars(config)
    short: dict[str, Any] = {}
    for key, value in data.items():
        if not key.startswith(_PREFIX) or key.startswith(_PREFIX + "cluster_"):
            continue
        name = key[len(_PREFIX):]
        short[_RENAMES.get(name, name)] = value
    return SpaceStepSpec.from_dict(short)


@dataclass(frozen=True)
class ModelSpacePoints:
    """The occupied slots: one point per current cluster of every layer."""

    slots: Tensor  # (C,) slot index
    layers: tuple[str, ...]  # layer of each point
    cluster_ids: Tensor  # (C,) cluster id within its layer
    lineages: Tensor  # (C,) lineage id within its layer
    positions: Tensor  # (C, d) detached


class ModelSpace:
    """Shared embedding of the clusters of every layer (module docstring)."""

    def __init__(
        self,
        config: ModelSpaceConfig,
        labels: Mapping[str, Tensor],
        *,
        device: torch.device | str | None = None,
        seed: int = 0,
    ) -> None:
        self.config = config
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.dim = int(config.model_space_size)
        if self.dim < 1:
            raise ValueError(f"model_space_size must be >= 1, got {self.dim}.")
        weighting = str(config.model_space_weighting).strip().lower()
        if weighting not in _WEIGHTINGS:
            raise ValueError(f"model_space_weighting must be one of {_WEIGHTINGS}, got '{weighting}'.")
        self.spec = model_space_step_spec(config)
        self._step = SpaceStep(self.spec)
        self.space_type = SpaceType.normalize_name(self.spec.space_type)
        self._generator = torch.Generator(device="cpu").manual_seed(int(seed))

        self.positions = torch.zeros(0, self.dim, device=self.device, requires_grad=True)
        self.active = torch.zeros(0, dtype=torch.bool, device=self.device)
        self.slot_layer: list[str | None] = []
        self.slot_lineage: list[int] = []
        self.optimizer = torch.optim.Adam((self.positions,), lr=float(config.model_space_lr))

        self.trackers: dict[str, ClusterIdentityTracker] = {}
        self.labels: dict[str, Tensor] = {}
        self._slot_of: dict[tuple[str, int], int] = {}  # (layer, lineage) -> slot
        self._cluster_slot: dict[str, dict[int, int]] = {}  # layer -> cluster id -> slot
        self.events: dict[str, dict[str, int]] = {}

        for layer, lab in labels.items():
            self.update_labels(layer, lab)

    # ------------------------------------------------------------------ slots
    @property
    def capacity(self) -> int:
        return int(self.positions.shape[0])

    @property
    def num_points(self) -> int:
        return int(self.active.sum())

    def _random_points(self, n: int) -> Tensor:
        return torch.randn(n, self.dim, generator=self._generator).to(self.device)

    def _noise(self) -> Tensor:
        return float(self.config.model_space_split_noise) * self._random_points(1)[0]

    def _grow(self, needed: int) -> None:
        cap = self.capacity
        if needed <= cap:
            return
        new_cap = max(needed, 2 * cap, 8)
        old = self.positions.detach()
        state = self.optimizer.state.get(self.positions, {})
        positions = torch.zeros(new_cap, self.dim, device=self.device)
        positions[:cap] = old
        positions.requires_grad_(True)
        optimizer = torch.optim.Adam((positions,), lr=self.optimizer.param_groups[0]["lr"])
        if state:
            new_state: dict[str, Any] = {}
            for key, value in state.items():
                if isinstance(value, Tensor) and value.shape[:1] == (cap,) and value.ndim == 2:
                    grown = torch.zeros(new_cap, self.dim, device=value.device, dtype=value.dtype)
                    grown[:cap] = value
                    new_state[key] = grown
                else:
                    new_state[key] = value.clone() if isinstance(value, Tensor) else value
            optimizer.state[positions] = new_state
        self.positions = positions
        self.optimizer = optimizer
        self.active = torch.cat([self.active, torch.zeros(new_cap - cap, dtype=torch.bool, device=self.device)])
        self.slot_layer.extend([None] * (new_cap - cap))
        self.slot_lineage.extend([-1] * (new_cap - cap))

    def _free_slots(self) -> list[int]:
        return [i for i in range(self.capacity) if not bool(self.active[i])]

    def _reset_moments(self, slots: list[int]) -> None:
        state = self.optimizer.state.get(self.positions, {})
        if not slots or not state:
            return
        idx = torch.tensor(slots, dtype=torch.long, device=self.device)
        for value in state.values():
            if isinstance(value, Tensor) and value.ndim == 2 and value.shape[0] == self.capacity:
                value.index_fill_(0, idx.to(value.device), 0.0)

    def _weighted_mean(self, snapshot: Tensor, slots: list[int], weights: list[float]) -> Tensor:
        pts = snapshot[slots]
        w = torch.tensor(weights, dtype=pts.dtype, device=pts.device).clamp_min(0.0)
        w = w / w.sum().clamp_min(1e-12)
        if self.space_type == SpaceType.COSINE:
            # Average directions, keep the weighted mean norm (a mean of directions shrinks).
            direction = (F.normalize(pts, dim=1) * w.unsqueeze(1)).sum(dim=0)
            norm = (pts.norm(dim=1) * w).sum()
            return F.normalize(direction, dim=0) * norm
        return (pts * w.unsqueeze(1)).sum(dim=0)

    # ------------------------------------------------------------------ identity
    def update_labels(self, layer: str, labels: Tensor) -> ClusterTransition:
        """Adopt a new clustering of ``layer``; returns the transition from the previous one."""
        labels = torch.as_tensor(labels).detach().long().reshape(-1).cpu()
        tracker = self.trackers.get(layer)
        if tracker is None:
            tracker = ClusterIdentityTracker(fraction=float(self.config.model_space_identity_fraction))
            self.trackers[layer] = tracker
        transition = tracker.step(labels)
        self._apply(layer, transition)
        self.labels[layer] = labels
        return transition

    def _apply(self, layer: str, tr: ClusterTransition) -> None:
        snapshot = self.positions.detach().clone()
        targets: list[tuple[int | None, int, Tensor | None]] = []  # (slot or None, lineage, new position)
        for lineage, kind, sources in zip(tr.lineage.tolist(), tr.kind, tr.sources, strict=True):
            slot = self._slot_of.get((layer, lineage))
            if kind == "survive" and slot is not None:
                targets.append((slot, lineage, None))
                continue
            src = [(self._slot_of[(layer, lin)], w) for lin, w in sources if (layer, lin) in self._slot_of]
            if kind == "merge":
                pos = self._weighted_mean(snapshot, [s for s, _ in src], [w for _, w in src])
            elif src:
                pos = self._weighted_mean(snapshot, [s for s, _ in src], [w for _, w in src]) + self._noise()
            else:
                pos = self._random_points(1)[0]
            targets.append((slot, lineage, pos))

        carried = {lin for _, lin, _ in targets}
        freed = [s for (lay, lin), s in self._slot_of.items() if lay == layer and lin not in carried]
        for (lay, lin) in [k for k in self._slot_of if k[0] == layer and k[1] not in carried]:
            del self._slot_of[(lay, lin)]
        for s in freed:
            self.active[s] = False
            self.slot_layer[s] = None
            self.slot_lineage[s] = -1

        needed = sum(1 for slot, _, _ in targets if slot is None)
        free = self._free_slots()
        if needed > len(free):
            self._grow(self.capacity + needed - len(free))
            free = self._free_slots()
        touched: list[int] = list(freed)
        with torch.no_grad():
            for slot, lineage, pos in targets:
                if slot is None:
                    slot = free.pop(0)
                    self._slot_of[(layer, lineage)] = slot
                if pos is not None:
                    self.positions[slot] = pos.to(self.positions.dtype)
                    touched.append(slot)
                self.active[slot] = True
                self.slot_layer[slot] = layer
                self.slot_lineage[slot] = int(lineage)
            for s in freed:
                if not bool(self.active[s]):
                    self.positions[s] = 0.0
        self._reset_moments(sorted(set(touched)))
        self._cluster_slot[layer] = {
            int(cid): self._slot_of[(layer, int(lin))]
            for cid, lin in zip(tr.cluster_ids.tolist(), tr.lineage.tolist(), strict=True)
        }
        counts: dict[str, int] = {}
        for kind in tr.kind:
            counts[kind] = counts.get(kind, 0) + 1
        counts["ended"] = len(tr.ended)
        self.events[layer] = counts

    # ------------------------------------------------------------------ scores & step
    def cluster_scores(self, unit_scores: Mapping[str, Tensor]) -> ClusterScores:
        """Per-sample scores of the current clusters of every layer (config settings)."""
        c = self.config
        kwargs: dict[str, Any] = {
            "active_q": float(c.model_space_cluster_active_q),
            "relu_zero_guard": bool(c.model_space_cluster_relu_zero_guard),
        }
        if c.model_space_cluster_top_k_factor is not None:
            kwargs["top_k_factor"] = float(c.model_space_cluster_top_k_factor)
        return cluster_scores(
            unit_scores,
            self.labels,
            reduce=c.model_space_cluster_reduce,
            active_fraction=float(c.model_space_cluster_active_fraction),
            scoring=c.model_space_cluster_scoring,
            scope=c.model_space_cluster_scope,
            scoring_kwargs=kwargs,
        )

    def slots_of(self, scores: ClusterScores) -> Tensor:
        """Slot index of each column of ``scores``."""
        try:
            idx = [self._cluster_slot[layer][cid] for layer, cid in scores.columns()]
        except KeyError as exc:
            raise KeyError(f"Cluster {exc} has no point: labels changed without update_labels().") from exc
        return torch.tensor(idx, dtype=torch.long, device=self.device)

    def to_slots(self, scores: ClusterScores) -> Tensor:
        """(B, capacity) slot scores, zero on empty slots."""
        out = torch.zeros(scores.scores.shape[0], self.capacity, device=self.device)
        out[:, self.slots_of(scores)] = scores.scores.to(self.device, out.dtype)
        return out

    def slot_labels(self, model_labels: Tensor | None) -> Tensor | None:
        """Model-level labels over the occupied slots (``points()`` order) -> (capacity,), -1 elsewhere."""
        if model_labels is None:
            return None
        pts = self.points()
        model_labels = torch.as_tensor(model_labels, device=self.device).long().reshape(-1)
        if model_labels.numel() != pts.slots.numel():
            raise ValueError(f"Expected {pts.slots.numel()} model labels, got {model_labels.numel()}.")
        out = torch.full((self.capacity,), -1, dtype=torch.long, device=self.device)
        out[pts.slots.to(self.device)] = model_labels
        return out

    def step(self, unit_scores: Mapping[str, Tensor], model_labels: Tensor | None = None) -> dict[str, float]:
        """One optimisation step on a batch of unit scores (layer -> (B, U_l)).

        ``model_labels``: model-level cluster of each point (``points()`` order) for the
        cluster loss; None skips it.
        """
        slot_scores = self.to_slots(self.cluster_scores(unit_scores))
        slot_labels = self.slot_labels(model_labels)
        loss, metrics = self._step.compute_loss(
            self.positions,
            slot_scores,
            clusters_labels=slot_labels,
            unit_mask=self.active.float(),
            enable_cluster=slot_labels is not None,
        )
        if loss.requires_grad:
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            if bool(self.config.model_space_project_sphere) and self.space_type == SpaceType.COSINE:
                with torch.no_grad():
                    occupied = self.active
                    self.positions[occupied] = F.normalize(self.positions[occupied], dim=1, eps=self.spec.eps)
        out = {name: float(value.detach()) for name, value in metrics.items()}
        out["loss"] = float(loss.detach())
        return out

    # ------------------------------------------------------------------ export
    def points(self) -> ModelSpacePoints:
        """Occupied slots in a stable order (layer order of ``labels``, then cluster id)."""
        slots: list[int] = []
        layers: list[str] = []
        cids: list[int] = []
        for layer, mapping in self._cluster_slot.items():
            for cid in sorted(mapping):
                slots.append(mapping[cid])
                layers.append(layer)
                cids.append(cid)
        idx = torch.tensor(slots, dtype=torch.long)
        return ModelSpacePoints(
            slots=idx,
            layers=tuple(layers),
            cluster_ids=torch.tensor(cids, dtype=torch.long),
            lineages=torch.tensor([self.slot_lineage[s] for s in slots], dtype=torch.long),
            positions=self.positions.detach()[idx.to(self.device)].clone(),
        )
