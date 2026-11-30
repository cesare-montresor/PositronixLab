from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from positronixlab.spacemath.common import effective_rank


@dataclass
class SpaceEarlyStopConfig:
    """Configuration for per-layer collapse and convergence early stopping."""

    enabled: bool = False
    min_epochs: int = 1
    patience: int = 2
    min_erank: float = 1.5
    min_std: float = 1e-3
    displacement_tol: float = 1e-3
    restore_best: bool = True


@dataclass
class LayerStopDecision:
    """Per-epoch stopping verdict returned by `SpaceEarlyStopper.check_epoch`."""

    should_stop: bool
    collapsed: bool
    converged: bool
    erank: float
    min_std: float
    rms_displacement: float | None = None
    restored_positions: Tensor | None = None


class SpaceEarlyStopper:
    """Per-layer collapse guard and convergence detector for `LayerSpace`."""

    def __init__(self, config: SpaceEarlyStopConfig | None = None) -> None:
        self.config = config if config is not None else SpaceEarlyStopConfig()
        self._epochs: dict[str, int] = {}
        self._patience_counts: dict[str, int] = {}
        self._prev_positions: dict[str, Tensor] = {}
        self._best_positions: dict[str, Tensor] = {}
        self._best_metric: dict[str, float] = {}
        self._collapsed: set[str] = set()
        self._converged: set[str] = set()
        self._stopped_epoch: dict[str, int] = {}
        self._erank_by_layer: dict[str, float] = {}

    def is_frozen(self, layer_id: str) -> bool:
        """Return True if `layer_id` has been stopped due to collapse or convergence."""
        return layer_id in self._collapsed or layer_id in self._converged

    def check_epoch(
        self,
        layer_id: str,
        positions: Tensor,
        loss: float | None = None,
        silhouette: float | None = None,
        *,
        epoch: int | None = None,
    ) -> LayerStopDecision:
        """Evaluate layer embedding health at epoch end and decide whether to stop/restore."""
        cfg = self.config
        pos_det = positions.detach()
        epoch_num = (int(epoch) + 1) if epoch is not None else (self._epochs.get(layer_id, 0) + 1)
        self._epochs[layer_id] = epoch_num

        erank = float(effective_rank(pos_det))
        min_std = (
            float(pos_det.float().std(dim=0, correction=0).min().item())
            if pos_det.ndim == 2 and pos_det.shape[0] > 1 and pos_det.shape[1] > 0
            else 0.0
        )
        self._erank_by_layer[layer_id] = erank

        prev = self._prev_positions.get(layer_id)
        rms_disp: float | None = None
        if prev is not None and prev.shape == pos_det.shape:
            diff = (pos_det.float() - prev.to(device=pos_det.device, dtype=torch.float32))
            rms_disp = float(diff.pow(2).mean().sqrt().item())

        if not cfg.enabled:
            self._prev_positions[layer_id] = pos_det.clone()
            return LayerStopDecision(
                should_stop=False,
                collapsed=False,
                converged=False,
                erank=erank,
                min_std=min_std,
                rms_displacement=rms_disp,
            )

        if self.is_frozen(layer_id):
            return LayerStopDecision(
                should_stop=True,
                collapsed=layer_id in self._collapsed,
                converged=layer_id in self._converged,
                erank=erank,
                min_std=min_std,
                rms_displacement=rms_disp,
            )

        # 1) Collapse guard
        if erank < cfg.min_erank or min_std < cfg.min_std:
            self._collapsed.add(layer_id)
            self._stopped_epoch[layer_id] = epoch_num
            restore = (
                self._best_positions[layer_id].clone()
                if cfg.restore_best and layer_id in self._best_positions
                else None
            )
            self._prev_positions[layer_id] = pos_det.clone()
            return LayerStopDecision(
                should_stop=True,
                collapsed=True,
                converged=False,
                erank=erank,
                min_std=min_std,
                rms_displacement=rms_disp,
                restored_positions=restore,
            )

        # Healthy epoch -> track best snapshot
        metric_val: float | None = None
        if silhouette is not None:
            metric_val = float(silhouette)
        elif loss is not None:
            metric_val = -float(loss)

        prev_best = self._best_metric.get(layer_id)
        if layer_id not in self._best_positions or metric_val is None or prev_best is None or metric_val >= prev_best:
            self._best_positions[layer_id] = pos_det.clone()
            if metric_val is not None:
                self._best_metric[layer_id] = metric_val

        # 2) Convergence guard
        converged = False
        if epoch_num >= cfg.min_epochs and rms_disp is not None:
            if rms_disp < cfg.displacement_tol:
                count = self._patience_counts.get(layer_id, 0) + 1
                self._patience_counts[layer_id] = count
                if count >= cfg.patience:
                    converged = True
                    self._converged.add(layer_id)
                    self._stopped_epoch[layer_id] = epoch_num
            else:
                self._patience_counts[layer_id] = 0

        self._prev_positions[layer_id] = pos_det.clone()
        return LayerStopDecision(
            should_stop=converged,
            collapsed=False,
            converged=converged,
            erank=erank,
            min_std=min_std,
            rms_displacement=rms_disp,
        )

    def summary(self) -> dict[str, Any]:
        """Return aggregate collapse/convergence telemetry across all tracked layers."""
        total = max(1, len(self._erank_by_layer))
        collapsed_list = sorted(self._collapsed)
        return {
            "collapsed_layers": collapsed_list,
            "collapse_rate": float(len(collapsed_list)) / float(total),
            "stopped_epoch_by_layer": dict(self._stopped_epoch),
            "erank_by_layer": dict(self._erank_by_layer),
        }
