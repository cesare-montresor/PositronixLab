"""Count-based cluster readout: from unit clusters to label masks via activation counts.

Original Artificial Atlas rule (Montresor & Sala 2026): for each labelled sample, a cluster
is *active* if any of its units is active (optionally: if at least a given fraction of
them is); counting active clusters per label gives a cluster x label matrix ``C``. From ``C``:

- share       p_k(c) = C[k, c] / sum_c C[k, c]       (where cluster k's activity comes from)
- rate        r_k(c) = C[k, c] / N_c                 (how often cluster k fires on label c)
- specialization s_k = 1 - exp(-KL(p_k || uniform))  (supervised modularity score: mean s_k)

Readouts turn these into one unit mask per label:

- ``rate``:  clusters with r_k(c) >= threshold (the clusters label c uses);
- ``share``: clusters with p_k(c) >= threshold (the clusters whose activity is mostly label c).

How a mask is used in the retention and selectivity tests (whole mask, or only the part no
other label uses) is decided by the benchmark's ``mask_policy``, identically for every method.

Units labelled -1 (noise / dead units, e.g. from HDBSCAN) belong to no cluster, so they are
never in any mask. The per-sample cluster activation pattern (which clusters fire on each
sample) can be kept as a byproduct, e.g. for continual-learning experiments.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn as nn

from positronixlab.modelprobe import ModelProbe, UnboundedPolicy, make_2d_reducer
from positronixlab.modularcluster.labels import cluster_ids as real_cluster_ids
from positronixlab.spacemath.scoring import get_scorer
from positronixlab.tasks.discoverer import unpack_batch
from positronixlab.tasks.masks import MaskApplier, SubnetworkMask

ReadoutMode = Literal["rate", "share"]
READOUT_MODES: tuple[ReadoutMode, ...] = ("rate", "share")

ActiveFn = Callable[[torch.Tensor], torch.Tensor]


def scorer_active_fn(
    score_method: str = "quantile", active_q: float = 0.8, relu_zero_guard: bool = False
) -> ActiveFn:
    """Active units = positive score under a ``spacemath`` scorer (the embedding's on/off split).

    Every scorer maps on-units to a strictly positive score and off-units to a negative one,
    so this reproduces exactly the split used to train the embedding.
    """
    scorer = get_scorer(score_method)

    def _active(act2d: torch.Tensor) -> torch.Tensor:
        return (
            scorer(act2d.float(), active_q=active_q, relu_zero_guard=relu_zero_guard)
            > 0
        )

    return _active


def cluster_activity(
    active_units: torch.Tensor, labels: torch.Tensor, min_active_fraction: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Which clusters are active per sample.

    A cluster is active when at least one of its units is active and the active fraction of
    its units is >= ``min_active_fraction``. The default 0.0 is the original rule: any active
    unit makes the cluster active; 1.0 requires every unit to be active.

    ``active_units`` (B, U) bool, ``labels`` (U,) long with -1 for unassigned units.
    Returns ``(cluster_ids (K,), active (B, K) bool)``; -1 is never a cluster.
    """
    labels = labels.to(active_units.device).long()
    cluster_ids = real_cluster_ids(labels)
    if cluster_ids.numel() == 0:
        return cluster_ids, active_units.new_zeros(
            (active_units.shape[0], 0), dtype=torch.bool
        )
    member = labels.unsqueeze(1) == cluster_ids.unsqueeze(0)  # (U, K)
    hits = active_units.float() @ member.float()  # (B, K): active units per cluster
    active = hits > 0
    if min_active_fraction > 0:
        size = member.sum(dim=0).float()  # (K,)
        active &= hits >= min_active_fraction * size - 1e-6
    return cluster_ids, active


@dataclass
class ClusterActivationCounts:
    """Cluster x label activation counts per layer (see module docstring)."""

    label_names: list[str]
    n_samples: torch.Tensor  # (L,) samples per label
    counts: dict[
        str, torch.Tensor
    ]  # layer -> (K, L) samples of label c with cluster k active
    cluster_ids: dict[str, torch.Tensor]  # layer -> (K,) cluster id of each row
    unit_labels: dict[
        str, torch.Tensor
    ]  # layer -> (U,) cluster label per unit (-1 = none)
    patterns: dict[str, dict[str, torch.Tensor]] = field(
        default_factory=dict
    )  # label -> layer -> (N_c, K) bool

    def share(self, layer: str, eps: float = 1e-12) -> torch.Tensor:
        """p_k(c): share of cluster k's activity coming from label c. (K, L)"""
        c = self.counts[layer].double()
        return c / c.sum(dim=1, keepdim=True).clamp_min(eps)

    def rate(self, layer: str) -> torch.Tensor:
        """r_k(c): fraction of label-c samples on which cluster k is active. (K, L)"""
        return self.counts[layer].double() / self.n_samples.double().clamp_min(
            1.0
        ).unsqueeze(0)

    def specialization(self, layer: str) -> torch.Tensor:
        """s_k = 1 - exp(-KL(p_k || uniform)) per cluster; 0 for clusters that never fire. (K,)"""
        n_labels = len(self.label_names)
        if n_labels < 2:
            return torch.zeros(self.counts[layer].shape[0], dtype=torch.float64)
        p = self.share(layer)
        kl = (
            torch.where(p > 0, p * torch.log(p * n_labels), torch.zeros_like(p))
            .sum(dim=1)
            .clamp_min(0.0)
        )
        fired = self.counts[layer].sum(dim=1) > 0
        return torch.where(fired, 1.0 - torch.exp(-kl), torch.zeros_like(kl))

    def supervised_modularity(self) -> float:
        """Mean s_k over all clusters that fired at least once, across layers."""
        vals = [
            self.specialization(lid)[self.counts[lid].sum(dim=1) > 0]
            for lid in self.counts
        ]
        flat = torch.cat(vals) if vals else torch.zeros(0, dtype=torch.float64)
        return float(flat.mean()) if flat.numel() else math.nan

    def cluster_selection(self, mode: ReadoutMode, threshold: float) -> dict[str, dict[str, torch.Tensor]]:
        """Per label, per layer: bool vector over clusters (rows) selected by the readout."""
        if mode not in READOUT_MODES:
            raise ValueError(f"Unknown readout mode {mode!r}; expected one of {READOUT_MODES}")
        out: dict[str, dict[str, torch.Tensor]] = {s: {} for s in self.label_names}
        for lid in self.counts:
            sel = (self.share(lid) if mode == "share" else self.rate(lid)) >= threshold  # (K, L)
            for j, name in enumerate(self.label_names):
                out[name][lid] = sel[:, j]
        return out

    def readout(self, mode: ReadoutMode, threshold: float) -> dict[str, SubnetworkMask]:
        """Per label: unit-level ``SubnetworkMask`` of the units in the selected clusters."""
        selection = self.cluster_selection(mode, threshold)
        result: dict[str, SubnetworkMask] = {}
        for name in self.label_names:
            units_by_layer = {
                lid: torch.isin(self.unit_labels[lid], self.cluster_ids[lid][sel.cpu()])
                for lid, sel in selection[name].items()
            }
            result[name] = SubnetworkMask(
                name=name,
                granularity="unit",
                masks=units_by_layer,
                metadata={"method": "atlas", "readout_mode": mode, "readout_threshold": float(threshold)},
            )
        return result


def _forward(model: nn.Module, batch: Any, device: torch.device) -> Any:
    if isinstance(batch, dict):
        return model(
            **{
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
        )
    x = batch if isinstance(batch, torch.Tensor) else unpack_batch(batch)[0]
    return model(x.to(device))


def count_cluster_activity(
    model: nn.Module,
    clusters_by_layer: Mapping[str, torch.Tensor],
    loaders_by_label: Mapping[str, Iterable[Any]],
    *,
    active_fn: ActiveFn | None = None,
    min_active_fraction: float = 0.0,
    keep_patterns: bool = False,
    max_batches: int | None = None,
) -> ClusterActivationCounts:
    """One pass per label over ``loaders_by_label``: count active clusters per layer.

    ``clusters_by_layer`` maps layer name -> (U,) cluster labels (-1 = unassigned).
    ``active_fn`` maps reduced (B, U) activations to a bool active mask; default: quantile 0.8.
    ``min_active_fraction``: see ``cluster_activity`` (0.0 = any active unit, the original rule).
    """
    active_fn = active_fn or scorer_active_fn("quantile", 0.8)
    layers = list(clusters_by_layer)
    label_names = list(loaders_by_label)
    first = next(model.parameters(), None)
    device = first.device if first is not None else torch.device("cpu")

    unit_labels = {lid: clusters_by_layer[lid].detach().cpu().long() for lid in layers}
    cluster_ids = {lid: real_cluster_ids(unit_labels[lid]) for lid in layers}
    counts = {
        lid: torch.zeros(cluster_ids[lid].numel(), len(label_names), dtype=torch.long)
        for lid in layers
    }
    n_samples = torch.zeros(len(label_names), dtype=torch.long)
    patterns: dict[str, dict[str, list[torch.Tensor]]] = {
        s: {lid: [] for lid in layers} for s in label_names
    }

    current = {"j": 0}
    batch_rows: dict[str, int] = {}

    def _on_activation(name: str, act2d: torch.Tensor, _step: int) -> None:
        if name not in unit_labels:
            return
        _ids, active = cluster_activity(
            active_fn(act2d), unit_labels[name], min_active_fraction
        )
        active = active.cpu()
        counts[name][:, current["j"]] += active.sum(dim=0)
        batch_rows[name] = int(active.shape[0])
        if keep_patterns:
            patterns[label_names[current["j"]]][name].append(active)

    was_training = model.training
    model.eval()
    try:
        probe = ModelProbe(
            model,
            mode="fx",
            target_layers=layers,
            tap_transform=make_2d_reducer,
            backpressure=UnboundedPolicy(),
            async_drain=False,
            use_side_stream=False,
            fallback_to_async_hook=True,
            warn_on_fallback=False,
            device=device,
        )
        with probe:
            probe.on_activation(_on_activation)
            with (
                probe.observe(flush_on_exit=True, raise_on_error=True) as probed,
                torch.no_grad(),
            ):
                for j, name in enumerate(label_names):
                    current["j"] = j
                    for b_idx, batch in enumerate(loaders_by_label[name]):
                        if max_batches is not None and b_idx >= max_batches:
                            break
                        batch_rows.clear()
                        _forward(probed, batch, device)
                        probe.flush(raise_on_error=True)
                        n_samples[j] += max(batch_rows.values()) if batch_rows else 0
    finally:
        model.train(was_training)

    return ClusterActivationCounts(
        label_names=label_names,
        n_samples=n_samples,
        counts=counts,
        cluster_ids=cluster_ids,
        unit_labels=unit_labels,
        patterns=(
            {
                s: {
                    lid: torch.cat(v)
                    if v
                    else torch.zeros(0, cluster_ids[lid].numel(), dtype=torch.bool)
                    for lid, v in per.items()
                }
                for s, per in patterns.items()
            }
            if keep_patterns
            else {}
        ),
    )


DEFAULT_CALIBRATION_THRESHOLDS: tuple[float, ...] = (
    0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0,
)


def calibrate_readout_for_retention(
    counts: ClusterActivationCounts,
    model: nn.Module,
    loaders_by_label: Mapping[str, Iterable[Any]],
    eval_fn: Callable[[nn.Module, Iterable[Any]], float],
    *,
    mode: ReadoutMode,
    target_retention_ratio: float,
    thresholds: Iterable[float] = DEFAULT_CALIBRATION_THRESHOLDS,
    drop_layers: Iterable[str] = (),
) -> tuple[dict[str, SubnetworkMask], dict[str, float]]:
    """Per label, the sparsest readout whose retained accuracy is >= ratio x base accuracy.

    Thresholds are tried from highest (sparsest) to lowest; if none reaches the target, the
    lowest is kept. ``drop_layers`` (e.g. the output layer) are removed from every mask.
    Returns ``(masks, chosen_threshold_per_label)``.
    """
    ordered = sorted({float(t) for t in thresholds}, reverse=True)
    if not ordered:
        raise ValueError("thresholds must be non-empty.")
    drop = set(drop_layers)
    candidates = [(t, counts.readout(mode, t)) for t in ordered]
    for _, per_label in candidates:
        for m in per_label.values():
            for lid in drop:
                m.masks.pop(lid, None)

    masks: dict[str, SubnetworkMask] = {}
    chosen: dict[str, float] = {}
    for name in counts.label_names:
        loader = loaders_by_label[name]
        target = float(target_retention_ratio) * float(eval_fn(model, loader))
        pick_t, pick_m = candidates[-1][0], candidates[-1][1][name]
        for t, per_label in candidates:
            with MaskApplier(model, per_label[name], mode="retain"):
                acc = float(eval_fn(model, loader))
            if acc >= target:
                pick_t, pick_m = t, per_label[name]
                break
        pick_m.metadata["calibrated_target_retention_ratio"] = float(target_retention_ratio)
        pick_m.metadata["calibrated_readout_threshold"] = pick_t
        masks[name] = pick_m
        chosen[name] = pick_t
    return masks, chosen
