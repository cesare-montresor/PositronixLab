"""Count-based cluster readout: from unit clusters to label masks via activation counts.

Original Artificial Atlas rule (Montresor & Sala 2026): for each labelled sample, a cluster
is *active* if any of its units is active (optionally: if at least a given fraction of
them is); counting active clusters per label gives a cluster x label matrix ``C``. From ``C``:

- share       p_k(c) = C[k, c] / sum_c C[k, c]       (where cluster k's activity comes from)
- rate        r_k(c) = C[k, c] / N_c                 (how often cluster k fires on label c)
- lift        l_k(c) = r_k(c) / r_k                  (r_k = rate over all samples: > 1 when
                                                      label c uses cluster k more than chance)
- specialization s_k = 1 - exp(-KL(p_k || uniform))  (supervised modularity score: mean s_k)

Readouts turn these into one unit mask per label:

- ``rate``:  clusters with r_k(c) >= threshold (the clusters label c uses);
- ``share``: clusters with p_k(c) >= threshold (the clusters whose activity is mostly label c);
- ``lift``:  clusters with l_k(c) >= threshold (chance-corrected rate: a cluster that fires on
  every sample has lift 1 for every label, so it no longer enters every mask; threshold >= 1);
- ``top_rate``: clusters whose units rank among the top ``top_fraction`` of the layer's units
  on at least a threshold share of label-c samples (magnitude, scale-free: dense layers where
  every cluster is "on" still differ in which units are the largest);
- ``mean_lift``: clusters whose units' label-c mean is above their all-sample mean by at least
  ``threshold - 1`` all-sample standard deviations (magnitude, chance-corrected like ``lift``).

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
from positronixlab.spacemath.scoring import get_scorer, signed_power_transform
from positronixlab.spacemath.types import ActivationType
from positronixlab.tasks.discoverer import unpack_batch
from positronixlab.tasks.masks import MaskApplier, SubnetworkMask

ReadoutMode = Literal["rate", "share", "lift", "top_rate", "mean_lift"]
READOUT_MODES: tuple[ReadoutMode, ...] = ("rate", "share", "lift", "top_rate", "mean_lift")
"""``rate`` / ``share`` / ``lift`` read the on/off counts; ``top_rate`` / ``mean_lift`` the
magnitudes (``ClusterActivationCounts.cluster_top_rate`` / ``mean_lift``)."""

ActiveFn = Callable[[torch.Tensor], torch.Tensor]


def scorer_active_fn(
    score_method: str = "quantile",
    active_q: float = 0.8,
    relu_zero_guard: bool = False,
    signed_power: bool = False,
    **score_kwargs: Any,
) -> ActiveFn:
    """Active units = positive score under a ``spacemath`` scorer (the embedding's on/off split).

    Every scorer maps on-units to a strictly positive score and off-units to a negative one,
    so this reproduces exactly the split used to train the embedding. ``score_kwargs`` go to
    the scorer (e.g. ``top_k_factor``, ``top_k_min``, ``top_k_max``). ``signed_power``: the
    scorer sees ``x |x|``, as the embedding does with ``modular_space_signed_power``. Stateful
    scorers run without state here (``sign_preserving_unit_running`` -> per-batch unit scale):
    their on/off split is the sign, which does not depend on the scale.
    """
    scorer = get_scorer(score_method)

    def _active(act2d: torch.Tensor) -> torch.Tensor:
        x = act2d.float()
        if signed_power:
            x = signed_power_transform(x)
        return scorer(x, active_q=active_q, relu_zero_guard=relu_zero_guard, **score_kwargs) > 0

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
    unit_counts: dict[str, torch.Tensor] = field(
        default_factory=dict
    )  # layer -> (U, L) samples of label c on which unit j is active
    coactivation: dict[str, torch.Tensor] = field(
        default_factory=dict
    )  # layer -> (U, U) samples (all labels) on which units i and j are both active
    coherence_sum: dict[str, torch.Tensor] = field(
        default_factory=dict
    )  # layer -> (K,) sum over samples of 4 (a_k(x) - 1/2)^2, a_k = fraction of k's units on
    unit_sum: dict[str, torch.Tensor] = field(
        default_factory=dict
    )  # layer -> (U, L) sum over label-c samples of the unit's value (what ``active_fn`` saw)
    unit_sumsq: dict[str, torch.Tensor] = field(
        default_factory=dict
    )  # layer -> (U, L) sum of squares of the same values
    unit_rank_hist: dict[str, torch.Tensor] = field(
        default_factory=dict
    )  # layer -> (U, L, RANK_BINS) label-c samples per within-sample rank bin (see ``within_sample_rank``)
    top_fraction: float = 0.2  # the top share of a layer's units ``top_rate`` reads

    def share(self, layer: str, eps: float = 1e-12) -> torch.Tensor:
        """p_k(c): share of cluster k's activity coming from label c. (K, L)"""
        c = self.counts[layer].double()
        return c / c.sum(dim=1, keepdim=True).clamp_min(eps)

    def rate(self, layer: str) -> torch.Tensor:
        """r_k(c): fraction of label-c samples on which cluster k is active. (K, L)"""
        return self.counts[layer].double() / self.n_samples.double().clamp_min(
            1.0
        ).unsqueeze(0)

    def lift(self, layer: str, eps: float = 1e-12) -> torch.Tensor:
        """l_k(c) = r_k(c) / r_k, r_k = rate of cluster k over all samples; 0 if it never fires. (K, L)"""
        c = self.counts[layer].double()
        overall = c.sum(dim=1, keepdim=True) / self.n_samples.double().sum().clamp_min(1.0)
        return torch.where(overall > 0, self.rate(layer) / overall.clamp_min(eps), torch.zeros_like(c))

    def readout_values(self, layer: str, mode: ReadoutMode) -> torch.Tensor:
        """The (K, L) statistic a readout mode thresholds."""
        if mode == "share":
            return self.share(layer)
        if mode == "lift":
            return self.lift(layer)
        if mode == "top_rate":
            return self.cluster_top_rate(layer)
        if mode == "mean_lift":
            return self.mean_lift(layer)
        return self.rate(layer)

    def unit_rate(self, layer: str) -> torch.Tensor:
        """Fraction of label-c samples on which each unit is active. (U, L)"""
        return self.unit_counts[layer].double() / self.n_samples.double().clamp_min(1.0).unsqueeze(0)

    def unit_mean(self, layer: str) -> torch.Tensor:
        """Mean value of each unit on label-c samples (the magnitude behind ``unit_rate``). (U, L)"""
        return self.unit_sum[layer] / self.n_samples.double().clamp_min(1.0).unsqueeze(0)

    def unit_std(self, layer: str) -> torch.Tensor:
        """Standard deviation of each unit's value on label-c samples. (U, L)"""
        mean = self.unit_mean(layer)
        sq = self.unit_sumsq[layer] / self.n_samples.double().clamp_min(1.0).unsqueeze(0)
        return (sq - mean**2).clamp_min(0.0).sqrt()

    def unit_rank_dist(self, layer: str) -> torch.Tensor:
        """Distribution of each unit's within-sample rank on label-c samples, bin b = the share
        of the layer's units above it in [b / B, (b + 1) / B) (0 = the top unit). (U, L, B)"""
        h = self.unit_rank_hist[layer].double()
        return h / h.sum(dim=2, keepdim=True).clamp_min(1.0)

    def unit_top_rate(self, layer: str, fraction: float) -> torch.Tensor:
        """Share of label-c samples with the unit among the top ``fraction`` of the layer's units
        (to the bin edge below ``fraction``). (U, L)"""
        b = max(1, int(round(float(fraction) * self.unit_rank_hist[layer].shape[2])))
        return self.unit_rank_dist(layer)[:, :, :b].sum(dim=2)

    def cluster_rank_dist(self, layer: str) -> torch.Tensor:
        """Mean over a cluster's units of ``unit_rank_dist``. (K, L, B)"""
        member = self._member(layer)
        d = torch.einsum("uk,ulb->klb", member, self.unit_rank_dist(layer))
        return d / member.sum(dim=0).clamp_min(1.0).view(-1, 1, 1)

    def _member(self, layer: str) -> torch.Tensor:
        """(U, K) membership of each unit in each real cluster (rows of ``counts``)."""
        return (self.unit_labels[layer].unsqueeze(1) == self.cluster_ids[layer].unsqueeze(0)).double()

    def cluster_mean(self, layer: str) -> torch.Tensor:
        """Mean value of a cluster's units on label-c samples (mean over its units of
        ``unit_mean``). (K, L)"""
        member = self._member(layer)
        return (member.T @ self.unit_mean(layer)) / member.sum(dim=0).clamp_min(1.0).unsqueeze(1)

    def cluster_top_rate(self, layer: str, fraction: float | None = None) -> torch.Tensor:
        """Mean over a cluster's units of ``unit_top_rate`` (default ``top_fraction``): how often,
        on label-c samples, its units rank among the top units of the layer. Scale-free. (K, L)"""
        f = self.top_fraction if fraction is None else fraction
        member = self._member(layer)
        top = self.unit_top_rate(layer, f)
        return (member.T @ top) / member.sum(dim=0).clamp_min(1.0).unsqueeze(1)

    def mean_lift(self, layer: str) -> torch.Tensor:
        """1 + mean over a cluster's units of (m_u(c) - m_u) / s_u, with m_u(c) the unit's mean on
        label-c samples and m_u, s_u its mean and std over all samples (0 for a constant unit):
        1 = the label drives the cluster as much as the average sample, above 1 = more. Unlike a
        ratio of means it stays defined for signed (pre-activation) values. (K, L)"""
        n = self.n_samples.double()
        total = n.sum().clamp_min(1.0)
        m = self.unit_sum[layer].sum(dim=1) / total
        var = (self.unit_sumsq[layer].sum(dim=1) / total - m**2).clamp_min(0.0)
        s = var.sqrt()
        d = torch.where(
            s.unsqueeze(1) > 1e-12,
            (self.unit_mean(layer) - m.unsqueeze(1)) / s.clamp_min(1e-12).unsqueeze(1),
            torch.zeros_like(self.unit_sum[layer]),
        )
        member = self._member(layer)
        return 1.0 + (member.T @ d) / member.sum(dim=0).clamp_min(1.0).unsqueeze(1)

    def cluster_unit_rate(self, layer: str) -> torch.Tensor:
        """Mean firing rate of a cluster's units on label-c samples (``rate`` is the share of
        samples on which the cluster counts as active). (K, L)"""
        member = self._member(layer)
        return (member.T @ self.unit_rate(layer)) / member.sum(dim=0).clamp_min(1.0).unsqueeze(1)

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

    def cluster_sizes(self, layer: str) -> torch.Tensor:
        """(K,) number of units in each cluster (rows of ``counts``)."""
        return (self.unit_labels[layer].unsqueeze(1) == self.cluster_ids[layer].unsqueeze(0)).sum(dim=0)

    def coherence(self, min_size: int = 2) -> float:
        """Size-weighted mean cluster coherence over layers (``coactivation.cluster_coherence``),
        clusters with >= ``min_size`` units; NaN if not counted."""
        num, den = 0.0, 0.0
        n_total = float(self.n_samples.sum())
        for lid, csum in self.coherence_sum.items():
            sizes = self.cluster_sizes(lid).double()
            keep = sizes >= min_size
            if n_total <= 0 or not bool(keep.any()):
                continue
            num += float((csum.double()[keep] / n_total * sizes[keep]).sum())
            den += float(sizes[keep].sum())
        return num / den if den > 0 else math.nan

    def modularity(self, graph: str = "phi") -> float:
        """Mean over layers of Newman's Q of the partition on the unit co-activation graph
        (``"phi"`` or ``"jaccard"``; needs ``keep_coactivation``); NaN if not counted."""
        from positronixlab.tasks.coactivation import layer_modularity

        n_total = int(self.n_samples.sum())
        vals = [
            layer_modularity(c, n_total, self.unit_labels[lid], graph)  # type: ignore[arg-type]
            for lid, c in self.coactivation.items()
        ]
        vals = [v for v in vals if v == v]
        return sum(vals) / len(vals) if vals else math.nan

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
            sel = self.readout_values(lid, mode) >= threshold  # (K, L)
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


def top_k_active_fn(k: int) -> ActiveFn:
    """Active = the ``k`` largest values of each sample (ties may add a few), never a value <= 0
    on non-negative input (a silent ReLU unit is off)."""

    def _active(act2d: torch.Tensor) -> torch.Tensor:
        x = act2d.float()
        kk = max(1, min(int(k), x.shape[1]))
        kth = torch.topk(x, kk, dim=1).values[:, -1:]
        on = x >= kth
        if bool(x.amin() >= 0):
            on &= x > 0
        return on

    return _active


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


RANK_BINS = 20
"""Bins of the within-sample rank histograms (``ClusterActivationCounts.unit_rank_hist``)."""


def within_sample_rank(act2d: torch.Tensor) -> torch.Tensor:
    """Per sample, the share of units whose value is strictly above each unit's, in [0, 1)
    (0 = the top unit; tied units, e.g. silent ReLU units, share one rank). (B, U)"""
    x = act2d.float()
    srt = x.sort(dim=1).values.contiguous()
    above = x.shape[1] - torch.searchsorted(srt, x.contiguous(), right=True)
    return above.float() / float(x.shape[1])


def count_cluster_activity(
    model: nn.Module,
    clusters_by_layer: Mapping[str, torch.Tensor],
    loaders_by_label: Mapping[str, Iterable[Any]],
    *,
    active_fn: ActiveFn | None = None,
    min_active_fraction: float = 0.0,
    keep_patterns: bool = False,
    max_batches: int | None = None,
    activation_types: Mapping[str, str | None] | None = None,
    active_fn_by_layer: Mapping[str, ActiveFn] | None = None,
    keep_coactivation: bool = False,
    tap_transform: Any = None,
) -> ClusterActivationCounts:
    """One pass per label over ``loaders_by_label``: count active clusters per layer.

    ``clusters_by_layer`` maps layer name -> (U,) cluster labels (-1 = unassigned).
    ``active_fn`` maps reduced (B, U) activations to a bool active mask; default: quantile 0.8.
    ``min_active_fraction``: see ``cluster_activity`` (0.0 = any active unit, the original rule).
    ``activation_types``: layer name -> ``"relu"``/``"leakyrelu"``/None (see
    ``modularobserver.infer_activation_types``); listed layers are scored on the activation's
    output, as the embedding is with ``apply_activation``. Spatial maps are mean-pooled first.
    ``active_fn_by_layer`` overrides ``active_fn`` per layer. ``keep_coactivation`` also counts,
    per layer, the samples on which each pair of units is active together (``coactivation``).
    ``tap_transform``: the ``ModelProbe`` capture transform giving (B, U) unit values (default
    ``make_2d_reducer``); pass ``modularobserver.make_unit_capture(...)``'s transform so conv
    channels are read as the embedding reads them (its activation types go in
    ``activation_types``).
    """
    active_fn = active_fn or scorer_active_fn("quantile", 0.8)
    act_fns = {
        lid: ActivationType.get_function(t)
        for lid, t in (activation_types or {}).items()
        if t is not None
    }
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
    unit_counts = {
        lid: torch.zeros(unit_labels[lid].numel(), len(label_names), dtype=torch.long)
        for lid in layers
    }
    unit_sum = {lid: torch.zeros(unit_labels[lid].numel(), len(label_names), dtype=torch.float64) for lid in layers}
    unit_sumsq = {lid: torch.zeros_like(unit_sum[lid]) for lid in layers}
    rank_hist = {lid: torch.zeros(unit_labels[lid].numel(), len(label_names), RANK_BINS, dtype=torch.long)
                 for lid in layers}
    n_samples = torch.zeros(len(label_names), dtype=torch.long)
    coact: dict[str, torch.Tensor] = {}
    coh_sum = {lid: torch.zeros(cluster_ids[lid].numel(), dtype=torch.float64) for lid in layers}
    sizes = {
        lid: (unit_labels[lid].unsqueeze(1) == cluster_ids[lid].unsqueeze(0)).sum(dim=0).float()
        for lid in layers
    }
    per_layer_fn = dict(active_fn_by_layer or {})
    patterns: dict[str, dict[str, list[torch.Tensor]]] = {
        s: {lid: [] for lid in layers} for s in label_names
    }

    current = {"j": 0}
    batch_rows: dict[str, int] = {}

    def _on_activation(name: str, act2d: torch.Tensor, _step: int) -> None:
        if name not in unit_labels:
            return
        if name in act_fns:
            act2d = act_fns[name](act2d)
        active_units = per_layer_fn.get(name, active_fn)(act2d)
        if keep_coactivation:
            a = active_units.float()
            pair = (a.T @ a).round().long().cpu()
            coact[name] = pair if name not in coact else coact[name] + pair
        unit_counts[name][:, current["j"]] += active_units.sum(dim=0).cpu().long()
        x = act2d.detach().double()
        unit_sum[name][:, current["j"]] += x.sum(dim=0).cpu()
        unit_sumsq[name][:, current["j"]] += (x * x).sum(dim=0).cpu()
        n_units = act2d.shape[1]
        bins = (within_sample_rank(act2d) * RANK_BINS).long().clamp_(0, RANK_BINS - 1)
        flat = (torch.arange(n_units, device=bins.device).unsqueeze(0) * RANK_BINS + bins).reshape(-1)
        rank_hist[name][:, current["j"]] += torch.bincount(flat, minlength=n_units * RANK_BINS).view(
            n_units, RANK_BINS).cpu()
        if sizes[name].numel():
            member = (unit_labels[name].to(active_units.device).unsqueeze(1)
                      == cluster_ids[name].to(active_units.device).unsqueeze(0)).float()
            frac = (active_units.float() @ member) / sizes[name].to(active_units.device).clamp_min(1.0)
            coh_sum[name] += (4.0 * (frac - 0.5) ** 2).sum(dim=0).double().cpu()
        _ids, active = cluster_activity(active_units, unit_labels[name], min_active_fraction)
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
            tap_transform=make_2d_reducer if tap_transform is None else tap_transform,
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
        unit_counts=unit_counts,
        coactivation=coact,
        coherence_sum=coh_sum,
        unit_sum=unit_sum,
        unit_sumsq=unit_sumsq,
        unit_rank_hist=rank_hist,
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


# lift: from "far above chance" down to "any cluster the label uses at all"
DEFAULT_LIFT_CALIBRATION_THRESHOLDS: tuple[float, ...] = (
    3.0, 2.5, 2.0, 1.75, 1.5, 1.4, 1.3, 1.2, 1.15, 1.1, 1.05, 1.0, 0.9, 0.75, 0.5, 0.0,
)


def calibration_thresholds(mode: ReadoutMode) -> tuple[float, ...]:
    """Default threshold grid for ``calibrate_readout_for_retention`` in a readout mode."""
    return DEFAULT_LIFT_CALIBRATION_THRESHOLDS if mode in ("lift", "mean_lift") else DEFAULT_CALIBRATION_THRESHOLDS


def readout_candidates(counts: ClusterActivationCounts, mode: ReadoutMode, label: str) -> list[float]:
    """Every distinct value of the readout statistic for ``label`` across layers, highest first:
    the thresholds at which the label's mask changes (each one adds clusters)."""
    j = counts.label_names.index(label)
    vals: set[float] = set()
    for lid in counts.counts:
        vals.update(float(v) for v in counts.readout_values(lid, mode)[:, j].tolist())
    return sorted(vals, reverse=True)


def _label_readout(
    counts: ClusterActivationCounts, mode: ReadoutMode, threshold: float, label: str, drop: set[str]
) -> SubnetworkMask:
    mask = counts.readout(mode, threshold)[label]
    for lid in drop:
        mask.masks.pop(lid, None)
    return mask


def _retained_accuracy(
    model: nn.Module,
    mask: SubnetworkMask,
    loader: Iterable[Any],
    eval_fn: Callable[[nn.Module, Iterable[Any]], float],
    ablate_norm: bool,
) -> float:
    with MaskApplier(model, mask, mode="retain", ablate_norm=ablate_norm):
        return float(eval_fn(model, loader))


def _full_layer_mask(mask: SubnetworkMask) -> SubnetworkMask:
    """Every unit of the mask's layers (noise / dead units included): the calibration fallback."""
    full = {lid: torch.ones_like(m, dtype=torch.bool) for lid, m in mask.masks.items()}
    meta = {**mask.metadata, "calibration_fallback": "full_layer"}
    return SubnetworkMask(name=mask.name, granularity=mask.granularity, masks=full, metadata=meta)


def _search_threshold(
    build: Callable[[float], SubnetworkMask],
    accuracy: Callable[[SubnetworkMask], float],
    cands: list[float],
    target: float,
) -> tuple[int, SubnetworkMask, int, bool]:
    """Index of the highest candidate (``cands`` descending) whose mask reaches ``target``,
    by binary search assuming accuracy is monotone; the last one if none does.
    Returns ``(index, mask, evaluations, reached)``."""
    cache: dict[int, tuple[float, SubnetworkMask]] = {}

    def acc(i: int) -> float:
        if i not in cache:
            m = build(cands[i])
            cache[i] = (accuracy(m), m)
        return cache[i][0]

    last = len(cands) - 1
    pick = last
    reached = acc(last) >= target
    if reached:
        lo, hi = 0, last  # invariant: cands[hi] passes
        while lo < hi:
            mid = (lo + hi) // 2
            if acc(mid) >= target:
                hi = mid
            else:
                lo = mid + 1
        pick = hi
    acc(pick)
    return pick, cache[pick][1], len(cache), reached


def calibrate_readout_for_retention(
    counts: ClusterActivationCounts,
    model: nn.Module,
    loaders_by_label: Mapping[str, Iterable[Any]],
    eval_fn: Callable[[nn.Module, Iterable[Any]], float],
    *,
    mode: ReadoutMode,
    target_retention_ratio: float,
    thresholds: Iterable[float] | None = None,
    drop_layers: Iterable[str] = (),
    ablate_norm: bool = False,
    full_layer_fallback: bool = True,
) -> tuple[dict[str, SubnetworkMask], dict[str, float]]:
    """Per label, the sparsest readout whose retained accuracy is >= ratio x base accuracy.

    Candidates: ``thresholds`` if given, else every distinct value of the label's readout
    statistic (:func:`readout_candidates`), so the search is exact, not limited to a grid.
    Lowering the threshold only adds clusters, so retained accuracy is taken as monotone in
    it and the highest passing threshold is found by binary search (about log2(#candidates)
    evaluations instead of one per candidate). If even the lowest one (every cluster) misses
    the target, the label falls back to the whole layers, noise / dead units included
    (``full_layer_fallback``, default True): units left out as noise count as removable only
    when removing them costs no accuracy, so a clustering that discards active units as noise
    is not scored as sparse. ``False`` keeps the densest readout instead (the earlier rule).
    Each mask records ``calibration_reached`` (the target was met by a readout, not the
    fallback). ``drop_layers`` (e.g. the output layer) are removed from every mask. ``ablate_norm``
    reaches ``MaskApplier`` (no effect on unit masks, which silence after the norm).
    Returns ``(masks, chosen_threshold_per_label)``; each mask's metadata records the target,
    the threshold and the number of evaluations.
    """
    grid = None if thresholds is None else sorted({float(t) for t in thresholds}, reverse=True)
    if grid is not None and not grid:
        raise ValueError("thresholds must be non-empty.")
    drop = set(drop_layers)

    masks: dict[str, SubnetworkMask] = {}
    chosen: dict[str, float] = {}
    for name in counts.label_names:
        loader = loaders_by_label[name]
        target = float(target_retention_ratio) * float(eval_fn(model, loader))
        cands = grid if grid is not None else readout_candidates(counts, mode, name)
        if not cands:
            cands = [0.0]
        pick, pick_m, n_evals, reached = _search_threshold(
            lambda t, name=name: _label_readout(counts, mode, t, name, drop),
            lambda m, loader=loader: _retained_accuracy(model, m, loader, eval_fn, ablate_norm),
            cands,
            target,
        )
        if not reached and full_layer_fallback:
            pick_m = _full_layer_mask(pick_m)
        pick_m.metadata["calibration_reached"] = bool(reached)
        pick_m.metadata["calibrated_target_retention_ratio"] = float(target_retention_ratio)
        pick_m.metadata["calibrated_readout_threshold"] = float(cands[pick])
        pick_m.metadata["calibration_evals"] = n_evals
        masks[name] = pick_m
        chosen[name] = float(cands[pick])
    return masks, chosen
