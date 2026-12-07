"""Cluster scores: per-sample [-1, 1] scores of clusters, from the scores of their units.

One level up from unit scoring: the points of a model space are the clusters of every layer,
so each sample needs one on/off score per cluster. Two stages, both searchable:

1. ``reduce``: member unit scores (B, U) -> one raw value per cluster (B, K):
   - ``mean``:            mean member score (signed: on when the members are on on average);
   - ``active_fraction``: share of members with a positive score, centred at ``active_fraction``
     (the readout rule ``cluster_activity(min_active_fraction=...)``: on iff the share is at
     least ``active_fraction``); on side mapped to (0, 1], off side to [-1, 0);
   - ``energy``:          mean positive part of the member scores (>= 0, needs a scorer);
   - ``max``:             largest member score (signed: on when any member is on).
2. ``scoring``: ``"none"`` keeps the signed reducer value; any ``spacemath.scoring`` scorer
   (``top_k``, ``quantile``, ``sign_preserving_row``, ...) re-scores the raw values, applied to
   each layer's clusters separately (``scope="layer"``, so wide or high-energy layers do not
   dominate) or to all clusters of the model together (``scope="model"``).

Units labelled -1 (noise) belong to no cluster.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from positronixlab.spacemath.scoring import get_scorer

CLUSTER_REDUCERS: tuple[str, ...] = ("mean", "active_fraction", "energy", "max")
SIGNED_REDUCERS: frozenset[str] = frozenset({"mean", "active_fraction", "max"})
CLUSTER_SCORE_SCOPES: tuple[str, ...] = ("layer", "model")


def real_cluster_ids(labels: Tensor) -> Tensor:
    """Sorted ids of real clusters (label -1 = noise excluded; same rule as ``modularcluster.labels``,
    not imported from there because ``modularcluster`` loads FAISS eagerly)."""
    labels = torch.as_tensor(labels).long().reshape(-1)
    return torch.unique(labels[labels != -1])


def _signed_fraction(frac: Tensor, threshold: float, eps: float) -> Tensor:
    """Share of active members -> [-1, 1], positive iff ``frac >= threshold`` (and ``frac > 0``)."""
    t = float(threshold)
    on = (frac >= t - 1e-6) & (frac > 0)  # 0.0 = "any active unit", as in cluster_activity
    on_val = ((frac - t) / max(1.0 - t, eps)).clamp(min=eps, max=1.0) if t < 1.0 else torch.ones_like(frac)
    off_val = ((frac - t) / max(t, eps)).clamp(min=-1.0, max=-eps) if t > 0 else -torch.ones_like(frac)
    return torch.where(on, on_val, off_val)


def cluster_values(
    unit_scores: Tensor,
    labels: Tensor,
    reduce: str = "active_fraction",
    *,
    active_fraction: float = 0.5,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """Raw per-cluster values from unit scores (stage 1, module docstring).

    ``unit_scores`` (B, U) in [-1, 1] (positive = on), ``labels`` (U,) long with -1 for noise.
    Returns ``(cluster_ids (K,), values (B, K))``.
    """
    key = str(reduce).strip().lower()
    if key not in CLUSTER_REDUCERS:
        raise KeyError(f"Unknown cluster reducer '{reduce}'. Available: {list(CLUSTER_REDUCERS)}")
    if not 0.0 <= float(active_fraction) <= 1.0:
        raise ValueError(f"active_fraction must be in [0, 1], got {active_fraction}.")
    scores = unit_scores.float()
    labels = torch.as_tensor(labels, device=scores.device).long().reshape(-1)
    if labels.numel() != scores.shape[1]:
        raise ValueError(f"Expected {scores.shape[1]} labels, got {labels.numel()}.")
    ids = real_cluster_ids(labels).to(scores.device)
    if ids.numel() == 0:
        return ids, scores.new_zeros((scores.shape[0], 0))
    member = (labels.unsqueeze(1) == ids.unsqueeze(0)).float()  # (U, K)
    size = member.sum(dim=0).clamp_min(1.0)
    if key == "mean":
        values = scores @ member / size
    elif key == "active_fraction":
        frac = (scores > 0).float() @ member / size
        values = _signed_fraction(frac, active_fraction, eps)
    elif key == "energy":
        values = scores.clamp_min(0.0) @ member / size
    else:  # max
        masked = scores.unsqueeze(2).masked_fill(member.unsqueeze(0) == 0, float("-inf"))
        values = masked.amax(dim=1)
    return ids, values


@dataclass(frozen=True)
class ClusterScores:
    """Scores of all clusters of a model, columns ordered layer by layer."""

    scores: Tensor  # (B, C) in [-1, 1]
    layers: tuple[str, ...]  # layer of each column
    cluster_ids: Tensor  # (C,) cluster id of each column within its layer

    def columns(self) -> list[tuple[str, int]]:
        return list(zip(self.layers, (int(c) for c in self.cluster_ids.tolist()), strict=True))


def cluster_scores(
    unit_scores: Mapping[str, Tensor],
    labels: Mapping[str, Tensor],
    *,
    reduce: str = "active_fraction",
    active_fraction: float = 0.5,
    scoring: str = "none",
    scope: str = "layer",
    scoring_kwargs: Mapping[str, Any] | None = None,
    eps: float = 1e-8,
) -> ClusterScores:
    """Per-sample scores of every cluster of every layer (stages 1 and 2, module docstring).

    ``unit_scores``: layer -> (B, U_l) unit scores; ``labels``: layer -> (U_l,) cluster labels.
    Layers are taken in the order of ``labels``; every layer must have the same batch size.
    """
    scope_key = str(scope).strip().lower()
    if scope_key not in CLUSTER_SCORE_SCOPES:
        raise ValueError(f"Unknown scope '{scope}'. Expected one of {list(CLUSTER_SCORE_SCOPES)}.")
    scoring_key = str(scoring).strip().lower()
    if scoring_key == "none" and str(reduce).strip().lower() not in SIGNED_REDUCERS:
        raise ValueError(f"Reducer '{reduce}' is not signed (>= 0): pick a scorer for it.")
    scorer = None if scoring_key == "none" else get_scorer(scoring_key)
    kwargs = dict(scoring_kwargs or {})

    blocks: list[Tensor] = []
    layers: list[str] = []
    ids_all: list[Tensor] = []
    for layer, lab in labels.items():
        if layer not in unit_scores:
            raise KeyError(f"No unit scores for layer '{layer}'.")
        ids, values = cluster_values(
            unit_scores[layer], lab, reduce, active_fraction=active_fraction, eps=eps
        )
        if ids.numel() == 0:
            continue
        if scorer is not None and scope_key == "layer":
            values = scorer(values, eps=eps, **kwargs)
        blocks.append(values)
        layers.extend([layer] * int(ids.numel()))
        ids_all.append(ids.cpu())
    if not blocks:
        raise ValueError("No layer has any cluster.")
    batch_sizes = {int(b.shape[0]) for b in blocks}
    if len(batch_sizes) != 1:
        raise ValueError(f"Layers have different batch sizes: {sorted(batch_sizes)}.")
    scores = torch.cat(blocks, dim=1)
    if scorer is not None and scope_key == "model":
        scores = scorer(scores, eps=eps, **kwargs)
    return ClusterScores(
        scores=scores.clamp(-1.0, 1.0),
        layers=tuple(layers),
        cluster_ids=torch.cat(ids_all).long(),
    )
