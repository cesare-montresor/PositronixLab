"""The trained Atlas as an artifact: the "map" of a model, saved like a checkpoint.

Per layer: final unit positions in the embedding, the cluster labels and centroids used for the
masks, the clustering metric, and optionally per label: each unit's activity rate, mean / std
value and within-sample rank distribution, and the same per cluster. With the
configuration that produced it, a saved map lets clustering, readouts and geometry analyses be
re-run offline without retraining the Atlas.

Format: one ``torch.save`` file of plain tensors, numbers, strings, lists and dicts, so it loads
with ``torch.load(..., weights_only=True)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

ATLAS_MAP_FORMAT = "atlas_map_v1"


@dataclass
class LayerMap:
    """One layer of the map."""

    positions: torch.Tensor  # (U, d) final unit positions
    labels: torch.Tensor  # (U,) cluster label per unit, -1 = no cluster
    metric: str  # geometry the clustering used: "cosine" | "euclidean"
    centroids: torch.Tensor | None = None  # (K, d)
    best_k: int | None = None
    best_score: float | None = None  # clustering silhouette
    unit_rate: torch.Tensor | None = None  # (U, L) fraction of label-c samples where unit is active
    unit_mean: torch.Tensor | None = None  # (U, L) mean value of the unit on label-c samples
    unit_std: torch.Tensor | None = None  # (U, L) its standard deviation
    unit_rank_dist: torch.Tensor | None = None  # (U, L, B) its within-sample rank distribution (0 = top)
    cluster_ids: torch.Tensor | None = None  # (K,) cluster id of each row of the cluster_* tables
    cluster_rate: torch.Tensor | None = None  # (K, L) share of label-c samples with the cluster active
    cluster_unit_rate: torch.Tensor | None = None  # (K, L) mean firing rate of its units
    cluster_mean: torch.Tensor | None = None  # (K, L) mean value of its units
    cluster_rank_dist: torch.Tensor | None = None  # (K, L, B) mean rank distribution of its units

    def to_dict(self) -> dict[str, Any]:
        def t(x: torch.Tensor | None) -> torch.Tensor | None:
            return None if x is None else x.detach().cpu().float()

        return {
            "positions": self.positions.detach().cpu().float(),
            "labels": self.labels.detach().cpu().long(),
            "metric": self.metric,
            "centroids": None if self.centroids is None else self.centroids.detach().cpu().float(),
            "best_k": self.best_k,
            "best_score": self.best_score,
            "unit_rate": t(self.unit_rate),
            "unit_mean": t(self.unit_mean),
            "unit_std": t(self.unit_std),
            "unit_rank_dist": t(self.unit_rank_dist),
            "cluster_ids": None if self.cluster_ids is None else self.cluster_ids.detach().cpu().long(),
            "cluster_rate": t(self.cluster_rate),
            "cluster_unit_rate": t(self.cluster_unit_rate),
            "cluster_mean": t(self.cluster_mean),
            "cluster_rank_dist": t(self.cluster_rank_dist),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> LayerMap:
        return cls(
            positions=d["positions"],
            labels=d["labels"],
            metric=str(d["metric"]),
            centroids=d.get("centroids"),
            best_k=d.get("best_k"),
            best_score=d.get("best_score"),
            unit_rate=d.get("unit_rate"),
            unit_mean=d.get("unit_mean"),
            unit_std=d.get("unit_std"),
            unit_rank_dist=d.get("unit_rank_dist"),
            cluster_ids=d.get("cluster_ids"),
            cluster_rate=d.get("cluster_rate"),
            cluster_unit_rate=d.get("cluster_unit_rate"),
            cluster_mean=d.get("cluster_mean"),
            cluster_rank_dist=d.get("cluster_rank_dist"),
        )


@dataclass
class AtlasMap:
    """The trained Atlas of one model (see module docstring)."""

    layers: dict[str, LayerMap]
    label_names: list[str] = field(default_factory=list)  # columns of the (., L) unit / cluster tables
    config: dict[str, Any] = field(default_factory=dict)  # Atlas configuration that produced it
    metadata: dict[str, Any] = field(default_factory=dict)  # e.g. model path, seed, cluster method

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": ATLAS_MAP_FORMAT,
            "label_names": list(self.label_names),
            "config": _plain(self.config),
            "metadata": _plain(self.metadata),
            "layers": {lid: lm.to_dict() for lid, lm in self.layers.items()},
        }
        tmp = out.with_name(out.name + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> AtlasMap:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("format") != ATLAS_MAP_FORMAT:
            raise ValueError(f"Not an Atlas map ({payload.get('format')!r}): {path}")
        return cls(
            layers={lid: LayerMap.from_dict(d) for lid, d in payload["layers"].items()},
            label_names=list(payload.get("label_names", [])),
            config=dict(payload.get("config", {})),
            metadata=dict(payload.get("metadata", {})),
        )

    def unit_activity(self, layer: str) -> torch.Tensor | None:
        """Overall activity rate per unit (mean over labels), or None if not recorded."""
        rate = self.layers[layer].unit_rate
        return None if rate is None else rate.float().mean(dim=1)


def _plain(obj: Any) -> Any:
    """Tuples to lists and paths to strings, so the payload loads with ``weights_only=True``."""
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, float, str, torch.Tensor)):
        return obj
    return str(obj)
