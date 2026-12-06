"""The trained Atlas as an artifact: the "map" of a model, saved like a checkpoint.

Per layer: final unit positions in the embedding, the cluster labels and centroids used for the
masks, the clustering metric, and optionally each unit's activity rate per label. With the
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "positions": self.positions.detach().cpu().float(),
            "labels": self.labels.detach().cpu().long(),
            "metric": self.metric,
            "centroids": None if self.centroids is None else self.centroids.detach().cpu().float(),
            "best_k": self.best_k,
            "best_score": self.best_score,
            "unit_rate": None if self.unit_rate is None else self.unit_rate.detach().cpu().float(),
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
        )


@dataclass
class AtlasMap:
    """The trained Atlas of one model (see module docstring)."""

    layers: dict[str, LayerMap]
    label_names: list[str] = field(default_factory=list)  # columns of ``unit_rate``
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
