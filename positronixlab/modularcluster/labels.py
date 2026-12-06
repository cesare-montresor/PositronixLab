"""Cluster label conventions shared by every clusterer and consumer.

Labels are integer cluster ids per unit. ``NOISE_LABEL`` (-1) marks units that belong to no
cluster (HDBSCAN noise, i.e. dead or unassigned units). k-means never produces it, but every
consumer must treat it as "no cluster": never a cluster of its own, never in a mask.
"""

from __future__ import annotations

import torch

NOISE_LABEL = -1


def cluster_ids(labels: torch.Tensor) -> torch.Tensor:
    """Sorted ids of real clusters (noise excluded)."""
    labels = torch.as_tensor(labels).long().reshape(-1)
    return torch.unique(labels[labels != NOISE_LABEL])


def num_clusters(labels: torch.Tensor) -> int:
    """Number of real clusters (noise excluded)."""
    return int(cluster_ids(labels).numel())


def noise_mask(labels: torch.Tensor) -> torch.Tensor:
    """Bool mask of units that belong to no cluster."""
    return torch.as_tensor(labels).long().reshape(-1) == NOISE_LABEL
