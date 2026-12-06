"""Units labelled -1 (HDBSCAN noise) must never act as a cluster of their own."""

import numpy as np
import torch

from positronixlab.modularcluster import (
    StreamingClusterTracker,
    cluster_ids,
    noise_mask,
    num_clusters,
)
from positronixlab.spacemath.weighting import mask_cluster_membership
from positronixlab.tasks.atlas_discoverer import AtlasDiscoverer

LABELS = torch.tensor([0, 0, 1, 1, -1, -1])


def test_label_helpers():
    assert cluster_ids(LABELS).tolist() == [0, 1]
    assert num_clusters(LABELS) == 2
    assert noise_mask(LABELS).tolist() == [False, False, False, False, True, True]


def test_cluster_loss_scope_excludes_noise():
    m = mask_cluster_membership(
        LABELS, 6, device=torch.device("cpu"), dtype=torch.float32
    )
    assert m is not None and m.shape == (2, 6)
    assert m[:, 4:].sum() == 0


def test_top_cluster_mask_never_selects_noise():
    # Noise units have the highest energy: they must still stay out of the mask.
    energy = {"l": torch.tensor([0.1, 0.1, 0.2, 0.2, 9.0, 9.0])}
    mask = AtlasDiscoverer(top_cluster_fraction=1.0)._clusters_to_unit_mask(
        {"l": LABELS}, energy, "m"
    )
    assert mask.masks["l"].tolist() == [True, True, True, True, False, False]
    assert mask.metadata["num_clusters"]["l"] == 2


def test_tracker_relabel_keeps_noise():
    tracker = StreamingClusterTracker("l")
    tracker.last_published_centroids = np.array([[0.0, 0.0], [10.0, 10.0]])
    centroids = torch.tensor([[10.0, 10.0], [0.0, 0.0]])  # swapped order
    _, labels = tracker._relabel_to_match_previous(centroids, LABELS)
    assert labels.tolist() == [1, 1, 0, 0, -1, -1]
