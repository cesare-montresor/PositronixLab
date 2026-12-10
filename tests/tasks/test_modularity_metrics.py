"""Label-free modularity metrics: Newman Q on co-activation graphs, coherence, cluster map."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from positronixlab.tasks.cluster_readout import count_cluster_activity
from positronixlab.tasks.coactivation import (
    cluster_coactivation_map,
    cluster_coherence,
    jaccard_affinity,
    layer_modularity,
    newman_modularity,
)


def _two_cliques(n: int = 4) -> torch.Tensor:
    a = torch.zeros(2 * n, 2 * n)
    a[:n, :n] = 1.0
    a[n:, n:] = 1.0
    a.fill_diagonal_(0.0)
    return a


def test_newman_q_reference_values() -> None:
    a = _two_cliques()
    two = torch.tensor([0] * 4 + [1] * 4)
    assert newman_modularity(a, two) == pytest.approx(0.5)  # two equal disconnected modules
    assert newman_modularity(a, torch.zeros(8, dtype=torch.long)) == pytest.approx(0.0)
    assert newman_modularity(a, torch.tensor([0, 1] * 4)) < 0.0  # partition against the graph
    # noise units (-1) are left out: cliques of 4 and 3 remain, Q = (2/3 - 4/9) + (1/3 - 1/9)
    assert newman_modularity(a, torch.tensor([0] * 4 + [1] * 3 + [-1])) == pytest.approx(4 / 9)
    assert math.isnan(newman_modularity(torch.zeros(3, 3), torch.zeros(3, dtype=torch.long)))


def _planted_activity(n: int = 400, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two modules of 3 units: each module fires as a block, a frequent and a rare one."""
    g = torch.Generator().manual_seed(seed)
    m0 = torch.rand(n, generator=g) < 0.7
    m1 = torch.rand(n, generator=g) < 0.1
    active = torch.cat([m0.unsqueeze(1).expand(n, 3), m1.unsqueeze(1).expand(n, 3)], dim=1)
    return active, torch.tensor([0, 0, 0, 1, 1, 1])


def test_layer_modularity_finds_planted_modules_on_phi_and_jaccard() -> None:
    active, labels = _planted_activity()
    c = active.float().T @ active.float()
    for graph in ("phi", "jaccard"):
        good = layer_modularity(c, active.shape[0], labels, graph)  # type: ignore[arg-type]
        bad = layer_modularity(c, active.shape[0], torch.tensor([0, 1, 0, 1, 0, 1]), graph)  # type: ignore[arg-type]
        # phi: negative correlations are clipped, so independent modules give the ideal 0.5;
        # Jaccard counts chance co-firing between modules, so its Q is lower
        assert 0.3 < good <= 0.5 + 1e-9 and bad < 0.0


def test_jaccard_affinity() -> None:
    c = torch.tensor([[4.0, 2.0], [2.0, 3.0]])  # n_0 = 4, n_1 = 3, both on 2 times
    assert jaccard_affinity(c)[0, 1] == pytest.approx(2.0 / 5.0)
    assert jaccard_affinity(c)[0, 0] == 0.0


def test_cluster_coherence() -> None:
    active, labels = _planted_activity()
    assert cluster_coherence(active, labels) == pytest.approx(1.0)  # all-or-nothing modules
    half = torch.tensor([[True, False]] * 10)
    assert cluster_coherence(half, torch.tensor([0, 0])) == pytest.approx(0.0)
    assert math.isnan(cluster_coherence(half, torch.tensor([0, 1])))  # singletons skipped


class _Identity(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


def test_counts_stream_coherence_and_modularity_match_direct() -> None:
    active, labels = _planted_activity(200)
    x = active.float()
    counts = count_cluster_activity(
        _Identity(),
        {"layer": labels},
        {"a": [x[:120]], "b": [x[120:]]},
        active_fn=lambda a: a > 0.5,
        keep_coactivation=True,
        keep_patterns=True,
    )
    assert counts.coherence() == pytest.approx(cluster_coherence(active, labels))
    direct = layer_modularity(active.float().T @ active.float(), 200, labels, "phi")
    assert counts.modularity("phi") == pytest.approx(direct, abs=1e-6)
    cmap = cluster_coactivation_map({"layer": torch.cat([counts.patterns["a"]["layer"], counts.patterns["b"]["layer"]])})
    assert cmap["names"] == ["layer:0", "layer:1"]
    assert cmap["phi"].shape == (2, 2) and cmap["linkage"].shape == (1, 4)
    assert cmap["rate"][0] > cmap["rate"][1]  # the frequent module fires more
