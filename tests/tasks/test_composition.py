"""Composition readout (positronixlab.tasks.composition): routing information, partitions, masks."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn

from positronixlab.tasks import (
    build_partition,
    collect_layer_io,
    composition_masks,
    hop_concentration,
    route_information,
)
from positronixlab.tasks.composition import onehot


def _two_paths() -> tuple[nn.Module, dict[str, list[tuple[torch.Tensor, torch.Tensor]]], dict[str, torch.Tensor]]:
    """Two labels on disjoint inputs, each routed through its own hidden units to its own output."""
    torch.manual_seed(0)
    a, b, c = nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 2)
    with torch.no_grad():
        for m in (a, b):
            m.weight.copy_(torch.eye(8))
            m.bias.zero_()
        c.weight.copy_(torch.tensor([[1.0] * 4 + [0.0] * 4, [0.0] * 4 + [1.0] * 4]))
        c.bias.zero_()
    model = nn.Sequential(a, nn.ReLU(), b, nn.ReLU(), c)
    xa, xb = torch.zeros(64, 8), torch.zeros(64, 8)
    xa[:, :4] = torch.rand(64, 4) + 0.5
    xb[:, 4:] = torch.rand(64, 4) + 0.5
    loaders = {"a": [(xa, torch.zeros(64, dtype=torch.long))], "b": [(xb, torch.ones(64, dtype=torch.long))]}
    clusters = {"0": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]), "2": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])}
    return model, loaders, clusters


def _acc(model: nn.Module, loader: Iterable[Any]) -> float:
    with torch.no_grad():
        accs = [float((model(x).argmax(1) == y).float().mean()) for x, y in loader]
    return sum(accs) / len(accs)


def test_route_information_gains_are_exact():
    torch.manual_seed(0)
    f = torch.rand(200, 10, 4) ** 3
    lab = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    v, g = route_information([f[:100], f[100:]], onehot(lab), gains=True)
    assert g is not None
    for u in range(10):
        for c in range(3):
            new = lab.clone()
            new[u] = c
            if c == lab[u] or len(new.unique()) < 3:
                continue
            v2, _ = route_information([f], onehot(new))
            assert abs((v2 - v) - float(g[u, c])) < 1e-5


def test_hop_concentration_gains_are_exact():
    torch.manual_seed(0)
    f = torch.rand(200, 10, 4) ** 3
    lab = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    v, g = hop_concentration([f[:100], f[100:]], onehot(lab), gains=True)
    assert g is not None
    for u in range(10):
        for c in range(3):
            new = lab.clone()
            new[u] = c
            if c == lab[u] or len(new.unique()) < 3:
                continue
            v2, _ = hop_concentration([f], onehot(new))
            assert abs((v2 - v) - float(g[u, c])) < 1e-5


def test_concentration_refinement_recovers_scrambled_paths():
    from positronixlab.tasks.composition import refine_concentration

    model, loaders, clusters = _two_paths()
    io = collect_layer_io(model, loaders)
    scrambled = [torch.tensor([0, 1, 0, 0, 1, 1, 0, 1]), torch.tensor([1, 0, 0, 0, 1, 1, 1, 0])]
    labs, hist = refine_concentration(io, scrambled)
    for lab in labs:  # each path's units back in one module, sizes kept
        assert len(set(lab[:4].tolist())) == 1 and len(set(lab[4:].tolist())) == 1
        assert sorted(torch.bincount(lab).tolist()) == [4, 4]
    assert all(hist[f"layer{li}_end"] > hist[f"layer{li}_start"] for li in range(2))


def test_partitions_keep_sizes_and_output_singletons():
    model, loaders, clusters = _two_paths()
    io = collect_layer_io(model, loaders)
    for kind in ("atlas", "shuffled", "hier", "hier_atlas", "route_atlas", "route_hier", "conc_atlas", "comb", "comb_w", "flow"):
        part = build_partition(io, clusters, kind, seed=0)
        assert [p.numel() for p in part] == [8, 8, 2]
        assert part[-1].tolist() == [0, 1]
    base = build_partition(io, clusters, "atlas")
    for kind in ("shuffled", "route_atlas", "conc_atlas"):
        part = build_partition(io, clusters, kind)
        for p, q in zip(part[:-1], base[:-1], strict=True):
            assert sorted(torch.bincount(p).tolist()) == sorted(torch.bincount(q).tolist())


def test_composition_masks_keep_each_labels_path():
    model, loaders, clusters = _two_paths()
    io = collect_layer_io(model, loaders)
    part = build_partition(io, clusters, "atlas")
    for rank in ("block", "trace"):
        masks = composition_masks(model, io, part, loaders, _acc, target_retention_ratio=0.95, rank=rank)
        for label, m in masks.items():
            assert m.metadata["calibration_reached"]
            other = "b" if label == "a" else "a"
            from positronixlab.tasks import MaskApplier

            with MaskApplier(model, m, mode="retain"):
                assert _acc(model, loaders[label]) >= 0.95
            # the other label's path is cut from the first hidden layer
            assert not bool(m.masks["0"][(4 if label == "a" else 0):(8 if label == "a" else 4)].any()), other


def test_flow_components_follow_the_two_paths():
    from positronixlab.tasks.composition import flow_components

    model, loaders, _ = _two_paths()
    io = collect_layer_io(model, loaders)
    labs, fit = flow_components(io, 2, seed=0)
    for lab in labs:  # each path's units end in one component, the two paths in different ones
        assert len(set(lab[:4].tolist())) == 1 and len(set(lab[4:].tolist())) == 1
        assert lab[0] != lab[4]
    assert fit["flow_rel_error"] < 0.5
