"""Model-level readout: from modules of the model space to per-layer unit masks.

A model-space module is a set of points, i.e. of layer clusters, possibly from several layers.
Its unit mask in each layer is the union of its clusters there. Two rules shape the set:

- **Membership** (``mode``): ``hard`` = the points of the module's cluster; ``radius`` also
  adds every point whose distance to the module centroid is at most ``radius`` (>= 1) times
  its distance to its nearest module centroid, so a cluster shared by several modules (e.g.
  one that fires on nearly every input and so sits between modules) can belong to all of
  them. Scale-free: ``radius = 1`` adds each point to its nearest module only.
- **Coverage** (``coverage``): information cannot jump over a layer unless the computation
  graph has a path around it. ``graph`` fills every layer that cannot be bypassed and has no
  point of the module with the layer's point nearest to the module centroid; ``all`` fills
  every layer; ``none`` fills nothing. ``bypassable_layers`` finds the bypassable layers by
  fx tracing (FC: none; residual networks: the layers inside a residual branch).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from positronixlab.spacemath.space_type import SpaceType
from positronixlab.tasks.masks import SubnetworkMask

logger = logging.getLogger(__name__)

MEMBERSHIP_MODES: tuple[str, ...] = ("hard", "radius")
COVERAGE_MODES: tuple[str, ...] = ("graph", "all", "none")


def bypassable_layers(model: nn.Module, layer_names: Iterable[str]) -> dict[str, bool]:
    """Per layer: does some input-to-output path of the fx graph avoid it?

    Untraceable models and layers not found in the graph report False (no bypass): the
    conservative answer, since it only makes coverage stricter.
    """
    names = list(layer_names)
    result = dict.fromkeys(names, False)
    try:
        import torch.fx

        graph = torch.fx.symbolic_trace(model).graph
    except Exception as exc:  # noqa: BLE001 - untraceable models: no layer is bypassable
        logger.warning("bypassable_layers: model is not fx-traceable (%s); assuming no bypass", exc)
        return result
    nodes = list(graph.nodes)
    sources = [n for n in nodes if n.op == "placeholder"]
    outputs = [n for n in nodes if n.op == "output"]
    for name in names:
        blocked = {n for n in nodes if n.op == "call_module" and str(n.target) == name}
        if not blocked:
            continue
        seen = set(sources)
        stack = list(sources)
        while stack:
            node = stack.pop()
            for user in node.users:
                if user in blocked or user in seen:
                    continue
                seen.add(user)
                stack.append(user)
        result[name] = any(o in seen for o in outputs)
    return result


def _distances(points: Tensor, centre: Tensor, space_type: str) -> Tensor:
    if SpaceType.normalize_name(space_type) == SpaceType.COSINE:
        return 1.0 - F.cosine_similarity(points, centre.unsqueeze(0), dim=1)
    return (points - centre.unsqueeze(0)).norm(dim=1)


def _centroid(points: Tensor, space_type: str) -> Tensor:
    if SpaceType.normalize_name(space_type) == SpaceType.COSINE:
        return F.normalize(F.normalize(points, dim=1).mean(dim=0), dim=0)
    return points.mean(dim=0)


def module_membership(
    positions: Tensor,
    model_labels: Tensor,
    layers: Sequence[str],
    *,
    mode: str = "hard",
    radius: float = 1.0,
    coverage: str = "graph",
    bypassable: Mapping[str, bool] | None = None,
    space_type: str = SpaceType.COSINE,
) -> tuple[Tensor, Tensor]:
    """Which points belong to each module (module docstring).

    ``positions`` (C, d), ``model_labels`` (C,) with -1 for unassigned points, ``layers`` the
    layer of each point. Returns ``(module_ids (M,), member (M, C) bool)``.
    """
    mode = str(mode).strip().lower()
    coverage = str(coverage).strip().lower()
    if mode not in MEMBERSHIP_MODES:
        raise ValueError(f"Unknown membership mode '{mode}'. Expected one of {list(MEMBERSHIP_MODES)}.")
    if coverage not in COVERAGE_MODES:
        raise ValueError(f"Unknown coverage '{coverage}'. Expected one of {list(COVERAGE_MODES)}.")
    if coverage == "graph" and bypassable is None:
        raise ValueError("coverage='graph' needs `bypassable` (see bypassable_layers).")
    positions = positions.detach().float()
    labels = torch.as_tensor(model_labels, device=positions.device).long().reshape(-1)
    if labels.numel() != positions.shape[0] or len(layers) != positions.shape[0]:
        raise ValueError("positions, model_labels and layers must describe the same points.")
    module_ids = torch.unique(labels[labels >= 0])
    layer_order = list(dict.fromkeys(layers))
    layer_of = list(layers)
    member = torch.zeros(int(module_ids.numel()), positions.shape[0], dtype=torch.bool, device=positions.device)
    if mode == "radius" and float(radius) < 1.0:
        raise ValueError(f"radius must be >= 1 (a ratio of distances), got {radius}.")
    centres = [_centroid(positions[labels == mid], space_type) for mid in module_ids.tolist()]
    dists = (
        torch.stack([_distances(positions, c, space_type) for c in centres])
        if centres
        else positions.new_zeros((0, positions.shape[0]))
    )  # (M, C)
    nearest = dists.min(dim=0).values if centres else None
    for m, mid in enumerate(module_ids.tolist()):
        own = labels == mid
        dist = dists[m]
        row = own.clone()
        if mode == "radius" and nearest is not None:
            row |= dist <= float(radius) * nearest + 1e-9
        for layer in layer_order:
            in_layer = torch.tensor([lay == layer for lay in layer_of], device=positions.device)
            if bool((row & in_layer).any()):
                continue
            needs = coverage == "all" or (coverage == "graph" and not bool(bypassable.get(layer, False)))  # type: ignore[union-attr]
            if needs:
                cand = dist.masked_fill(~in_layer, float("inf"))
                row[int(cand.argmin())] = True
        member[m] = row
    return module_ids, member


def module_unit_masks(
    member: Tensor,
    layers: Sequence[str],
    cluster_ids: Tensor,
    layer_labels: Mapping[str, Tensor],
) -> list[dict[str, Tensor]]:
    """Per module, ``{layer: (U_l,) bool}`` = union of its clusters' units (every layer present)."""
    cids = torch.as_tensor(cluster_ids).long().reshape(-1).tolist()
    out: list[dict[str, Tensor]] = []
    for row in member.cpu():
        masks = {layer: torch.zeros(int(torch.as_tensor(lab).numel()), dtype=torch.bool) for layer, lab in layer_labels.items()}
        for c in row.nonzero().flatten().tolist():
            layer = str(layers[int(c)])
            lab = torch.as_tensor(layer_labels[layer]).long().reshape(-1).cpu()
            masks[layer] |= lab == int(cids[int(c)])
        out.append(masks)
    return out


def model_module_masks(
    positions: Tensor,
    model_labels: Tensor,
    layers: Sequence[str],
    cluster_ids: Tensor,
    layer_labels: Mapping[str, Tensor],
    *,
    mode: str = "hard",
    radius: float = 1.0,
    coverage: str = "graph",
    bypassable: Mapping[str, bool] | None = None,
    space_type: str = SpaceType.COSINE,
    prefix: str = "module",
) -> dict[str, SubnetworkMask]:
    """Unit-level ``SubnetworkMask`` per model-space module (``module_membership`` + union)."""
    module_ids, member = module_membership(
        positions,
        model_labels,
        layers,
        mode=mode,
        radius=radius,
        coverage=coverage,
        bypassable=bypassable,
        space_type=space_type,
    )
    unit_masks = module_unit_masks(member, layers, cluster_ids, layer_labels)
    cids = torch.as_tensor(cluster_ids).long().reshape(-1).tolist()
    result: dict[str, SubnetworkMask] = {}
    for mid, row, masks in zip(module_ids.tolist(), member.cpu(), unit_masks, strict=True):
        name = f"{prefix}_{mid}"
        clusters = [(str(layers[int(c)]), int(cids[int(c)])) for c in row.nonzero().flatten().tolist()]
        result[name] = SubnetworkMask(
            name=name,
            granularity="unit",
            masks=masks,
            metadata={"module_id": int(mid), "clusters": clusters, "membership": mode, "coverage": coverage},
        )
    return result
