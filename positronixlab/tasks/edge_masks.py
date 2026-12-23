"""Edge (weight-level) readouts for fully connected models, from unit activity gates.

A label's samples are given (as the supervised weight-masking baselines get them); the masks
cover every ``nn.Linear``, the first layer and the output layer included. For label ``g`` and a
unit ``u`` (a layer input or output), the *gate* is its activity lift

    unit_lift_g(u) = E_g|a_u| / E|a_u|          (E: the mean over the labels' means)

and an edge ``i <- j`` of a ``Linear`` with weight ``w`` scores

    S_g[i, j] = |w_ij| * E|a_j| * gate_g(j) * gate_g(i).

The output units of a hidden layer are the next layer's inputs (their lift is read there); the
output layer's units are gated by their ``|logit|`` lift. Gates (:func:`edge_gates`):

- ``unit``: the unit's own lift (no clusters used);
- ``hybrid``: ``cluster_lift^alpha * unit_lift^(1 - alpha)``, cluster lift = the mean unit lift
  of the unit's cluster (noise units and units with no clusters, such as the raw inputs of the
  first layer and the outputs, are their own clusters). ``alpha = 0`` is ``unit``.

Candidates (:func:`subnet_candidates`): the label's subnetwork through the clusters, every edge
whose two ends belong to modules with cluster lift >= ``tau``; the gates rank the edges inside
it. Calibration (:func:`calibrate_edge_mask`): keep each layer's top fraction of the ranked
edges, first one shared fraction, then each layer's own (largest first), the smallest that keeps
retained accuracy >= target. :func:`removal_report` counts what a mask removes per layer, and
:func:`prune_mask_to_retention` prunes a scored mask (e.g. a baseline's) to the same target.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from positronixlab.tasks.masks import MaskApplier, SubnetworkMask
from positronixlab.utils.layers import unpack_batch

EdgeGate = Literal["unit", "hybrid"]

FRACTIONS: tuple[float, ...] = tuple(sorted({round(0.002 * 1.25**k, 6) for k in range(28)} | {1.0}))
"""Edge fractions tried per layer: 0.2% .. 100%, geometric (x1.25)."""

EvalFn = Callable[[nn.Module, Iterable[Any]], float]


def linear_layers(model: nn.Module) -> list[str]:
    """Names of every ``nn.Linear`` in forward-definition order (the last one = output layer)."""
    return [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]


@dataclass
class EdgeActivity:
    """Per label and ``Linear``: the mean ``|input|`` (``inp``) and ``|output|`` (``out``).

    ``labels`` keeps the order of the loaders; the all-label mean weighs every label equally.
    """

    labels: list[str]
    layers: list[str]
    inp: dict[str, torch.Tensor]  # layer -> (labels, in_features)
    out: dict[str, torch.Tensor]  # layer -> (labels, out_features)

    def lift(self, kind: Literal["inp", "out"], layer: str, eps: float = 1e-12) -> torch.Tensor:
        """(labels, units) activity lift: each label's mean over the all-label mean."""
        m = (self.inp if kind == "inp" else self.out)[layer]
        return m / m.mean(0, keepdim=True).clamp_min(eps)

    def scale(self, layer: str) -> torch.Tensor:
        """(in_features,) all-label mean ``|input|`` of the layer."""
        return self.inp[layer].mean(0)

    def out_lift(self, layer: str) -> torch.Tensor:
        """(labels, out_features) lift of the layer's output units: read at the next layer's
        input when it has the same width (the post-activation value), else at ``|output|``."""
        i = self.layers.index(layer)
        nxt = self.layers[i + 1] if i + 1 < len(self.layers) else None
        if nxt is not None and self.inp[nxt].shape[1] == self.out[layer].shape[1]:
            return self.lift("inp", nxt)
        return self.lift("out", layer)


@torch.no_grad()
def collect_edge_activity(
    model: nn.Module,
    loaders_by_label: Mapping[str, Iterable[Any]],
    *,
    layers: Sequence[str] | None = None,
    device: torch.device | str | None = None,
) -> EdgeActivity:
    """Mean ``|input|`` and ``|output|`` of every ``Linear`` per label (one pass per loader)."""
    names = list(layers) if layers is not None else linear_layers(model)
    mods = dict(model.named_modules())
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    sums_in: dict[str, torch.Tensor] = {}
    sums_out: dict[str, torch.Tensor] = {}

    def hook(lid: str) -> Callable[..., None]:
        def fn(_m: nn.Module, i: tuple[Any, ...], o: torch.Tensor) -> None:
            x = i[0].detach().float().abs().reshape(-1, i[0].shape[-1])
            y = o.detach().float().abs().reshape(-1, o.shape[-1])
            sums_in[lid] = sums_in[lid] + x.sum(0) if lid in sums_in else x.sum(0)
            sums_out[lid] = sums_out[lid] + y.sum(0) if lid in sums_out else y.sum(0)
        return fn

    per_in: dict[str, list[torch.Tensor]] = {lid: [] for lid in names}
    per_out: dict[str, list[torch.Tensor]] = {lid: [] for lid in names}
    labels = list(loaders_by_label)
    handles = [mods[lid].register_forward_hook(hook(lid)) for lid in names]
    try:
        for label in labels:
            sums_in.clear()
            sums_out.clear()
            n = 0
            for batch in loaders_by_label[label]:
                x = batch if isinstance(batch, torch.Tensor) else unpack_batch(batch)[0]
                model(x.to(dev))
                n += int(x.shape[0])
            for lid in names:
                per_in[lid].append((sums_in[lid] / max(n, 1)).cpu())
                per_out[lid].append((sums_out[lid] / max(n, 1)).cpu())
    finally:
        for h in handles:
            h.remove()
    return EdgeActivity(
        labels=labels,
        layers=names,
        inp={lid: torch.stack(v) for lid, v in per_in.items()},
        out={lid: torch.stack(v) for lid, v in per_out.items()},
    )


def cluster_mean(values: torch.Tensor, labels: torch.Tensor | None) -> torch.Tensor:
    """Each unit's value replaced by its cluster's mean (``labels`` < 0 or None: the unit's own)."""
    if labels is None:
        return values
    lab = labels.to(values.device).long()
    out = values.clone()
    for c in lab[lab >= 0].unique():
        sel = lab == c
        out[sel] = values[sel].mean()
    return out


def _gate(lift: torch.Tensor, labels: torch.Tensor | None, gate: EdgeGate, alpha: float) -> torch.Tensor:
    if gate == "unit" or labels is None or alpha <= 0.0:
        return lift
    cl = cluster_mean(lift, labels)
    if alpha >= 1.0:
        return cl
    return cl.clamp_min(0).pow(alpha) * lift.clamp_min(0).pow(1.0 - alpha)


def _end_labels(
    layers: Sequence[str], clusters_by_layer: Mapping[str, torch.Tensor] | None
) -> tuple[dict[str, torch.Tensor | None], dict[str, torch.Tensor | None]]:
    """Cluster labels of each layer's input and output units: a layer's inputs carry the
    previous layer's output clusters; the first layer's inputs have none."""
    cl = dict(clusters_by_layer or {})
    outs = {lid: cl.get(lid) for lid in layers}
    ins: dict[str, torch.Tensor | None] = {layers[0]: None}
    for prev, lid in zip(layers, layers[1:], strict=False):
        ins[lid] = outs[prev]
    return ins, outs


def edge_gates(
    activity: EdgeActivity,
    label: str,
    *,
    clusters_by_layer: Mapping[str, torch.Tensor] | None = None,
    gate: EdgeGate = "unit",
    alpha: float = 0.5,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Per layer ``(input gate, output gate)`` for ``label``."""
    j = activity.labels.index(label)
    ins, outs = _end_labels(activity.layers, clusters_by_layer)
    res: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for lid in activity.layers:
        gi = _gate(activity.lift("inp", lid)[j], ins[lid], gate, alpha)
        go = _gate(activity.out_lift(lid)[j], _sized(outs[lid], activity.out[lid].shape[1]), gate, alpha)
        res[lid] = (gi, go)
    return res


def _sized(labels: torch.Tensor | None, n: int) -> torch.Tensor | None:
    return labels if labels is not None and labels.numel() == n else None


def edge_scores(
    model: nn.Module,
    activity: EdgeActivity,
    gates: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """``S[i, j] = |w_ij| * E|a_j| * gate(j) * gate(i)`` per layer, on the weight's device."""
    mods = dict(model.named_modules())
    out: dict[str, torch.Tensor] = {}
    for lid, (gi, go) in gates.items():
        w = mods[lid].weight.detach().abs().float()  # type: ignore[union-attr]
        col = (activity.scale(lid) * gi).to(w.device)
        out[lid] = w * col[None, :] * go.to(w.device)[:, None]
    return out


def subnet_candidates(
    activity: EdgeActivity,
    label: str,
    clusters_by_layer: Mapping[str, torch.Tensor] | None,
    *,
    tau: float = 1.15,
) -> dict[str, torch.Tensor]:
    """The label's subnetwork through the clusters: per layer, the edges whose input and output
    units sit in modules with cluster lift >= ``tau`` (units with no cluster: their own lift)."""
    j = activity.labels.index(label)
    ins, outs = _end_labels(activity.layers, clusters_by_layer)
    cand: dict[str, torch.Tensor] = {}
    for lid in activity.layers:
        ki = cluster_mean(activity.lift("inp", lid)[j], ins[lid]) >= tau
        ko = cluster_mean(activity.out_lift(lid)[j], _sized(outs[lid], activity.out[lid].shape[1])) >= tau
        cand[lid] = ko[:, None] & ki[None, :]
    return cand


def _top(r: torch.Tensor, f: float, ok: torch.Tensor | None = None) -> torch.Tensor:
    """Top fraction ``f`` of the edges of ``r`` (among ``ok``)."""
    vals = r[ok] if ok is not None else r.flatten()
    m = torch.zeros_like(r, dtype=torch.bool)
    if not vals.numel():
        return m
    k = max(1, int(round(f * vals.numel())))
    thr = torch.topk(vals.flatten(), k).values.min()
    m = r >= thr
    return m & ok if ok is not None else m


def calibrate_edge_mask(
    model: nn.Module,
    rank: Mapping[str, torch.Tensor],
    loader: Iterable[Any],
    eval_fn: EvalFn,
    target: float,
    *,
    name: str,
    candidates: Mapping[str, torch.Tensor] | None = None,
    passes: int = 2,
    fractions: Sequence[float] = FRACTIONS,
    start: Mapping[str, float] | None = None,
) -> tuple[SubnetworkMask, dict[str, float], bool]:
    """Sparsest per-layer top fractions of ``rank`` (among ``candidates``) whose retained
    accuracy on ``loader`` stays >= ``target`` (absolute accuracy).

    One shared fraction first (binary search, retention taken as monotone), then ``passes``
    rounds lowering each layer's fraction alone, largest layer first. If even every candidate
    misses the target, returns every edge with ``reached`` False.

    ``start`` (warm start, e.g. the fractions found for a similar target): every layer's grid
    index is shifted by one shared offset, found by galloping from 0 then bisection, then each
    layer steps down alone while the target holds (one pass). Fewer evaluations when the start is
    close; the result can differ from the cold search (both are local optima of the same rule).
    Returns ``(mask, fraction per layer, reached)``; ``calibration_evals`` in the mask metadata.
    """
    grid = sorted({float(f) for f in fractions} | {1.0})
    cand = dict(candidates) if candidates is not None else {}

    def build(fr: Mapping[str, float]) -> SubnetworkMask:
        return SubnetworkMask(
            name=name,
            granularity="weight",
            masks={lid: _top(r, fr[lid], cand.get(lid)) for lid, r in rank.items()},
        )

    evals = 0

    def passes_target(fr: Mapping[str, float]) -> bool:
        nonlocal evals
        evals += 1
        with MaskApplier(model, build(fr), mode="retain"):
            return float(eval_fn(model, loader)) >= target

    if start is not None:
        return _calibrate_warm(rank, grid, start, passes_target, build, lambda: evals)
    if not passes_target(dict.fromkeys(rank, 1.0)):
        full = SubnetworkMask(name=name, granularity="weight",
                              masks={lid: torch.ones_like(r, dtype=torch.bool) for lid, r in rank.items()},
                              metadata={"calibration_evals": evals})
        return full, dict.fromkeys(rank, 1.0), False
    lo, hi = 0, len(grid) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if passes_target(dict.fromkeys(rank, grid[mid])):
            hi = mid
        else:
            lo = mid + 1
    frac = dict.fromkeys(rank, grid[lo])
    for _ in range(max(0, int(passes))):
        for lid in sorted(rank, key=lambda k: -rank[k].numel()):
            sub = [f for f in grid if f <= frac[lid]]
            lo, hi = 0, len(sub) - 1  # sub[hi] = current fraction, which passes
            while lo < hi:
                mid = (lo + hi) // 2
                if passes_target({**frac, lid: sub[mid]}):
                    hi = mid
                else:
                    lo = mid + 1
            frac[lid] = sub[lo]
    mask = build(frac)
    mask.metadata["calibration_evals"] = evals
    return mask, frac, True


def _calibrate_warm(
    rank: Mapping[str, torch.Tensor],
    grid: Sequence[float],
    start: Mapping[str, float],
    ok: Callable[[Mapping[str, float]], bool],
    build: Callable[[Mapping[str, float]], SubnetworkMask],
    n_evals: Callable[[], int],
) -> tuple[SubnetworkMask, dict[str, float], bool]:
    top = len(grid) - 1
    idx = {lid: min(range(len(grid)), key=lambda i: abs(grid[i] - float(start.get(lid, 1.0)))) for lid in rank}
    d_min, d_max = -max(idx.values()), top - min(idx.values())

    def at(d: int) -> dict[str, float]:
        return {lid: grid[min(top, max(0, i + d))] for lid, i in idx.items()}

    if ok(at(0)):  # gallop down: good = passing offset, bad = failing one
        good, step, bad = 0, 1, None
        while good > d_min:
            d = max(d_min, good - step)
            if ok(at(d)):
                good, step = d, step * 2
            else:
                bad = d
                break
        bad = d_min - 1 if bad is None else bad
    else:  # gallop up
        bad, step, good = 0, 1, None
        while bad < d_max:
            d = min(d_max, bad + step)
            if ok(at(d)):
                good = d
                break
            bad, step = d, step * 2
        if good is None:
            full = SubnetworkMask(name=build(at(0)).name, granularity="weight",
                                  masks={lid: torch.ones_like(r, dtype=torch.bool) for lid, r in rank.items()},
                                  metadata={"calibration_evals": n_evals(), "warm_start": True})
            return full, dict.fromkeys(rank, 1.0), False
    while good - bad > 1:
        mid = (good + bad) // 2
        if ok(at(mid)):
            good = mid
        else:
            bad = mid
    frac = at(good)
    for lid in sorted(rank, key=lambda k: -rank[k].numel()):
        i = grid.index(frac[lid])
        while i > 0 and ok({**frac, lid: grid[i - 1]}):
            i -= 1
        frac[lid] = grid[i]
    mask = build(frac)
    mask.metadata.update({"calibration_evals": n_evals(), "warm_start": True})
    return mask, frac, True


def edge_readout(
    model: nn.Module,
    loaders_by_label: Mapping[str, Iterable[Any]],
    eval_fn: EvalFn,
    *,
    target_retention_ratio: float,
    clusters_by_layer: Mapping[str, torch.Tensor] | None = None,
    gate: EdgeGate = "unit",
    alpha: float = 0.5,
    candidates: Literal["all", "subnet"] = "all",
    tau: float = 1.15,
    mask_output_layer: bool = True,
    passes: int = 2,
    activity: EdgeActivity | None = None,
    name: str = "edge",
    warm_start: bool = False,
) -> dict[str, SubnetworkMask]:
    """One weight mask per label, calibrated on the label's own loader to
    ``target_retention_ratio`` x the model's accuracy there.

    ``candidates="subnet"`` restricts the edges to :func:`subnet_candidates`; a label whose
    subnetwork cannot reach the target is ranked over every edge (metadata ``subnet_fallback``).
    Each mask's metadata: the gate, alpha, fractions per layer, ``calibration_reached``.
    """
    layers = linear_layers(model)
    if not mask_output_layer and len(layers) > 1:
        layers = layers[:-1]
    # activity of every Linear: a hidden layer's output gate is read at the next layer's input
    act = activity or collect_edge_activity(model, loaders_by_label, layers=linear_layers(model))
    masks: dict[str, SubnetworkMask] = {}
    prev: dict[str, float] | None = None  # warm_start: the last label's fractions
    for label in act.labels:
        loader = loaders_by_label[label]
        target = float(target_retention_ratio) * float(eval_fn(model, loader))
        gates = edge_gates(act, label, clusters_by_layer=clusters_by_layer, gate=gate, alpha=alpha)
        rank = {lid: s for lid, s in edge_scores(model, act, gates).items() if lid in layers}
        cand = None
        if candidates == "subnet":
            sub = subnet_candidates(act, label, clusters_by_layer, tau=tau)
            cand = {lid: sub[lid].to(rank[lid].device) for lid in layers}
        mask, frac, reached = calibrate_edge_mask(
            model, rank, loader, eval_fn, target, name=f"{name}:{label}", candidates=cand, passes=passes,
            start=prev if warm_start else None,
        )
        fallback = False
        if cand is not None and not reached:
            spent = int(mask.metadata["calibration_evals"])
            mask, frac, reached = calibrate_edge_mask(
                model, rank, loader, eval_fn, target, name=f"{name}:{label}", passes=passes
            )
            mask.metadata["calibration_evals"] = spent + int(mask.metadata["calibration_evals"])
            fallback = True
        mask.metadata.update({
            "readout": "edge",
            "edge_gate": gate,
            "edge_alpha": float(alpha) if gate == "hybrid" else 0.0,
            "edge_candidates": candidates,
            "edge_fractions": {k: float(v) for k, v in frac.items()},
            "calibration_reached": bool(reached),
            "calibrated_target_retention_ratio": float(target_retention_ratio),
        })
        if reached:
            prev = dict(frac)
        if candidates == "subnet":
            mask.metadata["subnet_tau"] = float(tau)
            mask.metadata["subnet_fallback"] = fallback
            if cand is not None:
                mask.metadata["subnet_candidate_frac"] = float(
                    sum(int(c.sum()) for c in cand.values()) / max(1, sum(c.numel() for c in cand.values()))
                )
        masks[label] = SubnetworkMask(
            name=mask.name, granularity="weight",
            masks={lid: m.cpu() for lid, m in mask.masks.items()}, metadata=mask.metadata,
        )
    return masks


def prune_mask_to_retention(
    model: nn.Module,
    mask: SubnetworkMask,
    loader: Iterable[Any],
    eval_fn: EvalFn,
    target_retention_ratio: float,
    *,
    passes: int = 2,
    name: str | None = None,
) -> SubnetworkMask:
    """A scored weight mask (e.g. a baseline's, ``mask.scores``) pruned by its scores to the
    sparsest per-layer top fractions of its own kept weights that keep retained accuracy >=
    ratio x the model's accuracy. A mask with no scores, or one that already misses the target,
    is returned as is (metadata ``retention_pruned`` False)."""
    target = float(target_retention_ratio) * float(eval_fn(model, loader))
    wm = mask.to_weight_mask(model)
    meta = {**wm.metadata, "calibrated_target_retention_ratio": float(target_retention_ratio)}
    scores = wm.scores or {}
    layers = [lid for lid in wm.masks if lid in scores and scores[lid].shape == wm.masks[lid].shape]
    if not layers:
        return SubnetworkMask(name=wm.name, granularity="weight", masks=dict(wm.masks),
                              metadata={**meta, "retention_pruned": False})
    dev = next(model.parameters()).device
    rank = {lid: scores[lid].detach().float().to(dev) for lid in layers}
    cand = {lid: wm.masks[lid].to(dev) for lid in layers}
    pruned, frac, reached = calibrate_edge_mask(
        model, rank, loader, eval_fn, target, name=name or wm.name, candidates=cand, passes=passes
    )
    if not reached:
        return SubnetworkMask(name=wm.name, granularity="weight", masks=dict(wm.masks),
                              metadata={**meta, "retention_pruned": False})
    masks = dict(wm.masks)
    masks.update({lid: m.cpu() for lid, m in pruned.masks.items()})
    return SubnetworkMask(
        name=name or wm.name, granularity="weight", masks=masks,
        metadata={**meta, "retention_pruned": True, "edge_fractions": {k: float(v) for k, v in frac.items()}},
    )


def grow_mask_to_retention(
    model: nn.Module,
    mask: SubnetworkMask,
    grow_scores: Mapping[str, torch.Tensor],
    loader: Iterable[Any],
    eval_fn: EvalFn,
    target_retention_ratio: float,
    *,
    fractions: Sequence[float] = FRACTIONS,
    passes: int = 2,
    name: str | None = None,
) -> SubnetworkMask:
    """The counterpart of :func:`prune_mask_to_retention` for a mask that misses the target:
    each layer gets back the top fraction of its excluded weights by ``grow_scores`` (e.g.
    |w_ij| E|a_i|), as few as keep retained accuracy >= ratio x the model's accuracy.

    One shared fraction first (binary search on ``fractions``, retention taken as monotone), then
    ``passes`` rounds lowering each layer's fraction alone (down to 0), largest layer first: the
    weights go back only where they are needed. A mask that already reaches the target is returned
    as is (metadata ``retention_grown`` 0.0).

    Scores of the result rank every original weight above every added one (each group keeps its
    own order), so a later :func:`prune_mask_to_retention` drops the added weights first.
    Metadata: ``retention_grown`` (share of the excluded weights added back; 1.0 when even every
    weight misses), ``retention_grow_fractions`` (per layer), ``retention_grow_reached``."""
    target = float(target_retention_ratio) * float(eval_fn(model, loader))
    wm = mask.to_weight_mask(model)
    dev = next(model.parameters()).device
    base = {lid: m.to(dev).bool() for lid, m in wm.masks.items()}
    grow = {lid: grow_scores[lid].detach().float().to(dev) for lid in base
            if lid in grow_scores and grow_scores[lid].shape == base[lid].shape and bool((~base[lid]).any())}

    def build(fr: Mapping[str, float]) -> dict[str, torch.Tensor]:
        return {lid: (m | _top(grow[lid], fr[lid], ~m)) if lid in grow and fr.get(lid, 0.0) > 0 else m
                for lid, m in base.items()}

    def ok(fr: Mapping[str, float]) -> bool:
        with MaskApplier(model, SubnetworkMask(name=name or wm.name, granularity="weight", masks=build(fr)),
                         mode="retain"):
            return float(eval_fn(model, loader)) >= target

    meta = {**wm.metadata, "calibrated_target_retention_ratio": float(target_retention_ratio)}
    if not grow or ok(dict.fromkeys(grow, 0.0)):
        return SubnetworkMask(name=name or wm.name, granularity="weight", masks=dict(wm.masks),
                              scores=dict(wm.scores) if wm.scores else None,
                              metadata={**meta, "retention_grown": 0.0, "retention_grow_fractions": {},
                                        "retention_grow_reached": True})
    grid = sorted({float(f) for f in fractions if f > 0} | {1.0})
    reached = ok(dict.fromkeys(grow, 1.0))
    frac = dict.fromkeys(grow, 1.0)
    if reached:
        lo, hi = 0, len(grid) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if ok(dict.fromkeys(grow, grid[mid])):
                hi = mid
            else:
                lo = mid + 1
        frac = dict.fromkeys(grow, grid[hi])
        for _ in range(max(0, int(passes))):
            for lid in sorted(grow, key=lambda k: -int((~base[k]).sum())):
                sub = [0.0] + [f for f in grid if f <= frac[lid]]
                lo, hi = 0, len(sub) - 1  # sub[hi] = the current fraction, which passes
                while lo < hi:
                    mid = (lo + hi) // 2
                    if ok({**frac, lid: sub[mid]}):
                        hi = mid
                    else:
                        lo = mid + 1
                frac[lid] = sub[hi]
    masks = build(frac)
    excl = sum(int((~base[lid]).sum()) for lid in grow)
    added = sum(int((masks[lid] & ~base[lid]).sum()) for lid in grow)
    scores = {}
    for lid, m in masks.items():
        g = grow.get(lid, torch.zeros_like(m, dtype=torch.float32))
        s0 = wm.scores.get(lid) if wm.scores else None
        s0 = s0.detach().float().to(dev) if s0 is not None and s0.shape == m.shape else torch.ones_like(g)
        off = float(g.max()) + 1.0 - float(s0[base[lid]].min()) if bool(base[lid].any()) else 0.0
        scores[lid] = torch.where(base[lid], s0 + off, g).cpu()
    return SubnetworkMask(
        name=name or wm.name, granularity="weight", masks={k: v.cpu() for k, v in masks.items()},
        scores=scores,
        metadata={**meta, "retention_grown": added / excl if excl else 0.0,
                  "retention_grow_fractions": {k: float(v) for k, v in frac.items()},
                  "retention_grow_reached": bool(reached)},
    )


def removal_report(mask: SubnetworkMask, model: nn.Module) -> dict[str, Any]:
    """What a mask removes, per masked layer and overall: weights, output units with no kept
    weight (unit removed), input columns with no kept weight. Unit masks are broadcast first."""
    wm = mask.to_weight_mask(model)
    layers: dict[str, dict[str, float]] = {}
    tot_w = kept_w = tot_u = kept_u = 0
    for lid, m in wm.masks.items():
        mm = m.reshape(m.shape[0], -1).bool()
        rows = mm.any(1)
        cols = mm.any(0)
        layers[lid] = {
            "weights": int(mm.numel()),
            "weights_removed": int(mm.numel() - int(mm.sum())),
            "weights_removed_frac": 1.0 - float(mm.float().mean()),
            "units": int(mm.shape[0]),
            "units_removed": int(mm.shape[0] - int(rows.sum())),
            "units_removed_frac": 1.0 - float(rows.float().mean()),
            "inputs_removed": int(mm.shape[1] - int(cols.sum())),
        }
        tot_w += int(mm.numel())
        kept_w += int(mm.sum())
        tot_u += int(mm.shape[0])
        kept_u += int(rows.sum())
    return {
        "layers": layers,
        "weights_removed_frac": 1.0 - kept_w / tot_w if tot_w else 0.0,
        "units_removed_frac": 1.0 - kept_u / tot_u if tot_u else 0.0,
    }


__all__ = [
    "FRACTIONS",
    "EdgeActivity",
    "EdgeGate",
    "calibrate_edge_mask",
    "cluster_mean",
    "collect_edge_activity",
    "edge_gates",
    "edge_readout",
    "edge_scores",
    "linear_layers",
    "grow_mask_to_retention",
    "prune_mask_to_retention",
    "removal_report",
    "subnet_candidates",
]
