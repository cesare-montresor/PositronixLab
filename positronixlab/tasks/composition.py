"""Composition readout: subnetworks as compositions of modules, over a layered partition.

A partition gives every masked layer's units (``Linear`` outputs, conv output channels) a module;
the raw input is one module and the output layer one module per logit. A *hop* is the weight block
between a module of one layer and a module of the next. A label's subnetwork is a set of hops,
ranked by how much the label uses the modules at both ends, the top fraction per layer calibrated
to the retention target (``calibrate_edge_mask``), then optionally pruned inside the kept hops by
the edge score ``|w_ij| E_label|x_j|`` (``fine``).

Ranks: ``block`` = lift(source module) x lift(target module), each layer's own module lift
(active rate on the label's samples over the mean rate over labels; module active on a sample when
its mean activity is >= its mean over the samples); ``trace`` = the output modules' lift pushed
down the layers by flow share (the hierarchy below the outputs, no lower-layer lift).

Partitions (``build_partition``), all from activations or weights, never from the raw inputs:

- ``atlas``: the given clusters (noise units: their own module); ``shuffled``: the same sizes,
  units permuted (control);
- ``hier``: bottom-up hierarchy: layer 0 = spectral co-clustering of ``|W0|`` (weights only),
  every higher layer groups its units by where their input flow comes from over the modules just
  below (Hellinger k-means of ``P[u, s] = sum_{j in s} |W_uj| E|x_j|``);
  ``hier_atlas``: the same above the Atlas clusters of layer 0;
- ``comb`` / ``comb_w``: bottom-up by combinations: each layer's units grouped by p(code | unit
  active), the codes = recurring patterns of active modules in the layer below (layer 0: Atlas /
  ``|W0|`` co-clustering);
- ``flow``: cross-layer flow components (NMF of the per-sample unit throughput over all hidden
  layers), each unit in the component it carries most;
- ``route_atlas`` / ``route_hier``: the partition refined by swapping units between modules (sizes
  fixed) to maximise the Rényi-2 routing information ``I2(sample; hop) = H2(mean_b p_b) -
  mean_b H2(p_b)`` on the input side, ``p_b`` = sample b's flow over the hops: each sample through
  few hops, different samples through different hops;
- ``conc_atlas``: the Atlas clusters refined by the same swaps to raise the hop-flow concentration
  (per sample, ``sum F^2 / (sum F)^2`` over the hops) on both sides of every hidden layer: where a
  module's input comes from and where its output goes. Best and most robust partition of the
  partitions study (16 FC models, fine readout: Lepori score 0.84 mean / 0.72 worst vs Atlas 0.80 /
  0.59).

Calibration can start each label from the fractions found for the most similar label already
calibrated (cosine of their lift profiles; ``warm_start``), about 3x fewer evaluations.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

from positronixlab.tasks.edge_masks import (
    EvalFn,
    calibrate_edge_mask,
    prune_mask_to_retention,
)
from positronixlab.tasks.masks import SubnetworkMask
from positronixlab.utils.layers import unpack_batch

PartitionKind = Literal["atlas", "shuffled", "hier", "hier_atlas", "route_atlas", "route_hier", "conc_atlas", "comb", "comb_w", "flow"]
PARTITIONS: tuple[str, ...] = ("atlas", "shuffled", "hier", "hier_atlas", "route_atlas", "route_hier", "conc_atlas", "comb", "comb_w", "flow")
CHUNK = 128


def masked_layers(model: nn.Module) -> list[str]:
    """``Linear`` and ``Conv2d`` layers in forward-definition order (the last = output layer)."""
    return [n for n, m in model.named_modules() if isinstance(m, (nn.Linear, nn.Conv2d))]


@dataclass
class LayerIO:
    """Per masked layer: inputs ``X`` (samples x input units; conv: channel means of ``|x|``),
    outputs ``Y`` (the next layer's input; ``|logits|`` for the last), unit-to-unit ``|W|``
    (conv: L1 over the kernel), the weight shapes, and each sample's label index."""

    layers: list[str]
    labels: list[str]
    X: list[torch.Tensor]
    Y: list[torch.Tensor]
    W: list[torch.Tensor]
    shapes: list[torch.Size]
    label_of: torch.Tensor


@torch.no_grad()
def collect_layer_io(model: nn.Module, loaders_by_label: Mapping[str, Iterable[Any]], *,
                     max_per_label: int = 2048) -> LayerIO:
    layers = masked_layers(model)
    mods = dict(model.named_modules())
    xs: dict[str, list[torch.Tensor]] = {n: [] for n in layers}
    zs: list[torch.Tensor] = []

    def hook(n: str) -> Callable[..., None]:
        def fn(_m: nn.Module, inp: tuple[Any, ...], out: torch.Tensor) -> None:
            x = inp[0].detach().float()
            xs[n].append(x.abs().mean((2, 3)) if x.dim() == 4 else x.reshape(x.shape[0], -1))
            if n == layers[-1]:
                zs.append(out.detach().float().reshape(out.shape[0], -1).abs())
        return fn

    hs = [mods[n].register_forward_hook(hook(n)) for n in layers]
    ids: list[torch.Tensor] = []
    labels = list(loaders_by_label)
    try:
        for j, label in enumerate(labels):
            seen = 0
            for batch in loaders_by_label[label]:
                x = unpack_batch(batch)[0]
                x = x[: max_per_label - seen]
                model(x)
                ids.append(torch.full((x.shape[0],), j, dtype=torch.long))
                seen += x.shape[0]
                if seen >= max_per_label:
                    break
    finally:
        for h in hs:
            h.remove()
    X = [torch.cat(xs[n]) for n in layers]
    Y = [X[k + 1] for k in range(len(layers) - 1)] + [torch.cat(zs)]
    Ws = [mods[n].weight.detach().float() for n in layers]  # type: ignore[union-attr]
    W = [(w.abs().flatten(2).sum(2) if w.dim() > 2 else w.abs()) for w in Ws]
    return LayerIO(layers, labels, X, Y, W, [w.shape for w in Ws], torch.cat(ids).to(X[0].device))


# ---------------------------------------------------------------- partitions


def dense_modules(labels: torch.Tensor) -> torch.Tensor:
    """Module ids 0..k-1; every noise unit (-1) its own module."""
    lab = labels.clone().long()
    nxt = int(lab.max()) + 1 if (lab >= 0).any() else 0
    noise = torch.nonzero(lab < 0).flatten()
    lab[noise] = torch.arange(nxt, nxt + noise.numel(), device=lab.device)
    return torch.unique(lab, return_inverse=True)[1]


def onehot(lab: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.one_hot(lab, int(lab.max()) + 1).float()


def cocluster_rows(B: torch.Tensor, k: int, seed: int) -> torch.Tensor:
    """Row labels of spectral co-clustering (Dhillon 2001) of the non-negative matrix ``B``."""
    from sklearn.cluster import SpectralCoclustering

    k = max(2, min(k, min(B.shape) - 1))
    m = B.detach().cpu().double().numpy() + 1e-9
    return torch.as_tensor(SpectralCoclustering(n_clusters=k, random_state=seed).fit(m).row_labels_).long()


def hierarchy_partition(io: LayerIO, first: torch.Tensor, ks: Sequence[int], seed: int) -> list[torch.Tensor]:
    """Hidden layers bottom-up: layer 0 = ``first``, each higher layer by its input-flow profile
    over the modules below (Hellinger k-means, ``ks[l]`` modules)."""
    from sklearn.cluster import KMeans

    labs = [first.to(io.X[0].device)]
    for li in range(1, len(ks)):
        P = io.W[li] * io.X[li].abs().mean(0)[None, :] @ onehot(labs[-1])
        P = (P / P.sum(1, keepdim=True).clamp_min(1e-12)).sqrt().cpu().double().numpy()
        k = max(2, min(int(ks[li]), len(np.unique(P.round(6), axis=0))))
        km = KMeans(k, n_init=4, random_state=seed).fit_predict(P)  # type: ignore[arg-type]
        labs.append(torch.as_tensor(km).long().to(labs[0].device))
    return [dense_modules(lb) for lb in labs]


def route_information(chunks: Iterable[torch.Tensor], S: torch.Tensor, *,
                      gains: bool = False) -> tuple[float, torch.Tensor | None]:
    """Rényi-2 routing information ``I2(sample; hop)`` of a layer's units grouped by ``S``
    (units x modules), from the per-sample flows ``f[b, u, s]`` (unit u, source module s) given in
    sample chunks; with ``gains``, the exact change for moving unit u to module c (units x
    modules)."""
    n, log_s2 = 0, 0.0
    g_ps: torch.Tensor | None = None
    fbar: torch.Tensor | None = None
    keep = 1.0 - S
    for f in chunks:
        F = torch.einsum("bus,ut->bst", f, S)
        T2 = F.sum((1, 2)).clamp_min(1e-12).pow(2)
        s2 = F.pow(2).sum((1, 2)) / T2
        log_s2 += float(torch.log(s2.clamp_min(1e-30)).sum())
        n += f.shape[0]
        fb = (f / T2.sqrt()[:, None, None]).sum(0)
        fbar = fb if fbar is None else fbar + fb
        if gains:
            cross = torch.einsum("bus,bst->but", f, F)
            own = (cross * S[None]).sum(2, keepdim=True)
            g = (2.0 * (cross - own) + 2.0 * f.pow(2).sum(2, keepdim=True)) * keep[None] / T2[:, None, None]
            gp = torch.log1p((g / s2[:, None, None]).clamp_min(-1 + 1e-9)).sum(0)
            g_ps = gp if g_ps is None else g_ps + gp
    if fbar is None:
        raise ValueError("route_information needs at least one chunk")
    fbar = fbar / n
    P = fbar.T @ S
    sbar = P.pow(2).sum().clamp_min(1e-30)
    value = float(-torch.log(sbar)) + log_s2 / n
    if not gains or g_ps is None:
        return value, None
    crossb = fbar @ P
    ownb = (crossb * S).sum(1, keepdim=True)
    gb = (2.0 * (crossb - ownb) + 2.0 * fbar.pow(2).sum(1, keepdim=True)) * keep
    return value, g_ps / n - torch.log1p((gb / sbar).clamp_min(-1 + 1e-9))


def _in_chunks(io: LayerIO, li: int, lower: torch.Tensor, idx: torch.Tensor) -> Iterator[torch.Tensor]:
    S_in = onehot(lower)
    for a in range(0, idx.numel(), CHUNK):
        x = io.X[li][idx[a:a + CHUNK]].abs()
        yield torch.einsum("uj,bj,js->bus", io.W[li], x, S_in)


def hop_concentration(chunks: Iterable[torch.Tensor], S: torch.Tensor, *,
                      gains: bool = False) -> tuple[float, torch.Tensor | None]:
    """Hop-flow concentration of a layer's units grouped by ``S`` (units x modules): the mean over
    samples of ``sum F_b^2 / (sum F_b)^2`` (inverse participation: high when few hops carry the
    sample's flow), ``F_b[s, t] = sum_{u in t} f[b, u, s]``, from the per-sample flows ``f[b, u, s]``
    (unit u, other-side module s) given in sample chunks; with ``gains``, the exact change for
    moving unit u to module c (units x modules: sum F^2 changes by 2 f_u . (F_c - F_a) + 2 |f_u|^2,
    the total stays)."""
    n, total = 0, 0.0
    g_sum: torch.Tensor | None = None
    keep = 1.0 - S
    for f in chunks:
        F = torch.einsum("bus,ut->bst", f, S)
        T2 = F.sum((1, 2)).clamp_min(1e-12).pow(2)
        total += float((F.pow(2).sum((1, 2)) / T2).sum())
        n += f.shape[0]
        if gains:
            cross = torch.einsum("bus,bst->but", f, F)
            own = (cross * S[None]).sum(2, keepdim=True)
            g = ((2.0 * (cross - own) + 2.0 * f.pow(2).sum(2, keepdim=True)) * keep[None] / T2[:, None, None]).sum(0)
            g_sum = g if g_sum is None else g_sum + g
    if n == 0:
        raise ValueError("hop_concentration needs at least one chunk")
    return total / n, (g_sum / n if g_sum is not None else None)


def _out_chunks(io: LayerIO, li: int, upper: torch.Tensor, idx: torch.Tensor) -> Iterator[torch.Tensor]:
    """f[b, u, t] = |y_bu| sum_{i in t} |W_next[i, u]|: where unit u's output goes, by module t above."""
    WS = io.W[li + 1].T @ onehot(upper)
    for a in range(0, idx.numel(), CHUNK):
        yield io.Y[li][idx[a:a + CHUNK]].abs()[:, :, None] * WS[None]


def _refine_by_swaps(labs: list[torch.Tensor], layers: Sequence[int],
                     objective: Callable[[int, torch.Tensor, bool], tuple[float, torch.Tensor | None]], *,
                     sweeps: int, rounds: int, frac: float) -> dict[str, float]:
    """Size-preserving swaps on ``labs[li]`` for ``li`` in ``layers`` (left to right, ``sweeps``
    times) raising ``objective(li, labels, gains)``. Each round applies the best disjoint swaps
    (gain u: a -> c plus v: c -> a), kept only if the exact objective rose (else half as many).
    ``labs`` is updated in place (so later layers see the refined ones); returns the objective per
    layer before / after."""
    hist: dict[str, float] = {}
    for _ in range(sweeps):
        for li in layers:
            lab = labs[li]
            if int(lab.max()) < 1:
                continue
            cur = objective(li, lab, False)[0]
            hist.setdefault(f"layer{li}_start", cur)
            n_swaps = max(1, int(frac * lab.numel()))
            for _ in range(rounds):
                g = objective(li, lab, True)[1]
                if g is None:
                    break
                g, lc = g.cpu(), lab.cpu()
                best_c = g.argmax(1)
                cand: list[tuple[float, int, int]] = []
                for u in torch.argsort(g.max(1).values, descending=True).tolist():
                    a, c = int(lc[u]), int(best_c[u])
                    if g[u, c] <= 0:
                        break
                    vs = torch.nonzero(lc == c).flatten()
                    if not vs.numel():
                        continue
                    v = int(vs[g[vs, a].argmax()])
                    gain = float(g[u, c] + g[v, a])
                    if gain > 0:
                        cand.append((gain, u, v))
                    if len(cand) >= 4 * n_swaps:
                        break
                if not cand:
                    break
                cand.sort(reverse=True)
                new, used, k = lc.clone(), set(), 0
                for _, u, v in cand:
                    if u in used or v in used:
                        continue
                    new[u], new[v] = lc[v].item(), lc[u].item()
                    used |= {u, v}
                    k += 1
                    if k >= n_swaps:
                        break
                new = new.to(lab.device)
                val = objective(li, new, False)[0]
                if val > cur:
                    lab, cur = new, val
                    labs[li] = lab
                elif n_swaps > 1:
                    n_swaps //= 2
                else:
                    break
            hist[f"layer{li}_end"] = cur
    return hist


def _sample_idx(io: LayerIO, n_samples: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randperm(io.X[0].shape[0], generator=gen)[:n_samples].to(io.X[0].device)


def refine_routes(io: LayerIO, labels: Sequence[torch.Tensor], *, sweeps: int = 2, rounds: int = 30,
                  frac: float = 0.05, n_samples: int = 2048, seed: int = 0) -> tuple[list[torch.Tensor], dict[str, float]]:
    """Hidden layers 1.. (layer 0 reads the raw inputs: left as is) refined by size-preserving
    swaps raising the routing information on their input side. Returns the partition and the
    information per layer before / after."""
    idx = _sample_idx(io, n_samples, seed)
    labs = [lb.clone() for lb in labels]

    def objective(li: int, lab: torch.Tensor, gains: bool) -> tuple[float, torch.Tensor | None]:
        return route_information(_in_chunks(io, li, labs[li - 1], idx), onehot(lab), gains=gains)

    hist = _refine_by_swaps(labs, range(1, len(labs)), objective, sweeps=sweeps, rounds=rounds, frac=frac)
    return labs, hist


def refine_concentration(io: LayerIO, labels: Sequence[torch.Tensor], *, side: str = "both",
                         sweeps: int = 2, rounds: int = 30, frac: float = 0.05, n_samples: int = 2048,
                         seed: int = 0) -> tuple[list[torch.Tensor], dict[str, float]]:
    """Hidden layers refined by size-preserving swaps raising the hop-flow concentration on the
    input side (where a module's input comes from, by module below; not on layer 0, whose inputs
    are the raw data), the output side (where its output goes, by module above; the output layer
    = one module per logit) or both (the sum). ``labels`` = the hidden layers only."""
    if side not in ("in", "out", "both"):
        raise ValueError(f"side must be 'in', 'out' or 'both', got {side!r}")
    idx = _sample_idx(io, n_samples, seed)
    labs = [lb.clone() for lb in labels]
    out_mods = torch.arange(io.W[-1].shape[0], device=labs[0].device)

    def objective(li: int, lab: torch.Tensor, gains: bool) -> tuple[float, torch.Tensor | None]:
        S = onehot(lab)
        value, grad = 0.0, None
        parts: list[Iterator[torch.Tensor]] = []
        if side in ("in", "both") and li > 0:
            parts.append(_in_chunks(io, li, labs[li - 1], idx))
        if side in ("out", "both"):
            parts.append(_out_chunks(io, li, labs[li + 1] if li + 1 < len(labs) else out_mods, idx))
        for chunks in parts:
            v, g = hop_concentration(chunks, S, gains=gains)
            value += v
            if g is not None:
                grad = g if grad is None else grad + g
        return value, grad

    hist = _refine_by_swaps(labs, range(len(labs)), objective, sweeps=sweeps, rounds=rounds, frac=frac)
    return labs, hist


def _kmeans_rows(P: torch.Tensor, k: int, seed: int) -> torch.Tensor:
    from sklearn.cluster import KMeans

    arr = P.detach().cpu().double().numpy()
    k = max(2, min(int(k), len(np.unique(arr.round(6), axis=0))))
    return torch.as_tensor(KMeans(k, n_init=4, random_state=seed).fit_predict(arr)).long().to(P.device)  # type: ignore[arg-type]


def combination_partition(io: LayerIO, first: torch.Tensor, ks: Sequence[int], seed: int, *,
                          n_codes: int = 64) -> list[torch.Tensor]:
    """Bottom-up: layer 0 = ``first``; each higher layer groups its units by *which combinations*
    of the lower modules make them fire. The lower layer's per-sample active-module patterns
    (module mean >= its mean) are compressed into ``n_codes`` codes (k-means); a unit's profile is
    p(code | unit active); units with alike profiles (Hellinger k-means, ``ks[l]`` modules) form a
    module, whose patterns are the next layer's vocabulary."""
    labs = [first.to(io.X[0].device)]
    for li in range(1, len(ks)):
        S = onehot(labs[-1])
        m = (io.Y[li - 1] @ S) / S.sum(0).clamp_min(1)
        A = (m >= m.mean(0, keepdim=True)).float()
        code = _kmeans_rows(A, n_codes, seed)
        C = onehot(code)
        y = io.Y[li]
        U = (y >= y.mean(0, keepdim=True)).float()  # samples x units
        P = (U.T @ C) / U.sum(0)[:, None].clamp_min(1)
        labs.append(_kmeans_rows(P.sqrt(), ks[li], seed))
    return [dense_modules(lb) for lb in labs]


def flow_components(io: LayerIO, k: int, seed: int, *, n_samples: int = 4096) -> tuple[list[torch.Tensor], dict[str, float]]:
    """Cross-layer flow components: the per-sample throughput of every hidden unit (its activity
    x its outgoing weight mass, each layer scaled to sum 1 per sample, so layers weigh alike),
    samples x all hidden units, factorised by NMF into ``k`` components; a unit's module = the
    component it carries most. A component is a flow pattern recurring across samples through all
    layers (a model-level subnetwork). Returns the hidden layers' labels and the NMF fit."""
    from sklearn.decomposition import NMF

    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(io.X[0].shape[0], generator=gen)[:n_samples].to(io.X[0].device)
    blocks, sizes = [], []
    for li in range(len(io.layers) - 1):
        t = io.Y[li][idx].abs() * io.W[li + 1].sum(0)[None, :]
        blocks.append(t / t.sum(1, keepdim=True).clamp_min(1e-12))
        sizes.append(t.shape[1])
    T = torch.cat(blocks, 1).cpu().double().numpy()
    k = max(2, min(int(k), min(T.shape) - 1))
    nmf = NMF(n_components=k, init="nndsvda", max_iter=400, random_state=seed)  # type: ignore[arg-type]
    Wn = nmf.fit_transform(T)
    H = torch.as_tensor(nmf.components_, dtype=torch.float32)  # k x units
    err = float(nmf.reconstruction_err_) / max(float(np.linalg.norm(T)), 1e-12)
    labs, off = [], 0
    for n in sizes:
        labs.append(dense_modules(H[:, off:off + n].argmax(0).to(io.X[0].device)))
        off += n
    return labs, {"flow_k": float(k), "flow_rel_error": err, "flow_mean_usage": float(Wn.mean())}


def build_partition(io: LayerIO, clusters: Mapping[str, torch.Tensor], kind: str, *, seed: int = 0,
                    refine: Mapping[str, Any] | None = None) -> list[torch.Tensor]:
    """The partition ``kind`` (see the module doc) of every masked layer; ``clusters`` = the
    Atlas cluster ids per layer (-1 = noise), which also set every layer's module count."""
    dev = io.X[0].device
    hidden = io.layers[:-1]
    atlas = [dense_modules(clusters[n].to(dev)) for n in hidden]
    out = [torch.arange(io.W[-1].shape[0], device=dev)]
    ks = [int(lb.max()) + 1 for lb in atlas]
    gen = torch.Generator().manual_seed(seed)
    if kind == "atlas":
        labs = atlas
    elif kind == "shuffled":
        labs = [lb[torch.randperm(lb.numel(), generator=gen).to(dev)] for lb in atlas]
    elif kind in ("hier", "route_hier"):
        labs = hierarchy_partition(io, cocluster_rows(io.W[0], ks[0], seed), ks, seed)
    elif kind in ("hier_atlas", "route_atlas", "conc_atlas"):
        labs = atlas if kind != "hier_atlas" else hierarchy_partition(io, atlas[0], ks, seed)
    elif kind == "comb":
        labs = combination_partition(io, atlas[0], ks, seed)
    elif kind == "comb_w":
        labs = combination_partition(io, cocluster_rows(io.W[0], ks[0], seed), ks, seed)
    elif kind == "flow":  # as many components as the largest Atlas layer has clusters (noise aside)
        k = max(2, max(int(clusters[n].max()) + 1 for n in hidden))
        labs = flow_components(io, k, seed)[0]
    else:
        raise ValueError(f"unknown partition {kind!r}")
    if kind.startswith("route_"):
        labs = refine_routes(io, labs, seed=seed, **dict(refine or {}))[0]
    elif kind == "conc_atlas":
        labs = refine_concentration(io, labs, seed=seed, **dict(refine or {}))[0]
    return list(labs) + out


# ---------------------------------------------------------------- compositions


def _full(r: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    return r.reshape(*r.shape, *([1] * (len(shape) - 2))).expand(shape).contiguous() if len(shape) > 2 else r


def _module_lifts(io: LayerIO, partition: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Per layer: (modules, labels) lift = active rate on the label / mean rate over labels."""
    out = []
    n_lab = len(io.labels)
    for y, lab in zip(io.Y, partition, strict=True):
        S = onehot(lab)
        m = (y @ S) / S.sum(0).clamp_min(1)
        act = (m >= m.mean(0, keepdim=True)).float()
        rate = torch.stack([act[io.label_of == j].mean(0) for j in range(n_lab)], 1)
        out.append(rate / rate.mean(1, keepdim=True).clamp_min(1e-6))
    return out


def _trace(io: LayerIO, Sin: list[torch.Tensor], Sout: list[torch.Tensor], top: torch.Tensor,
           sel: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    L = len(io.layers)
    s_out: list[torch.Tensor] = [torch.empty(0)] * L
    s_in: list[torch.Tensor] = [torch.empty(0)] * L
    s_out[-1] = top / top.max().clamp_min(1e-12)
    for li in range(L - 1, -1, -1):
        F = Sout[li].T @ (io.W[li] * io.X[li][sel].abs().mean(0)[None, :]) @ Sin[li]
        v = s_out[li] @ (F / F.sum(1, keepdim=True).clamp_min(1e-12))
        s_in[li] = v / v.max().clamp_min(1e-12)
        if li:
            s_out[li - 1] = s_in[li]
    s_in[0] = torch.ones_like(s_in[0])
    return s_in, s_out


def composition_masks(
    model: nn.Module,
    io: LayerIO,
    partition: Sequence[torch.Tensor],
    loaders_by_label: Mapping[str, Iterable[Any]],
    eval_fn: EvalFn,
    *,
    target_retention_ratio: float,
    rank: Literal["block", "trace"] = "block",
    fine: bool = True,
    warm_start: bool = True,
    passes: int = 2,
    name: str = "comp",
) -> dict[str, SubnetworkMask]:
    """One weight mask per label (every masked layer, the output layer included): the hops
    ranked by ``rank``, the top fraction per layer calibrated so the label keeps
    ``target_retention_ratio`` of the full model's accuracy on its loader, then (``fine``) pruned
    inside the kept hops by ``|w| E_label|x|`` to the same target. Metadata: ``edge_fractions``,
    ``calibration_reached``, ``calibration_evals`` (``warm_start``: from the most similar label
    calibrated so far, ``start_similarity``)."""
    dev = io.X[0].device
    Sout = [onehot(lb) for lb in partition]
    Sin = [torch.ones(io.W[0].shape[1], 1, device=dev)] + Sout[:-1]
    lifts = _module_lifts(io, partition)
    done: list[tuple[torch.Tensor, dict[str, float]]] = []
    masks: dict[str, SubnetworkMask] = {}
    mods = dict(model.named_modules())
    for j, label in enumerate(io.labels):
        loader = loaders_by_label[label]
        target = float(target_retention_ratio) * float(eval_fn(model, loader))
        sel = io.label_of == j
        L_out = [lf[:, j] for lf in lifts]
        if rank == "trace":
            L_in, L_out = _trace(io, Sin, Sout, L_out[-1], sel)
        else:
            L_in = [torch.ones(1, device=dev)] + L_out[:-1]
        ranks = {n: _full((so @ lo)[:, None] * (si @ li_)[None, :], shp)
                 for n, si, so, li_, lo, shp in zip(io.layers, Sin, Sout, L_in, L_out, io.shapes, strict=True)}
        vec = torch.cat(L_out)
        start, sim = None, None
        if warm_start and done:
            sims = [float(torch.nn.functional.cosine_similarity(vec, v, dim=0)) for v, _ in done]
            k = int(np.argmax(sims))
            start, sim = done[k][1], sims[k]
        m, frac, reached = calibrate_edge_mask(model, ranks, loader, eval_fn, target, name=f"{name}:{label}",
                                               passes=passes, start=start)
        evals = int(m.metadata.get("calibration_evals", 0))
        if fine and reached:
            scores = {}
            for n, shp in zip(io.layers, io.shapes, strict=True):
                w = mods[n].weight.detach().float().abs()  # type: ignore[union-attr]
                x = io.X[io.layers.index(n)][sel].abs().mean(0)
                scores[n] = w * x.reshape(1, -1, *([1] * (len(shp) - 2)))
            m = prune_mask_to_retention(model, SubnetworkMask(name=f"{name}:{label}", granularity="weight",
                                                              masks=m.masks, scores=scores),
                                        loader, eval_fn, float(target_retention_ratio), name=f"{name}:{label}")
        m.metadata.update({
            "readout": "composition", "composition_rank": rank, "composition_fine": bool(fine),
            "edge_fractions": {k: float(v) for k, v in frac.items()}, "calibration_reached": bool(reached),
            "calibration_evals": evals, "calibrated_target_retention_ratio": float(target_retention_ratio),
            "start_similarity": sim,
        })
        masks[label] = m
        done.append((vec, frac))
    return masks
