"""Standard test battery for module / grouping / clustering results on FC models.

Any grouping (Atlas clusters, partitions, co-clusters, edge-space primitives, ...) is turned into
one :class:`Grouping` (unit or weight labels, ``-1`` = in no group) and goes through the same seven
tests, each with one fixed null, defaults and output keys:

1. :func:`eval_masks` (``masks``): per-label block masks (groups by usage lift, calibrated to the
   retention target), fine weight masks (block pruned by ``|w| E|x|``), scored by
   :class:`ModularityBenchmark` under both policies (``lepori_single`` / ``lepori_split``, never one
   ambiguous key); null = random masks of equal size per layer.
2. :func:`eval_lesions` (``lesions``): zero each group, per-label accuracy drop; selectivity =
   mean drop on the group's own labels (lift >= ``own_lift`` on the fit split) minus the mean drop
   on the others; null = random sets of equal size per layer.
3. :func:`eval_structure` (``structure``): co-activation contrast, hop-flow concentration and
   usage AMI vs groupings shuffled within each layer (output layer fixed); costly tier: mask and
   lesion headlines on a few shuffles.
4. :func:`eval_agreement` (``agreement``): per-layer AMI / ARI with a reference grouping, null =
   permuted reference labels, Fisher-combined p.
5. :func:`eval_stability` (``stability``): AMI between groupings built with other method seeds,
   and mask IoU (``pairwise_mask_stability_iou``).
6. :func:`eval_location` (``location``): per-group size, layers spanned, inputs read, output share,
   usage profile and entropy.
7. :func:`eval_redundancy` (``redundancy``): unused groups, always co-occurring groups (merged
   transitively), usage Jaccard minus its chance level.

Rules shared by every test (decided 2026-12-24):

- Noise (label ``-1``) is in no group, is never drawn by a random control, is ignored by every
  metric and is reported apart (``noise``: count and share per layer).
- Random controls draw, per layer, as many elements as the tested set holds, among the layer's
  alive elements (units with mean |activity| > 0 on fit; weights != 0 reading an active input)
  outside the tested set and outside noise. When the pool is too small the draw is capped and
  the shortfall reported (``null_short``).
- The output layer (last of ``EvalContext.layers``) is never shuffled.
- Masks and own labels are fitted on the fit (val) loaders, everything is scored on test.
- Every null comparison is a :class:`NullStat`: ``z`` and the one-sided empirical
  ``p = (#{null >= value} + 1) / (n + 1)`` (``<=`` for lower-is-better metrics).

:func:`run_battery` runs a chosen subset and returns a JSON-serialisable dict.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

from positronixlab.tasks.benchmarks import (
    BenchmarkReport,
    ModularityBenchmark,
    SubnetworkEvalResult,
    default_eval_accuracy,
    pairwise_mask_stability_iou,
    protocol_metrics,
)
from positronixlab.tasks.edge_masks import (
    EdgeActivity,
    linear_layers,
    prune_mask_to_retention,
    removal_report,
)
from positronixlab.tasks.masks import MaskApplier, SubnetworkMask
from positronixlab.utils.layers import unpack_batch
from positronixlab.utils.utils import to_plain_python

GroupKey = tuple[str | None, int]
"""``(layer, label)``; layer ``None`` for ``scope="model"`` (one group across layers)."""
Scope = Literal["layer", "model"]
EvalFn = Callable[[nn.Module, Iterable[Any]], float]
LesionEval = Callable[[nn.Module, SubnetworkMask, Iterable[Any]], float]
"""Accuracy of ``model`` on a loader with ``mask``'s elements removed (custom lesions, e.g.
per-sample gates). Default: ``MaskApplier(mode="zero_ablate")`` + ``EvalContext.eval_fn``."""

TESTS: tuple[str, ...] = ("masks", "lesions", "structure", "agreement", "stability", "location", "redundancy")
NULLS: dict[str, str] = {
    "masks": "random_equal_size_per_layer(alive, not own, not noise)",
    "lesions": "random_equal_size_per_layer(alive, not own, not noise)",
    "structure": "shuffle_within_layer(labelled elements, output layer fixed)",
    "agreement": "permute_reference(compared units)",
    "stability": "ami_vs_shuffled_seed(sanity)",
    "redundancy": "analytic_chance_jaccard",
}
_EPS = 1e-12


def group_name(g: GroupKey) -> str:
    """JSON key of a group: ``"<layer>:<label>"``, or ``"g<label>"`` for model scope."""
    return f"g{g[1]}" if g[0] is None else f"{g[0]}:{g[1]}"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Grouping:
    """One grouping of a model's units or weights.

    Exactly one of ``unit_labels`` (layer -> ``(out_features,)``, the outputs of that ``Linear``)
    or ``weight_labels`` (layer -> ``(out, in)``) is given; ints >= 0 are groups, ``-1`` is noise.
    ``scope="layer"``: a group is ``(layer, label)``; ``"model"``: the same label in every layer is
    one group. ``sample_usage`` ``(N, G)`` in [0, 1] (columns in :meth:`groups` order) with
    ``sample_labels`` (the label of each row) replaces the activity-derived usage.
    """

    name: str
    scope: Scope = "layer"
    unit_labels: Mapping[str, torch.Tensor] | None = None
    weight_labels: Mapping[str, torch.Tensor] | None = None
    sample_usage: torch.Tensor | None = None
    sample_labels: Sequence[str] | None = None
    method_seed: int | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.unit_labels is None) == (self.weight_labels is None):
            raise ValueError("Grouping needs exactly one of unit_labels / weight_labels")
        if self.scope not in ("layer", "model"):
            raise ValueError(f"scope must be 'layer' or 'model', got {self.scope!r}")
        src = self.unit_labels if self.unit_labels is not None else self.weight_labels
        assert src is not None
        norm = {k: torch.as_tensor(v).detach().long().cpu() for k, v in src.items()}
        object.__setattr__(self, "unit_labels" if self.unit_labels is not None else "weight_labels", norm)
        if self.sample_usage is not None:
            u = torch.as_tensor(self.sample_usage).detach().float().cpu()
            if u.ndim != 2 or u.shape[1] != len(self.groups()):
                raise ValueError(f"sample_usage must be (N, {len(self.groups())}), got {tuple(u.shape)}")
            if self.sample_labels is None or len(self.sample_labels) != u.shape[0]:
                raise ValueError("sample_usage needs one sample_labels entry per row")
            object.__setattr__(self, "sample_usage", u)

    @property
    def granularity(self) -> Literal["unit", "weight"]:
        return "unit" if self.unit_labels is not None else "weight"

    @property
    def labels(self) -> dict[str, torch.Tensor]:
        src = self.unit_labels if self.unit_labels is not None else self.weight_labels
        assert src is not None
        return dict(src)

    def groups(self) -> list[GroupKey]:
        labs = self.labels
        if self.scope == "model":
            ids = sorted({int(v) for t in labs.values() for v in t.unique().tolist() if v >= 0})
            return [(None, i) for i in ids]
        return [(lid, int(v)) for lid, t in labs.items() for v in t.unique().tolist() if v >= 0]

    def elements(self, g: GroupKey) -> dict[str, torch.Tensor]:
        """Per layer, the bool mask of the group's units / weights (non-empty layers only)."""
        out: dict[str, torch.Tensor] = {}
        for lid, t in self.labels.items():
            if g[0] is not None and lid != g[0]:
                continue
            m = t == g[1]
            if bool(m.any()):
                out[lid] = m
        return out

    def noise(self) -> dict[str, dict[str, float]]:
        """Per layer, the count and share of noise (``-1``) elements."""
        return {lid: {"count": int((t < 0).sum()), "share": float((t < 0).float().mean()) if t.numel() else 0.0}
                for lid, t in self.labels.items()}

    def relabel(self, labels: Mapping[str, torch.Tensor], *, name: str | None = None) -> Grouping:
        """Same grouping with new labels (``sample_usage`` dropped: it no longer matches)."""
        key = "unit_labels" if self.granularity == "unit" else "weight_labels"
        return replace(self, name=name or self.name, sample_usage=None, sample_labels=None, **{key: dict(labels)})

    @classmethod
    def from_partition(cls, labels: Sequence[torch.Tensor], layers: Sequence[str], *, name: str,
                       weights: bool = False, **kw: Any) -> Grouping:
        """Grouping from per-layer label tensors in ``layers`` order (unit labels, or weight
        labels with ``weights``). Extra keyword arguments go to the constructor."""
        if len(labels) != len(layers):
            raise ValueError(f"{len(labels)} label tensors for {len(layers)} layers")
        lab = {lid: torch.as_tensor(t) for lid, t in zip(layers, labels, strict=True)}
        return cls(name=name, **({"weight_labels": lab} if weights else {"unit_labels": lab}), **kw)

    @classmethod
    def from_atlas_map(cls, source: Any, *, layers: Sequence[str] | None = None, name: str = "atlas",
                       **kw: Any) -> Grouping:
        """Unit grouping from a saved Atlas map: a path to ``atlas_map.pt``, an ``AtlasMap``, its
        payload dict (``{"layers": {layer: {"labels": ...}}}``) or the ``layers`` dict itself.
        Noise stays ``-1`` (in no group: decided 2026-12-24, no singleton / one-module modes).
        ``layers``: keep only these layers, in this order (default: every layer of the map);
        a requested layer missing from the map raises."""
        from pathlib import Path

        from positronixlab.modularspace.atlas_map import AtlasMap

        if isinstance(source, (str, Path)):
            source = AtlasMap.load(source)
        if isinstance(source, AtlasMap):
            per = {lid: lm.labels for lid, lm in source.layers.items()}
        else:
            src = source.get("layers", source) if isinstance(source, Mapping) else source
            per = {lid: (d["labels"] if isinstance(d, Mapping) else d.labels) for lid, d in src.items()}
        keep = list(per) if layers is None else list(layers)
        missing = [lid for lid in keep if lid not in per]
        if missing:
            raise KeyError(f"layers {missing} not in the Atlas map (has {list(per)})")
        return cls(name=name, unit_labels={lid: per[lid] for lid in keep}, **kw)

    @classmethod
    def whole(cls, model: nn.Module, layers: Sequence[str], *, name: str = "whole", **kw: Any) -> Grouping:
        """Every unit of ``layers`` (``Linear`` outputs) in one group per layer: the random-control
        pool of a method with no grouping of its own (alive units / weights, nothing else excluded)."""
        mods = dict(model.named_modules())
        return cls(name=name, unit_labels={lid: torch.zeros(mods[lid].weight.shape[0], dtype=torch.long)  # type: ignore[union-attr]
                                           for lid in layers}, **kw)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "scope": self.scope, "granularity": self.granularity,
                "n_groups": len(self.groups()), "groups": [group_name(g) for g in self.groups()],
                "has_sample_usage": self.sample_usage is not None, "method_seed": self.method_seed,
                "meta": dict(self.meta)}


@dataclass(frozen=True)
class BatteryConfig:
    """Defaults decided 2026-12-24. ``tests`` is the subset :func:`run_battery` runs."""

    tests: tuple[str, ...] = ("masks", "lesions", "structure", "agreement", "stability", "location", "redundancy")
    seed: int = 0
    retention: float = 0.95
    lift_min: float = 1.0
    own_lift: float = 1.0
    n_null_masks: int = 10
    n_null_lesion: int = 10
    n_shuffle: int = 100
    n_shuffle_costly: int = 3
    n_perm: int = 200
    mask_null_kinds: tuple[str, ...] = ("fine",)
    benchmark_modes: tuple[str, ...] = ("retain", "zero_ablate", "randomly_sampled", "complement_sampled")
    usage_min: float = 0.01
    cooccur: float = 0.99
    stability_masks: bool = True
    mask_noise_keep: bool = True  # also report masks with noise kept in every mask (``noise_keep``)


@dataclass
class _Stats:
    labels: list[str]
    fit: dict[str, list[tuple[torch.Tensor, torch.Tensor]]]
    test: dict[str, list[tuple[torch.Tensor, torch.Tensor]]]
    act: EdgeActivity
    post: dict[str, torch.Tensor]  # layer -> (N, out) per-sample unit values (post-activation)
    sample_label: np.ndarray  # (N,) label index of each captured fit sample
    unit_mean: dict[str, torch.Tensor]  # layer -> (labels, out) mean |unit value|
    alive_units: dict[str, torch.Tensor]
    alive_weights: dict[str, torch.Tensor]
    base_fit: dict[str, float]
    base_test: dict[str, float]
    corr: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


@dataclass
class EvalContext:
    """The frozen model and its data. ``fit_loaders`` (val split) build masks and own labels;
    ``test_loaders`` score. Both are capped at ``max_eval_samples`` per label and cached as lists.
    ``layers``: the ``Linear`` names, input to output (default: every ``Linear``)."""

    model: nn.Module
    fit_loaders: Mapping[str, Iterable[Any]]
    test_loaders: Mapping[str, Iterable[Any]]
    layers: Sequence[str] | None = None
    eval_fn: EvalFn = default_eval_accuracy
    protocol: Mapping[str, Any] | None = None
    max_eval_samples: int | None = 2048
    lesion_eval: LesionEval | None = None
    output_units: Mapping[str, Sequence[int]] | None = None
    """Label -> its output-layer units (the task's output positions, :func:`task_output_units`).
    Given, a group lying in the output layer gets its own labels from it instead of from lift."""
    _stats: _Stats | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.layers is None:
            self.layers = linear_layers(self.model)
        if list(self.fit_loaders) != list(self.test_loaders):
            raise ValueError("fit_loaders and test_loaders need the same labels in the same order")

    @property
    def layer_names(self) -> list[str]:
        return list(self.layers or [])

    @property
    def output_layer(self) -> str:
        return self.layer_names[-1]

    def weight(self, layer: str) -> torch.Tensor:
        return dict(self.model.named_modules())[layer].weight.detach().cpu()  # type: ignore[union-attr]

    def stats(self) -> _Stats:
        if self._stats is None:
            self._stats = _build_stats(self)
        return self._stats


class _Batches(list):
    """Cached batches of one loader; keeps the loader's ``subtask`` (``make_accuracy_fn`` scores
    tuple tasks on that subtask's outputs, and on every output without it)."""

    subtask: str | None = None


def _take(loader: Iterable[Any], n: int | None) -> list[tuple[torch.Tensor, torch.Tensor]]:
    out: list[tuple[torch.Tensor, torch.Tensor]] = _Batches()
    out.subtask = getattr(loader, "subtask", None)  # type: ignore[attr-defined]
    seen = 0
    for b in loader:
        x, y = unpack_batch(b)
        if n is not None and seen + len(x) > n:
            x, y = x[: n - seen], y[: n - seen]
        out.append((x, y))
        seen += len(x)
        if n is not None and seen >= n:
            break
    return out


@torch.no_grad()
def _build_stats(ctx: EvalContext) -> _Stats:
    model, layers = ctx.model, ctx.layer_names
    labels = list(ctx.fit_loaders)
    fit = {t: _take(ctx.fit_loaders[t], ctx.max_eval_samples) for t in labels}
    test = {t: _take(ctx.test_loaders[t], ctx.max_eval_samples) for t in labels}
    mods = dict(model.named_modules())
    dev = next(model.parameters()).device
    buf_in: dict[str, torch.Tensor] = {}
    buf_out: dict[str, torch.Tensor] = {}

    def hook(lid: str) -> Callable[..., None]:
        def fn(_m: nn.Module, i: tuple[Any, ...], o: torch.Tensor) -> None:
            buf_in[lid] = i[0].detach().float().reshape(i[0].shape[0], -1).cpu()
            buf_out[lid] = o.detach().float().reshape(o.shape[0], -1).cpu()
        return fn

    inp: dict[str, list[torch.Tensor]] = {lid: [] for lid in layers}
    out: dict[str, list[torch.Tensor]] = {lid: [] for lid in layers}
    post: dict[str, list[torch.Tensor]] = {lid: [] for lid in layers}
    sample_label: list[int] = []
    handles = [mods[lid].register_forward_hook(hook(lid)) for lid in layers]
    was_training = model.training
    model.eval()
    try:
        for ti, t in enumerate(labels):
            s_in: dict[str, torch.Tensor] = {}
            s_out: dict[str, torch.Tensor] = {}
            n = 0
            for x, _ in fit[t]:
                model(x.to(dev))
                n += len(x)
                sample_label.extend([ti] * len(x))
                for i, lid in enumerate(layers):
                    s_in[lid] = s_in.get(lid, 0) + buf_in[lid].abs().sum(0)
                    s_out[lid] = s_out.get(lid, 0) + buf_out[lid].abs().sum(0)
                    nxt = layers[i + 1] if i + 1 < len(layers) else None
                    same = nxt is not None and buf_in[nxt].shape[1] == buf_out[lid].shape[1]
                    post[lid].append(buf_in[nxt] if same and nxt is not None else buf_out[lid])
            for lid in layers:
                inp[lid].append(s_in[lid] / max(n, 1))
                out[lid].append(s_out[lid] / max(n, 1))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    act = EdgeActivity(labels=labels, layers=layers, inp={k: torch.stack(v) for k, v in inp.items()},
                       out={k: torch.stack(v) for k, v in out.items()})
    post_t = {k: torch.cat(v) for k, v in post.items()}
    lab_arr = np.asarray(sample_label, dtype=np.int64)
    unit_mean = {k: torch.stack([v[torch.from_numpy(lab_arr == ti)].abs().mean(0) for ti in range(len(labels))])
                 for k, v in post_t.items()}
    alive_units = {k: v.mean(0) > 0 for k, v in unit_mean.items()}
    alive_weights = {lid: (ctx.weight(lid) != 0) & (act.scale(lid) > 0)[None, :] for lid in layers}
    base_fit = {t: float(ctx.eval_fn(model, fit[t])) for t in labels}
    base_test = {t: float(ctx.eval_fn(model, test[t])) for t in labels}
    return _Stats(labels=labels, fit=fit, test=test, act=act, post=post_t, sample_label=lab_arr,
                  unit_mean=unit_mean, alive_units=alive_units, alive_weights=alive_weights,
                  base_fit=base_fit, base_test=base_test)


# ---------------------------------------------------------------------------
# Shared statistics and nulls
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NullStat:
    """A value against its null: mean, sd, ``z`` (None when sd = 0) and empirical one-sided ``p``."""

    value: float | None
    null_mean: float | None
    null_sd: float | None
    z: float | None
    p: float | None
    n_null: int
    null: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def null_stat(value: float | None, null_values: Iterable[float | None], *, higher_is_better: bool = True,
              null: str = "") -> NullStat:
    """``p = (#{null >= value} + 1) / (n + 1)`` (``<=`` when lower is better); None draws are skipped."""
    vals = np.asarray([float(v) for v in null_values if v is not None and math.isfinite(float(v))], dtype=float)
    n = int(vals.size)
    if value is None or not math.isfinite(float(value)) or n == 0:
        mean = float(vals.mean()) if n else None
        return NullStat(None if value is None else float(value), mean, None, None, None, n, null)
    v = float(value)
    mean = float(vals.mean())
    sd = float(vals.std(ddof=1)) if n > 1 else 0.0
    z = (v - mean) / sd if sd > 0 else None
    hits = int((vals >= v).sum()) if higher_is_better else int((vals <= v).sum())
    return NullStat(v, mean, sd, z, (hits + 1) / (n + 1), n, null)


def random_like(sets: Mapping[str, torch.Tensor], eligible: Mapping[str, torch.Tensor], gen: torch.Generator,
                *, exclude_own: bool = True) -> tuple[dict[str, torch.Tensor], int]:
    """Per layer, as many elements as ``sets[layer]`` holds, drawn among ``eligible[layer]``
    (outside the set itself when ``exclude_own``). Returns the draw and the total shortfall
    (elements that could not be drawn because the pool was too small)."""
    out: dict[str, torch.Tensor] = {}
    short = 0
    for lid, s in sets.items():
        s = s.bool().cpu()
        k = int(s.sum())
        pool = eligible[lid].bool().cpu() if lid in eligible else torch.ones_like(s)
        if exclude_own:
            pool = pool & ~s
        idx = pool.reshape(-1).nonzero().squeeze(1)
        take = min(k, int(idx.numel()))
        short += k - take
        m = torch.zeros(s.numel(), dtype=torch.bool)
        m[idx[torch.randperm(int(idx.numel()), generator=gen)[:take]]] = True
        out[lid] = m.reshape(s.shape)
    return out, short


def shuffle_grouping(grouping: Grouping, gen: torch.Generator, *, fixed_layers: Iterable[str] = ()) -> Grouping:
    """Permute the labels among the labelled (>= 0) elements of each layer. Keeps every group's
    size per layer and the noise positions; ``fixed_layers`` (the output layer) are untouched."""
    fixed = set(fixed_layers)
    new: dict[str, torch.Tensor] = {}
    for lid, lab in grouping.labels.items():
        flat = lab.reshape(-1).clone()
        if lid not in fixed:
            idx = (flat >= 0).nonzero().squeeze(1)
            flat[idx] = flat[idx][torch.randperm(int(idx.numel()), generator=gen)]
        new[lid] = flat.reshape(lab.shape)
    return grouping.relabel(new, name=f"{grouping.name}__shuffled")


def unit_view(grouping: Grouping) -> dict[str, torch.Tensor]:
    """Unit labels per layer. Weight groupings: each output unit goes to the group holding most
    of its labelled incoming weights (``-1`` when it has none)."""
    if grouping.granularity == "unit":
        return grouping.labels
    out: dict[str, torch.Tensor] = {}
    for lid, lab in grouping.labels.items():
        lab2 = lab.reshape(lab.shape[0], -1)
        k = int(lab2.max()) + 1 if lab2.numel() and int(lab2.max()) >= 0 else 0
        if k == 0:
            out[lid] = torch.full((lab2.shape[0],), -1, dtype=torch.long)
            continue
        counts = torch.zeros(lab2.shape[0], k)
        counts.scatter_add_(1, lab2.clamp_min(0), (lab2 >= 0).float())
        out[lid] = torch.where(counts.sum(1) > 0, counts.argmax(1), torch.full((lab2.shape[0],), -1))
    return out


def _unit_pool(grouping: Grouping, st: _Stats) -> dict[str, torch.Tensor]:
    view = unit_view(grouping)
    return {lid: st.alive_units[lid] & (view[lid] >= 0) for lid in view if lid in st.alive_units}


def _weight_pool(grouping: Grouping, ctx: EvalContext) -> dict[str, torch.Tensor]:
    st = ctx.stats()
    labs = grouping.labels
    layers = ctx.layer_names
    out: dict[str, torch.Tensor] = {}
    for i, lid in enumerate(layers):
        ok = st.alive_weights[lid].clone()
        if grouping.granularity == "weight":
            if lid in labs:
                ok &= labs[lid].reshape(ok.shape) >= 0
        else:
            if lid in labs and labs[lid].numel() == ok.shape[0]:
                ok &= (labs[lid] >= 0)[:, None]
            prev = layers[i - 1] if i > 0 else None
            if prev in labs and labs[prev].numel() == ok.shape[1]:
                ok &= (labs[prev] >= 0)[None, :]
        out[lid] = ok
    return out


def _fisher(ps: Sequence[float]) -> float | None:
    if not ps:
        return None
    from scipy.stats import combine_pvalues

    return float(combine_pvalues(list(ps), method="fisher").pvalue)  # pyright: ignore[reportAttributeAccessIssue]


def _ami(a: np.ndarray, b: np.ndarray) -> float:
    from sklearn.metrics import adjusted_mutual_info_score

    return float(adjusted_mutual_info_score(a, b))


def _ari(a: np.ndarray, b: np.ndarray) -> float:
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(a, b))


def _mean(vals: Iterable[float | None]) -> float | None:
    v = [float(x) for x in vals if x is not None]
    return sum(v) / len(v) if v else None


# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------
def usage_lift(grouping: Grouping, ctx: EvalContext) -> torch.Tensor:
    """``(labels, G)`` lift ``u_t(g) / mean_t' u_t'(g)`` on the fit split. ``u``: mean
    ``sample_usage`` of the label's rows when given, else the group's mean |unit value| (unit
    groupings) or its flow ``sum |w_ij| E_t|x_j|`` (weight groupings)."""
    st = ctx.stats()
    groups = grouping.groups()
    u = torch.zeros(len(st.labels), len(groups))
    if grouping.sample_usage is not None and grouping.sample_labels is not None:
        rows = list(grouping.sample_labels)
        for ti, t in enumerate(st.labels):
            sel = torch.tensor([r == t for r in rows])
            if bool(sel.any()):
                u[ti] = grouping.sample_usage[sel].mean(0)
    else:
        for gi, g in enumerate(groups):
            el = grouping.elements(g)
            if grouping.granularity == "unit":
                tot = sum(st.unit_mean[lid][:, m].sum(1) for lid, m in el.items())
                n = sum(int(m.sum()) for m in el.values())
                u[:, gi] = torch.as_tensor(tot) / max(n, 1)
            else:
                for lid, m in el.items():
                    w = ctx.weight(lid).abs() * m.reshape(ctx.weight(lid).shape)
                    u[:, gi] += st.act.inp[lid] @ w.sum(0)
    lift = u / u.mean(0, keepdim=True).clamp_min(_EPS)
    return _task_lift(grouping, ctx, groups, lift)


def _output_units_of(grouping: Grouping, g: GroupKey, out_layer: str) -> torch.Tensor | None:
    """The output-layer units of a group lying only in the output layer (None otherwise)."""
    el = grouping.elements(g)
    if set(el) != {out_layer}:
        return None
    m = el[out_layer]
    return m.reshape(m.shape[0], -1).any(1)


def _task_lift(grouping: Grouping, ctx: EvalContext, groups: Sequence[GroupKey], lift: torch.Tensor) -> torch.Tensor:
    """Groups lying only in the output layer: lift from the task's output positions
    (``ctx.output_units``), not from activity; their units define which labels they serve.
    Label t gets ``1 / share`` when the group holds one of t's output units (so own labels have
    lift >= 1), else 0; a group touching no labelled output keeps its activity lift."""
    if not ctx.output_units:
        return lift
    st = ctx.stats()
    lift = lift.clone()
    out_layer = ctx.output_layer
    for gi, g in enumerate(groups):
        units = _output_units_of(grouping, g, out_layer)
        if units is None:
            continue
        hit = torch.tensor([bool(units[torch.as_tensor(list(ctx.output_units.get(t, ())), dtype=torch.long)].any())
                            if len(ctx.output_units.get(t, ())) else False for t in st.labels], dtype=torch.float)
        if bool(hit.any()):
            lift[:, gi] = hit / hit.mean()
    return lift


def task_output_units(dp: Any, labels: Sequence[str] | None = None) -> dict[str, list[int]] | None:
    """Label -> output units, from a data provider whose outputs are split by label: tuple
    arithmetic in digits mode (``tuple_t`` -> its ``n_digits x 10`` logits) and class removal /
    per-class labels (``class_c`` -> logit c). None when the outputs are shared (add / mul) or the
    layout is unknown; the battery then falls back to lift. ``labels`` restricts the keys."""
    name = type(dp).__name__
    out: dict[str, list[int]] | None = None
    if name == "TupleArithmeticDataProvider" and getattr(dp, "target_mode", "digits") == "digits":
        w = int(dp.n_digits) * 10
        out = {f"tuple_{t}": list(range(t * w, (t + 1) * w)) for t in range(int(dp.n_tuples))}
    elif name == "ClassRemovalDataProvider" or hasattr(dp, "num_classes"):
        n = getattr(dp, "num_classes", None)
        if n is not None:
            out = {f"class_{c}": [c] for c in range(int(n))}
    if out is not None and labels is not None:
        out = {t: v for t, v in out.items() if t in set(labels)}
    return out or None


def _per_sample_usage(grouping: Grouping, st: _Stats, groups: Sequence[GroupKey]) -> tuple[np.ndarray, np.ndarray]:
    """Activity-derived per-sample usage on the captured fit samples: ``(N, G)`` relative
    activity (mean over the group's alive units of |value| / its mean) and ``(N, G)`` binary
    activity (>= half of the group's units > 0)."""
    view = unit_view(grouping)
    n = len(st.sample_label)
    rel = np.zeros((n, len(groups)))
    on = np.zeros((n, len(groups)), dtype=bool)
    for gi, g in enumerate(groups):
        parts_r, parts_a = [], []
        for lid, lab in view.items():
            if lid not in st.post or (g[0] is not None and lid != g[0]):
                continue
            m = (lab == g[1]) & st.alive_units[lid]
            if not bool(m.any()):
                continue
            p = st.post[lid][:, m]
            parts_r.append(p.abs() / p.abs().mean(0, keepdim=True).clamp_min(_EPS))
            parts_a.append(p > 0)
        if parts_r:
            rel[:, gi] = torch.cat(parts_r, 1).mean(1).numpy()
            on[:, gi] = (torch.cat(parts_a, 1).float().mean(1) >= 0.5).numpy()
    return rel, on


# ---------------------------------------------------------------------------
# T1 masks
# ---------------------------------------------------------------------------
def _retain_acc(ctx: EvalContext, mask: SubnetworkMask, loader: Iterable[Any]) -> float:
    with MaskApplier(ctx.model, mask, mode="retain"):
        return float(ctx.eval_fn(ctx.model, loader))


def _fine_candidates(grouping: Grouping, block: SubnetworkMask, ctx: EvalContext, ti: int) -> SubnetworkMask:
    st = ctx.stats()
    layers = ctx.layer_names
    masks: dict[str, torch.Tensor] = {}
    scores: dict[str, torch.Tensor] = {}
    for i, lid in enumerate(layers):
        w = ctx.weight(lid)
        m = torch.ones(w.shape, dtype=torch.bool)
        b = block.masks.get(lid)
        if grouping.granularity == "weight":
            if b is not None:
                m = b.reshape(w.shape).clone()
        else:
            if b is not None and b.numel() == w.shape[0]:
                m &= b[:, None]
            prev = block.masks.get(layers[i - 1]) if i > 0 else None
            if prev is not None and prev.numel() == w.shape[1]:
                m &= prev[None, :]
        masks[lid] = m
        scores[lid] = w.abs() * st.act.inp[lid][ti][None, :]
    return SubnetworkMask(name=block.name, granularity="weight", masks=masks, scores=scores)


def label_masks(grouping: Grouping, ctx: EvalContext, cfg: BatteryConfig | None = None, *,
                lift: torch.Tensor | None = None, noise: Literal["drop", "keep"] = "drop",
                ) -> dict[str, dict[str, SubnetworkMask]]:
    """``{"block": {label: mask}, "fine": {label: mask}}`` fitted on the fit loaders.

    Block: groups in decreasing lift, starting with every group of lift >= ``lift_min``, the
    fewest that keep retained accuracy >= ``retention`` x full (binary search on the prefix);
    if even every group misses, the whole labelled layers (metadata ``reached`` False). Fine:
    the block as a weight mask over every ``Linear`` (a removed unit loses its row and the next
    layer's column), pruned by ``|w| E_t|x|`` with :func:`prune_mask_to_retention`.
    ``noise``: ``"drop"`` (headline: noise in no mask) or ``"keep"`` (noise in every block mask,
    the pipeline's ``cluster_noise_units: keep``; the fine step may still prune it)."""
    if noise not in ("drop", "keep"):
        raise ValueError(f"noise must be 'drop' or 'keep', got {noise!r}")
    cfg = cfg or BatteryConfig()
    st = ctx.stats()
    groups = grouping.groups()
    lift = usage_lift(grouping, ctx) if lift is None else lift
    elems = [grouping.elements(g) for g in groups]
    labs = grouping.labels
    out: dict[str, dict[str, SubnetworkMask]] = {"block": {}, "fine": {}}
    for ti, t in enumerate(st.labels):
        order = sorted(range(len(groups)), key=lambda gi: -float(lift[ti, gi]))

        def build(k: int, _order: list[int] = order, _t: str = t) -> SubnetworkMask:
            keep = {lid: (lab < 0) if noise == "keep" else torch.zeros(lab.shape, dtype=torch.bool)
                    for lid, lab in labs.items()}
            for gi in _order[:k]:
                for lid, m in elems[gi].items():
                    keep[lid] |= m
            return SubnetworkMask(name=f"{grouping.name}_block_{_t}", granularity=grouping.granularity, masks=keep)

        target = cfg.retention * st.base_fit[t]

        def ok(k: int, _t: str = t, _target: float = target) -> bool:
            return _retain_acc(ctx, build(k), st.fit[_t]) >= _target

        k0 = max(1, sum(1 for gi in order if float(lift[ti, gi]) >= cfg.lift_min))
        k0 = min(k0, len(groups))
        reached = bool(groups) and ok(len(groups))
        if reached:
            lo, hi = k0, len(groups)
            if ok(k0):
                hi = k0
            while lo < hi:
                mid = (lo + hi) // 2
                if ok(mid):
                    hi = mid
                else:
                    lo = mid + 1
            block = build(hi)
            used = [group_name(groups[gi]) for gi in order[:hi]]
        else:
            block = SubnetworkMask(name=f"{grouping.name}_block_{t}", granularity=grouping.granularity,
                                   masks={lid: torch.ones(lab.shape, dtype=torch.bool) for lid, lab in labs.items()})
            used = [group_name(g) for g in groups]
        block = SubnetworkMask(name=block.name, granularity=block.granularity, masks=block.masks,
                               metadata={"kind": "block", "reached": reached, "groups_used": used})
        fine = prune_mask_to_retention(ctx.model, _fine_candidates(grouping, block, ctx, ti), st.fit[t],
                                       ctx.eval_fn, cfg.retention, name=f"{grouping.name}_fine_{t}")
        fine = SubnetworkMask(name=fine.name, granularity="weight", masks={k: v.cpu() for k, v in fine.masks.items()},
                              metadata={**fine.metadata, "kind": "fine", "reached": bool(fine.metadata.get("retention_pruned"))
                                        or _retain_acc(ctx, fine, st.fit[t]) >= target, "groups_used": used})
        out["block"][t] = block
        out["fine"][t] = fine
    return out


def _protocol(ctx: EvalContext) -> dict[str, Any]:
    st = ctx.stats()
    proto = dict(ctx.protocol or {})
    proto["atoms"] = [a for a in (proto.get("atoms") or st.labels) if a in st.labels] or st.labels
    return proto


def _bench(ctx: EvalContext, masks_by_method: Mapping[str, Mapping[str, SubnetworkMask]], modes: Sequence[str],
           seed: int) -> tuple[BenchmarkReport, dict[tuple[str, str, str], SubnetworkEvalResult]]:
    bench = ModularityBenchmark(eval_fn=ctx.eval_fn, modes=tuple(modes), mask_policy="both", seed=seed)  # type: ignore[arg-type]
    rep = bench.compare_methods(ctx.model, {k: dict(v) for k, v in masks_by_method.items()}, {},
                                label_loaders=ctx.stats().test, protocol=_protocol(ctx))
    return rep, {(r.method, r.subtask, r.mask_policy): r for r in rep.results}


def _lepori(rep: BenchmarkReport, row: SubnetworkEvalResult | None) -> float | None:
    if row is None:
        return None
    return protocol_metrics([row], rep.protocol, rep.baselines, rep.chance).get("lepori_score")


def _ctrl_gap(row: SubnetworkEvalResult | None, mode: str) -> float | None:
    if row is None or row.zero_ablate_accuracy is None:
        return None
    v = getattr(row, f"{mode}_accuracy")
    return None if v is None else float(v) - float(row.zero_ablate_accuracy)


def _score_masks(ctx: EvalContext, lm: Mapping[str, Mapping[str, SubnetworkMask]], cfg: BatteryConfig) -> dict[str, Any]:
    """Per kind: per-label scores (both policies, removal report) and their summary."""
    rep, rows = _bench(ctx, lm, cfg.benchmark_modes, cfg.seed)
    out: dict[str, Any] = {}
    for kind, per_label in lm.items():
        res: dict[str, Any] = {}
        for t, m in per_label.items():
            single, split = rows.get((kind, t, "single")), rows.get((kind, t, "split"))
            rr = removal_report(m, ctx.model)
            base = rep.baselines.get(t, 0.0)
            res[t] = {
                "lepori_single": _lepori(rep, single),
                "lepori_split": _lepori(rep, split),
                "retention_ratio": (single.retain_accuracy / base) if single and single.retain_accuracy is not None and base > 0 else None,
                "weights_removed": rr["weights_removed_frac"],
                "units_removed": rr["units_removed_frac"],
                "units_removed_per_layer": {k: v["units_removed"] for k, v in rr["layers"].items()},
                "reached": bool(m.metadata.get("reached")),
                "groups_used": list(m.metadata.get("groups_used", [])),
                "bench_ablate_vs_random_single": _ctrl_gap(single, "randomly_sampled"),
                "bench_ablate_vs_complement_single": _ctrl_gap(single, "complement_sampled"),
                "bench_ablate_vs_random_split": _ctrl_gap(split, "randomly_sampled"),
                "bench_ablate_vs_complement_split": _ctrl_gap(split, "complement_sampled"),
            }
        summary: dict[str, Any] = {k: _mean(r[k] for r in res.values())
                                   for k in ("lepori_single", "lepori_split", "retention_ratio", "weights_removed",
                                             "units_removed")}
        summary["reached_frac"] = _mean(float(r["reached"]) for r in res.values())
        out[kind] = {"labels": res, "summary": summary}
    return out


def eval_masks(grouping: Grouping, ctx: EvalContext, cfg: BatteryConfig | None = None, *,
               lift: torch.Tensor | None = None,
               masks: Mapping[str, Mapping[str, SubnetworkMask]] | None = None,
               noise_keep: Mapping[str, Mapping[str, SubnetworkMask]] | None = None) -> dict[str, Any]:
    """T1. Block and fine label masks scored on test (both policies), plus the random-mask null
    on ``cfg.mask_null_kinds``. Headline: ``masks.fine.summary.lepori_single`` (noise dropped).
    With ``cfg.mask_noise_keep`` and noise in the grouping, the same masks with noise kept in
    every mask are reported under ``masks.<kind>.noise_keep.{labels, summary}`` (no null). When
    ``masks`` is given (e.g. a study's own masks) the variant comes only from ``noise_keep``."""
    cfg = cfg or BatteryConfig()
    st = ctx.stats()
    lm = label_masks(grouping, ctx, cfg, lift=lift) if masks is None else masks
    out = _score_masks(ctx, lm, cfg)
    has_noise = any(bool((t < 0).any()) for t in grouping.labels.values())
    if noise_keep is None and masks is None and cfg.mask_noise_keep and has_noise:
        noise_keep = label_masks(grouping, ctx, cfg, lift=lift, noise="keep")
    if noise_keep is not None:
        for kind, res in _score_masks(ctx, noise_keep, cfg).items():
            if kind in out:
                out[kind]["noise_keep"] = res
    gen = torch.Generator().manual_seed(int(cfg.seed))
    for kind in cfg.mask_null_kinds:
        if kind not in lm or cfg.n_null_masks <= 0:
            continue
        gran = next(iter(lm[kind].values())).granularity if lm[kind] else "weight"
        pool = _unit_pool(grouping, st) if gran == "unit" else _weight_pool(grouping, ctx)
        draws: dict[str, list[float | None]] = {"lepori_single": [], "lepori_split": []}
        short = 0
        for d in range(cfg.n_null_masks):
            rand: dict[str, SubnetworkMask] = {}
            for t, m in lm[kind].items():
                r, s = random_like(m.masks, pool, gen)
                short += s
                rand[t] = SubnetworkMask(name=f"random{d}_{t}", granularity=gran, masks=r)
            rrep, rrows = _bench(ctx, {"random": rand}, ("zero_ablate",), cfg.seed + d)
            draws["lepori_single"].append(_mean(_lepori(rrep, rrows.get(("random", t, "single"))) for t in rand))
            draws["lepori_split"].append(_mean(_lepori(rrep, rrows.get(("random", t, "split"))) for t in rand))
        summ = out[kind]["summary"]
        out[kind]["null"] = {k: null_stat(summ[k], v, null=NULLS["masks"]).to_dict() for k, v in draws.items()}
        out[kind]["null_short"] = short
    return out


# ---------------------------------------------------------------------------
# T2 lesions
# ---------------------------------------------------------------------------
def _drops(ctx: EvalContext, mask: SubnetworkMask) -> dict[str, float]:
    st = ctx.stats()
    if ctx.lesion_eval is not None:
        return {t: st.base_test[t] - float(ctx.lesion_eval(ctx.model, mask, st.test[t])) for t in st.labels}
    with MaskApplier(ctx.model, mask, mode="zero_ablate"):
        return {t: st.base_test[t] - float(ctx.eval_fn(ctx.model, st.test[t])) for t in st.labels}


def _sel(drops: Mapping[str, float], own: Sequence[str]) -> float | None:
    others = [t for t in drops if t not in own]
    if not own or not others:
        return None
    return sum(drops[t] for t in own) / len(own) - sum(drops[t] for t in others) / len(others)


def _sign_flip_p(gains: Sequence[float], seed: int, n: int = 2000) -> float | None:
    g = np.asarray(gains, dtype=float)
    if g.size == 0:
        return None
    obs = g.mean() - 1e-12
    if g.size <= 12:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=int(g.size))))
        return float(((signs * g).mean(1) >= obs).mean())
    s = np.random.default_rng(seed).choice((-1.0, 1.0), size=(n, g.size))
    return float((int(((s * g).mean(1) >= obs).sum()) + 1) / (n + 1))


def eval_lesions(grouping: Grouping, ctx: EvalContext, cfg: BatteryConfig | None = None, *,
                 lift: torch.Tensor | None = None) -> dict[str, Any]:
    """T2. Per group: own labels (lift >= ``own_lift`` on fit), per-label drop on test,
    ``sel`` = mean own drop - mean other drop (headline), ``drop_range``, and ``sel`` vs
    ``n_null_lesion`` random sets of equal size per layer. Summary: ``sel_mean``, ``sel_gain``
    (mean of sel - null mean), ``gain_positive_frac``, sign-flip ``p_sign`` over groups."""
    cfg = cfg or BatteryConfig()
    st = ctx.stats()
    groups = grouping.groups()
    lift = usage_lift(grouping, ctx) if lift is None else lift
    pool = _unit_pool(grouping, st) if grouping.granularity == "unit" else _weight_pool(grouping, ctx)
    gen = torch.Generator().manual_seed(int(cfg.seed) + 2)
    res: dict[str, Any] = {}
    gains: list[float] = []
    for gi, g in enumerate(groups):
        sets = grouping.elements(g)
        drops = _drops(ctx, SubnetworkMask(name=group_name(g), granularity=grouping.granularity, masks=sets))
        own = [t for ti, t in enumerate(st.labels) if float(lift[ti, gi]) >= cfg.own_lift]
        sel = _sel(drops, own)
        null: list[float | None] = []
        short = 0
        if sel is not None:
            for _ in range(cfg.n_null_lesion):
                r, s = random_like(sets, pool, gen)
                short += s
                null.append(_sel(_drops(ctx, SubnetworkMask(name="random", granularity=grouping.granularity, masks=r)), own))
        ns = null_stat(sel, null, null=NULLS["lesions"])
        if ns.value is not None and ns.null_mean is not None:
            gains.append(ns.value - ns.null_mean)
        res[group_name(g)] = {"own": own, "drop": drops, "sel": sel,
                              "drop_range": max(drops.values()) - min(drops.values()) if drops else None,
                              "null": ns.to_dict(), "null_short": short}
    sels = [r["sel"] for r in res.values() if r["sel"] is not None]
    return {"groups": res, "summary": {
        "sel_mean": _mean(sels), "sel_gain": _mean(gains),
        "gain_positive_frac": _mean(float(x > 0) for x in gains), "p_sign": _sign_flip_p(gains, cfg.seed),
        "n_scored": len(sels), "drop_range_mean": _mean(r["drop_range"] for r in res.values())}}


# ---------------------------------------------------------------------------
# T3 structure
# ---------------------------------------------------------------------------
def _layer_corr(st: _Stats, lid: str) -> tuple[np.ndarray, np.ndarray]:
    if lid not in st.corr:
        x = st.post[lid].numpy().astype(np.float64)
        idx = np.nonzero(x.std(0) > 0)[0]
        c = np.corrcoef(x[:, idx].T) if idx.size > 1 else np.zeros((idx.size, idx.size))
        st.corr[lid] = (idx, np.atleast_2d(c))
    return st.corr[lid]


def structure_metrics(grouping: Grouping, ctx: EvalContext) -> dict[str, float | None]:
    """Grouping-dependent structure on the fit split (no null): ``coact_contrast`` (within minus
    between group Pearson correlation of unit values), ``flow_conc`` (share of the hop flow
    ``|w| E|x|`` into each target group that comes from its top source group) and ``usage_ami``
    (AMI of sample label vs the group of highest relative activity)."""
    st = ctx.stats()
    view = unit_view(grouping)
    layers = ctx.layer_names
    coact: list[float] = []
    for lid, lab in view.items():
        if lid not in st.post:
            continue
        idx, c = _layer_corr(st, lid)
        lb = lab.numpy()[idx]
        keep = lb >= 0
        if keep.sum() < 2:
            continue
        lb, cc = lb[keep], c[np.ix_(keep, keep)]
        same = lb[:, None] == lb[None, :]
        off = ~np.eye(len(lb), dtype=bool)
        if (same & off).any() and (~same).any():
            coact.append(float(cc[same & off].mean() - cc[~same].mean()))
    flows: list[float] = []
    for i in range(1, len(layers)):
        src, tgt = view.get(layers[i - 1]), view.get(layers[i])
        w = ctx.weight(layers[i])
        if src is None or tgt is None or src.numel() != w.shape[1] or tgt.numel() != w.shape[0]:
            continue
        f = (w.abs() * st.act.scale(layers[i])[None, :]).double()
        so, to = src >= 0, tgt >= 0
        if not bool(so.any()) or not bool(to.any()):
            continue
        a = torch.nn.functional.one_hot(src[so], int(src.max()) + 1).double()
        b = torch.nn.functional.one_hot(tgt[to], int(tgt.max()) + 1).double()
        m = b.T @ f[to][:, so] @ a  # (target groups, source groups)
        tot = float(m.sum())
        if tot > 0:
            flows.append(float(m.max(1).values.sum()) / tot)
    groups = grouping.groups()
    ami: float | None = None
    if groups and len(set(st.sample_label.tolist())) > 1:
        rel, _ = _per_sample_usage(grouping, st, groups)
        if grouping.scope == "model":
            ami = _ami(st.sample_label, rel.argmax(1))
        else:
            vals = []
            for lid in view:
                cols = [gi for gi, g in enumerate(groups) if g[0] == lid]
                if len(cols) > 1:
                    vals.append(_ami(st.sample_label, rel[:, cols].argmax(1)))
            ami = _mean(vals)
    return {"coact_contrast": _mean(coact), "flow_conc": _mean(flows), "usage_ami": ami}


def _costly_metrics(grouping: Grouping, ctx: EvalContext, cfg: BatteryConfig) -> dict[str, float | None]:
    c = replace(cfg, n_null_masks=0, n_null_lesion=0, benchmark_modes=("retain", "zero_ablate"), mask_noise_keep=False)
    m = eval_masks(grouping, ctx, c)
    les = eval_lesions(grouping, ctx, c)
    return {**{f"{k}_{kind}": m[kind]["summary"][k] for kind in ("fine", "block") for k in ("lepori_single", "lepori_split")},
            "sel_mean": les["summary"]["sel_mean"]}


def eval_structure(grouping: Grouping, ctx: EvalContext, cfg: BatteryConfig | None = None, *,
                   observed_costly: Mapping[str, float | None] | None = None) -> dict[str, Any]:
    """T3. :func:`structure_metrics` vs ``n_shuffle`` shuffled groupings (``NullStat`` each);
    with ``n_shuffle_costly`` > 0 also the mask (fine and block, both policies) and lesion
    (``sel_mean``) headlines vs that many shuffles (``costly``)."""
    cfg = cfg or BatteryConfig()
    gen = torch.Generator().manual_seed(int(cfg.seed) + 1)
    fixed = (ctx.output_layer,)
    obs = structure_metrics(grouping, ctx)
    nulls: dict[str, list[float | None]] = {k: [] for k in obs}
    for _ in range(cfg.n_shuffle):
        for k, v in structure_metrics(shuffle_grouping(grouping, gen, fixed_layers=fixed), ctx).items():
            nulls[k].append(v)
    out: dict[str, Any] = {k: null_stat(obs[k], nulls[k], null=NULLS["structure"]).to_dict() for k in obs}
    if cfg.n_shuffle_costly > 0:
        cobs = dict(observed_costly) if observed_costly is not None else _costly_metrics(grouping, ctx, cfg)
        cnull: dict[str, list[float | None]] = {k: [] for k in cobs}
        for _ in range(cfg.n_shuffle_costly):
            for k, v in _costly_metrics(shuffle_grouping(grouping, gen, fixed_layers=fixed), ctx, cfg).items():
                if k in cnull:
                    cnull[k].append(v)
        out["costly"] = {k: null_stat(cobs[k], cnull[k], null=NULLS["structure"]).to_dict() for k in cobs}
    return out


def shuffle_null(grouping: Grouping, metric_fn: Callable[[Grouping], Mapping[str, float | None]], *, n: int,
                 seed: int = 0, fixed_layers: Iterable[str] = (), higher_is_better: bool | Mapping[str, bool] = True,
                 observed: Mapping[str, float | None] | None = None) -> dict[str, Any]:
    """A study's own metrics vs ``n`` groupings shuffled within each layer (the T3 null, for
    metrics the battery does not compute). ``metric_fn(grouping)`` returns ``{name: value}``;
    ``observed`` (default ``metric_fn(grouping)``) is compared with the draws key by key.
    ``fixed_layers``: never shuffled (pass the output layer when the grouping holds it).
    ``higher_is_better`` per key (missing keys: True). Returns ``{name: NullStat dict}``."""
    gen = torch.Generator().manual_seed(int(seed) + 1)
    fixed = tuple(fixed_layers)
    obs = dict(metric_fn(grouping)) if observed is None else dict(observed)
    draws: dict[str, list[float | None]] = {k: [] for k in obs}
    for _ in range(max(0, int(n))):
        res = metric_fn(shuffle_grouping(grouping, gen, fixed_layers=fixed))
        for k in draws:
            draws[k].append(res.get(k))
    hib = higher_is_better if isinstance(higher_is_better, Mapping) else {}
    default = higher_is_better if isinstance(higher_is_better, bool) else True
    return {k: null_stat(obs[k], draws[k], higher_is_better=bool(hib.get(k, default)),
                         null=NULLS["structure"]).to_dict() for k in obs}


# ---------------------------------------------------------------------------
# T4 agreement
# ---------------------------------------------------------------------------
def eval_agreement(grouping: Grouping, reference: Grouping, *, n_perm: int = 200, seed: int = 0) -> dict[str, Any]:
    """T4. Per common layer, AMI and ARI on the units labelled (>= 0) in both unit views,
    ``coverage`` = their share of the layer, AMI vs ``n_perm`` permutations of the reference
    labels; ``summary.p_combined`` = Fisher's method over the layers."""
    rng = np.random.default_rng(seed)
    a_view, b_view = unit_view(grouping), unit_view(reference)
    layers: dict[str, Any] = {}
    for lid in [k for k in a_view if k in b_view]:
        a, b = a_view[lid].numpy(), b_view[lid].numpy()
        if a.shape != b.shape:
            continue
        ok = (a >= 0) & (b >= 0)
        cov = float(ok.mean()) if ok.size else 0.0
        if ok.sum() < 2:
            layers[lid] = {"ami": None, "ari": None, "coverage": cov, "null": null_stat(None, []).to_dict()}
            continue
        aa, bb = a[ok], b[ok]
        ami = _ami(bb, aa)
        null = [_ami(rng.permutation(bb), aa) for _ in range(n_perm)]
        layers[lid] = {"ami": ami, "ari": _ari(bb, aa), "coverage": cov,
                       "null": null_stat(ami, null, null=NULLS["agreement"]).to_dict()}
    ps = [v["null"]["p"] for v in layers.values() if v["null"]["p"] is not None]
    return {"layers": layers, "summary": {"ami_mean": _mean(v["ami"] for v in layers.values()), "p_combined": _fisher(ps)}}


def eval_sample_agreement(grouping: Grouping, ctx: EvalContext, *, n_perm: int = 200, seed: int = 0) -> dict[str, Any]:
    """T4, samples: AMI(sample label, group of highest usage) with permuted labels as null.
    Uses ``sample_usage`` when given, else the activity-derived usage on the fit split."""
    st = ctx.stats()
    if grouping.sample_usage is not None and grouping.sample_labels is not None:
        idx = {t: i for i, t in enumerate(st.labels)}
        lab = np.asarray([idx.get(t, -1) for t in grouping.sample_labels])
        use = grouping.sample_usage.numpy()
        keep = lab >= 0
        lab, arg = lab[keep], use[keep].argmax(1)
    else:
        groups = grouping.groups()
        if not groups:
            return {"ami": None, "null": null_stat(None, []).to_dict()}
        rel, _ = _per_sample_usage(grouping, st, groups)
        lab, arg = st.sample_label, rel.argmax(1)
    rng = np.random.default_rng(seed)
    ami = _ami(lab, arg)
    return {"ami": ami, "source": "sample_usage" if grouping.sample_usage is not None else "activity",
            "null": null_stat(ami, [_ami(rng.permutation(lab), arg) for _ in range(n_perm)], null="permute_sample_labels").to_dict()}


# ---------------------------------------------------------------------------
# T5 stability
# ---------------------------------------------------------------------------
def eval_stability(groupings: Sequence[Grouping], *, masks_per_seed: Sequence[Mapping[str, SubnetworkMask]] | None = None,
                   seed: int = 0) -> dict[str, Any]:
    """T5. Groupings of one model built with different method seeds: per-layer pairwise AMI
    (mean, min; ``ami_shuffled_mean`` = against a shuffled seed, a sanity null near 0), group
    count mean / sd, and pairwise IoU of per-label masks (unit projection and native weights)."""
    rng = np.random.default_rng(seed)
    views = [unit_view(g) for g in groupings]
    common = [k for k in views[0] if all(k in v for v in views)] if views else []
    layers: dict[str, Any] = {}
    for lid in common:
        amis, sh = [], []
        for i, j in itertools.combinations(range(len(views)), 2):
            a, b = views[i][lid].numpy(), views[j][lid].numpy()
            ok = (a >= 0) & (b >= 0)
            if a.shape != b.shape or ok.sum() < 2:
                continue
            amis.append(_ami(a[ok], b[ok]))
            sh.append(_ami(a[ok], rng.permutation(b[ok])))
        ng = [len({int(x) for x in v[lid].tolist() if x >= 0}) for v in views]
        layers[lid] = {"ami_mean": _mean(amis), "ami_min": min(amis) if amis else None, "ami_shuffled_mean": _mean(sh),
                       "n_groups_mean": float(np.mean(ng)), "n_groups_sd": float(np.std(ng, ddof=1)) if len(ng) > 1 else 0.0}
    out: dict[str, Any] = {
        "seeds": [g.method_seed for g in groupings], "layers": layers,
        "ami_mean": _mean(v["ami_mean"] for v in layers.values()),
        "ami_min": min((v["ami_min"] for v in layers.values() if v["ami_min"] is not None), default=None),
        "n_groups_sd": _mean(v["n_groups_sd"] for v in layers.values()),
    }
    if masks_per_seed is not None and len(masks_per_seed) > 1:
        out["mask_iou_unit"] = pairwise_mask_stability_iou(masks_per_seed, use_unit_mask=True)
        out["mask_iou_weight"] = pairwise_mask_stability_iou(masks_per_seed, use_unit_mask=False)
    return out


# ---------------------------------------------------------------------------
# T6 location
# ---------------------------------------------------------------------------
def eval_location(grouping: Grouping, ctx: EvalContext, *, lift: torch.Tensor | None = None) -> dict[str, Any]:
    """T6. Per group: size and share per layer, layers spanned, first-layer inputs read, share
    of the group's output-layer elements per output unit, lift per label and the normalised
    entropy of its usage over labels (0 = one label, 1 = uniform)."""
    st = ctx.stats()
    groups = grouping.groups()
    lift = usage_lift(grouping, ctx) if lift is None else lift
    labs = grouping.labels
    first, last = ctx.layer_names[0], ctx.output_layer
    w_first = ctx.weight(first)
    res: dict[str, Any] = {}
    for gi, g in enumerate(groups):
        el = grouping.elements(g)
        size = {lid: int(m.sum()) for lid, m in el.items()}
        m0 = el.get(first)
        if m0 is None:
            read = 0
        elif grouping.granularity == "weight":
            read = int(m0.reshape(w_first.shape).any(0).sum())
        else:
            read = int((w_first[m0] != 0).any(0).sum())
        ml = el.get(last)
        out_share = None
        if ml is not None:
            per = ml.reshape(ml.shape[0], -1).float().sum(1)
            out_share = (per / per.sum().clamp_min(_EPS)).tolist()
        p = lift[:, gi].clamp_min(0)
        p = p / p.sum().clamp_min(_EPS)
        ent = float(-(p[p > 0] * p[p > 0].log()).sum() / math.log(len(p))) if len(p) > 1 else 0.0
        res[group_name(g)] = {
            "size_per_layer": size,
            "share_per_layer": {lid: n / max(int(labs[lid].numel()), 1) for lid, n in size.items()},
            "layers_spanned": len(size), "inputs_read": read, "inputs": int(w_first.shape[1]),
            "out_units_share": out_share,
            "usage_by_label": {t: float(lift[ti, gi]) for ti, t in enumerate(st.labels)},
            "usage_entropy": ent,
        }
    return {"groups": res}


# ---------------------------------------------------------------------------
# T7 redundancy
# ---------------------------------------------------------------------------
def eval_redundancy(grouping: Grouping, ctx: EvalContext, cfg: BatteryConfig | None = None) -> dict[str, Any]:
    """T7. Binary usage per sample (``sample_usage`` > 0.5, else >= half the group's units
    active on the fit split): ``unused`` groups (usage rate < ``usage_min`` or empty), groups
    whose usage agrees on >= ``cooccur`` of the samples merged transitively (``merged``), and per
    used pair the Jaccard of their samples minus chance ``p_i p_j / (p_i + p_j - p_i p_j)``."""
    cfg = cfg or BatteryConfig()
    st = ctx.stats()
    groups = grouping.groups()
    names = [group_name(g) for g in groups]
    if grouping.sample_usage is not None:
        on = grouping.sample_usage.numpy() > 0.5
    else:
        _, on = _per_sample_usage(grouping, st, groups)
    sizes = [sum(int(m.sum()) for m in grouping.elements(g).values()) for g in groups]
    rate = on.mean(0) if len(on) else np.zeros(len(groups))
    used = [i for i in range(len(groups)) if rate[i] >= cfg.usage_min and sizes[i] > 0]
    parent = {i: i for i in used}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs: dict[str, Any] = {}
    for i, j in itertools.combinations(used, 2):
        a, b = on[:, i], on[:, j]
        agree = float((a == b).mean())
        union = float((a | b).sum())
        jac = float((a & b).sum()) / union if union else 0.0
        pi, pj = float(rate[i]), float(rate[j])
        chance = pi * pj / (pi + pj - pi * pj) if (pi + pj - pi * pj) > 0 else 0.0
        pairs[f"{names[i]}|{names[j]}"] = {"agree": agree, "jaccard": jac, "jaccard_excess": jac - chance}
        if agree >= cfg.cooccur:
            parent[find(i)] = find(j)
    classes: dict[int, list[str]] = {}
    for i in used:
        classes.setdefault(find(i), []).append(names[i])
    return {"usage_rate": {n: float(rate[i]) for i, n in enumerate(names)},
            "unused": [names[i] for i in range(len(groups)) if i not in parent],
            "merged": [c for c in classes.values() if len(c) > 1], "pairs": pairs}


# ---------------------------------------------------------------------------
# Battery
# ---------------------------------------------------------------------------
def run_battery(grouping: Grouping, ctx: EvalContext, cfg: BatteryConfig | None = None, *,
                tests: Sequence[str] | None = None, references: Mapping[str, Grouping] | None = None,
                seeds: Sequence[Grouping] | None = None) -> dict[str, Any]:
    """Run ``tests`` (default ``cfg.tests``) and return a JSON-serialisable dict with the keys
    ``grouping``, ``config`` (every null and its count), ``noise`` and one key per test run.
    ``agreement`` needs ``references`` (name -> Grouping; adds ``agreement.samples``), and
    ``stability`` needs ``seeds`` (the same method under other seeds); otherwise they are absent."""
    cfg = cfg or BatteryConfig()
    run = tuple(tests if tests is not None else cfg.tests)
    unknown = set(run) - set(TESTS)
    if unknown:
        raise ValueError(f"unknown tests {sorted(unknown)}; choose from {TESTS}")
    st = ctx.stats()
    lift = usage_lift(grouping, ctx)
    out: dict[str, Any] = {
        "grouping": grouping.describe(),
        "config": {**asdict(cfg), "tests": list(run), "nulls": NULLS, "labels": st.labels, "layers": ctx.layer_names,
                   "output_layer": ctx.output_layer, "max_eval_samples": ctx.max_eval_samples},
        "noise": grouping.noise(),
    }
    lm = None
    if "masks" in run or ("stability" in run and seeds and cfg.stability_masks):
        lm = label_masks(grouping, ctx, cfg, lift=lift)
    if "masks" in run and lm is not None:
        keep = None
        if cfg.mask_noise_keep and any(bool((t < 0).any()) for t in grouping.labels.values()):
            keep = label_masks(grouping, ctx, cfg, lift=lift, noise="keep")
        out["masks"] = eval_masks(grouping, ctx, cfg, lift=lift, masks=lm, noise_keep=keep)
    if "lesions" in run:
        out["lesions"] = eval_lesions(grouping, ctx, cfg, lift=lift)
    if "structure" in run:
        observed = None
        if "masks" in out and "lesions" in out and set(cfg.benchmark_modes) >= {"retain", "zero_ablate"}:
            observed = {**{f"{k}_{kind}": out["masks"][kind]["summary"][k] for kind in ("fine", "block")
                           for k in ("lepori_single", "lepori_split")},
                        "sel_mean": out["lesions"]["summary"]["sel_mean"]}
        out["structure"] = eval_structure(grouping, ctx, cfg, observed_costly=observed)
    if "agreement" in run and references:
        agr: dict[str, Any] = {name: eval_agreement(grouping, ref, n_perm=cfg.n_perm, seed=cfg.seed)
                               for name, ref in references.items()}
        agr["samples"] = eval_sample_agreement(grouping, ctx, n_perm=cfg.n_perm, seed=cfg.seed)
        out["agreement"] = agr
    if "stability" in run and seeds:
        per_seed = None
        if cfg.stability_masks and lm is not None:
            per_seed = [lm["fine"], *(label_masks(s, ctx, cfg)["fine"] for s in seeds)]
        out["stability"] = eval_stability([grouping, *seeds], masks_per_seed=per_seed, seed=cfg.seed)
    if "location" in run:
        out["location"] = eval_location(grouping, ctx, lift=lift)
    if "redundancy" in run:
        out["redundancy"] = eval_redundancy(grouping, ctx, cfg)
    return to_plain_python(out)


__all__ = [
    "NULLS",
    "TESTS",
    "BatteryConfig",
    "EvalContext",
    "GroupKey",
    "Grouping",
    "NullStat",
    "eval_agreement",
    "eval_lesions",
    "eval_location",
    "eval_masks",
    "eval_redundancy",
    "eval_sample_agreement",
    "eval_stability",
    "eval_structure",
    "group_name",
    "label_masks",
    "null_stat",
    "random_like",
    "run_battery",
    "shuffle_grouping",
    "shuffle_null",
    "structure_metrics",
    "task_output_units",
    "unit_view",
    "usage_lift",
]
