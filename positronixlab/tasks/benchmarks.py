"""Unified compositionality benchmark & accuracy-vs-sparsity Pareto evaluator.

Evaluates discovered :class:`SubnetworkMask` objects (from Atlas, Csordas
Gumbel-Sigmoid, NeuroSurgeon, or random controls) under identical ablation
modes and produces structured JSON/CSV reports plus scalar summary metrics for
Ax HPO.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn

from positronixlab.tasks.discoverer import SubnetworkDiscoverer
from positronixlab.tasks.discoverer import unpack_batch as _unpack_batch
from positronixlab.tasks.masks import (
    AblationMode,
    BiasMode,
    MaskApplier,
    SubnetworkMask,
    exclusive_masks,
)
from positronixlab.utils.telemetry import ResourceMonitor
from positronixlab.utils.utils import save_data


def resolve_split_loader(source: Any, split: str) -> Iterable[Any] | None:
    """Return the ``split`` (``"train"``/``"val"``/``"test"``) loader of a provider or subtask.

    Supports ``DataProvider`` / ``SubtaskSplit`` (``train_loader()`` etc. methods or
    ``train``/``val``/``test`` properties) and plain objects exposing a ``split`` attribute.
    Returns ``None`` if the split does not exist.
    """
    method = getattr(source, f"{split}_loader", None)
    if callable(method):
        built: Any = method()
        if built is not None:
            return built
    loader: Any = getattr(source, split, None)
    return None if callable(loader) else loader


def default_eval_accuracy(model: nn.Module, dataloader: Iterable[Any]) -> float:
    """Compute top-1 accuracy on ``dataloader`` (supports 2- and 3-tuple batches)."""
    was_training = model.training
    model.eval()
    first_param = next(model.parameters(), None)
    device = first_param.device if first_param is not None else torch.device("cpu")
    correct, total = 0, 0
    try:
        with torch.no_grad():
            for batch in dataloader:
                x, y = _unpack_batch(batch)
                x, y = x.to(device), y.to(device)
                logits = model(x)
                preds = logits.argmax(dim=-1)
                correct += int((preds == y).sum().item())
                total += int(y.numel())
    finally:
        model.train(was_training)
    return correct / max(1, total)


def make_accuracy_fn(
    dp: Any,
    subtask: str | None = None,
) -> Callable[[nn.Module, Iterable[Any]], float]:
    """Return a task-appropriate accuracy function supporting both integer and multi-digit modes.

    Handles ``AddMulDataProvider`` and ``TupleArithmeticDataProvider`` in
    ``target_mode="digits"`` as well as standard classification tasks.
    """
    from positronixlab.dataprovider.addmul_dataprovider import (
        AddMulDataProvider,
        addmul_exact_accuracy,
    )
    from positronixlab.dataprovider.tuple_arithmetic_dataprovider import (
        TupleArithmeticDataProvider,
        tuple_arithmetic_accuracy,
    )

    target_mode = getattr(dp, "target_mode", "integer")

    def _eval(model: nn.Module, dataloader: Iterable[Any]) -> float:
        was_training = model.training
        model.eval()
        first_param = next(model.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")
        eff_subtask = subtask or getattr(dataloader, "subtask", None)
        total_correct = 0.0
        total_items = 0
        try:
            with torch.no_grad():
                for batch in dataloader:
                    x, y = _unpack_batch(batch)
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    logits = model(x)
                    bsz = int(y.shape[0])
                    if target_mode == "digits" and isinstance(dp, AddMulDataProvider):
                        acc = addmul_exact_accuracy(logits, y)
                        total_correct += acc * bsz
                    elif target_mode == "digits" and isinstance(dp, TupleArithmeticDataProvider):
                        scores = tuple_arithmetic_accuracy(
                            logits,
                            y,
                            n_tuples=dp.n_tuples,
                            n_digits=dp.n_digits,
                        )
                        key = eff_subtask if (eff_subtask and eff_subtask in scores) else "total"
                        total_correct += scores[key] * bsz
                    else:
                        preds = logits.argmax(dim=-1)
                        total_correct += float((preds == y).sum().item())
                    total_items += bsz
        finally:
            model.train(was_training)
        return total_correct / max(1, total_items)

    return _eval


def resolve_subtask_criterion(dp: Any, subtask: str | None = None) -> nn.Module:
    """Return the exact task criterion (respecting single-tuple restriction for ``TupleArithmetic``)."""
    from positronixlab.dataprovider.tuple_arithmetic_dataprovider import (
        TupleArithmeticDataProvider,
        TupleArithmeticLoss,
    )

    if (
        subtask is not None
        and getattr(dp, "target_mode", "integer") == "digits"
        and isinstance(dp, TupleArithmeticDataProvider)
        and subtask.startswith("tuple_")
    ):
        t_idx = int(subtask.split("_", 1)[1])
        return TupleArithmeticLoss(
            n_tuples=dp.n_tuples,
            n_digits=dp.n_digits,
            restrict_tuple=t_idx,
        )
    return getattr(dp, "criterion", None) or nn.CrossEntropyLoss()


MaskPolicy = Literal["single", "split", "both"]
"""How masks are used in the two tests.

- ``single``: one mask per task for both tests (retain it; ablate it).
- ``split``: retain the task's mask; ablate only its exclusive part (what no other task's mask
  of the same method contains, see :func:`exclusive_masks`). Same rule for every method.
- ``both``: evaluate each mask under both policies (``split`` rows are the primary ones).
"""
ABLATE_MODES: frozenset[str] = frozenset({"zero_ablate", "random_ablate"})
# Random controls of the ablation: as many units / weights as the ablated set (the split
# part under ``split``), zeroed at random (``randomly_sampled``) or outside the mask
# (``complement_sampled``). A guided mask should hurt its target more than either.
SAMPLED_MODES: frozenset[str] = frozenset({"randomly_sampled", "complement_sampled"})


def _counted_weights(model: nn.Module, mask: SubnetworkMask) -> dict[str, tuple[nn.Module, torch.Tensor]]:
    """``{name: (module, weight)}`` of the counted layers: every ``nn.Linear`` / conv (output
    layer included), plus any other masked module with a weight."""
    out: dict[str, tuple[nn.Module, torch.Tensor]] = {}
    for name, mod in model.named_modules():
        weight = getattr(mod, "weight", None)
        counted = isinstance(mod, (nn.Linear, nn.modules.conv._ConvNd)) or name in mask.masks
        if counted and isinstance(weight, torch.Tensor):
            out[name] = (mod, weight)
    return out


def _active_weight_count(mask: SubnetworkMask, model: nn.Module) -> tuple[int, int]:
    """``(active, total)`` weights, counted as Csordás et al. and Lepori et al. do.

    ``total``: every weight of every ``nn.Linear`` / conv layer, output layer included, biases
    excluded. Weight masks: the 1s of the mask, unmasked layers count in full. Unit masks: a
    silenced unit prunes its incoming weights (its row) and its outgoing weights (its column in
    the layer that consumes it, ``modularobserver.infer_unit_consumers``; none across a
    residual add, where the skip path still carries the input).
    """
    layers = _counted_weights(model, mask)
    total = sum(int(w.numel()) for _, w in layers.values())
    if mask.granularity == "weight":
        active = 0
        for name, (_, w) in layers.items():
            w_m = mask.masks.get(name)
            active += int(w_m.sum().item()) if w_m is not None and w_m.numel() == w.numel() else int(w.numel())
        return active, total

    from positronixlab.modularobserver.readout import infer_unit_consumers

    unit_masks = {n: m.reshape(-1).bool().cpu() for n, m in mask.masks.items()}
    col_masks: dict[str, torch.Tensor] = {}
    for producer, uc in infer_unit_consumers(model, list(unit_masks)).items():
        col_masks[uc.consumer] = unit_masks[producer].repeat_interleave(uc.features_per_unit)
    active = 0
    for name, (mod, w) in layers.items():
        if type(mod).__name__ == "Conv1D" and w.ndim == 2:  # HF Conv1D: (in, out)
            n_out, n_in = int(w.shape[1]), int(w.shape[0])
        else:
            n_out, n_in = int(w.shape[0]), int(w.shape[1]) if w.ndim > 1 else 1
        per = int(w.numel()) // max(n_out * n_in, 1)
        rows = unit_masks.get(name)
        cols = col_masks.get(name)
        n_rows = int(rows.sum().item()) if rows is not None and rows.numel() == n_out else n_out
        n_cols = int(cols.sum().item()) if cols is not None and cols.numel() == n_in else n_in
        active += n_rows * n_cols * per
    return active, total


def _mask_counts(mask: SubnetworkMask, model: nn.Module) -> dict[str, Any]:
    """Unit-level and weight-level active counts & sparsities.

    Units: the mask's layers (weight masks: a unit is active while any of its weights is).
    Weights: see :func:`_active_weight_count`.
    """
    unit_mask = mask.to_unit_mask(model=model)
    active_units = int(unit_mask.l0())
    total_units = int(unit_mask.max_l0())
    active_weights, total_weights = _active_weight_count(mask, model)
    return {
        "active_units": active_units,
        "total_units": total_units,
        "masked_units": total_units - active_units,
        "unit_sparsity": float(unit_mask.sparsity()),
        "active_weights": active_weights,
        "total_weights": total_weights,
        "masked_weights": total_weights - active_weights,
        "weight_sparsity": 1.0 - active_weights / total_weights if total_weights else 0.0,
    }


@dataclass
class SubnetworkEvalResult:
    """Single-mask evaluation record (accuracy vs. masked neurons/weights)."""

    method: str
    subtask: str
    mask_name: str
    granularity: str
    baseline_accuracy: float
    retain_accuracy: float | None = None
    zero_ablate_accuracy: float | None = None
    random_ablate_accuracy: float | None = None
    randomly_sampled_accuracy: float | None = None
    complement_sampled_accuracy: float | None = None
    off_target_zero_ablate: dict[str, float] = field(default_factory=dict)
    # accuracy on every atomic label (``compare_methods(label_loaders=...)``), mask retained /
    # ablated: the inputs of the Lepori, Csordás and class-removal metrics
    retain_by_label: dict[str, float] = field(default_factory=dict)
    zero_ablate_by_label: dict[str, float] = field(default_factory=dict)
    active_units: int = 0
    total_units: int = 0
    masked_units: int = 0
    unit_sparsity: float = 0.0
    active_weights: int = 0
    total_weights: int = 0
    masked_weights: int = 0
    weight_sparsity: float = 0.0
    mask_policy: str = "single"
    ablate_active_units: int = 0  # units zeroed by the ablation modes (= active_units for single)
    ablate_active_weights: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def selectivity(self) -> float | None:
        """Double-dissociation selectivity: off-target preservation minus target drop under zero_ablate."""
        if self.zero_ablate_accuracy is None or not self.off_target_zero_ablate:
            return None
        mean_off = sum(self.off_target_zero_ablate.values()) / len(self.off_target_zero_ablate)
        return mean_off - self.zero_ablate_accuracy

    def to_flat_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["selectivity"] = self.selectivity
        row["off_target_zero_ablate"] = json.dumps(self.off_target_zero_ablate, sort_keys=True)
        row["retain_by_label"] = json.dumps(self.retain_by_label, sort_keys=True)
        row["zero_ablate_by_label"] = json.dumps(self.zero_ablate_by_label, sort_keys=True)
        row["metadata"] = json.dumps(self.metadata, sort_keys=True, default=str)
        return row


@dataclass
class BenchmarkReport:
    """Structured output of :class:`ModularityBenchmark`."""

    dataset_name: str
    model_arch: str
    baselines: dict[str, float]
    results: list[SubnetworkEvalResult] = field(default_factory=list)
    alignments: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    # majority-class rate per split; class_removal atoms: of the pooled atoms (atom_chance)
    chance: dict[str, float] = field(default_factory=dict)
    protocol: dict[str, Any] = field(default_factory=dict)  # kind, atoms, composites, removed
    mask_overlaps: list[dict[str, Any]] = field(default_factory=list)
    primary_policy: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "model_arch": self.model_arch,
            "baselines": dict(self.baselines),
            "chance": dict(self.chance),
            "protocol": dict(self.protocol),
            "primary_policy": self.primary_policy,
            "results": [asdict(r) for r in self.results],
            "alignments": list(self.alignments),
            "mask_overlaps": list(self.mask_overlaps),
            "metadata": dict(self.metadata),
        }

    def summary_metrics(self) -> dict[str, float]:
        """Aggregate scalar metrics per method (directly usable by Ax HPO)."""
        by_method: dict[str, list[SubnetworkEvalResult]] = {}
        for r in self.results:
            by_method.setdefault(r.method, []).append(r)

        summary: dict[str, float] = {}
        grouped: dict[str, list[SubnetworkEvalResult]] = {}
        for method, rows in by_method.items():
            policies = {r.mask_policy for r in rows}
            primary = self.primary_policy if self.primary_policy in policies else (
                "split" if "split" in policies else next(iter(policies))
            )
            for r in rows:
                # Primary-policy rows keep the method name; the other policy gets a suffix
                # (``_single`` / ``_split``) so both stay visible.
                key = method if r.mask_policy == primary else f"{method}_{r.mask_policy}"
                grouped.setdefault(key, []).append(r)
        for method, rows in grouped.items():
            ret = [r.retain_accuracy for r in rows if r.retain_accuracy is not None]
            abl = [r.zero_ablate_accuracy for r in rows if r.zero_ablate_accuracy is not None]
            sel = [r.selectivity for r in rows if r.selectivity is not None]
            if ret:
                summary[f"{method}_retain_acc"] = sum(ret) / len(ret)
            ratio = [
                r.retain_accuracy / r.baseline_accuracy
                for r in rows
                if r.retain_accuracy is not None and r.baseline_accuracy > 0
            ]
            if ratio:  # each method's own retention (share of the unmasked accuracy kept)
                summary[f"{method}_retention_ratio"] = sum(ratio) / len(ratio)
            if abl:
                summary[f"{method}_zero_ablate_acc"] = sum(abl) / len(abl)
            summary.update(_sampled_control_metrics(method, rows))
            if sel:
                summary[f"{method}_selectivity"] = sum(sel) / len(sel)
            summary[f"{method}_unit_sparsity"] = sum(r.unit_sparsity for r in rows) / len(rows)
            summary[f"{method}_weight_sparsity"] = sum(r.weight_sparsity for r in rows) / len(rows)
            for name, value in protocol_metrics(rows, self.protocol, self.baselines, self.chance).items():
                summary[f"{method}_{name}"] = value
        for method, vals in _overlap_means(self.mask_overlaps).items():
            for name, value in vals.items():
                summary[f"{method}_{name}"] = value
        return summary

    def save_json(self, path: str | Path, **kwargs: Any) -> Path:
        out = Path(path)
        kwargs.setdefault("indent", 2)
        kwargs.setdefault("sort_keys", True)
        kwargs.setdefault("default", str)
        save_data(str(out), self.to_dict(), **kwargs)
        return out

    def save_csv(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = [r.to_flat_dict() for r in self.results]
        if not rows:
            out.write_text("", encoding="utf-8")
            return out
        fieldnames = list(rows[0].keys())
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return out


def _sampled_control_metrics(method: str, rows: Sequence[SubnetworkEvalResult]) -> dict[str, float]:
    """Random controls of one method's rows: mean accuracy with a same-size random set
    ablated (``randomly_sampled_acc``) or one drawn outside the mask (``complement_sampled_acc``),
    the target drop the guided ablation adds over the random one (``ablate_vs_random`` /
    ``ablate_vs_complement`` = control - guided accuracy, > 0 when the mask matters more than
    its size), and the share of masks the complement control could run on
    (``complement_sampled_run_frac``: a mask over half a layer has no same-size complement)."""
    out: dict[str, float] = {}
    for mode in sorted(SAMPLED_MODES):
        accs = [(r, getattr(r, f"{mode}_accuracy")) for r in rows]
        done = [float(v) for _, v in accs if v is not None]
        tried = [r for r, v in accs if v is not None or mode in r.metadata.get("mode_errors", {})]
        if done:
            out[f"{method}_{mode}_acc"] = sum(done) / len(done)
            gaps = [float(v) - float(r.zero_ablate_accuracy) for r, v in accs if v is not None and r.zero_ablate_accuracy is not None]
            if gaps:
                suffix = "random" if mode == "randomly_sampled" else "complement"
                out[f"{method}_ablate_vs_{suffix}"] = sum(gaps) / len(gaps)
        if mode == "complement_sampled" and tried:
            out[f"{method}_complement_sampled_run_frac"] = len(done) / len(tried)
    return out


LEPORI_VALID_ACCURACY = 0.9
"""Lepori et al.: a subnetwork counts only if it reaches this accuracy on its own task."""


def majority_rate(loader: Iterable[Any]) -> float:
    """Chance level of a split: the frequency of its most common target (rows for
    multi-output targets, e.g. digit tuples; for a subtask scored on part of the row, such as
    one tuple position, this underestimates chance). NaN if the batches carry no targets."""
    ys: list[torch.Tensor] = []
    try:
        for batch in loader:
            y = _unpack_batch(batch)[1]
            ys.append(y.detach().cpu().reshape(y.shape[0], -1))
    except (TypeError, AttributeError, IndexError):  # loaders without (x, y) batches
        return math.nan
    if not ys:
        return math.nan
    y_all = torch.cat(ys)
    _, counts = torch.unique(y_all, dim=0, return_counts=True)
    return float(counts.max()) / float(y_all.shape[0])


def atom_chance(atom_loaders: Mapping[str, Iterable[Any]], kind: str | None) -> dict[str, float]:
    """Chance level of each atom split where the split alone would give the wrong one.

    ``class_removal`` atoms are the classes of one classification task: the split of class c
    holds only class c, so its own majority rate is 1.0, and clamping accuracies to
    [chance, 1] would make every Lepori score 0. Their chance is the majority rate of the
    whole task (the atoms pooled), e.g. ~0.11 on MNIST. Other kinds (``pair``: each atom is
    its own task) keep the split's own rate: returns {}.
    """
    if kind != "class_removal" or not atom_loaders:
        return {}
    pooled = majority_rate(itertools.chain.from_iterable(atom_loaders.values()))
    return dict.fromkeys(atom_loaders, pooled)


def _mean(vals: Iterable[float]) -> float | None:
    v = [float(x) for x in vals]
    return sum(v) / len(v) if v else None


def protocol_metrics(
    rows: Sequence[SubnetworkEvalResult],
    protocol: Mapping[str, Any],
    baselines: Mapping[str, float],
    chance: Mapping[str, float],
) -> dict[str, float]:
    """The SOTA papers' metrics for one method's rows (one mask policy), averaged over masks.

    Atom rows (subtask = an atom, scored on every atom), for every ``kind`` with >= 2 atoms
    (on ``class_removal`` the atoms are the classes: ablating class c's mask, other classes vs c):

    - ``lepori_score``: ablated model, mean accuracy on the other atoms minus on the target
      atom, accuracies clamped to [chance, 1] (Lepori et al. 2023);
    - ``subnet_diff``: retained subnetwork, target minus mean other accuracy;
    - ``lepori_valid_frac``: share of masks whose subnetwork reaches 90% on its target;
    - ``csordas_{target,other}_{retain,ablate}``: Csordás et al. Table 1 layout (task A / B
      accuracy with mask A, and with mask A removed).

    ``class_removal`` also (rows ``without_c``, retained, scored per class; Csordás et al. §5):

    - ``cr_target_drop``: relative accuracy drop on the removed class c;
    - ``cr_other_max_drop``: largest relative drop on any other class;
    - ``cr_drop_ratio``: their ratio (0 = only the removed class is affected).
    """
    kind = protocol.get("kind")
    atoms = list(protocol.get("atoms") or [])
    out: dict[str, float] = {}
    if len(atoms) >= 2:
        acc: dict[str, list[float]] = {}
        for r in rows:
            t = r.subtask
            if t not in atoms:
                continue
            others = [a for a in atoms if a != t]
            ret, abl = r.retain_by_label, r.zero_ablate_by_label
            if abl and t in abl and all(o in abl for o in others):

                def clamp(label: str, value: float) -> float:
                    ch = float(chance.get(label, 0.0))
                    return min(max(value, ch if math.isfinite(ch) else 0.0), 1.0)

                other_abl = sum(clamp(o, abl[o]) for o in others) / len(others)
                acc.setdefault("lepori_score", []).append(other_abl - clamp(t, abl[t]))
                acc.setdefault("csordas_target_ablate", []).append(abl[t])
                acc.setdefault("csordas_other_ablate", []).append(sum(abl[o] for o in others) / len(others))
            if ret and t in ret and all(o in ret for o in others):
                other_ret = sum(ret[o] for o in others) / len(others)
                acc.setdefault("subnet_diff", []).append(ret[t] - other_ret)
                acc.setdefault("lepori_valid_frac", []).append(float(ret[t] >= LEPORI_VALID_ACCURACY))
                acc.setdefault("csordas_target_retain", []).append(ret[t])
                acc.setdefault("csordas_other_retain", []).append(other_ret)
        out = {k: float(sum(v) / len(v)) for k, v in acc.items() if v}
    if kind == "class_removal":
        removed = dict(protocol.get("removed") or {})
        tgt, oth, ratio = [], [], []
        for r in rows:
            c = removed.get(r.subtask)
            if c is None or not r.retain_by_label:
                continue
            drops = {
                k: (float(baselines[k]) - v) / float(baselines[k])
                for k, v in r.retain_by_label.items()
                if float(baselines.get(k, 0.0)) > 0
            }
            if c not in drops:
                continue
            others = [d for k, d in drops.items() if k != c]
            tgt.append(drops[c])
            if others:
                oth.append(max(others))
                if drops[c] > 0:
                    ratio.append(max(others) / drops[c])
        for name, vals in (("cr_target_drop", tgt), ("cr_other_max_drop", oth), ("cr_drop_ratio", ratio)):
            m = _mean(vals)
            if m is not None:
                out[name] = m
    return out


def atom_mask_overlaps(method: str, masks: Mapping[str, SubnetworkMask], atoms: Sequence[str]) -> list[dict[str, Any]]:
    """Csordás et al. mask overlap between every pair of atom masks of one method: IoU and
    IoMin, overall and per layer, at the masks' own granularity."""
    names = [a for a in atoms if a in masks]
    out: list[dict[str, Any]] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ma, mb = masks[a], masks[b]
            if ma.granularity != mb.granularity:
                continue
            try:
                out.append(
                    {
                        "method": method,
                        "a": a,
                        "b": b,
                        "granularity": ma.granularity,
                        "iou": float(ma.iou(mb)),
                        "iomin": float(ma.iomin(mb)),
                        "per_layer_iou": ma.per_layer_iou(mb),
                        "per_layer_iomin": ma.per_layer_iomin(mb),
                    }
                )
            except ValueError:  # no common layer
                continue
    return out


def _overlap_means(overlaps: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    by: dict[str, dict[str, list[float]]] = {}
    for o in overlaps:
        d = by.setdefault(str(o["method"]), {"atom_iou": [], "atom_iomin": []})
        d["atom_iou"].append(float(o["iou"]))
        d["atom_iomin"].append(float(o["iomin"]))
    return {m: {k: sum(v) / len(v) for k, v in d.items() if v} for m, d in by.items()}


class ModularityBenchmark:
    """Head-to-head compositionality evaluator for Atlas, Csordas, and NeuroSurgeon masks."""

    def __init__(
        self,
        eval_fn: Callable[[nn.Module, Iterable[Any]], float] = default_eval_accuracy,
        modes: Sequence[AblationMode] = ("retain", "zero_ablate"),
        bias_mode: BiasMode = "keep",
        seed: int = 42,
        mask_policy: MaskPolicy = "single",
        ablate_norm: bool = False,
        primary_policy: Literal["single", "split"] | None = None,
    ) -> None:
        if mask_policy not in ("single", "split", "both"):
            raise ValueError(f"mask_policy must be 'single', 'split' or 'both', got {mask_policy!r}")
        self.mask_policy: MaskPolicy = mask_policy
        # With mask_policy="both": the policy whose rows keep the method name in the summary
        # (default "split"); the protocol a preset reproduces decides it.
        self.primary_policy = primary_policy
        self.eval_fn = eval_fn
        self.modes = tuple(modes)
        self.bias_mode: BiasMode = bias_mode
        self.seed = seed
        self.ablate_norm = bool(ablate_norm)  # see MaskApplier(ablate_norm=...)

    def evaluate_mask(
        self,
        model: nn.Module,
        mask: SubnetworkMask,
        target_loader: Iterable[Any],
        *,
        method: str,
        subtask: str,
        baseline_accuracy: float | None = None,
        off_target_loaders: dict[str, Iterable[Any]] | None = None,
        bias_mode: BiasMode | None = None,
        ablate_mask: SubnetworkMask | None = None,
        mask_policy: str = "single",
        label_loaders: Mapping[str, Iterable[Any]] | None = None,
    ) -> SubnetworkEvalResult:
        """Evaluate a single ``SubnetworkMask`` on ``target_loader`` (and optional off-target splits).

        ``ablate_mask`` (default: ``mask``) is what the ablation modes zero; the other modes and
        the sparsity counts use ``mask``. ``label_loaders`` (atomic labels): ``retain`` and
        ``zero_ablate`` are also scored on each of them (``retain_by_label`` /
        ``zero_ablate_by_label``; the target's own score is reused when it is one of them).
        """
        base_acc = (
            float(baseline_accuracy)
            if baseline_accuracy is not None
            else float(self.eval_fn(model, target_loader))
        )
        counts = _mask_counts(mask, model)

        ablate = mask if ablate_mask is None else ablate_mask
        ablate_counts = counts if ablate_mask is None else _mask_counts(ablate_mask, model)

        mode_scores: dict[str, float | None] = {
            "retain": None,
            "zero_ablate": None,
            "random_ablate": None,
            "randomly_sampled": None,
            "complement_sampled": None,
        }
        off_target_scores: dict[str, float] = {}
        by_label: dict[str, dict[str, float]] = {"retain": {}, "zero_ablate": {}}
        mode_errors: dict[str, str] = {}

        resolved_bias_mode = self.bias_mode if bias_mode is None else bias_mode
        for mode in self.modes:
            try:
                mode_mask = ablate if mode in ABLATE_MODES or mode in SAMPLED_MODES else mask
                applier = MaskApplier(
                    model,
                    mode_mask,
                    mode=mode,
                    bias_mode=resolved_bias_mode,
                    seed=self.seed,
                    ablate_norm=self.ablate_norm,
                )
                applier.__enter__()
            except ValueError as exc:
                if mode != "complement_sampled":
                    raise
                # Mask covers > 50 % of a layer: no complement sample of equal size exists
                # (NeuroSurgeon raises too). Record it instead of aborting the whole run.
                mode_errors[mode] = str(exc)
                continue
            try:
                target_acc = float(self.eval_fn(model, target_loader))
                mode_scores[mode] = target_acc
                if mode in by_label and label_loaders:
                    for label, label_loader in label_loaders.items():
                        by_label[mode][label] = (
                            target_acc if label == subtask else float(self.eval_fn(model, label_loader))
                        )
                if mode == "zero_ablate" and off_target_loaders:
                    for other_name, other_loader in off_target_loaders.items():
                        if other_name == subtask:
                            continue
                        known = by_label["zero_ablate"].get(other_name)
                        off_target_scores[other_name] = (
                            known if known is not None else float(self.eval_fn(model, other_loader))
                        )
            finally:
                applier.__exit__(None, None, None)

        metadata = dict(mask.metadata)
        if mode_errors:
            metadata["mode_errors"] = mode_errors
        return SubnetworkEvalResult(
            method=method,
            subtask=subtask,
            mask_name=mask.name,
            granularity=mask.granularity,
            baseline_accuracy=base_acc,
            retain_accuracy=mode_scores["retain"],
            zero_ablate_accuracy=mode_scores["zero_ablate"],
            random_ablate_accuracy=mode_scores["random_ablate"],
            randomly_sampled_accuracy=mode_scores["randomly_sampled"],
            complement_sampled_accuracy=mode_scores["complement_sampled"],
            off_target_zero_ablate=off_target_scores,
            retain_by_label=by_label["retain"],
            zero_ablate_by_label=by_label["zero_ablate"],
            mask_policy=mask_policy,
            ablate_active_units=int(ablate_counts["active_units"]),
            ablate_active_weights=int(ablate_counts["active_weights"]),
            metadata=metadata,
            **counts,
        )

    def compare_methods(
        self,
        model: nn.Module,
        masks_by_method: dict[str, dict[str, SubnetworkMask | Sequence[SubnetworkMask]]],
        subtask_loaders: dict[str, Iterable[Any]],
        *,
        dataset_name: str = "unknown",
        model_arch: str = "unknown",
        reference_method: str = "atlas",
        metadata: dict[str, Any] | None = None,
        eval_models: Mapping[str, nn.Module] | None = None,
        label_loaders: Mapping[str, Iterable[Any]] | None = None,
        protocol: Mapping[str, Any] | None = None,
    ) -> BenchmarkReport:
        """Compare multiple discovery methods (supporting single masks or sparsity-sweep sequences).

        ``eval_models`` maps a method name to the model its masks are evaluated on (e.g. the
        random-init model of an :class:`UntrainedModelBaseline`); other methods use ``model``.
        Reported ``baselines`` are always those of ``model``.

        ``label_loaders``: one loader per atomic label (``SubtaskProtocol.atoms``). Masks keyed
        by an atom are evaluated too; every mask is scored on every atom (retained and
        ablated); an atom mask's off-target labels (selectivity) are the other atoms; the
        ``split`` policy takes exclusive parts among atom masks and among the other masks
        separately. ``protocol``: ``{"kind", "atoms", "composites", "removed"}`` (names only),
        for the SOTA metrics of :func:`protocol_metrics`. Without ``label_loaders`` the
        behaviour is unchanged (off-target = every other subtask).
        """
        atom_loaders = dict(label_loaders or {})
        loaders = {**dict(subtask_loaders), **atom_loaders}
        baselines = {
            subtask: float(self.eval_fn(model, loader))
            for subtask, loader in loaders.items()
        }
        chance = {name: majority_rate(loader) for name, loader in loaders.items()}
        chance.update(atom_chance(atom_loaders, (protocol or {}).get("kind")))
        eval_models = dict(eval_models or {})

        results: list[SubnetworkEvalResult] = []
        primary_masks: dict[str, dict[str, SubnetworkMask]] = {}
        policies = {"single": ("single",), "split": ("split",), "both": ("split", "single")}[self.mask_policy]

        for method, per_subtask in masks_by_method.items():
            lists: dict[str, list[SubnetworkMask]] = {
                subtask: ([m] if isinstance(m, SubnetworkMask) else list(m))
                for subtask, m in per_subtask.items()
                if subtask in loaders
            }
            lists = {k: v for k, v in lists.items() if v}
            primary_masks[method] = {k: v[0] for k, v in lists.items()}
            # Exclusive parts per sweep index: index i of each task against index i of the others
            # (their first mask when a sweep is shorter).
            n_idx = max((len(v) for v in lists.values()), default=0)
            exclusive_at: list[dict[str, SubnetworkMask]] = []
            if "split" in policies:
                groups = (
                    [[k for k in lists if k in atom_loaders], [k for k in lists if k not in atom_loaders]]
                    if atom_loaders
                    else [list(lists)]
                )
                for i in range(n_idx):
                    excl: dict[str, SubnetworkMask] = {}
                    for group in groups:
                        if group:
                            excl.update(
                                exclusive_masks({k: lists[k][i] if i < len(lists[k]) else lists[k][0] for k in group})
                            )
                    exclusive_at.append(excl)
            m_model = eval_models.get(method, model)
            for subtask, mask_list in lists.items():
                m_base = (
                    baselines[subtask]
                    if m_model is model
                    else float(self.eval_fn(m_model, loaders[subtask]))
                )
                if atom_loaders:
                    off_target = atom_loaders if subtask in atom_loaders else None
                else:
                    off_target = subtask_loaders
                for i, mask in enumerate(mask_list):
                    for policy in policies:
                        results.append(
                            self.evaluate_mask(
                                m_model,
                                mask,
                                loaders[subtask],
                                method=method,
                                subtask=subtask,
                                baseline_accuracy=m_base,
                                off_target_loaders=off_target,
                                ablate_mask=exclusive_at[i][subtask] if policy == "split" else None,
                                mask_policy=policy,
                                label_loaders=atom_loaders or None,
                            )
                        )

        # Cross-method alignment against reference_method (unit & weight IoU)
        alignments: list[dict[str, Any]] = []
        ref_map = primary_masks.get(reference_method, {})
        for method, primary_per_subtask in primary_masks.items():
            if method == reference_method:
                continue
            for subtask, other_mask in primary_per_subtask.items():
                ref_mask = ref_map.get(subtask)
                if ref_mask is None:
                    continue
                ref_u, oth_u = ref_mask.to_unit_mask(), other_mask.to_unit_mask()
                ref_w, oth_w = ref_mask.to_weight_mask(model), other_mask.to_weight_mask(model)
                alignments.append(
                    {
                        "reference_method": reference_method,
                        "other_method": method,
                        "subtask": subtask,
                        "unit_iou": float(ref_u.iou(oth_u)),
                        "weight_iou": float(ref_w.iou(oth_w)),
                        "unit_overlap": float(ref_u.overlap_fraction(oth_u)),
                        "weight_overlap": float(ref_w.overlap_fraction(oth_w)),
                    }
                )

        proto = dict(protocol or {})
        if atom_loaders and "atoms" not in proto:
            proto["atoms"] = list(atom_loaders)
        overlaps: list[dict[str, Any]] = []
        for method, prim in primary_masks.items():
            overlaps.extend(atom_mask_overlaps(method, prim, list(proto.get("atoms") or [])))

        return BenchmarkReport(
            dataset_name=dataset_name,
            model_arch=model_arch,
            baselines=baselines,
            results=results,
            alignments=alignments,
            metadata={**dict(metadata or {}), "mask_policy": self.mask_policy},
            chance=chance,
            protocol=proto,
            mask_overlaps=overlaps,
            primary_policy=self.primary_policy,
        )


def compute_mask_sharing(
    masks: Mapping[str, SubnetworkMask],
    full_mask: SubnetworkMask | None = None,
) -> dict[str, Any]:
    """Csordas et al. (ICLR 2021) multi-task mask sharing & remaining-vs-full metrics.

    For each subtask ``i``:
        ``sharing(i) = |M_i & (OR_{j != i} M_j)| / |M_i|``
    """
    names = list(masks.keys())
    per_subtask: dict[str, float] = {}
    remaining_vs_full: dict[str, float] = {}

    for name in names:
        m_i = masks[name]
        others = [masks[other] for other in names if other != name]
        if not others:
            per_subtask[name] = 0.0
        else:
            union_others = others[0]
            for other_m in others[1:]:
                union_others = union_others | other_m
            per_subtask[name] = float(m_i.overlap_fraction(union_others))

        if full_mask is not None:
            full_l0 = full_mask.l0()
            if full_l0 == 0:
                remaining_vs_full[name] = 0.0
            else:
                remaining_vs_full[name] = float((m_i & full_mask).l0()) / float(full_l0)

    mean_sharing = sum(per_subtask.values()) / max(1, len(per_subtask))
    out: dict[str, Any] = {
        "per_subtask": per_subtask,
        "mean_sharing": float(mean_sharing),
    }
    if full_mask is not None:
        out["remaining_vs_full"] = remaining_vs_full
    return out


def evaluate_stability(
    discoverer_factory: Callable[[int], SubnetworkDiscoverer],
    model: nn.Module,
    dataloader: Iterable[Any],
    seeds: Sequence[int] = (0, 1, 2),
    target_layers: list[str] | None = None,
) -> dict[str, Any]:
    """Csordas et al. seed-to-seed stability IoU across independent discovery runs."""
    masks: list[SubnetworkMask] = []
    for seed in seeds:
        disc = discoverer_factory(int(seed))
        masks.append(
            disc.discover(
                model,
                dataloader,
                target_layers=target_layers,
                mask_name=f"seed_{seed}",
            )
        )

    native_ious: list[float] = []
    unit_ious: list[float] = []
    per_layer_acc: dict[str, list[float]] = {}

    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            native_ious.append(float(masks[i].iou(masks[j])))
            unit_ious.append(float(masks[i].to_unit_mask().iou(masks[j].to_unit_mask())))
            for lname, l_iou in masks[i].per_layer_iou(masks[j]).items():
                per_layer_acc.setdefault(lname, []).append(float(l_iou))

    def _stats(vals: list[float]) -> tuple[float, float, float]:
        if not vals:
            return 1.0, 1.0, 0.0
        mean_v = sum(vals) / len(vals)
        var_v = sum((v - mean_v) ** 2 for v in vals) / len(vals)
        return mean_v, min(vals), math.sqrt(var_v)

    mean_iou, min_iou, std_iou = _stats(native_ious)
    unit_mean_iou, unit_min_iou, unit_std_iou = _stats(unit_ious)
    per_layer_stability = {
        lname: sum(vals) / len(vals) for lname, vals in per_layer_acc.items()
    }
    return {
        "seeds": list(seeds),
        "mean_iou": mean_iou,
        "min_iou": min_iou,
        "std_iou": std_iou,
        "unit_mean_iou": unit_mean_iou,
        "unit_min_iou": unit_min_iou,
        "unit_std_iou": unit_std_iou,
        "per_layer_stability": per_layer_stability,
    }


def evaluate_half_mask_control(
    model: nn.Module,
    mask: SubnetworkMask,
    target_loader: Iterable[Any],
    eval_fn: Callable[[nn.Module, Iterable[Any]], float] = default_eval_accuracy,
    *,
    mode: AblationMode = "retain",
    bias_mode: BiasMode = "keep",
    seed: int = 42,
) -> dict[str, float]:
    """Csordas et al. half-mask control: evaluate full vs. first-half vs. second-half masked layers."""
    topo_keys = [name for name, _ in model.named_modules() if name in mask.masks]
    if not topo_keys:
        topo_keys = list(mask.masks.keys())
    split_idx = max(1, len(topo_keys) // 2)
    first_keys = set(topo_keys[:split_idx])
    second_keys = set(topo_keys[split_idx:])

    first_mask = SubnetworkMask(
        name=f"{mask.name}_first_half",
        granularity=mask.granularity,
        masks={k: mask.masks[k] for k in topo_keys if k in first_keys},
        metadata=dict(mask.metadata),
    )
    second_mask = SubnetworkMask(
        name=f"{mask.name}_second_half",
        granularity=mask.granularity,
        masks={k: mask.masks[k] for k in topo_keys if k in second_keys},
        metadata=dict(mask.metadata),
    )

    with MaskApplier(model, mask, mode=mode, bias_mode=bias_mode, seed=seed):
        full_acc = float(eval_fn(model, target_loader))

    if first_mask.masks:
        with MaskApplier(model, first_mask, mode=mode, bias_mode=bias_mode, seed=seed):
            first_acc = float(eval_fn(model, target_loader))
    else:
        first_acc = float(eval_fn(model, target_loader))

    if second_mask.masks:
        with MaskApplier(model, second_mask, mode=mode, bias_mode=bias_mode, seed=seed):
            second_acc = float(eval_fn(model, target_loader))
    else:
        second_acc = float(eval_fn(model, target_loader))

    return {
        "full": full_acc,
        "first_half": first_acc,
        "second_half": second_acc,
    }


def compute_confusion_delta(
    cm_untainted: torch.Tensor | Sequence[Sequence[float]],
    cm_masked: torch.Tensor | Sequence[Sequence[float]],
    removed_class: int,
) -> dict[str, float]:
    """Compute class-removal confusion matrix delta metrics (zero-row safe)."""
    c0 = torch.as_tensor(cm_untainted, dtype=torch.float64)
    c1 = torch.as_tensor(cm_masked, dtype=torch.float64)
    if c0.ndim != 2 or c0.shape != c1.shape or c0.shape[0] != c0.shape[1]:
        raise ValueError(f"Expected matching square confusion matrices, got {tuple(c0.shape)} and {tuple(c1.shape)}")
    n_classes = int(c0.shape[0])
    if not (0 <= removed_class < n_classes):
        raise ValueError(f"removed_class {removed_class} out of range [0, {n_classes})")

    row_sum0 = c0.sum(dim=1, keepdim=True)
    row_sum1 = c1.sum(dim=1, keepdim=True)
    norm0 = torch.where(row_sum0 > 0, c0 / row_sum0.clamp_min(1.0), torch.zeros_like(c0))
    norm1 = torch.where(row_sum1 > 0, c1 / row_sum1.clamp_min(1.0), torch.zeros_like(c1))

    target_recall_untainted = float(norm0[removed_class, removed_class].item())
    target_recall_masked = float(norm1[removed_class, removed_class].item())
    target_recall_drop = target_recall_untainted - target_recall_masked

    keep_idx = [i for i in range(n_classes) if i != removed_class]
    if keep_idx:
        keep_t = torch.tensor(keep_idx, dtype=torch.long)
        ret_total0 = float(c0[keep_t].sum().item())
        ret_total1 = float(c1[keep_t].sum().item())
        ret_diag0 = float(c0[keep_t, keep_t].sum().item())
        ret_diag1 = float(c1[keep_t, keep_t].sum().item())
        ret_acc0 = ret_diag0 / ret_total0 if ret_total0 > 0 else 0.0
        ret_acc1 = ret_diag1 / ret_total1 if ret_total1 > 0 else 0.0
        retained_acc_delta = ret_acc1 - ret_acc0
        off_target_leakage = float(norm1[keep_t, removed_class].mean().item())
    else:
        retained_acc_delta = 0.0
        off_target_leakage = 0.0

    frobenius_norm = float(torch.linalg.norm(norm1 - norm0, ord="fro").item())
    return {
        "target_recall_untainted": target_recall_untainted,
        "target_recall_masked": target_recall_masked,
        "target_recall_drop": target_recall_drop,
        "retained_acc_delta": retained_acc_delta,
        "off_target_leakage": off_target_leakage,
        "frobenius_norm": frobenius_norm,
    }


class CompositionalAblationBenchmark:
    """Lepori et al. (NeurIPS 2023) 6-split compositional ablation matrix evaluator.

    Protocol (as in the original): masks are discovered on each subroutine's ``discover_split``
    (default ``"train"``) and evaluated on ``eval_split`` (default ``"test"``). Accuracies are
    clamped to ``chance_level`` before differencing (paper footnote 13); ``None`` infers
    ``1 / compositional_dp.num_classes`` (0.25 for 4-way odd-one-out). Discoverers exposing
    :meth:`~positronixlab.tasks.discoverer.SubnetworkDiscoverer.evaluation_model` (e.g.
    :class:`UntrainedModelBaseline`) are evaluated on that model.
    """

    def __init__(
        self,
        eval_fn: Callable[[nn.Module, Iterable[Any]], float] = default_eval_accuracy,
        modes: Sequence[AblationMode] = ("retain", "zero_ablate", "complement_sampled"),
        bias_mode: BiasMode = "keep",
        seed: int = 42,
        chance_level: float | None = None,
    ) -> None:
        self.eval_fn = eval_fn
        self.modes = tuple(modes)
        if "zero_ablate" not in self.modes:
            raise ValueError("CompositionalAblationBenchmark needs 'zero_ablate' in modes (selectivity uses it).")
        self.bias_mode: BiasMode = bias_mode
        self.seed = int(seed)
        self.chance_level = chance_level

    def run(
        self,
        model: nn.Module,
        compositional_dp: Any,
        discoverers: Mapping[str, SubnetworkDiscoverer],
        *,
        target_layers: list[str] | None = None,
        subtask_a: str | None = None,
        subtask_b: str | None = None,
        ablate_a: str | None = None,
        ablate_b: str | None = None,
        discover_split: str = "train",
        eval_split: str = "test",
        dataset_name: str | None = None,
        model_arch: str = "unknown",
    ) -> BenchmarkReport:
        """Discover masks on ``subtask_A`` & ``subtask_B`` and evaluate full set algebra across all splits."""
        matrix_spec: dict[str, list[str]] = (
            dict(compositional_dp.eval_matrix_spec())
            if hasattr(compositional_dp, "eval_matrix_spec")
            else {}
        )
        spec_keys = list(matrix_spec.keys())
        name_a = subtask_a or (spec_keys[0] if len(spec_keys) >= 1 else "subtask_A")
        name_b = subtask_b or (spec_keys[1] if len(spec_keys) >= 2 else "subtask_B")

        def _get_loader(split_name: str, which: str) -> Iterable[Any]:
            loader = resolve_split_loader(compositional_dp.get_subtask(split_name), which)
            if loader is None:
                raise ValueError(f"Subtask '{split_name}' has no '{which}' dataloader.")
            return loader

        eval_splits: list[str] = []
        if hasattr(compositional_dp, "list_subtasks"):
            eval_splits = list(compositional_dp.list_subtasks())
        for targets in matrix_spec.values():
            for t in targets:
                if t not in eval_splits:
                    eval_splits.append(t)
        for req in (name_a, name_b):
            if req not in eval_splits:
                eval_splits.append(req)

        loaders = {s: _get_loader(s, eval_split) for s in eval_splits}
        disc_names = [name_a, name_b] + (["base"] if "base" in eval_splits else [])
        disc_loaders = {s: _get_loader(s, discover_split) for s in disc_names}
        baselines = {s: float(self.eval_fn(model, ldr)) for s, ldr in loaders.items()}

        chance = self.chance_level
        if chance is None:
            n_classes = getattr(compositional_dp, "num_classes", None)
            chance = 1.0 / float(n_classes) if isinstance(n_classes, int) and n_classes > 0 else 0.0

        # Resolve ablate_A / ablate_B split names for double-dissociation selectivity
        abl_a = ablate_a or (f"ablate_{name_a}" if f"ablate_{name_a}" in loaders else ("ablate_A" if "ablate_A" in loaders else name_a))
        abl_b = ablate_b or (f"ablate_{name_b}" if f"ablate_{name_b}" in loaders else ("ablate_B" if "ablate_B" in loaders else name_b))

        bench = ModularityBenchmark(
            eval_fn=self.eval_fn,
            modes=self.modes,
            bias_mode=self.bias_mode,
            seed=self.seed,
        )

        results: list[SubnetworkEvalResult] = []
        compositional_summary: dict[str, dict[str, Any]] = {}
        first_param = next(model.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")

        for method_name, disc in discoverers.items():
            mon = ResourceMonitor(device=device)
            with mon:
                if hasattr(disc, "discover_subtasks"):
                    ref_loader = disc_loaders.get("base", disc_loaders[name_a])
                    sub_masks = disc.discover_subtasks(  # type: ignore[attr-defined]
                        model,
                        ref_loader,
                        {name_a: disc_loaders[name_a], name_b: disc_loaders[name_b]},
                        target_layers=target_layers,
                    )
                    mask_a = sub_masks[name_a]
                    mask_b = sub_masks[name_b]
                else:
                    mask_a = disc.discover(
                        model, disc_loaders[name_a], target_layers=target_layers, mask_name=f"{method_name}_{name_a}"
                    )
                    mask_b = disc.discover(
                        model, disc_loaders[name_b], target_layers=target_layers, mask_name=f"{method_name}_{name_b}"
                    )
            snap = mon.snapshot

            eval_model = disc.evaluation_model(model) if hasattr(disc, "evaluation_model") else model
            method_baselines = (
                baselines
                if eval_model is model
                else {s: float(self.eval_fn(eval_model, ldr)) for s, ldr in loaders.items()}
            )

            algebra_masks: dict[str, SubnetworkMask] = {
                name_a: mask_a,
                name_b: mask_b,
                f"{name_a}_and_{name_b}": mask_a & mask_b,
                f"{name_a}_or_{name_b}": mask_a | mask_b,
                f"{name_a}_minus_{name_b}": mask_a - mask_b,
                f"{name_b}_minus_{name_a}": mask_b - mask_a,
            }

            split_zero_ablate: dict[str, dict[str, float]] = {}
            for mask_label, m in algebra_masks.items():
                split_zero_ablate[mask_label] = {}
                for split_name in eval_splits:
                    res = bench.evaluate_mask(
                        eval_model,
                        m,
                        loaders[split_name],
                        method=method_name,
                        subtask=f"{mask_label}@{split_name}",
                        baseline_accuracy=method_baselines[split_name],
                    )
                    res.metadata.setdefault("discovery_duration_sec", snap.wall_time_sec)
                    res.metadata.setdefault("peak_rss_mb", snap.peak_rss_mb)
                    res.metadata.setdefault("peak_vram_mb", snap.peak_vram_mb)
                    res.metadata["mask_expr"] = mask_label
                    res.metadata["eval_split"] = split_name
                    results.append(res)
                    if res.zero_ablate_accuracy is not None:
                        split_zero_ablate[mask_label][split_name] = res.zero_ablate_accuracy

            def _za(
                mask_label: str, split_name: str, za: dict[str, dict[str, float]] = split_zero_ablate
            ) -> float:
                return max(za[mask_label][split_name], chance)

            sel_a_vs_b = _za(name_a, abl_a) - _za(name_a, abl_b)
            sel_b_vs_a = _za(name_b, abl_b) - _za(name_b, abl_a)
            compositional_summary[method_name] = {
                "selectivity_A_vs_B": float(sel_a_vs_b),
                "selectivity_B_vs_A": float(sel_b_vs_a),
                "mean_double_dissociation": float(0.5 * (sel_a_vs_b + sel_b_vs_a)),
                "mask_iou": float(mask_a.iou(mask_b)),
                "chance_level": float(chance),
                "evaluated_on_untrained_model": eval_model is not model,
                "discovery_duration_sec": snap.wall_time_sec,
                "peak_rss_mb": snap.peak_rss_mb,
                "peak_vram_mb": snap.peak_vram_mb,
            }

        return BenchmarkReport(
            dataset_name=str(dataset_name or getattr(compositional_dp, "name", "compositional")),
            model_arch=model_arch,
            baselines=baselines,
            results=results,
            metadata={
                "compositional_summary": compositional_summary,
                "discover_split": discover_split,
                "eval_split": eval_split,
            },
        )


def pairwise_mask_stability_iou(
    masks_per_seed: Sequence[Mapping[str, SubnetworkMask]],
    *,
    use_unit_mask: bool = True,
) -> float | None:
    """Compute mean pairwise IoU across seeds for shared subtask masks.

    Parameters
    ----------
    masks_per_seed:
        Sequence of per-seed mappings ``subtask_name -> SubnetworkMask``.
    use_unit_mask:
        When True (default), project masks via :meth:`SubnetworkMask.to_unit_mask`
        before computing IoU so weight- and unit-level masks compare cleanly.
    """
    if len(masks_per_seed) < 2:
        return None
    ious: list[float] = []
    for i in range(len(masks_per_seed)):
        for j in range(i + 1, len(masks_per_seed)):
            common = set(masks_per_seed[i].keys()) & set(masks_per_seed[j].keys())
            for sub in common:
                m_i = masks_per_seed[i][sub]
                m_j = masks_per_seed[j][sub]
                if use_unit_mask:
                    m_i = m_i.to_unit_mask()
                    m_j = m_j.to_unit_mask()
                ious.append(float(m_i.iou(m_j)))
    return statistics.mean(ious) if ious else None
