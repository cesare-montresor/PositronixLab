"""Canonical ``SubnetworkMask`` representation and leak-free ``MaskApplier``.

Unifies unit-level masks (PositronixLab Atlas, NeuroSurgeon ``mask_unit="neuron"``)
and weight-level masks (Csordas et al., Lepori et al., NeuroSurgeon ``mask_unit="weight"``)
under a single contract keyed by canonical dotted PyTorch module names.
"""

from __future__ import annotations

import logging
import math
import weakref
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn

from positronixlab.utils.utils import load_data, save_data

logger = logging.getLogger(__name__)

Granularity = Literal["unit", "weight"]
BiasMode = Literal["keep", "mask"]
AblationMode = Literal[
    "retain",
    "zero_ablate",
    "random_ablate",
    "randomly_sampled",
    "complement_sampled",
]


def _units_fully_removed(removed: torch.Tensor, module: nn.Module) -> torch.Tensor:
    """``(out_units,)`` bool: units whose every weight is in ``removed`` (``weight.shape``)."""
    r = removed.bool()
    if type(module).__name__ == "Conv1D" and r.ndim == 2:  # GPT-2 Conv1D: (in, out)
        return r.all(dim=0)
    return r.reshape(r.shape[0], -1).all(dim=1)


def _broadcast_unit_mask_to_weight(
    unit_mask: torch.Tensor,
    weight: torch.Tensor,
    module: nn.Module,
) -> torch.Tensor:
    """Broadcast a 1D unit mask ``(out_units,)`` to match ``weight.shape``."""
    m = unit_mask.bool()
    if m.shape == weight.shape:
        return m
    if m.ndim != 1:
        raise ValueError(
            f"Expected 1D unit mask for module {type(module).__name__}, "
            f"got shape {tuple(m.shape)} for weight {tuple(weight.shape)}."
        )
    # GPT-2 Conv1D stores weight as (in_features, out_features)
    if type(module).__name__ == "Conv1D" and weight.ndim == 2 and m.shape[0] == weight.shape[1]:
        return m.unsqueeze(0).expand_as(weight).clone()

    if m.shape[0] != weight.shape[0]:
        raise ValueError(
            f"Unit mask length {m.shape[0]} does not match output dimension "
            f"{weight.shape[0]} of weight {tuple(weight.shape)}."
        )
    view_shape = (m.shape[0],) + (1,) * (weight.ndim - 1)
    return m.reshape(view_shape).expand_as(weight).clone()


NATIVE_SHAPES_KEY = "native_mask_shapes"
"""``SubnetworkMask.metadata`` key holding ``{layer: native_shape}`` for weight masks.

A weight-granularity mask is always stored at the full ``weight.shape``. When the method
that produced it learned a *broadcast* mask (e.g. NeuroSurgeon conv ``mask_unit="neuron"``
masks of shape ``(out, 1, kh, kw)`` shared across input channels), the native shape is
recorded here so :class:`MaskApplier`'s ``randomly_sampled`` / ``complement_sampled``
controls sample over the method's own mask elements instead of scattered weights.
"""


def _reduce_to_native(m: torch.Tensor, native_shape: tuple[int, ...]) -> torch.Tensor | None:
    """Return ``m`` reduced to broadcastable ``native_shape``, or ``None`` if it is not constant
    along the broadcast dimensions (or the shapes are incompatible)."""
    if len(native_shape) != m.ndim:
        return None
    index: list[slice] = []
    for n_dim, w_dim in zip(native_shape, m.shape, strict=True):
        if n_dim == w_dim:
            index.append(slice(None))
        elif n_dim == 1:
            index.append(slice(0, 1))
        else:
            return None
    reduced = m[tuple(index)]
    if not torch.equal(reduced.expand_as(m), m):
        return None
    return reduced


def _merge_native_shapes(
    a: SubnetworkMask, b: SubnetworkMask, keys: Iterable[str]
) -> dict[str, Any]:
    """Keep native mask shapes on which both operands agree (set-algebra metadata)."""
    na = a.metadata.get(NATIVE_SHAPES_KEY) or {}
    nb = b.metadata.get(NATIVE_SHAPES_KEY) or {}
    merged = {
        k: tuple(na[k]) for k in keys if k in na and k in nb and tuple(na[k]) == tuple(nb[k])
    }
    return {NATIVE_SHAPES_KEY: merged} if merged else {}


@dataclass(frozen=True)
class SubnetworkMask:
    """Canonical representation of a discovered functional subnetwork."""

    name: str
    granularity: Granularity
    masks: dict[str, torch.Tensor]
    scores: dict[str, torch.Tensor] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.granularity not in ("unit", "weight"):
            raise ValueError(f"granularity must be 'unit' or 'weight', got {self.granularity!r}")
        normalized = {k: v.detach().bool() for k, v in self.masks.items()}
        object.__setattr__(self, "masks", normalized)
        if self.scores is not None:
            norm_scores = {k: v.detach().clone() for k, v in self.scores.items()}
            object.__setattr__(self, "scores", norm_scores)

    # ------------------------------------------------------------------
    # Granularity Projection
    # ------------------------------------------------------------------
    def to_weight_mask(self, model: nn.Module) -> SubnetworkMask:
        """Return a weight-level ``SubnetworkMask`` matching ``model`` parameter shapes."""
        if self.granularity == "weight":
            return self
        modules = dict(model.named_modules())
        weight_masks: dict[str, torch.Tensor] = {}
        for layer_name, unit_m in self.masks.items():
            if layer_name not in modules:
                raise KeyError(
                    f"Layer {layer_name!r} from SubnetworkMask({self.name!r}) not found in model."
                )
            mod = modules[layer_name]
            weight = getattr(mod, "weight", None)
            if weight is None:
                continue
            weight_masks[layer_name] = _broadcast_unit_mask_to_weight(
                unit_m.to(weight.device), weight, mod
            )
        return SubnetworkMask(
            name=self.name,
            granularity="weight",
            masks=weight_masks,
            scores=self.scores,
            metadata={**self.metadata, "projected_from": "unit"},
        )

    def to_unit_mask(
        self,
        min_active_fraction: float = 0.0,
        model: nn.Module | None = None,
    ) -> SubnetworkMask:
        """Project a weight-level mask to 1D unit-level ``(out_units,)``."""
        if self.granularity == "unit":
            return self
        modules = dict(model.named_modules()) if model is not None else {}
        unit_masks: dict[str, torch.Tensor] = {}
        for layer_name, w_mask in self.masks.items():
            if w_mask.ndim == 1:
                unit_masks[layer_name] = w_mask.bool()
            else:
                mod = modules.get(layer_name)
                if mod is not None and type(mod).__name__ == "Conv1D" and w_mask.ndim == 2:
                    # HuggingFace Conv1D weights have shape (in_features, out_features)
                    flat = w_mask.T.float()
                else:
                    flat = w_mask.reshape(w_mask.shape[0], -1).float()
                if min_active_fraction <= 0.0:
                    unit_masks[layer_name] = flat.any(dim=1)
                else:
                    unit_masks[layer_name] = flat.mean(dim=1) >= min_active_fraction
        return SubnetworkMask(
            name=self.name,
            granularity="unit",
            masks=unit_masks,
            scores=self.scores,
            metadata={**self.metadata, "projected_from": "weight"},
        )

    # ------------------------------------------------------------------
    # Set Algebra
    # ------------------------------------------------------------------
    def _check_compatible(self, other: SubnetworkMask) -> set[str]:
        if self.granularity != other.granularity:
            raise ValueError(
                f"Cannot combine masks of different granularities "
                f"({self.granularity!r} vs {other.granularity!r}). "
                f"Project one with .to_weight_mask(model) or .to_unit_mask() first."
            )
        common = set(self.masks.keys()) & set(other.masks.keys())
        if not common:
            raise ValueError("SubnetworkMasks share no common layer keys.")
        return common

    def __and__(self, other: SubnetworkMask) -> SubnetworkMask:
        common = self._check_compatible(other)
        out = {k: self.masks[k] & other.masks[k].to(self.masks[k].device) for k in sorted(common)}
        return SubnetworkMask(
            name=f"({self.name}&{other.name})",
            granularity=self.granularity,
            masks=out,
            metadata=_merge_native_shapes(self, other, common),
        )

    def __or__(self, other: SubnetworkMask) -> SubnetworkMask:
        common = self._check_compatible(other)
        out = {k: self.masks[k] | other.masks[k].to(self.masks[k].device) for k in sorted(common)}
        return SubnetworkMask(
            name=f"({self.name}|{other.name})",
            granularity=self.granularity,
            masks=out,
            metadata=_merge_native_shapes(self, other, common),
        )

    def __sub__(self, other: SubnetworkMask) -> SubnetworkMask:
        common = self._check_compatible(other)
        out = {k: self.masks[k] & ~other.masks[k].to(self.masks[k].device) for k in sorted(common)}
        return SubnetworkMask(
            name=f"({self.name}-{other.name})",
            granularity=self.granularity,
            masks=out,
            metadata=_merge_native_shapes(self, other, common),
        )

    def invert(self) -> SubnetworkMask:
        out = {k: ~v for k, v in self.masks.items()}
        return SubnetworkMask(
            name=f"~{self.name}",
            granularity=self.granularity,
            masks=out,
            metadata={**self.metadata, "inverted": True},
        )

    # ------------------------------------------------------------------
    # Structural Metrics (Csordas & Lepori)
    # ------------------------------------------------------------------
    def l0(self) -> int:
        return int(sum(int(m.sum().item()) for m in self.masks.values()))

    def max_l0(self) -> int:
        return int(sum(int(m.numel()) for m in self.masks.values()))

    def sparsity(self) -> float:
        total = self.max_l0()
        if total == 0:
            return 0.0
        return 1.0 - (self.l0() / total)

    def density(self) -> float:
        total = self.max_l0()
        if total == 0:
            return 0.0
        return self.l0() / total

    def iou(self, other: SubnetworkMask) -> float:
        common = self._check_compatible(other)
        inter = 0
        union = 0
        for k in common:
            a = self.masks[k]
            b = other.masks[k].to(a.device)
            inter += int((a & b).sum().item())
            union += int((a | b).sum().item())
        return (inter / union) if union > 0 else 0.0

    def per_layer_iou(self, other: SubnetworkMask) -> dict[str, float]:
        common = self._check_compatible(other)
        result: dict[str, float] = {}
        for k in sorted(common):
            a = self.masks[k]
            b = other.masks[k].to(a.device)
            inter = int((a & b).sum().item())
            union = int((a | b).sum().item())
            result[k] = (inter / union) if union > 0 else 0.0
        return result

    def iomin(self, other: SubnetworkMask) -> float:
        """Return Intersection-over-Minimum (Csordas et al. subsetness metric): ``|A & B| / min(|A|, |B|)``."""
        common = self._check_compatible(other)
        inter = 0
        count_a = 0
        count_b = 0
        for k in common:
            a = self.masks[k]
            b = other.masks[k].to(a.device)
            inter += int((a & b).sum().item())
            count_a += int(a.sum().item())
            count_b += int(b.sum().item())
        denom = min(count_a, count_b)
        return (inter / denom) if denom > 0 else 0.0

    def per_layer_iomin(self, other: SubnetworkMask) -> dict[str, float]:
        """Return per-layer Intersection-over-Minimum (subsetness)."""
        common = self._check_compatible(other)
        result: dict[str, float] = {}
        for k in sorted(common):
            a = self.masks[k]
            b = other.masks[k].to(a.device)
            inter = int((a & b).sum().item())
            denom = min(int(a.sum().item()), int(b.sum().item()))
            result[k] = (inter / denom) if denom > 0 else 0.0
        return result

    def overlap_fraction(self, other: SubnetworkMask) -> float:
        """Return ``|self & other| / |self|`` (Csordas mask sharing / remaining fraction)."""
        common = self._check_compatible(other)
        inter = 0
        self_count = 0
        for k in common:
            a = self.masks[k]
            b = other.masks[k].to(a.device)
            inter += int((a & b).sum().item())
            self_count += int(a.sum().item())
        return (inter / self_count) if self_count > 0 else 0.0

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def save(self, path: str | Path, **kwargs: Any) -> str:
        resolved = Path(path).resolve()
        payload = {
            "name": self.name,
            "granularity": self.granularity,
            "masks": {k: v.cpu() for k, v in self.masks.items()},
            "scores": (
                {k: v.cpu() for k, v in self.scores.items()}
                if self.scores is not None
                else None
            ),
            "metadata": self.metadata,
        }
        save_data(str(resolved), payload, **kwargs)
        return str(resolved)

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> SubnetworkMask:
        kwargs.setdefault("map_location", "cpu")
        kwargs.setdefault("weights_only", False)
        payload = load_data(str(path), **kwargs)
        if payload is None:
            raise FileNotFoundError(f"Could not load SubnetworkMask from {path}")
        return cls(
            name=payload["name"],
            granularity=payload["granularity"],
            masks=payload["masks"],
            scores=payload.get("scores"),
            metadata=payload.get("metadata", {}),
        )


def exclusive_masks(masks_by_task: Mapping[str, SubnetworkMask]) -> dict[str, SubnetworkMask]:
    """Per task, the part of its mask that no other task's mask contains.

    For the selectivity test: ablating a component another task also uses would hurt that
    task too, so only the exclusive part is removed. The same rule applies to every method
    (unit or weight masks), so comparisons stay like for like. A layer missing from the other
    masks counts as unused by them. The result keeps the task mask's metadata (e.g.
    ``native_mask_shapes`` for random controls); compare masks of one method only.
    """
    names = list(masks_by_task)
    out: dict[str, SubnetworkMask] = {}
    for name in names:
        mask = masks_by_task[name]
        others = [masks_by_task[o] for o in names if o != name]
        for other in others:
            if other.granularity != mask.granularity:
                raise ValueError(
                    f"exclusive_masks needs one granularity per method ({mask.granularity!r} vs "
                    f"{other.granularity!r} for {name!r})."
                )
        excl: dict[str, torch.Tensor] = {}
        for layer, m in mask.masks.items():
            used_elsewhere = torch.zeros_like(m)
            for other in others:
                om = other.masks.get(layer)
                if om is not None:
                    used_elsewhere |= om.to(m.device).bool()
            excl[layer] = m & ~used_elsewhere
        out[name] = SubnetworkMask(
            name=f"{mask.name}__exclusive",
            granularity=mask.granularity,
            masks=excl,
            metadata={**mask.metadata, "exclusive_of": [o for o in names if o != name]},
        )
    return out


def union_masks(name: str, masks: Sequence[SubnetworkMask]) -> SubnetworkMask:
    """Union of masks of one granularity, layer by layer (a layer missing from a mask counts as
    empty there). Metadata of the first mask, plus ``composed_of``."""
    if not masks:
        raise ValueError("union_masks needs at least one mask.")
    gran = masks[0].granularity
    if any(m.granularity != gran for m in masks):
        raise ValueError("union_masks needs masks of one granularity.")
    out: dict[str, torch.Tensor] = {}
    for m in masks:
        for layer, t in m.masks.items():
            out[layer] = out[layer] | t.to(out[layer].device) if layer in out else t.clone()
    return SubnetworkMask(
        name=name,
        granularity=gran,
        masks=out,
        metadata={**masks[0].metadata, "composed_of": [m.name for m in masks]},
    )


def compose_masks(
    atom_masks: Mapping[str, SubnetworkMask], composites: Mapping[str, Sequence[str]]
) -> dict[str, SubnetworkMask]:
    """Composite masks as unions of atom masks (``SubtaskProtocol.composites``): e.g.
    ``without_c`` = every class mask but c. Composites with a missing atom are skipped."""
    out: dict[str, SubnetworkMask] = {}
    for comp, atoms in composites.items():
        parts = [atom_masks[a] for a in atoms] if all(a in atom_masks for a in atoms) else []
        if parts:
            out[comp] = union_masks(comp, parts)
    return out


def removed_atom_masks(
    masks: Mapping[str, SubnetworkMask], removed: Mapping[str, str], full: str = "all"
) -> dict[str, SubnetworkMask]:
    """Class-removal atom masks of a method that has only composite masks (the baselines):
    ``class_c`` = ``mask(full) - mask(without_c)``, the part of the full-task mask that the
    mask trained without class c drops (Csordás et al. §5)."""
    if full not in masks:
        return {}
    out: dict[str, SubnetworkMask] = {}
    for comp, atom in removed.items():
        if comp in masks:
            diff = masks[full] - masks[comp]
            out[atom] = SubnetworkMask(
                name=atom,
                granularity=diff.granularity,
                masks=diff.masks,
                metadata={**diff.metadata, **masks[full].metadata, "derived": f"{full}-{comp}"},
            )
    return out


def _sample_random_binary_mask(
    shape: tuple[int, ...],
    n_true: int,
    device: torch.device,
    generator: torch.Generator | None = None,
    eligible_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample a random bool tensor of *shape* with exactly *n_true* True entries."""
    out = torch.zeros(shape, dtype=torch.bool, device=device)
    if n_true <= 0:
        return out
    flat_out = out.reshape(-1)
    if eligible_mask is None:
        n_total = flat_out.numel()
        k = min(n_true, n_total)
        idx = torch.randperm(n_total, generator=generator, device=device)[:k]
        flat_out[idx] = True
    else:
        eligible_idx = torch.nonzero(eligible_mask.reshape(-1), as_tuple=False).squeeze(-1)
        if eligible_idx.numel() < n_true:
            raise ValueError(
                f"Cannot sample {n_true} entries from complement with only "
                f"{eligible_idx.numel()} eligible entries."
            )
        perm = torch.randperm(eligible_idx.numel(), generator=generator, device=device)[:n_true]
        flat_out[eligible_idx[perm]] = True
    return out


_READOUT_CACHE: weakref.WeakKeyDictionary[nn.Module, dict[tuple[str, ...], dict[str, Any]]] = (
    weakref.WeakKeyDictionary()
)


def _silencing_hook(off: torch.Tensor, unit_dim: int) -> Any:
    """Forward hook zeroing the units in ``off`` along ``unit_dim`` of the module output."""

    def hook(_module: nn.Module, _inputs: Any, output: torch.Tensor) -> torch.Tensor:
        if unit_dim == -1:
            view = off
        else:
            view = off.reshape((1, -1) + (1,) * (output.ndim - 2))
        return output.masked_fill(view.to(output.device), 0)

    return hook


class MaskApplier:
    """Leak-free context manager applying a :class:`SubnetworkMask` to any ``nn.Module``.

    Supports all 5 NeuroSurgeon / Lepori / Csordas ablation modes:
    - ``"retain"``: keep only weights inside ``mask`` (zero everything outside).
    - ``"zero_ablate"``: zero weights inside ``mask``, keep complement.
    - ``"random_ablate"``: replace weights inside ``mask`` with Kaiming-uniform random values.
    - ``"randomly_sampled"``: zero a random subset of mask elements with the same cardinality as
      ``mask``, drawn from all elements of the layer.
    - ``"complement_sampled"``: zero a random subset of mask elements of the same cardinality drawn
      strictly from ``~mask`` (raises ``ValueError`` if ``mask`` covers more than half the layer).

    **Unit masks silence activations.** A ``granularity="unit"`` mask is not projected onto
    weights: a forward hook zeroes the removed units' outputs at the point the Atlas reads them
    (``modularobserver.infer_layer_readouts``): after the layer's BatchNorm when it has one,
    otherwise the layer output. ReLU / leaky ReLU (and tanh, GELU, SiLU) map 0 to 0, so the
    unit emits exact zeros downstream whether the Atlas scores pre- or post-activation; a conv
    unit feeding a residual add is silenced before the add. ``bias_mode`` and ``ablate_norm``
    do not apply to this path. ``random_ablate`` is the exception: it replaces the unit's
    incoming weights with random ones (a replacement control, not a removal).

    Random controls sample at the mask's *native* granularity, matching NeuroSurgeon's
    ``_sample_mask_randomly`` / ``_sample_mask_from_complement``:

    - ``granularity="unit"``: whole units are sampled (per layer, as many units as the mask has
      active units) and silenced.
    - ``granularity="weight"`` with ``metadata["native_mask_shapes"][layer]`` (broadcast masks such
      as NeuroSurgeon conv neuron masks ``(out, 1, kh, kw)``): sampling runs over the native mask
      elements, which are then broadcast to ``weight.shape``. Falls back to weight-level sampling
      if the stored mask is not constant along the broadcast dims.
    - ``granularity="weight"`` otherwise: individual weights are sampled.

    Sampling is deterministic per layer given ``seed``.

    Supports ``bias_mode`` (weight masks only):
    - ``"keep"`` (default): mask weights only (matches published weight-only SOTA baselines).
    - ``"mask"``: also mask ``mod.bias`` of the units the weight mask covers.
      Note that downstream ``BatchNorm``/``LayerNorm`` layers are not masked unless explicitly
      present in ``mask``; their affine shift can still produce non-zero outputs for zeroed units.

    ``ablate_norm`` (default False: weight-only, like the Csordás/Lepori baselines): zeroing a
    conv filter followed by BatchNorm does not silence the channel, BN re-adds
    ``beta - gamma * mean / std``. With True, every unit whose weights are all removed by the
    mask (``retain``: outside it; ``zero_ablate`` and the sampled controls: the ablated ones;
    ``random_ablate`` replaces weights and is skipped) also gets the ``weight`` and ``bias`` of
    its following BatchNorm channel zeroed (found with ``modularobserver.infer_layer_readouts``),
    so it outputs exact zeros there.

    Guarantees exact restoration of original weights (and biases, and BatchNorm affine
    parameters), and removal of the silencing hooks, even if an exception is raised.
    """

    def __init__(
        self,
        model: nn.Module,
        mask: SubnetworkMask,
        mode: AblationMode = "retain",
        exclude_layers: Iterable[str] = (),
        seed: int | None = None,
        bias_mode: BiasMode = "keep",
        ablate_norm: bool = False,
    ) -> None:
        if mode not in (
            "retain",
            "zero_ablate",
            "random_ablate",
            "randomly_sampled",
            "complement_sampled",
        ):
            raise ValueError(f"Unsupported ablation mode: {mode!r}")
        if bias_mode not in ("keep", "mask"):
            raise ValueError(f"Unsupported bias_mode: {bias_mode!r}")
        self.model = model
        self.mask = mask
        self.mode = mode
        self.exclude_layers = set(exclude_layers)
        self.seed = seed
        self.bias_mode = bias_mode
        self.ablate_norm = bool(ablate_norm)
        self._backups: dict[str, torch.Tensor] = {}
        self._bias_backups: dict[str, torch.Tensor] = {}
        self._norm_backups: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self.silenced_units: dict[str, torch.Tensor] = {}  # unit path: layer -> units zeroed

    def __enter__(self) -> nn.Module:
        try:
            self._apply()
        except BaseException:
            self._restore()
            raise
        return self.model

    def _layer_generator(self, layer_name: str, device: torch.device) -> torch.Generator | None:
        if self.seed is None:
            return None
        gen = torch.Generator(device=device)
        gen.manual_seed((self.seed + zlib.crc32(layer_name.encode("utf-8"))) & 0x7FFFFFFF)
        return gen

    def _apply_silencing(self) -> None:
        """Unit masks: zero the removed units' outputs at their readout point (forward hooks)."""
        from positronixlab.modularobserver.readout import infer_layer_readouts

        modules = dict(self.model.named_modules())
        layers = [n for n in self.mask.masks if n not in self.exclude_layers and n in modules]
        per_model = _READOUT_CACHE.setdefault(self.model, {})
        key = tuple(sorted(layers))
        readouts = per_model.get(key)
        if readouts is None:  # one fx trace per model and layer set (calibration loops re-enter)
            readouts = per_model[key] = infer_layer_readouts(self.model, layers)
        hooked: set[int] = set()
        for layer_name in layers:
            readout = readouts[layer_name]
            target = modules[readout.norm] if readout.norm else modules[layer_name]
            if id(target) in hooked:  # shared module: first mask wins
                continue
            hooked.add(id(target))
            weight = getattr(modules[layer_name], "weight", None)
            device = weight.device if isinstance(weight, torch.Tensor) else torch.device("cpu")
            m = self.mask.masks[layer_name].to(device).bool().reshape(-1)
            if self.mode == "retain":
                off = ~m
            elif self.mode == "zero_ablate":
                off = m
            else:  # randomly_sampled / complement_sampled
                off = _sample_random_binary_mask(
                    tuple(m.shape),
                    int(m.sum().item()),
                    device,
                    generator=self._layer_generator(layer_name, device),
                    eligible_mask=~m if self.mode == "complement_sampled" else None,
                )
            self.silenced_units[layer_name] = off
            if not bool(off.any()):
                continue
            unit_dim = 1 if readout.unit_kind == "channel" else -1
            self._hooks.append(target.register_forward_hook(_silencing_hook(off, unit_dim)))

    def _apply(self) -> None:
        if self.mask.granularity == "unit" and self.mode != "random_ablate":
            self._apply_silencing()
            return
        weight_mask = self.mask.to_weight_mask(self.model)
        modules = dict(self.model.named_modules())
        seen_ptrs: set[int] = set()
        seen_bias_ptrs: set[int] = set()
        removed_units: dict[str, torch.Tensor] = {}

        with torch.no_grad():
            for layer_name, m_bool in weight_mask.masks.items():
                if layer_name in self.exclude_layers or layer_name not in modules:
                    continue
                mod = modules[layer_name]
                weight = getattr(mod, "weight", None)
                if weight is None:
                    continue

                ptr = weight.data_ptr()
                if ptr in seen_ptrs:
                    # Tied/shared weights: first mask wins to avoid corrupting the backup
                    continue
                seen_ptrs.add(ptr)

                self._backups[layer_name] = weight.data.detach().clone()
                m = m_bool.to(weight.device)
                gen = self._layer_generator(layer_name, weight.device)

                removed: torch.Tensor | None = None  # weights set to zero (ablate_norm)

                if self.mode == "retain":
                    removed = ~m
                    weight.data.masked_fill_(removed, 0)
                elif self.mode == "zero_ablate":
                    removed = m
                    weight.data.masked_fill_(removed, 0)
                elif self.mode == "random_ablate":
                    rand_w = torch.empty_like(weight.data)
                    if rand_w.ndim >= 2:
                        nn.init.kaiming_uniform_(rand_w, a=math.sqrt(5), generator=gen)
                    else:
                        rand_w.normal_(0.0, 0.02, generator=gen)
                    weight.data.copy_(torch.where(m, rand_w, weight.data))
                elif self.mode in ("randomly_sampled", "complement_sampled"):
                    native = self._native_sampling_space(layer_name, m, weight)
                    n_active = int(native.sum().item())
                    sampled = _sample_random_binary_mask(
                        tuple(native.shape),
                        n_active,
                        weight.device,
                        generator=gen,
                        eligible_mask=~native if self.mode == "complement_sampled" else None,
                    )
                    ablate = sampled if sampled.shape == weight.shape else sampled.expand_as(weight)
                    removed = ablate
                    weight.data.masked_fill_(ablate, 0)

                if self.ablate_norm and removed is not None:
                    removed_units[layer_name] = _units_fully_removed(removed.expand_as(weight), mod)

                if self.bias_mode == "mask":
                    bias = getattr(mod, "bias", None)
                    if isinstance(bias, torch.Tensor) and bias.ndim == 1:
                        b_ptr = bias.data_ptr()
                        if b_ptr not in seen_bias_ptrs:
                            seen_bias_ptrs.add(b_ptr)
                            self._bias_backups[layer_name] = bias.data.detach().clone()
                            if (
                                self.mask.granularity == "unit"
                                and layer_name in self.mask.masks
                                and self.mask.masks[layer_name].shape == bias.shape
                            ):
                                u_m = self.mask.masks[layer_name].to(bias.device).bool()
                            elif m.shape[0] == bias.shape[0]:
                                u_m = m.reshape(m.shape[0], -1).any(dim=1)
                            else:
                                u_m = None

                            if u_m is not None:
                                if self.mode == "retain":
                                    bias.data.masked_fill_(~u_m, 0)
                                elif self.mode == "zero_ablate":
                                    bias.data.masked_fill_(u_m, 0)
                                elif self.mode == "random_ablate":
                                    rand_b = torch.empty_like(bias.data)
                                    rand_b.normal_(0.0, 0.02, generator=gen)
                                    bias.data.copy_(torch.where(u_m, rand_b, bias.data))
                                elif self.mode == "randomly_sampled":
                                    n_active_b = int(u_m.sum().item())
                                    b_ablate = _sample_random_binary_mask(
                                        tuple(bias.shape), n_active_b, bias.device, generator=gen
                                    )
                                    bias.data.masked_fill_(b_ablate, 0)
                                elif self.mode == "complement_sampled":
                                    n_active_b = int(u_m.sum().item())
                                    n_eligible_b = int((~u_m).sum().item())
                                    b_ablate = _sample_random_binary_mask(
                                        tuple(bias.shape),
                                        min(n_active_b, n_eligible_b),
                                        bias.device,
                                        generator=gen,
                                        eligible_mask=~u_m,
                                    )
                                    bias.data.masked_fill_(b_ablate, 0)

        if removed_units:
            self._ablate_norms(removed_units)

    def _ablate_norms(self, removed_units: dict[str, torch.Tensor]) -> None:
        """Zero the BatchNorm affine channels that follow fully removed units."""
        from positronixlab.modularobserver.readout import infer_layer_readouts

        readouts = infer_layer_readouts(self.model, list(removed_units))
        modules = dict(self.model.named_modules())
        with torch.no_grad():
            for layer_name, units_off in removed_units.items():
                readout = readouts.get(layer_name)
                norm_name = readout.norm if readout is not None else None
                if norm_name is None or norm_name in self._norm_backups or not bool(units_off.any()):
                    continue
                bn = modules[norm_name]
                w = getattr(bn, "weight", None)
                b = getattr(bn, "bias", None)
                if not (isinstance(w, torch.Tensor) and isinstance(b, torch.Tensor)):
                    logger.warning("ablate_norm: %s is not affine; %s units not silenced", norm_name, layer_name)
                    continue
                if w.shape[0] != units_off.shape[0]:
                    continue
                self._norm_backups[norm_name] = (w.data.detach().clone(), b.data.detach().clone())
                off = units_off.to(w.device)
                w.data.masked_fill_(off, 0)
                b.data.masked_fill_(off, 0)

    def _native_sampling_space(
        self,
        layer_name: str,
        m: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        """The elements random controls sample over: the broadcast native mask for weight masks
        with a recorded native shape, ``m`` itself otherwise."""
        native_shapes = self.mask.metadata.get(NATIVE_SHAPES_KEY) or {}
        native_shape = native_shapes.get(layer_name)
        if native_shape is not None and tuple(native_shape) != tuple(weight.shape):
            reduced = _reduce_to_native(m, tuple(int(d) for d in native_shape))
            if reduced is not None:
                return reduced
        return m

    def _restore(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        modules = dict(self.model.named_modules())
        with torch.no_grad():
            for layer_name, orig_w in reversed(list(self._backups.items())):
                mod = modules.get(layer_name)
                weight = getattr(mod, "weight", None) if mod is not None else None
                if isinstance(weight, torch.Tensor):
                    weight.data.copy_(orig_w)
            for layer_name, orig_b in reversed(list(self._bias_backups.items())):
                mod = modules.get(layer_name)
                bias = getattr(mod, "bias", None) if mod is not None else None
                if isinstance(bias, torch.Tensor):
                    bias.data.copy_(orig_b)
            for norm_name, (orig_nw, orig_nb) in reversed(list(self._norm_backups.items())):
                bn = modules.get(norm_name)
                if bn is None:
                    continue
                nw = getattr(bn, "weight", None)
                nb = getattr(bn, "bias", None)
                if isinstance(nw, torch.Tensor):
                    nw.data.copy_(orig_nw)
                if isinstance(nb, torch.Tensor):
                    nb.data.copy_(orig_nb)
        self._backups.clear()
        self._bias_backups.clear()
        self._norm_backups.clear()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._restore()
