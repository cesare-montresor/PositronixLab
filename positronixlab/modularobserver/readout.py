"""Per-layer unit readout: what one unit of a maskable layer is, and how to read it.

A dense layer (``nn.Linear``, HF ``Conv1D``) has one unit per output feature; a conv layer
(``_ConvNd``) has one unit per output channel (decision D1). :func:`infer_layer_readouts`
traces the model once (``torch.fx``) and records, per layer, the BatchNorm and activation that
act on its output alone; :func:`make_readout_transform` turns that spec into a capture
transform returning ``(B, U)`` unit values.

Dense layers keep today's capture exactly (raw output, activation applied later by the
scorer). Channel layers are read as ``reducer(activation(norm(x)))`` at capture time, so the
scorer must not apply activation or reducer again (``activations_to_scores(...,
pre_reduced=True)``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from positronixlab.modelprobe.taps import (
    NodeTransformFactory,
    TensorTransform,
    _reduce_tensor_2d,
    make_2d_reducer,
    per_node_transform,
)
from positronixlab.modelprobe.topology import ProbeNode
from positronixlab.spacemath.reducers import get_reducer, resolve_channel_reducer

logger = logging.getLogger(__name__)

UnitKind = Literal["dense", "channel"]
ReadoutPoint = Literal["pre_residual"]
READOUT_POINTS: tuple[str, ...] = ("pre_residual",)


@dataclass(frozen=True)
class LayerReadout:
    """How the units of one maskable layer are read.

    - ``unit_kind``: ``"dense"`` (one unit per output feature; ``(B, T, D)`` is averaged over
      ``T``) or ``"channel"`` (one unit per conv output channel).
    - ``norm``: name of the BatchNorm module applied to this layer's output alone, if any
      (applied in eval mode, with its running statistics and affine parameters).
    - ``activation``: ``"relu"``, ``"leakyrelu"`` or None, the activation after the norm.
    - ``residual``: the chain reached a residual add before any activation. The unit belongs
      to the layer that produced it and is read before the add (decision D2), with no
      activation.
    - ``negative_slope``: the leaky ReLU slope, when ``activation == "leakyrelu"``.
    """

    layer: str
    unit_kind: UnitKind
    norm: str | None = None
    activation: str | None = None
    residual: bool = False
    negative_slope: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Plain dict (``torch.load(weights_only=True)``-safe), for cache metadata."""
        return asdict(self)


def unit_kind_of(module: nn.Module | None) -> UnitKind:
    """``"channel"`` for ``_ConvNd`` modules, ``"dense"`` for everything else."""
    return "channel" if isinstance(module, nn.modules.conv._ConvNd) else "dense"


def has_channel_units(model: nn.Module, layer_names: Iterable[str] | None = None) -> bool:
    """True when any of ``layer_names`` (default: every module) is a conv layer."""
    modules = dict(model.named_modules())
    names = modules.keys() if layer_names is None else layer_names
    return any(unit_kind_of(modules.get(n)) == "channel" for n in names)


def _out_units(module: nn.Module | None) -> int | None:
    if isinstance(module, nn.Linear):
        return int(module.out_features)
    if isinstance(module, nn.modules.conv._ConvNd):
        return int(module.out_channels)
    nf = getattr(module, "nf", None)
    return nf if isinstance(nf, int) else None


# Ops that sit between a layer and its activation without changing which units are silent:
# they keep the sign of every element (dropout scales, pooling/reshaping only select or move).
_ELEMENTWISE_MODULES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.Identity)
_SIGN_PRESERVING_MODULES = (*_ELEMENTWISE_MODULES, nn.Flatten, nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d)
_SIGN_PRESERVING_CALLS = {"dropout", "max_pool1d", "max_pool2d", "max_pool3d", "flatten",
                          "view", "reshape", "contiguous"}
_ELEMENTWISE_CALLS = {"dropout", "contiguous"}
_ACTIVATION_CALLS = {"relu": "relu", "relu_": "relu", "leaky_relu": "leakyrelu", "leaky_relu_": "leakyrelu"}
_ADD_CALLS = {"add", "add_", "iadd"}


def _classify(node: Any, modules: Mapping[str, nn.Module]) -> tuple[str, Any]:
    """Return ``(kind, info)`` for an fx node: ``("act", (name, slope))``, ``("norm", target)``,
    ``("pass", elementwise)``, ``("add", None)`` or ``("stop", None)``."""
    if node.op == "call_module":
        mod = modules.get(str(node.target))
        if isinstance(mod, nn.ReLU):
            return "act", ("relu", None)
        if isinstance(mod, nn.LeakyReLU):
            return "act", ("leakyrelu", float(mod.negative_slope))
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            return "norm", str(node.target)
        if isinstance(mod, _SIGN_PRESERVING_MODULES):
            return "pass", isinstance(mod, _ELEMENTWISE_MODULES)
        return "stop", None
    if node.op in ("call_function", "call_method"):
        name = getattr(node.target, "__name__", str(node.target))
        if name in _ACTIVATION_CALLS:
            act = _ACTIVATION_CALLS[name]
            slope = None
            if act == "leakyrelu":
                raw = node.kwargs.get("negative_slope", node.args[1] if len(node.args) > 1 else 0.01)
                slope = float(raw) if isinstance(raw, (int, float)) else 0.01
            return "act", (act, slope)
        if name in _SIGN_PRESERVING_CALLS:
            return "pass", name in _ELEMENTWISE_CALLS
        if name in _ADD_CALLS:
            tensor_args = [a for a in node.args[:2] if isinstance(a, torch.fx.Node)]
            if len(tensor_args) == 2:
                return "add", None
        return "stop", None
    return "stop", None


def infer_layer_readouts(
    model: nn.Module,
    layer_names: Iterable[str],
    *,
    readout_point: ReadoutPoint = "pre_residual",
) -> dict[str, LayerReadout]:
    """Per-layer :class:`LayerReadout` from one ``torch.fx`` trace of ``model``.

    From each layer, follows its single consumer through sign-preserving ops (dropout, max
    pooling, reshapes) and through at most one BatchNorm (reached only through element-wise
    ops, with as many features as the layer has units), and stops at the first other op:

    - a ReLU / leaky ReLU (module, ``F.``/``torch.`` function or tensor method, inplace
      variants included) sets ``activation``;
    - a residual add (``a + b`` / ``a += b`` / ``torch.add`` of two tensors) sets
      ``residual=True`` with no activation (``readout_point="pre_residual"``, decision D2);
    - anything else, or several consumers, ends the chain.

    Untraceable models give the bare unit kind (no norm, no activation) for every layer.
    ``readout_point``: only ``"pre_residual"`` is implemented; ``"block_output"`` (read after
    the add and the block's activation) is reserved.
    """
    if readout_point not in READOUT_POINTS:
        raise NotImplementedError(f"readout_point={readout_point!r} is not implemented (available: {READOUT_POINTS})")
    names = list(layer_names)
    modules = dict(model.named_modules())
    result = {n: LayerReadout(layer=n, unit_kind=unit_kind_of(modules.get(n))) for n in names}
    try:
        import torch.fx

        graph = torch.fx.symbolic_trace(model).graph
    except Exception as exc:  # noqa: BLE001 - untraceable models fall back to "unknown"
        logger.warning("Activation inference: model is not fx-traceable (%s); scoring raw outputs", exc)
        return result

    wanted = set(names)
    for node in graph.nodes:
        if node.op != "call_module" or str(node.target) not in wanted:
            continue
        layer = str(node.target)
        units = _out_units(modules.get(layer))
        norm: str | None = None
        activation: str | None = None
        slope: float | None = None
        residual = False
        elementwise = True
        cur = node
        while len(cur.users) == 1:
            nxt = next(iter(cur.users))
            kind, info = _classify(nxt, modules)
            if kind == "act":
                activation, slope = info
                break
            if kind == "add":
                residual = True
                break
            if kind == "norm":
                bn = modules[info]
                n_feat = getattr(bn, "num_features", None)
                if norm is not None or not elementwise or (units is not None and n_feat != units):
                    break
                norm = info
            elif kind == "pass":
                elementwise = elementwise and bool(info)
            else:
                break
            cur = nxt
        result[layer] = LayerReadout(
            layer=layer,
            unit_kind=result[layer].unit_kind,
            norm=norm,
            activation=activation,
            residual=residual,
            negative_slope=slope,
        )
    return result


@dataclass(frozen=True)
class UnitConsumer:
    """The weight layer that reads one maskable layer's units as its input.

    Input feature ``j`` of ``consumer`` comes from unit ``j // features_per_unit`` of the
    producer (1 for dense -> dense and conv -> conv; ``H * W`` for a conv flattened into a
    ``nn.Linear``).
    """

    producer: str
    consumer: str
    features_per_unit: int = 1


def _is_weight_layer(module: nn.Module | None) -> bool:
    return isinstance(module, (nn.Linear, nn.modules.conv._ConvNd))


def infer_unit_consumers(model: nn.Module, layer_names: Iterable[str]) -> dict[str, UnitConsumer]:
    """Per layer, the ``nn.Linear`` / conv layer that consumes its units, from a ``torch.fx`` trace.

    From each layer, follows its single consumer through activations, the layer's readout norm
    (:func:`infer_layer_readouts`), dropout, pooling and reshapes, and stops at the first
    weight layer. A residual add, several consumers or any other op ends the chain without a
    consumer: then a silenced unit does not silence a whole input column downstream. Layers
    whose consumer's input size does not match (grouped convs, mismatched flatten) are left out.
    Untraceable models give an empty dict.
    """
    names = list(layer_names)
    modules = dict(model.named_modules())
    try:
        import torch.fx

        graph = torch.fx.symbolic_trace(model).graph
    except Exception as exc:  # noqa: BLE001 - untraceable models: no consumers
        logger.warning("Unit consumers: model is not fx-traceable (%s)", exc)
        return {}

    readouts = infer_layer_readouts(model, names)
    wanted = set(names)
    result: dict[str, UnitConsumer] = {}
    for node in graph.nodes:
        if node.op != "call_module" or str(node.target) not in wanted:
            continue
        layer = str(node.target)
        units = _out_units(modules.get(layer))
        if units is None:
            continue
        cur = node
        consumer: str | None = None
        while len(cur.users) == 1:
            nxt = next(iter(cur.users))
            if nxt.op == "call_module" and _is_weight_layer(modules.get(str(nxt.target))):
                consumer = str(nxt.target)
                break
            kind, info = _classify(nxt, modules)
            # a norm re-adds its shift to silenced units unless it is the readout norm, after
            # which silencing happens (``MaskApplier``)
            if kind == "norm" and info != readouts[layer].norm:
                break
            if kind not in ("act", "norm", "pass"):
                break
            cur = nxt
        if consumer is None:
            continue
        cmod = modules[consumer]
        if isinstance(cmod, nn.Linear):
            n_in = int(cmod.in_features)
            if n_in % units != 0:
                continue
            result[layer] = UnitConsumer(layer, consumer, n_in // units)
        elif int(getattr(cmod, "groups", 1)) == 1 and int(cmod.in_channels) == units:  # type: ignore[union-attr]
            result[layer] = UnitConsumer(layer, consumer, 1)
    return result


def _apply_norm_eval(x: Tensor, bn: nn.modules.batchnorm._BatchNorm) -> Tensor:
    """BatchNorm in eval mode, functionally (no running-stat update, whatever ``bn.training``)."""
    use_batch_stats = bn.running_mean is None or bn.running_var is None
    return F.batch_norm(
        x,
        bn.running_mean,
        bn.running_var,
        bn.weight,
        bn.bias,
        training=use_batch_stats,
        momentum=0.0,
        eps=bn.eps,
    )


def make_readout_transform(
    readout: LayerReadout,
    module_map: Mapping[str, nn.Module],
    *,
    reducer: str | None = None,
    apply_activation: bool = False,
    reducer_kwargs: Mapping[str, Any] | None = None,
) -> Callable[[Tensor], Tensor]:
    """Capture transform for one layer's output, returning ``(B, U)`` unit values.

    - ``dense``: today's capture, unchanged: identity on 2D, ``(B, T, D)`` -> mean over ``T``;
      no activation (the scorer applies it).
    - ``channel``: ``x -> norm (eval-mode BatchNorm, if any) -> activation (if
      apply_activation and one was found) -> spatial reducer -> (B, C)``. ``reducer``: a conv
      reducer name (``conv_mean`` default; a non-conv name such as ``"linear"`` also means
      ``conv_mean``, see ``resolve_channel_reducer``). ``reducer_kwargs`` reach the reducer
      (``spacemath.scorer_reducer_kwargs`` builds them from scorer settings).
      Score the result with ``activations_to_scores(..., pre_reduced=True)``.
    """
    if readout.unit_kind == "dense":
        return _reduce_tensor_2d

    bn = module_map.get(readout.norm) if readout.norm else None
    if bn is not None and not isinstance(bn, nn.modules.batchnorm._BatchNorm):
        raise TypeError(f"readout norm {readout.norm!r} is {type(bn).__name__}, not a BatchNorm")
    activation = readout.activation if apply_activation else None
    slope = readout.negative_slope if readout.negative_slope is not None else 0.01
    reducer_fn = get_reducer(resolve_channel_reducer(reducer))
    kwargs = dict(reducer_kwargs or {})

    def _channel_readout(x: Tensor) -> Tensor:
        if bn is not None:
            x = _apply_norm_eval(x, bn)
        if activation == "relu":
            x = F.relu(x)
        elif activation == "leakyrelu":
            x = F.leaky_relu(x, slope)
        return reducer_fn(x, **kwargs)

    return _channel_readout


def make_readout_tap_transform(
    model: nn.Module,
    layer_names: Iterable[str] | None = None,
    readouts: Mapping[str, LayerReadout] | None = None,
    *,
    reducer: str | None = None,
    apply_activation: bool = False,
    reducer_kwargs: Mapping[str, Any] | None = None,
    dtype: torch.dtype | None = None,
) -> NodeTransformFactory:
    """A ``ModelProbe`` ``tap_transform`` reading every probed layer through its readout.

    ``readouts`` default to ``infer_layer_readouts(model, layer_names)``. Layers without a
    readout fall back to ``make_2d_reducer`` (today's mean-pooled capture). ``dtype``: cast
    the captured ``(B, U)`` values (e.g. ``torch.float16`` for a compact cache).
    """
    if readouts is None:
        names = list(layer_names) if layer_names is not None else []
        readouts = infer_layer_readouts(model, names)
    modules = dict(model.named_modules())
    transforms: dict[str, TensorTransform] = {
        name: make_readout_transform(
            r, modules, reducer=reducer, apply_activation=apply_activation, reducer_kwargs=reducer_kwargs
        )
        for name, r in readouts.items()
    }

    @per_node_transform
    def _factory(node: ProbeNode) -> TensorTransform:
        fn = transforms.get(node.name) or make_2d_reducer(node)
        if dtype is None:
            return fn
        return lambda t, f=fn: f(t).to(dtype=dtype)

    return _factory


def make_unit_capture(
    model: nn.Module,
    layer_names: Iterable[str],
    *,
    reducer: str | None = None,
    apply_activation: bool = False,
    reducer_kwargs: Mapping[str, Any] | None = None,
) -> tuple[NodeTransformFactory, dict[str, str | None] | None]:
    """``(tap_transform, activation_types)`` that read every layer's units as the scorer sees them.

    For a ``ModelProbe`` capture followed by an activation applied per layer (e.g.
    ``tasks.count_cluster_activity(tap_transform=..., activation_types=...)``): the captured
    (B, U) values, with ``activation_types`` applied, equal the unit values the embedding
    scores.

    - No channel (conv) layer among ``layer_names``: today's capture exactly,
      ``make_2d_reducer`` and, with ``apply_activation``, the activation of each layer that
      has no norm in between (``infer_activation_types``); ``None`` without it.
    - Otherwise channel layers go through :func:`make_readout_tap_transform` (norm,
      activation and reducer applied at capture), so their activation type is None; dense
      layers keep the plain capture and their activation type.
    """
    names = list(layer_names)
    readouts = infer_layer_readouts(model, names)
    act_types: dict[str, str | None] | None = (
        {n: (r.activation if r.norm is None else None) for n, r in readouts.items()}
        if apply_activation
        else None
    )
    if not any(r.unit_kind == "channel" for r in readouts.values()):
        return make_2d_reducer, act_types
    if act_types is not None:
        for n, r in readouts.items():
            if r.unit_kind == "channel":
                act_types[n] = None
    tap = make_readout_tap_transform(
        model,
        readouts=readouts,
        reducer=reducer,
        apply_activation=apply_activation,
        reducer_kwargs=reducer_kwargs,
    )
    return tap, act_types


__all__ = [
    "READOUT_POINTS",
    "LayerReadout",
    "has_channel_units",
    "infer_layer_readouts",
    "make_readout_tap_transform",
    "make_readout_transform",
    "make_unit_capture",
    "unit_kind_of",
]
