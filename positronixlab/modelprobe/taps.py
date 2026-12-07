"""Zero-mutation tap backends: FXTap (torch.compile), AsyncHookTap, and BlockingHookTap."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import torch
import torch.fx as fx
from torch import nn
from torch.utils.hooks import RemovableHandle

from positronixlab.modelprobe.bus import ActivationBus, ActivationFrame
from positronixlab.modelprobe.topology import ProbeNode
from positronixlab.spacemath.reducers import reduce_conv_mean

PreForwardCallback = Callable[..., Any]
ForwardCallback = Callable[..., Any]
BackwardCallback = Callable[..., Any]
WeightGradCallback = Callable[[nn.Module, nn.Parameter, torch.Tensor], torch.Tensor | None]

TensorTransform = Callable[[torch.Tensor], torch.Tensor]
NodeTransformFactory = Callable[[ProbeNode], TensorTransform | None]
TapTransformSpec = TensorTransform | NodeTransformFactory | dict[str, TensorTransform] | None


class FXTraceError(RuntimeError):
    """Raised when a model cannot be symbolically traced by ``torch.fx``."""


def _reduce_conv_2d(tensor: torch.Tensor) -> torch.Tensor:
    """Reduce ``_ConvNd`` output ``(B, C, *spatial)`` to ``(B, C)`` (handles Conv1d/2d/3d).

    Plain spatial mean (``spacemath`` ``conv_mean``), no norm or activation; kept for
    backward compatibility. Per-layer channel readouts: ``modularobserver.make_readout_tap_transform``."""
    return reduce_conv_mean(tensor)


def _reduce_tensor_2d(tensor: torch.Tensor) -> torch.Tensor:
    """Compile-friendly 2D reduction: ``(B, C, H, W) -> (B, C)``, ``(B, T, D) -> (B, D)``."""
    if tensor.ndim == 2:
        return tensor
    if tensor.ndim == 4:
        return tensor.mean(dim=(2, 3))
    if tensor.ndim == 3:
        return tensor.mean(dim=1)
    if tensor.ndim > 4:
        return tensor.mean(dim=tuple(range(2, tensor.ndim)))
    return tensor.reshape(tensor.shape[0], -1)


def make_2d_reducer(node: ProbeNode) -> TensorTransform:
    """Return a module-aware 2D reducer (handles ``Conv1d`` ``(B, C, L)`` vs ``(B, T, D)``)."""
    if isinstance(node.module_ref, nn.modules.conv._ConvNd):
        return _reduce_conv_2d
    return _reduce_tensor_2d


def _resolve_tap_transform(
    node: ProbeNode,
    tap_transform: TapTransformSpec,
) -> TensorTransform | None:
    """Resolve the per-node tap transform callable (if any)."""
    if tap_transform is None:
        return None
    if isinstance(tap_transform, dict):
        return tap_transform.get(node.name)
    return _resolve_callable_transform(tap_transform, node)


def _resolve_callable_transform(
    fn: TensorTransform | NodeTransformFactory,
    node: ProbeNode,
) -> TensorTransform | None:
    """Resolve whether ``fn`` is a ``NodeTransformFactory`` or a direct ``TensorTransform``."""
    if getattr(fn, "_is_node_transform_factory", False):
        return fn(node)  # type: ignore[arg-type, return-value]
    annotations = getattr(fn, "__annotations__", None)
    if isinstance(annotations, dict):
        first_ann = next(iter(annotations.values()), None)
        if first_ann is ProbeNode or first_ann == "ProbeNode":
            return fn(node)  # type: ignore[arg-type, return-value]
    return fn  # type: ignore[return-value]


def per_node_transform(factory: NodeTransformFactory) -> NodeTransformFactory:
    """Mark a ``(ProbeNode) -> Callable[[Tensor], Tensor] | None`` factory for ``tap_transform``."""
    factory._is_node_transform_factory = True  # type: ignore[attr-defined]
    return factory


def _fx_node_has_inplace_user(fx_node: fx.Node, root: nn.Module) -> bool:
    """Statically detect whether any immediate FX consumer mutates ``fx_node`` in-place."""
    for user in fx_node.users:
        if user.kwargs.get("inplace") is True:
            return True
        if user.op == "call_method" and isinstance(user.target, str):
            if user.target.endswith("_") and not user.target.endswith("__"):
                return True
        elif user.op == "call_function":
            name = getattr(user.target, "__name__", "")
            if isinstance(name, str) and name.endswith("_") and not name.endswith("__"):
                return True
        elif user.op == "call_module" and isinstance(user.target, str):
            try:
                submod = root.get_submodule(user.target)
                if getattr(submod, "inplace", False) is True:
                    return True
            except AttributeError:
                pass
    return False


def _extract_primary_tensor(output: Any) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    return None


def _compiler_disable(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``fn`` with ``torch.compiler.disable`` when available."""
    compiler_mod = getattr(torch, "compiler", None)
    disable = getattr(compiler_mod, "disable", None) if compiler_mod is not None else None
    if callable(disable):
        return disable(fn)  # type: ignore[no-any-return]
    return fn


# =====================================================================
# Abstract TapBackend
# =====================================================================


class TapBackend(ABC):
    """Common interface for all zero-mutation capture/intervention backends."""

    def __init__(self) -> None:
        self._attached: bool = False
        self._paused: bool = False

    @property
    def is_attached(self) -> bool:
        return self._attached

    @property
    def paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    @abstractmethod
    def attach(self, model: nn.Module, nodes: list[ProbeNode]) -> nn.Module:
        """Attach to ``model`` for ``nodes`` and return the callable module to invoke."""

    @abstractmethod
    def detach(self) -> None:
        """Remove all handles/wrappers, leaving the original model untouched."""


# =====================================================================
# 1. BlockingHookTap (Synchronous Intervention Mode)
# =====================================================================


class BlockingHookTap(TapBackend):
    """Synchronous PyTorch hook backend for activation steering, masking, and gradient edits."""

    def __init__(self) -> None:
        super().__init__()
        self._nodes: list[ProbeNode] = []
        self._handles: dict[str, list[RemovableHandle]] = {
            "pre_forward": [],
            "forward": [],
            "backward": [],
            "weight_grad": [],
        }
        self._pre_forward_cb: PreForwardCallback | None = None
        self._forward_cb: ForwardCallback | None = None
        self._backward_cb: BackwardCallback | None = None
        self._weight_grad_cb: WeightGradCallback | None = None

    def attach(self, model: nn.Module, nodes: list[ProbeNode]) -> nn.Module:
        self.detach()
        self._nodes = list(nodes)
        self._attached = True
        self._rewire_all()
        return model

    def detach(self) -> None:
        for kind in list(self._handles.keys()):
            self._clear_kind(kind)
        self._nodes = []
        self._attached = False

    def set_pre_forward(self, callback: PreForwardCallback | None) -> None:
        self._pre_forward_cb = callback
        if self._attached:
            self._wire_pre_forward()

    def set_forward(self, callback: ForwardCallback | None) -> None:
        self._forward_cb = callback
        if self._attached:
            self._wire_forward()

    def set_backward(self, callback: BackwardCallback | None) -> None:
        self._backward_cb = callback
        if self._attached:
            self._wire_backward()

    def set_weight_grad(self, callback: WeightGradCallback | None) -> None:
        self._weight_grad_cb = callback
        if self._attached:
            self._wire_weight_grad()

    def _clear_kind(self, kind: str) -> None:
        for h in self._handles[kind]:
            h.remove()
        self._handles[kind].clear()

    def _rewire_all(self) -> None:
        self._wire_pre_forward()
        self._wire_forward()
        self._wire_backward()
        self._wire_weight_grad()

    def _wire_pre_forward(self) -> None:
        self._clear_kind("pre_forward")
        cb = self._pre_forward_cb
        if cb is None:
            return
        seen: set[int] = set()
        for node in self._nodes:
            if id(node.module_ref) in seen:
                continue
            seen.add(id(node.module_ref))

            def _make(fn: PreForwardCallback):
                def _hook(m: nn.Module, inp: tuple[Any, ...]) -> Any:
                    if self._paused:
                        return None
                    return fn(m, inp)

                return _hook

            self._handles["pre_forward"].append(node.module_ref.register_forward_pre_hook(_make(cb)))

    def _wire_forward(self) -> None:
        self._clear_kind("forward")
        cb = self._forward_cb
        if cb is None:
            return
        seen: set[int] = set()
        for node in self._nodes:
            if id(node.module_ref) in seen:
                continue
            seen.add(id(node.module_ref))

            def _make(fn: ForwardCallback):
                def _hook(m: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
                    if self._paused:
                        return None
                    return fn(m, inp, out)

                return _hook

            self._handles["forward"].append(node.module_ref.register_forward_hook(_make(cb)))

    def _wire_backward(self) -> None:
        self._clear_kind("backward")
        cb = self._backward_cb
        if cb is None:
            return
        seen: set[int] = set()
        for node in self._nodes:
            if id(node.module_ref) in seen:
                continue
            seen.add(id(node.module_ref))

            def _make(fn: BackwardCallback):
                def _hook(m: nn.Module, grad_in: Any, grad_out: Any) -> Any:
                    if self._paused:
                        return None
                    return fn(m, grad_in, grad_out)

                return _hook

            self._handles["backward"].append(node.module_ref.register_full_backward_hook(_make(cb)))

    def _wire_weight_grad(self) -> None:
        self._clear_kind("weight_grad")
        cb = self._weight_grad_cb
        if cb is None:
            return
        seen_params: set[int] = set()
        for node in self._nodes:
            mod = node.module_ref
            for param in mod.parameters(recurse=False):
                if id(param) in seen_params or not param.requires_grad:
                    continue
                seen_params.add(id(param))

                def _make(m: nn.Module, p: nn.Parameter, fn: WeightGradCallback):
                    def _hook(grad: torch.Tensor) -> torch.Tensor | None:
                        if self._paused:
                            return None
                        return fn(m, p, grad)

                    return _hook

                self._handles["weight_grad"].append(param.register_hook(_make(mod, param, cb)))


# =====================================================================
# 2. AsyncHookTap (Read-Only Non-Blocking Eager Tap)
# =====================================================================


class _AsyncReturnWrapper(nn.Module):
    """Lightweight non-mutating wrapper returning ``(main_out, activations_dict)`` for ``AsyncHookTap``."""

    def __init__(self, model: nn.Module, captured: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self._wrapped_model = model
        self._captured = captured

    def forward(self, *args: Any, **kwargs: Any) -> tuple[Any, dict[str, torch.Tensor]]:
        out = self._wrapped_model(*args, **kwargs)
        return out, dict(self._captured)


class AsyncHookTap(TapBackend):
    """O(1) non-blocking forward hook tap feeding an :class:`ActivationBus` on a side stream."""

    def __init__(
        self,
        bus: ActivationBus,
        *,
        tap_transform: TapTransformSpec = None,
        sample_every: int = 1,
        clone_always: bool = False,
        return_activations: bool = False,
    ) -> None:
        super().__init__()
        if sample_every < 1:
            raise ValueError(f"sample_every must be >= 1, got {sample_every}")
        self.bus = bus
        self.tap_transform: TapTransformSpec = tap_transform
        self.sample_every = sample_every
        self.clone_always = clone_always
        self.return_activations = return_activations
        self._handles: list[RemovableHandle] = []
        self._step: int = -1
        self._latest_activations: dict[str, torch.Tensor] = {}

    def attach(self, model: nn.Module, nodes: list[ProbeNode]) -> nn.Module:
        self.detach()
        self._step = -1
        self._latest_activations.clear()

        def _step_pre_hook(_m: nn.Module, _inp: tuple[Any, ...]) -> None:
            self._step += 1
            if self.return_activations:
                self._latest_activations.clear()

        self._handles.append(model.register_forward_pre_hook(_step_pre_hook))

        for node in nodes:
            needs_clone = self.clone_always or node.has_inplace_consumer
            transform = _resolve_tap_transform(node, self.tap_transform)

            def _make_tap(
                layer_name: str,
                should_clone: bool,
                xform: TensorTransform | None,
            ):
                def _tap(_m: nn.Module, _inp: tuple[Any, ...], output: Any) -> None:
                    out_t = _extract_primary_tensor(output)
                    if out_t is None:
                        return
                    paused = self._paused or self.bus.paused
                    step = self._step
                    sampled = self.sample_every == 1 or (step % self.sample_every) == 0
                    if (paused or not sampled) and not self.return_activations:
                        return

                    act = out_t.detach()
                    if xform is not None:
                        act = xform(act)
                        if should_clone and act.data_ptr() == out_t.data_ptr():
                            act = act.clone()
                    elif should_clone:
                        act = act.clone()

                    if self.return_activations:
                        self._latest_activations[layer_name] = act

                    if paused or not sampled:
                        return

                    evt = None
                    stream = self.bus.stream
                    if stream is not None and act.is_cuda:
                        evt = torch.cuda.Event()
                        evt.record(torch.cuda.current_stream(act.device))
                        act.record_stream(stream)

                    self.bus.emit(
                        ActivationFrame(layer_name=layer_name, tensor=act, step=step, event=evt)
                    )

                return _tap

            self._handles.append(
                node.module_ref.register_forward_hook(_make_tap(node.name, needs_clone, transform))
            )

        self._attached = True
        if self.return_activations:
            return _AsyncReturnWrapper(model, self._latest_activations)
        return model

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._latest_activations.clear()
        self._attached = False


# =====================================================================
# 3. FXTap (Zero-Mutation External FX Wrapper, torch.compile-Native)
# =====================================================================


class FXTapWrapper(nn.Module):
    """External ``torch.fx`` wrapper sharing ``model``'s parameters and forking side-taps.

    The original ``model`` is never mutated: always save/load ``model.state_dict()``,
    never this wrapper.
    """

    def __init__(
        self,
        traced_graph: fx.GraphModule,
        tap_names: tuple[str, ...],
        bus: ActivationBus,
        *,
        sample_every: int = 1,
        return_activations: bool = False,
    ) -> None:
        super().__init__()
        self.traced_graph = traced_graph
        self._callable_graph: Callable[..., Any] = traced_graph
        self.tap_names = tap_names
        self.bus = bus
        self.sample_every = sample_every
        self.return_activations = return_activations
        self._paused: bool = False
        self._step: int = -1

    def compile(self, *args: Any, **kwargs: Any) -> None:
        """Compile only the pure FX graph with ``torch.compile`` (zero graph breaks)."""
        self._callable_graph = torch.compile(self.traced_graph, *args, **kwargs)

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    @_compiler_disable
    def _emit_activations(
        self, tap_tensors: tuple[torch.Tensor, ...]
    ) -> dict[str, torch.Tensor] | None:
        self._step += 1
        step = self._step
        activations_dict: dict[str, torch.Tensor] | None = {} if self.return_activations else None

        should_emit = (
            not self._paused
            and not self.bus.paused
            and (self.sample_every == 1 or (step % self.sample_every) == 0)
        )

        evt = None
        stream = self.bus.stream
        if should_emit and stream is not None:
            for t in tap_tensors:
                if isinstance(t, torch.Tensor) and t.is_cuda:
                    evt = torch.cuda.Event()
                    evt.record(torch.cuda.current_stream(t.device))
                    break

        for name, raw in zip(self.tap_names, tap_tensors, strict=True):
            extracted = _extract_primary_tensor(raw)
            if extracted is None:
                continue
            act = extracted.detach()
            if activations_dict is not None:
                activations_dict[name] = act
            if should_emit:
                if stream is not None and act.is_cuda:
                    act.record_stream(stream)
                self.bus.emit(
                    ActivationFrame(layer_name=name, tensor=act, step=step, event=evt)
                )

        return activations_dict

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        main_out, tap_tensors = self._callable_graph(*args, **kwargs)
        activations_dict = self._emit_activations(tap_tensors)
        if self.return_activations:
            return main_out, activations_dict
        return main_out


class FXTap(TapBackend):
    """Builds an external :class:`FXTapWrapper` without mutating the target model."""

    def __init__(
        self,
        bus: ActivationBus,
        *,
        tap_transform: TapTransformSpec = None,
        sample_every: int = 1,
        return_activations: bool = False,
        compile_graph: bool = False,
        compile_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if sample_every < 1:
            raise ValueError(f"sample_every must be >= 1, got {sample_every}")
        self.bus = bus
        self.tap_transform: TapTransformSpec = tap_transform
        self.sample_every = sample_every
        self.return_activations = return_activations
        self.compile_graph = compile_graph
        self.compile_kwargs = dict(compile_kwargs) if compile_kwargs else {}
        self._wrapper: FXTapWrapper | None = None

    @property
    def wrapper(self) -> FXTapWrapper | None:
        return self._wrapper

    def pause(self) -> None:
        super().pause()
        if self._wrapper is not None:
            self._wrapper.pause()

    def resume(self) -> None:
        super().resume()
        if self._wrapper is not None:
            self._wrapper.resume()

    def attach(self, model: nn.Module, nodes: list[ProbeNode]) -> FXTapWrapper:
        self.detach()

        try:
            traced = fx.symbolic_trace(model)
        except Exception as exc:
            raise FXTraceError(
                f"torch.fx.symbolic_trace failed on {type(model).__name__}: {exc}"
            ) from exc

        graph = traced.graph
        tap_names: list[str] = []
        tap_fx_nodes: list[fx.Node] = []

        nodes_by_name = {n.name: n for n in nodes}

        # Collect call_module nodes matching target names (preserve graph order)
        matched: list[tuple[str, fx.Node]] = []
        for fx_node in graph.nodes:
            if fx_node.op == "call_module" and isinstance(fx_node.target, str) and fx_node.target in nodes_by_name:
                matched.append((fx_node.target, fx_node))

        # Fork side-taps directly from matched FX nodes (with automatic in-place clone & custom transform)
        for name, fx_node in matched:
            probe_node = nodes_by_name[name]
            needs_clone = probe_node.has_inplace_consumer or _fx_node_has_inplace_user(fx_node, traced)
            transform = _resolve_tap_transform(probe_node, self.tap_transform)
            tap_node = fx_node
            with graph.inserting_after(fx_node):
                if needs_clone:
                    tap_node = graph.call_method("clone", args=(fx_node,))
                if transform is not None:
                    with graph.inserting_after(tap_node):
                        tap_node = graph.call_function(transform, args=(tap_node,))
            tap_names.append(name)
            tap_fx_nodes.append(tap_node)

        # Rewrite only the output node of the external FX graph to return (orig_output, taps_tuple)
        output_node = next((n for n in reversed(graph.nodes) if n.op == "output"), None)
        if output_node is None:
            raise FXTraceError(f"FX graph for {type(model).__name__} has no output node")

        orig_return = output_node.args[0]
        output_node.args = ((orig_return, tuple(tap_fx_nodes)),)

        graph.lint()
        traced.recompile()

        wrapper = FXTapWrapper(
            traced_graph=traced,
            tap_names=tuple(tap_names),
            bus=self.bus,
            sample_every=self.sample_every,
            return_activations=self.return_activations,
        )
        if self.compile_graph:
            wrapper.compile(**self.compile_kwargs)

        self._wrapper = wrapper
        self._attached = True
        return wrapper

    def detach(self) -> None:
        self._wrapper = None
        self._attached = False
