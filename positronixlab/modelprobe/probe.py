"""High-level ModelProbe facade composing topology, tap backends, and ActivationBus."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Literal

import torch
from torch import nn

from positronixlab.modelprobe.bus import (
    ActivationBus,
    ActivationCallback,
    BackpressurePolicy,
    BusStats,
    LayerPort,
)
from positronixlab.modelprobe.taps import (
    AsyncHookTap,
    BackwardCallback,
    BlockingHookTap,
    ForwardCallback,
    FXTap,
    FXTraceError,
    PreForwardCallback,
    TapBackend,
    TapTransformSpec,
    WeightGradCallback,
)
from positronixlab.modelprobe.topology import (
    LayerFilter,
    ModelTopology,
    ProbeGraph,
    ProbeNode,
)

ProbeMode = Literal["fx", "async_hook", "blocking"]


class ModelProbe:
    """Zero-mutation observation and intervention facade for any PyTorch ``nn.Module``.

    Supports three execution modes:
    - ``"fx"``: External ``torch.fx`` side-tap wrapper (``torch.compile``-native,
      zero graph breaks, never mutates ``model.state_dict()``).
    - ``"async_hook"``: O(1) non-blocking forward hook tap + async :class:`ActivationBus`
      (works on any dynamic PyTorch model).
    - ``"blocking"``: Synchronous PyTorch hooks for modifying forward activations,
      backward gradients, or parameter gradients.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        mode: ProbeMode = "fx",
        layer_filter: LayerFilter | None = None,
        target_layers: list[str] | set[str] | None = None,
        observable_types: tuple[type[nn.Module], ...] | None = None,
        exclude_patterns: tuple[str, ...] = (),
        learnable_only: bool = True,
        leaf_only: bool = True,
        backpressure: BackpressurePolicy | None = None,
        tap_transform: TapTransformSpec = None,
        sample_every: int = 1,
        async_drain: bool = True,
        use_side_stream: bool = True,
        transfer_to_cpu: bool = False,
        fallback_to_async_hook: bool = True,
        warn_on_fallback: bool = True,
        clone_on_untraced_hook: bool = True,
        device: torch.device | None = None,
        on_graph_update: Callable[[ProbeGraph], None] | None = None,
    ) -> None:
        if mode not in ("fx", "async_hook", "blocking"):
            raise ValueError(f"Unsupported probe mode: {mode!r}")

        self.model = model
        self.requested_mode: ProbeMode = mode
        self._active_mode: ProbeMode = mode
        self.tap_transform: TapTransformSpec = tap_transform
        self.sample_every = sample_every
        self.fallback_to_async_hook = fallback_to_async_hook
        self.warn_on_fallback = warn_on_fallback
        self.clone_on_untraced_hook = clone_on_untraced_hook

        if device is not None:
            self.device = device
        else:
            model_dev = getattr(model, "device", None)
            if isinstance(model_dev, torch.device):
                self.device = model_dev
            else:
                first_param = next(model.parameters(), None)
                self.device = first_param.device if first_param is not None else torch.device("cpu")

        if layer_filter is None:
            layer_filter = LayerFilter(
                target_layers=set(target_layers) if target_layers is not None else None,
                observable_types=observable_types,
                exclude_patterns=tuple(exclude_patterns),
                learnable_only=learnable_only,
                leaf_only=leaf_only,
            )
        self.layer_filter = layer_filter
        self.topology = ModelTopology(
            model=model,
            layer_filter=layer_filter,
            on_graph_changed=on_graph_update,
        )

        self.bus = ActivationBus(
            backpressure=backpressure,
            async_drain=async_drain if mode != "blocking" else False,
            use_side_stream=use_side_stream,
            transfer_to_cpu=transfer_to_cpu,
            device=self.device,
        )

        self._backend: TapBackend | None = None
        self._blocking_tap: BlockingHookTap | None = BlockingHookTap() if mode == "blocking" else None

    @property
    def active_mode(self) -> ProbeMode:
        """The effective mode currently active (may be ``"async_hook"`` after FX fallback)."""
        return self._active_mode

    @property
    def is_attached(self) -> bool:
        return self._backend is not None and self._backend.is_attached

    # -----------------------------------------------------------------
    # Topology Inspection
    # -----------------------------------------------------------------

    def map(self, sample_input: Any = None) -> ProbeGraph:
        """Run static scan and (if ``sample_input`` is given) dynamic dataflow DAG trace."""
        return self.topology.map(self.model, sample_input=sample_input)

    def graph(self) -> ProbeGraph:
        return self.topology.graph

    def layer_names(self) -> list[str]:
        if not self.topology.graph.nodes:
            self.topology.scan_static()
        return list(self.topology.graph.nodes.keys())

    def node(self, name: str) -> ProbeNode | None:
        return self.topology.graph.nodes.get(name)

    def nodes_for_module(self, module: nn.Module) -> list[ProbeNode]:
        return self.topology.graph.nodes_for_module(module)

    # -----------------------------------------------------------------
    # Read-Only Activation Subscriptions (Virtual Ports)
    # -----------------------------------------------------------------

    def port(self, layer_name: str) -> LayerPort:
        """Return the virtual :class:`LayerPort` for ``layer_name``."""
        return self.bus.port(layer_name)

    def on_activation(self, callback: ActivationCallback | None) -> None:
        """Register (or clear) a global read-only activation callback on the :class:`ActivationBus`."""
        self.bus.on_activation(callback)

    # -----------------------------------------------------------------
    # Blocking Intervention Hooks (mode="blocking")
    # -----------------------------------------------------------------

    def _require_blocking(self) -> BlockingHookTap:
        if self._blocking_tap is None:
            raise RuntimeError(
                f"Blocking intervention hooks require mode='blocking' (current mode={self.requested_mode!r}). "
                "For non-blocking read-only observation, use probe.on_activation() or probe.port(name)."
            )
        return self._blocking_tap

    def on_pre_forward(self, callback: PreForwardCallback | None) -> None:
        self._require_blocking().set_pre_forward(callback)

    def on_forward(self, callback: ForwardCallback | None) -> None:
        self._require_blocking().set_forward(callback)

    def on_backward(self, callback: BackwardCallback | None) -> None:
        self._require_blocking().set_backward(callback)

    def on_weight_grad(self, callback: WeightGradCallback | None) -> None:
        self._require_blocking().set_weight_grad(callback)

    # -----------------------------------------------------------------
    # Attachment, Execution & Lifecycle
    # -----------------------------------------------------------------

    def wrap(
        self,
        *,
        compile: bool = False,
        compile_kwargs: dict[str, Any] | None = None,
        return_activations: bool = False,
    ) -> nn.Module:
        """Attach the configured tap backend and return the callable module.

        In ``mode="fx"``, returns an external :class:`FXTapWrapper` sharing
        ``self.model``'s parameters (never mutating ``self.model``). In hook
        modes, returns ``self.model`` with removable hooks attached.
        """
        self.detach()
        if not self.topology.graph.nodes:
            self.topology.scan_static()
        nodes = list(self.topology.graph.nodes.values())

        if self.requested_mode == "blocking":
            tap = self._require_blocking()
            self._backend = tap
            self._active_mode = "blocking"
            return tap.attach(self.model, nodes)

        if self.requested_mode == "fx":
            fx_tap = FXTap(
                self.bus,
                tap_transform=self.tap_transform,
                sample_every=self.sample_every,
                return_activations=return_activations,
                compile_graph=compile,
                compile_kwargs=compile_kwargs,
            )
            try:
                wrapped = fx_tap.attach(self.model, nodes)
                self._backend = fx_tap
                self._active_mode = "fx"
                return wrapped
            except FXTraceError as exc:
                if not self.fallback_to_async_hook:
                    raise
                if self.warn_on_fallback:
                    warnings.warn(
                        f"ModelProbe: FX tracing failed ({exc}); falling back to mode='async_hook'.",
                        RuntimeWarning,
                        stacklevel=2,
                    )

        clone_always = self.clone_on_untraced_hook and not self.topology.has_dynamic_trace
        async_tap = AsyncHookTap(
            self.bus,
            tap_transform=self.tap_transform,
            sample_every=self.sample_every,
            clone_always=clone_always,
            return_activations=return_activations,
        )
        self._backend = async_tap
        self._active_mode = "async_hook"
        return async_tap.attach(self.model, nodes)

    @contextmanager
    def observe(
        self,
        *,
        compile: bool = False,
        compile_kwargs: dict[str, Any] | None = None,
        return_activations: bool = False,
        flush_on_exit: bool = True,
        raise_on_error: bool = False,
    ) -> Iterator[nn.Module]:
        """Context manager that attaches the probe, yields the callable model, and cleans up."""
        callable_model = self.wrap(
            compile=compile,
            compile_kwargs=compile_kwargs,
            return_activations=return_activations,
        )
        try:
            yield callable_model
        finally:
            try:
                if flush_on_exit:
                    self.flush(raise_on_error=raise_on_error)
            finally:
                self.detach()

    def pause(self) -> None:
        self.bus.pause()
        if self._backend is not None:
            self._backend.pause()

    def resume(self) -> None:
        self.bus.resume()
        if self._backend is not None:
            self._backend.resume()

    def pace(self, timeout: float | None = None) -> bool:
        """Apply external backpressure pacing at a safe batch/step boundary."""
        return self.bus.pace(timeout=timeout)

    def flush(self, timeout: float | None = None, *, raise_on_error: bool = False) -> bool:
        """Block until all queued/in-flight activation frames finish draining."""
        return self.bus.flush(timeout=timeout, raise_on_error=raise_on_error)

    @property
    def last_error(self) -> BaseException | None:
        """Most recent exception raised inside an :class:`ActivationBus` callback."""
        return self.bus.last_error

    def stats(self) -> BusStats:
        return self.bus.stats()

    def detach(self) -> None:
        """Detach active hooks/wrapper without shutting down the ActivationBus."""
        if self._backend is not None:
            self._backend.detach()
            self._backend = None

    def close(self, *, flush: bool = True, timeout: float = 5.0) -> None:
        """Detach from the model and shut down the ActivationBus worker thread."""
        self.detach()
        self.bus.close(flush=flush, timeout=timeout)

    def __enter__(self) -> ModelProbe:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close(flush=True)
