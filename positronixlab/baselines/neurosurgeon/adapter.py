"""Clean adapter around ``NeuroSurgeon`` (Lepori et al., 2023/2024).

Resolves the four HuggingFace-specific caveats of ``NeuroSurgeon.Models.CircuitModel``:
1. ``CircuitModel.forward`` passes ``return_dict=True`` -> bridged via :class:`HFForwardShim`.
2. ``CircuitModel.__call__`` accepts kwargs only -> :class:`NeuroSurgeonWrappedModel`
   supports standard positional ``model(x)`` and keyword ``model(x=x)`` calls.
3. ``CircuitModel._handle_model_freezing`` only freezes ``weight``/``bias``/
   ``position_embeddings``/``cls_token`` -> we freeze *all* non-mask parameters.
4. ``CircuitModel`` mutates the wrapped model in-place -> we ``copy.deepcopy``
   by default so the caller's base model remains untouched.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

from positronixlab.baselines.base import get_maskable_layer_names


def _import_neurosurgeon():
    """Import pip-installed ``NeuroSurgeon`` (Models + Masking).

    Handles ``NeuroSurgeon``'s undeclared ``torchmetrics`` dependency in
    ``NeuroSurgeon.Probing.circuit_probe`` so ``Models`` and ``Masking`` work
    even when ``torchmetrics`` is not installed.
    """
    import importlib
    import importlib.util
    import types

    try:
        return importlib.import_module("NeuroSurgeon")
    except ModuleNotFoundError as exc:
        if exc.name != "torchmetrics":
            raise ImportError(
                "NeuroSurgeon is not installed. Install with `pip install NeuroSurgeon` "
                "(or `pip install positronixlab[baselines]`)."
            ) from exc

        # Clean any half-initialized submodules before locating the installed package dir
        for k in [k for k in sys.modules if k == "NeuroSurgeon" or k.startswith("NeuroSurgeon.")]:
            sys.modules.pop(k, None)

        spec = importlib.util.find_spec("NeuroSurgeon")
        ns_pkg_dir: Path | None = None
        if spec and spec.submodule_search_locations:
            ns_pkg_dir = Path(list(spec.submodule_search_locations)[0])
        if ns_pkg_dir is None or not ns_pkg_dir.is_dir():
            raise ImportError(
                "NeuroSurgeon requires `torchmetrics` for `Probing`; install "
                "`torchmetrics` or reinstall `NeuroSurgeon`."
            ) from exc

        pkg = types.ModuleType("NeuroSurgeon")
        pkg.__path__ = [str(ns_pkg_dir)]  # type: ignore[attr-defined]
        pkg.__package__ = "NeuroSurgeon"
        sys.modules["NeuroSurgeon"] = pkg
        pkg.Masking = importlib.import_module("NeuroSurgeon.Masking")  # type: ignore[attr-defined]
        pkg.Models = importlib.import_module("NeuroSurgeon.Models")  # type: ignore[attr-defined]
        return pkg
    except ImportError as exc:
        raise ImportError(
            "NeuroSurgeon is not installed. Install with `pip install NeuroSurgeon` "
            "(or `pip install positronixlab[baselines]`)."
        ) from exc


def is_neurosurgeon_available() -> bool:
    """Return ``True`` if ``NeuroSurgeon`` can be imported."""
    try:
        _import_neurosurgeon()
        return True
    except ImportError:
        return False


class HFForwardShim(nn.Module):
    """Adapts any standard PyTorch ``nn.Module`` to ``CircuitModel``'s HF interface.

    - Accepts ``return_dict=True`` (silently stripped for non-HF models).
    - Wraps plain tensor outputs in ``SimpleNamespace(logits=out, loss=None)``.
    - Preserves submodule attribute paths under ``self.model`` (with
      ``target_layers`` automatically prefixed by ``"model."``).
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, *args: Any, return_dict: bool = True, **kwargs: Any) -> Any:
        pos_args = kwargs.pop("_pos_args", ())
        if pos_args:
            out = self.model(*pos_args, *args, **kwargs)
        elif "x" in kwargs and len(kwargs) == 1 and not args:
            out = self.model(kwargs["x"])
        else:
            out = self.model(*args, **kwargs)
        if hasattr(out, "logits") or hasattr(out, "loss"):
            return out
        return SimpleNamespace(logits=out, loss=None)


class NeuroSurgeonWrappedModel(nn.Module):
    """Ergonomic wrapper around ``NeuroSurgeon.Models.CircuitModel``."""

    def __init__(
        self,
        circuit_model: nn.Module,
        target_layers: list[str],
        mask_method: str,
        mask_unit: str,
        l0_lambda: float = 1e-8,
        shimmed: bool = True,
    ) -> None:
        super().__init__()
        self.circuit_model: Any = circuit_model
        self.target_layers = list(target_layers)
        self.mask_method = mask_method
        self.mask_unit = mask_unit
        self.l0_lambda = l0_lambda
        self._shimmed = shimmed

    @property
    def temperature(self) -> float:
        return float(self.circuit_model.temperature)

    @temperature.setter
    def temperature(self, value: float) -> None:
        self.circuit_model.temperature = value

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        if args:
            if len(args) == 1 and not kwargs:
                out = self.circuit_model(x=args[0])
            else:
                out = self.circuit_model(_pos_args=args, **kwargs)
        else:
            out = self.circuit_model(**kwargs)
        return out.logits if hasattr(out, "logits") else out

    def mask_parameters(self) -> list[nn.Parameter]:
        """Return all learnable mask parameters."""
        return [
            p
            for name, p in self.circuit_model.named_parameters()
            if p.requires_grad and "mask_params" in name
        ]

    def l0_loss(self) -> torch.Tensor:
        """Return unscaled L0 loss across all masked layers."""
        val = self.circuit_model._compute_l0_loss()
        if isinstance(val, torch.Tensor):
            return val
        first_param = next(self.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")
        return torch.tensor(float(val), device=device)

    def l0_statistics(self) -> dict[str, Any]:
        """Return ``CircuitModel.compute_l0_statistics()``."""
        return self.circuit_model.compute_l0_statistics()

    def set_ablate_mode(self, ablation: str, force_resample: bool = False) -> None:
        self.circuit_model.set_ablate_mode(ablation, force_resample=force_resample)

    def use_masks(self, value: bool, name_list: list[str] | None = None) -> None:
        prefixed: list[str] | None
        if name_list is not None and self._shimmed:
            prefixed = [
                n if n.startswith("model.") else f"model.{n}" for n in name_list
            ]
        else:
            prefixed = name_list
        self.circuit_model.use_masks(value, name_list=prefixed)

    def _extract_layer_masks(
        self,
    ) -> list[tuple[str, torch.Tensor, torch.Tensor | None, tuple[int, ...], int]]:
        """Return ``(name, full_mask, raw_param, native_shape, out_axis)`` per mask layer.

        ``full_mask`` is the library's own hard ``_compute_mask("weight_mask_params")``
        (already expanded to ``weight.shape``); ``native_shape`` is the shape of the
        learned ``weight_mask_params`` and ``out_axis`` the weight's output-unit axis
        (1 for HF GPT-2 ``Conv1D``, whose weight is ``(nx, nf)``; else 0).
        """
        from NeuroSurgeon.Masking.mask_layer import MaskLayer  # type: ignore

        layers: list[tuple[str, torch.Tensor, torch.Tensor | None, tuple[int, ...], int]] = []
        was_training = self.circuit_model.training
        self.circuit_model.eval()
        try:
            for name, mod in self.circuit_model.wrapped_model.named_modules():
                if not isinstance(mod, MaskLayer):
                    continue
                canonical = (
                    name[len("model.") :]
                    if (self._shimmed and name.startswith("model."))
                    else name
                )
                raw_param = getattr(mod, "weight_mask_params", None)
                raw = raw_param.detach().clone() if isinstance(raw_param, torch.Tensor) else None
                with torch.no_grad():
                    compute_mask: Any = mod._compute_mask
                    mask_t = compute_mask("weight_mask_params").detach().clone()
                native_shape = tuple(raw.shape) if raw is not None else tuple(mask_t.shape)
                out_axis = 1 if "GPTConv1D" in type(mod).__name__ else 0
                layers.append((canonical, mask_t, raw, native_shape, out_axis))
        finally:
            self.circuit_model.train(was_training)
        return layers

    @staticmethod
    def _is_per_unit(native_shape: tuple[int, ...], out_axis: int) -> bool:
        """True if the native mask has one entry per output unit (all other dims are 1)."""
        return all(d == 1 for i, d in enumerate(native_shape) if i != out_axis)

    def _neuron_masks_are_units(
        self, layers: list[tuple[str, torch.Tensor, torch.Tensor | None, tuple[int, ...], int]]
    ) -> bool:
        return self.mask_unit == "neuron" and all(
            self._is_per_unit(ns, ax) for _, _, _, ns, ax in layers
        )

    def extract_mask_tensors(
        self,
        binarize: bool = True,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Extract canonical dotted-name masks and raw mask scores from ``CircuitModel``.

        - ``mask_unit="weight"``: masks have ``weight.shape``.
        - ``mask_unit="neuron"`` where every layer's library mask is one entry per output
          unit (``Linear`` ``(out, 1)``, HF ``Conv1D`` ``(1, nf)``, ``1x1`` convs): 1D unit
          masks ``(out_units,)`` along the true output axis.
        - ``mask_unit="neuron"`` with any conv kernel > 1 (library mask ``(out, 1, kh, kw)``,
          one entry per output channel *and kernel position*): masks are returned at full
          ``weight.shape`` (the library's broadcast mask), for every layer, because they are
          not per-output-unit and collapsing them would change the forward pass.

        Returns:
            ``(binary_masks, raw_scores)`` keyed by the original model's dotted
            layer names (with the ``"model."`` shim prefix stripped).
        """
        layers = self._extract_layer_masks()
        as_units = self._neuron_masks_are_units(layers)
        binary_masks: dict[str, torch.Tensor] = {}
        raw_scores: dict[str, torch.Tensor] = {}
        for canonical, mask_t, raw, _native_shape, out_axis in layers:
            if raw is not None:
                raw_scores[canonical] = raw
            hard = mask_t > 0.5
            if as_units:
                # Library mask is constant along every non-output axis: take the output axis.
                index = [0] * hard.ndim
                index[out_axis] = slice(None)  # type: ignore[call-overload]
                unit = hard[tuple(index)].reshape(-1)
                binary_masks[canonical] = unit if binarize else unit.float()
            else:
                binary_masks[canonical] = hard if binarize else mask_t
        return binary_masks, raw_scores

    def extract_subnetwork_mask(self, name: str = "neurosurgeon") -> Any:
        """Export discovered mask as a canonical :class:`SubnetworkMask`.

        Always ``granularity="weight"`` at full ``weight.shape``: the library's neuron masks
        gate weight rows and leave biases untouched (unit granularity means activation
        silencing, the Atlas semantics). Neuron masks record the library's native mask shape
        under ``metadata["native_mask_shapes"]`` so
        :class:`~positronixlab.tasks.masks.MaskApplier` random controls sample over the
        library's own mask elements (whole units for per-unit masks).
        """
        from positronixlab.tasks.masks import NATIVE_SHAPES_KEY, SubnetworkMask

        layers = self._extract_layer_masks()
        binary_masks = {canonical: mask_t > 0.5 for canonical, mask_t, _, _, _ in layers}
        raw_scores = {canonical: raw for canonical, _, raw, _, _ in layers if raw is not None}
        stats = self.l0_statistics()
        metadata: dict[str, Any] = {
            "method": f"neurosurgeon:{self.mask_method}",
            "mask_unit": self.mask_unit,
            "l0": stats.get("total_l0"),
            "max_l0": stats.get("max_l0"),
        }
        if self.mask_unit == "neuron":
            metadata[NATIVE_SHAPES_KEY] = {
                canonical: tuple(int(d) for d in ns) for canonical, _, _, ns, _ in layers
            }
        return SubnetworkMask(
            name=name,
            granularity="weight",
            masks=binary_masks,
            scores=raw_scores if raw_scores else None,
            metadata=metadata,
        )


def _default_mask_hparams(mask_method: str, mask_unit: str) -> dict[str, Any]:
    if mask_method == "continuous_sparsification":
        return {
            "ablation": "none",
            "mask_unit": mask_unit,
            "mask_bias": False,
            "mask_init_value": 0.0,
        }
    if mask_method == "hard_concrete":
        return {
            "ablation": "none",
            "mask_unit": mask_unit,
            "mask_bias": False,
            "mask_init_percentage": 0.9,
        }
    if mask_method == "magnitude_pruning":
        return {
            "ablation": "none",
            "mask_bias": False,
            "prune_percentage": 0.5,
        }
    raise ValueError(f"Unsupported NeuroSurgeon mask_method: {mask_method!r}")


def wrap_with_neurosurgeon(
    model: nn.Module,
    target_layers: list[str] | None = None,
    mask_method: str = "continuous_sparsification",
    mask_unit: str = "weight",
    mask_hparams: dict[str, Any] | None = None,
    freeze_base: bool = True,
    l0_lambda: float = 1e-8,
    deepcopy_model: bool = True,
) -> NeuroSurgeonWrappedModel:
    """Wrap any PyTorch ``nn.Module`` in ``NeuroSurgeon.Models.CircuitModel``."""
    _import_neurosurgeon()
    from NeuroSurgeon.Masking.mask_layer import MaskLayer  # type: ignore
    from NeuroSurgeon.Models import CircuitConfig, CircuitModel  # type: ignore

    base = copy.deepcopy(model) if deepcopy_model else model
    layers = (
        list(target_layers)
        if target_layers is not None
        else get_maskable_layer_names(base)
    )
    if not layers:
        raise ValueError("No maskable target_layers found in model.")

    if mask_method == "magnitude_pruning" and mask_unit == "neuron":
        raise ValueError(
            "NeuroSurgeon magnitude_pruning always prunes individual weights; "
            "mask_unit='neuron' is not supported for it. Use mask_unit='weight'."
        )
    hparams = _default_mask_hparams(mask_method, mask_unit)
    if mask_hparams:
        hparams.update(mask_hparams)

    shimmed = HFForwardShim(base)
    prefixed_layers = [f"model.{name}" for name in layers]

    cfg = CircuitConfig(
        mask_method=mask_method,
        mask_hparams=hparams,
        target_layers=prefixed_layers,
        freeze_base=freeze_base,
        add_l0=False,  # Managed explicitly so non-HF models returning tensors work
        l0_lambda=l0_lambda,
    )
    circuit_model = CircuitModel(cfg, shimmed)
    # NeuroSurgeon creates its mask parameters on the CPU: keep them on the model's device.
    device = next((t.device for t in (*base.parameters(), *base.buffers())), None)
    if device is not None:
        circuit_model.to(device)

    # Harden base freezing: freeze ALL non-mask parameters (fixes NeuroSurgeon caveat #4)
    if freeze_base:
        for _mod_name, mod in circuit_model.wrapped_model.named_modules():
            if isinstance(mod, MaskLayer):
                for p_name, p in mod.named_parameters(recurse=False):
                    p.requires_grad = "mask_params" in p_name
            else:
                for p in mod.parameters(recurse=False):
                    p.requires_grad = False

    return NeuroSurgeonWrappedModel(
        circuit_model=circuit_model,
        target_layers=layers,
        mask_method=mask_method,
        mask_unit=mask_unit,
        l0_lambda=l0_lambda,
        shimmed=True,
    )


def strip_neurosurgeon_mask_keys(
    state_dict: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Separate base weights from a saved ``CircuitModel`` ``state_dict``."""
    clean_weights: dict[str, torch.Tensor] = {}
    mask_params: dict[str, torch.Tensor] = {}

    for key, val in state_dict.items():
        if not isinstance(val, torch.Tensor):
            continue
        k = key
        for prefix in ("circuit_model.wrapped_model.model.", "wrapped_model.model.", "wrapped_model."):
            if k.startswith(prefix):
                k = k[len(prefix) :]
                break
        if k.endswith(".weight_mask_params"):
            mask_params[k[: -len(".weight_mask_params")]] = val
            continue
        if k.endswith(".bias_mask_params"):
            continue
        clean_weights[k] = val

    return clean_weights, mask_params
