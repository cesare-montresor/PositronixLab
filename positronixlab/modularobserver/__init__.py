"""Activation caching and per-layer unit readouts for frozen models (built on ``modelprobe``)."""

from __future__ import annotations

from typing import Any

_LAZY_EXPORTS = {
    "ActivationCache": ("positronixlab.modularobserver.activation_cache", "ActivationCache"),
    "infer_layer_info": ("positronixlab.modularobserver.activation_cache", "infer_layer_info"),
    "infer_activation_types": ("positronixlab.modularobserver.activation_cache", "infer_activation_types"),
    "reduce_activation_2d": ("positronixlab.modularobserver.activation_cache", "reduce_activation_2d"),
    "LayerReadout": ("positronixlab.modularobserver.readout", "LayerReadout"),
    "has_channel_units": ("positronixlab.modularobserver.readout", "has_channel_units"),
    "infer_layer_readouts": ("positronixlab.modularobserver.readout", "infer_layer_readouts"),
    "infer_unit_consumers": ("positronixlab.modularobserver.readout", "infer_unit_consumers"),
    "UnitConsumer": ("positronixlab.modularobserver.readout", "UnitConsumer"),
    "make_readout_transform": ("positronixlab.modularobserver.readout", "make_readout_transform"),
    "make_readout_tap_transform": ("positronixlab.modularobserver.readout", "make_readout_tap_transform"),
    "make_unit_capture": ("positronixlab.modularobserver.readout", "make_unit_capture"),
    "unit_kind_of": ("positronixlab.modularobserver.readout", "unit_kind_of"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_path, attr = _LAZY_EXPORTS[name]
        module = __import__(module_path, fromlist=[attr])
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ActivationCache",
    "infer_layer_info",
    "infer_activation_types",
    "reduce_activation_2d",
    "LayerReadout",
    "has_channel_units",
    "infer_layer_readouts",
    "infer_unit_consumers",
    "UnitConsumer",
    "make_readout_transform",
    "make_readout_tap_transform",
    "make_unit_capture",
    "unit_kind_of",
]
