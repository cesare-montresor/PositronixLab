"""Layer and activation type enums used by the observer and the Atlas readout."""

from __future__ import annotations

from torch import nn

from positronixlab.spacemath.common import is_conv, is_linear


class LayerType:
    CONV = "conv"
    LINEAR = "linear"

    KNOWN_LAYERS = {
        CONV: is_conv,
        LINEAR: is_linear,
    }

    @classmethod
    def get_layer_type(cls, module: nn.Module) -> str:
        for layer_type, check_fn in cls.KNOWN_LAYERS.items():
            if check_fn(module):
                return layer_type
        return "unknown"


class ActivationType:
    RELU = "relu"
    LEAKY_RELU = "leakyrelu"
    LOGISTIC = "logistic"
    SOFTMAX = "softmax"

    KNOWN_ACTIVATIONS = {
        RELU: lambda m: isinstance(m, nn.ReLU),
        LEAKY_RELU: lambda m: isinstance(m, nn.LeakyReLU),
        LOGISTIC: lambda m: isinstance(m, nn.Sigmoid),
        SOFTMAX: lambda m: isinstance(m, nn.Softmax),
    }

    @classmethod
    def get_function(cls, activation_type: str) -> nn.ReLU | nn.LeakyReLU | nn.Sigmoid | nn.Softmax:
        if activation_type == cls.RELU:
            return nn.ReLU()
        if activation_type == cls.LEAKY_RELU:
            return nn.LeakyReLU()
        if activation_type == cls.LOGISTIC:
            return nn.Sigmoid()
        if activation_type == cls.SOFTMAX:
            return nn.Softmax(dim=1)
        raise ValueError(f"Unknown activation type: {activation_type}")

    @classmethod
    def get_activation_type(cls, module: nn.Module) -> str:
        for activation_type, check_fn in cls.KNOWN_ACTIVATIONS.items():
            if check_fn(module):
                return activation_type
        return "unknown"


__all__ = ["ActivationType", "LayerType"]
