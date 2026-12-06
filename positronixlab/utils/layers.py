"""Low-level model/batch helpers shared by ``baselines``, ``tasks``, and ``dataprovider``.

Kept dependency-free (torch only) so lower layers can use them without importing
``baselines`` or ``tasks`` (which would create upward import cycles).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn

# Layer types supported by both Atlas observation and weight/neuron masking
MASKABLE_LAYER_TYPES: tuple[type[nn.Module], ...] = (nn.Linear, nn.Conv2d, nn.Conv1d, nn.Conv3d)


def _get_maskable_types() -> tuple[type[nn.Module], ...]:
    """Return tuple of maskable PyTorch layer classes (including HF Conv1D if available)."""
    try:
        from transformers.pytorch_utils import Conv1D  # type: ignore

        return MASKABLE_LAYER_TYPES + (Conv1D,)
    except Exception:
        return MASKABLE_LAYER_TYPES


def get_maskable_layer_names(
    model: nn.Module,
    include_types: tuple[type[nn.Module], ...] | None = None,
    exclude_patterns: Iterable[str] = (),
) -> list[str]:
    """Return canonical dotted names of maskable layers in *model*."""
    types = include_types if include_types is not None else _get_maskable_types()
    patterns = tuple(exclude_patterns)
    names: list[str] = []
    for name, module in model.named_modules():
        if not name:
            continue
        if isinstance(module, types):
            if any(pat in name for pat in patterns):
                continue
            names.append(name)
    return names


def unpack_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack ``(x, y)`` or ``(x, y, idx)`` batches uniformly."""
    if isinstance(batch, (tuple, list)):
        return batch[0], batch[1]
    raise TypeError(f"Expected (x, y) or (x, y, idx) batch, got {type(batch).__name__}")


__all__ = ["MASKABLE_LAYER_TYPES", "get_maskable_layer_names", "unpack_batch"]
