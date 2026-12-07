from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


def reduce_linear(activations: Tensor, **kwargs) -> Tensor:
    """Identity reducer for linear/MLP layers: (bs, U) -> (bs, U); (bs, T, U) -> mean over T."""
    if activations.ndim == 2:
        return activations
    if activations.ndim == 3:
        return activations.mean(dim=1)
    return activations.reshape(activations.shape[0], -1)


def reduce_conv_locality(
    activations: Tensor,
    locality_weight: float = 0.5,
    spatial_radius: int = 3,
    eps: float = 1e-8,
    **kwargs,
) -> Tensor:
    """
    Conv2d feature maps (bs, C, H, W) -> (bs, C) combining L2 magnitude and
    local max-pool concentration per sample. Already-reduced 2D (bs, C) passes through.

    Sign-blind (L2 norm and |x|): on pre-activations a strongly inhibited channel scores as
    high as a strongly firing one. Prefer ``conv_local_topk``, ``conv_gem`` or
    ``conv_active_fraction`` for ReLU networks.
    """
    if activations.ndim == 2:
        return activations
    if activations.ndim == 3:
        return torch.norm(activations, dim=2)
    B, C = activations.shape[:2]
    magnitude = torch.norm(activations.reshape(B, C, -1), dim=2)

    padding = spatial_radius // 2
    spatial = tuple(range(2, activations.ndim))
    magnitudes = activations.abs()  # pool |x| so strongly negative peaks count, as in denom
    if activations.ndim == 4:
        max_pooled = F.max_pool2d(magnitudes, kernel_size=spatial_radius, stride=1, padding=padding)
    elif activations.ndim == 5:
        max_pooled = F.max_pool3d(magnitudes, kernel_size=spatial_radius, stride=1, padding=padding)
    else:
        raise ValueError(f"reduce_conv_locality expects 2D-5D activations, got shape {tuple(activations.shape)}")
    denom = magnitudes.sum(dim=spatial, keepdim=True) + eps
    locality = (max_pooled / denom).mean(dim=spatial)

    magnitude = magnitude / (magnitude.max(dim=1, keepdim=True)[0] + eps)
    locality = locality / (locality.max(dim=1, keepdim=True)[0] + eps)
    return (1.0 - locality_weight) * magnitude + locality_weight * locality


def reduce_conv_mean(activations: Tensor, **kwargs) -> Tensor:
    """Conv feature maps (bs, C, ...) -> (bs, C) per-channel spatial mean (global average
    pooling). The default channel readout: on the activation's output it is mean(ReLU(x)), the
    channel's average firing. Already-reduced 2D (bs, C) passes through."""
    if activations.ndim <= 2:
        return activations
    return activations.mean(dim=tuple(range(2, activations.ndim)))


def reduce_conv_l2(activations: Tensor, **kwargs) -> Tensor:
    """Conv feature maps (bs, C, ...) -> (bs, C) per-channel L2 norm (sign-blind on
    pre-activations, see ``reduce_conv_locality``)."""
    if activations.ndim == 2:
        return activations
    B, C = activations.shape[:2]
    return torch.norm(activations.reshape(B, C, -1), dim=2)


def reduce_conv_mean_abs(activations: Tensor, **kwargs) -> Tensor:
    """Conv feature maps (bs, C, ...) -> (bs, C) per-channel mean absolute value (sign-blind
    on pre-activations, see ``reduce_conv_locality``)."""
    if activations.ndim == 2:
        return activations
    B, C = activations.shape[:2]
    return activations.reshape(B, C, -1).abs().mean(dim=2)


def reduce_conv_max(activations: Tensor, **kwargs) -> Tensor:
    """Conv feature maps (bs, C, ...) -> (bs, C) per-channel spatial max."""
    if activations.ndim == 2:
        return activations
    B, C = activations.shape[:2]
    return activations.reshape(B, C, -1).amax(dim=2)


def reduce_conv_local_topk(
    activations: Tensor,
    *,
    spatial_radius: int = 3,
    active_q: float = 0.8,
    top_n: int | None = None,
    gamma: float = 0.25,
    stride: int | None = None,
    **kwargs,
) -> Tensor:
    """
    Two-level (local -> global) Conv reducer:
      1. Locally average-pool feature maps into patches (sized by `spatial_radius`).
      2. Within each patch, select the top-N most active channels (`top_n`, or
         derived from `active_q` as `round((1 - active_q) * C)`).
      3. Aggregate each channel's winning local activations across patches using
         sublinear numerosity weighting: `mean_active * (count ** gamma) = sum / count ** (1 - gamma)`.
         - `gamma = 0.0`: pure conditional mean over winning patches (area-invariant).
         - `gamma = 0.25` (default): sublinear numerosity (localized objects and broad
           backgrounds both rank high while 1-patch flukes drop behind).
         - `gamma = 1.0`: pure sum over winning patches (linear in spatial area).

    Supports 2D pass-through `(bs, C)` and 3D/4D/5D (`Conv1d`/`Conv2d`/`Conv3d`) tensors.

    Closest published precedent: spatial winner-take-all (Makhzani & Frey 2015) and local
    competition (DISCOVER, Panousis & Chatzis 2023). Known limits: no zero gate (a channel can
    win a patch while silent, unless applied to ReLU output) and raw values are ranked across
    channels, which assumes comparable channel scales.
    """
    if activations.ndim == 2:
        return activations

    B, C = activations.shape[:2]
    k = max(1, int(spatial_radius))

    if activations.ndim == 3:
        L = activations.shape[2]
        kl = min(k, L)
        sl = kl if stride is None else max(1, int(stride))
        pooled = F.avg_pool1d(activations, kernel_size=kl, stride=sl, ceil_mode=True)
    elif activations.ndim == 4:
        H, W = activations.shape[2], activations.shape[3]
        kh, kw = min(k, H), min(k, W)
        sh = kh if stride is None else max(1, int(stride))
        sw = kw if stride is None else max(1, int(stride))
        pooled = F.avg_pool2d(activations, kernel_size=(kh, kw), stride=(sh, sw), ceil_mode=True)
    elif activations.ndim == 5:
        D, H, W = activations.shape[2], activations.shape[3], activations.shape[4]
        kd, kh, kw = min(k, D), min(k, H), min(k, W)
        sd = kd if stride is None else max(1, int(stride))
        sh = kh if stride is None else max(1, int(stride))
        sw = kw if stride is None else max(1, int(stride))
        pooled = F.avg_pool3d(
            activations, kernel_size=(kd, kh, kw), stride=(sd, sh, sw), ceil_mode=True
        )
    else:
        pooled = activations

    patches = pooled.reshape(B, C, -1)
    if top_n is not None:
        k_chan = max(1, min(C, int(top_n)))
    else:
        k_chan = max(1, min(C, round((1.0 - float(active_q)) * C)))

    topk_idx = torch.topk(patches, k=k_chan, dim=1, largest=True, sorted=False).indices
    mask = torch.zeros_like(patches)
    mask.scatter_(1, topk_idx, 1.0)

    count = mask.sum(dim=2)
    masked_sum = (patches * mask).sum(dim=2)
    return masked_sum / count.clamp_min(1.0).pow(1.0 - float(gamma))


def reduce_conv_active_fraction(activations: Tensor, eps: float = 1e-8, **kwargs) -> Tensor:
    """Conv maps (bs, C, ...) -> (bs, C): share of positions where the channel fires (> 0),
    the complement of APoZ (Hu et al. 2016). Scale-free and ReLU-faithful on pre-activations;
    blind to how strongly the channel fires."""
    if activations.ndim == 2:
        return activations
    B, C = activations.shape[:2]
    return (activations.reshape(B, C, -1) > eps).to(activations.dtype).mean(dim=2)


def reduce_conv_gem(activations: Tensor, gem_p: float = 3.0, eps: float = 1e-8, **kwargs) -> Tensor:
    """Conv maps (bs, C, ...) -> (bs, C): generalised mean of the ReLU output
    (GeM, Radenovic et al. 2018), ``mean(relu(x)^p)^(1/p)``: p = 1 mean pooling, p -> inf max
    pooling; p = 3 is the usual choice. A channel silent everywhere gives 0."""
    if activations.ndim == 2:
        return activations
    B, C = activations.shape[:2]
    pos = activations.reshape(B, C, -1).clamp_min(0.0)
    return pos.pow(gem_p).mean(dim=2).clamp_min(eps).pow(1.0 / gem_p) * (pos.amax(dim=2) > 0)


def reduce_seq_mean(activations: Tensor, **kwargs) -> Tensor:
    """Sequence activations (bs, T, U) -> (bs, U) via mean over sequence dim."""
    if activations.ndim == 2:
        return activations
    if activations.ndim == 3:
        return activations.mean(dim=1)
    return activations.reshape(activations.shape[0], -1)


def reduce_seq_max(activations: Tensor, **kwargs) -> Tensor:
    """Sequence activations (bs, T, U) -> (bs, U) via max over sequence dim."""
    if activations.ndim == 2:
        return activations
    if activations.ndim == 3:
        return activations.amax(dim=1)
    return activations.reshape(activations.shape[0], -1)


def reduce_seq_cls(activations: Tensor, **kwargs) -> Tensor:
    """Sequence activations (bs, T, U) -> (bs, U) taking token 0 ([CLS])."""
    if activations.ndim == 2:
        return activations
    if activations.ndim == 3:
        return activations[:, 0, :]
    return activations.reshape(activations.shape[0], -1)


def reduce_seq_energy(activations: Tensor, **kwargs) -> Tensor:
    """Sequence activations (bs, T, U) -> (bs, U) via L2 norm over sequence dim."""
    if activations.ndim == 2:
        return activations
    if activations.ndim == 3:
        return torch.norm(activations, dim=1)
    return activations.reshape(activations.shape[0], -1)


REDUCERS_BY_ARCH: dict[str, dict[str, Callable[..., Tensor]]] = {
    "linear": {
        "linear": reduce_linear,
    },
    "conv": {
        "conv_mean": reduce_conv_mean,
        "conv_local_topk": reduce_conv_local_topk,
        "conv_locality": reduce_conv_locality,
        "conv_l2": reduce_conv_l2,
        "conv_mean_abs": reduce_conv_mean_abs,
        "conv_max": reduce_conv_max,
        "conv_active_fraction": reduce_conv_active_fraction,
        "conv_gem": reduce_conv_gem,
    },
    "sequence": {
        "seq_mean": reduce_seq_mean,
        "seq_max": reduce_seq_max,
        "seq_cls": reduce_seq_cls,
        "seq_energy": reduce_seq_energy,
    },
}

REDUCERS: dict[str, Callable[..., Tensor]] = {
    name: fn for group in REDUCERS_BY_ARCH.values() for name, fn in group.items()
}

DEFAULT_REDUCER_BY_LAYER: dict[str, str] = {
    "linear": "linear",
    "conv": "conv_mean",
    "conv2d": "conv_mean",
    "conv1d": "conv_mean",
    "rnn": "seq_mean",
    "lstm": "seq_mean",
    "transformer": "seq_mean",
}


DEFAULT_CHANNEL_REDUCER = "conv_mean"


def resolve_channel_reducer(name: str | None) -> str:
    """Reducer name for a channel (conv) readout: ``name`` when it is a conv reducer, else
    ``conv_mean``. One reducer setting is shared by dense and channel layers, so a dense or
    sequence name (``"linear"``, ``"seq_mean"``, None) means the default for channels."""
    key = str(name).strip().lower() if name is not None else ""
    return key if key in REDUCERS_BY_ARCH["conv"] else DEFAULT_CHANNEL_REDUCER


def get_reducer(name: str) -> Callable[..., Tensor]:
    """Look up a reducer function by name from `REDUCERS`."""
    key = str(name).strip().lower()
    if key not in REDUCERS:
        raise KeyError(f"Unknown reducer '{name}'. Available: {sorted(REDUCERS)}")
    return REDUCERS[key]


def reducer_used_kwargs(name: str, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """The entries of ``kwargs`` that reducer ``name`` takes as named parameters (sorted).

    Reducers accept ``**kwargs`` and ignore what they do not use, so a full settings dict
    (e.g. ``scorer_reducer_kwargs(...)``) can be passed to any of them; this keeps only the
    settings that change its output, e.g. to key a cache: ``conv_mean`` -> ``{}``,
    ``conv_gem`` -> ``gem_p`` and ``eps``."""
    params = list(inspect.signature(get_reducer(name)).parameters.values())[1:]
    named = {
        p.name for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    }
    return {k: kwargs[k] for k in sorted(named) if k in kwargs}
