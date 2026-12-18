"""Atlas-aided modular training: steer a network toward using subsets of units per module.

The clusters of each hidden layer (e.g. the Atlas clusters, refreshed during training by the
caller) define modules. On every sample, a module is *active* when its units' mean activity is at
least the module's mean over the batch; the units of the other modules are then attenuated by a
gate ``g = 1 - s`` (``s`` = the current strength, ramped up over epochs; noise units, label -1,
are their own modules). Modes:

- ``forward``: the layer output is multiplied by ``g`` (the function and the gradients change:
  the silenced units get only a ``g``-scaled gradient, so the active module's units are the ones
  trained on that sample);
- ``backward``: the output is unchanged, only its gradient is scaled by ``g`` (the network learns
  mostly through the active modules, inference is untouched);
- ``group_l1``: no gate; a group-lasso penalty ``sum_c sqrt(n_c) ||a_c(x)||_2 / n`` per layer
  and sample (whole modules pushed to go silent together), weighted by the strength.

Route modes act on the connections between modules (a sequential MLP: each ``Linear``'s input is
the previous ``Linear``'s activated output). For every ``Linear`` after a gated layer, the weights
split into blocks (source module of the previous layer -> target module of this layer; the output
layer is one target module). One block = one *hop*. Per sample:

- ``route``: a hop passes only when both its source and target modules are active (the others are
  attenuated by ``1 - s``): the signal is steered along module-to-module routes;
- ``route_backward``: same gates, on the gradient only;
- ``route_l1``: a per-sample group-lasso over hops, ``sum_{s,t} sqrt(n_s n_t) ||W_ts a_s(x)||``
  (unit cost per hop, weighted by its flow): each sample is pushed through few hops.

``shuffle=True`` permutes the labels (same module sizes): the control that the modules, not just
the gating, matter. Plain activation L1 is the other control (the caller's loss).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import torch
import torch.nn as nn

ModularMode = Literal["forward", "backward", "group_l1", "route", "route_backward", "route_l1"]
MODES = ("forward", "backward", "group_l1", "route", "route_backward", "route_l1")


def _module_index(labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Labels with noise units (-1) turned into singleton modules, as 0..k-1."""
    lab = labels.long().clone()
    noise = lab < 0
    base = int(lab.max().item()) + 1 if bool((~noise).any()) else 0
    lab[noise] = base + torch.arange(int(noise.sum()), device=lab.device)
    _, idx = torch.unique(lab, return_inverse=True)
    return idx, int(idx.max().item()) + 1


class ModularGate:
    """Gates / penalises hidden ``nn.Linear`` outputs by module (see the module docstring).

    ``attach(model, layers)`` registers forward hooks; ``set_labels`` installs (or refreshes) the
    modules; ``set_strength`` sets ``s`` in [0, 1] (gates) or the penalty weight (group_l1);
    ``penalty()`` returns the group-lasso term of the last forward pass (0 for the gate modes).
    Hooks act only in training mode and while labels are set.
    """

    def __init__(self, mode: ModularMode, *, shuffle: bool = False, seed: int = 0) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.strength = 0.0
        self._index: dict[str, tuple[torch.Tensor, int]] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._terms: list[torch.Tensor] = []
        self.kept_fraction: dict[str, float] = {}

    def attach(self, model: nn.Module, layers: Sequence[str]) -> ModularGate:
        """Hooks on ``layers`` (unit modes), or on every ``Linear`` whose predecessor (forward
        definition order) is one of ``layers`` (route modes)."""
        mods = dict(model.named_modules())
        if not self.mode.startswith("route"):
            for lid in layers:
                self._handles.append(mods[lid].register_forward_hook(self._hook(lid)))
            return self
        linears = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
        for prev, lid in zip(linears, linears[1:], strict=False):
            if prev in layers:
                self._handles.append(mods[lid].register_forward_hook(self._route_hook(prev, lid)))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def set_labels(self, labels: Mapping[str, torch.Tensor]) -> None:
        gen = torch.Generator().manual_seed(self.seed)
        self._index = {}
        for lid, lab in labels.items():
            lab = lab.detach().cpu().long()
            if self.shuffle:
                lab = lab[torch.randperm(lab.numel(), generator=gen)]
            self._index[lid] = _module_index(lab)

    def set_strength(self, strength: float) -> None:
        self.strength = float(strength)

    def penalty(self) -> torch.Tensor | float:
        if not self._terms:
            return 0.0
        out = torch.stack(self._terms).mean()
        self._terms = []
        return self.strength * out

    def _hook(self, lid: str):  # noqa: ANN202 - torch hook signature
        def fn(module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor | None:
            if not module.training or lid not in self._index or self.strength <= 0:
                return None
            idx, k = self._index[lid]
            idx = idx.to(out.device)
            a = torch.relu(out.float()).reshape(-1, out.shape[-1])
            onehot = torch.nn.functional.one_hot(idx, k).to(a.dtype)  # (units, modules)
            sizes = onehot.sum(0).clamp_min(1)
            if self.mode == "group_l1":
                norms = torch.sqrt((a * a) @ onehot + 1e-12)  # (samples, modules)
                self._terms.append((norms * sizes.sqrt()).sum(1).mean() / out.shape[-1])
                return None
            m = (a @ onehot) / sizes  # module mean activity per sample
            active = (m >= m.mean(0, keepdim=True)).to(a.dtype)  # (samples, modules)
            keep = active @ onehot.T  # (samples, units) in {0, 1}
            self.kept_fraction[lid] = float(keep.mean())
            g = (1.0 - self.strength * (1.0 - keep)).reshape(out.shape).to(out.dtype).detach()
            if self.mode == "forward":
                return out * g
            return out * g + (out - out * g).detach()  # value unchanged, gradient scaled by g

        return fn


    def _active(self, a: torch.Tensor, onehot: torch.Tensor) -> torch.Tensor:
        """(samples, modules) in {0, 1}: module mean activity >= its batch mean."""
        m = (a @ onehot) / onehot.sum(0).clamp_min(1)
        return (m >= m.mean(0, keepdim=True)).to(a.dtype)

    def _route_hook(self, src: str, lid: str):  # noqa: ANN202 - torch hook signature
        def fn(module: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor | None:
            if not module.training or src not in self._index or self.strength <= 0:
                return None
            assert isinstance(module, nn.Linear)
            sidx, ks = self._index[src]
            a = inp[0].float().reshape(-1, inp[0].shape[-1])
            if a.shape[1] != sidx.numel():
                raise ValueError(f"{lid}: input width {a.shape[1]} != units of {src} ({sidx.numel()})")
            S = torch.nn.functional.one_hot(sidx.to(a.device), ks).to(a.dtype)  # (inputs, ks)
            W = module.weight.float()
            Y = torch.einsum("bn,ns,on->bso", a, S, W)  # per-hop source contributions (B, ks, out)
            if lid in self._index:
                tidx, kt = self._index[lid]
                T = torch.nn.functional.one_hot(tidx.to(a.device), kt).to(a.dtype)  # (out, kt)
            else:  # output layer: one target module
                T = torch.ones(W.shape[0], 1, device=a.device, dtype=a.dtype)
            if self.mode == "route_l1":
                flow = torch.sqrt((Y * Y) @ T + 1e-12)  # (B, ks, kt)
                w = torch.sqrt(S.sum(0)[:, None] * T.sum(0)[None, :])
                self._terms.append((flow * w).sum((1, 2)).mean() / W.shape[0])
                return None
            act_s = self._active(a, S)  # (B, ks)
            act_t = self._active(torch.relu(out.float().reshape(-1, W.shape[0])), T) if lid in self._index \
                else torch.ones(a.shape[0], 1, device=a.device, dtype=a.dtype)
            hop = act_s[:, :, None] * (act_t @ T.T)[:, None, :]  # (B, ks, out) in {0, 1}
            self.kept_fraction[lid] = float((act_s[:, :, None] * act_t[:, None, :]).mean())
            g = (1.0 - self.strength * (1.0 - hop)).detach()
            y = (Y * g).sum(1)
            if module.bias is not None:
                y = y + module.bias.float()
            y = y.reshape(out.shape).to(out.dtype)
            if self.mode == "route":
                return y
            return y + (out - y).detach()  # value unchanged, gradient through the gated hops

        return fn


def ramp(epoch: int, warmup: int, ramp_epochs: int, peak: float) -> float:
    """Strength at ``epoch``: 0 before ``warmup``, then linear to ``peak`` over ``ramp_epochs``."""
    if epoch < warmup:
        return 0.0
    if ramp_epochs <= 0:
        return float(peak)
    return float(peak) * min(1.0, (epoch - warmup + 1) / ramp_epochs)


__all__ = ["MODES", "ModularGate", "ModularMode", "ramp"]
