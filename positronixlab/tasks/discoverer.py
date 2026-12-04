"""Shared subnetwork discovery interface and control discoverers."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn

from positronixlab.baselines.base import get_maskable_layer_names
from positronixlab.tasks.masks import SubnetworkMask


def unpack_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack ``(x, y)`` or ``(x, y, idx)`` batches uniformly."""
    if isinstance(batch, (tuple, list)):
        return batch[0], batch[1]
    raise TypeError(f"Expected (x, y) or (x, y, idx) batch, got {type(batch).__name__}")


class SubnetworkDiscoverer(ABC):
    """Base interface for all functional modularity / subnetwork discovery methods."""

    name: str = "base"

    @abstractmethod
    def discover(
        self,
        model: nn.Module,
        dataloader: Iterable[Any],
        target_layers: list[str] | None = None,
        mask_name: str = "subnetwork",
        **kwargs: Any,
    ) -> SubnetworkMask:
        """Discover a subnetwork mask on *model* using *dataloader*."""

    def evaluation_model(self, model: nn.Module) -> nn.Module:
        """Model the discovered masks should be evaluated on (default: *model* itself)."""
        return model


class RandomMaskDiscoverer(SubnetworkDiscoverer):
    """Control baseline producing a random subnetwork mask of target density."""

    name = "random"

    def __init__(
        self,
        density: float = 0.5,
        granularity: str = "weight",
        seed: int = 0,
    ) -> None:
        if not (0.0 <= density <= 1.0):
            raise ValueError(f"density must be in [0, 1], got {density}")
        self.density = density
        self.granularity = granularity
        self.seed = seed

    def discover(
        self,
        model: nn.Module,
        dataloader: Iterable[Any] = (),
        target_layers: list[str] | None = None,
        mask_name: str = "random",
        **kwargs: Any,
    ) -> SubnetworkMask:
        layers = (
            list(target_layers)
            if target_layers is not None
            else get_maskable_layer_names(model)
        )
        modules = dict(model.named_modules())
        gen = torch.Generator()
        gen.manual_seed(self.seed)

        masks: dict[str, torch.Tensor] = {}
        for layer_name in layers:
            mod = modules.get(layer_name)
            weight = getattr(mod, "weight", None) if mod is not None else None
            if mod is None or not isinstance(weight, torch.Tensor):
                continue
            shape = (weight.shape[0],) if self.granularity == "unit" else tuple(weight.shape)
            masks[layer_name] = torch.rand(shape, generator=gen) < self.density

        return SubnetworkMask(
            name=mask_name,
            granularity=self.granularity,  # type: ignore[arg-type]
            masks=masks,
            metadata={"method": self.name, "density": self.density, "seed": self.seed},
        )


class UntrainedModelBaseline(SubnetworkDiscoverer):
    """Lepori et al. ``Random_Configs`` control: runs ``inner_discoverer`` on a re-initialized copy.

    As in the original, masks must be *evaluated* on the same random-init model they were
    trained on: :meth:`evaluation_model` returns that (deterministic, ``seed``-based) copy, and
    the benchmarks use it. Re-initialization calls each module's ``reset_parameters()``.
    """

    name = "untrained_baseline"

    def __init__(
        self,
        inner_discoverer: SubnetworkDiscoverer,
        seed: int = 0,
    ) -> None:
        self.inner_discoverer = inner_discoverer
        self.seed = int(seed)
        self.name = f"untrained_{inner_discoverer.name}"

    def _reinit_copy(self, model: nn.Module) -> nn.Module:
        reinit_model = copy.deepcopy(model)
        first_param = next(reinit_model.parameters(), None)
        devices = (
            [first_param.device.index]
            if (first_param is not None and first_param.is_cuda and first_param.device.index is not None)
            else []
        )
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)
            for mod in reinit_model.modules():
                reset_fn = getattr(mod, "reset_parameters", None)
                if callable(reset_fn):
                    reset_fn()
        return reinit_model

    def evaluation_model(self, model: nn.Module) -> nn.Module:
        return self._reinit_copy(model)

    def discover(
        self,
        model: nn.Module,
        dataloader: Iterable[Any],
        target_layers: list[str] | None = None,
        mask_name: str = "untrained_baseline",
        **kwargs: Any,
    ) -> SubnetworkMask:
        untrained_model = self._reinit_copy(model)
        mask = self.inner_discoverer.discover(
            untrained_model,
            dataloader,
            target_layers=target_layers,
            mask_name=mask_name,
            **kwargs,
        )
        meta = dict(mask.metadata)
        meta["untrained_control"] = True
        meta["reinit_seed"] = self.seed
        meta["inner_method"] = self.inner_discoverer.name
        return SubnetworkMask(
            name=mask.name,
            granularity=mask.granularity,
            masks=mask.masks,
            scores=mask.scores,
            metadata=meta,
        )
