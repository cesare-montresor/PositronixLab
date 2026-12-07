"""Synthetic image classification provider: offline, tiny, for conv-model smoke tests."""

from __future__ import annotations

from typing import Unpack

import torch
from torch import nn

from positronixlab.dataprovider.dataprovider import (
    BaseTensorDataset,
    DataProvider,
    DataProviderOptions,
    TransformLike,
)


class SyntheticImagesDataset(BaseTensorDataset):
    """``n_samples`` ``(channels, image_size, image_size)`` images in ``num_classes`` classes.

    Each class has one fixed random prototype image; a sample is its class prototype plus
    Gaussian noise of std ``noise`` (labels balanced, cycling over the classes). Fully
    determined by ``data_seed``, so every process rebuilds the same data with no download.
    """

    def __init__(
        self,
        *,
        n_samples: int = 512,
        num_classes: int = 4,
        channels: int = 3,
        image_size: int = 8,
        noise: float = 0.5,
        data_seed: int = 0,
        indices=None,
        transforms: TransformLike | None = None,
    ) -> None:
        gen = torch.Generator().manual_seed(int(data_seed))
        shape = (int(channels), int(image_size), int(image_size))
        prototypes = torch.randn(int(num_classes), *shape, generator=gen)
        y = torch.arange(int(n_samples)) % int(num_classes)
        x = prototypes[y] + float(noise) * torch.randn(int(n_samples), *shape, generator=gen)
        super().__init__(
            x.float(),
            y.long(),
            indices=indices,
            transforms=transforms,
            name_class=[str(c) for c in range(int(num_classes))],
        )


class SyntheticImagesDataProvider(DataProvider, plugin_name="synthetic_images"):
    """DataProvider for :class:`SyntheticImagesDataset` (zero download; wrap it in
    ``csordas:class_removal`` for leave-one-class-out subtasks, like CIFAR-10)."""

    def __init__(
        self,
        *,
        n_samples: int = 512,
        num_classes: int = 4,
        channels: int = 3,
        image_size: int = 8,
        noise: float = 0.5,
        data_seed: int = 0,
        **kwargs: Unpack[DataProviderOptions],
    ) -> None:
        super().__init__(**kwargs)
        self.name = "synthetic_images"
        self.num_features = int(channels) * int(image_size) * int(image_size)
        self.num_classes = int(num_classes)
        self.x_shape = (int(channels), int(image_size), int(image_size))
        self.y_shape = ()
        self.criterion = nn.CrossEntropyLoss()
        self.dataset = SyntheticImagesDataset(
            n_samples=n_samples,
            num_classes=num_classes,
            channels=channels,
            image_size=image_size,
            noise=noise,
            data_seed=data_seed,
            transforms=self.transforms,
        )
        self._split_dataset(self.dataset)
