from __future__ import annotations

from dataclasses import dataclass

from positronixlab.pipeline.config import BaseConfig


@dataclass
class TrainConfig(BaseConfig):
    """Composable training hyperparameter config for `DeeplearningTrain`.

    ``train_epochs`` is the canonical epoch count (used by templates and
    ``PipelineConfig``); ``epochs`` is a legacy alias. If only one of the two is
    changed from the default, the other is synced to it.
    """

    optimizer: str = "adamw"
    learning_rate: float = 0.001
    epochs: int = 10
    train_epochs: int = 10

    def __post_init__(self) -> None:
        parent_post_init = getattr(super(), "__post_init__", None)
        if parent_post_init is not None:  # cooperative when composed as a mixin
            parent_post_init()
        default = 10
        if self.epochs != default and self.train_epochs == default:
            self.train_epochs = self.epochs
        elif self.train_epochs != default and self.epochs == default:
            self.epochs = self.train_epochs
