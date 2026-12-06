from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

if TYPE_CHECKING:
    from positronixlab.pipeline import PipelineConfig

logger = logging.getLogger(__name__)


def resolve_model_device(model: nn.Module) -> torch.device:
    """``model.device`` when defined (``BaseModel``), else the first parameter/buffer's device."""
    device = getattr(model, "device", None)
    if device is not None:
        return torch.device(device)
    for tensor in model.parameters():
        return tensor.device
    for tensor in model.buffers():
        return tensor.device
    return torch.device("cpu")


class DeeplearningBase:
    
    def __init__(self, 
                 config: PipelineConfig, 
                 model: nn.Module, 
                 dataloader: DataLoader | None, 
                 optimizer: torch.optim.Optimizer | None = None,
                 draft=False,
                ):
        self.config = config
        
        self.model = model
        self.device: Any = resolve_model_device(model)
        self.dataloader = dataloader

        self.task = getattr(config, "task", None)
        self.draft = draft
        
        self.optimizer = optimizer

        self.batch_with_data = False
        self.batch_with_metrics = False

        self.metrics: dict[str, dict[str, Any]] = {}

        self._on_prediction = None
        self._batch_start = None
        self._batch_end = None
        self._epoch_start = None
        self._epoch_end = None



    @property
    def is_training(self):
        return self.optimizer is not None

    
    def add_metric(self, name: str, criterion=None, minimize: bool = True,  backward: bool = False):
        self.metrics[name] = {
            "name": name,
            "best_idx": 0,
            "history": [],
            "minimize": minimize,
            "criterion": criterion,
            "backward": backward
        }
    

    def process_batch(self, epoch: int, epoch_total: int, batch_idx: int, batch_total: int, data_batch: list[torch.Tensor]):  
        callback_data = data_batch if self.batch_with_data else None
        self._batch_did_start(epoch, epoch_total, batch_idx, batch_total, callback_data)
                
        self.model.train(self.is_training)
        
        if len(data_batch) == 2:  # standard case: x, y
            x, y = data_batch
        elif len(data_batch) == 3:  # (x, y, idx) from IndexedDataset for continual learning
            x, y, _idx = data_batch
        else:
            raise ValueError(
                f"Expected a batch of (x, y) or (x, y, idx), got {len(data_batch)} elements."
            )

        x = x.to(device=self.device)
        y = y.to(device=self.device)

        
        if self.optimizer is not None:
            self.optimizer.zero_grad()
        with torch.set_grad_enabled(self.is_training):
            y_hat = self.model(x)

        self._did_prediction(epoch, epoch_total, batch_idx, batch_total, data_batch, y_hat)

        metrics = {}
        backward_losses: list[torch.Tensor] = []
        with torch.set_grad_enabled(self.is_training):
            for name, metric in self.metrics.items():
                criterion = metric.get("criterion")
                if criterion is None:
                    raise ValueError(f"Metric {name!r} has no criterion defined.")
                loss = criterion(x, y, y_hat)

                if self.is_training and metric.get("backward"):
                    backward_losses.append(loss)

                metrics[name] = float(loss.detach().item()) if isinstance(loss, torch.Tensor) else float(loss)

            if backward_losses:
                total_loss = backward_losses[0]
                for extra_loss in backward_losses[1:]:
                    total_loss = total_loss + extra_loss
                total_loss.backward()

        if self.optimizer is not None:
            self.optimizer.step()

        self._batch_did_end(epoch, epoch_total, batch_idx, batch_total, metrics if self.batch_with_metrics else None)
        return metrics
            

    def process_epoch(self, dataloader: DataLoader | None, epoch: int, epoch_total: int, draft: int = False):
        if dataloader is None:
            raise ValueError("dataloader cannot be None")
        draft_batches = 20
        batch_total = len(dataloader)
        batch_cnt = 0
        batch_idx = -1
        epoch_metrics: dict[str, float] = {name: 0.0 for name in self.metrics.keys()}
        batch_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epoch_total}", unit="batch")
                    
        self._epoch_did_start(epoch, epoch_total)
        with torch.set_grad_enabled(self.is_training):
            
            for batch_idx, data_batch in enumerate(batch_bar):        
                batch_metrics = self.process_batch(epoch, epoch_total, batch_idx, batch_total, data_batch)
                for name, value in batch_metrics.items():
                    epoch_metrics.setdefault(name, 0.0)
                    epoch_metrics[name] += value

                batch_cnt += 1
                metrics_txt = " | ".join([f"{name}:{value:.5f}" for name, value in batch_metrics.items()])
                desc = f"E {epoch+1}/{epoch_total} | {metrics_txt}"
                batch_bar.set_description(desc)

                
                if draft:
                    draft_batches -= 1
                    if draft_batches <= 0:
                        logger.info("Draft train: early breaking.")
                        break


        if batch_cnt > 0:
            for name in list(epoch_metrics.keys()):
                epoch_metrics[name] /= batch_cnt

        for name, value in epoch_metrics.items():
            metric = self.metrics[name]
            history = metric["history"]
            
            best_idx = metric["best_idx"]
            cur_idx = len(history) 
            history.append(value)

            if metric["minimize"]:
                if value < history[best_idx]:
                    metric["best_idx"] = cur_idx
            else:
                if value > history[best_idx]:
                    metric["best_idx"] = cur_idx
        
        self._epoch_did_end(epoch, epoch_total, epoch_metrics)

        return dict(epoch_metrics), batch_idx, batch_total

    def on_prediction(self, callback ):
        self._on_prediction = callback
    
    def on_batch_start(self, callback, with_data=False):
        self._batch_start = callback
        self.batch_with_data = with_data

    def on_batch_end(self, callback, with_metrics=False):
        self._batch_end = callback
        self.batch_with_metrics = with_metrics

    def on_epoch_start(self, callback):
        self._epoch_start = callback

    def on_epoch_end(self, callback):
        self._epoch_end = callback

    def _did_prediction(self, epoch: int, epoch_total: int, batch_idx: int, batch_total: int, batch_data: Any, prediction: torch.Tensor):
        if self._on_prediction is not None:
            self._on_prediction(epoch, epoch_total, batch_idx, batch_total, batch_data, prediction)

    def _batch_did_start(self, epoch: int, epoch_total: int, batch_idx: int, batch_total: int, data: Any = None):
        if self._batch_start is not None:
            self._batch_start(epoch, epoch_total, batch_idx, batch_total, data)

    def _batch_did_end(self, epoch: int, epoch_total: int, batch_idx: int, batch_total: int, metrics: dict | None = None):
        if self._batch_end is not None:
            self._batch_end(epoch, epoch_total, batch_idx, batch_total, metrics)
    
    def _epoch_did_start(self, epoch: int, epoch_total: int):
        if self._epoch_start is not None:
            self._epoch_start(epoch, epoch_total)

    def _epoch_did_end(self, epoch: int, epoch_total: int, metrics: dict):
        if self._epoch_end is not None:
            self._epoch_end(epoch, epoch_total, metrics)

