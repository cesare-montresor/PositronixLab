# `positronixlab/metamodel` — Solved Issues Archive

> **Archived:** 2026-11-27 (`b414936`).
> **Active open issues:** See [open/metamodel_analysis.md](file:///home/cesare/Projects/PositronixLab/reports/open/metamodel_analysis.md).

---

## Resolved Bugs & Improvements

| ID | Summary | Resolution Evidence |
| :--- | :--- | :--- |
| **B2 (partial)** | Importing `MetaModelConfig`/`MetaTransform` pulled `parallelazy` | `metamodel/__init__.py` upgraded to PEP 562 lazy exports (also re-exports `ModelLoader`, `SOTAModel`, `OddOneOutHead`). *(Top-level `PipelineConfig` import in `metamodel.py`/`metacriterion.py` still open.)* |
| **B5 (`2ea821e`)** | Multi-layer CNN autoencoder crashed in `layer_size(ConvTranspose2d)` | Fixed during `2ea821e`; `test_cnn_autoencoder_multilayer_builds` passes without xfail. |
| **Cleanup** | `MetaTransform` lacked `__call__` & pickle-safe helpers; unused imports | Implemented `__call__` and top-level `_flatten`/`_to_float`/`_to_long` helpers; removed unused imports. |
| **B1 (P0, 2026-11-27)** | `MetaMetric.custom_metric` method shadowed by `self.custom_metric = {}` | Renamed dict to `self.custom_metrics` (`metacriterion.py:46, 59, 74-75`); xfail removed and passing. |
| **B3 (P0, 2026-11-27)** | `output_num_layers == 1` output `input_hidden_dim`; `output_hidden_dim` ignored | Checked `is_last_layer` before `is_first_layer` and used `output_hidden_dim` (`metamodel.py:252-261`); both xfails removed and passing. |
| **B8 (P0, 2026-11-27)** | `dropout_every == 0` enabled dropout on layer 0 instead of disabling | Removed `first_dropout = dropout_every == 0 and ...` across input/output/autoencoder blocks (`metamodel.py:225, 282, 326`); xfail removed and passing. |
| **B4 (P1, 2026-11-27)** | CNN classification/regression attached `BatchNorm2d` after `Linear` and lacked spatial pooling/`Flatten` | Inserted `nn.AdaptiveAvgPool2d(1)` + `nn.Flatten()` on first FC output layer after CNN and passed `model_type` to `block_batch_norm()` (`metamodel.py:273-286`); xfail removed and passing. |
| **B7 (P1, 2026-11-27)** | `MetaModel.__init__` ignored `device` arg and unconditionally called `to_gpu()` | Forwarded `name`/`device` to `super().__init__` and moved model to `torch.device(device)` when provided (`metamodel.py:61-75`); xfail removed and passing. |
| **B9 (P1, 2026-11-27)** | Hardcoded `padding=1` in `Conv2d`/`ConvTranspose2d` broke ResNet skip when `cnn_kernel_size != 3` | Computed `padding = self.config.cnn_kernel_size // 2` (`metamodel.py:173-178`); xfail removed and passing. |
| **B10 (P1, 2026-11-27)** | `nmum_fop()` indexed `kernel_size[1]` on `nn.Conv1d` causing `IndexError` | Replaced with `math.prod(layer.kernel_size)` and added RNN/LSTM/GRU support (`metamodel.py:424-436`); xfail removed and passing. |
| **B11 (P1, 2026-11-27)** | `layer_size()` failed on `ResNet` blocks and `ConvTranspose*d` | Unwrapped `nn.Sequential` `.layer` after `ResNet` and added `ConvTranspose{1,2,3}d` & `RNN`/`LSTM`/`GRU` support (`metamodel.py:398-412`); xfail removed and passing. |
| **B12 (`rnn`, P2, 2026-11-27)** | `'rnn'` listed in `LAYER_TYPES` but unimplemented in `block_layer()` / `block_batch_norm()` | Implemented `nn.RNN(input_dim, output_dim, batch_first=True)` and `BatchNorm1d` for `model_type == 'rnn'` (`metamodel.py:179-189`); xfail removed and passing. |
| **B13 (2026-11-30)** | `BaseModel.load()` lacked default `path=None` and `map_location=self.device` | Added `path=None` default and `map_location=self.device` (`metamodel.py:45-50`). |

---

Archived 2026-12-06 (v0.2.0)

- **B2 (rest)**: `PipelineConfig` imports in `metamodel.py` / `metacriterion.py` are `TYPE_CHECKING`-only; importing `positronixlab.metamodel` no longer needs `parallelazy`.
- **B3 / B4 / B7 / B8**: output head uses `output_hidden_dim` / `output_data_shape` correctly, CNN heads get `AdaptiveAvgPool2d + Flatten`, `device` is honoured, `dropout_every <= 0` disables dropout.
- **B6 (head)**: last classification/regression layer emits raw logits (no activation/BN/dropout).
- **B12 (decnn BN, transformer advertising)**: `decnn` supports BN/GroupNorm; `'transformer'` removed from `LAYER_TYPES`.
- **B13**: `load()` raises `FileNotFoundError`, uses `map_location`; `save()` is atomic (temp file + `os.replace`).
- **B14 / E2**: `torchsummary` imported lazily in `print()`, device passed as `.type`, conv models require `input_size`.
- **B15 (partial)**: `MetaMetric.custom_metrics` dict, regression/autoencoder default `mse`, `.detach()` only on tensors.
- **Design**: reduce cadence unified (`(layer_num + 1) % reduce_every`), `MetaTransform.__call__` added, unused imports removed.
