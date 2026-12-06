# PositronixLab MetaModel System

`positronixlab/metamodel` provides the configurable neural network builder (`BaseModel`, `MetaModel`, `ResNet`), decoupled hyperparameter configuration (`MetaModelConfig`), loss/metric wrappers (`MetaCriterion`, `MetaMetric`), and sample transform pipeline (`MetaTransform`) used across training, observability, and NAS experiments.

## Architecture

`MetaModel` follows a three-stage sequential topology designed for modular inspection (`ModelProbe` / `ModelTopology`) and symmetric autoencoder construction:

```
              MetaModelConfig (BaseConfig)
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
  MetaModel(BaseModel)  MetaCriterion    MetaMetric
   ├─ nn_input   (nn.Sequential of blocks)
   ├─ nn_latent  (nn.Identity placeholder)
   └─ nn_output  (nn.Sequential of blocks)
```

Each block in `nn_input` and `nn_output` is assembled as an `OrderedDict` wrapped in `nn.Sequential` (and optionally wrapped in `ResNet(block)` when `input_dim == output_dim` and residuals are enabled):

```
  input ──► layer (Linear / Conv2d / ConvTranspose2d)
              ──► activation (ReLU / Sigmoid / Tanh / LeakyReLU)
              ──► [batch_norm (BatchNorm1d / BatchNorm2d / GroupNorm)]
              ──► [dropout (Dropout)]
              ──► (+ input if ResNet)
```

For `task="autoencoder"`, `nn_output` mirrors `nn_input` in reverse order (swapping `(in_dim, out_dim)` of each encoder block and mapping `cnn -> decnn`).

## Module Layout

| File | Public Exports | Responsibility |
|---|---|---|
| `positronixlab/metamodel/__init__.py` | `BaseModel`, `MetaCriterion`, `MetaMetric`, `MetaModel`, `MetaModelConfig`, `MetaTransform`, `ResNet`, plus lazy `ModelLoader`, `SOTAModel`, `OddOneOutHead` (from `positronixlab.baselines`) | PEP 562 lazy package re-exports (no eager `parallelazy` import). |
| `positronixlab/metamodel/config.py` | `MetaModelConfig` | Composable `BaseConfig` dataclass holding architecture, task, criterion, and block hyperparameters. |
| `positronixlab/metamodel/metamodel.py` | `BaseModel`, `MetaModel`, `ResNet` | Base checkpoint/device module, 3-stage configurable model builder, and residual wrapper. |
| `positronixlab/metamodel/metacriterion.py` | `MetaCriterion`, `MetaMetric` | Task-aware loss dispatch and evaluation metric helpers with custom registration hooks. |
| `positronixlab/metamodel/metatransform.py` | `MetaTransform` | String-configured `torchvision.transforms.Compose` wrapper implementing both `.apply(x)` and `__call__(x)`. |

---

# API Reference

## `config.py`

### `MetaModelConfig(BaseConfig)`

Composable dataclass inheriting `BaseConfig` (`signature()`, `to_dict()`, `to_yaml()`, `with_updates()`, `save()`, `load()`, `from_dict()`). Designed to be combined with other domain mixins (e.g. `LayerSpaceConfig`, `TrainConfig`, `DataConfig`, `TrialConfig`).

| Group | Field | Type | Default | Description |
|---|---|---|---|---|
| Identity | `name` (inherited) | `str` | `"default_config"` | Config identifier. |
| Task & Loss | `task` | `str` | `"classification"` | One of `"classification"`, `"regression"`, `"autoencoder"`. |
| | `criterion_type` | `str` | `"cross_entropy"` | Loss key consumed by `MetaCriterion`. |
| | `model_type` | `str` | `"fc"` | Backbone layer type (`"fc"`, `"cnn"`, `"decnn"`, `"rnn"`). |
| Input Stage | `input_data_shape` | `int` | `784` | Input feature count (FC) or input channels (CNN). |
| | `input_hidden_dim` | `int` | `32` | Output width of the first input block. |
| | `input_num_layers` | `int` | `2` | Number of blocks in `nn_input`. |
| | `input_reduce_every` | `int` | `0` | Halve width every `k` layers when `k > 1` and `layer_num % k == 0`. |
| | `input_dropout_every` | `int` | `0` | Dropout cadence (`> 0` applies every `k` layers; `<= 0` disables). |
| | `input_batch_norm` | `bool` | `True` | Include normalization in input blocks. |
| | `input_residual` | `bool` | `True` | Wrap non-first input blocks in `ResNet` when `in_dim == out_dim`. |
| Output Stage | `output_data_shape` | `int` | `10` | Final output dimension (classes / regression targets). |
| | `output_hidden_dim` | `int` | `32` | Hidden width for the first output block when `output_num_layers >= 2`. |
| | `output_num_layers` | `int` | `2` | Number of blocks in `nn_output` (ignored for `"autoencoder"`, which mirrors `input_num_layers`). |
| | `output_reduce_every` | `int` | `-1` | Halve width every `k` layers when `k > 1` and `(layer_num + 1) % k == 0`. |
| | `output_dropout_every` | `int` | `0` | Dropout cadence for output blocks (`> 0` every `k` layers; `<= 0` disables). |
| | `output_batch_norm` | `bool` | `True` | Include normalization in output blocks. |
| | `output_residual` | `bool` | `True` | Wrap non-last output blocks in `ResNet` when `in_dim == out_dim`. |
| Shared Block | `activation` | `str` | `"relu"` | One of `"relu"`, `"sigmoid"`, `"tanh"`, `"leaky_relu"`, `"elu"`. |
| | `dropout` | `float` | `0.5` | Dropout probability. |
| | `cnn_kernel_size` | `int` | `3` | Kernel size for `Conv2d` / `ConvTranspose2d`. |

---

## `metamodel.py`

### `BaseModel(nn.Module)`

Minimal base class fulfilling the `DeeplearningBase` / `DeeplearningTrain` contract (`model.device`) and providing checkpoint helpers.

| Member | Signature | Description |
|---|---|---|
| `__init__` | `(name: str = None, device = None)` | Sets `self.name`, `self.timestamp`, `self.basepath = None`, and `self.device` (defaults to CUDA if available, else CPU). |
| `model_path` | `(path = None) -> str` | Resolves absolute path to `<basepath>/<name>.pth` or `./checkpoint/<name>.pth` when `path` is `None`. |
| `save` | `(path = None) -> str` | Atomically saves `state_dict()` (temp file + `os.replace`; creates parent dirs). |
| `load` | `(path = None) -> str` | Loads `state_dict()` with `weights_only=True` (resolving via `model_path(path)`); raises `FileNotFoundError` if missing. |

### `MetaModel(BaseModel)`

Configurable 3-stage model (`nn_input -> nn_latent -> nn_output`) with an embedded `MetaCriterion`.

| Member | Description |
|---|---|
| `TASK_LIST` | `['classification', 'regression', 'autoencoder']` |
| `LAYER_TYPES` | `{'fc': nn.Linear, 'cnn': nn.Conv2d, 'decnn': nn.ConvTranspose2d, 'rnn': nn.RNN}` (`'transformer'` is not implemented and rejected; `'rnn'` is experimental). Classification/regression output: the last block is a bare layer (raw logits, no activation/BatchNorm/dropout). `input_reduce_every` / `output_reduce_every` both halve width on every N-th layer (1-based). |
| `__init__(name, config, device=None)` | Builds `criterion`, `nn_input`, `nn_latent`, `nn_output`, then moves to `device` if provided, else calls `to_gpu()`. |
| `forward(x)` | Passes `x` through `nn_input -> nn_latent -> nn_output`. |
| `loss(x, y, y_hat)` | Delegates to `self.criterion.loss(x, y, y_hat)`. |
| `to_gpu(num=None)` / `to_cpu()` | Moves parameters and updates `self.device`. |
| `build_model()` | Validates `task`/`model_type`, creates `MetaCriterion`, and builds all three stages. |
| `last_layer()` / `last_layer_size()` | Inspects the most recently added layer in `nn_output` (falling back to `nn_input`). |
| `layer_size(layer)` | Returns `(in_dim, out_dim)` for `nn.Linear`, `nn.Conv{1,2,3}d`, `nn.ConvTranspose{1,2,3}d`, and `nn.RNN`/`nn.LSTM`/`nn.GRU`. |
| `get_model_size() -> float` | Total parameter + buffer memory in MB. |
| `nmum_fop() -> int` | Rough MAC/parameter count across `nn.Linear`, `nn.Conv{1,2,3}d`, and `nn.RNN`/`nn.LSTM`/`nn.GRU` layers (note typo in method name). |
| `print(input_size=None)` | Lazy-imports `torchsummary.summary(...)` (optional dependency) and prints model size. `input_size` defaults to `(input_data_shape,)`; conv models must pass `(C, H, W)`. |

### `ResNet(nn.Module)`

Residual wrapper: `ResNet(module)` wraps an `nn.Module` (or `OrderedDict`, converted to `nn.Sequential`) and computes `self.module(inputs) + inputs`.

---

## `metacriterion.py`

### `MetaCriterion(config)`

- Reads `config.task` and `config.criterion_type`.
- Built-in `criterion_type` values: `cross_entropy`, `mse`, `mae` (`l1_loss`), `huber`, `bce_with_logits`, `bce`.
- `custom_loss(name, function)` registers `function(x, y, y_hat) -> Tensor`.
- When `task == "autoencoder"`, `loss(x, y, y_hat)` substitutes `y = x`.

### `MetaMetric(config, metric_type=None)`

- Defaults `metric_type` by `config.task`: `"classification" -> "accuracy"`, `"segmentation" -> "ioU"`, `"regression"`/`"autoencoder" -> "mse"`, anything else `-> "f1_score"`. Also supports `"mae"`; custom metrics may return floats.
- `metric(x, y, y_hat) -> Tensor` computes the detached metric tensor.

---

## `metatransform.py`

### `MetaTransform(transform_list)`

Builds a `torchvision.transforms.Compose` pipeline from a list of string keys and exposes `apply(x)`.

| Key | Underlying Transform |
|---|---|
| `to_tensor` | `transforms.ToTensor()` |
| `normalize` | `transforms.Normalize(mean=[0.5], std=[0.5])` |
| `normalize_image` | `transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` |
| `flatten` | `transforms.Lambda(lambda x: torch.flatten(x, start_dim=0))` (picklable top-level `_flatten`) |
| `to_float` | `transforms.Lambda(_to_float)` |
| `to_long` | `transforms.Lambda(_to_long)` |
| `augment_image` | `ToPILImage -> RandomHorizontalFlip -> RandomVerticalFlip -> RandomRotation(360) -> ColorJitter(0.2, 0.2, 0.2, 0.1) -> ToTensor -> ImageNet Normalize` |

---

## Known Limitations & Caveats

See [`reports/open/metamodel_analysis.md`](file:///home/cesare/Projects/PositronixLab/reports/open/metamodel_analysis.md) for historical audit notes. Key current caveat:

- **Final output block applies activation & batch norm**: be aware that `nn_output`'s last layer currently includes `activation` and `batch_norm` (when `output_batch_norm=True`).
