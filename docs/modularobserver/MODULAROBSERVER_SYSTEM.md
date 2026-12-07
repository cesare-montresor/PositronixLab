# PositronixLab ModularObserver System

`positronixlab.modularobserver` holds the frozen-model **activation / score disk cache** (`ActivationCache`), its layer helpers, and the **per-layer unit readout** (`readout.py`). Activation capture is done by `positronixlab.modelprobe` (`ModelProbe`); the legacy v1 observer (`ModelMapper`, `ModularObserver`, `LayerObserver`) was removed on 2026-12-06 (use `modelprobe.ModelTopology` / `GraphFormatter` for graph tracing and export).

All exports are lazy (PEP 562): `ActivationCache`, `infer_activation_types`, `infer_layer_info`, `reduce_activation_2d`, `LayerReadout`, `infer_layer_readouts`, `make_readout_transform`, `make_readout_tap_transform`, `make_unit_capture`, `has_channel_units`, `unit_kind_of`.

## API Reference

### `readout.py` — per-layer unit readout

What one unit of a maskable layer is, and how it is read. Dense layers (`nn.Linear`, HF `Conv1D`) have one unit per output feature; conv layers (`_ConvNd`) one unit per output **channel** (D1).

- **`LayerReadout`** (frozen dataclass): `layer`, `unit_kind: "dense" | "channel"`, `norm: str | None` (BatchNorm module on this layer's output alone, applied in eval mode), `activation: "relu" | "leakyrelu" | None`, `residual: bool` (a residual add came before any activation), `negative_slope: float | None` (leaky ReLU). `to_dict()` gives the metadata form.
- **`infer_layer_readouts(model, layer_names, *, readout_point="pre_residual") -> dict[str, LayerReadout]`**: one fx trace. From each layer follows its single consumer through sign-preserving ops (dropout, max pooling, reshapes) and through at most one BatchNorm (only via element-wise ops, with as many features as the layer has units), stopping at a ReLU / leaky ReLU (module, function or method, inplace included), a residual add (`a + b`, `a += b`, `torch.add` of two tensors: `residual=True`, `activation=None`) or anything else. **Pre-residual readout (D2)**: the unit belongs to the conv that produced it and is read before the add, so a ResNet `conv2` reads `bn2(conv2(x))` with no activation; `"block_output"` is reserved (raises `NotImplementedError`). Untraceable models: bare unit kinds.
- **`make_readout_transform(readout, module_map, *, reducer=None, apply_activation=False, reducer_kwargs=None)`**: capture transform returning `(B, U)`. Dense: exactly today's capture (identity on 2D, `(B, T, D)` → mean over `T`; no activation, the scorer applies it). Channel: `x → BN (eval, running stats; never updates them) → activation (if apply_activation) → conv reducer → (B, C)`. `reducer`: a conv reducer name, default `conv_mean`; non-conv names (`"linear"`, `seq_*`, None) also mean `conv_mean` (`spacemath.resolve_channel_reducer`), since one reducer setting is shared by dense and channel layers. `reducer_kwargs` reach the reducer (`spacemath.scorer_reducer_kwargs(...)` builds them from scorer settings).
- **`make_readout_tap_transform(model, layer_names=None, readouts=None, *, reducer=None, apply_activation=False, reducer_kwargs=None, dtype=None)`**: a `ModelProbe` `tap_transform` (`per_node_transform` factory) reading every probed layer through its readout; layers without one fall back to `make_2d_reducer`.
- **`make_unit_capture(model, layer_names, *, reducer=None, apply_activation=False, reducer_kwargs=None) -> (tap_transform, activation_types)`**: for captures followed by a per-layer activation (`tasks.count_cluster_activity(tap_transform=..., activation_types=...)`): no conv layer → exactly `make_2d_reducer` + `infer_activation_types` (None without `apply_activation`); otherwise channel layers go through their readout (activation type None, already applied).
- **`has_channel_units(model, layer_names=None)`**, **`unit_kind_of(module)`**.
- Scoring contract: channel values already had norm / activation / reducer applied → score them with `activations_to_scores(..., pre_reduced=True)` (`LayerSpace` does it when the `observed_layers` entry has `pre_reduced=True`).

### `activation_cache.py`

Content-addressed disk cache for frozen-model layer activations or `[-1, 1]` unit scores, lazily exported from `positronixlab.modularobserver` with zero `parallelazy` dependency. Imports `positronixlab.modelprobe`, `positronixlab.spacemath.scoring` and `positronixlab.utils.layers` at module level (never `baselines`/`tasks`).

- **`CACHE_FORMAT_VERSION = 4`**: Format version validated on `try_load()` (unchanged by readouts: FC caches stay valid).
- **`reduce_activation_2d(act: torch.Tensor, module: nn.Module | None = None) -> torch.Tensor`**: Reduces layer activations to 2D `(B, U)` (pass-through for 2D; spatial mean (`conv_mean`, no norm or activation; backward compatibility only) for `_ConvNd` / 4D; sequence mean over `dim=1` for 3D; flatten otherwise).
- **`infer_activation_types(model, layer_names) -> dict[str, str | None]`**: fx-traced activation (`"relu"` / `"leakyrelu"` / None) applied to each layer's output, through sign-preserving ops (dropout, max pooling, reshapes). View over `infer_layer_readouts`: a layer whose readout has a BatchNorm, or reaches a residual add, reports None (results unchanged from before readouts).
- **`infer_layer_info(name, module, activation_type=None, *, readout=None, reducer=None, apply_activation=False) -> dict[str, Any]`**: Builds an `observed_layers` metadata dict (`name`, `out_units`, `layer_type`, `activation_type`) compatible with `LayerSpace`. For a channel `readout` it adds `readout` (dict), `readout_reducer` (resolved), `readout_apply_activation`, `pre_reduced=True`, and sets `activation_type` to the readout's activation. Dense entries never get extra keys.
- **`ActivationCache`**:
  ```python
  ActivationCache(
      cache_dir: str | Path,
      *,
      cache_mode: Literal["activations", "scores"] = "activations",
      cache_dtype: Literal["float16", "float32"] = "float32",
      scoring: str = "quantile",
      active_q: float = 0.80,
      reducer: str | None = None,
      apply_activation: bool = False,
      activation_fn: nn.Module | None = None,
      score_kwargs: dict[str, Any] | None = None,
  )
  ```
  - Capture: dense layers exactly as before (activations mode: `reduce_activation_2d`; scores mode: raw output scored with the activation). Channel layers go through `make_readout_transform` with the cache's `reducer` and `apply_activation` (scores mode: reducer kwargs from `active_q` / `score_kwargs`, then `pre_reduced=True` scoring).
  - `compute_cache_path(cache_root, *, signature_fields, cache_mode="activations", cache_dtype="float32", prefix="cache", scoring="quantile", active_q=0.80, reducer=None, apply_activation=False, score_kwargs=None, channel_readout=False) -> Path`: Deterministic SHA-1 content-addressed directory path under `cache_root`. Pass `channel_readout=has_channel_units(model, layers)` for conv models: the readout point, resolved conv reducer, `apply_activation` and the reducer's own settings (`spacemath.reducer_used_kwargs` of `scorer_reducer_kwargs(active_q, **score_kwargs)`: none for `conv_mean`, `gem_p` for `conv_gem`, radius/gamma/active_q for `conv_local_topk`) then join the key (both modes). With the default False the path is byte-identical to before readouts (FC caches stay valid).
  - `try_load() -> tuple[dict[str, Any], dict[str, torch.Tensor]] | None`: Loads `(metadata, tensors)` from `metadata.pt` / `tensors.pt` with `weights_only=True` if format version and `cache_mode` match, and every conv entry carries a readout built with this cache's reducer and `apply_activation` (a conv entry without `readout` predates readouts and is rebuilt).
  - `build(model, dataloader, *, device=None, target_layers=None, extra_metadata=None) -> tuple[dict[str, Any], dict[str, torch.Tensor]]`: Runs a single `eval()` + `torch.no_grad()` pass over `dataloader`, detaches/reduces (or scores) activations onto CPU, and persists atomically via PID-scoped temp files and `os.replace`. Capture uses `ModelProbe(mode="fx", fallback_to_async_hook=True, warn_on_fallback=False, backpressure=UnboundedPolicy())`; raises `RuntimeError` (chained from `probe.last_error`) if any callback errored or any frame was dropped. `target_layers=None` defaults to `utils.layers.get_maskable_layer_names(model)`.
  - `load_or_build(model_and_loader_fn, *, force_rebuild=False, device=None, target_layers=None, extra_metadata=None) -> tuple[dict[str, Any], dict[str, torch.Tensor], bool]`: Returns `(meta, tensors, cache_hit)`, invoking `model_and_loader_fn()` only on a cache miss (or when `force_rebuild=True`).
