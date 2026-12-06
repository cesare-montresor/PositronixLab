# PositronixLab ModularObserver System

`positronixlab.modularobserver` now holds only the frozen-model **activation / score disk cache** (`ActivationCache`) and its layer helpers. Activation capture is done by `positronixlab.modelprobe` (`ModelProbe`); the legacy v1 observer (`ModelMapper`, `ModularObserver`, `LayerObserver`) was removed on 2026-12-06 (use `modelprobe.ModelTopology` / `GraphFormatter` for graph tracing and export).

All exports are lazy (PEP 562): `ActivationCache`, `infer_activation_types`, `infer_layer_info`, `reduce_activation_2d`.

## API Reference

### `activation_cache.py`

Content-addressed disk cache for frozen-model layer activations or `[-1, 1]` unit scores, lazily exported from `positronixlab.modularobserver` with zero `parallelazy` dependency. Imports `positronixlab.modelprobe`, `positronixlab.spacemath.scoring` and `positronixlab.utils.layers` at module level (never `baselines`/`tasks`).

- **`CACHE_FORMAT_VERSION = 3`**: Format version validated on `try_load()`.
- **`reduce_activation_2d(act: torch.Tensor, module: nn.Module | None = None) -> torch.Tensor`**: Reduces layer activations to 2D `(B, U)` (pass-through for 2D; spatial mean for `_ConvNd` / 4D; sequence mean over `dim=1` for 3D; flatten otherwise).
- **`infer_activation_types(model, layer_names) -> dict[str, str | None]`**: fx-traced activation (`"relu"` / `"leakyrelu"` / None) applied to each layer's output, through sign-preserving ops (dropout, max pooling, reshapes).
- **`infer_layer_info(name: str, module: nn.Module) -> dict[str, Any]`**: Builds an `observed_layers` metadata dict (`name`, `out_units`, `layer_type`, `activation_type=None`) compatible with `LayerSpace`.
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
  )
  ```
  - `compute_cache_path(cache_root, *, signature_fields, cache_mode="activations", cache_dtype="float32", prefix="cache", scoring="quantile", active_q=0.80, reducer=None, apply_activation=False) -> Path`: Deterministic SHA-1 content-addressed directory path under `cache_root`.
  - `try_load() -> tuple[dict[str, Any], dict[str, torch.Tensor]] | None`: Loads `(metadata, tensors)` from `metadata.pt` / `tensors.pt` with `weights_only=True` if format version and `cache_mode` match.
  - `build(model, dataloader, *, device=None, target_layers=None, extra_metadata=None) -> tuple[dict[str, Any], dict[str, torch.Tensor]]`: Runs a single `eval()` + `torch.no_grad()` pass over `dataloader`, detaches/reduces (or scores) activations onto CPU, and persists atomically via PID-scoped temp files and `os.replace`. Capture uses `ModelProbe(mode="fx", fallback_to_async_hook=True, warn_on_fallback=False, backpressure=UnboundedPolicy())`; raises `RuntimeError` (chained from `probe.last_error`) if any callback errored or any frame was dropped. `target_layers=None` defaults to `utils.layers.get_maskable_layer_names(model)`.
  - `load_or_build(model_and_loader_fn, *, force_rebuild=False, device=None, target_layers=None, extra_metadata=None) -> tuple[dict[str, Any], dict[str, torch.Tensor], bool]`: Returns `(meta, tensors, cache_hit)`, invoking `model_and_loader_fn()` only on a cache miss (or when `force_rebuild=True`).
