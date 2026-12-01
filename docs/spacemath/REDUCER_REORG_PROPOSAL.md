# Proposal: Architecture-Modular Reducers & Invariant Scoring Boundary

**Audience:** `positronixlab` & `AtlasCompose` maintainers  
**Status:** Draft / Request for Comment (no breaking changes yet)  
**Scope:** `positronixlab.spacemath.reducers`, `scoring.py`, `modularspace` / `pipeline` configs, and downstream `AtlasCompose` workers/configs

---

## 1. Goal & Core Principle

Enforce a clean architectural boundary in the observation $\to$ embedding pipeline:

```mermaid
flowchart LR
    A["Architecture-Specific Activations<br/>FC (B, U) | CNN (B, C, H, W) | Seq (B, T, U) | ..."]
    --> R["Architecture Reducers<br/>spacemath/reducers/"]
    R -->|"Invariant Tensor (B, U)"| S["Architecture-Invariant Pipeline<br/>Scoring -> Weighting -> Contrast -> Losses -> Clustering -> UI"]
```

- **Before reduction:** Architecture-specific (`linear`, `conv`, `sequence`, and future `attention`, `graph`, `moe`, etc.).
- **At and after scoring:** Strictly **architecture-invariant** — every downstream stage operates solely on `(B, U)` tensors and knows nothing about spatial radii, locality weights, sequence tokens, or numerosity exponents.

---

## 2. Current Pain Points

1. **Flat prefix-based module:** All architecture reducers live in a single file ([reducers.py](file:///home/cesare/Projects/PositronixLab/positronixlab/spacemath/reducers.py)) distinguished only by function-name prefixes (`reduce_conv_*`, `reduce_seq_*`, `reduce_linear`).
2. **Parameter leakage across layers & repos:** Every new architecture-specific reducer parameter (e.g., `cnn_locality_weight`, `spatial_radius`, `numerosity_gamma`) currently has to be threaded manually through:
   - `spacemath/scoring.py` (`activations_to_scores`)
   - `modularspace/space_step.py` (`SpaceStepSpec`, `_CONFIG_KEY_MAP`)
   - `modularspace/config.py` (`LayerSpaceConfig`)
   - `modularspace/layerspace.py` (`LayerSpace`)
   - `modularobserver/activation_cache.py`
   - `AtlasCompose` worker configs & Ax/YAML templates
3. **Single reducer string for hybrid models:** Real models mix layer types (e.g., CNN backbone + FC classifier, or ViT Conv stem + Transformer blocks + MLP head). A single `modular_space_reducer: str | None` cannot specify *"use `conv_local_topk` for Conv layers and `linear` for FC layers"* without relying solely on `DEFAULT_REDUCER_BY_LAYER`.

---

## 3. Proposed Lightweight Reorganization

Keep it minimal — no deep folder hierarchies or abstract class boilerplate.

### 3.1 Split `reducers.py` into a small `spacemath/reducers/` package

```text
positronixlab/spacemath/reducers/
├── __init__.py    # Unified registry (REDUCERS, REDUCERS_BY_ARCH, DEFAULT_REDUCER_BY_LAYER,
│                  # get_reducer, reduce_activations) + backward-compatible re-exports
├── linear.py      # Linear / MLP reducers
├── conv.py        # Conv1d / Conv2d / Conv3d reducers (local_topk, locality, l2, mean_abs, max)
└── sequence.py    # RNN / LSTM / Transformer reducers (mean, max, cls, energy)
```

Adding a new architecture family (e.g., `attention.py` for multi-head attention or `graph.py` for GNNs) becomes a single self-contained file + one registration entry in `reducers/__init__.py`.

### 3.2 Replace leaked per-reducer kwargs with `reducer_kwargs`

Instead of adding new top-level fields (`modular_cnn_locality`, `modular_space_spatial_radius`, `modular_space_numerosity_gamma`, ...) across `scoring.py`, `SpaceStepSpec`, `LayerSpaceConfig`, and `AtlasCompose`:

```python
# Architecture-invariant signature in scoring.py:
def activations_to_scores(
    activations: Tensor,
    *,
    layer_type: str = "linear",
    score_method: str = "quantile",
    reducer: str | Mapping[str, str] | None = None,
    reducer_kwargs: Mapping[str, Any] | None = None,
    activation_fn: nn.Module | None = None,
    apply_activation: bool = False,
    active_q: float = 0.8,
    score_scale: float = 2.0,
    relu_zero_guard: bool = False,
    eps: float = 1e-8,
) -> Tensor: ...
```

And in configs (`LayerSpaceConfig` / `SpaceStepSpec` / `PipelineConfigV2`):
- `modular_space_reducer: str | dict[str, str] | None = None`  
  (Accepts either a single reducer name or a per-architecture override map such as `{"conv": "conv_local_topk", "linear": "linear", "transformer": "seq_mean"}`.)
- `modular_space_reducer_kwargs: dict[str, Any] = field(default_factory=dict)`  
  (Forwarded directly to the selected reducer, e.g., `{"spatial_radius": 3, "gamma": 0.25}`.)

### 3.3 Registry Structure (`REDUCERS_BY_ARCH`)

Expose both the existing flat `REDUCERS` dict and a grouped `REDUCERS_BY_ARCH` view for UI dropdowns, Ax search spaces, and validation in `AtlasCompose`:

```python
REDUCERS_BY_ARCH: dict[str, dict[str, Callable[..., Tensor]]] = {
    "linear": {"linear": reduce_linear},
    "conv": {
        "conv_local_topk": reduce_conv_local_topk,
        "conv_locality": reduce_conv_locality,
        "conv_l2": reduce_conv_l2,
        "conv_mean_abs": reduce_conv_mean_abs,
        "conv_max": reduce_conv_max,
    },
    "sequence": {
        "seq_mean": reduce_seq_mean,
        "seq_max": reduce_seq_max,
        "seq_cls": reduce_seq_cls,
        "seq_energy": reduce_seq_energy,
    },
}
```

---

## 4. Impact & Migration Plan for `AtlasCompose`

### What does **NOT** break (100% backward compatible in Phase 1)
- **All existing imports continue to work:**
  - `from positronixlab.spacemath import reduce_conv_l2, reduce_conv_local_topk, REDUCERS, get_reducer`
  - `from positronixlab.spacemath.reducers import reduce_conv_l2, DEFAULT_REDUCER_BY_LAYER`
- **All existing string keys remain unchanged:** `"linear"`, `"conv_local_topk"`, `"conv_locality"`, `"conv_l2"`, `"conv_mean_abs"`, `"conv_max"`, `"seq_mean"`, `"seq_max"`, `"seq_cls"`, `"seq_energy"`.
- **Legacy flat config keys stay supported during transition:** `modular_cnn_locality`, `modular_space_spatial_radius`, and `cnn_locality_weight` / `spatial_radius` kwargs on `activations_to_scores` will be merged into `reducer_kwargs` with a deprecation warning rather than removed immediately.

### What `AtlasCompose` coders should plan to update (Phase 2)
1. **Worker / Pipeline configs:** Pass `modular_space_reducer_kwargs: dict` (instead of adding individual `modular_cnn_*` / `modular_seq_*` keys) when forwarding config to `LayerSpace`, `SpaceStep`, or `ActivationCache`.
2. **Hybrid model support:** Where `AtlasCompose` configures per-run reducers, allow `modular_space_reducer` to be a `dict[str, str]` (keyed by `layer_type`) in addition to `str | None`.
3. **UI / NAS parameter discovery:** Use `REDUCERS_BY_ARCH` to populate architecture-appropriate reducer selectors in `ModularUI` / Ax templates instead of hardcoding reducer name lists.
4. **Early reduction in observers/workers:** Perform `reduce_activations(...)` as early as possible (before IPC / queue serialization) so workers only transmit compact `(B, U)` tensors across processes — keeping everything downstream architecture-invariant.

---

## 5. Open Decisions Before Implementing the Reorganization

1. **Default Conv2d reducer:** Should `DEFAULT_REDUCER_BY_LAYER["conv"]` / `["conv2d"]` switch from `"conv_locality"` to `"conv_local_topk"` (with `gamma=0.25`) once benchmarked on CNN experiments?
2. **Ax / HPO flat keys:** Ax search spaces prefer flat scalar parameters over nested dicts. Should `SpaceStepSpec.from_dict()` keep supporting a flat `reducer_<param>` prefix convention (e.g., `modular_space_reducer_gamma` $\to$ `reducer_kwargs["gamma"]`) so Ax can sweep reducer hyperparameters without schema changes?
