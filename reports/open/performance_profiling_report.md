# PositronixLab Performance & Bottleneck Analysis Report

**Date:** 2026-12-02  
**Target:** `positronixlab 0.1.3` (commit `dac3f75`)  
**Testbed:** 32-thread x86_64 Linux (`7.3.5-200.fc44`), **NVIDIA GeForce RTX 4070 Laptop GPU**, Python `3.12.16`, PyTorch `2.15.0+cu132`, `faiss-cpu`, `scikit-learn`, `numpy`  
**Methodology:** Warmed-up stage-isolation micro-benchmarks (10–15 warmup, 50–100 measured iterations with `torch.cuda.synchronize()` on CUDA), `torch.profiler` (CPU+CUDA), `cProfile`, `tracemalloc(1)`, subprocess import latency checks, and A/B hypothesis toggles (`POSITRONIXLAB_COMPILE=1` vs `0`, `faiss.omp_set_num_threads` 32 vs 4 vs 2 vs 1, `LayerSpace` D2H sync on/off, `Adam(fused=True/False)`).

---

## 0. Project Discovery & Profiling Strategy (Phase 0 & Phase 1)

### Runtime Model & First-Class Workloads
PositronixLab is a **hybrid ML/PyTorch + CPU scientific computing library** with six first-class hot paths:
1. **Contrastive Embedding Optimization (`spacemath/` + `modularspace/LayerSpace`)**: Per-batch scoring (`activations_to_scores`), contrastive & auxiliary losses (`SpaceStep.compute_loss`), backward + per-layer Adam updates on CPU/CUDA.
2. **Activation Capture (`modelprobe/`)**: Zero-mutation forward taps (`AsyncHookTap`, `FXTap`, `BlockingHookTap`) + CUDA side-stream `ActivationBus` draining and pinned D2H staging.
3. **Adaptive Clustering (`modularcluster/ModularClusterKmeans`)**: FAISS K-Means sweeping `k ∈ [k_min, k_max]` + `sklearn` silhouette selection on learned CU embeddings (`N = 64..4096, D = 8..64`).
4. **End-to-End Subnetwork Discovery & Ablation (`tasks/AtlasDiscoverer`, `tasks/MaskApplier`)**: Multi-epoch `LayerSpace` fitting + clustering + masked evaluation.
5. **In-Memory Tensor Loading (`dataprovider/FastTensorLoader`)**: Epoch iteration over resident datasets.
6. **Package Startup / Import Latency**: Submodule import time for CLI / worker / notebook startup.

### Selected Profilers & Toolchain Bootstrap Recommendation
- **Applicable profilers**: `torch.profiler` (CUDA kernel launches & host-device syncs), `cProfile` + `pstats` (Python call overhead), `tracemalloc(1)` (Python heap), `python -X importtime` (import cascade), plus optional `py-spy`, `pyinstrument`, `scalene`, `memray`, `line_profiler`.
- **Toolchain gap**: `pyproject.toml` does not yet define a `[project.optional-dependencies] profiling` extra (none of `pyinstrument`, `viztracer`, `scalene`, `memray`, `line_profiler`, `snakeviz` are currently installed in `.venv`), and `.gitignore` does not yet exclude `profile_reports/`, `*.prof`, `*.lprof`, `memray*.bin`. Adding the `[profiling]` extra and root `profile_suite.py` / `profile_bottlenecks.py` from `PROFILING_PLAYBOOK.md` enables repeatable before/after regression tracking.

---

## 1. Executive Summary

| Workload / Path | Median | p95 | vs. Raw Baseline | Primary Cause |
| :--- | ---: | ---: | ---: | :--- |
| **FAISS single `k=8` (`512×16`, 32 threads)** | **487.8 ms** | 502.0 ms | **975× slower** than 2 threads (`0.50 ms`) | `faiss-cpu` OpenMP 32-thread barrier/spin-wait thrashing on small matrices |
| **`ModularClusterKmeans.fit` (`k=2..10`, default)** | **1,296–4,543 ms** | 2,113–4,734 ms | **18–62× slower** than 1 thread (`73.4 ms`) | OpenMP thrashing (99% of fit time) + per-`k` `suppress_output()` fd-dup & numpy copy |
| **`AtlasDiscoverer.fit_atlas` (CUDA, `compile=0`)** | **3,213 ms** | — | **92.1% in FAISS** (`2,958 ms` vs `75 ms` LayerSpace) | Dominated by `ModularClusterKmeans` OpenMP thrashing |
| **`AtlasDiscoverer.fit_atlas` (CUDA, `compile=1`)** | **18,468 ms** | — | **5.7× slower** than eager on 2-epoch fit | Uncached Triton autotuning (~15.4 s cold compile) dwarfs 75 ms of compute |
| **`LayerSpace` CUDA default (`compile=1`)** | **853.1 µs** | 924.9 µs | **1.80×** raw baseline (`473.7 µs`) | `score_activations` (`212 µs` quantile) + mid-step `.item()` & 5× `.cpu().numpy()` (`-87 µs` without) |
| **`LayerSpace` CUDA default (`compile=0`)** | **1,790.5 µs** | 2,316.4 µs | **2.10× slower** than `compile=1` | Confirms `torch.compile` gives real 2.1× steady-state GPU win |
| **`LayerSpace` CUDA full aux + stats (`compile=1`)** | **3,391.0 µs** | 3,590.4 µs | **4.0× slower** than default (`7.2×` raw) | **5.7× CPU-launch-bound** (354 kernels/step) + **4 blocking `aten::nonzero` syncs/step** |
| **`ModelProbe` CUDA `AsyncHookTap` (fwd-only)** | **340.2 µs** | 415.6 µs | **+269 µs (4.8×)** vs raw (`71.2 µs`) | Per-layer `CUDA Event` alloc + `_cond.notify_all()` lock/GIL contention (vs `BlockingHookTap` `+2.4 µs`) |
| **`ModelProbe` CUDA `FXTap` (fwd-only)** | **301.0 µs** | 403.7 µs | **+230 µs (4.2×)** vs raw (`71.2 µs`) | Same per-layer `ActivationBus.emit()` lock + event overhead |
| **`import positronixlab.{tasks,baselines}`** | **4,513 / 4,449 ms** | — | **90× slower** than `positronixlab` (`49.8 ms`) | Eager top-level imports pull in `torch`, `torch.compile`, `faiss`, `sklearn`, `scipy` |
| **`FastTensorLoader` (4096×64, sequential)** | **108.6 µs** | 119.9 µs | **77.9× faster** than PyTorch `DataLoader` (`8,455 µs`) | Healthy (only 2.1× raw slice `51.6 µs`) |
| **`MaskApplier` (`mode="retain"`, CUDA/CPU)** | **52.2 / 125.9 µs** | 60.6 / 136.5 µs | **~0 µs overhead** vs raw (`54.6 / 125.3 µs`) | Healthy (in-place weight mask on `__enter__`, zero per-forward hooks) |

### Harness Artifacts vs. Real Bottlenecks (Verified)
- **Artifacts ruled out by A/B measurement**:
  1. Running two processes concurrently with `faiss-cpu` inflated `FastTensorLoader` from `108.6 µs` → `9,013 µs` and `ModularClusterKmeans` from `1,296 ms` → `4,543 ms` due to cross-process 32-thread OpenMP contention. Re-running sequentially isolated the true single-process cost.
  2. `Adam(fused=True)` on CUDA for a single small `(512, 16)` parameter tensor measured **`176.9 µs`** vs `fused=False` **`171.6 µs`** — **no speedup** (skip this change).
  3. `MaskApplier` and `FastTensorLoader` are already near-optimal; no work needed there.
- **Real bottlenecks confirmed**: 6 concrete, high-impact library inefficiencies detailed below.

---

## 2. Detailed Root-Cause Findings

### Finding 1 (P0): FAISS OpenMP 32-Thread Thrashing in `ModularClusterKmeans` (62×–975× Slowdown)
- **Measured cost**:
  - Single `faiss.Kmeans(d=16, k=8, niter=100)` on `N=512`: **`487.79 ms`** at default 32 threads → **`0.73 ms`** at 4 threads → **`0.50 ms`** at 2 threads (**975× faster!**) → **`0.58 ms`** at 1 thread.
  - Full `ModularClusterKmeans.fit(k=2..10)`: **`1,295.8 ms`** (sequential) / **`4,542.7 ms`** (under load) → **`73.41 ms`** at `threads=1, max_iter=100` (**18–62× faster**) → **`30.38 ms`** at `threads=1, max_iter=20` (**43–150× faster**).
  - `AtlasDiscoverer.fit_atlas` (2 epochs, 2 layers, eager): **`3,821 ms` CPU / `3,213 ms` CUDA**, of which `faiss._swigfaiss.Clustering_train` alone consumes **`3,569 ms` (93.4%) CPU / `2,958 ms` (92.1%) CUDA**!
- **Code-level cause (`positronixlab/modularcluster/modularcluster_kmeans.py:117-142` & `modularcluster_kmeans_stream.py:140-175`)**:
  1. `faiss-cpu` defaults `faiss.omp_get_max_threads()` to all logical CPUs (32 here). Layer embeddings are small (`N = 64..4096, D = 8..64`), so 100 K-Means iterations × 32 threads spend >99.8% of wall time in OpenMP barrier synchronization.
  2. `_kmeans()` repeats `F.normalize(x)` and `x.detach().cpu().numpy().astype('float32', copy=False)` on **every `k`** in `_adaptive_search()` (`:121-124`), even though `x` is invariant across the `k` sweep.
  3. `with suppress_output():` (`:126`) acquires an `RLock` and performs C-level `os.dup`/`os.dup2`/`os.open(os.devnull)` on **every `k`** (even when `verbose=False`), and `self.tol` (`:29,52`) is stored but never used for early convergence stopping.
  4. When `self.device.type == 'cuda'` with `faiss-cpu`, `fit()` moves `x` to CUDA (`:217`), then `_kmeans()` copies `x` back to CPU for every `k`, copies `labels`/`centroids` back to CUDA, and `_silhouette_score()` copies `labels` back to CPU (`:96`) — adding +283 ms of extra overhead (`1,578 ms` vs `1,296 ms`).
- **Recommendation**:
  - Dynamically cap FAISS OpenMP threads inside a context manager around `kmeans.train`/`assign` based on problem size: e.g. `n_threads = 1 if n < 2048 else min(4, n // 1024)` (restoring `prev = faiss.omp_get_max_threads()` in `finally`).
  - Hoist normalization, float32 CPU conversion, and `suppress_output()` outside the `k` sweep in `fit()`.
  - Skip moving `x` to CUDA in `fit()` when `not hasattr(faiss, "StandardGpuResources")` (convert final `centroids`/`labels` to `self.device` once at the end).
- **Invariants to preserve**: Always restore previous `faiss.omp_set_num_threads(prev)` in `finally` (and guard with a lock if called from multiple threads); preserve exact cosine/Euclidean centroid/label semantics.

---

### Finding 2 (P0): `LayerSpace` CUDA Host-Device Syncs & Auxiliary-Loss `aten::nonzero` Explosion (4.0× Slowdown)
- **Measured cost**:
  - **Per-batch D2H syncs (default config)**: Removing `loss.detach().item()` (`13–15 µs` mid-step sync BEFORE `backward()`) and `{name: val.detach().cpu().numpy()}` (`59–77 µs`, 5–8 D2H copies/step) drops CUDA step time from **`853.1 µs → 765.8 µs`** (**-87.3 µs, -10.2%** compiled) and **`1,790.5 µs → 1,583.9 µs`** (**-206.6 µs, -11.5%** eager).
  - **Auxiliary losses + stats (`centers` + `batch` + `sigreg` + `stats`)**: CUDA step time explodes **4.0×** from **`853.1 µs → 3,391.0 µs`** (compiled) / **`4,042.8 µs`** (eager).
  - **`torch.profiler` (10 CUDA steps, full aux + stats)**:
    - **Self CPU time: `51.06 ms`** vs **Self CUDA time: `8.88 ms`** (**5.7× CPU-launch-bound!**).
    - **`3,540` `cudaLaunchKernel` calls** (= **354 CUDA kernels per single step**).
    - **`40` `aten::nonzero` calls** (= **4 blocking GPU→CPU syncs per step** + `IndexBackward0`/`_index_put_impl_` costing `650 µs` CUDA).
    - **`190` `cudaMemcpyAsync` calls** (= **19 D2H/H2D transfers per step**).
- **Code-level cause**:
  1. `positronixlab/modularspace/layerspace.py:387,397-398`: `self._last_losses[layer_id] = float(loss.detach().item())` forces a synchronous CUDA stall **before** `loss.backward()` / `optimizer.step()`, followed by per-metric `.detach().cpu().numpy()` and `stats.detach().cpu().numpy()` every batch — even when callers like `AtlasDiscoverer.fit_atlas` (`atlas_discoverer.py:237`) discard the return value.
  2. `positronixlab/spacemath/losses.py:64,68,111,155`: `pts = centers_on[mixed > 0]` and `active_mask = mixed > 0` use **boolean mask indexing on CUDA**, which invokes `aten::nonzero` (forcing a synchronous GPU→CPU transfer of the dynamic output length and breaking `torch.compile` static shapes).
  3. `positronixlab/modularspace/space_step.py:238,248`: `mask_global_scope(...)` allocates a fresh `(1, U)` ones tensor on every batch; `mask_cluster_membership(...)` rebuilds `(K, U)` on every batch even when `clusters_labels` is unchanged.
  4. `positronixlab/modularspace/layerspace.py:316`: `return scores.detach().clone()` performs an unnecessary `.clone()` on a freshly allocated score tensor.
- **Recommendation**:
  - Add `return_metrics: bool = True` (or lazy/tensor-returning option) to `process_scores()`/`process_activations()`, and move `self._last_losses[layer_id]` update **after** `optimizer.step()` (keeping it as a detached 0-D GPU tensor until `on_epoch_end()` calls `.item()`). When returning metrics, stack scalar metrics into a single tensor and do **one** `.cpu().numpy()` transfer instead of 5–8 separate transfers.
  - Replace boolean-indexed `centers_on[mixed > 0]` in `loss_batch_repulsion` / `loss_vicreg_centers` / `loss_sigreg_centers` with **static-shape masked reductions** (`weight = mixed.reshape(-1, 1)`, zeroing masked rows and dividing by `weight.sum().clamp_min(1.0)`), eliminating all 4 `aten::nonzero` syncs/step and making auxiliary losses `@torch_compile`-eligible!
  - Cache `mask_global_scope` per `(num_units, device, dtype)` (when `unit_mask is None`) and drop the redundant `.clone()` in `score_activations()`.
- **Invariants to preserve**: Preserve exact zero-gradient / zero-loss behavior when `mixed.sum() == 0` (all-inactive or all-active batch), and keep backward-compatible `process_activations()` return tuple `(losses_dict, positions, stats)` by default.

---

### Finding 3 (P1): `ModelProbe` Async Tap Per-Layer Event & Condition-Lock Contention on CUDA (+230–269 µs/forward)
- **Measured cost (4-layer MLP, `bs=128`, CUDA)**:
  - Raw forward: **`71.2 µs`** (p95 `74.8 µs`).
  - `BlockingHookTap` (no-op callback): **`73.6 µs`** (**+2.4 µs** — proves PyTorch hooks themselves are nearly free!).
  - `FXTap` (async bus, no CPU transfer): **`301.0 µs`** (**+229.8 µs, 4.2×**).
  - `AsyncHookTap` (async bus, no CPU transfer): **`340.2 µs`** (**+269.0 µs, 4.8×**); + `flush()`: **`403.7 µs`**.
  - `AsyncHookTap` (`transfer_to_cpu=True`): **`531.3 µs`** forward-only (**+460.1 µs, 7.5×**); + `flush()`: **`561.0 µs`**.
- **Code-level cause (`positronixlab/modelprobe/taps.py:290-315,385-410` & `modelprobe/bus.py:222-258,337-368`)**:
  1. On **every layer** of every forward pass, `AsyncHookTap` / `FXTap` allocates a new `torch.cuda.Event()`, records it, calls `tensor.record_stream(stream)`, acquires `self._cond`, appends to `self._queue`, and calls **`self._cond.notify_all()`** (`bus.py:257`) — waking the background thread 4× per forward pass and causing heavy `_cond` + GIL contention with the producer thread.
  2. In `_drain_loop()` (`bus.py:338-353`), the worker pops **one frame at a time** and calls `self._cond.notify_all()` **twice per frame** (`:346` and `:353`, even when nobody is waiting in `flush()`/`pace()`!).
  3. In `_stage_to_cpu()` (`bus.py:363-368`), each frame synchronously calls `self._stream.synchronize()` + `buf.clone()`, serializing D2H transfers instead of draining a batch of frames before synchronizing.
- **Recommendation**:
  - Pool and recycle `torch.cuda.Event` objects (or record a single event per forward step in `FXTapWrapper._emit_activations`, which already receives all layer outputs together!).
  - Add a batch `emit_many(frames)` path for `FXTapWrapper` so all layers in a forward pass are enqueued under **one** lock acquisition and **one** `notify()`.
  - In `_drain_loop()`, drain all currently queued frames in one lock acquisition (`batch = list(self._queue); self._queue.clear()`) and only call `notify_all()` when waiters exist (`_waiters > 0`) or `BoundedPolicy(overflow="block")` / `ExternalPacingPolicy` is active.
- **Invariants to preserve**: Maintain `tensor.record_stream(side_stream)` before producer releases tensor, `event.record()` before side-stream reads, and `buf.clone()` (or double-buffered pinned pool) so callbacks never see overwritten D2H buffers.

---

### Finding 4 (P1): Eager Import Cascade in `positronixlab.tasks` (4.51 s) and `positronixlab.baselines` (4.45 s)
- **Measured cost (cold subprocess `import <pkg>`)**:
  - `positronixlab`: **`49.8 ms`**; `dataprovider`: **`52.0 ms`**; `modularui`: **`51.0 ms`**; `nas`: **`52.4 ms`**; `pipeline`: **`64.9 ms`**.
  - `modelprobe`: **`2,381 ms`**; `modularcluster`: **`2,326 ms`**; `spacemath`: **`3,232 ms`** (`torch` + `@torch_compile` setup).
  - **`positronixlab.baselines`: `4,449 ms`**; **`positronixlab.tasks`: `4,513 ms`** (**90× slower** than lazy packages!).
- **Code-level cause**: `positronixlab/tasks/__init__.py:3-29` and `positronixlab/baselines/__init__.py:3-28` eagerly import every submodule (`AtlasDiscoverer` → `LayerSpace` → `spacemath` → `@torch_compile` + `ModularClusterKmeans` → `faiss` + `sklearn` + `scipy` + `lepori`/`csordas`/`neurosurgeon`), even when a caller only needs `SubnetworkMask`, `SOTAModelSpec`, or `BenchmarkReport`.
- **Recommendation**: Convert `tasks/__init__.py` and `baselines/__init__.py` to PEP 562 lazy `__getattr__` with `if TYPE_CHECKING:` blocks (matching `dataprovider` and `nas`). Also defer `@torch_compile` wrapping in `spacemath/common.py` until first call (lazy compile wrapper) so importing `spacemath` doesn't pay ~850 ms of Dynamo/Inductor init overhead when `POSITRONIXLAB_COMPILE=0` or only utility functions are imported.

---

### Finding 5 (P2): `torch.compile` Cold-Start vs. Short-Run Amortization (`AtlasDiscoverer`)
- **Measured cost**:
  - Steady-state CUDA `LayerSpace`: **`853.1 µs`** (`compile=1`) vs **`1,790.5 µs`** (`compile=0`) → **2.10× speedup** (break-even is ~200 steps on cached CUDA, or ~16,000 steps on uncached Triton autotune!).
  - Cold first step: **`1,367 ms`** on CPU (`compile=1`) vs **`2.63 ms`** (`compile=0`); **`176 ms`** on cached CUDA vs **`106 ms`** eager; **`~15,400 ms`** on uncached Triton autotune inside `AtlasDiscoverer.fit_atlas` (`18,468 ms` total vs `3,213 ms` eager!).
- **Code-level cause (`positronixlab/spacemath/contrast.py:54,150,214` & `tasks/atlas_discoverer.py:187-238`)**: `@torch_compile` is applied unconditionally at import time whenever `POSITRONIXLAB_COMPILE != "0"`, even for short 2–5 epoch `AtlasDiscoverer` fits where each layer has a distinct `out_units` shape triggering fresh Triton compilation/autotuning.
- **Recommendation**: Allow `SpaceStep` / `LayerSpace` to accept `compile: bool = True` (calling `fn._orig_mod` or uncompiled core when `False`), and default `AtlasDiscoverer` to eager mode when `atlas_epochs * len(dataloader) < 100` (or expose `compile_space: bool = False` on `AtlasDiscoverer`).

---

### Finding 6 (P2): `activations_to_scores` `torch.quantile` Overhead (`spacemath/scoring.py`)
- **Measured cost**:
  - `score_activations`: **`710.0 µs`** on CPU (**47.1%** of the entire `1,506 µs` `LayerSpace` CPU step!) and **`211.9 µs`** (compiled) / **`308.1 µs`** (eager) on CUDA (**25%** of the CUDA step).
  - In `torch.profiler` (10 CUDA steps), `aten::quantile` alone took **`4.19 ms` CPU (`419 µs/call`)** and **`547 µs` CUDA**.
- **Code-level cause (`positronixlab/spacemath/scoring.py:37`)**: `torch.quantile(values, active_q, interpolation="higher", dim=1, keepdim=True)` sorts the entire `(bs, U)` tensor on every batch.
- **Recommendation**:
  - For `interpolation="higher"`, `k = min(U, max(1, math.ceil(active_q * (U - 1)) + 1))` can be computed with **`torch.kthvalue(values, k, dim=1, keepdim=True).values`** (O(U) selection instead of full sort; benchmark CPU & CUDA to confirm speedup across typical `U ∈ [64, 4096]`).
  - Document `zscore` / `mean_std` scoring presets as fast alternatives when exact quantile thresholds are not required.

---

## 3. Prioritized Optimization Plan

| Priority | Finding | Expected Gain | Risk | Target Files |
| :---: | :--- | :--- | :---: | :--- |
| **P0** | Cap `faiss.omp_set_num_threads` by `N` + hoist normalize/numpy/`suppress_output` + avoid CPU↔CUDA ping-pong | **18×–150×** faster `ModularClusterKmeans.fit`; **20×+** faster `AtlasDiscoverer.fit_atlas` (`3.2 s → ~0.15 s`) | **Low** | `modularcluster/modularcluster_kmeans.py`, `modularcluster_kmeans_stream.py` |
| **P0** | Eliminate mid-step `loss.item()` & per-metric `.cpu().numpy()` syncs in `LayerSpace.process_scores`; batch scalar D2H or make optional | **-10–12%** default CUDA step (`853 → 765 µs`); **-20%+** with full aux + stats | **Low** | `modularspace/layerspace.py`, `tasks/atlas_discoverer.py` |
| **P0** | Replace boolean indexing `centers_on[mixed > 0]` (`aten::nonzero`) with static-shape masked reductions in auxiliary losses + cache `mask_global_scope` | **-40–60%** CUDA step with aux losses (`3,391 → ~1,400–1,800 µs`); removes 4 blocking syncs/step & unlocks `@torch_compile` | **Med** | `spacemath/losses.py`, `modularspace/space_step.py` |
| **P1** | Pool CUDA Events, add `emit_many()` for `FXTapWrapper`, batch-drain `_drain_loop()`, and avoid unconditional `notify_all()` | **-50–70%** `ModelProbe` CUDA async overhead (`340 → ~130–170 µs`) | **Med** | `modelprobe/bus.py`, `modelprobe/taps.py` |
| **P1** | Convert `tasks/__init__.py` and `baselines/__init__.py` to PEP 562 lazy `__getattr__` + lazy `@torch_compile` wrapper | **-95%** import time for lightweight symbols (`4.5 s → ~60 ms`) | **Low** | `tasks/__init__.py`, `baselines/__init__.py`, `spacemath/common.py` |
| **P2** | Expose `compile_space` knob on `LayerSpace` / `AtlasDiscoverer` (default eager for short fits) | **-15.4 s** cold-start on short CUDA `AtlasDiscoverer` fits (`18.5 s → ~0.15 s` combined with P0 FAISS fix) | **Low** | `modularspace/layerspace.py`, `tasks/atlas_discoverer.py`, `spacemath/contrast.py` |
| **P2** | Evaluate `torch.kthvalue` replacement for `torch.quantile(..., interpolation="higher")` | Potential **-30–50%** in `score_activations` (`710 µs` CPU / `212 µs` CUDA) | **Low** | `spacemath/scoring.py` |

### Recommended Next Steps (Phase 1 & Phase 4 Execution)
1. Add `[project.optional-dependencies] profiling` to `pyproject.toml`, update `.gitignore` for `profile_reports/`, and commit `profile_suite.py` + `profile_bottlenecks.py` (modeled on `PROFILING_PLAYBOOK.md`).
2. Implement **P0** optimizations one commit at a time (starting with FAISS OpenMP capping, then `LayerSpace` D2H sync removal, then static-shape masked auxiliary losses).
3. After each commit, run the full verification gate (`ruff`, `mypy`, `pyright`, `pytest`) and re-run `profile_bottlenecks.py` to record exact Before/After tables.
