# PositronixLab Performance Report — Open Items

> **Original profiling:** 2026-12-02 on `positronixlab 0.1.3` (RTX 4070 Laptop, 32 threads, PyTorch 2.15 + cu132). Full methodology and numbers: git history of this file.
> **Resolved by 2026-12-06 (v0.2.0):** FAISS OpenMP thread cap (`faiss_omp_threads`, `modularcluster_kmeans.py:30-40`); `LayerSpace` metrics copied to host once after the optimizer step (`layerspace.py:473-483`); static-shape `loss_batch_repulsion` (`spacemath/losses.py:72`); `kthvalue` quantile (`spacemath/scoring.py:44-55`); `ActivationBus` notifies only when waiters exist (`bus.py:400-409`); `torch.compile` lazy and skipped on CPU (`spacemath/common.py`); lazy `tasks` / `baselines` packages (import ~6.7 s → ~0.1 s).

## Still open

| Pri. | Finding | Location | Open issue | Suggestion |
|:---:|---|---|---|---|
| P1 | F1 — k-means sweep overhead | `modularcluster/modularcluster_kmeans.py:153-177`, `modularcluster_kmeans_stream.py:141-170, 246-268` | Every `k` in the sweep re-normalises `x`, converts it to float32 numpy and enters `suppress_output()` (fd dup); with `faiss-cpu` on a CUDA device, `fit()` moves `x` to CUDA and each `k` copies it back. `self.tol` is stored but unused. | Hoist normalise/numpy/`suppress_output` out of the sweep; keep `x` on CPU when FAISS has no GPU; use or drop `tol`. |
| P1 | F2 — dynamic-shape aux losses | `spacemath/losses.py:116-117, 158-161, 263-264` | `loss_vicreg_centers`, `loss_sigreg_centers`, `loss_uniformity_centers` still index `centers[mixed > 0]` (`aten::nonzero` sync, breaks static shapes). Only batch repulsion was converted. | Masked reductions as in `loss_batch_repulsion` (where the statistic allows). |
| P2 | F2 — per-batch allocations | `modularspace/space_step.py:263, 273`; `modularspace/layerspace.py:350` | `mask_global_scope` / `mask_cluster_membership` rebuilt every batch even when labels are unchanged; `score_activations` returns `scores.detach().clone()`. | Cache per `(U, device, dtype)` / labels version; drop the clone. |
| P1 | F3 — async tap overhead | `modelprobe/taps.py:408, 495`; `modelprobe/bus.py:395-423` | One new `torch.cuda.Event` per layer per forward; frames enqueued and drained one at a time; `_stage_to_cpu` synchronises the side stream per frame. | Pool events / one event per FX forward; `emit_many()` for `FXTapWrapper`; batch-drain the queue. |
| P2 | F5 — CUDA cold compile on short fits | `spacemath/contrast.py`; `tasks/atlas_discoverer.py` | Short `AtlasDiscoverer` fits on CUDA still pay cold Triton compilation (~15 s uncached) per distinct layer width. | `compile_space` knob on `LayerSpace`/`AtlasDiscoverer`, eager by default for short fits. |
| P2 | Tooling | `pyproject.toml`, `.gitignore` | No `[profiling]` extra and no ignore rules for `profile_reports/`, `*.prof`, `*.lprof`, `memray*.bin`; no committed `profile_suite.py`. | Add per `PROFILING_PLAYBOOK.md`. |
