# SOTA Fidelity Audit — Solved Items

Archived 2026-12-06 (v0.2.0)

Fixed 2026-12-05 with regression tests (`tests/baselines/test_neurosurgeon_fidelity.py`, `tests/tasks/test_sota_benchmarks_parity.py`, `tests/dataprovider/test_dataprovider_core.py::test_cvr_split_seed_blocks_are_disjoint`, CLI smoke test). Native-backend threshold/axis parts of L9/N6 also fixed. Open items: [open/SOTA_fidelity_audit.md](../open/SOTA_fidelity_audit.md).

## Fixed rows

| # | Sev | Problem (as audited) |
|---|---|---|
| P1 ✔ | R | **`benchmark_cli` ignores subtasks.** It reads `sub.val` / `sub.test` / `sub.train`, but `SubtaskSplit` only has `*_loader()` methods, so every lookup is `None` and it falls back to a single `"full"` entry on `dp.val`. | `tasks/benchmark_cli.py:76-90` |
| P2 ✔ | R | **Masks are fit and scored on the same split** (val). Originals train on train, select on val, report test. Same in `CompositionalAblationBenchmark.run(split_loader_attr="val")`. | `benchmark_cli.py:76-113`, `benchmarks.py:636-731` |
| P3 ✔ | R | **Training budget far too small.** CLI default `--epochs 2`. Measured on `csordas:add_mul`: Csordás mask density 1.000 after 16 and 160 steps, 0.674 after 800; paper uses 20k steps. NeuroSurgeon/Lepori: 2 epochs end at temperature ≈14 (masks never near-binary). | `benchmark_cli.py:54` |
| P4 | R | **Random controls are weight-level for unit masks.** `randomly_sampled`/`complement_sampled` convert to a weight mask, then pick scattered weights. NeuroSurgeon samples at the mask's own granularity (whole neurons for neuron masks). Weakens the control for Atlas and NeuroSurgeon-neuron masks. | `tasks/masks.py:382, 426-441` vs NS `contsparse_layer.py:282-379` |
| P5 | m | `complement_sampled` (CLI default mode) raises when a mask covers >50 % of a layer, with no handling — under-trained masks hit this. | `benchmarks.py:309`, `benchmark_cli.py:51` |
| L1 ✔ | R | **Untrained control differs:** orig trains *and evaluates* the mask on the random-init model (3 seeds); ours discovers on a re-init copy, then applies the mask to the **trained** model. Re-init uses `reset_parameters()` (not torchvision/HF init); single seed. (`tasks/discoverer.py:92-150`, `benchmarks.py:718-730`) |
| L2 ✔ | R | **CVR val/test leak into train:** item `i` seeded `base+i`; val base = train base + 500, test = +800, so with `n_train=10000` val/test are subsets of train. Orig uses separate streams `seed`, `seed+1`, `seed+2`. Pre-generated PNGs unaffected. Silent synthetic-noise fallback if `cv2` missing. (`cvr_oddoneout_dataprovider.py:169-177, 255-282`) |
| L5 | R | No chance clamp `max(acc, 0.25)` before differencing; missing splits silently become 0.0. (`benchmarks.py:741-750`) |
| N1 | R | Random controls at wrong granularity for neuron masks (see P4). |
| N3 | R | Conv neuron masks: library mask is `[out,1,kh,kw]`; `adapter.py:214-218` keeps a whole channel if *any* kernel position is on (verified max output diff 0.83). |
| N4 | R | HF GPT-2 `Conv1D` neuron masks collapsed on the wrong axis (`reshape(shape[0],-1).any(1)` → nx instead of nf); silent when nx == nf. Same in native backend. |
| N5 | R | `magnitude_pruning` + `mask_unit="neuron"` is meaningless (library always prunes per weight; we label "unit" and `any()`-collapse → density 1.00). Docs claim neuron mode works for all three. |

## Completed fix-order steps

1. **Protocol (P1–P3, L1, L2):** fix CLI subtask loading; discover on train, evaluate on test; paper-scale step budgets as defaults; untrained control evaluated on the untrained model; separate CVR seed streams.
2. **Mask/control correctness (P4, N3–N5, L5):** granularity-aware random controls; conv / `Conv1D` neuron-mask extraction; reject `magnitude_pruning` + neuron; chance clamp.

## Stale docs found during the audit (fixed)

- `reports/open/SOTA_integration.md:16` says NeuroSurgeon is "editable in .venv" — it is the PyPI 0.1.0 copy.
- `reports/open/SOTA_integration.md:208-209` ("Exact Csordás math", "matches `Task.mask_filter`") and `PAPER_CONFIGS` "original paper defaults" overstate fidelity (see C1–C7).
- `reports/open/baselines_analysis.md:41` lists seed, `GradNormTracker`, `n_mask_samples` as missing — all exist.
- `docs/baselines/BASELINES_SYSTEM.md:122` claims neuron mode for all three NeuroSurgeon methods (see N5).
