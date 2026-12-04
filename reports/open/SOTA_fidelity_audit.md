# SOTA Fidelity Audit — Csordás, Lepori, NeuroSurgeon vs. original code

> **Status (2026-12-04 — `d758b4d` + working tree):** Open. Read-only comparison of `positronixlab/baselines/*`, `positronixlab/tasks/*` and `benchmark_cli.py` against the original implementations in `libs/are_neural_nets_modular/`, `libs/Compositional_Subnetworks/` and the installed `NeuroSurgeon` 0.1.0 (PyPI copy in `.venv`, not `libs/NeuroSurgeon`; `Masking/` is byte-identical).
>
> **Verdict:** the core mask mechanics are faithful for all three methods. The **protocol around them is not**: as currently run (CLI, examples, AtlasCompose head-to-head) the baselines are under-trained, fit on the evaluation split, and several controls measure something different from the papers. Head-to-head numbers produced so far should not be reported as a fair comparison.

> **Fixed (2026-12-05):** P1, P2, P3 (CLI budgets + `CsordasGumbelDiscoverer(max_steps=)`), P4/N1, P5, L1, L2, L5, N3, N4, N5, and the native-backend threshold/axis parts of L9/N6 — with regression tests (`tests/baselines/test_neurosurgeon_fidelity.py`, `tests/tasks/test_sota_benchmarks_parity.py`, `tests/dataprovider/test_dataprovider_core.py::test_cvr_split_seed_blocks_are_disjoint`, CLI smoke test). Stale docs in §4 fixed. **Still open:** fix-order steps 3–4 (C1–C10, L3, L4, L6–L8, L10, N2 hparam sweep, N6–N7, P6) — these need research decisions.

Severity: **R** = changes results, **m** = minor, **c** = cosmetic. Items marked ✔ were re-verified by hand or by running code.

---

## 0. Shared protocol problems (affect every method)

| # | Sev | Problem | Where |
|---|---|---|---|
| P1 ✔ | R | **`benchmark_cli` ignores subtasks.** It reads `sub.val` / `sub.test` / `sub.train`, but `SubtaskSplit` only has `*_loader()` methods, so every lookup is `None` and it falls back to a single `"full"` entry on `dp.val`. | `tasks/benchmark_cli.py:76-90` |
| P2 ✔ | R | **Masks are fit and scored on the same split** (val). Originals train on train, select on val, report test. Same in `CompositionalAblationBenchmark.run(split_loader_attr="val")`. | `benchmark_cli.py:76-113`, `benchmarks.py:636-731` |
| P3 ✔ | R | **Training budget far too small.** CLI default `--epochs 2`. Measured on `csordas:add_mul`: Csordás mask density 1.000 after 16 and 160 steps, 0.674 after 800; paper uses 20k steps. NeuroSurgeon/Lepori: 2 epochs end at temperature ≈14 (masks never near-binary). | `benchmark_cli.py:54` |
| P4 | R | **Random controls are weight-level for unit masks.** `randomly_sampled`/`complement_sampled` convert to a weight mask, then pick scattered weights. NeuroSurgeon samples at the mask's own granularity (whole neurons for neuron masks). Weakens the control for Atlas and NeuroSurgeon-neuron masks. | `tasks/masks.py:382, 426-441` vs NS `contsparse_layer.py:282-379` |
| P5 | m | `complement_sampled` (CLI default mode) raises when a mask covers >50 % of a layer, with no handling — under-trained masks hit this. | `benchmarks.py:309`, `benchmark_cli.py:51` |
| P6 | m | `drop_last=True` on eval loaders drops the remainder of small probe sets. | provider defaults |

## 1. Csordás et al. (ICLR 2021)

**Faithful:** Gumbel-Sigmoid (noise form, eps, τ=1, hard STE at 0.5, fresh sample per forward); init logit 2.0, lr 1e-2, λ 1e-4; Adam on logits only, frozen base, eval mode; penalty λ·Σlogits/B; final mask `logit ≥ 0` (orig `> 0`); I/O layers masked; grad-norm balancing off by default; digits-mode data generation & per-digit CE; `CsordasConvModel`; IoU/IoMin per layer; `remaining_vs_full`.

| # | Sev | Deviation |
|---|---|---|
| C1 | R | Registry wrappers default to 1 digit, integer head, 4096 samples, batch 64; paper: 2 digits, per-digit CE, 1M samples, batch 128. In integer mode the tuple `full` split predicts only tuple 0, so the tuple decomposition is meaningless. `infer_kwargs` MLP `[128,64]` vs paper 800-800-256 / 2000×4. (`baselines/csordas/datasets.py:275-376`, `tuple_arithmetic_dataprovider.py:143-145`, `loader.py:266-269`) |
| C2 | R | Epoch-based budget (`epochs=10` default) instead of 20k steps on an infinite shuffled train sampler. |
| C3 | R | Biases and norm params never masked; orig masks all non-embedding params unless `bias_no_mask` (set only for FF AddMul/tuple, SCAN, DM-math). Wrong for CIFAR class removal, permuted MNIST, LSTM tuple. (`discoverer.py:187-204`) |
| C4 | R | LSTM weights never masked (`nn.LSTM` not in `MASKABLE_LAYER_TYPES`, no `.weight`); no recurrent interface (orig repeats input 3 steps, reads last output). RNN half of the paper is not reproduced. |
| C5 | R | Transformer: `in_proj_weight` and LayerNorms not masked; orig ties output projection to (unmasked) embedding; no shifted-target teacher forcing (`tgt=src`); DM-math uses 8 mask samples. |
| C6 | R | CIFAR class removal lacks `keep_last_layer` (copy & freeze output-layer mask from reference mask 0) and uses the unmasked model as reference instead of masked mask-0 model. |
| C7 | R | Feed-forward tuple: orig runs one pass per tuple with the other zeroed; ours trains `full` with both tuples present, then evaluates tuple splits on inputs the base model never saw. |
| C8 | m | 1 mask sample/step (orig 4, split within one batch). |
| C9 | m | No gradient clipping (orig 1.0 / 5 / 0.1); penalty divides by actual batch (orig `opt.batch_size`); grad-norm EMA vs orig 11-window mean (unused in paper); xavier init vs default kaiming; CIFAR not mean/std normalised, no 20 % val hold-out. |
| C10 | m | Half-mask control always ⌊n/2⌋ topological split (orig ⌈n/2⌉ for FF AddMul, random subsets for generic/LSTM); aggregate sharing divides by Σ\|Mᵢ\| (orig: \|∪Mᵢ\|); confusion delta absolute (paper: relative). Permuted-MNIST transfer protocol not ported. |

## 2. Lepori et al. — "Break It Down" (NeurIPS 2023)

**Faithful:** continuous sparsification core (sigmoid(β·s), λ·Σsigmoid(β·s), exponential β to 200, Adam on mask only, frozen base, weights only, unstructured); default masked layers; `retain`/`zero_ablate`/`random_ablate` semantics; odd-one-out head; ResNet50/WRN50 with InstanceNorm, MLP 2048→2048→128, ViT and BERT-small configs; SimCLR recipe; CVR task IDs and vendored generator; SynEval generation; split naming/sign of selectivity.

| # | Sev | Deviation |
|---|---|---|
| L1 ✔ | R | **Untrained control differs:** orig trains *and evaluates* the mask on the random-init model (3 seeds); ours discovers on a re-init copy, then applies the mask to the **trained** model. Re-init uses `reset_parameters()` (not torchvision/HF init); single seed. (`tasks/discoverer.py:92-150`, `benchmarks.py:718-730`) |
| L2 ✔ | R | **CVR val/test leak into train:** item `i` seeded `base+i`; val base = train base + 500, test = +800, so with `n_train=10000` val/test are subsets of train. Orig uses separate streams `seed`, `seed+1`, `seed+2`. Pre-generated PNGs unaffected. Silent synthetic-noise fallback if `cv2` missing. (`cvr_oddoneout_dataprovider.py:169-177, 255-282`) |
| L3 | R | Hyperparameters: orig λ 1e-8, 90 epochs, β_max 200, batch 64, lr ∈ {1e-2, 1e-4}, init ∈ {0.1, 0.05, 0, −0.05}. Ours λ 1e-4, lr 5e-2, 15 epochs (native) / 10 (NeuroSurgeon) / 2 (CLI); AtlasCompose uses λ 1e-4, lr 5e-2, 15 epochs, batch 256. |
| L4 | R | No 24-config mask search (stages/layers × lr × init) and no paper selection rule (≥0.9 own-task accuracy, max zero-ablation score). We mask every layer; paper's selected masks mostly start at stage 3–4. |
| L5 | R | No chance clamp `max(acc, 0.25)` before differencing; missing splits silently become 0.0. (`benchmarks.py:741-750`) |
| L6 | R* | Original checkpoints: MLP keys `model.0/2` vs ours `fc1/fc2`; `load_lepori_components(strict=False)` leaves the MLP random. (*if original checkpoints are used) |
| L7 | R* | Pretrained BERT/ViT keep dropout 0.1; orig forces 0 (paper: dropout makes models ablation-robust). (*BERT-LM condition) |
| L8 | m | Single run, no GLM with clustered SEs (orig 3 base × 3 mask seeds). Summary reports only zero-ablation selectivity, not the retain difference. Default modes include NeuroSurgeon controls the paper doesn't use. |
| L9 | m | Ours anneals all masked layers; orig `TemperatureCallback` `elif` bug leaves the MLP mask at β=1 (paper-faithful, code-unfaithful). Hard threshold `≥ 0` vs orig `> 0` (matters at init 0). β schedule offset by one epoch. |
| L10 | m | Provider defaults (n_train 128, image 64 → centre-crop of PNG strips, SynEval `max_length` 32 vs 50); SimCLR pretraining seeds overlap inside_contact OOO val/test; ViT patch-embedding conv masked. |

## 3. NeuroSurgeon (Lepori et al., 2023)

**Faithful:** mask layers built by the library's own `CircuitModel._replace_target_layers`; CS defaults (`ablation="none"`, `mask_bias=False`, init 0); objective = task + λ·library `_compute_l0_loss`; temperature schedule `max_temp^(e/E)`; hard concrete fixed 2/3; Adam on masks only, frozen base, eval mode; hard masks read via library `_compute_mask`; `Linear` weight & neuron masks transfer exactly (max output diff 0.0); HF `Conv1D` weight-mode layout; default backend is the real library. "Temperature is ignored…" warning is benign.

| # | Sev | Deviation |
|---|---|---|
| N1 | R | Random controls at wrong granularity for neuron masks (see P4). |
| N2 | R | Budget/hparams: CLI 2 epochs, λ 1e-4 unnormalised (library default 1e-8, Lepori configs 90 epochs); examples use one-off values; no sweep. |
| N3 | R | Conv neuron masks: library mask is `[out,1,kh,kw]`; `adapter.py:214-218` keeps a whole channel if *any* kernel position is on (verified max output diff 0.83). |
| N4 | R | HF GPT-2 `Conv1D` neuron masks collapsed on the wrong axis (`reshape(shape[0],-1).any(1)` → nx instead of nf); silent when nx == nf. Same in native backend. |
| N5 | R | `magnitude_pruning` + `mask_unit="neuron"` is meaningless (library always prunes per weight; we label "unit" and `any()`-collapse → density 1.00). Docs claim neuron mode works for all three. |
| N6 | m | Library magnitude pruning ranks signed values, not \|w\| (faithful to library, not paper). Native backend (`backend="native"/"auto"`): `≥ 0` threshold, neuron-count L0. |
| N7 | m | `random_ablate` init for `Conv1D`/biases differs; `bias_mode="mask"` evaluates a condition masks were not trained under; hard-concrete `mask_init_percentage` 0.9 (layer default 0.5); `use_masks(name_list=…)` prefix never matches; no `seed` arg. Library bug: hard concrete can't run on CUDA. |

## 4. Stale docs found during the audit

- `reports/open/SOTA_integration.md:16` says NeuroSurgeon is "editable in .venv" — it is the PyPI 0.1.0 copy.
- `reports/open/SOTA_integration.md:208-209` ("Exact Csordás math", "matches `Task.mask_filter`") and `PAPER_CONFIGS` "original paper defaults" overstate fidelity (see C1–C7).
- `reports/open/baselines_analysis.md:41` lists seed, `GradNormTracker`, `n_mask_samples` as missing — all exist.
- `docs/baselines/BASELINES_SYSTEM.md:122` claims neuron mode for all three NeuroSurgeon methods (see N5).

## 5. Suggested fix order

1. **Protocol (P1–P3, L1, L2):** fix CLI subtask loading; discover on train, evaluate on test; paper-scale step budgets as defaults; untrained control evaluated on the untrained model; separate CVR seed streams.
2. **Mask/control correctness (P4, N3–N5, L5):** granularity-aware random controls; conv / `Conv1D` neuron-mask extraction; reject `magnitude_pruning` + neuron; chance clamp.
3. **Paper configs (C1, C3, C6, C7, L3, L4, L7):** paper data sizes/targets/model sizes, bias masking flag, `keep_last_layer`, per-tuple FF forward, Lepori hparams + config search/selection, dropout 0.
4. **Scope decisions:** port or explicitly drop LSTM / Transformer Csordás paths (C4, C5); document remaining minor deviations as intentional.
