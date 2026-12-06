# TODO — open SOTA fidelity work

Full details, evidence and file:line references for every item ID: [reports/open/SOTA_fidelity_audit.md](reports/open/SOTA_fidelity_audit.md).
Original code: `libs/are_neural_nets_modular/` (Csordás), `libs/Compositional_Subnetworks/` (Lepori), NeuroSurgeon 0.1.0 PyPI copy in `.venv/lib64/python3.12/site-packages/NeuroSurgeon`.

Already fixed in `52afa07`: P1–P5, L1, L2, L5, N1, N3–N5 (protocol, controls, mask export); archived in [reports/solved/SOTA_fidelity_audit_solved.md](reports/solved/SOTA_fidelity_audit_solved.md).

## Before trusting any numbers
- [ ] Re-run AtlasCompose head-to-heads: `randomly_sampled` / `complement_sampled` for unit masks changed (whole units now), and pre-`52afa07` results used leaky/under-trained baselines. Extend to multi-architecture runs (MLP `TupleArithmetic`, CNN `CIFAR-10` / CVR ResNet50, Transformer CVR ViT / SynEval BERT-small / SCAN).
- [ ] `examples/tasks/example_atlas_vs_sota.py` uses its own short budgets (Csordás shows 0 % sparsity): raise to paper budgets or label it a smoke demo.

## Csordás et al. (ICLR 2021) — `positronixlab/baselines/csordas/`
- [ ] **C1** Paper data/model config: 2 digits, per-digit CE (`target_mode="digits"`), 1M train samples, batch 128, MLP 800-800-256 / 2000×4. Registry wrappers default to 1 digit / integer / 4096 samples (`baselines/csordas/datasets.py:275-376`, `loader.py:266-269`); integer-mode tuple `full` only predicts tuple 0 (`dataprovider/tuple_arithmetic_dataprovider.py:143-145`).
- [ ] **C2** Default to step budget (`max_steps=20000`) in the discoverer itself, not only the CLI.
- [ ] **C3** Bias / LayerNorm masking flag (orig `bias_no_mask`, `main.py:21`, `task.py:120-123`); needed for CIFAR class removal, permuted MNIST, LSTM tuple.
- [ ] **C4** LSTM: not masked at all (`nn.LSTM` not in `MASKABLE_LAYER_TYPES`, `utils/layers.py`) and no recurrent interface (orig repeats input 3 steps, `interfaces/recurrent/add_mul.py:11-16`). Decide: port or drop.
- [ ] **C5** Transformer: `in_proj_weight` + LayerNorm unmasked, output proj not tied to embedding, no teacher forcing (`models.py:322-323`), DM-math 8 mask samples. Decide: port or drop.
- [ ] **C6** CIFAR class removal `keep_last_layer` + masked mask-0 reference (orig `cifar10_class_removal.py:31-51`).
- [ ] **C7** Feed-forward tuple: one pass per tuple with the other zeroed (orig `interfaces/feedforward/tuple_arithmetic.py:55-65`).
- [ ] **C8** 4 mask samples per step, split within one batch (orig `task.py:125-126`, `masked_model.py:76-80`).
- [ ] **C9** Minor: grad clipping (1.0 / 5 / 0.1), penalty divisor `opt.batch_size`, grad-norm 11-window mean, default kaiming init, CIFAR mean/std + 20 % val hold-out.
- [ ] **C10** Minor: half-mask split rule, aggregate sharing denominator (|∪Mᵢ|), relative confusion drop, permuted-MNIST transfer protocol.

## Lepori et al. (NeurIPS 2023) — `positronixlab/baselines/lepori/`, `tasks/benchmarks.py`
- [ ] **L3** Paper hparams: λ 1e-8, 90 epochs, β_max 200, batch 64, lr ∈ {1e-2, 1e-4}, init ∈ {0.1, 0.05, 0, −0.05} (`Mask_Hyperparameters/Base.yaml`). Class defaults still λ 1e-4 / lr 5e-2 / 15 epochs; AtlasCompose `baseline_train_fc/config.py:68-74` too.
- [ ] **L4** 24-config mask search (stages × lr × init) + selection rule (≥0.9 own-task acc, max zero-ablation score; orig `analysis/summarize_mask_search.py:43-63`).
- [ ] **L6** Original checkpoints: remap MLP keys `model.0/2` → `fc1/fc2` (`lepori/models.py:184-209`).
- [ ] **L7** Pretrained BERT/ViT: force dropout 0 (`lepori/models.py:243-244, 313-314`; orig `Language/SyntacticSubnetworks/model.py:170-174`).
- [ ] **L8** 3 base × 3 mask seeds + GLM with clustered SEs; summarise retain difference too; paper uses zero ablation only.
- [ ] **L9** Remaining: β schedule one-epoch offset; document that we anneal the MLP mask (orig `elif` bug, `Vision/CVR/main.py:63-68`).
- [ ] **L10** Provider defaults (n_train 128, image 64 centre-crops PNG strips, SynEval `max_length` 32 vs 50); SimCLR seeds overlap inside_contact OOO (`cvr_simclr_dataprovider.py:207`); ViT patch conv masked; silent synthetic fallback when `cv2` is missing.

## NeuroSurgeon — `positronixlab/baselines/neurosurgeon/`
- [ ] **N2** Hparam sweep (lr, init) and size-normalised L0 λ; class default λ still 1e-4.
- [ ] **N6** Library magnitude pruning ranks signed values (paper: |w|) — document or fix if reported. Native backend neuron L0 counts neurons, not weights.
- [ ] **N7** Minor: `random_ablate` init for `Conv1D`/biases, `bias_mode="mask"` semantics, hard-concrete `mask_init_percentage` 0.9 vs 0.5, `use_masks(name_list=)` prefix never matches (`adapter.py:175-177`), no `seed` arg; library hard concrete can't run on CUDA.

## Shared
- [ ] **P6** `drop_last=True` on eval loaders drops remainder of small probe sets.
- [ ] Lepori "pre-pruned" control (mask discovered on a randomly pruned model) next to `UntrainedModelBaseline`.
- [ ] **L1 (rest)** Untrained control: torchvision/HF-style re-init instead of `reset_parameters()`, and 3 seeds.
