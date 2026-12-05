# Survey: contrastive objectives for unit embeddings (Dec 2026)

Question: what improves on, generalises or replaces alignment + uniformity (Wang & Isola, ICML 2020) for embedding the *units* of a layer by co-activation? Compiled 2026-12-05.

Verification: **[V]** = abstract or listing checked online when compiled; **[K]** = well-known primary source, cited from memory, not re-checked. Numbers come from abstracts, not full tables. 2026 items are mostly unreviewed preprints: check before citing.

## What is different about our setting

- The "batch" is the full set of n units (≤ ~4096 per layer), observed over many stimuli. Exact pairwise terms over all units are cheap, so large-batch and negative-sampling concerns mostly do not apply.
- The real tension: strong uniformity or isotropy works against the cluster structure we need (Wang & Liu 2021; Das & Chaudhari 2026; UR-JEPA 2026).

## (a) Uniformity and anti-collapse

| Work | Idea | Fit for us |
|---|---|---|
| Wang & Liu, CVPR 2021, [arXiv 2012.09740](https://arxiv.org/abs/2012.09740) [K] | τ sets a uniformity–tolerance trade-off: low τ is near-uniform but pushes similar points apart. | Warns that maximal uniformity hurts clusters. |
| Robinson et al., ICLR 2021, hard negatives, [arXiv 2010.04592](https://arxiv.org/abs/2010.04592) [K] | Reweight negatives by similarity. | Marginal: our inactive units are already the full negative set. |
| Zheng et al., ICLR 2023, SFRIK, [arXiv 2208.00789](https://arxiv.org/abs/2208.00789) [V] | Uniformity as MMD to the uniform distribution on the sphere with a dot-product kernel; Wang–Isola is a special case. Low-order kernels beat the RBF uniformity. | Good: deterministic generalisation of uniformity. |
| Fang et al., ICLR 2024, [arXiv 2403.00642](https://arxiv.org/abs/2403.00642) [V] | Wang–Isola uniformity misses dimensional collapse; proposes a closed-form quadratic-Wasserstein uniformity. | Good as a diagnostic or cheap add-on (close to weak SIGReg). |
| Sliced spherical Wasserstein: SSW, ICLR 2023 ([2206.08780](https://arxiv.org/abs/2206.08780)); STSW 2025 ([2503.11249](https://arxiv.org/abs/2503.11249)); DSSW ([2412.19212](https://arxiv.org/abs/2412.19212)) [V] | Sliced Wasserstein to the uniform sphere, ~linear in n. | Speed not needed at our n. |
| LeJEPA / SIGReg, Balestriero & LeCun 2025, [arXiv 2511.08544](https://arxiv.org/abs/2511.08544) [V] | Epps–Pulley characteristic-function test on random projections towards N(0, I). | Already implemented; Gaussian, not spherical, target. |
| SPHERE-JEPA / SUSReg, NeurIPS 2026, [arXiv 2605.26900](https://arxiv.org/abs/2605.26900) [V] | SIGReg-style sliced test against the uniform sphere; argues it beats Gaussian targets for neighbourhood structure (+1.8 ImageNet linear probe vs LeJEPA). | Better match for cosine geometry. **Planned for implementation.** |
| "Expanding SPHERE-JEPA", 2026 preprint, [arXiv 2606.17603](https://arxiv.org/abs/2606.17603) [V] | Integrating out projections gives deterministic MMD; proposes MMD / KSD / KL objectives on the sphere with heat or band-limited kernels. MMD and KSD keep locally clustered geometry; KDE-KL spreads points apart. | Very good: deterministic, cheap at our n, cluster-friendly. |
| Das & Chaudhari, 2026 preprint, [arXiv 2611.31216](https://arxiv.org/abs/2611.31216) [V] | SIGReg does not reach isotropy in practice, and isotropy is the wrong target; PolarReg matches magnitude and direction marginals separately. | Supports a weak anti-collapse weight. |
| UR-JEPA, 2026 preprint, [arXiv 2606.01443](https://arxiv.org/abs/2606.01443) [V] | Low-dimensional "uniformly rectifiable" target instead of isotropic. Weak evidence (single seeds). | Conceptual support only. |
| Barlow Twins ([2103.03230](https://arxiv.org/abs/2103.03230)), VICReg ([2105.04906](https://arxiv.org/abs/2105.04906)), W-MSE ([2007.06346](https://arxiv.org/abs/2007.06346)) [K] | Whitening / decorrelation without negatives. | Current tools; no clear win over alignment + uniformity here. |
| Matrix-SSL, ICML 2024, [arXiv 2305.17326](https://arxiv.org/abs/2305.17326) [V] | Matrix entropy / cross-entropy uniformity of the covariance. | Smoother version of weak SIGReg + VICReg covariance. |

## (b) Multi-positive and soft (graded) positives

| Work | Idea | Fit for us |
|---|---|---|
| SupCon, NeurIPS 2020, [arXiv 2004.11362](https://arxiv.org/abs/2004.11362) [K]; successors SINCERE ([2309.14277](https://arxiv.org/abs/2309.14277)), Tuned CL, WACV 2025 ([2305.10675](https://arxiv.org/abs/2305.10675)) [V] | InfoNCE averaged over a positive set. | Binary positives; pairwise between co-active units. |
| y-Aware InfoNCE, MICCAI 2021 ([2106.08808](https://arxiv.org/abs/2106.08808)) [K]; Dufumier et al., ICML 2023 ([2206.01646](https://arxiv.org/abs/2206.01646)) [V] | Kernel-weighted positives; "decoupled uniformity" computed on centroids of positive sets. Code: [contrastive-decoupled-uniformity](https://github.com/Duplums/contrastive-decoupled-uniformity). | Very close to our centroid pull/push. |
| X-CLR, ICLR 2025, [arXiv 2407.18134](https://arxiv.org/abs/2407.18134) [V] | Cross-entropy between softmax similarities and a soft target graph. | Most direct way to use graded co-activation weights. |
| Rank-N-Contrast, NeurIPS 2023, [arXiv 2210.01189](https://arxiv.org/abs/2210.01189) [K] | Contrast by rank of continuous similarity. | If only the ordering of co-activation is reliable. |
| Spectral contrastive loss, HaoChen et al., NeurIPS 2021, [arXiv 2106.04156](https://arxiv.org/abs/2106.04156) [K]; graph-CL follow-up 2025 ([2512.07878](https://arxiv.org/abs/2512.07878)) [V] | L = −2·E[f(x)ᵀf(x⁺)] + E[(f(x)ᵀf(x′))²]; optimum = top eigenvectors of the normalised positive-pair graph, with cluster-recovery guarantees. | Excellent: graded weights native, no negatives, closed-form baseline from the co-activation matrix. |

## (c) Small-batch and no-negative regimes

| Work | Idea | Fit for us |
|---|---|---|
| DCL, ECCV 2022, [arXiv 2110.06848](https://arxiv.org/abs/2110.06848) [V] | Drop the positive from the InfoNCE denominator. | One-line change to `softmax_ce`/`simclr`. |
| SigLIP, ICCV 2023 ([2303.15343](https://arxiv.org/abs/2303.15343)); SigCLR 2024 ([2410.17427](https://arxiv.org/abs/2410.17427)) [V] | Per-pair sigmoid loss, no global normalisation; soft labels natural. | Needs a learnable bias for the few-active imbalance. |

## Related work on embedding units (no direct competitor found)

- Foote 2024, neuron embeddings from weights × inputs, [arXiv 2411.08166](https://arxiv.org/abs/2411.08166).
- SNMF co-activation features, ACL 2026, [arXiv 2506.10920](https://arxiv.org/abs/2506.10920).
- ULCMOD, unsupervised module discovery in LLMs, AAAI 2026, [arXiv 2603.17823](https://arxiv.org/abs/2603.17823).
- Lange et al. 2022, clustering units by upstream vs downstream information, [arXiv 2203.11815](https://arxiv.org/abs/2203.11815).
- DECEMber, NeurIPS 2025 (biological neurons), [arXiv 2506.03293](https://arxiv.org/abs/2506.03293).

## Ranked recommendation for the Atlas

1. **Spectral contrastive loss on the co-activation graph**, plus its closed-form version as a non-learned baseline.
2. **Weighted alignment + deterministic kernel uniformity on the sphere** (Wang–Isola exact, SFRIK / "Expanding SPHERE-JEPA" MMD/KSD), and **SPHERE-JEPA** as the spherical replacement for SIGReg. Keep uniformity weak.
3. **Soft-target InfoNCE** (X-CLR) or decoupled uniformity (Dufumier 2023), with DCL decoupling; optional per-pair sigmoid.

Diagnostic: Fang et al.'s Wasserstein uniformity or effective rank for dimensional collapse.
