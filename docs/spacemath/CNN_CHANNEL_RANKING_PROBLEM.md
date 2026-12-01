# Problem Formulation: Spatial-to-Channel Activation Reduction for CNN Contrastive Ranking

## 1. Context & Motivation

In `positronixlab`, the decoupled embedding space (`ModularSpace` / `SpaceMath`) organizes a layer's Computation Units (CUs) via **contrastive pull/push dynamics** driven by per-sample unit activity scores $s_{b,u} \in [-1, 1]$ (partitioning units into **active** vs. **inactive** on each input sample $b$).

- **Fully-Connected (FC) layers:** Forward activations have shape $A \in \mathbb{R}^{B \times U}$ — one scalar per unit per sample. Ranking units per sample to separate active vs. inactive CUs is direct.
- **Convolutional (CNN) layers:** Forward activations are spatial feature maps $A \in \mathbb{R}^{B \times C \times H \times W}$ (or 3D/5D for `Conv1d`/`Conv3d`), where each filter/channel $c \in \{1, \dots, C\}$ is a single CU shared across all $H \times W$ spatial positions.

Passing raw 4D feature maps into the contrastive space or across worker processes is infeasible in memory and compute, and conceptually a convolutional filter is a single weight-shared CU. Therefore, CNN observation requires a **spatial reduction operator**:

$$\Phi: \mathbb{R}^{B \times C \times H \times W} \longrightarrow \mathbb{R}^{B \times C}, \qquad r_{b,c} = \Phi(A_{b,c})$$

followed by a scoring function $\Psi: \mathbb{R}^{B \times C} \to [-1, 1]^{B \times C}$ (e.g., per-sample quantile, top-$k$, or $z$-score).

The core research question is:

> **How should $\Phi$ compress a 2D spatial feature map $A_{b,c} \in \mathbb{R}^{H \times W}$ into a single scalar $r_{b,c}$ so that per-sample channel ranking faithfully identifies which filters are *functionally active* on sample $b$?**

---

## 2. The Core Dilemma: "Grass vs. Soccer Ball"

Consider an image of a soccer player and a soccer ball on a large grass field:

- **Channel $c_{\text{grass}}$ (background / diffuse texture):** activates moderately ($a \approx 1.0$) across **70%** of spatial locations.
- **Channel $c_{\text{ball}}$ (localized semantic part / object):** activates strongly ($a \approx 3.0$) across **2%** of spatial locations, and is $0$ elsewhere.

| Reduction Strategy | $c_{\text{grass}}$ (area $0.7N$, val $1$) | $c_{\text{ball}}$ (area $0.02N$, val $3$) | Winner | Structural Bias |
| :--- | :--- | :--- | :--- | :--- |
| **GAP / Mean Abs ($L_1$)** | $0.70$ | $0.06$ | Grass (by $11.7\times$) | Strongly favors large spatial area / background textures |
| **RMS / $L_2$ Norm** | $\sqrt{0.70} \approx 0.84$ | $\sqrt{0.18} \approx 0.42$ | Grass (by $2\times$) | Still favors area ($\propto \sqrt{\text{area}}$) |
| **GMP / Max ($L_\infty$)** | $1.0$ | $3.0$ | **Ball (by $3\times$)** | Area-invariant, but sensitive to 1-pixel noise/artifacts |
| **Spatial Top-$k$ Mean** ($k = 2\% N$) | $1.0$ | $3.0$ | **Ball (by $3\times$)** | Area-invariant above $k$, noise-resistant |

### The Core Principle: Area-Invariant Detection (Not Semantic Suppression)
Because `ModularSpace` operates **gradient-free and label-free** on forward activations alone, $\Phi$ does not know whether the downstream task is *"classify stadium vs. court"* or *"detect soccer ball"*. More importantly, under PositronixLab's contrastive paradigm (cf. [PARKING LOT PROBLEM.md](file:///home/cesare/Projects/PositronixLab/docs/spacemath/PARKING%20LOT%20PROBLEM.md)):

- **Co-occurrence across the dataset is the signal, not a bug.** If `ball` and `grass` always appear together in every image, they functionally belong to the same coupled module in that network. If `grass` also appears in other contexts (parks, golf) or `ball` appears indoors, the fluid pull/push dynamics across images naturally separate them according to their true degree of functional coupling.
- Therefore, the reducer's job is **not** to suppress `grass` in favor of `ball`. Its job is **area-invariant detection**: if both a soccer ball and grass are present in an image, **both** filters must be able to "raise their hand" as active on that turn — rather than `ball` being drowned out purely because it occupies 2% of pixels.

*(Note on activation sign: in `activations_to_scores`, `activation_fn` can optionally be applied prior to the reducer or omitted to operate on raw pre-activation outputs; reducers should remain compatible with that optional pipeline stage.)*

---

## 3. Evaluating the "1×1 Argmax Pooling" Idea

The phrase **"1×1 argmax pooling"** admits two distinct mathematical interpretations, with very different behavior on the grass vs. ball problem:

### Interpretation A: Global Spatial Max Pooling (`adaptive_max_pool2d(A, (1, 1))`)
$$r_{b,c} = \max_{h, w} A_{b,c,h,w}$$
- **Pros:** Completely invariant to object size/area (soccer ball beats grass); $O(BCHW)$; zero extra hyperparameters.
- **Cons:**
  - **Single-pixel vulnerability:** One noisy pixel or boundary artifact can dominate a channel.
  - **Sign ambiguity:** On pre-ReLU / BatchNorm / GELU activations, raw `amax` penalizes strongly negative channels (e.g., `-5.0` ranks below a dead `0.0` channel). Needs `.abs()` if hooked pre-activation.
  - **No spatial coherence check:** Cannot distinguish a genuine $3 \times 3$ feature from an isolated spike.

### Interpretation B: Per-Pixel Cross-Channel Argmax (Spatial Winner-Take-All)
At each spatial location $(h, w)$, channels compete for ownership (a `1×1` argmax *along the channel dimension* $C$):
$$c^*(b, h, w) = \arg\max_{c} A_{b,c,h,w}$$

How you aggregate those pixel-level wins is critical:
- **Counting winning pixels** ($r_{b,c} = \sum_{h,w} \mathbb{I}[c^*(b,h,w) = c]$): **re-introduces the grass problem!** Grass wins 70% of pixels and the ball wins 2%.
- **Peak winning activation / margin** (max over space of channel $c$'s winning strength):
  $$r_{b,c} = \max_{h, w} \Big(\mathbb{I}[c = c^*(b,h,w)] \cdot A_{b,c,h,w}\Big) \quad \text{or soft version:} \quad r_{b,c} = \max_{h,w} \text{softmax}_c\left(\frac{A_{b,\cdot,h,w}}{\tau}\right)$$
  - **Why this is interesting:** Every channel that *owns at least one spatial region* (both the ball filter on the ball pixels *and* the grass filter on the grass pixels) gets a high score, while channels that are everywhere beaten by better-matching filters get suppressed toward $0$.
  - **Limitation:** Softmax/argmax across channels introduces cross-channel coupling at every pixel; if a single background channel has high bias, it can suppress co-located features unless activations are normalized first.

---

## 4. Taxonomy of Candidate Spatial Reducers

### Family 1: $L_p$ / Generalized Mean (GeM) Pooling
$$r_{b,c} = \left(\frac{1}{HW} \sum_{h,w} |A_{b,c,h,w}|^p\right)^{1/p}$$
- Continuously interpolates between GAP ($p=1$), RMS/$L_2$ ($p=2$), and GMP ($p \to \infty$).
- With $p \in [3, 6]$, strongly favors localized peaks over diffuse backgrounds while remaining smooth, scale-equivariant (dead channels stay $0$), and resistant to single-pixel noise.

### Family 2: Spatial Top-$k$ / Quantile Pooling (MIL Pooling)
$$r_{b,c} = \frac{1}{k} \sum_{i=1}^{k} \tilde{a}^{(i)}_{b,c}, \qquad k = \max(1, \lfloor \alpha \cdot H W \rfloor)$$
where $\tilde{a}^{(1)} \ge \tilde{a}^{(2)} \ge \dots \ge \tilde{a}^{(HW)}$ are sorted spatial activations (or $|A|$).
- Directly encodes the prior: *"a feature is active if it fires strongly on at least an $\alpha$-fraction of the image (e.g., top 5% of pixels)."*
- Rejects single-pixel noise (for $k > 1$), is invariant to area above $k$, preserves zero for dead channels, and works identically for 1D, 2D, and 3D convolutions.

### Family 3: Magnitude × Spatial Concentration (Locality / Sparsity)
Combines total energy with a measure of spatial concentration (e.g., local max-pool ratio, spatial entropy, Gini index, or Hoyer sparsity):
- **Known pitfalls in the current `reduce_conv_locality` implementation** ([reducers.py](file:///home/cesare/Projects/PositronixLab/positronixlab/spacemath/reducers.py#L19-L44)):
  1. *Additive scale-invariant locality boosts dead channels:* Dividing `max_pooled` by `abs().sum() + eps` makes locality scale-invariant; a nearly dead channel with a single `1e-5` blip gets `locality = 1.0`, yielding a combined score of `0.5` and outranking genuinely active diffuse channels. (Multiplicative gating, e.g. $\text{mag} \cdot (1 + \beta \cdot \text{conc})$, avoids this.)
  2. *Signed pooling before `.abs()`:* `F.max_pool2d(activations)` erases localized negative peaks on pre-ReLU tensors before `.abs()` is applied.
  3. *Per-sample `max(dim=1)` normalization inside the reducer:* Destroys cross-sample amplitude needed by batch-wise scorers (`score_zscore_batch`).
  4. *Small-map degeneracy:* On `1×1` or `2×2` deep feature maps, `spatial_radius=3` collapses locality to a constant across all channels.

### Family 4: Cross-Channel Spatial Competition & Local-Pool Top-$N$ Ranking

#### 4a. Per-Pixel Winner-Take-All / Spatial Softmax
Per-pixel cross-channel `softmax` or `argmax` followed by spatial max or top-$k$ pooling (Section 3, Interpretation B). Captures *relative dominance* at a spatial location rather than raw magnitude.

#### 4b. Local-Pool Top-$N$ with Sublinear Numerosity Weighting
A two-level (local $\to$ global) ranking that mirrors FC top-$k$ / quantile selection on every spatial patch:

1. **Local patch pool:** Apply local average pooling (`avg_pool2d`, e.g. kernel-sized) to obtain $P \in \mathbb{R}^{B \times C \times T}$ over $T = H' W'$ patches, where $P_{b,c,t}$ is the average local activation of kernel $c$ in patch $t$.
2. **Local ranking (per-patch top-$N$ across channels):** At each patch $t$, keep the $N$ most active kernels via a binary mask $M_{b,c,t} \in \{0, 1\}$.
3. **Global aggregation across appearances:** For each kernel $c$, track its **numerosity** (number of winning patches) $n_{b,c} = \sum_{t=1}^{T} M_{b,c,t}$, masked sum $S_{b,c} = \sum_{t=1}^{T} M_{b,c,t} P_{b,c,t}$, and conditional mean $\bar{P}_{b,c} = S_{b,c} / n_{b,c}$ ($0$ if $n_{b,c} = 0$).

Comparing aggregation rules on `ball` ($n=2, \bar{P}=3.0$), `grass` ($n=70, \bar{P}=1.0$), a `1-patch fluke` ($n=1, \bar{P}=2.0$), and a `dead` channel ($n=0$):

| Aggregation Rule | Formula | `ball` | `grass` | `fluke` | `dead` | Behavior |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Conditional Mean** ($\gamma=0$) | $\bar{P}_{b,c}$ | `3.00` | `1.00` | `2.00` | `0.00` | Fully area-invariant; ignores numerosity (1-patch fluke ties with multi-patch) |
| **Power-Law** ($\gamma \in (0, 1)$, e.g. $0.25$) | $\bar{P}_{b,c} \cdot n_{b,c}^{\gamma} = S_{b,c} / n_{b,c}^{1-\gamma}$ | `3.57` | `2.89` | `2.00` | `0.00` | Diminishing returns on area; both `ball` and `grass` rank high, fluke drops |
| **Log-TF** (sublinear TF / BM25) | $\bar{P}_{b,c} \cdot \log(1 + n_{b,c})$ | `3.30` | `4.26` | `1.39` | `0.00` | Parameter-free sublinear numerosity; both `ball` and `grass` rank high, fluke drops |
| **Pure Sum** ($\gamma=1$) | $S_{b,c} = \bar{P}_{b,c} \cdot n_{b,c}$ | `6.00` | `70.0` | `2.00` | `0.00` | Linear area bias; re-introduces the grass-drowns-ball problem |

This family is fully vectorized (`avg_pool2d` + `topk` along `dim=1` + masked `sum`), guarantees $0$ for channels that never win a local patch, and avoids cross-channel normalization inside the reducer.

### Family 5: Frequency / Rank / Information-Theoretic Summaries
- **Spatial Entropy:** Low entropy of normalized $|A_{b,c}| / \sum |A_{b,c}|$ indicates a spatially concentrated activation (soccer ball); high entropy indicates uniform spread (grass).
- **Matrix Rank / Spectral Energy (e.g., HRank):** Measures structural complexity of the 2D feature map (higher cost due to SVD, typically used offline for pruning rather than per-step online observation).

### Family 6: Two-Stage Spatial + Batch-Selectivity (TF-IDF Analogy)
Keep $\Phi$ simple and scale-equivariant (e.g., GeM or Spatial Top-$k$), and handle background suppression in the **scorer $\Psi$** using batch statistics:
- A grass filter that fires uniformly across all samples has low variance / low batch $z$-score.
- A soccer ball filter that fires sharply on ball images and stays quiet otherwise has high batch $z$-score / high selectivity.

---

## 5. Formal Requirements for PositronixLab

Any production CNN reducer $\Phi$ for `SpaceMath` should satisfy:

1. **Zero Preservation (Dead-Channel Safety):** $\|A_{b,c}\| \to 0 \implies \Phi(A_{b,c}) \to 0$. Never promote near-zero numerical noise into the active set.
2. **Activation-Stage Agnosticism:** Work cleanly whether `activations_to_scores` passes raw pre-activation outputs or post-`activation_fn` outputs.
3. **Controlled Area-vs-Peak Trade-off:** Small, coherent, high-activation features must not be drowned out by large, low-amplitude backgrounds.
4. **Single-Pixel Noise Robustness:** Isolated 1-pixel spikes should not dominate coherent local patches.
5. **Scorer Decoupling:** Avoid per-sample cross-channel normalization inside $\Phi$ so both row-wise (`quantile`, `top_k`, `zscore_row`) and batch-wise (`zscore_batch`) scorers remain valid.
6. **Dimension & Resolution Generality:** Handle 3D (`Conv1d`), 4D (`Conv2d`), and 5D (`Conv3d`) tensors, and degrade gracefully on small spatial grids (`1×1`, `2×2`).
7. **Online Compute Budget:** $O(BCHW)$, single-pass, GPU-friendly, no backward pass or label dependency.

---

## 6. Literature Research Map

### Key Subfields & Landmark Papers

1. **Spatial Pooling & Localized Feature Aggregation (GAP vs. GMP vs. Intermediate)**
   - **GeM Pooling:** Radenović, Tolias & Chum, *"Fine-tuning CNN Image Retrieval with No Human Annotation"*, IEEE TPAMI 2018. (Derives Generalized Mean pooling interpolating GAP and GMP for localized visual retrieval.)
   - **Spatial Top-$k$ / MIL Pooling:**
     - Durand et al., *"WELDON: Weakly Supervised Learning of Deep Convolutional Neural Networks"*, CVPR 2016.
     - Durand et al., *"WILDCAT: Weakly Supervised Learning of Deep ConvNets for Image Classification, Pointwise Localization and Segmentation"*, CVPR 2017.
     - Pinheiro & Collobert, *"From Image-level to Pixel-level Labeling with Convolutional Networks"*, CVPR 2015 (LogSumExp smooth max pooling).
   - **Mixed / Gated Pooling:** Lee, Gallagher & Tu, *"Generalizing Pooling Functions in Convolutional Neural Networks: Mixed, Gated, and Tree"*, AISTATS 2016.

2. **Channel Attention (Why GAP Alone Fails)**
   - **SE-Net:** Hu et al., *"Squeeze-and-Excitation Networks"*, CVPR 2018 (uses GAP as channel descriptor).
   - **CBAM:** Woo et al., *"CBAM: Convolutional Block Attention Module"*, ECCV 2018 (explicitly demonstrates that combining GMP + GAP outperforms GAP alone because GAP loses localized discriminative cues).
   - **FcaNet:** Qin et al., *"FcaNet: Frequency Channel Attention Networks"*, ICCV 2021 (proves GAP is only the DC / lowest-frequency 2D DCT component and discards spatial structure).

3. **Activation-Based Filter Ranking & Structured Pruning**
   - **APoZ:** Hu et al., *"Network Trimming: A Data-Driven Neuron Pruning Approach towards Efficient Deep Architectures"*, arXiv:1607.03250 (2016).
   - **Entropy-Based Pruning:** Luo & Wu, *"An Entropy-based Pruning Method for CNN Compression"*, arXiv:1706.05791 (2017).
   - **HRank:** Lin et al., *"HRank: Filter Pruning using High-Rank Feature Map"*, CVPR 2020 (ranks channels by the matrix rank of their 2D feature maps).
   - **Sparsity Measures:** Hurley & Rickard, *"Comparing Measures of Sparsity"*, IEEE Trans. Information Theory 2009 (axiomatic comparison of Gini index, Hoyer sparsity, $L_p/L_q$ ratios, and entropy — directly applicable to measuring spatial concentration without dead-channel artifacts).

4. **Mechanistic Interpretability, Concept Localization & Unit Selectivity**
   - **Network Dissection:** Bau et al., *"Network Dissection: Quantifying Interpretability of Deep Visual Representations"*, CVPR 2017 (defines channel activation regions via per-channel top spatial quantiles, e.g. top 0.5%).
   - **Class Selectivity:** Morcos et al., *"On the importance of single directions for generalization"*, ICLR 2018; Leavitt & Morcos, *"Selectivity considered harmful: evaluating the causal impact of class selectivity in DNNs"*, ICLR 2021.
   - **Spatial Competition / Winner-Take-All:**
     - Makhzani & Frey, *"Winner-Take-All Autoencoders"*, NeurIPS 2015 (spatial & channel k-WTA).
     - Locatello et al., *"Object-Centric Learning with Slot Attention"*, NeurIPS 2020 (cross-slot softmax competition over spatial locations).

### Suggested Literature Search Queries
- `"generalized mean pooling" OR "top-k pooling" "channel importance" OR "localized features" CNN`
- `"global average pooling" vs "global max pooling" "background" OR "small object" feature map`
- `"spatial sparsity" OR "spatial entropy" "feature map" filter ranking CNN`
- `"winner-take-all" channel competition spatial feature map CNN interpretability`
- `"activation-based" channel pruning "feature map" without gradients`
- `"network dissection" spatial activation quantile threshold CNN unit`
