# `positronixlab/metamodel` — Open Issues

> **Status (2026-12-06, v0.2.0):** `tests/metamodel/` all pass. Resolved items archived in [solved/metamodel_solved.md](../solved/metamodel_solved.md).
> `MetaModel` is reliable for FC classification/regression/autoencoders and CNN classification (pool + flatten head). Items below are still open.

| ID | Sev. | Location | Open issue | Suggestion |
|---|---|---|---|---|
| **B6 (autoencoder)** | Low | `metamodel.py:340-375` (`build_model_output_block_autoencoder`) | The last decoder layer still gets activation + norm (+ dropout), so reconstructions are clamped by e.g. ReLU and batch-normalised. The classification/regression head was fixed. | Skip activation/norm/dropout on the last layer or add an `output_activation` option. |
| **B12 (rest)** | Low | `metamodel.py:74-75, 216-217` | `'rnn'` blocks are experimental: `nn.RNN` returns `(out, h)`, which breaks inside `nn.Sequential`; `'transformer'` is not implemented. | Wrap RNN output (take `out`) or drop `'rnn'` from `LAYER_TYPES`. |
| **B15 (rest)** | Low | `metacriterion.py:68-81` | `f1_score` and `ioU` act on raw logits/scores (no sigmoid/threshold or argmax). | Threshold or argmax before computing. |
| **D1** | Low | `metamodel.py:29` | `BaseModel.device` stores whatever is passed (a `str` for `device="cpu"`); `MetaModel` normalises it, `BaseModel` does not. | `torch.device(device)` in `BaseModel.__init__`. |
| **D2** | Low | `config.py:20, 29` | Inconsistent "off" sentinels: `input_reduce_every=0` vs `output_reduce_every=-1` (both mean disabled). | Use one sentinel (0). |
| **D3** | Low | `metatransform.py:40, 49` | `normalize_image` / `augment_image` hard-code ImageNet stats and `ToPILImage()` (RGB only); string keys only, no parameters. | Accept dict/callable specs. |
| **D4** | Low | `metamodel.py:17, 76`; `metacriterion.py:10, 18, 49` | Type hints still `PipelineConfig` (now `TYPE_CHECKING`-only, so no runtime `parallelazy` import) instead of `MetaModelConfig`; `MetaModel` builds its `MetaCriterion` internally. | Hint `MetaModelConfig`; inject the criterion. |
