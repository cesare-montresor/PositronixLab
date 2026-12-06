# `positronixlab/template` — Open Issues

> **Status (2026-12-06, v0.2.0):** `tests/template/` all pass. Resolved items (#1–#10, exports, `[nas]` hint, `TemplateAtlasV2`) archived in [solved/template_solved.md](../solved/template_solved.md).

| ID | Sev. | Location | Open issue | Suggestion |
|---|---|---|---|---|
| **#11** | Low | `template_mnist.py:21`; `template_fmnist.py:25`; `template_covertype.py:13` | CNN dataset templates re-declare `cnn_kernel_size` exactly as `TemplateCNN`; stale `# Default input data shape for MNIST` comment on `dataset_name`. | Drop the duplicate and the comment. |
| **D1** | Med | `template_base.py:308-325` (`TemplateAtlas` → `TemplateCNN`/`TemplateFC` → dataset templates) | The legacy hierarchy still targets the v1 schema: `modular_space_loss_alignment`, `modular_modularize_decay`, `exp_*` flags are not `LayerSpaceConfig` fields (silently dropped by `from_dict`), and none of the current `LayerSpace` knobs are searched. Only `TemplateAtlasV2` (`template_sota.py`) matches the current config. | Rebase the dataset templates on `TemplateAtlasV2` or mark `TemplateAtlas` legacy. |
| **D2** | Low | `template_variant.py`; `template_factory.py` | `TemplateVariant` / `TemplateVariantList` / `TemplateVariantFactory` have no consumer in `nas.Experiment` (`matches_trial_parameters` could serve as `warm_start_from(filter_fn=...)`). | Wire in or remove. |
| **D3** | Low | `template_factory.py:31-36`; `template_base.py:67-72` | API style: `TemplateFactory.AddTemplate` / `FromName` are PascalCase (rest is snake_case); `add_range(scaling=..., log_scale=...)` silently lets `scaling` win when both are given; no `clone()` helper. | snake_case aliases; reject conflicting args. |
| **D4** | Low | `template_factory.py:18-28` | `TemplateFactory.EXPERIMENTS` covers covertype, higgs, (f)mnist and the SOTA tasks; no templates for iris, CIFAR-10/100, SCAN, DeepMind math. | Add when those datasets are swept. |
