# Template & Search-Space System (`positronixlab/template`)

## Overview

`positronixlab/template` provides lightweight, **Ax 1.3+** search-space builders, reusable dataset templates, a factory registry, and fixed-feature ablation variants.

The core design separates:
- **Tunable & derived parameters (`template.params`)** — converted into Ax 1.3 `*ParameterConfig` objects (`RangeParameterConfig`, `ChoiceParameterConfig`, `DerivedParameterConfig`).
- **Linear parameter constraints (`template.constraints`)** — passed to Ax `Client.configure_experiment(parameter_constraints=...)`.
- **Fixed non-searchable constants (`template.fixed`)** — excluded from the Ax search space to avoid noise, then merged with Ax-sampled trial parameters when materializing a `TrialConfig` / `PipelineConfig`.

---

## Architecture

### 1. `TemplateBase` (`template_base.py`)

Foundational fluent builder for Ax 1.3 search spaces:

- `add_range(name, bounds, parameter_type=ParameterType.FLOAT, scaling=None, step_size=None, log_scale=False)` — adds a `RangeParameterConfig` spec (`scaling` resolves to `"log"` if `log_scale=True` else `"linear"`).
- `add_choice(name, values, parameter_type=ParameterType.STRING, is_ordered=None, dependent_parameters=None, log_scale=None)` — adds a `ChoiceParameterConfig` spec. Automatically defaults `is_ordered = len(values) <= 2 or parameter_type in ("int", "float")` to avoid Ax parameter warnings. *(Note: `log_scale` is not supported by Ax 1.3 `ChoiceParameterConfig`; avoid setting it.)*
- `add_derived(name, expression_str, parameter_type=ParameterType.FLOAT)` — adds a `DerivedParameterConfig` spec (linear SymPy expression).
- `add_constraint(constraint)` — appends a deduplicated linear inequality string (e.g. `"output_hidden_dim <= input_hidden_dim"`).
- `add_fixed(name, value, parameter_type=None)` — stores a fixed constant in `self.fixed` and removes any tunable parameter with the same name (likewise, `add_range`/`add_choice`/`add_derived` remove any fixed constant with the same name).
- `get_fixed(keys=None)` — returns a dict of fixed constants (all or filtered by `keys`).
- `remove(name)` — removes a parameter from both `self.params` and `self.fixed`.
- `merge(other, overwrite=True)` — merges another `TemplateBase`'s `params`, `fixed`, and `constraints` into `self`.
- `to_parameter_configs()` — converts `self.params` into `List[Union[RangeParameterConfig, ChoiceParameterConfig, DerivedParameterConfig]]`.
- `get_constraints()` — returns a copy of `self.constraints`.
- `to_dict()` / `from_dict(data)` — dictionary serialization.
- `save(filepath=None)` / `load(filepath)` — safe YAML serialization via `to_plain_python` + `yaml.safe_dump` / `yaml.safe_load` (default path: `configs/template_<name>.yaml`).

### 2. Template Inheritance Hierarchy (`template_base.py` & `template_sota.py`)

```
TemplateBase
├── TemplateDL                # Core DL training, input/output MetaModel hierarchy, dataset & task defaults
│   └── TemplateAtlas         # Modularity flags + V1 ModularSpace hyperparameters & loss weights
│       ├── TemplateFC        # model_type="fc"
│       └── TemplateCNN       # model_type="cnn", cnn_kernel_size, modular_cnn_locality
└── TemplateAtlasV2           # V2 LayerSpaceConfig + Phase 2 HPO knobs (template_sota.py)
    ├── TemplateSotaAddMul    # Csordas add_mul MLP benchmark
    ├── TemplateSotaCVR       # Lepori CVR ResNet-50 vision benchmark
    └── TemplateSotaSynEval   # Lepori SynEval BERT NLP benchmark
```

### 3. Dataset-Specific & SOTA Templates

| Class | File | Base | `dataset_name` | `input_data_shape` | `output_data_shape` | `nas_min_acc` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `TemplateMnistFC` | `template_mnist.py` | `TemplateFC` | `'mnist'` | `784` | `10` | `0.95` |
| `TemplateMnistCNN` | `template_mnist.py` | `TemplateCNN` | `'mnist'` | `1` (channels) | `10` | `0.95` |
| `TemplateFMnistFC` | `template_fmnist.py` | `TemplateFC` | `'fashion_mnist'` | `784` | `10` | `0.85` |
| `TemplateFMnistCNN` | `template_fmnist.py` | `TemplateCNN` | `'fashion_mnist'` | `1` (channels) | `10` | `0.85` |
| `TemplateCovertype` | `template_covertype.py` | `TemplateFC` | `'covertype'` | `54` | `7` | `0.70` |
| `TemplateHiggs` | `template_higgs.py` | `TemplateFC` | `'higgs'` | `28` | `2` | `0.70` |

**V2 Atlas & SOTA Modularity HPO Templates (`template_sota.py`):**

- **`TemplateAtlasV2`**: Ax 1.3+ search space mirroring V2 `LayerSpaceConfig` (geometry, scoring, reducer, weighting, contrast, loss weights, SIGReg/VICReg knobs) plus Phase 2 HPO extensions (`modular_space_dim_rule`, `modular_space_project_sphere`, `modular_space_lr_schedule`, `modular_space_early_stop`).
- **`TemplateSotaAddMul(TemplateAtlasV2)`**: `dataset_name='csordas:add_mul'`, `model_arch='csordas:mlp'`, `modular_space_reducer='linear'`, `nas_objective='atlas_selectivity, -atlas_unit_sparsity'`.
- **`TemplateSotaCVR(TemplateAtlasV2)`**: `task` ∈ `('inside_contact', 'inside_count', 'contact_count')` (default `inside_contact`) → `dataset_name=f'lepori:cvr_{task}'`, `model_arch='lepori:cvr_resnet50'`, `modular_space_reducer` choice in `['conv_l2', 'conv_locality', 'conv_max']`, `nas_objective='atlas_selectivity, -atlas_unit_sparsity'`.
- **`TemplateSotaSynEval(TemplateAtlasV2)`**: `task` ∈ `('sv_singular', 'sv_plural', 'pro_ant_singular', 'pro_ant_plural')` (default `sv_singular`) → `dataset_name=f'lepori:syneval_{task}'`, `model_arch='lepori:syneval_bert'`, `modular_space_reducer` choice in `['seq_cls', 'seq_mean', 'seq_max', 'seq_energy']`, `nas_objective='atlas_selectivity, -atlas_unit_sparsity'`.

### 4. `TemplateFactory` & `TemplateVariantFactory` (`template_factory.py`)

- `TemplateFactory.EXPERIMENTS`: maps `'covertype'`, `'higgs'`, `'mnist_fc'`, `'mnist_cnn'`, `'fmnist_fc'`, `'fmnist_cnn'`, `'sota_add_mul'`, `'sota_cvr'`, and `'sota_syneval'` to their template classes.
- `TemplateFactory.FromName(experiment, name=None) -> TemplateBase`: instantiates a registered template (raises `ValueError` for unknown keys).
- `TemplateFactory.AddTemplate(experiment, template_cls)`: registers a custom template class at runtime.
- `TemplateVariantFactory.create_standard_modularity_variants(base_name="variant") -> TemplateVariantList`: creates the canonical 4-variant ablation matrix:
  - `<base>_a`: `exp_metric_modularity=False`, `exp_modularizer=False` (Baseline)
  - `<base>_b`: `exp_metric_modularity=True`, `exp_modularizer=False` (Metric Only)
  - `<base>_c`: `exp_metric_modularity=False`, `exp_modularizer=True` (Modularizer Only)
  - `<base>_d`: `exp_metric_modularity=True`, `exp_modularizer=True` (Full Modularity)

### 5. `TemplateVariant` & `TemplateVariantList` (`template_variant.py`)

- `TemplateVariant(name, fixed_features=None, description="")`: represents an ablation variant fixing a subset of tunable parameters.
  - `validate(template)` — verifies `template` exposes `.params` (`TypeError` otherwise), checks every key in `fixed_features` exists in `template.params`, rejects `"derived"` parameters, validates `"choice"` values against `spec["values"]`, and validates `"range"` values against `spec["bounds"]`.
  - `get_fixed_features()` — returns a deep copy (`copy.deepcopy`) of `fixed_features`.
  - `matches_trial_parameters(parameters)` — checks whether an evaluated parameter dict matches the variant's fixed features.
  - `to_dict()` / `from_dict(data)` — dictionary serialization.
- `TemplateVariantList`: ordered registry of `TemplateVariant` objects (`add_variant`, `get_variant`, `list_variants`, `items`, `values`, `validate_all`, `to_dict`, `from_dict`, `__len__`, `__iter__`).

---

## Integration with `nas` and `pipeline`

In the refactored `positronixlab/nas` workflow:

1. `Experiment.__init__(name, template, objective, ...)` passes `template.to_parameter_configs()` and `template.get_constraints()` directly to Ax 1.3 `Client.configure_experiment(...)`.
2. For each generated trial, `TrialConfig.from_trial(params=ax_params, fixed=template.get_fixed(), ...)` merges `template.fixed` with Ax-sampled `params` (Ax parameters take precedence) into a typed `TrialConfig` subclass (composed from `MetaModelConfig`, `LayerSpaceConfig`, `TrainConfig`, `DataConfig`, or `PipelineConfigV1`/`PipelineConfigV2`).
3. `Experiment` snapshots the search space to `<exp_dir>/template.yaml` via `template.save(...)`.

---

## File Structure

```
positronixlab/template/
├── __init__.py               # PEP 562 lazy __getattr__ exporting 20 public symbols
├── template_base.py          # ParameterType, TemplateBase, TemplateDL/Atlas/CNN/FC
├── template_sota.py          # TemplateAtlasV2, TemplateSotaAddMul, TemplateSotaCVR, TemplateSotaSynEval
├── template_variant.py       # TemplateVariant, TemplateVariantList
├── template_factory.py       # TemplateFactory, TemplateVariantFactory
├── template_mnist.py         # TemplateMnistFC, TemplateMnistCNN
├── template_fmnist.py        # TemplateFMnistFC, TemplateFMnistCNN
├── template_covertype.py     # TemplateCovertype
└── template_higgs.py         # TemplateHiggs

# Companion top-level directories:
# docs/template/{TEMPLATE_SYSTEM.md,TEMPLATE_USAGE.md}
# examples/template/example_template.py
# tests/template/test_template.py
# reports/open/template_analysis.md
```

### Lazy Package Exports (`__init__.py`)

`positronixlab/template/__init__.py` uses PEP 562 lazy `__getattr__` to export all 20 public symbols (`ParameterType`, `TemplateAtlas`, `TemplateAtlasV2`, `TemplateBase`, `TemplateCNN`, `TemplateCovertype`, `TemplateDL`, `TemplateFC`, `TemplateFMnistCNN`, `TemplateFMnistFC`, `TemplateFactory`, `TemplateHiggs`, `TemplateMnistCNN`, `TemplateMnistFC`, `TemplateSotaAddMul`, `TemplateSotaCVR`, `TemplateSotaSynEval`, `TemplateVariant`, `TemplateVariantFactory`, `TemplateVariantList`), avoiding eager `ax-platform` imports until a template class is accessed.

## Dependencies

- `ax-platform` (`>=1.3`, specifically `ax.api.configs`; install via `pip install 'positronixlab[nas]'`)
- `PyYAML` (`yaml`)
- Python standard library (`copy`, `enum`, `os`, `typing`)

See [`reports/open/template_analysis.md`](file:///home/cesare/Projects/PositronixLab/reports/open/template_analysis.md) for historical audit notes.
