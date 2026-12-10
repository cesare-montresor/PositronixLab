"""V2 Atlas & SOTA modularity HPO templates for Ax 1.3+."""

from __future__ import annotations

from positronixlab.template.template_base import TemplateBase


class TemplateAtlasV2(TemplateBase):
    """Ax 1.3+ search space mirroring V2 `LayerSpaceConfig` and Phase 2 HPO knobs."""

    def __init__(self, name: str | None = None) -> None:
        super().__init__(name)

        # Core space geometry & optimization
        self.add_range("modular_space_size", [4, 32], "int")
        self.add_range("modular_space_lr", [1e-4, 1e-1], "float", scaling="log")
        self.add_range("modular_space_active_q", [0.6, 0.95], "float")
        self.add_choice("modular_space_distance", ["cosine", "euclidean"], "str")

        # Composable stage selectors
        self.add_choice(
            "modular_space_scoring",
            ["quantile", "top_k", "zscore_row", "zscore_batch", "firing_row", "firing_batch"],
            "str",
        )
        self.add_choice("modular_space_reducer", ["linear", "conv_l2", "seq_mean", "seq_cls"], "str")
        self.add_choice("modular_space_apply_activation", [True, False], "bool")
        self.add_choice(
            "modular_space_weighting",
            ["raw", "inv_freq", "ema_freq", "inv_freq_both", "uniform"],
            "str",
        )
        self.add_choice(
            "modular_space_contrast",
            ["distance_log", "distance_linear", "softmax_ce", "simclr", "margin"],
            "str",
        )

        # Loss weights
        self.add_range("modular_space_loss_global", [0.0, 2.0], "float")
        self.add_range("modular_space_loss_cluster", [0.0, 2.0], "float")
        self.add_range("modular_space_loss_sigreg", [0.0, 2.0], "float")
        self.add_range("modular_space_loss_vicreg", [0.0, 2.0], "float")

        # Method-specific knobs
        self.add_range("modular_space_tau", [0.02, 0.5], "float", scaling="log")
        self.add_range("modular_space_freq_alpha", [0.0, 1.0], "float")
        self.add_choice("modular_space_sigreg_method", ["weak", "strong"], "str")
        self.add_choice("modular_space_sigreg_target", ["centers", "positions"], "str")
        self.add_choice("modular_space_sigreg_dim", [32, 64, 128], "int")

        # Phase 2 HPO extensions
        self.add_choice("modular_space_dim_rule", ["fixed", "range", "sqrt", "log2"], "str")
        self.add_choice("modular_space_project_sphere", [True, False], "bool")
        self.add_choice("modular_space_lr_schedule", ["none", "cosine", "exp"], "str")
        self.add_choice("modular_space_early_stop", [True, False], "bool")


class TemplateSotaAddMul(TemplateAtlasV2):
    """SOTA modularity HPO template for Csordas `add_mul` MLP benchmark."""

    def __init__(self, name: str | None = None) -> None:
        super().__init__(name)
        self.add_fixed("dataset_name", "csordas:add_mul", "str")
        self.add_fixed("model_arch", "csordas:mlp", "str")
        self.add_fixed("modular_space_reducer", "linear", "str")
        self.add_fixed("nas_objective", "atlas_selectivity, -atlas_unit_sparsity", "str")


class TemplateSotaCVR(TemplateAtlasV2):
    """SOTA modularity HPO template for Lepori CVR compositional vision benchmark."""

    TASKS = ("inside_contact", "inside_count", "contact_count")

    def __init__(self, name: str | None = None, task: str = "inside_contact") -> None:
        if task not in self.TASKS:
            raise ValueError(f"Unknown CVR task {task!r}; expected one of {self.TASKS}")
        super().__init__(name)
        self.add_fixed("dataset_name", f"lepori:cvr_{task}", "str")
        self.add_fixed("model_arch", "lepori:cvr_resnet50", "str")
        self.add_choice("modular_space_reducer", ["conv_l2", "conv_locality", "conv_max"], "str")
        self.add_fixed("nas_objective", "atlas_selectivity, -atlas_unit_sparsity", "str")


class TemplateSotaSynEval(TemplateAtlasV2):
    """SOTA modularity HPO template for Lepori SynEval BERT benchmark."""

    TASKS = ("sv_singular", "sv_plural", "pro_ant_singular", "pro_ant_plural")

    def __init__(self, name: str | None = None, task: str = "sv_singular") -> None:
        if task not in self.TASKS:
            raise ValueError(f"Unknown SynEval task {task!r}; expected one of {self.TASKS}")
        super().__init__(name)
        self.add_fixed("dataset_name", f"lepori:syneval_{task}", "str")
        self.add_fixed("model_arch", "lepori:syneval_bert", "str")
        self.add_choice("modular_space_reducer", ["seq_cls", "seq_mean", "seq_max", "seq_energy"], "str")
        self.add_fixed("nas_objective", "atlas_selectivity, -atlas_unit_sparsity", "str")
