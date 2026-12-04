from __future__ import annotations

from positronixlab.tasks.benchmark_cli import build_arg_parser, run_benchmark_cli
from positronixlab.template import (
    TemplateAtlasV2,
    TemplateFactory,
    TemplateSotaAddMul,
    TemplateSotaCVR,
    TemplateSotaSynEval,
)


def test_template_atlas_v2_and_sota_factory_registration():
    t_v2 = TemplateAtlasV2("v2_test")
    expected_knobs = {
        "modular_space_scoring",
        "modular_space_reducer",
        "modular_space_weighting",
        "modular_space_contrast",
        "modular_space_loss_global",
        "modular_space_loss_cluster",
        "modular_space_loss_sigreg",
        "modular_space_loss_vicreg",
        "modular_space_tau",
        "modular_space_sigreg_method",
        "modular_space_sigreg_target",
        "modular_space_sigreg_dim",
        "modular_space_dim_rule",
        "modular_space_project_sphere",
        "modular_space_lr_schedule",
        "modular_space_early_stop",
    }
    assert expected_knobs.issubset(t_v2.params.keys())
    configs = t_v2.to_parameter_configs()
    assert len(configs) == len(t_v2.params)

    for key, cls in (
        ("sota_add_mul", TemplateSotaAddMul),
        ("sota_cvr", TemplateSotaCVR),
        ("sota_syneval", TemplateSotaSynEval),
    ):
        inst = TemplateFactory.FromName(key)
        assert isinstance(inst, cls)
        assert "dataset_name" in inst.get_fixed()
        assert "model_arch" in inst.get_fixed()
        assert len(inst.to_parameter_configs()) > 0


def test_benchmark_cli_parser_and_smoke(tmp_path):
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--dataset",
            "csordas:add_mul",
            "--model",
            "csordas:mlp",
            "--methods",
            "atlas,random",
            "--modes",
            "retain,zero_ablate",
            "--epochs",
            "1",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert args.dataset == "csordas:add_mul"
    assert args.bias_mode == "keep"

    report = run_benchmark_cli(
        [
            "--dataset",
            "csordas:add_mul",
            "--model",
            "csordas:mlp",
            "--methods",
            "random",
            "--modes",
            "retain,zero_ablate",
            "--epochs",
            "1",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert (tmp_path / "report.json").is_file()
    assert (tmp_path / "report.csv").is_file()
    assert len(report.results) > 0
    # Regression: subtasks must be discovered on train and evaluated on test, not collapsed to "full"
    assert {"add", "mul"} <= {r.subtask for r in report.results}
    assert report.metadata["discover_split"] == "train"
    assert report.metadata["eval_split"] == "test"


def test_sota_template_dataset_names_are_registered():
    """Regression: SOTA templates must reference dataset keys the factory can build."""
    import pytest

    from positronixlab.dataprovider import DataProviderFactory

    available = set(DataProviderFactory.list_available())
    for cls in (TemplateSotaAddMul, TemplateSotaCVR, TemplateSotaSynEval):
        for task in getattr(cls, "TASKS", (None,)):
            inst = cls() if task is None else cls(task=task)
            assert inst.get_fixed()["dataset_name"] in available
    with pytest.raises(ValueError):
        TemplateSotaCVR(task="not_a_task")
