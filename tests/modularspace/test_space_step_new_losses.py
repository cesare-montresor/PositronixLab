import itertools

import pytest
import torch

from positronixlab.modularspace.config import LayerSpaceConfig
from positronixlab.modularspace.layerspace import LayerSpace
from positronixlab.modularspace.space_step import SpaceStep, SpaceStepSpec

NEW_OPTIONS = {
    "spectral": dict(contrast_method="spectral", loss_sigreg=0.0),
    "xclr": dict(contrast_method="xclr", tau=0.2, loss_sigreg=0.0),
    "susreg_positions": dict(sigreg_method="sphere", sigreg_target="positions"),
    "susreg_centers": dict(sigreg_method="sphere", sigreg_target="centers"),
    "sigreg_clusters_weak": dict(sigreg_method="weak", sigreg_target="clusters", sigreg_min_cluster_size=4),
    "sigreg_clusters_sphere": dict(sigreg_method="sphere", sigreg_target="clusters", sigreg_min_cluster_size=4),
    "unif_gaussian_pos": dict(loss_sigreg=0.0, loss_uniformity=0.1, uniformity_kernel="gaussian"),
    "unif_heat_pos": dict(loss_sigreg=0.0, loss_uniformity=0.1, uniformity_kernel="heat", uniformity_t=3.0),
    "unif_band_centers": dict(
        loss_sigreg=0.0, loss_uniformity=0.1, uniformity_kernel="bandlimited", uniformity_target="centers"
    ),
}


@pytest.mark.parametrize(
    "name,space,scope",
    list(itertools.product(NEW_OPTIONS, ["cosine", "euclidean"], ["global", "cluster", "both"])),
)
def test_space_step_new_options_backprop(name, space, scope):
    torch.manual_seed(0)
    kwargs = dict(NEW_OPTIONS[name])
    kwargs["loss_global"] = 0.0 if scope == "cluster" else 1.0
    kwargs["loss_cluster"] = 0.0 if scope == "global" else 1.0
    step = SpaceStep(SpaceStepSpec(space_type=space, **kwargs))
    U = 24
    positions = torch.randn(U, 5, requires_grad=True)
    scores = step.score_activations(torch.randn(16, U))
    labels = torch.arange(U) % 3
    labels[-2:] = -1  # noise

    loss, metrics = step.compute_loss(positions, scores, clusters_labels=labels)
    assert torch.isfinite(loss)
    for v in metrics.values():
        assert torch.isfinite(v)
    if kwargs.get("loss_uniformity", 0.0) > 0.0:
        assert "loss_uniformity" in metrics
    loss.backward()
    assert positions.grad is not None
    assert torch.isfinite(positions.grad).all()


@pytest.mark.parametrize("name", list(NEW_OPTIONS))
def test_space_step_new_options_with_unit_mask_and_no_labels(name):
    torch.manual_seed(1)
    step = SpaceStep(SpaceStepSpec(**NEW_OPTIONS[name]))
    U = 16
    positions = torch.randn(U, 4, requires_grad=True)
    scores = step.score_activations(torch.randn(10, U))
    unit_mask = torch.ones(U)
    unit_mask[-4:] = 0.0
    for labels in (None, torch.arange(U) % 2):
        loss, _ = step.compute_loss(positions, scores, clusters_labels=labels, unit_mask=unit_mask)
        assert torch.isfinite(loss)
    # cluster loss disabled (warmup) -> clusters target falls back to positions
    loss, _ = step.compute_loss(positions, scores, clusters_labels=torch.arange(U) % 2, enable_cluster=False)
    assert torch.isfinite(loss)


def test_defaults_keep_new_terms_off():
    spec = SpaceStepSpec()
    assert spec.loss_uniformity == 0.0
    assert spec.sigreg_method == "weak" and spec.sigreg_target == "centers"
    _, metrics = SpaceStep(spec).compute_loss(torch.randn(10, 4), torch.rand(6, 10) * 2 - 1)
    assert "loss_uniformity" not in metrics


def test_config_keys_reach_spec_and_layerspace():
    cfg = LayerSpaceConfig(
        modular_space_contrast="xclr",
        modular_space_sigreg_method="sphere",
        modular_space_sigreg_target="clusters",
        modular_space_sigreg_min_cluster_size=5,
        modular_space_loss_uniformity=0.2,
        modular_space_uniformity_kernel="heat",
        modular_space_uniformity_t=4.0,
        modular_space_uniformity_degree=3,
        modular_space_uniformity_target="centers",
    )
    spec = SpaceStepSpec.from_config(cfg)
    assert spec.contrast_method == "xclr"
    assert spec.sigreg_method == "sphere" and spec.sigreg_target == "clusters"
    assert spec.sigreg_min_cluster_size == 5
    assert spec.loss_uniformity == 0.2 and spec.uniformity_kernel == "heat"
    assert spec.uniformity_t == 4.0 and spec.uniformity_degree == 3
    assert spec.uniformity_target == "centers"

    ls = LayerSpace(
        cfg, {"fc1": {"out_units": 12, "layer_type": "linear", "activation_type": "relu"}}, device=torch.device("cpu")
    )
    ls_spec = ls._step_spec
    assert ls_spec.sigreg_target == "clusters" and ls_spec.sigreg_min_cluster_size == 5
    assert ls_spec.loss_uniformity == 0.2 and ls_spec.uniformity_t == 4.0
    assert ls_spec.uniformity_target == "centers" and ls_spec.uniformity_degree == 3


def test_layerspace_rejects_bad_targets():
    with pytest.raises(ValueError):
        LayerSpace(LayerSpaceConfig(modular_space_uniformity_target="nope"), {}, device=torch.device("cpu"))
    with pytest.raises(ValueError):
        LayerSpace(LayerSpaceConfig(modular_space_sigreg_target="nope"), {}, device=torch.device("cpu"))
