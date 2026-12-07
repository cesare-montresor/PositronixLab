"""make_unit_capture, conv reducer settings (gem_p) and their cache key, cluster counting
through the readout, and the CIFAR-10 class-removal registration."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from positronixlab.baselines import DataProviderLoader
from positronixlab.modelprobe import make_2d_reducer
from positronixlab.modularobserver import (
    ActivationCache,
    infer_activation_types,
    make_readout_transform,
    make_unit_capture,
)
from positronixlab.modularobserver.readout import infer_layer_readouts
from positronixlab.spacemath import (
    activations_to_scores,
    reducer_used_kwargs,
    scorer_reducer_kwargs,
)
from positronixlab.tasks import cluster_readout
from positronixlab.tasks.cluster_readout import count_cluster_activity


class ConvReluBn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, 3, padding=1)
        self.conv2 = nn.Conv2d(4, 5, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(5)
        self.fc = nn.Linear(5, 3)
        with torch.no_grad():
            self.bn2.running_mean.uniform_(-0.5, 0.5)
            self.bn2.bias.uniform_(-0.3, 0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.bn2(self.conv2(x)))
        return self.fc(x.mean(dim=(2, 3)))


def test_reducer_used_kwargs_keeps_named_settings_only() -> None:
    kw = scorer_reducer_kwargs(active_q=0.7, gem_p=4.0, numerosity_gamma=0.5, top_k_factor=0.3)
    assert kw["gem_p"] == 4.0 and "top_k_factor" not in kw
    assert reducer_used_kwargs("conv_mean", kw) == {}
    assert reducer_used_kwargs("conv_gem", kw) == {"eps": 1e-8, "gem_p": 4.0}
    assert set(reducer_used_kwargs("conv_local_topk", kw)) == {"active_q", "gamma", "spatial_radius"}
    assert reducer_used_kwargs("linear", kw) == {}


def test_gem_p_reaches_the_reducer_through_scoring() -> None:
    x = torch.rand(6, 4, 5, 5)
    s2 = activations_to_scores(x, layer_type="conv", reducer="conv_gem", gem_p=2.0)
    s8 = activations_to_scores(x, layer_type="conv", reducer="conv_gem", gem_p=8.0)
    assert not torch.allclose(s2, s8)


def test_cache_path_keys_conv_reducer_settings() -> None:
    def path(**kw):
        return ActivationCache.compute_cache_path("/tmp/c", signature_fields={"b": 1}, **kw)

    base_fc = path()
    assert path(score_kwargs={"gem_p": 5.0}) == base_fc  # FC activations path: unchanged
    mean = path(channel_readout=True)
    assert path(channel_readout=True, score_kwargs={"gem_p": 5.0}, active_q=0.6) == mean  # conv_mean reads none
    gem = path(channel_readout=True, reducer="conv_gem")
    assert path(channel_readout=True, reducer="conv_gem", score_kwargs={"gem_p": 5.0}) != gem
    assert path(channel_readout=True, reducer="conv_gem", active_q=0.6) == gem
    topk = path(channel_readout=True, reducer="conv_local_topk")
    assert path(channel_readout=True, reducer="conv_local_topk", active_q=0.6) != topk


def test_make_unit_capture_dense_model_is_todays_capture() -> None:
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2))
    tap, act = make_unit_capture(model, ["0", "2"], apply_activation=True, reducer="conv_max")
    assert tap is make_2d_reducer
    assert act == infer_activation_types(model, ["0", "2"])
    tap, act = make_unit_capture(model, ["0", "2"])
    assert tap is make_2d_reducer and act is None


def test_make_unit_capture_channels_and_counting() -> None:
    torch.manual_seed(0)
    model = ConvReluBn().eval()
    layers = ["conv1", "conv2", "fc"]
    tap, act = make_unit_capture(model, layers, apply_activation=True, reducer="conv_max")
    assert act == {"conv1": None, "conv2": None, "fc": None}
    _, act_pre = make_unit_capture(model, layers, apply_activation=False)
    assert act_pre is None

    x = torch.randn(7, 3, 6, 6)
    seen: dict[str, torch.Tensor] = {}

    def record(name: str):
        def fn(act2d: torch.Tensor) -> torch.Tensor:
            seen[name] = act2d.clone()
            return act2d > 0
        return fn

    clusters = {"conv1": torch.tensor([0, 0, 1, 1]), "conv2": torch.tensor([0, 1, 1, 2, 2])}
    out = count_cluster_activity(
        model, clusters, {"a": [x]},
        active_fn_by_layer={n: record(n) for n in clusters},
        tap_transform=tap, activation_types=act,
    )
    assert out.n_samples.tolist() == [7]
    modules = dict(model.named_modules())
    readouts = infer_layer_readouts(model, ["conv1", "conv2"])
    with torch.no_grad():
        h1 = model.conv1(x)
        h2 = model.conv2(F.relu(h1))
    for name, raw in (("conv1", h1), ("conv2", h2)):
        want = make_readout_transform(readouts[name], modules, reducer="conv_max", apply_activation=True)(raw)
        assert seen[name].shape == (7, raw.shape[1])
        assert torch.allclose(seen[name], want, atol=1e-6)
    assert bool((seen["conv2"] >= 0).all())  # BN then ReLU applied at capture


def test_calibration_passes_ablate_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bool] = []
    real = cluster_readout.MaskApplier

    def spy(*args, **kwargs):
        seen.append(kwargs.get("ablate_norm", False))
        return real(*args, **kwargs)

    monkeypatch.setattr(cluster_readout, "MaskApplier", spy)
    model = nn.Sequential(nn.Linear(2, 4))
    counts = cluster_readout.ClusterActivationCounts(
        label_names=["a"],
        n_samples=torch.tensor([4]),
        counts={"0": torch.tensor([[4], [1]])},
        cluster_ids={"0": torch.arange(2)},
        unit_labels={"0": torch.tensor([0, 0, 1, 1])},
    )
    cluster_readout.calibrate_readout_for_retention(
        counts, model, {"a": [None]}, lambda m, _l: 1.0, mode="rate",
        target_retention_ratio=0.5, ablate_norm=True,
    )
    assert seen and all(seen)


def test_cifar10_class_removal_is_registered() -> None:
    assert "csordas:cifar10_class_removal" in DataProviderLoader.list_datasets("csordas")


def test_synthetic_images_class_removal_offline() -> None:
    dp = DataProviderLoader.create(
        "csordas:class_removal",
        base_dataset_name="synthetic_images",
        base_dataset_kwargs={"n_samples": 64, "num_classes": 3, "image_size": 6},
        batch_size=16,
    )
    assert dp.num_classes == 3
    x, y = next(iter(dp.train_loader()))
    assert x.shape[1:] == (3, 6, 6)
    assert {"without_0", "without_1", "without_2"} <= set(dp.list_subtasks())
    again = DataProviderLoader.create(
        "csordas:class_removal",
        base_dataset_name="synthetic_images",
        base_dataset_kwargs={"n_samples": 64, "num_classes": 3, "image_size": 6},
    )
    assert torch.equal(dp.dataset_train[0][0], again.dataset_train[0][0])  # same data in every process
