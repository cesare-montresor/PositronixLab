"""Per-layer unit readout: inference, capture transforms, scoring contract, ActivationCache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from positronixlab.baselines import ModelLoader
from positronixlab.baselines.csordas.models import CsordasResNet110
from positronixlab.modelprobe import ModelProbe, UnboundedPolicy
from positronixlab.modularobserver import (
    ActivationCache,
    LayerReadout,
    has_channel_units,
    infer_activation_types,
    infer_layer_readouts,
    make_readout_tap_transform,
    make_readout_transform,
    reduce_activation_2d,
)
from positronixlab.modularspace.space_step import SpaceStep
from positronixlab.spacemath import activations_to_scores, get_scorer
from positronixlab.spacemath.reducers import reduce_conv_gem, reduce_conv_max, resolve_channel_reducer
from positronixlab.utils.layers import get_maskable_layer_names


class ConvBnNet(nn.Module):
    """conv -> BN -> ReLU -> conv -> BN -> ReLU -> GAP -> linear, with non-trivial BN stats."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(6)
        self.conv2 = nn.Conv2d(6, 5, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(5)
        self.act2 = nn.LeakyReLU(0.2)
        self.fc = nn.Linear(5, 4)
        with torch.no_grad():
            for bn in (self.bn1, self.bn2):
                bn.running_mean.uniform_(-0.5, 0.5)
                bn.running_var.uniform_(0.5, 2.0)
                bn.weight.uniform_(0.5, 1.5)
                bn.bias.uniform_(-0.3, 0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.act2(self.bn2(self.conv2(x)))
        return self.fc(x.mean(dim=(2, 3)))


class SharedInplaceReluNet(nn.Module):
    """One inplace ReLU module reused after two conv layers (torchvision style)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, 3, padding=1)
        self.conv2 = nn.Conv2d(4, 4, 3, padding=1)
        self.conv3 = nn.Conv2d(4, 4, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = F.leaky_relu_(self.conv3(x), 0.3)
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


def _readout_ref(model: ConvBnNet, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return F.relu(model.bn1.eval()(model.conv1(x)))


# ---------------------------------------------------------------- inference


def test_csordas_conv_readouts_match_activation_types() -> None:
    model = ModelLoader.create("csordas:conv", in_channels=3, out_channels=10, dropout=True, device="cpu")
    names = get_maskable_layer_names(model)
    readouts = infer_layer_readouts(model, names)
    convs = [n for n in names if n != "out_layer"]
    assert len(convs) == 4
    for n in convs:
        assert readouts[n] == LayerReadout(layer=n, unit_kind="channel", activation="relu")
    assert readouts["out_layer"] == LayerReadout(layer="out_layer", unit_kind="dense")
    assert infer_activation_types(model, names) == {**dict.fromkeys(convs, "relu"), "out_layer": None}


def _check_resnet_readouts(readouts: dict[str, LayerReadout], stem_norm: str, downsample: str) -> None:
    assert readouts["conv1"].norm == stem_norm and readouts["conv1"].activation == "relu"
    blocks = {n.rsplit(".", 1)[0] for n in readouts if n.startswith("layer") and n.endswith(".conv1")}
    assert blocks
    for b in blocks:
        r1, r2 = readouts[f"{b}.conv1"], readouts[f"{b}.conv2"]
        assert (r1.norm, r1.activation, r1.residual) == (f"{b}.bn1", "relu", False)
        assert (r2.norm, r2.activation, r2.residual) == (f"{b}.bn2", None, True)
        assert r1.unit_kind == r2.unit_kind == "channel"
    downs = [n for n in readouts if n.endswith(f"{downsample}.0")]
    assert downs
    for n in downs:
        r = readouts[n]
        assert (r.norm, r.activation, r.residual) == (n[:-1] + "1", None, True)


def test_csordas_resnet110_readouts() -> None:
    model = CsordasResNet110()
    names = get_maskable_layer_names(model)
    readouts = infer_layer_readouts(model, names)
    _check_resnet_readouts(readouts, "bn1", "shortcut")
    assert readouts["linear"] == LayerReadout(layer="linear", unit_kind="dense")
    # activation types are unchanged: BN in between still means None
    assert set(infer_activation_types(model, names).values()) == {None}


def test_torchvision_resnet18_readouts() -> None:
    torchvision = pytest.importorskip("torchvision")
    model = torchvision.models.resnet18(num_classes=10)
    names = get_maskable_layer_names(model)
    readouts = infer_layer_readouts(model, names)
    _check_resnet_readouts(readouts, "bn1", "downsample")
    assert readouts["fc"].unit_kind == "dense"
    assert set(infer_activation_types(model, names).values()) == {None}


def test_shared_inplace_relu_and_leaky_slope() -> None:
    model = SharedInplaceReluNet()
    readouts = infer_layer_readouts(model, ["conv1", "conv2", "conv3", "fc"])
    assert readouts["conv1"].activation == readouts["conv2"].activation == "relu"
    assert readouts["conv3"].activation == "leakyrelu"
    assert readouts["conv3"].negative_slope == pytest.approx(0.3)
    assert readouts["fc"].activation is None


def test_conv_bn_leaky_readout() -> None:
    readouts = infer_layer_readouts(ConvBnNet(), ["conv1", "conv2", "fc"])
    assert readouts["conv1"] == LayerReadout("conv1", "channel", norm="bn1", activation="relu")
    assert readouts["conv2"] == LayerReadout(
        "conv2", "channel", norm="bn2", activation="leakyrelu", negative_slope=pytest.approx(0.2)
    )


def test_norm_after_reshape_is_not_a_channel_norm() -> None:
    model = nn.Sequential(nn.Conv2d(3, 2, 3), nn.Flatten(), nn.BatchNorm1d(2 * 4 * 4), nn.ReLU())
    r = infer_layer_readouts(model, ["0"])["0"]
    assert r.norm is None and r.activation is None


def test_readout_point_reserved() -> None:
    with pytest.raises(NotImplementedError):
        infer_layer_readouts(ConvBnNet(), ["conv1"], readout_point="block_output")  # type: ignore[arg-type]


def test_has_channel_units() -> None:
    assert has_channel_units(ConvBnNet(), ["conv1", "fc"])
    assert not has_channel_units(ConvBnNet(), ["fc"])
    assert not has_channel_units(nn.Sequential(nn.Linear(2, 2)))


# ---------------------------------------------------------------- transforms


def test_channel_transform_bn_relu_mean() -> None:
    torch.manual_seed(0)
    model = ConvBnNet().train()  # train mode: the readout still uses running stats
    x = torch.randn(4, 3, 7, 7)
    with torch.no_grad():
        conv = model.conv1(x)
    stats_before = model.bn1.running_mean.clone()
    r = infer_layer_readouts(model, ["conv1"])["conv1"]
    fn = make_readout_transform(r, dict(model.named_modules()), apply_activation=True)
    out = fn(conv)
    assert torch.equal(model.bn1.running_mean, stats_before)
    assert torch.allclose(out, _readout_ref(model, x).mean(dim=(2, 3)), atol=1e-6)

    no_act = make_readout_transform(r, dict(model.named_modules()), apply_activation=False)(conv)
    with torch.no_grad():
        assert torch.allclose(no_act, model.bn1.eval()(conv).mean(dim=(2, 3)), atol=1e-6)


def test_channel_transform_conv_reducers_reachable() -> None:
    torch.manual_seed(1)
    model = ConvBnNet().eval()
    x = torch.randn(3, 3, 6, 6)
    with torch.no_grad():
        conv = model.conv1(x)
    r = infer_layer_readouts(model, ["conv1"])["conv1"]
    modules = dict(model.named_modules())
    ref = _readout_ref(model, x)
    out_max = make_readout_transform(r, modules, reducer="conv_max", apply_activation=True)(conv)
    assert torch.allclose(out_max, reduce_conv_max(ref), atol=1e-6)
    out_gem = make_readout_transform(
        r, modules, reducer="conv_gem", apply_activation=True, reducer_kwargs={"gem_p": 2.0}
    )(conv)
    assert torch.allclose(out_gem, reduce_conv_gem(ref, gem_p=2.0), atol=1e-6)
    # dense names mean conv_mean for channels
    out_lin = make_readout_transform(r, modules, reducer="linear", apply_activation=True)(conv)
    assert torch.allclose(out_lin, ref.mean(dim=(2, 3)), atol=1e-6)
    assert resolve_channel_reducer(None) == resolve_channel_reducer("seq_mean") == "conv_mean"


def test_dense_transform_is_unchanged() -> None:
    lin = nn.Linear(5, 3)
    r = LayerReadout("lin", "dense", norm="bn", activation="relu")
    fn = make_readout_transform(r, {"lin": lin}, reducer="conv_max", apply_activation=True)
    x2, x3 = torch.randn(4, 3), torch.randn(4, 6, 3)
    assert torch.equal(fn(x2), x2)
    assert torch.equal(fn(x3), reduce_activation_2d(x3, lin))


def test_readout_tap_transform_with_modelprobe() -> None:
    torch.manual_seed(2)
    model = ConvBnNet().eval()
    x = torch.randn(2, 3, 5, 5)
    captured: dict[str, torch.Tensor] = {}
    tap = make_readout_tap_transform(model, ["conv1", "fc"], apply_activation=True)
    with ModelProbe(model, mode="fx", target_layers=["conv1", "fc"], tap_transform=tap,
                    backpressure=UnboundedPolicy()) as probe:
        probe.on_activation(lambda name, t, _s: captured.__setitem__(name, t.clone()))
        with probe.observe(flush_on_exit=True, raise_on_error=True) as probed, torch.no_grad():
            out = probed(x)
    assert torch.allclose(captured["conv1"], _readout_ref(model, x).mean(dim=(2, 3)), atol=1e-6)
    assert torch.allclose(captured["fc"], out, atol=1e-6)


# ---------------------------------------------------------------- scoring contract


def test_pre_reduced_scoring_skips_activation_and_reducer() -> None:
    v = torch.randn(8, 6)
    out = activations_to_scores(
        v, layer_type="conv", score_method="top_k", reducer="conv_l2",
        activation_fn=nn.LeakyReLU(), apply_activation=True, pre_reduced=True, top_k_factor=0.5,
    )
    assert torch.equal(out, get_scorer("top_k")(v, top_k_factor=0.5))
    step = SpaceStep()
    assert torch.equal(
        step.score_activations(v, layer_type="conv", activation_fn=nn.ReLU(), pre_reduced=True),
        activations_to_scores(v, score_method=step.spec.score_method, pre_reduced=True,
                              active_q=step.spec.active_q, score_scale=step.spec.score_scale,
                              relu_zero_guard=step.spec.relu_zero_guard, top_k_factor=step.spec.top_k_factor,
                              top_k_min=step.spec.top_k_min, top_k_max=step.spec.top_k_max, eps=step.spec.eps),
    )
    with pytest.raises(ValueError):
        activations_to_scores(torch.randn(2, 3, 4, 4), pre_reduced=True)


# ---------------------------------------------------------------- ActivationCache


def _loader() -> DataLoader:
    g = torch.Generator().manual_seed(5)
    x = torch.randn(24, 3, 6, 6, generator=g)
    return DataLoader(TensorDataset(x, torch.zeros(24, dtype=torch.long)), batch_size=8)


def _all_x() -> torch.Tensor:
    return torch.cat([b[0] for b in _loader()])


def test_activation_cache_channel_readout(tmp_path: Path) -> None:
    torch.manual_seed(3)
    model = ConvBnNet()
    cache = ActivationCache(tmp_path / "a", cache_mode="activations", apply_activation=True)
    meta, acts = cache.build(model, _loader(), device="cpu", target_layers=["conv1", "conv2", "fc"])
    x = _all_x()
    model.eval()
    assert torch.allclose(acts["conv1"], _readout_ref(model, x).mean(dim=(2, 3)), atol=1e-5)
    with torch.no_grad():
        h = F.relu(model.bn1(model.conv1(x)))
        ref2 = F.leaky_relu(model.bn2(model.conv2(h)), 0.2).mean(dim=(2, 3))
        ref_fc = model(x)
    assert torch.allclose(acts["conv2"], ref2, atol=1e-5)
    assert torch.allclose(acts["fc"], ref_fc, atol=1e-5)

    info = meta["observed_layers"]
    assert set(info["fc"]) == {"name", "out_units", "layer_type", "activation_type"}
    assert info["conv1"]["pre_reduced"] is True
    assert info["conv1"]["readout"]["norm"] == "bn1"
    assert info["conv1"]["readout_reducer"] == "conv_mean"
    assert info["conv1"]["readout_apply_activation"] is True
    assert info["conv1"]["activation_type"] == "relu"

    # cache hit only with the same readout settings
    assert cache.try_load() is not None
    other = ActivationCache(tmp_path / "a", cache_mode="activations", apply_activation=False)
    assert other.try_load() is None
    other_red = ActivationCache(tmp_path / "a", cache_mode="activations", apply_activation=True, reducer="conv_max")
    assert other_red.try_load() is None


def test_activation_cache_scores_mode_channel(tmp_path: Path) -> None:
    torch.manual_seed(4)
    model = ConvBnNet()
    cache_a = ActivationCache(tmp_path / "a", cache_mode="activations", apply_activation=True)
    _, acts = cache_a.build(model, _loader(), device="cpu", target_layers=["conv1"])
    cache_s = ActivationCache(tmp_path / "s", cache_mode="scores", scoring="top_k",
                              apply_activation=True, score_kwargs={"top_k_factor": 0.5})
    _, scores = cache_s.build(model, _loader(), device="cpu", target_layers=["conv1"])
    ref = torch.cat([
        activations_to_scores(chunk, score_method="top_k", pre_reduced=True, top_k_factor=0.5)
        for chunk in acts["conv1"].split(8)
    ])
    assert torch.allclose(scores["conv1"], ref, atol=1e-6)


def test_stale_conv_cache_without_readout_is_rejected(tmp_path: Path) -> None:
    model = ConvBnNet()
    cache = ActivationCache(tmp_path / "a", cache_mode="activations")
    meta, tensors = cache.build(model, _loader(), device="cpu", target_layers=["conv1", "fc"])
    for key in ("readout", "readout_reducer", "readout_apply_activation", "pre_reduced"):
        meta["observed_layers"]["conv1"].pop(key)
    torch.save(meta, tmp_path / "a" / "metadata.pt")
    assert cache.try_load() is None


def test_cache_path_readout_keys() -> None:
    sig = {"bundle": "x"}

    def path(**kw):
        return ActivationCache.compute_cache_path("/tmp/c", signature_fields=sig, **kw)

    # FC (channel_readout False): activations path ignores reducer / apply_activation, as before
    base = path()
    payload = {"bundle": "x", "cache_mode": "activations", "cache_dtype": "float32"}
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode(), usedforsecurity=False).hexdigest()[:12]
    assert base.name == f"cache__activations__{digest}"  # pre-readout FC path, byte for byte
    assert path(reducer="conv_max", apply_activation=True) == base
    assert path(channel_readout=False) == base
    # conv models: readout settings are part of the key, in both modes
    conv = path(channel_readout=True)
    assert conv != base
    assert path(channel_readout=True, apply_activation=True) != conv
    assert path(channel_readout=True, reducer="conv_max") != conv
    assert path(channel_readout=True, reducer="linear") == conv  # resolves to conv_mean
    s = path(cache_mode="scores")
    assert path(cache_mode="scores", channel_readout=True) != s
