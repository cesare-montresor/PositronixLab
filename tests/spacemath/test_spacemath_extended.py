import pytest
import torch
from torch import nn

from positronixlab.spacemath import (
    REDUCERS,
    REDUCERS_BY_ARCH,
    ActivationType,
    LayerType,
    SpaceType,
    activations_to_scores,
    contrast_distance_linear,
    contrast_distance_log,
    contrast_softmax_ce,
    distance_elementwise,
    distance_pairwise,
    loss_batch_repulsion,
    loss_layer_alignment,
    loss_sigreg,
    loss_sigreg_centers,
    mask_cluster_membership,
    mask_global_scope,
    reduce_conv_l2,
    reduce_conv_local_topk,
    reduce_conv_locality,
    reduce_conv_max,
    reduce_conv_mean_abs,
    reduce_linear,
    score_quantile,
    score_sign_preserving_batch,
    score_sign_preserving_row,
    score_softmax,
    score_top_k,
    sigreg,
    sigreg_strong,
    sigreg_weak,
    space_is_cosine,
    space_normalize,
    space_sigreg_prepare,
    stats_activation_frequency,
    stats_update_,
    weight_inv_freq,
    weight_raw,
    weight_uniform,
)
from positronixlab.spacemath.spacemath import SpaceMath
from positronixlab.spacemath.common import (
    classmethod_compile,
    infer_shape,
    is_activation,
    is_conv,
    is_layer,
    is_linear,
    spow,
    spow_,
    staticmethod_compile,
    zclamp,
    zclamp_,
)

# ---------------------------------------------------------------------------
# common.py
# ---------------------------------------------------------------------------


def test_zclamp_and_spow_basic_no_monkeypatch():
    x = torch.tensor([-1.0, -1e-10, 0.0, 1e-10, 2.0])

    # Out-of-place zclamp with force_zero=False pushes near-zero non-zero values to +/-eps
    z_eps = zclamp(x, eps=1e-6, force_zero=False)
    assert torch.allclose(z_eps, torch.tensor([-1.0, -1e-6, 0.0, 1e-6, 2.0]))
    assert torch.equal(x, torch.tensor([-1.0, -1e-10, 0.0, 1e-10, 2.0]))

    # Out-of-place zclamp with force_zero=True zeroes near-zero values
    z_zero = zclamp(x, eps=1e-6, force_zero=True)
    assert torch.allclose(z_zero, torch.tensor([-1.0, 0.0, 0.0, 0.0, 2.0]))

    # Importing positronixlab does not patch torch.Tensor
    assert not hasattr(torch.Tensor, "zclamp")
    assert not hasattr(torch.Tensor, "spow")
    assert torch.allclose(spow(x, 2.0, eps=1e-6), z_eps.pow(2.0))

    # In-place variants mutate tensor
    y = x.clone()
    zclamp_(y, eps=1e-6, force_zero=True)
    assert torch.equal(y, z_zero)

    y2 = torch.tensor([1e-10, 2.0])
    spow_(y2, 2.0, eps=1e-6, force_zero=True)
    assert torch.allclose(y2, torch.tensor([0.0, 4.0]))


def test_module_predicates():
    assert is_linear(nn.Linear(4, 4))
    assert not is_linear(nn.Conv2d(3, 4, 3))
    assert is_conv(nn.Conv2d(3, 4, 3))
    assert is_conv(nn.Conv1d(3, 4, 3))
    assert is_activation(nn.ReLU())
    assert is_activation(nn.Sigmoid())
    assert not is_activation(nn.Linear(4, 4))
    assert is_layer(nn.Linear(4, 4))
    assert is_layer(nn.Conv2d(3, 4, 3))
    assert is_layer(nn.LSTM(4, 4))
    assert not is_layer(nn.ReLU())


def test_compile_method_decorators():
    class Helper:
        @staticmethod_compile
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a + b

        @classmethod_compile
        def scale(cls, a: torch.Tensor) -> torch.Tensor:
            return a * 2.0

    t = torch.tensor([1.0, 2.0])
    assert torch.allclose(Helper.add(t, t), torch.tensor([2.0, 4.0]))
    assert torch.allclose(Helper.scale(t), torch.tensor([2.0, 4.0]))


def test_clear_cache_docstring_safety_and_compile_env_switch(monkeypatch):
    from pathlib import Path

    from positronixlab.spacemath.common import (
        _is_safe_cache_dir,
        clear_torch_compile_cache,
        torch_compile,
    )

    assert clear_torch_compile_cache.__doc__ is not None
    assert "cache" in clear_torch_compile_cache.__doc__.lower()

    assert not _is_safe_cache_dir("/")
    assert not _is_safe_cache_dir("/tmp")
    assert not _is_safe_cache_dir(str(Path.home()))
    assert _is_safe_cache_dir("/tmp/torchinductor_someone")
    assert _is_safe_cache_dir("/tmp/triton_cache")
    assert _is_safe_cache_dir(str(Path.home() / ".triton" / "cache"))

    monkeypatch.setenv("POSITRONIXLAB_COMPILE", "0")

    def raw_fn(x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    assert torch_compile(raw_fn) is raw_fn


def test_torch_compile_runs_cpu_calls_eagerly(monkeypatch):
    from positronixlab.spacemath.common import torch_compile

    monkeypatch.setenv("POSITRONIXLAB_COMPILE", "1")
    monkeypatch.delenv("POSITRONIXLAB_COMPILE_CPU", raising=False)
    calls = []

    def raw_fn(x: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        return x + 1.0

    wrapped = torch_compile(raw_fn)
    assert wrapped is not raw_fn
    assert torch.equal(wrapped(torch.zeros(3)), torch.ones(3))
    assert torch.equal(wrapped(x=torch.zeros(2)), torch.ones(2))
    assert len(calls) == 2  # eager: the Python body ran on every call


def test_import_does_not_change_matmul_precision():
    import subprocess
    import sys

    code = (
        "import torch; before = torch.get_float32_matmul_precision();"
        "import positronixlab.spacemath as sm;"
        "assert torch.get_float32_matmul_precision() == before;"
        "sm.set_fast_matmul('high');"
        "assert torch.get_float32_matmul_precision() == 'high'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_bug_infer_shape_stray_self():
    x_in = (torch.randn(4, 8),)
    x_out = torch.randn(4, 16)
    bs, in_shape, out_shape = infer_shape(x_in, x_out)
    assert bs == 4 and in_shape == (8,) and out_shape == (16,)


def test_bug_is_linear_matches_identity():
    assert not is_linear(nn.Identity())


def test_bug_spow_negative_power_near_zero():
    out = spow(torch.tensor([1e-10]), -1.0)
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# space_type.py
# ---------------------------------------------------------------------------


def test_space_type_normalize_name_and_errors():
    assert SpaceType.normalize_name("cosine") == SpaceType.COSINE
    assert SpaceType.normalize_name("  COS ") == SpaceType.COSINE
    assert SpaceType.normalize_name("euclidean") == SpaceType.EUCLIDEAN
    assert SpaceType.normalize_name("L2") == SpaceType.EUCLIDEAN
    assert SpaceType.normalize_name("euclid") == SpaceType.EUCLIDEAN
    assert space_is_cosine("cosine") is True
    assert space_is_cosine("l2") is False

    for bad in ("manhattan", "cosh", "cosmic", "eucalyptus", ""):
        with pytest.raises(ValueError):
            SpaceType.normalize_name(bad)


def test_distance_pairwise_batched_3d():
    torch.manual_seed(10)
    x = torch.randn(4, 3, 5)
    y = torch.randn(4, 7, 5)
    for st in SpaceType.ALL:
        d = distance_pairwise(x, y, space_type=st)
        assert d.shape == (4, 3, 7)
        assert (d >= 0).all()
        assert torch.isfinite(d).all()


def test_space_normalize_euclidean_is_identity():
    x = torch.randn(5, 4) * 3.0
    assert torch.equal(space_normalize(x, space_type=SpaceType.EUCLIDEAN), x)
    assert torch.equal(space_sigreg_prepare(x, space_type=SpaceType.EUCLIDEAN), x)


def test_bug_distance_elementwise_euclidean_zero_floor():
    x = torch.randn(4, 6)
    d = distance_elementwise(x, x, space_type=SpaceType.EUCLIDEAN)
    assert torch.allclose(d, torch.zeros_like(d), atol=1e-6)


# ---------------------------------------------------------------------------
# reducers.py & scoring.py
# ---------------------------------------------------------------------------


def test_reducers_shapes_and_3d_linear():
    x3 = torch.randn(4, 3, 5)
    assert reduce_linear(x3).shape == (4, 5)

    # Conv1d / Conv3d work with l2, mean_abs, max
    c1 = torch.randn(4, 8, 10)
    assert reduce_conv_l2(c1).shape == (4, 8)
    assert reduce_conv_mean_abs(c1).shape == (4, 8)
    assert reduce_conv_max(c1).shape == (4, 8)

    c2 = torch.randn(4, 8, 5, 5)
    out_loc = reduce_conv_locality(c2, locality_weight=0.5, spatial_radius=3)
    assert out_loc.shape == (4, 8)
    assert torch.isfinite(out_loc).all()


def test_reduce_conv_local_topk_shapes_and_edge_cases():
    # 2D pass-through
    x2 = torch.randn(3, 6)
    assert torch.equal(reduce_conv_local_topk(x2), x2)

    # 3D (Conv1d), 4D (Conv2d), 5D (Conv3d), and tiny spatial maps (1x1, 2x2)
    for shape in [(4, 8, 10), (4, 8, 7, 7), (4, 8, 1, 1), (4, 8, 2, 2), (2, 6, 4, 5, 5)]:
        out = reduce_conv_local_topk(torch.randn(*shape), spatial_radius=3, active_q=0.75)
        assert out.shape == (shape[0], shape[1])
        assert torch.isfinite(out).all()


def test_reduce_conv_local_topk_numerosity_gamma_behavior():
    # 10x10 patches (spatial_radius=1 => 100 patches), 4 channels:
    #   ch 0 ("ball") : 2 patches at 3.0
    #   ch 1 ("grass"): 70 patches at 1.0
    #   ch 2 ("fluke"): 1 patch at 2.0
    #   ch 3 ("dead") : all 0.0
    # Disjoint patch regions so top_n=1 gives exact counts (2, 70, 1, 0) on active patches
    # and we fill remaining 27 patches with channel 3 = -1.0, channel 1 = 1.0 -> 97 grass?
    # Better: use 10x10 where ch0 wins 2 patches (3.0), ch1 wins 70 patches (1.0),
    # ch2 wins 1 patch (2.0), and ch3 is -1.0 everywhere so it never wins top_n=1.
    # For the remaining 27 patches, give ch1=1.0 -> total 97? Let's use 1x73 spatial (Conv1d)
    # so exact counts are 2 (ball), 70 (grass), 1 (fluke), 0 (dead)!
    x = torch.full((1, 4, 73), -1.0)
    x[0, 3, :] = -2.0  # dead / always beaten -> count = 0
    x[0, 0, :2] = 3.0  # ball: 2 patches @ 3.0
    x[0, 1, 2:72] = 1.0  # grass: 70 patches @ 1.0
    x[0, 2, 72:73] = 2.0  # fluke: 1 patch @ 2.0

    # gamma=0.0 -> pure conditional mean: ball=3.0, grass=1.0, fluke=2.0, dead=0.0
    r0 = reduce_conv_local_topk(x, spatial_radius=1, top_n=1, gamma=0.0)[0]
    assert torch.allclose(r0, torch.tensor([3.0, 1.0, 2.0, 0.0]), atol=1e-5)

    # gamma=0.25 (default) -> sublinear numerosity: ball > grass > fluke > dead == 0
    r_def = reduce_conv_local_topk(x, spatial_radius=1, top_n=1)[0]
    assert r_def[0].item() == pytest.approx(3.0 * (2.0**0.25), rel=1e-5)
    assert r_def[1].item() == pytest.approx(1.0 * (70.0**0.25), rel=1e-5)
    assert r_def[2].item() == pytest.approx(2.0 * (1.0**0.25), rel=1e-5)
    assert r_def[3].item() == pytest.approx(0.0, abs=1e-7)
    assert r_def[0] > r_def[1] > r_def[2] > r_def[3]

    # gamma=1.0 -> pure sum: grass=70.0 >> ball=6.0 > fluke=2.0 > dead=0.0
    r1 = reduce_conv_local_topk(x, spatial_radius=1, top_n=1, gamma=1.0)[0]
    assert torch.allclose(r1, torch.tensor([6.0, 70.0, 2.0, 0.0]), atol=1e-5)


def test_activations_to_scores_with_conv_local_topk():
    fmap = torch.randn(4, 16, 8, 8)
    scores = activations_to_scores(
        fmap,
        layer_type="conv",
        reducer="conv_local_topk",
        score_method="quantile",
        active_q=0.75,
        spatial_radius=3,
        numerosity_gamma=0.25,
    )
    assert scores.shape == (4, 16)
    assert torch.isfinite(scores).all()
    assert scores.min() >= -1.0 - 1e-5
    assert scores.max() <= 1.0 + 1e-5


def test_reducers_by_arch_matches_flat_registry():
    assert set(REDUCERS_BY_ARCH.keys()) == {"linear", "conv", "sequence"}
    flattened = {k: v for group in REDUCERS_BY_ARCH.values() for k, v in group.items()}
    assert flattened == REDUCERS
    assert "conv_local_topk" in REDUCERS_BY_ARCH["conv"]


def test_scoring_sign_preserving_and_softmax():
    x = torch.tensor([[-2.0, -1.0, 0.0, 1.0, 4.0], [-4.0, 0.0, 0.0, 2.0, 2.0]])
    s_row = score_sign_preserving_row(x)
    assert torch.allclose(s_row[0], torch.tensor([-1.0, -0.5, 0.0, 0.25, 1.0]), atol=1e-6)
    assert torch.allclose(s_row[1], torch.tensor([-1.0, 0.0, 0.0, 1.0, 1.0]), atol=1e-6)

    s_batch = score_sign_preserving_batch(x)
    assert s_batch.min().item() == pytest.approx(-1.0, abs=1e-6)
    assert s_batch.max().item() == pytest.approx(1.0, abs=1e-6)

    s_sm = score_softmax(x)
    assert torch.equal(s_sm[0], torch.tensor([-1.0, -1.0, -1.0, -1.0, 1.0]))
    assert torch.equal(s_sm[1], torch.tensor([-1.0, -1.0, -1.0, 1.0, 1.0]))


def test_score_top_k_single_unit_edge_case():
    x = torch.tensor([[2.0], [5.0]])
    s = score_top_k(x, active_q=0.8)
    assert s.shape == (2, 1)
    assert torch.isfinite(s).all()


def test_bug_score_normalize_by_threshold_all_negative_row():
    values = torch.tensor([[-10.0, -5.0, -2.0, -1.0]])
    scores = score_quantile(values, active_q=0.5)
    assert scores.min() >= -1.0 - 1e-5
    assert scores.max() <= 1.0 + 1e-5
    # Top values (-2.0, -1.0) should be >= 0 (active)
    assert (scores[0, 2:] >= 0.0).all()


# ---------------------------------------------------------------------------
# weighting.py
# ---------------------------------------------------------------------------


def test_weighting_nonzero_threshold_and_stats_frequency():
    scores = torch.tensor([[-0.5, 0.1, 0.5, 0.9]])
    w_on, w_off = weight_raw(scores, threshold=0.2)
    assert torch.allclose(w_on, torch.tensor([[0.0, 0.0, 0.3, 0.7]]))
    assert torch.allclose(w_off, torch.tensor([[0.7, 0.1, 0.0, 0.0]]))

    u_on, u_off = weight_uniform(scores, threshold=0.2)
    assert torch.equal(u_on, torch.tensor([[0.0, 0.0, 1.0, 1.0]]))
    assert torch.equal(u_off, torch.tensor([[1.0, 1.0, 0.0, 0.0]]))

    stats = torch.zeros(4, 4)
    # Before any update, frequency is 0.0 (safe clamp_min)
    assert torch.equal(stats_activation_frequency(stats), torch.zeros(4))
    stats_update_(stats, scores)
    freq = stats_activation_frequency(stats)
    assert torch.allclose(freq, torch.tensor([0.0, 1.0, 1.0, 1.0]))

    # Explicit freq override works without stats
    w_on_if, _ = weight_inv_freq(scores, freq=torch.tensor([0.1, 0.1, 0.9, 0.9]), freq_alpha=0.5)
    assert w_on_if.shape == (1, 4)
    assert (w_on_if >= 0).all()


def test_mask_cluster_membership_edge_cases():
    dev = torch.device("cpu")
    assert mask_cluster_membership(None, device=dev, dtype=torch.float32) is None
    assert mask_cluster_membership(torch.tensor([], dtype=torch.long), device=dev, dtype=torch.float32) is None
    with pytest.raises(ValueError):
        mask_cluster_membership(torch.tensor([0, 1]), num_units=5, device=dev, dtype=torch.float32)


def test_bug_mask_cluster_membership_single_nonzero_cluster_id():
    labels = torch.tensor([-1, -1, 2, 2])
    m = mask_cluster_membership(labels, num_units=4, device=torch.device("cpu"), dtype=torch.float32)
    assert m is None


# ---------------------------------------------------------------------------
# sigreg.py & losses.py
# ---------------------------------------------------------------------------


def test_sigreg_weak_and_strong_gaussian_vs_collapsed():
    torch.manual_seed(42)
    iso = torch.randn(512, 8)
    collapsed = torch.randn(512, 1).expand(512, 8) + 1e-4 * torch.randn(512, 8)

    assert sigreg_weak(iso, sketch_dim=64) < sigreg_weak(collapsed, sketch_dim=64)
    assert sigreg_strong(iso, sketch_dim=32) < sigreg_strong(collapsed, sketch_dim=32)

    # Sketching path when D > sketch_dim
    high_d = torch.randn(64, 32)
    l_sketched = sigreg(high_d, sketch_dim=8, method="weak")
    assert torch.isfinite(l_sketched) and l_sketched >= 0

    with pytest.raises(ValueError):
        sigreg(iso, method="invalid")


def test_losses_degenerate_and_small_inputs():
    x1 = torch.randn(1, 6)
    assert loss_sigreg(x1).item() == 0.0
    assert loss_batch_repulsion(x1).item() == 0.0

    centers = torch.randn(4, 2, 6)
    mixed_zero = torch.zeros(4, 2)
    assert loss_sigreg_centers(centers, mixed_zero).item() == 0.0
    assert loss_batch_repulsion(centers, mixed=mixed_zero).item() == 0.0

    # Single-layer list returns 0.0
    assert loss_layer_alignment([torch.randn(4, 6)]).item() == 0.0


def test_bug_loss_layer_alignment_empty_list():
    out = loss_layer_alignment([])
    assert out.item() == 0.0


def test_bug_loss_batch_repulsion_2d_ignores_mixed():
    pts = torch.randn(4, 6)
    mixed = torch.zeros(4)
    out = loss_batch_repulsion(pts, mixed=mixed, space_type=SpaceType.COSINE)
    assert out.item() == 0.0


# ---------------------------------------------------------------------------
# contrast.py edge cases
# ---------------------------------------------------------------------------


def test_contrast_all_inactive_or_all_active_is_finite_and_zero():
    torch.manual_seed(7)
    positions = torch.randn(8, 4, requires_grad=True)
    scope = mask_global_scope(8, positions.device, positions.dtype)
    w_on = torch.ones(4, 8)
    w_off = torch.zeros(4, 8)  # no inactive mass -> mixed == 0

    for fn in (contrast_distance_log, contrast_distance_linear, contrast_softmax_ce):
        res = fn(positions, w_on, w_off, scope, space_type=SpaceType.COSINE)
        assert torch.isfinite(res.loss)
        assert res.loss.item() == pytest.approx(0.0, abs=1e-6)
        assert res.mixed.sum().item() == 0.0


def test_bug_contrast_distance_cosine_not_scale_invariant():
    torch.manual_seed(8)
    positions = torch.randn(12, 4)
    scales = torch.linspace(0.1, 10.0, 12).unsqueeze(1)
    scaled_positions = positions * scales
    scores = torch.randn(6, 12).clamp(-1.0, 1.0)
    w_on, w_off = weight_raw(scores)
    scope = mask_global_scope(12, positions.device, positions.dtype)

    res1 = contrast_distance_log(positions, w_on, w_off, scope, space_type=SpaceType.COSINE)
    res2 = contrast_distance_log(scaled_positions, w_on, w_off, scope, space_type=SpaceType.COSINE)
    assert torch.allclose(res1.loss, res2.loss, atol=1e-5)


# ---------------------------------------------------------------------------
# types.py (layer / activation enums)
# ---------------------------------------------------------------------------


def test_layer_and_activation_types():
    from positronixlab.spacemath.spacemath import ActivationType as ShimActivationType

    assert ShimActivationType is ActivationType
    assert LayerType.get_layer_type(nn.Linear(4, 4)) == LayerType.LINEAR
    assert LayerType.get_layer_type(nn.Conv2d(3, 4, 3)) == LayerType.CONV
    assert LayerType.get_layer_type(nn.ReLU()) == "unknown"

    assert ActivationType.get_activation_type(nn.ReLU()) == ActivationType.RELU
    assert ActivationType.get_activation_type(nn.LeakyReLU()) == ActivationType.LEAKY_RELU
    assert ActivationType.get_activation_type(nn.Sigmoid()) == ActivationType.LOGISTIC
    assert ActivationType.get_activation_type(nn.Softmax(dim=1)) == ActivationType.SOFTMAX
    assert ActivationType.get_activation_type(nn.Tanh()) == "unknown"

    assert isinstance(ActivationType.get_function(ActivationType.RELU), nn.ReLU)
    assert isinstance(ActivationType.get_function(ActivationType.SOFTMAX), nn.Softmax)
    with pytest.raises(ValueError):
        ActivationType.get_function("gelu")


# Retired v1 SpaceMath (kept for the record, imported by full path)


def test_legacy_spacemath_distance_and_linear_scoring():
    torch.manual_seed(9)
    x = torch.randn(4, 6)
    y = torch.randn(5, 6)

    d_cos_pw = SpaceMath.distance(x, y, distance_type="cosine", pairwise=True)
    assert d_cos_pw.shape == (4, 5)
    d_cos_el = SpaceMath.distance(x, x, distance_type="cosine", pairwise=False)
    assert d_cos_el.shape == (4,)
    assert torch.allclose(d_cos_el, torch.zeros(4), atol=1e-5)

    d_euc_pw = SpaceMath.distance(x, y, distance_type="euclidean", pairwise=True)
    assert d_euc_pw.shape == (4, 5)
    d_euc_el = SpaceMath.distance(x, x, distance_type="euclidean", pairwise=False)
    assert d_euc_el.shape == (4,)

    # Positive linear activations work with SpaceMath.activations_to_scores
    act = torch.relu(torch.randn(8, 16)) + 0.1
    scores = SpaceMath.activations_to_scores(act, layer_type=LayerType.LINEAR, x_quantile=0.75)
    assert scores.shape == (8, 16)
    assert scores.min() >= -1.0 - 1e-5 and scores.max() <= 1.0 + 1e-5

    # Softmax branch
    sm_scores = SpaceMath.activations_to_scores(act, layer_type=LayerType.LINEAR, activation_fn=nn.Softmax(dim=1))
    assert set(sm_scores.unique().tolist()).issubset({-1.0, 1.0})

    # count_active helper
    on, off = SpaceMath.split_active_group(scores)
    assert SpaceMath.count_active(on, off) is True


def test_bug_legacy_spacemath_conv_activations_to_scores():
    fmap = torch.randn(4, 8, 5, 5)
    scores = SpaceMath.activations_to_scores(fmap, layer_type=LayerType.CONV, x_quantile=0.75)
    assert scores.shape == (4, 8)


def test_bug_legacy_spacemath_get_quantile_k_kernels_mismatch():
    torch.manual_seed(11)
    fmap = torch.randn(3, 10, 5, 5)
    _, full_scores = SpaceMath.rank_kernels_by_activation_per_sample(fmap)
    top_idx, top_scores = SpaceMath.get_quantile_k_kernels_per_sample(fmap, quantile=0.7)
    # Every non-zero returned score must match full_scores at the returned kernel index
    for b in range(3):
        gathered = full_scores[b, top_idx[b]]
        assert torch.allclose(gathered, top_scores[b], atol=1e-5)


def test_bug_legacy_spacemath_euclidean_squeeze():
    x = torch.randn(1, 6)
    y = torch.randn(5, 6)
    d = SpaceMath.distance(x, y, distance_type="euclidean", pairwise=True)
    assert d.shape == (1, 5)


def test_quantile_higher_matches_torch_quantile_exactly():
    from positronixlab.spacemath.scoring import _quantile_higher

    torch.manual_seed(0)
    for dtype in (torch.float32, torch.float64):
        for n in (1, 2, 3, 10, 255, 256, 257, 1000):
            for q in (0.0, 0.3, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0):
                v = torch.randn(5, n, dtype=dtype)
                v[1] = v[1].relu()
                v[2] = v[2].round()
                ref = torch.quantile(v, q, interpolation="higher", dim=1, keepdim=True)
                assert torch.equal(_quantile_higher(v, q), ref), (dtype, n, q)
    v = torch.randn(3, 8)
    v[1, 2] = float("nan")
    out = _quantile_higher(v, 0.8)
    assert torch.isnan(out[1]).all() and torch.isfinite(out[[0, 2]]).all()


def test_loss_batch_repulsion_masked_matches_boolean_indexing():
    from positronixlab.spacemath.losses import _apply_repulsion_mode

    torch.manual_seed(1)
    for shape in ((4, 3, 8), (16, 8)):
        c = torch.randn(*shape, dtype=torch.float64)
        for p_active in (0.0, 0.1, 0.5, 1.0):
            m = (torch.rand(shape[:-1]) < p_active).double()
            for space in ("cosine", "euclidean"):
                for mode in ("linear", "log", "exp"):
                    pts = c[m > 0]
                    if pts.shape[0] <= 1:
                        ref = torch.zeros((), dtype=c.dtype)
                    else:
                        ref = _apply_repulsion_mode(distance_pairwise(pts, pts, space_type=space), mode).mean()
                    out = loss_batch_repulsion(c, m, space_type=space, repulsion_mode=mode)
                    assert torch.allclose(out, ref, atol=1e-12)
    single = torch.zeros(4, 3)
    single[0, 0] = 1.0
    c = torch.randn(4, 3, 8, requires_grad=True)
    out = loss_batch_repulsion(c, single)
    out.backward()
    assert out.item() == 0.0 and c.grad is not None and torch.isfinite(c.grad).all()


def test_reduce_conv_locality_pools_magnitude_and_supports_conv3d():
    x = torch.zeros(1, 2, 5, 5)
    x[0, 0, 2, 2] = 3.0
    x[0, 1, 2, 2] = -3.0  # strongly inhibited peak counts like a firing one (sign-blind)
    out = reduce_conv_locality(x, locality_weight=1.0, spatial_radius=3)
    assert torch.allclose(out[0, 0], out[0, 1])
    out3d = reduce_conv_locality(torch.randn(2, 4, 3, 5, 5), spatial_radius=3)
    assert out3d.shape == (2, 4) and torch.isfinite(out3d).all()
