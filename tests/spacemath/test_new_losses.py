import math

import pytest
import torch
import torch.nn.functional as F

from positronixlab.spacemath import (
    CONTRASTS,
    LOSSES,
    coactivation_matrix,
    contrast_spectral,
    contrast_xclr,
    loss_sigreg,
    loss_sigreg_clusters,
    loss_uniformity,
    loss_uniformity_centers,
    mask_cluster_membership,
    mask_global_scope,
    sigreg,
    sigreg_sphere,
    spectral_contrastive_loss_dense,
    spectral_embedding,
    uniformity,
    uniformity_gaussian,
    uniformity_mmd,
    wasserstein_uniformity,
    zonal_kernel,
    zonal_kernel_coefficients,
)
from positronixlab.spacemath.sigreg import _EP_T_KNOTS, _EP_T_MAX, _sphere_projection_cf


def _uniform_sphere(n, d, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, d, generator=g, dtype=dtype), dim=1)


def _clustered(n, d, k=4, spread=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(k, d, generator=g)
    idx = torch.randint(0, k, (n,), generator=g)
    return centers[idx] + spread * torch.randn(n, d, generator=g)


def _block_coactivation(n_blocks=3, per_block=4, bs=60, seed=0):
    """w_on where every sample activates exactly one block of units."""
    g = torch.Generator().manual_seed(seed)
    U = n_blocks * per_block
    blocks = torch.arange(U) // per_block
    which = torch.randint(0, n_blocks, (bs,), generator=g)
    w_on = (blocks.unsqueeze(0) == which.unsqueeze(1)).float()
    return w_on, 1.0 - w_on, blocks


# ---------------------------------------------------------------- registries


def test_new_entries_registered():
    assert {"spectral", "xclr"} <= set(CONTRASTS)
    assert {"uniformity", "uniformity_centers", "sigreg_clusters"} <= set(LOSSES)


# ---------------------------------------------------------------- SUSReg


@pytest.mark.parametrize("d", [2, 3, 6, 16])
def test_sphere_projection_cf_matches_monte_carlo(d):
    x = _uniform_sphere(200_000, d, seed=1, dtype=torch.float64)[:, 0] * math.sqrt(d)
    t = torch.linspace(-_EP_T_MAX, _EP_T_MAX, _EP_T_KNOTS, dtype=torch.float64)
    mc = torch.cos(t[:, None] * x[None]).mean(1)
    cf = torch.tensor(_sphere_projection_cf(d), dtype=torch.float64)
    assert (mc - cf).abs().max() < 0.01


def _susreg_null_mean(d):
    t = torch.linspace(-_EP_T_MAX, _EP_T_MAX, _EP_T_KNOTS, dtype=torch.float64)
    phi = torch.tensor(_sphere_projection_cf(d), dtype=torch.float64)
    return float(torch.trapz((1 - phi**2) * torch.exp(-0.5 * t**2), t))


def test_susreg_uniform_low_and_flat_clustered_high_and_growing():
    torch.manual_seed(0)
    d = 8
    null = _susreg_null_mean(d)
    sizes = (256, 1024, 4096)
    # The statistic is chi-square-like under the null: average a few independent samples
    uni = [sum(float(sigreg_sphere(_uniform_sphere(n, d, seed=n + r), 512)) for r in range(8)) / 8 for n in sizes]
    clu = [float(sigreg_sphere(_clustered(n, d, seed=n), 512)) for n in sizes]
    # Null (uniform) value stays O(1) around the analytic expectation, independent of N
    for v in uni:
        assert 0.5 * null < v < 2.0 * null
    # Non-uniform rows are penalised and the statistic grows with N
    for u, c in zip(uni, clu, strict=True):
        assert c > 10 * u
    assert clu[-1] > 4 * clu[0]


def test_susreg_is_scale_invariant_and_dispatchable():
    x = _clustered(128, 6)
    torch.manual_seed(3)
    a = sigreg_sphere(x, 32)
    torch.manual_seed(3)
    b = sigreg(5.0 * x, sketch_dim=32, method="sphere")
    assert torch.allclose(a, b, rtol=1e-4, atol=1e-5)
    for space in ("cosine", "euclidean"):
        assert torch.isfinite(loss_sigreg(x, space_type=space, method="sphere"))


def test_susreg_gradients_finite():
    x = torch.randn(64, 6, requires_grad=True)
    sigreg_sphere(x, 64).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


# ---------------------------------------------------------------- kernel uniformity


@pytest.mark.parametrize("d", [2, 3, 8])
@pytest.mark.parametrize("kernel", ["heat", "bandlimited"])
def test_zonal_kernel_normalisation(kernel, d):
    coeffs = zonal_kernel_coefficients(kernel, d)
    one = zonal_kernel(torch.ones(1, dtype=torch.float64), coeffs, d)
    assert float(one) == pytest.approx(1.0, abs=1e-9)
    # C_bias = E_{x,y ~ Unif}[phi(x^T y)] = a_0
    x = _uniform_sphere(100_000, d, seed=2, dtype=torch.float64)
    c = x[:, 0]
    assert float(zonal_kernel(c, coeffs, d).mean()) == pytest.approx(coeffs[0], abs=0.01)
    # Positive-definite: all coefficients >= 0
    assert min(coeffs) >= 0.0


@pytest.mark.parametrize("kernel", ["gaussian", "heat", "bandlimited"])
def test_uniformity_spread_lower_than_collapsed(kernel):
    d = 8
    spread = _uniform_sphere(512, d)
    collapsed = _clustered(512, d, k=1, spread=0.05)
    two_blobs = _clustered(512, d, k=2, spread=0.05)
    u_s, u_c, u_b = (float(uniformity(x, kernel=kernel)) for x in (spread, collapsed, two_blobs))
    assert u_s < u_b < u_c


def test_uniformity_values_and_ranges():
    d = 8
    x = _uniform_sphere(2048, d)
    assert float(uniformity_mmd(x, "heat")) < 0.01
    assert float(uniformity_mmd(x, "bandlimited", degree=3)) < 0.01
    collapsed = torch.ones(64, d)
    assert float(uniformity_mmd(collapsed, "heat")) == pytest.approx(1.0, abs=1e-4)
    assert float(uniformity_gaussian(collapsed, t=2.0)) == pytest.approx(0.0, abs=1e-4)
    # Wang-Isola is translation of exp(-t * 2(1 - c)) by a constant; heat t is in units of 1/d
    assert float(uniformity(x, "heat", t=1.0)) != pytest.approx(float(uniformity(x, "heat", t=10.0)))


@pytest.mark.parametrize("kernel", ["gaussian", "heat", "bandlimited"])
def test_uniformity_gradients_and_centers(kernel):
    x = torch.randn(40, 5, requires_grad=True)
    loss = loss_uniformity(x, kernel=kernel)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    centers = torch.randn(6, 3, 5)
    mixed = torch.zeros(6, 3)
    mixed[:, 0] = 1.0
    assert torch.isfinite(loss_uniformity_centers(centers, mixed, kernel=kernel))
    assert float(loss_uniformity_centers(centers, torch.zeros(6, 3), kernel=kernel)) == 0.0


def test_uniformity_unknown_kernel_raises():
    with pytest.raises(ValueError):
        uniformity(torch.randn(4, 3), kernel="nope")


# ---------------------------------------------------------------- spectral


@pytest.mark.parametrize("space", ["euclidean", "cosine"])
def test_spectral_contrast_matches_dense_reference_global(space):
    torch.manual_seed(0)
    U, D = 10, 4
    pos = torch.randn(U, D)
    w_on = torch.rand(7, U)
    res = contrast_spectral(pos, w_on, 1 - w_on, mask_global_scope(U, pos.device, pos.dtype), space_type=space)
    f = F.normalize(pos, dim=1) if space == "cosine" else pos
    ref = spectral_contrastive_loss_dense(f, w_on.T @ w_on)
    assert torch.allclose(res.loss, ref, atol=1e-4)
    assert res.centers_on.shape == (7, 1, D)


def test_spectral_contrast_cluster_scope_restricts_to_within_pairs():
    torch.manual_seed(1)
    U, D = 12, 3
    pos = torch.randn(U, D)
    w_on = torch.rand(9, U)
    labels = torch.arange(U) % 3
    M = mask_cluster_membership(labels, U, device=pos.device, dtype=pos.dtype)
    assert M is not None
    res = contrast_spectral(pos, w_on, 1 - w_on, M, space_type="euclidean")
    refs = []
    for k in range(3):
        idx = labels == k
        refs.append(spectral_contrastive_loss_dense(pos[idx], w_on[:, idx].T @ w_on[:, idx]))
    assert torch.allclose(res.loss, torch.stack(refs).mean(), atol=1e-4)


def test_spectral_closed_form_is_minimiser_and_separates_blocks():
    w_on, w_off, blocks = _block_coactivation()
    U, D = w_on.shape[1], 3
    A = coactivation_matrix(w_on)
    F_star = spectral_embedding(A, D)

    # Closed form attains -sum of top-D squared eigenvalues of D^{-1/2} A D^{-1/2} (Eckart-Young)
    deg = A.sum(1)
    A_bar = A / torch.sqrt(deg[:, None] * deg[None, :])
    top = torch.linalg.eigvalsh(A_bar.double()).flip(0)[:D]
    closed = spectral_contrastive_loss_dense(F_star, A)
    assert float(closed) == pytest.approx(-float(top.pow(2).sum()), abs=1e-4)

    # Gradient descent on the contrast reaches the same optimum
    torch.manual_seed(0)
    pos = (0.1 * torch.randn(U, D)).requires_grad_(True)
    opt = torch.optim.Adam([pos], lr=0.05)
    scope = mask_global_scope(U, pos.device, pos.dtype)
    for _ in range(600):
        opt.zero_grad()
        res = contrast_spectral(pos, w_on, w_off, scope, space_type="euclidean")
        res.loss.backward()
        opt.step()
    final = contrast_spectral(pos.detach(), w_on, w_off, scope, space_type="euclidean").loss
    assert float(final) == pytest.approx(float(closed), abs=1e-3)

    # Both embeddings separate the blocks: within-block distance << between-block distance
    for emb in (F_star, pos.detach()):
        dist = torch.cdist(emb, emb)
        same = blocks[:, None] == blocks[None, :]
        assert dist[same].max() < 0.1 * dist[~same].min()


def test_spectral_embedding_options_and_isolated_units():
    w_on, _, _ = _block_coactivation()
    w_on = torch.cat([w_on, torch.zeros(w_on.shape[0], 2)], dim=1)  # 2 never-active units
    A = coactivation_matrix(w_on)
    for scale in ("minimizer", "eigvec", "rownorm"):
        emb = spectral_embedding(A, 3, scale=scale, drop_trivial=True)
        assert emb.shape == (14, 3)
        assert torch.isfinite(emb).all()
        assert emb[-2:].abs().max() == 0.0
    assert spectral_embedding(torch.eye(2), 5).shape == (2, 5)


def test_spectral_gradients_finite_both_geometries():
    w_on, w_off, blocks = _block_coactivation()
    U = w_on.shape[1]
    M = mask_cluster_membership(blocks, U, device=torch.device("cpu"), dtype=torch.float32)
    assert M is not None
    for space in ("cosine", "euclidean"):
        for scope in (mask_global_scope(U, torch.device("cpu"), torch.float32), M):
            pos = torch.randn(U, 4, requires_grad=True)
            contrast_spectral(pos, w_on, w_off, scope, space_type=space).loss.backward()
            assert pos.grad is not None and torch.isfinite(pos.grad).all()


# ---------------------------------------------------------------- X-CLR


def test_xclr_prefers_embedding_matching_target_graph():
    w_on, w_off, blocks = _block_coactivation()
    U = w_on.shape[1]
    scope = mask_global_scope(U, torch.device("cpu"), torch.float32)
    torch.manual_seed(0)
    block_dirs = F.normalize(torch.randn(3, 6), dim=1)
    matching = block_dirs[blocks] + 0.01 * torch.randn(U, 6)
    shuffled = matching[torch.randperm(U)]
    random = torch.randn(U, 6)
    for space in ("cosine", "euclidean"):
        l_match = float(contrast_xclr(matching, w_on, w_off, scope, space_type=space, tau=0.1).loss)
        l_shuf = float(contrast_xclr(shuffled, w_on, w_off, scope, space_type=space, tau=0.1).loss)
        l_rand = float(contrast_xclr(random, w_on, w_off, scope, space_type=space, tau=0.1).loss)
        assert l_match < l_shuf
        assert l_match < l_rand


def test_xclr_matches_dense_reference_and_cluster_scope():
    torch.manual_seed(2)
    U, D, tau = 9, 4, 0.2
    pos = torch.randn(U, D)
    w_on = torch.rand(5, U)
    res = contrast_xclr(pos, w_on, 1 - w_on, mask_global_scope(U, pos.device, pos.dtype), tau=tau)

    def ref(p, w):
        z = F.normalize(p, dim=1)
        A = (w.T @ w).fill_diagonal_(0)
        q = A / A.sum(1, keepdim=True)
        logits = (z @ z.T / tau).fill_diagonal_(float("-inf"))
        logp = torch.log_softmax(logits, dim=1).masked_fill(torch.eye(len(p), dtype=torch.bool), 0.0)
        return -(q * logp).sum(1).mean()

    assert torch.allclose(res.loss, ref(pos, w_on), atol=1e-4)

    labels = torch.tensor([0, 0, 0, 1, 1, 1, 1, -1, 1])
    M = mask_cluster_membership(labels, U, device=pos.device, dtype=pos.dtype)
    assert M is not None
    res_c = contrast_xclr(pos, w_on, 1 - w_on, M, tau=tau)
    expected = torch.stack([ref(pos[labels == k], w_on[:, labels == k]) for k in (0, 1)]).mean()
    assert torch.allclose(res_c.loss, expected, atol=1e-4)


def test_xclr_gradients_finite():
    w_on, w_off, _ = _block_coactivation()
    for space in ("cosine", "euclidean"):
        pos = torch.randn(w_on.shape[1], 4, requires_grad=True)
        scope = mask_global_scope(w_on.shape[1], pos.device, pos.dtype)
        contrast_xclr(pos, w_on, w_off, scope, space_type=space, tau=0.1).loss.backward()
        assert pos.grad is not None and torch.isfinite(pos.grad).all()


# ---------------------------------------------------------------- two-scope SIGReg


@pytest.mark.parametrize("method", ["weak", "strong", "sphere"])
@pytest.mark.parametrize("space", ["cosine", "euclidean"])
def test_sigreg_clusters_noise_and_tiny_clusters(method, space):
    torch.manual_seed(0)
    pos = torch.randn(60, 6, requires_grad=True)
    labels = torch.full((60,), -1, dtype=torch.long)
    labels[:20] = 0
    labels[20:45] = 1
    labels[45:48] = 2  # tiny cluster: between term only
    loss = loss_sigreg_clusters(pos, labels, space_type=space, method=method, min_cluster_size=8)
    assert torch.isfinite(loss)
    loss.backward()
    assert pos.grad is not None and torch.isfinite(pos.grad).all()
    assert pos.grad[48:].abs().max() == 0.0  # noise units are ignored


def test_sigreg_clusters_fallbacks():
    pos = torch.randn(30, 4)
    torch.manual_seed(5)
    all_noise = loss_sigreg_clusters(pos, torch.full((30,), -1), method="weak")
    torch.manual_seed(5)
    plain = loss_sigreg(pos, method="weak")
    assert torch.allclose(all_noise, plain)
    # One small cluster: neither term applies -> fallback, still finite
    labels = torch.full((30,), -1)
    labels[:3] = 0
    assert torch.isfinite(loss_sigreg_clusters(pos, labels, min_cluster_size=8))
    # One big cluster: within term only
    labels[:20] = 0
    assert torch.isfinite(loss_sigreg_clusters(pos, labels, min_cluster_size=8))
    assert torch.isfinite(loss_sigreg_clusters(pos, None))


def test_sigreg_clusters_within_term_is_scale_free():
    torch.manual_seed(0)
    labels = torch.arange(80) % 2
    centers = torch.tensor([[3.0, 0, 0, 0], [-3.0, 0, 0, 0]])
    noise = torch.randn(80, 4)
    for k in (0, 1):  # zero-mean noise per cluster -> identical centroids
        noise[labels == k] -= noise[labels == k].mean(0)
    tight = centers[labels] + 0.01 * noise
    loose = centers[labels] + 1.0 * noise
    a = loss_sigreg_clusters(tight, labels, space_type="euclidean", method="weak", min_cluster_size=8)
    b = loss_sigreg_clusters(loose, labels, space_type="euclidean", method="weak", min_cluster_size=8)
    assert float(a) == pytest.approx(float(b), rel=1e-3)


# ---------------------------------------------------------------- Wasserstein diagnostic


def test_wasserstein_uniformity_uniform_vs_collapsed():
    x = torch.randn(50_000, 16)
    assert float(wasserstein_uniformity(x)) < 0.03
    collapsed = torch.ones(500, 16) + 1e-4 * torch.randn(500, 16)
    assert float(wasserstein_uniformity(collapsed)) == pytest.approx(math.sqrt(2.0), abs=1e-3)
    blobs = _clustered(5000, 16, k=3)
    assert 0.3 < float(wasserstein_uniformity(blobs)) < math.sqrt(2.0)
    # Dimensional collapse (points on a great circle) is detected
    circle = torch.cat([torch.randn(5000, 2), torch.zeros(5000, 14)], dim=1)
    assert float(wasserstein_uniformity(circle)) > 0.5
