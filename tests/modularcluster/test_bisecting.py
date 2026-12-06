import numpy as np
import pytest
import torch
from scipy import stats
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from positronixlab.modularcluster import (
    ModularClusterBisecting,
    ModularClusterKmeans,
    anderson_darling_normal,
)


def _blobs(n=400, k=5, d=8, std=0.8, seed=0):
    out = make_blobs(n_samples=n, centers=k, n_features=d, cluster_std=std, center_box=(-10, 10), random_state=seed)
    return torch.tensor(np.asarray(out[0]), dtype=torch.float32), np.asarray(out[1])


def test_anderson_darling_matches_scipy_statistic():
    x = np.random.default_rng(0).normal(size=300)
    a_star, p = anderson_darling_normal(x)
    a2 = float(stats.anderson(x, "norm", method="interpolate").statistic)  # pyright: ignore[reportAttributeAccessIssue]
    assert a_star == pytest.approx(a2 * (1 + 0.75 / 300 + 2.25 / 300**2), rel=1e-6)
    assert p > 0.05
    bimodal = np.concatenate([np.full(50, -1.0), np.full(50, 1.0)]) + 0.1 * np.random.default_rng(1).normal(size=100)
    assert anderson_darling_normal(bimodal)[1] < 1e-4
    assert anderson_darling_normal(np.ones(10)) == (0.0, 1.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gmeans_recovers_planted_clusters(seed):
    x, y = _blobs(seed=seed)
    c = ModularClusterBisecting(metric="euclidean", seed=seed)
    labels = c.fit_predict(x)
    assert c.best_k == 5
    assert adjusted_rand_score(y, labels.numpy()) > 0.95
    assert c.best_score is not None and c.best_score > 0.5


def test_single_gaussian_does_not_split():
    x = torch.randn(800, 16, generator=torch.Generator().manual_seed(0))
    c = ModularClusterBisecting(metric="euclidean")
    labels = c.fit_predict(x)
    assert c.best_k == 1 and c.best_score == -1.0
    assert labels.unique().tolist() == [0]
    assert c.tree[0].split_tried and not c.tree[0].split_accepted


def test_cosine_clusters_by_direction():
    g = torch.Generator().manual_seed(0)
    dirs = torch.nn.functional.normalize(torch.randn(4, 16, generator=g), dim=1)
    x = torch.cat([dd + 0.1 * torch.randn(60, 16, generator=g) for dd in dirs])
    y = np.repeat(np.arange(4), 60)
    x = x * torch.rand(240, 1, generator=g).add(0.5) * 3  # norms must not matter
    c = ModularClusterBisecting(metric="cosine")
    labels = c.fit_predict(x)
    assert c.best_k == 4
    assert adjusted_rand_score(y, labels.numpy()) > 0.95
    assert c.centroids is not None
    assert torch.allclose(c.centroids.norm(dim=1), torch.ones(4), atol=1e-5)
    assert torch.equal(c.predict(x), labels)


def test_deterministic_given_seed():
    x, _ = _blobs(n=300, k=6, std=1.5, seed=3)
    a = ModularClusterBisecting(metric="euclidean", seed=7).fit_predict(x)
    b = ModularClusterBisecting(metric="euclidean", seed=7).fit_predict(x)
    assert torch.equal(a, b)


def test_interface_parity_with_kmeans():
    x, _ = _blobs(n=200, k=4, seed=4)
    km = ModularClusterKmeans(metric="cosine").fit(x)
    bi = ModularClusterBisecting(metric="cosine").fit(x)
    for attr in ("labels", "centroids", "best_k", "best_score", "silhouette_scores"):
        assert getattr(km, attr) is not None and getattr(bi, attr) is not None, attr
    assert bi.labels is not None and bi.centroids is not None and bi.best_k is not None
    assert bi.labels.shape == (200,) and bi.labels.dtype == torch.long
    assert bi.centroids.shape == (bi.best_k, 8)
    assert set(bi.silhouette_scores) == {bi.best_k}
    assert bi.labels.min() >= 0 and len(bi.labels.unique()) == bi.best_k  # no noise label
    bi.print_stats()
    with pytest.raises(ValueError):
        ModularClusterBisecting().fit(torch.randn(1, 4))


def test_hierarchy_is_consistent():
    # Two far groups, each made of three closer blobs: the tree must nest them.
    x1, _ = _blobs(n=240, k=3, std=0.5, seed=5)
    x2, _ = _blobs(n=240, k=3, std=0.5, seed=6)
    x = torch.cat([x1, x2 + 100.0])
    c = ModularClusterBisecting(metric="euclidean")
    labels = c.fit_predict(x)
    assert c.best_k == 6
    tree = c.tree
    assert tree[0].parent is None and tree[0].depth == 0 and tree[0].size == 480
    for node in tree:
        if node.children:
            kids = [tree[i] for i in node.children]
            assert len(kids) == 2 and all(k.parent == node.node_id and k.depth == node.depth + 1 for k in kids)
            merged = torch.sort(torch.cat([k.indices for k in kids])).values
            assert torch.equal(merged, torch.sort(node.indices).values)
    assert sorted(c.leaf_ids) == sorted(n.node_id for n in tree if n.is_leaf)
    # The top split separates the two far groups.
    top = c.labels_at_depth(1)
    assert adjusted_rand_score(np.repeat([0, 1], 240), top.numpy()) == 1.0
    assert c.labels_at_depth(0).unique().tolist() == [0]
    assert torch.equal(c.labels_at_depth(c.max_depth), labels)
    # Each level refines the previous one.
    for d in range(c.max_depth):
        coarse, fine = c.labels_at_depth(d), c.labels_at_depth(d + 1)
        for f in fine.unique():
            assert len(coarse[fine == f].unique()) == 1
    assert c.ancestors(c.leaf_ids[0])[-1] == 0


def test_min_cluster_size_and_k_max():
    x, _ = _blobs(n=400, k=8, std=0.5, seed=8)
    c = ModularClusterBisecting(metric="euclidean", k_max=3).fit(x)
    assert c.best_k == 3
    c = ModularClusterBisecting(metric="euclidean", min_cluster_size=150).fit(x)
    assert c.labels is not None and int(torch.bincount(c.labels).min()) >= 150


def test_silhouette_criterion():
    x, y = _blobs(n=400, k=5, seed=0)
    c = ModularClusterBisecting(metric="euclidean", split_criterion="silhouette")
    labels = c.fit_predict(x)
    assert c.best_k is not None and 3 <= c.best_k <= 6
    assert adjusted_rand_score(y, labels.numpy()) > 0.7
    single = torch.randn(400, 8, generator=torch.Generator().manual_seed(1))
    assert ModularClusterBisecting(metric="euclidean", split_criterion="silhouette").fit(single).best_k == 1
