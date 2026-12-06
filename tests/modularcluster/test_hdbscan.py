import numpy as np
import pytest
import torch
from sklearn.datasets import make_blobs

from positronixlab.modularcluster import ModularClusterHDBSCAN, ModularClusterKmeans, default_min_cluster_size


def _blobs_with_noise(n=300, d=8, seed=0):
    x, y = make_blobs(n_samples=n, centers=4, n_features=d, cluster_std=0.6, random_state=seed)
    rng = np.random.default_rng(seed)
    noise = rng.uniform(x.min() * 1.5, x.max() * 1.5, size=(n // 10, d))
    return torch.tensor(np.vstack([x, noise]), dtype=torch.float32), y


def test_default_min_cluster_size_is_relative():
    assert default_min_cluster_size(64) == 2
    assert default_min_cluster_size(1000) == 20


@pytest.mark.parametrize("backend", ["sklearn", "hdbscan"])
def test_finds_blobs_and_marks_noise(backend):
    x, _ = _blobs_with_noise()
    c = ModularClusterHDBSCAN(metric="euclidean", backend=backend)
    labels = c.fit_predict(x)
    assert c.best_k == 4
    assert labels.min().item() == -1
    assert 0.0 < c.noise_fraction < 0.3
    assert c.centroids is not None and c.centroids.shape == (4, 8)
    assert c.best_score is not None and c.best_score > 0.5


def test_backends_agree():
    x, _ = _blobs_with_noise(seed=1)
    from sklearn.metrics import adjusted_rand_score

    a = ModularClusterHDBSCAN(metric="euclidean", backend="sklearn").fit_predict(x)
    b = ModularClusterHDBSCAN(metric="euclidean", backend="hdbscan").fit_predict(x)
    # Same partition and same noise points; cluster ids may be numbered differently.
    assert adjusted_rand_score(a.numpy(), b.numpy()) > 0.99
    assert ((a < 0) == (b < 0)).float().mean() > 0.99


def test_cosine_clusters_by_direction():
    # Three directions with very different norms: cosine must group by direction only.
    torch.manual_seed(0)
    dirs = torch.nn.functional.normalize(torch.randn(3, 16), dim=1)
    x = torch.cat([d + 0.15 * torch.randn(40, 16) for d in dirs]) * torch.rand(120, 1).add(0.5) * 3
    c = ModularClusterHDBSCAN(metric="cosine")
    c.fit(x)
    assert c.best_k == 3
    assert torch.allclose(c.centroids.norm(dim=1), torch.ones(3), atol=1e-5)


def test_all_noise_falls_back_to_one_cluster():
    x = torch.randn(5, 4)
    c = ModularClusterHDBSCAN(min_cluster_size=10)
    labels = c.fit_predict(x)
    assert c.fallback_single_cluster and c.best_k == 1
    assert labels.tolist() == [0] * 5


def test_interface_matches_kmeans():
    for attr in ("fit", "fit_predict", "predict", "labels", "centroids", "best_k", "best_score", "silhouette_scores"):
        assert hasattr(ModularClusterHDBSCAN(), attr) and hasattr(ModularClusterKmeans(), attr)


def _directions(n, k, d=16, spread=0.15, seed=0):
    g = torch.Generator().manual_seed(seed)
    dirs = torch.nn.functional.normalize(torch.randn(k, d, generator=g), dim=1)
    n_noise = n // 10
    per = (n - n_noise) // k
    x = torch.cat([dd + spread * torch.randn(per, d, generator=g) for dd in dirs] + [torch.randn(n - per * k, d, generator=g)])
    y = torch.cat([torch.arange(k).repeat_interleave(per), torch.full((n - per * k,), -1)])
    return x * (torch.rand(len(x), 1, generator=g) + 0.5) * 3, y.numpy()


def test_search_beats_fixed_default_on_wide_layers():
    from sklearn.metrics import adjusted_rand_score

    x, y = _directions(800, 16)
    m = y >= 0
    searched = ModularClusterHDBSCAN(metric="cosine")
    fixed = ModularClusterHDBSCAN(metric="cosine", search=False)
    a_s = adjusted_rand_score(y[m], searched.fit_predict(x).numpy()[m])
    a_f = adjusted_rand_score(y[m], fixed.fit_predict(x).numpy()[m])
    assert a_s > 0.85 and a_s > a_f
    assert len(searched.search_results) > 1 and len(fixed.search_results) == 1
    assert searched.noise_fraction < 0.2


def test_explicit_setting_disables_search():
    c = ModularClusterHDBSCAN(min_samples=3)
    assert c.search is False
    c.fit(torch.randn(50, 4))
    assert len(c.search_results) == 1 and c.resolved_min_samples == 3
