"""HDBSCAN clusterer with the same interface as ``ModularClusterKmeans``.

Density-based: no K search, and points in no dense region get the noise label -1
(``positronixlab.modularcluster.labels.NOISE_LABEL``). For the Artificial Atlas these are the
dead or unassigned units: they belong to no cluster and are never in a mask.

Density settings are searched, as k-means searches K: HDBSCAN is deterministic, so repeated
initialisations change nothing, but its result depends on ``min_cluster_size`` and
``min_samples``. Candidates are relative to the layer (``min_cluster_size`` = 1%, 2%, 4% of the
points, at least 2; ``min_samples`` in {1, 2, 3, 5, 8, min_cluster_size}) and the winner
maximises the silhouette over **all** points, with each noise point a singleton (s = 0, as
defined by Rousseeuw 1987), i.e. silhouette of the clustered points x their share. Silhouette
on clustered points alone would reward calling hard points noise. Settings within
``search_tolerance`` of the best score count as ties, resolved towards the most conservative
setting (default first, then larger clusters, then less noise). Passing ``min_cluster_size``
or ``min_samples`` explicitly (or ``search=False``) fits one setting instead; the fixed default
is ``min_cluster_size = max(2, round(0.02 * n))``, ``min_samples = min_cluster_size``.

Limit (synthetic benchmark, attempts log 2026-12-06): with well-separated clusters the search
brings HDBSCAN close to k-means; with overlapping clusters no setting helps (no density gaps),
and 30-50% of the points end up as noise.

``min_samples`` follows Campello et al. (2013) and scikit-learn: the point itself counts.
The ``hdbscan`` package uses the same convention (checked empirically, 2026-12-06); other
backends must be checked the same way before they are added.

Cosine geometry is clustered as Euclidean distance on L2-normalised positions, which is a
monotone function of cosine distance (||a - b||^2 = 2 (1 - cos(a, b)) for unit vectors).
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import silhouette_score

from positronixlab.modularcluster.labels import NOISE_LABEL

logger = logging.getLogger(__name__)


HdbscanBackend = Literal["sklearn", "hdbscan"]
HDBSCAN_BACKENDS: tuple[HdbscanBackend, ...] = ("sklearn", "hdbscan")


def default_min_cluster_size(n: int, fraction: float = 0.02) -> int:
    """Space-relative default: 2% of the points, at least 2."""
    return max(2, int(round(fraction * n)))


class ModularClusterHDBSCAN:
    """HDBSCAN with the ``ModularClusterKmeans`` interface (``fit_predict``, ``labels``, ...).

    After ``fit``: ``labels`` (n,) with -1 for noise, ``best_k`` = number of clusters,
    ``best_score`` = silhouette over clustered points (-1.0 when undefined), ``centroids``
    (K, d) mean position per cluster (normalised for cosine), ``noise_fraction``.
    If no cluster is found (all noise, or too few points), every point is put in one
    cluster and ``fallback_single_cluster`` is set: a layer of only dead units would
    otherwise vanish from every mask.
    """

    def __init__(
        self,
        metric: Literal["euclidean", "cosine"] = "cosine",
        min_cluster_size: int | None = None,
        min_samples: int | None = None,
        min_cluster_size_fraction: float = 0.02,
        cluster_selection_method: Literal["eom", "leaf"] = "eom",
        cluster_selection_epsilon: float = 0.0,
        backend: HdbscanBackend = "sklearn",
        device: torch.device | None = None,
        verbose: bool = False,
        silhouette_sample_size: int | None = None,
        search: bool | None = None,
        search_fractions: tuple[float, ...] = (0.01, 0.02, 0.04),
        search_min_samples: tuple[int, ...] = (1, 2, 3, 5, 8),
        search_tolerance: float = 0.01,
    ):
        if metric not in ("euclidean", "cosine"):
            raise ValueError(f"Unsupported metric: {metric}")
        if backend not in HDBSCAN_BACKENDS:
            raise ValueError(f"Unknown HDBSCAN backend {backend!r}; expected one of {HDBSCAN_BACKENDS}")
        self.metric = metric
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.min_cluster_size_fraction = float(min_cluster_size_fraction)
        self.cluster_selection_method = cluster_selection_method
        self.cluster_selection_epsilon = float(cluster_selection_epsilon)
        self.backend: HdbscanBackend = backend
        self.device = device or torch.device("cpu")
        self.verbose = verbose
        self.silhouette_sample_size = silhouette_sample_size
        # Search unless a setting was fixed explicitly.
        self.search = (min_cluster_size is None and min_samples is None) if search is None else bool(search)
        self.search_fractions = tuple(float(f) for f in search_fractions)
        self.search_min_samples = tuple(int(m) for m in search_min_samples)
        self.search_tolerance = float(search_tolerance)
        self.search_results: list[dict[str, float]] = []

        self.centroids: torch.Tensor | None = None
        self.labels: torch.Tensor | None = None
        self.best_score: float | None = None
        self.best_k: int | None = None
        self.silhouette_scores: dict[int, float] = {}
        self.noise_fraction: float = 0.0
        self.fallback_single_cluster: bool = False
        self.resolved_min_cluster_size: int | None = None
        self.resolved_min_samples: int | None = None

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        x = x.detach().float()
        return F.normalize(x, p=2, dim=1) if self.metric == "cosine" else x

    def _run_backend(self, x_np: np.ndarray, mcs: int, ms: int) -> np.ndarray:
        if self.backend == "sklearn":
            from sklearn.cluster import HDBSCAN

            model = HDBSCAN(
                min_cluster_size=mcs,
                min_samples=ms,
                metric="euclidean",
                cluster_selection_method=self.cluster_selection_method,
                cluster_selection_epsilon=self.cluster_selection_epsilon,
            )
            return np.asarray(model.fit_predict(x_np))
        import hdbscan  # same min_samples convention as sklearn

        model = hdbscan.HDBSCAN(
            min_cluster_size=mcs,
            min_samples=ms,
            metric="euclidean",
            cluster_selection_method=self.cluster_selection_method,
            cluster_selection_epsilon=self.cluster_selection_epsilon,
        )
        return np.asarray(model.fit_predict(x_np))

    @staticmethod
    def _relabel(raw: np.ndarray) -> np.ndarray:
        """Clusters renumbered 0..K-1, noise kept at -1."""
        ids = sorted(int(c) for c in np.unique(raw) if c != NOISE_LABEL)
        remap = {c: i for i, c in enumerate(ids)}
        return np.array([remap.get(int(c), NOISE_LABEL) for c in raw], dtype=np.int64)

    def _silhouette_all(self, dist: np.ndarray, labels: np.ndarray) -> float:
        """Silhouette over all points, noise points as singletons (s = 0): clustered-point
        silhouette x clustered share. -1.0 with fewer than two clusters."""
        clustered = labels != NOISE_LABEL
        if len(np.unique(labels[clustered])) < 2 or int(clustered.sum()) <= 2:
            return -1.0
        idx = np.flatnonzero(clustered)
        sil = float(
            silhouette_score(
                dist[np.ix_(idx, idx)],
                labels[idx],
                metric="precomputed",
                sample_size=self.silhouette_sample_size,
            )
        )
        return sil * float(clustered.mean())

    def fit(self, x: torch.Tensor) -> ModularClusterHDBSCAN:
        n = int(x.shape[0])
        if n < 2:
            raise ValueError("Need at least 2 samples for clustering")
        xp = self._prepare(x)
        x_np = xp.cpu().numpy().astype(np.float64, copy=False)

        dist = torch.cdist(xp, xp).cpu().numpy().astype(np.float64)
        np.fill_diagonal(dist, 0.0)

        mcs0 = self.min_cluster_size or default_min_cluster_size(n, self.min_cluster_size_fraction)
        mcs0 = max(2, min(int(mcs0), n))
        ms0 = max(1, min(int(self.min_samples or mcs0), n))
        candidates = [(mcs0, ms0)]  # the fixed default first: it wins ties
        if self.search:
            for frac in self.search_fractions:
                mcs = max(2, min(default_min_cluster_size(n, frac), n))
                for ms in sorted({*self.search_min_samples, mcs}):
                    if ms <= mcs and (mcs, ms) not in candidates:
                        candidates.append((mcs, ms))

        self.search_results = []
        runs: list[tuple[float, int, int, np.ndarray]] = []
        for mcs, ms in candidates:
            raw = self._run_backend(x_np, mcs, ms) if n >= mcs else np.full(n, NOISE_LABEL)
            labels_c = self._relabel(raw)
            score = self._silhouette_all(dist, labels_c)
            k_c = int(labels_c.max()) + 1 if (labels_c >= 0).any() else 0
            self.search_results.append(
                {"min_cluster_size": mcs, "min_samples": ms, "k": k_c,
                 "noise_fraction": float((labels_c < 0).mean()), "score": score}
            )
            runs.append((score, mcs, ms, labels_c))
        # Near-ties are noise: among settings within ``search_tolerance`` of the best score,
        # keep the most conservative (the default first, then the largest min_cluster_size,
        # then the least noise), so small chance groups of outliers do not become clusters.
        top = max(r[0] for r in runs)
        near = [r for r in runs if r[0] >= top - self.search_tolerance]
        default = next((r for r in near if (r[1], r[2]) == (mcs0, ms0)), None)
        score, mcs, ms, labels_np = default or max(near, key=lambda r: (r[1], -float((r[3] < 0).mean())))
        self.resolved_min_cluster_size, self.resolved_min_samples = mcs, ms

        self.fallback_single_cluster = not (labels_np >= 0).any()
        if self.fallback_single_cluster:
            labels_np = np.zeros(n, dtype=np.int64)
        k = int(labels_np.max()) + 1

        labels = torch.as_tensor(labels_np, dtype=torch.long)
        clustered = labels != NOISE_LABEL
        centroids = torch.stack([xp.cpu()[labels == i].mean(dim=0) for i in range(k)])
        if self.metric == "cosine":
            centroids = F.normalize(centroids, p=2, dim=1)
        score = score if k >= 2 else -1.0

        self.labels = labels.to(self.device)
        self.centroids = centroids.to(self.device)
        self.best_k = k
        self.best_score = score
        self.silhouette_scores = {k: score}
        self.noise_fraction = float((~clustered).float().mean())
        if self.verbose:
            logger.info(
                f"HDBSCAN[{self.backend}] K={k} noise={self.noise_fraction:.3f} "
                f"silhouette={score:.4f} (min_cluster_size={mcs}, min_samples={ms})"
            )
        return self

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Nearest-centroid assignment for new points (no noise label: HDBSCAN has no
        inductive noise rule here)."""
        if self.centroids is None:
            raise ValueError("Must call fit() before predict()")
        xp = self._prepare(x).to(self.device)
        return torch.cdist(xp, self.centroids).argmin(dim=1)

    def fit_predict(self, x: torch.Tensor) -> torch.Tensor:
        self.fit(x)
        if self.labels is None:
            raise RuntimeError("Clustering fit() did not produce labels.")
        return self.labels

    def print_stats(self) -> None:
        if self.labels is None or self.best_k is None:
            print("Model not fitted yet.")
            return
        clustered = self.labels[self.labels != NOISE_LABEL]
        print(f"K: {self.best_k}  noise fraction: {self.noise_fraction:.3f}  silhouette: {self.best_score:.4f}")
        print(f"Cluster sizes: {torch.bincount(clustered).tolist() if clustered.numel() else []}")
