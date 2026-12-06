import logging
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from faiss import Kmeans as FAISS_KMeans
from sklearn.metrics import silhouette_score

from positronixlab.modularcluster.modularcluster_kmeans import (
    DEFAULT_FAISS_THREADS,
    faiss_omp_threads,
)
from positronixlab.utils.utils import suppress_output

logger = logging.getLogger(__name__)



class ModularClusterKmeansStream:
    """
    Modular clustering with adaptive K selection via silhouette score.
    Supports both Euclidean and cosine (spherical) distance metrics.

    Supports warm-starting: callers (typically a streaming tracker) can pass
    warm_start_k / k_search_radius to search a small window around a known-good
    k instead of the full heuristic range, and max_iter_override to shorten
    FAISS training when continuing from a nearby previous solution. Centroids
    are cached per-k across fit() calls so repeated calls at the same k reuse
    the last converged centroids as FAISS's init_centroids, which is the core
    mechanism that makes warm-starting actually cheap.
    """
    def __init__(
        self,
        metric: Literal['euclidean', 'cosine'] = 'cosine',
        k_min: int | None = None,
        k_max: int | None = None,
        max_iter: int = 100,
        tol: float = 1e-5,
        n_init: int = 1,
        device: torch.device | None = None,
        verbose: bool = False,
        precompute_distances: bool = True,
        silhouette_sample_size: int | None = None,
        faiss_threads: int | None = DEFAULT_FAISS_THREADS,
    ):
        """
        Args:
            metric: Distance metric ('euclidean' or 'cosine')
            k_min: Minimum K to try (default: sqrt(n/2))
            k_max: Maximum K to try (default: sqrt(2n))
            max_iter: Maximum iterations per run (used unless overridden per-call)
            tol: Accepted for API compatibility and stored; unused (FAISS K-Means runs
                a fixed number of iterations and has no convergence tolerance)
            n_init: Number of random initializations
            device: torch device
            verbose: Print progress
            precompute_distances: Whether to precompute distances for efficiency
            faiss_threads: Cap on FAISS OpenMP threads during training (default 4;
                ``None`` keeps FAISS's default). Results do not depend on it.
        """
        self.metric = metric
        self.k_min = k_min
        self.k_max = k_max
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.device = device or torch.device('cpu')
        self.verbose = verbose
        self.precompute_distances = precompute_distances
        self.silhouette_sample_size = silhouette_sample_size
        self.faiss_threads = faiss_threads

        self.centroids: torch.Tensor | None = None
        self.labels: torch.Tensor | None = None
        self.best_score: float | None = None
        self.best_k: int | None = None
        self.silhouette_scores: dict[int, float] = {}
        self.distance_cache: np.ndarray | None = None

        # Effective max_iter for the current fit() call (may be overridden
        # per-call for warm-started continuations); reset after each fit().
        self._effective_max_iter = max_iter

        # Per-k centroid cache, persists ACROSS fit() calls (not reset in
        # fit()) so consecutive timesteps can warm-start FAISS training.
        # Keyed by k -> np.ndarray of shape (k, n_features).
        self._centroid_cache: dict[int, np.ndarray] = {}

    def _compute_k_range(self, n: int) -> tuple[int, int]:
        """Compute heuristic K range based on dataset size."""
        if n < 2:
            return 1, 1
        k_min = self.k_min if self.k_min is not None else max(2, int(n ** 0.5 / 2))
        k_max = self.k_max if self.k_max is not None else max(2, min(int((2 * n) ** 0.5), n // 2))
        k_max = min(k_max, n - 1)
        k_min = min(max(2, k_min), k_max)
        return k_min, k_max

    def _distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute pairwise distances between points and centroids."""
        if self.metric == 'euclidean':
            dist = torch.cdist(x, y, p=2)
        elif self.metric == 'cosine':
            x_norm = F.normalize(x, p=2, dim=1)
            y_norm = F.normalize(y, p=2, dim=1)
            dist = 1 - torch.mm(x_norm, y_norm.T)
        else:
            raise ValueError(f"Unsupported metric: {self.metric}")

        if x is y:
            dist.fill_diagonal_(0.0)  # added for eucledian
        dist.clamp_(min=0.0)  # not alwys >=0 due to numerical errors
        return dist

    def _silhouette_score(self, x: torch.Tensor, labels: torch.Tensor, k: int) -> float:
        if k < 2:
            return -1.0  # Silhouette score undefined for k < 2

        labels_np = labels.cpu().numpy()
        if len(np.unique(labels_np)) < 2:
            return -1.0  # Silhouette score undefined when all samples fall into 1 cluster

        if self.precompute_distances and self.distance_cache is not None:
            score = silhouette_score(
                self.distance_cache,
                labels_np,
                metric='precomputed',
                sample_size=self.silhouette_sample_size,
            )
        else:
            score = silhouette_score(
                x.cpu().numpy(),
                labels_np,
                metric=self.metric,
                sample_size=self.silhouette_sample_size,
            )

        return float(score)

    def _kmeans(self, x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Run KMeans clustering for a single K value, warm-starting from a
        cached centroid set for this k if one exists and matches dimensions."""
        spherical = (self.metric == 'cosine')

        if spherical:
            x = F.normalize(x, p=2, dim=1)

        init_centroids = self._centroid_cache.get(k)
        if init_centroids is not None and init_centroids.shape[1] != x.shape[1]:
            init_centroids = None  # stale cache entry (feature dim changed)

        x_np = x.detach().cpu().numpy().astype('float32', copy=False)
        with suppress_output(), faiss_omp_threads(self.faiss_threads):
            kmeans = FAISS_KMeans(
                d=x_np.shape[1],
                k=k,
                niter=self._effective_max_iter,
                spherical=spherical,
                verbose=self.verbose,
                nredo=self.n_init
                # gpu=True
            )

            if init_centroids is not None:
                kmeans.train(x_np, init_centroids=init_centroids)
            else:
                kmeans.train(x_np)

        centroids = torch.from_numpy(kmeans.centroids).to(self.device)
        # Cache converged centroids for this k so the next fit() at the same
        # k (typically the following timestep) can warm-start from here.
        if kmeans.centroids is not None:
            self._centroid_cache[k] = kmeans.centroids.copy()

        # Assign labels based on nearest centroid
        dists = self._distance(x, centroids)
        labels = dists.argmin(dim=1)
        return centroids, labels

    def _evaluate_k(self, x: torch.Tensor, k: int) -> float:
        """Evaluate a single K value and update best if needed."""
        if k in self.silhouette_scores:
            return self.silhouette_scores[k]

        centroids, labels = self._kmeans(x, k)
        score = self._silhouette_score(x, labels, k)
        self.silhouette_scores[k] = score

        if self.verbose:
            logger.info(f"K={k}: silhouette={score:.4f},")

        # Update best
        if self.best_k is None or score > self.silhouette_scores[self.best_k]:
            self.centroids = centroids
            self.labels = labels
            self.best_score = score
            self.best_k = k

        return score

    def _adaptive_search(self, x: torch.Tensor, k_min: int, k_max: int):
        """Adaptive K search: coarse sampling → peak detection → refinement."""
        k_range = k_max - k_min

        if k_range <= 10:
            # Small range: exhaustive search
            for k in range(k_min, k_max + 1):
                self._evaluate_k(x, k)
            return

        # Phase 1: Coarse sampling (~10 points)
        n_samples = min(10, k_range)
        sample_points = {k_min, k_max}

        for i in range(1, n_samples - 1):
            k = int(k_min + (i / (n_samples - 1)) * k_range)
            sample_points.add(k)

        scores = {k: self._evaluate_k(x, k) for k in sorted(sample_points)}

        # Phase 2: Find peaks
        sorted_ks = sorted(scores.keys())
        peaks = []

        for i in range(1, len(sorted_ks) - 1):
            k_prev, k_curr, k_next = sorted_ks[i-1:i+2]
            if scores[k_curr] > scores[k_prev] and scores[k_curr] > scores[k_next]:
                peaks.append(k_curr)

        if scores[sorted_ks[0]] >= scores[sorted_ks[1]]:
            peaks.append(sorted_ks[0])
        if scores[sorted_ks[-1]] >= scores[sorted_ks[-2]]:
            peaks.append(sorted_ks[-1])

        # Phase 3: Refine around peaks
        for peak in peaks:
            idx = sorted_ks.index(peak)
            left = sorted_ks[idx - 1] if idx > 0 else k_min
            right = sorted_ks[idx + 1] if idx < len(sorted_ks) - 1 else k_max

            for k in range(max(peak - 3, left), min(peak + 4, right + 1)):
                if k_min <= k <= k_max:
                    self._evaluate_k(x, k)

    def fit(
        self,
        x: torch.Tensor,
        warm_start_k: int | None = None,
        k_search_radius: int | None = None,
        max_iter_override: int | None = None,
    ) -> 'ModularClusterKmeansStream':
        """
        Fit KMeans with adaptive K selection.

        Args:
            x: Input embeddings of shape (n_samples, n_features)
            warm_start_k: If given (together with k_search_radius), search only
                a narrow window [warm_start_k - radius, warm_start_k + radius]
                instead of the full heuristic range. Intended for streaming
                continuation steps where the previous best_k is a good prior.
            k_search_radius: Half-width of the narrow search window around
                warm_start_k. Ignored if warm_start_k is None.
            max_iter_override: If given, use this as FAISS's niter for this
                call instead of self.max_iter (typically a small number for
                warm-started continuations, since centroids are already close).
        """
        x = x.to(self.device)
        n = x.shape[0]

        if n < 2:
            raise ValueError("Need at least 2 samples for clustering")

        self.silhouette_scores = {}
        self.best_k = None
        self.best_score = None
        self.centroids = None
        self.labels = None
        self.distance_cache = None

        self._effective_max_iter = max_iter_override if max_iter_override is not None else self.max_iter

        try:
            use_cache = self.precompute_distances and (
                self.silhouette_sample_size is None or self.silhouette_sample_size >= n
            )
            if use_cache:
                dists = self._distance(x, x)
                self.distance_cache = dists.cpu().numpy()

            bound_min, bound_max = self._compute_k_range(n)
            if bound_min > bound_max:
                self.best_k = 1
                self.best_score = -1.0
                self.centroids = x.mean(dim=0, keepdim=True)
                self.labels = torch.zeros(n, dtype=torch.long, device=self.device)
                self.silhouette_scores = {1: -1.0}
            elif warm_start_k is not None and k_search_radius is not None:
                k_min = max(bound_min, warm_start_k - k_search_radius)
                k_max = min(bound_max, warm_start_k + k_search_radius)
                if self.verbose:
                    logger.info(f"Warm-started search for K in [{k_min}, {k_max}] (center={warm_start_k})")
                for k in range(k_min, k_max + 1):
                    self._evaluate_k(x, k)
            else:
                if self.verbose:
                    logger.info(f"Adaptive search for K in [{bound_min}, {bound_max}]")
                self._adaptive_search(x, bound_min, bound_max)
        finally:
            # Reset to the configured default so a future cold-start fit() (no
            # overrides) doesn't inherit a leftover reduced iteration count.
            self._effective_max_iter = self.max_iter

        if self.verbose and self.best_k is not None:
            best_score = self.silhouette_scores[self.best_k]
            logger.info(f"Best K: {self.best_k} (silhouette={best_score:.4f})")
            logger.info(f"Evaluated {len(self.silhouette_scores)} K values")

        return self

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Predict cluster labels for new points."""
        if self.centroids is None:
            raise ValueError("Must call fit() before predict()")

        x = x.to(self.device)
        dists = self._distance(x, self.centroids)
        return dists.argmin(dim=1)

    def fit_predict(self, x: torch.Tensor, **fit_kwargs) -> torch.Tensor:
        """Fit and return cluster labels. Accepts the same optional
        warm-start kwargs as fit()."""
        self.fit(x, **fit_kwargs)
        if self.labels is None:
            raise RuntimeError("Clustering fit() did not produce labels.")
        return self.labels

    def print_stats(self):
        """Print clustering statistics."""
        if self.centroids is None or self.labels is None or self.best_k is None:
            print("Model not fitted yet.")
            return

        print(f"Best K: {self.best_k}")
        print(f"Best score: {self.best_score:.4f}")
        print(f"Silhouette Score: {self.silhouette_scores[self.best_k]:.4f}")
        print(f"Cluster sizes: {torch.bincount(self.labels).tolist()}")
        print(f"Evaluated K values: {sorted(self.silhouette_scores.keys())}")
