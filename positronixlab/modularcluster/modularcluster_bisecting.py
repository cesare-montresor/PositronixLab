"""Bisecting k-means with the same interface as ``ModularClusterKmeans``.

Top-down divisive clustering (Steinbach, Karypis & Kumar 2000): start with every point in one
cluster and repeatedly split one leaf in two with 2-means. Each split sees only the points of
its own leaf, so there is no global K search: K is whatever the stopping rule leaves.

Split order: the open leaf with the largest within-cluster scatter (sum of squared distances
to its centroid, or of ``1 - cos`` in cosine mode) is tried first. A rejected leaf is closed for
good, so the result does not depend on ``k_max`` other than through truncation.

Stopping rules (``split_criterion``):

* ``"gmeans"`` (default; Hamerly & Elkan 2003): project the leaf's points on the axis joining
  the two 2-means child centres, standardise, and run the Anderson-Darling normality test
  (mean and variance estimated, case 3 of Stephens). The split is accepted only if normality is
  rejected at ``alpha``. The p-value uses the D'Agostino & Stephens (1986) approximation with
  the ``1 + 0.75/n + 2.25/n^2`` small-sample correction; at the paper's ``alpha = 1e-4`` the
  critical value is ~1.85 (Hamerly & Elkan quote 1.8692 with a slightly different correction).
* ``"silhouette"``: accept a split if it raises the silhouette of its local region, i.e. the
  points of the leaf's parent (the leaf plus its sibling subtree, sibling kept as one cluster).
  Before: (sibling, leaf); after: (sibling, child a, child b). The root has no sibling, so its
  first split is accepted if its 2-cluster silhouette exceeds ``silhouette_threshold``
  (default 0.25: Kaufman & Rousseeuw's "no substantial structure" bound).

Both rules also refuse a split if either child would hold fewer than ``min_cluster_size`` points
(default ``max(2, round(0.02 n))``, as HDBSCAN's ``default_min_cluster_size``), if the leaf has
fewer than ``2 * min_cluster_size`` or 8 points, or once ``k_max`` leaves exist.

Every point gets a cluster (no noise label). In cosine mode points are L2-normalised and
2-means is spherical (assignment by cosine, centroids renormalised). The split tree is kept in
``tree`` (``BisectNode`` per node: parent, children, depth, member indices, centroid, test
result) and ``labels_at_depth(depth)`` cuts it at a given depth for multi-level use.
Deterministic for a given ``seed``.
"""

from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import log_ndtr
from sklearn.metrics import silhouette_score

from positronixlab.modularcluster.modularcluster_hdbscan import default_min_cluster_size

logger = logging.getLogger(__name__)


SplitCriterion = Literal["gmeans", "silhouette"]
SPLIT_CRITERIA: tuple[SplitCriterion, ...] = ("gmeans", "silhouette")

MIN_TEST_SIZE = 8  # below this the Anderson-Darling test has no power: never split


def anderson_darling_normal(x: np.ndarray) -> tuple[float, float]:
    """Anderson-Darling test of normality with mean and variance estimated from ``x``.

    Returns ``(A2_star, p_value)``: the statistic with the D'Agostino & Stephens (1986)
    small-sample correction ``A2 (1 + 0.75/n + 2.25/n^2)`` and its approximate p-value
    (Table 4.9). Degenerate input (n < 3 or zero variance) returns ``(0.0, 1.0)``.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = x.size
    if n < 3:
        return 0.0, 1.0
    std = x.std(ddof=1)
    if not np.isfinite(std) or std <= 1e-12 * max(1.0, float(np.abs(x).max())):
        return 0.0, 1.0
    z = np.sort((x - x.mean()) / std)
    i = np.arange(1, n + 1, dtype=np.float64)
    # log(1 - Phi(z)) = log Phi(-z), numerically stable in both tails.
    a2 = -n - np.sum((2.0 * i - 1.0) * (log_ndtr(z) + log_ndtr(-z[::-1]))) / n
    a = float(a2 * (1.0 + 0.75 / n + 2.25 / n**2))
    if a >= 0.6:
        p = math.exp(1.2937 - 5.709 * a + 0.0186 * a * a)
    elif a >= 0.34:
        p = math.exp(0.9177 - 4.279 * a - 1.38 * a * a)
    elif a >= 0.2:
        p = 1.0 - math.exp(-8.318 + 42.796 * a - 59.938 * a * a)
    else:
        p = 1.0 - math.exp(-13.436 + 101.14 * a - 223.73 * a * a)
    return a, float(min(max(p, 0.0), 1.0))


@dataclass
class BisectNode:
    """One node of the split tree. ``indices`` are row indices into the fitted ``x``."""

    node_id: int
    parent: int | None
    depth: int
    indices: torch.Tensor
    centroid: torch.Tensor
    scatter: float
    children: list[int] = field(default_factory=list)
    # Result of the split attempt on this node (None if never tried).
    split_tried: bool = False
    split_accepted: bool = False
    split_statistic: float | None = None  # A2* (gmeans) or local silhouette after (silhouette)
    split_pvalue: float | None = None  # gmeans only
    label: int | None = None  # leaf cluster id, None for internal nodes

    @property
    def size(self) -> int:
        return int(self.indices.numel())

    @property
    def is_leaf(self) -> bool:
        return not self.children


class ModularClusterBisecting:
    """Bisecting k-means with a G-means (or local silhouette) stopping rule.

    After ``fit``: ``labels`` (n,), ``centroids`` (K, d) (normalised for cosine), ``best_k`` = K,
    ``best_score`` = silhouette of the final partition over all points (-1.0 if K < 2),
    ``silhouette_scores = {K: best_score}``, ``tree`` (list of ``BisectNode``, root first),
    ``leaf_ids`` (node id of each label), ``max_depth``, ``resolved_min_cluster_size``.
    """

    def __init__(
        self,
        metric: Literal["euclidean", "cosine"] = "cosine",
        split_criterion: SplitCriterion = "gmeans",
        alpha: float = 1e-4,
        min_cluster_size: int | None = None,
        min_cluster_size_fraction: float = 0.02,
        k_max: int | None = None,
        silhouette_threshold: float = 0.25,
        n_init: int = 4,
        max_iter: int = 100,
        tol: float = 1e-6,
        seed: int = 0,
        device: torch.device | None = None,
        verbose: bool = False,
        silhouette_sample_size: int | None = None,
    ):
        if metric not in ("euclidean", "cosine"):
            raise ValueError(f"Unsupported metric: {metric}")
        if split_criterion not in SPLIT_CRITERIA:
            raise ValueError(f"Unknown split_criterion {split_criterion!r}; expected one of {SPLIT_CRITERIA}")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if n_init < 1:
            raise ValueError("n_init must be >= 1")
        self.metric = metric
        self.split_criterion: SplitCriterion = split_criterion
        self.alpha = float(alpha)
        self.min_cluster_size = min_cluster_size
        self.min_cluster_size_fraction = float(min_cluster_size_fraction)
        self.k_max = k_max
        self.silhouette_threshold = float(silhouette_threshold)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.seed = seed
        self.device = device or torch.device("cpu")
        self.verbose = verbose
        self.silhouette_sample_size = silhouette_sample_size

        self.centroids: torch.Tensor | None = None
        self.labels: torch.Tensor | None = None
        self.best_score: float | None = None
        self.best_k: int | None = None
        self.silhouette_scores: dict[int, float] = {}
        self.tree: list[BisectNode] = []
        self.leaf_ids: list[int] = []
        self.max_depth: int = 0
        self.resolved_min_cluster_size: int | None = None
        self._n: int = 0

    # ------------------------------------------------------------------ geometry
    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        x = x.detach().to("cpu", torch.float64)
        return F.normalize(x, p=2, dim=1) if self.metric == "cosine" else x

    def _centroid(self, x: torch.Tensor) -> torch.Tensor:
        c = x.mean(dim=0)
        return F.normalize(c, p=2, dim=0) if self.metric == "cosine" else c

    def _scatter(self, x: torch.Tensor, c: torch.Tensor) -> float:
        if self.metric == "cosine":
            return float((1.0 - x @ c).sum())
        return float(((x - c) ** 2).sum())

    def _cost(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """(m, k) point-to-centre cost: squared Euclidean or ``1 - cos`` (x, c unit)."""
        if self.metric == "cosine":
            return 1.0 - x @ c.T
        return torch.cdist(x, c).pow(2)

    def _pairwise(self, x: torch.Tensor) -> np.ndarray:
        d = (1.0 - x @ x.T) if self.metric == "cosine" else torch.cdist(x, x)
        d = d.clamp_(min=0.0).numpy()
        np.fill_diagonal(d, 0.0)
        return d

    # ------------------------------------------------------------------ 2-means
    def _lloyd2(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        labels = self._cost(x, c).argmin(dim=1)
        for _ in range(self.max_iter):
            if labels.min() == labels.max():  # degenerate: one side empty
                break
            new_c = torch.stack([self._centroid(x[labels == j]) for j in range(2)])
            shift = float((new_c - c).abs().max())
            c = new_c
            labels = self._cost(x, c).argmin(dim=1)
            if shift <= self.tol:
                break
        cost = float(self._cost(x, c).gather(1, labels[:, None]).sum())
        return c, labels, cost

    def _init_pca(self, x: torch.Tensor) -> torch.Tensor:
        """Hamerly & Elkan init: c +- s sqrt(2 lambda / pi) along the principal component."""
        mu = x.mean(dim=0)
        xc = x - mu
        _, s, vh = torch.linalg.svd(xc, full_matrices=False)
        lam = float(s[0] ** 2) / max(1, x.shape[0] - 1)
        m = vh[0] * math.sqrt(2.0 * lam / math.pi)
        c = torch.stack([mu + m, mu - m])
        return F.normalize(c, p=2, dim=1) if self.metric == "cosine" else c

    def _init_pp(self, x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """k-means++ seeding for two centres."""
        m = x.shape[0]
        i0 = int(torch.randint(m, (1,), generator=gen))
        d = self._cost(x, x[i0 : i0 + 1]).squeeze(1).clamp(min=0.0)
        if float(d.sum()) <= 0.0:
            i1 = (i0 + 1) % m
        else:
            i1 = int(torch.multinomial(d.float(), 1, generator=gen))
        return x[[i0, i1]].clone()

    def _two_means(self, x: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Best of ``n_init`` 2-means runs (PCA init + k-means++ inits) by cost."""
        best: tuple[float, torch.Tensor, torch.Tensor] | None = None
        inits = [self._init_pca(x)] + [self._init_pp(x, gen) for _ in range(self.n_init - 1)]
        for c0 in inits:
            c, labels, cost = self._lloyd2(x, c0)
            if labels.min() == labels.max():
                continue
            if best is None or cost < best[0] - 1e-12:
                best = (cost, c, labels)
        if best is None:
            return None
        return best[1], best[2]

    # ------------------------------------------------------------------ split tests
    def _gmeans_test(self, x: torch.Tensor, c: torch.Tensor) -> tuple[bool, float, float]:
        v = c[0] - c[1]
        vv = float(v @ v)
        if vv <= 1e-24:
            return False, 0.0, 1.0
        proj = (x @ v / vv).numpy()
        stat, p = anderson_darling_normal(proj)
        return p < self.alpha, stat, p

    def _silhouette(self, dist: np.ndarray, idx: np.ndarray, labels: np.ndarray) -> float:
        if len(np.unique(labels)) < 2:
            return -1.0
        sub = dist[np.ix_(idx, idx)]
        return float(silhouette_score(sub, labels, metric="precomputed"))

    def _silhouette_test(
        self, node: BisectNode, child_labels: torch.Tensor, dist: np.ndarray
    ) -> tuple[bool, float]:
        own = node.indices.numpy()
        after_own = child_labels.numpy().astype(np.int64) + 1
        if node.parent is None:
            s_after = self._silhouette(dist, own, after_own)
            return s_after > self.silhouette_threshold, s_after
        parent = self.tree[node.parent]
        sib = next(self.tree[c] for c in parent.children if c != node.node_id).indices.numpy()
        idx = np.concatenate([sib, own])
        before = np.concatenate([np.zeros(sib.size, np.int64), np.ones(own.size, np.int64)])
        after = np.concatenate([np.zeros(sib.size, np.int64), after_own])
        s_before = self._silhouette(dist, idx, before)
        s_after = self._silhouette(dist, idx, after)
        return s_after > s_before, s_after

    # ------------------------------------------------------------------ fit
    def _new_node(self, x: torch.Tensor, indices: torch.Tensor, parent: int | None, depth: int) -> BisectNode:
        sub = x[indices]
        c = self._centroid(sub)
        node = BisectNode(
            node_id=len(self.tree),
            parent=parent,
            depth=depth,
            indices=indices,
            centroid=c,
            scatter=self._scatter(sub, c),
        )
        self.tree.append(node)
        return node

    def fit(self, x: torch.Tensor) -> ModularClusterBisecting:
        n = int(x.shape[0])
        if n < 2:
            raise ValueError("Need at least 2 samples for clustering")
        xp = self._prepare(x)
        self._n = n
        mcs = self.min_cluster_size or default_min_cluster_size(n, self.min_cluster_size_fraction)
        mcs = max(2, int(mcs))
        self.resolved_min_cluster_size = mcs
        k_max = n if self.k_max is None else max(1, int(self.k_max))
        dist = self._pairwise(xp) if self.split_criterion == "silhouette" else None

        gen = torch.Generator().manual_seed(int(self.seed))
        self.tree = []
        root = self._new_node(xp, torch.arange(n), None, 0)
        # Max-heap on scatter; node id breaks ties deterministically.
        heap: list[tuple[float, int]] = [(-root.scatter, root.node_id)]
        n_leaves = 1
        while heap and n_leaves < k_max:
            _, nid = heapq.heappop(heap)
            node = self.tree[nid]
            if node.size < max(2 * mcs, MIN_TEST_SIZE):
                continue
            sub = xp[node.indices]
            res = self._two_means(sub, gen)
            node.split_tried = True
            if res is None:
                continue
            c, child_labels = res
            sizes = torch.bincount(child_labels, minlength=2)
            if int(sizes.min()) < mcs:
                accept = False
            elif self.split_criterion == "gmeans":
                accept, node.split_statistic, node.split_pvalue = self._gmeans_test(sub, c)
            else:
                assert dist is not None
                accept, node.split_statistic = self._silhouette_test(node, child_labels, dist)
            if self.verbose:
                logger.info(
                    f"node {nid} depth={node.depth} n={node.size} sizes={sizes.tolist()} "
                    f"stat={node.split_statistic} p={node.split_pvalue} -> {'split' if accept else 'keep'}"
                )
            if not accept:
                continue
            node.split_accepted = True
            # Child holding the lowest point index first: order independent of the 2-means init.
            first = int(child_labels[0])
            for j in (first, 1 - first):
                child = self._new_node(xp, node.indices[child_labels == j], nid, node.depth + 1)
                node.children.append(child.node_id)
                heapq.heappush(heap, (-child.scatter, child.node_id))
            n_leaves += 1

        # Leaves in depth-first order (siblings get adjacent ids).
        self.leaf_ids = []
        stack = [0]
        while stack:
            node = self.tree[stack.pop()]
            if node.is_leaf:
                node.label = len(self.leaf_ids)
                self.leaf_ids.append(node.node_id)
            else:
                stack.extend(reversed(node.children))
        k = len(self.leaf_ids)
        labels = torch.empty(n, dtype=torch.long)
        for label, lid in enumerate(self.leaf_ids):
            labels[self.tree[lid].indices] = label
        centroids = torch.stack([self.tree[lid].centroid for lid in self.leaf_ids]).float()
        self.max_depth = max(nd.depth for nd in self.tree)

        score = self._score(xp, labels) if k >= 2 else -1.0
        self.labels = labels.to(self.device)
        self.centroids = centroids.to(self.device)
        self.best_k = k
        self.best_score = score
        self.silhouette_scores = {k: score}
        if self.verbose:
            logger.info(f"Bisecting[{self.split_criterion}] K={k} depth={self.max_depth} silhouette={score:.4f}")
        return self

    def _score(self, xp: torch.Tensor, labels: torch.Tensor) -> float:
        metric = "cosine" if self.metric == "cosine" else "euclidean"
        return float(
            silhouette_score(
                xp.numpy(),
                labels.numpy(),
                metric=metric,
                sample_size=self.silhouette_sample_size,
                random_state=self.seed if self.silhouette_sample_size else None,
            )
        )

    # ------------------------------------------------------------------ hierarchy
    def labels_at_depth(self, depth: int) -> torch.Tensor:
        """Labels of the tree cut at ``depth``: each point gets its ancestor at that depth
        (leaves above it keep their own id). Ids are contiguous, in depth-first order.
        ``depth=0`` is one cluster; ``depth >= max_depth`` equals ``labels``."""
        if not self.tree:
            raise ValueError("Must call fit() before labels_at_depth()")
        if depth < 0:
            raise ValueError("depth must be >= 0")
        labels = torch.empty(self._n, dtype=torch.long)
        k = 0
        stack = [0]
        while stack:
            node = self.tree[stack.pop()]
            if node.is_leaf or node.depth >= depth:
                labels[node.indices] = k
                k += 1
            else:
                stack.extend(reversed(node.children))
        return labels.to(self.device)

    def ancestors(self, node_id: int) -> list[int]:
        """Node ids from ``node_id`` up to the root (inclusive)."""
        out = [node_id]
        while (p := self.tree[out[-1]].parent) is not None:
            out.append(p)
        return out

    # ------------------------------------------------------------------ interface
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Nearest leaf centroid (cosine: on normalised points)."""
        if self.centroids is None:
            raise ValueError("Must call fit() before predict()")
        xp = self._prepare(x)
        return self._cost(xp, self.centroids.detach().cpu().double()).argmin(dim=1).to(self.device)

    def fit_predict(self, x: torch.Tensor) -> torch.Tensor:
        self.fit(x)
        if self.labels is None:
            raise RuntimeError("Clustering fit() did not produce labels.")
        return self.labels

    def print_stats(self) -> None:
        if self.labels is None or self.best_k is None:
            print("Model not fitted yet.")
            return
        print(
            f"K: {self.best_k}  depth: {self.max_depth}  silhouette: {self.best_score:.4f}  "
            f"criterion: {self.split_criterion}"
        )
        print(f"Cluster sizes: {torch.bincount(self.labels.cpu()).tolist()}")
        tried = sum(nd.split_tried for nd in self.tree)
        print(f"Split attempts: {tried}, accepted: {sum(nd.split_accepted for nd in self.tree)}")
