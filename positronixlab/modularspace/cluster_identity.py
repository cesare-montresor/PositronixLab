"""Cluster identity across re-clusterings of the same units (see docs/modularspace/cluster_identity_tracking.md).

A cluster is identified by the units it contains, never by its geometry: matching between the
clusterings at ``t-1`` and ``t`` only compares member sets, so it costs the same in any embedding
dimension. Each identity is a *lineage*: a persistent integer id that survives relabelling.

Everything is decided by strict majorities (``fraction`` >= 0.5, default 0.5):

- ``parent(j)``: the old cluster that holds more than ``fraction`` of new cluster j's units;
- ``host(i)``:   the new cluster that holds more than ``fraction`` of old cluster i's units.

A majority is unique, so no assignment step is needed and no unit is counted twice. If old
cluster i has no host (it broke into pieces none of which has most of it), its largest piece
that is mostly made of i acts as its host, so a fragmented cluster keeps its identity in its
biggest fragment. For each new cluster j, with ``M_j`` = the old clusters hosted by j:

- ``survive``: ``|M_j| = 1``: j carries that lineage;
- ``merge``:   ``|M_j| >= 2``: j carries the lineage of its parent if the parent is in ``M_j``,
  else of the largest old cluster in ``M_j``; the others end;
- ``split``:   ``M_j`` empty but j has a parent: j is a piece that left its parent (new lineage);
- ``new``:     neither: j gathers minorities of several clusters (or noise units).

Placement in an outer space is left to the owner of the positions (``ModelSpace``):
``ClusterTransition.sources`` gives, per new cluster, the old lineages and the weights to
place it from (survive: itself; merge: the merged clusters weighted by their sizes; split:
the parent; new: the clusters it drew units from, weighted by overlap).

Units labelled -1 (noise) belong to no cluster on either side.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

TRANSITION_KINDS: tuple[str, ...] = ("survive", "merge", "split", "new")


def real_cluster_ids(labels: Tensor) -> Tensor:
    """Sorted ids of real clusters (label -1 = noise excluded; same rule as ``modularcluster.labels``,
    not imported from there because ``modularcluster`` loads FAISS eagerly)."""
    labels = torch.as_tensor(labels).long().reshape(-1)
    return torch.unique(labels[labels != -1])


def _membership(labels: Tensor, ids: Tensor) -> Tensor:
    """(N, K) float one-hot of ``labels`` over the cluster ``ids`` (noise rows are all zero)."""
    return (labels.unsqueeze(1) == ids.unsqueeze(0)).float()


def _overlap_and_sizes(old_labels: Tensor, new_labels: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    old_labels = torch.as_tensor(old_labels).long().reshape(-1)
    new_labels = torch.as_tensor(new_labels).long().reshape(-1).to(old_labels.device)
    if old_labels.numel() != new_labels.numel():
        raise ValueError(
            f"Both clusterings must label the same units ({old_labels.numel()} vs {new_labels.numel()})."
        )
    old_ids = real_cluster_ids(old_labels).to(old_labels.device)
    new_ids = real_cluster_ids(new_labels).to(old_labels.device)
    m_old = _membership(old_labels, old_ids)
    m_new = _membership(new_labels, new_ids)
    return m_new.T @ m_old, new_ids, old_ids, m_new.sum(dim=0), m_old.sum(dim=0)


def overlap_matrix(old_labels: Tensor, new_labels: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Shared units between every new and old cluster.

    Returns ``(overlap (K_new, K_old), new_ids (K_new,), old_ids (K_old,))``; ids are the sorted
    real cluster ids of each labelling (noise excluded).
    """
    overlap, new_ids, old_ids, _, _ = _overlap_and_sizes(old_labels, new_labels)
    return overlap, new_ids, old_ids


@dataclass(frozen=True)
class ClusterMatch:
    """Index-level result of ``match_clusters`` (indices into ``new_ids`` / ``old_ids``)."""

    new_ids: Tensor
    old_ids: Tensor
    overlap: Tensor  # (K_new, K_old) shared units
    kind: tuple[str, ...]  # per new cluster, one of TRANSITION_KINDS
    inherits: tuple[int, ...]  # per new cluster: old index whose identity it carries, -1 if none
    sources: tuple[tuple[tuple[int, float], ...], ...]  # per new cluster: (old index, weight)
    ended: tuple[int, ...]  # old indices whose identity is carried by no new cluster


def match_clusters(old_labels: Tensor, new_labels: Tensor, fraction: float = 0.5) -> ClusterMatch:
    """Classify each new cluster as survive / merge / split / new (module docstring)."""
    if not 0.5 <= float(fraction) < 1.0:
        raise ValueError(f"fraction must be in [0.5, 1) so that majorities are unique, got {fraction}.")
    overlap, new_ids, old_ids, size_new, size_old = _overlap_and_sizes(old_labels, new_labels)
    k_new, k_old = int(new_ids.numel()), int(old_ids.numel())

    parent = [-1] * k_new
    host = [-1] * k_old
    if k_new and k_old:
        best_old = overlap.argmax(dim=1)
        for j in range(k_new):
            i = int(best_old[j])
            if overlap[j, i] > fraction * size_new[j]:
                parent[j] = i
        best_new = overlap.argmax(dim=0)
        for i in range(k_old):
            j = int(best_new[i])
            if overlap[j, i] > fraction * size_old[i]:
                host[i] = j
        # A fragmented old cluster keeps its identity in its largest fragment made mostly of it.
        for i in range(k_old):
            if host[i] != -1:
                continue
            pieces = [j for j in range(k_new) if parent[j] == i]
            if pieces:
                host[i] = max(pieces, key=lambda j: (float(overlap[j, i]), -j))

    hosted: list[list[int]] = [[] for _ in range(k_new)]
    for i, j in enumerate(host):
        if j != -1:
            hosted[j].append(i)

    kind: list[str] = []
    inherits: list[int] = []
    sources: list[tuple[tuple[int, float], ...]] = []
    for j in range(k_new):
        members = hosted[j]
        if members:
            carrier = parent[j] if parent[j] in members else max(members, key=lambda i: (float(size_old[i]), -i))
            inherits.append(carrier)
            if len(members) == 1:
                kind.append("survive")
                sources.append(((carrier, 1.0),))
            else:
                kind.append("merge")
                sources.append(tuple((i, float(size_old[i])) for i in sorted(members)))
        elif parent[j] != -1:
            kind.append("split")
            inherits.append(-1)
            sources.append(((parent[j], 1.0),))
        else:
            kind.append("new")
            inherits.append(-1)
            row = overlap[j] if k_old else overlap.new_zeros(0)
            sources.append(tuple((i, float(row[i])) for i in range(k_old) if float(row[i]) > 0))

    carried = {i for i in inherits if i != -1}
    ended = tuple(i for i in range(k_old) if i not in carried)
    return ClusterMatch(
        new_ids=new_ids,
        old_ids=old_ids,
        overlap=overlap,
        kind=tuple(kind),
        inherits=tuple(inherits),
        sources=tuple(sources),
        ended=ended,
    )


@dataclass(frozen=True)
class ClusterTransition:
    """Lineage-level transition between two clusterings of one unit set."""

    cluster_ids: Tensor  # (K,) cluster ids of the new clustering
    lineage: Tensor  # (K,) lineage id of each new cluster
    kind: tuple[str, ...]  # per new cluster, one of TRANSITION_KINDS
    sources: tuple[tuple[tuple[int, float], ...], ...]  # per new cluster: (old lineage, weight)
    ended: tuple[int, ...]  # lineages that no longer exist

    def lineage_of(self, cluster_id: int) -> int:
        idx = (self.cluster_ids == int(cluster_id)).nonzero()
        if idx.numel() == 0:
            raise KeyError(f"Cluster id {cluster_id} is not in this clustering.")
        return int(self.lineage[int(idx[0])])


class ClusterIdentityTracker:
    """Persistent lineage ids for the clusters of one unit set across re-clusterings.

    ``step(labels)`` returns the ``ClusterTransition`` from the previous labelling. The first
    call marks every cluster ``new`` with no sources. Lineage ids are never reused.
    """

    def __init__(self, fraction: float = 0.5, first_lineage: int = 0) -> None:
        if not 0.5 <= float(fraction) < 1.0:
            raise ValueError(f"fraction must be in [0.5, 1), got {fraction}.")
        self.fraction = float(fraction)
        self._next = int(first_lineage)
        self.labels: Tensor | None = None
        self.transition: ClusterTransition | None = None

    def _fresh(self) -> int:
        value = self._next
        self._next += 1
        return value

    @property
    def next_lineage(self) -> int:
        return self._next

    def step(self, labels: Tensor) -> ClusterTransition:
        labels = torch.as_tensor(labels).detach().long().reshape(-1).cpu()
        if self.labels is None or self.transition is None:
            ids = real_cluster_ids(labels)
            transition = ClusterTransition(
                cluster_ids=ids,
                lineage=torch.tensor([self._fresh() for _ in range(int(ids.numel()))], dtype=torch.long),
                kind=tuple("new" for _ in range(int(ids.numel()))),
                sources=tuple(() for _ in range(int(ids.numel()))),
                ended=(),
            )
        else:
            match = match_clusters(self.labels, labels, self.fraction)
            prev = self.transition
            old_lineage = [prev.lineage_of(int(c)) for c in match.old_ids.tolist()]
            lineage = [
                old_lineage[i] if i != -1 else self._fresh() for i in match.inherits
            ]
            transition = ClusterTransition(
                cluster_ids=match.new_ids.cpu(),
                lineage=torch.tensor(lineage, dtype=torch.long),
                kind=match.kind,
                sources=tuple(tuple((old_lineage[i], w) for i, w in src) for src in match.sources),
                ended=tuple(old_lineage[i] for i in match.ended),
            )
        self.labels = labels
        self.transition = transition
        return transition
