# Temporal Cluster Identity Tracking

*(ModularCluster — matching subsequent clusterings of an evolving,
contrastively-trained embedding space)*

## 1. Problem

You have a fixed set of `N` items whose embeddings live in a `D`-dimensional
space that is *continuously changing* under contrastive training. At every
timestep `t` you re-run a clustering algorithm (spherical k-means, G-means,
etc. — external to this doc) on the current embeddings and obtain. At each timestep you have `i` clusters:

- `P_t` — for each cluster, the index of embedding.

- `C_t` — cosine-normalized centroids, one `D`-dim vector per cluster. (X,Y,...)`t``i`

- `O_t` — a new high-dimensional cosine space in which centroids are projected, decoupled from the original one. A separate contrastive process will act on this space. Humans can only sketch a 2D or 3D projection of `O_t`; the tracked space itself does not need to be low-dimensional.  (U,V,...)`t``i`

Because clustering is re-run from scratch each timestep, cluster *ids* are
arbitrary — cluster `3` at `t` has no inherent relationship to cluster `3` at
`t-1`. 

The problem this algorithm solves is: **given two independent
clusterings of (mostly) the same items, recover which new cluster continues
which old cluster's identity**. Both the embedding space and the outer space
are treated as cosine spaces.
A cluster identity is defined by its elements: matching compares member sets only, never
geometry, so it costs the same in any embedding dimension (no volume or bounding-box matching).
An identity is a **lineage**: a persistent id that survives relabelling and is never reused.
The embedding-space centroids `C` play no role at all: the outer space `O` is decoupled from
the layer space and has its own optimiser (`ModelSpace`).

Implemented in `positronixlab/modularspace/cluster_identity.py` (`match_clusters`,
`ClusterIdentityTracker`); the outer coordinates are updated by `ModelSpace`
(`positronixlab/modularspace/modelspace.py`).

---

## 2. Matching: strict majorities

For new cluster `j` and old cluster `i`, `overlap[j, i]` = number of shared items, computed in
one shot as `one_hot(P_t).T @ one_hot(P_{t-1})` (items labelled `-1` belong to no cluster).
With `fraction = 0.5` (allowed range `[0.5, 1)`):

- `parent(j)` = the old cluster holding **more than** `fraction` of `j`'s items;
- `host(i)`   = the new cluster holding **more than** `fraction` of `i`'s items.

A strict majority is unique, so these are the "> 50%, consumed" rule of the original sketch
without any search: an item set cannot hold more than half of two clusters, and no item is
counted twice. If an old cluster has no host (it broke into pieces, none holding most of it),
its largest piece that is mostly made of it acts as its host: a fragmented cluster keeps its
identity in its biggest fragment.

For each new cluster `j`, with `M_j` = the old clusters it hosts:

| Kind      | Condition                         | Lineage                                              |
|-----------|-----------------------------------|------------------------------------------------------|
| `survive` | `|M_j| = 1`                       | the hosted old lineage                               |
| `merge`   | `|M_j| ≥ 2`                       | `parent(j)` if it is in `M_j`, else the largest of `M_j`; the others end |
| `split`   | `M_j` empty, `parent(j)` exists   | fresh: a piece that left its parent                  |
| `new`     | neither                           | fresh: gathers minorities of several clusters (or noise items) |

Old lineages carried by no new cluster **end**. A few items moving between clusters changes
nothing: both clusters keep their majorities and survive.

---

## 3. Outer-space coordinates (`ModelSpace`)

Each lineage owns one slot of a fixed-capacity table (`unit_mask` hides empty slots from every
loss; the table doubles when full), so a surviving cluster's point never moves in memory.

| Kind      | New coordinate                                                         |
|-----------|-------------------------------------------------------------------------|
| `survive` | unchanged                                                              |
| `merge`   | size-weighted mean of the merged points, `Σ size_i O_i / Σ size_i` (old sizes: a cluster's whole mass votes) |
| `split`   | parent's coordinate + `ε · N(0, I)` (`model_space_split_noise`)        |
| `new`     | overlap-weighted mean of the clusters it drew items from + `ε · N(0, I)`; random if it drew from none |
| first clustering | random                                                          |

In a cosine space the means average directions and keep the weighted mean norm (a plain mean
of directions shrinks towards the origin). The noise only breaks the tie between parent and
child; the contrastive loss separates them, since they split because they activate differently.

**Optimiser state.** Every slot that moved or was created (merge carrier, split child, new
cluster) and every freed slot gets zero Adam moments: the moments of the old point say nothing
about the new one. Surviving slots keep theirs.

---

## 4. Complexity

One matmul, `O(N · K_{t-1} · K_t)`; classification loops over clusters, never over items.

---

## 5. Changes from the first prototype (`custertracker.py`, removed 2026-12-07)

1. **Matching** was `overlap / size_new > 0.5` per new cluster (biggest first) plus a merge
   rule on summed minorities; it is now a strict majority on *both* sides, which is unique by
   construction and needs neither ordering nor a second threshold.
2. **Split placement** used a gap from the children's embedding-space centroid distances along
   seeded directions, mixing the scales of two unrelated spaces; it is now parent + ε.
3. **`switch`** (moving a point by a 0.15 interpolation when a minority of items jumped) is
   gone: a minority moving does not change an identity, and the loss handles the rest.
4. **Positions** lived in the tracker, one outer space per layer; the tracker now only reports
   transitions and one `ModelSpace` holds the points of every layer, with the optimiser state
   remapped on each transition.
