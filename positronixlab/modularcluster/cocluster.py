"""Joint clustering of samples and units (co-clustering) across the layers of a network.

The input is one activity matrix per layer (samples x units, the same samples in every layer).
Each unit is rescaled to its own min-max range over the fit samples (r in [0, 1]), and the
layers are concatenated: R (samples x all units). ``k`` groups are found jointly:

* every unit goes to the group where it is relatively most active: lift = mean r of the unit on
  the group's samples / its mean r over all samples (a unit whose best lift stays below
  ``min_lift``, or that never varies, is noise: label -1, as HDBSCAN noise);
* every sample goes to the group whose units it uses most, relative to the mean use of those
  units over all samples;

alternating from a k-means start on R until no sample moves (or ``max_iter``). A group is then
a set of samples together with its units in every layer. Each unit's lift profile over the k
groups is its position (a k-dim embedding), so the result plugs into code that expects positions
and labels per layer.

Cost: O(iterations x samples x units) with matrix products; fit on a sample subset (the caller
chooses how many), so memory is samples x units floats. Torch on any device.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass
class CoClusterResult:
    labels: dict[str, Tensor]            # layer -> unit group (-1 = noise), long, CPU
    positions: dict[str, Tensor]         # layer -> (units x k) lift profile, CPU
    sample_groups: Tensor                # (fit samples,) group of each fit sample
    centroids: dict[str, Tensor]         # layer -> (k x k) mean lift profile of each group's units
    group_lift: Tensor                   # (k,) mean r of a group's units on its samples / on the others
    iterations: int
    lo: dict[str, Tensor] = field(default_factory=dict)  # per-unit range used to rescale
    hi: dict[str, Tensor] = field(default_factory=dict)


def _kmeans(X: Tensor, k: int, gen: torch.Generator, iters: int = 50) -> Tensor:
    """Plain k-means (k-means++ start) on the rows of X; returns labels."""
    n = X.shape[0]
    first = torch.randint(n, (1,), generator=gen, device="cpu").item()
    C = X[first : first + 1]
    for _ in range(1, k):
        d = torch.cdist(X, C).min(1).values.pow(2)
        p = (d / d.sum().clamp_min(1e-12)).cpu()
        C = torch.cat([C, X[torch.multinomial(p, 1, generator=gen).item()][None]])
    lab = torch.zeros(n, dtype=torch.long, device=X.device)
    for _ in range(iters):
        new = torch.cdist(X, C).argmin(1)
        if bool((new == lab).all()):
            break
        lab = new
        for g in range(k):
            m = lab == g
            if bool(m.any()):
                C[g] = X[m].mean(0)
    return lab


class CoClusterer:
    """Alternating co-clustering of samples and units (see the module docstring)."""

    def __init__(self, k: int = 8, *, min_lift: float = 1.0, max_iter: int = 50, seed: int = 0,
                 device: torch.device | str | None = None) -> None:
        if k < 2:
            raise ValueError("k must be at least 2")
        self.k = int(k)
        self.min_lift = float(min_lift)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self.device = torch.device(device) if device is not None else torch.device("cpu")

    def _assign_units(self, R: Tensor, s: Tensor, alive: Tensor, floor: Tensor) -> tuple[Tensor, Tensor]:
        k = self.k
        onehot = torch.zeros(R.shape[0], k, device=R.device)
        onehot[torch.arange(R.shape[0], device=R.device), s] = 1.0
        n = onehot.sum(0)
        M = (onehot.T @ R) / n.clamp_min(1)[:, None]          # (k, units) group mean r
        L = M / R.mean(0).clamp_min(1e-12)[None, :]
        L[n == 0] = -1.0
        best, grp = L.max(0)
        grp = grp.clone()
        grp[~alive | (best < floor)] = -1
        return grp, L.T                                        # labels, (units x k) lift profile

    def _assign_samples(self, R: Tensor, t: Tensor) -> Tensor:
        k = self.k
        S = torch.zeros(R.shape[1], k, device=R.device)
        ok = t >= 0
        S[ok.nonzero().flatten(), t[ok]] = 1.0
        size = S.sum(0)
        Q = (R @ S) / size.clamp_min(1)[None, :]               # (samples, k) mean use of each group
        rel = Q / Q.mean(0, keepdim=True).clamp_min(1e-12)
        rel[:, size == 0] = -1.0
        return rel.argmax(1)

    def fit(self, layers: Mapping[str, Tensor], *, no_floor: tuple[str, ...] = ()) -> CoClusterResult:
        """``no_floor``: layers whose live units always join a group (``min_lift`` not applied,
        e.g. the output layer, whose units a mask must keep)."""
        names = list(layers)
        gen = torch.Generator().manual_seed(self.seed)
        A = [layers[n].to(self.device, torch.float32) for n in names]
        n_samples = {a.shape[0] for a in A}
        if len(n_samples) != 1:
            raise ValueError("every layer must hold the same samples")
        lo = [a.min(0).values for a in A]
        hi = [a.max(0).values for a in A]
        R = torch.cat([((a - lw) / (h - lw).clamp_min(1e-12)).clamp(0, 1) for a, lw, h in zip(A, lo, hi, strict=True)], 1)
        alive = torch.cat([h > lw for lw, h in zip(lo, hi, strict=True)])
        widths = [a.shape[1] for a in A]
        floor = torch.cat([torch.full((w,), 0.0 if n in no_floor else self.min_lift, device=R.device)
                           for n, w in zip(names, widths, strict=True)])
        k = min(self.k, R.shape[0])
        self.k = k
        s = _kmeans(R, k, gen)
        t, prof = self._assign_units(R, s, alive, floor)
        it = 0
        while it < self.max_iter:
            it += 1
            s_new = self._assign_samples(R, t)
            if bool((s_new == s).all()):
                break
            s = s_new
            t, prof = self._assign_units(R, s, alive, floor)
        own = torch.zeros(k, device=R.device)
        for g in range(k):
            cols, rows = t == g, s == g
            if bool(cols.any()) and bool(rows.any()) and bool((~rows).any()):
                own[g] = R[rows][:, cols].mean() / R[~rows][:, cols].mean().clamp_min(1e-12)
        labels, positions, centroids = {}, {}, {}
        off = 0
        for name, w in zip(names, widths, strict=True):
            lab, pos = t[off:off + w].cpu(), prof[off:off + w].cpu()
            labels[name], positions[name] = lab, pos
            centroids[name] = torch.stack([pos[lab == g].mean(0) if bool((lab == g).any()) else torch.zeros(k)
                                           for g in range(k)])
            off += w
        return CoClusterResult(labels=labels, positions=positions, sample_groups=s.cpu(), centroids=centroids,
                               group_lift=own.cpu(), iterations=it,
                               lo={n: v.cpu() for n, v in zip(names, lo, strict=True)},
                               hi={n: v.cpu() for n, v in zip(names, hi, strict=True)})
