"""Statistical summary, correlation, and paired hypothesis-testing utilities (backed by ``scipy.stats``).

Degenerate inputs (too few samples, zero variance) are handled here before calling scipy,
which would otherwise return NaN with a warning.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import stats as scipy_stats

_ZERO = 1e-12


def _check_equal_length(xs: Sequence[float], ys: Sequence[float]) -> int:
    if len(xs) != len(ys):
        raise ValueError(f"Input sequences must have equal length, got {len(xs)} and {len(ys)}.")
    return len(xs)


def _paired_diffs(xs: Sequence[float], ys: Sequence[float]) -> np.ndarray:
    return np.asarray(xs, dtype=np.float64) - np.asarray(ys, dtype=np.float64)


def mean_std_ci95(vals: Sequence[float]) -> tuple[float | None, float, float]:
    """Return ``(mean, std, half_width_95ci)``: sample std (ddof=1) and the two-sided
    Student-$t$ 95% half-width ``t_{0.975, n-1} * std / sqrt(n)`` for every $n \\ge 2$."""
    if len(vals) == 0:
        return None, 0.0, 0.0
    x = np.asarray(vals, dtype=np.float64)
    m = float(x.mean())
    n = x.size
    if n < 2:
        return m, 0.0, 0.0
    s = float(x.std(ddof=1))
    t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    return m, s, t_crit * s / math.sqrt(n)


def paired_ttest_p(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Two-sided paired t-test p-value (``scipy.stats.ttest_rel``).

    ``None`` for fewer than 2 pairs. Zero-variance differences: ``1.0`` when all are zero,
    ``0.0`` when they are a nonzero constant (the limit of the test statistic).
    """
    n = _check_equal_length(xs, ys)
    if n < 2:
        return None
    d = _paired_diffs(xs, ys)
    if d.std(ddof=1) <= _ZERO:
        return 1.0 if abs(d.mean()) <= _ZERO else 0.0
    return float(scipy_stats.ttest_rel(xs, ys).pvalue)


def paired_cohens_d(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Paired Cohen's d effect size (d_z): ``mean(x - y) / std(x - y)``.

    Returns ``0.0`` when all paired differences are zero, and ``None`` when fewer
    than 2 pairs are provided or when differences are a nonzero constant (zero
    variance, where ``mean / std`` is undefined/infinite).
    """
    n = _check_equal_length(xs, ys)
    if n < 2:
        return None
    d = _paired_diffs(xs, ys)
    sd = float(d.std(ddof=1))
    if sd <= _ZERO:
        return 0.0 if abs(d.mean()) <= _ZERO else None
    return float(d.mean()) / sd


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Pearson correlation (``numpy.corrcoef``); ``None`` for $n < 3$ or a constant input."""
    n = _check_equal_length(xs, ys)
    if n < 3:
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.std() <= _ZERO or y.std() <= _ZERO:
        return None
    return float(np.corrcoef(x, y)[0, 1])


__all__ = [
    "mean_std_ci95",
    "paired_cohens_d",
    "paired_ttest_p",
    "pearson_r",
]
