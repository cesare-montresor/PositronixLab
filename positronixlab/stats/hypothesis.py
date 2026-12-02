"""Statistical summary, correlation, and paired hypothesis-testing utilities."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

_T_CRIT_95: dict[int, float] = {
    2: 12.706,
    3: 4.303,
    4: 3.182,
    5: 2.776,
    6: 2.571,
    7: 2.447,
    8: 2.365,
    9: 2.306,
    10: 2.262,
}


def _check_equal_length(xs: Sequence[float], ys: Sequence[float]) -> int:
    if len(xs) != len(ys):
        raise ValueError(f"Input sequences must have equal length, got {len(xs)} and {len(ys)}.")
    return len(xs)


def mean_std_ci95(vals: Sequence[float]) -> tuple[float | None, float, float]:
    """Return ``(mean, std, half_width_95ci)`` for a sequence of observations.

    Uses exact two-sided Student-$t$ critical values for $2 \\le n \\le 10$
    and the normal approximation ($1.96$) for $n > 10$.
    """
    if not vals:
        return None, 0.0, 0.0
    m = statistics.mean(vals)
    if len(vals) < 2:
        return m, 0.0, 0.0
    s = statistics.stdev(vals)
    t_crit = _T_CRIT_95.get(len(vals), 1.96)
    ci = t_crit * (s / math.sqrt(len(vals)))
    return m, s, ci


def paired_ttest_p(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Two-sided paired t-test p-value (uses ``scipy.stats`` if available, else normal fallback)."""
    n = _check_equal_length(xs, ys)
    if n < 2:
        return None
    diffs = [float(xs[i]) - float(ys[i]) for i in range(n)]
    mean_d = statistics.mean(diffs)
    std_d = statistics.stdev(diffs)
    if std_d <= 1e-12:
        return 1.0 if abs(mean_d) <= 1e-12 else 0.0
    t_stat = abs(mean_d) / (std_d / math.sqrt(n))
    try:
        from scipy import stats as scipy_stats  # type: ignore[import-untyped]

        return float(scipy_stats.t.sf(t_stat, df=n - 1) * 2.0)
    except ImportError:
        return float(math.erfc(t_stat / math.sqrt(2.0)))


def paired_cohens_d(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Paired Cohen's d effect size: ``mean(x - y) / std(x - y)``.

    Returns ``0.0`` when all paired differences are zero, and ``None`` when fewer
    than 2 pairs are provided or when differences are a nonzero constant (zero
    variance, where ``mean / std`` is undefined/infinite).
    """
    n = _check_equal_length(xs, ys)
    if n < 2:
        return None
    diffs = [float(xs[i]) - float(ys[i]) for i in range(n)]
    mean_d = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    if sd <= 1e-12:
        return 0.0 if abs(mean_d) <= 1e-12 else None
    return mean_d / sd


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Pearson correlation coefficient between two equal-length sequences (requires $n \\ge 3$)."""
    n = _check_equal_length(xs, ys)
    if n < 3:
        return None
    x_sub = [float(xs[i]) for i in range(n)]
    y_sub = [float(ys[i]) for i in range(n)]
    mx = statistics.mean(x_sub)
    my = statistics.mean(y_sub)
    dx = [x - mx for x in x_sub]
    dy = [y - my for y in y_sub]
    den = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    if den <= 1e-12:
        return None
    return sum(a * b for a, b in zip(dx, dy, strict=True)) / den


__all__ = [
    "mean_std_ci95",
    "paired_cohens_d",
    "paired_ttest_p",
    "pearson_r",
]
