from __future__ import annotations

import math

import pytest

from positronixlab.stats import (
    mean_std_ci95,
    paired_cohens_d,
    paired_ttest_p,
    pearson_r,
)


def test_mean_std_ci95():
    assert mean_std_ci95([]) == (None, 0.0, 0.0)
    assert mean_std_ci95([5.0]) == (5.0, 0.0, 0.0)

    m, s, ci = mean_std_ci95([1.0, 2.0, 3.0, 4.0])
    assert m is not None and math.isclose(m, 2.5)
    assert s > 0.0 and ci > 0.0

    # Student-t critical value for every n (n = 11 -> df = 10 -> 2.228, not the normal 1.96)
    vals = [float(i) for i in range(11)]
    m_large, s_large, ci_large = mean_std_ci95(vals)
    assert m_large is not None and math.isclose(m_large, 5.0)
    assert math.isclose(ci_large, 2.2281388519649385 * (s_large / math.sqrt(11)), rel_tol=1e-9)
    _, s4, ci4 = mean_std_ci95([1.0, 2.0, 3.0, 4.0])
    assert math.isclose(ci4, 3.182446305284263 * s4 / 2.0, rel_tol=1e-9)


def test_paired_ttest_p():
    assert paired_ttest_p([1.0], [2.0]) is None
    p = paired_ttest_p([1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0])
    assert p is not None and p == 0.0
    p_same = paired_ttest_p([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert p_same is not None and math.isclose(p_same, 1.0)
    p_var = paired_ttest_p([10.0, 11.0, 12.0, 13.0], [1.0, 3.0, 2.0, 4.0])
    assert p_var is not None and 0.0 < p_var < 0.05

    with pytest.raises(ValueError, match="equal length"):
        paired_ttest_p([1.0, 2.0], [1.0, 2.0, 3.0])


def test_paired_cohens_d():
    assert paired_cohens_d([1.0], [2.0]) is None
    assert paired_cohens_d([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0
    # Nonzero constant difference has zero variance -> undefined (None)
    assert paired_cohens_d([2.0, 3.0, 4.0], [1.0, 2.0, 3.0]) is None

    d = paired_cohens_d([2.0, 4.0, 6.0, 8.0], [1.0, 3.0, 4.0, 5.0])
    assert d is not None and d > 0.0

    with pytest.raises(ValueError, match="equal length"):
        paired_cohens_d([1.0, 2.0], [1.0])


def test_pearson_r():
    assert pearson_r([1.0, 2.0], [1.0, 2.0]) is None
    assert pearson_r([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None

    r_pos = pearson_r([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])
    assert r_pos is not None and math.isclose(r_pos, 1.0, rel_tol=1e-6)

    r_neg = pearson_r([1.0, 2.0, 3.0, 4.0], [8.0, 6.0, 4.0, 2.0])
    assert r_neg is not None and math.isclose(r_neg, -1.0, rel_tol=1e-6)

    with pytest.raises(ValueError, match="equal length"):
        pearson_r([1.0, 2.0, 3.0], [1.0, 2.0])
