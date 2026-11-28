"""Statistics: bootstrap CIs, Krippendorff's alpha, Kendall tau-b survival, McNemar."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sigma_val.stats import (
    exact_mcnemar_test,
    kendall_tau_b_with_survival,
    krippendorff_alpha_nominal,
    paired_bootstrap_ci,
)

# Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", nominal example: 0.743.
NAN = None
KRIPP = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, NAN, NAN, NAN],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, NAN, 3],
    [NAN, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, NAN],
    [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, NAN],
]


def test_krippendorff_reference_value():
    assert krippendorff_alpha_nominal(KRIPP) == pytest.approx(0.743, abs=5e-4)


def test_krippendorff_nan_missing_and_strings():
    with_nan = [[float("nan") if v is None else v for v in row] for row in KRIPP]
    assert krippendorff_alpha_nominal(with_nan) == pytest.approx(0.743, abs=5e-4)
    assert krippendorff_alpha_nominal([["a", "b", "a"], ["a", "b", "a"]]) == pytest.approx(1.0)


def test_krippendorff_degenerate():
    assert math.isnan(krippendorff_alpha_nominal([[1, 1], [1, 1]]))
    assert math.isnan(krippendorff_alpha_nominal([[1, None], [None, 2]]))


def test_bootstrap_point_estimate_and_ci_order():
    rng = np.random.default_rng(1)
    cases = np.repeat(np.arange(30), 4)
    a = rng.normal(0.6, 0.1, size=len(cases)) + 0.05 * (cases % 3)
    b = a - 0.1 + rng.normal(0, 0.02, size=len(cases))
    res = paired_bootstrap_ci(a, b, clusters=cases, n_resamples=2000, seed=0)
    assert res.estimate == pytest.approx(float(np.mean(a - b)))
    lo975, hi975 = res.ci975
    lo95, hi95 = res.ci95
    assert lo975 <= lo95 <= res.estimate <= hi95 <= hi975
    assert res.n_clusters == 30 and res.n_observations == 120
    again = paired_bootstrap_ci(a, b, clusters=cases, n_resamples=2000, seed=0)
    assert again.ci95 == res.ci95


def test_bootstrap_clusters_widen_interval():
    # Identical values within each case: clustering must not shrink the interval as if the
    # 10 copies were independent observations.
    per_case = np.linspace(-1, 1, 20)
    values = np.repeat(per_case, 10)
    clustered = paired_bootstrap_ci(values, clusters=np.repeat(np.arange(20), 10),
                                    n_resamples=4000, seed=3)
    naive = paired_bootstrap_ci(values, clusters=np.arange(200), n_resamples=4000, seed=3)
    width = clustered.ci95[1] - clustered.ci95[0]
    assert width > 2.5 * (naive.ci95[1] - naive.ci95[0])


def test_bootstrap_resamples_within_strata():
    values = np.array([1.0] * 10 + [0.0] * 10)
    cases = np.arange(20)
    strata = ["cf"] * 10 + ["orig"] * 10
    res = paired_bootstrap_ci(values, clusters=cases, strata=strata, n_resamples=500, seed=0)
    # Each stratum always contributes 10 cases, so every resampled mean is exactly 0.5.
    assert res.ci95 == (0.5, 0.5)


def test_bootstrap_rejects_cluster_in_two_strata():
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, 2.0], clusters=["c", "c"], strata=["s1", "s2"])


def test_kendall_tau_and_inversion_survival():
    rng = np.random.default_rng(0)
    n = 40
    x = np.column_stack([rng.normal(m, 0.05, n) for m in (0.9, 0.7, 0.5)])
    y = np.column_stack([rng.normal(m, 0.05, n) for m in (0.7, 0.9, 0.5)])  # A/B swap
    res = kendall_tau_b_with_survival(x, y, system_names=["A", "B", "C"], n_resamples=500)
    assert res.tau_b == pytest.approx(1 / 3)
    assert len(res.inversions) == 1
    inv = res.inversions[0]
    assert inv["pair"] == ("A", "B")
    assert inv["survival"] > 0.99


def test_kendall_fragile_inversion_has_low_survival():
    rng = np.random.default_rng(5)
    n = 30
    x = np.column_stack([rng.normal(0.5, 0.3, n), rng.normal(0.5, 0.3, n)])
    y = x + rng.normal(0, 0.3, size=x.shape)
    res = kendall_tau_b_with_survival(x, y, system_names=["A", "B"], n_resamples=500, seed=1)
    for inv in res.inversions:
        assert inv["survival"] < 0.9


def test_exact_mcnemar():
    assert exact_mcnemar_test(0, 5) == pytest.approx(0.0625)
    assert exact_mcnemar_test(5, 5) == pytest.approx(1.0)
    assert exact_mcnemar_test(0, 0) == 1.0
    assert exact_mcnemar_test(1, 10) == pytest.approx(0.01171875)
    with pytest.raises(ValueError):
        exact_mcnemar_test(-1, 2)
