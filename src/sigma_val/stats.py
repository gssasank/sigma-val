"""Statistics for paired, case-clustered evaluation designs.

Every evaluation unit (claim, summary, judge rating) belongs to a case, and cases are the
independent sampling units. Bootstrap resampling therefore draws whole cases with replacement,
separately within each stratum (for example, corpus or counterfactual arm), and recomputes
the statistic from all observations of the drawn cases.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    ci95: tuple[float, float]
    ci975: tuple[float, float]
    se: float
    n_resamples: int
    n_clusters: int
    n_observations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimate": self.estimate,
            "ci95": list(self.ci95),
            "ci97_5": list(self.ci975),
            "se": self.se,
            "n_resamples": self.n_resamples,
            "n_clusters": self.n_clusters,
            "n_observations": self.n_observations,
        }


def _cluster_bootstrap_weights(
    clusters: np.ndarray, strata: np.ndarray, n_resamples: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Per-resample multiplicity of each unique cluster (resampled within its stratum).

    Returns ``(unique_cluster_codes, weights)`` with ``weights.shape == (n_resamples, n_unique)``.
    """
    pairs = sorted({(s, c) for s, c in zip(strata.tolist(), clusters.tolist(), strict=True)},
                   key=lambda p: (str(p[0]), str(p[1])))
    cluster_ids = [c for _, c in pairs]
    if len(set(cluster_ids)) != len(cluster_ids):
        raise ValueError("A cluster may belong to only one stratum")
    weights = np.zeros((n_resamples, len(pairs)), dtype=np.int32)
    by_stratum: dict[Hashable, list[int]] = {}
    for col, (s, _) in enumerate(pairs):
        by_stratum.setdefault(s, []).append(col)
    for cols in by_stratum.values():
        cols_arr = np.asarray(cols)
        draws = rng.integers(0, len(cols), size=(n_resamples, len(cols)))
        for k in range(len(cols)):
            weights[:, cols_arr[k]] = (draws == k).sum(axis=1)
    return np.asarray(cluster_ids, dtype=object), weights


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float] | None = None,
    *,
    clusters: Sequence[Hashable],
    strata: Sequence[Hashable] | None = None,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> BootstrapResult:
    """Mean paired difference ``mean(a - b)`` with case-clustered, within-stratum bootstrap CIs.

    With ``values_b=None`` the statistic is ``mean(a)``. The point estimate is the mean over all
    observations; each resample draws, within every stratum, as many clusters as the stratum
    has, with replacement, and recomputes the observation-weighted mean. Percentile intervals
    are returned at 95% and at 97.5% (two-sided alpha = 0.025, e.g. for two co-primary tests).
    """
    a = np.asarray(values_a, dtype=float)
    d = a if values_b is None else a - np.asarray(values_b, dtype=float)
    if d.ndim != 1 or len(d) == 0:
        raise ValueError("values must be a non-empty 1-D sequence")
    if np.isnan(d).any():
        raise ValueError("values contain NaN; drop or impute explicitly first")
    cl = np.asarray(list(clusters), dtype=object)
    st = np.asarray(list(strata) if strata is not None else ["_"] * len(d), dtype=object)
    if len(cl) != len(d) or len(st) != len(d):
        raise ValueError("clusters/strata must align with values")

    rng = np.random.default_rng(seed)
    ids, weights = _cluster_bootstrap_weights(cl, st, n_resamples, rng)
    index = {c: i for i, c in enumerate(ids.tolist())}
    col = np.fromiter((index[c] for c in cl.tolist()), dtype=np.int64, count=len(d))
    sums = np.bincount(col, weights=d, minlength=len(ids))
    counts = np.bincount(col, minlength=len(ids)).astype(float)
    boot = (weights @ sums) / (weights @ counts)

    return BootstrapResult(
        estimate=float(d.mean()),
        ci95=(float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))),
        ci975=(float(np.quantile(boot, 0.0125)), float(np.quantile(boot, 0.9875))),
        se=float(boot.std(ddof=1)),
        n_resamples=n_resamples,
        n_clusters=len(ids),
        n_observations=len(d),
    )


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(isinstance(value, float) and math.isnan(value))
    except TypeError:
        return False


def krippendorff_alpha_nominal(ratings_matrix: Sequence[Sequence[Any]]) -> float:
    """Krippendorff's alpha for nominal data.

    ``ratings_matrix[r][u]`` is rater ``r``'s category for unit ``u``; ``None`` or NaN marks a
    missing rating. Units with fewer than two ratings are not pairable and are ignored.
    Computed exactly from the coincidence matrix::

        alpha = 1 - (n - 1) * sum_{c != k} o_ck / sum_{c != k} n_c * n_k

    Returns NaN when no unit is pairable or when every pairable value is the same category
    (expected disagreement of zero).
    """
    matrix = [list(row) for row in ratings_matrix]
    if not matrix:
        raise ValueError("ratings_matrix is empty")
    n_units = len(matrix[0])
    if any(len(row) != n_units for row in matrix):
        raise ValueError("every rater row must have one entry per unit")

    categories: dict[Any, int] = {}
    unit_values: list[list[int]] = []
    for u in range(n_units):
        vals = [row[u] for row in matrix if not _is_missing(row[u])]
        if len(vals) < 2:
            continue
        unit_values.append([categories.setdefault(v, len(categories)) for v in vals])
    if not unit_values:
        return float("nan")

    k = len(categories)
    o = np.zeros((k, k))
    for vals in unit_values:
        m = len(vals)
        counts = np.bincount(vals, minlength=k).astype(float)
        o += (np.outer(counts, counts) - np.diag(counts)) / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    observed = o.sum() - np.trace(o)
    expected = n_c.sum() ** 2 - (n_c**2).sum()
    if expected == 0:
        return float("nan")
    return float(1.0 - (n - 1) * observed / expected)


@dataclass
class TauSurvival:
    tau_b: float
    p_value: float
    means_x: dict[str, float]
    means_y: dict[str, float]
    inversions: list[dict[str, Any]] = field(default_factory=list)
    tau_b_ci95: tuple[float, float] = (float("nan"), float("nan"))
    n_resamples: int = 0

    def to_dict(self) -> dict[str, Any]:
        out = self.__dict__.copy()
        out["tau_b_ci95"] = list(self.tau_b_ci95)
        return out


def kendall_tau_b_with_survival(
    scores_x: np.ndarray | Sequence[Sequence[float]],
    scores_y: np.ndarray | Sequence[Sequence[float]],
    *,
    system_names: Sequence[str] | None = None,
    strata: Sequence[Hashable] | None = None,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> TauSurvival:
    """Kendall's tau-b between two metrics' system rankings, with inversion survival.

    ``scores_x`` and ``scores_y`` have shape ``(n_cases, n_systems)``: the per-case score of
    each system under metric X and metric Y. Systems are ranked by their mean over cases.
    A pair of systems is *inverted* when X and Y order it in opposite strict directions. For
    every inversion, ``survival`` is the fraction of case-clustered bootstrap resamples (cases
    drawn with replacement within ``strata``) in which the same strict inversion holds.
    """
    from scipy.stats import kendalltau

    x = np.asarray(scores_x, dtype=float)
    y = np.asarray(scores_y, dtype=float)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("scores_x and scores_y must have the same (n_cases, n_systems) shape")
    if np.isnan(x).any() or np.isnan(y).any():
        raise ValueError("scores contain NaN")
    n_cases, n_sys = x.shape
    names = list(system_names) if system_names is not None else [str(i) for i in range(n_sys)]
    mx, my = x.mean(axis=0), y.mean(axis=0)
    tau = kendalltau(mx, my, variant="b")

    rng = np.random.default_rng(seed)
    st = np.asarray(list(strata) if strata is not None else ["_"] * n_cases, dtype=object)
    _, weights = _cluster_bootstrap_weights(
        np.arange(n_cases, dtype=object), st, n_resamples, rng
    )
    # _cluster_bootstrap_weights orders clusters by (stratum, id); map back to case order.
    order = sorted(range(n_cases), key=lambda i: (str(st[i]), str(i)))
    w = np.zeros_like(weights)
    w[:, order] = weights
    bx = (w @ x) / n_cases
    by = (w @ y) / n_cases

    inversions = []
    for i, j in combinations(range(n_sys), 2):
        dx, dy = mx[i] - mx[j], my[i] - my[j]
        if dx * dy < 0:
            sx = np.sign(dx)
            surv = np.mean(
                (np.sign(bx[:, i] - bx[:, j]) == sx) & (np.sign(by[:, i] - by[:, j]) == -sx)
            )
            inversions.append(
                {
                    "pair": (names[i], names[j]),
                    "x_diff": float(dx),
                    "y_diff": float(dy),
                    "survival": float(surv),
                }
            )
    taus = []
    for r in range(n_resamples):
        t = kendalltau(bx[r], by[r], variant="b").statistic
        if not np.isnan(t):
            taus.append(t)
    ci = (
        (float(np.quantile(taus, 0.025)), float(np.quantile(taus, 0.975)))
        if taus
        else (float("nan"), float("nan"))
    )
    return TauSurvival(
        tau_b=float(tau.statistic),
        p_value=float(tau.pvalue),
        means_x=dict(zip(names, map(float, mx), strict=True)),
        means_y=dict(zip(names, map(float, my), strict=True)),
        inversions=inversions,
        tau_b_ci95=ci,
        n_resamples=n_resamples,
    )


def exact_mcnemar_test(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for discordant counts ``b`` and ``c``.

    Under H0 the ``b`` discordant pairs follow Binomial(b + c, 0.5); the p-value is the
    two-sided exact binomial test (``scipy.stats.binomtest``). Returns 1.0 when ``b + c == 0``.
    """
    from scipy.stats import binomtest

    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    if b + c == 0:
        return 1.0
    return float(binomtest(int(b), int(b + c), 0.5, alternative="two-sided").pvalue)


def exact_sign_flip_test(differences: Sequence[float]) -> float:
    """Exact two-sided paired sign-flip (randomization) test on integer paired differences.

    The statistic is the sum of the paired differences. Under H0 (exchangeable arms within each
    pair) every non-zero difference keeps or flips its sign with probability 1/2,
    independently. The null distribution of the sum is enumerated exactly by integer
    convolution, which is cheap for small counts such as per-call retry counts. Zero
    differences carry no information and are dropped. The p-value is
    ``P(|S| >= |S_obs|)``; it is 1.0 when every difference is zero.
    """
    mags: list[int] = []
    observed = 0
    for x in differences:
        xi = int(x)
        if xi != x:
            raise ValueError("sign-flip test requires integer differences")
        if xi:
            mags.append(abs(xi))
            observed += xi
    if not mags:
        return 1.0
    total = sum(mags)
    counts = [0] * (2 * total + 1)  # index = sum + total
    counts[total] = 1
    for m in mags:
        nxt = [0] * len(counts)
        for i, c in enumerate(counts):
            if c:
                nxt[i - m] += c
                nxt[i + m] += c
        counts = nxt
    extreme = sum(c for i, c in enumerate(counts) if abs(i - total) >= abs(observed))
    return min(1.0, extreme / 2 ** len(mags))
