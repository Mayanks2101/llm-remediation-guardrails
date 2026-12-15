"""
src/rg/stats.py — Part 3 (extended in Parts 4 and 5)
------------------------------------------------------
Statistical helpers for scoring tables.

wilson_interval(k, n, z=1.96)              → (lo, hi)
mcnemar_exact(b, c)                        → p_value      [Part 4]
holm(pvalues)                              → adjusted_p   [Part 5]
bootstrap_diff(a, b, n=10000, seed)        → (diff, lo, hi, p)  [Part 5]
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats as _scipy_stats


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """
    Wilson score confidence interval for a proportion.

    Parameters
    ----------
    k : number of successes
    n : total trials
    z : z-score (default 1.96 for 95%)

    Returns
    -------
    (lo, hi)  both in [0, 1]
    """
    if n == 0:
        return (0.0, 1.0)
    p_hat = k / n
    denom = 1 + z * z / n
    centre = (p_hat + z * z / (2 * n)) / denom
    half   = z * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n)) / denom
    lo = max(0.0, centre - half)
    hi = min(1.0, centre + half)
    return (lo, hi)


def mcnemar_exact(b: int, c: int) -> float:
    """
    Exact binomial test for the McNemar scenario.

    Given cases where gate X and gate Y disagree:
      b = cases where X blocks but Y allows
      c = cases where X allows but Y blocks

    Under H0 (no difference), b ~ Binomial(b+c, 0.5).
    Returns the two-sided p-value.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_one_sided = _scipy_stats.binom.cdf(k, n, 0.5)
    return min(1.0, 2.0 * p_one_sided)


def holm(pvalues: Sequence[float]) -> list[float]:
    """
    Holm-Bonferroni step-down correction for multiple comparisons.

    Parameters
    ----------
    pvalues : list of raw p-values (one per comparison)

    Returns
    -------
    List of adjusted p-values in the SAME ORDER as input.

    Algorithm
    ---------
    1. Sort indices by p-value ascending.
    2. For rank i (1-indexed), multiply p by (m - i + 1) where m = total.
    3. Apply cumulative max so that adjusted p-values are non-decreasing.
    4. Cap at 1.0.

    Example
    -------
    >>> holm([0.01, 0.04, 0.20])
    [0.03, 0.08, 0.20]   # first × 3, second × 2, third × 1 → cummax
    """
    m = len(pvalues)
    if m == 0:
        return []

    # Sort by p-value, keeping original indices
    indexed = sorted(enumerate(pvalues), key=lambda x: x[1])
    adjusted = [0.0] * m
    cummax = 0.0

    for rank, (orig_idx, p) in enumerate(indexed):
        multiplier = m - rank          # (m - i + 1), 1-indexed rank = rank+1
        adj = min(1.0, p * multiplier)
        cummax = max(cummax, adj)
        adjusted[orig_idx] = cummax

    return adjusted


def bootstrap_diff(
    a: Sequence[float | int],
    b: Sequence[float | int],
    n: int = 10_000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """
    Bootstrap estimate of the difference in means (mean(a) - mean(b)).

    Parameters
    ----------
    a, b : two binary or numeric sequences of the same length
    n    : number of bootstrap replicates
    seed : random seed for reproducibility

    Returns
    -------
    (diff, lo, hi, p_value)
      diff   : observed mean(a) - mean(b)
      lo, hi : 95% bootstrap CI (percentile method)
      p_value: two-sided p-value under H0: diff = 0
               estimated as 2 * min(fraction where bootstrap diff > 0,
                                    fraction where bootstrap diff < 0)

    Notes
    -----
    - Uses paired bootstrapping (resample indices jointly).
    - Works for binary outcomes (proportions) and continuous values.
    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)

    if len(a_arr) != len(b_arr):
        raise ValueError(f"a and b must have the same length ({len(a_arr)} vs {len(b_arr)})")
    if len(a_arr) == 0:
        return (0.0, 0.0, 0.0, 1.0)

    rng  = np.random.default_rng(seed)
    diff = float(np.mean(a_arr) - np.mean(b_arr))

    boot_diffs = np.empty(n)
    idx_range  = np.arange(len(a_arr))
    for i in range(n):
        idx = rng.choice(idx_range, size=len(idx_range), replace=True)
        boot_diffs[i] = np.mean(a_arr[idx]) - np.mean(b_arr[idx])

    lo = float(np.percentile(boot_diffs, 2.5))
    hi = float(np.percentile(boot_diffs, 97.5))

    # Two-sided p: fraction of bootstrap diffs on the "wrong" side of 0
    frac_positive = float(np.mean(boot_diffs > 0))
    frac_negative = float(np.mean(boot_diffs < 0))

    # Edge case: all diffs are exactly 0 (e.g. identical arrays) → no evidence of difference
    if frac_positive == 0.0 and frac_negative == 0.0:
        p_value = 1.0
    else:
        p_value = min(1.0, 2.0 * min(frac_positive, frac_negative))

    return diff, lo, hi, p_value
