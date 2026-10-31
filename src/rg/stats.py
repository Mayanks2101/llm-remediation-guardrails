"""
src/rg/stats.py — Part 3 (extended in Part 4)
----------------------------------------------
Statistical helpers for scoring tables.

wilson_interval(k, n, z=1.96) → (lo, hi)
mcnemar_exact(b, c)           → p_value   [Part 4]
"""

from __future__ import annotations

import math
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

    Parameters
    ----------
    b : discordant cases favouring gate X
    c : discordant cases favouring gate Y

    Returns
    -------
    float  two-sided p-value

    Examples
    --------
    >>> mcnemar_exact(10, 0)    # extreme imbalance → small p
    < 0.002
    >>> mcnemar_exact(5, 5)     # balanced → large p
    1.0
    """
    n = b + c
    if n == 0:
        return 1.0
    # Two-sided exact binomial: p = P(X <= min(b,c)) * 2, capped at 1
    k = min(b, c)
    p_one_sided = _scipy_stats.binom.cdf(k, n, 0.5)
    return min(1.0, 2.0 * p_one_sided)
