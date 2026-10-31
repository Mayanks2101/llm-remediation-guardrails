"""
src/rg/stats.py — Part 3
-------------------------
Statistical helpers for scoring tables.

wilson_interval(k, n, z=1.96) → (lo, hi)
"""

from __future__ import annotations

import math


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
