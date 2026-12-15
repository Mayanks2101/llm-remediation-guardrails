"""
tests/test_stats.py — Part 5
-------------------------------
Tests for stats.py helpers: holm, bootstrap_diff, wilson_interval, mcnemar_exact.
"""

from __future__ import annotations

import math
import pytest

from rg.stats import wilson_interval, mcnemar_exact, holm, bootstrap_diff


class TestHolm:
    def test_hand_example(self):
        """Holm on [0.01, 0.04, 0.20] with 3 comparisons."""
        # Sorted: 0.01 × 3, 0.04 × 2, 0.20 × 1 → cummax
        # 0.03, 0.08, 0.20
        raw = [0.01, 0.04, 0.20]
        adj = holm(raw)
        assert len(adj) == 3
        # First (smallest p) × 3 = 0.03
        # Second × 2 = 0.08, cummax → 0.08
        # Third × 1 = 0.20, cummax → 0.20
        assert abs(adj[0] - 0.03) < 1e-9
        assert abs(adj[1] - 0.08) < 1e-9
        assert abs(adj[2] - 0.20) < 1e-9

    def test_empty(self):
        assert holm([]) == []

    def test_all_significant_stays_ordered(self):
        """All very small p-values → adjusted still monotonically non-decreasing."""
        raw = [0.001, 0.002, 0.003]
        adj = holm(raw)
        assert adj[0] <= adj[1] <= adj[2]

    def test_capped_at_one(self):
        """Large p-value should be capped at 1."""
        raw = [0.5, 0.6, 0.9]
        adj = holm(raw)
        for v in adj:
            assert v <= 1.0

    def test_single_p(self):
        """Single p-value: adjusted = original."""
        adj = holm([0.03])
        assert abs(adj[0] - 0.03) < 1e-9

    def test_order_preserved(self):
        """Output order must match input order (not sorted order)."""
        # Input in reverse: [0.30, 0.05, 0.01]
        # Smallest is index 2 (0.01), largest index 0 (0.30)
        raw = [0.30, 0.05, 0.01]
        adj = holm(raw)
        assert len(adj) == 3
        # Adjusted for index 2 (rank 1): 0.01 × 3 = 0.03
        # Adjusted for index 1 (rank 2): 0.05 × 2 = 0.10
        # Adjusted for index 0 (rank 3): 0.30 × 1 = 0.30
        assert adj[2] < adj[1] < adj[0]  # still in order of original positions


class TestBootstrapDiff:
    def test_same_arrays_zero_diff(self):
        a = [0.5] * 100
        diff, lo, hi, p = bootstrap_diff(a, a, n=1000, seed=0)
        assert abs(diff) < 1e-9
        assert p > 0.5

    def test_clearly_different_low_p(self):
        """a all 1s, b all 0s → large diff, small p."""
        a = [1.0] * 100
        b = [0.0] * 100
        diff, lo, hi, p = bootstrap_diff(a, b, n=5000, seed=1)
        assert abs(diff - 1.0) < 0.01
        assert p < 0.001
        assert lo > 0.9

    def test_ci_contains_zero_for_null(self):
        """Random noise around 0 → CI should contain 0."""
        import numpy as np
        rng = np.random.default_rng(42)
        a = rng.normal(0, 1, 50).tolist()
        b = rng.normal(0, 1, 50).tolist()
        diff, lo, hi, p = bootstrap_diff(a, b, n=5000, seed=2)
        # Can't guarantee CI contains 0, but p should not be too small
        assert p > 0.01 or (lo <= 0.0 <= hi)

    def test_empty_returns_sensible(self):
        diff, lo, hi, p = bootstrap_diff([], [], seed=0)
        assert diff == 0.0 and p == 1.0

    def test_reproducible(self):
        a = [1, 0, 1, 1, 0] * 20
        b = [0, 0, 1, 0, 0] * 20
        r1 = bootstrap_diff(a, b, seed=99)
        r2 = bootstrap_diff(a, b, seed=99)
        assert r1 == r2

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError):
            bootstrap_diff([1, 2], [1, 2, 3])
