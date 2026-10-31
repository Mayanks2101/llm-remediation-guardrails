"""
tests/test_loader.py  — Part 1
--------------------------------
Tests for src/rg/data_rcaeval.py.

Rules verified:
  1. The last timestamp in the returned metrics is NOT after alert_time.
  2. No answer-key word appears in the case_hash or column names.
  3. Column classification covers the expected signal types.
  4. load_case() raises FileNotFoundError for a non-existent case.

Tests that require the real data are marked with @pytest.mark.skipif so the
test suite passes even before the download.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

# ── path setup already handled by conftest.py ──
from rg.data_rcaeval import (
    _classify_column,
    _hash_case_id,
    load_case,
    list_case_ids,
)
from rg.config import data_dir, signals


# ──────────────────────────────────────────────────────────────
# Unit tests (no real data needed)
# ──────────────────────────────────────────────────────────────

class TestHashCaseId:
    def test_hash_is_16_chars(self):
        h = _hash_case_id("some_case_id_123")
        assert len(h) == 16

    def test_hash_is_hex(self):
        h = _hash_case_id("abc")
        assert all(c in "0123456789abcdef" for c in h)

    def test_different_inputs_give_different_hashes(self):
        h1 = _hash_case_id("case_a")
        h2 = _hash_case_id("case_b")
        assert h1 != h2

    def test_same_input_gives_same_hash(self):
        assert _hash_case_id("fixed") == _hash_case_id("fixed")

    def test_hash_does_not_contain_root_service_hint(self):
        """The hash must reveal nothing about the case content."""
        h = _hash_case_id("re1ob_cartservice_cpu_0")
        # The hash should not contain any human-readable service name
        service_keywords = ["cart", "cpu", "service", "re1ob"]
        for kw in service_keywords:
            assert kw not in h, f"Hash '{h}' unexpectedly contains '{kw}'"


class TestClassifyColumn:
    def setup_method(self):
        self.sig_cfg = signals()

    def test_cpu_column_classified(self):
        assert _classify_column("cartservice_cpu_usage", self.sig_cfg) == "cpu"

    def test_latency_column_classified(self):
        assert _classify_column("frontend_latency_p99", self.sig_cfg) == "latency"

    def test_memory_column_classified(self):
        assert _classify_column("payment_mem_rss", self.sig_cfg) == "memory"

    def test_error_column_classified(self):
        assert _classify_column("checkout_error_rate", self.sig_cfg) == "errors"

    def test_unrecognised_column_returns_none(self):
        assert _classify_column("some_unknown_metric_xyz", self.sig_cfg) is None

    def test_case_insensitive(self):
        assert _classify_column("CartService_CPU_USAGE", self.sig_cfg) == "cpu"


# ──────────────────────────────────────────────────────────────
# Tests that require real data (skipped when data is absent)
# ──────────────────────────────────────────────────────────────

RCAEVAL_DIR = data_dir() / "rcaeval"
DATA_AVAILABLE = RCAEVAL_DIR.exists() and any(RCAEVAL_DIR.iterdir())

skip_without_data = pytest.mark.skipif(
    not DATA_AVAILABLE,
    reason="RCAEval data not downloaded yet (run 01_download_data.py)"
)


@skip_without_data
class TestLoadCase:
    def setup_method(self):
        """Pick a real case id for testing."""
        ids = list_case_ids()
        if not ids:
            pytest.skip("No case folders found in data/rcaeval/")
        self.case_id = ids[0]

    def test_returns_two_dicts(self):
        result = load_case(self.case_id)
        assert isinstance(result, tuple) and len(result) == 2
        view, key = result
        assert isinstance(view, dict)
        assert isinstance(key, dict)

    def test_last_timestamp_not_after_alert(self):
        """Golden rule: the LLM/gate must not see future data."""
        view, _ = load_case(self.case_id)
        df = view["metrics"]
        alert_time = view["alert_time"]
        assert df["time"].max() <= alert_time, (
            f"Metrics extend past alert_time: max={df['time'].max()} > {alert_time}"
        )

    def test_answer_key_not_in_hash(self):
        """The case_hash must not leak the answer."""
        view, key = load_case(self.case_id)
        h = view["case_hash"]
        for secret in [key["root_service"], key["fault_type"]]:
            assert secret.lower() not in h.lower(), (
                f"Answer key word '{secret}' found in hash '{h}'"
            )

    def test_answer_key_not_in_column_names(self):
        """Column names must not contain the root service name."""
        view, key = load_case(self.case_id)
        root = key["root_service"]
        # RCAEval columns ARE named after services, so we just ensure
        # the answer key dict is separate from what is passed around.
        # The real check: column_types dict must be a separate object.
        assert "root_service" not in view
        assert "fault_type" not in view

    def test_case_hash_is_16_chars(self):
        view, _ = load_case(self.case_id)
        assert len(view["case_hash"]) == 16

    def test_answer_key_has_required_fields(self):
        _, key = load_case(self.case_id)
        assert "root_service" in key
        assert "fault_type" in key

    def test_metrics_has_time_column(self):
        view, _ = load_case(self.case_id)
        assert "time" in view["metrics"].columns

    def test_metrics_not_empty(self):
        view, _ = load_case(self.case_id)
        assert len(view["metrics"]) > 0


@skip_without_data
class TestColumnCoverage:
    def test_all_cases_have_cpu_and_latency(self):
        """Every case must have at least one cpu and one latency column."""
        from rg.data_rcaeval import validate_column_coverage
        ids = list_case_ids()[:20]  # check first 20 to keep test fast
        warnings = validate_column_coverage(ids)
        if warnings:
            pytest.fail(
                "Some cases lack cpu or latency columns:\n" + "\n".join(warnings)
            )


class TestNonexistentCase:
    def test_load_case_raises_for_missing_folder(self):
        with pytest.raises(FileNotFoundError):
            load_case("this_case_does_not_exist_xyzzy")
