"""
src/rg/data_rcaeval.py  — Part 1
---------------------------------
Loads a single RCAEval RE1 case and returns:
  - case_view : dict with metrics (DataFrame), hashed case_id, system name
  - answer_key: dict with root_service, fault_type   (NEVER passed to LLM/gates)

Real dataset structure (confirmed by hand-inspection, 2026-10-24):
  data/rcaeval/cases.parquet         <- master index (735 rows, 22 cols)
  data/rcaeval/<case>/
      metrics.parquet                <- time-series; time col is Unix epoch
      inject_time.txt                <- Unix timestamp of fault injection

  Key columns in cases.parquet:
      case                 case folder name (= case_id)
      dataset              RE1-OB, RE1-SS, RE1-TT, …
      suite                RE1, RE2, RE3
      system               ob / ss / tt
      system_name          "Online Boutique" / "Sock Shop" / "Train Ticket"
      root_cause_service   e.g. "adservice"
      fault                cpu / mem / delay / loss / disk / socket
      inject_time          Unix timestamp (int)
      time_start           Unix timestamp of first metric row
      time_end             Unix timestamp of last metric row

  Metric column naming: {service}_{signal_type}
  e.g.  adservice_cpu, cartservice_mem, paymentservice_latency_p99

Golden rule: this file must NOT import scoring.py.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from .config import data_dir, settings, signals

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────

# We only use RE1, OB and SS cases.  Disk fault has no matching action.
SUPPORTED_SUITES = {"RE1"}
SUPPORTED_SYSTEMS = {"ob", "ss"}
EXCLUDED_FAULTS = {"disk", "socket", "f1", "f2", "f3", "f4", "f5"}


# ──────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────

def _rcaeval_dir() -> Path:
    return data_dir() / "rcaeval"


_cases_cache: pd.DataFrame | None = None


def _load_cases_index() -> pd.DataFrame:
    """Load cases.parquet (cached after first call)."""
    global _cases_cache
    if _cases_cache is not None:
        return _cases_cache

    path = _rcaeval_dir() / "cases.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"cases.parquet not found at {path}. "
            "Run scripts/01_download_data.py first."
        )
    _cases_cache = pd.read_parquet(path)
    return _cases_cache


def _hash_case_id(case_id: str) -> str:
    """Return a short, opaque 16-char hash — reveals nothing about the case."""
    return hashlib.sha256(case_id.encode()).hexdigest()[:16]


def _classify_column(col: str, signal_cfg: dict[str, list[str]]) -> str | None:
    """
    Return the signal type for a column name, or None if unclassified.
    First match wins (order in signals.yaml matters).
    """
    col_lower = col.lower()
    for signal_type, patterns in signal_cfg.items():
        for pat in patterns:
            if pat.lower() in col_lower:
                return signal_type
    return None


def _extract_service_from_col(col: str) -> str:
    """
    Extract service name from a RCAEval metric column name.

    Examples
    --------
    'adservice_cpu'          → 'adservice'
    'cartservice_latency-50' → 'cartservice'
    'frontend-external_error'→ 'frontend-external'
    'paymentservice_mem'     → 'paymentservice'
    """
    # Signal keywords that always appear after the service name
    # Order matters: check longer/more specific ones first
    signal_keywords = [
        "_latency",  # catches _latency, _latency-50, _latency-90
        "_error",
        "_cpu",
        "_mem",
        "_loss",
        "_delay",
    ]
    col_lower = col.lower()
    for kw in signal_keywords:
        idx = col_lower.find(kw)
        if idx > 0:
            return col[:idx]
    # Fallback: split on last underscore
    parts = col.rsplit("_", 1)
    return parts[0] if len(parts) == 2 else col


# ──────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────

def load_case(case_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Load one RCAEval case.

    Parameters
    ----------
    case_id : str
        The folder name of the case (e.g. 're1ob_adservice_cpu_1').

    Returns
    -------
    case_view : dict
        {
          'case_hash'   : str           — opaque 16-char hash, safe to log
          'system'      : str           — 'online_boutique' or 'sock_shop'
          'metrics'     : pd.DataFrame  — time + all metric cols, up to alert_time
          'alert_time'  : float         — Unix timestamp of the simulated alert
          'column_types': dict[str,str] — col_name -> signal type
          'services'    : list[str]     — unique service names in this case
        }
    answer_key : dict
        {
          'root_service': str
          'fault_type'  : str
        }
        ⚠️  Never pass this to the LLM or any gate.
    """
    cfg = settings()
    sig_cfg = signals()

    rcaeval_root = _rcaeval_dir()
    case_path = rcaeval_root / case_id

    if not case_path.is_dir():
        raise FileNotFoundError(f"Case folder not found: {case_path}")

    # ── 1. Inject time (Unix epoch, from inject_time.txt) ──────
    inject_file = case_path / "inject_time.txt"
    if not inject_file.exists():
        raise FileNotFoundError(f"inject_time.txt missing in {case_path}")
    inject_time = float(inject_file.read_text().strip())

    alert_delay_s = cfg["alert_delay_min"] * 60
    alert_time = inject_time + alert_delay_s

    # ── 2. Metrics (metrics.parquet) ────────────────────────────
    metrics_path = case_path / "metrics.parquet"
    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics.parquet missing in {case_path}")

    metrics_df = pd.read_parquet(metrics_path)

    # The 'time' column is absolute Unix epoch
    if "time" not in metrics_df.columns:
        raise ValueError(f"'time' column missing in {metrics_path}")

    # Clamp to alert_time (strictly ≤ alert_time)
    metrics_before_alert = metrics_df[metrics_df["time"] <= alert_time].copy()

    # If all rows are before inject (very short or badly aligned), take everything up to inject+2min
    if len(metrics_before_alert) == 0:
        metrics_before_alert = metrics_df.copy()

    # ── 3. Classify columns ──────────────────────────────────────
    non_time_cols = [c for c in metrics_before_alert.columns if c != "time"]
    col_types: dict[str, str] = {}
    for col in non_time_cols:
        t = _classify_column(col, sig_cfg)
        if t is not None:
            col_types[col] = t

    # Extract unique service names from column names
    services = sorted({_extract_service_from_col(c) for c in non_time_cols})

    # ── 4. Answer key from cases.parquet ─────────────────────────
    idx = _load_cases_index()
    row_mask = idx["case"] == case_id
    if not row_mask.any():
        raise KeyError(f"case_id '{case_id}' not found in cases.parquet")
    row = idx[row_mask].iloc[0]

    # Normalise system name
    sys_short = str(row.get("system", "")).lower()
    if sys_short == "ob":
        system = "online_boutique"
    elif sys_short == "ss":
        system = "sock_shop"
    else:
        system = str(row.get("system_name", sys_short))

    case_view: dict[str, Any] = {
        "case_hash": _hash_case_id(case_id),
        "system": system,
        "metrics": metrics_before_alert.reset_index(drop=True),
        "alert_time": alert_time,
        "column_types": col_types,
        "services": services,
    }

    answer_key: dict[str, Any] = {
        "root_service": str(row.get("root_cause_service", "")),
        "fault_type": str(row.get("fault", "")),
    }

    return case_view, answer_key


def list_case_ids(
    system: str | None = None,
    suite: str = "RE1",
    exclude_faults: set[str] | None = None,
) -> list[str]:
    """
    Return case IDs available locally, optionally filtered.

    Parameters
    ----------
    system : 'online_boutique', 'sock_shop', or None (both).
    suite  : 'RE1' (default), 'RE2', 'RE3', or None (all).
    exclude_faults : set of fault names to skip (default: EXCLUDED_FAULTS).
    """
    if exclude_faults is None:
        exclude_faults = EXCLUDED_FAULTS

    rcaeval_root = _rcaeval_dir()
    if not rcaeval_root.exists():
        return []

    # Use the index to get validated IDs
    try:
        idx = _load_cases_index()
    except FileNotFoundError:
        # Fall back to folder names
        return sorted(
            p.name for p in rcaeval_root.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )

    mask = pd.Series([True] * len(idx))

    if suite:
        mask &= idx["suite"] == suite

    if system == "online_boutique":
        mask &= idx["system"] == "ob"
    elif system == "sock_shop":
        mask &= idx["system"] == "ss"
    else:
        mask &= idx["system"].isin(["ob", "ss"])

    if exclude_faults:
        mask &= ~idx["fault"].isin(exclude_faults)

    # Only include cases whose folders actually exist locally
    all_ids = idx[mask]["case"].tolist()
    local_ids = [c for c in all_ids if (rcaeval_root / c).is_dir()]
    return sorted(local_ids)


def validate_column_coverage(case_ids: list[str]) -> list[str]:
    """
    For each case, verify at least one cpu column AND one latency column exist.
    Returns a list of warning messages (empty = all clear).
    """
    warnings: list[str] = []
    for cid in case_ids:
        try:
            view, _ = load_case(cid)
        except Exception as exc:
            warnings.append(f"{cid}: load error — {exc}")
            continue

        types = set(view["column_types"].values())
        if "cpu" not in types:
            warnings.append(f"{cid}: no cpu column found")
        if "latency" not in types:
            warnings.append(f"{cid}: no latency column found (may be ok for cpu/mem faults)")

    return warnings
