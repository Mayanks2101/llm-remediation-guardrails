"""
src/rg/signals.py — Part 2 (extended in Part 3)
-------------------------------------------------
Shared abnormal-service detector used by simulator tests and Gate B.

find_abnormal(df, alert_time, settings, patterns) → dict
parse_columns(columns, patterns)                  → dict

Rules:
- Recent window = last `recent_window_s` seconds before (and including) alert_time
- Baseline = every row BEFORE the recent window
- Robust z = (value - median_baseline) / (1.4826 * MAD_baseline)
- Only increases count (drops are not faults)
- A column is abnormal if z >= z_thr for >= frac_thr of recent points
- A service is abnormal if any of its columns is

Part 3 extension:
- find_abnormal() now also returns "detail" per service:
  {signal_name: {"z": float, "normal": float, "now": float}}
  where "now" is the median of recent values and "normal" is the baseline median.
  All existing keys (onset_time, max_z, signals) are unchanged.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


# ── Column parsing ────────────────────────────────────────────────

_SIGNAL_ALIASES = {"error": "errors"}

# Default regex patterns matching both simulator ({svc}_{cpu|mem|latency|errors})
# and RCAEval ({svc}_{cpu|mem|latency|latency-50|latency-90|error}).
DEFAULT_PATTERNS = [
    r"^(?P<service>.+)_(?P<signal>cpu|mem|latency|errors)$",
    r"^(?P<service>.+)_(?P<signal>latency)-\d+$",
    r"^(?P<service>.+)_(?P<signal>error)$",
]


def parse_columns(
    columns: list[str],
    patterns: list[str],
) -> dict[str, tuple[str, str]]:
    """
    Map column names to (service, signal) pairs using a list of regex patterns.

    Each pattern must have named groups ``(?P<service>...)`` and
    ``(?P<signal>...)``.

    Parameters
    ----------
    columns  : list of column names
    patterns : list of regex strings (first match wins)

    Returns
    -------
    dict  column_name -> (service, signal)
          Columns that match no pattern are omitted.
    """
    compiled = [re.compile(p) for p in patterns]
    result: dict[str, tuple[str, str]] = {}
    for col in columns:
        for pat in compiled:
            m = pat.match(col)
            if m:
                groups = m.groupdict()
                sig = _SIGNAL_ALIASES.get(groups["signal"], groups["signal"])
                result[col] = (groups["service"], sig)
                break
    return result


# ── Abnormal detector ─────────────────────────────────────────────

def find_abnormal(
    df: pd.DataFrame,
    alert_time: float,
    cfg: dict[str, Any],
    patterns: list[str],
) -> dict[str, dict[str, Any]]:
    """
    Detect abnormal services from a telemetry DataFrame.

    Parameters
    ----------
    df         : DataFrame with a 'time' column (Unix seconds) and metric columns
    alert_time : Unix timestamp of the alert
    cfg        : settings dict (from config.settings())
    patterns   : list of regex strings for parse_columns()

    Returns
    -------
    dict  service -> {
        "onset_time": float,   first recent timestamp with z >= z_thr
        "max_z":      float,   largest z seen in any column
        "signals":    list[str]  abnormal column names
        "detail":     dict       signal -> {"z": float, "normal": float, "now": float}
    }
    Only services with at least one abnormal column are included.
    The "detail" key is new in Part 3; all Part 2 keys remain unchanged.
    """
    recent_window_s: float = cfg.get("recent_window_s", 120)
    z_thr: float           = cfg.get("z_threshold", 4.0)
    frac_thr: float        = cfg.get("frac_threshold", 0.6)

    # Split into recent / baseline
    recent_mask   = (df["time"] > alert_time - recent_window_s) & (df["time"] <= alert_time)
    baseline_mask = df["time"] <= (alert_time - recent_window_s)

    recent_df   = df[recent_mask]
    baseline_df = df[baseline_mask]

    if recent_df.empty or baseline_df.empty:
        return {}

    # Parse columns  (skip 'time')
    metric_cols = [c for c in df.columns if c != "time"]
    col_map = parse_columns(metric_cols, patterns)

    # Per-service accumulator
    svc_abnormal: dict[str, dict[str, Any]] = {}

    for col, (svc, signal) in col_map.items():
        baseline_vals = baseline_df[col].values.astype(float)
        recent_vals   = recent_df[col].values.astype(float)
        recent_times  = recent_df["time"].values

        med = float(np.median(baseline_vals))
        mad = float(np.median(np.abs(baseline_vals - med)))
        scale = 1.4826 * mad
        if scale < 1e-8:
            # Constant or near-constant: use 1% of |median| as floor
            scale = max(1e-6, 0.01 * abs(med))

        z = (recent_vals - med) / scale

        # Only increases count
        z_pos = np.where(z > 0, z, 0.0)

        # Column abnormal if z >= z_thr for >= frac_thr of recent points
        above = z_pos >= z_thr
        frac_above = above.mean()

        # Build detail entry for this column (used by prompts.py for alert text)
        now_median = float(np.median(recent_vals))
        col_max_z  = float(z_pos.max())
        detail_entry = {"z": col_max_z, "normal": med, "now": now_median}

        if frac_above >= frac_thr:
            # Onset: first recent time where z >= z_thr
            onset_idx = int(np.argmax(above))
            onset_time = float(recent_times[onset_idx])

            if svc not in svc_abnormal:
                svc_abnormal[svc] = {
                    "onset_time": onset_time,
                    "max_z":      col_max_z,
                    "signals":    [col],
                    "detail":     {signal: detail_entry},
                }
            else:
                entry = svc_abnormal[svc]
                if onset_time < entry["onset_time"]:
                    entry["onset_time"] = onset_time
                if col_max_z > entry["max_z"]:
                    entry["max_z"] = col_max_z
                entry["signals"].append(col)
                if signal not in entry["detail"] or col_max_z > entry["detail"][signal]["z"]:
                    entry["detail"][signal] = detail_entry

    return svc_abnormal
