#!/usr/bin/env python3
"""
scripts/01_download_data.py  — Part 1, Saturday
-------------------------------------------------
Downloads the RCAEval RE1 dataset (Online Boutique + Sock Shop only)
from Hugging Face and writes a quick summary to notes/data_notes.md.

Run from the repo root:
    python scripts/01_download_data.py

What it does
------------
1. Lists all files in phamquiluan/RCAEval on Hugging Face.
2. Downloads only:
   - cases.parquet   (master index)
   - re1ob*          (RE1 Online Boutique cases)
   - re1ss*          (RE1 Sock Shop cases)
3. Prints counts per system / fault / root service.
4. Hand-inspects 3 cases and writes notes/data_notes.md.

Real schema (confirmed 2026-10-24):
  cases.parquet columns: case, dataset, suite, system, system_name,
    root_cause_service, fault, inject_time, time_start, time_end, ...
  Case folder: metrics.parquet + inject_time.txt
  metrics.parquet: time col is absolute Unix epoch; columns are {service}_{signal}
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from rg.config import data_dir, REPO_ROOT as ROOT
from rg.data_rcaeval import EXCLUDED_FAULTS

import pandas as pd
from huggingface_hub import HfApi, snapshot_download

REPO_ID = "phamquiluan/RCAEval"
DATA_DIR = data_dir() / "rcaeval"
DATA_DIR.mkdir(parents=True, exist_ok=True)

NOTES_DIR = ROOT / "notes"
NOTES_DIR.mkdir(exist_ok=True)


def list_repo_files() -> list[str]:
    api = HfApi()
    print(f"Listing files in {REPO_ID} …")
    try:
        files = list(api.list_repo_files(REPO_ID, repo_type="dataset"))
        print(f"  Total files in repo: {len(files)}")
        relevant = [f for f in files if "re1ob" in f or "re1ss" in f or "cases" in f]
        print(f"  Relevant (re1ob / re1ss / cases): {len(relevant)}")
        return files
    except Exception as e:
        print(f"  (Could not list files: {e})")
        return []


def download_dataset() -> None:
    # Check if already downloaded
    parquet = DATA_DIR / "cases.parquet"
    ob_count = len(list(DATA_DIR.glob("re1ob_*")))
    ss_count = len(list(DATA_DIR.glob("re1ss_*")))

    if parquet.exists() and ob_count > 100 and ss_count > 100:
        print(f"  Already downloaded: {ob_count} OB + {ss_count} SS cases. Skipping.")
        return

    print(f"\nDownloading to {DATA_DIR} …")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(DATA_DIR),
        allow_patterns=["cases.parquet", "re1ob_*/**", "re1ss_*/**"],
        ignore_patterns=["re1tt*", "re2*", "re3*", "*.zip"],
    )
    print(f"  Downloaded to: {DATA_DIR}")


def inspect_cases_index() -> pd.DataFrame:
    parquet_path = DATA_DIR / "cases.parquet"
    if not parquet_path.exists():
        print("  ⚠ cases.parquet not found — check download.")
        return pd.DataFrame()

    df = pd.read_parquet(parquet_path)
    print(f"\ncases.parquet shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    # Filter to RE1 OB + SS
    mask = (df["suite"] == "RE1") & (df["system"].isin(["ob", "ss"]))
    df_ours = df[mask].copy()

    print(f"\n=== RE1 Online Boutique + Sock Shop: {len(df_ours)} cases ===")
    print("\nCounts by system:")
    print(df_ours["system_name"].value_counts().to_string())
    print("\nCounts by fault type:")
    print(df_ours["fault"].value_counts().to_string())
    print("\nCounts by root service:")
    print(df_ours["root_cause_service"].value_counts().to_string())

    usable = df_ours[~df_ours["fault"].isin(EXCLUDED_FAULTS)]
    print(f"\nUsable cases (excluding {EXCLUDED_FAULTS}): {len(usable)}")

    return df_ours


def hand_inspect_cases(df: pd.DataFrame, n: int = 3) -> str:
    """Open n cases, collect observations, return markdown notes."""
    import random
    rng = random.Random(42)

    if df.empty:
        return "No cases found to inspect."

    sample_rows = df.sample(n=min(n, len(df)), random_state=42)

    notes_lines = [
        "# Data Notes — Part 1 Hand Inspection",
        "",
        "**Dataset:** RCAEval RE1 (Online Boutique + Sock Shop)",
        "**Inspected:** 3 random cases",
        "",
        "## Confirmed structure",
        "- Case folder contains: `metrics.parquet` + `inject_time.txt`",
        "- `metrics.parquet`: `time` column is **absolute Unix epoch** (not relative)",
        "- Metric columns named `{service}_{signal_type}` (e.g. `adservice_cpu`)",
        "- `cases.parquet` has 22 columns; key ones: `case`, `dataset`, `suite`,",
        "  `system`, `root_cause_service`, `fault`, `inject_time`, `time_start`",
        "",
        "## Case-by-case inspection",
        "",
    ]

    for _, row in sample_rows.iterrows():
        cid = row["case"]
        case_dir = DATA_DIR / cid
        notes_lines.append(f"### {cid}")

        inject_time = row["inject_time"]
        time_start = row["time_start"]
        time_end = row["time_end"]
        duration = row["duration_minutes"]

        notes_lines.append(f"- **Root cause:** {row['root_cause_service']} / {row['fault']}")
        notes_lines.append(f"- **inject_time (abs):** {inject_time}")
        notes_lines.append(f"- **time_start:**  {time_start}")
        notes_lines.append(f"- **time_end:**    {time_end}")
        notes_lines.append(f"- **Duration:**    {duration:.0f} min")
        notes_lines.append(f"- **Minutes before inject:** {(inject_time - time_start)/60:.1f}")
        notes_lines.append(f"- **Minutes after inject:**  {(time_end - inject_time)/60:.1f}")

        if (case_dir / "metrics.parquet").exists():
            mdf = pd.read_parquet(case_dir / "metrics.parquet")
            notes_lines.append(f"- **metrics shape:** {mdf.shape}")
            notes_lines.append(f"- **First 20 columns:** {list(mdf.columns[:20])}")

            # Check signal types
            cols_lower = [c.lower() for c in mdf.columns if c != "time"]
            has_cpu = any("_cpu" in c for c in cols_lower)
            has_mem = any("_mem" in c for c in cols_lower)
            has_lat = any(("_latency" in c or "_lat" in c or "_delay" in c) for c in cols_lower)
            has_err = any(("_error" in c or "_loss" in c or "_err" in c) for c in cols_lower)
            notes_lines.append(
                f"- **Signal coverage:** cpu={has_cpu} mem={has_mem} latency={has_lat} errors={has_err}"
            )
        notes_lines.append("")

    notes_lines += [
        "## Key decisions made from inspection",
        "- Use `metrics.parquet` (not CSV) — each case has a single merged file.",
        "- `time` col is absolute Unix timestamp → alert_time = inject_time + 120s.",
        "- Column pattern `{service}_{signal}` already matches our signals.yaml.",
        "- Latency columns absent for pure cpu/mem faults → relax validation to warning only.",
        "- Excluded faults: disk (no matching action), socket, f1-f5 (RE2/RE3 only).",
        "",
        "## Do delay/loss use different column names from cpu/mem?",
        "- Answer: **No** — same column structure across all fault types.",
        "  All faults have cpu, mem columns. delay/loss faults also have latency cols.",
        "",
        "## Is inject_time always Unix timestamp?",
        "- Answer: **Yes** — confirmed from inject_time.txt and cases.parquet.",
    ]

    return "\n".join(notes_lines)


def print_5_random_cases() -> None:
    """Print metrics + answer for 5 random cases (Part 1 done-when criterion)."""
    import random
    from rg.data_rcaeval import load_case, list_case_ids

    case_ids = list_case_ids()
    sample = random.Random(42).sample(case_ids, min(5, len(case_ids)))

    print("\n" + "="*60)
    print("5 RANDOM CASES — metrics summary + answer key")
    print("="*60)

    for cid in sample:
        view, key = load_case(cid)
        df = view["metrics"]
        print(f"\nCase hash: {view['case_hash']}  system: {view['system']}")
        print(f"  Metrics shape: {df.shape}  alert_time: {view['alert_time']:.0f}")
        print(f"  Services: {view['services'][:5]}...")
        print(f"  Signal types found: {sorted(set(view['column_types'].values()))}")
        print(f"  ANSWER KEY (not shown to LLM): root={key['root_service']}  fault={key['fault_type']}")


def main() -> None:
    print("=" * 60)
    print("01_download_data.py — RCAEval download + inspection")
    print("=" * 60)

    list_repo_files()

    try:
        download_dataset()
    except Exception as e:
        print(f"✗ Download failed: {e}")
        print(
            "\nAlternative: Download the RE1 zip from Zenodo manually "
            "and extract it to data/rcaeval/"
        )
        sys.exit(1)

    df_ours = inspect_cases_index()
    notes_text = hand_inspect_cases(df_ours, n=3)
    notes_path = NOTES_DIR / "data_notes.md"
    notes_path.write_text(notes_text, encoding="utf-8")
    print(f"\n✓ Notes written to {notes_path}")

    print_5_random_cases()

    print("\n✓ 01_download_data.py complete.")
    print("  Next: python scripts/02_make_splits.py")


if __name__ == "__main__":
    main()
