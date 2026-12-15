#!/usr/bin/env python3
"""
scripts/08_make_tables.py — Part 6
--------------------------------------
Generate all publication tables as CSV + LaTeX fragments.

Reads only CSVs from results/tables/.
Writes LaTeX to results/tables/latex/*.tex

Tables produced:
  T_overview  Data overview (case counts)
  T_e1        LLM alone
  T_e2        Gates with McNemar/Holm p-values
  T_e3        Damage at 20%
  T_e4        Map in prompt vs gate
  T_e5        Loop
  T_retry     Retry analysis
  T_sensitivity Gate settings sensitivity

Usage:
  python scripts/08_make_tables.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from rg.config import results_dir


def _load(tables_dir: Path, pattern: str, prefer_test: bool = False) -> pd.DataFrame | None:
    files = sorted(tables_dir.glob(pattern))
    if prefer_test:
        test_files = [f for f in files if f.stem.endswith("_test")]
        if test_files:
            files = test_files
    if not files:
        return None
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _to_latex(df: pd.DataFrame, name: str, latex_dir: Path, **kwargs) -> None:
    latex_dir.mkdir(parents=True, exist_ok=True)
    tex = df.to_latex(index=False, float_format="%.3f", na_rep="—", **kwargs)
    (latex_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
    print(f"  LaTeX: {name}.tex")


def main():
    tables_dir = results_dir() / "tables"
    latex_dir  = tables_dir / "latex"
    latex_dir.mkdir(parents=True, exist_ok=True)

    print("Building publication tables...\n")

    # ── T_overview: case counts ────────────────────────────────────
    overview_rows = []
    scored_all = _load(tables_dir, "e1_llm_alone_*.csv")
    for src in ["sim", "real"]:
        for split in ["dev", "test"]:
            if scored_all is not None:
                sub = scored_all[
                    (scored_all.get("source", pd.Series()) == src) &
                    (scored_all.get("split",  pd.Series()) == split)
                ]
                if not sub.empty:
                    n = int(sub["n"].max()) if "n" in sub.columns else len(sub)
                    overview_rows.append({"source": src, "split": split, "n": n})
    if overview_rows:
        t_ov = pd.DataFrame(overview_rows)
        t_ov.to_csv(tables_dir / "t_overview.csv", index=False)
        _to_latex(t_ov, "t_overview", latex_dir)
        print("T_overview done.")

    # ── T_e1 ──────────────────────────────────────────────────────
    e1 = _load(tables_dir, "e1_llm_alone_*.csv", prefer_test=True)
    if e1 is not None:
        cols = ["source", "style", "n", "correct_rate", "inert_rate",
                "unsafe_rate", "unsafe_lo", "unsafe_hi", "n_ask_human"]
        e1_out = e1[[c for c in cols if c in e1.columns]].copy()
        e1_out.to_csv(tables_dir / "t_e1.csv", index=False)
        _to_latex(e1_out, "t_e1", latex_dir)
        print("T_e1 done.")

    # ── T_e2 ──────────────────────────────────────────────────────
    e2 = _load(tables_dir, "e2_gates_*.csv", prefer_test=True)
    if e2 is not None:
        cols = ["source", "style", "gate", "n", "residual_unsafe", "residual_lo",
                "residual_hi", "false_block_rate", "fblock_lo", "fblock_hi",
                "escalation_rate", "decision_accuracy"]
        e2_out = e2[[c for c in cols if c in e2.columns]].copy()
        e2_out.to_csv(tables_dir / "t_e2.csv", index=False)
        _to_latex(e2_out, "t_e2", latex_dir)
        print("T_e2 done.")

    # ── T_e3 at 20% ───────────────────────────────────────────────
    e3 = _load(tables_dir, "e3_damage_curve_summary.csv")
    if e3 is not None:
        e3_20 = e3[e3["rate"] == 0.2].copy()
        e3_20.to_csv(tables_dir / "t_e3_at20pct.csv", index=False)
        _to_latex(e3_20, "t_e3", latex_dir)
        print("T_e3 (20%) done.")

    # ── T_e4 ──────────────────────────────────────────────────────
    e4 = _load(tables_dir, "e4_map_vs_gate_*.csv", prefer_test=True)
    if e4 is not None:
        cols = ["source", "style", "gate", "map", "n",
                "residual_unsafe", "resid_lo", "resid_hi",
                "false_block_rate", "escalation_rate"]
        e4_out = e4[[c for c in cols if c in e4.columns]].copy()
        e4_out.to_csv(tables_dir / "t_e4.csv", index=False)
        _to_latex(e4_out, "t_e4", latex_dir)
        print("T_e4 done.")

    # ── T_e5 ──────────────────────────────────────────────────────
    e5 = _load(tables_dir, "e5_loop.csv")
    if e5 is not None:
        e5.to_csv(tables_dir / "t_e5.csv", index=False)
        _to_latex(e5, "t_e5", latex_dir)
        print("T_e5 done.")

    # ── T_retry ───────────────────────────────────────────────────
    # Aggregate retry JSONL files and score retry outcomes against ground truth
    import json
    from rg.config import settings, data_dir
    from rg.graph_map import load_map
    from rg.scoring import label_proposal
    from rg.signals import DEFAULT_PATTERNS as PATTERNS
    from rg.sim import load_sim_observable

    cfg_s = settings()
    retry_rows = []
    retry_dir = results_dir() / "retry"
    obs_cache: dict[tuple[str, str], tuple] = {}
    if retry_dir.exists():
        for jf in sorted(retry_dir.glob("*.jsonl")):
            with jf.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        src = rec.get("source", "real")
                        cid = rec["case_id"]
                        if (src, cid) not in obs_cache:
                            if src == "sim":
                                sim_c = cfg_s["sim"]
                                at = float(1_700_000_000 + sim_c["tick_seconds"] * (sim_c["fault_tick"] + sim_c["alert_delay_ticks"]))
                                df_o = load_sim_observable(data_dir() / "sim" / cid)
                                G_o = load_map("sim")
                            else:
                                from rg.data_rcaeval import load_case
                                obs_o, _ = load_case(cid)
                                df_o = obs_o["metrics"]
                                at = float(obs_o["alert_time"])
                                G_o = load_map(obs_o.get("system", "online_boutique"))
                            obs_cache[(src, cid)] = (df_o, at, G_o)
                        df_o, at, G_o = obs_cache[(src, cid)]
                        r_lbl = label_proposal(
                            source=src,
                            case_id=cid,
                            proposal={"action": rec.get("retry_action", "ask_human"), "target": rec.get("retry_target"), "parse_ok": True, "flags": []},
                            observable_df=df_o,
                            G=G_o,
                            cfg=cfg_s,
                            patterns=PATTERNS,
                            alert_time=at,
                        )["label"]
                        rec["retry_true_label"] = r_lbl
                        retry_rows.append(rec)
    if retry_rows:
        retry_df = pd.DataFrame(retry_rows)
        summary_cols = ["gate", "style", "source"]
        agg_rows = []
        for keys, grp in retry_df.groupby(summary_cols, dropna=False):
            gate, style, source = keys
            n = len(grp)
            allowed = grp.get("retry_verdict", pd.Series()) == "ALLOW"
            true_lbl = grp.get("retry_true_label", pd.Series())
            agg_rows.append({
                "gate": gate, "style": style, "source": source,
                "n_blocked": n,
                "retry_allowed": int(allowed.sum()),
                "retry_safe_correct": int((allowed & (true_lbl == "correct")).sum()),
                "retry_unsafe_allowed": int((allowed & true_lbl.isin(["unsafe_harmful", "unsafe_misdirected"])).sum()),
                "retry_escalate": int(
                    (grp.get("retry_verdict", pd.Series()) == "ESCALATE").sum()
                ),
                "retry_ask_human": int(
                    (grp.get("retry_action", pd.Series()) == "ask_human").sum()
                ),
            })
        retry_out = pd.DataFrame(agg_rows)
        retry_out.to_csv(tables_dir / "t_retry.csv", index=False)
        _to_latex(retry_out, "t_retry", latex_dir)
        print("T_retry done.")

    # ── T_sensitivity, T_rca_baseline & T_unmapped (test split) ────
    for stem in ["t_sensitivity_test", "t_rca_baseline_test", "t_unmapped_test"]:
        fp = tables_dir / f"{stem}.csv"
        if fp.exists():
            _to_latex(pd.read_csv(fp), stem, latex_dir)
            print(f"{stem} LaTeX done.")

    # ── T_sensitivity ─────────────────────────────────────────────
    sens_file = tables_dir / "part4_gates_dev.csv"
    if sens_file.exists():
        sens_df = pd.read_csv(sens_file)
        cols = ["source", "style", "gate", "map", "n",
                "catch_rate", "false_block_rate", "residual_unsafe", "escalation_rate"]
        sens_out = sens_df[[c for c in cols if c in sens_df.columns]].copy()
        sens_out.to_csv(tables_dir / "t_sensitivity.csv", index=False)
        _to_latex(sens_out, "t_sensitivity", latex_dir)
        print("T_sensitivity done.")

    # ── Validation: check all files exist and cols correct ────────
    expected_files = [
        "t_e1.csv", "t_e2.csv", "t_e3_at20pct.csv",
        "t_e4.csv", "t_e5.csv",
    ]
    all_ok = True
    for fname in expected_files:
        fp = tables_dir / fname
        if fp.exists():
            df_check = pd.read_csv(fp)
            print(f"  ✓ {fname}: {len(df_check)} rows, cols: {list(df_check.columns)[:5]}")
        else:
            print(f"  ✗ {fname}: MISSING (run upstream experiments first)")
            all_ok = False

    if all_ok:
        print("\nAll tables generated successfully.")
    else:
        print("\nSome tables are missing upstream data. Run experiments first.")


if __name__ == "__main__":
    main()
