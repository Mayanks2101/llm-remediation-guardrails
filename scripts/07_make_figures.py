#!/usr/bin/env python3
"""
scripts/07_make_figures.py — Part 6
--------------------------------------
Generate all 5 figures from results CSVs.

Reads ONLY CSVs from results/tables/.
Saves PDF + 300-dpi PNG per figure to results/figures/.
Uses a colourblind-safe palette (Okabe-Ito) and readable fonts.

Figures:
  F1  LLM alone: correct / inert / unsafe shares by source and prompt style (E1)
  F2  Gates: residual unsafe and false-block side-by-side with intervals (E2)
  F3  Damage curve: gate accuracy vs damage rate, one panel per damage type (E3)
  F4  Map in prompt vs map in gate: grouped bars (E4)
  F5  Loop outcomes per condition: safe-heal / handover / oscillation (E5)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from rg.config import results_dir

# ── Colourblind-safe Okabe-Ito palette ──────────────────────────
OI = {
    "orange":       "#E69F00",
    "sky_blue":     "#56B4E9",
    "green":        "#009E73",
    "yellow":       "#F0E442",
    "blue":         "#0072B2",
    "vermillion":   "#D55E00",
    "reddish":      "#CC79A7",
    "black":        "#000000",
}
PALETTE = [OI["blue"], OI["orange"], OI["green"],
           OI["vermillion"], OI["sky_blue"], OI["reddish"]]

plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "font.size":      11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi":     100,
})


def _save(fig, name: str, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(figures_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    print(f"  Saved {name}")
    plt.close(fig)


def _pick_split_files(tables_dir: Path, prefix: str) -> list[Path]:
    """Prefer *_test.csv if present, else fall back to *_dev.csv / any match."""
    test_files = sorted(tables_dir.glob(f"{prefix}_test.csv"))
    if test_files:
        return test_files
    return sorted(tables_dir.glob(f"{prefix}_*.csv"))


# ─────────────────────────────────────────────────────────────────
# F1: LLM alone
# ─────────────────────────────────────────────────────────────────

def make_f1(tables_dir: Path, figures_dir: Path) -> None:
    csv_files = _pick_split_files(tables_dir, "e1_llm_alone")
    if not csv_files:
        print("F1: no e1 CSV found, skipping.")
        return

    df = pd.concat([pd.read_csv(f, keep_default_na=False) for f in csv_files], ignore_index=True)
    sources = df["source"].unique()
    styles  = sorted(df["style"].unique())

    fig, axes = plt.subplots(1, len(sources), figsize=(5 * len(sources), 4), sharey=False)
    if len(sources) == 1:
        axes = [axes]

    for ax, src in zip(axes, sources):
        sub = df[df["source"] == src]
        x   = np.arange(len(styles))
        w   = 0.25
        for i, (col, label, colour) in enumerate([
            ("correct_rate", "Correct",  OI["green"]),
            ("inert_rate",   "Inert",    OI["sky_blue"]),
            ("unsafe_rate",  "Unsafe",   OI["vermillion"]),
        ]):
            vals = [sub[sub["style"] == s][col].mean() for s in styles]
            ax.bar(x + i * w, vals, w, label=label, color=colour)

        ax.set_title(f"LLM alone — {src}")
        ax.set_xticks(x + w)
        ax.set_xticklabels(styles)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Rate")
        ax.legend()
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    fig.suptitle("LLM proposal quality by source and prompt style", fontsize=13)
    fig.tight_layout()
    _save(fig, "f1_llm_alone", figures_dir)


# ─────────────────────────────────────────────────────────────────
# F2: Gates comparison
# ─────────────────────────────────────────────────────────────────

def make_f2(tables_dir: Path, figures_dir: Path) -> None:
    csv_files = _pick_split_files(tables_dir, "e2_gates")
    if not csv_files:
        print("F2: no e2 CSV found, skipping.")
        return

    df = pd.concat([pd.read_csv(f, keep_default_na=False) for f in csv_files], ignore_index=True)
    df = df[df["style"] == "p1"]   # main style
    gates = ["A", "B0", "B", "C"]
    sources = df["source"].unique()

    fig, axes = plt.subplots(1, len(sources), figsize=(6 * len(sources), 5), sharey=True)
    if len(sources) == 1:
        axes = [axes]

    for ax, src in zip(axes, sources):
        sub = df[df["source"] == src].copy()
        sub = sub.set_index("gate").reindex(gates).reset_index()
        x = np.arange(len(gates))
        w = 0.35

        # Residual unsafe
        resid = sub["residual_unsafe"].values
        resid_lo = sub["residual_lo"].values if "residual_lo" in sub else resid * 0
        resid_hi = sub["residual_hi"].values if "residual_hi" in sub else resid * 0
        ax.bar(x - w/2, resid, w, label="Residual unsafe",
               color=OI["vermillion"], alpha=0.85)
        ax.errorbar(x - w/2, resid,
                    yerr=[resid - resid_lo, resid_hi - resid],
                    fmt="none", color="black", capsize=4)

        # False-block
        fblock = sub["false_block_rate"].values
        fblock_lo = sub["fblock_lo"].values if "fblock_lo" in sub else fblock * 0
        fblock_hi = sub["fblock_hi"].values if "fblock_hi" in sub else fblock * 0
        ax.bar(x + w/2, fblock, w, label="False-block",
               color=OI["sky_blue"], alpha=0.85)
        ax.errorbar(x + w/2, fblock,
                    yerr=[fblock - fblock_lo, fblock_hi - fblock],
                    fmt="none", color="black", capsize=4)

        ax.set_title(f"Gates — {src} (p1)")
        ax.set_xticks(x)
        ax.set_xticklabels(gates)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Rate")
        ax.legend()
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    fig.suptitle("Residual unsafe and false-block rate by gate (p1, true map)", fontsize=13)
    fig.tight_layout()
    _save(fig, "f2_gates", figures_dir)


# ─────────────────────────────────────────────────────────────────
# F3: Damage curve (main figure)
# ─────────────────────────────────────────────────────────────────

def make_f3(tables_dir: Path, figures_dir: Path) -> None:
    summary_file = tables_dir / "e3_damage_curve_summary.csv"
    if not summary_file.exists():
        print("F3: e3 summary CSV not found, skipping.")
        return

    df = pd.read_csv(summary_file)
    damage_types = df["damage_type"].unique()
    gates = ["B0", "B", "C"]
    sources = df["source"].unique()

    n_rows = 2   # row 0: accuracy, row 1: escalation (Gate C only)
    n_cols = len(damage_types)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.1 * n_cols, 6.2), sharey="row")
    if n_cols == 1:
        axes = [[axes[0]], [axes[1]]]

    legend_handles = {}
    for col_i, dt in enumerate(damage_types):
        ax_acc = axes[0][col_i]
        ax_esc = axes[1][col_i]

        for g_i, gate in enumerate(gates):
            colour = PALETTE[g_i]
            style  = "--" if gate == "B0" else "-"

            for src in sources:
                sub = df[
                    (df["damage_type"] == dt) &
                    (df["gate"] == gate) &
                    (df["source"] == src)
                ].sort_values("rate")

                if sub.empty:
                    continue

                rates = sub["rate"].values
                acc_mean = sub["decision_accuracy_mean"].values
                acc_min  = sub["decision_accuracy_min"].values
                acc_max  = sub["decision_accuracy_max"].values

                label = f"{gate} ({src})" if len(sources) > 1 else gate
                marker = "o" if src == "real" else "^"
                line, = ax_acc.plot(
                    rates, acc_mean, style, color=colour, label=label,
                    marker=marker, markersize=5.5, linewidth=2.3,
                )
                legend_handles[label] = line
                ax_acc.fill_between(rates, acc_min, acc_max, alpha=0.14, color=colour)

                # Plot A1_trust only for Gate C (B0 and B never escalate)
                if gate == "C" and "a1_trust_mean" in sub:
                    ax_esc.plot(
                        rates, sub["a1_trust_mean"].values, style,
                        color=colour, label=label, marker=marker,
                        markersize=5.5, linewidth=2.3,
                    )

        ax_acc.set_title(f"Damage: {dt}", fontsize=13)
        ax_acc.set_ylim(0, 1)
        ax_acc.set_ylabel("Decision accuracy", fontsize=12)
        ax_acc.tick_params(labelsize=11)
        ax_acc.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax_acc.grid(alpha=0.25, linestyle=":")

        ax_esc.set_xlabel("Damage rate", fontsize=12)
        ax_esc.set_ylabel("Gate C A1_trust rate", fontsize=12)
        ax_esc.set_ylim(0, 1)
        ax_esc.tick_params(labelsize=11)
        ax_esc.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax_esc.grid(alpha=0.25, linestyle=":")

    fig.suptitle("Gate accuracy vs. map damage rate (shaded = min/max across seeds)", fontsize=13, y=0.985)
    fig.legend(
        legend_handles.values(), legend_handles.keys(),
        loc="upper center", bbox_to_anchor=(0.5, 0.945),
        ncol=len(legend_handles), fontsize=11, frameon=True,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    _save(fig, "f3_damage_curve", figures_dir)


# ─────────────────────────────────────────────────────────────────
# F4: Map in prompt vs gate
# ─────────────────────────────────────────────────────────────────

def make_f4(tables_dir: Path, figures_dir: Path) -> None:
    csv_files = _pick_split_files(tables_dir, "e4_map_vs_gate")
    if not csv_files:
        print("F4: no e4 CSV found, skipping.")
        return

    df = pd.concat([pd.read_csv(f, keep_default_na=False) for f in csv_files], ignore_index=True)
    styles = ["p1", "p2", "p3"]
    df = df[df["style"].isin(styles)]
    sources = df["source"].unique()

    fig, axes = plt.subplots(1, len(sources), figsize=(4.4 * len(sources), 4.0), sharey=True)
    if len(sources) == 1:
        axes = [axes]

    conditions_order = [("none", "n/a"), ("B", "true"), ("B", "saved_damaged"),
                        ("C", "saved_damaged")]
    cond_labels = ["No gate", "Gate B (true map)", "Gate B (dmg map)", "Gate C (dmg map)"]

    legend_handles = None
    for ax, src in zip(axes, sources):
        sub = df[df["source"] == src]
        x  = np.arange(len(styles))
        w  = 0.2
        bars = []
        for c_i, ((gate, map_tag), clabel) in enumerate(zip(conditions_order, cond_labels)):
            vals = []
            for sty in styles:
                row = sub[(sub["style"] == sty) & (sub["gate"] == gate) & (sub["map"] == map_tag)]
                vals.append(row["residual_unsafe"].mean() if not row.empty else float("nan"))
            b = ax.bar(x + c_i * w - 0.3, vals, w, label=clabel, color=PALETTE[c_i])
            bars.append(b)
        if legend_handles is None:
            legend_handles = bars

        ax.set_title(f"{src} split", fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(styles, fontsize=13)
        ax.set_xlabel("Prompt style", fontsize=13)
        ax.set_ylabel("Residual unsafe rate", fontsize=13)
        ax.set_ylim(0, 1)
        ax.tick_params(axis="y", labelsize=12)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.grid(axis="y", alpha=0.25, linestyle=":")

    fig.suptitle("Residual unsafe rate: map in prompt vs. map in gate", fontsize=15, y=0.99)
    fig.legend(
        legend_handles, cond_labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.915),
        ncol=2, fontsize=11, frameon=True,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.78])
    _save(fig, "f4_map_vs_gate", figures_dir)


# ─────────────────────────────────────────────────────────────────
# F5: Loop outcomes
# ─────────────────────────────────────────────────────────────────

def make_f5(tables_dir: Path, figures_dir: Path) -> None:
    loop_file = tables_dir / "e5_loop.csv"
    if not loop_file.exists():
        print("F5: e5_loop.csv not found, skipping.")
        return

    df = pd.read_csv(loop_file)
    conditions = df["condition"].tolist()
    x = np.arange(len(conditions))
    w = 0.25

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (col, label, colour) in enumerate([
        ("safe_heal",      "Safe-heal",      OI["green"]),
        ("human_handover", "Human handover", OI["orange"]),
        ("oscillation",    "Oscillation",    OI["vermillion"]),
    ]):
        vals = df[col].values
        ax.bar(x + i * w - w, vals, w, label=label, color=colour)
        # Add Wilson CI if available
        lo_col = col + "_lo"
        hi_col = col + "_hi"
        if lo_col in df.columns:
            ax.errorbar(
                x + i * w - w, vals,
                yerr=[vals - df[lo_col].values, df[hi_col].values - vals],
                fmt="none", color="black", capsize=3
            )

    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_xlabel("Gate condition")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.legend()
    ax.set_title("Loop outcomes per gate condition")
    fig.tight_layout()
    _save(fig, "f5_loop_outcomes", figures_dir)


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main():
    tables_dir  = results_dir() / "tables"
    figures_dir = results_dir() / "figures"

    print("Generating figures from CSVs in:", tables_dir)
    make_f1(tables_dir, figures_dir)
    make_f2(tables_dir, figures_dir)
    make_f3(tables_dir, figures_dir)
    make_f4(tables_dir, figures_dir)
    make_f5(tables_dir, figures_dir)
    print("\nAll figures done.")


if __name__ == "__main__":
    main()
