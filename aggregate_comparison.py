"""Aggregate per-strategy sweep KPIs into summary/comparison.csv + visual table.

Reads the sweep CSVs produced by sweep_*.py and concatenates them under a
unified schema with a `strategy` discriminator. Writes:
  - summary/comparison.csv                   (full sweep, all configs)
  - summary/comparison_best_per_strategy.csv (best Sharpe per strategy)
  - summary/comparison_table.png             (visual summary table)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "summary"

SOURCES = {
    "covered_call":    ("sweep.csv",               "delta"),
    "covered_put":     ("sweep_put.csv",           "abs_delta"),
    "short_straddle":  ("sweep_straddle.csv",      "abs_delta"),
    "long_straddle":   ("sweep_long_straddle.csv", "abs_delta"),
    "iron_condor":     ("sweep_iron_condor.csv",   "short_delta"),
}

COMMON = ["freq_days", "delta", "total_return", "cagr", "vol",
          "sharpe", "max_dd", "n_trades", "avg_premium_pct"]


def _load(strategy: str, filename: str, delta_col: str) -> pd.DataFrame:
    df = pd.read_csv(RESULTS / filename).rename(columns={delta_col: "delta"})

    if strategy == "iron_condor":
        df = df.rename(columns={
            "avg_net_credit_pct": "avg_premium_pct",
            "call_breach_rate":   "call_assignment_rate",
            "put_breach_rate":    "put_assignment_rate",
        })
    elif strategy in ("covered_call", "covered_put"):
        df["call_assignment_rate"] = df.get("assignment_rate") if strategy == "covered_call" else pd.NA
        df["put_assignment_rate"]  = df.get("assignment_rate") if strategy == "covered_put"  else pd.NA
    elif strategy == "long_straddle":
        df = df.rename(columns={"call_itm_rate": "call_assignment_rate",
                                "put_itm_rate":  "put_assignment_rate"})

    df["strategy"] = strategy
    return df[["strategy", *COMMON, "call_assignment_rate", "put_assignment_rate"]]


STRATEGY_LABELS = {
    "covered_call":   "Covered call",
    "covered_put":    "Covered put",
    "short_straddle": "Short straddle/strangle",
    "long_straddle":  "Long straddle/strangle",
    "iron_condor":    "Iron condor",
}


def _render_table(best: pd.DataFrame, out_path: Path) -> None:
    rows = []
    for _, r in best.iterrows():
        rows.append([
            STRATEGY_LABELS.get(r["strategy"], r["strategy"]),
            f"{int(r['freq_days'])}d",
            f"|Δ|={r['delta']:.2f}",
            f"{r['total_return']*100:+.1f}%",
            f"{r['cagr']*100:+.2f}%",
            f"{r['vol']*100:.1f}%",
            f"{r['sharpe']:.2f}",
            f"{r['max_dd']*100:.1f}%",
            f"{r['avg_premium_pct']:.2f}%",
            f"{int(r['n_trades'])}",
        ])
    cols = ["Strategy", "Roll", "Δ", "Total ret",
            "CAGR", "Vol", "Sharpe", "MaxDD", "Avg premium / credit", "Trades"]

    fig, ax = plt.subplots(figsize=(14, 1.0 + 0.55 * len(rows)))
    ax.axis("off")

    table = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.55)

    green_red = LinearSegmentedColormap.from_list("gr", ["#b73e3e", "#f7f7f7", "#3e8b50"])
    red_green = LinearSegmentedColormap.from_list("rg", ["#3e8b50", "#f7f7f7", "#b73e3e"])

    def _shade(col_idx: int, values: np.ndarray, cmap, symmetric: bool = False) -> None:
        if symmetric:
            v = float(max(abs(values.min()), abs(values.max()))) or 1.0
            norm = Normalize(vmin=-v, vmax=v)
        else:
            norm = Normalize(vmin=values.min(), vmax=values.max())
        for i, val in enumerate(values, start=1):  # row 0 is header
            cell = table[(i, col_idx)]
            cell.set_facecolor(cmap(norm(val)))

    _shade(3, best["total_return"].to_numpy(), green_red, symmetric=True)
    _shade(4, best["cagr"].to_numpy(),         green_red, symmetric=True)
    _shade(6, best["sharpe"].to_numpy(),       green_red, symmetric=True)
    _shade(7, best["max_dd"].to_numpy(),       red_green)  # less negative = better

    for j, _ in enumerate(cols):
        header = table[(0, j)]
        header.set_facecolor("#2c3e50")
        header.set_text_props(color="white", weight="bold")

    ax.set_title("BTC option overlays — best-Sharpe config per strategy\n"
                 "(Mar 2021 → today, 0 risk-free rate, DVOL as IV, 3% fee per leg)",
                 fontsize=12, pad=14)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    frames = [_load(name, fname, dcol) for name, (fname, dcol) in SOURCES.items()]
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["strategy", "freq_days", "delta"]).reset_index(drop=True)

    out = OUT_DIR / "comparison.csv"
    combined.to_csv(out, index=False, float_format="%.6f")
    print(f"Wrote {len(combined)} rows -> {out}")

    best = (combined.sort_values("sharpe", ascending=False)
                    .groupby("strategy", as_index=False).head(1)
                    .sort_values("sharpe", ascending=False)
                    .reset_index(drop=True))
    best_out = OUT_DIR / "comparison_best_per_strategy.csv"
    best.to_csv(best_out, index=False, float_format="%.6f")
    print(f"Wrote {len(best)} rows -> {best_out}")

    cols = ["strategy", "freq_days", "delta", "cagr", "vol", "sharpe", "max_dd", "n_trades"]
    print("\nBest-Sharpe config per strategy:")
    print(best[cols].to_string(index=False))

    table_out = OUT_DIR / "comparison_table.png"
    _render_table(best, table_out)
    print(f"\nWrote visual table -> {table_out}")


if __name__ == "__main__":
    main()
