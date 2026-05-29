"""Sweep iron-condor parameters and produce heatmaps + equity curves.

Holds the wing |Δ| fixed at 0.10 and sweeps roll frequency × short |Δ|
(short |Δ| must be strictly greater than wing |Δ|).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from backtest_iron_condor import IronCondorConfig, run_backtest
from data import load_dataset

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

FREQS = [3, 7, 14, 21, 30, 60]
SHORT_DELTAS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
WING_DELTA = 0.10


def sweep(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in FREQS:
        for d in SHORT_DELTAS:
            cfg = IronCondorConfig(freq_days=f, short_delta=d, wing_delta=WING_DELTA)
            res = run_backtest(data, cfg)
            m = res.metrics
            t = res.trades
            rows.append({
                "freq_days": f,
                "short_delta": d,
                "wing_delta": WING_DELTA,
                "total_return": m["total_return"],
                "cagr": m["cagr"],
                "vol": m["vol_annual"],
                "sharpe": m["sharpe"],
                "max_dd": m["max_dd"],
                "n_trades": len(t),
                "call_breach_rate": float(t["call_breached"].mean()) if "call_breached" in t else float("nan"),
                "put_breach_rate":  float(t["put_breached"].mean())  if "put_breached"  in t else float("nan"),
                "avg_net_credit_pct": float(t["net_credit_pct_of_spot"].mean()),
            })
    return pd.DataFrame(rows)


def heatmap(df: pd.DataFrame, value_col: str, title: str, fmt: str, ax) -> None:
    pivot = df.pivot(index="freq_days", columns="short_delta", values=value_col)
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", origin="lower")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{d:.2f}" for d in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{f}d" for f in pivot.index])
    ax.set_xlabel(f"short |Δ|  (wing |Δ|={WING_DELTA:.2f})")
    ax.set_ylabel("roll frequency")
    ax.set_title(title)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, format(pivot.iat[i, j], fmt), ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.04)


def main():
    df = load_dataset(dt.date(2021, 3, 24), dt.date.today())
    print(f"Loaded {len(df)} days, {df.index[0].date()} -> {df.index[-1].date()}")

    print(f"Running iron-condor sweep: {len(FREQS)} freqs x {len(SHORT_DELTAS)} short |Δ| "
          f"(wing |Δ|={WING_DELTA}) = {len(FREQS)*len(SHORT_DELTAS)} configs ...")
    sweep_df = sweep(df)
    sweep_df.to_csv(OUT / "sweep_iron_condor.csv", index=False)

    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print("\n=== Sharpe by (freq, short |Δ|) ===")
    print(sweep_df.pivot(index="freq_days", columns="short_delta", values="sharpe"))
    print("\n=== CAGR by (freq, short |Δ|) ===")
    print(sweep_df.pivot(index="freq_days", columns="short_delta", values="cagr"))
    print("\n=== Max drawdown by (freq, short |Δ|) ===")
    print(sweep_df.pivot(index="freq_days", columns="short_delta", values="max_dd"))

    best_sharpe = sweep_df.loc[sweep_df["sharpe"].idxmax()]
    best_cagr = sweep_df.loc[sweep_df["cagr"].idxmax()]
    print(f"\nBest Sharpe: freq={int(best_sharpe.freq_days)}d short|Δ|={best_sharpe.short_delta:.2f} -> "
          f"Sharpe={best_sharpe.sharpe:.2f}, CAGR={best_sharpe.cagr*100:.1f}%, MaxDD={best_sharpe.max_dd*100:.1f}%")
    print(f"Best CAGR:   freq={int(best_cagr.freq_days)}d short|Δ|={best_cagr.short_delta:.2f} -> "
          f"Sharpe={best_cagr.sharpe:.2f}, CAGR={best_cagr.cagr*100:.1f}%, MaxDD={best_cagr.max_dd*100:.1f}%")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    heatmap(sweep_df, "sharpe", "Sharpe ratio",      ".2f", axes[0, 0])
    heatmap(sweep_df, "cagr",   "CAGR",              ".1%", axes[0, 1])
    heatmap(sweep_df, "max_dd", "Max drawdown",      ".1%", axes[1, 0])
    heatmap(sweep_df, "vol",    "Annualized vol",    ".1%", axes[1, 1])
    fig.suptitle(f"BTC Iron CONDOR — parameter sweep (wing |Δ|={WING_DELTA:.2f}, Mar 2021 → today)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "heatmaps_iron_condor.png", dpi=130)

    representative = [
        IronCondorConfig(freq_days=int(best_sharpe.freq_days),
                         short_delta=float(best_sharpe.short_delta),
                         wing_delta=WING_DELTA),
        IronCondorConfig(freq_days=7,  short_delta=0.25, wing_delta=0.10),  # textbook weekly 25/10
        IronCondorConfig(freq_days=7,  short_delta=0.15, wing_delta=0.10),  # tight wings, low credit
        IronCondorConfig(freq_days=30, short_delta=0.25, wing_delta=0.10),  # monthly 25/10
    ]
    fig2, ax2 = plt.subplots(figsize=(11, 6))
    spot_curve = None
    for cfg in representative:
        res = run_backtest(df, cfg)
        if spot_curve is None:
            spot_curve = res.spot
        label = (f"{cfg.freq_days}d short|Δ|={cfg.short_delta:.2f}/wing|Δ|={cfg.wing_delta:.2f}  "
                 f"Sharpe={res.metrics['sharpe']:.2f}")
        ax2.plot(res.equity.index, res.equity.values, label=label, linewidth=1.4)
    ax2.plot(spot_curve.index, spot_curve.values, label="BTC spot HODL", linewidth=1.4,
             color="black", linestyle="--")
    ax2.set_yscale("log")
    ax2.set_title("Iron condor vs BTC spot — equity curves (log scale)")
    ax2.set_ylabel("NAV (start = 1.0)")
    ax2.legend(loc="best", fontsize=9)
    ax2.grid(True, which="both", alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(OUT / "equity_curves_iron_condor.png", dpi=130)

    print(f"\nWritten:\n  {OUT/'sweep_iron_condor.csv'}\n  {OUT/'heatmaps_iron_condor.png'}\n  {OUT/'equity_curves_iron_condor.png'}")


if __name__ == "__main__":
    main()
