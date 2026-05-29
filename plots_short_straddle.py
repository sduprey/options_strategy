"""Diagnostic plots for a single short-straddle / short-strangle backtest run.

Mirrors plots_covered_call.py / plots_covered_put.py: produces a multi-panel figure
(results/diagnostics_straddle_<tag>.png) and a calendar-style monthly-returns heatmap.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest_short_straddle import StraddleConfig, StraddleResult, run_backtest
from data import load_dataset

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)


def _drawdown(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def _rolling_sharpe(equity: pd.Series, window_days: int = 90) -> pd.Series:
    rets = equity.pct_change()
    mean = rets.rolling(window_days).mean()
    std = rets.rolling(window_days).std()
    return (mean / std) * np.sqrt(365)


def _monthly_returns(equity: pd.Series) -> pd.DataFrame:
    monthly = equity.resample("M").last().pct_change().dropna()
    df = pd.DataFrame({"year": monthly.index.year, "month": monthly.index.month, "ret": monthly.values})
    return df.pivot(index="year", columns="month", values="ret")


def diagnostics(result: StraddleResult, tag: str) -> None:
    eq = result.equity
    spot = result.spot
    cfg = result.config
    m = result.metrics
    t = result.trades
    kind = "STRADDLE (ATM)" if cfg.target_abs_delta == 0.5 else f"STRANGLE (|Δ|={cfg.target_abs_delta:.2f})"

    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.3)

    ax = fig.add_subplot(gs[0, :2])
    ax.plot(eq.index, eq.values, label=f"Strategy ({kind}, {cfg.freq_days}d)",
            color="C2", linewidth=1.5)
    ax.plot(spot.index, spot.values, label="BTC spot HODL", color="black", linestyle="--", linewidth=1.2)
    if (eq.values > 0).all():
        ax.set_yscale("log")
    ax.set_title("Equity curves (NAV start = 1.0)")
    ax.legend(loc="upper left")
    ax.grid(True, which="both", alpha=0.3)

    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    txt = (
        f"Period: {eq.index[0].date()} → {eq.index[-1].date()}\n"
        f"Years:  {m['years']:.2f}\n\n"
        f"{'':<10}{'Strategy':>11}{'Spot':>10}\n"
        f"{'Total':<10}{m['total_return']*100:>10.1f}%{m['spot_total_return']*100:>9.1f}%\n"
        f"{'CAGR':<10}{m['cagr']*100:>10.2f}%{m['spot_cagr']*100:>9.2f}%\n"
        f"{'Vol':<10}{m['vol_annual']*100:>10.1f}%{m['spot_vol_annual']*100:>9.1f}%\n"
        f"{'Sharpe':<10}{m['sharpe']:>11.2f}{m['spot_sharpe']:>10.2f}\n"
        f"{'MaxDD':<10}{m['max_dd']*100:>10.1f}%{m['spot_max_dd']*100:>9.1f}%\n\n"
        f"Trades:               {len(t)}\n"
        f"Avg combined premium: {t['premium_pct_of_spot'].mean():.2f}% of spot\n"
        f"Avg call OTM:         {t['call_otm_pct'].mean():+.2f}%\n"
        f"Avg put OTM:          {t['put_otm_pct'].mean():+.2f}%\n"
        f"Call assignment rate: {t['call_assigned'].mean()*100:.1f}%\n"
        f"Put  assignment rate: {t['put_assigned'].mean()*100:.1f}%"
    )
    ax.text(0.0, 1.0, txt, family="monospace", fontsize=10, va="top")

    ax = fig.add_subplot(gs[1, :2])
    dd_strat = _drawdown(eq)
    dd_spot = _drawdown(spot)
    ax.fill_between(dd_strat.index, dd_strat.values, 0, color="C2", alpha=0.4, label="Strategy")
    ax.plot(dd_spot.index, dd_spot.values, color="black", linestyle="--", linewidth=1.0, label="Spot")
    ax.set_title("Drawdown")
    ax.set_ylabel("drawdown")
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[1, 2])
    rs_strat = _rolling_sharpe(eq, 90)
    rs_spot = _rolling_sharpe(spot, 90)
    ax.plot(rs_strat.index, rs_strat.values, color="C2", label="Strategy", linewidth=1.2)
    ax.plot(rs_spot.index, rs_spot.values, color="black", linestyle="--", label="Spot", linewidth=1.0)
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.set_title("90-day rolling Sharpe")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[2, 0])
    ax.scatter(t["entry_date"], t["premium_pct_of_spot"], s=10, alpha=0.6, color="C0", label="combined")
    ax.scatter(t["entry_date"], 100 * t["call_premium"] / t["entry_spot"], s=6, alpha=0.4, color="C3", label="call leg")
    ax.scatter(t["entry_date"], 100 * t["put_premium"]  / t["entry_spot"], s=6, alpha=0.4, color="C1", label="put leg")
    ax.set_title("Premium per roll (% of spot)")
    ax.set_ylabel("%")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[2, 1])
    ax.plot(t["entry_date"], t["iv"] * 100, color="C3", linewidth=1.0)
    ax.set_title("DVOL at entry")
    ax.set_ylabel("annualized IV (%)")
    ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[2, 2])
    pnl = t["pnl_per_unit"].dropna() / t["entry_spot"]
    ax.hist(pnl * 100, bins=40, color="C4", edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_title(f"Per-roll PnL (% of entry spot)\nmean={pnl.mean()*100:+.2f}% median={pnl.median()*100:+.2f}%")
    ax.set_xlabel("%")

    fig.suptitle(f"Short-{kind.split()[0].lower()} diagnostics — {cfg.freq_days}d roll, |Δ|={cfg.target_abs_delta:.2f}",
                 fontsize=13, y=0.995)
    out_path = OUT / f"diagnostics_straddle_{tag}.png"
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"  -> {out_path}")
    plt.close(fig)


def monthly_heatmap(result: StraddleResult, tag: str) -> None:
    months = _monthly_returns(result.equity)
    spot_months = _monthly_returns(result.spot)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    for ax, df, title in zip(axes, [months, spot_months], ["Strategy", "BTC spot"]):
        vmax = max(abs(np.nanmin(df.values)), abs(np.nanmax(df.values)))
        im = ax.imshow(df.values, aspect="auto", cmap="RdYlGn", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(df.shape[1]))
        ax.set_xticklabels([dt.date(2000, m, 1).strftime("%b") for m in df.columns])
        ax.set_yticks(range(df.shape[0]))
        ax.set_yticklabels(df.index)
        ax.set_title(f"{title} — monthly returns")
        for i in range(df.shape[0]):
            for j in range(df.shape[1]):
                v = df.iat[i, j]
                if pd.notna(v):
                    ax.text(j, i, f"{v*100:+.1f}", ha="center", va="center", fontsize=7)
        plt.colorbar(im, ax=ax, fraction=0.025, format=plt.matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    out_path = OUT / f"monthly_straddle_{tag}.png"
    fig.savefig(out_path, dpi=130)
    print(f"  -> {out_path}")
    plt.close(fig)


def main():
    df = load_dataset(dt.date(2021, 3, 24), dt.date.today())
    print(f"Loaded {len(df)} days, {df.index[0].date()} -> {df.index[-1].date()}\n")

    configs = [
        ("3d_delta50",  StraddleConfig(freq_days=3,  target_abs_delta=0.50)),  # near-best Sharpe (pure ATM straddle)
        ("3d_delta40",  StraddleConfig(freq_days=3,  target_abs_delta=0.40)),  # best Sharpe (40-delta strangle)
        ("7d_delta50",  StraddleConfig(freq_days=7,  target_abs_delta=0.50)),  # textbook weekly straddle
        ("7d_delta25",  StraddleConfig(freq_days=7,  target_abs_delta=0.25)),  # 25-delta strangle
        ("30d_delta50", StraddleConfig(freq_days=30, target_abs_delta=0.50)),  # monthly straddle
    ]

    for tag, cfg in configs:
        print(f"Running {tag} (freq={cfg.freq_days}d, |Δ|={cfg.target_abs_delta})")
        result = run_backtest(df, cfg)
        diagnostics(result, tag)
        monthly_heatmap(result, tag)


if __name__ == "__main__":
    main()
