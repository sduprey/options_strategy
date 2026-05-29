"""Rolling covered-call backtest on BTC.

Model
-----
- Hold 1 BTC continuously (no spot trading).
- At each roll date, sell `n_btc` calls, each on 1 BTC, expiring `freq_days` later,
  with strike chosen so realized BS delta == target_delta given DVOL on that day.
- Settlement is cash, USD-denominated: at expiry, NAV loses max(S_T - K, 0) per BTC
  (the assignment payoff), and gains the premium received at sale.
- Transaction cost: `fee_bps` of the option premium (Deribit taker ≈ 3 bps of notional,
  but capped at 12.5% of premium — for typical 1% premiums the bps-of-premium model
  is the binding constraint, so we apply a `fee_pct_of_premium` instead).
- Daily mark-to-market uses BS with linearly interpolated DVOL between observed points.

Equity curve is normalized to 1.0 at start.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pricing import bs_call_delta, bs_call_price, strike_from_delta


@dataclass
class BacktestConfig:
    freq_days: int                   # roll every N calendar days
    target_delta: float              # call delta at sale (e.g., 0.25)
    fee_pct_of_premium: float = 0.03 # 3% of premium round-trip (sale + settlement)
    n_btc: float = 1.0               # underlying held


@dataclass
class BacktestResult:
    config: BacktestConfig
    equity: pd.Series                # daily NAV, normalized to 1.0
    spot: pd.Series                  # daily BTC spot, normalized to 1.0
    trades: pd.DataFrame             # per-roll log
    metrics: dict


def _annualize_factor(daily_index: pd.DatetimeIndex) -> float:
    # Crypto trades 365d/year; daily data is calendar-daily
    return 365.0


def _metrics(equity: pd.Series, spot: pd.Series) -> dict:
    rets = equity.pct_change().dropna()
    spot_rets = spot.pct_change().dropna()
    af = _annualize_factor(equity.index)

    def sharpe(r):
        sd = r.std()
        return float(np.sqrt(af) * r.mean() / sd) if sd > 0 else float("nan")

    def max_dd(s):
        running_max = s.cummax()
        return float((s / running_max - 1).min())

    years = (equity.index[-1] - equity.index[0]).days / 365.0
    cagr = float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 else float("nan")
    spot_cagr = float(spot.iloc[-1] ** (1 / years) - 1) if years > 0 else float("nan")

    return {
        "total_return": float(equity.iloc[-1] - 1),
        "spot_total_return": float(spot.iloc[-1] - 1),
        "cagr": cagr,
        "spot_cagr": spot_cagr,
        "vol_annual": float(rets.std() * np.sqrt(af)),
        "spot_vol_annual": float(spot_rets.std() * np.sqrt(af)),
        "sharpe": sharpe(rets),
        "spot_sharpe": sharpe(spot_rets),
        "max_dd": max_dd(equity),
        "spot_max_dd": max_dd(spot),
        "years": years,
    }


def run_backtest(data: pd.DataFrame, cfg: BacktestConfig) -> BacktestResult:
    """data: DataFrame indexed by date with columns ['spot', 'iv'] (iv in decimal)."""
    data = data.sort_index()
    dates = data.index
    spot = data["spot"].to_numpy(dtype=float)
    iv = data["iv"].to_numpy(dtype=float)

    n = len(data)
    nav = np.full(n, np.nan)
    cash = 0.0
    nav[0] = cfg.n_btc * spot[0]

    # Active short-call leg
    active_strike: float | None = None
    active_expiry_idx: int | None = None
    active_premium_received: float = 0.0

    trades = []

    for i in range(n):
        S = spot[i]
        sigma = iv[i]

        # Settle if active call has expired
        if active_expiry_idx is not None and i >= active_expiry_idx:
            payoff = max(S - active_strike, 0.0) * cfg.n_btc
            cash -= payoff
            trades[-1].update({
                "expiry_date": dates[i],
                "expiry_spot": S,
                "assigned": payoff > 0,
                "assignment_loss": payoff,
                "pnl_per_btc": active_premium_received / cfg.n_btc - payoff / cfg.n_btc,
            })
            active_strike = None
            active_expiry_idx = None
            active_premium_received = 0.0

        # Open a new call if none is active
        if active_strike is None and i + cfg.freq_days < n:
            T = cfg.freq_days / 365.0
            K = strike_from_delta(S, cfg.target_delta, sigma, T)
            premium_per = bs_call_price(S, K, sigma, T)
            premium_total = premium_per * cfg.n_btc
            fee = premium_total * cfg.fee_pct_of_premium
            cash += premium_total - fee
            active_strike = K
            active_expiry_idx = i + cfg.freq_days
            active_premium_received = premium_total
            trades.append({
                "entry_date": dates[i],
                "entry_spot": S,
                "iv": sigma,
                "strike": K,
                "moneyness_otm_pct": 100 * (K / S - 1),
                "premium_per_btc": premium_per,
                "premium_pct_of_spot": 100 * premium_per / S,
                "fee": fee,
            })

        # Mark-to-market
        if active_strike is not None and active_expiry_idx is not None and active_expiry_idx > i:
            T_rem = (active_expiry_idx - i) / 365.0
            mtm_call = bs_call_price(S, active_strike, sigma, T_rem) * cfg.n_btc
        else:
            mtm_call = 0.0
        nav[i] = cfg.n_btc * S + cash - mtm_call

    equity = pd.Series(nav, index=dates) / nav[0]
    spot_norm = pd.Series(spot, index=dates) / spot[0]
    trades_df = pd.DataFrame(trades)
    metrics = _metrics(equity, spot_norm)

    return BacktestResult(cfg, equity, spot_norm, trades_df, metrics)


def plot_spot_and_dvol(data: pd.DataFrame, out_path: Path) -> None:
    """Twin-axis plot: BTC spot (left, log) vs Deribit DVOL ATM IV index (right)."""
    import matplotlib.pyplot as plt

    fig, ax_left = plt.subplots(figsize=(12, 5.5))
    l1, = ax_left.plot(data.index, data["spot"], color="C0", linewidth=1.3, label="BTC spot (USD)")
    ax_left.set_yscale("log")
    ax_left.set_ylabel("BTC-USD (log)", color="C0")
    ax_left.tick_params(axis="y", labelcolor="C0")
    ax_left.grid(True, which="both", alpha=0.25)

    ax_right = ax_left.twinx()
    l2, = ax_right.plot(data.index, data["dvol"], color="C3", linewidth=1.0, alpha=0.8, label="Deribit DVOL (annualized IV %)")
    ax_right.set_ylabel("DVOL — annualized IV (%)", color="C3")
    ax_right.tick_params(axis="y", labelcolor="C3")
    ax_right.set_ylim(bottom=0)

    ax_left.set_title(f"BTC spot vs Deribit DVOL  ({data.index[0].date()} → {data.index[-1].date()})")
    ax_left.legend(handles=[l1, l2], loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    print(f"  -> {out_path}")


if __name__ == "__main__":
    import datetime as dt
    from pathlib import Path
    from data import load_dataset

    df = load_dataset(dt.date(2021, 3, 24), dt.date.today())
    result = run_backtest(df, BacktestConfig(freq_days=7, target_delta=0.25))
    m = result.metrics
    print(f"Period: {df.index[0].date()} -> {df.index[-1].date()} ({m['years']:.2f}y)")
    print(f"Strategy:  total={m['total_return']*100:6.1f}%  CAGR={m['cagr']*100:6.2f}%  "
          f"vol={m['vol_annual']*100:5.1f}%  Sharpe={m['sharpe']:.2f}  MaxDD={m['max_dd']*100:6.1f}%")
    print(f"Spot HODL: total={m['spot_total_return']*100:6.1f}%  CAGR={m['spot_cagr']*100:6.2f}%  "
          f"vol={m['spot_vol_annual']*100:5.1f}%  Sharpe={m['spot_sharpe']:.2f}  MaxDD={m['spot_max_dd']*100:6.1f}%")
    print(f"\nTrades: {len(result.trades)}, "
          f"avg premium = {result.trades['premium_pct_of_spot'].mean():.2f}% of spot, "
          f"assignment rate = {result.trades['assigned'].mean()*100:.1f}%")

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    plot_spot_and_dvol(df, out_dir / "spot_and_dvol.png")
