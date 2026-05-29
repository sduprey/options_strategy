"""Rolling covered-put backtest on BTC.

Mirrors backtest_covered_call.py but flips the directional sign:

Model
-----
- Short `n_btc` BTC continuously (perpetual short, paying daily funding).
- At each roll date, sell `n_btc` puts, each on 1 BTC, expiring `freq_days` later,
  with strike chosen so the realized BS |put delta| == target_abs_delta given the
  day's DVOL.
- Settlement is cash, USD-denominated: at expiry, NAV pays max(K - S_T, 0) per BTC.
- Daily funding cost: `funding_rate_apr / 365 * n_btc * S_t` is debited from cash
  every day to model perp-short carry.
- Transaction cost: `fee_pct_of_premium` of premium received on each roll.
- Daily mark-to-market revalues the open short put using current spot and DVOL.

Initial state
-------------
We model the strategy with a USD collateral equal to S_0 (so initial NAV = S_0,
matching the covered-call book and making equity curves directly comparable).
Selling BTC short generates additional cash of S_0, so the cash account starts at
2 * S_0 and the BTC position is -1 * n_btc. Net market value: cash + qty*S_0 = S_0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pricing import bs_put_delta, bs_put_price, strike_from_put_delta


@dataclass
class PutBacktestConfig:
    freq_days: int                   # roll every N calendar days
    target_abs_delta: float          # |put delta| at sale (e.g., 0.25 for "25-delta put")
    fee_pct_of_premium: float = 0.03 # 3% of premium round-trip
    n_btc: float = 1.0               # underlying short notional
    funding_rate_apr: float = 0.10   # annualized perp-short funding paid by shorts (10% default)


@dataclass
class PutBacktestResult:
    config: PutBacktestConfig
    equity: pd.Series                # daily NAV, normalized to 1.0
    spot: pd.Series                  # daily BTC spot, normalized to 1.0
    trades: pd.DataFrame             # per-roll log
    metrics: dict


def _annualize_factor(_: pd.DatetimeIndex) -> float:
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
    cagr = float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 and equity.iloc[-1] > 0 else float("nan")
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


def run_backtest(data: pd.DataFrame, cfg: PutBacktestConfig) -> PutBacktestResult:
    """data: DataFrame indexed by date with columns ['spot', 'iv'] (iv in decimal)."""
    data = data.sort_index()
    dates = data.index
    spot = data["spot"].to_numpy(dtype=float)
    iv = data["iv"].to_numpy(dtype=float)

    n = len(data)
    nav = np.full(n, np.nan)

    qty_btc = -cfg.n_btc
    cash = 2.0 * cfg.n_btc * spot[0]
    nav[0] = cash + qty_btc * spot[0]

    active_strike: float | None = None
    active_expiry_idx: int | None = None
    active_premium_received: float = 0.0
    daily_funding = cfg.funding_rate_apr / 365.0

    trades = []

    for i in range(n):
        S = spot[i]
        sigma = iv[i]

        if i > 0:
            cash -= daily_funding * cfg.n_btc * S

        if active_expiry_idx is not None and i >= active_expiry_idx:
            payoff = max(active_strike - S, 0.0) * cfg.n_btc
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

        if active_strike is None and i + cfg.freq_days < n:
            T = cfg.freq_days / 365.0
            K = strike_from_put_delta(S, cfg.target_abs_delta, sigma, T)
            premium_per = bs_put_price(S, K, sigma, T)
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

        if active_strike is not None and active_expiry_idx is not None and active_expiry_idx > i:
            T_rem = (active_expiry_idx - i) / 365.0
            mtm_put = bs_put_price(S, active_strike, sigma, T_rem) * cfg.n_btc
        else:
            mtm_put = 0.0
        nav[i] = cash + qty_btc * S - mtm_put

    nav0 = nav[0] if nav[0] > 0 else cfg.n_btc * spot[0]
    equity = pd.Series(nav, index=dates) / nav0
    spot_norm = pd.Series(spot, index=dates) / spot[0]
    trades_df = pd.DataFrame(trades)
    metrics = _metrics(equity, spot_norm)

    return PutBacktestResult(cfg, equity, spot_norm, trades_df, metrics)


if __name__ == "__main__":
    import datetime as dt
    from pathlib import Path
    from data import load_dataset

    df = load_dataset(dt.date(2021, 3, 24), dt.date.today())
    result = run_backtest(df, PutBacktestConfig(freq_days=7, target_abs_delta=0.25))
    m = result.metrics
    print(f"Period: {df.index[0].date()} -> {df.index[-1].date()} ({m['years']:.2f}y)")
    print(f"Strategy:  total={m['total_return']*100:6.1f}%  CAGR={m['cagr']*100:6.2f}%  "
          f"vol={m['vol_annual']*100:5.1f}%  Sharpe={m['sharpe']:.2f}  MaxDD={m['max_dd']*100:6.1f}%")
    print(f"Spot HODL: total={m['spot_total_return']*100:6.1f}%  CAGR={m['spot_cagr']*100:6.2f}%  "
          f"vol={m['spot_vol_annual']*100:5.1f}%  Sharpe={m['spot_sharpe']:.2f}  MaxDD={m['spot_max_dd']*100:6.1f}%")
    print(f"\nTrades: {len(result.trades)}, "
          f"avg premium = {result.trades['premium_pct_of_spot'].mean():.2f}% of spot, "
          f"assignment rate = {result.trades['assigned'].mean()*100:.1f}%, "
          f"funding APR = {result.config.funding_rate_apr*100:.1f}%")
