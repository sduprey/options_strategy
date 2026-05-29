"""Rolling long-straddle (and long-strangle) backtest on BTC.

Model
-----
- No spot exposure. Portfolio is 100% cash-collateralized in USD.
- At each roll date, BUY `n` calls AND `n` puts expiring `freq_days` later.
  - When `target_abs_delta == 0.5`: both legs land at the same ATM strike  →  pure straddle.
  - When `target_abs_delta  < 0.5`: call strike from call delta = |Δ| (OTM call),
                                     put  strike from |put delta|  = |Δ| (OTM put)
                                     →  symmetric strangle.
- Premiums paid come out of cash, plus `fee_pct_of_premium` on each leg.
- Daily MTM: both long legs revalued at current spot and DVOL (added to NAV).
- At expiry: cash receives max(S_T − K_call, 0) + max(K_put − S_T, 0).
- No funding cost (no underlying held).
- Initial NAV is set to spot[0] so equity curves are directly comparable to the
  covered-call, covered-put and short-straddle books.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pricing import (
    bs_call_price,
    bs_put_price,
    strike_from_delta,
    strike_from_put_delta,
)


@dataclass
class LongStraddleConfig:
    freq_days: int                          # roll every N calendar days
    target_abs_delta: float = 0.50          # 0.50 = ATM straddle; <0.5 = symmetric strangle
    fee_pct_of_premium: float = 0.03        # 3% of premium per leg, round-trip
    n: float = 1.0                          # contract count (1 call + 1 put per roll)


@dataclass
class LongStraddleResult:
    config: LongStraddleConfig
    equity: pd.Series
    spot: pd.Series
    trades: pd.DataFrame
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
        return float((s / s.cummax() - 1).min())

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


def run_backtest(data: pd.DataFrame, cfg: LongStraddleConfig) -> LongStraddleResult:
    """data: DataFrame indexed by date with columns ['spot', 'iv'] (iv in decimal)."""
    data = data.sort_index()
    dates = data.index
    spot = data["spot"].to_numpy(dtype=float)
    iv = data["iv"].to_numpy(dtype=float)

    n_pts = len(data)
    nav = np.full(n_pts, np.nan)

    cash = spot[0]
    nav[0] = cash

    active_kc: float | None = None    # call strike
    active_kp: float | None = None    # put strike
    active_expiry_idx: int | None = None
    active_premium_paid: float = 0.0

    trades: list[dict] = []

    for i in range(n_pts):
        S = spot[i]
        sigma = iv[i]

        # Settle (collect payoff from long legs)
        if active_expiry_idx is not None and i >= active_expiry_idx:
            payoff = (max(S - active_kc, 0.0) + max(active_kp - S, 0.0)) * cfg.n
            cash += payoff
            trades[-1].update({
                "expiry_date": dates[i],
                "expiry_spot": S,
                "call_itm": S > active_kc,
                "put_itm": S < active_kp,
                "payoff": payoff,
                "pnl_per_unit": payoff / cfg.n - active_premium_paid / cfg.n,
            })
            active_kc = active_kp = None
            active_expiry_idx = None
            active_premium_paid = 0.0

        # Open (buy call + put, pay premium + fee)
        if active_kc is None and i + cfg.freq_days < n_pts:
            T = cfg.freq_days / 365.0
            kc = strike_from_delta(S, cfg.target_abs_delta, sigma, T)
            kp = strike_from_put_delta(S, cfg.target_abs_delta, sigma, T)
            call_px = bs_call_price(S, kc, sigma, T)
            put_px  = bs_put_price(S, kp, sigma, T)
            premium_per = call_px + put_px
            premium_total = premium_per * cfg.n
            fee = premium_total * cfg.fee_pct_of_premium
            cash -= premium_total + fee

            active_kc = kc
            active_kp = kp
            active_expiry_idx = i + cfg.freq_days
            active_premium_paid = premium_total

            trades.append({
                "entry_date": dates[i],
                "entry_spot": S,
                "iv": sigma,
                "call_strike": kc,
                "put_strike": kp,
                "call_otm_pct": 100 * (kc / S - 1),
                "put_otm_pct":  100 * (kp / S - 1),
                "call_premium": call_px,
                "put_premium":  put_px,
                "premium_per_unit": premium_per,
                "premium_pct_of_spot": 100 * premium_per / S,
                "fee": fee,
            })

        # MTM (long legs are an asset → add to NAV)
        if active_kc is not None and active_expiry_idx is not None and active_expiry_idx > i:
            T_rem = (active_expiry_idx - i) / 365.0
            mtm = (bs_call_price(S, active_kc, sigma, T_rem)
                 + bs_put_price(S,  active_kp, sigma, T_rem)) * cfg.n
        else:
            mtm = 0.0
        nav[i] = cash + mtm

    nav0 = nav[0] if nav[0] > 0 else spot[0]
    equity = pd.Series(nav, index=dates) / nav0
    spot_norm = pd.Series(spot, index=dates) / spot[0]
    trades_df = pd.DataFrame(trades)
    metrics = _metrics(equity, spot_norm)

    return LongStraddleResult(cfg, equity, spot_norm, trades_df, metrics)


if __name__ == "__main__":
    import datetime as dt
    from data import load_dataset

    df = load_dataset(dt.date(2021, 3, 24), dt.date.today())
    result = run_backtest(df, LongStraddleConfig(freq_days=7, target_abs_delta=0.50))
    m = result.metrics
    cfg = result.config
    label = "LONG STRADDLE (ATM)" if cfg.target_abs_delta == 0.5 else f"LONG STRANGLE (|Δ|={cfg.target_abs_delta:.2f})"
    print(f"Period: {df.index[0].date()} -> {df.index[-1].date()} ({m['years']:.2f}y)  [{label}, {cfg.freq_days}d]")
    print(f"Strategy:  total={m['total_return']*100:6.1f}%  CAGR={m['cagr']*100:6.2f}%  "
          f"vol={m['vol_annual']*100:5.1f}%  Sharpe={m['sharpe']:.2f}  MaxDD={m['max_dd']*100:6.1f}%")
    print(f"Spot HODL: total={m['spot_total_return']*100:6.1f}%  CAGR={m['spot_cagr']*100:6.2f}%  "
          f"vol={m['spot_vol_annual']*100:5.1f}%  Sharpe={m['spot_sharpe']:.2f}  MaxDD={m['spot_max_dd']*100:6.1f}%")
    t = result.trades
    print(f"\nTrades: {len(t)}, avg combined premium paid = {t['premium_pct_of_spot'].mean():.2f}% of spot")
    print(f"Avg call OTM = {t['call_otm_pct'].mean():+.2f}%, avg put OTM = {t['put_otm_pct'].mean():+.2f}%")
    if "call_itm" in t:
        print(f"Call ITM rate = {t['call_itm'].mean()*100:.1f}%, put ITM rate = {t['put_itm'].mean()*100:.1f}%")
