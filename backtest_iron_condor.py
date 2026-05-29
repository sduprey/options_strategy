"""Rolling iron-condor backtest on BTC.

Model
-----
- No spot exposure. Portfolio is cash-collateralized in USD.
- At each roll date, build a 4-leg condor expiring `freq_days` later:
    * SHORT  call at K_sc, delta  =  short_delta            (e.g. 0.25)
    * LONG   call at K_lc, delta  =  wing_delta < short_delta (e.g. 0.10)  → further OTM
    * SHORT  put  at K_sp, |delta| = short_delta
    * LONG   put  at K_lp, |delta| = wing_delta              → further OTM
- Net entry cash = (short_call_px + short_put_px) - (long_call_px + long_put_px) - fees.
- Per-leg fee: `fee_pct_of_premium` applied to each leg's premium (4 legs).
- Daily MTM revalues all four legs at current spot and DVOL.
- At expiry, cash settles:
      payoff = max(S_T - K_sc, 0) - max(S_T - K_lc, 0)        # call spread (capped loss)
             + max(K_sp - S_T, 0) - max(K_lp - S_T, 0)        # put  spread (capped loss)
- Max loss per unit is bounded: max(K_lc - K_sc, K_sp - K_lp) - net_credit_received.
- Initial NAV = spot[0] so equity curves are directly comparable to the other books.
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
class IronCondorConfig:
    freq_days: int                          # roll every N calendar days
    short_delta: float = 0.25               # |Δ| of the short call and short put legs
    wing_delta:  float = 0.10               # |Δ| of the long (wing) call and put legs — must be < short_delta
    fee_pct_of_premium: float = 0.03        # 3% per leg's absolute premium
    n: float = 1.0                          # contract count (per leg)


@dataclass
class IronCondorResult:
    config: IronCondorConfig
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


def run_backtest(data: pd.DataFrame, cfg: IronCondorConfig) -> IronCondorResult:
    """data: DataFrame indexed by date with columns ['spot', 'iv'] (iv in decimal)."""
    if not (0.0 < cfg.wing_delta < cfg.short_delta < 0.5):
        raise ValueError(
            f"Require 0 < wing_delta < short_delta < 0.5 (got wing={cfg.wing_delta}, short={cfg.short_delta})"
        )

    data = data.sort_index()
    dates = data.index
    spot = data["spot"].to_numpy(dtype=float)
    iv = data["iv"].to_numpy(dtype=float)

    n_pts = len(data)
    nav = np.full(n_pts, np.nan)

    cash = spot[0]
    nav[0] = cash

    # Active leg state
    K_sc: float | None = None   # short call
    K_lc: float | None = None   # long  call (wing)
    K_sp: float | None = None   # short put
    K_lp: float | None = None   # long  put  (wing)
    active_expiry_idx: int | None = None
    active_net_credit: float = 0.0

    trades: list[dict] = []

    for i in range(n_pts):
        S = spot[i]
        sigma = iv[i]

        # Settle at expiry
        if active_expiry_idx is not None and i >= active_expiry_idx:
            call_spread_loss = max(S - K_sc, 0.0) - max(S - K_lc, 0.0)
            put_spread_loss  = max(K_sp - S, 0.0) - max(K_lp - S, 0.0)
            payoff = (call_spread_loss + put_spread_loss) * cfg.n
            cash -= payoff
            trades[-1].update({
                "expiry_date": dates[i],
                "expiry_spot": S,
                "call_breached": S > K_sc,
                "put_breached":  S < K_sp,
                "settlement_loss": payoff,
                "pnl_per_unit": active_net_credit / cfg.n - payoff / cfg.n,
            })
            K_sc = K_lc = K_sp = K_lp = None
            active_expiry_idx = None
            active_net_credit = 0.0

        # Open a fresh condor
        if K_sc is None and i + cfg.freq_days < n_pts:
            T = cfg.freq_days / 365.0
            ksc = strike_from_delta(S, cfg.short_delta, sigma, T)
            klc = strike_from_delta(S, cfg.wing_delta,  sigma, T)   # smaller delta => further OTM (higher K)
            ksp = strike_from_put_delta(S, cfg.short_delta, sigma, T)
            klp = strike_from_put_delta(S, cfg.wing_delta,  sigma, T)  # smaller |Δ| => further OTM (lower K)

            sc_px = bs_call_price(S, ksc, sigma, T)
            lc_px = bs_call_price(S, klc, sigma, T)
            sp_px = bs_put_price(S,  ksp, sigma, T)
            lp_px = bs_put_price(S,  klp, sigma, T)

            gross_premium = sc_px + lc_px + sp_px + lp_px            # for fee calc (4 legs)
            net_credit_per = (sc_px + sp_px) - (lc_px + lp_px)
            fees = gross_premium * cfg.fee_pct_of_premium * cfg.n
            cash += net_credit_per * cfg.n - fees

            K_sc, K_lc, K_sp, K_lp = ksc, klc, ksp, klp
            active_expiry_idx = i + cfg.freq_days
            active_net_credit = net_credit_per * cfg.n

            max_loss_call = (klc - ksc) * cfg.n
            max_loss_put  = (ksp - klp) * cfg.n
            trades.append({
                "entry_date": dates[i],
                "entry_spot": S,
                "iv": sigma,
                "K_short_call": ksc,
                "K_long_call":  klc,
                "K_short_put":  ksp,
                "K_long_put":   klp,
                "short_call_otm_pct": 100 * (ksc / S - 1),
                "long_call_otm_pct":  100 * (klc / S - 1),
                "short_put_otm_pct":  100 * (ksp / S - 1),
                "long_put_otm_pct":   100 * (klp / S - 1),
                "net_credit_per_unit": net_credit_per,
                "net_credit_pct_of_spot": 100 * net_credit_per / S,
                "max_call_spread_loss": max_loss_call,
                "max_put_spread_loss":  max_loss_put,
                "fees": fees,
            })

        # MTM
        if K_sc is not None and active_expiry_idx is not None and active_expiry_idx > i:
            T_rem = (active_expiry_idx - i) / 365.0
            mtm = (
                (bs_call_price(S, K_sc, sigma, T_rem) - bs_call_price(S, K_lc, sigma, T_rem))
              + (bs_put_price(S,  K_sp, sigma, T_rem) - bs_put_price(S,  K_lp, sigma, T_rem))
            ) * cfg.n
        else:
            mtm = 0.0
        nav[i] = cash - mtm

    nav0 = nav[0] if nav[0] > 0 else spot[0]
    equity = pd.Series(nav, index=dates) / nav0
    spot_norm = pd.Series(spot, index=dates) / spot[0]
    trades_df = pd.DataFrame(trades)
    metrics = _metrics(equity, spot_norm)

    return IronCondorResult(cfg, equity, spot_norm, trades_df, metrics)


if __name__ == "__main__":
    import datetime as dt
    from data import load_dataset

    df = load_dataset(dt.date(2021, 3, 24), dt.date.today())
    cfg = IronCondorConfig(freq_days=7, short_delta=0.25, wing_delta=0.10)
    result = run_backtest(df, cfg)
    m = result.metrics
    label = f"IRON CONDOR (short |Δ|={cfg.short_delta:.2f}, wing |Δ|={cfg.wing_delta:.2f}, {cfg.freq_days}d)"
    print(f"Period: {df.index[0].date()} -> {df.index[-1].date()} ({m['years']:.2f}y)  [{label}]")
    print(f"Strategy:  total={m['total_return']*100:6.1f}%  CAGR={m['cagr']*100:6.2f}%  "
          f"vol={m['vol_annual']*100:5.1f}%  Sharpe={m['sharpe']:.2f}  MaxDD={m['max_dd']*100:6.1f}%")
    print(f"Spot HODL: total={m['spot_total_return']*100:6.1f}%  CAGR={m['spot_cagr']*100:6.2f}%  "
          f"vol={m['spot_vol_annual']*100:5.1f}%  Sharpe={m['spot_sharpe']:.2f}  MaxDD={m['spot_max_dd']*100:6.1f}%")
    t = result.trades
    print(f"\nTrades: {len(t)}, avg net credit = {t['net_credit_pct_of_spot'].mean():.2f}% of spot")
    print(f"Avg short call OTM = {t['short_call_otm_pct'].mean():+.2f}%, avg long call OTM = {t['long_call_otm_pct'].mean():+.2f}%")
    print(f"Avg short put  OTM = {t['short_put_otm_pct'].mean():+.2f}%, avg long put  OTM = {t['long_put_otm_pct'].mean():+.2f}%")
    print(f"Call-side breach rate = {t['call_breached'].mean()*100:.1f}%, put-side breach rate = {t['put_breached'].mean()*100:.1f}%")
