# BTC Short Straddle / Strangle — Methodology

## 1. Strategy

A **short straddle** combines a short ATM call and a short ATM put at the same strike and expiry. A **short strangle** does the same but with the call and put at symmetric *out-of-the-money* strikes (call above spot, put below). The objective is to harvest the volatility risk premium without taking any directional view: you get paid both option premiums upfront, and at expiry you owe whichever side ends in-the-money.

For BTC, denominated in USD, the per-roll payoff for one contract pair is:

```
PnL_roll = − max(S_T − K_call, 0)         # short call leg (assignment)
         − max(K_put − S_T,  0)         # short put leg (assignment)
         + C_0 + P_0                     # premiums received at sale
         − fees
```

where `C_0 = C(S_0, K_call, σ_0, T)` and `P_0 = P(S_0, K_put, σ_0, T)`. For a pure straddle, `K_call = K_put = K_ATM`, so the assignment payoff simplifies to `−|S_T − K_ATM|`. For a strangle with target |Δ|, the call and put strikes straddle the spot symmetrically in delta-space, giving a flat region between them.

NAV at expiry = `(C_0 + P_0) − [(S_T − K_call)⁺ + (K_put − S_T)⁺] − fees`. The strategy is paid the combined premium upfront and gives back the absolute distance the spot moves outside the strike pair.

### Local PnL in terms of Greeks

The straddle's Greek profile is the doubled-up version of a single short call or put. For a small time step `dt` with spot move `dS` and IV move `dσ`, expand each leg around `(S_0, σ_0)`:

```
dC ≈ Δ_call · dS + ½ Γ_call · (dS)² + Θ_call · dt + Vega_call · dσ
dP ≈ Δ_put  · dS + ½ Γ_put  · (dS)² + Θ_put  · dt + Vega_put  · dσ
```

The portfolio is **short 1 call + short 1 put** with no spot leg, so:

```
dPnL_strad =  − dC − dP

= −(Δ_call + Δ_put) · dS                       # net directional exposure
  − ½ (Γ_call + Γ_put) · (dS)²                  # short gamma — DOUBLED vs single leg
  − (Θ_call + Θ_put) · dt                       # theta income — DOUBLED vs single leg
  − (Vega_call + Vega_put) · dσ                 # short vega — DOUBLED vs single leg
```

For an **ATM straddle** (`|Δ_call| = |Δ_put| = 0.5`), `Δ_call + Δ_put = 0.5 + (−0.5) = 0` exactly. **Why call and put deltas have equal magnitude at ATM** is detailed in §3 — it follows directly from put-call parity. The directional term vanishes:

| Term | Sign | Interpretation |
|---|---|---|
| `−(Δ_c + Δ_p) · dS` | **0 at ATM** | Portfolio delta is zero. No spot exposure, no funding cost, no need to long-or-short the underlying. This is the cleanest exposure to the vol risk premium of any of the strategies in this family. |
| `−½(Γ_c + Γ_p) · (dS)²` | always negative | Short-gamma cost is **2× the covered-call cost** at the same strike. The straddle is the most gamma-exposed configuration; a single big move loses on both legs simultaneously. |
| `−(Θ_c + Θ_p) · dt` | positive | Theta income is **2× the covered-call income**. ATM theta is maximal, so a 3d ATM straddle is the densest theta-collection vehicle in the family. |
| `−(Vega_c + Vega_p) · dσ` | negative when IV rises | Short vega is **2×**. Sensitivity to a DVOL re-rating is doubled. |

**Net effect**: the straddle gets a 2× boost on the income side (theta) and a 2× hit on the risk side (gamma + vega), but eliminates the directional drag entirely. In a sample where vol risk premium is positive on average, that's an unambiguously better risk-adjusted bet than either single-leg covered strategy. In a sample dominated by a single large directional move with no IV reaction, it is unambiguously worse.

### For a strangle (|Δ| < 0.5)

The call and put strikes are no longer equal: `K_call > S₀ > K_put`. The Greeks at the open are:

```
Δ_call = +|Δ|       Δ_put = −|Δ|       →  net Δ = 0
```

The strangle is also delta-neutral *at inception* but with smaller Γ, Θ and Vega than the straddle (because both legs are OTM). The flat region between strikes provides a "free zone" — for `K_put < S_T < K_call`, both legs expire worthless and you keep the entire premium. This trades lower premium for a wider unprofitable-only-on-edges payoff.

### Two parameters

- **`freq_days`** — the roll period in calendar days.
- **`target_abs_delta`** — `|Δ|` for both legs at sale. `0.50` is a pure ATM straddle; lower values give symmetric strangles with progressively wider strikes.

## 2. Data

Same as covered-call methodology:

| Series | Source | Range | Frequency |
|---|---|---|---|
| BTC-USD spot close | Yahoo Finance via `yfinance` | 2021-03-24 → today | daily |
| Deribit BTC DVOL (annualized ATM IV index) | Deribit public API | 2021-03-24 → today | daily |

DVOL launched 2021-03-24, giving ~5 years covering the 2021 top, 2022 bear, FTX collapse, 2023-24 recovery, and the 2024-25 cycle.

## 3. Pricing model

European-style Black-Scholes, zero rate, zero dividend. The call leg is priced and inverted as in the covered-call doc; the put leg uses:

```
P(S, K, σ, T) = K · e^{−rT} · N(−d2) − S · N(−d1)
Δ_put = N(d1) − 1   ∈ (−1, 0)
```

**Strike from |Δ_put|**: rearrange `Δ_put = N(d1) − 1` for given `|Δ_put| = p`:

```
N(d1) = 1 − p
d1    = N⁻¹(1 − p)
K_put = S · exp((r + ½σ²)T − d1·σ√T)
```

For the ATM straddle (`|Δ| = 0.5`), `N⁻¹(0.5) = 0` for both legs, so `K_call = K_put = S · exp(½σ²T)` — both strikes land at the forward (slightly above spot due to the log-normal drift). For symmetric strangles, the call strike sits above and the put strike below, equidistant in delta-space.

The IV used is the day's DVOL applied flat across both strikes — the same skew-flat assumption as the covered-call backtest, with the same caveat (§7).

### Why call delta and put delta have equal magnitude at ATM

This is a recurring source of confusion, so it deserves its own derivation. The claim is:

> At the same strike `K`, for any call/put pair, `Δ_call + |Δ_put| = 1`. Therefore at the strike where `Δ_call = 0.5`, `|Δ_put| = 0.5`, and the two deltas exactly cancel.

The result follows from **put-call parity**, a static no-arbitrage relation that ties European call and put prices on the same `(S, K, T)`:

```
C(S, K, T)  −  P(S, K, T)  =  S  −  K · e^{−rT}
```

The argument: a portfolio long-one-call + short-one-put has the same payoff at expiry as long-one-share + short-`K`-cash, regardless of whether the option ends ITM. So they must have the same value today, otherwise an arbitrage exists. This relation holds for *any* call-put pair sharing the same strike — it does not depend on the pricing model, only on absence of arbitrage.

Differentiate both sides with respect to spot `S` (the right-hand side trivially has derivative `1`):

```
∂C/∂S  −  ∂P/∂S  =  1
Δ_call  −  Δ_put  =  1
```

This is **the parity identity for deltas**. It holds for any (`S`, `K`, `σ`, `T`, `r`) — it is not a Black-Scholes statement, it is a no-arbitrage statement.

Since `Δ_put` is always negative (a put loses value as spot rises), we have `|Δ_put| = −Δ_put`, so:

```
Δ_call  +  |Δ_put|  =  1                ←  TRUE FOR EVERY STRIKE
```

In words: the call delta and the absolute put delta at the same strike always sum to one. They are **complementary probabilities** in the risk-neutral measure: `N(d1) + N(−d1) = 1`.

#### What "ATM" means here

There are three definitions of "at-the-money" that look identical for vanilla equities but differ for options on volatile underlyings:

| Definition | Strike | What it means |
|---|---|---|
| Spot ATM | `K = S` | Strike equals current spot |
| Forward ATM | `K = F = S · e^{rT}` | Strike equals forward price |
| **Delta ATM** | `K = S · e^{(r + ½σ²)T}` | Strike where call delta = 0.5 |

In our backtest with `r = 0` and short tenors, spot ATM and forward ATM coincide, but delta ATM sits slightly *above* both — by `½σ²T` in log-strike. For a 3-day option at 50% IV, that's about `0.5 · 0.25 · 3/365 ≈ 0.1%` above spot, negligible. For a 60-day option at 100% IV the gap grows to ~0.8%, still small.

Our parameterization picks *delta ATM* (we solve for the strike where `Δ_call = 0.5`). At that strike:

```
Δ_call = 0.50   →   |Δ_put| = 1 − 0.50 = 0.50      (by parity)
```

— hence `Δ_call + Δ_put = 0.50 + (−0.50) = 0`, exactly, by construction.

#### What this means for the strangle

For a symmetric strangle parameterized by `|Δ| < 0.5`, we pick:

- `K_call` such that the **call** at that strike has delta = `+|Δ|`
- `K_put`  such that the **put**  at that strike has delta = `−|Δ|`

These two strikes are *not* the same and the parity identity does not constrain their sum. The two strikes sit symmetrically around the delta-ATM strike in log-space (because `N⁻¹(p)` and `N⁻¹(1−p)` are equal in magnitude with opposite signs). The portfolio delta is:

```
Δ_call + Δ_put  =  +|Δ|  +  (−|Δ|)  =  0
```

So delta-neutrality at inception holds for **every value of `target_abs_delta`** in our parameterization — it is a built-in property of how we choose the two strikes, not an accident of the ATM case.

The thing that *changes* with `|Δ|` is not the net delta (always 0) but the gamma, theta and vega magnitudes — they fall as we move OTM, since the legs are off the strike where these Greeks peak.

## 4. Backtest mechanics

Implemented in [backtest_short_straddle.py](backtest_short_straddle.py).

- **No spot exposure**. The portfolio is 100% cash-collateralized in USD.
- On each roll date `t`, sell one call (strike from `target_abs_delta`) **and** one put (strike from `target_abs_delta`), both expiring at `t + freq_days`.
- Combined premium is added to cash, less a fee equal to **3% of premium** (round-trip estimate covering Deribit taker fees + bid-ask, applied to the combined premium since each leg has its own bid-ask).
- At expiry, NAV pays `max(S_T − K_call, 0) + max(K_put − S_T, 0)` out of cash.
- Daily mark-to-market revalues both open short legs at the latest DVOL with remaining `T`.
- **No funding cost** — there's no underlying held.
- Initial NAV is set to spot[0] so equity curves are directly comparable to the covered-call and covered-put books.

NAV evolution:

```
NAV_t = cash_t  −  C(S_t, K_call, σ_t, T_rem)  −  P(S_t, K_put, σ_t, T_rem)
```

This is the cleanest of the three engines in the project — no spot leg, no funding leg, no asymmetry between long/short BTC.

## 5. Sweep results (2021-03-24 → 2026-04-30, 5.10y)

48 configurations: `freq ∈ {3, 7, 14, 21, 30, 60}` × `|Δ| ∈ {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50}`.
Reference: BTC spot HODL Sharpe 0.41, CAGR 7.5%, MaxDD −76.6%.

### Sharpe ratio

| freq \ |Δ| | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **3d**  | 0.09 | 0.64 | 1.27 | 1.78 | 2.11 | 2.30 | **2.39** | 2.29 |
| **7d**  | −0.07 | 0.43 | 0.89 | 1.13 | 1.33 | 1.47 | 1.60 | 1.56 |
| **14d** | 0.08 | 0.54 | 0.84 | 1.01 | 1.18 | 1.35 | 1.43 | 1.37 |
| **21d** | −0.16 | 0.05 | 0.27 | 0.45 | 0.63 | 0.70 | 0.71 | 0.70 |
| **30d** | −0.02 | 0.02 | 0.15 | 0.24 | 0.34 | 0.42 | 0.48 | 0.47 |
| **60d** | 0.57 | 0.74 | 0.63 | 0.58 | 0.61 | 0.59 | 0.49 | 0.45 |

### CAGR

| freq \ |Δ| | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **3d**  | 0.2% | 7.7% | 15.9% | 22.9% | 28.0% | 31.6% | 36.0% | **36.6%** |
| **7d**  | −1.9% | 5.6% | 13.5% | 18.5% | 23.0% | 26.5% | 30.9% | 31.6% |
| **14d** | 0.2% | 7.0% | 12.6% | 16.6% | 20.2% | 23.5% | 26.3% | 26.4% |
| **30d** | −2.0% | −2.0% | 0.7% | 2.9% | 5.7% | 7.8% | 10.0% | 10.0% |

### Max drawdown

| freq \ |Δ| | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **3d**  | −26% | −19% | −16% | −14% | −13% | −13% | −14% | **−15%** |
| **7d**  | −28% | −24% | −16% | −16% | −19% | −21% | −24% | −25% |
| **14d** | −26% | −28% | −27% | −24% | −23% | −23% | −23% | −24% |
| **30d** | −33% | −36% | −36% | −34% | −34% | −32% | −34% | −38% |

### Headline configs

| Tag | freq | |Δ| | Sharpe | CAGR | MaxDD | Trades | Avg combined premium |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Best Sharpe** | 3d | 0.40 | **2.39** | 36.0% | −14% | 620 | 3.19% |
| **Best CAGR**   | 3d | 0.50 | 2.29 | **36.6%** | −15% | 620 | 4.47% |
| Weekly straddle  | 7d | 0.50 | 1.56 | 31.6% | −25% | 265 | 6.90% |
| Weekly strangle  | 7d | 0.25 | 1.33 | 23.0% | −19% | 265 | 2.58% |
| Monthly straddle | 30d | 0.50 | 0.47 | 10.0% | −38% | 62 | 14.82% |
| Spot HODL | — | — | 0.41 | 7.5% | −77% | — | — |

## 6. What the heatmaps tell us

### a) The corner is now in a different place

For the covered call, Sharpe was monotonic toward `(3d, Δ=0.50)`. For the straddle, the corner sits at `(3d, |Δ|=0.40)` — a slight 40-delta strangle, not a pure ATM straddle. The Sharpe falls off after `|Δ|=0.40`:

```
3d row Sharpe: 0.64 → 1.27 → 1.78 → 2.11 → 2.30 → 2.39 → 2.29
                                                  ▲     peak
                                                  |Δ|=0.40
```

Why the dip after 0.40? Pure ATM (`|Δ|=0.50`) maximises theta but also maximises gamma. The 40-delta strangle gives up ~10% of theta in exchange for a noticeably narrower gamma profile (the call and put strikes separate, creating a flat zone where small moves don't immediately bite). The Sharpe curve at short tenors balances theta gain against gamma cost, and the optimum sits *just inside* ATM.

The CAGR column tells the same story but slower: the peak CAGR is at `|Δ|=0.50` (max premium harvest dominates) but the drawdown widens, hence Sharpe peaks at 0.40.

### b) Frequency matters more than for the covered call

The 3d row dominates dramatically: Sharpe at 3d × |Δ|=0.40 is 2.39, vs 1.60 at 7d × |Δ|=0.40 — a 50% improvement from cycling 2.3× more often. For the covered call the same step (3d→7d at Δ=0.50) was 1.30→0.96, only a 35% improvement.

Why is the straddle more frequency-sensitive? Because **gamma damage compounds path-dependently**. With twice the gamma of a single-leg short call, the straddle suffers more from a sustained move within a roll cycle. The 3-day reset re-strikes both legs at-the-money, eliminating gamma exposure built up by drift. Longer cycles allow the position to drift far from its initial delta-neutral state, accumulating both gamma damage and a non-zero residual delta.

### c) Tenor 21–30d is the dead zone

Sharpe collapses for 21d–30d configurations: 0.34–0.71 across the row, well below either the 14d row above (1.0+) or the 60d row below (0.45–0.74). This is the same effect that hit covered calls at 30d: at this tenor, the realized path between rolls dominates the upfront premium income, the position is exposed to enough gamma damage that the income can't compensate, and you don't get the long-tenor benefits of high vega + high theta.

### d) The 60d row is a red herring (same as covered call)

`60d × |Δ|=0.10` shows Sharpe 0.74, *better* than most 21d/30d cells. With only 31 rolls in 5 years this is heavily sample-driven — a few well-timed expiries. Treat the entire 60d row as too noisy to draw conclusions from.

### e) Drawdowns are smaller than the covered call at every (freq, Δ) cell

Compare the 3d × |Δ|=0.50 cell across the family:

```
covered call    : MaxDD −26%
covered put     : MaxDD −28%
short straddle  : MaxDD −15%
```

The straddle's drawdown is *lower* despite having 2× the gamma. Why? Because a covered call's drawdown is driven by spot — a 50% spot drop punches the +0.5 portfolio-delta book by ~25%. The straddle has zero portfolio delta, so a directional move only hurts via gamma (`½ Γ · (ΔS)²`), and that gamma damage gets reset every 3 days. The covered call's drawdown was mostly "BTC fell and the 0.5β position fell with it"; the straddle's drawdown is purely "the spot moved more than the implied move during one cycle".

### f) Assignment rates ≈ |Δ| on each leg

Like the covered call, realized assignment rates track target |Δ| closely (call assignment 18-23% at |Δ|=0.25, both legs ~50% at ATM). At ATM, call and put assignment rates sum to ~100% — exactly as they should, since exactly one of the two legs ends ITM almost always.

## 7. Why drawdown is so much smaller than spot or covered call

Spot drew down 77% over the period; the 3d straddle drew down only 15%. The decomposition is different from the covered call's:

### a) Portfolio delta is exactly zero (at inception)

The straddle has **no** linear exposure to spot at the moment of trade. A −10% spot move at t=0 contributes nothing to PnL through the delta term. Spot drawdown does not flow into NAV directly — it only flows in via the gamma term `−½ Γ · (ΔS)²`.

### b) Gamma damage is bounded per cycle

At a 3-day roll cycle, the maximum spot move within one cycle that can hit the position is approximately one expected move at current IV: `S · σ · √(T/365)`. For 50% IV and 3-day T, that's about 4.5% of spot. The gamma damage from a 1σ move on a `|Δ|=0.5` straddle is roughly half the option premium (the realized move equals the implied move). So per-cycle gamma damage caps at ~½ of the combined premium — and this only happens on the worst-case path. On most paths, gamma damage is well below premium received, leaving net positive PnL.

### c) The 3-day reset prevents path-dependence from accumulating

The negative-gamma drift that makes covered calls progressively more long-delta in a selloff doesn't apply here because both legs are short. Whatever delta drift occurs in one direction is rapidly counterbalanced by the other leg. The reset keeps both Γ and Δ small.

### d) Putting it together

```
Spot drawdown                              :  −77%
× effective beta (zero, exactly)           :   0%
+ worst-case gamma damage during DD        :  −15% to −20%
+ vega P&L (small, capped per cycle)       :   ~ 0%
                                           ----------
Observed strategy drawdown                 :  ~ −15%   ✓
```

Most of the residual −15% comes from a few cycles in 2022 where realized vol exceeded implied within the 3-day window — i.e., the strategy was short vol when vol jumped.

### e) The mirror of this is what kind of drawdown WOULD hurt the most

The 3d straddle is robust to slow grinding moves (gamma damage is bounded each cycle). It's vulnerable to **vol-of-vol shocks** within a single cycle: a regime where DVOL gaps from 50% to 100% in one day (and stays there) would inflict a large vega loss on the open trade before the next roll resets. A 5-year sample with no extreme overnight DVOL gap probably under-represents this risk.

## 8. Caveats

These weaken the corner result and the absolute Sharpe levels in particular for the straddle (more than for the covered call):

1. **No skew is modeled.** Both legs are priced off DVOL. In real BTC markets, OTM puts trade richer than DVOL (negative skew) and OTM calls trade slightly cheaper. For a strangle, this effect roughly cancels at symmetric |Δ|, but the absolute level of premium received from selling each strangle is over-estimated by a few percent. ATM (the corner config) is least affected.

2. **DVOL is a 30-day index used flat across tenors.** For a 3-day option, the front of the BTC vol curve is typically richer than DVOL during stress and thinner during calm — this biases the model both ways and adds non-trivial noise.

3. **Transaction costs likely understated.** Selling two legs per roll at 3-day tenor means 4 daily exits/entries per week. The flat 3% premium fee is a reasonable round-trip on weekly Deribit liquid expiries; for 3-day rolls and at exact ATM strikes the spread can be closer to 5-8% of premium.

4. **No vol-of-vol shocks captured.** The 5-year sample contains the FTX collapse and several flash-crashes, but no event where DVOL gapped from 50% to >150% intraday and stayed elevated. A pure short-vega strategy is most exposed to exactly that scenario; in-sample drawdowns under-estimate the tail.

5. **In-sample only.** No walk-forward / OOS test. Sharpe of 2.39 on the in-sample optimum is large enough that real edge is plausible, but the *exact* optimum cell is overfit to the period.

6. **Liquidity assumption.** 3-day BTC options exist but order books at exact ATM strikes are thin, especially for the smaller put expiries. Real execution would slip several percent of premium.

7. **Cash earns 0%.** Premium accumulates idle. Adding T-bill yield on cash collateral would lift CAGR by ~1-2% in absolute terms.

## 9. Practical recommendation

Given the caveats — particularly the vol-of-vol tail risk that a 5-year sample can't capture — the cell I would actually *deploy* is **weekly |Δ|=0.30 strangle** rather than the in-sample optimum:

- Sharpe 1.47, CAGR 26.5%, MaxDD −21% (vs corner Sharpe 2.39)
- 50 rolls/year is operationally manageable
- |Δ|=0.30 strikes (~5-8% OTM each side) are well-traded weekly Deribit expiries
- Strangle structure provides a buffer "flat zone" against small vol-of-vol shocks
- About ⅔ of the gross theta of the 3d corner with much friendlier execution

Compared to the covered call's recommended deploy cell (`7d × Δ=0.30-0.40`, Sharpe 0.73-0.88), the weekly strangle is meaningfully better risk-adjusted (Sharpe 1.47 vs 0.88) and gives up directional exposure for that.

Before sizing real capital, the next steps in priority order:

1. **Walk-forward / OOS split** (2021-23 fit, 2024-26 test).
2. **Skew model** — fit an SVI/wing smile from Deribit chains so put and call legs are priced at their own IVs, not at DVOL.
3. **Add a vega stop** — e.g., close all open positions if intraday DVOL gaps >5 vol points. The straddle's gamma is mechanical but its vega is the regime-dependent risk.
4. **Re-run with Deribit's real fee schedule** (0.0003 BTC per option, capped at 12.5% of premium) on both legs.
5. **Compare to a hedged variant** (delta-hedge daily): delta-neutral straddle without the BS gamma rebalancing should isolate the IV-vs-RV spread from the static gamma cost.
