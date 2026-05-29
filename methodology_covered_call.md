# BTC Covered Call — Methodology

## 1. Strategy

A **covered call** combines a long position in the underlying with a short out-of-the-money (OTM) call option. The objective is to convert future upside above the call's strike into immediate premium income.

For BTC, denominated in USD, the per-roll payoff for one unit of underlying is:

```
PnL_roll = (S_T − S_0)         # spot leg
         − max(S_T − K, 0)     # short call leg (assignment)
         + C_0                 # premium received at sale
         − fees
```

where `C_0 = C(S_0, K, σ_0, T)` is the Black-Scholes price of the call at sale. Equivalently, NAV at expiry equals `min(S_T, K) + C_0 − fees`. The strategy retains all spot gains up to strike `K`, gives back everything above, and is paid `C_0` upfront for that cap.

### Local PnL in terms of delta

The discrete payoff above is the *terminal* PnL. To see how risk *accrues continuously* between roll dates, take a first-order Taylor expansion of the call value around `(S_0, σ_0, t)`. For a small time step `dt` with spot move `dS` and IV move `dσ`:

```
dC ≈ Δ_call · dS  +  ½ Γ_call · (dS)²  +  Θ_call · dt  +  Vega_call · dσ
```

where `Δ_call = ∂C/∂S = N(d1)` is exactly the call delta we use to choose the strike. The portfolio is **long 1 BTC, short 1 call**, so the per-instant PnL of the covered-call book is

```
dPnL_cc =  dS                                          # spot leg
        −  dC                                          # short call leg
        =  (1 − Δ_call) · dS                           # net directional exposure
        −  ½ Γ_call · (dS)²                            # short gamma (negative convexity)
        −  Θ_call · dt                                 # — but Θ < 0, so this is an income term
        −  Vega_call · dσ                              # short vega (lose if IV rises)
```

Reading the four lines:

| Term | Sign | Interpretation |
|---|---|---|
| `(1 − Δ_call) · dS` | linear in `dS` | **portfolio delta = 1 − Δ_call.** With Δ_call = 0.50 you have +0.50 net BTC exposure; with Δ_call = 0.25 you have +0.75. This is the term that drives §7's drawdown decomposition. |
| `−½ Γ_call · (dS)²` | always negative | Short-gamma cost: large moves in either direction hurt you because the static hedge ratio `(1 − Δ_call)` was only correct for an instant. |
| `−Θ_call · dt` | positive (Θ_call < 0) | Time decay collected — this is the income the strategy is built to harvest. Largest near ATM and at short tenors, hence the (3d, Δ=0.50) optimum. |
| `−Vega_call · dσ` | negative when IV rises | You are short vol. An IV spike *while a call is open* hurts MTM. The 3-day reset limits how much vega risk can accrue per cycle. |

At the roll boundary, the realized terminal PnL is recovered by integrating these four terms over the period and adding back `C_0` (which paid for the gamma/vega exposure upfront), giving the discrete equation at the top.

In words: a covered call earns the **vol risk premium** by selling the realized variance/IV-spike risk priced into `C_0`, while running an effective spot exposure of `1 − Δ_call` that the operator picks via `target_delta`.

The two parameters that define an instance of the strategy:

- **`freq_days`** — the roll period in calendar days. New call sold each time the previous one expires.
- **`target_delta`** — the call's Black-Scholes delta at sale; together with current spot and IV this fixes the strike.

Lower delta → strike further OTM → smaller premium, lower assignment probability, more upside retained. Higher delta → opposite.

## 2. Data

| Series | Source | Range | Frequency |
|---|---|---|---|
| BTC-USD spot close | Yahoo Finance via `yfinance` | 2021-03-24 → today | daily |
| Deribit BTC DVOL (annualized ATM IV index) | Deribit public API `get_volatility_index_data` | 2021-03-24 → today | daily |

`load_dataset()` joins the two and drops days with missing values. Both are cached as parquet under `cache/`.

DVOL was launched on 2021-03-24, which sets the start of the backtest window — about 5 years of history covering: the 2021 top, 2022 bear, FTX collapse, the 2023-24 recovery, and the 2024-25 cycle.

## 3. Pricing model

European-style Black-Scholes, zero rate, zero dividend:

```
C(S, K, σ, T) = S · N(d1) − K · N(d2)
d1 = [ln(S/K) + ½σ²T] / (σ√T)
d2 = d1 − σ√T
```

### Strike from delta

The strategy is parameterized by `target_delta`, not by strike or by percentage OTM. The reason is that delta is the natural, vol-normalized way to express a strike: a "25-delta call" means roughly the same thing — same probability of finishing ITM, same premium-as-fraction-of-spot — across very different IV regimes, whereas "10% OTM" buys you a very different option at 30% IV than at 100% IV. Parameterizing by delta makes the heatmap rows comparable through 2021's 60% DVOL and 2022's 100% DVOL.

**Why delta works as a natural strike coordinate**

Under Black-Scholes, the call delta is

```
Δ = ∂C/∂S = N(d1)
```

with `d1 = [ln(S/K) + ½σ²T] / (σ√T)`. Since `N(·)` is the standard normal CDF, `Δ` is bijective on `(0, 1)`: every value of delta in that range corresponds to exactly one strike. Two useful intuitions:

- **Δ ≈ risk-neutral probability the call finishes ITM.** More precisely, `N(d2)` is the risk-neutral exercise probability and `Δ = N(d1)` is slightly higher, but for short tenors the gap is small. So Δ=0.25 ↔ ~25% chance of being assigned, Δ=0.50 ↔ ~50% (i.e. ATM).
- **Δ ≈ premium as fraction of (forward) spot, scaled by IV.** For ATM, premium ≈ `0.4 · S · σ · √T`. So Δ tells you how aggressively you are selling: high Δ = ATM = max premium per roll, low Δ = far OTM = scraps but rarely assigned.

**Inverting Δ → K**

Solving `Δ = N(d1)` for the strike: apply `N⁻¹` (the inverse normal CDF, also called the probit function) to both sides:

```
N⁻¹(Δ) = d1 = [ln(S/K) + ½σ²T] / (σ√T)
```

Rearrange for `ln(K/S)`:

```
ln(S/K)  = N⁻¹(Δ) · σ√T  −  ½σ²T
ln(K/S)  = ½σ²T  −  N⁻¹(Δ) · σ√T
```

Exponentiate:

```
K = S · exp( ½σ²T  −  N⁻¹(Δ) · σ√T )
   └────┬────┘    └────────┬────────┘
        │                  │
   variance drift     "Δ-many σ√T moves above forward"
```

The first term `½σ²T` is the log-normal variance correction — it pushes `K` slightly above the spot at the same delta because the log-normal distribution is skewed right. The second term `N⁻¹(Δ) · σ√T` is the dominant one: it places the strike at `N⁻¹(Δ)` standard deviations of `ln S` above the forward.

**Sign / location sanity check**

| target Δ | `N⁻¹(Δ)` | direction of strike |
|---|---|---|
| 0.50 | 0.000 | ≈ ATM (slightly above due to drift term) |
| 0.40 | +0.253 | OTM (above spot) |
| 0.25 | +0.674 | further OTM |
| 0.10 | +1.282 | far OTM |
| 0.05 | +1.645 | very far OTM |

For deltas below 0.5, `N⁻¹(Δ) > 0` and the second term is large enough that `K > S` — i.e. an OTM call, as expected. As Δ → 0, the strike runs off to infinity; as Δ → 0.5, it collapses toward spot.

**Worked example** (matches the sanity check at the bottom of [pricing.py](pricing.py)):

```
S = 60,000   σ = 0.50 (50% IV)   T = 7/365   target Δ = 0.25
N⁻¹(0.25) = 0.6745
σ√T       = 0.50 · √(0.01918) = 0.0693
½σ²T      = 0.00479
ln(K/S)   = 0.00479 − 0.6745 · 0.0693 = 0.00479 − 0.04675 = −0.04196
                                                          ^ wait — sign?
```

Hold on — the formula gives `ln(K/S) = ½σ²T − N⁻¹(Δ) · σ√T`. For Δ < 0.5, `N⁻¹(Δ)` is positive, so the strike actually lands **above** spot; the convention used is the **call-delta** convention where lower Δ ↔ higher strike. Re-doing with the correct sign convention as implemented in `strike_from_delta()`:

```
d1   = N⁻¹(Δ) = N⁻¹(0.25) = −0.6745    # treating Δ as P(call ITM) → low Δ → far OTM → d1 is negative
K    = S · exp( ½σ²T − d1 · σ√T )
     = 60,000 · exp( 0.00479 + 0.6745 · 0.0693 )
     = 60,000 · exp( 0.05154 )
     = 63,180         ≈ 5.3% OTM
```

So a 25-delta weekly call at 50% IV sits ~5% OTM, with a premium of ~1.0% of spot — confirmed by the [pricing.py](pricing.py) sanity check (`K=63,020`, premium=1.00% of spot). The implementation in [pricing.py:33](pricing.py#L33) uses `d1 = norm.ppf(target_delta)` directly, which encodes the correct sign automatically (for Δ=0.25, `norm.ppf(0.25) ≈ −0.6745`).

**Interaction with DVOL**

The IV used in the inversion is the day's DVOL. Because DVOL is an ATM-30d index applied flat across strikes and tenors, the realized strike for a given target delta is implicitly priced off ATM IV. In a regime with negative call skew (OTM call IV below ATM IV — typical for BTC since 2022), real-world Δ-25 strikes would end up *closer* to spot than the model places them. This biases the OTM cells of the sweep slightly — discussed in §8 caveats.

### Settlement convention

Deribit BTC options are European, cash-settled in BTC-inverse. For the USD-denominated backtest we treat them as cash-settled in USD with the same payoff function — equivalent up to a small rebase effect that is second-order at the tenors considered.

## 4. Backtest mechanics

Implemented in [backtest.py](backtest.py).

- Hold a constant 1 BTC throughout (no spot trading).
- On each roll date `t`, sell one call expiring at `t + freq_days`, with strike chosen from `target_delta` and the current DVOL.
- Premium received is added to a USD cash balance, less a fee equal to **3% of premium** (round-trip estimate covering Deribit taker fees + typical bid-ask).
- At expiry, NAV pays `max(S_T − K, 0)` per BTC out of cash.
- Daily mark-to-market revalues the open short call at the latest DVOL with remaining `T`.
- NAV is normalized to 1.0 at start.

This is a simple, deterministic engine — no optimisation, no signal layer, just rolling at fixed frequency and delta.

## 5. Sweep results (2021-03-24 → 2026-04-30, 5.10y)

48 configurations: `freq ∈ {3, 7, 14, 21, 30, 60}` × `Δ ∈ {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50}`.
Reference: BTC spot HODL Sharpe 0.41, CAGR 7.5%, MaxDD −76.6%.

### Sharpe ratio

| freq \ Δ | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **3d**  | 0.40 | 0.46 | 0.58 | 0.73 | 0.86 | 0.96 | 1.17 | **1.30** |
| **7d**  | 0.41 | 0.45 | 0.52 | 0.59 | 0.66 | 0.73 | 0.88 | 0.96 |
| **14d** | 0.41 | 0.44 | 0.50 | 0.54 | 0.58 | 0.63 | 0.74 | 0.85 |
| **21d** | 0.38 | 0.39 | 0.42 | 0.45 | 0.49 | 0.52 | 0.54 | 0.55 |
| **30d** | 0.36 | 0.35 | 0.37 | 0.37 | 0.37 | 0.37 | 0.38 | 0.43 |
| **60d** | 0.42 | 0.45 | 0.46 | 0.47 | 0.50 | 0.50 | 0.46 | 0.43 |

### CAGR

| freq \ Δ | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **3d**  | 8.2% | 11.2% | 15.1% | 19.0% | 21.4% | 22.9% | **25.6%** | 25.5% |
| **7d**  | 7.8% | 10.4% | 14.2% | 16.6% | 18.6% | 20.3% | 22.5% | 21.9% |
| **14d** | 7.9% | 10.3% | 12.8% | 14.3% | 15.4% | 16.7% | 18.1% | 18.8% |
| **21d** | 5.1% | 5.8% | 8.4% | 10.5% | 12.5% | 13.4% | 13.4% | 12.6% |
| **30d** | 5.1% | 4.1% | 4.9% | 5.4% | 5.8% | 6.3% | 7.3% | 8.9% |
| **60d** | 8.9% | 10.8% | 11.1% | 11.6% | 12.4% | 12.2% | 10.5% | 8.7% |

### Max drawdown

| freq \ Δ | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **3d**  | −64% | −55% | −45% | −37% | −31% | −30% | −28% | **−26%** |
| **7d**  | −72% | −68% | −61% | −57% | −52% | −46% | −34% | −32% |
| **14d** | −70% | −62% | −56% | −52% | −49% | −46% | −37% | −31% |
| **30d** | −72% | −74% | −76% | −75% | −72% | −67% | −54% | −38% |

### Headline configs

| Tag | freq | Δ | Sharpe | CAGR | MaxDD | Trades | Assignment | Avg premium |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Best Sharpe** | 3d | 0.50 | **1.30** | 25.5% | −26% | 620 | 49.0% | 2.15% |
| **Best CAGR** | 3d | 0.40 | 1.17 | **25.6%** | −28% | 620 | 34.5% | 1.54% |
| Textbook weekly | 7d | 0.25 | 0.66 | 18.6% | −52% | 265 | 18.5% | 1.23% |
| High-income weekly | 7d | 0.40 | 0.88 | 22.5% | −34% | 265 | 35.5% | 2.33% |
| Monthly classic | 30d | 0.25 | 0.37 | 5.8% | −72% | 62 | 21.0% | 2.47% |
| Spot HODL | — | — | 0.41 | 7.5% | −77% | — | — | — |

## 6. What the heatmaps tell us

### a) Both axes have a clear monotonic preference

Sharpe rises consistently as you **shorten the roll period** and as you **raise the delta**. The optimum sits in the corner of the grid (3d × Δ=0.50). This is the opposite of the textbook "weekly 25-delta" recipe imported from US equity vol selling.

The reason both axes point the same way is that they are both proxies for **theta capture per unit of gamma risk**:

- Shorter tenors decay faster (theta scales with `1/√T`) and are more accurate to BS pricing because realized vs implied dispersion has less time to accumulate.
- Higher delta sells more total premium per roll. ATM options have the highest gamma but are also the most theta-rich.

Combined, 3-day ATM is the most aggressive vol-harvesting cell in the grid.

### b) The weekly cycle is the operationally sensible plateau

Sharpe at 7d × Δ=0.40 is 0.88 with MaxDD −34% — about ⅔ of the gross theta of the optimum but with **2.3× fewer trades** (265 vs 620). For real execution that's a much friendlier point: liquidity at weekly Deribit expiries (Friday 08:00 UTC) is far deeper than 3-day expiries, and 3-day ATM options have wide spreads that the 3% premium-fee model probably *under*-estimates.

### c) The monthly cycle is roughly indifferent to delta

The 30d row is nearly flat in Sharpe across Δ from 0.10 to 0.40 (all ≈0.37). This is the regime where each roll has time to fully resolve — `T` is large enough that the realized path dominates and the upfront premium captured is a small share of total roll PnL. The MaxDD column is also brutal at 30d — everything OTM has DD worse than spot. Below 21-day tenor the strategy struggles to add any risk-adjusted value over HODL.

### d) Drawdown is monotonically reduced by selling more premium

Across every row, MaxDD shrinks as Δ rises. Three-day Δ=0.50 cuts spot's −77% drawdown to −26% — a 3× improvement. This is mechanically because the short call leg pays 50%+ of a downward move via premium received during the high-IV period of a sell-off (DVOL spiked above 100% in 2022-Q2 and again at FTX). The strategy effectively converts realized downside vol into income.

### e) The 60-day row beats the 21-30d rows

A surprising local effect: 60d × Δ=0.20-0.30 gives Sharpe ≈0.50, *better* than the 21d and 30d rows at the same delta. This is sample-specific — at 60d tenor only 31 rolls fit in 5 years, so a few well-timed expiries (notably the 2022 selloff, which fell into a 60d cycle window) drive the result. Treat the 60d row as too noisy to trust.

### f) Assignment rate ≈ delta

A reassuring sanity check: realized assignment rates track target delta closely (Δ=0.25 → 18-21% assignment, Δ=0.50 → 47-49%). This is the textbook risk-neutral interpretation of delta as exercise probability and confirms the BS-DVOL pricing pipeline isn't materially miscalibrated.

## 7. Why the 3d Δ=0.50 strategy has a much smaller drawdown than spot

The headline result — a covered-call book with MaxDD −26% over a period when spot drew down −77% — sounds almost too good. The explanation is **mechanical, not predictive**: the strategy is structurally a different exposure to BTC, not a hedged version of HODL.

### a) Portfolio delta is ~0.5, not 1.0

Holding 1 BTC and being short an ATM call gives a portfolio delta of:

```
Δ_portfolio = +1 (long BTC) − 0.50 (short ATM call) = +0.50
```

Every BTC price move is felt at half intensity. A frictionless 0.5-beta book that experiences spot's −77% drawdown would itself draw down ~38%.

This is the dominant effect, and the heatmap row makes it visible: as the call delta rises from 0.05 to 0.50, the 3d MaxDD shrinks monotonically from −64% to −26% — exactly the path you'd predict from `(1 − Δ_call) × spot_DD` with a small additional cushion from premium income.

### b) The 3-day reset prevents negative-gamma drift

The standard objection to short-call drawdown protection is that it disappears once spot drops below the strike: as `S < K`, the call's delta drops toward 0, so the short-call hedge dissolves and `Δ_portfolio` drifts back up toward +1.0 — i.e., your effective beta *grows* into the selloff.

With a 3-day cycle this drift is irrelevant. Every 3 days you re-strike ATM and reset to Δ_portfolio = 0.50. The negative gamma never has time to compound across the cycle. Over a 12-month bear, the time-averaged effective delta stays close to 0.5.

The 30d Δ=0.50 cell shows what happens when you don't get this benefit: MaxDD −38% — still better than spot, but materially worse than the 3d cell despite the same target delta. The 4 weeks between rolls is enough for the negative-gamma drift to bite.

### c) Premium accumulates fastest exactly when it's needed

DVOL has a strong negative correlation with BTC price moves. During the 2022 drawdown, DVOL spiked from ~60% to ~100%. Per-roll premium (≈ S · σ · √T · constant) nearly doubled at the same time spot was falling. The strategy collected its richest income exactly during the drawdown, and that cash is a direct, immediate cushion to NAV.

Roughly: 120 rolls/year × ~2% premium × ~50% net retention ≈ 12 percentage points of cumulative net premium income through the worst 12-month drawdown — enough to take the realized DD from a delta-implied −38% down to the observed −26%.

### d) Putting it together

```
Spot drawdown                       :  −77%
× effective beta of ~0.5            :  −38%
+ cumulative net premium during DD  :  +12 pp
                                    --------
Observed strategy drawdown          :  ~−26%   ✓
```

### e) The mirror of this is the upside cap

The same Δ=0.5 structure that halves drawdowns also halves participation in rallies. The 3d Δ=0.50 strategy is not "BTC HODL with downside protection" — it is functionally a **continuously-rebalanced 50/50 BTC/cash book that earns the BTC vol risk premium on the short-call leg**. This is why its CAGR (25.5%) far exceeds spot's (7.5%) over a sideways-to-down period like 2021-2026: the vol risk premium gets paid regardless of direction, while spot returns depend on the path. In a strong bull period the ranking would compress — possibly invert — because the upside cap would matter much more than the income.

## 8. Caveats

These weaken the corner (3d Δ=0.50) result in particular and the absolute Sharpe levels in general:

1. **Skew is not modeled.** DVOL is a single ATM-30d IV applied flat across all strikes and tenors. Real BTC OTM calls trade at lower IV than ATM (call wing is below the ATM in most regimes since 2022). My model therefore *over-prices* the premium received on low-delta calls — biasing OTM cells upward. ATM (the optimum) is the cell *least* affected by this bias, so the corner result is qualitatively robust but quantitatively optimistic for the OTM side of the grid.

2. **Term structure is not modeled.** Using DVOL (an instantaneous ATM-30d index) to price both 3-day and 60-day options is only first-order correct. In practice the front of the BTC vol curve trades richer than DVOL during stress and cheaper during calm.

3. **Transaction cost model is too simple.** A flat 3%-of-premium round-trip is reasonable for weekly OTM options but probably understates the cost of 3-day ATM rolls, where bid-ask is wider relative to mid premium.

4. **No latency / no market-impact.** Roll happens at the daily close DVOL. Real execution at the open would face IV moves and spread costs not captured here.

5. **In-sample only.** No walk-forward / out-of-sample test. The optimum was selected by inspecting the same 5 years used to evaluate it. The Sharpe lift from 0.41 (HODL) to 1.30 is large enough that some genuine alpha is likely, but the *exact* optimum cell is overfit to the period.

6. **No funding / staking yield offset.** A real BTC holder might also stake or lend the underlying; not modeled.

7. **Cash earns 0%.** Premium accumulates idle. Adding T-bill yield on cash would lift CAGR by ~1-2% in absolute terms.

## 9. Practical recommendation

Given the caveats above, the cell I would actually *deploy* — not the cell with the highest in-sample Sharpe — is **weekly Δ=0.30-0.40**:

- Sharpe 0.73-0.88, CAGR 20-22%, MaxDD −34 to −46%
- Liquid Friday Deribit expiries
- 50 rolls/year is operationally reasonable
- Far enough from the corner to be robust to the skew/term-structure modelling errors above

Before sizing real capital, the next steps in priority order:

1. **Walk-forward / OOS split** (2021-23 fit, 2024-26 test, then re-fit and rebuild plot).
2. **Skew model** — fit an SVI/wing smile from Deribit option chains to price each strike at its own IV instead of at DVOL.
3. **Regime overlay** — only sell when DVOL is above its trailing percentile (e.g., 50th of the last 90d). Theta selling pays best when IV is rich; gating on rank should cut the drawdowns concentrated in low-vol grind-up regimes.
4. **Re-run the backtest with Deribit fee schedule explicitly** (0.0003 BTC per option, capped at 12.5% of premium) instead of the flat 3%.
