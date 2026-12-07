# Model Analysis: Why the Meta-Label Model Does Not Pay

Companion to [feature_analysis.md](feature_analysis.md), [status.md](status.md) and [pending.md](pending.md). Written 2026-12-07 for the old 5m system (now closed, see status.md).

- **Data:** `data/ml_13_48_200_v3.parquet` (v2 / v1 where stated), **dev only** (2023-12-05 → 2026-05-19, 366k entries). The holdout was never loaded.
- **Evaluation:** `features.walk_forward` (5 folds, 24 h embargo), out-of-fold period 2024-08-30 → 2026-05-19 (258k entries, **91 weeks**). Unweighted. "Picks" = top 20 % by prediction, with the cut-off taken from the training predictions.
- **Models:** the simple notebook settings (logistic C 0.01 · random forest leaf 5000 · LightGBM 4 leaves / 150 trees · XGBoost depth 2 / 150 trees).
- **Scripts:** `analysis/model_report/m1_…` to `m7_…`. The ones marked in their docstring log trials.

---

## 0. Summary

1. **The model picks good weeks, not good trades.** Pooled AUC is 0.52, but inside the same coin and week it is 0.503. Its average prediction per week tracks that week's win rate (Spearman +0.27 to +0.40). Feature combinations add nothing: LightGBM with 2 leaves (no interactions) scores the same as with 4 or 16 (§1).
2. **The "features are stronger inside a week" result was look-ahead.** Comparing a trade with its calendar week uses the rest of that week. The same comparison against the **past** 7 days carries no extra signal, and models with these relative features are worse (§2).
3. **The candle features (v3) and the outcomes of recently closed trades** do not lift the model. `closed_label_20` (win rate of the coin's last 20 closed trades) is one of the most stable single features: 5/5 folds, the same direction in 2024, 2025 and 2026 (§3, §4).
4. **The best model's lift is not statistically significant.** Picks minus all entries is +0.48 pp ROE per trade, 95 % CI [−0.46, +1.48] (week-block bootstrap). The picks' ROE CI is ±1.3 pp, so **every change compared in steps 1–9 (0.1–0.3 pp) is inside the noise** (§5).
5. **Costs move ROE more than the model does.** Maker fees (0.02 % per side) give the picks +0.34 % per trade and the plain rule −0.17 %. Taker fee + 0.01 % slippage gives the picks −0.11 % (§5).
6. **2026 is a different regime:** lower volatility, smaller losses, more shorts, shorts winning. The model's main features (volatility, `behind_age_4h`, `btc_ret_48`) flip direction in 2026. The trend-persistence features do not flip. Choosing features inside each training fold cannot foresee this, because the features that flip were stable in every training half-year (§6).

**Bottom line:** with features from the same OHLCV candles, the ceiling is about AUC 0.52. With 91 out-of-fold weeks, a lift of that size cannot be told apart from zero. Further feature engineering on these candles is unlikely to change the conclusion. What could change it is new information, more weeks of data, or cheaper execution (§7).

---

## 1. What the model actually ranks (`m2_within_week.py`)

v2 out-of-fold predictions. AUC is computed inside each group, then averaged with group size as the weight (groups with ≥ 200 entries; ≥ 30 in brackets).

| comparison | logistic | random forest | LightGBM |
|---|---|---|---|
| pooled | 0.514 | 0.521 | 0.520 |
| same coin | 0.514 | 0.518 | 0.517 |
| same side | 0.514 | 0.521 | 0.521 |
| same week | 0.505 | 0.505 | 0.508 |
| **same coin + week** | 0.505 | 0.495 | **0.502** (0.503) |
| same coin + day | 0.434 | 0.336 | 0.389 (0.482) |
| weekly mean prediction vs weekly win rate (Spearman, 91 weeks) | +0.27 | +0.40 | +0.38 |

The skill is a slow regime filter. Inside a week the model ranks no better than a coin flip, and inside a day slightly backwards.

**Feature combinations** (LightGBM, v2, only the tree size changes):

| leaves | interactions | test AUC | last fold | train AUC | picks ROE |
|---|---|---|---|---|---|
| 2 | none (one feature per tree) | 0.518 | 0.492 | 0.559 | +0.08 % |
| 4 | small | 0.520 | 0.491 | 0.587 | −0.20 % |
| 16 | many | 0.518 | 0.484 | 0.611 | −0.27 % |

Bigger trees only raise train AUC. Logistic (linear) reaches 0.514, so the small gain of the trees comes from non-linear shapes (for example the `momentum_age` threshold), not from combining features.

## 2. Relative features and the look-ahead trap (`m3a`, `m3b`, `m3c`)

Measured inside calendar weeks, 24 of 63 features flipped direction and were up to twice as strong as pooled (for example `spread_mid_200` 0.447). The same feature as a z-score against different windows (pooled AUC):

| feature | raw | past 1 day | past 7 days | centred 7 days (future) | next 7 days only (future) |
|---|---|---|---|---|---|
| `spread_mid_200` | 0.504 | 0.509 | 0.510 | **0.455** | **0.456** |
| `dist_200` | 0.504 | 0.507 | 0.511 | 0.463 | 0.463 |
| `trend_age` | 0.503 | 0.509 | 0.506 | 0.465 | 0.465 |
| `zone_behind_4h` | 0.482 | 0.495 | 0.490 | 0.457 | 0.456 |
| `zone_ahead_1d` | 0.475 | 0.488 | 0.474 | **0.531** | 0.520 |
| `atr_pct` | 0.517 | 0.510 | 0.523 | 0.480 | 0.463 |
| `momentum_age` | 0.513 | 0.512 | 0.512 | 0.498 | 0.497 |

The strong values appear only when the window contains the future. "The trend is more extended now than over the coming week" means the trend is about to end, which cannot be known at the entry.

Past-7-day percentiles for all 63 features (`train_utils.add_relative`): mean |AUC − 0.5| is 0.0062 against 0.0069 raw. 0 features are stable in 5/5 folds with |AUC − 0.5| ≥ 0.015, against 2 raw.

| model (v3) | features | AUC | last fold | picks win / ROE |
|---|---|---|---|---|
| LightGBM raw | 63 | 0.520 | 0.489 | 48.6 % / −0.31 % |
| LightGBM raw + relative 7D | 126 | 0.517 | 0.489 | 47.7 % / −0.55 % |
| LightGBM relative only | 63 | 0.511 | 0.485 | 46.9 % / −0.78 % |
| logistic raw + relative 7D | 126 | 0.510 | 0.495 | 47.2 % / −0.29 % |
| logistic relative only | 63 | 0.512 | 0.495 | 48.6 % / −0.43 % |

## 3. Candle features (v3)

Added in `features.py`: `with_5` (how many of the last 5 candles closed with the trade), `streak`, `hh_5`, `body_5`, `range_5`, `fast_slope_5` (EMA13 over 5 × 15m candles), `swing_behind`, `pullback`.

| feature | AUC | folds same side | last fold | win by quintile (low → high) |
|---|---|---|---|---|
| `with_5` | 0.497 | 4 | 0.498 | 0.473 → 0.462 |
| `streak` | 0.498 | 4 | 0.499 | 0.479 → 0.459 |
| `body_5` | 0.496 | 4 | 0.498 | 0.470 → 0.462 |
| `fast_slope_5` | 0.510 | 4 | 0.513 | 0.456 → 0.481 |
| `pullback` | 0.509 | 5 | 0.505 | 0.454 → 0.476 |
| `swing_behind` | 0.494 | 3 | 0.500 | 0.476 → 0.466 |

- More candles in the trade direction before the entry go with slightly **fewer** wins: a late entry, the same exhaustion seen in taker flow.
- Entering after a pullback is slightly better.
- Models on v3: AUC 0.514–0.521, last fold 0.485–0.489 (unchanged from v2). None of the new features is in the LightGBM top 15.

## 4. Outcomes of recently closed trades (`m4a`, `m4b`)

`train_utils.add_closed_trades`: the mean label / ROE of the last k trades that had **already exited** before the entry (trades still open are unknown). For BTC the newest closed trade is a median of 3.1 h old (90 %: 9.9 h).

| feature | AUC | folds same side | fold AUCs | win by quintile |
|---|---|---|---|---|
| `closed_label_20` (same coin) | **0.518** | **5** | 0.508 0.532 0.502 0.543 **0.508** | 0.456 → 0.494 |
| `closed_label_20_side` | 0.516 | 5 | 0.507 0.520 0.506 0.539 0.507 | 0.459 → 0.493 |
| `closed_roe_20` | 0.516 | 4 | 0.515 0.528 0.486 0.540 0.514 | 0.458 → 0.501 |
| `closed_label_5` | 0.513 | 2 | | 0.472 → 0.490 |
| `closed_label_100_all` (all coins) | 0.509 | 3 | | 0.453 → 0.484 |

`closed_label_20` has AUC 0.515 / 0.523 / 0.515 in 2024 / 2025 / 2026, one of the few features that hold in 2026. Its Spearman correlation is 0.55 with `trend_age` and `spread_mid_200`.

| model (v3 + 12 closed-trade features) | AUC | last fold | picks win / ROE |
|---|---|---|---|
| logistic | 0.509 | 0.487 | 47.3 % / −0.23 % |
| random forest | 0.520 | 0.491 | 49.6 % / −0.02 % |
| LightGBM | 0.516 | 0.493 | 48.2 % / −0.19 % |

The trees use the slow all-coin versions (`closed_label_500_all`, `closed_label_100_side`), so no lift.

## 5. Is the lift real? (`m5_lift_and_costs.py`, random forest v3)

**Deciles of the prediction** (ranked inside each fold):

| decile | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| win | 0.431 | 0.439 | 0.445 | 0.451 | 0.453 | 0.465 | 0.472 | 0.462 | 0.499 | 0.494 |
| ROE % | −0.73 | −0.70 | −0.73 | −0.59 | −0.73 | −0.66 | −0.63 | −0.40 | **+0.23** | −0.21 |

The win rate rises steadily (6 pp from bottom to top). Only decile 8 is above zero.

**Week-block bootstrap** (2000 resamples of the 91 weeks, all coins together):

| | mean | 95 % CI |
|---|---|---|
| picks ROE per trade | −0.01 % | [−1.28, +1.28] |
| all entries ROE per trade | −0.52 % | [−0.95, −0.06] |
| picks minus all | +0.48 pp | [−0.46, +1.48], P(≤ 0) = 0.18 |
| picks win rate | 49.6 % | [46.1, 52.8] (break-even 50.3 %) |

- The plain rule loses with confidence.
- The model's improvement is likely, but not shown.
- Differences between trials smaller than ~1 pp ROE (or ~0.006 AUC) cannot be resolved with 91 weeks.

**Costs** (ROE per trade, %; leverage 5, so each 0.01 % per side = 0.10 pp):

| cost per side | all entries | picks |
|---|---|---|
| maker 0.02 % | −0.17 | **+0.34** |
| taker 0.055 % (now) | −0.52 | −0.01 |
| taker + 0.01 % slippage | −0.62 | −0.11 |
| taker + 0.03 % slippage | −0.82 | −0.31 |
| 0.1 % | −0.97 | −0.46 |

**Subsets:**

| subset | AUC | all: win / ROE | picks: win / ROE |
|---|---|---|---|
| BTC only | 0.514 | 43.0 % / −0.73 % | 47.4 % / −0.77 % (11 % taken) |
| long | 0.513 | 45.3 % / −0.46 % | 47.7 % / −0.11 % |
| short | **0.530** | 47.0 % / −0.58 % | 51.7 % / +0.09 % |

## 6. What changed in 2026 (`m6_year_2026.py`, `m7_stable_selection.py`)

| half | entries | win | ROE % | avg win % | avg loss % | stop % | `atr_pct` × 1000 | long share | win long | win short |
|---|---|---|---|---|---|---|---|---|---|---|
| 2024 H1 | 71k | 0.462 | −0.90 | 6.54 | −7.28 | 46.3 | 2.53 | 0.55 | 0.466 | 0.457 |
| 2024 H2 | 75k | 0.479 | −0.32 | 7.82 | −7.79 | 45.9 | 2.63 | 0.58 | 0.464 | 0.499 |
| 2025 H1 | 75k | 0.466 | −0.55 | 7.66 | −7.72 | 46.8 | 2.65 | 0.51 | 0.454 | 0.479 |
| 2025 H2 | 76k | 0.437 | −0.90 | 6.17 | −6.39 | 49.0 | 2.42 | 0.54 | 0.439 | 0.435 |
| **2026 H1** | 58k | **0.487** | **+0.20** | 6.67 | **−5.93** | 44.4 | **2.09** | **0.47** | 0.472 | **0.500** |

- Lower volatility makes the 5-ATR stop cheaper in ROE, while the average win holds up.
- The episode structure is unchanged: median 9 candles, 5.7 % of episodes ≥ 48, and entries in those episodes win 68 %.

**Feature direction per year** (AUC):

| feature | 2024 | 2025 | 2026 | |
|---|---|---|---|---|
| `atr_z_week` | 0.524 | 0.535 | 0.493 | **flips** |
| `atr_1h_over_5m` | 0.477 | 0.471 | 0.509 | **flips** |
| `behind_age_4h` | 0.518 | 0.519 | 0.478 | **flips** |
| `btc_ret_48` | 0.517 | 0.507 | 0.495 | **flips** |
| `zone_ahead_1d` | 0.480 | 0.464 | 0.493 | weakens |
| `momentum_age` | 0.515 | 0.510 | 0.518 | holds |
| `mid_slope` | 0.524 | 0.502 | 0.518 | holds |
| `fast_slope_5` | 0.512 | 0.507 | 0.516 | holds |
| `pullback` | 0.513 | 0.507 | 0.507 | holds |
| `closed_label_20` | 0.515 | 0.523 | 0.515 | holds |

The flipping features are the model's top ones (volatility, 4h zone age, BTC lead). The trend-persistence group holds.

**Fold-internal stable selection.** Per training fold, keep features with the same AUC side in every half-year of that training data and |AUC − 0.5| ≥ 0.01 (21–29 features). Result: logistic AUC 0.514 (last fold 0.496), LightGBM 0.520 (last fold 0.491). For fold 5 the rule kept `atr_z_week`, `atr_1h_over_5m`, `btc_ret_48` and `behind_age_4h`: they were stable through 2025 and flipped only in 2026.

**Top N features only** (`m8_top_features.py`, 2026-12-08). Per training fold, rank features by LightGBM gain on that training block, refit with the top N. AUC for top 5 / 10 / 20 / 30 / all 63: 0.517 / 0.515 / 0.517 / 0.520 / 0.519 (last fold 0.488–0.491), picks precision 48.1–48.8 %. The weak features do not add noise: removing them changes nothing.

Picking the trend-persistence features by hand now would use the 2026 result. That is test-set selection, and it would show up as a false pass on the last fold.

## 7. What to do next

In order of expected value:

1. **More weeks of data (statistical power).** The CI on picks ROE is ±1.3 pp with 91 out-of-fold weeks. `download_data.py` fetches only `YEARS = 3`, while the Binance spot archive goes back to 2017–2018 for BTC, ETH, BNB and XRP (SOL from 2020-08). More history and more coins would narrow every comparison. It also tests whether the regime-filter skill holds over several market cycles.
2. **Execution cost.** Maker entries change ROE by +0.35 pp per trade, more than any model. Simulate a limit entry at the signal close, filled only if the next candle trades through it, and measure the fill rate and the adverse selection (do the trades that fill win less?).
3. **New information** (pending.md, next step 8): perp funding rate and open interest. This is the only feature source not yet tested, and it varies between trades in the same week.
4. **A pre-registered trend-only model**, if the user wants to test the §6 observation. Write the feature list down *before* any new data (for example `momentum_age`, `mid_slope`, `fast_slope_5`, `pullback`, `closed_label_20`). Judge it only on data not yet used: new history from item 1, or the holdout once the rules allow it.
5. Shorts rank better than longs (AUC 0.530 vs 0.513). This is worth one check on the new history before acting on it.
6. **Higher-timeframe entry** (added 2026-12-08, from paper_analysis.md §10). Papers find more predictability at longer horizons, and the fee is smaller next to a bigger move. Try the same rule on 1h or 4h candles.

Trials: `results/trials.csv` has 48 rows after this analysis (46 model runs).
