# Feature Analysis: What the 67 Meta-Label Features Carry

Companion to [ml_train.md](ml_train.md) and [research_gap.md](research_gap.md). Written 2026-12-07.

- **Data:** `data/ml_13_48_200.parquet` (EMA set 13/48/200, `SLOPE_MIN 0.05`, label exits from `stop_loss.py`).
- **Period:** **dev only**, 2023-12-05 → 2026-05-19, 366,007 entries. The 75,862 holdout rows were split off with `features.split_holdout` and never analysed.
- **Scripts:** `analysis/feature_report/` (numpy + pandas only). Run order is in each file's docstring.
- **Direction convention:** AUC > 0.5 means a *higher* feature value goes with *more* wins. Every feature is side-relative, so "higher" means "more in favour of the trade".
- **ROE** is per trade, as a fraction of margin: −0.0052 = −0.52 %.

---

## 0. Summary

1. **The uniqueness weights change the conclusions.** `weight` is correlated with the label (Spearman −0.24). It moves the base rate from 46.6 % (unweighted) to 37.1 % (weighted). Nine features change direction between the weighted and unweighted views.
   - A model trained with the weights ranks well in weighted terms (AUC 0.526) but not trades (0.503).
   - P&L is the sum over trades, so the unweighted view is the one that pays (§2).
2. **The real target is "how long does the momentum episode last".** Episodes of ≥ 48 candles win 66–82 % of their entries; episodes of ≤ 24 candles win 35–38 %. In 65 % of episodes every entry has the same label (§2).
3. **Each feature alone is weak.** The best unweighted AUC is 0.525 (|AUC − 0.5| ≤ 0.025).
   - 16 of 67 are significant and keep their sign in ≥ 4 of 5 walk-forward folds.
   - No single-feature decile is reliably above break-even (§3, §4).
4. **Combined, they give a small lift that fades.**
   - A walk-forward ridge logistic reaches out-of-fold AUC 0.517.
   - Its top 20 % of entries win 48.8 % (vs 46.1 %), with mean ROE +0.10 % (vs −0.52 %).
   - The **last fold (2026-01-14 → 2026-05-19) has AUC 0.49–0.50**, so there is no ranking skill in the half-year right before the holdout (§7).
5. **Cleanup needed before LightGBM** (§6):
   - 3 features are near-constant.
   - The BTC-lead features identify BTC rows.
   - The round-number grid jumps ×10 when a coin crosses a power of ten.
   - `momentum_age` is reset by the slope filter inside running trends.
   - 9 pairs are near-duplicates. The 67 features span only **35** effective dimensions.
6. **What carries signal** (unweighted, stable):
   - volatility regime
   - trend strength and age
   - room to the opposing zone, and that zone's touch count
   - taker flow, read **contrarian**: strong flow in the trade direction goes with *fewer* wins

---

## 1. Basic facts (dev)

| item | value |
|---|---|
| entries / effective trades (sum of `weight`) | 366,007 / 12,698 |
| momentum episodes (runs of consecutive entries) | 24,871, median 9 candles |
| P(label = label of the previous candle's entry) | 0.920 |
| base rate unweighted / weighted | **46.59 % / 37.05 %** |
| break-even win rate (avg win vs avg loss) | 50.28 % |
| mean ROE per trade | −0.52 % |
| exits | stop 46.5 % · trail 48.0 % (90 % of them wins) · time 4.6 % · take-profit 0.9 % |
| base rate by side | long 45.9 % · short 47.4 % |
| base rate by coin | BTC 43.8 % · BNB 45.5 % · XRP 47.6 % · ETH 48.0 % · SOL 48.1 % |
| base rate by year | 2024 47.0 % · 2025 45.2 % · 2026 (to May) 48.7 % |

Data integrity checks passed:
- The master files match the raw 5m CSVs candle for candle, so `dropna()` dropped no rows and `shift(k)` / rolling features never skip a gap.
- No `inf` values anywhere.
- NaN only in warm-up rows (largest: `atr_z_week`, 1,306 rows).

---

## 2. The weight problem

### Why the weight follows the label
`weight` is average uniqueness: the mean of 1 / (trades open at the same time) over a trade's life.
- A long momentum episode contains many entries that overlap each other, so each gets a small weight.
- A short, whipsaw episode has few overlapping entries, so each gets a large weight.
- Episode length decides the label:

| total episode length (candles) | share of rows | share of weight | win rate | mean weight |
|---|---|---|---|---|
| ≤ 3 | 6.2 % | 10.1 % | 38.5 % | 0.057 |
| 4–6 | 6.5 % | 9.3 % | 37.3 % | 0.049 |
| 7–12 | 12.8 % | 15.9 % | 35.2 % | 0.043 |
| 13–24 | 23.2 % | 24.6 % | 36.9 % | 0.037 |
| 25–48 | 29.9 % | 25.6 % | 47.5 % | 0.030 |
| 49–96 | 18.9 % | 13.0 % | **65.8 %** | 0.024 |
| > 96 | 2.6 % | 1.5 % | **82.0 %** | 0.020 |

Weighting moves emphasis from long winning episodes to short losing ones. Episode length is future information, and `weight` is built from `exit_idx` and from later signals. It is fine as a training weight in principle, but here it is **label-correlated**.

### Effect on feature conclusions

| feature | weighted AUC | unweighted AUC | what changes |
|---|---|---|---|
| `zone_ahead_15m` | 0.484 | **0.509** | weighted: less room ahead is better; unweighted: more room is better |
| `range_pos_15m` / `range_pos_1h` | 0.520 / 0.517 | 0.494 / 0.495 | direction flips |
| `zone_behind_1h` / `_4h` / `_1d` | 0.513 / 0.509 / 0.506 | 0.485 / 0.482 / 0.490 | direction flips |
| `taker_z` | 0.508 | 0.495 | direction flips |
| `trades_z`, `ret_288` | 0.495, 0.512 | 0.511, 0.493 | direction flips |
| `dist_200`, `dist_mid`, `ret_3`, `body`, `dist_fast` | 0.522–0.532 | 0.497–0.507 | strong weighted, gone unweighted |
| `atr_z_week`, `atr_pct`, `atr_1h_over_5m`, `zone_ahead_1d` | 0.499, 0.499, 0.503, 0.488 | 0.523, 0.517, 0.480, 0.475 | weak or absent weighted, among the strongest unweighted |

### Effect on a model (walk-forward, same features; §7)

| training | AUC on trades (unweighted) | weighted AUC | top-20 % win rate | top-20 % ROE |
|---|---|---|---|---|
| unweighted | **0.517** | 0.502 | 48.8 % | **+0.10 %** |
| uniqueness weights | 0.503 | **0.526** | 46.6 % | −0.39 % |
| uniqueness weights, rescaled to keep the class shares | 0.503 | 0.526 | 46.5 % | −0.40 % |

The two objectives are almost unrelated:
- The weighted model learns which **short episodes** win.
- The unweighted model learns which trades sit in **long episodes**.

Rescaling the weights to keep the class shares does not help, because the problem is *which* rows get weight, not the class prior.

**What to do**
- Report every metric **unweighted**, since that is the P&L of taking the trades, with block-bootstrap confidence intervals by calendar week across all coins.
- Treat `sample_weight` as a hyperparameter, not a default. Compare:
  - (a) unweighted
  - (b) unweighted on every 3rd entry (a label-independent way to reduce duplication)
  - (c) uniqueness weights

  Log each as a trial.
- Calibrate probabilities on unweighted out-of-fold predictions.

---

## 3. Univariate ranking (unweighted)

Weighted AUC, IC and per-coin / per-side values are in the script output (`univariate.csv`, `univariate_unweighted.csv`). **No feature flips sign between longs and shorts**, which supports the side-relative design. The top features also agree across all 5 coins.

The 16 features whose 95 % CI excludes 0.5 (block bootstrap by week) and that keep the same sign in ≥ 4 of 5 folds:

| feature | AUC | folds | reading |
|---|---|---|---|
| `zone_ahead_1d` | 0.475 | 5/5 | closer to (or through) the daily opposing zone → more wins: trend at the daily extreme |
| `range_pos_1d` | 0.520 | 4/5 | same story from the range-position side |
| `atr_z_week` | 0.523 | 4/5 | 5m volatility high vs its past week → more wins |
| `atr_pct` | 0.517 | 5/5 | higher volatility → more wins (partly mechanical: fees, §5) |
| `zone_behind_4h` / `_1h` | 0.482 / 0.485 | 4/5 | far from the backing zone (already extended) → fewer wins |
| `mid_slope` / `spread_fast_mid` | 0.513 / 0.513 | 4/5 | steeper trend → more wins |
| `momentum_age` | 0.513 | 5/5 | older momentum → more wins (flat until ~17 candles, then rises) |
| `ahead_touches_15m` / `_1h` | 0.489 / 0.493 | 5/5, 4/5 | more touches on the opposing zone → fewer wins (Chung & Bellotti) |
| `taker_15m` / `taker_z` | 0.493 / 0.495 | 5/5 | more taker flow in the trade direction → **fewer** wins (exhaustion) |
| `wick_against` / `close_pos` | 0.505 / 0.497 | 5/5, 4/5 | entering on a strong candle in the trade direction is slightly worse |
| `round_ahead` | 0.488 | 4/5 | mostly a volatility proxy (§6) |

Three features are borderline, significant but with only 3/5 folds: `atr_1h_over_5m` (0.480), `vol_z` (0.511) and `trades_z` (0.511).

**Weak or no signal:**
- candle shape (`body`, `range_atr`, `wick_with`)
- short returns
- hour / weekday
- `btc_*`
- most zone ages
- `other_set_momentum`, `touch_mid`, `zones_near_*`

On RQ3 / H3, the flow results point to **exhaustion, not continuation**. The worst tercile cell is strong flow in favour with the opposing 15m zone close by: 45.1 % win, consistent in both halves of dev.

---

## 4. Shapes (unweighted decile win rates; break-even 50.3 %)

| feature | lowest → highest decile | shape |
|---|---|---|
| `atr_z_week` | 0.428 → 0.508 | monotone up; the only top decile above break-even |
| `atr_1h_over_5m` | 0.498 → 0.448 | monotone down (5m volatility high relative to 1h is good) |
| `atr_pct` | 0.419, then 0.46–0.49 | the lowest decile is the problem (fees, §5) |
| `momentum_age` | 0.455–0.46 until age ~17, then 0.471 / 0.484 / 0.500 | threshold-like |
| `mid_slope` | 0.458 → 0.486 | monotone up |
| `vol_z` | 0.449 → 0.479 | monotone up |
| `zone_ahead_15m` | 0.456 (at / through the zone) → 0.481 | room to run helps |
| `ahead_touches_15m` | 1 touch 0.475 → 7 touches 0.412 | monotone down |
| `taker_z` | flat 0.47, then 0.459 / 0.451 in the top two deciles | concave: only extreme flow hurts |
| `weekday` | Thu 0.503, Tue 0.444 | unstable between halves (profile correlation 0.20); likely noise |

Interactions are mostly additive. The best tercile cells, such as high vol × steep trend (0.496) and old momentum × low `atr_1h_over_5m` (0.501, ROE 0.00 %), reach break-even but not profit. They are weaker in the second half of dev than in the first.

---

## 5. The fee is not ATR-scaled, and that shows up in the label

Stop, trail and take-profit are in ATR, but the fee is a fixed % of notional. In ATR units the round-trip fee is `fee_atr = 2 × 0.00055 / atr_pct`:

- The median is 0.44 ATR and the 95th percentile 1.19 ATR.
- By coin: BTC 0.62 · BNB 0.56 · ETH 0.42 · XRP 0.39 · SOL 0.32.
- The win rate is 47–49 % in the cheapest fee deciles and **41.9 % in the most expensive**. The gross (pre-fee) win rate is flat at 49–54 %.
- **17,577 trail exits (10 % of all trail exits) are labelled 0.** With `TRAIL_GAP = TRAIL_STEP`, the first trail level is the entry price, and the fee turns those exits into losses.

Implications:
- Part of the `atr_pct` signal is this mechanical cost effect. It is a real cost, so it is legitimate, but state it.
- `atr_pct` also identifies the coin (PSI 0.50 for SOL vs the pool) and drifts over time (PSI 0.15, 2024 vs the last 6 months of dev).
- A trail gap slightly below the step, locking in the fee, would turn those 17.6 k labels into small wins. That would be a new label definition, so it is a new trial.

---

## 6. Defects and fixes, per feature

| feature(s) | problem | evidence | fix |
|---|---|---|---|
| `zones_near_behind` | near-constant | 0 in 99.6 % of rows | drop. The "behind" zone is the N-bar extreme on the other side, which is always far away in a trend. The useful "behind" level is the **last swing low / high** |
| `touch_mid` | near-constant | 1 in 0.3 % of rows | drop (`dist_mid` carries it) |
| `other_set_momentum` | near-constant | never −1; 94 % = 1; AUC 0.501 | drop, or replace with a continuous 9/21 spread |
| `btc_ret_12`, `btc_ret_48`, `btc_momentum` | **identify BTC rows** | on BTC rows `btc_ret_* = ret_*` (corr 1.0) and `btc_momentum = 1` always (coin PSI 2.06) | NaN for BTC rows (LightGBM handles NaN), or use ETH as BTC's lead |
| `round_ahead`, `round_behind` | grid not stationary | step = 10^(digits − 1) jumps ×10 at 1 / 100 / 1,000 / 100,000. Median grid in ATR by coin × year ranges from **2.7 to 36.5** (e.g. BTC 2025 = 36.5, BTC 2026 = 7.6) | clip the distance (e.g. ≤ 3 ATR) and use several fixed grids (10^(d−1) and 5 × 10^(d−2)), or the position inside the grid cell (0–1) |
| `momentum_age` | reset by the slope filter | **71 % of entry-signal runs restart inside an EMA-order trend that is already ~64 candles old** (the fast-EMA slope dipped below `SLOPE_MIN` briefly) | add `trend_age` = age of the EMA-order state; keep `momentum_age` too |
| zone `*_touches_*`, `*_age_*` | describe zones that are already broken | price is beyond the opposing zone in 6.2 % (15m), 13.0 % (1h), 19.8 % (4h), 15.1 % (1d) of rows | add "candles since the break", or NaN the touches / age of a broken zone |
| `body` / `ret_1` | duplicate | ρ = 0.999 | keep one |
| `taker_5m` / `taker_z` | duplicate | ρ = 0.979 | keep `taker_z` |
| `mid_slope` / `spread_fast_mid` | duplicate | ρ = 0.958 | keep one |
| `zone_ahead_*` / `range_pos_*` (each TF) | duplicate | ρ = −0.92 to −0.95 | keep one per TF |
| `vol_z` / `trades_z`, `dist_200` / `spread_mid_200` | near-duplicate | ρ = 0.86, 0.85 | keep one, or accept and use clustered importance |
| `hour_sin`, `hour_cos`, `weekday` | unstable | profile correlation between dev halves 0.20–0.25; time group alone has OOS AUC 0.486 | keep only if stable in CV |
| `zones_near_ahead` | hard threshold (`NEAR_ATR = 2`, guide rule 6) | redundant with `zone_ahead_*` | optional drop |

Correlated features split importance in trees and hide each other in permutation importance. Use **clustered feature importance** (López de Prado) on the clusters below (|ρ| ≥ 0.7):

```
[mid_slope, dist_mid, spread_fast_mid]   [fast_slope, dist_fast, range_pos_15m, zone_ahead_15m, ret_12]
[spread_mid_200, dist_200]   [body, close_pos, ret_1]   [ret_48, zone_behind_15m]   [ret_288, zone_behind_1h]
[taker_5m, taker_z]   [vol_z, trades_z]   [atr_1h_over_5m, atr_z_week]   [zone_ahead_TF, range_pos_TF] x 1h/4h/1d
```

Minor: `check_no_lookahead()` covers `side_free()` only, not the BTC join or `side_features()`. Both use same-timestamp closed values, so the risk is low, but the test does not prove it.

---

## 7. Multivariate check (walk-forward)

- **Model:** ridge logistic regression on ranks fitted on each training fold, with NaN set to the median. It is linear, so it is a floor for what LightGBM can find, not a ceiling.
- **Folds:** `features.walk_forward(dev)`, 5 purged and embargoed folds.
- **Out-of-fold period:** 258,112 entries, 2024-08-30 → 2026-05-19.
- **Selection:** thresholds for the top 10 / 20 / 30 / 50 % are set on **training** predictions.

| model (trained unweighted) | OOF AUC | fold AUCs | top 10 %: win / ROE | top 20 % | top 50 % |
|---|---|---|---|---|---|
| all 67, linear ranks | 0.517 | 0.525 0.520 0.507 0.542 **0.498** | 48.5 % / +0.01 % | 48.8 % / +0.10 % | 47.3 % / −0.29 % |
| all 67, ranks + squares | 0.518 | 0.528 0.518 0.521 0.536 **0.492** | 49.0 % / −0.01 % | 48.6 % / −0.08 % | 47.5 % / −0.29 % |
| take everything (base) | — | — | 46.1 % / −0.52 % | | |

| fold | test period | base win | base ROE |
|---|---|---|---|
| 1 | 2024-08-30 → 2025-01-02 | 46.3 % | −0.64 % |
| 2 | 2025-01-02 → 2025-05-08 | 46.2 % | −0.85 % |
| 3 | 2025-05-08 → 2025-09-10 | 44.9 % | −0.48 % |
| 4 | 2025-09-10 → 2026-01-14 | 44.5 % | −0.83 % |
| 5 | 2026-01-14 → 2026-05-19 | 48.7 % | **+0.21 %** |

- **By year** (ranks + squares): 2024 0.526 · 2025 0.526 · **2026 0.495**.
  - In 2026 the plain rule is profitable, but the features cannot rank its trades.
  - The holdout follows straight on from fold 5, so expect the holdout to fail unless something changes.
- **By coin:** 0.508 (SOL) to 0.524 (XRP). **By side:** long 0.516, short 0.521.
- **Calibration:** the top decile predicts 59 % and realises 49 %, so the model is overconfident and needs recalibrating out of fold.
- **Feature groups** (linear, train subsampled 1/3, all-feature AUC 0.523):

| group | AUC alone | AUC drop when removed |
|---|---|---|
| zones (30) | **0.520** | **0.008** |
| volatility (3) | 0.515 | −0.002 (removing it *helps*: its sign changes between folds) |
| flow (6) | 0.511 | 0.001 |
| trend (10) | 0.504 | 0.004 |
| round (2) / returns (5) / candle (5) / btc (3) / time (3) | 0.486–0.504 | ≤ 0.001 |

Moving from a 1/2 to a 1/3 training subsample changed the all-feature AUC by 0.006 (0.517 vs 0.523), so differences below ~0.006 are noise. Only the zone group clearly adds something. Volatility is the strongest univariate group but is **unstable over time**: `atr_1h_over_5m` fold AUCs are 0.478 0.471 0.504 0.436 0.518.

---

## 8. What to do next (in order)

1. **Settle weighting and evaluation before training LightGBM** (§2): evaluate unweighted, compare the three training-weight options, log each as a trial.
2. **Clean the feature set** (§6):
   - drop the 3 near-constant features
   - NaN the BTC-lead features on BTC rows
   - fix the round-number grid
   - add `trend_age`
   - keep one feature per duplicate pair

   Rebuild `data/ml_13_48_200.parquet` and log the new feature set as a trial (choices made from dev results count toward the trial total).
3. **Look into the 2026 decay before touching the holdout.** Rerun §7 with LightGBM. If fold 5 still has no ranking skill, the holdout test will most likely fail too. The thing to understand is why the base rule improves while the features stop ranking.
4. **Consider an episode-level target** as an added research angle. Predict at entry whether the episode will last ≥ 48 candles; that is what drives wins (§2). It would also cut the overlap problem.
5. **Features worth adding, with evidence from this analysis:**
   - `trend_age`
   - distance to the last swing low / high (replacing the always-far "behind" zone)
   - candles since a zone break
   - volatility-regime *changes* (`atr_z_week` is strong but drifts)
   - nonlinear handling of extreme taker flow

   Funding rate and open interest would need perp data, which is not in the current dataset (B5).
