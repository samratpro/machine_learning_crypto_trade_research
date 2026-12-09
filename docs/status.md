# Status

Last updated: 2026-12-10. To-do list: [pending.md](pending.md). Older detail: [model_analysis.md](model_analysis.md), [feature_analysis.md](feature_analysis.md), [ml_train.md](ml_train.md), [paper_analysis.md](paper_analysis.md), [research_gap.md](research_gap.md).

## In short

- **2026-12-10: the 1h dataset now uses only `raw_data/` (the user's 3 years, 2023-11-21 →)**: `data/ml_1h_13_48_200_3y.parquet`, 30,955 dev entries (2023-11-29 → 2026-05-17, ~1.4k independent trades), rule alone 50.9 % win, +0.74 % ROE per trade. The older 1h data (`raw_data_old/`, 2017 →) was added by me in the r2 check without the user's clear agreement; the user wants only their 3 years, and it was deleted on 2026-12-10 together with the 5m data, code and all old run folders (pending.md, Housekeeping). **The model results below are from the first 1h dataset (2017 →) and must be re-run on the 3-year data.**
- **Current system: 1h momentum entry + ML filter.** It works on everything tested so far (dev period only).
- The rule alone makes +2.4 % ROE per trade. The model's top 20 % picks make **+6.4 %** (LightGBM), and that lift is very unlikely to be luck (P ≈ 0.002).
- **Not checked yet:** funding, slippage, the holdout (2026-05-20 →, still untouched), and a correction for the 93 trials run so far.
- The **old 5m system is closed.** Nothing made it profitable: the 5m entry has no edge, so ML, features and exits could not fix it.

## Current system (1h)

### How it was found (rules first, then features, then model)

1. **Rule search** on the dev period ([r1_rule_search.py](../analysis/rule_report/r1_rule_search.py)). 10 rules fixed before the run, each on its own candles with the same exits in that timeframe's ATR, compared with random entries. Pass = profit factor > 1 in both halves, above random in both halves, ≥ 4 of 5 coins profitable.

   | tf | rule | trades | PF | ROE half 1 / half 2 | random half 1 / half 2 | coins + | pass |
   |---|---|---|---|---|---|---|---|
   | 15m | momentum 9 / 13 | 131k / 123k | 0.95 | −0.37 / −0.22 % | −0.65 / −0.28 % | 1 | no |
   | **1h** | **momentum 13_48_200** | 31k | **1.06** | **+0.74 / +0.74 %** | −0.22 / −0.52 % | 4 | **yes** |
   | 1h | momentum 9_21_200 | 33k | 1.05 | +1.07 / +0.28 % | −0.22 / −0.52 % | 4 | yes |
   | 1h | breakout 20 / 55 | 10k / 5k | 1.01 | half 1 +, half 2 − | | 2 | no |
   | 4h | momentum / breakout | 1–8k | 0.99–1.02 | halves flip | +1.09 / −0.50 % | 3 | no |

2. **Check on unseen years** ([r2_old_history.py](../analysis/rule_report/r2_old_history.py)): the same rules on Binance listing → 2023-11-20, data never used before (328 weeks).

   | rule (1h) | trades | PF | ROE / trade | vs random (95 % CI, by week) | coins + |
   |---|---|---|---|---|---|
   | **momentum 13_48_200** | 68k | **1.19** | **+3.25 %** | **+2.87 pp [+0.49, +5.33]**, P(≤ 0) 0.008 | **5 / 5** |
   | momentum 9_21_200 | 72k | 1.16 | +2.66 % | +2.28 pp [+0.17, +4.52] | 5 / 5 |
   | breakout 20 | 19k | 1.05 | +0.89 % | +0.51 pp [−0.93, +2.00] | 4 |
   | random | 478k | 1.02 | +0.38 % | | 3 |

   - By year: 2018–2021 and 2023 about +3.4 to +4.5 %, **2022 −0.7 %** (bear market).
   - Beats random on longs (+7.0 vs +2.9 %) and shorts (−0.9 vs −2.2 %). Shorts still lose in absolute terms (the market drifted up).
   - The edge is smaller in recent years (+2.9 pp → +1.1 pp vs random). It may be fading.

3. **Features** ([features_1h.py](../features_1h.py) → `data/ml_1h_13_48_200.parquet`, first dataset 2017 →; now `_3y`, see In short): 51 features on 1h candles plus closed 4h / 1d candles made from them (trend, candle, returns, order flow, volatility, 4h / 1d trend and zones, BTC lead). Same rules as before: known at the signal close, ATR-scaled, flipped to the trade's side. `check_no_lookahead()` passes. Dev: 99,584 entries (2017-08 → 2026-05-17). Holdout: 6,060 rows, not used.

4. **Model**: the notebook's 4 models, leaf sizes scaled to the smaller data (RF leaf 1500, LightGBM min_child 3000, XGBoost min_child_weight 700), take the top 20 %, 5 walk-forward folds testing 2020-04 → 2026-05. Runs `2026-12-08_024103` – `024116` (folders deleted 2026-12-10; rows stay in `results/trials.csv`).

   | model | AUC | last fold | picks win | picks ROE | PF picks | all entries ROE | picks − all (95 % CI, by week) |
   |---|---|---|---|---|---|---|---|
   | logistic | 0.536 | 0.526 | 55.0 % | +4.6 % | 1.39 | +1.5 % | +3.1 pp [+0.8, +5.4] |
   | random forest | 0.535 | 0.540 | 55.4 % | +6.8 % | 1.45 | +1.5 % | +5.3 pp [+1.7, +8.9] |
   | **lightgbm** | **0.545** | **0.542** | 55.9 % | +6.4 % | **1.48** | +1.5 % | **+4.9 pp [+1.6, +8.0]** |
   | xgboost | 0.539 | 0.541 | 55.6 % | +6.1 % | 1.44 | +1.5 % | +4.6 pp [+1.4, +7.6] |

   - All 5 coins gain (LightGBM: BNB +3.5, BTC +3.0, ETH +4.9, SOL +6.1, XRP +8.6 pp).
   - By year (LightGBM, picks − all): 2020 +0.2, 2021 +2.6, 2022 +9.1, 2023 +1.2, 2024 +9.4, 2025 +2.3, 2026 +12.3 pp (2026 = Jan–May).
   - Weak spots: in fold 1 (2020-04 → 2021-06) the tree models' picks lose (−1.5 to −3.0 % vs +1.75 % for all). In fold 3 (2022-09 → 2023-12) picks ≈ all.

### Settings

| | value |
|---|---|
| Entry | 1h EMA 13 / 48 / 200 in order, EMA48 not flat (< 0.25 ATR over 8 candles), EMA13 slope ≥ 0.05 ATR per candle in the trend direction. Signal at the 1h close, entry at the next 1h open, every signal candle trades |
| Exits | in ATR(1h) at the signal: stop 5, trail starts at +5 and follows 5 behind, take profit 25, time limit 288 candles (12 days) |
| Costs | 0.055 % per side (Bybit taker), leverage 5. **Funding and slippage not included** |
| Data | Binance spot 1h, `raw_data/` only (2023-11-21 →, 3 years). Coins: BTC, ETH, BNB, XRP, SOL. (`raw_data_old/`, listing → 2023-11-20, was only for r2 and is deleted.) The 1d EMA200 features are empty for the first ~200 days (21 % of dev rows) |
| Holdout | 2026-05-20 →, untouched |

### Not proven yet

- **Costs:** trades last up to 12 days, so funding can matter. Slippage, and spot vs perp prices, are not modelled.
- **Trials:** 93 rows in `results/trials.csv`. SPA / PBO / Deflated Sharpe not run yet.
- **Holdout:** the project rule for opening it (last fold AUC > 0.5 and picks above break-even) is now met for the first time. It's a one-time test.
- The model settings were scaled, not tuned.

### Code in sync (2026-12-10)

Train and analysis now use the same 1h data, entry and exits:
- `train/model_train.ipynb`: `data/ml_1h_13_48_200_3y.parquet`, leaf sizes scaled to its rows (RF leaf 500, LightGBM min_child 1000, XGBoost min_child_weight 230). Walk-forward tests 2024-08-25 → 2026-05-17 (5 blocks of ~4.4k entries).
- `analysis/window_analysis.ipynb` and `analysis/backtest_by_feature.ipynb`: 1h candles from `features_1h.candles()`, ATR(1h) exits, time limit 288 h, `SLOPE_MIN` 0.05. Checked: the backtest's dev trades equal the dataset rows on all 5 coins (same entries, same ROE).
- Backtest / momentum-move trial rows now carry `tf = 1h`.

## Old 5m system (closed)

15m EMA momentum, 5m entry, exits in ATR(5m) (stop 5, trail 5, TP 25, 24 h). 366,208 dev entries, 2023-11 → 2026-05.

**Best result:** rule alone 46.6 % win, −0.52 % ROE (break-even ≈ 50.3 %). Best model (random forest) 49.6 % win, 0.00 % ROE, AUC 0.525, last fold < 0.5 for all 4 models.

### Everything tried

| change | AUC (4 models) | last fold | picks win / ROE | verdict |
|---|---|---|---|---|
| 57 features, first settings | 0.511–0.525 | 0.487–0.496 | RF 49.6 % / 0.00 % | start |
| drop time-of-day / weekday / round features | 0.514–0.525 | 0.483–0.488 | RF 49.9 % / −0.03 % | no change |
| simpler models (bigger leaves) | 0.514–0.520 | 0.486–0.490 | RF 49.8 % / −0.02 % | train AUC 0.60–0.72 → 0.55–0.59, test same: overfitting was not the limit |
| `TOP = 0.1` | same | same | RF 49.0 % / −0.38 % | worse |
| v2: + `trend_age`, round grid fixed | 0.514–0.521 | 0.486–0.491 | RF 49.3 % / −0.13 % | no change |
| label with trail gap 4 ATR | 0.506–0.509 | 0.476–0.482 | 51–52 % vs break-even 54.2 % | worse |
| v3: + last 5 / 12 candles, `fast_slope_5` | 0.514–0.521 | 0.485–0.489 | RF 49.6 % / −0.01 % | no change |
| features relative to the coin's past 7 days | LGBM 0.511–0.517 | 0.485–0.495 | LGBM −0.55 / −0.78 % | worse |
| + outcomes of recently closed trades | 0.509–0.520 | 0.487–0.493 | RF 49.6 % / −0.02 % | no change |
| stable feature selection inside each fold | 0.514 / 0.520 | 0.496 / 0.491 | LGBM 49.2 % / −0.05 % | no change |
| top 5 / 10 / 20 / 30 features only | 0.515–0.520 | 0.488–0.491 | 48.1–48.8 % | no change: weak features don't add noise |
| target "episode lasts 24 / 48+ more entries" | target AUC 0.73 / 0.70 | | 47.3 % / −0.47 % | easy to predict, but doesn't pick winners |
| sell half at +1 / 2 / 3 / 5 ATR, stop to break-even | – | – | win 71.6 / 70.6 / 63.2 / 51.4 %, ROE −0.56 / −0.53 / −0.50 / −0.46 % | win rate up, profit same |
| entries at the US open (09:30–10:20 NY) | – | – | 44.7 % / −1.01 % | worst time of day |
| entries at the UTC daily open | – | – | 47.1 % / −0.04 % | likely noise |

Run folders `train/results/2026-12-07_*` and `2026-12-08_01*`, scripts `analysis/model_report/`, `analysis/exit_report/`: deleted 2026-12-10 (scripts in git history, commit `e5991ab`).

### Why it failed

- **The 5m entry has no edge** (46.6 % vs 44.7 % for a random candle). Exits only reshape results, and ML can't add what the features don't have.
- All features come from the same candles as the rule. The model learned a slow "good week" filter (AUC 0.503 within the same coin + week), and that filter broke in 2026.
- 91 test weeks were too few: picks − all was +0.48 pp, 95 % CI [−0.46, +1.48].
- Fees are a large part of a 5m move (fee ≈ 0.3–0.6 ATR(5m) round trip).

### Fixes made along the way (still in place)

- Analysis notebooks use the same slope filter as training (`SLOPE_MIN` 0.05; before: 0.01 and 0.02).
- Training reports precision / recall / F1 / accuracy (`train_utils.scores`).
- Duplicate / constant columns dropped, `btc_*` blanked on BTC rows, look-ahead checks in both feature files.
