# Pending: Current Problems

Last updated: 2026-12-07. Details: [feature_analysis.md](feature_analysis.md), results in `train/results/`.

## Main problem

Training improves the entry only a little, and not enough to make money.

| | rule only | rule + random forest (best) | needed |
|---|---|---|---|
| precision (win rate of entries) | 46.1 % | 49.6 % | > 50.3 % (break-even) |
| ROE per trade | −0.52 % | 0.00 % | > 0 after slippage + funding |
| AUC, all test folds | – | 0.525 | ≥ 0.55 |
| AUC, last fold (2026-01 → 05) | – | **0.493** (all 4 models < 0.5) | > 0.5 |

All four models (logistic, random forest, LightGBM, XGBoost) land at AUC 0.51–0.525, so the limit is the data, not the model.

## Why the gain is small

- [ ] **Outcome is decided after the entry.** Long momentum episodes (48+ candles) win 66–82 %, short ones 35–38 %. Episode length can't be seen at the entry candle.
- [ ] **Features add no new information.** All are built from the same OHLCV candles as the rule. The 67 features carry about 35 independent pieces of information.
- [ ] **Small real sample.** 366k rows ≈ 12.7k independent trades (neighbouring entries share the label 92 % of the time).
- [ ] **Overfitting.** Train AUC is 0.61–0.72 against 0.52 on test. Random forest leans on `weekday` and `hour_cos`, which are unstable features.
- [ ] **Market changes over time.** Test AUC is 0.53–0.54 in 2024–25 and 0.49 in 2026.
- [ ] **Label noise.**
  - 17.6k trades reached +5 ATR in profit but are labelled losses: the trail sits at the entry price and fees push those trades below zero.
  - The fee in ATR units differs by coin: BTC 0.62, SOL 0.32.
- [ ] **Coins disagree.** Random forest picks earn on ETH (+0.81 %) and XRP (+0.72 %) but lose on BNB (−0.85 %), SOL (−0.58 %) and BTC (−0.19 %).

## Feature fixes still open (feature_analysis.md §6)

- [x] Drop near-constant and duplicate columns (`train_utils.DROP`)
- [x] NaN the `btc_*` columns on BTC rows (they gave the coin away)
- [ ] Drop the noisy time and round-number features: `hour_sin`, `hour_cos`, `weekday`, `round_ahead`, `round_behind`
- [ ] Add `trend_age`: `momentum_age` resets inside a running trend in 71 % of signal runs
- [ ] Fix the round-number grid (it jumps ×10 when price crosses 1 / 100 / 1,000 / 100,000)
- [ ] Zones: give "candles since break" for broken zones; replace the always-far "behind" zone with the last swing low / high
- [ ] Rebuild `data/ml_13_48_200.parquet` after the fixes above

## Method items still open

- [ ] Uniqueness weights follow the label (−0.24). Keep evaluating **unweighted**; don't use them for metrics
- [ ] Spot data vs perp trading: funding and slippage are not modelled (research_gap B5)
- [ ] Cost-sensitivity table: fee 0.02–0.1 % per side, plus slippage
- [ ] Block bootstrap confidence intervals and a BTC-only result (B10)
- [ ] Calibrated probability → position size (B12)
- [ ] Trial correction over `results/trials.csv`: SPA, PBO, Deflated Sharpe

## Next steps (in order)

1. [ ] Drop the noisy features (above) → re-run `train/model_train.ipynb`
2. [ ] Simpler models (bigger leaves, fewer trees) to close the train / test gap
3. [ ] Stricter picking: `TOP = 0.1`
4. [ ] Cleaner label: trail stop slightly above entry so fees don't create losses (new label = new trial)
5. [ ] Add `trend_age`, fix the round grid, rebuild the dataset
6. [ ] New target: "will this trend last 48+ candles?"
7. [ ] New information: perp data (funding rate, open interest, liquidations)

## Rules

- **Do not touch the holdout** (2026-05-20 →) until the last fold has AUC > 0.5 and the picks beat break-even.
- Every run is a trial: never delete rows from `results/trials.csv`.

## Housekeeping

- [ ] Duplicate runs from two notebook runs at the same time (2026-12-07 04:10–04:16): 4 extra folders in `train/results/` and 4 extra rows in `results/trials.csv`. Same settings, same numbers; decide whether to keep them
- [ ] Nothing is committed yet:
  - `train/`
  - `analysis/feature_report/`
  - `docs/feature_analysis.md`
  - `docs/pending.md`
  - `requirements.txt`
  - `.gitignore`
  - `results/trials.csv`
  - `analysis/window_analysis.ipynb`
