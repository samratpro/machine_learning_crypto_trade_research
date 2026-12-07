# Pending

Last updated: 2026-12-08. Where things stand: [status.md](status.md).

## Decide

- [ ] **Holdout test** of the 1h model (2026-05-20 →, one time only): now, or after the cost checks below?
- [ ] **Commit** the work from sessions 2–4 (nothing is committed since `232c3dc`, list below)
- [ ] **Duplicate runs**: keep or drop (Housekeeping)

## Next steps (1h system)

1. [ ] **Funding + slippage.** Trades last up to 12 days. Add a funding cost per held hour (Binance or Bybit perp funding history) and a slippage term, then re-check the rule and the picks
2. [ ] **Trial correction** over `results/trials.csv`: SPA, PBO, Deflated Sharpe
3. [ ] **Holdout test** (after 1 and 2, if the user agrees): train on all dev data, score 2026-05-20 → once, report it as it is
4. [ ] **Notebook**: point `train/model_train.ipynb` at `data/ml_1h_13_48_200.parquet` with the scaled leaf sizes (status.md), so the 1h runs can be repeated there
5. [ ] Why fold 1 (2020-04 → 2021-06) is weak for the tree models
6. [ ] Shorts lose in absolute terms (beat random only): check a long-only version, or a short filter
7. [ ] (later) Calibrated probability → position size
8. [ ] (later) Perp data as new features: funding rate, open interest, liquidations. Decide the venue first: Binance USDT-M (longer history) or Bybit (where paper trading will run)

## Parked (old 5m system, closed)

These only matter if the 5m line is reopened:
- Zones: "candles since break" for broken zones; swing low / high instead of the always-far "behind" zone
- More 5m history (`download_data.py` has `YEARS = 3`)
- Maker-entry cost test (limit entry at the signal close, fill rate + adverse selection)
- Pre-registered trend-only model (`momentum_age`, `mid_slope`, `fast_slope_5`, `pullback`, `closed_label_20`)

## Rules

- **Do not touch the holdout** (2026-05-20 →) without the user's go-ahead. It is used once.
- Every run is a trial: never delete rows from `results/trials.csv` (93 rows on 2026-12-08, 53 model runs).
- Evaluate unweighted (uniqueness weights follow the label).

## Housekeeping

- [ ] Duplicate runs (same settings, same numbers):
  - 2026-12-07 04:10–04:16: 4 folders in `train/results/` + 4 rows in `results/trials.csv`
  - 2026-12-08 01:41 (`014114`–`014211`): 4 folders + 4 rows
- [ ] Not committed yet:
  - code: `features.py`, `features_1h.py` (new), `train/train_utils.py`, `train/model_train.ipynb`, `.gitignore`
  - analysis: `analysis/model_report/`, `analysis/exit_report/`, `analysis/rule_report/` (new), `analysis/backtest_by_feature.ipynb`, `analysis/window_analysis.ipynb`
  - results: `train/results/` (43 new run folders + `comparison.csv`), `results/trials.csv`
  - docs: `status.md` (new), `pending.md`, `model_analysis.md` (new), `ml_train.md`, `paper_analysis.md`, `research_gap.md`, `guide.md`
  - not in git on purpose: `data/`, `raw_data/`, `raw_data_old/`, trade files in `analysis/*_report/*.parquet`
