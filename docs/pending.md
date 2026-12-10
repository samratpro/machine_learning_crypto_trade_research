# Pending

Last updated: 2026-12-11. Where things stand: [status.md](status.md).

## 2026-12-11: strong-trend rule (no model) + perp data

**Result: a simple rule beats every model. It is now the main candidate.**

- **Rule** (`features_1h.strong_trend`, `STRONG_ONLY = True` in both analysis notebooks): keep a momentum entry only if, in the trade's direction,
  the last 72 1h candles moved ≥ 10 ATR, the 4h EMA48 slope is ≥ 1.15, and the close is ≥ 8.3 ATR from EMA200.
  Cut-offs set on dev half 1 (2023-11 → 2025-02-17), checked unchanged on half 2.
- **Backtest** (all 5 coins, dev): 1,081 trades, **70.1 % win**, +$10.67 / trade (vs 31,189 trades, 51.1 %, +$0.78 for every entry), max drawdown −$1.9k vs −$29k.
  Half 1: 68.5 %, half 2: 71.8 %. With funding: 69.5 % win, +10.3 % ROE per trade.
- **Weak spots:** BNB fails in half 1 (39 %), SOL in half 2 (36 %). Only ~240 independent moves. Found after ~5,000 rule variants were tried
  (146 window / cut-off combos + a cut-off grid for max entries); about 1,000 trades is the most any rule kept at ≥ 70 %. Slippage not included.
- **Models don't help** (walk-forward test 2024-08 → 2026-05):
  - LightGBM on all entries: best 20 % picks 58 % win; with only the top 5–20 features (picked inside each fold): 53–59 %
  - rule + model: the model's top half of the rule's trades wins less (70 %) than its bottom half (78 %); the rule as a feature changes nothing
  - 14 extra candle features (breadth, trend efficiency, R², weekly range, volume trend): no gain
- **Perp data added** (Binance USDT-M, data.binance.vision, 2023-11 →): `download_perp.py` → `raw_data/perp/`, `features_perp.py` (14 features: funding,
  open interest, long / short ratios, taker ratio, basis + `funding_cost` per trade; look-ahead check ok) → `data/ml_1h_13_48_200_3y_perp.parquet`.
  No gain: candle + perp AUC 0.530 vs 0.536; each feature alone flips between halves. Liquidations: no free history.
- Analysis scripts were scratch files (not kept); model rows logged in `results/trials.csv`.

## Decide

- [ ] **Holdout test of the strong-trend rule** (2026-05-20 →, one time only, with funding): the next step. Run it now?
- [ ] **Holdout test** of the 1h model: dropped for now (the rule beats it)
- [ ] **Merge** branch `1h-momentum-system` (commit `35cc18c`, pushed 2026-12-08) into `master`?

## Next steps (1h system)

0. [ ] **Train the 4 models on the 3-year dataset** `data/ml_1h_13_48_200_3y.parquet` (notebook ready, 2026-12-10) and redo the status.md numbers
1. [ ] **Funding + slippage.** Funding done 2026-12-11 (`features_perp.funding_cost`, Binance): small, rule 70.1 → 69.5 % win. Slippage still to add
2. [ ] **Trial correction** over `results/trials.csv`: SPA, PBO, Deflated Sharpe
3. [ ] **Holdout test** (after 1 and 2, if the user agrees): train on all dev data, score 2026-05-20 → once, report it as it is
4. [x] **Notebook**: train and analysis notebooks on the 1h data, entry and exits (2026-12-10, status.md "Code in sync")
5. [ ] Why fold 1 (2020-04 → 2021-06) is weak for the tree models (2017 → dataset; check again on the 3-year one)
6. [ ] Shorts lose in absolute terms (beat random only): check a long-only version, or a short filter
7. [ ] (later) Calibrated probability → position size
8. [x] Perp data as new features (2026-12-11, Binance USDT-M): no gain for the model, see top section. Liquidations: no free history
9. [ ] Strong-trend rule: why BNB (half 1) and SOL (half 2) fail; add funding to the backtest notebook (`sliding.py`)

## Parked (old 5m system, closed)

These only matter if the 5m line is reopened. Its data, code and run folders were deleted on 2026-12-10 (code is in git history, commit `e5991ab`; data needs a new download):
- Zones: "candles since break" for broken zones; swing low / high instead of the always-far "behind" zone
- More 5m history (`download_data.py` has `YEARS = 3`)
- Maker-entry cost test (limit entry at the signal close, fill rate + adverse selection)
- Pre-registered trend-only model (`momentum_age`, `mid_slope`, `fast_slope_5`, `pullback`, `closed_label_20`)

## Rules

- **Do not touch the holdout** (2026-05-20 →) without the user's go-ahead. It is used once.
- Every run is a trial: never delete rows from `results/trials.csv` (99 rows on 2026-12-10). Deleting run folders is fine, the rows stay.
- Evaluate unweighted (uniqueness weights follow the label).

## Housekeeping

- [x] Cleanup 2026-12-10 (user's choice):
  - deleted: `raw_data_old/` and the 2017 → 1h dataset; 5m data (`data/*_master.parquet`, `data/ml_13_48_200*.parquet`, `raw_data/*_5m.csv`, `*_15m.csv`);
    5m code (`data_merge.py`, `check_merge.py`, `analysis/model_report/`, `exit_report/`, `feature_report/`); all 55 run folders in `train/results/`
    (51 on 5m datasets incl. the duplicate runs, 4 on the 2017 → 1h dataset); caches and checkpoints
  - kept: `results/trials.csv` and `train/results/comparison.csv` rows, `raw_data/*_1h.csv`, `*_4h.csv`, `*_1d.csv`
  - `r1_rule_search.py` reads `raw_data/*_15m.csv`: its 15m rule can no longer be re-run; `r2_old_history.py` downloads the old data again if run
- [ ] **Bybit API keys** in `config.py` / `demo_api.txt` are in commit `de46b23` of the public GitHub repo: the user revokes them (history not rewritten, user's choice)
- [x] Sessions 2–4 committed and pushed: branch `1h-momentum-system`, commit `35cc18c`
  - not in git on purpose: `data/`, `raw_data/`, trade files in `analysis/rule_report/*.parquet`
