# Pending

Last updated: 2026-12-10. Where things stand: [status.md](status.md).

## Decide

- [ ] **Holdout test** of the 1h model (2026-05-20 →, one time only): now, or after the cost checks below?
- [ ] **Merge** branch `1h-momentum-system` (commit `35cc18c`, pushed 2026-12-08) into `master`?

## Next steps (1h system)

0. [ ] **Train the 4 models on the 3-year dataset** `data/ml_1h_13_48_200_3y.parquet` (notebook ready, 2026-12-10) and redo the status.md numbers
1. [ ] **Funding + slippage.** Trades last up to 12 days. Add a funding cost per held hour (Binance or Bybit perp funding history) and a slippage term, then re-check the rule and the picks
2. [ ] **Trial correction** over `results/trials.csv`: SPA, PBO, Deflated Sharpe
3. [ ] **Holdout test** (after 1 and 2, if the user agrees): train on all dev data, score 2026-05-20 → once, report it as it is
4. [x] **Notebook**: train and analysis notebooks on the 1h data, entry and exits (2026-12-10, status.md "Code in sync")
5. [ ] Why fold 1 (2020-04 → 2021-06) is weak for the tree models (2017 → dataset; check again on the 3-year one)
6. [ ] Shorts lose in absolute terms (beat random only): check a long-only version, or a short filter
7. [ ] (later) Calibrated probability → position size
8. [ ] (later) Perp data as new features: funding rate, open interest, liquidations. Decide the venue first: Binance USDT-M (longer history) or Bybit (where paper trading will run)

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
