"""Momentum episodes (why the uniqueness weight follows the label), 2-D interactions, momentum_age resets. DEV only.

Run from the repo root after fa_univariate.py (needs data/feature_report/dev.parquet):
    python analysis/feature_report/fa_episodes.py . data/feature_report
Results: docs/feature_analysis.md"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(ROOT))
from features import HOLDOUT_START          # noqa: E402
from zone_create import entry_signal         # noqa: E402

pd.set_option('display.width', 220)
dev = pd.read_parquet(OUT / 'dev.parquet').sort_values(['symbol', 'signal_idx']).reset_index(drop=True)

# ---------------------------------------------------------------- 1. episodes
# episode = consecutive signal candles of one symbol and side
new = (dev['symbol'] != dev['symbol'].shift()) | (dev['side'] != dev['side'].shift()) | (dev['signal_idx'].diff() != 1)
dev['run'] = new.cumsum()
dev['run_len'] = dev.groupby('run')['run'].transform('size')            # FUTURE info: total episode length
dev['left_in_run'] = dev['run_len'] - (dev.groupby('run').cumcount() + 1)  # FUTURE info
runs = dev.groupby('run').agg(n=('label', 'size'), win=('label', 'mean'))
print(f"=== 1. episodes: {len(runs):,} | median length {runs['n'].median():.0f} candles | "
      f"sum of weights {dev['weight'].sum():,.0f} | episodes with one label for every entry "
      f"{runs['win'].isin([0, 1]).mean():.3f}")
agg = dict(rows=('label', 'size'), win=('label', 'mean'), mean_weight=('weight', 'mean'))
print('\nby total episode length (future info):')
b = pd.cut(dev['run_len'], [0, 3, 6, 12, 24, 48, 96, 1e9])
tab = dev.groupby(b, observed=True).agg(**agg)
tab['share_rows'] = tab['rows'] / len(dev)
tab['share_weight'] = dev.groupby(b, observed=True)['weight'].sum() / dev['weight'].sum()
print(tab.round(3).to_string())
print('\nby candles left in the episode after the entry (future info):')
print(dev.groupby(pd.cut(dev['left_in_run'], [-1, 0, 2, 6, 12, 24, 48, 1e9]), observed=True).agg(**agg).round(3).to_string())

# ---------------------------------------------------------------- 2. interactions
t = pd.to_datetime(dev['time'], utc=True)
h1 = t < t.min() + (t.max() - t.min()) / 2


def grid(a, b):
    A = pd.qcut(dev[a].rank(method='first'), 3, labels=[f'{a} lo', 'mid', 'hi'])
    Bq = pd.qcut(dev[b].rank(method='first'), 3, labels=[f'{b} lo', 'mid', 'hi'])
    win = dev.groupby([A, Bq], observed=True)['label'].mean().unstack()
    roe = dev.groupby([A, Bq], observed=True)['roe'].mean().unstack()
    w1 = dev[h1].groupby([A[h1], Bq[h1]], observed=True)['label'].mean().unstack()
    w2 = dev[~h1].groupby([A[~h1], Bq[~h1]], observed=True)['label'].mean().unstack()
    print(f'\n### {a} x {b}  (win rate: all dev | first half | second half | mean ROE)')
    print(pd.concat({'win': win, 'win_h1': w1, 'win_h2': w2, 'roe': roe}, axis=1).round(3).to_string())


print('\n=== 2. interactions (terciles, unweighted)')
grid('taker_z', 'zone_ahead_15m')
grid('atr_z_week', 'mid_slope')
grid('momentum_age', 'atr_1h_over_5m')
grid('vol_z', 'dist_mid')

# ---------------------------------------------------------------- 3. momentum_age resets by the slope filter
print('\n=== 3. entry-signal runs that start inside an EMA-order trend already running on the same side')
rows = []
for s in sorted(dev['symbol'].unique()):
    df = pd.read_parquet(ROOT / 'data' / f'{s}_master.parquet', columns=['open_time', 'momentum_13_48_200_15m', 'ema13_slope_15m'])
    df = df[df['open_time'] < HOLDOUT_START]
    sig = entry_signal(df, '13_48_200')
    order = df['momentum_13_48_200_15m'].fillna(0).to_numpy().astype(int)
    starts = np.flatnonzero(np.r_[True, sig[1:] != sig[:-1]] & (sig != 0))
    restart = order[np.maximum(starts - 1, 0)] == sig[starts]
    rid = np.cumsum(np.r_[True, order[1:] != order[:-1]])
    order_age = pd.Series(1, index=np.arange(len(order))).groupby(rid).cumsum().to_numpy()
    rows.append({'symbol': s, 'signal_runs': len(starts), 'restarts_inside_trend_%': restart.mean() * 100,
                 'median_trend_age_at_restart': np.median(order_age[starts[restart]])})
print(pd.DataFrame(rows).round(1).to_string(index=False))
