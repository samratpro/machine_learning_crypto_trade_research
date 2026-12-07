"""What changed in 2026? Rule results per half-year, episodes, and feature direction per year.

Run from the repo root (dev only, the holdout is never loaded):
    python analysis/model_report/m6_year_2026.py
Results: docs/model_analysis.md"""
import sys; sys.path[:0] = ['.', 'train']
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from train_utils import load_data, add_closed_trades
pd.set_option('display.width', 230)
dev, feats = load_data('data/ml_13_48_200_v3.parquet')
dev, closed = add_closed_trades(dev)
dev['half'] = dev['time'].dt.year.astype(str) + np.where(dev['time'].dt.month <= 6, 'H1', 'H2')
g = dev.groupby('half')
t = pd.DataFrame({'entries': g.size(), 'win': g['label'].mean(), 'roe_%': g['roe'].mean() * 100,
                  'stop_%': g['exit_reason'].apply(lambda s: (s == 'stop').mean() * 100),
                  'trail_%': g['exit_reason'].apply(lambda s: (s == 'trail').mean() * 100),
                  'avg win_%': g['roe'].apply(lambda r: r[r > 0].mean() * 100), 'avg loss_%': g['roe'].apply(lambda r: r[r <= 0].mean() * 100),
                  'bars held': g['bars_held'].median(), 'atr_pct x1000': g['atr_pct'].median() * 1000,
                  'long share': g['side'].apply(lambda s: (s > 0).mean()), 'win long': g.apply(lambda x: x.loc[x['side'] > 0, 'label'].mean(), include_groups=False),
                  'win short': g.apply(lambda x: x.loc[x['side'] < 0, 'label'].mean(), include_groups=False)})
print(t.round(3).to_string())

# episodes: length distribution per half
d = dev.sort_values(['symbol', 'signal_idx'])
new = (d['symbol'] != d['symbol'].shift()) | (d['signal_idx'].diff() != 1) | (d['side'] != d['side'].shift())
d['ep'] = new.cumsum()
ep = d.groupby('ep').agg(half=('half', 'first'), n=('label', 'size'), win=('label', 'mean'))
print('\nepisodes per half: median length, share >= 48, win of entries in episodes >= 48 / < 24')
for h, e in ep.groupby('half'):
    rows = d[d['ep'].isin(e.index)]
    L = rows.groupby('ep')['label'].transform('size')
    print(f"  {h}: {len(e):5d} episodes | median {e['n'].median():4.0f} | >=48: {(e['n'] >= 48).mean():.3f} | "
          f"win(>=48) {rows.loc[L >= 48, 'label'].mean():.3f} win(<24) {rows.loc[L < 24, 'label'].mean():.3f}")

# feature direction per year
cols = ['zone_ahead_1d', 'zone_behind_4h', 'behind_age_4h', 'btc_ret_48', 'atr_pct', 'atr_z_week', 'atr_1h_over_5m',
        'momentum_age', 'mid_slope', 'spread_mid_200', 'trend_age', 'pullback', 'fast_slope_5', 'closed_label_20', 'taker_z']
yr = dev['time'].dt.year
res = {}
for y in (2024, 2025, 2026):
    m = yr == y
    res[y] = {c: roc_auc_score(dev.loc[m, 'label'], dev.loc[m, c].fillna(dev[c].median())) for c in cols}
r = pd.DataFrame(res)
r['flips in 2026'] = ((r[2024] - .5) * (r[2026] - .5) < 0) & ((r[2025] - .5) * (r[2026] - .5) < 0)
print('\nAUC per year (0.5 = nothing):\n', r.round(3).to_string())
