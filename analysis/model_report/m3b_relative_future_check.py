"""Step 9, part 2: is the strong inside-week signal future information? Same z-score with past-only, centred and next-7-days windows (diagnostic only, the future windows are look-ahead on purpose).

Run from the repo root (dev only, the holdout is never loaded):
    python analysis/model_report/m3b_relative_future_check.py
Results: docs/model_analysis.md"""
import sys; sys.path[:0] = ['.', 'train']
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from train_utils import load_data
dev, feats = load_data('data/ml_13_48_200_v3.parquet')
cols = ['spread_mid_200', 'dist_200', 'trend_age', 'zone_behind_4h', 'zone_ahead_1d', 'ret_288', 'atr_pct', 'momentum_age', 'mid_slope']

def zscore(window, how):
    out = []
    for _, part in dev.groupby('symbol'):
        x = part.set_index('time')[cols]
        if how == 'past':
            r = x.rolling(window, min_periods=50)
            m, s = r.mean(), r.std()
        elif how == 'future':                           # the next `window` only (reverse time)
            xr = x.iloc[::-1].reset_index(drop=True)
            xr.index = pd.DatetimeIndex(x.index[::-1]).tz_localize(None).max() - pd.DatetimeIndex(x.index[::-1]).tz_localize(None) + pd.Timestamp('2000-01-01')
            r = xr.rolling(window, min_periods=50)
            m, s = r.mean().iloc[::-1], r.std().iloc[::-1]
            m.index = s.index = x.index
        else:                                           # centred: half before, half after
            r = x.rolling(window, min_periods=50, center=True)
            m, s = r.mean(), r.std()
        z = (x - m.to_numpy()) / s.to_numpy()
        z.index = part.index
        out.append(z)
    return pd.concat(out).loc[dev.index]

res = {}
for name, w, how in (('past 7d', '7D', 'past'), ('past 1d', '1D', 'past'), ('centred 7d (uses future)', '7D', 'center'),
                     ('next 7d only (future)', '7D', 'future')):
    z = zscore(w, how)
    res[name] = {c: roc_auc_score(dev['label'], z[c].fillna(0)) for c in cols}
res['raw'] = {c: roc_auc_score(dev['label'], dev[c].fillna(dev[c].median())) for c in cols}
pd.set_option('display.width', 200)
print(pd.DataFrame(res)[['raw', 'past 1d', 'past 7d', 'centred 7d (uses future)', 'next 7d only (future)']].round(4).to_string())
