"""Step 9, part 1: every feature as a percentile against the same coin's entries of the past 7 days (past only): pooled, per fold and inside coin + week.

Run from the repo root (dev only, the holdout is never loaded):
    python analysis/model_report/m3a_relative_univariate.py
Results: docs/model_analysis.md"""
import sys, time; sys.path[:0] = ['.', 'train']
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import features as F
from train_utils import load_data

dev, feats = load_data('data/ml_13_48_200_v3.parquet')
t0 = time.time()
rel = []
for sym, part in dev.groupby('symbol'):
    x = part.set_index('time')[feats]
    r = x.rolling('7D', min_periods=200).rank(pct=True)          # window includes the current entry (known at entry)
    r.index = part.index
    rel.append(r)
rel = pd.concat(rel).loc[dev.index]
rel.columns = [f'{c}_wk' for c in feats]
print(f'rolling rank: {time.time() - t0:.0f} s | NaN share {rel.isna().mean().mean():.3f}')

dev['week'] = dev['time'].dt.tz_localize(None).dt.to_period('W')
folds = list(F.walk_forward(dev))
groups = [g.index for _, g in dev.groupby(['symbol', 'week']) if g['label'].nunique() == 2 and len(g) >= 30]
def stats(v):
    v = v.fillna(v.median())
    a = roc_auc_score(dev['label'], v)
    f = [roc_auc_score(dev.loc[te, 'label'], v.loc[te]) for _, te in folds]
    w = np.average([roc_auc_score(dev.loc[g, 'label'], v.loc[g]) for g in groups], weights=[len(g) for g in groups])
    return a, sum((x > 0.5) == (a > 0.5) for x in f), f[-1], w
rows = []
for c in feats:
    a, n, last, w = stats(dev[c]); ar, nr, lastr, wr = stats(rel[f'{c}_wk'])
    rows.append({'feature': c, 'raw': a, 'raw folds': n, 'raw last': last, 'raw in-week': w,
                 'rel7d': ar, 'rel folds': nr, 'rel last': lastr, 'rel in-week': wr})
t = pd.DataFrame(rows)
t['|raw-.5|'], t['|rel-.5|'] = (t['raw'] - .5).abs(), (t['rel7d'] - .5).abs()
pd.set_option('display.width', 250)
print(t.sort_values('|rel-.5|', ascending=False).head(20).round(4).to_string(index=False))
print(f"\nmean |AUC-0.5|: raw {t['|raw-.5|'].mean():.4f} | rel7d {t['|rel-.5|'].mean():.4f}")
print(f"features with |AUC-0.5| >= 0.02: raw {(t['|raw-.5|'] >= .02).sum()} | rel7d {(t['|rel-.5|'] >= .02).sum()}")
print(f"stable (5/5 folds) and |AUC-0.5| >= 0.015: raw {((t['raw folds'] == 5) & (t['|raw-.5|'] >= .015)).sum()} | "
      f"rel7d {((t['rel folds'] == 5) & (t['|rel-.5|'] >= .015)).sum()}")
print(f"last fold same direction as overall: raw {((t['raw last'] - .5) * (t['raw'] - .5) > 0).sum()} | rel7d {((t['rel last'] - .5) * (t['rel7d'] - .5) > 0).sum()} of {len(t)}")
