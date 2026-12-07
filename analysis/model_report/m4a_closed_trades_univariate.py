"""Do the outcomes of the rule's recently CLOSED trades (known at the entry) predict the next entry? Single features.

Run from the repo root (dev only, the holdout is never loaded):
    python analysis/model_report/m4a_closed_trades_univariate.py
Results: docs/model_analysis.md"""
import sys; sys.path[:0] = ['.', 'train']
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import features as F
from train_utils import load_data
dev, feats = load_data('data/ml_13_48_200_v3.parquet')
dev['exit_time'] = pd.to_datetime(dev['exit_time'], utc=True)

def closed_mean(rows, col, k, query_time):
    """Mean of `col` over the last k trades of `rows` that exited strictly before each query time."""
    r = rows.sort_values('exit_time')
    cum = np.r_[0, np.cumsum(r[col].to_numpy(float))]
    n = np.searchsorted(r['exit_time'].to_numpy(), query_time.to_numpy(), side='left')   # exits < query time
    lo = np.maximum(n - k, 0)
    out = (cum[n] - cum[lo]) / np.maximum(n - lo, 1)
    out[n - lo < k] = np.nan
    return out

new = {}
for k in (5, 20, 100):
    for col in ('label', 'roe'):
        name = f'closed_{col}_{k}'
        new[name] = pd.Series(np.nan, index=dev.index)
        for sym, part in dev.groupby('symbol'):                                  # same coin, both sides
            new[name].loc[part.index] = closed_mean(part, col, k, part['time'])
    name = f'closed_label_{k}_side'                                              # same coin, same side
    new[name] = pd.Series(np.nan, index=dev.index)
    for (sym, side), part in dev.groupby(['symbol', 'side']):
        new[name].loc[part.index] = closed_mean(part, 'label', k, part['time'])
for k in (20, 100, 500):                                                         # all coins
    new[f'closed_label_{k}_all'] = pd.Series(closed_mean(dev, 'label', k, dev['time']), index=dev.index)
new = pd.DataFrame(new)

# how stale is that information? time between the entry and the newest closed trade it uses
part = dev[dev['symbol'] == 'BTCUSDT'].sort_values('time')
ex = np.sort(part['exit_time'].to_numpy())
n = np.searchsorted(ex, part['time'].to_numpy(), side='left')
lag = (part['time'].to_numpy() - ex[np.maximum(n - 1, 0)]) / np.timedelta64(1, 'h')
print(f"BTC: hours since the newest closed trade: median {np.median(lag):.1f}, 90 % {np.quantile(lag, .9):.1f}")

folds = list(F.walk_forward(dev))
dev['week'] = dev['time'].dt.tz_localize(None).dt.to_period('W')
rows = []
for c in new:
    v = new[c].fillna(new[c].median())
    a = roc_auc_score(dev['label'], v)
    f = [roc_auc_score(dev.loc[te, 'label'], v.loc[te]) for _, te in folds]
    q = pd.qcut(v.rank(method='first'), 5, labels=False)
    rows.append({'feature': c, 'AUC': round(a, 4), 'folds same side': sum((x > .5) == (a > .5) for x in f),
                 'fold AUCs': np.round(f, 3).tolist(), 'win low->high quintile': dev.groupby(q)['label'].mean().round(3).tolist()})
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print(pd.DataFrame(rows).to_string(index=False))
print('\ncorr with existing features (spearman, top 3 per new feature):')
for c in ('closed_label_20', 'closed_label_100_all'):
    cr = dev[feats].corrwith(new[c], method='spearman').abs().sort_values(ascending=False).head(3)
    print(f'  {c}:', cr.round(2).to_dict())
