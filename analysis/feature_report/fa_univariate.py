"""Univariate feature analysis on the DEV period only (holdout never loaded into the analysis).

Run from the repo root, in this order (output folder data/feature_report/ is git-ignored):
    python analysis/feature_report/fa_univariate.py . data/feature_report   # writes dev.parquet first
    python analysis/feature_report/fa_structure.py  . data/feature_report
    python analysis/feature_report/fa_multi.py      . data/feature_report
Results: docs/feature_analysis.md"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
import features as F                       # noqa: E402
from stop_loss import FEE_RATE, LEVERAGE   # noqa: E402

ds = pd.read_parquet(ROOT / 'data' / 'ml_13_48_200.parquet')
FEATS = [c for c in ds.columns if c not in F._META]
dev, _hold = F.split_holdout(ds)
n_hold = len(_hold)
del _hold, ds
dev.to_parquet(OUT / 'dev.parquet')
print(f'features: {len(FEATS)} | dev rows {len(dev):,} | holdout rows {n_hold:,} (not analysed)')

y = dev['label'].to_numpy('float64')
w = dev['weight'].to_numpy('float64')
roe = dev['roe'].to_numpy('float64')
t = pd.to_datetime(dev['time'], utc=True)

# ---------------------------------------------------------------- base facts
wins, losses = roe[roe > 0], roe[roe <= 0]
be = -losses.mean() / (wins.mean() - losses.mean())
print(f'base rate {y.mean():.4f} (weighted {np.average(y, weights=w):.4f}) | break-even win rate {be:.4f} '
      f'| mean ROE {roe.mean():+.4f} | sum(weight) = effective trades {w.sum():,.0f}')
print(dev.groupby('exit_reason')['roe'].agg(['size', 'mean', lambda r: (r > 0).mean()]).rename(
    columns={'<lambda_0>': 'win'}).to_string())
print('\nbase rate by side / symbol / year')
print(dev.groupby('side')['label'].agg(['size', 'mean']).to_string())
print(dev.groupby('symbol')['label'].agg(['size', 'mean']).to_string())
print(dev.groupby(t.dt.year)['label'].agg(['size', 'mean']).to_string())

# label persistence between consecutive entries of the same symbol (overlap)
same = (dev['symbol'].to_numpy()[1:] == dev['symbol'].to_numpy()[:-1])
d = dev.sort_values(['symbol', 'time'])
lab = d['label'].to_numpy()
sym = d['symbol'].to_numpy()
consec = (sym[1:] == sym[:-1]) & (d['signal_idx'].to_numpy()[1:] - d['signal_idx'].to_numpy()[:-1] == 1)
print(f'\nconsecutive entry pairs: {consec.sum():,} | P(label same as previous) = {(lab[1:] == lab[:-1])[consec].mean():.3f}')


# ---------------------------------------------------------------- AUC helpers
def prep(x):
    ok = ~np.isnan(x)
    idx = np.flatnonzero(ok)
    o = idx[np.argsort(x[ok], kind='mergesort')]
    xs = x[o]
    starts = np.r_[0, np.flatnonzero(np.diff(xs)) + 1]
    return o, starts


def wauc_prepped(o, starts, yy, ww):
    ys, ws = yy[o], ww[o]
    pos = np.add.reduceat(ws * ys, starts)
    neg = np.add.reduceat(ws * (1 - ys), starts)
    negcum = np.cumsum(neg) - neg
    den = pos.sum() * neg.sum()
    return (pos * negcum + 0.5 * pos * neg).sum() / den if den > 0 else np.nan


def wauc(x, yy, ww):
    o, s = prep(x)
    return wauc_prepped(o, s, yy, ww)


def spearman(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    ra = pd.Series(a[ok]).rank().to_numpy()
    rb = pd.Series(b[ok]).rank().to_numpy()
    return np.corrcoef(ra, rb)[0, 1]


# block bootstrap by calendar week, same weeks for every coin (coins move together -> B10)
week = ((t - t.min()).dt.days // 7).to_numpy()
n_blocks = week.max() + 1
rng = np.random.default_rng(0)
B = 300
boot_counts = np.stack([np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks) for _ in range(B)])

quarter = (t.dt.year.astype(str) + 'Q' + t.dt.quarter.astype(str)).to_numpy()
quarters = sorted(set(quarter))
symbols = sorted(dev['symbol'].unique())
side = dev['side'].to_numpy()
folds = list(F.walk_forward(dev))
half = t < t.min() + (t.max() - t.min()) / 2

rows = []
deciles = {}
for f in FEATS:
    x = dev[f].to_numpy('float64')
    o, s = prep(x)
    a = wauc_prepped(o, s, y, w)
    sign = 1 if a >= 0.5 else -1
    bs = np.array([wauc_prepped(o, s, y, w * boot_counts[b][week]) for b in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    q_auc = np.array([wauc(x[quarter == q], y[quarter == q], w[quarter == q]) for q in quarters])
    fold_auc = np.array([wauc(x[te], y[te], w[te]) for _, te in folds])
    sym_auc = {sy: wauc(x[dev['symbol'].to_numpy() == sy], y[dev['symbol'].to_numpy() == sy],
                        w[dev['symbol'].to_numpy() == sy]) for sy in symbols}
    long_auc = wauc(x[side > 0], y[side > 0], w[side > 0])
    short_auc = wauc(x[side < 0], y[side < 0], w[side < 0])

    # decile profile (win rate / mean ROE), unique-value bins for discrete features
    xs = pd.Series(x)
    nun = xs.nunique()
    if nun <= 12:
        b = xs
    else:
        b = pd.qcut(xs.rank(method='first'), 10, labels=False)
    g = pd.DataFrame({'b': b, 'y': y, 'roe': roe, 'w': w, 'x': x, 'h': half.to_numpy()}).dropna(subset=['b'])
    prof = g.groupby('b').apply(lambda z: pd.Series({
        'x_mid': z['x'].median(), 'n': len(z), 'win': np.average(z['y'], weights=z['w']),
        'roe': np.average(z['roe'], weights=z['w']),
        'win_h1': np.average(z.loc[z['h'], 'y'], weights=z.loc[z['h'], 'w']) if z['h'].any() else np.nan,
        'win_h2': np.average(z.loc[~z['h'], 'y'], weights=z.loc[~z['h'], 'w']) if (~z['h']).any() else np.nan}),
        include_groups=False)
    deciles[f] = prof
    stab = np.corrcoef(prof['win_h1'], prof['win_h2'])[0, 1] if len(prof) > 2 else np.nan

    rows.append({
        'feature': f, 'nan_%': np.isnan(x).mean() * 100, 'n_unique': nun,
        'auc': a, 'auc_lo': lo, 'auc_hi': hi, 'ci_excl_0.5': (lo > 0.5) or (hi < 0.5),
        'ic_roe': spearman(x, roe),
        'q_same_sign_%': np.mean(np.sign(q_auc - 0.5) == sign) * 100,
        'q_auc_min': np.nanmin(q_auc), 'q_auc_max': np.nanmax(q_auc),
        'fold_aucs': ' '.join(f'{v:.3f}' for v in fold_auc),
        'fold_same_sign': int(np.sum(np.sign(fold_auc - 0.5) == sign)),
        **{f'auc_{sy[:3]}': v for sy, v in sym_auc.items()},
        'auc_long': long_auc, 'auc_short': short_auc,
        'side_flip': np.sign(long_auc - 0.5) != np.sign(short_auc - 0.5) and min(abs(long_auc - .5), abs(short_auc - .5)) > 0.01,
        'dec_win_range': prof['win'].max() - prof['win'].min(),
        'dec_roe_range': prof['roe'].max() - prof['roe'].min(),
        'best_bin_win': prof['win'].max(), 'best_bin_roe': prof['roe'].max(),
        'profile_stability': stab,
    })
    print(f'{f:22s} auc {a:.4f} [{lo:.4f},{hi:.4f}] ic {rows[-1]["ic_roe"]:+.4f} folds {rows[-1]["fold_aucs"]}')

res = pd.DataFrame(rows)
res['strength'] = (res['auc'] - 0.5).abs()
res = res.sort_values('strength', ascending=False)
res.to_csv(OUT / 'univariate.csv', index=False)
with open(OUT / 'deciles.txt', 'w') as fh:
    for f in res['feature']:
        fh.write(f'\n=== {f}\n{deciles[f].round(4).to_string()}\n')
pd.to_pickle(deciles, OUT / 'deciles.pkl')
print('saved')
