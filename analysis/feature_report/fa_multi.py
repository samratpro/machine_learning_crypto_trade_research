"""Unweighted univariate AUC + walk-forward multivariate check (ridge logistic on train-fold ranks). DEV only.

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

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 40)
dev = pd.read_parquet(OUT / 'dev.parquet')
FEATS = [c for c in dev.columns if c not in F._META]
t = pd.to_datetime(dev['time'], utc=True)
y = dev['label'].to_numpy('float64')
w = dev['weight'].to_numpy('float64')
roe = dev['roe'].to_numpy('float64')
ones = np.ones_like(y)


def prep(x):
    ok = ~np.isnan(x)
    idx = np.flatnonzero(ok)
    o = idx[np.argsort(x[ok], kind='mergesort')]
    return o, np.r_[0, np.flatnonzero(np.diff(x[o])) + 1]


def auc_p(o, s, yy, ww):
    ys, ws = yy[o], ww[o]
    pos, neg = np.add.reduceat(ws * ys, s), np.add.reduceat(ws * (1 - ys), s)
    den = pos.sum() * neg.sum()
    return (pos * (np.cumsum(neg) - neg) + 0.5 * pos * neg).sum() / den if den > 0 else np.nan


def auc(x, yy, ww=None):
    o, s = prep(np.asarray(x, 'float64'))
    return auc_p(o, s, yy, np.ones_like(yy) if ww is None else ww)


# ---------------------------------------------------------------- unweighted univariate AUC
week = ((t - t.min()).dt.days // 7).to_numpy()
nb = week.max() + 1
rng = np.random.default_rng(1)
B = 200
bc = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(B)])
folds = list(F.walk_forward(dev))
uni = pd.read_csv(OUT / 'univariate.csv').set_index('feature')
rows = []
for f in FEATS:
    x = dev[f].to_numpy('float64')
    o, s = prep(x)
    a = auc_p(o, s, y, ones)
    bs = np.array([auc_p(o, s, y, bc[b][week].astype('float64')) for b in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    fa = np.array([auc(x[te], y[te]) for _, te in folds])
    sign = np.sign(a - 0.5)
    rows.append({'feature': f, 'auc_unw': a, 'lo': lo, 'hi': hi, 'sig': (lo > .5) or (hi < .5),
                 'folds_same': int((np.sign(fa - .5) == sign).sum()), 'fold_aucs': ' '.join(f'{v:.3f}' for v in fa),
                 'auc_w': uni.at[f, 'auc'],
                 'disagree': np.sign(a - .5) != np.sign(uni.at[f, 'auc'] - .5)
                 and abs(a - .5) > .005 and abs(uni.at[f, 'auc'] - .5) > .005})
u = pd.DataFrame(rows)
u['strength'] = (u['auc_unw'] - .5).abs()
u = u.sort_values('strength', ascending=False)
u.to_csv(OUT / 'univariate_unweighted.csv', index=False)
print('=== unweighted univariate AUC (block bootstrap by week, 95% CI)')
print(u.drop(columns='strength').round(4).to_string(index=False))
print(f"\nsignificant (CI excludes 0.5) and same sign in >=4/5 folds: "
      f"{int((u['sig'] & (u['folds_same'] >= 4)).sum())} of {len(u)}")
print('weighted vs unweighted direction disagree:', list(u.loc[u['disagree'], 'feature']))

# ---------------------------------------------------------------- multivariate walk-forward
GROUPS = {
    'trend': ['mid_slope', 'fast_slope', 'spread_fast_mid', 'spread_mid_200', 'dist_fast', 'dist_mid', 'dist_200',
              'other_set_momentum', 'touch_mid', 'momentum_age'],
    'candle': ['close_pos', 'body', 'range_atr', 'wick_with', 'wick_against'],
    'returns': ['ret_1', 'ret_3', 'ret_12', 'ret_48', 'ret_288'],
    'flow': ['taker_5m', 'taker_15m', 'taker_1h', 'taker_z', 'vol_z', 'trades_z'],
    'volatility': ['atr_pct', 'atr_1h_over_5m', 'atr_z_week'],
    'time': ['hour_sin', 'hour_cos', 'weekday'],
    'zones': [c for c in FEATS if c.startswith(('zone_', 'range_pos_', 'ahead_', 'behind_', 'zones_near'))],
    'round': ['round_ahead', 'round_behind'],
    'btc': ['btc_ret_12', 'btc_ret_48', 'btc_momentum'],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(FEATS), set(FEATS) ^ set(sum(GROUPS.values(), []))


def rank_fit(Xtr):
    qs = np.linspace(0, 1, 201)
    return [np.unique(np.nanquantile(Xtr[:, j], qs)) for j in range(Xtr.shape[1])]


def rank_apply(X, grids, square=False):
    out = np.empty((len(X), X.shape[1]), 'float64')
    for j, g in enumerate(grids):
        col = X[:, j]
        r = np.interp(col, g, np.linspace(0, 1, len(g))) if len(g) > 1 else np.zeros(len(col))
        r[np.isnan(col)] = 0.5
        out[:, j] = r - 0.5
    if square:
        out = np.c_[out, out ** 2 - 1 / 12]
    return out


def logit_fit(X, yy, ww, lam=10.0, iters=30):
    X1 = np.c_[np.ones(len(X)), X]
    ww = ww / ww.mean()
    beta = np.zeros(X1.shape[1])
    pen = np.r_[0.0, np.full(X1.shape[1] - 1, lam)]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X1 @ beta, -30, 30)))
        g = X1.T @ (ww * (yy - p)) - pen * beta
        H = (X1 * (ww * p * (1 - p))[:, None]).T @ X1 + np.diag(pen)
        step = np.linalg.solve(H, g)
        beta += step
        if np.abs(step).max() < 1e-7:
            break
    return beta


def predict(X, beta):
    return 1 / (1 + np.exp(-np.clip(np.c_[np.ones(len(X)), X] @ beta, -30, 30)))


def run(cols, weight_mode='none', square=False, sub=1):
    """Pooled out-of-fold predictions over the 5 walk-forward test blocks."""
    Xall = dev[cols].to_numpy('float64')
    pred = np.full(len(dev), np.nan)
    thr = {}
    for k, (tr, te) in enumerate(folds):
        tr = np.asarray(tr)[::sub]
        te = np.asarray(te)
        g = rank_fit(Xall[tr])
        Xtr, Xte = rank_apply(Xall[tr], g, square), rank_apply(Xall[te], g, square)
        if weight_mode == 'none':
            ww = np.ones(len(tr))
        elif weight_mode == 'uniq':
            ww = w[tr]
        else:                                               # uniqueness, rescaled so each class keeps its share
            ww = w[tr].copy()
            for c in (0, 1):
                m = y[tr] == c
                ww[m] *= m.mean() / ww[m].sum() * ww.sum()
        beta = logit_fit(Xtr, y[tr], ww)
        pred[te] = predict(Xte, beta)
        ptr = predict(Xtr, beta)
        thr[k] = {q: np.quantile(ptr, 1 - q) for q in (0.1, 0.2, 0.3, 0.5)}  # threshold from TRAIN predictions
    return pred, thr


oof = np.zeros(len(dev), bool)
fold_id = np.full(len(dev), -1)
for k, (_, te) in enumerate(folds):
    oof[np.asarray(te)] = True
    fold_id[np.asarray(te)] = k


def report(name, pred, thr):
    m = oof
    r = {'model': name, 'auc_oof': auc(pred[m], y[m]),
         'auc_oof_w': auc(pred[m], y[m], w[m]),
         'fold_aucs': ' '.join(f'{auc(pred[fold_id == k], y[fold_id == k]):.3f}' for k in range(len(folds))),
         'base_win': y[m].mean(), 'base_roe': roe[m].mean()}
    for q in (0.1, 0.2, 0.3, 0.5):
        take = np.zeros(len(dev), bool)
        for k in range(len(folds)):
            fk = fold_id == k
            take[fk] = pred[fk] >= thr[k][q]
        r[f'take%@{q}'] = take[m].mean()
        r[f'win@{q}'] = y[take & m].mean()
        r[f'roe@{q}'] = roe[take & m].mean()
    return r


print('\n=== multivariate walk-forward (ridge logistic on train-fold ranks), out-of-fold on the 5 test blocks')
print(f'OOF rows {oof.sum():,} from {t[oof].min():%Y-%m-%d} to {t[oof].max():%Y-%m-%d}; '
      'take% / win / roe at thresholds set on TRAIN predictions (top 10/20/30/50%)')
res = []
for name, mode, sq in (('all, unweighted', 'none', False), ('all, uniqueness w', 'uniq', False),
                       ('all, uniq w class-kept', 'uniq_class', False), ('all + squares, unweighted', 'none', True)):
    p, th = run(FEATS, mode, sq, sub=2)
    res.append(report(name, p, th))
    print(pd.DataFrame([res[-1]]).round(4).to_string(index=False))
    if name == 'all + squares, unweighted':
        best_pred = p

print('\n--- group contribution (unweighted, linear ranks, train subsampled 1/3)')
base_p, base_th = run(FEATS, 'none', False, sub=3)
base_auc = auc(base_p[oof], y[oof])
gr = []
for gname, cols in GROUPS.items():
    p_only, _ = run(cols, 'none', False, sub=3)
    p_drop, _ = run([c for c in FEATS if c not in cols], 'none', False, sub=3)
    gr.append({'group': gname, 'n': len(cols), 'auc_alone': auc(p_only[oof], y[oof]),
               'auc_without': auc(p_drop[oof], y[oof]), 'drop_when_removed': base_auc - auc(p_drop[oof], y[oof])})
    print(gr[-1])
print(f'all features: {base_auc:.4f}')
pd.DataFrame(gr).to_csv(OUT / 'groups.csv', index=False)

# per symbol / per year / per side of the best model
print('\n--- all + squares unweighted model: OOF AUC by symbol / year / side')
dd = pd.DataFrame({'p': best_pred, 'y': y, 'sym': dev['symbol'], 'yr': t.dt.year, 'side': dev['side']})[oof]
for key in ('sym', 'yr', 'side'):
    print(key, {k: round(auc(g['p'].to_numpy(), g['y'].to_numpy()), 4) for k, g in dd.groupby(key)})
# reliability of probabilities (decile of prediction -> realised win)
dd['bin'] = pd.qcut(dd['p'], 10, labels=False)
dd['roe'] = roe[oof]
print(dd.groupby('bin').agg(p=('p', 'mean'), win=('y', 'mean'), roe=('roe', 'mean'), n=('y', 'size')).round(4).to_string())
