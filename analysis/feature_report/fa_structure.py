"""Deciles (unweighted, trade-taking view), fee effect, weight bias, redundancy, drift, special checks. DEV only.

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

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 40)
dev = pd.read_parquet(OUT / 'dev.parquet')
FEATS = [c for c in dev.columns if c not in F._META]
t = pd.to_datetime(dev['time'], utc=True)
y = dev['label'].to_numpy()
roe = dev['roe'].to_numpy()
# net result in ATR units of the signal candle: roe = lev*price_ret - 2*fee*lev  ->  ret_atr = roe / (lev*atr_pct)
ret_atr = roe / (LEVERAGE * dev['atr_pct'].to_numpy('float64'))
fee_atr = 2 * FEE_RATE / dev['atr_pct'].to_numpy('float64')      # price move (in ATR) needed to pay the fees
dev['ret_atr'], dev['fee_atr'] = ret_atr, fee_atr
wins, losses = roe[roe > 0], roe[roe <= 0]
BE = -losses.mean() / (wins.mean() - losses.mean())
print(f'break-even win rate (dev avg win / avg loss): {BE:.4f}\n')


def spearman(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    return np.corrcoef(pd.Series(a[ok]).rank(), pd.Series(b[ok]).rank())[0, 1]


# ---------------------------------------------------------------- 1. weight bias
print('=== 1. uniqueness weight vs label')
print(dev.groupby('label')['weight'].describe().round(4).to_string())
print(dev.groupby('exit_reason')['weight'].mean().round(4).to_string())
print('spearman(weight, label) =', round(spearman(dev['weight'].to_numpy(), y.astype(float)), 4),
      '| spearman(weight, momentum_age) =', round(spearman(dev['weight'].to_numpy(), dev['momentum_age'].to_numpy('float64')), 4))
# entries late in a momentum run: how many signal candles follow in the same run?
d = dev.sort_values(['symbol', 'time'])
print()

# ---------------------------------------------------------------- 2. fee in ATR
print('=== 2. fee in ATR units (fee_atr = 2*fee/atr_pct) - the label is net of a cost that is NOT ATR-scaled')
print(pd.Series(fee_atr).describe(percentiles=[.05, .25, .5, .75, .95]).round(3).to_string())
g = dev.assign(b=pd.qcut(fee_atr, 10, labels=False)).groupby('b').agg(
    fee_atr=('fee_atr', 'median'), n=('label', 'size'), win=('label', 'mean'),
    gross_win=('ret_atr', lambda r: np.nan), ret_atr=('ret_atr', 'mean'), roe=('roe', 'mean'))
# gross win: price move > 0 before fees
gross = ret_atr + fee_atr
g['gross_win'] = pd.Series(gross > 0).groupby(pd.qcut(fee_atr, 10, labels=False)).mean().to_numpy()
print(g.round(4).to_string())
print('by symbol: median fee_atr', dev.groupby('symbol')['fee_atr'].median().round(3).to_dict())
print('trail exits that are losses (fee eats the break-even trail):',
      f"{((dev['exit_reason'] == 'trail') & (dev['label'] == 0)).sum():,} of {(dev['exit_reason'] == 'trail').sum():,}")
print()

# ---------------------------------------------------------------- 3. unweighted decile profiles
print('=== 3. decile profiles, unweighted (= what taking every trade in the bin gives). BE =', round(BE, 4))
KEY = ['dist_200', 'dist_mid', 'dist_fast', 'ret_3', 'ret_12', 'ret_288', 'body', 'close_pos', 'range_pos_15m',
       'zone_ahead_15m', 'zone_ahead_1h', 'zone_behind_15m', 'momentum_age', 'mid_slope', 'spread_mid_200',
       'taker_5m', 'taker_z', 'vol_z', 'atr_pct', 'atr_z_week', 'atr_1h_over_5m', 'range_atr', 'btc_ret_12',
       'round_ahead', 'round_behind', 'hour_sin', 'weekday', 'zones_near_ahead', 'ahead_touches_15m']
prof_rows = []
for f in KEY:
    x = dev[f]
    b = x if x.nunique() <= 12 else pd.qcut(x.rank(method='first'), 10, labels=False)
    p = dev.assign(b=b).groupby('b').agg(x=(f, 'median'), n=('label', 'size'), win=('label', 'mean'),
                                         ret_atr=('ret_atr', 'mean'), roe=('roe', 'mean'))
    p = p[p['n'] >= 500]
    print(f'--- {f}:  win by bin ' + ' '.join(f'{v:.3f}' for v in p['win']))
    print(f'    {"":{len(f)}}   x   by bin ' + ' '.join(f'{v:.3g}' for v in p['x']))
    print(f'    {"":{len(f)}}   roe by bin ' + ' '.join(f'{v:+.3f}' for v in p['roe']))
    prof_rows.append({'feature': f, 'best_win': p['win'].max(), 'worst_win': p['win'].min(),
                      'bins_above_BE': int((p['win'] > BE).sum()), 'best_roe': p['roe'].max()})
print(pd.DataFrame(prof_rows).round(4).to_string(index=False))
print()

# ---------------------------------------------------------------- 4. redundancy
print('=== 4. redundancy: |spearman| >= 0.80 between features (100k-row sample)')
smp = dev.sample(100_000, random_state=0)[FEATS].rank()
C = smp.corr().to_numpy().copy()
np.fill_diagonal(C, 0)
pairs = [(FEATS[i], FEATS[j], C[i, j]) for i in range(len(FEATS)) for j in range(i + 1, len(FEATS)) if abs(C[i, j]) >= 0.80]
for a, b, c in sorted(pairs, key=lambda p: -abs(p[2])):
    print(f'  {a:20s} {b:20s} {c:+.3f}')
# clusters at |rho| >= 0.7 (connected components)
adj = np.abs(C) >= 0.7
seen, clusters = set(), []
for i in range(len(FEATS)):
    if i in seen:
        continue
    stack, comp = [i], []
    while stack:
        k = stack.pop()
        if k in seen:
            continue
        seen.add(k)
        comp.append(FEATS[k])
        stack += list(np.flatnonzero(adj[k]))
    if len(comp) > 1:
        clusters.append(comp)
print('clusters at |rho| >= 0.7:')
for c in clusters:
    print('  ', c)
print(f'effective dimensionality: eigenvalues of rank-corr explaining 90% var = ', end='')
ev = np.sort(np.linalg.eigvalsh(np.corrcoef(smp.fillna(smp.median()).to_numpy().T)))[::-1]
print(int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1), 'of', len(FEATS))
pd.DataFrame(C, index=FEATS, columns=FEATS).to_csv(OUT / 'rank_corr.csv')
print()

# ---------------------------------------------------------------- 5. drift: over time and across coins
print('=== 5. drift (PSI, 10 bins from the reference). >0.25 = large shift')


def psi(ref, cur, bins=10):
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(np.unique(ref)) <= bins:
        cats = np.unique(np.r_[ref, cur])
        r = np.array([(ref == c).mean() for c in cats])
        q = np.array([(cur == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
        r = np.bincount(np.searchsorted(edges, ref), minlength=len(edges) + 1) / len(ref)
        q = np.bincount(np.searchsorted(edges, cur), minlength=len(edges) + 1) / len(cur)
    r, q = np.clip(r, 1e-4, None), np.clip(q, 1e-4, None)
    return float(((q - r) * np.log(q / r)).sum())


first = (t < '2025-01-01').to_numpy()
last = (t >= '2025-11-20').to_numpy()                    # last 6 months of dev
drift = []
for f in FEATS:
    x = dev[f].to_numpy('float64')
    sym_psi = {s: psi(x, x[dev['symbol'].to_numpy() == s]) for s in sorted(dev['symbol'].unique())}
    drift.append({'feature': f, 'psi_2024_vs_last6m': psi(x[first], x[last]), 'psi_coin_max': max(sym_psi.values()),
                  'coin_max': max(sym_psi, key=sym_psi.get)})
drift = pd.DataFrame(drift).sort_values('psi_2024_vs_last6m', ascending=False)
drift.to_csv(OUT / 'drift.csv', index=False)
print(drift.head(15).round(3).to_string(index=False))
print('largest coin-identifying features:')
print(drift.sort_values('psi_coin_max', ascending=False).head(10).round(3).to_string(index=False))
print()

# ---------------------------------------------------------------- 6. specific checks
print('=== 6. specific checks')
btc = dev[dev['symbol'] == 'BTCUSDT']
print('BTC rows: corr(btc_ret_12, ret_12) =', round(btc[['btc_ret_12', 'ret_12']].corr().iat[0, 1], 4),
      '| corr(btc_ret_48, ret_48) =', round(btc[['btc_ret_48', 'ret_48']].corr().iat[0, 1], 4),
      '| btc_momentum == 1 share', round((btc['btc_momentum'] == 1).mean(), 4))
print('body vs ret_1 spearman =', round(spearman(dev['body'].to_numpy('float64'), dev['ret_1'].to_numpy('float64')), 4))
print('other_set_momentum values:', dev['other_set_momentum'].value_counts().to_dict())
print('btc_momentum values:', dev['btc_momentum'].value_counts().to_dict())
print('zones_near_behind values:', dev['zones_near_behind'].value_counts().to_dict())
print('zones_near_ahead values:', dev['zones_near_ahead'].value_counts().to_dict())
print('touch_mid share:', round(dev['touch_mid'].mean(), 4))
for tf in F.ZONE_TFS:
    rp = dev[f'range_pos_{tf}']
    za, zb = dev[f'zone_ahead_{tf}'], dev[f'zone_behind_{tf}']
    print(f'{tf:>4}: range_pos outside [0,1] {((rp < 0) | (rp > 1)).mean():.3%} | zone_ahead < 0 (price beyond the '
          f'opposing zone) {(za < 0).mean():.3%} | zone_behind < 0 {(zb < 0).mean():.3%} | '
          f'zone_ahead median {za.median():.2f} ATR, p95 {za.quantile(.95):.1f}')
# round numbers: step = 10^(floor(log10 price) - 1) -> grid jumps x10 when the price crosses a power of 10

print('round-number grid in ATR (round_ahead + round_behind = step / ATR) by symbol x year, median:')
grid = (dev['round_ahead'] + dev['round_behind'])
print(grid.groupby([dev['symbol'], t.dt.year]).median().unstack().round(1).to_string())
print('momentum_age (5m candles) quantiles:', dev['momentum_age'].quantile([.1, .5, .9, .99]).to_dict())
print('NaN counts:', {f: int(dev[f].isna().sum()) for f in FEATS if dev[f].isna().any()})
print('inf counts:', {f: int(np.isinf(dev[f].to_numpy('float64')).sum()) for f in FEATS if np.isinf(dev[f].to_numpy('float64')).any()})
