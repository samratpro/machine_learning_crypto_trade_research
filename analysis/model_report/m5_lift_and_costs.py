"""Is the best model's lift real? RF v3 out-of-fold predictions: deciles, week-block bootstrap, cost sensitivity, BTC only, long / short.

Run from the repo root (dev only, the holdout is never loaded):
    python analysis/model_report/m5_lift_and_costs.py
Results: docs/model_analysis.md"""
import numpy as np, pandas as pd
pd.set_option('display.width', 220)
LEV, FEE = 5, 0.00055
p = pd.read_parquet('train/results/2026-12-07_164934_random_forest/predictions.parquet')
p['week'] = p['time'].dt.tz_localize(None).dt.to_period('W')
# rank inside each fold, so a fold-level shift of the predictions does not mix the deciles
p['dec'] = p.groupby('fold')['p'].transform(lambda s: pd.qcut(s.rank(method='first'), 10, labels=False))
d = p.groupby('dec').agg(win=('label', 'mean'), roe_pct=('roe', lambda r: r.mean() * 100), p_mean=('p', 'mean'))
print('deciles of the prediction (0 = lowest, 9 = highest), ranked inside each fold:\n', d.round(3).T.to_string())

# week-block bootstrap: resample whole weeks (all coins together), 2000 times
rng = np.random.default_rng(0)
wk = p.groupby('week').apply(lambda g: pd.Series({'n_all': len(g), 'roe_all': g['roe'].sum(),
                                                 'n_take': g['take'].sum(), 'roe_take': g.loc[g['take'], 'roe'].sum(),
                                                 'win_take': g.loc[g['take'], 'label'].sum()}), include_groups=False)
B = []
for _ in range(2000):
    s = wk.iloc[rng.integers(0, len(wk), len(wk))].sum()
    B.append((s['roe_take'] / s['n_take'], s['roe_all'] / s['n_all'], s['win_take'] / s['n_take']))
B = np.array(B) * [100, 100, 1]
t = wk.sum()
print(f"\nweeks {len(wk)} | picks ROE {t['roe_take']/t['n_take']*100:+.3f} %  95% CI [{np.quantile(B[:,0], .025):+.3f}, {np.quantile(B[:,0], .975):+.3f}]")
print(f"all entries ROE {t['roe_all']/t['n_all']*100:+.3f} %  95% CI [{np.quantile(B[:,1], .025):+.3f}, {np.quantile(B[:,1], .975):+.3f}]")
diff = B[:, 0] - B[:, 1]
print(f"picks minus all: {np.mean(diff):+.3f} pp  95% CI [{np.quantile(diff, .025):+.3f}, {np.quantile(diff, .975):+.3f}] | P(diff <= 0) = {(diff <= 0).mean():.3f}")
print(f"picks win rate 95% CI [{np.quantile(B[:,2], .025):.3f}, {np.quantile(B[:,2], .975):.3f}] vs break-even 0.503")
print(f"P(picks ROE > 0) = {(B[:,0] > 0).mean():.3f}")

# costs: ROE per trade = price move x leverage - 2 x fee x leverage. Change the fee / add slippage per side
print('\ncost sensitivity (ROE per trade, %):')
rows = []
for name, fee, slip in (('maker 0.02 %', 0.0002, 0), ('taker 0.055 % (now)', FEE, 0), ('taker + 0.01 % slip', FEE, 0.0001),
                        ('taker + 0.03 % slip', FEE, 0.0003), ('0.1 %', 0.001, 0)):
    adj = 2 * (fee + slip - FEE) * LEV
    rows.append({'cost per side': name, 'all entries': (p['roe'] - adj).mean() * 100, 'picks': (p.loc[p['take'], 'roe'] - adj).mean() * 100})
print(pd.DataFrame(rows).round(3).to_string(index=False))

for name, g in (('BTC only', p[p['symbol'] == 'BTCUSDT']), ('long', p[p['side'] > 0]), ('short', p[p['side'] < 0])):
    from sklearn.metrics import roc_auc_score
    print(f"{name:9s}: AUC {roc_auc_score(g['label'], g['p']):.4f} | all win {g['label'].mean():.3f} roe {g['roe'].mean()*100:+.2f} % | "
          f"picks {g['take'].mean():.0%} win {g.loc[g['take'], 'label'].mean():.3f} roe {g.loc[g['take'], 'roe'].mean()*100:+.2f} %")
