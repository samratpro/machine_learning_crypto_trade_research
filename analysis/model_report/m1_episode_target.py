"""Step 6: is "the momentum episode continues >= 24 / 48 more entries" predictable at the entry, and do those picks win?

Run from the repo root (dev only, the holdout is never loaded):
    python analysis/model_report/m1_episode_target.py
Results: docs/model_analysis.md"""
import sys
sys.path[:0] = ['.', 'train']
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier
import features as F
from train_utils import load_data

dev, feats = load_data('data/ml_13_48_200_v2.parquet')
dev = dev.sort_values(['symbol', 'signal_idx']).reset_index()
new = (dev['symbol'] != dev['symbol'].shift()) | (dev['signal_idx'].diff() != 1) | (dev['side'] != dev['side'].shift())
ep = new.cumsum()
dev['ep_len'] = dev.groupby(ep)['signal_idx'].transform('size')
dev['ep_pos'] = dev.groupby(ep).cumcount() + 1                 # 1 = first entry of the episode
dev['remaining'] = dev['ep_len'] - dev['ep_pos'] + 1           # entries left, this one included
dev = dev.set_index('index').sort_index()
print(f"episodes {ep.nunique():,} | ep_pos == momentum_age: {(dev['ep_pos'] == dev['momentum_age']).mean():.3f}")

bins = [0, 3, 6, 12, 24, 48, 96, 10_000]
for col in ('ep_len', 'remaining'):
    g = dev.groupby(pd.cut(dev[col], bins), observed=True)
    print(f"\nwin / roe by {col}:\n", pd.DataFrame({'share': g.size() / len(dev), 'win': g['label'].mean(),
                                                 'roe_%': g['roe'].mean() * 100}).round(3).to_string())

model = LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=4, min_child_samples=10000, subsample=0.5,
                       subsample_freq=1, colsample_bytree=0.6, reg_lambda=10, verbose=-1, random_state=0)
for name, y in (('remaining >= 24', dev['remaining'] >= 24), ('remaining >= 48', dev['remaining'] >= 48),
                ('trade label', dev['label'] == 1)):
    y = y.astype(int)
    aucs, p_all = [], pd.Series(np.nan, index=dev.index)
    for tr, te in F.walk_forward(dev):
        m = model.fit(dev.loc[tr, feats], y.loc[tr])
        p = m.predict_proba(dev.loc[te, feats])[:, 1]
        cut = np.quantile(m.predict_proba(dev.loc[tr, feats])[:, 1], 0.8)
        p_all.loc[te] = p
        aucs.append(roc_auc_score(y.loc[te], p))
        dev.loc[te, 'take'] = p >= cut
    oof = p_all.notna()
    t = dev[oof & (dev['take'] == True)]
    print(f"\n{name}: base {y[oof].mean():.3f} | OOF AUC {roc_auc_score(y[oof], p_all[oof]):.4f} | folds {np.round(aucs, 4)}"
          f" | picks: target {y[t.index].mean():.3f}, trade win {t['label'].mean():.3f}, roe {t['roe'].mean()*100:+.2f} %"
          f" | AUC of p vs trade label {roc_auc_score(dev.loc[oof, 'label'], p_all[oof]):.4f}")

y = (dev['remaining'] >= 24).astype(int)
uni = {c: roc_auc_score(y, dev[c].fillna(dev[c].median())) for c in feats}
uni = pd.Series(uni).sub(0.5).abs().sort_values(ascending=False).head(6)
print('\nstrongest single features for remaining >= 24 (|AUC - 0.5|):', uni.round(3).to_dict())
q = pd.qcut(dev['fast_slope'], 5)
print(pd.DataFrame({'remaining>=24': y.groupby(q, observed=True).mean(), 'trade win': dev.groupby(q, observed=True)['label'].mean()}).round(3))
