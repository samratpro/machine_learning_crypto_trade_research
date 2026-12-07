"""Do the weak features add noise? Keep only the top N features and compare.
Per training fold: fit LightGBM on all features, rank them by importance, refit with the top N only.
The ranking uses only the training block, never the test block.

Run from the repo root (dev only, the holdout is never loaded):
    python analysis/model_report/m8_top_features.py
!! Logs new rows in results/trials.csv every time it runs (each run is a trial).
Results: docs/model_analysis.md"""
import sys; sys.path[:0] = ['.', 'train']
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier
import features as F, trial_log
from train_utils import load_data, scores

DATASET = 'data/ml_13_48_200_v3.parquet'
TOP_N = [5, 10, 20, 30]          # plus all features
dev, feats = load_data(DATASET)
model = LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=4, min_child_samples=10000, subsample=0.5,
                       subsample_freq=1, colsample_bytree=0.6, reg_lambda=10, importance_type='gain',
                       verbose=-1, random_state=0)
splits = list(F.walk_forward(dev))

# rank features inside each training fold
ranks = []
for tr, _ in splits:
    m = clone(model).fit(dev.loc[tr, feats], dev.loc[tr, 'label'])
    ranks.append([f for _, f in sorted(zip(m.feature_importances_, feats), reverse=True)])
print('top 10 in the last fold:', ranks[-1][:10])

for n in TOP_N + [len(feats)]:
    preds, aucs = [], []
    for (tr, te), rank in zip(splits, ranks):
        fs = rank[:n]
        m = clone(model).fit(dev.loc[tr, fs], dev.loc[tr, 'label'])
        p_tr, p_te = m.predict_proba(dev.loc[tr, fs])[:, 1], m.predict_proba(dev.loc[te, fs])[:, 1]
        part = dev.loc[te, ['time', 'symbol', 'side', 'label', 'roe']].copy()
        part['p'], part['take'] = p_te, p_te >= np.quantile(p_tr, 0.8)
        preds.append(part)
        aucs.append(roc_auc_score(part['label'], p_te))
    s = scores(pd.concat(preds))
    print(f"top {n:2d}: AUC {s['auc']:.4f} | last fold {aucs[-1]:.4f} | precision {s['precision']:.3f} | "
          f"roe {s['roe_taken']*100:+.2f} %")
    trial_log.log('top_features', {'model': 'lightgbm', 'dataset': DATASET, 'n_features': n, 'top': 0.2},
                  {'auc_oof': s['auc'], 'auc_last_fold': aucs[-1], 'win_taken': s['win_taken'],
                   'roe_taken': s['roe_taken'], 'base_win_oof': s['base_win'], 'base_roe_oof': s['base_roe']})
