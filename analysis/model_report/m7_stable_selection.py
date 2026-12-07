"""Fold-internal stable-feature selection: per training fold keep features whose AUC is on the same side of 0.5 in every half-year of THAT training data (and |AUC - 0.5| >= 0.01). Nothing from the test block is used.

Run from the repo root (dev only, the holdout is never loaded):
    python analysis/model_report/m7_stable_selection.py
!! Logs new rows in results/trials.csv every time it runs (each run is a trial).
Results: docs/model_analysis.md"""
import sys; sys.path[:0] = ['.', 'train']
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
import features as F, trial_log
from train_utils import load_data, add_closed_trades, scores

DATASET = 'data/ml_13_48_200_v3.parquet'
dev, raw = load_data(DATASET)
dev, closed = add_closed_trades(dev)
feats = raw + closed
half = dev['time'].dt.year.astype(str) + np.where(dev['time'].dt.month <= 6, 'H1', 'H2')

def stable_features(idx):
    keep = []
    d, h = dev.loc[idx], half.loc[idx]
    halves = [g for g in h.unique() if (h == g).sum() >= 20000]
    for c in feats:
        v = d[c].fillna(d[c].median())
        a = roc_auc_score(d['label'], v)
        if abs(a - .5) < .01:
            continue
        if all((roc_auc_score(d.loc[h == g, 'label'], v[h == g]) - .5) * (a - .5) > 0 for g in halves):
            keep.append(c)
    return keep

MODELS = {
    'logistic': make_pipeline(SimpleImputer(strategy='median'),
                              QuantileTransformer(n_quantiles=200, output_distribution='normal', subsample=200_000, random_state=0),
                              LogisticRegression(C=0.01, max_iter=1000)),
    'lightgbm': LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=4, min_child_samples=10000, subsample=0.5,
                               subsample_freq=1, colsample_bytree=0.6, reg_lambda=10, verbose=-1, random_state=0),
}
splits = list(F.walk_forward(dev))
chosen = [stable_features(tr) for tr, _ in splits]
for k, c in enumerate(chosen, 1):
    print(f'fold {k}: {len(c)} features:', c)
for name, model in MODELS.items():
    preds, aucs, tr_aucs = [], [], []
    for k, ((tr, te), fs) in enumerate(zip(splits, chosen), 1):
        m = clone(model).fit(dev.loc[tr, fs], dev.loc[tr, 'label'])
        p_tr, p_te = m.predict_proba(dev.loc[tr, fs])[:, 1], m.predict_proba(dev.loc[te, fs])[:, 1]
        part = dev.loc[te, ['time', 'symbol', 'side', 'label', 'roe']].copy()
        part['p'], part['take'] = p_te, p_te >= np.quantile(p_tr, 0.8)
        preds.append(part); aucs.append(roc_auc_score(part['label'], p_te)); tr_aucs.append(roc_auc_score(dev.loc[tr, 'label'], p_tr))
    pred = pd.concat(preds)
    s = scores(pred)
    print(f"{name}: AUC {s['auc']:.4f} | folds {np.round(aucs, 4).tolist()} | train {np.mean(tr_aucs):.4f} | "
          f"picks {s['take_%']:.0%} win {s['win_taken']:.3f} roe {s['roe_taken']*100:+.2f} % pf {s['pf_taken']:.3f}")
    trial_log.log('model', {'model': name, 'settings': f'fold-internal stable selection (same side every training half-year, |AUC-0.5|>=0.01); {model}',
                            'n_features': int(np.mean([len(c) for c in chosen])), 'dataset': f'{DATASET} + closed trades', 'top': 0.2},
                  {'auc_oof': s['auc'], 'auc_last_fold': aucs[-1], 'win_taken': s['win_taken'], 'roe_taken': s['roe_taken'],
                   'base_win_oof': s['base_win'], 'base_roe_oof': s['base_roe']})
