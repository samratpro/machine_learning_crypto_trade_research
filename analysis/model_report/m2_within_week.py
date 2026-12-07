"""Does the model rank single trades or only good weeks / coins (saved v2 predictions)? Do feature combinations help (tree size)?

Run from the repo root (dev only, the holdout is never loaded):
    python analysis/model_report/m2_within_week.py
!! Logs new rows in results/trials.csv every time it runs (each run is a trial).
Results: docs/model_analysis.md"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

def within(p, keys):
    """AUC inside each group (same coin / same week ...), averaged with group size as weight."""
    aucs, ns = [], []
    for _, g in p.groupby(keys):
        if g['label'].nunique() == 2 and len(g) >= 200:
            aucs.append(roc_auc_score(g['label'], g['p'])); ns.append(len(g))
    return np.average(aucs, weights=ns)

for run in ('141707_logistic', '141733_random_forest', '141750_lightgbm'):
    p = pd.read_parquet(f'train/results/2026-12-07_{run}/predictions.parquet')
    p['week'] = p['time'].dt.tz_localize(None).dt.to_period('W')
    p['day'] = p['time'].dt.floor('D')
    print(f"{run:22s} pooled {roc_auc_score(p['label'], p['p']):.4f} | same coin {within(p, 'symbol'):.4f} | "
          f"same side {within(p, 'side'):.4f} | same week {within(p, 'week'):.4f} | same coin+week {within(p, ['symbol', 'week']):.4f} | "
          f"same coin+day {within(p, ['symbol', 'day']):.4f}")
    # good-period picking: AUC of 'mean prediction of the week' vs 'win rate of the week'
    w = p.groupby('week').agg(p=('p', 'mean'), win=('label', 'mean'))
    print(f"{'':22s} weekly: corr(mean p, win rate) = {w['p'].corr(w['win'], method='spearman'):+.3f} over {len(w)} weeks")

# ---- interactions: same LightGBM, only the tree size changes. 2 leaves = one feature per tree = no interactions
import sys; sys.path[:0] = ['.', 'train']
from lightgbm import LGBMClassifier
import trial_log
from train_utils import load_data, train_model, summarize

dev, feats = load_data('data/ml_13_48_200_v2.parquet')
for leaves in (2, 4, 16):
    m = LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=leaves, min_child_samples=10000, subsample=0.5,
                       subsample_freq=1, colsample_bytree=0.6, reg_lambda=10, verbose=-1, random_state=0)
    print(f'--- num_leaves {leaves}')
    pred, folds = train_model(m, dev, feats, 0.2)
    s = summarize(pred, folds, 0.2)
    print(f"num_leaves {leaves}: AUC {s['auc']:.4f} | last fold {s['auc_last_fold']:.4f} | train {s['train_auc']:.4f} | "
          f"picks win {s['win_taken']:.3f} roe {s['roe_taken']*100:+.2f} %")
    trial_log.log('interaction_test', {'model': 'lightgbm', 'settings': f'num_leaves={leaves}, 150 trees, min_child 10000',
                                       'dataset': 'data/ml_13_48_200_v2.parquet', 'top': 0.2, 'n_features': len(feats)},
                  {'auc_oof': s['auc'], 'auc_last_fold': s['auc_last_fold'], 'win_taken': s['win_taken'],
                   'roe_taken': s['roe_taken'], 'base_win_oof': s['base_win'], 'base_roe_oof': s['base_roe']})
