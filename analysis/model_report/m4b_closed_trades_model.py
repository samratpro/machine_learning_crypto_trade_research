"""Walk-forward models on v3 + closed-trade outcomes (train_utils.add_closed_trades).

Run from the repo root (dev only, the holdout is never loaded):
    python analysis/model_report/m4b_closed_trades_model.py
!! Logs new rows in results/trials.csv every time it runs (each run is a trial).
Results: docs/model_analysis.md"""
import sys; sys.path[:0] = ['.', 'train']
import numpy as np, pandas as pd
import importlib, train_utils; importlib.reload(train_utils)
from train_utils import load_data, add_closed_trades, train_model, summarize, save_results
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier

DATASET = 'data/ml_13_48_200_v3.parquet'
dev, raw = load_data(DATASET)
dev, closed = add_closed_trades(dev)
MODELS = {
    'logistic': make_pipeline(SimpleImputer(strategy='median'),
                              QuantileTransformer(n_quantiles=200, output_distribution='normal', subsample=200_000, random_state=0),
                              LogisticRegression(C=0.01, max_iter=1000)),
    'random_forest': RandomForestClassifier(n_estimators=100, min_samples_leaf=5000, max_features=0.3, max_samples=0.3,
                                            n_jobs=-1, random_state=0),
    'lightgbm': LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=4, min_child_samples=10000,
                               subsample=0.5, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10,
                               importance_type='gain', verbose=-1, random_state=0),
}
for name, model in MODELS.items():
    feats = raw + closed
    print(f'=== {name} | v3 + closed trades ({len(feats)} features)')
    pred, folds = train_model(model, dev, feats, 0.2)
    m = summarize(pred, folds, 0.2)
    print(f"  AUC {m['auc']:.4f} | last fold {m['auc_last_fold']:.4f} | folds {m['fold_aucs']} | train {m['train_auc']:.4f} | "
          f"picks win {m['win_taken']:.3f} roe {m['roe_taken']*100:+.2f} % pf {m['pf_taken']:.3f}")
    f = save_results(name, model, dev, feats, pred, folds, m, f'{DATASET} + closed trades')
    print('  top features:', pd.read_csv(f / 'importance.csv')['feature'].head(8).tolist() if (f / 'importance.csv').exists() else '')
