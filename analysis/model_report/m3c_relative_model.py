"""Step 9, part 3: walk-forward models on raw + relative (past 7 days) features and on relative only.

Run from the repo root (dev only, the holdout is never loaded):
    python analysis/model_report/m3c_relative_model.py
!! Logs new rows in results/trials.csv every time it runs (each run is a trial).
Results: docs/model_analysis.md"""
import sys; sys.path[:0] = ['.', 'train']
import importlib, train_utils; importlib.reload(train_utils)
from train_utils import load_data, add_relative, train_model, summarize, save_results
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier

DATASET = 'data/ml_13_48_200_v3.parquet'
MODELS = {
    'logistic': make_pipeline(SimpleImputer(strategy='median'),
                              QuantileTransformer(n_quantiles=200, output_distribution='normal', subsample=200_000, random_state=0),
                              LogisticRegression(C=0.01, max_iter=1000)),
    'lightgbm': LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=4, min_child_samples=10000,
                               subsample=0.5, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10,
                               importance_type='gain', verbose=-1, random_state=0),
}
dev, raw = load_data(DATASET)
dev, both = add_relative(dev, raw, '7D')
rel = [c for c in both if c.endswith('_wk')]
for setup, feats in (('raw + relative 7D', both), ('relative 7D only', rel)):
    for name, model in MODELS.items():
        print(f'=== {name} | {setup} ({len(feats)} features)')
        pred, folds = train_model(model, dev, feats, 0.2)
        m = summarize(pred, folds, 0.2)
        print(f"  AUC {m['auc']:.4f} | last fold {m['auc_last_fold']:.4f} | train {m['train_auc']:.4f} | picks win {m['win_taken']:.3f} roe {m['roe_taken']*100:+.2f} %")
        save_results(name, model, dev, feats, pred, folds, m, f'{DATASET} + {setup}')
