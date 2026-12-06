"""
Simple helpers for model_train.ipynb.

    dev, features = load_data()                         # dev period only (holdout thrown away)
    pred, folds = train_model(model, dev, features)      # walk-forward: train on the past, test on the next block
    metrics = summarize(pred, folds)                     # headline numbers
    folder = save_results('lightgbm', model, dev, features, pred, folds, metrics)   # files in train/results/
"""
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

import features as F
import trial_log

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / 'results'

# columns left out (docs/feature_analysis.md section 6): almost always the same value, or a copy of another column
DROP = ['zones_near_behind', 'touch_mid', 'other_set_momentum',
        'ret_1', 'taker_5m', 'spread_fast_mid',
        'range_pos_15m', 'range_pos_1h', 'range_pos_4h', 'range_pos_1d']


def load_data(dataset='data/ml_13_48_200.parquet', drop=DROP):
    """One row per momentum entry. Only the dev period is returned: the holdout (last 6 months) is cut off here."""
    path = ROOT / dataset
    if not path.exists():                                   # build it once (a few minutes)
        F.build_dataset('ALL').to_parquet(path, index=False)
    dev, holdout = F.split_holdout(pd.read_parquet(path))
    del holdout

    # on BTC rows the btc_* columns are a copy of BTC's own returns -> they would tell the model "this is BTC"
    btc = dev['symbol'] == 'BTCUSDT'
    dev.loc[btc, ['btc_ret_12', 'btc_ret_48', 'btc_momentum']] = np.nan

    features = [c for c in dev.columns if c not in F._META and c not in drop]
    return dev, features


def train_model(model, dev, features, top=0.2):
    """Walk-forward test with features.walk_forward (5 time-ordered folds, 24 h gap between train and test).
    Each fold: fit a fresh copy of the model on the training block, predict the test block.
    take = the top 20 % of predictions; the cut-off comes from the TRAINING predictions (no peeking at the test block)."""
    X, y = dev[features], dev['label']
    preds, folds = [], []
    for k, (train_idx, test_idx) in enumerate(F.walk_forward(dev), start=1):
        m = clone(model)
        m.fit(X.loc[train_idx], y.loc[train_idx])
        p_train = m.predict_proba(X.loc[train_idx])[:, 1]
        p_test = m.predict_proba(X.loc[test_idx])[:, 1]
        cutoff = np.quantile(p_train, 1 - top)

        part = dev.loc[test_idx, ['time', 'symbol', 'side', 'label', 'roe']].copy()
        part['fold'] = k
        part['p'] = p_test
        part['take'] = p_test >= cutoff
        preds.append(part)

        row = {'fold': k, 'test_from': part['time'].min(), 'test_to': part['time'].max(),
               'train_auc': roc_auc_score(y.loc[train_idx], p_train), **scores(part)}
        folds.append(row)
        print(f"  fold {k}: test AUC {row['auc']:.4f} (train {row['train_auc']:.4f}) | "
              f"taken {row['take_%']:.0%}: win {row['win_taken']:.3f}, roe {row['roe_taken']:+.4f} | "
              f"all: win {row['base_win']:.3f}, roe {row['base_roe']:+.4f}")
    return pd.concat(preds), pd.DataFrame(folds)


def scores(part):
    """Numbers for a block of predictions: AUC, taking every entry vs taking only the model's picks."""
    taken = part[part['take']]
    gain, loss = taken['roe'][taken['roe'] > 0].sum(), taken['roe'][taken['roe'] <= 0].sum()
    return {'entries': len(part),
            'auc': roc_auc_score(part['label'], part['p']) if part['label'].nunique() == 2 else np.nan,
            'base_win': part['label'].mean(), 'base_roe': part['roe'].mean(),
            'take_%': part['take'].mean(), 'win_taken': taken['label'].mean(), 'roe_taken': taken['roe'].mean(),
            'pf_taken': gain / -loss if loss < 0 else np.nan}


def summarize(pred, folds):
    """Headline: all out-of-fold predictions together + the AUC of every fold."""
    out = scores(pred)
    out['auc_last_fold'] = folds['auc'].iloc[-1]
    out['fold_aucs'] = [round(a, 4) for a in folds['auc']]
    out['train_auc'] = folds['train_auc'].mean()
    return out


def by_coin_year(pred):
    """The same numbers per coin and per year (docs/guide.md: never trust only the pooled result)."""
    rows = []
    for name, col in (('coin', pred['symbol']), ('year', pred['time'].dt.year)):
        for value, part in pred.groupby(col):
            rows.append({'by': name, 'group': value, **scores(part)})
    return pd.DataFrame(rows)


def importance(model, features):
    est = model[-1] if hasattr(model, 'steps') else model          # last step of a pipeline
    if hasattr(est, 'feature_importances_'):
        values = est.feature_importances_
    elif hasattr(est, 'coef_'):
        values = np.abs(est.coef_[0])
    else:
        return None
    return pd.DataFrame({'feature': features, 'importance': values / values.sum()}).sort_values('importance', ascending=False)


def save_results(name, model, dev, features, pred, folds, metrics):
    """Writes train/results/<date_time>_<name>/ and adds one row to train/results/comparison.csv
    and to results/trials.csv (the trial log). The saved model is re-fitted on all dev data."""
    folder = RESULTS / f"{datetime.now():%Y-%m-%d_%H%M%S}_{name}"
    folder.mkdir(parents=True)

    final = clone(model).fit(dev[features], dev['label'])
    joblib.dump(final, folder / 'model.pkl')

    settings = ' '.join(str(model).split())                     # model settings on one line
    info = {'model': name, 'settings': settings, 'features': features, **metrics}
    (folder / 'metrics.json').write_text(json.dumps(info, indent=2, default=str), encoding='utf8')
    folds.to_csv(folder / 'folds.csv', index=False)
    by_coin_year(pred).to_csv(folder / 'by_coin_year.csv', index=False)
    pred.to_parquet(folder / 'predictions.parquet', index=False)
    imp = importance(final, features)
    if imp is not None:
        imp.to_csv(folder / 'importance.csv', index=False)

    row = {'run': folder.name, 'model': name, 'features': len(features),
           **{k: v for k, v in metrics.items() if k != 'fold_aucs'}, 'fold_aucs': str(metrics['fold_aucs'])}
    table = RESULTS / 'comparison.csv'
    old = pd.read_csv(table) if table.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(table, index=False)

    trial_log.log('model', {'model': name, 'settings': settings, 'n_features': len(features)},
                  {'auc_oof': metrics['auc'], 'auc_last_fold': metrics['auc_last_fold'],
                   'win_taken': metrics['win_taken'], 'roe_taken': metrics['roe_taken'],
                   'base_win_oof': metrics['base_win'], 'base_roe_oof': metrics['base_roe']})
    print(f'  saved -> train/results/{folder.name}/')
    return folder
