"""Unseen-data check of the rule search (r1_rule_search.py): the same 1h rules on the years BEFORE our data
(Binance start -> 2023-11-21). r1 picked 1h momentum on 2023-11 -> 2026-05; these years were never used.

Downloads 1h candles into raw_data_old/ (the current raw_data/ and datasets are not touched), then runs the same
rules, exits and pass test as r1 (profit factor > 1, ROE above random, >= 4 of 5 coins profitable; here per half too).

Run from the repo root:   python analysis/rule_report/r2_old_history.py
!! Logs new rows in results/trials.csv every time it runs (each run is a trial)."""
import sys; sys.path[:0] = ['.']
from datetime import date
from pathlib import Path
import numpy as np, pandas as pd
import trial_log
from download_data import download
from ema_create import add_emas, _atr
from stop_loss import simulate_trades

SYMBOLS = ['BNBUSDT', 'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT']
END = date(2023, 11, 21)                                 # our data starts here
START = {'BTCUSDT': date(2017, 8, 1), 'ETHUSDT': date(2017, 8, 1), 'BNBUSDT': date(2017, 11, 1),   # Binance listing months
         'XRPUSDT': date(2018, 5, 1), 'SOLUSDT': date(2020, 8, 1)}
SLOPE_MIN = 0.05
RULES = ['momentum_9_21_200', 'momentum_13_48_200', 'breakout_20', 'breakout_55']
OLD = Path('raw_data_old')
OLD.mkdir(exist_ok=True)


def load(symbol):
    path = OLD / f'{symbol}_1h.csv'
    if not path.exists():
        download(symbol, '1h', START[symbol], END).to_csv(path, index=False)
    df = pd.read_csv(path, usecols=['open_time', 'open', 'high', 'low', 'close'])
    df['open_time'] = pd.to_datetime(df['open_time'], utc=True, format='ISO8601')
    df = df[df['open_time'] < pd.Timestamp(END, tz='UTC')].drop_duplicates('open_time').reset_index(drop=True)
    df['atr'] = _atr(df)
    df = add_emas(df)
    return df.rename(columns={'open': 'open_5m', 'high': 'high_5m', 'low': 'low_5m', 'close': 'close_5m'})


def signal(df, rule):                                    # same as r1_rule_search.signal
    if rule.startswith('momentum'):
        name = rule.split('_', 1)[1]
        fast = {'9_21_200': 9, '13_48_200': 13}[name]
        m = df[f'momentum_{name}'].fillna(0).to_numpy()
        return np.where(m * df[f'ema{fast}_slope'].to_numpy() >= SLOPE_MIN, m, 0)
    n = int(rule.split('_')[1])
    hh = df['high_5m'].rolling(n).max().shift(1)
    ll = df['low_5m'].rolling(n).min().shift(1)
    return np.select([df['close_5m'] > hh, df['close_5m'] < ll], [1, -1], 0)


def trades(df, sig, symbol, rule):
    tr = simulate_trades(df.assign(sig=sig), 'sig', atr_col='atr', overlap=True)
    tr = tr[tr['exit_reason'] != 'open_eod']
    tr['signal_time'] = pd.to_datetime(tr['signal_time'], utc=True)
    return tr.assign(symbol=symbol, rule=rule)[['symbol', 'rule', 'side', 'signal_time', 'roe']]


parts = []
for s in SYMBOLS:
    df = load(s)
    print(f'{s}: {df["open_time"].min():%Y-%m-%d} -> {df["open_time"].max():%Y-%m-%d}, {len(df):,} candles', flush=True)
    for rule in RULES:
        parts.append(trades(df, signal(df, rule), s, rule))
    parts.append(trades(df, np.ones(len(df)), s, 'random'))
    parts.append(trades(df, -np.ones(len(df)), s, 'random'))
tr = pd.concat(parts, ignore_index=True)
t0, t1 = tr['signal_time'].min(), tr['signal_time'].max()
mid = t0 + (t1 - t0) / 2
tr['half'] = np.where(tr['signal_time'] < mid, 1, 2)
tr.to_parquet('analysis/rule_report/r2_trades.parquet', index=False)


def pf(r):
    return r[r > 0].sum() / -r[r <= 0].sum()


rows = []
base = tr[tr['rule'] == 'random']
for rule, g in tr.groupby('rule', sort=False):
    row = {'rule': rule, 'trades': len(g), 'win %': 100 * (g['roe'] > 0).mean(), 'roe %': 100 * g['roe'].mean(),
           'base %': 100 * base['roe'].mean(), 'pf': pf(g['roe'])}
    for h in (1, 2):
        row[f'roe % h{h}'] = 100 * g[g['half'] == h]['roe'].mean()
        row[f'base % h{h}'] = 100 * base[base['half'] == h]['roe'].mean()
        row[f'pf h{h}'] = pf(g[g['half'] == h]['roe'])
    row['coins +'] = int((g.groupby('symbol')['roe'].mean() > 0).sum())
    row['pass'] = (rule != 'random' and row['pf h1'] > 1 and row['pf h2'] > 1 and row['roe % h1'] > row['base % h1']
                   and row['roe % h2'] > row['base % h2'] and row['coins +'] >= 4)
    rows.append(row)
res = pd.DataFrame(rows)

pd.set_option('display.width', 220)
print(f'\n1h, unseen years: {t0:%Y-%m-%d} -> {mid:%Y-%m-%d} -> {t1:%Y-%m-%d}\n')
print(res.round(2).to_string(index=False))
print('\nROE % per trade by year:')
print(tr.pivot_table(index='rule', columns=tr['signal_time'].dt.year, values='roe', aggfunc='mean').mul(100).round(2).to_string())
print('\nROE % per trade by coin:')
print(tr.pivot_table(index='rule', columns='symbol', values='roe', aggfunc='mean').mul(100).round(2).to_string())

for _, r in res.iterrows():
    trial_log.log('rule_old_history', {'tf': '1h', 'rule': r['rule'], 'period': f'listing -> {END}', 'slope_min': SLOPE_MIN},
                  {'trades': r['trades'], 'win_rate': r['win %'] / 100, 'pf': r['pf'], 'roe_h1': r['roe % h1'] / 100,
                   'roe_h2': r['roe % h2'] / 100, 'coins_positive': r['coins +'], 'pass': r['pass']})
