"""Rule search: step 1 of "rules -> features -> model". Find an entry with a real edge BEFORE any ML.

Rules (fixed before looking at the results):
  - momentum_<set>  : today's EMA momentum rule (ema_create.add_emas + fast slope >= 0.05 ATR), on 15m / 1h / 4h candles
  - breakout_<N>    : close above the highest high of the last N candles -> long, below the lowest low -> short (1h / 4h)
  - random          : every candle, long and short (the base to beat)
Each rule runs on that timeframe's own candles: signal at the candle close, entry at the next open,
exits as in stop_loss.py but in THAT timeframe's ATR (stop 5, trail 5 / 5, TP 25), time limit 288 candles,
fee 0.055 % per side, leverage 5, every signal candle trades (overlap).

Dev period only (signal and exit before the holdout), split in two halves by time.
A rule PASSES if: profit factor > 1 in both halves, ROE above the random base in both halves, and >= 4 of 5 coins profitable.

Run from the repo root:   python analysis/rule_report/r1_rule_search.py
!! Logs new rows in results/trials.csv every time it runs (each run is a trial)."""
import sys; sys.path[:0] = ['.']
import numpy as np, pandas as pd
import trial_log
from ema_create import add_emas, _atr
from stop_loss import simulate_trades
from features import HOLDOUT_START

SYMBOLS = ['BNBUSDT', 'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT']
SLOPE_MIN = 0.05
RULES = {'15m': ['momentum_9_21_200', 'momentum_13_48_200'],
         '1h': ['momentum_9_21_200', 'momentum_13_48_200', 'breakout_20', 'breakout_55'],
         '4h': ['momentum_9_21_200', 'momentum_13_48_200', 'breakout_20', 'breakout_55']}


def load(symbol, tf):
    df = pd.read_csv(f'raw_data/{symbol}_{tf}.csv', usecols=['open_time', 'open', 'high', 'low', 'close'])
    df['open_time'] = pd.to_datetime(df['open_time'], utc=True)
    df['atr'] = _atr(df)
    df = add_emas(df)
    return df.rename(columns={'open': 'open_5m', 'high': 'high_5m', 'low': 'low_5m', 'close': 'close_5m'})


def signal(df, rule):
    if rule.startswith('momentum'):
        name = rule.split('_', 1)[1]
        fast = {'9_21_200': 9, '13_48_200': 13}[name]
        m = df[f'momentum_{name}'].fillna(0).to_numpy()
        return np.where(m * df[f'ema{fast}_slope'].to_numpy() >= SLOPE_MIN, m, 0)
    n = int(rule.split('_')[1])
    hh = df['high_5m'].rolling(n).max().shift(1)
    ll = df['low_5m'].rolling(n).min().shift(1)
    return np.select([df['close_5m'] > hh, df['close_5m'] < ll], [1, -1], 0)


def trades(df, sig, symbol, tf, rule):
    df = df.assign(sig=sig)
    tr = simulate_trades(df, 'sig', atr_col='atr', overlap=True)          # stop_loss.py defaults
    tr['signal_time'] = pd.to_datetime(tr['signal_time'], utc=True)
    tr = tr[(tr['exit_reason'] != 'open_eod') & (pd.to_datetime(tr['exit_time'], utc=True) < HOLDOUT_START)]
    return tr.assign(symbol=symbol, tf=tf, rule=rule)[['symbol', 'tf', 'rule', 'side', 'signal_time', 'roe']]


parts = []
for s in SYMBOLS:
    for tf, rules in RULES.items():
        df = load(s, tf)
        for rule in rules:
            parts.append(trades(df, signal(df, rule), s, tf, rule))
        n = len(df)
        parts.append(trades(df, np.ones(n), s, tf, 'random'))
        parts.append(trades(df, -np.ones(n), s, tf, 'random'))
    print(f'{s} done', flush=True)

tr = pd.concat(parts, ignore_index=True)
t0, t1 = tr['signal_time'].min(), tr['signal_time'].max()
mid = t0 + (t1 - t0) / 2
tr['half'] = np.where(tr['signal_time'] < mid, 1, 2)
tr.to_parquet('analysis/rule_report/r1_trades.parquet', index=False)


def pf(r):
    return r[r > 0].sum() / -r[r <= 0].sum()


rows = []
for (tf, rule), g in tr.groupby(['tf', 'rule'], sort=False):
    base = tr[(tr['tf'] == tf) & (tr['rule'] == 'random')]
    row = {'tf': tf, 'rule': rule, 'trades': len(g), 'win %': 100 * (g['roe'] > 0).mean(), 'pf': pf(g['roe'])}
    for h in (1, 2):
        gh, bh = g[g['half'] == h]['roe'], base[base['half'] == h]['roe']
        row[f'roe % h{h}'] = 100 * gh.mean()
        row[f'base % h{h}'] = 100 * bh.mean()
        row[f'pf h{h}'] = pf(gh)
    row['coins +'] = int((g.groupby('symbol')['roe'].mean() > 0).sum())
    row['pass'] = (rule != 'random' and row['pf h1'] > 1 and row['pf h2'] > 1 and row['roe % h1'] > row['base % h1']
                   and row['roe % h2'] > row['base % h2'] and row['coins +'] >= 4)
    rows.append(row)
res = pd.DataFrame(rows)

pd.set_option('display.width', 220)
print(f'\nhalves: {t0:%Y-%m-%d} -> {mid:%Y-%m-%d} -> {t1:%Y-%m-%d}\n')
print(res.round(2).to_string(index=False))
print('\nROE % per trade by coin:')
print(tr.pivot_table(index=['tf', 'rule'], columns='symbol', values='roe', aggfunc='mean').mul(100).round(2).to_string())

for _, r in res.iterrows():
    trial_log.log('rule_search', {'tf': r['tf'], 'rule': r['rule'], 'slope_min': SLOPE_MIN, 'exits': 'stop 5 / trail 5 / tp 25 ATR of tf, 288 candles'},
                  {'trades': r['trades'], 'win_rate': r['win %'] / 100, 'pf': r['pf'], 'roe_h1': r['roe % h1'] / 100,
                   'roe_h2': r['roe % h2'] / 100, 'coins_positive': r['coins +'], 'pass': r['pass']})
