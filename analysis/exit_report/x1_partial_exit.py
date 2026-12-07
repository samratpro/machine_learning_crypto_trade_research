"""Exit test: take half the position early, then move the stop to break-even + fees.
Idea from the Trade_App 5min study: most of its win rate came from an early half sale + a stop moved into profit.

Same entries as training (13_48_200 momentum, SLOPE_MIN 0.05, every signal candle, dev period only).
Same exits as stop_loss.py (stop 5, trail 5 / 5, TP 25 ATR, 24 h limit, fee 0.055 % per side, leverage 5),
plus: once price reaches +HALF_AT x ATR, half the position is sold there and the stop for the rest moves to
entry + round-trip fee (so the trade can no longer lose). The new stop is used from the next candle on.

Run from the repo root:   python analysis/exit_report/x1_partial_exit.py
!! Logs new rows in results/trials.csv every time it runs (each run is a trial)."""
import sys; sys.path[:0] = ['.']
import numpy as np, pandas as pd
import trial_log
from features import HOLDOUT_START
from zone_create import entry_signal, FAST_SLOPE_MIN
from stop_loss import STOP_LOSS, TRAIL_STEP, TAKE_PROFIT, MAX_BARS, LEVERAGE, FEE_RATE

SYMBOLS = ['BNBUSDT', 'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT']
HALF_AT = [None, 1, 2, 3, 5]          # None = today's exit (no half sale)


def run_trade(o, h, l, c, e, side, a, half_at):
    """One trade from bar e. Returns (exit bar, price return of the whole position, reason) or None if still open."""
    n, entry = len(o), o[e]
    stop, tp = entry - side * STOP_LOSS * a, entry + side * TAKE_PROFIT * a
    half_px = None if half_at is None else entry + side * half_at * a
    lock = entry * (1 + side * 2 * FEE_RATE)            # break-even after the round-trip fee
    sold = None                                         # price of the first half, once sold
    trailing = False
    end = min(n, e + MAX_BARS)

    def result(j, px, reason):
        r = side * (px / entry - 1)
        if sold is not None:
            r = 0.5 * side * (sold / entry - 1) + 0.5 * r
        return j, r, reason

    for j in range(e, end):
        if (l[j] <= stop) if side == 1 else (h[j] >= stop):                       # 1. stop
            px = ((min if side == 1 else max)(o[j], stop)) if j > e else stop
            return result(j, px, 'trail' if trailing else ('lock' if sold is not None else 'stop'))
        new_sale = False
        if sold is None and half_px is not None and ((h[j] >= half_px) if side == 1 else (l[j] <= half_px)):
            sold = ((max if side == 1 else min)(o[j], half_px)) if j > e else half_px   # 2. sell half
            new_sale = True
        if (h[j] >= tp) if side == 1 else (l[j] <= tp):                             # 3. take profit
            px = ((max if side == 1 else min)(o[j], tp)) if j > e else tp
            return result(j, px, 'take_profit')
        best = h[j] if side == 1 else l[j]                                          # 4. move the stop
        if side * (best - entry) >= TRAIL_STEP * a * (1 - 1e-9):
            trail = best - side * TRAIL_STEP * a
            stop = max(stop, trail) if side == 1 else min(stop, trail)
            trailing = True
        if new_sale:
            stop = max(stop, lock) if side == 1 else min(stop, lock)
    if end < n:
        return result(end - 1, c[end - 1], 'time')
    return None


rows = []
for s in SYMBOLS:
    df = pd.read_parquet(f'data/{s}_master.parquet')
    sig = entry_signal(df, '13_48_200', FAST_SLOPE_MIN)
    o, h, l, c = (df[k].to_numpy('float64') for k in ('open_5m', 'high_5m', 'low_5m', 'close_5m'))
    atr, t = df['atr_5m'].to_numpy('float64'), df['open_time']
    idx = np.flatnonzero((sig != 0) & (atr > 0) & (t < HOLDOUT_START).to_numpy())
    idx = idx[idx < len(df) - 1]
    for half_at in HALF_AT:
        for i in idx:
            out = run_trade(o, h, l, c, i + 1, int(sig[i]), atr[i], half_at)
            if out is None:
                continue
            j, r, reason = out
            if t.iat[j] >= HOLDOUT_START:                 # same as split_holdout: the trade must end before it
                continue
            rows.append((s, t.iat[i], int(sig[i]), half_at, r * LEVERAGE - 2 * FEE_RATE * LEVERAGE, reason))
    print(f'{s} done', flush=True)

tr = pd.DataFrame(rows, columns=['symbol', 'time', 'side', 'half_at', 'roe', 'reason'])
tr['half_at'] = tr['half_at'].fillna(0)                   # 0 = no half sale
tr.to_parquet('analysis/exit_report/x1_trades.parquet', index=False)


def stats(g):
    r = g['roe']
    return pd.Series({'trades': len(r), 'win %': 100 * (r > 0).mean(), 'roe %': 100 * r.mean(),
                      'avg win %': 100 * r[r > 0].mean(), 'avg loss %': 100 * r[r <= 0].mean(),
                      'pf': r[r > 0].sum() / -r[r <= 0].sum()})


pd.set_option('display.width', 200)
print('\n== all coins, dev period (half_at 0 = today\'s exit) ==')
summary = tr.groupby('half_at').apply(stats)
print(summary.round(2).to_string())
print('\n== ROE % per trade, by year ==')
print(tr.pivot_table(index='half_at', columns=tr['time'].dt.year, values='roe', aggfunc='mean').mul(100).round(2).to_string())
print('\n== ROE % per trade, by coin ==')
print(tr.pivot_table(index='half_at', columns='symbol', values='roe', aggfunc='mean').mul(100).round(2).to_string())
print('\n== exit reasons (share of trades) ==')
print(pd.crosstab(tr['half_at'], tr['reason'], normalize='index').mul(100).round(1).to_string())

for half_at, row in summary.iterrows():
    trial_log.log('exit_test', {'exit': 'half sale + stop to break-even', 'half_at_atr': half_at,
                                'stop': STOP_LOSS, 'trail': TRAIL_STEP, 'tp': TAKE_PROFIT, 'max_bars': MAX_BARS},
                  {'trades': row['trades'], 'win_rate': row['win %'] / 100, 'avg_roe': row['roe %'] / 100,
                   'pf': row['pf']})
