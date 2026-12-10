"""
Data + logic for one candle window (no plotting here).

Same data, entry and exits as the ML dataset (features_1h.py -> data/ml_1h_13_48_200.parquet):
    1h candles (raw_data/, 3 years), signal at the 1h close, entry at the next 1h open
    momentum = EMA order (fast > mid > 200 = BULL, 200 > mid > fast = BEAR) + middle EMA not flat
               (moved >= 0.25 ATR over 8 candles) + fast EMA slope >= slope_min ATR(1h) per candle in the trend direction
    BULL -> LONG, BEAR -> SHORT, NONE -> no entry
    strong=True: also needs a strong, stretched trend (features_1h.strong_trend), otherwise no entry
    exits in ATR(1h) at the signal candle (stop_loss.py)

    win = build_window('BTCUSDT', '2024-12-05 00:00', candles=30)           # the 30 candles from START
    win = build_window('BTCUSDT', '2024-12-05 00:00', candles=(30, 60))     # candles 30..59 after START
    win.w        -> the window candles (1h rows)
    win.table    -> per-candle rule check
    win.trades   -> trades whose entry signal is inside the window (stop-loss rules applied)
    win.skipped  -> signals skipped because a trade was open (only when overlap=False)
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from stop_loss import simulate_trades, STOP_LOSS, TRAIL_STEP, TAKE_PROFIT, TRAIL_GAP, MAX_BARS, LEVERAGE
from zone_create import VOL_AVG_BARS
from features_1h import candles, entry_signal, strong_trend, SLOPE_MIN

ROOT = Path(__file__).resolve().parent.parent
_cache: dict[str, tuple[float, pd.DataFrame]] = {}


def load(symbol: str) -> pd.DataFrame:
    """1h candles (features_1h.candles), cached; re-read when raw_data/<symbol>_1h.csv changes."""
    mtime = (ROOT / 'raw_data' / f'{symbol}_1h.csv').stat().st_mtime
    if symbol not in _cache or _cache[symbol][0] != mtime:
        _cache[symbol] = (mtime, candles(symbol))
    return _cache[symbol][1]


@dataclass
class Window:
    symbol: str
    df: pd.DataFrame          # all 1h candles of the symbol (+ column 'entry')
    start: int                # row of the first window candle in df
    candles: int
    leverage: float
    overlap: bool
    ema_set: str              # '9_21_200' or '13_48_200'
    cols: dict                # rule-table column names for this EMA set
    w: pd.DataFrame           # window candles
    vol_avg: pd.Series        # 20-candle average volume (previous candles)
    table: pd.DataFrame       # per-candle rule check
    trades: pd.DataFrame      # trades started in the window
    skipped: pd.DataFrame     # signals skipped while a trade was open
    slope_min: float = SLOPE_MIN   # fast EMA slope minimum used for the momentum
    strong: bool = False           # True: only signals that pass the strong-trend filter (features_1h.strong_trend)

    @property
    def end(self) -> int:
        return self.start + self.candles - 1


EMA_SETS = {'9_21_200': (9, 21, 200), '13_48_200': (13, 48, 200)}


def rule_columns(ema_set: str) -> dict:
    f, m, sl = EMA_SETS[ema_set]
    return {'bull': f'EMA {f}>{m}>{sl}', 'bear': f'EMA {sl}>{m}>{f}', 'slope': f'EMA{m} slope',
            'flat': f'EMA{m} not flat', 'fslope': f'EMA{f} slope', 'fslope_ok': f'EMA{f} slope ok',
            'strong': 'STRONG TREND'}


def rule_table(w: pd.DataFrame, ema_set: str, slope_min: float = SLOPE_MIN, strong_ok=None) -> pd.DataFrame:
    """strong_ok: per-candle strong-trend check for the momentum side (None = filter off, column not shown)."""
    f, m, _ = EMA_SETS[ema_set]
    c = rule_columns(ema_set)
    order = w[f'momentum_{ema_set}']          # EMA order + not flat only
    fslope = w[f'ema{f}_slope']
    t = pd.DataFrame({
        'time':       w['open_time'].dt.strftime('%m-%d %H:%M'),
        'open': w['open'], 'high': w['high'], 'low': w['low'], 'close': w['close'],
        c['bull']:    w[f'bull_{ema_set}'] == 1,
        c['bear']:    w[f'bear_{ema_set}'] == 1,
        c['slope']:   w[f'ema{m}_slope'].round(2),
        c['flat']:    w[f'ema{m}_flat'] == 0,
        c['fslope']:  fslope.round(2),
        c['fslope_ok']: (order != 0) & (order * fslope >= slope_min),
        c['strong']:  strong_ok if strong_ok is not None else False,
        'MOMENTUM':   order.where(order * fslope >= slope_min, 0).fillna(0).map({1: 'BULL', -1: 'BEAR', 0: 'NONE'}),   # final momentum (incl. the fast EMA slope)
        'ENTRY':      w['entry'].map({1: 'LONG', -1: 'SHORT', 0: '-'}),
    }).reset_index(drop=True)
    return t if strong_ok is not None else t.drop(columns=c['strong'])


def build_window(symbol: str, start_time, candles: int = 30, leverage: float = LEVERAGE,
                 overlap: bool = True, ema_set: str = '13_48_200', stop_loss: float = STOP_LOSS,
                 trail_step: float = TRAIL_STEP, take_profit: float = TAKE_PROFIT,
                 trail_gap=TRAIL_GAP, slope_min: float = SLOPE_MIN, max_bars=MAX_BARS, strong: bool = False) -> Window:
    """candles = 30        -> the 30 candles starting at start_time
       candles = (30, 60)  -> candle 30 up to (not incl.) candle 60, counted from start_time (candle 0)
       slope_min: momentum needs the fast EMA slope >= this (ATR(1h) per candle) in the trend direction, > 0
       stop_loss / trail_step / take_profit / trail_gap: ATR multiples (ATR(1h) at the signal candle)
       max_bars: time limit in 1h candles (288 = 12 days)
       strong: True = only momentum signals in a strong, stretched trend (features_1h.strong_trend)"""
    if not slope_min > 0:
        raise ValueError(f'SLOPE_MIN must be > 0 (got {slope_min}): a flat or opposite fast EMA is no momentum')
    df = load(symbol)
    momentum = entry_signal(df, ema_set, slope_min)
    df = df.assign(entry=entry_signal(df, ema_set, slope_min, strong))
    start = int(df['open_time'].searchsorted(pd.Timestamp(start_time, tz='UTC')))
    if isinstance(candles, (tuple, list)):
        a, b = candles
        if not 0 <= a < b:
            raise ValueError(f'CANDLES range {candles}: need 0 <= start < end')
        start, candles = start + a, b - a
    w = df.iloc[start:start + candles].copy()
    candles = len(w)
    vol_avg = df['volume'].rolling(VOL_AVG_BARS).mean().shift(1).iloc[start:start + candles]
    strong_ok = strong_trend(df, momentum)[start:start + candles] if strong else None
    table = rule_table(w, ema_set, slope_min, strong_ok)

    # simulate from the window start; a trade may run past the window
    trades = simulate_trades(df.iloc[start:].reset_index(drop=True), signal_col='entry', atr_col='atr',
                             leverage=leverage, keep_path=True,
                             stop_loss=stop_loss, trail_step=trail_step, take_profit=take_profit, trail_gap=trail_gap,
                             max_bars=max_bars, last_signal=candles - 1, overlap=overlap)
    if not trades.empty:
        trades = trades[trades['signal_idx'] < candles].reset_index(drop=True)

    # candle state: LONG / SHORT (trade opened) / SKIPPED (signal while in a trade) / NO ENTRY (no momentum)
    has_signal = (table['ENTRY'] != '-').to_numpy()
    taken = np.zeros(candles, dtype=bool)
    if not trades.empty:
        taken[trades['signal_idx'].astype(int).to_numpy()] = True
    state = np.full(candles, 'NO ENTRY', dtype=object)
    state[has_signal & ~taken] = 'SKIPPED'
    state[taken] = table['ENTRY'].to_numpy()[taken]
    table['STATE'] = state

    skipped = w[has_signal & ~taken]
    return Window(symbol, df, start, candles, leverage, overlap, ema_set, rule_columns(ema_set), w, vol_avg, table, trades, skipped, slope_min, strong)
