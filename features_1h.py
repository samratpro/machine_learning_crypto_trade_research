"""
ML dataset for the 1h momentum entry (plan: rules -> features -> model, docs/pending.md 2026-12-08).

    import features_1h as F1
    F1.check_no_lookahead()                          # True = no feature uses a later candle
    ds = F1.build_dataset()                          # one row per 1h momentum entry, all coins, raw_data/ (3 years)
    ds.to_parquet('data/ml_1h_13_48_200_3y.parquet', index=False)
    df = F1.candles('BTCUSDT')                       # same 1h candles for the analysis notebooks (chart, backtest)

Entry (picked by analysis/rule_report/r1_rule_search.py, confirmed on unseen years by r2_old_history.py):
  1h EMA 13/48/200 momentum + fast EMA slope >= 0.05 ATR(1h), signal at the 1h close, entry at the next open.
Label = 1 if ROE > 0 under stop_loss.simulate_trades on 1h candles, exits in ATR(1h): stop 5, trail 5 / 5, TP 25,
time limit 288 candles (12 days), fee 0.055 % per side, leverage 5, every signal candle trades.

Same feature rules as features.py: known at the signal close, ATR-scaled (no raw prices), side-relative
(positive = in favour of the trade). 4h and 1d candles are made from the 1h candles and reach a 1h row only
after they have closed. Data: raw_data/<SYM>_1h.csv only (download_data.py, 3 years: 2023-11-21 ->).
(raw_data_old/, listing -> 2023-11-20, is only for the unseen-years check r2_old_history.py; the first 1h dataset,
data/ml_1h_13_48_200.parquet, used both folders - runs train/results/2026-12-08_0241*.)
The output has the same meta columns as features.py, so train/train_utils.py works on it unchanged.
"""
import numpy as np
import pandas as pd

from ema_create import add_emas, _atr
from zone_create import add_zones
from stop_loss import simulate_trades
from features import _z, _run_age, _uniqueness, ROOT

SYMBOLS = ['BNBUSDT', 'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT']
SLOPE_MIN = 0.05
WEEK, MONTH = 168, 720                  # 1h candles
CONTEXT = {'4h': '4h', '1d': '1D'}      # timeframe -> resample rule
COLS = ['open_time', 'open', 'high', 'low', 'close', 'volume', 'trades', 'taker_buy_base']


def load_1h(symbol):
    """1h candles of raw_data/ (the 3 years downloaded by download_data.py)."""
    df = pd.read_csv(ROOT / 'raw_data' / f'{symbol}_1h.csv', usecols=COLS)
    df['open_time'] = pd.to_datetime(df['open_time'], utc=True, format='ISO8601')
    return df.drop_duplicates('open_time').sort_values('open_time').reset_index(drop=True)


def context(df1h, tf):
    """4h / 1d candles made from the 1h candles, keyed by the time they close."""
    g = df1h.set_index('open_time').resample(CONTEXT[tf], label='left', closed='left')
    x = pd.DataFrame({'open': g['open'].first(), 'high': g['high'].max(),
                      'low': g['low'].min(), 'close': g['close'].last()}).dropna().reset_index()
    x = add_emas(add_zones(x, tf))                       # add_zones adds atr, res / sup, ages, touches
    x['available_at'] = x['open_time'] + pd.Timedelta(CONTEXT[tf])
    keep = ['atr', 'ema200', 'ema48_slope', 'momentum_13_48_200', 'res', 'sup',
            'res_age', 'res_touches', 'sup_age', 'sup_touches',
            'res_hi', 'res_lo', 'sup_hi', 'sup_lo']              # zone bands: chart only
    return x[['available_at'] + keep].rename(columns={c: f'{c}_{tf}' for c in keep})


def prepare(df1h):
    """1h candles + ATR, EMAs and the closed 4h / 1d context."""
    df = add_emas(df1h.assign(atr=_atr(df1h)))
    df['close_at'] = df['open_time'] + pd.Timedelta('1h')
    for tf in CONTEXT:
        df = pd.merge_asof(df, context(df1h, tf), left_on='close_at', right_on='available_at',
                           direction='backward').drop(columns='available_at')
    return df


def candles(symbol):
    """1h candles for the analysis notebooks (window chart, sliding backtest): the same data, EMAs, ATR and
    closed 4h / 1d context as the ML dataset, plus 1h zone bands and the taker buy ratio for the chart."""
    df = prepare(load_1h(symbol))
    z = add_zones(df[['open', 'high', 'low', 'close']], '1h')
    for c in ('res_hi', 'res_lo', 'sup_hi', 'sup_lo'):
        df[f'{c}_1h'] = z[c]
    df['taker_buy_ratio'] = df['taker_buy_base'] / df['volume'].replace(0, np.nan)
    return df


def entry_signal(df, ema_set='13_48_200', slope_min=SLOPE_MIN, strong=False):
    """1 = long, -1 = short, 0 = none: EMA order + middle EMA not flat (momentum_<set>)
    + fast EMA slope >= slope_min ATR(1h) per candle in the trend direction.
    strong=True: keep only the signals that also pass the strong-trend filter (strong_trend below)."""
    fast = int(ema_set.split('_')[0])
    m = df[f'momentum_{ema_set}'].fillna(0).to_numpy()
    sig = np.where(m * df[f'ema{fast}_slope'].to_numpy() >= slope_min, m, 0).astype('int8')
    if strong:
        sig = np.where(strong_trend(df, sig), sig, 0).astype('int8')
    return sig


# Strong-trend filter (no model). Cut-offs = the 90th percentile of the dev entries of the first half
# (2023-11-29 -> 2025-02-17), then tested unchanged on the second half (2025-02-17 -> 2026-05-17):
#   all entries 52.0 % win, +0.5 % ROE  ->  filtered 71.9 % win, +13.1 % ROE (519 entries, 106 episodes)
#   first half: 68.1 % win (542 entries, 130 episodes). Fails on SOL (36 % in half 2). Funding / slippage not included.
# Only 1 of 146 window / cut-off combos tried held >= 68 % in both halves: treat it as a trial, not a proven edge.
STRONG_RET_72 = 10.0       # move of the last 72 1h candles, in ATR(1h), in the trade's direction
STRONG_SLOPE_4H = 1.15     # 4h EMA48 slope (ema48_slope_4h), in the trade's direction
STRONG_DIST_200 = 8.3      # close above EMA200 (long) / below (short), in ATR(1h)


def strong_trend(df, sig):
    """True where the trend is already strong and stretched in the signal's direction (sig: 1 / -1 / 0)."""
    side = np.asarray(sig, dtype=float)
    c, a = df['close'], df['atr']
    ret_72 = ((c - c.shift(72)) / a).to_numpy() * side
    slope_4h = df['ema48_slope_4h'].to_numpy() * side
    dist_200 = ((c - df['ema200']) / a).to_numpy() * side
    return (side != 0) & (ret_72 >= STRONG_RET_72) & (slope_4h >= STRONG_SLOPE_4H) & (dist_200 >= STRONG_DIST_200)


def side_free(df, sig):
    """Per-candle values; columns starting with s_ are flipped by the side later, _ columns are combined later."""
    o, h, l, c, a = df['open'], df['high'], df['low'], df['close'], df['atr']
    x = pd.DataFrame({'time': df['open_time'], 'signal': sig}, index=df.index)

    # ---- trend (1h EMAs)
    x['s_mid_slope'] = df['ema48_slope']
    x['s_fast_slope'] = df['ema13_slope']
    x['s_fast_slope_5'] = (df['ema13'] - df['ema13'].shift(5)) / a
    x['s_spread_mid_200'] = (df['ema48'] - df['ema200']) / a
    x['s_dist_fast'] = (c - df['ema13']) / a
    x['s_dist_mid'] = (c - df['ema48']) / a
    x['s_dist_200'] = (c - df['ema200']) / a
    x['s_other_momentum'] = df['momentum_9_21_200']
    x['momentum_age'] = np.where(sig != 0, _run_age(sig), 0)
    mom = df['momentum_13_48_200'].fillna(0).to_numpy()
    x['trend_age'] = np.where(mom != 0, _run_age(mom), 0)

    # ---- candle (1h)
    rng = (h - l).replace(0, np.nan)
    x['_close_pos'] = (c - l) / rng
    x['s_body'] = (c - o) / a
    x['range_atr'] = (h - l) / a
    x['_up_wick'] = (h - np.maximum(o, c)) / a
    x['_down_wick'] = (np.minimum(o, c) - l) / a
    x['s_body_5'] = (c - o).rolling(5).mean() / a
    x['range_5'] = (h - l).rolling(5).mean() / a
    x['_hi_12'] = (h.rolling(12).max() - c) / a           # below the last-12-hour high
    x['_lo_12'] = (c - l.rolling(12).min()) / a            # above the last-12-hour low

    # ---- returns (1h candles, in ATR)
    for k in (3, 12, 24, 72):
        x[f's_ret_{k}'] = (c - c.shift(k)) / a

    # ---- order flow / volume
    x['s_taker'] = df['taker_buy_base'] / df['volume'].replace(0, np.nan) - 0.5
    x['s_taker_z'] = _z(x['s_taker'], WEEK)
    x['vol_z'] = _z(np.log(df['volume'].replace(0, np.nan)), WEEK)
    x['trades_z'] = _z(np.log(df['trades'].replace(0, np.nan)), WEEK)

    # ---- volatility regime
    x['atr_pct'] = a / c
    x['atr_z_month'] = _z(np.log(a), MONTH)
    x['atr_1d_over_1h'] = df['atr_1d'] / a

    # ---- higher timeframes (closed 4h / 1d candles)
    for tf in CONTEXT:
        x[f's_mom_{tf}'] = df[f'momentum_13_48_200_{tf}']
        x[f's_slope_{tf}'] = df[f'ema48_slope_{tf}']
        x[f's_dist200_{tf}'] = (c - df[f'ema200_{tf}']) / df[f'atr_{tf}']
        x[f'_res_{tf}'] = (df[f'res_{tf}'] - c) / a        # >0: resistance above price
        x[f'_sup_{tf}'] = (c - df[f'sup_{tf}']) / a        # >0: support below price
        for k in ('res_age', 'res_touches', 'sup_age', 'sup_touches'):
            x[f'_{k}_{tf}'] = df[f'{k}_{tf}']
    return x


def side_features(x):
    s = x['signal'].astype(float)
    long = s > 0
    out = pd.DataFrame({'time': x['time'], 'side': s}, index=x.index)
    for col in x.columns:
        if col.startswith('s_'):
            out[col[2:]] = x[col] * s
        elif not col.startswith('_') and col not in ('time', 'signal'):
            out[col] = x[col]
    out['close_pos'] = np.where(long, x['_close_pos'], 1 - x['_close_pos'])   # 1 = closed at the trade's best end
    out['wick_with'] = np.where(long, x['_down_wick'], x['_up_wick'])
    out['wick_against'] = np.where(long, x['_up_wick'], x['_down_wick'])
    out['pullback'] = np.where(long, x['_hi_12'], x['_lo_12'])                # back from the 12-hour high (long)
    out['swing_behind'] = np.where(long, x['_lo_12'], x['_hi_12'])            # room to the 12-hour low (long)
    for tf in CONTEXT:
        out[f'zone_ahead_{tf}'] = np.where(long, x[f'_res_{tf}'], x[f'_sup_{tf}'])
        out[f'zone_behind_{tf}'] = np.where(long, x[f'_sup_{tf}'], x[f'_res_{tf}'])
        for k in ('touches', 'age'):
            out[f'ahead_{k}_{tf}'] = np.where(long, x[f'_res_{k}_{tf}'], x[f'_sup_{k}_{tf}'])
            out[f'behind_{k}_{tf}'] = np.where(long, x[f'_sup_{k}_{tf}'], x[f'_res_{k}_{tf}'])
    return out


def btc_lead(btc):
    """BTC as a lead for the alts (same names as features.py, so train_utils blanks them on BTC rows)."""
    return pd.DataFrame({'time': btc['open_time'],
                         's_btc_ret_12': (btc['close'] - btc['close'].shift(12)) / btc['atr'],
                         's_btc_ret_48': (btc['close'] - btc['close'].shift(48)) / btc['atr'],
                         's_btc_momentum': btc['momentum_13_48_200']})


def features(df1h, btc=None):
    df = prepare(df1h)
    sig = entry_signal(df)
    x = side_free(df, sig)
    if btc is not None:
        x = x.merge(btc, on='time', how='left').set_index(x.index)
    return df, sig, side_features(x)


def build_symbol(symbol, btc=None):
    df, sig, feats = features(load_1h(symbol), btc)
    if symbol == 'BTCUSDT':
        feats[['btc_ret_12', 'btc_ret_48', 'btc_momentum']] = np.nan
    tr = simulate_trades(df.assign(sig=sig), 'sig', atr_col='atr', overlap=True)
    tr = tr[tr['exit_reason'] != 'open_eod']
    rows = feats.loc[tr['signal_idx'].to_numpy()].reset_index(drop=True)
    rows.insert(1, 'symbol', symbol)
    rows['label'] = (tr['roe'].to_numpy() > 0).astype('int8')
    for k in ('roe', 'exit_reason', 'bars_held', 'entry_time', 'exit_time', 'signal_idx', 'exit_idx'):
        rows[k] = tr[k].to_numpy()
    rows['weight'] = _uniqueness(tr['entry_idx'].to_numpy(), tr['exit_idx'].to_numpy(), len(df))
    return rows


def build_dataset(symbols=SYMBOLS):
    btc = btc_lead(prepare(load_1h('BTCUSDT')))
    parts = []
    for s in symbols:
        p = build_symbol(s, btc)
        print(f'{s}: {len(p):,} entries | {p["time"].min():%Y-%m-%d} -> {p["time"].max():%Y-%m-%d} | '
              f'win rate {p["label"].mean():.3f} | roe {p["roe"].mean():+.4f}')
        parts.append(p)
    return pd.concat(parts, ignore_index=True).sort_values(['time', 'symbol'], kind='stable').reset_index(drop=True)


def check_no_lookahead(symbol='ETHUSDT', cuts=(10_000, 20_000)):
    """Features from the full data must equal features from data cut at row k, for every row before the cut."""
    df1h = load_1h(symbol)
    _, _, full = features(df1h)
    ok = True
    for k in cuts:
        _, _, part = features(df1h.iloc[:k].copy())
        a, b = full.iloc[:k - 1], part.iloc[:k - 1]
        cols = [c for c in a.columns if c != 'time']
        same = np.isclose(a[cols].to_numpy(float), b[cols].to_numpy(float), equal_nan=True, rtol=1e-9, atol=1e-12)
        bad = [cols[j] for j in np.flatnonzero(~same.all(axis=0))]
        print(f'cut {k}: {"ok" if not bad else "LOOK-AHEAD in " + str(bad)}')
        ok &= not bad
    return ok
