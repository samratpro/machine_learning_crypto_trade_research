"""
Perp-market features for the 1h momentum entries (data: download_perp.py -> raw_data/perp/).

    import features_perp as FP
    ds = FP.add_perp(pd.read_parquet('data/ml_1h_13_48_200_3y.parquet'))   # + perp feature columns + funding_cost
    ds.to_parquet('data/ml_1h_13_48_200_3y_perp.parquet', index=False)
    FP.check_no_lookahead()                                                  # True = no feature uses a later value

Same rules as features_1h.py: known at the signal close (only values stamped BEFORE the close are used),
side-relative where it has a direction (positive = in favour of / crowded on the trade's side).
funding_cost = funding the trade paid while open, as ROE (x leverage), negative = paid. Not in roe / label.
"""
import numpy as np
import pandas as pd

from features_1h import load_1h, SYMBOLS
from features import ROOT
from stop_loss import LEVERAGE

PERP = ROOT / 'raw_data' / 'perp'
WEEK, MONTH = 168, 720
PERP_FEATURES = ['funding', 'funding_z', 'oi_chg_4', 'oi_chg_24', 'oi_chg_72', 'oi_z_month',
                 'top_ls', 'top_ls_z', 'acc_ls', 'acc_ls_z', 'taker_ls_1h', 'taker_ls_24', 'premium', 'premium_z']


def _read(symbol, name, time_col='time'):
    df = pd.read_csv(PERP / f'{symbol}_{name}.csv')
    df[time_col] = pd.to_datetime(df[time_col], utc=True, format='ISO8601')
    return df.sort_values(time_col)


def _z(x, n):
    return (x - x.rolling(n, min_periods=n // 2).mean()) / x.rolling(n, min_periods=n // 2).std()


def hourly(symbol, df1h=None):
    """One row per 1h spot candle: perp values known at its close (side-free; flipped by add_perp)."""
    df1h = load_1h(symbol) if df1h is None else df1h
    x = pd.DataFrame({'close_at': df1h['open_time'] + pd.Timedelta('1h')})
    asof = lambda right: pd.merge_asof(x[['close_at']], right, left_on='close_at', right_on='time',
                                       direction='backward', allow_exact_matches=False)   # strictly before the close
    f = asof(_read(symbol, 'funding'))
    m = asof(_read(symbol, 'metrics'))
    tk = _read(symbol, 'metrics')[['time', 'taker_ls']]
    tk['taker_ls'] = np.log(tk['taker_ls'].clip(lower=1e-6)).rolling(12).mean()          # last hour of 5-min values
    tk = asof(tk)
    p = _read(symbol, 'premium_1h', 'open_time')
    p['time'] = p['open_time'] + pd.Timedelta('1h')                                       # a premium candle is known at its close
    p = pd.merge_asof(x[['close_at']], p[['time', 'premium']], left_on='close_at', right_on='time',
                      direction='backward')                                               # same-hour candle closes at close_at

    oi = np.log(m['oi'].where(m['oi'] > 0)).ffill()                                         # a few 0 values in the archive
    out = pd.DataFrame(index=x.index)
    out['s_funding'] = f['funding'] * 1e4                                                 # basis points per 8h
    out['s_funding_z'] = _z(f['funding'], MONTH)
    for k in (4, 24, 72):
        out[f'oi_chg_{k}'] = oi - oi.shift(k)
    out['oi_z_month'] = _z(oi, MONTH)
    out['s_top_ls'] = np.log(m['top_ls'])
    out['s_top_ls_z'] = _z(out['s_top_ls'], WEEK)
    out['s_acc_ls'] = np.log(m['acc_ls'])
    out['s_acc_ls_z'] = _z(out['s_acc_ls'], WEEK)
    out['s_taker_ls_1h'] = tk['taker_ls']
    out['s_taker_ls_24'] = tk['taker_ls'].rolling(24).mean()
    out['s_premium'] = p['premium'] * 1e4                                                 # basis points
    out['s_premium_z'] = _z(p['premium'], WEEK)
    return out


def funding_cost(symbol, rows, leverage=LEVERAGE):
    """Funding paid per trade (ROE): sum of settlements with entry_time <= t < exit_time; long pays positive funding."""
    f = _read(symbol, 'funding')
    t, cum = f['time'].to_numpy(), np.r_[0, np.cumsum(f['funding'].to_numpy())]
    a = np.searchsorted(t, pd.to_datetime(rows['entry_time'], utc=True).to_numpy(), side='left')
    b = np.searchsorted(t, pd.to_datetime(rows['exit_time'], utc=True).to_numpy(), side='left')
    return -(cum[b] - cum[a]) * rows['side'].to_numpy() * leverage


def add_perp(ds):
    """Adds PERP_FEATURES (side-relative) and funding_cost to dataset rows (features_1h.build_dataset output)."""
    parts = []
    for s, rows in ds.groupby('symbol'):
        h = hourly(s).loc[rows['signal_idx'].to_numpy()].reset_index(drop=True)
        h.index = rows.index
        side = rows['side'].to_numpy()
        for c in list(h.columns):
            if c.startswith('s_'):
                h[c[2:]] = h.pop(c) * side
        h['funding_cost'] = funding_cost(s, rows)
        parts.append(h)
    return pd.concat([ds, pd.concat(parts).loc[ds.index, PERP_FEATURES + ['funding_cost']]], axis=1)


def check_no_lookahead(symbol='ETHUSDT', cuts=(10_000, 20_000)):
    """Features from all data must equal features computed with the perp files cut at that candle's close."""
    df1h = load_1h(symbol)
    full = hourly(symbol, df1h)
    ok = True
    for k in cuts:
        end = df1h['open_time'].iloc[k - 1] + pd.Timedelta('1h')
        global _read
        real = _read
        _read = lambda s, n, tc='time': real(s, n, tc).loc[lambda d: d[tc] < end]   # only what exists at the cut close
        try:
            part = hourly(symbol, df1h.iloc[:k].copy())
        finally:
            _read = real
        a, b = full.iloc[:k], part.iloc[:k]
        same = np.isclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True, rtol=1e-9, atol=1e-12)
        bad = [a.columns[j] for j in np.flatnonzero(~same.all(axis=0))]
        print(f'cut {k}: {"ok" if not bad else "LOOK-AHEAD in " + str(bad)}')
        ok &= not bad
    return ok
