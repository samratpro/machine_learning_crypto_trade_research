"""
Binance USDT-M perp data from the free public archive (data.binance.vision), for the 1h system's 5 coins.

    python download_perp.py          # -> raw_data/perp/<SYM>_funding.csv, <SYM>_metrics.csv, <SYM>_premium_1h.csv

funding     : every funding settlement (8h), last_funding_rate
metrics     : every 5 min - open interest, top-trader and all-account long/short ratios, taker buy/sell volume ratio
premium_1h  : 1h candles of the premium index (perp price vs spot index = basis)
Liquidations have no free history, so they are not here.
"""
import io
import zipfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

SYMBOLS = ['BNBUSDT', 'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT']
START = '2023-11-01'
BASE = 'https://data.binance.vision/data/futures/um'
OUT = Path(__file__).resolve().parent / 'raw_data' / 'perp'


def get_csv(url):
    """One zipped csv from the archive, or None if the file does not exist (yet)."""
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
    except Exception:
        return None
    return pd.read_csv(z.open(z.namelist()[0]))


def get_many(urls):
    with ThreadPoolExecutor(16) as pool:
        parts = [p for p in pool.map(get_csv, urls) if p is not None]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def months():
    return [m.strftime('%Y-%m') for m in pd.date_range(START, pd.Timestamp.today(), freq='MS')]


def days():
    return [d.strftime('%Y-%m-%d') for d in pd.date_range(START, pd.Timestamp.today() - pd.Timedelta(days=1))]


def download(symbol):
    OUT.mkdir(parents=True, exist_ok=True)

    f = get_many([f'{BASE}/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{m}.zip' for m in months()])
    f['time'] = pd.to_datetime(f['calc_time'], unit='ms', utc=True)
    f = f[['time', 'last_funding_rate']].rename(columns={'last_funding_rate': 'funding'})
    f.drop_duplicates('time').sort_values('time').to_csv(OUT / f'{symbol}_funding.csv', index=False)

    m = get_many([f'{BASE}/daily/metrics/{symbol}/{symbol}-metrics-{d}.zip' for d in days()])
    m['time'] = pd.to_datetime(m['create_time'], utc=True)
    m = m.rename(columns={'sum_open_interest_value': 'oi', 'sum_toptrader_long_short_ratio': 'top_ls',
                          'count_long_short_ratio': 'acc_ls', 'sum_taker_long_short_vol_ratio': 'taker_ls'})
    m = m[['time', 'oi', 'top_ls', 'acc_ls', 'taker_ls']]
    m.drop_duplicates('time').sort_values('time').to_csv(OUT / f'{symbol}_metrics.csv', index=False)

    p = get_many([f'{BASE}/monthly/premiumIndexKlines/{symbol}/1h/{symbol}-1h-{m_}.zip' for m_ in months()])
    if len(p) and str(p.iloc[0, 0]) == 'open_time':        # some old files have no header
        p = p.iloc[1:]
    p.columns = ['open_time', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'quote_volume',
                 'count', 'taker_buy_volume', 'taker_buy_quote_volume', 'ignore'][:p.shape[1]]
    p['open_time'] = pd.to_datetime(pd.to_numeric(p['open_time']), unit='ms', utc=True)
    p = p[['open_time', 'close']].rename(columns={'close': 'premium'})
    p.drop_duplicates('open_time').sort_values('open_time').to_csv(OUT / f'{symbol}_premium_1h.csv', index=False)

    print(f'{symbol}: funding {len(f):,} rows, metrics {len(m):,} rows ({m["time"].min():%Y-%m-%d} -> '
          f'{m["time"].max():%Y-%m-%d}), premium {len(p):,} rows')


if __name__ == '__main__':
    for s in SYMBOLS:
        download(s)
