"""Download Binance public 5m archives, derive exact closed higher-timeframe candles."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import io
import json
import time
import zipfile
import urllib.request

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'user_data' / 'data' / 'binance'
PAIRS = ['BTC', 'ETH', 'SOL', 'BNB', 'XRP']


def fetch(url):
    for attempt in range(4):
        try:
            return urllib.request.urlopen(url, timeout=45).read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    import pandas as pd
    DATA.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz='UTC')
    end = now.floor('D')
    start = end - pd.DateOffset(years=2)
    months = pd.date_range(start.normalize().replace(day=1), end.replace(day=1), freq='MS')
    jobs = []
    for pair in PAIRS:
        for month in months[:-1]:
            jobs.append((pair, 'monthly', month.strftime('%Y-%m')))
        for day in pd.date_range(months[-1], end - pd.Timedelta(days=1), freq='D'):
            jobs.append((pair, 'daily', day.strftime('%Y-%m-%d')))

    def download(job):
        pair, kind, stamp = job
        name = f'{pair}USDT-5m-{stamp}.zip'
        path = DATA / 'archives' / name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            payload = fetch(f'https://data.binance.vision/data/spot/{kind}/klines/{pair}USDT/5m/{name}')
            with zipfile.ZipFile(io.BytesIO(payload)) as z:
                assert z.testzip() is None
            path.write_bytes(payload)
        return pair, path

    files = list(ThreadPoolExecutor(max_workers=6).map(download, jobs))
    manifest = {'start': str(start), 'end_exclusive': str(end), 'source': 'Binance public spot archives', 'files': {}}
    for pair in PAIRS:
        frames = []
        for p, path in files:
            if p != pair:
                continue
            with zipfile.ZipFile(path) as z:
                df = pd.read_csv(z.open(z.namelist()[0]), header=None)
            t = pd.to_numeric(df[0], errors='coerce')
            df = df.loc[t.notna()].copy()
            t = t.loc[t.notna()]
            # Binance spot switched from milliseconds to microseconds in Jan 2025.
            df['date'] = pd.to_datetime(t.where(t < 1e14, t // 1000), unit='ms', utc=True)
            df = df.rename(columns={1:'open', 2:'high', 3:'low', 4:'close', 5:'volume'})
            frames.append(df[['date','open','high','low','close','volume']])
        df = pd.concat(frames).drop_duplicates('date').sort_values('date')
        df = df[(df.date >= start) & (df.date < end)].set_index('date').astype(float)
        expected = pd.date_range(start, end, freq='5min', inclusive='left')
        assert df.index.equals(expected), f'{pair}: missing candles, refusing to fill gaps'
        assert (df.volume >= 0).all() and (df.low <= df.high).all() and (df.close > 0).all()
        for tf, rule in [('5m','5min'), ('15m','15min'), ('1h','1h'), ('4h','4h')]:
            bars = df if tf == '5m' else df.resample(rule, closed='left', label='left').agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'})
            path = DATA / f'{pair}_USDT-{tf}.feather'
            bars.reset_index().to_feather(path)
            manifest['files'][path.name] = {'rows': len(bars), 'bytes': path.stat().st_size}
        print(pair, len(df), flush=True)
    (DATA / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('DATA_READY', flush=True)


if __name__ == '__main__':
    main()
