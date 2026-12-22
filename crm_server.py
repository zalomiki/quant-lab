"""Loopback, read-only CRM gateway. No credentials or trading commands in browser."""
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen

from status import snapshot

ROOT = Path(__file__).resolve().parent
DIST = ROOT/'crm'/'dist'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def api(endpoint, **params):
    cfg = read(ROOT/'user_data'/'config.json')['api_server']
    token = base64.b64encode(f"{cfg['username']}:{cfg['password']}".encode()).decode()
    url = 'http://127.0.0.1:8080/api/v1/'+endpoint
    if params:
        url += '?'+urlencode(params)
    with urlopen(Request(url, headers={'Authorization': 'Basic '+token}), timeout=12) as response:
        return json.load(response)


def candles(pair):
    payload = api('pair_candles', pair=pair, timeframe='1h', limit=200)
    rows = [dict(zip(payload['columns'], row)) for row in payload['data']]
    return {'pair': pair, 'last_analyzed': payload.get('last_analyzed'), 'rows': [
        {k: r.get(k) for k in ['date', '__date_ts', 'open', 'high', 'low', 'close',
                              'regime', '&-primary', '&-meta', 'do_predict']} for r in rows]}


def model_rows(config):
    result = []
    for pair in config['exchange']['pair_whitelist']:
        coin = pair.split('/')[0]
        path = ROOT/'user_data'/'models'/'live_export'/f'{coin}_hourly_training.json'
        info = read(path) if path.exists() else {}
        trained = info.get('trained_at')
        next_at = (datetime.fromisoformat(trained)+timedelta(
            hours=config['freqai']['live_retrain_hours'])).isoformat() if trained else None
        weights = ROOT/'user_data'/'models'/'hourly'/'live'/f'{coin}.joblib'
        valid = (weights.exists() and info.get('freeze_sha256')==config['lab']['freeze_sha256'])
        result.append({'pair': pair, 'trained_at': trained, 'next_retrain_at': next_at,
                       'status': 'ready' if valid else 'missing', 'rows': info.get('rows'),
                       'meta_rows': info.get('meta_rows')})
    return result


def equity_curve(closed, initial, start, now):
    points = [{'time': start, 'value': initial}]
    for trade in sorted(closed, key=lambda t: t['close_timestamp']):
        initial += trade.get('profit_abs') or 0
        points.append({'time': trade['close_timestamp']/1000, 'value': initial})
    points.append({'time': now, 'value': initial})
    return list({point['time']: point for point in points}.values())


def dashboard():
    config = read(ROOT/'config.json')
    state = snapshot()
    errors = {}
    responses = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {name: pool.submit(api, name) for name in ['balance', 'status', 'profit']}
        for name, job in jobs.items():
            try:
                responses[name] = job.result()
            except Exception as exc:
                errors[name] = type(exc).__name__
    closed = []
    try:
        offset = 0
        while True:
            page = api('trades', limit=500, offset=offset)
            trades = page['trades']
            closed.extend(t for t in trades if not t['is_open'])
            offset += len(trades)
            if not trades or offset >= page['total_trades']:
                break
    except Exception as exc:
        errors['trades'] = type(exc).__name__
    now = datetime.now(timezone.utc)
    manifest = read(ROOT/'reports'/'hourly'/'forward_manifest.json')
    start = datetime.fromisoformat(manifest['start']).timestamp()
    return {'as_of': now.isoformat(), 'bot': state, 'api': responses, 'errors': errors,
            'models': model_rows(config), 'closed': closed,
            'equity': None if 'trades' in errors else equity_curve(
                closed, config['dry_run_wallet'], start, now.timestamp()),
            'freeze': config['lab']['freeze_sha256']}


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get('Host') not in ['127.0.0.1:3000', 'localhost:3000']:
            self.send_error(403)
            return
        route = urlsplit(self.path)
        if route.path.startswith('/api/'):
            try:
                if route.path == '/api/dashboard':
                    body = dashboard()
                elif route.path == '/api/candles':
                    pair = parse_qs(route.query).get('pair', ['BTC/USDT'])[0]
                    if pair not in read(ROOT/'config.json')['exchange']['pair_whitelist']:
                        self.send_error(400)
                        return
                    body = candles(pair)
                else:
                    self.send_error(404)
                    return
                raw = json.dumps(body, allow_nan=False).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except Exception as exc:
                self.send_error(502, 'Bot data unavailable: '+type(exc).__name__)
            return
        if route.path != '/' and not route.path.startswith('/assets/') and route.path != '/favicon.svg':
            self.send_error(404)
            return
        super().do_GET()


if __name__ == '__main__':
    if not (DIST/'index.html').exists():
        raise SystemExit('Build first: npm --prefix crm install && npm --prefix crm run build')
    print('CRM http://127.0.0.1:3000', flush=True)
    ThreadingHTTPServer(('127.0.0.1', 3000), partial(Handler, directory=str(DIST))).serve_forever()
