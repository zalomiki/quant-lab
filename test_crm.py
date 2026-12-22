"""Small deterministic adapter checks and live acceptance checks."""
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import urlopen
from unittest.mock import patch

import crm_server as crm


def model_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (crm.ROOT/'user_data'/'models'/'hourly'/'live').glob('*') if p.is_file()}


def tests():
    points = crm.equity_curve([{'close_timestamp': 2000, 'profit_abs': -5},
                               {'close_timestamp': 1500, 'profit_abs': 3}], 100, 1, 3)
    assert [p['value'] for p in points] == [100, 103, 98, 98]
    with patch.object(crm, 'api', return_value={'columns': ['date', 'close', 'regime'],
            'data': [['2026-12-22T00:00:00Z', 10, 0]], 'last_analyzed': None}):
        assert crm.candles('BTC/USDT')['rows'][0]['regime'] == 0
    config = crm.read(crm.ROOT/'config.json')
    models = crm.model_rows(config)
    assert len(models) == 5
    for model in models:
        if model['trained_at']:
            assert (datetime.fromisoformat(model['next_retrain_at'])-
                    datetime.fromisoformat(model['trained_at'])).total_seconds() == 28800
    tracked = subprocess.check_output(['git', 'ls-files'], cwd=crm.ROOT, text=True).splitlines()
    assert 'user_data/config.json' not in tracked
    cfg = crm.read(crm.ROOT/'user_data'/'config.json')['api_server']
    assert cfg['listen_ip_address'] == '127.0.0.1' and cfg['listen_port'] == 8080
    assert len(cfg['password']) >= 32 and cfg['enabled']
    print('CRM_TESTS_OK')


def live():
    with urlopen('http://127.0.0.1:3000', timeout=10) as r:
        assert r.status == 200 and b'Paper terminal' in r.read()
    try:
        urlopen('http://127.0.0.1:8080/api/v1/balance', timeout=10)
    except HTTPError as exc:
        assert exc.code == 401
    else:
        raise AssertionError('Unauthenticated balance must fail')
    assert crm.api('balance')['stake'] == 'USDT'
    with urlopen('http://127.0.0.1:3000/api/dashboard', timeout=40) as r:
        data = json.load(r)
    assert not data['errors'], data['errors']
    assert data['bot']['status'] == 'RUNNING' and data['bot']['dry_run']
    assert len(data['models']) == 5 and all(m['status'] == 'ready' for m in data['models'])
    assert 'password' not in json.dumps(data)
    for pair in ['BTC/USDT','ETH/USDT','SOL/USDT','BNB/USDT','XRP/USDT']:
        rows = crm.candles(pair)['rows']
        assert len(rows) > 0 and rows[-1]['regime'] in [0, 1], (pair, rows[-1:])
    baseline = crm.read(crm.ROOT/'runtime'/'crm_model_hashes.json')
    assert model_hashes() == baseline, 'Model exports changed during restart'
    with urlopen('https://api.github.com/repos/zalomiki/quant-lab', timeout=20) as r:
        repo = json.load(r)
    assert not repo['private'] and repo['default_branch'] == 'main'
    with urlopen('https://api.github.com/repos/zalomiki/quant-lab/contents?ref=main', timeout=20) as r:
        names = {item['name'] for item in json.load(r)}
    assert {'hourly.py', 'status.py', 'user_data'}.issubset(names)
    print('CRM_LIVE_OK')


if __name__ == '__main__':
    tests()
    if sys.argv[1:] == ['live']:
        live()
