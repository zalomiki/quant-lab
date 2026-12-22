"""Fast stdlib-only status, no ML imports and no network calls."""
from pathlib import Path
import ctypes
import json
import sqlite3
from datetime import datetime, timezone
import time

ROOT = Path(__file__).resolve().parent


def is_alive(pid):
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000,False,int(pid))
    if not handle:
        return False
    code = ctypes.c_ulong()
    try:
        return bool(kernel.GetExitCodeProcess(handle,ctypes.byref(code))) and code.value==259
    finally:
        kernel.CloseHandle(handle)


def snapshot():
    config_path = ROOT/'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    selected_model = config.get('lab',{}).get('model')
    path = ROOT/'runtime'/'heartbeat.json'
    hb = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    pidfile = ROOT/'runtime'/'process.json'
    proc = json.loads(pidfile.read_text(encoding='utf-8')) if pidfile.exists() else {}
    pid = hb.get('pid',proc.get('pid',0))
    if proc.get('pid') and proc['pid']!=pid and not is_alive(pid):
        pid = proc['pid']
        hb = {}
    age = None
    if hb.get('time'):
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(hb['time'])).total_seconds()
    alive = bool(pid) and is_alive(pid)
    trained = []
    training_dir = ROOT/'user_data'/'models'/'live_export'
    for p in training_dir.glob('*_training.json'):
        info = json.loads(p.read_text(encoding='utf-8'))
        if not selected_model or info.get('kind')==selected_model:
            trained.append(info)
    db = Path(config.get('db_url','').removeprefix('sqlite:///')) if config.get('db_url') else ROOT/'user_data'/'tradesv3.dryrun.sqlite'
    realized = 0.
    if db.exists():
        with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=.1) as conn:
            realized = conn.execute('SELECT COALESCE(SUM(close_profit_abs),0) FROM trades WHERE is_open=0').fetchone()[0]
    return {'pid':pid,'alive':alive,'heartbeat_age_seconds':None if age is None else round(age,1),
            'status':'RUNNING' if alive and age is not None and age<90 else 'STARTING/STALE' if alive else 'STOPPED',
            'selected_model':selected_model,
            'running_model':hb.get('model'), 'threshold':hb.get('threshold'),
            'stoploss':hb.get('stoploss'),
            'timeframe':hb.get('timeframe',config.get('timeframe')),
            'meta_threshold':hb.get('meta_threshold'),'freeze_sha256':hb.get('freeze_sha256'),
            'virtual_balance_realized_usdt':10000.+realized,
            'free_usdt':hb.get('free_usdt'), 'open_trades':hb.get('open_trades',[]),
            'last_retraining':max((t['trained_at'] for t in trained),default=None),
            'weights':[t['weights'] for t in trained], 'dry_run':hb.get('dry_run')}


if __name__=='__main__':
    print(json.dumps(snapshot(),indent=2,ensure_ascii=False))
