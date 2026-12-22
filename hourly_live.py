"""Prepare isolated paper-forward config and verify actual worker evidence."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone,timedelta

from hourly import ROOT, OUT, WEIGHTS, digest, write


def prepare():
    frozen = json.loads((OUT/'freeze.json').read_text())
    assert digest(frozen['rules'])==frozen['sha256']
    old = ROOT/'config.json'
    backup = OUT/'config_before_hourly.json'
    if not backup.exists():
        backup.write_bytes(old.read_bytes())
    cfg = json.loads(backup.read_text())
    cfg.update({'timeframe':'1h','strategy':'HourlyRegimeStrategy','freqaimodel':'HourlyMeta',
        'db_url':'sqlite:///'+(ROOT/'user_data'/'hourly-forward.dryrun.sqlite').as_posix(),
        'dry_run':True,'dry_run_wallet':10000,'bot_name':'quant-lab-hourly-forward'})
    cfg['freqai'].update({'identifier':'hourly-'+frozen['sha256'][:12],
        'train_period_days':46,'live_retrain_hours':8,'expiration_hours':16})
    cfg['freqai']['feature_parameters'].update({'include_timeframes':['1h','4h','1d'],
        'indicator_periods_candles':[14],'label_period_candles':18})
    cfg['lab'] = {'model':'HourlyMeta','threshold':frozen['rules']['primary_threshold'],
        'stoploss':'entry_ATR','freeze_sha256':frozen['sha256'],
        'validation_status':'retrospective only; independent forward pending'}
    write(old,cfg)
    forward = OUT/'forward_manifest.json'
    if not forward.exists():
        now = datetime.now(timezone.utc)
        write(forward,{'start':now.isoformat(),'end':(now+timedelta(days=52)).isoformat(),
            'freeze_sha256':frozen['sha256'],'state':'paper forward observation in progress',
            'retraining':'Every 8h, causal rolling 45d; hyperparameters/thresholds frozen',
            'execution_note':'Live public quotes/Freqtrade simulator; realized slippage is not fixed historical slippage.'})
    print('HOURLY_CONFIG_OK',frozen['sha256'])


def stop_old():
    import psutil
    manifest = ROOT/'runtime'/'process.json'
    recorded = json.loads(manifest.read_text()) if manifest.exists() else {}
    from status import snapshot
    state = snapshot()
    pids = [int(recorded['pid'])] if recorded.get('pid') else []
    if state['pid'] and state['pid'] not in pids:
        pids.append(int(state['pid']))
    live = []
    for pid in pids:
        try:
            process = psutil.Process(pid)
            command = ' '.join(process.cmdline())
            if process.is_running() and 'freqtrade' in command.lower() and str(ROOT).lower() in command.lower():
                live.append(process)
        except psutil.Error:
            pass
    if not live:
        print('OLD_ALREADY_STOPPED')
        return
    assert not state['open_trades'],'Refusing forced stop with open positions'
    assert state['dry_run'] is True
    descendants = []
    for process in live:
        descendants.extend(process.children(recursive=True))
    for process in reversed(descendants+live):
        try:
            process.terminate()
        except psutil.Error:
            pass
    gone,alive = psutil.wait_procs(descendants+live,timeout=30)
    for process in alive:
        try:
            process.kill()
        except psutil.Error:
            pass
    print('OLD_STOPPED',','.join(str(p.pid) for p in live))


def verify_live():
    import joblib
    from status import snapshot
    deadline = time.monotonic()+300
    state = snapshot()
    while time.monotonic()<deadline and not (
        state['status']=='RUNNING' and state['dry_run'] is True and
        state['running_model']=='HourlyMeta' and len(state['weights'])==5):
        time.sleep(5)
        state = snapshot()
    print(json.dumps(state,indent=2))
    freeze = json.loads((OUT/'freeze.json').read_text())
    assert state['status']=='RUNNING' and state['dry_run'] is True
    assert state['running_model']=='HourlyMeta' and state['timeframe']=='1h'
    assert state['freeze_sha256']==freeze['sha256'] and len(state['weights'])==5
    for path in state['weights']:
        bundle = joblib.load(path).bundle
        assert bundle['rows']>0 and bundle['meta_rows']>0
    proc = json.loads((ROOT/'runtime'/'process.json').read_text())
    for name in ['log','stdout']:
        text = Path(proc[name]).read_text(encoding='utf-8',errors='replace')
        assert not any(s in text for s in ['Traceback (most recent call last)',' - ERROR -',' - CRITICAL -']),proc[name]
    begin = time.perf_counter()
    subprocess.run(['cmd.exe','/d','/c',str(ROOT/'status.bat')],check=True,capture_output=True)
    elapsed = time.perf_counter()-begin
    assert elapsed<1.,elapsed
    print('HOURLY_LIVE_OK',state['pid'],'status_seconds',round(elapsed,3))


if __name__=='__main__':
    {'prepare':prepare,'stop':stop_old,'verify':verify_live}[sys.argv[1]]()
