"""Fail-closed acceptance checks; no fake success on absent or stale artifacts."""
from pathlib import Path
import importlib
import json
import py_compile
import subprocess
import sys
import time
from datetime import datetime,timezone

ROOT = Path(__file__).resolve().parent


def check_data():
    import pandas as pd
    data = ROOT/'user_data'/'data'/'binance'
    manifest = json.loads((data/'manifest.json').read_text(encoding='utf-8'))
    start,end = pd.Timestamp(manifest['start']),pd.Timestamp(manifest['end_exclusive'])
    assert end-start>=pd.Timedelta(days=730)
    total = 0
    for pair in ['BTC','ETH','SOL','BNB','XRP']:
        for tf,minutes in [('5m',5),('15m',15),('1h',60),('4h',240)]:
            path = data/f'{pair}_USDT-{tf}.feather'
            df = pd.read_feather(path)
            archive = df[(df.date>=start)&(df.date<end)]
            assert pd.DatetimeIndex(archive.date).equals(pd.date_range(start,end,freq=f'{minutes}min',inclusive='left'))
            assert not df.isna().any().any()
            assert (df.low<=df[['open','close']].min(axis=1)).all()
            assert (df.high>=df[['open','close']].max(axis=1)).all()
            total += path.stat().st_size
    assert total>10_000_000
    print('DATA_OK',total,'bytes in 20 checked candle files',start,end)


def check_models():
    import joblib
    import torch
    for kind in ['LightGBM','PyTorch']:
        for pair in ['BTC','ETH','SOL','BNB','XRP']:
            p = ROOT/'user_data'/'models'/'research'/kind/f'{pair}.joblib'
            bundle = joblib.load(p)
            assert bundle['kind']==kind and len(bundle['columns'])>=5
            if kind=='PyTorch':
                weights = torch.load(p.with_suffix('.pt'),map_location='cpu',weights_only=True)
                bundle['model'].load_state_dict(weights)
            else:
                import lightgbm
                model = lightgbm.Booster(model_file=str(p.with_suffix('.txt')))
                assert model.num_trees()>0
    print('MODELS_OK: 10 loadable estimator bundles plus native weights')


def check_backtest():
    import numpy as np
    import pandas as pd
    from core import simulate
    reports = ROOT/'reports'
    table = pd.read_csv(reports/'comparison.csv')
    protocol = json.loads((reports/'protocol.json').read_text())
    selection = json.loads((reports/'selection.json').read_text())
    assert set(table.Model)=={'LightGBM','PyTorch'}
    split,end = map(pd.Timestamp,protocol['holdout'])
    for row in table.to_dict('records'):
        kind = row.pop('Model')
        p = pd.read_feather(reports/f'{kind}_predictions.feather')
        chosen = selection['models'][kind]
        holdout = p[p.date>=split]
        assert holdout.date.max()==end-pd.Timedelta(minutes=5)
        assert holdout.groupby('pair').size().eq(30*288).all()
        metrics,trades,equity = simulate(holdout,chosen['threshold'],chosen['stoploss'])
        assert metrics['Trades']>0,'No trades is inconclusive; cannot certify comparison'
        for key,value in metrics.items():
            if key=='Profit Factor' and value is None:
                assert np.isnan(row[key]) and all(t['profit']>=0 for t in trades)
                continue
            assert value is not None and np.isfinite(value)
            np.testing.assert_allclose(row[key],value,rtol=1e-8,atol=1e-8)
        saved = pd.read_csv(reports/f'{kind}_holdout_trades.csv')
        assert len(saved)==len(trades)
        np.testing.assert_allclose(saved.profit.sum(),equity.iloc[-1]-10000,rtol=1e-8,atol=1e-7)
    print(table.to_string(index=False))
    print('BACKTEST_OK: independently recomputed from predictions and OHLC with costs')


def check_live():
    from status import snapshot
    state = snapshot()
    assert state['alive'] and state['status']=='RUNNING' and state['dry_run'] is True,state
    assert len(state['weights'])==5,state
    for path in state['weights']:
        assert Path(path).is_file()
    cfg = json.loads((ROOT/'config.json').read_text())
    assert cfg['dry_run'] is True and cfg['freqai']['live_retrain_hours']==8
    assert cfg['freqai']['train_period_days']==45
    assert not cfg['exchange']['key'] and not cfg['exchange']['secret']
    proc = json.loads((ROOT/'runtime'/'process.json').read_text(encoding='utf-8'))
    for path in [Path(proc['stdout']),Path(proc['log'])]:
        text = path.read_text(encoding='utf-8',errors='replace')
        assert 'Traceback (most recent call last)' not in text,path
    print(json.dumps(state,indent=2))
    print('LIVE_OK')


def check_status():
    start = time.perf_counter()
    result = subprocess.run(['cmd.exe','/d','/c',str(ROOT/'status.bat')],capture_output=True,text=True,check=True)
    elapsed = time.perf_counter()-start
    state = json.loads(result.stdout)
    assert state['status']=='RUNNING' and elapsed<1.,(state,elapsed)
    print('STATUS_OK',round(elapsed,3),'seconds')


def check_frequency():
    import numpy as np
    import pandas as pd
    from core import simulate
    reports = ROOT/'reports'
    table = pd.read_csv(reports/'comparison.csv')
    assert set(table.Model)=={'LightGBM','PyTorch'}
    for row in table.to_dict('records'):
        kind = row['Model']
        assert 30 <= int(row['Trades']) <= 80, row
        assert np.isfinite(row['Profit Factor']) and row['Profit Factor'] > 1.15, row
        p = pd.read_feather(reports/f'{kind}_predictions.feather')
        selected = json.loads((reports/'selection.json').read_text())['models'][kind]
        metrics, _, _ = simulate(p[p.date >= pd.Timestamp('2026-11-22',tz='UTC')],
                                 selected['threshold'], selected['stoploss'])
        assert metrics['Trades']==int(row['Trades'])
        assert metrics['Profit Factor']>1.15
    print(table[['Model','Trades','Profit Factor']].to_string(index=False))
    print('FREQUENCY_OK')


def check_winner():
    from status import snapshot
    state = snapshot()
    selected = json.loads((ROOT/'reports'/'selection.json').read_text())['best']
    assert state['alive'] and state['status']=='RUNNING' and state['dry_run'] is True
    assert state['selected_model']==selected and len(state['weights'])==5,state
    assert state['running_model']==selected,state
    params = json.loads((ROOT/'reports'/'selection.json').read_text())['models'][selected]
    assert state['threshold']==params['threshold'] and state['stoploss']==params['stoploss'],state
    assert all(selected in p for p in state['weights']),state
    print('WINNER_OK',selected,state['pid'])


def check_repository():
    def git(*args):
        return subprocess.run(['git',*args],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    repo = json.loads(subprocess.run(['gh','repo','view','zalomiki/quant-lab','--json','isPrivate,url'],
        cwd=ROOT,capture_output=True,text=True,check=True).stdout)
    assert repo['isPrivate'] is True and repo['url']=='https://github.com/zalomiki/quant-lab'
    assert git('config','--local','user.name')=='zalomiki'
    assert git('config','--local','user.email')=='206609364+zalomiki@users.noreply.github.com'
    branch = git('branch','--show-current')
    head = git('rev-parse','HEAD')
    remote = git('ls-remote','origin',f'refs/heads/{branch}').split()
    assert remote and remote[0]==head,(head,remote)
    for name in git('ls-files').splitlines():
        assert not ({'.venv','data','models','runtime','__pycache__'} & set(Path(name).parts)),name
        assert not name.endswith(('.sqlite','.sqlite-wal','.sqlite-shm','.log')),name
    cfg = json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
    assert not cfg['exchange']['key'] and not cfg['exchange']['secret']
    print('REPOSITORY_OK',repo['url'],branch,head)


def check_code():
    for name in ['freqtrade','freqtrade.freqai','lightgbm','catboost','sklearn','pandas','ta','vectorbt','torch']:
        module = importlib.import_module(name)
        print('IMPORT',name,getattr(module,'__version__','ok'))
    import torch
    print('torch.cuda.is_available()',torch.cuda.is_available())
    for path in list(ROOT.glob('*.py'))+list((ROOT/'user_data'/'strategies').glob('*.py'))+list((ROOT/'user_data'/'freqaimodels').glob('*.py')):
        py_compile.compile(str(path),doraise=True)
    subprocess.run([sys.executable,str(ROOT/'test_pipeline.py')],cwd=ROOT,check=True)
    print('CODE_OK')


if __name__=='__main__':
    {'data':check_data,'models':check_models,'backtest':check_backtest,'live':check_live,
     'code':check_code,'status':check_status,'frequency':check_frequency,
     'winner':check_winner,'repository':check_repository}[sys.argv[1]]()
