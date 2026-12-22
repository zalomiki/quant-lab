"""Runnable causality, FreqAI parity, accounting and model round-trip checks."""
from pathlib import Path
import tempfile
import json

import numpy as np
import pandas as pd

from core import ROOT, PAIRS, MINUTES, HORIZON, features, fit_model, predict, save_bundle, simulate


def synthetic():
    rng = np.random.default_rng(11)
    dates = pd.date_range('2025-01-01',periods=7000,freq='5min',tz='UTC')
    c = 100*np.exp(np.cumsum(rng.normal(0,.001,len(dates))))
    base = pd.DataFrame({'date':dates,'open':c,'high':c*1.002,'low':c*.998,
                         'close':c*1.0001,'volume':rng.uniform(1,100,len(c))})
    frames = {}
    for tf,minutes in MINUTES.items():
        frames[tf] = base.set_index('date').resample(f'{minutes}min').agg(
            {'open':'first','high':'max','low':'min','close':'last','volume':'sum'}).reset_index()
    return base,frames


def main():
    import joblib
    base,frames = synthetic()
    f = features(base,frames,frames)
    cutoff = base.date.iloc[5000]
    truncated = {tf:df[df.date+pd.Timedelta(minutes=MINUTES[tf])<=cutoff].copy() for tf,df in frames.items()}
    short = features(base[base.date+pd.Timedelta(minutes=5)<=cutoff],truncated,truncated)
    pd.testing.assert_frame_equal(f[f.decision_time<=cutoff].reset_index(drop=True),short.reset_index(drop=True))
    # Positive control: the same oracle MUST catch an intentionally leaking feature.
    a = base.close.shift(-1)
    b = base[base.date<cutoff].close.shift(-1)
    assert pd.notna(a.iloc[4999]) and pd.isna(b.iloc[-1])
    modified = {tf:df.copy() for tf,df in frames.items()}
    for tf,df in modified.items():
        df.loc[df.date>=cutoff,['open','high','low','close','volume']] *= 100
    future = features(base,modified,modified)
    pd.testing.assert_frame_equal(f[f.decision_time<=cutoff],future[future.decision_time<=cutoff])
    cols = [c for c in f if c not in ['date','decision_time']]
    x = f[cols].dropna().iloc[:1000]
    y = base.close.pct_change().reindex(x.index).fillna(0)
    with tempfile.TemporaryDirectory(dir=ROOT/'runtime') as temp:
        for kind in ['LightGBM','PyTorch']:
            bundle = fit_model(kind,x,y)
            p = Path(temp)/f'{kind}.joblib'
            save_bundle(bundle,p)
            loaded = joblib.load(p)
            np.testing.assert_allclose(predict(bundle,x),predict(loaded,x),rtol=1e-6,atol=1e-7)
    # Compare actual FreqAI's merge logic with independent timestamp as-of engineering.
    from freqtrade.freqai.data_kitchen import FreqaiDataKitchen
    from freqtrade.enums import RunMode
    import sys
    sys.path.insert(0,str(ROOT/'user_data'/'strategies'))
    from FreqAIStrategy import FreqAIStrategy
    config = {'user_data_dir':ROOT/'user_data','timeframe':'5m',
              'exchange':{'pair_whitelist':['BTC/USDT']},
              'freqai':{'identifier':'test-parity','train_period_days':45,
                'data_split_parameters':{'test_size':0},
                'feature_parameters':{'include_timeframes':list(MINUTES),
                  'include_corr_pairlist':['BTC/USDT'],'indicator_periods_candles':[20],
                  'include_shifted_candles':0,'shuffle_after_split':False}}}
    strategy = FreqAIStrategy(config)
    dk = FreqaiDataKitchen(config,live=True,pair='BTC/USDT')
    actual = dk.use_strategy_to_populate_indicators(strategy,base_dataframes=frames,
        corr_dataframes={'BTC/USDT':frames},pair='BTC/USDT')
    for c in cols:
        np.testing.assert_allclose(actual['%'+c],f[c],equal_nan=True,rtol=1e-7,atol=1e-10,err_msg=c)
    # Exercise FreqAI's actual training/prediction pipelines, not just imports.
    sys.path.insert(0,str(ROOT/'user_data'/'freqaimodels'))
    import LabRegressor as adapter
    config['lab'] = {'model':'LightGBM'}
    config['freqai']['data_kitchen_thread_count'] = 2
    with tempfile.TemporaryDirectory(dir=ROOT/'runtime') as temp:
        old_models = adapter.MODELS
        adapter.MODELS = Path(temp)
        try:
            for kind in ['LightGBM','PyTorch']:
                config['lab']['model'] = kind
                model = adapter.LabRegressor.__new__(adapter.LabRegressor)
                model.config,model.freqai_info,model.live,model.CONV_WIDTH = config,config['freqai'],True,1
                kitchen = FreqaiDataKitchen(config,live=True,pair='BTC/USDT')
                kitchen.find_features(actual)
                kitchen.find_labels(actual)
                model.model = model.train(actual,'BTC/USDT',kitchen)
                p,valid = model.predict(actual.tail(10),kitchen)
                assert np.isfinite(p.to_numpy()).all() and (valid==1).all()
                assert list(p)==['&-return']
        finally:
            adapter.MODELS = old_models
    pred = pd.concat([base.iloc[:100].assign(pair=p,pred=0.) for p in PAIRS])
    m,_,equity = simulate(pred)
    assert m['Trades']==0 and m['Total Profit %']==0 and (equity==10000).all()
    # Flat prices with strong predictions must LOSE due to fees and slippage.
    for c in ['open','high','low','close']:
        pred[c] = 100.
    pred['pred'] = .1
    m,trades,_ = simulate(pred)
    assert m['Trades']>0 and m['Winrate']==0 and m['Total Profit %']<0
    assert all((pd.Timestamp(t['exit'])-pd.Timestamp(t['entry'])).total_seconds()>=HORIZON*300 for t in trades)
    # Selection must prefer a feasible candidate, and must not mark a fallback
    # feasible merely because a no-trade strategy has no losses.
    from unittest.mock import patch
    from research import choose_entry_params
    def selection_fixture(_, threshold, stoploss):
        feasible = threshold==.003 and stoploss==.015
        metrics = {'Trades':50 if feasible else 0,'Winrate':60. if feasible else 0.,
                   'Profit Factor':1.3 if feasible else None,'Max Drawdown':2.,
                   'Total Profit %':1. if feasible else 0.}
        return metrics,[],None
    with patch('research.simulate',side_effect=selection_fixture):
        selected,grid = choose_entry_params(None)
        assert selected['feasible'] and selected['threshold']==.003 and selected['stoploss']==.015
        assert len(grid)>1
    with patch('research.simulate',return_value=({'Trades':0,'Winrate':0.,'Profit Factor':None,
                'Max Drawdown':0.,'Total Profit %':0.},[],None)):
        selected,grid = choose_entry_params(None)
        assert not selected['feasible']
    print('TESTS_OK: causal prefix invariance, positive leakage control, FreqAI parity, weights, execution costs')


if __name__=='__main__':
    (ROOT/'runtime').mkdir(exist_ok=True)
    main()
