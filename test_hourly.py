"""Small executable correctness controls; no test-market data is loaded."""
import numpy as np
import pandas as pd
from unittest.mock import patch
import hourly as h


def main():
    rng = np.random.default_rng(8)
    dates = pd.date_range('2025-01-01',periods=3000,freq='1h',tz='UTC')
    c = 100*np.exp(rng.normal(0,.005,len(dates)).cumsum())
    base = pd.DataFrame({'date':dates,'open':c,'close':c*1.001,'high':c*1.01,'low':c*.99,'volume':10.})
    frames = {'1h':base}
    for tf in ['4h','1d']:
        frames[tf] = base.set_index('date').resample('1D' if tf=='1d' else tf).agg({'open':'first','high':'max',
            'low':'min','close':'last','volume':'sum'}).reset_index()
    whole = h.feature_frame(frames,frames)
    cutoff = dates[2400]+pd.Timedelta(hours=1)
    trunc = {tf:f[f.date+pd.Timedelta(days=1) <= cutoff].copy() if tf=='1d'
        else f[f.date+pd.Timedelta(tf)<=cutoff].copy() for tf,f in frames.items()}
    prefix = h.feature_frame(trunc,trunc)
    pd.testing.assert_frame_equal(whole.iloc[:len(prefix)].reset_index(drop=True),prefix)
    # A deliberately future-shifted feature must fail the same prefix test.
    leaking = whole['1h_momentum_1'].shift(-1).iloc[:len(prefix)]
    assert leaking.iloc[-1]!=prefix['1h_momentum_1'].shift(-1).iloc[-1]
    toy = base.iloc[:25].copy()
    toy[['open','close','high','low']] = [100.,100.,101.,99.]
    toy['stop_distance'],toy['take_distance'] = .01,.022
    toy.loc[1,['high','low']] = [110.,90.]
    j,ret,label,reason = h.outcome(toy,0)
    assert j==1 and reason=='stop' and ret<-.01 and label==0
    toy.loc[1,['high','low']] = [101.,100.]
    toy.loc[2,['high','low']] = [110.,100.]
    assert h.outcome(toy,0)[2:]==(1,'take')
    toy[['high','low']] = [100.01,100.]
    toy['stop_distance'],toy['take_distance'] = .1,.2
    assert -.0031<h.outcome(toy,0)[1]<-.0029
    labels = h.targets(toy)
    assert labels.target.tail(18).isna().all()
    assert labels.label_end.iloc[0]==dates[0]+pd.Timedelta(hours=19)
    # Temporal isolation is asserted from data passed to each classifier.
    training = whole.dropna(subset=h.COLS+['atr_floor']).copy()
    training['label_end'] = training.date+pd.Timedelta(hours=19)
    training['target'],training['net_target'] = 0,1
    deploy = dates[-1]+pd.Timedelta(hours=20)
    training = training[training.label_end<deploy]
    with patch('hourly.classifier',return_value=.2):
        bundle = h.train_pair(training,deploy)
    assert pd.Timestamp(bundle['primary_end'])<pd.Timestamp(bundle['meta_start'])
    bad = training.copy()
    bad.loc[bad.index[-1],'label_end'] = deploy
    try:
        h.train_pair(bad,deploy)
        raise RuntimeError('Purge negative control was accepted')
    except AssertionError:
        pass
    # Exercise actual FreqAI multiframe merge AND adapter; features must match research.
    import sys
    import tempfile
    from pathlib import Path
    from freqtrade.freqai.data_kitchen import FreqaiDataKitchen
    from freqtrade.enums import RunMode
    sys.path.insert(0,str(h.ROOT/'user_data'/'strategies'))
    sys.path.insert(0,str(h.ROOT/'user_data'/'freqaimodels'))
    from HourlyRegimeStrategy import HourlyRegimeStrategy
    import HourlyMeta as adapter
    config = {'user_data_dir':h.ROOT/'user_data','timeframe':'1h',
        'exchange':{'pair_whitelist':['BTC/USDT']},
        'freqai':{'identifier':'hourly-synthetic-test','train_period_days':46,
            'data_kitchen_thread_count':2,'data_split_parameters':{'test_size':0},
            'feature_parameters':{'include_timeframes':['1h','4h','1d'],
                'include_corr_pairlist':['BTC/USDT'],'indicator_periods_candles':[14],
                'include_shifted_candles':0,'shuffle_after_split':False}}}
    strategy = HourlyRegimeStrategy(config)
    strategy.dp = type('DP',(),{'runmode':RunMode.DRY_RUN})()
    kitchen = FreqaiDataKitchen(config,live=True,pair='BTC/USDT')
    actual = kitchen.use_strategy_to_populate_indicators(strategy,
        corr_dataframes={'BTC/USDT':frames},base_dataframes=frames,pair='BTC/USDT')
    for col in h.COLS:
        np.testing.assert_allclose(actual['%'+col],whole[col],equal_nan=True,rtol=1e-7,atol=1e-10,err_msg=col)
    np.testing.assert_allclose(actual.atr_floor,whole.atr_floor,equal_nan=True)
    assert (actual.regime==whole.regime).all()
    with tempfile.TemporaryDirectory(dir=h.ROOT/'runtime') as temp:
        old_weights,old_write = adapter.WEIGHTS,adapter.write
        adapter.WEIGHTS = Path(temp)
        adapter.write = lambda *args,**kwargs:None
        try:
            model = adapter.HourlyMeta.__new__(adapter.HourlyMeta)
            model.config,model.freqai_info,model.live,model.CONV_WIDTH = config,config['freqai'],True,1
            kitchen.find_features(actual)
            kitchen.find_labels(actual)
            model.model = model.train(actual,'BTC/USDT',kitchen)
            predicted,valid = model.predict(actual.tail(10),kitchen)
            assert np.isfinite(predicted.to_numpy()).all() and (valid==1).all()
            assert set(predicted)=={'&-primary','&-meta'}
        finally:
            adapter.WEIGHTS,adapter.write = old_weights,old_write
    print('HOURLY_TESTS_OK')


if __name__=='__main__':
    main()
