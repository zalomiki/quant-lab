from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

import json
import os
import numpy as np
import pandas as pd
from freqtrade.strategy import IStrategy, stoploss_from_absolute
from freqtrade.persistence import Trade
from hourly import COLS, OUT, indicators, targets, digest, write


class HourlyRegimeStrategy(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '1h'
    can_short = False
    process_only_new_candles = True
    startup_candle_count = 750
    minimal_roi = {}
    stoploss = -.25
    use_custom_stoploss = True
    use_exit_signal = True
    position_adjustment_enable = False
    order_types = {'entry':'market','exit':'market','stoploss':'market','stoploss_on_exchange':False}

    def bot_start(self,**kwargs):
        if not self.config.get('dry_run'):
            raise RuntimeError('Hourly experiment is paper-only')
        freeze = json.loads((OUT/'freeze.json').read_text())
        assert digest(freeze['rules'])==freeze['sha256']==self.config['lab']['freeze_sha256']
        self.rules = freeze['rules']

    def feature_engineering_expand_basic(self,dataframe,metadata,**kwargs):
        f = indicators(dataframe)
        for c in f:
            if c!='date':
                dataframe[f'%-{c}'] = f[c].to_numpy()
        dataframe['%-floor'] = f.atr.shift(1).rolling(720,min_periods=720).quantile(.4).to_numpy()
        return dataframe

    def feature_engineering_standard(self,dataframe,metadata,**kwargs):
        # Timestamp.timestamp is independent of pandas datetime storage units.
        dataframe['%epoch'] = dataframe.date.map(lambda d:pd.Timestamp(d).timestamp())
        return dataframe

    def set_freqai_targets(self,dataframe,metadata,**kwargs):
        pair = metadata['pair']
        if any('_gen_' in c for c in dataframe if c.startswith('%')):
            for tf in ['1h','4h','1d']:
                for name in ['momentum_1','momentum_6','momentum_12','atr','adx','imbalance','relative_volume']:
                    dataframe[f'%{tf}_{name}'] = dataframe[f'%-{name}_gen_{pair}_{tf}']
                dataframe[f'%{tf}_relative_btc'] = (dataframe[f'%-momentum_12_gen_{pair}_{tf}']-
                    dataframe[f'%-momentum_12_gen_BTC/USDT_{tf}'])
            dataframe['atr_floor'] = dataframe[f'%-floor_gen_{pair}_1h']
            dataframe = dataframe.drop(columns=[c for c in dataframe if c.startswith('%') and '_gen_' in c])
        dataframe['stop_distance'] = dataframe['%1h_atr']
        dataframe['take_distance'] = np.maximum(2.2*dataframe['%1h_atr'],.012)
        dataframe['regime'] = ((dataframe['%1h_adx']>=20)&(dataframe['%4h_adx']>=20)&
            (dataframe['%1h_atr']>=dataframe.atr_floor)&(2.2*dataframe['%1h_atr']>=.003)).astype(int)
        labelled = targets(dataframe.reset_index(drop=True))
        dataframe['&-primary'] = labelled.target.to_numpy()
        dataframe['&-meta'] = labelled.net_target.to_numpy()
        return dataframe.replace([np.inf,-np.inf],np.nan)

    def populate_indicators(self,dataframe,metadata):
        return self.freqai.start(dataframe,metadata,self)

    def populate_entry_trend(self,dataframe,metadata):
        condition = ((dataframe.do_predict==1)&dataframe.regime.eq(1)&
            (dataframe['&-primary']>=self.rules['primary_threshold'])&
            (dataframe['&-meta']>=self.rules['meta_threshold'])&(dataframe.volume>0))
        dataframe['enter_long'] = 0
        dataframe.loc[condition,['enter_long','enter_tag']] = (1,'hourly_regime_meta')
        return dataframe

    def populate_exit_trend(self,dataframe,metadata):
        dataframe['exit_long'] = 0
        return dataframe

    def confirm_trade_entry(self,pair,**kwargs):
        return not any(t.pair==pair for t in Trade.get_open_trades())

    def signal_atr(self,pair,opened=None):
        f,_ = self.dp.get_analyzed_dataframe(pair,self.timeframe)
        if opened is not None:
            f = f[f.date+pd.Timedelta(hours=1)<=opened]
        return float(f['stop_distance'].iloc[-1]) if len(f) else None

    def order_filled(self,pair,trade,order,current_time,**kwargs):
        if order.ft_order_side==trade.entry_side and trade.get_custom_data('atr') is None:
            value = self.signal_atr(pair,trade.open_date_utc)
            if value is None or not np.isfinite(value) or value<=0:
                raise RuntimeError('Missing causal entry ATR')
            trade.set_custom_data('atr',value)

    def entry_atr(self,pair,trade):
        return trade.get_custom_data('atr') or self.signal_atr(pair,trade.open_date_utc)

    def custom_stoploss(self,pair,trade,current_time,current_rate,current_profit,after_fill,**kwargs):
        atr = self.entry_atr(pair,trade)
        if atr:
            return stoploss_from_absolute(trade.open_rate*(1-atr),current_rate,is_short=False,leverage=1.)
        return None

    def custom_exit(self,pair,trade,current_time,current_rate,current_profit,**kwargs):
        atr = self.entry_atr(pair,trade)
        if atr and current_rate>=trade.open_rate*(1+max(2.2*atr,.012)):
            return 'atr_take'
        if (current_time-trade.open_date_utc).total_seconds()>=18*3600:
            return '18h_horizon'
        return None

    def custom_stake_amount(self,pair,current_time,current_rate,proposed_stake,min_stake,
                            max_stake,leverage,entry_tag,side,**kwargs):
        atr = self.signal_atr(pair)
        if not atr or not np.isfinite(atr) or atr<=0:
            return 0.
        capital = self.wallets.get_total_stake_amount()
        stake = min(max_stake,capital*.2,capital*.01/(atr+.003))
        return stake if min_stake is None or stake>=min_stake else 0.

    def bot_loop_start(self,current_time,**kwargs):
        write(ROOT/'runtime'/'heartbeat.json',{'pid':os.getpid(),'time':current_time,
            'model':'HourlyMeta','timeframe':'1h','threshold':self.rules['primary_threshold'],
            'meta_threshold':self.rules['meta_threshold'],'stoploss':'entry_ATR',
            'freeze_sha256':self.config['lab']['freeze_sha256'],'dry_run':True,
            'free_usdt':self.wallets.get_free('USDT'),'total_usdt':self.wallets.get_total('USDT'),
            'open_trades':[{'id':t.id,'pair':t.pair,'stake':t.stake_amount,'open_rate':t.open_rate}
                for t in Trade.get_open_trades()]})
