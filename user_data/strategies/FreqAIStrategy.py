from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
from freqtrade.strategy import IStrategy
from freqtrade.persistence import Trade
from core import indicators, MINUTES, HORIZON, write_json


class FreqAIStrategy(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = '5m'
    can_short = False
    process_only_new_candles = True
    startup_candle_count = 40
    minimal_roi = {}
    stoploss = -.025
    use_exit_signal = True
    position_adjustment_enable = False
    order_types = {'entry':'market','exit':'market','stoploss':'market','stoploss_on_exchange':False}

    def bot_start(self, **kwargs):
        if not self.config.get('dry_run',False):
            raise RuntimeError('This research strategy is restricted to dry_run=True')
        self.stoploss = -float(self.config['lab']['stoploss'])

    def feature_engineering_expand_basic(self, dataframe, metadata, **kwargs):
        f = indicators(dataframe)
        for col in f:
            if col!='date':
                dataframe[f'%-{col}'] = f[col].shift(1).to_numpy()
        return dataframe

    def feature_engineering_standard(self, dataframe, metadata, **kwargs):
        dt = pd.to_datetime(dataframe.date,utc=True)+pd.Timedelta(minutes=5)
        for name,v,period in [('hour',dt.dt.hour+dt.dt.minute/60,24),('weekday',dt.dt.dayofweek,7)]:
            dataframe[f'%{name}_sin'] = np.sin(2*np.pi*v/period)
            dataframe[f'%{name}_cos'] = np.cos(2*np.pi*v/period)
        return dataframe

    def set_freqai_targets(self, dataframe, metadata, **kwargs):
        pair = metadata['pair']
        # FreqAI appends BTC correlation columns AFTER standard engineering.
        # Canonicalize here, where both own and BTC closed-candle features exist.
        if any('_gen_' in c for c in dataframe if c.startswith('%')):
            own_columns = [c for c in indicators(dataframe) if c!='date']
            for tf in MINUTES:
                for col in own_columns:
                    source = f'%-{col}_gen_{pair}_{tf}'
                    dataframe[f'%{tf}_{col}'] = dataframe[source]
                dataframe[f'%{tf}_relative_strength_btc'] = (
                    dataframe[f'%-momentum_12_gen_{pair}_{tf}']-
                    dataframe[f'%-momentum_12_gen_BTC/USDT_{tf}'])
            dataframe = dataframe.drop(columns=[c for c in dataframe if c.startswith('%') and '_gen_' in c])
        selected = self.config.get('lab',{}).get('features')
        if selected:
            allowed = {'%'+c for c in selected}
            dataframe = dataframe.drop(columns=[c for c in dataframe if c.startswith('%') and c not in allowed])
        dataframe['&-return'] = dataframe.open.shift(-(HORIZON+1))/dataframe.open.shift(-1)-1
        return dataframe.replace([np.inf,-np.inf],np.nan)

    def populate_indicators(self, dataframe, metadata):
        return self.freqai.start(dataframe,metadata,self)

    def populate_entry_trend(self, dataframe, metadata):
        dataframe['enter_long'] = 0
        condition = ((dataframe.do_predict==1) &
                     (dataframe['&-return']>self.config['lab']['threshold']) & (dataframe.volume>0))
        dataframe.loc[condition,['enter_long','enter_tag']] = (1,'ml_closed_candle')
        return dataframe

    def populate_exit_trend(self, dataframe, metadata):
        dataframe['exit_long'] = 0
        return dataframe

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        if (current_time-trade.open_date_utc).total_seconds()>=HORIZON*300:
            return 'horizon'
        return None

    def confirm_trade_entry(self, pair, **kwargs):
        return not any(t.pair==pair for t in Trade.get_open_trades())

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake,
                            min_stake, max_stake, leverage, entry_tag, side, **kwargs):
        # Each pair has an independent compounding sleeve, matching the research simulation.
        realized = sum(t.close_profit_abs or 0 for t in Trade.get_trades_proxy(pair=pair,is_open=False))
        sleeve = (2000.+realized)/1.001
        return min(max_stake,max(0.,sleeve))

    def bot_loop_start(self, current_time, **kwargs):
        import os
        open_trades = Trade.get_open_trades()
        write_json(ROOT/'runtime'/'heartbeat.json', {'pid':os.getpid(),'time':current_time,
            'model':self.config['lab']['model'],'threshold':self.config['lab']['threshold'],
            'stoploss':self.config['lab']['stoploss'],
            'dry_run':self.config.get('dry_run'), 'free_usdt':self.wallets.get_free('USDT'),
            'total_usdt':self.wallets.get_total('USDT'),
            'open_trades':[{'id':t.id,'pair':t.pair,'stake':t.stake_amount,'open_rate':t.open_rate} for t in open_trades]})
