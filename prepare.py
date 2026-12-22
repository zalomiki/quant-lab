"""Write an API-key-free Freqtrade config from the development-selected model."""
from pathlib import Path
import json
from core import ROOT, PAIRS, THREADS, write_json


def main():
    selection = json.loads((ROOT/'reports'/'selection.json').read_text(encoding='utf-8'))
    best = selection['best']
    chosen = selection['models'][best]
    config = {
        '$schema':'https://schema.freqtrade.io/schema.json',
        'bot_name':'quant-lab-paper','initial_state':'running',
        'dry_run':True,'dry_run_wallet':10000,'trading_mode':'spot',
        'max_open_trades':5,'stake_currency':'USDT','stake_amount':'unlimited',
        'tradable_balance_ratio':.99,'fiat_display_currency':'USD',
        'timeframe':'5m','strategy':'FreqAIStrategy','freqaimodel':'LabRegressor',
        'user_data_dir':str(ROOT/'user_data'),
        'datadir':str(ROOT/'user_data'/'data'/'binance'),
        'db_url':'sqlite:///'+(ROOT/'user_data'/'tradesv3.dryrun.sqlite').as_posix(),
        'fee':.001,'cancel_open_orders_on_exit':True,
        'unfilledtimeout':{'entry':10,'exit':10,'unit':'minutes'},
        'entry_pricing':{'price_side':'other','use_order_book':True,'order_book_top':1},
        'exit_pricing':{'price_side':'other','use_order_book':True,'order_book_top':1},
        'exchange':{'name':'binance','key':'','secret':'',
            'ccxt_config':{'enableRateLimit':True},'ccxt_async_config':{'enableRateLimit':True},
            'pair_whitelist':[p+'/USDT' for p in PAIRS],'pair_blacklist':[]},
        'pairlists':[{'method':'StaticPairList'}],
        'telegram':{'enabled':False,'token':'','chat_id':''},
        'internals':{'process_throttle_secs':5,'heartbeat_interval':30},
        'freqai':{'enabled':True,'identifier':f'lab-{best.lower()}-v1',
            'train_period_days':45,'backtest_period_days':1/3,'live_retrain_hours':8,
            'expiration_hours':12,'purge_old_models':2,'save_backtest_models':True,
            'activate_tensorboard':False,'data_kitchen_thread_count':THREADS,
            'feature_parameters':{'include_timeframes':['5m','15m','1h','4h'],
                'include_corr_pairlist':['BTC/USDT'],'include_shifted_candles':0,
                'indicator_periods_candles':[20], 'label_period_candles':12,
                'buffer_train_data_candles':0,'shuffle_after_split':False,
                'principal_component_analysis':False,'DI_threshold':0,
                'use_SVM_to_remove_outliers':False},
            'data_split_parameters':{'test_size':0,'shuffle':False},
            'model_training_parameters':{}},
        'lab':{'model':best,'threshold':chosen['threshold'],'stoploss':chosen['stoploss'],
               'features':chosen['features'],'research_slippage_per_side':.0005,
               'validation_status':selection.get('validation_status','initial experiment')}
    }
    write_json(ROOT/'config.json',config)
    (ROOT/'runtime').mkdir(exist_ok=True)
    (ROOT/'user_data'/'logs').mkdir(exist_ok=True)
    print('CONFIG_OK',best)


if __name__=='__main__':
    main()
