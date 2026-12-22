"""Purged rolling 45d training / 8h deployment; separate development and holdout."""
from pathlib import Path
import argparse
import time

import numpy as np
import pandas as pd

from core import (ROOT, DATA, MODELS, REPORTS, PAIRS, HORIZON, DEVICE, THREADS,
                  features, load_frames, fit_model, predict, save_bundle, simulate, write_json)

ENTRY_THRESHOLDS = [.0005, .00075, .001, .0015, .002, .0025, .003, .004, .005, .006, .0075, .01]
STOPLOSSES = [.01, .015, .02, .025, .03, .04]
MIN_TRADES, MAX_TRADES, MIN_PF = 30, 80, 1.15


def choose_entry_params(predictions):
    """Select frequent-entry parameters on development data only.

    The count/PF constraint is part of model selection, never evaluated on the
    final holdout. If development has no feasible point, retain the best
    transparent fallback and record that fact rather than fabricating a pass.
    """
    candidates = []
    for threshold in ENTRY_THRESHOLDS:
        for stoploss in STOPLOSSES:
            metrics, _, _ = simulate(predictions, threshold, stoploss)
            pf = metrics['Profit Factor'] if metrics['Profit Factor'] is not None else 0.
            feasible = (MIN_TRADES <= metrics['Trades'] <= MAX_TRADES and pf > MIN_PF)
            if feasible:
                score = metrics['Total Profit %'] - .20 * metrics['Max Drawdown'] + .05 * min(pf, 4.)
            else:
                count_penalty = abs(metrics['Trades'] - 55) / 55.
                pf_penalty = max(0., MIN_PF - pf)
                score = -10. * count_penalty - 10. * pf_penalty + .01 * metrics['Total Profit %']
            candidates.append({'threshold':threshold, 'stoploss':stoploss,
                'metrics':metrics, 'feasible':feasible, 'score':score})
    feasible = [c for c in candidates if c['feasible']]
    selected = max(feasible or candidates, key=lambda c:c['score'])
    return selected, candidates


def run():
    REPORTS.mkdir(exist_ok=True)
    end = pd.Timestamp(__import__('json').loads((DATA/'manifest.json').read_text())['end_exclusive'])
    start = end-pd.Timedelta(days=60)
    split = end-pd.Timedelta(days=30)
    write_json(REPORTS/'protocol.json', {'created':pd.Timestamp.now(tz='UTC'),
        'train_days':45, 'retrain_hours':8, 'development':[start,split], 'holdout':[split,end],
        'label':'next open to open after 12 five-minute bars', 'purge':'label end strictly before deployment',
        'fee_per_side':.001, 'slippage_per_side':.0005, 'capital':10000,
        'selection':'development only; holdout never used to tune or select',
        'device':DEVICE,'threads':THREADS})
    btc = load_frames('BTC')
    datasets = {}
    for pair in PAIRS:
        frames = btc if pair=='BTC' else load_frames(pair)
        base = frames['5m']
        f = features(base, frames, btc)
        cols = [c for c in f if c not in ['date','decision_time']]
        f = f.merge(base[['date','open','high','low','close']],on='date',validate='one_to_one')
        f['target'] = f.open.shift(-(HORIZON+1))/f.open.shift(-1)-1
        f['label_end'] = f.date + pd.Timedelta(minutes=5*(HORIZON+1))
        f['pair'] = pair
        datasets[pair] = f.dropna(subset=cols).reset_index(drop=True)
    parts = {k:[] for k in ['LightGBM','PyTorch']}
    importances = []
    schedule = pd.date_range(start,end,freq='8h',inclusive='left')
    for wi, cutoff in enumerate(schedule):
        for pair in PAIRS:
            df = datasets[pair]
            train = df[(df.date >= cutoff-pd.Timedelta(days=45)) & (df.label_end < cutoff)].dropna(subset=['target'])
            test = df[(df.date >= cutoff) & (df.date < cutoff+pd.Timedelta(hours=8))]
            assert len(train)>10000 and len(test)>0
            assert train.label_end.max() < test.date.min()
            for kind in parts:
                bundle = fit_model(kind, train[cols], train.target)
                out = test[['date','pair','open','high','low','close']].copy()
                out['pred'] = predict(bundle,test[cols])
                parts[kind].append(out)
                if kind=='LightGBM' and cutoff < split:
                    importance = bundle['model'].booster_.feature_importance(importance_type='gain')
                    importances.append(importance/max(importance.sum(),1e-12))
                # These are research-fold weights; live FreqAI has its own current-window weights.
                if wi == len(schedule)-1:
                    save_bundle(bundle,MODELS/'research'/kind/f'{pair}.joblib')
        write_json(REPORTS/'progress.json', {'fold':wi+1,'folds':len(schedule),'cutoff':cutoff})
        print(f'FOLD {wi+1}/{len(schedule)} {cutoff}',flush=True)
    gain = pd.Series(np.mean(importances,axis=0),index=cols).sort_values(ascending=False)
    gain.rename('mean_normalized_training_gain').to_csv(REPORTS/'feature_importance.csv')
    selected_cols = list(gain.head(24).index)
    results, selection = [], {}
    for kind, chunks in parts.items():
        predictions = pd.concat(chunks).sort_values(['date','pair'])
        predictions.to_feather(REPORTS/f'{kind}_predictions.feather')
        dev = predictions[predictions.date < split]
        first,_,_ = simulate(dev)
        threshold, stop = .004,.025
        iteration = 1
        if first['Total Profit %']<0 or first['Max Drawdown']>15:
            # Feature selection is a development-stage decision. Earlier development
            # scores below are tuning scores, never advertised as independent OOS.
            refined = []
            for wi,cutoff in enumerate(schedule):
                for pair in PAIRS:
                    df = datasets[pair]
                    train = df[(df.date>=cutoff-pd.Timedelta(days=45)) & (df.label_end<cutoff)].dropna(subset=['target'])
                    test = df[(df.date>=cutoff) & (df.date<cutoff+pd.Timedelta(hours=8))]
                    bundle = fit_model(kind,train[selected_cols],train.target)
                    out = test[['date','pair','open','high','low','close']].copy()
                    out['pred'] = predict(bundle,test[selected_cols])
                    refined.append(out)
                    if wi==len(schedule)-1:
                        save_bundle(bundle,MODELS/'research'/kind/f'{pair}.joblib')
                print(f'ITERATION2 {kind} {wi+1}/{len(schedule)}',flush=True)
            predictions = pd.concat(refined).sort_values(['date','pair'])
            predictions.to_feather(REPORTS/f'{kind}_predictions.feather')
            dev = predictions[predictions.date<split]
            # Tune only the development segment; never tune on final holdout.
            candidates = []
            for t in [.005,.0075,.01]:
                for s in [.015,.025]:
                    m,_,_ = simulate(dev,t,s)
                    candidates.append((m['Total Profit %']-max(0,m['Max Drawdown']-15),t,s,m))
            _,threshold,stop,second = max(candidates,key=lambda x:x[0])
            iteration=2
            write_json(REPORTS/f'{kind}_iteration2.json',{'first':first,'second':second,
                'threshold':threshold,'stoploss':stop,
                'features':selected_cols,
                'note':'Removed bottom 16 training-gain features; threshold/stop tuning on development only. No holdout tuning.'})
        chosen, candidates = choose_entry_params(dev)
        threshold, stop = chosen['threshold'], chosen['stoploss']
        dev_metrics = chosen['metrics']
        selection[kind] = {'threshold':threshold,'stoploss':stop,'iteration':iteration,
                           'features':selected_cols if iteration==2 else cols,'development':dev_metrics,
                           'frequency_target':{'min_trades':MIN_TRADES,'max_trades':MAX_TRADES,'min_profit_factor':MIN_PF},
                           'frequency_target_met_on_development':chosen['feasible'],
                           'candidate_count':len(candidates)}
        pd.DataFrame([{**c['metrics'], 'threshold':c['threshold'], 'stoploss':c['stoploss'],
                       'feasible':c['feasible'], 'score':c['score']} for c in candidates]).to_csv(
            REPORTS/f'{kind}_entry_grid.csv', index=False)
        metrics,trades,equity = simulate(predictions[predictions.date>=split],threshold,stop)
        results.append({'Model':kind, **metrics})
        pd.DataFrame(trades).to_csv(REPORTS/f'{kind}_holdout_trades.csv',index=False)
        equity.rename('equity').to_csv(REPORTS/f'{kind}_holdout_equity.csv')
    # Best model is chosen using development, NOT whichever won the holdout.
    best = max(selection,key=lambda k:selection[k]['development']['Total Profit %']-max(0,selection[k]['development']['Max Drawdown']-15))
    write_json(REPORTS/'selection.json',{'best':best,'models':selection})
    table = pd.DataFrame(results)
    table.to_csv(REPORTS/'comparison.csv',index=False)
    write_json(REPORTS/'comparison.json',results)
    print(table.to_string(index=False),flush=True)
    print('RESEARCH_OK',flush=True)


if __name__=='__main__':
    run()
