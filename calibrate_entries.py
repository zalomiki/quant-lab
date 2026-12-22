"""Reuse saved causal predictions; archive original results and disclose retuning."""
from pathlib import Path
import json
import shutil

import pandas as pd

from core import ROOT, REPORTS, simulate, write_json
from research import choose_entry_params


def main():
    archive = REPORTS/'before-entry-v2'
    archive.mkdir(exist_ok=True)
    names = ['selection.json','comparison.json','comparison.csv','protocol.json']
    names += [f'{kind}_holdout_{suffix}.csv' for kind in ['LightGBM','PyTorch'] for suffix in ['trades','equity']]
    for name in names:
        destination = archive/name
        if not destination.exists():
            shutil.copy2(REPORTS/name,destination)
    baseline = json.loads((archive/'selection.json').read_text(encoding='utf-8'))
    split = pd.Timestamp('2026-11-22',tz='UTC')
    end = pd.Timestamp('2026-12-22',tz='UTC')
    selection, table = {}, []
    for kind in ['LightGBM','PyTorch']:
        predictions = pd.read_feather(REPORTS/f'{kind}_predictions.feather')
        dev = predictions[predictions.date<split]
        chosen,candidates = choose_entry_params(dev)
        pd.DataFrame([{**c['metrics'],'threshold':c['threshold'],'stoploss':c['stoploss'],
                      'feasible':c['feasible'],'score':c['score']} for c in candidates]).to_csv(
            REPORTS/f'{kind}_entry_grid.csv',index=False)
        selection[kind] = {**baseline['models'][kind], 'threshold':chosen['threshold'],
            'stoploss':chosen['stoploss'],'development':chosen['metrics'],
            'frequency_target_met_on_development':chosen['feasible'],
            'candidate_count':len(candidates)}
        holdout = predictions[(predictions.date>=split)&(predictions.date<end)]
        metrics,trades,equity = simulate(holdout,chosen['threshold'],chosen['stoploss'])
        table.append({'Model':kind,**metrics})
        pd.DataFrame(trades).to_csv(REPORTS/f'{kind}_holdout_trades.csv',index=False)
        equity.rename('equity').to_csv(REPORTS/f'{kind}_holdout_equity.csv')
        print(kind,'DEVELOPMENT',chosen,flush=True)
        print(kind,'RETROSPECTIVE',metrics,flush=True)
    feasible = [k for k,v in selection.items() if v['frequency_target_met_on_development']]
    # If nothing meets development acceptance, still rank transparently; this is
    # an experimental paper candidate, never a claim of a validated winner.
    def rank(kind):
        m = selection[kind]['development']
        return m['Total Profit %']-.20*m['Max Drawdown']
    best = max(feasible or list(selection),key=rank)
    write_json(REPORTS/'selection.json',{'best':best,'models':selection,
        'selection_basis':'development only; saved predictions, no retraining',
        'validation_status':'EXPERIMENTAL: previously viewed holdout; no new independent holdout',
        'development_target_met':bool(feasible)})
    pd.DataFrame(table).to_csv(REPORTS/'comparison.csv',index=False)
    write_json(REPORTS/'comparison.json',table)
    protocol = json.loads((archive/'protocol.json').read_text(encoding='utf-8'))
    protocol.update({'entry_revision':'v2','holdout_is_independent':False,
        'disclosure':'Historical 30-day interval was inspected in a threshold/stop grid. '
                     'Reported metrics are retrospective research, not fresh independent OOS.',
        'revised_selection':'fixed grid selected on development, holdout not used in selection score'})
    write_json(REPORTS/'protocol.json',protocol)
    print(pd.DataFrame(table).to_string(index=False),flush=True)
    print('ENTRY_CALIBRATION_FINISHED',best,flush=True)


if __name__=='__main__':
    main()
