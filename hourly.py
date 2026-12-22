"""Causal 1h triple-barrier / temporal meta-labeling research and shared live logic."""
from pathlib import Path
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from ta.trend import ADXIndicator

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'user_data'/'data'/'binance'
OUT = ROOT/'reports'/'hourly'
WEIGHTS = ROOT/'user_data'/'models'/'hourly'
PAIRS = ['BTC','ETH','SOL','BNB','XRP']
SPLIT = pd.Timestamp('2026-11-01',tz='UTC')
END = pd.Timestamp('2026-12-22',tz='UTC')
DEV_START = SPLIT-pd.Timedelta(days=52)
HORIZON = 18
FEE, SLIP = .001, .0005
BASE_PARAMS = dict(n_estimators=60,num_leaves=7,max_depth=3,min_child_samples=40,
    learning_rate=.05,reg_lambda=10.,verbosity=-1,n_jobs=2,random_state=42)
COLS = [f'{tf}_{name}' for tf in ['1h','4h','1d'] for name in
    ['momentum_1','momentum_6','momentum_12','atr','adx','imbalance','relative_volume','relative_btc']]


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()


def indicators(frame):
    d = frame.sort_values('date').reset_index(drop=True)
    c,h,l,v = [d[k].astype(float) for k in ['close','high','low','volume']]
    f = pd.DataFrame({'date':pd.to_datetime(d.date,utc=True)})
    for n in [1,6,12]:
        f[f'momentum_{n}'] = c.pct_change(n,fill_method=None)
    tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    f['atr'] = tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/c
    f['adx'] = ADXIndicator(h,l,c,window=14).adx() if len(d)>=28 else np.nan
    f['imbalance'] = (((2*c-h-l)/(h-l).replace(0,np.nan)).fillna(0)*v).rolling(14).sum()/v.rolling(14).sum()
    f['relative_volume'] = v/v.rolling(30).mean()
    return f


def feature_frame(frames, btc):
    """Signal timestamp is base OPEN; decision at its CLOSE. All joins use CLOSE."""
    base = frames['1h'].sort_values('date').reset_index(drop=True).copy()
    base['date'] = pd.to_datetime(base.date,utc=True)
    result = base.copy()
    result['decision'] = base.date+pd.Timedelta(hours=1)
    for tf,hours in [('1h',1),('4h',4),('1d',24)]:
        own = indicators(frames[tf])
        bench = indicators(btc[tf])[['date','momentum_12']].rename(columns={'momentum_12':'btc'})
        own = own.merge(bench,on='date',validate='one_to_one',how='left')
        own['relative_btc'] = own.momentum_12-own.pop('btc')
        own['decision'] = own.pop('date')+pd.Timedelta(hours=hours)
        own = own.rename(columns={c:f'{tf}_{c}' for c in own if c!='decision'})
        result = pd.merge_asof(result.sort_values('decision'),own.sort_values('decision'),
            on='decision',direction='backward',tolerance=pd.Timedelta(hours=hours-1e-6))
    # Rolling threshold uses only PREVIOUS closed hourly candles, never full-sample quantiles.
    result['atr_floor'] = result['1h_atr'].shift(1).rolling(720,min_periods=720).quantile(.4)
    result['regime'] = ((result['1h_adx']>=20)&(result['4h_adx']>=20)&
        (result['1h_atr']>=result.atr_floor)&(2.2*result['1h_atr']>=.003)).astype(int)
    result['stop_distance'] = result['1h_atr']
    result['take_distance'] = np.maximum(2.2*result['1h_atr'],.012)
    return result.replace([np.inf,-np.inf],np.nan)


def outcome(frame, signal_i):
    """Stop first on ambiguous bars; entry/slippage, stop gaps and both fees included."""
    signal = frame.iloc[signal_i]
    entry_i = signal_i+1
    price = float(frame.open.iloc[entry_i])*(1+SLIP)
    stop = price*(1-float(signal.stop_distance))
    take = price*(1+float(signal.take_distance))
    for j in range(entry_i,min(entry_i+HORIZON,len(frame))):
        bar = frame.iloc[j]
        if bar.low<=stop:
            return j,min(float(bar.open),stop)*(1-SLIP)/(price*(1+FEE))*(1-FEE)-1,0,'stop'
        if bar.high>=take:
            return j,take*(1-SLIP)/(price*(1+FEE))*(1-FEE)-1,1,'take'
    j = min(entry_i+HORIZON-1,len(frame)-1)
    return j,float(frame.close.iloc[j])*(1-SLIP)/(price*(1+FEE))*(1-FEE)-1,0,'horizon'


def targets(frame):
    f = frame.copy()
    f['target'],f['net_target'] = np.nan,np.nan
    f['label_end'] = pd.NaT
    f['label_end'] = pd.to_datetime(f.label_end,utc=True)
    for i in range(len(f)-HORIZON):
        if not np.isfinite(f.stop_distance.iloc[i]) or f.stop_distance.iloc[i]<=0:
            continue
        j,ret,label,_ = outcome(f,i)
        f.loc[i,['target','net_target']] = [label,int(ret>0)]
        # Conservative full horizon purge, even if barrier hit earlier.
        f.loc[i,'label_end'] = f.date.iloc[i]+pd.Timedelta(hours=HORIZON+1)
    return f


def classifier(x,y):
    if len(x)<60 or pd.Series(y).nunique()<2:
        return float(pd.Series(y).mean()) if len(y) else 0.
    return LGBMClassifier(**BASE_PARAMS).fit(x,y.astype(int))


def probability(model,x):
    return np.full(len(x),model) if isinstance(model,float) else model.predict_proba(x)[:,1]


def train_pair(training, deployment):
    """Primary 30d then unseen 15d meta segment, embargo 19h; NO refit on meta."""
    assert (training.label_end<deployment).all()
    boundary = deployment-pd.Timedelta(days=15)
    primary_rows = training[training.label_end<boundary]
    meta_rows = training[training.date>=boundary].copy()
    assert not len(primary_rows) or primary_rows.label_end.max()<boundary
    primary = classifier(primary_rows[COLS],primary_rows.target)
    meta_rows['primary_p'] = probability(primary,meta_rows[COLS])
    # Every candidate considered by calibration (p>=.1) has temporal meta coverage.
    candidates = meta_rows[meta_rows.primary_p>=.1]
    meta = classifier(candidates[COLS+['primary_p']],candidates.net_target)
    return {'primary':primary,'meta':meta,'deployment':str(deployment),
        'primary_end':str(primary_rows.label_end.max()),'meta_start':str(boundary),
        'training_end':str(training.label_end.max()),'rows':len(training),
        'meta_rows':len(candidates)}


def predict(bundle,frame):
    p = probability(bundle['primary'],frame[COLS])
    x = frame[COLS].copy()
    x['primary_p'] = p
    return p,probability(bundle['meta'],x)


class HourlyPredictor:
    """Stable-module, picklable two-output adapter for FreqAI."""
    def __init__(self,bundle,columns):
        self.bundle = bundle
        self.feature_names_in_ = np.array(columns)
        self.n_features_in_ = len(columns)

    def predict(self,x):
        frame = x.rename(columns=lambda c:c.removeprefix('%'))
        return np.column_stack(predict(self.bundle,frame))


def load_data(end):
    frames = {}
    for pair in PAIRS:
        hourly = pd.read_feather(DATA/f'{pair}_USDT-1h.feather')
        hourly = hourly[hourly.date+pd.Timedelta(hours=1)<=end].reset_index(drop=True)
        four = pd.read_feather(DATA/f'{pair}_USDT-4h.feather')
        four = four[four.date+pd.Timedelta(hours=4)<=end].reset_index(drop=True)
        # Exact daily context from complete hourly bars, no network or extra package.
        daily = hourly.set_index('date').resample('1D').agg({'open':'first','high':'max',
            'low':'min','close':'last','volume':'sum'})
        count = hourly.set_index('date').resample('1D').size()
        daily = daily[count==24].dropna().reset_index()
        daily.to_feather(DATA/f'{pair}_USDT-1d.feather')
        start = (DEV_START if end==SPLIT else SPLIT)-pd.Timedelta(days=90)
        frames[pair] = {tf:d[d.date>=start].reset_index(drop=True)
            for tf,d in {'1h':hourly,'4h':four,'1d':daily}.items()}
    result = {}
    for pair in PAIRS:
        f = targets(feature_frame(frames[pair],frames['BTC']))
        f['pair'] = pair
        result[pair] = f
    return result


def walk_forward(data,start,end):
    predictions,importance = [],[]
    schedule = pd.date_range(start,end,freq='8h',inclusive='left')
    for n,deploy in enumerate(schedule):
        for pair,frame in data.items():
            train = frame[(frame.date>=deploy-pd.Timedelta(days=45))&
                (frame.label_end<deploy)].dropna(subset=COLS+['target','net_target','atr_floor'])
            test = frame[(frame.date>=deploy)&(frame.date<min(deploy+pd.Timedelta(hours=8),end))].copy()
            test = test.dropna(subset=COLS+['atr_floor'])
            bundle = train_pair(train,deploy)
            test['primary_p'],test['meta_p'] = predict(bundle,test)
            predictions.append(test)
            if hasattr(bundle['primary'],'feature_importances_'):
                v = bundle['primary'].booster_.feature_importance(importance_type='gain')
                importance.append(v/max(1,v.sum()))
        if n%12==0 or n==len(schedule)-1:
            print('HOURLY_FOLD',n+1,'/',len(schedule),str(deploy),flush=True)
    return pd.concat(predictions).sort_values(['date','pair']).reset_index(drop=True),importance


def simulate(predictions,params,mode='full'):
    """Shared cash, hourly MTM incl liquidation costs, <=1% planned stop+cost risk."""
    p = predictions.sort_values(['date','pair']).copy()
    frames = {pair:g.reset_index(drop=True) for pair,g in p.groupby('pair')}
    signals = {}
    for pair,g in frames.items():
        allowed = g.primary_p>=params['primary_threshold']
        if mode in ['regime','full']:
            allowed &= g.regime.eq(1)
        if mode=='full':
            allowed &= g.meta_p>=params['meta_threshold']
        signals[pair] = allowed.to_numpy()
    cash,positions,trades,curve = 10000.,{},[],[]
    dates = sorted(p.date.unique())
    for step,date in enumerate(dates):
        rows = {pair:(g.index[g.date==date][0],g[g.date==date].iloc[0]) for pair,g in frames.items() if (g.date==date).any()}
        equity = cash+sum(pos['qty']*float(rows[pair][1].open)*(1-SLIP)*(1-FEE) for pair,pos in positions.items())
        for pair,(i,row) in rows.items():
            if pair not in positions and i>0 and signals[pair][i-1] and step<len(dates)-1:
                previous = frames[pair].iloc[i-1]
                if row.date-previous.date!=pd.Timedelta(hours=1):
                    continue
                distance = float(previous.stop_distance)
                # Cost-aware planned risk; gaps can still exceed this bound.
                stake = min(cash,equity*.2,equity*.01/(distance+2*(FEE+SLIP)))
                if stake<10 or distance<=0:
                    continue
                entry = float(row.open)*(1+SLIP)
                positions[pair] = {'qty':stake/(entry*(1+FEE)),'cost':stake,
                    'entry':str(date),'stop':entry*(1-distance),
                    'take':entry*(1+float(previous.take_distance)),'step':step,
                    'planned_risk':stake*(distance+2*(FEE+SLIP)),'entry_equity':equity}
                cash-=stake
            pos = positions.get(pair)
            if not pos:
                continue
            price,reason = None,None
            if row.low<=pos['stop']:
                price,reason = min(float(row.open),pos['stop']),'stop'
            elif row.high>=pos['take']:
                price,reason = pos['take'],'take'
            elif step-pos['step']>=HORIZON-1:
                price,reason = float(row.close),'horizon'
            elif step==len(dates)-1:
                price,reason = float(row.close),'end'
            if price is not None:
                proceeds = pos['qty']*price*(1-SLIP)*(1-FEE)
                cash+=proceeds
                trades.append({'pair':pair,'entry':pos['entry'],'exit':str(date),
                    'profit':proceeds-pos['cost'],'reason':reason,'stake':pos['cost'],
                    'planned_risk':pos['planned_risk'],'entry_equity':pos['entry_equity']})
                del positions[pair]
        marked = cash+sum(pos['qty']*float(rows[pair][1].close)*(1-SLIP)*(1-FEE) for pair,pos in positions.items())
        curve.append(marked)
    equity = pd.Series([10000.]+curve,index=[dates[0]-pd.Timedelta(hours=1)]+dates,name='equity')
    profits = np.array([t['profit'] for t in trades])
    loss = -profits[profits<0].sum()
    metrics = {'Trades':len(trades),'Winrate':float(100*(profits>0).mean()) if len(profits) else 0.,
        'Profit Factor':float(profits[profits>0].sum()/loss) if loss>0 else None,
        'Max Drawdown':float(100*(1-equity/equity.cummax()).max()),
        'Total Profit %':float(100*(equity.iloc[-1]/10000-1))}
    return metrics,trades,equity


def research(stage):
    OUT.mkdir(parents=True,exist_ok=True)
    if stage=='development':
        if (OUT/'freeze.json').exists():
            raise RuntimeError('Freeze already exists. Refusing implicit recalibration.')
        data = load_data(SPLIT)  # Physically truncate BEFORE features, labels, calibration.
        pred,importance = walk_forward(data,DEV_START,SPLIT)
        pred.to_feather(OUT/'development_predictions.feather')
        grid = []
        for pt in [.1,.2,.3,.4,.5]:
            for mt in [.35,.45,.55,.65]:
                params = {'primary_threshold':pt,'meta_threshold':mt}
                metrics,_,_ = simulate(pred,params)
                count = metrics['Trades']
                score = metrics['Total Profit %']-.25*metrics['Max Drawdown']-max(25-count,0)*.1-max(count-70,0)*.1
                grid.append({**params,**metrics,'score':score,'frequency_met':25<=count<=70})
        feasible = [g for g in grid if g['frequency_met']]
        chosen = max(feasible or grid,key=lambda x:x['score'])
        rules = {'version':'hourly-v1','primary_threshold':chosen['primary_threshold'],
            'meta_threshold':chosen['meta_threshold'],'adx_min':20,'atr_percentile':.4,
            'atr_history_hours':720,'take_atr':2.2,'take_min':.012,'stop_atr':1.,
            'horizon_hours':18,'fee_per_side':FEE,'slippage_per_side':SLIP,
            'risk_fraction':.01,'max_pair_allocation':.2,'train_days':45,
            'meta_days':15,'retrain_hours':8,'features':COLS,'lgbm':BASE_PARAMS,
            'development_start':str(DEV_START),'development_end_exclusive':str(SPLIT),
            'test_start':str(SPLIT),'test_end_exclusive':str(END),
            'test_calendar_days':int((END-SPLIT).days),'test_status':'retrospective, previously viewed overlap',
            'forward_days':52,'same_bar_policy':'stop-first','primary_no_refit_on_meta':True}
        freeze = {'rules':rules,'sha256':digest(rules),'development':chosen,
            'frozen_at':datetime.now(timezone.utc).isoformat()}
        write(OUT/'freeze.json',freeze)
        pd.DataFrame(grid).to_csv(OUT/'development_grid.csv',index=False)
        pd.Series(np.mean(importance,axis=0),index=COLS,name='development_training_gain').sort_values(ascending=False).to_csv(OUT/'feature_importance.csv')
        print('DEVELOPMENT_FROZEN',freeze['sha256'],chosen,flush=True)
    elif stage=='final':
        freeze = json.loads((OUT/'freeze.json').read_text())
        assert digest(freeze['rules'])==freeze['sha256']
        # Exclusive lock makes a second final evaluation an explicit error.
        with (OUT/'final_once.json').open('x',encoding='utf-8') as f:
            json.dump({'started_at':datetime.now(timezone.utc).isoformat(),'freeze':freeze['sha256']},f)
        pred,_ = walk_forward(load_data(END),SPLIT,END)
        pred.to_feather(OUT/'retrospective_predictions.feather')
        rows = []
        for mode in ['primary','regime','full']:
            metrics,trades,equity = simulate(pred,freeze['rules'],mode)
            rows.append({'Variant':mode,**metrics})
            pd.DataFrame(trades).to_csv(OUT/f'{mode}_trades.csv',index=False)
            equity.to_csv(OUT/f'{mode}_equity.csv')
        write(OUT/'comparison.json',rows)
        pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False)
        print(pd.DataFrame(rows).to_string(index=False),flush=True)
        print('RETROSPECTIVE_FINISHED',flush=True)


def verify():
    freeze = json.loads((OUT/'freeze.json').read_text())
    assert digest(freeze['rules'])==freeze['sha256']
    dev = pd.read_feather(OUT/'development_predictions.feather')
    assert dev.date.max()<SPLIT
    pred = pd.read_feather(OUT/'retrospective_predictions.feather')
    assert pred.date.min()==SPLIT and pred.date.max()<END
    saved = json.loads((OUT/'comparison.json').read_text())
    for row in saved:
        metrics,trades,_ = simulate(pred,freeze['rules'],row['Variant'])
        assert metrics=={k:row[k] for k in metrics}
        assert all(t['planned_risk']<=.010001*t['entry_equity'] for t in trades)
    print('HOURLY_REPORT_OK',flush=True)


def code_check():
    import py_compile
    import subprocess
    for p in ROOT.rglob('*.py'):
        if not any(part in {'.venv','.git','graphify-out','user_data/data','user_data/models'} for part in p.parts):
            py_compile.compile(str(p),doraise=True)
    subprocess.run([sys.executable,'-m','pip','check'],check=True)
    print('HOURLY_CODE_OK')


if __name__=='__main__':
    if sys.argv[1] in ['development','final']:
        research(sys.argv[1])
    elif sys.argv[1]=='verify':
        verify()
    elif sys.argv[1]=='code':
        code_check()
    elif sys.argv[1]=='live':
        from hourly_live import verify_live
        verify_live()
