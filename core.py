"""Shared causal features, estimators and execution rules for research and FreqAI."""
from pathlib import Path
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'user_data' / 'data' / 'binance'
MODELS = ROOT / 'user_data' / 'models'
REPORTS = ROOT / 'reports'
PAIRS = ['BTC', 'ETH', 'SOL', 'BNB', 'XRP']
MINUTES = {'5m': 5, '15m': 15, '1h': 60, '4h': 240}
HORIZON = 12
THREADS = max(1, min(4, (os.cpu_count() or 2) // 2))
torch.set_num_threads(THREADS)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
PARAMS = {'n_estimators': 60, 'num_leaves': 15, 'max_depth': 5,
          'learning_rate': .04, 'min_child_samples': 120,
          'reg_lambda': 5., 'verbosity': -1, 'n_jobs': THREADS, 'random_state': 42}


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def indicators(df):
    d = df.copy().sort_values('date').reset_index(drop=True)
    c, h, l, v = [d[k].astype(float) for k in ['close','high','low','volume']]
    result = pd.DataFrame({'date': pd.to_datetime(d.date, utc=True)})
    for n in [1, 3, 12]:
        result[f'momentum_{n}'] = c.pct_change(n, fill_method=None)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    result['atr14'] = tr.rolling(14).mean() / c
    result['bb_width20'] = 4 * c.rolling(20).std() / c.rolling(20).mean()
    result['bb_position20'] = (c-c.rolling(20).mean()) / c.rolling(20).std().replace(0, np.nan)
    # OHLCV-derived signed-volume proxy; not actual order-book imbalance.
    clv = (2*c-h-l) / (h-l).replace(0, np.nan)
    result['volume_imbalance14'] = (clv.fillna(0)*v).rolling(14).sum() / v.rolling(14).sum().replace(0,np.nan)
    result['relative_volume20'] = v / v.rolling(20).mean().replace(0,np.nan)
    return result


def features(base, frames, btc):
    """Date denotes candle OPEN; higher frames become available only at their CLOSE.

    A full extra source-candle lag is intentional. No backward filling, centered
    windows or whole-sample statistics are used.
    """
    result = pd.DataFrame({'date': pd.to_datetime(base.date, utc=True)})
    result['decision_time'] = result.date + pd.Timedelta(minutes=5)
    result = result.sort_values('decision_time')
    for tf, minutes in MINUTES.items():
        own, benchmark = indicators(frames[tf]), indicators(btc[tf])
        benchmark = benchmark[['date','momentum_12']].rename(columns={'momentum_12':'btc_momentum'})
        own = own.merge(benchmark, on='date', how='left', validate='one_to_one')
        own['relative_strength_btc'] = own.momentum_12 - own.btc_momentum
        own = own.drop(columns='btc_momentum')
        cols = [c for c in own if c != 'date']
        own[cols] = own[cols].shift(1)
        own['decision_time'] = own.date + pd.Timedelta(minutes=minutes)
        own = own.drop(columns='date').rename(columns={c:f'{tf}_{c}' for c in cols})
        result = pd.merge_asof(result, own.sort_values('decision_time'), on='decision_time', direction='backward', tolerance=pd.Timedelta(minutes=minutes))
    hour = result.decision_time.dt.hour + result.decision_time.dt.minute/60
    dow = result.decision_time.dt.dayofweek
    for name, values, period in [('hour',hour,24), ('weekday',dow,7)]:
        result[f'{name}_sin'] = np.sin(2*np.pi*values/period)
        result[f'{name}_cos'] = np.cos(2*np.pi*values/period)
    return result.replace([np.inf,-np.inf],np.nan)


def load_frames(pair):
    return {tf: pd.read_feather(DATA / f'{pair}_USDT-{tf}.feather') for tf in MINUTES}


def network(n):
    return torch.nn.Sequential(torch.nn.Linear(n,32), torch.nn.ReLU(),
                               torch.nn.Linear(32,16), torch.nn.ReLU(), torch.nn.Linear(16,1))


def fit_model(kind, x, y):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if kind == 'LightGBM':
        model = LGBMRegressor(**PARAMS).fit(x, y)
        return {'kind':kind, 'model':model, 'columns':list(x.columns)}
    scaler = StandardScaler()
    a = scaler.fit_transform(x).astype('float32')
    # Target scaling is fitted on training data only and persisted.
    mean, std = float(np.mean(y)), max(float(np.std(y)), 1e-5)
    target = ((np.asarray(y)-mean)/std).astype('float32')[:,None]
    xx, yy = torch.as_tensor(a,device=DEVICE), torch.as_tensor(target,device=DEVICE)
    model = network(a.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    model.train()
    for _ in range(6):
        order = torch.randperm(len(xx),device=DEVICE)
        for batch in order.split(1024):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(xx[batch]), yy[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    return {'kind':kind, 'model':model.cpu(), 'scaler':scaler, 'mean':mean,
            'std':std, 'columns':list(x.columns)}


def predict(bundle, x):
    x = x[bundle['columns']]
    if bundle['kind'] == 'LightGBM':
        return bundle['model'].predict(x)
    a = bundle['scaler'].transform(x).astype('float32')
    with torch.no_grad():
        return bundle['model'](torch.from_numpy(a)).numpy().ravel()*bundle['std']+bundle['mean']


def save_bundle(bundle, path):
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if bundle['kind'] == 'PyTorch':
        torch.save(bundle['model'].state_dict(), path.with_suffix('.pt'))
    else:
        bundle['model'].booster_.save_model(str(path.with_suffix('.txt')))
    joblib.dump(bundle, path)


class BundlePredictor:
    """Picklable FreqAI adapter for the exact same research estimator."""
    def __init__(self, bundle):
        self.bundle = bundle
        self.feature_names_in_ = np.array(bundle['columns'])
        self.n_features_in_ = len(self.feature_names_in_)

    def predict(self, x):
        return predict(self.bundle, x)


def simulate(predictions, threshold=.004, stoploss=.025, slippage=.0005, fee=.001):
    """Five independent 20% sleeves, one position per pair, conservative OHLC stops.

    Signal at t close, entry at t+1 open, exit at entry+12 bars open or stop.
    Equity is marked to market each 5m including estimated liquidation costs.
    Never invests proceeds from another pair or uses leverage.
    """
    trades, curves = [], []
    for pair in PAIRS:
        df = predictions[predictions.pair == pair].sort_values('date').reset_index(drop=True)
        cash, position, entry, entry_i = 2000., 0., 0., 0
        curve = []
        for i, row in enumerate(df.itertuples()):
            if position and i-entry_i >= HORIZON:
                proceeds = position * row.open*(1-slippage)*(1-fee)
                trades.append({'pair':pair,'entry':str(df.date.iloc[entry_i]), 'exit':str(row.date), 'profit':proceeds-entry, 'reason':'horizon'})
                cash, position = proceeds, 0.
            # Predictions on row i-1 are available before row i opens.
            if not position and i > 0 and i + HORIZON < len(df) and df.pred.iloc[i-1] > threshold:
                entry, entry_i = cash, i
                price = row.open*(1+slippage)
                position, cash = cash/(price*(1+fee)), 0.
                stop = price*(1-stoploss)
            if position and row.low <= stop:
                price = min(row.open,stop)*(1-slippage)
                proceeds = position*price*(1-fee)
                trades.append({'pair':pair,'entry':str(df.date.iloc[entry_i]),'exit':str(row.date),'profit':proceeds-entry,'reason':'stop'})
                cash, position = proceeds, 0.
            if i == len(df)-1 and position:
                proceeds = position*row.close*(1-slippage)*(1-fee)
                trades.append({'pair':pair,'entry':str(df.date.iloc[entry_i]),'exit':str(row.date),'profit':proceeds-entry,'reason':'end'})
                cash,position = proceeds,0.
            curve.append(cash+position*row.close*(1-slippage)*(1-fee))
        curves.append(pd.Series(curve,index=df.date,name=pair))
    equity = pd.concat(curves,axis=1).sum(axis=1)
    equity = pd.concat([pd.Series([10000.], index=[equity.index[0]-pd.Timedelta(minutes=5)]),equity])
    profit = np.array([t['profit'] for t in trades])
    loss = -profit[profit<0].sum()
    metrics = {'Trades':len(trades), 'Winrate':float(100*(profit>0).mean()) if len(profit) else 0.,
               'Profit Factor':float(profit[profit>0].sum()/loss) if loss>0 else None,
               'Max Drawdown':float(100*(1-equity/equity.cummax()).max()),
               'Total Profit %':float(100*(equity.iloc[-1]/10000-1))}
    return metrics, trades, equity
