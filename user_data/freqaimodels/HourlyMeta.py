from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

import joblib
import numpy as np
import pandas as pd
from datasieve.pipeline import Pipeline
from datasieve.transforms import SKLearnWrapper
from sklearn.preprocessing import FunctionTransformer
from freqtrade.freqai.base_models.BaseRegressionModel import BaseRegressionModel
from hourly import COLS, WEIGHTS, OUT, train_pair, HourlyPredictor, write


class HourlyMeta(BaseRegressionModel):
    def define_data_pipeline(self,threads=-1):
        return Pipeline([('identity',SKLearnWrapper(FunctionTransformer()))])

    def define_label_pipeline(self,threads=-1):
        return Pipeline([('identity',SKLearnWrapper(FunctionTransformer()))])

    def train(self,unfiltered_df,pair,dk,**kwargs):
        self.deployment = pd.to_datetime(unfiltered_df.date,utc=True).max()+pd.Timedelta(hours=1)
        cutoff = self.deployment-pd.Timedelta(hours=19)
        return super().train(unfiltered_df[unfiltered_df.date<cutoff].copy(),pair,dk,**kwargs)

    def fit(self,data_dictionary,dk,**kwargs):
        x = data_dictionary['train_features']
        f = x.rename(columns=lambda c:c.removeprefix('%')).copy()
        f['date'] = pd.to_datetime(f.pop('epoch'),unit='s',utc=True)
        f['label_end'] = f.date+pd.Timedelta(hours=19)
        y = data_dictionary['train_labels']
        f['target'],f['net_target'] = y['&-primary'].to_numpy(),y['&-meta'].to_numpy()
        f = f[(f.date>=self.deployment-pd.Timedelta(days=45))&(f.label_end<self.deployment)]
        f = f.dropna(subset=COLS+['target','net_target'])
        bundle = train_pair(f,self.deployment)
        coin = dk.pair.split('/')[0]
        path = WEIGHTS/'live'/f'{coin}.joblib'
        path.parent.mkdir(parents=True,exist_ok=True)
        model = HourlyPredictor(bundle,list(x.columns))
        joblib.dump(model,path)
        for name in ['primary','meta']:
            estimator = bundle[name]
            if hasattr(estimator,'booster_'):
                estimator.booster_.save_model(str(path.with_name(f'{coin}_{name}.txt')))
        write(ROOT/'user_data'/'models'/'live_export'/f'{coin}_hourly_training.json',
            {'trained_at':pd.Timestamp.now(tz='UTC'),'kind':'HourlyMeta','weights':str(path),
             'freeze_sha256':self.config.get('lab',{}).get('freeze_sha256'),
             'rows':len(f),'meta_rows':bundle['meta_rows']})
        return model
