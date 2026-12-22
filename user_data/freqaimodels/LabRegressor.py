from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

import pandas as pd
from datasieve.pipeline import Pipeline
from datasieve.transforms import SKLearnWrapper
from sklearn.preprocessing import FunctionTransformer
from freqtrade.freqai.base_models.BaseRegressionModel import BaseRegressionModel
from core import fit_model, save_bundle, BundlePredictor, MODELS, write_json, HORIZON


class LabRegressor(BaseRegressionModel):
    """FreqAI lifecycle with training-only scaling inside the shared model."""
    def define_data_pipeline(self, threads=-1):
        return Pipeline([('identity',SKLearnWrapper(FunctionTransformer()))])

    def define_label_pipeline(self, threads=-1):
        return Pipeline([('identity',SKLearnWrapper(FunctionTransformer()))])

    def train(self, unfiltered_df, pair, dk, **kwargs):
        # Defend even if targets were calculated before slicing a training window.
        df = unfiltered_df.copy()
        cutoff = df.date.max() - pd.Timedelta(minutes=5*(HORIZON+1))
        df = df[df.date < cutoff]
        return super().train(df,pair,dk,**kwargs)

    def fit(self, data_dictionary, dk, **kwargs):
        kind = self.config['lab']['model']
        bundle = fit_model(kind,data_dictionary['train_features'],data_dictionary['train_labels'].iloc[:,0])
        path = MODELS/'live_export'/kind/f'{dk.pair.split("/")[0]}.joblib'
        save_bundle(bundle,path)
        write_json(MODELS/'live_export'/f'{dk.pair.split("/")[0]}_training.json',
            {'trained_at':pd.Timestamp.now(tz='UTC'),'kind':kind,'weights':str(path),
             'rows':len(data_dictionary['train_features']), 'features':bundle['columns']})
        return BundlePredictor(bundle)
