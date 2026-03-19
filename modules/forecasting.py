"""
Модуль прогнозирования нагрузки с использованием LightGBM (или других моделей).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb
import joblib

class ForecastingModel:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None
        self.features = None

    def train(self, df, target='consumption'):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def save(self, path):
        joblib.dump(self.model, path)

    def load(self, path):
        self.model = joblib.load(path)

class LightGBMModel(ForecastingModel):
    def train(self, df, target='consumption'):
        features = [f for f in self.cfg.FORECAST_FEATURES if f in df.columns]
        df_ml = df.dropna(subset=features + [target])
        X = df_ml[features]
        y = df_ml[target]
        train_data = lgb.Dataset(X, y)
        params = self.cfg.FORECAST_PARAMS['lightgbm']
        self.model = lgb.train(params, train_data, num_boost_round=100)
        self.features = features
        return self

    def predict(self, X):
        return self.model.predict(X)

class RandomForestModel(ForecastingModel):
    def train(self, df, target='consumption'):
        features = [f for f in self.cfg.FORECAST_FEATURES if f in df.columns]
        df_ml = df.dropna(subset=features + [target])
        X = df_ml[features]
        y = df_ml[target]
        params = self.cfg.FORECAST_PARAMS['random_forest']
        self.model = RandomForestRegressor(**params)
        self.model.fit(X, y)
        self.features = features
        return self

    def predict(self, X):
        return self.model.predict(X)

def create_forecasting_model(cfg):
    model_type = cfg.FORECAST_MODEL
    if model_type == 'lightgbm':
        return LightGBMModel(cfg)
    elif model_type == 'random_forest':
        return RandomForestModel(cfg)
    else:
        raise ValueError(f"Неизвестный тип модели: {model_type}")

def evaluate_forecast(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return {'MAE': mae, 'RMSE': rmse}