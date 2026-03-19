"""
Модуль предобработки данных: очистка, добавление признаков, нормализация.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def handle_missing_values(df, columns=['consumption', 'temperature']):
    """Заполнение пропусков линейной интерполяцией."""
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].interpolate(method='linear', limit_direction='both')
    return df

def remove_outliers_iqr(df, column='consumption', groupby='object_id', multiplier=1.5):
    """Удаление выбросов по межквартильному размаху."""
    df = df.copy()
    if groupby:
        groups = df.groupby(groupby)
        filtered = []
        for name, group in groups:
            Q1 = group[column].quantile(0.25)
            Q3 = group[column].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - multiplier * IQR
            upper = Q3 + multiplier * IQR
            filtered.append(group[(group[column] >= lower) & (group[column] <= upper)])
        df = pd.concat(filtered, ignore_index=True)
    else:
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - multiplier * IQR
        upper = Q3 + multiplier * IQR
        df = df[(df[column] >= lower) & (df[column] <= upper)]
    return df

def add_time_features(df, datetime_col='timestamp'):
    """Добавление временных признаков."""
    df = df.copy()
    df['hour'] = df[datetime_col].dt.hour
    df['dayofweek'] = df[datetime_col].dt.dayofweek
    df['month'] = df[datetime_col].dt.month
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    return df

def add_weather_features(df):
    """Добавление признаков на основе температуры."""
    df = df.copy()
    df['temp_lag_1'] = df['temperature'].shift(1)
    df['temp_lag_24'] = df['temperature'].shift(24)
    df['temp_squared'] = df['temperature'] ** 2
    return df

def create_lag_features(df, column='consumption', lags=[1, 2, 24, 48, 168]):
    """Создание лаговых признаков."""
    df = df.copy()
    for lag in lags:
        df[f'lag_{lag}'] = df[column].shift(lag)
    return df

def normalize_features(df, feature_cols, scaler_type='standard', fit_scaler=True, scaler=None):
    """Нормализация признаков."""
    df = df.copy()
    if scaler is None:
        if scaler_type == 'standard':
            scaler = StandardScaler()
        else:
            scaler = MinMaxScaler()
    if fit_scaler:
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
    else:
        df[feature_cols] = scaler.transform(df[feature_cols])
    return df, scaler

def preprocess_pipeline(df, cfg, fit_scaler=True, scaler=None):
    """
    Полный конвейер предобработки.
    Возвращает обработанный df и scaler.
    Сохраняет оригинальную колонку 'is_anomaly', если она присутствует.
    """
    meta_cols = ['is_anomaly', 'premises_type', 'residents', 'normative']
    existing_meta = [col for col in meta_cols if col in df.columns]
    meta_data = df[existing_meta].copy() if existing_meta else None

    # Сохраняем оригинальные колонки, которые не должны изменяться
    original_anomaly = df['is_anomaly'].copy() if 'is_anomaly' in df.columns else None

    df = handle_missing_values(df)
    if cfg.REMOVE_OUTLIERS_IQR:
        df = remove_outliers_iqr(df, column='consumption', groupby=cfg.IQR_GROUPBY)
    df = add_time_features(df)
    df = add_weather_features(df)
    df = create_lag_features(df, column='consumption', lags=[1, 2, 24, 48, 168])

    if cfg.NORMALIZE:
        features_to_norm = [col for col in cfg.FORECAST_FEATURES if col in df.columns]
        df, scaler = normalize_features(df, features_to_norm, scaler_type=cfg.SCALER,
                                        fit_scaler=fit_scaler, scaler=scaler)

    # Возвращаем колонку с аномалиями, если она была
    if original_anomaly is not None:
        df['is_anomaly'] = original_anomaly
    if meta_data is not None:
        for col in existing_meta:
            df[col] = meta_data[col].values
    return df, scaler