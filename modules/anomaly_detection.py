"""
Модуль обнаружения аномалий в потреблении.
Поддерживает Isolation Forest, One-Class SVM и метод скользящего среднего.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

def detect_anomalies_isolation_forest(df, features=['consumption', 'temperature'],
                                      contamination=0.05, random_state=42):
    model = IsolationForest(contamination=contamination, random_state=random_state)
    df['anomaly'] = model.fit_predict(df[features])
    return df

def detect_anomalies_one_class_svm(df, features=['consumption', 'temperature'],
                                   nu=0.05, kernel='rbf', gamma='auto'):
    model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)
    df['anomaly'] = model.fit_predict(df[features])
    return df

def detect_anomalies_rolling(df, column='consumption', window=24, threshold=3):
    df = df.copy()
    rolling_mean = df[column].rolling(window=window, center=True).mean()
    rolling_std = df[column].rolling(window=window, center=True).std()
    df['z_score'] = (df[column] - rolling_mean) / rolling_std
    df['anomaly'] = np.where(np.abs(df['z_score']) > threshold, -1, 1)
    return df

def detect_anomalies(df, cfg):
    method = cfg.ANOMALY_METHOD
    params = cfg.ANOMALY_PARAMS.get(method, {})
    if method == 'isolation_forest':
        return detect_anomalies_isolation_forest(df, **params)
    elif method == 'one_class_svm':
        return detect_anomalies_one_class_svm(df, **params)
    elif method == 'rolling':
        return detect_anomalies_rolling(df, **params)
    else:
        raise ValueError(f"Неизвестный метод: {method}")