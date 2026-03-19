"""
Модуль расчёта нормативного потребления и заполнения пропусков по правилам ПП РФ №354.
"""
import pandas as pd
import numpy as np
from datetime import timedelta

# Константы
HOURS_PER_MONTH = 24 * 30.44  # 730.56

def get_monthly_normative(cfg, premises_type: str, residents: int) -> float:
    """Возвращает месячный норматив (кВт·ч) из конфига."""
    norms = cfg.NORMATIVES.get(premises_type, cfg.NORMATIVES['default'])
    if residents in norms:
        base = norms[residents]
    else:
        base = norms['default']
    return base * cfg.MOUNTAIN_COEFFICIENT

def get_hourly_normative(cfg, premises_type: str, residents: int) -> float:
    """Часовой норматив."""
    monthly = get_monthly_normative(cfg, premises_type, residents)
    return monthly / HOURS_PER_MONTH

def calculate_historical_average(df: pd.DataFrame, object_id: str,
                                 months_back: int = 12) -> float:
    """
    Среднее часовое потребление за последние months_back месяцев.
    """
    latest = df['timestamp'].max()
    start = latest - timedelta(days=30.44 * months_back)
    mask = (df['object_id'] == object_id) & (df['timestamp'] >= start) & (df['timestamp'] <= latest)
    hist = df.loc[mask, 'consumption'].dropna()
    if len(hist) == 0:
        return np.nan
    return hist.mean()

def has_sufficient_history(df: pd.DataFrame, object_id: str,
                           min_months: int = 3) -> bool:
    """
    Проверяет, есть ли данные хотя бы за min_months месяцев.
    """
    latest = df['timestamp'].max()
    start = latest - timedelta(days=30.44 * min_months)
    mask = (df['object_id'] == object_id) & (df['timestamp'] >= start)
    count = df.loc[mask, 'consumption'].notna().sum()
    expected = int(24 * 30.44 * min_months)
    return count >= expected * 0.5

def fill_missing_by_rules(df: pd.DataFrame, meter_df: pd.DataFrame,
                          cfg) -> pd.DataFrame:
    """
    Заполняет пропуски consumption согласно правилам:
    - Если непрерывный пропуск ≤ MAX_MONTHS_WITHOUT_READINGS месяцев,
      используется среднее историческое.
    - Иначе – норматив.
    """
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(['object_id', 'timestamp']).reset_index(drop=True)

    for obj_id in df['object_id'].unique():
        meter_info = meter_df[meter_df['object_id'] == obj_id]
        if len(meter_info) == 0:
            premises_type = 'default'
            residents = 1
        else:
            premises_type = meter_info.iloc[0].get('premises_type', 'default')
            residents = meter_info.iloc[0].get('residents', 1)

        # Индексы строк объекта
        obj_mask = df['object_id'] == obj_id
        obj_idx = df.index[obj_mask]
        if len(obj_idx) == 0:
            continue

        enough_history = has_sufficient_history(df, obj_id, min_months=cfg.MAX_MONTHS_WITHOUT_READINGS)
        if enough_history:
            historical_avg = calculate_historical_average(df, obj_id, months_back=12)
        else:
            historical_avg = np.nan

        hourly_norm = get_hourly_normative(cfg, premises_type, residents)

        # Проходим по строкам и ищем пропуски
        cons_col = df.columns.get_loc('consumption')
        i = obj_idx[0]
        end = obj_idx[-1]
        while i <= end:
            if pd.isna(df.at[i, 'consumption']):
                start_i = i
                while i <= end and pd.isna(df.at[i, 'consumption']):
                    i += 1
                end_i = i - 1
                block_len = end_i - start_i + 1
                block_months = block_len / HOURS_PER_MONTH

                if block_months <= cfg.MAX_MONTHS_WITHOUT_READINGS and not np.isnan(historical_avg):
                    fill_val = historical_avg
                else:
                    fill_val = hourly_norm

                df.loc[start_i:end_i, 'consumption'] = fill_val
            else:
                i += 1

    return df

def add_normative_column(df: pd.DataFrame, meter_df: pd.DataFrame, cfg) -> pd.DataFrame:
    """
    Добавляет колонку 'normative_consumption' – часовой норматив для каждого объекта.
    """
    df = df.copy()
    df['normative_consumption'] = np.nan
    for obj_id in df['object_id'].unique():
        meter_info = meter_df[meter_df['object_id'] == obj_id]
        if len(meter_info) == 0:
            continue
        premises_type = meter_info.iloc[0].get('premises_type', 'default')
        residents = meter_info.iloc[0].get('residents', 1)
        hourly_norm = get_hourly_normative(cfg, premises_type, residents)
        df.loc[df['object_id'] == obj_id, 'normative_consumption'] = hourly_norm
    return df