"""
Модуль для работы с приборами учёта: проверка состояния, выявление хищений на основе показаний.
"""
import pandas as pd
import numpy as np
from datetime import datetime

def check_meter_status(meter_row, current_date=None):
    """
    Проверяет состояние прибора по данным строки.
    Возвращает статус ('ok', 'expired', 'tampered', 'missing', 'faulty') и сообщение.
    """
    if current_date is None:
        current_date = datetime.now()

    if not meter_row['meter_present']:
        return 'missing', 'Прибор учёта отсутствует'

    if pd.notna(meter_row.get('tampered')) and meter_row['tampered']:
        return 'tampered', 'Обнаружено вмешательство'

    # Проверка срока эксплуатации
    if pd.notna(meter_row.get('installation_date')) and pd.notna(meter_row.get('service_life_years')):
        expiry_date = meter_row['installation_date'] + pd.DateOffset(years=meter_row['service_life_years'])
        if current_date > expiry_date:
            return 'expired', 'Истёк срок эксплуатации'

    if meter_row.get('status') == 'faulty':
        return 'faulty', 'Прибор неисправен'

    return 'ok', 'Прибор исправен'

def detect_theft_by_meter(meter_row, actual_consumption, normative_consumption, threshold=0.2):
    """
    Если прибор скомпрометирован (tampered/expired/faulty/missing), сравниваем фактическое
    потребление с нормативным. Если расхождение больше порога, считаем это хищением.
    Возвращает (is_theft, deviation).
    """
    if normative_consumption <= 0:
        return False, 0.0
    deviation = abs(actual_consumption - normative_consumption) / normative_consumption
    is_theft = deviation > threshold
    return is_theft, deviation

def identify_suspicious_objects(consumption_df, meter_df, norm_df, threshold):
    """
    Анализирует все объекты: для каждого сравнивает фактическое потребление с нормативным,
    учитывая состояние прибора. Возвращает DataFrame с подозрительными объектами и отклонениями.
    """
    results = []
    for obj_id in consumption_df['object_id'].unique():
        meter_info = meter_df[meter_df['object_id'] == obj_id]
        if len(meter_info) == 0:
            continue
        meter_row = meter_info.iloc[0]
        status, msg = check_meter_status(meter_row)
        # Для каждого месяца (или периода) сравниваем
        obj_consumption = consumption_df[consumption_df['object_id'] == obj_id]
        obj_norm = norm_df[norm_df['object_id'] == obj_id]
        if len(obj_norm) == 0:
            continue
        # Упрощённо: берём среднее фактическое и среднее нормативное за весь период
        actual_mean = obj_consumption['consumption'].mean()
        norm_mean = obj_norm['normative_consumption'].mean()
        is_theft, dev = detect_theft_by_meter(meter_row, actual_mean, norm_mean, threshold)
        results.append({
            'object_id': obj_id,
            'meter_status': status,
            'status_msg': msg,
            'actual_mean': actual_mean,
            'norm_mean': norm_mean,
            'deviation': dev,
            'is_suspicious': is_theft
        })
    return pd.DataFrame(results)