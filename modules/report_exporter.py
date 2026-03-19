"""
Модуль для формирования ежемесячных отчётов по потреблению.
Все названия колонок на русском языке.
"""
import pandas as pd
import numpy as np
import os

def generate_monthly_report(df, meter_df, output_path):
    """
    Создаёт Excel-файл с помесячным потреблением по каждому объекту.
    Включает адрес, тип потребителя, класс объекта, число жильцов/сотрудников,
    суммарное потребление за месяц, нормативное потребление, отклонение.
    """
    df['год-месяц'] = df['timestamp'].dt.to_period('M')

    monthly = df.groupby(['object_id', 'год-месяц']).agg({
        'consumption': 'sum',
        'normative': 'sum',
        'address': 'first',
        'consumer_type': 'first',
        'premises_type': 'first',
        'residents': 'first',
        'rooms': 'first',
        'company_size': 'first',
        'altitude': 'first'
    }).reset_index()

    monthly.rename(columns={
        'object_id': 'ID объекта',
        'год-месяц': 'Год-месяц',
        'consumption': 'Потребление, кВт·ч',
        'normative': 'Норматив, кВт·ч',
        'address': 'Адрес',
        'consumer_type': 'Тип потребителя',
        'premises_type': 'Класс объекта',
        'residents': 'Кол-во жильцов/сотрудников',
        'rooms': 'Кол-во комнат',
        'company_size': 'Размер компании (для юрлиц)',
        'altitude': 'Высота, м'
    }, inplace=True)

    consumer_type_rus = {
        'physical': 'Физлицо',
        'legal': 'Юрлицо'
    }
    premises_type_rus = {
        'apartment': 'Квартира',
        'house': 'Частный дом',
        'office': 'Офис',
        'shop': 'Магазин',
        'factory': 'Завод',
        'school': 'Школа'
    }
    monthly['Тип потребителя'] = monthly['Тип потребителя'].map(consumer_type_rus).fillna(monthly['Тип потребителя'])
    monthly['Класс объекта'] = monthly['Класс объекта'].map(premises_type_rus).fillna(monthly['Класс объекта'])

    monthly['Отклонение, кВт·ч'] = monthly['Потребление, кВт·ч'] - monthly['Норматив, кВт·ч']
    monthly['Отклонение, %'] = (monthly['Отклонение, кВт·ч'] / monthly['Норматив, кВт·ч'] * 100).round(1)

    monthly_anomalies = df[df['is_anomaly'] == True].groupby(['object_id', 'год-месяц']).size().reset_index(name='Кол-во аномалий')
    monthly_anomalies.rename(columns={'object_id': 'ID объекта', 'год-месяц': 'Год-месяц'}, inplace=True)
    monthly = monthly.merge(monthly_anomalies, on=['ID объекта', 'Год-месяц'], how='left')
    monthly['Кол-во аномалий'] = monthly['Кол-во аномалий'].fillna(0).astype(int)

    monthly.to_excel(output_path, index=False, sheet_name='Помесячное потребление')
    print(f"Ежемесячный отчёт сохранён в {output_path}")
    return monthly