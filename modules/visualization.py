"""
Модуль визуализации: графики потребления, аномалий, сравнение профилей, прогнозы.
Все надписи на русском языке с подробной информацией об объектах.
Улучшена читаемость: прозрачность зон, разные цвета для объектов на классовых графиках.
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

def plot_consumption_timeseries(df, object_id, column='consumption', anomalies_col=None,
                                normative_col='normative', save=True, results_dir=None,
                                max_points=1000):
    """
    Строит график потребления для конкретного объекта.
    """
    plt.figure(figsize=(14, 6))
    obj_df = df[df['object_id'] == str(object_id)].copy().sort_values('timestamp')

    if len(obj_df) > max_points:
        step = len(obj_df) // max_points
        obj_df = obj_df.iloc[::step].copy()

    # Основное потребление
    plt.plot(obj_df['timestamp'], obj_df[column], label='Фактическое потребление',
             linewidth=0.8, color='blue', alpha=0.9)

    # Зона нормативного потребления
    if normative_col and normative_col in obj_df.columns:
        norm_vals = obj_df[normative_col]
        lower = norm_vals * 0.95
        upper = norm_vals * 1.05
        plt.fill_between(obj_df['timestamp'], lower, upper, color='green',
                         alpha=0.15, label='Зона нормы (±5%)')
        plt.plot(obj_df['timestamp'], norm_vals, color='green', linestyle='--',
                 linewidth=0.5, label='Норматив', alpha=0.8)

    # Аномалии
    if anomalies_col and anomalies_col in obj_df.columns:
        anom_col_data = obj_df[anomalies_col]
        if anom_col_data.dtype == bool:
            anom_mask = anom_col_data
        else:
            anom_mask = anom_col_data == -1
        anom_df = obj_df[anom_mask]
        plt.scatter(anom_df['timestamp'], anom_df[column], color='red', s=8,
                    label='Аномалии', zorder=5, alpha=0.9)

    # Формируем заголовок с полным адресом
    address = obj_df['address'].iloc[0] if 'address' in obj_df.columns else 'адрес неизвестен'
    ptype = obj_df['premises_type'].iloc[0] if 'premises_type' in obj_df.columns else 'неизвестно'
    residents = obj_df['residents'].iloc[0] if 'residents' in obj_df.columns else '?'
    ptype_rus = {
        'apartment': 'квартира',
        'house': 'частный дом',
        'office': 'офис',
        'shop': 'магазин',
        'factory': 'завод',
        'school': 'школа'
    }.get(ptype, ptype)
    title = f'Потребление: {address} ({ptype_rus}, {residents} чел.)'

    plt.title(title)
    plt.xlabel('Время')
    plt.ylabel('кВт·ч')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save and results_dir:
        os.makedirs(results_dir, exist_ok=True)
        plt.savefig(os.path.join(results_dir, f'consumption_obj_{object_id}.png'), dpi=150)
    plt.show()


def plot_class_timeseries(df_class, title='Потребление по классу', column='consumption',
                          anomalies_col=None, normative_col=None, save=True, results_dir=None):
    """
    Строит график для всех объектов одного класса.
    Легенда размещается внизу, вне области графика, чтобы не перекрывать данные и заголовок.
    """
    # Увеличиваем высоту фигуры, чтобы легенда поместилась снизу
    plt.figure(figsize=(14, 8))
    objects = df_class['object_id'].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(objects)))

    for idx, obj in enumerate(objects):
        obj_data = df_class[df_class['object_id'] == obj].sort_values('timestamp')
        addr = obj_data['address'].iloc[0] if 'address' in obj_data.columns else 'адрес неизвестен'
        ptype = obj_data['premises_type'].iloc[0] if 'premises_type' in obj_data.columns else 'неизвестно'
        residents = obj_data['residents'].iloc[0] if 'residents' in obj_data.columns else '?'
        ptype_rus = {
            'apartment': 'квартира',
            'house': 'частный дом',
            'office': 'офис',
            'shop': 'магазин',
            'factory': 'завод',
            'school': 'школа'
        }.get(ptype, ptype)
        label = f'{addr} ({ptype_rus}, {residents} чел.)'
        plt.plot(obj_data['timestamp'], obj_data[column], linewidth=0.8, color=colors[idx],
                 alpha=0.8, label=label)

    if normative_col and normative_col in df_class.columns:
        norm_vals = df_class.groupby('timestamp')[normative_col].mean()
        timestamps = norm_vals.index
        lower = norm_vals * 0.9
        upper = norm_vals * 1.1
        plt.fill_between(timestamps, lower, upper, color='green', alpha=0.15,
                         label='Зона нормы (±10%)')
        plt.plot(timestamps, norm_vals, color='green', linestyle='--', linewidth=0.5,
                 label='Динамическая норма', alpha=0.8)

    if anomalies_col and anomalies_col in df_class.columns:
        anom_data = df_class[df_class[anomalies_col] == True]
        plt.scatter(anom_data['timestamp'], anom_data[column], color='red', s=8,
                    label='Аномалии', zorder=5, alpha=0.9)

    plt.title(title, pad=20)
    plt.xlabel('Время')
    plt.ylabel('кВт·ч')
    plt.grid(True, alpha=0.3)

    # Легенда внизу, разбитая на 2–3 колонки
    plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize='small')
    # Освобождаем место для легенды внизу
    plt.subplots_adjust(bottom=0.2)

    if save and results_dir:
        os.makedirs(results_dir, exist_ok=True)
        safe_title = title.replace(' ', '_').replace(':', '').replace(',', '').replace('(', '').replace(')', '')
        plt.savefig(os.path.join(results_dir, f'class_{safe_title}.png'), dpi=150, bbox_inches='tight')
    plt.show()

def plot_forecast_vs_actual(actual, forecast, timestamps, obj_desc, obj_id=None,
                            save=True, results_dir=None):
    """
    Строит график прогноза для одного объекта.
    obj_desc - строка с полным описанием объекта (адрес, тип, жильцы).
    obj_id - идентификатор объекта для имени файла.
    """
    plt.figure(figsize=(12,6))
    plt.plot(timestamps, actual, label='Факт', marker='o', markersize=3, linewidth=1, color='blue')
    plt.plot(timestamps, forecast, label='Прогноз', linestyle='--', marker='x', markersize=3, linewidth=1, color='orange')
    plt.title(f'Прогноз: {obj_desc}')
    plt.xlabel('Время')
    plt.ylabel('кВт·ч')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save and results_dir:
        os.makedirs(results_dir, exist_ok=True)
        if obj_id is not None:
            filename = f'forecast_obj_{obj_id}.png'
        else:
            filename = 'forecast_total.png'
        plt.savefig(os.path.join(results_dir, filename), dpi=150)
    plt.show()


def plot_total_forecast(actual, forecast, timestamps, save=True, results_dir=None):
    """
    Строит общий прогноз потребления для всей системы.
    """
    plt.figure(figsize=(12,6))
    plt.plot(timestamps, actual, label='Факт (суммарно)', marker='o', markersize=3, linewidth=1, color='blue')
    plt.plot(timestamps, forecast, label='Прогноз', linestyle='--', marker='x', markersize=3, linewidth=1, color='orange')
    plt.title('Общий прогноз потребления')
    plt.xlabel('Время')
    plt.ylabel('кВт·ч')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save and results_dir:
        os.makedirs(results_dir, exist_ok=True)
        plt.savefig(os.path.join(results_dir, 'forecast_total.png'), dpi=150)
    plt.show()


def plot_class_forecast(actual, forecast, timestamps, class_name, save=True, results_dir=None):
    """
    Строит график прогноза для класса.
    """
    plt.figure(figsize=(12,6))
    plt.plot(timestamps, actual, label='Факт (сумма по классу)', marker='o', markersize=3, linewidth=1, color='blue')
    plt.plot(timestamps, forecast, label='Прогноз', linestyle='--', marker='x', markersize=3, linewidth=1, color='orange')
    plt.title(f'Прогноз потребления для класса: {class_name}')
    plt.xlabel('Время')
    plt.ylabel('кВт·ч')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save and results_dir:
        os.makedirs(results_dir, exist_ok=True)
        safe_name = class_name.replace(' ', '_').replace(':', '').replace(',', '').replace('(', '').replace(')', '')
        plt.savefig(os.path.join(results_dir, f'forecast_class_{safe_name}.png'), dpi=150)
    plt.show()


def plot_optimization_comparison(original, optimized, timestamps, tariffs, obj_desc, obj_id=None,
                                 save=True, results_dir=None):
    """
    Строит диаграмму сравнения профилей нагрузки до и после оптимизации.
    obj_desc - описание объекта.
    obj_id - идентификатор объекта для имени файла.
    """
    plt.figure(figsize=(12,6))
    width = 0.03
    plt.bar(timestamps - pd.Timedelta(minutes=25), original, width=width, label='Исходное',
            alpha=0.7, color='blue')
    plt.bar(timestamps + pd.Timedelta(minutes=25), optimized, width=width, label='Оптимизированное',
            alpha=0.7, color='orange')
    plt.title(f'Оптимизация нагрузки: {obj_desc}')
    plt.xlabel('Время')
    plt.ylabel('кВт·ч')
    plt.legend()

    for i, t in enumerate(timestamps):
        if tariffs[i] > tariffs.mean():
            plt.axvspan(t - pd.Timedelta(minutes=35), t + pd.Timedelta(minutes=35), alpha=0.1, color='red')

    total_orig = np.sum(original)
    total_opt = np.sum(optimized)
    plt.text(0.02, 0.95, f'Суммарное потребление:\nИсходное: {total_orig:.1f} кВт·ч\nОптимизированное: {total_opt:.1f} кВт·ч',
             transform=plt.gca().transAxes, bbox=dict(facecolor='white', alpha=0.8))

    plt.tight_layout()
    if save and results_dir:
        os.makedirs(results_dir, exist_ok=True)
        if obj_id is not None:
            filename = f'optimization_obj_{obj_id}.png'
        else:
            filename = 'optimization_total.png'
        plt.savefig(os.path.join(results_dir, filename), dpi=150)
    plt.show()