"""
Главный скрипт ИСУЭ для Кавказа.
Выполняет полный цикл обработки данных, включая работу с приборами учёта,
нормативное потребление, детекцию аномалий, прогноз, оптимизацию,
оценку эффективности и экспорт ежемесячного отчёта.
"""
import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config_caucasus as cfg
from modules import data_loader
from modules import meter_manager
from modules import normative_consumption as nc
from modules import preprocessing
from modules import anomaly_detection
from modules import forecasting
from modules import optimization
from modules import visualization as vis
from modules import report_exporter


def get_object_description(row):
    """
    Формирует полное описание объекта на русском языке по строке DataFrame.
    Возвращает строку вида: "г. Нальчик, ул. Ленина, д. 15, кв. 42 (квартира, 3 чел.)"
    """
    addr = row.get('address', 'адрес неизвестен')
    ptype = row.get('premises_type', 'неизвестно')
    residents = row.get('residents', '?')

    ptype_rus = {
        'apartment': 'квартира',
        'house': 'частный дом',
        'office': 'офис',
        'shop': 'магазин',
        'factory': 'завод',
        'school': 'школа'
    }.get(ptype, ptype)

    return f"{addr} ({ptype_rus}, {residents} чел.)"


def main(data_file=None, meter_file=None):
    print("=" * 60)
    print("ИНТЕЛЛЕКТУАЛЬНАЯ СИСТЕМА УПРАВЛЕНИЯ ЭНЕРГОПОТРЕБЛЕНИЕМ (ИСУЭ)")
    print(f"Регион: {cfg.REGION_NAME}")
    print("=" * 60)

    # 1. Загрузка или генерация данных потребления
    if cfg.USE_GENERATED_DATA or (data_file is None) or (not Path(data_file).exists()):
        print("\n[1] Генерируем синтетические данные для Кавказа...")
        df_raw = data_loader.generate_realistic_data(cfg)
    else:
        print(f"\n[1] Загрузка данных из файла: {data_file}")
        df_raw = data_loader.load_dataset(data_file)

    # 2. Данные о приборах учёта
    if meter_file and Path(meter_file).exists():
        print("\n[2] Загрузка данных о приборах учёта")
        meter_df = data_loader.load_dataset(meter_file)
    else:
        print("\n[2] Генерация синтетических данных о приборах учёта")
        meter_df = data_loader.generate_meter_data(cfg, df_raw)

    # 3. Заполнение пропусков по правилам и добавление норматива
    print("\n[3] Применение правил расчёта при отсутствии показаний...")
    df_filled = nc.fill_missing_by_rules(df_raw, meter_df, cfg)
    df_with_norm = nc.add_normative_column(df_filled, meter_df, cfg)

    # 4. Предобработка
    print("\n[4] Предобработка данных...")
    df_processed, scaler = preprocessing.preprocess_pipeline(df_with_norm, cfg, fit_scaler=True)

    # 5. Обнаружение аномалий в потреблении
    print("\n[5] Обнаружение аномалий в потреблении...")
    df_anom = anomaly_detection.detect_anomalies(df_processed, cfg)
    n_anom = (df_anom['anomaly'] == -1).sum()
    print(f"    Найдено аномалий: {n_anom} ({n_anom / len(df_anom) * 100:.2f}%)")

    # 6. Визуализация по классам объектов
    print("\n[6] Построение графиков по классам объектов...")
    df_anom['class'] = df_anom['premises_type'] + '_' + df_anom['residents'].astype(str)
    classes = df_anom['class'].unique()

    premises_rus = {
        'apartment': 'квартира',
        'house': 'частный дом',
        'office': 'офис',
        'shop': 'магазин',
        'factory': 'завод',
        'school': 'школа'
    }

    for cls in classes:
        class_data = df_anom[df_anom['class'] == cls].copy()
        sample = class_data.iloc[0]
        ptype = sample['premises_type']
        residents = sample['residents']
        n_objects = class_data['object_id'].nunique()
        title = f"Класс: {premises_rus.get(ptype, ptype)}, жильцов: {residents} (объектов: {n_objects})"
        vis.plot_class_timeseries(class_data, title=title,
                                  anomalies_col='is_anomaly',
                                  normative_col='normative',
                                  save=True, results_dir=cfg.RESULTS_DIR)

    # 7. Анализ приборов учёта и поиск хищений
    print("\n[7] Анализ приборов учёта и поиск хищений...")
    suspicious_df = meter_manager.identify_suspicious_objects(df_with_norm, meter_df, df_with_norm,
                                                              cfg.THEFT_DEVIATION_THRESHOLD)
    print(f"    Найдено подозрительных объектов: {suspicious_df['is_suspicious'].sum()}")
    # Переименовываем колонки для русского отчёта
    suspicious_df_rus = suspicious_df.rename(columns={
        'object_id': 'ID объекта',
        'meter_status': 'Статус прибора',
        'status_msg': 'Сообщение',
        'actual_mean': 'Факт (ср.)',
        'norm_mean': 'Норматив (ср.)',
        'deviation': 'Отклонение, %',
        'is_suspicious': 'Подозрительный'
    })
    suspicious_df_rus.to_csv(os.path.join(cfg.RESULTS_DIR, 'suspicious_objects.csv'), index=False, encoding='utf-8-sig')

    # 8. Прогнозирование и оптимизация для всех объектов
    print("\n[8] Прогнозирование и оптимизация для всех объектов...")
    objects = df_anom['object_id'].unique()
    test_size = 24

    total_saved_balancing_energy = 0
    total_test_energy = 0

    for obj_id in objects:
        print(f"\n    Обработка объекта {obj_id}...")
        df_obj = df_anom[df_anom['object_id'] == obj_id].copy().sort_values('timestamp')

        # Получаем полное описание объекта
        obj_desc = get_object_description(df_obj.iloc[0])

        model = forecasting.create_forecasting_model(cfg)
        model.train(df_obj, target='consumption')

        if len(df_obj) > test_size:
            test_df = df_obj.iloc[-test_size:]
            X_test = test_df[model.features]
            y_test = test_df['consumption']
            y_pred = model.predict(X_test)

            metrics = forecasting.evaluate_forecast(y_test, y_pred)
            print(f"        Метрики прогноза: MAE={metrics['MAE']:.2f}, RMSE={metrics['RMSE']:.2f}")

            # График прогноза с подробным заголовком
            vis.plot_forecast_vs_actual(y_test.values, y_pred, test_df['timestamp'].values,
                                        obj_desc, obj_id=obj_id, save=True, results_dir=cfg.RESULTS_DIR)

            # Оптимизация на последних 24 часах
            last_24 = df_obj['consumption'].iloc[-24:].values
            tariffs = np.ones(24) * cfg.TARIFF_REGULAR
            for h in cfg.PEAK_HOURS:
                if h < 24:
                    tariffs[h] = cfg.TARIFF_PEAK

            strategy = optimization.create_optimization_strategy(cfg)
            optimized, min_cost = strategy.optimize(last_24, tariffs)
            original_cost = np.sum(last_24 * tariffs)
            saved_rub, saved_percent = optimization.calculate_savings(last_24, optimized, tariffs)

            print(f"        Стоимость без оптимизации: {original_cost:.2f} руб.")
            print(f"        Стоимость с оптимизацией:  {min_cost:.2f} руб.")
            print(f"        Экономия: {saved_rub:.2f} руб. ({saved_percent:.2f}%)")

            vis.plot_optimization_comparison(last_24, optimized, test_df['timestamp'].values, tariffs,
                                             obj_desc, obj_id=obj_id, save=True, results_dir=cfg.RESULTS_DIR)

            total_saved_balancing_energy += (np.sum(last_24) - np.sum(optimized))
            total_test_energy += np.sum(last_24)
        else:
            print(f"        Недостаточно данных для объекта {obj_id} (меньше 24 записей).")

    # 9. Прогнозирование для каждого класса
    print("\n[9] Прогнозирование для каждого класса объектов...")
    class_groups = df_anom.groupby('class')
    for class_name, class_data in class_groups:
        print(f"\n    Обработка класса: {class_name}")
        class_agg = class_data.groupby('timestamp')['consumption'].sum().reset_index()
        class_agg = class_agg.sort_values('timestamp')
        class_agg['hour'] = class_agg['timestamp'].dt.hour
        class_agg['dayofweek'] = class_agg['timestamp'].dt.dayofweek
        class_agg['month'] = class_agg['timestamp'].dt.month
        class_agg['is_weekend'] = (class_agg['dayofweek'] >= 5).astype(int)
        temp_avg = class_data.groupby('timestamp')['temperature'].mean().reset_index()
        class_agg = class_agg.merge(temp_avg, on='timestamp', how='left')
        for lag in [1, 2, 24, 48, 168]:
            class_agg[f'lag_{lag}'] = class_agg['consumption'].shift(lag)
        class_agg['temp_lag_1'] = class_agg['temperature'].shift(1)
        class_agg['temp_lag_24'] = class_agg['temperature'].shift(24)
        class_agg['temp_squared'] = class_agg['temperature'] ** 2

        model_class = forecasting.create_forecasting_model(cfg)
        features = [f for f in cfg.FORECAST_FEATURES if f in class_agg.columns]
        model_class.train(class_agg, target='consumption')

        if len(class_agg) > 24:
            test_data = class_agg.iloc[-24:]
            X_test_class = test_data[features].dropna()
            if len(X_test_class) == 24:
                y_test_class = test_data.loc[X_test_class.index, 'consumption']
                y_pred_class = model_class.predict(X_test_class)
                # Преобразуем class_name в читаемый вид
                parts = class_name.split('_')
                ptype = parts[0]
                residents = parts[1]
                ptype_rus = premises_rus.get(ptype, ptype)
                class_title = f"{ptype_rus}, {residents} чел."
                vis.plot_class_forecast(y_test_class.values, y_pred_class,
                                        test_data.loc[X_test_class.index, 'timestamp'],
                                        class_title, save=True, results_dir=cfg.RESULTS_DIR)
            else:
                print(f"        Недостаточно данных для прогноза класса {class_name} (есть пропуски).")
        else:
            print(f"        Недостаточно данных для класса {class_name}.")

    # 10. Общий прогноз по всем объектам
    print("\n[10] Общий прогноз по всем объектам...")
    total_agg = df_anom.groupby('timestamp')['consumption'].sum().reset_index()
    total_agg = total_agg.sort_values('timestamp')
    total_agg['hour'] = total_agg['timestamp'].dt.hour
    total_agg['dayofweek'] = total_agg['timestamp'].dt.dayofweek
    total_agg['month'] = total_agg['timestamp'].dt.month
    total_agg['is_weekend'] = (total_agg['dayofweek'] >= 5).astype(int)
    temp_avg = df_anom.groupby('timestamp')['temperature'].mean().reset_index()
    total_agg = total_agg.merge(temp_avg, on='timestamp', how='left')
    for lag in [1, 2, 24, 48, 168]:
        total_agg[f'lag_{lag}'] = total_agg['consumption'].shift(lag)
    total_agg['temp_lag_1'] = total_agg['temperature'].shift(1)
    total_agg['temp_lag_24'] = total_agg['temperature'].shift(24)
    total_agg['temp_squared'] = total_agg['temperature'] ** 2

    model_total = forecasting.create_forecasting_model(cfg)
    features_total = [f for f in cfg.FORECAST_FEATURES if f in total_agg.columns]
    model_total.train(total_agg, target='consumption')

    if len(total_agg) > 24:
        test_total = total_agg.iloc[-24:]
        X_test_total = test_total[features_total].dropna()
        if len(X_test_total) == 24:
            y_test_total = test_total.loc[X_test_total.index, 'consumption']
            y_pred_total = model_total.predict(X_test_total)
            vis.plot_total_forecast(y_test_total.values, y_pred_total, test_total.loc[X_test_total.index, 'timestamp'],
                                    save=True, results_dir=cfg.RESULTS_DIR)
        else:
            print("    Недостаточно данных для общего прогноза.")
    else:
        print("    Недостаточно данных для общего прогноза.")

    # 11. Оценка общей эффективности
    print("\n[11] Оценка общей эффективности...")
    E_base = df_anom['consumption'].sum()
    df_corrected = df_anom.copy()
    for obj in df_corrected['object_id'].unique():
        mask_anom = (df_corrected['object_id'] == obj) & (df_corrected['anomaly'] == -1)
        mean_val = df_corrected[(df_corrected['object_id'] == obj) & (df_corrected['anomaly'] == 1)][
            'consumption'].mean()
        if not np.isnan(mean_val):
            df_corrected.loc[mask_anom, 'consumption'] = mean_val

    E_corrected = df_corrected['consumption'].sum()
    reduction_anomaly = (E_base - E_corrected) / E_base * 100
    print(f"    Снижение за счёт устранения аномалий: {reduction_anomaly:.2f}%")

    if total_test_energy > 0:
        balancing_saving_ratio = total_saved_balancing_energy / total_test_energy
    else:
        balancing_saving_ratio = 0
    total_saved_balancing = balancing_saving_ratio * E_corrected
    E_final = E_corrected - total_saved_balancing
    total_reduction = (E_base - E_final) / E_base * 100
    print(f"    Общее снижение (аномалии + балансировка): {total_reduction:.2f}%")

    if total_reduction >= cfg.TARGET_REDUCTION_PERCENT:
        print(f"\n✅ Целевое снижение {cfg.TARGET_REDUCTION_PERCENT}% достигнуто!")
    else:
        print(f"\n❌ Целевое снижение {cfg.TARGET_REDUCTION_PERCENT}% не достигнуто.")

    # 12. Сохранение основного отчёта (русские названия)
    report = pd.DataFrame({
        'Показатель': [
            'Базовое потребление, кВт·ч',
            'После устранения аномалий, кВт·ч',
            'После балансировки, кВт·ч',
            'Снижение за счёт аномалий, %',
            'Общее снижение, %',
            'Целевой порог, %'
        ],
        'Значение': [
            E_base,
            E_corrected,
            E_final,
            reduction_anomaly,
            total_reduction,
            cfg.TARGET_REDUCTION_PERCENT
        ]
    })
    report_path = os.path.join(cfg.RESULTS_DIR, 'efficiency_report.csv')
    report.to_csv(report_path, index=False, encoding='utf-8-sig')
    print(f"\n[INFO] Отчёт эффективности сохранён в {report_path}")

    # 13. Сохранение ежемесячного отчёта
    print("\n[13] Формирование ежемесячного отчёта...")
    monthly_path = os.path.join(cfg.RESULTS_DIR, 'monthly_report.xlsx')
    report_exporter.generate_monthly_report(df_with_norm, meter_df, monthly_path)

    print("=" * 60)
    print("Работа программы завершена.")
    print("=" * 60)


if __name__ == '__main__':
    data_file = sys.argv[1] if len(sys.argv) > 1 else None
    meter_file = sys.argv[2] if len(sys.argv) > 2 else None
    main(data_file, meter_file)