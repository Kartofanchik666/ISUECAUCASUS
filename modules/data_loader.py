"""
Модуль загрузки данных: чтение из CSV/Excel или генерация синтетических данных.
Генератор учитывает адрес, тип потребителя, класс объекта, количество жильцов/сотрудников,
сезонные нормативы (через температуру) и индивидуальные особенности.
Версия с увеличенной долей аномалий для достижения целевого снижения 10%.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

def load_dataset(file_path, **kwargs):
    """
    Загружает данные из CSV или Excel, автоматически определяет колонки.
    Возвращает DataFrame с колонками: timestamp, object_id, consumption, temperature, altitude.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Файл {file_path} не найден.")

    if file_path.suffix.lower() == '.csv':
        df = pd.read_csv(file_path, **kwargs)
    elif file_path.suffix.lower() in ['.xls', '.xlsx']:
        df = pd.read_excel(file_path, **kwargs)
    else:
        raise ValueError(f"Неподдерживаемый формат: {file_path.suffix}")

    df.columns = [col.strip().lower() for col in df.columns]

    possible_date = ['timestamp', 'datetime', 'date', 'time']
    date_col = None
    for col in possible_date:
        if col in df.columns:
            date_col = col
            break
    if date_col is None:
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            date_col = 'index'
        else:
            raise ValueError("Не удалось определить колонку с датой.")
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df.rename(columns={date_col: 'timestamp'}, inplace=True)

    possible_cons = ['consumption', 'power', 'energy', 'value', 'load']
    cons_col = None
    for col in possible_cons:
        if col in df.columns:
            cons_col = col
            break
    if cons_col is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'timestamp' in numeric_cols:
            numeric_cols.remove('timestamp')
        if numeric_cols:
            cons_col = numeric_cols[0]
            print(f"Колонка потребления не указана, используем {cons_col}")
        else:
            raise ValueError("Нет числовой колонки для потребления.")
    df.rename(columns={cons_col: 'consumption'}, inplace=True)

    possible_temp = ['temperature', 'temp', 't']
    for col in possible_temp:
        if col in df.columns:
            df.rename(columns={col: 'temperature'}, inplace=True)
            break
    else:
        df['temperature'] = np.nan

    possible_alt = ['altitude', 'alt', 'height']
    for col in possible_alt:
        if col in df.columns:
            df.rename(columns={col: 'altitude'}, inplace=True)
            break
    else:
        df['altitude'] = np.nan

    possible_id = ['object_id', 'object', 'id', 'building', 'site']
    for col in possible_id:
        if col in df.columns:
            df.rename(columns={col: 'object_id'}, inplace=True)
            break
    else:
        df['object_id'] = '1'

    df['object_id'] = df['object_id'].astype(str)
    df = df.sort_values(['object_id', 'timestamp']).reset_index(drop=True)
    print(f"Загружено {len(df)} записей, {df['object_id'].nunique()} объектов.")
    return df


def generate_meter_data(cfg, consumption_df):
    """
    Генерирует данные о приборах учёта для объектов, присутствующих в consumption_df.
    """
    objects = consumption_df['object_id'].unique()
    n = len(objects)
    np.random.seed(cfg.GENERATED_SEED)

    premises_types = np.random.choice(['apartment', 'house', 'office'], n, p=[0.6, 0.3, 0.1])
    data = {
        'object_id': objects,
        'meter_present': np.random.choice([True, False], n, p=[0.95, 0.05]),
        'meter_type': np.random.choice(['ЦЭ6803В', 'Меркурий 230', 'Нева'], n),
        'installation_date': pd.date_range(start='2015-01-01', periods=n, freq='-30D').normalize(),
        'service_life_years': 16,
        'tampered': np.random.choice([True, False], n, p=[0.02, 0.98]),
        'status': np.random.choice(['working', 'faulty'], n, p=[0.97, 0.03]),
        'residents': np.random.randint(1, 5, n),
        'premises_type': premises_types
    }
    df = pd.DataFrame(data)

    df['tampered'] = df['tampered'].astype(object)
    df['status'] = df['status'].astype(object)

    no_meter = ~df['meter_present']
    df.loc[no_meter, ['meter_type', 'installation_date', 'service_life_years', 'tampered', 'status']] = np.nan
    return df


def generate_realistic_data(cfg):
    """
    Генерирует реалистичные данные потребления с адресами, категориями и детальными классами.
    Версия с увеличенной долей аномалий (около 8-10%).
    """
    np.random.seed(cfg.GENERATED_SEED)
    dates = pd.date_range(start=cfg.GENERATED_START_DATE,
                          periods=cfg.GENERATED_PERIODS,
                          freq=cfg.GENERATED_FREQ)
    altitudes = np.random.choice(cfg.ALTITUDE_LEVELS, cfg.GENERATED_N_OBJECTS)

    streets = ['Ленина', 'Гагарина', 'Пушкина', 'Советская', 'Мира', 'Лермонтова', 'Калинина', 'Октябрьская']
    cities = ['Нальчик', 'Владикавказ', 'Махачкала', 'Грозный', 'Черкесск', 'Назрань', 'Магас']

    consumer_types = []
    premises_types = []
    residents_list = []
    rooms_list = []
    company_sizes = []

    for i in range(cfg.GENERATED_N_OBJECTS):
        if np.random.rand() < 0.7:
            consumer_types.append('physical')
            if np.random.rand() < 0.8:
                premises_types.append('apartment')
                rooms = np.random.randint(1, 5)
                residents = min(np.random.randint(1, 5), rooms * 2)
                residents_list.append(residents)
                rooms_list.append(rooms)
                company_sizes.append(0)
            else:
                premises_types.append('house')
                residents = np.random.randint(1, 6)
                residents_list.append(residents)
                rooms_list.append(0)
                company_sizes.append(0)
        else:
            consumer_types.append('legal')
            legal_type = np.random.choice(['office', 'shop', 'factory', 'school'])
            premises_types.append(legal_type)
            if legal_type == 'office':
                residents = np.random.randint(5, 50)
            elif legal_type == 'shop':
                residents = np.random.randint(2, 10)
            elif legal_type == 'factory':
                residents = np.random.randint(20, 200)
            else:
                residents = np.random.randint(100, 1000)
            residents_list.append(residents)
            rooms_list.append(0)
            company_sizes.append(residents)

    def hourly_norm(ptype, res, month, temp, cfg):
        norms = cfg.NORMATIVES.get(ptype, cfg.NORMATIVES['default'])
        if res in norms:
            base = norms[res]
        else:
            base = norms['default']
        heating = max(0, cfg.HEATING_THRESHOLD - temp) * cfg.HEATING_LOAD / 100
        cooling = max(0, temp - cfg.COOLING_THRESHOLD) * cfg.COOLING_LOAD / 100
        seasonal_factor = 1 + heating + cooling
        monthly = base * cfg.MOUNTAIN_COEFFICIENT * seasonal_factor
        return monthly / (24 * 30.44)

    df_list = []
    for obj_id, alt, cons_type, ptype, res, rooms, comp_size in zip(
            range(1, cfg.GENERATED_N_OBJECTS+1),
            altitudes,
            consumer_types,
            premises_types,
            residents_list,
            rooms_list,
            company_sizes):

        hour = dates.hour.to_numpy()
        dayofweek = dates.dayofweek.to_numpy()
        month = dates.month.to_numpy()

        temp_base = cfg.TEMP_BASE - 0.006 * alt
        temperature = temp_base + cfg.TEMP_AMPLITUDE * np.sin(2 * np.pi * (month - 1) / 12) + np.random.normal(0, 2, size=len(dates))

        individual_factor = np.random.uniform(0.95, 1.05)

        normative = np.array([hourly_norm(ptype, res, m, t, cfg) for m, t in zip(month, temperature)])
        daily_pattern = 0.9 + 0.2 * np.sin(2 * np.pi * (hour - 7) / 24)
        weekly_pattern = 1.0 + 0.1 * (dayofweek < 5)
        ideal = normative * daily_pattern * weekly_pattern
        ideal_individual = ideal * individual_factor
        noise = np.random.normal(0, 0.05 * normative, size=len(dates))
        raw = ideal_individual + noise
        lower_bound = normative * 0.85
        upper_bound = normative * 1.15
        consumption = np.clip(raw, lower_bound, upper_bound)

        # Аномалии (воровство) – увеличенная доля и амплитуда
        is_anomaly = np.zeros(len(dates), dtype=bool)
        theft_type = np.array([''] * len(dates), dtype=object)

        # Ночной майнинг (больше часов, сильнее скачки)
        night_mask = (hour >= 2) & (hour <= 5)
        night_idx = np.where(night_mask)[0]
        n_night = int(0.07 * len(night_idx))  # было 0.06
        if n_night > 0:
            chosen = np.random.choice(night_idx, n_night, replace=False)
            consumption[chosen] = normative[chosen] * np.random.uniform(6.0, 9.0, n_night)
            is_anomaly[chosen] = True
            theft_type[chosen] = 'night_mining'

        # Скручивание счётчика (более длительный период, сильнее занижение)
        period_len = np.random.randint(45*24, 75*24)  # 1.5–2.5 месяца
        start_idx = np.random.randint(0, len(dates) - period_len)
        end_idx = start_idx + period_len
        consumption[start_idx:end_idx] = normative[start_idx:end_idx] * np.random.uniform(0.05, 0.15)
        is_anomaly[start_idx:end_idx] = True
        theft_type[start_idx:end_idx] = 'meter_tampering'

        # Дневные всплески (чаще, сильнее)
        day_mask = (hour >= 10) & (hour <= 16) & (dayofweek < 5)
        day_idx = np.where(day_mask)[0]
        n_day = int(0.05 * len(day_idx))  # было 0.04
        if n_day > 0:
            chosen = np.random.choice(day_idx, n_day, replace=False)
            consumption[chosen] = normative[chosen] * np.random.uniform(5.0, 8.0, n_day)
            is_anomaly[chosen] = True
            theft_type[chosen] = 'day_spike'

        # Формируем адрес
        city = np.random.choice(cities)
        street = np.random.choice(streets)
        building = np.random.randint(1, 100)
        if ptype == 'apartment':
            apartment = np.random.randint(1, 200)
            address = f"{city}, ул. {street}, д. {building}, кв. {apartment}"
        else:
            address = f"{city}, ул. {street}, д. {building}"

        df_obj = pd.DataFrame({
            'timestamp': dates,
            'object_id': str(obj_id),
            'address': address,
            'consumer_type': cons_type,
            'premises_type': ptype,
            'residents': res,
            'rooms': rooms,
            'company_size': comp_size,
            'altitude': alt,
            'temperature': temperature,
            'consumption': consumption,
            'is_anomaly': is_anomaly,
            'theft_type': theft_type,
            'normative': normative
        })
        df_list.append(df_obj)

    df_all = pd.concat(df_list, ignore_index=True)
    return df_all