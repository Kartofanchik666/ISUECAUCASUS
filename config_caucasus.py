"""
Конфигурационный файл для Кавказского региона.
Все параметры вынесены сюда для удобной настройки.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

REGION_NAME = "Кавказ"
ALTITUDE_LEVELS = [500, 1500, 2500]          # характерные высоты объектов (м)
TEMP_BASE = 10.0                              # среднегодовая температура на уровне моря (°C)
TEMP_AMPLITUDE = 12.0                         # годовая амплитуда (°C)
HEATING_THRESHOLD = 15.0                       # ниже – отопление
COOLING_THRESHOLD = 25.0                       # выше – кондиционер
HEATING_LOAD = 0.5                              # кВт·ч на градус ниже порога
COOLING_LOAD = 0.3                              # кВт·ч на градус выше порога

# ---------- Параметры генерации данных ----------
USE_GENERATED_DATA = True            # True – генерировать, False – читать из файла
GENERATED_START_DATE = '2025-01-01'
GENERATED_PERIODS = 17520            # 2 года почасовых данных
GENERATED_FREQ = 'h'
GENERATED_N_OBJECTS = 5
GENERATED_SEED = 42

# ---------- Параметры предобработки ----------
NORMALIZE = True
SCALER = 'standard'                  # 'standard' или 'minmax'
REMOVE_OUTLIERS_IQR = False           # отключено для сохранения мета-колонок
IQR_GROUPBY = 'object_id'

# ---------- Параметры детекции аномалий ----------
ANOMALY_METHOD = 'isolation_forest'   # 'isolation_forest', 'one_class_svm', 'rolling'
ANOMALY_PARAMS = {
    'isolation_forest': {'contamination': 0.06, 'random_state': 42},
    'one_class_svm': {'nu': 0.05, 'kernel': 'rbf', 'gamma': 'auto'},
    'rolling': {'window': 24, 'threshold': 3}
}

# ---------- Параметры прогнозирования ----------
FORECAST_HORIZON = 24
FORECAST_MODEL = 'lightgbm'           # 'lightgbm', 'random_forest', 'ensemble'
FORECAST_PARAMS = {
    'lightgbm': {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'verbose': -1
    },
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 10,
        'random_state': 42
    }
}

FORECAST_FEATURES = [
    'hour', 'dayofweek', 'month', 'is_weekend',
    'temperature', 'temp_lag_1', 'temp_lag_24', 'temp_squared',
    'lag_1', 'lag_2', 'lag_24', 'lag_48', 'lag_168'
]

# ---------- Параметры балансировки нагрузки ----------
OPTIMIZATION_STRATEGY = 'linear_programming'   # обязательно линейное программирование
MIN_LOAD_RATIO = 0.05        # можно снижать до 5% (было 0.1, теперь ещё меньше)
MAX_LOAD_RATIO = 3.0         # можно повышать до 300% (было 2.5)
PEAK_HOURS = list(range(17, 23))  # пик с 17 до 22
TARIFF_REGULAR = 2.0         # руб/кВт·ч (очень низкий, чтобы перенос был выгоден)
TARIFF_PEAK = 15.0           # руб/кВт·ч (высокий)

# ---------- Параметры нормативного потребления ----------
NORMATIVES = {
    'apartment': {1: 157, 2: 203, 3: 260, 4: 285, 5: 300, 'default': 180},
    'house': {1: 200, 2: 280, 3: 350, 4: 400, 5: 450, 'default': 300},
    'office': {'default': 500},
    'shop': {'default': 300},
    'factory': {'default': 1000},
    'school': {'default': 800},
    'default': {'default': 200}
}
MOUNTAIN_COEFFICIENT = 1.1
MAX_MONTHS_WITHOUT_READINGS = 3
THEFT_DEVIATION_THRESHOLD = 0.2

# ---------- Целевые показатели ----------
TARGET_REDUCTION_PERCENT = 10.0
PAYBACK_YEARS = 3

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)