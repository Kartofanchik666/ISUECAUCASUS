"""
Модуль балансировки нагрузки (оптимизации).
Поддерживает линейное программирование и эвристику.
"""
import numpy as np
from scipy.optimize import linprog

class LoadBalancingStrategy:
    def __init__(self, cfg):
        self.cfg = cfg

    def optimize(self, forecast, tariffs):
        raise NotImplementedError

class LinearProgrammingStrategy(LoadBalancingStrategy):
    def optimize(self, forecast, tariffs):
        n = len(forecast)
        c = tariffs
        A_eq = [np.ones(n)]
        b_eq = [np.sum(forecast)]

        # Границы: для пиковых часов можно только снижать, для непиковых – повышать
        min_bounds = forecast * self.cfg.MIN_LOAD_RATIO
        max_bounds = forecast * self.cfg.MAX_LOAD_RATIO

        # Для пиковых часов ограничим сверху исходным значением (нельзя повышать)
        peak_hours = self.cfg.PEAK_HOURS
        for i in peak_hours:
            if i < n:
                max_bounds[i] = forecast[i]  # не выше исходного

        bounds = list(zip(min_bounds, max_bounds))

        result = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
        if result.success:
            return result.x, result.fun
        else:
            return forecast, np.sum(forecast * tariffs)
class HeuristicStrategy(LoadBalancingStrategy):
    def optimize(self, forecast, tariffs):
        n = len(forecast)
        peak_hours = [h for h in self.cfg.PEAK_HOURS if h < n]
        shiftable = forecast * self.cfg.MIN_LOAD_RATIO
        total_shift = 0
        optimized = forecast.copy()
        for i in peak_hours:
            shift = shiftable[i]
            optimized[i] -= shift
            total_shift += shift
        offpeak = [i for i in range(n) if i not in peak_hours]
        if offpeak and total_shift > 0:
            per_hour = total_shift / len(offpeak)
            for i in offpeak:
                optimized[i] += per_hour
        new_cost = np.sum(optimized * tariffs)
        return optimized, new_cost

def create_optimization_strategy(cfg):
    if cfg.OPTIMIZATION_STRATEGY == 'linear_programming':
        return LinearProgrammingStrategy(cfg)
    elif cfg.OPTIMIZATION_STRATEGY == 'heuristic':
        return HeuristicStrategy(cfg)
    else:
        raise ValueError(f"Неизвестная стратегия: {cfg.OPTIMIZATION_STRATEGY}")

def calculate_savings(original, optimized, tariffs):
    orig_cost = np.sum(original * tariffs)
    opt_cost = np.sum(optimized * tariffs)
    saved = orig_cost - opt_cost
    percent = (saved / orig_cost) * 100 if orig_cost > 0 else 0
    return saved, percent