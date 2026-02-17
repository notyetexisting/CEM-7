import numpy as np
from abc import ABC, abstractmethod

class BaseDriver(ABC):
    @abstractmethod
    def get_value(self, year: int, current_stats: dict = None) -> float:
        pass

class LogisticDriver(BaseDriver):
    """Models a sigmoid curve, useful for adoption or cultural shifts."""
    def __init__(self, midpoint: float, growth_rate: float, max_val: float = 1.0, min_val: float = 0.0):
        self.midpoint = midpoint
        self.growth_rate = growth_rate
        self.max_val = max_val
        self.min_val = min_val

    def get_value(self, year: int, current_stats: dict = None) -> float:
        val = 1 / (1 + np.exp(-self.growth_rate * (year - self.midpoint)))
        return self.min_val + val * (self.max_val - self.min_val)

class EconomicDriver(BaseDriver):
    """Models economic health based on labor force and population growth."""
    def __init__(self, decline_sensitivity: float = 0.05, base_health: float = 1.0):
        self.decline_sensitivity = decline_sensitivity
        self.health = base_health
        self.last_pop = None

    def get_value(self, year: int, current_stats: dict = None) -> float:
        if current_stats and 'total_population' in current_stats:
            if self.last_pop is not None:
                growth_rate = (current_stats['total_population'] - self.last_pop) / self.last_pop
                if growth_rate < 0:
                    self.health = max(0.1, self.health + growth_rate * self.decline_sensitivity)
            self.last_pop = current_stats['total_population']
        return self.health

class TechnologyDriver(BaseDriver):
    """Models ART efficacy, potentially limited by economic health."""
    def __init__(self, base_growth: float = 0.02, initial_level: float = 0.1):
        self.base_growth = base_growth
        self.initial_level = initial_level

    def get_value(self, year: int, current_stats: dict = None) -> float:
        # Tech grows over time but efficacy is scaled by economic health if provided
        tech_level = min(1.0, self.initial_level + self.base_growth * year)
        if current_stats and 'economic_health' in current_stats:
            return tech_level * current_stats['economic_health']
        return tech_level
