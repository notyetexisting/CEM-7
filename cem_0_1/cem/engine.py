import numpy as np
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class EngineConfig:
    years: int = 200
    initial_population: float = 8.1e9
    age_groups: int = 101
    retirement_age: int = 65
    working_age: int = 18

class DemographicEngine:
    """
    Advanced Age-Cohort Component Model (ACCM) for demographic simulation.
    """
    def __init__(self, config: EngineConfig):
        self.config = config
        self.reset()

    def reset(self):
        # Initialize population distribution (simplified global average)
        # Using a basic exponential decay as a placeholder for a real population pyramid
        ages = np.arange(self.config.age_groups)
        decay_rate = 0.015
        dist = np.exp(-decay_rate * ages)
        self.population = dist * (self.config.initial_population / np.sum(dist))

        # Base rates
        self.base_asmr = self._init_asmr()
        self.base_asfr = self._init_asfr()

        self.history = []

    def _init_asmr(self):
        """Initialize Age-Specific Mortality Rates."""
        ages = np.arange(self.config.age_groups)
        # Gompertz-Makeham law of mortality approximation
        asmr = 0.0001 + 0.00005 * np.exp(0.085 * ages)
        # Infant mortality spike
        asmr[0] += 0.005
        return np.clip(asmr, 0, 1)

    def _init_asfr(self):
        """Initialize Age-Specific Fertility Rates."""
        asfr = np.zeros(self.config.age_groups)
        # Fertility peak around 25-30
        for a in range(15, 50):
            # Normal distribution-like fertility curve
            asfr[a] = 0.12 * np.exp(-0.5 * ((a - 28) / 6)**2)
        return asfr

    def get_labor_force(self):
        """Returns the population in working age."""
        return np.sum(self.population[self.config.working_age:self.config.retirement_age])

    def get_dependency_ratio(self):
        """Returns the ratio of non-working age to working age population."""
        labor = self.get_labor_force()
        if labor == 0: return 0
        dependents = np.sum(self.population[:self.config.working_age]) + np.sum(self.population[self.config.retirement_age:])
        return dependents / labor

    def step(self, birth_modifier: float, death_modifier: float) -> Dict[str, Any]:
        """Advance the simulation by one year."""
        current_pop = np.sum(self.population)

        # 1. Apply Mortality
        asmr = np.clip(self.base_asmr * death_modifier, 0, 1)
        deaths = self.population * asmr
        survivors = self.population - deaths

        # 2. Calculate Births
        # (Assuming 50% of the population in reproductive age are female)
        asfr = self.base_asfr * birth_modifier
        new_births = np.sum(self.population * asfr * 0.5)

        # 3. Aging
        new_population = np.zeros_like(self.population)
        new_population[1:self.config.age_groups-1] = survivors[0:self.config.age_groups-2]
        # Group the oldest cohort
        new_population[-1] = survivors[-2] + survivors[-1] * (1 - asmr[-1])
        new_population[0] = new_births

        self.population = new_population

        stats = {
            'total_population': np.sum(self.population),
            'births': new_births,
            'deaths': np.sum(deaths),
            'labor_force': self.get_labor_force(),
            'dependency_ratio': self.get_dependency_ratio()
        }
        return stats
