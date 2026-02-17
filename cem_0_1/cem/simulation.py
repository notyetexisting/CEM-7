import pandas as pd
import numpy as np
from typing import List, Dict, Any
from .engine import DemographicEngine, EngineConfig
from .drivers import BaseDriver, LogisticDriver, EconomicDriver, TechnologyDriver

class SimulationManager:
    def __init__(self, engine_config: EngineConfig):
        self.engine_config = engine_config
        self.engine = DemographicEngine(engine_config)
        self.drivers: Dict[str, BaseDriver] = {}
        self.results = []

    def add_driver(self, name: str, driver: BaseDriver):
        self.drivers[name] = driver

    def run(self, years: int = None):
        if years is None:
            years = self.engine_config.years

        self.engine.reset()
        self.results = []
        current_stats = {
            'total_population': self.engine_config.initial_population,
            'economic_health': 1.0
        }

        for t in range(years):
            # Update drivers
            h_factor = self.drivers['h_factor'].get_value(t, current_stats) if 'h_factor' in self.drivers else 0
            econ_health = self.drivers['economy'].get_value(t, current_stats) if 'economy' in self.drivers else 1.0
            tech_level = self.drivers['technology'].get_value(t, {'economic_health': econ_health}) if 'technology' in self.drivers else 1.0

            current_stats['economic_health'] = econ_health
            current_stats['h_factor'] = h_factor
            current_stats['tech_level'] = tech_level

            # Fertility is reduced by H factor but increased by ART (tech_level)
            # This is a simplified version of the CEM-7 logic
            compliance = 0.75 # Default
            birth_modifier = (1 - h_factor) + (h_factor * tech_level * compliance)
            death_modifier = 1.0 # Can be linked to other drivers

            # Step engine
            stats = self.engine.step(birth_modifier, death_modifier)

            # Update current_stats with new stats from engine
            current_stats.update(stats)
            current_stats['year'] = t + 2025

            # Store a copy of current_stats in results
            self.results.append(current_stats.copy())

        return pd.DataFrame(self.results)
