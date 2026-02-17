import unittest
import numpy as np
from cem_0_1.cem.engine import DemographicEngine, EngineConfig
from cem_0_1.cem.drivers import LogisticDriver
from cem_0_1.cem.simulation import SimulationManager

class TestDemographicEngine(unittest.TestCase):
    def test_initialization(self):
        config = EngineConfig(initial_population=1e6)
        engine = DemographicEngine(config)
        self.assertAlmostEqual(np.sum(engine.population), 1e6, delta=1)

    def test_step_logic(self):
        config = EngineConfig(initial_population=1e6)
        engine = DemographicEngine(config)
        initial_pop = np.sum(engine.population)
        stats = engine.step(birth_modifier=1.0, death_modifier=1.0)
        self.assertIn('total_population', stats)
        self.assertIn('labor_force', stats)

class TestSimulationManager(unittest.TestCase):
    def test_full_run(self):
        config = EngineConfig(initial_population=1e6, years=10)
        sim = SimulationManager(config)
        sim.add_driver('h_factor', LogisticDriver(5, 0.1))
        df = sim.run()
        self.assertEqual(len(df), 10)
        self.assertTrue(all(df['year'] >= 2025))

if __name__ == '__main__':
    unittest.main()
