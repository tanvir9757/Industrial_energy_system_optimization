"""ETA Measures bridge checks, including one real HiGHS integration run."""
import unittest

from eta_measures.model import ThermalInsulation
from use_case_repository_for_ses.insulation_integration import (
    calculate_electricity_effect, make_savings_profile,
)
from use_case_repository_for_ses.insulation_integration_demo import (
    TARGET_ID, load_furnace_case, load_profile, solve_scenario,
)


class InsulationBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = load_furnace_case()
        cls.effect = calculate_electricity_effect(
            cls.case, target_id=TARGET_ID, conversion_efficiency=0.9,
        )

    def test_matches_eta_measures_outputs(self):
        expected = ThermalInsulation().evaluate(self.case)
        self.assertAlmostEqual(self.effect.heat_saving_w, expected["heat_saving_w"])
        self.assertAlmostEqual(self.effect.investment_cost_eur, expected["investment_cost_eur"])
        self.assertAlmostEqual(self.effect.avoided_electricity_w, expected["heat_saving_w"] / 0.9)

    def test_bad_efficiency_rejected(self):
        for efficiency in (0, -1, 1.2, float("nan"), float("inf")):
            with self.subTest(efficiency=efficiency), self.assertRaises(ValueError):
                calculate_electricity_effect(self.case, target_id=TARGET_ID, conversion_efficiency=efficiency)

    def test_blank_target_rejected(self):
        with self.assertRaises(ValueError):
            calculate_electricity_effect(self.case, target_id=" ", conversion_efficiency=0.9)

    def test_target_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            make_savings_profile(self.effect, target_id="other_furnace", demand_w=load_profile())

    def test_variable_load_clips_savings_at_demand(self):
        profile = make_savings_profile(self.effect, target_id=TARGET_ID, demand_w=load_profile())
        self.assertAlmostEqual(profile[(1, 1, 1)], self.effect.avoided_electricity_w)
        self.assertEqual(profile[(1, 1, 2)], 1000.0)
        self.assertEqual(profile[(1, 1, 3)], 0.0)

    def test_invalid_demand_rejected(self):
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                make_savings_profile(self.effect, target_id=TARGET_ID, demand_w={(1, 1, 1): value})

    def test_solver_baseline_and_investment(self):
        baseline = solve_scenario(self.effect, insulation_available=False, verbose=False)
        retrofit = solve_scenario(self.effect, insulation_available=True, verbose=False)
        self.assertEqual(baseline.status, "optimal")
        self.assertEqual(retrofit.status, "optimal")
        self.assertTrue(retrofit.selected)
        self.assertLess(retrofit.objective_eur, baseline.objective_eur)
        self.assertAlmostEqual(retrofit.purchases_w[(1, 1, 3)], 0.0)


if __name__ == "__main__":
    unittest.main()
