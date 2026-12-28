"""Tests for the Scientific Ablation Study and leap-year 8,784h Digital Twin."""
from __future__ import annotations

import unittest

from ee_sim_lab.ablation import run_ablation_study
from ee_sim_lab.annual_twin import AnnualTwinConfig, build_synthetic_sa_weather_year, run_annual_digital_twin


class TestAblationAndLeapYear(unittest.TestCase):
    def test_ablation_study_all_6_steps_conserve_energy_and_isolate_effects(self):
        rows = run_ablation_study(stage=4, seed=42)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["energy_conserved"] for r in rows))
        # Multi-day SOC carryover must increase LOLE vs daily SOC reset
        self.assertGreater(rows[1]["lole_hours"], rows[0]["lole_hours"])
        # True seasonal Megaflex must lower NPV vs year-round High-Demand Megaflex
        self.assertLess(rows[4]["npv_zar"], rows[3]["npv_zar"])

    def test_leap_year_8784_hours_handled_without_truncation(self):
        w = build_synthetic_sa_weather_year(seed=42)
        # Extend by 24 hours to simulate a 366-day leap year (8,784h)
        w_leap = {
            **w,
            "hours": 8784,
            "ghi_w_m2": w["ghi_w_m2"] + w["ghi_w_m2"][:24],
            "temp_c": w["temp_c"] + w["temp_c"][:24],
        }
        out = run_annual_digital_twin(AnnualTwinConfig(load_shedding_stage=4, seed=42), weather=w_leap)
        self.assertEqual(out["reliability"]["hours_simulated"], 8784)
        self.assertEqual(out["reliability"]["days_simulated"], 366)
        self.assertTrue(out["invariants"]["energy_conserved_8760h"])


if __name__ == "__main__":
    unittest.main()
