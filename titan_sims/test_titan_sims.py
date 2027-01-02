"""Unit tests verifying all 10 TITAN Electrical Engineering simulations and HTML dashboard."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from run_all_and_validate import _is_valid, load_module, run_all

SIM_DIR = Path(__file__).resolve().parent


class TestTitanEESims(unittest.TestCase):
    def test_a_failed_or_missing_check_never_counts_as_passed(self):
        self.assertFalse(_is_valid({}))
        self.assertFalse(_is_valid({"verification": {"passed": False}}))
        self.assertFalse(_is_valid({"verification": {}}))
        self.assertTrue(_is_valid({"verification": {"passed": True}}))

    def test_all_10_simulations_run_and_pass_their_own_checks(self):
        summary = run_all()
        self.assertEqual(summary["total_simulations"], 10)
        self.assertEqual([r["file"] for r in summary["simulations"] if not r["validated"]], [])
        self.assertTrue(summary["all_passed"])
        self.assertTrue((SIM_DIR / "titan_sims_results.json").exists())
        loaded = json.loads((SIM_DIR / "titan_sims_results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(loaded["simulations"]), 10)

    def test_battery_keeps_a_reserve_and_a_battery_too_small_still_fails(self):
        mod = load_module(SIM_DIR / "01_solar_bess_microgrid.py")
        stage4 = mod.run_simulation()["scenarios"]["stage4"]
        self.assertEqual(stage4["unserved_energy_kwh"], 0.0)
        small = mod.run_simulation({"bess_cap_kwh": 8.0})
        self.assertFalse(small["verification"]["checks"]["full_stage4_survivability"])

    def test_inverter_edges_are_not_rounded_to_the_sample_grid(self):
        mod = load_module(SIM_DIR / "03_buck_boost_inverter.py")
        np = mod.np
        # d falls from +1 to -3 across one sample: it is positive for a quarter of it.
        self.assertAlmostEqual(float(mod._high_fraction(np.array([1.0, -3.0]))[0]), 0.25)
        res = mod.run_simulation({"f_carrier_hz": 3000.0})
        self.assertFalse(res["verification"]["checks"]["inverter_thd_below_3pct"])

    def test_interactive_portfolio_html_generated_with_csp(self):
        run_all()
        html_path = SIM_DIR / "index.html"
        self.assertTrue(html_path.exists())
        txt = html_path.read_text(encoding="utf-8")
        self.assertIn("Content-Security-Policy", txt)
        self.assertIn("10 of 10 pass their own built-in checks, not checked by anyone else", txt)
        self.assertNotIn("OWN CHECK FAILED", txt)
        self.assertNotIn("Independently validated", txt)


if __name__ == "__main__":
    unittest.main()
