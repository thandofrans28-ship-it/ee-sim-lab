"""Unit tests for IEEE 33-Bus Radial Distribution Benchmark (Baran & Wu 1989 & MATPOWER case33bw)."""

import unittest

from ee_sim_lab.ieee_33bus import (
    find_ieee_33bus_collapse_load_factor,
    ieee_33bus_benchmark,
    solve_ieee_33bus_summary,
)


class TestIEEE33Bus(unittest.TestCase):
    def test_baran_wu_1989_matches_published_benchmark(self):
        buses, branches = ieee_33bus_benchmark(variant="baran_wu_1989")
        self.assertEqual(len(buses), 33)
        self.assertEqual(len(branches), 32)
        res = solve_ieee_33bus_summary(variant="baran_wu_1989")
        self.assertTrue(res["converged"])
        self.assertLess(res["max_mismatch_pu"], 1e-10)
        # Published Baran & Wu (1989) benchmark: P_loss = 202.68 kW, V_min = 0.9131 pu at Bus 18
        self.assertEqual(res["total_load_kw"], 3715.0)
        self.assertEqual(res["min_voltage_bus"], 18)
        self.assertAlmostEqual(res["min_voltage_pu"], 0.91309, places=4)
        self.assertAlmostEqual(res["total_active_loss_kw"], 202.677, places=1)

    def test_matpower_case33bw_variant_matches_known_loss_and_voltage(self):
        res = solve_ieee_33bus_summary(variant="matpower_case33bw")
        self.assertTrue(res["converged"])
        self.assertEqual(res["min_voltage_bus"], 18)
        # MATPOWER case33bw (branch 7-8 R=1.7114, X=1.2351): P_loss ~ 210.99 kW, V_min ~ 0.9038 pu
        self.assertAlmostEqual(res["min_voltage_pu"], 0.90377, places=4)
        self.assertAlmostEqual(res["total_active_loss_kw"], 210.99, places=0)

    def test_voltage_collapse_loadability_margin(self):
        col = find_ieee_33bus_collapse_load_factor(variant="baran_wu_1989")
        # IEEE 33-bus static loadability limit is ~3.5-3.7x nominal load
        self.assertGreater(col["max_feasible_load_multiplier"], 3.0)
        self.assertLess(col["max_feasible_load_multiplier"], 4.5)


if __name__ == "__main__":
    unittest.main()
