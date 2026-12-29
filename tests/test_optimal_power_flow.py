"""Verification tests for 3-bus meshed DC-OPF, KKT shadow prices, LMP separation, and congestion rent."""

from __future__ import annotations

import unittest

from ee_sim_lab.optimal_power_flow import ThreeBusOPFSpec, solve_three_bus_dc_opf


class TestOptimalPowerFlow(unittest.TestCase):
    def test_uncongested_dc_opf_dispatches_cheapest_generator_and_uniform_lmp(self) -> None:
        res = solve_three_bus_dc_opf(ThreeBusOPFSpec(demand_bus3_mw=180.0, f12_max_mw=100.0))
        self.assertFalse(res["congested"])
        self.assertAlmostEqual(res["p1_mw"], 180.0, places=5)
        self.assertAlmostEqual(res["p2_mw"], 0.0, places=5)
        self.assertAlmostEqual(res["f12_mw"], 60.0, places=5)  # 1/3 of 180 MW
        self.assertEqual(res["lmp_bus1_zar_per_mwh"], 500.0)
        self.assertEqual(res["lmp_bus3_zar_per_mwh"], 500.0)
        self.assertAlmostEqual(res["congestion_rent_zar"], 0.0, places=2)

    def test_congested_dc_opf_matches_exact_kkt_lmp_and_congestion_rent(self) -> None:
        # Equal reactances: f12 = (P1 - P2)/3 <= 40, P1 + P2 = 180 -> P1=150, P2=30
        # LMP1 = 500, LMP2 = 1200, LMP3 = (500 + 1200)/2 = 850 (midpoint for symmetric network!)
        # Congestion rent = 180*850 - (150*500 + 30*1200) = 153000 - 111000 = 42000 = mu12 * f12 = 1050 * 40
        res = solve_three_bus_dc_opf(ThreeBusOPFSpec(demand_bus3_mw=180.0, f12_max_mw=40.0))
        self.assertTrue(res["congested"])
        self.assertAlmostEqual(res["p1_mw"], 150.0, places=5)
        self.assertAlmostEqual(res["p2_mw"], 30.0, places=5)
        self.assertAlmostEqual(res["f12_mw"], 40.0, places=5)
        self.assertAlmostEqual(res["lmp_bus1_zar_per_mwh"], 500.0, places=4)
        self.assertAlmostEqual(res["lmp_bus2_zar_per_mwh"], 1200.0, places=4)
        self.assertAlmostEqual(res["lmp_bus3_zar_per_mwh"], 850.0, places=4)
        self.assertAlmostEqual(res["shadow_price_mu12_zar_per_mwh"], 1050.0, places=4)
        # Fundamental OPF identity: congestion rent == mu_12 * f12_max
        self.assertAlmostEqual(
            res["congestion_rent_zar"],
            res["shadow_price_mu12_zar_per_mwh"] * res["f12_mw"],
            places=2,
        )


if __name__ == "__main__":
    unittest.main()
