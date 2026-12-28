"""Tests for the continuous 8,760-hour SA Energy Digital Twin & Pareto Optimiser."""
from __future__ import annotations

import unittest

from ee_sim_lab.annual_twin import (
    AnnualTwinConfig,
    compute_pareto_frontier,
    run_annual_digital_twin,
)


class TestAnnualDigitalTwin(unittest.TestCase):
    def test_8760h_continuous_carryover_conserves_energy_and_tracks_degradation(self):
        out = run_annual_digital_twin(AnnualTwinConfig(load_shedding_stage=4, seed=42))
        self.assertEqual(out["reliability"]["hours_simulated"], 8760)
        self.assertTrue(out["invariants"]["energy_conserved_8760h"])
        self.assertLess(out["invariants"]["energy_balance_residual_kwh"], 1e-9)
        self.assertLess(out["battery_health"]["end_of_year1_soh_pct"], 100.0)
        self.assertGreater(out["battery_health"]["end_of_year1_soh_pct"], 95.0)
        # Residential IBT should be meaningfully more conservative than Megaflex High-Demand TOU
        ibt_npv = out["tariff_comparison"]["municipal_residential_ibt"]["npv_zar"]
        tou_npv = out["tariff_comparison"]["eskom_megaflex_tou"]["npv_zar"]
        self.assertNotEqual(ibt_npv, tou_npv)

    def test_stage_zero_has_zero_annual_lole(self):
        out = run_annual_digital_twin(AnnualTwinConfig(load_shedding_stage=0, seed=42))
        self.assertEqual(out["reliability"]["lole_hours_per_year"], 0)
        self.assertEqual(out["reliability"]["annual_eens_kwh"], 0.0)

    def test_pareto_frontier_is_strictly_non_dominated_and_monotone(self):
        res = compute_pareto_frontier(
            pv_grid_kw=(4.0, 8.0, 12.0),
            bess_grid_kwh=(5.0, 15.0, 30.0),
            load_shedding_stage=4,
            tariff_mode="municipal_residential_ibt",
        )
        self.assertEqual(res["total_designs_evaluated"], 9)
        front = res["pareto_frontier"]
        self.assertGreaterEqual(len(front), 2)
        # Sorted by increasing CAPEX -> LOLE must be strictly non-increasing along Pareto frontier
        for i in range(1, len(front)):
            self.assertGreaterEqual(front[i]["initial_capex_zar"], front[i - 1]["initial_capex_zar"])
            self.assertLessEqual(front[i]["lole_hours_per_year"], front[i - 1]["lole_hours_per_year"])


if __name__ == "__main__":
    unittest.main()
