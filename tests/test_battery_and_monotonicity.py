"""Tests for Phase III: hosting-capacity monotonicity & curtailment accounting, and Battery Science Lab."""

from __future__ import annotations

import unittest

from ee_sim_lab.battery_lab import (
    LFP_PARAMS,
    NMC_PARAMS,
    POLICIES,
    run_battery_chemistry_policy_matrix,
    simulate_battery_lifecycle,
)
from ee_sim_lab.hosting_capacity import (
    BENCHMARK_FEEDERS,
    find_exact_hosting_capacity,
    run_multi_regime_hosting_capacity_study,
    verify_feasibility_monotonicity,
)


class TestHostingCapacityMonotonicityAndCurtailment(unittest.TestCase):
    def test_all_benchmark_feeders_have_monotonic_feasibility_boundaries(self) -> None:
        rows = run_multi_regime_hosting_capacity_study()
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertTrue(row["all_monotonic"], f"Non-monotonic feasibility detected on {row['feeder']}")

    def test_volt_watt_separates_nameplate_from_usable_and_curtailed_power(self) -> None:
        lv = BENCHMARK_FEEDERS[0]  # LV_70mm2_Al_Resistive (R/X = 5.40)
        vw = find_exact_hosting_capacity(lv, enable_volt_watt=True)
        self.assertGreater(vw["hosting_capacity_kw"], vw["usable_power_kw"])
        self.assertGreater(vw["curtailed_power_kw"], 100.0)
        self.assertGreater(vw["curtailment_pct"], 50.0)
        # Power conservation: usable + curtailed == installed nameplate
        self.assertAlmostEqual(
            vw["usable_power_kw"] + vw["curtailed_power_kw"],
            vw["hosting_capacity_kw"],
            delta=0.2,
        )

    def test_monotonicity_verifier_runs_cleanly(self) -> None:
        res = verify_feasibility_monotonicity(BENCHMARK_FEEDERS[0], enable_volt_var=True)
        self.assertTrue(res["monotonic_feasibility"])
        self.assertEqual(res["samples_checked"], 41)


class TestBatteryScienceLab(unittest.TestCase):
    def test_lfp_outlasts_nmc_and_lower_temperature_reduces_degradation(self) -> None:
        deep_25 = POLICIES[0]
        deep_35 = POLICIES[3]
        lfp_25 = simulate_battery_lifecycle(LFP_PARAMS, deep_25)
        nmc_25 = simulate_battery_lifecycle(NMC_PARAMS, deep_25)
        lfp_35 = simulate_battery_lifecycle(LFP_PARAMS, deep_35)

        # LFP should have lower LCOS and equal or fewer replacements than NMC
        self.assertLess(lfp_25["lcos_zar_per_kwh"], nmc_25["lcos_zar_per_kwh"])
        self.assertLessEqual(lfp_25["replacements_in_15yr"], nmc_25["replacements_in_15yr"])

        # 35 C hot garage must accelerate degradation vs 25 C
        lfp_25_yr1 = lfp_25["yearly_soh_pct"][0]
        lfp_35_yr1 = lfp_35["yearly_soh_pct"][0]
        self.assertLess(lfp_35_yr1, lfp_25_yr1)

    def test_full_8_scenario_matrix(self) -> None:
        matrix = run_battery_chemistry_policy_matrix()
        self.assertEqual(len(matrix), 8)
        for row in matrix:
            self.assertAlmostEqual(
                row["calendar_fade_share_pct"] + row["cycle_fade_share_pct"], 100.0, delta=0.2
            )
            self.assertGreater(row["total_delivered_mwh_15yr"], 20.0)
            self.assertGreater(row["lcos_zar_per_kwh"], 0.5)


if __name__ == "__main__":
    unittest.main()
