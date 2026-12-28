"""Unit & physics-invariant tests for Hosting Capacity AC Power Flow and Financial Uncertainty."""
from __future__ import annotations

import unittest

from ee_sim_lab.financial_uncertainty import FinancialUncertaintyConfig, run_financial_uncertainty_study
from ee_sim_lab.hosting_capacity import FeederConfig, run_hosting_capacity_study, solve_radial_power_flow


class TestHostingCapacityAndFinancialUncertainty(unittest.TestCase):
    def test_radial_ac_power_flow_converges_and_conserves_active_power(self):
        cfg = FeederConfig()
        res0 = solve_radial_power_flow(cfg, pv_kw_per_bus=0.0)
        res_pv = solve_radial_power_flow(cfg, pv_kw_per_bus=25.0)
        self.assertTrue(res0["converged"])
        self.assertTrue(res_pv["converged"])
        self.assertLess(res0["p_balance_err_kw"], 1e-7)
        self.assertLess(res_pv["p_balance_err_kw"], 1e-7)
        # Zero PV -> voltage drops along feeder; high PV -> reverse flow & voltage rise
        self.assertLess(res0["bus_voltages_pu"][-1], res0["bus_voltages_pu"][0])
        self.assertTrue(res_pv["reverse_power_flow"])
        self.assertGreater(res_pv["bus_voltages_pu"][-1], res0["bus_voltages_pu"][-1])

    def test_volt_var_control_increases_or_maintains_hosting_capacity(self):
        study = run_hosting_capacity_study()
        self.assertGreater(study["hosting_capacity_no_control_kw"], 0.0)
        self.assertGreaterEqual(study["hosting_capacity_volt_var_kw"], study["hosting_capacity_no_control_kw"])

    def test_financial_uncertainty_ordering_and_scenario_contrast(self):
        ibt = run_financial_uncertainty_study(FinancialUncertaintyConfig(trials=300, seed=42, year1_gross_savings_zar=58_589.44))
        tou = run_financial_uncertainty_study(FinancialUncertaintyConfig(trials=300, seed=42, year1_gross_savings_zar=31_278.73))
        self.assertLessEqual(ibt["npv_zar"]["p5_downside"], ibt["npv_zar"]["p50_median"])
        self.assertLessEqual(ibt["npv_zar"]["p50_median"], ibt["npv_zar"]["p95_upside"])
        self.assertGreater(ibt["prob_positive_npv_pct"], tou["prob_positive_npv_pct"])


if __name__ == "__main__":
    unittest.main()
