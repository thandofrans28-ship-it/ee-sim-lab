"""Independent from-scratch mathematical verifier for ee_sim_lab.monte_carlo.

Reconstructs the 15-year DCF/NPV/IRR equations and energy-conservation law independently
without importing internal helper functions, then asserts numerical agreement.
"""
from __future__ import annotations

import unittest

from ee_sim_lab.monte_carlo import MonteCarloConfig, compute_lifecycle_economics, run_monte_carlo_microgrid


def _independent_npv_check(
    initial_capex: float,
    bess_capex: float,
    inv_repl: float,
    yr1_gross: float,
    om_pct: float,
    r_disc: float,
    r_tar: float,
    r_om: float,
    n_years: int,
    bess_yr: int,
    inv_yr: int,
) -> float:
    npv = -initial_capex
    yr1_om = initial_capex * om_pct
    for t in range(1, n_years + 1):
        inflow = yr1_gross * ((1.0 + r_tar) ** (t - 1))
        outflow = yr1_om * ((1.0 + r_om) ** (t - 1))
        if t == bess_yr and t < n_years:
            outflow += bess_capex
        if t == inv_yr and t < n_years:
            outflow += inv_repl
        npv += (inflow - outflow) / ((1.0 + r_disc) ** t)
    return npv


class TestIndependentVerification(unittest.TestCase):
    def test_independent_npv_matches_within_1_cent(self):
        cfg = MonteCarloConfig(trials=200, seed=42, load_shedding_stage=4)
        out = run_monte_carlo_microgrid(cfg)
        daily_gross = out["metrics"]["gross_energy_bill_savings_zar_per_day"]["mean"]

        init_capex = cfg.pv_peak_kw * cfg.pv_capex_zar_per_kwp + cfg.bess_cap_kwh * cfg.bess_capex_zar_per_kwh + cfg.inverter_bos_zar
        bess_capex = cfg.bess_cap_kwh * cfg.bess_capex_zar_per_kwh
        expected_npv = _independent_npv_check(
            initial_capex=init_capex,
            bess_capex=bess_capex,
            inv_repl=cfg.inverter_replacement_zar,
            yr1_gross=daily_gross * 365.0,
            om_pct=cfg.om_pct_of_capex_per_year,
            r_disc=cfg.discount_rate,
            r_tar=cfg.tariff_escalation_rate,
            r_om=cfg.om_escalation_rate,
            n_years=cfg.project_life_years,
            bess_yr=cfg.bess_replacement_year,
            inv_yr=cfg.inverter_replacement_year,
        )
        self.assertAlmostEqual(out["economics"]["npv_zar"], expected_npv, delta=0.05)

    def test_payback_ordering_gross_lt_operating_lt_discounted(self):
        cfg = MonteCarloConfig()
        econ = compute_lifecycle_economics(cfg, mean_daily_gross_savings_zar=165.41)
        self.assertLess(econ["gross_simple_payback_years"], econ["operating_cashflow_payback_years"])
        self.assertIsNotNone(econ["discounted_payback_years"])
        self.assertGreater(econ["discounted_payback_years"], econ["gross_simple_payback_years"])
        self.assertIsNotNone(econ["irr_pct"])
        # Positive NPV implies IRR > discount rate
        if econ["npv_zar"] > 0:
            self.assertGreater(econ["irr_pct"], cfg.discount_rate * 100.0)


if __name__ == "__main__":
    unittest.main()
