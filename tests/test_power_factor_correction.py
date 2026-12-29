"""Unit tests for Industrial Power Factor Correction & Harmonic Resonance Check."""

from __future__ import annotations

import unittest

from ee_sim_lab.power_factor_correction import design_pfc_bank


class TestPowerFactorCorrection(unittest.TestCase):
    def test_500kw_plant_pfc_sizing_and_kva_savings(self) -> None:
        # 500 kW from PF=0.75 to PF=0.96 => Q_c = 500*(tan(acos(0.75)) - tan(acos(0.96))) ≈ 295.1 kVAr
        res = design_pfc_bank(
            active_power_kw=500.0,
            pf_initial=0.75,
            pf_target=0.96,
            demand_charge_zar_per_kva_month=280.0,
            cap_cost_zar_per_kvar=650.0,
        )
        self.assertAlmostEqual(res.required_qc_kvar, 295.125, delta=0.5)
        self.assertAlmostEqual(res.s_initial_kva, 500.0 / 0.75, places=4)
        self.assertAlmostEqual(res.s_target_kva, 500.0 / 0.96, places=4)
        self.assertGreater(res.kva_saved, 140.0)
        self.assertGreater(res.monthly_saving_zar, 40000.0)
        assert res.simple_payback_months is not None
        self.assertLess(res.simple_payback_months, 6.0)

    def test_parallel_resonance_near_5th_harmonic_is_flagged(self) -> None:
        # Choose fault_level_mva so h_res = sqrt(S_sc_kVA / Q_c) ≈ 5.0
        base = design_pfc_bank(500.0, 0.75, 0.96)
        s_sc_mva = (25.0 * base.required_qc_kvar) / 1000.0
        res = design_pfc_bank(500.0, 0.75, 0.96, fault_level_mva=s_sc_mva)
        assert res.parallel_resonance_order is not None
        self.assertAlmostEqual(res.parallel_resonance_order, 5.0, places=5)
        self.assertTrue(res.harmonic_resonance_risk)


if __name__ == "__main__":
    unittest.main()
