"""Differential & physics-invariant tests for IEEE 9/14-bus, FDLF vs NR, swing equation, and IEEE 519-2022."""

from __future__ import annotations

import unittest

from ee_sim_lab.grid_dynamics import (
    evaluate_ieee519_pcc_compliance,
    ieee519_voltage_thd_limit_pct,
    ieee_9bus_wscc,
    ieee_14bus_benchmark,
    simulate_frequency_response,
    solve_fast_decoupled_xb,
)
from ee_sim_lab.ieee_power_flow import solve_ac_newton_raphson


class TestGridDynamicsAndBenchmarks(unittest.TestCase):
    def test_ieee_9bus_nr_and_fdlf_differential_agreement(self) -> None:
        buses, branches = ieee_9bus_wscc()
        nr = solve_ac_newton_raphson(buses, branches, tol=1e-10)
        fdlf = solve_fast_decoupled_xb(buses, branches, tol=1e-8)
        self.assertTrue(nr["converged"])
        self.assertTrue(fdlf["converged"])
        for v_nr, v_fd in zip(nr["vm_pu"], fdlf["vm_pu"]):
            self.assertAlmostEqual(v_nr, v_fd, places=5)
        for a_nr, a_fd in zip(nr["angles_deg"], fdlf["angles_deg"]):
            self.assertAlmostEqual(a_nr, a_fd, places=4)
        # WSCC 9-bus textbook total losses ~0.0464 p.u. (4.64 MW)
        self.assertAlmostEqual(nr["total_losses_pu"], 0.0464, places=3)

    def test_ieee_14bus_nr_and_fdlf_differential_agreement(self) -> None:
        buses, branches = ieee_14bus_benchmark()
        nr = solve_ac_newton_raphson(buses, branches, tol=1e-10)
        fdlf = solve_fast_decoupled_xb(buses, branches, tol=1e-8)
        self.assertTrue(nr["converged"])
        self.assertTrue(fdlf["converged"])
        for v_nr, v_fd in zip(nr["vm_pu"], fdlf["vm_pu"]):
            self.assertAlmostEqual(v_nr, v_fd, places=5)

    def test_swing_equation_matches_analytical_steady_state_and_inertia_law(self) -> None:
        # 5% generation trip on 50 Hz SA grid (H=4.5s, D=1.0, R=0.05 -> df_ss = -50*0.05/21 = -0.1190 Hz)
        res = simulate_frequency_response(delta_p_pu=0.05, inertia_h_s=4.5, damping_d_pu=1.0, droop_r=0.05, duration_s=30.0)
        self.assertLess(res["steady_state_error_hz"], 1e-3)
        self.assertLess(res["nadir_hz"], res["final_hz"])
        # Lower inertia (higher inverter share) MUST produce steeper initial RoCoF and deeper nadir
        low_h = simulate_frequency_response(delta_p_pu=0.05, inertia_h_s=2.0, damping_d_pu=1.0, droop_r=0.05, duration_s=30.0)
        self.assertGreater(low_h["max_rocof_hz_per_s"], res["max_rocof_hz_per_s"])
        self.assertLess(low_h["nadir_hz"], res["nadir_hz"])

    def test_ieee519_2022_voltage_level_limits(self) -> None:
        self.assertEqual(ieee519_voltage_thd_limit_pct(0.4), 8.0)
        self.assertEqual(ieee519_voltage_thd_limit_pct(11.0), 5.0)
        self.assertEqual(ieee519_voltage_thd_limit_pct(132.0), 2.5)
        self.assertEqual(ieee519_voltage_thd_limit_pct(400.0), 1.5)
        # 6% THD passes at 400 V LV (<=8%) but FAILS at 11 kV MV (<=5%)
        lv = evaluate_ieee519_pcc_compliance(0.4, 100.0, {5: 6.0})
        mv = evaluate_ieee519_pcc_compliance(11.0, 100.0, {5: 6.0})
        self.assertTrue(lv["compliant"])
        self.assertFalse(mv["compliant"])


if __name__ == "__main__":
    unittest.main()
