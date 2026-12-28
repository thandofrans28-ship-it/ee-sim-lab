"""Scientific verification tests for IEEE 5-bus AC/DC power flow, PV nose curve, and IEEE 519 THD."""

from __future__ import annotations

import unittest

from ee_sim_lab.ieee_power_flow import (
    compute_thd_ieee519,
    ieee_5bus_benchmark,
    pv_nose_curve,
    solve_ac_newton_raphson,
    solve_dc_power_flow,
)


class TestIeeePowerFlow(unittest.TestCase):
    def test_ieee_5bus_ac_converges_and_matches_textbook(self) -> None:
        buses, branches = ieee_5bus_benchmark()
        ac = solve_ac_newton_raphson(buses, branches)
        self.assertTrue(ac["converged"])
        self.assertLess(ac["max_mismatch_pu"], 1e-10)
        # Stagg & El-Abiad 5-bus textbook reference voltages:
        # Bus 0=1.06, Bus 1=1.00, Bus 2~0.987, Bus 3~0.984, Bus 4~0.972
        self.assertAlmostEqual(ac["vm_pu"][0], 1.06, places=4)
        self.assertAlmostEqual(ac["vm_pu"][1], 1.00, places=4)
        self.assertAlmostEqual(ac["vm_pu"][2], 0.9872, places=3)
        self.assertAlmostEqual(ac["vm_pu"][3], 0.9841, places=3)
        self.assertAlmostEqual(ac["vm_pu"][4], 0.9717, places=3)
        # Total active power losses on 100 MVA base (~0.0612 p.u. = 6.12 MW)
        self.assertAlmostEqual(ac["total_losses_pu"], 0.0612, places=3)

    def test_ac_vs_dc_power_flow_consistency(self) -> None:
        buses, branches = ieee_5bus_benchmark()
        ac = solve_ac_newton_raphson(buses, branches)
        dc = solve_dc_power_flow(buses, branches)
        self.assertEqual(dc["total_losses_pu"], 0.0)
        # DC angles must agree in sign and within ~1.5 deg of AC angles on 5-bus system
        for i in range(1, 5):
            self.assertLess(abs(ac["angles_deg"][i] - dc["angles_deg"][i]), 1.5)

    def test_pv_nose_curve_monotonic_voltage_drop(self) -> None:
        buses, branches = ieee_5bus_benchmark()
        curve = pv_nose_curve(buses, branches, monitored_bus=4, step=0.5, max_lambda=4.0)
        self.assertGreaterEqual(len(curve), 4)
        voltages = [pt["v_monitored_pu"] for pt in curve]
        self.assertEqual(voltages, sorted(voltages, reverse=True))

    def test_ieee519_thd_calculation(self) -> None:
        # 3-4-5 Pythagorean check: V5=3V, V7=4V on V1=100V -> THD = 5.0%
        res = compute_thd_ieee519(100.0, {5: 3.0, 7: 4.0}, limit_pct=8.0)
        self.assertAlmostEqual(res["thd_pct"], 5.0, places=4)
        self.assertTrue(res["compliant"])
        high = compute_thd_ieee519(100.0, {3: 6.0, 5: 8.0}, limit_pct=8.0)
        self.assertAlmostEqual(high["thd_pct"], 10.0, places=4)
        self.assertFalse(high["compliant"])


if __name__ == "__main__":
    unittest.main()
