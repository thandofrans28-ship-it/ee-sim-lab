"""Unit & physics-invariant tests for power electronics, induction motor, and control systems."""

from __future__ import annotations

import math
import unittest

from ee_sim_lab.power_electronics import (
    boost_converter_steady_state,
    buck_converter_steady_state,
    induction_motor_torque_slip,
    second_order_step_metrics,
)


class TestPowerElectronicsMachinesControl(unittest.TestCase):
    def test_ideal_buck_converter_gain_and_ccm(self) -> None:
        res = buck_converter_steady_state(
            v_in=48.0, duty=0.5, r_load=10.0, inductance_h=470e-6, capacitance_f=100e-6, f_sw_hz=50e3, r_l_ohm=0.0
        )
        self.assertAlmostEqual(res["v_out_v"], 24.0, places=5)
        self.assertAlmostEqual(res["efficiency"], 1.0, places=5)
        self.assertTrue(res["in_ccm"])

    def test_boost_converter_ideal_and_lossy(self) -> None:
        ideal = boost_converter_steady_state(
            v_in=12.0, duty=0.5, r_load=24.0, inductance_h=220e-6, capacitance_f=220e-6, f_sw_hz=50e3, r_l_ohm=0.0
        )
        self.assertAlmostEqual(ideal["v_out_v"], 24.0, places=5)
        self.assertAlmostEqual(ideal["efficiency"], 1.0, places=5)

        lossy = boost_converter_steady_state(
            v_in=12.0, duty=0.5, r_load=24.0, inductance_h=220e-6, capacitance_f=220e-6, f_sw_hz=50e3, r_l_ohm=0.5
        )
        self.assertLess(lossy["v_out_v"], ideal["v_out_v"])
        self.assertLess(lossy["efficiency"], 1.0)

    def test_induction_motor_breakdown_torque_is_maximum(self) -> None:
        # Standard 400 V 50 Hz 4-pole industrial motor (1500 rpm synchronous)
        params = dict(v_ll_v=400.0, f_hz=50.0, poles=4, r1=0.641, x1=1.106, r2=0.332, x2=0.464, xm=26.3)
        at_sync = induction_motor_torque_slip(**params, slip=0.0)
        self.assertEqual(at_sync["n_sync_rpm"], 1500.0)
        self.assertEqual(at_sync["torque_nm"], 0.0)

        s_max = at_sync["breakdown_slip"]
        at_max = induction_motor_torque_slip(**params, slip=s_max)
        self.assertAlmostEqual(at_max["torque_nm"], at_max["breakdown_torque_nm"], places=3)

        # Torque at other slips must be strictly <= breakdown torque
        for s in (0.02, 0.05, 0.5, 1.0):
            other = induction_motor_torque_slip(**params, slip=s)
            self.assertLessEqual(other["torque_nm"], at_max["breakdown_torque_nm"] + 1e-6)

    def test_second_order_step_response_regimes(self) -> None:
        # Classic zeta=0.5, wn=10 rad/s -> %OS = 100 * exp(-pi*0.5/sqrt(0.75)) = 16.3034%
        u = second_order_step_metrics(zeta=0.5, omega_n=10.0)
        self.assertEqual(u["regime"], "underdamped")
        self.assertAlmostEqual(u["overshoot_pct"], 16.3034, places=3)
        self.assertAlmostEqual(u["t_settle_2pct_s"], 0.8, places=4)

        c = second_order_step_metrics(zeta=1.0, omega_n=10.0)
        self.assertEqual(c["regime"], "critically_damped")
        self.assertEqual(c["overshoot_pct"], 0.0)

        o = second_order_step_metrics(zeta=1.5, omega_n=10.0)
        self.assertEqual(o["regime"], "overdamped")
        self.assertEqual(o["overshoot_pct"], 0.0)
        self.assertTrue(math.isfinite(o["t_settle_2pct_s"]))


if __name__ == "__main__":
    unittest.main()
