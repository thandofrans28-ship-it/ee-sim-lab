"""Unit tests for Voltage Stability & P-V Nose-Curve Saddle-Node Bifurcation."""

from __future__ import annotations

import math
import unittest

from ee_sim_lab.voltage_stability import analyze_pv_nose_curve


class TestVoltageStability(unittest.TestCase):
    def test_unity_power_factor_exact_nose_point(self) -> None:
        # At PF=1.0, E=1.0, X=0.25 => P_max = E^2 / (2*X) = 2.0 pu, V_crit = 1 / sqrt(2)
        res = analyze_pv_nose_curve(e_source_pu=1.0, x_line_pu=0.25, power_factor=1.0, p_operating_pu=1.0)
        self.assertTrue(res.is_feasible)
        self.assertAlmostEqual(res.p_max_pu, 2.0, places=9)
        self.assertAlmostEqual(res.v_crit_pu, 1.0 / math.sqrt(2.0), places=9)
        self.assertAlmostEqual(res.loadability_margin_pct, 50.0, places=6)
        assert res.v_operating_pu is not None
        self.assertGreater(res.v_operating_pu, res.v_crit_pu)

    def test_leading_capacitor_compensation_increases_p_max(self) -> None:
        lag = analyze_pv_nose_curve(1.0, 0.2, power_factor=0.9, leading=False)
        unity = analyze_pv_nose_curve(1.0, 0.2, power_factor=1.0, leading=False)
        lead = analyze_pv_nose_curve(1.0, 0.2, power_factor=0.9, leading=True)
        self.assertLess(lag.p_max_pu, unity.p_max_pu)
        self.assertLess(unity.p_max_pu, lead.p_max_pu)

    def test_overload_beyond_p_max_is_infeasible(self) -> None:
        res = analyze_pv_nose_curve(1.0, 0.25, power_factor=1.0, p_operating_pu=2.5)
        self.assertFalse(res.is_feasible)
        self.assertIsNone(res.v_operating_pu)
        self.assertLess(res.loadability_margin_pct, 0.0)


if __name__ == "__main__":
    unittest.main()
