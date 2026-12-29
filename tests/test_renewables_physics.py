"""Verification tests for Solar PV single-diode MPPT and Betz-limited wind turbine physics."""

from __future__ import annotations

import unittest

from ee_sim_lab.renewables_physics import (
    BETZ_LIMIT,
    pv_single_diode_characteristics,
    solve_pv_iv_current,
    wind_turbine_power_kw,
)


class TestRenewablesPhysics(unittest.TestCase):
    def test_pv_single_diode_mppt_and_fill_factor(self) -> None:
        ch = pv_single_diode_characteristics()
        self.assertGreater(ch["p_mp_w"], 250.0)
        self.assertGreater(ch["fill_factor"], 0.65)
        self.assertLess(ch["fill_factor"], 0.90)
        # Verify MPPT power >= sample points across I-V curve
        for frac in (0.1, 0.3, 0.5, 0.9):
            v = ch["v_oc_v"] * frac
            i_cur = solve_pv_iv_current(v, 9.5, 1e-9, 0.25, 400.0, 1.85)
            self.assertLessEqual(v * i_cur, ch["p_mp_w"] + 1e-3)

    def test_higher_series_resistance_reduces_fill_factor(self) -> None:
        low_rs = pv_single_diode_characteristics(r_s=0.1)
        high_rs = pv_single_diode_characteristics(r_s=0.8)
        self.assertGreater(low_rs["fill_factor"], high_rs["fill_factor"])
        self.assertGreater(low_rs["p_mp_w"], high_rs["p_mp_w"])

    def test_wind_turbine_cubic_scaling_and_betz_enforcement(self) -> None:
        self.assertEqual(wind_turbine_power_kw(2.5), 0.0)  # below cut-in
        self.assertEqual(wind_turbine_power_kw(26.0), 0.0)  # above cut-out
        p4 = wind_turbine_power_kw(4.0)
        p8 = wind_turbine_power_kw(8.0)
        # Doubling wind speed below rated increases power by exactly 2^3 = 8x
        self.assertAlmostEqual(p8 / p4, 8.0, places=4)
        # Exceeding Betz limit must raise ValueError
        with self.assertRaises(ValueError):
            wind_turbine_power_kw(8.0, c_p=BETZ_LIMIT + 0.01)


if __name__ == "__main__":
    unittest.main()
