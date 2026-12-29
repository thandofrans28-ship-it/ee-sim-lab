"""Unit tests for Separately Excited DC Motor & RK4 Start-Up Transient."""

from __future__ import annotations

import unittest

from ee_sim_lab.dc_motor_drive import (
    DCMotorParams,
    dc_motor_steady_state,
    simulate_dc_motor_startup,
)


class TestDCMotorDrive(unittest.TestCase):
    def test_rk4_startup_converges_to_exact_algebraic_steady_state(self) -> None:
        p = DCMotorParams(r_a_ohm=0.5, l_a_h=0.015, k_t_nm_per_a=1.2, j_kg_m2=0.08, b_viscous=0.01)
        ss = dc_motor_steady_state(p, v_armature_v=120.0, t_load_nm=15.0)
        tr = simulate_dc_motor_startup(p, v_armature_v=120.0, t_load_nm=15.0, t_end_s=2.5, dt_s=0.001)
        self.assertAlmostEqual(tr.final_speed_rpm, ss.speed_rpm, places=2)
        self.assertAlmostEqual(tr.final_current_a, ss.armature_current_a, places=2)
        # Inrush current at start-up must significantly exceed steady-state current
        self.assertGreater(tr.peak_inrush_a, ss.armature_current_a * 2.0)

    def test_field_weakening_increases_no_load_speed(self) -> None:
        p = DCMotorParams()
        base = dc_motor_steady_state(p, v_armature_v=120.0, t_load_nm=2.0, flux_scale=1.0)
        weak = dc_motor_steady_state(p, v_armature_v=120.0, t_load_nm=2.0, flux_scale=0.7)
        self.assertGreater(weak.speed_rpm, base.speed_rpm)


if __name__ == "__main__":
    unittest.main()
