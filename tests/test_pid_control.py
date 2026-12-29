"""Unit tests for Closed-Loop PID Control Systems & Bode Stability Margins."""

from __future__ import annotations

import unittest

from ee_sim_lab.pid_control import (
    PIDGains,
    SecondOrderPlant,
    compute_bode_margins,
    simulate_pid_step,
    ziegler_nichols_ultimate,
)


class TestPIDControl(unittest.TestCase):
    def test_integral_action_eliminates_steady_state_error(self) -> None:
        plant = SecondOrderPlant(gain=1.0, wn=2.0, zeta=0.7)
        gains = PIDGains(kp=2.5, ki=3.0, kd=0.5)
        _, _, _, m = simulate_pid_step(plant, gains, setpoint=1.0, t_end=12.0, dt=0.002)
        self.assertLess(abs(m.steady_state_error), 1e-3)
        self.assertIsNotNone(m.rise_time_s)
        self.assertIsNotNone(m.settling_time_2pct_s)
        self.assertGreater(m.iae, 0.0)
        self.assertGreater(m.ise, 0.0)

    def test_proportional_only_has_known_steady_state_offset(self) -> None:
        # For DC gain G(0) = K, P-only steady-state output is (Kp*K) / (1 + Kp*K)
        plant = SecondOrderPlant(gain=1.5, wn=3.0, zeta=0.8)
        kp = 2.0
        gains = PIDGains(kp=kp, ki=0.0, kd=0.0)
        _, _, _, m = simulate_pid_step(plant, gains, setpoint=1.0, t_end=10.0, dt=0.002)
        expected_ss = (kp * plant.gain) / (1.0 + kp * plant.gain)
        self.assertAlmostEqual(m.steady_state_value, expected_ss, places=3)

    def test_anti_windup_respects_actuator_limits(self) -> None:
        plant = SecondOrderPlant(gain=1.0, wn=2.0, zeta=0.6)
        gains = PIDGains(kp=8.0, ki=6.0, kd=0.5, u_min=-1.5, u_max=1.5)
        _, _, controls, m = simulate_pid_step(plant, gains, setpoint=1.0, t_end=12.0, dt=0.002)
        self.assertLessEqual(max(controls), 1.5 + 1e-12)
        self.assertGreaterEqual(min(controls), -1.5 - 1e-12)
        self.assertLess(abs(m.steady_state_error), 1e-2)

    def test_disturbance_rejection_with_integral_term(self) -> None:
        plant = SecondOrderPlant(gain=1.0, wn=3.0, zeta=0.7)
        gains = PIDGains(kp=3.0, ki=4.0, kd=0.6)
        _, _, _, m = simulate_pid_step(
            plant, gains, setpoint=1.0, t_end=15.0, dt=0.002,
            disturbance_time=5.0, disturbance_mag=-0.3,
        )
        self.assertLess(abs(m.steady_state_error), 5e-3)

    def test_ziegler_nichols_tuning_formulas(self) -> None:
        p = ziegler_nichols_ultimate(10.0, 2.0, "P")
        pi = ziegler_nichols_ultimate(10.0, 2.0, "PI")
        pid = ziegler_nichols_ultimate(10.0, 2.0, "PID")
        self.assertAlmostEqual(p.kp, 5.0)
        self.assertAlmostEqual(pi.kp, 4.5)
        self.assertAlmostEqual(pid.kp, 6.0)
        self.assertAlmostEqual(pid.ki, 6.0)
        self.assertAlmostEqual(pid.kd, 1.5)

    def test_bode_margins_positive_for_well_tuned_pid(self) -> None:
        plant = SecondOrderPlant(gain=1.0, wn=2.0, zeta=0.7)
        gains = PIDGains(kp=2.0, ki=1.5, kd=0.8)
        margins = compute_bode_margins(plant, gains)
        self.assertTrue(margins.is_stable)
        self.assertIsNotNone(margins.phase_margin_deg)
        assert margins.phase_margin_deg is not None
        self.assertGreater(margins.phase_margin_deg, 30.0)


if __name__ == "__main__":
    unittest.main()
