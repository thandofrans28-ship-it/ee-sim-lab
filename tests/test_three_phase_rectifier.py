"""Unit tests for Six-Pulse 3-Phase Bridge Rectifier & Commutation Overlap."""

from __future__ import annotations

import math
import unittest

from ee_sim_lab.three_phase_rectifier import analyze_six_pulse_rectifier


class TestSixPulseRectifier(unittest.TestCase):
    def test_400v_uncontrolled_rectifier_dc_voltage_and_ideal_thd(self) -> None:
        # 400 V L-L => V_dc = 1.35047 * 400 ≈ 540.19 V; ideal 6-pulse THD ≈ 31.08%
        res = analyze_six_pulse_rectifier(400.0, 100.0, firing_angle_deg=0.0, source_inductance_h=0.0)
        self.assertAlmostEqual(res.v_dc_ideal_v, (3.0 * math.sqrt(2.0) / math.pi) * 400.0, places=6)
        self.assertAlmostEqual(res.v_dc_actual_v, res.v_dc_ideal_v, places=6)
        self.assertAlmostEqual(res.overlap_angle_deg, 0.0, places=6)
        self.assertAlmostEqual(res.ideal_current_thd_pct, 31.084, delta=0.05)

    def test_source_inductance_causes_commutation_drop_and_positive_overlap(self) -> None:
        res = analyze_six_pulse_rectifier(400.0, 120.0, firing_angle_deg=30.0, source_inductance_h=0.001, freq_hz=50.0)
        self.assertGreater(res.commutation_drop_v, 0.0)
        self.assertLess(res.v_dc_actual_v, res.v_dc_ideal_v)
        self.assertGreater(res.overlap_angle_deg, 1.0)
        self.assertLess(res.overlap_angle_deg, 30.0)


if __name__ == "__main__":
    unittest.main()
