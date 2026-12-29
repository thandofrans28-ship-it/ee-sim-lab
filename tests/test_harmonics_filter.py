"""Unit tests for Harmonic Power Quality & Single-Tuned Passive Shunt Filter Design."""

from __future__ import annotations

import math
import unittest

from ee_sim_lab.harmonics_filter import analyze_harmonics, design_single_tuned_filter


class TestHarmonicsFilter(unittest.TestCase):
    def test_six_pulse_vfd_harmonic_spectrum_thd_and_true_pf(self) -> None:
        # Idealized 6-pulse rectifier harmonics (5th=20%, 7th=14%, 11th=9%, 13th=7%)
        res = analyze_harmonics(
            fundamental_rms=100.0,
            harmonics_rms={5: 20.0, 7: 14.0, 11: 9.0, 13: 7.0},
            displacement_pf=0.96,
        )
        expected_thd = math.sqrt(20**2 + 14**2 + 9**2 + 7**2)
        self.assertAlmostEqual(res.thd_pct, expected_thd, places=6)
        self.assertEqual(res.dominant_harmonic_order, 5)
        self.assertAlmostEqual(res.dominant_harmonic_pct, 20.0, places=6)
        self.assertLess(res.true_power_factor, 0.96)
        self.assertGreater(res.true_power_factor, 0.90)

    def test_single_tuned_50hz_filter_resonates_at_exact_tuning_frequency(self) -> None:
        flt = design_single_tuned_filter(
            v_ll_v=400.0,
            q_c_var=50_000.0,
            h_tune=4.7,
            f_fundamental_hz=50.0,
            quality_factor=50.0,
        )
        self.assertAlmostEqual(flt.resonant_freq_hz, 4.7 * 50.0, places=8)
        z_res = flt.impedance(flt.resonant_freq_hz)
        # At series resonance, imaginary reactance cancels to ~0 and |Z| == R
        self.assertAlmostEqual(z_res.imag, 0.0, places=9)
        self.assertAlmostEqual(abs(z_res), flt.r_ohms, places=9)
        # At fundamental 50 Hz, filter must appear strongly capacitive (Im(Z) < 0)
        z_fund = flt.impedance(50.0)
        self.assertLess(z_fund.imag, 0.0)
        self.assertGreater(abs(z_fund), 20.0 * abs(z_res))


if __name__ == "__main__":
    unittest.main()
