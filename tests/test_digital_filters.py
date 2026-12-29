"""Unit tests for Windowed-Sinc FIR & Bilinear Butterworth IIR Digital Filters."""

from __future__ import annotations

import math
import unittest

from ee_sim_lab.digital_filters import (
    design_butterworth_2nd_lowpass,
    design_fir_lowpass,
)


class TestDigitalFilters(unittest.TestCase):
    def test_butterworth_2nd_exact_minus_3db_at_cutoff(self) -> None:
        fs = 1000.0
        fc = 100.0
        flt = design_butterworth_2nd_lowpass(fc, fs)
        # Unity gain at DC (0 dB), exact -3.0103 dB at cutoff, strong stopband attenuation
        self.assertAlmostEqual(flt.magnitude_db(0.0), 0.0, places=6)
        self.assertAlmostEqual(flt.magnitude_db(fc), -3.0103, places=3)
        self.assertLess(flt.magnitude_db(400.0), -25.0)

    def test_fir_lowpass_passes_50hz_and_attenuates_350hz(self) -> None:
        fs = 1000.0
        flt = design_fir_lowpass(cutoff_hz=120.0, sample_rate_hz=fs, num_taps=41)
        self.assertAlmostEqual(flt.magnitude_db(0.0), 0.0, places=6)
        self.assertGreater(flt.magnitude_db(50.0), -1.0)
        self.assertLess(flt.magnitude_db(350.0), -40.0)

        # Time-domain check: high-frequency sine attenuated heavily after transient
        x = [math.sin(2.0 * math.pi * 350.0 * n / fs) for n in range(120)]
        y = flt.apply(x)
        steady_peak = max(abs(v) for v in y[50:])
        self.assertLess(steady_peak, 0.02)


if __name__ == "__main__":
    unittest.main()
