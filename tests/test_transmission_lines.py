"""Verification tests for long transmission line ABCD reciprocity, SIL, and Ferranti effect."""

from __future__ import annotations

import unittest

from ee_sim_lab.transmission_lines import long_line_abcd, surge_impedance_loading_mw


class TestTransmissionLines(unittest.TestCase):
    def test_400kv_eskom_scale_long_line_reciprocity_sil_and_ferranti(self) -> None:
        # Typical 400 kV 50 Hz 300 km overhead line: R=0.03 ohm/km, L=1.0 mH/km, C=11.5 nF/km
        res = long_line_abcd(
            r_ohm_per_km=0.03,
            l_h_per_km=1.0e-3,
            c_f_per_km=11.5e-9,
            length_km=300.0,
            f_hz=50.0,
        )
        # Exact two-port reciprocity: AD - BC == 1
        self.assertLess(res["reciprocity_error"], 1e-12)
        # Ferranti effect: under open-circuit (no load), Vr > Vs (|1/A| > 1.0)
        self.assertGreater(res["ferranti_no_load_vr_over_vs"], 1.02)
        # SIL of a 400 kV line with Zc ~ 295 ohm is ~542 MW
        sil = surge_impedance_loading_mw(400.0, res["z_c_ohm"])
        self.assertGreater(sil, 500.0)
        self.assertLess(sil, 600.0)


if __name__ == "__main__":
    unittest.main()
