"""Verification tests for RLC resonance, DFT Parseval conservation, and merit-order market clearing."""

from __future__ import annotations

import math
import unittest

from ee_sim_lab.circuits_dsp_markets import (
    GeneratorBid,
    dft_spectrum,
    merit_order_market_clearing,
    rlc_series_analysis,
)


class TestCircuitsDspMarkets(unittest.TestCase):
    def test_rlc_series_resonance_exact_cancellation(self) -> None:
        # L = 1 / (2*pi*50), C = 1 / (2*pi*50) -> f0 = 50.0 Hz, XL == XC, Z == R, phase == 0 deg
        val = 1.0 / (2.0 * math.pi * 50.0)
        res = rlc_series_analysis(r_ohm=10.0, l_henry=val, c_farad=val, f_hz=50.0)
        self.assertAlmostEqual(res["f_resonant_hz"], 50.0, places=5)
        self.assertAlmostEqual(res["xl_ohm"], res["xc_ohm"], places=5)
        self.assertAlmostEqual(res["z_mag_ohm"], 10.0, places=5)
        self.assertAlmostEqual(res["z_phase_deg"], 0.0, places=5)

    def test_dft_recovers_50hz_fundamental_and_conserves_parseval_energy(self) -> None:
        sr = 800.0
        n = 64  # exact integer cycles for 50 Hz (4 cycles) and 150 Hz (12 cycles)
        samples = [
            2.0 * math.sin(2.0 * math.pi * 50.0 * i / sr)
            + 0.5 * math.sin(2.0 * math.pi * 150.0 * i / sr)
            for i in range(n)
        ]
        spec = dft_spectrum(samples, sample_rate_hz=sr)
        self.assertAlmostEqual(spec["peak_freq_hz"], 50.0, places=3)
        self.assertAlmostEqual(spec["peak_amplitude"], 2.0, places=4)
        self.assertLess(spec["parseval_residual"], 1e-10)

    def test_merit_order_clearing_sets_marginal_price_and_surplus(self) -> None:
        bids = [
            GeneratorBid("SolarPV", 500.0, 0.0),
            GeneratorBid("CoalBase", 1500.0, 650.0),
            GeneratorBid("OCGT", 600.0, 5800.0),
        ]
        # Demand = 1800 MW -> 500 Solar + 1300 CoalBase -> SMP = R 650/MWh
        res = merit_order_market_clearing(bids, demand_mw=1800.0)
        self.assertEqual(res["smp_zar_per_mwh"], 650.0)
        self.assertEqual(res["unserved_mw"], 0.0)
        self.assertEqual(res["dispatch_mw"]["SolarPV"], 500.0)
        self.assertEqual(res["dispatch_mw"]["CoalBase"], 1300.0)
        self.assertEqual(res["dispatch_mw"]["OCGT"], 0.0)
        # Producer surplus = SolarPV earns 500 * (650 - 0) = R 325,000
        self.assertAlmostEqual(res["producer_surplus_zar"], 325000.0, places=2)

    def test_merit_order_scarcity_triggers_voll_price(self) -> None:
        bids = [GeneratorBid("Coal", 1000.0, 650.0)]
        res = merit_order_market_clearing(bids, demand_mw=1200.0, voll_zar_per_mwh=15000.0)
        self.assertEqual(res["unserved_mw"], 200.0)
        self.assertEqual(res["smp_zar_per_mwh"], 15000.0)


if __name__ == "__main__":
    unittest.main()
