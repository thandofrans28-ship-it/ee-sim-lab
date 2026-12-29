"""Unit tests for LiFePO4 1st-Order Thevenin Battery ECM."""

from __future__ import annotations

import unittest

from ee_sim_lab.battery_ecm import (
    TheveninCellParams,
    lfp_ocv_curve,
    simulate_thevenin_profile,
)


class TestBatteryECM(unittest.TestCase):
    def test_lfp_ocv_is_monotonically_increasing_across_soc(self) -> None:
        socs = [i / 20.0 for i in range(21)]
        ocvs = [lfp_ocv_curve(s) for s in socs]
        for i in range(len(ocvs) - 1):
            self.assertGreater(ocvs[i + 1], ocvs[i])
        self.assertGreater(ocvs[10], 3.20)
        self.assertLess(ocvs[10], 3.35)

    def test_discharge_pulse_voltage_sag_and_relaxation(self) -> None:
        params = TheveninCellParams(q_nom_ah=100.0, r0_ohm=0.002, r1_ohm=0.0015, c1_farad=15000.0)
        # 60s at 1C (100 A) discharge followed by 120s rest (0 A)
        profile = [100.0] * 60 + [0.0] * 120
        res = simulate_thevenin_profile(params, profile, dt_s=1.0, initial_soc=0.80)
        # SOC drop = 100 A * 60 s / (3600 * 100 Ah) = 1/60 ≈ 0.01667
        self.assertAlmostEqual(res.final_soc, 0.80 - (60.0 / 3600.0), places=6)
        # Terminal voltage under load must sag below relaxed final voltage
        self.assertLess(res.min_voltage_v, res.final_voltage_v)
        self.assertGreater(res.energy_delivered_wh, 0.0)
        self.assertGreater(res.heat_loss_wh, 0.0)
        self.assertGreater(res.efficiency_pct, 85.0)
        self.assertLess(res.efficiency_pct, 100.0)


if __name__ == "__main__":
    unittest.main()
