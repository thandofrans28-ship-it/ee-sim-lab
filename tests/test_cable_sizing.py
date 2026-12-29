"""Unit tests for SANS 10142-1 LV Cable Sizing & Voltage-Drop Calculator."""

from __future__ import annotations

import unittest

from ee_sim_lab.cable_sizing import select_minimum_cable


class TestCableSizing(unittest.TestCase):
    def test_three_phase_400v_feeder_selection(self) -> None:
        # 45 kW, 400V 3-phase, PF=0.85 => I_design ≈ 76.4 A, 60m run
        res = select_minimum_cable(load_kw=45.0, length_m=60.0, phases=3, voltage_v=400.0, power_factor=0.85)
        self.assertTrue(res.compliant)
        self.assertGreaterEqual(res.derated_ampacity_a, res.design_current_a)
        self.assertLessEqual(res.voltage_drop_pct, 5.0)
        self.assertGreaterEqual(res.selected_size_mm2, 25.0)

    def test_long_run_forces_upsizing_for_voltage_drop(self) -> None:
        short_run = select_minimum_cable(load_kw=10.0, length_m=15.0, phases=1, voltage_v=230.0, power_factor=0.95)
        long_run = select_minimum_cable(load_kw=10.0, length_m=120.0, phases=1, voltage_v=230.0, power_factor=0.95)
        self.assertGreater(long_run.selected_size_mm2, short_run.selected_size_mm2)
        self.assertLessEqual(long_run.voltage_drop_pct, 5.0)

    def test_high_fault_current_enforces_adiabatic_minimum_cross_section(self) -> None:
        # 10 kA for 0.2s with k=115 => S_min = 10000*sqrt(0.2)/115 ≈ 38.89 mm^2 -> >= 50 mm^2
        res = select_minimum_cable(load_kw=5.0, length_m=10.0, fault_current_ka=10.0, fault_clearing_s=0.2)
        self.assertGreaterEqual(res.selected_size_mm2, 50.0)
        self.assertGreaterEqual(res.selected_size_mm2, res.min_fault_size_mm2)


if __name__ == "__main__":
    unittest.main()
