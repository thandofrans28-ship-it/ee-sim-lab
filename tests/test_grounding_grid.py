"""Unit tests for IEEE Std 80 Substation Grounding Grid Resistance & Safety Limits."""

from __future__ import annotations

import unittest

from ee_sim_lab.grounding_grid import evaluate_substation_grounding


class TestGroundingGrid(unittest.TestCase):
    def test_sverak_resistance_and_step_greater_than_touch(self) -> None:
        res = evaluate_substation_grounding(
            soil_resistivity_ohm_m=100.0,
            grid_area_m2=2500.0,  # 50m x 50m substation
            total_buried_conductor_m=600.0,
            burial_depth_m=0.5,
            max_grid_current_a=2000.0,
            fault_duration_s=0.5,
            body_mass_kg=50,
            surface_resistivity_ohm_m=2500.0,
            surface_thickness_m=0.15,
        )
        # Typical 50x50m grid in 100 Ohm-m soil is ~0.9 - 1.1 Ohm
        self.assertGreater(res.grid_resistance_ohm, 0.7)
        self.assertLess(res.grid_resistance_ohm, 1.3)
        self.assertGreater(res.tolerable_step_v, res.tolerable_touch_v)
        self.assertGreater(res.surface_derating_cs, 0.5)
        self.assertLess(res.surface_derating_cs, 1.0)

    def test_faster_fault_clearing_raises_tolerable_touch_voltage(self) -> None:
        slow = evaluate_substation_grounding(100.0, 2500.0, 600.0, 0.5, 1000.0, fault_duration_s=1.0)
        fast = evaluate_substation_grounding(100.0, 2500.0, 600.0, 0.5, 1000.0, fault_duration_s=0.25)
        # 4x faster clearing => 2x higher tolerable voltage (1 / sqrt(t))
        self.assertAlmostEqual(fast.tolerable_touch_v / slow.tolerable_touch_v, 2.0, places=9)


if __name__ == "__main__":
    unittest.main()
