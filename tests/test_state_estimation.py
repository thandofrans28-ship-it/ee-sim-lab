"""Unit tests for WLS Power-System State Estimation & Bad-Data Detection."""

from __future__ import annotations

import unittest

from ee_sim_lab.state_estimation import (
    Branch,
    Measurement,
    solve_dc_wls_state_estimation,
)


class TestStateEstimation(unittest.TestCase):
    def _three_bus_network(self) -> list[Branch]:
        # Classic 3-bus looped network (Abur & Exposito benchmark topology)
        return [
            Branch(0, 1, x_pu=0.1),  # b = 10
            Branch(0, 2, x_pu=0.2),  # b = 5
            Branch(1, 2, x_pu=0.25),  # b = 4
        ]

    def test_exact_recovery_from_noiseless_redundant_measurements(self) -> None:
        branches = self._three_bus_network()
        # True angles: theta = [0.0, -0.05, -0.08] rad
        # True flows:
        # P01 = 10 * (0 - (-0.05)) = 0.50
        # P02 = 5  * (0 - (-0.08)) = 0.40
        # P12 = 4  * (-0.05 - (-0.08)) = 0.12
        # True injections:
        # P0 = P01 + P02 = 0.90
        # P1 = -P01 + P12 = -0.38
        # P2 = -P02 - P12 = -0.52
        meas = [
            Measurement("P01", "flow", 0, 1, 0.50, 0.01),
            Measurement("P02", "flow", 0, 2, 0.40, 0.01),
            Measurement("P12", "flow", 1, 2, 0.12, 0.01),
            Measurement("P0", "injection", 0, None, 0.90, 0.01),
            Measurement("P1", "injection", 1, None, -0.38, 0.01),
        ]
        res = solve_dc_wls_state_estimation(3, branches, meas)
        self.assertAlmostEqual(res.angles_rad[0], 0.0, places=10)
        self.assertAlmostEqual(res.angles_rad[1], -0.05, places=10)
        self.assertAlmostEqual(res.angles_rad[2], -0.08, places=10)
        self.assertLess(res.objective_j, 1e-12)
        self.assertEqual(res.dof, 3)
        self.assertFalse(res.bad_data_suspected)

    def test_largest_normalized_residual_identifies_corrupted_telemetry(self) -> None:
        branches = self._three_bus_network()
        # Inject gross +0.25 pu error (25 sigma!) into P12 (index 2)
        meas = [
            Measurement("P01", "flow", 0, 1, 0.50, 0.01),
            Measurement("P02", "flow", 0, 2, 0.40, 0.01),
            Measurement("P12_BAD", "flow", 1, 2, 0.37, 0.01),
            Measurement("P0", "injection", 0, None, 0.90, 0.01),
            Measurement("P1", "injection", 1, None, -0.38, 0.01),
            Measurement("P2", "injection", 2, None, -0.52, 0.01),
        ]
        res = solve_dc_wls_state_estimation(3, branches, meas)
        self.assertTrue(res.bad_data_suspected)
        self.assertEqual(res.largest_nr_index, 2)
        self.assertGreater(res.largest_nr_value, 10.0)

    def test_unobservable_network_raises_value_error(self) -> None:
        branches = self._three_bus_network()
        meas = [Measurement("P01", "flow", 0, 1, 0.50, 0.01)]
        with self.assertRaises(ValueError):
            solve_dc_wls_state_estimation(3, branches, meas)


if __name__ == "__main__":
    unittest.main()
