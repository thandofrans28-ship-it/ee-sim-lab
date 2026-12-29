"""Verification tests for 3-phase, SLG, LL, and DLG short-circuit fault analysis."""

from __future__ import annotations

import math
import unittest

from ee_sim_lab.fault_analysis import dlg_fault, ll_fault, slg_fault, three_phase_fault


class TestFaultAnalysis(unittest.TestCase):
    def test_ll_to_3ph_exact_sqrt3_over_2_ratio_when_z1_equals_z2(self) -> None:
        v = 1.0 + 0j
        z1 = 0.0 + 0.15j
        f3 = three_phase_fault(v, z1)
        fll = ll_fault(v, z1, z1)
        self.assertLess(fll["i_a_pu"], 1e-6)
        self.assertAlmostEqual(fll["i_fault_b_pu"], fll["i_fault_c_pu"], places=5)
        self.assertAlmostEqual(fll["i_fault_b_pu"] / f3["i_fault_pu"], math.sqrt(3.0) / 2.0, places=5)

    def test_slg_healthy_phases_zero_and_ground_current_3x_sequence(self) -> None:
        res = slg_fault(1.0 + 0j, 0.15j, 0.15j, 0.10j)
        self.assertLess(res["i_b_pu"], 1e-6)
        self.assertLess(res["i_c_pu"], 1e-6)
        self.assertAlmostEqual(res["i_fault_a_pu"], 3.0 * res["i_seq_pu"], places=4)
        # When Z0 < Z1 == Z2, SLG bolted fault exceeds 3-phase fault
        f3 = three_phase_fault(1.0 + 0j, 0.15j)
        self.assertGreater(res["i_fault_a_pu"], f3["i_fault_pu"])

    def test_dlg_healthy_phase_a_is_zero(self) -> None:
        res = dlg_fault(1.0 + 0j, 0.15j, 0.15j, 0.20j)
        self.assertLess(res["i_a_pu"], 1e-6)
        self.assertGreater(res["i_ground_pu"], 0.0)


if __name__ == "__main__":
    unittest.main()
