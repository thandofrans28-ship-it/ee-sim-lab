"""Verification tests for the IEEE 30-bus, 41-branch AC Newton-Raphson & FDLF benchmark."""

from __future__ import annotations

import unittest

from ee_sim_lab.grid_dynamics import solve_fast_decoupled_xb
from ee_sim_lab.ieee_30bus import ieee_30bus_benchmark
from ee_sim_lab.ieee_power_flow import solve_ac_newton_raphson, solve_dc_power_flow


class TestIeee30Bus(unittest.TestCase):
    def test_ieee_30bus_ac_nr_and_fdlf_converge_and_agree(self) -> None:
        buses, branches = ieee_30bus_benchmark()
        self.assertEqual(len(buses), 30)
        self.assertEqual(len(branches), 41)

        nr = solve_ac_newton_raphson(buses, branches, tol=1e-9, max_iter=25)
        fdlf = solve_fast_decoupled_xb(buses, branches, tol=1e-7, max_iter=80)
        self.assertTrue(nr["converged"])
        self.assertTrue(fdlf["converged"])
        self.assertLess(nr["max_mismatch_pu"], 1e-9)

        # Differential agreement between Newton-Raphson and Fast Decoupled XB across all 30 buses
        for v_nr, v_fd in zip(nr["vm_pu"], fdlf["vm_pu"]):
            self.assertAlmostEqual(v_nr, v_fd, places=5)

        # Realistic physical voltage range [0.90, 1.10] p.u. and positive transmission losses
        self.assertGreater(min(nr["vm_pu"]), 0.90)
        self.assertLess(max(nr["vm_pu"]), 1.10)
        self.assertGreater(nr["total_losses_pu"], 0.10)
        self.assertLess(nr["total_losses_pu"], 0.25)

    def test_ieee_30bus_dc_power_flow_solves_and_matches_angle_sign(self) -> None:
        buses, branches = ieee_30bus_benchmark()
        nr = solve_ac_newton_raphson(buses, branches, tol=1e-9)
        dc = solve_dc_power_flow(buses, branches)
        self.assertEqual(dc["total_losses_pu"], 0.0)
        # All non-slack buses lag the slack bus (negative angles) in both AC and DC solutions
        for i in range(1, 30):
            self.assertLess(nr["angles_deg"][i], 0.0)
            self.assertLess(dc["angles_deg"][i], 0.0)


if __name__ == "__main__":
    unittest.main()
