
"""Regression tests for defects found in the EE Sim Lab validation (lab/VALIDATION.md).

Run from a checkout of ee-sim-lab with:  PYTHONPATH=src python -m pytest -q <this file>
On the unpatched commit 38b391e the tests marked DEFECT fail; with patches/ applied they pass.
"""
import dataclasses
import math
import unittest

import numpy as np

from ee_sim_lab.ieee_power_flow import solve_ac_newton_raphson, BranchSpec, BusSpec, build_ybus
from ee_sim_lab.grid_dynamics import ieee_14bus_benchmark
from ee_sim_lab.ieee_30bus import ieee_30bus_benchmark
from ee_sim_lab.battery_ecm import TheveninCellParams, simulate_thevenin_profile, lfp_ocv_curve
from ee_sim_lab.optimal_power_flow import solve_three_bus_dc_opf, ThreeBusOPFSpec

# Published IEEE 14-bus solution (University of Washington PSTCA; reproduced by pandapower case14 / MATPOWER)
IEEE14_VM = [1.060, 1.045, 1.010, 1.017671, 1.019514, 1.070, 1.061520, 1.090,
             1.055932, 1.050985, 1.056907, 1.055189, 1.050382, 1.035530]
IEEE14_VA = [0.0, -4.982589, -12.725100, -10.312901, -8.773854, -14.220946, -13.359627,
             -13.359627, -14.938521, -15.097288, -14.790622, -15.075585, -15.156276, -16.033645]


class TestIeeeBenchmarks(unittest.TestCase):
    def test_DEFECT_ieee14_matches_published_solution(self):
        buses, br = ieee_14bus_benchmark()
        ac = solve_ac_newton_raphson(buses, br)
        self.assertTrue(ac["converged"])
        np.testing.assert_allclose(ac["vm_pu"], IEEE14_VM, atol=2e-5)  # outputs rounded to 6 dp
        np.testing.assert_allclose(ac["angles_deg"], IEEE14_VA, atol=2e-5)
        self.assertAlmostEqual(ac["total_losses_pu"] * 100, 13.3933, places=3)

    def test_DEFECT_ieee30_matches_pandapower_case_ieee30(self):
        try:
            import pandapower as pp
            import pandapower.networks as pn
        except ImportError:
            self.skipTest("pandapower not installed")
        n = pn.case_ieee30()
        pp.runpp(n, tolerance_mva=1e-10)
        buses, br = ieee_30bus_benchmark()
        ac = solve_ac_newton_raphson(buses, br)
        np.testing.assert_allclose(ac["vm_pu"], n.res_bus.vm_pu.values, atol=2e-5)
        np.testing.assert_allclose(ac["angles_deg"], n.res_bus.va_degree.values, atol=2e-5)

    def test_tap_and_shift_ybus_two_bus(self):
        # Off-nominal tap t on from side: Yff=(y+jb/2)/t^2, Yft=-y/t, Ytt=y+jb/2
        if "tap" not in {f.name for f in dataclasses.fields(BranchSpec)}:
            self.fail("BranchSpec has no tap field (unpatched)")
        br = BranchSpec(0, 1, 0.01, 0.1, 0.02, tap=0.95, shift_deg=5.0)
        Y = build_ybus(2, [br])
        y = 1 / complex(0.01, 0.1)
        t = 0.95 * complex(math.cos(math.radians(5)), math.sin(math.radians(5)))
        self.assertAlmostEqual(abs(Y[0][0] - (y + 0.01j) / abs(t) ** 2), 0, places=12)
        self.assertAlmostEqual(abs(Y[0][1] + y / t.conjugate()), 0, places=12)
        self.assertAlmostEqual(abs(Y[1][0] + y / t), 0, places=12)
        self.assertAlmostEqual(abs(Y[1][1] - (y + 0.01j)), 0, places=12)


class TestBatteryEcmEfficiency(unittest.TestCase):
    def test_DEFECT_charge_efficiency_is_stored_over_absorbed(self):
        p = TheveninCellParams()
        dt, prof = 1.0, [-50.0] * 1800
        e = simulate_thevenin_profile(p, prof, dt, 0.5)
        # independent energy accounting
        soc, vrc = 0.5, 0.0
        tau = p.r1_ohm * p.c1_farad
        ef = math.exp(-dt / tau)
        e_in = heat = 0.0
        for I in prof:
            soc -= p.coulombic_eff * I * dt / (3600 * p.q_nom_ah)
            vrc = vrc * ef + I * p.r1_ohm * (1 - ef)
            vt = lfp_ocv_curve(soc) - I * p.r0_ohm - vrc
            e_in += vt * (-I) * dt / 3600
            heat += (I * I * p.r0_ohm + vrc * vrc / p.r1_ohm) * dt / 3600
        self.assertAlmostEqual(e.efficiency_pct, (e_in - heat) / e_in * 100, places=6)

    def test_discharge_efficiency_unchanged(self):
        p = TheveninCellParams()
        e = simulate_thevenin_profile(p, [50.0] * 1800, 1.0, 0.5)
        self.assertAlmostEqual(e.efficiency_pct, e.energy_delivered_wh / (e.energy_delivered_wh + e.heat_loss_wh) * 100, places=6)


class TestDcOpfMeritOrder(unittest.TestCase):
    def test_DEFECT_cheaper_generator_at_bus2_is_dispatched_first(self):
        s = dataclasses.replace(ThreeBusOPFSpec(), c1_zar_per_mwh=300.0, c2_zar_per_mwh=100.0, demand_bus3_mw=180.0)
        r = solve_three_bus_dc_opf(s)
        self.assertAlmostEqual(r["p2_mw"], 180.0, places=6)
        self.assertAlmostEqual(r["p1_mw"], 0.0, places=6)
        self.assertAlmostEqual(r["total_generation_cost_zar"], 18000.0, places=3)
        self.assertAlmostEqual(r["lmp_bus3_zar_per_mwh"], 100.0, places=6)

    def test_default_costs_unchanged(self):
        r = solve_three_bus_dc_opf(ThreeBusOPFSpec())
        self.assertAlmostEqual(r["p1_mw"], 150.0, places=6)
        self.assertAlmostEqual(r["lmp_bus3_zar_per_mwh"], 850.0, places=6)


if __name__ == "__main__":
    unittest.main()

