"""Verification tests for transformer performance, Fortescue symmetrical components, and numerical methods."""

from __future__ import annotations

import cmath
import math
import unittest

from ee_sim_lab.transformers_and_math import (
    fortescue_012_to_abc,
    fortescue_abc_to_012,
    rk4_scalar_ode,
    simpson_integrate,
    transformer_performance,
)


class TestTransformersAndMath(unittest.TestCase):
    def test_transformer_max_efficiency_occurs_where_copper_equals_core_loss(self) -> None:
        # 50 kVA, 400 V transformer
        base = dict(s_rated_va=50000.0, v_secondary_v=400.0, r_eq_sec_ohm=0.04, x_eq_sec_ohm=0.12, p_core_w=350.0)
        probe = transformer_performance(**base, load_fraction=1.0, power_factor=0.9, lagging=True)
        x_opt = probe["max_efficiency_load_fraction"]
        at_opt = transformer_performance(**base, load_fraction=x_opt, power_factor=0.9, lagging=True)
        self.assertAlmostEqual(at_opt["p_copper_loss_w"], at_opt["p_core_loss_w"], places=2)
        # Efficiency at x_opt must exceed efficiency at lower and higher loads
        for x in (0.3, 1.0):
            other = transformer_performance(**base, load_fraction=x, power_factor=0.9, lagging=True)
            self.assertGreaterEqual(at_opt["efficiency_pct"], other["efficiency_pct"])

    def test_transformer_leading_pf_reduces_voltage_regulation(self) -> None:
        base = dict(s_rated_va=50000.0, v_secondary_v=400.0, r_eq_sec_ohm=0.04, x_eq_sec_ohm=0.12, p_core_w=350.0, load_fraction=1.0, power_factor=0.8)
        lag = transformer_performance(**base, lagging=True)
        lead = transformer_performance(**base, lagging=False)
        self.assertGreater(lag["voltage_regulation_pct"], lead["voltage_regulation_pct"])

    def test_fortescue_balanced_positive_sequence_and_exact_roundtrip(self) -> None:
        # Pure balanced positive sequence: Va=1<0, Vb=1<-120, Vc=1<+120
        va = 1.0 + 0j
        vb = cmath.exp(-2j * math.pi / 3.0)
        vc = cmath.exp(2j * math.pi / 3.0)
        v0, v1, v2 = fortescue_abc_to_012(va, vb, vc)
        self.assertLess(abs(v0), 1e-12)
        self.assertAlmostEqual(abs(v1), 1.0, places=12)
        self.assertLess(abs(v2), 1e-12)

        # Unbalanced phasors roundtrip exactly
        u_a, u_b, u_c = 1.05 + 0.1j, -0.4 - 0.85j, -0.5 + 0.72j
        s0, s1, s2 = fortescue_abc_to_012(u_a, u_b, u_c)
        r_a, r_b, r_c = fortescue_012_to_abc(s0, s1, s2)
        self.assertLess(abs(u_a - r_a) + abs(u_b - r_b) + abs(u_c - r_c), 1e-12)

    def test_simpson_and_rk4_numerical_accuracy(self) -> None:
        # Integral of sin(x) on [0, pi] == 2.0; verify O(h^4) 16x error reduction
        err_100 = abs(simpson_integrate(math.sin, 0.0, math.pi, n_even=100) - 2.0)
        err_200 = abs(simpson_integrate(math.sin, 0.0, math.pi, n_even=200) - 2.0)
        self.assertLess(err_200, 1e-9)
        self.assertGreater(err_100 / err_200, 15.5)
        # dy/dt = -2y, y(0) = 1 -> y(1) = exp(-2)
        y_end = rk4_scalar_ode(lambda _t, y: -2.0 * y, y0=1.0, t0=0.0, t_end=1.0, steps=100)
        self.assertAlmostEqual(y_end, math.exp(-2.0), places=9)


if __name__ == "__main__":
    unittest.main()
