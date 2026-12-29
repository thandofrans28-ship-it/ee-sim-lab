"""Unit tests for Economic Dispatch with Limits & Kron Transmission Losses."""

from __future__ import annotations

import unittest

from ee_sim_lab.economic_dispatch import ThermalUnit, solve_economic_dispatch


class TestEconomicDispatch(unittest.TestCase):
    def _three_unit_fleet(self) -> list[ThermalUnit]:
        # Classic Wood & Wollenberg 3-unit thermal system
        return [
            ThermalUnit("Coal_1", a=500.0, b=5.3, c=0.004, p_min_mw=200.0, p_max_mw=450.0),
            ThermalUnit("Coal_2", a=400.0, b=5.5, c=0.006, p_min_mw=150.0, p_max_mw=350.0),
            ThermalUnit("OCGT_3", a=200.0, b=5.8, c=0.009, p_min_mw=100.0, p_max_mw=225.0),
        ]

    def test_lossless_dispatch_equalizes_incremental_cost(self) -> None:
        units = self._three_unit_fleet()
        res = solve_economic_dispatch(units, demand_mw=800.0)
        self.assertTrue(res.converged)
        self.assertAlmostEqual(res.total_generation_mw, 800.0, places=5)
        self.assertAlmostEqual(res.total_losses_mw, 0.0, places=9)
        # All unconstrained units must share identical marginal cost == lambda
        for u in units:
            p = res.dispatch_mw[u.name]
            if u.p_min_mw < p < u.p_max_mw:
                self.assertAlmostEqual(u.incremental_cost(p), res.lambda_marginal, places=4)

    def test_generator_limit_clamping_is_respected(self) -> None:
        units = self._three_unit_fleet()
        res = solve_economic_dispatch(units, demand_mw=975.0)
        self.assertTrue(res.converged)
        self.assertAlmostEqual(res.total_generation_mw, 975.0, places=5)
        for u in units:
            p = res.dispatch_mw[u.name]
            self.assertGreaterEqual(p, u.p_min_mw - 1e-6)
            self.assertLessEqual(p, u.p_max_mw + 1e-6)

    def test_kron_losses_shift_dispatch_toward_low_loss_unit(self) -> None:
        units = [
            ThermalUnit("Remote_Coal", a=300.0, b=6.0, c=0.005, p_min_mw=50.0, p_max_mw=400.0, b_loss_per_mw=0.0002),
            ThermalUnit("Local_Gas", a=300.0, b=6.0, c=0.005, p_min_mw=50.0, p_max_mw=400.0, b_loss_per_mw=0.0),
        ]
        res = solve_economic_dispatch(units, demand_mw=300.0)
        self.assertTrue(res.converged)
        self.assertGreater(res.total_losses_mw, 0.0)
        self.assertAlmostEqual(res.total_generation_mw - res.total_losses_mw, 300.0, places=5)
        # Identical cost curves, but Remote_Coal has losses => Local_Gas must carry more load
        self.assertGreater(res.dispatch_mw["Local_Gas"], res.dispatch_mw["Remote_Coal"])

    def test_infeasible_demand_raises_value_error(self) -> None:
        units = self._three_unit_fleet()
        with self.assertRaises(ValueError):
            solve_economic_dispatch(units, demand_mw=1200.0)


if __name__ == "__main__":
    unittest.main()
