"""Unit tests for HiGHS LP optimal battery dispatch vs greedy self-consumption heuristic."""

import unittest

import numpy as np

from ee_sim_lab.lp_dispatch import (
    LPDispatchConfig,
    eskom_tou_import_tariffs,
    solve_heuristic_self_consumption_dispatch,
    solve_lp_optimal_dispatch,
)


class TestLPDispatch(unittest.TestCase):
    def test_lp_beats_heuristic_under_eskom_tou_arbitrage(self):
        # 48 hours of synthetic solar + evening peak load
        t = np.arange(48)
        hour = t % 24
        pv = np.maximum(0.0, 5.5 * np.sin(np.pi * (hour - 6) / 12.0)) * ((hour >= 6) & (hour <= 18))
        load = np.where((hour >= 18) & (hour <= 20), 4.2, 1.2)
        tariffs = eskom_tou_import_tariffs(48)
        cfg = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0)

        lp_res = solve_lp_optimal_dispatch(pv, load, tariffs, cfg)
        heur_res = solve_heuristic_self_consumption_dispatch(pv, load, tariffs, cfg)

        self.assertEqual(lp_res["status"], "optimal")
        self.assertLess(lp_res["max_power_balance_err_kw"], 1e-9)
        # LP with TOU arbitrage must strictly outperform greedy self-consumption
        self.assertLess(lp_res["net_bill_zar"], heur_res["net_bill_zar"])
        self.assertGreaterEqual(lp_res["final_soc_kwh"], cfg.cap_kwh * cfg.soc_init_frac - 1e-6)


if __name__ == "__main__":
    unittest.main()
