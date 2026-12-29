"""Unit tests for HiGHS LP optimal battery dispatch vs greedy self-consumption heuristic."""

import importlib.util
import unittest

import numpy as np

HAS_SCIPY = importlib.util.find_spec("scipy") is not None


@unittest.skipUnless(HAS_SCIPY, "scipy (HiGHS) optional dependency not installed")
class TestLPDispatch(unittest.TestCase):
    def test_lp_beats_heuristic_under_eskom_tou_arbitrage(self):
        from ee_sim_lab.lp_dispatch import (
            LPDispatchConfig,
            eskom_tou_import_tariffs,
            solve_heuristic_self_consumption_dispatch,
            solve_lp_optimal_dispatch,
        )

        # 48 hours of synthetic solar + evening peak load
        t = np.arange(48)
        hour = t % 24
        pv = np.maximum(0.0, 5.5 * np.sin(np.pi * (hour - 6) / 12.0)) * ((hour >= 6) & (hour <= 18))
        load = np.where((hour >= 18) & (hour <= 20), 4.2, 1.2)
        tariffs = eskom_tou_import_tariffs(48)
        # Apples-to-apples boundary condition: terminal_soc_gte_init=False matches greedy heuristic
        cfg = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, terminal_soc_gte_init=False)

        lp_res = solve_lp_optimal_dispatch(pv, load, tariffs, cfg)
        heur_res = solve_heuristic_self_consumption_dispatch(pv, load, tariffs, cfg)

        self.assertEqual(lp_res["status"], "optimal")
        self.assertLess(lp_res["max_power_balance_err_kw"], 1e-9)
        # LP with TOU arbitrage must strictly outperform greedy self-consumption
        self.assertLess(lp_res["net_bill_zar"], heur_res["net_bill_zar"])

        # Also verify terminal SOC constraint enforcement
        cfg_term = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, terminal_soc_gte_init=True)
        lp_term = solve_lp_optimal_dispatch(pv, load, tariffs, cfg_term)
        self.assertGreaterEqual(lp_term["final_soc_kwh"], cfg_term.cap_kwh * cfg_term.soc_init_frac - 1e-6)
        self.assertAlmostEqual(lp_term["max_simultaneous_ch_dis_kw"], 0.0, places=9)

    def test_rolling_horizon_mpc_and_wear_cost_reduction(self):
        from ee_sim_lab.lp_dispatch import (
            LPDispatchConfig,
            eskom_tou_import_tariffs,
            solve_lp_optimal_dispatch,
            solve_rolling_horizon_mpc,
        )

        t = np.arange(72)
        hour = t % 24
        pv = np.maximum(0.0, 5.5 * np.sin(np.pi * (hour - 6) / 12.0)) * ((hour >= 6) & (hour <= 18))
        load = np.where((hour >= 18) & (hour <= 20), 4.0, 1.1)
        tariffs = eskom_tou_import_tariffs(72)

        mpc = solve_rolling_horizon_mpc(
            pv, load, tariffs,
            LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, terminal_soc_gte_init=False),
            horizon_hours=24, step_hours=6, forecast_mode="persistence_24h",
        )
        self.assertEqual(mpc["status"], "mpc_realized")
        self.assertAlmostEqual(mpc["max_simultaneous_ch_dis_kw"], 0.0, places=9)

        lp_free = solve_lp_optimal_dispatch(pv, load, tariffs, LPDispatchConfig(wear_cost_zar_per_kwh=0.0, terminal_soc_gte_init=False))
        lp_wear = solve_lp_optimal_dispatch(pv, load, tariffs, LPDispatchConfig(wear_cost_zar_per_kwh=2.50, terminal_soc_gte_init=False))
        # Adding wear cost must reduce or maintain battery charging throughput
        self.assertLessEqual(lp_wear["total_charge_kwh"], lp_free["total_charge_kwh"] + 1e-6)

    def test_milp_blocks_simultaneous_charge_discharge_under_negative_tariffs(self):
        from ee_sim_lab.lp_dispatch import (
            LPDispatchConfig,
            eskom_tou_import_tariffs,
            solve_lp_optimal_dispatch,
            solve_milp_optimal_dispatch,
        )

        t = np.arange(48)
        hr = t % 24
        pv = np.maximum(0.0, 5.0 * np.sin(np.pi * (hr - 6) / 12.0)) * ((hr >= 6) & (hr <= 18))
        load = np.where((hr >= 18) & (hr <= 20), 3.5, 1.0)
        tariffs = eskom_tou_import_tariffs(48)
        tariffs[(hr >= 11) & (hr <= 14)] = -1.50
        cfg = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, export_tariff_zar_per_kwh=0.0, terminal_soc_gte_init=False)

        lp_res = solve_lp_optimal_dispatch(pv, load, tariffs, cfg)
        milp_res = solve_milp_optimal_dispatch(pv, load, tariffs, cfg)
        # Unguarded LP exploits negative prices via simultaneous ch/dis; MILP strictly prevents it!
        self.assertGreater(lp_res["max_simultaneous_ch_dis_kw"], 0.1)
        self.assertAlmostEqual(milp_res["max_simultaneous_ch_dis_kw"], 0.0, places=9)
        self.assertLess(milp_res["max_power_balance_err_kw"], 1e-9)


if __name__ == "__main__":
    unittest.main()
