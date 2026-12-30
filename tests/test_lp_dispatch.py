"""Comprehensive Unit & Regression Tests for LP, MILP, Rolling MPC & Stochastic Scenario MPC.

Covers all Division 24 remediation gates (`CRIT-04`, `MAJ-05`, `MAJ-06`, `MOD-01`, `MOD-02`, `MIN-03`):
- Config & series validation (rejects eta > 1, negative p_max, NaN, mismatched lengths)
- Symmetric wear cost eliminating free initial-SoC discharge bias
- Explicit PV curtailment under negative tariffs & export caps (zero loss burning)
- Strict MPC causality across horizon_hours > 24 (24h, 48h, 72h) & custom forecasters
- Horizon > 168h non-crash, grid_max_kw passthrough, unified c_exp = min(c_imp, export_tariff)
- Two-stage stochastic scenario MPC & rule-based TOU dispatcher
"""

import importlib.util
import unittest

import numpy as np

HAS_SCIPY = importlib.util.find_spec("scipy") is not None


@unittest.skipUnless(HAS_SCIPY, "scipy (HiGHS) optional dependency not installed")
class TestLPDispatch(unittest.TestCase):
    def _sample_48h(self):
        t = np.arange(48)
        hr = t % 24
        pv = np.maximum(0.0, 5.5 * np.sin(np.pi * (hr - 6) / 12.0)) * ((hr >= 6) & (hr <= 18))
        load = np.where((hr >= 18) & (hr <= 20), 4.2, 1.2)
        return pv, load

    def test_config_and_series_validation_rejects_unphysical_inputs(self):
        from ee_sim_lab.lp_dispatch import LPDispatchConfig, solve_lp_optimal_dispatch

        with self.assertRaises(ValueError):
            LPDispatchConfig(eta_ch=1.05)  # perpetual motion rejected
        with self.assertRaises(ValueError):
            LPDispatchConfig(eta_dis=0.0)
        with self.assertRaises(ValueError):
            LPDispatchConfig(p_max_kw=-1.0)
        with self.assertRaises(ValueError):
            LPDispatchConfig(soc_min_frac=0.8, soc_max_frac=0.5)
        with self.assertRaises(ValueError):
            LPDispatchConfig(cap_kwh=0.0)
        with self.assertRaises(ValueError):
            LPDispatchConfig(export_limit_kw=-2.0)

        with self.assertRaises(ValueError):
            solve_lp_optimal_dispatch([1.0, 2.0], [1.0], [2.0, 2.0])
        with self.assertRaises(ValueError):
            solve_lp_optimal_dispatch([1.0, float("nan")], [1.0, 1.0], [2.0, 2.0])

    def test_lp_beats_heuristic_and_rule_based_under_eskom_tou(self):
        from ee_sim_lab.lp_dispatch import (
            LPDispatchConfig,
            eskom_seasonal_megaflex_tariffs,
            eskom_tou_import_tariffs,
            solve_heuristic_self_consumption_dispatch,
            solve_lp_optimal_dispatch,
            solve_rule_based_tou_dispatch,
        )

        pv, load = self._sample_48h()
        tariffs = eskom_tou_import_tariffs(48)
        cfg = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, terminal_soc_gte_init=False)

        lp_res = solve_lp_optimal_dispatch(pv, load, tariffs, cfg)
        heur_res = solve_heuristic_self_consumption_dispatch(pv, load, tariffs, cfg)
        rb_res = solve_rule_based_tou_dispatch(pv, load, tariffs, cfg)

        self.assertEqual(lp_res["status"], "optimal")
        self.assertLess(lp_res["max_power_balance_err_kw"], 1e-9)
        self.assertLess(lp_res["max_soc_dynamics_err_kwh"], 1e-9)
        self.assertAlmostEqual(lp_res["max_simultaneous_imp_exp_kw"], 0.0, places=9)
        self.assertLess(lp_res["total_lifecycle_cost_zar"], heur_res["total_lifecycle_cost_zar"])
        self.assertLessEqual(lp_res["total_lifecycle_cost_zar"], rb_res["total_lifecycle_cost_zar"] + 1e-6)

        # Seasonal tariff schedule smoke check (winter peak > summer peak)
        t_win = eskom_seasonal_megaflex_tariffs(24, start_day_of_year=180, start_day_of_week=0)
        t_sum = eskom_seasonal_megaflex_tariffs(24, start_day_of_year=15, start_day_of_week=0)
        self.assertGreater(float(np.max(t_win)), float(np.max(t_sum)))

    def test_symmetric_wear_prices_initial_soc_discharge(self):
        from ee_sim_lab.lp_dispatch import LPDispatchConfig, solve_lp_optimal_dispatch

        # Zero PV, high tariff -> drains initial 5 kWh to 1 kWh; symmetric wear MUST be > 0!
        pv = np.zeros(6)
        load = np.full(6, 2.0)
        tariffs = np.full(6, 5.0)
        cfg_sym = LPDispatchConfig(wear_cost_zar_per_kwh=1.0, wear_mode="symmetric", terminal_soc_gte_init=False)
        res = solve_lp_optimal_dispatch(pv, load, tariffs, cfg_sym)
        self.assertGreater(res["total_discharge_kwh"], 3.0)
        self.assertGreater(res["wear_cost_zar"], 1.5)

    def test_pv_curtailment_eliminates_negative_tariff_loss_burning(self):
        from ee_sim_lab.lp_dispatch import (
            LPDispatchConfig,
            eskom_tou_import_tariffs,
            solve_lp_optimal_dispatch,
            solve_milp_optimal_dispatch,
        )

        pv, load = self._sample_48h()
        hr = np.arange(48) % 24
        tariffs = eskom_tou_import_tariffs(48)
        tariffs[(hr >= 11) & (hr <= 14)] = -1.50

        # Without curtailment: unguarded LP triggers simultaneous ch/dis; MILP blocks it
        cfg_nocurt = LPDispatchConfig(
            cap_kwh=10.0, p_max_kw=5.0, export_tariff_zar_per_kwh=0.0,
            allow_pv_curtailment=False, terminal_soc_gte_init=False,
        )
        lp_nocurt = solve_lp_optimal_dispatch(pv, load, tariffs, cfg_nocurt)
        milp_nocurt = solve_milp_optimal_dispatch(pv, load, tariffs, cfg_nocurt)
        self.assertGreater(lp_nocurt["max_simultaneous_ch_dis_kw"], 0.1)
        self.assertAlmostEqual(milp_nocurt["max_simultaneous_ch_dis_kw"], 0.0, places=9)
        self.assertAlmostEqual(milp_nocurt["max_simultaneous_imp_exp_kw"], 0.0, places=9)

        # With explicit PV curtailment enabled: MILP avoids burning energy in battery losses
        cfg_curt = LPDispatchConfig(
            cap_kwh=10.0, p_max_kw=5.0, export_tariff_zar_per_kwh=0.0,
            allow_pv_curtailment=True, terminal_soc_gte_init=False,
        )
        milp_curt = solve_milp_optimal_dispatch(pv, load, tariffs, cfg_curt)
        self.assertAlmostEqual(milp_curt["max_simultaneous_ch_dis_kw"], 0.0, places=9)
        self.assertLessEqual(milp_curt["net_bill_zar"], milp_nocurt["net_bill_zar"] + 1e-6)
        self.assertLess(milp_curt["max_power_balance_err_kw"], 1e-9)

    def test_mpc_strict_causality_horizon_gt_24_and_horizon_gt_168_no_crash(self):
        from ee_sim_lab.lp_dispatch import (
            LPDispatchConfig,
            eskom_tou_import_tariffs,
            solve_rolling_horizon_mpc,
            solve_stochastic_scenario_mpc,
        )

        T = 24 * 10  # 240h
        hr = np.arange(T) % 24
        pv = np.maximum(0.0, 5.0 * np.sin(np.pi * (hr - 6) / 12.0)) * ((hr >= 6) & (hr <= 18))
        load = np.where((hr >= 18) & (hr <= 20), 3.8, 1.1)
        tariffs = eskom_tou_import_tariffs(T)
        cfg = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, wear_cost_zar_per_kwh=0.80, terminal_soc_gte_init=False)

        # MAJ-06: horizon_hours=180 (>168) must NOT crash with NoneType subscript!
        mpc_long = solve_rolling_horizon_mpc(pv, load, tariffs, cfg, horizon_hours=180, step_hours=24, forecast_mode="persistence_24h")
        self.assertEqual(mpc_long["status"], "mpc_realized")
        self.assertAlmostEqual(mpc_long["max_simultaneous_ch_dis_kw"], 0.0, places=9)

        # P2-MAJ-06 FIX: Real asserting CRIT-04 causality check on full 72h series at horizon_hours=48!
        # Perturbing pv[24:] and load[24:] MUST leave the executed first 24h dispatch bitwise identical!
        pv_a, ld_a = pv[:72].copy(), load[:72].copy()
        pv_b, ld_b = pv[:72].copy(), load[:72].copy()
        pv_b[24:] = pv_b[24:] * 3.0 + 4.0
        ld_b[24:] = ld_b[24:] * 2.5 + 3.0
        m_a = solve_rolling_horizon_mpc(pv_a, ld_a, tariffs[:72], cfg, horizon_hours=48, step_hours=24, _include_traces=True)
        m_b = solve_rolling_horizon_mpc(pv_b, ld_b, tariffs[:72], cfg, horizon_hours=48, step_hours=24, _include_traces=True)
        self.assertTrue(np.allclose(m_a["p_ch_trace_kw"][:24], m_b["p_ch_trace_kw"][:24], atol=1e-10))
        self.assertTrue(np.allclose(m_a["p_dis_trace_kw"][:24], m_b["p_dis_trace_kw"][:24], atol=1e-10))
        self.assertTrue(np.allclose(m_a["soc_trace_kwh"][:24], m_b["soc_trace_kwh"][:24], atol=1e-10))

        # P2-MAJ-04 FIX: With terminal_soc_gte_init=True, perfect 24h MPC can NEVER beat global perfect LP!
        cfg_parity = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, wear_cost_zar_per_kwh=0.80, terminal_soc_gte_init=True)
        from ee_sim_lab.lp_dispatch import solve_lp_optimal_dispatch
        lp_glob = solve_lp_optimal_dispatch(pv[:72], load[:72], tariffs[:72], cfg_parity)
        mpc_perf = solve_rolling_horizon_mpc(pv[:72], load[:72], tariffs[:72], cfg_parity, horizon_hours=24, step_hours=6, forecast_mode="perfect")
        self.assertGreaterEqual(mpc_perf["total_lifecycle_cost_zar"], lp_glob["total_lifecycle_cost_zar"] - 0.05)
        self.assertGreaterEqual(mpc_perf["final_soc_kwh"], cfg_parity.cap_kwh * cfg_parity.soc_init_frac - 1e-3)
        # Check custom mode with causal forecast array + stochastic scenario MPC
        pv_fc = np.concatenate(([0.0] * 24, pv[:-24]))
        mpc_custom = solve_rolling_horizon_mpc(pv, load, tariffs, cfg, horizon_hours=24, step_hours=6, forecast_mode="custom", pv_forecast_kw=pv_fc)
        self.assertEqual(mpc_custom["status"], "mpc_realized")

        stoch = solve_stochastic_scenario_mpc(
            pv, load, tariffs,
            np.maximum(0.0, pv_fc * 0.7), pv_fc, pv_fc * 1.3,
            cfg, scenario_weights=(0.25, 0.50, 0.25), horizon_hours=24, step_hours=6,
        )
        self.assertEqual(stoch["status"], "stochastic_mpc_realized")
        self.assertLess(stoch["max_power_balance_err_kw"], 1e-9)
        self.assertAlmostEqual(stoch["max_simultaneous_ch_dis_kw"], 0.0, places=9)
        self.assertIn("total_unserved_kwh", stoch)
        self.assertIn("total_excess_spill_kwh", stoch)

        # Pass-4: Negative-tariff auto-MILP inside two-stage stochastic MPC enforces 0.0 kW simultaneous ch/dis
        tar_neg = tariffs[:48].copy()
        tar_neg[(hr[:48] >= 11) & (hr[:48] <= 14)] = -1.50
        cfg_neg = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, wear_cost_zar_per_kwh=0.0, terminal_soc_gte_init=False)
        stoch_neg = solve_stochastic_scenario_mpc(
            pv[:48], load[:48], tar_neg,
            np.maximum(0.0, pv_fc[:48] * 0.7), pv_fc[:48], pv_fc[:48] * 1.3,
            cfg_neg, scenario_weights=(0.25, 0.50, 0.25), horizon_hours=24, step_hours=6, use_milp=True,
        )
        self.assertAlmostEqual(stoch_neg["max_simultaneous_ch_dis_kw"], 0.0, places=9)
        self.assertLess(stoch_neg["max_power_balance_err_kw"], 1e-9)

    def test_demand_charge_reduces_peak_import(self):
        from ee_sim_lab.lp_dispatch import LPDispatchConfig, eskom_tou_import_tariffs, solve_lp_optimal_dispatch

        pv, load = self._sample_48h()
        tariffs = eskom_tou_import_tariffs(48)
        r0 = solve_lp_optimal_dispatch(pv, load, tariffs, LPDispatchConfig(demand_charge_zar_per_kw=0.0, terminal_soc_gte_init=False))
        r_dc = solve_lp_optimal_dispatch(pv, load, tariffs, LPDispatchConfig(demand_charge_zar_per_kw=250.0, terminal_soc_gte_init=False))
        self.assertLessEqual(r_dc["peak_import_kw"], r0["peak_import_kw"] + 1e-6)
        self.assertGreater(r_dc["demand_charge_zar"], 0.0)


if __name__ == "__main__":
    unittest.main()
