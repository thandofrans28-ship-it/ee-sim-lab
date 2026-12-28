"""Unit and scientific-invariant tests for the ee_sim_lab Python package."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout

from ee_sim_lab import (
    MonteCarloConfig,
    list_simulations,
    run_all_simulations,
    run_convergence_study,
    run_monte_carlo_microgrid,
    run_sensitivity_analysis,
    run_simulation,
)
from ee_sim_lab.benchmark import run_benchmark
from ee_sim_lab.cli import main as cli_main
from ee_sim_lab.monte_carlo import _wilson_ci95


class TestRegistry(unittest.TestCase):
    def test_list_and_run_all_10_simulations(self):
        items = list_simulations()
        self.assertEqual(len(items), 10)
        summary = run_all_simulations()
        self.assertEqual(summary["total_simulations"], 10)
        self.assertEqual(summary["passed_validations"], 10)
        self.assertTrue(summary["all_passed"])

    def test_run_single_by_prefix_and_unknown_raises(self):
        res = run_simulation("07")
        self.assertEqual(res["id"], "07_eskom_tou_peak_shaving")
        self.assertTrue(res["validated"])
        with self.assertRaises(KeyError):
            run_simulation("99_does_not_exist")


class TestMonteCarloScientificInvariants(unittest.TestCase):
    def test_determinism_same_seed_identical_results(self):
        cfg = MonteCarloConfig(trials=100, seed=123, load_shedding_stage=6)
        self.assertEqual(run_monte_carlo_microgrid(cfg), run_monte_carlo_microgrid(cfg))

    def test_reliability_definitions_and_energy_conservation(self):
        cfg = MonteCarloConfig(trials=150, seed=42, load_shedding_stage=4)
        out = run_monte_carlo_microgrid(cfg)
        m = out["metrics"]
        inv = out["invariants"]

        self.assertTrue(inv["energy_conserved"])
        self.assertLess(inv["max_energy_balance_residual_kwh"], 1e-9)
        # True interval LOLP must always be <= daily interruption probability
        self.assertTrue(inv["lolp_bounded_by_daily_prob"])
        self.assertLessEqual(m["lolp_interval"], m["daily_interruption_prob"])
        # LOLE (h/day) == interval LOLP * 24
        self.assertTrue(inv["lole_consistent_with_lolp"])
        self.assertAlmostEqual(m["lole_hours_per_day"], m["lolp_interval"] * 24.0, places=2)

        for key in ("eens_kwh_per_day", "grid_independence_pct", "gross_energy_bill_savings_zar_per_day"):
            stats = m[key]
            self.assertLessEqual(stats["min"], stats["p5"])
            self.assertLessEqual(stats["p5"], stats["p50"])
            self.assertLessEqual(stats["p50"], stats["p95"])
            self.assertLessEqual(stats["p95"], stats["max"])
            self.assertGreaterEqual(stats["mcse"], 0.0)

    def test_wilson_ci_does_not_collapse_at_boundaries(self):
        # At p=0 and p=1, Wald CI collapses to zero width; Wilson must retain non-zero width inside [0, 1]
        lo0, hi0 = _wilson_ci95(0, 100)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.02)
        lo1, hi1 = _wilson_ci95(100, 100)
        self.assertLess(lo1, 0.98)
        self.assertEqual(hi1, 1.0)

    def test_economics_includes_capex_and_om_below_gross_savings(self):
        out = run_monte_carlo_microgrid(MonteCarloConfig(trials=100, seed=42, load_shedding_stage=4))
        gross = out["metrics"]["gross_energy_bill_savings_zar_per_day"]["mean"]
        econ = out["economics"]
        self.assertGreater(econ["initial_capex_zar"], 0.0)
        self.assertGreater(econ["annualized_capex_and_om_zar_per_day"], 0.0)
        self.assertLess(econ["net_economic_benefit_zar_per_day"], gross)
        self.assertIsNotNone(econ["gross_simple_payback_years"])
        self.assertIsNotNone(econ["operating_cashflow_payback_years"])
        self.assertLess(econ["gross_simple_payback_years"], econ["operating_cashflow_payback_years"])
        self.assertIsNotNone(econ["irr_pct"])

    def test_stage_zero_has_zero_unserved_energy_and_zero_lolp(self):
        out = run_monte_carlo_microgrid(MonteCarloConfig(trials=50, seed=7, load_shedding_stage=0))
        self.assertEqual(out["metrics"]["lolp_interval"], 0.0)
        self.assertEqual(out["metrics"]["lole_hours_per_day"], 0.0)
        self.assertEqual(out["metrics"]["daily_interruption_prob"], 0.0)
        self.assertEqual(out["metrics"]["eens_kwh_per_day"]["max"], 0.0)

    def test_monotonicity_more_storage_and_pv_reduces_eens_and_lolp(self):
        small = run_monte_carlo_microgrid(
            MonteCarloConfig(trials=120, seed=99, pv_peak_kw=3.0, bess_cap_kwh=5.0, load_shedding_stage=6)
        )
        large = run_monte_carlo_microgrid(
            MonteCarloConfig(trials=120, seed=99, pv_peak_kw=12.0, bess_cap_kwh=30.0, load_shedding_stage=6)
        )
        self.assertGreaterEqual(small["metrics"]["eens_kwh_per_day"]["mean"], large["metrics"]["eens_kwh_per_day"]["mean"])
        self.assertGreaterEqual(small["metrics"]["lolp_interval"], large["metrics"]["lolp_interval"])

    def test_convergence_study_reduces_mcse(self):
        conv = run_convergence_study(MonteCarloConfig(seed=42, load_shedding_stage=4), trial_counts=(50, 200, 600))
        self.assertTrue(conv["mcse_reduced"])
        self.assertEqual(len(conv["points"]), 3)

    def test_config_validation_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            MonteCarloConfig(trials=0).validate()
        with self.assertRaises(ValueError):
            MonteCarloConfig(load_shedding_stage=9).validate()
        with self.assertRaises(ValueError):
            MonteCarloConfig(soc_min=0.8, soc_max=0.5).validate()


class TestSensitivityAndBenchmarkAndCLI(unittest.TestCase):
    def test_sensitivity_analysis_returns_sorted_ranking(self):
        out = run_sensitivity_analysis(MonteCarloConfig(trials=60, seed=42, load_shedding_stage=6))
        ranking = out["tornado_ranking"]
        self.assertEqual(len(ranking), 6)
        keys = [(r["eens_swing_kwh"], r["npv_swing_zar"]) for r in ranking]
        self.assertEqual(keys, sorted(keys, reverse=True))

    def test_benchmark_passes_all_suites(self):
        out = run_benchmark(mc_trials=50, seed=42, include_node=True)
        self.assertTrue(out["all_passed"])
        self.assertEqual(out["python_titan_sims"]["passed"], 10)
        self.assertTrue(out["monte_carlo_microgrid"]["energy_conserved"])

    def test_cli_commands_succeed(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["list"])
        self.assertEqual(rc, 0)
        self.assertIn("01_solar_bess_microgrid", buf.getvalue())

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["monte-carlo", "--trials", "40", "--seed", "42", "--stage", "4", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["invariants"]["energy_conserved"])
        self.assertIn("lolp_interval", payload["metrics"])
        self.assertIn("net_economic_benefit_zar_per_day", payload["economics"])


if __name__ == "__main__":
    unittest.main()
