"""Unit and scientific-invariant tests for the ee_sim_lab Python package."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ee_sim_lab import (
    MonteCarloConfig,
    list_simulations,
    run_all_simulations,
    run_monte_carlo_microgrid,
    run_sensitivity_analysis,
    run_simulation,
)
from ee_sim_lab.benchmark import run_benchmark
from ee_sim_lab.cli import main as cli_main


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


class TestMonteCarloInvariants(unittest.TestCase):
    def test_determinism_same_seed_identical_results(self):
        cfg = MonteCarloConfig(trials=100, seed=123, load_shedding_stage=6)
        r1 = run_monte_carlo_microgrid(cfg)
        r2 = run_monte_carlo_microgrid(cfg)
        self.assertEqual(r1, r2)

    def test_energy_conservation_and_percentile_ordering(self):
        cfg = MonteCarloConfig(trials=150, seed=42, load_shedding_stage=6)
        out = run_monte_carlo_microgrid(cfg)
        self.assertTrue(out["invariants"]["energy_conserved"])
        self.assertLess(out["invariants"]["max_energy_balance_residual_kwh"], 1e-9)

        for key in ("eens_kwh_per_day", "grid_independence_pct", "daily_savings_zar"):
            stats = out["metrics"][key]
            self.assertLessEqual(stats["min"], stats["p5"])
            self.assertLessEqual(stats["p5"], stats["p50"])
            self.assertLessEqual(stats["p50"], stats["p95"])
            self.assertLessEqual(stats["p95"], stats["max"])

        ci_lo, ci_hi = out["metrics"]["lolp_ci95"]
        self.assertLessEqual(0.0, ci_lo)
        self.assertLessEqual(ci_lo, out["metrics"]["lolp"])
        self.assertLessEqual(out["metrics"]["lolp"], ci_hi)
        self.assertLessEqual(ci_hi, 1.0)

    def test_stage_zero_has_zero_unserved_energy(self):
        out = run_monte_carlo_microgrid(MonteCarloConfig(trials=50, seed=7, load_shedding_stage=0))
        self.assertEqual(out["metrics"]["lolp"], 0.0)
        self.assertEqual(out["metrics"]["eens_kwh_per_day"]["max"], 0.0)

    def test_monotonicity_more_storage_and_pv_reduces_eens(self):
        small = run_monte_carlo_microgrid(
            MonteCarloConfig(trials=120, seed=99, pv_peak_kw=3.0, bess_cap_kwh=5.0, load_shedding_stage=6)
        )
        large = run_monte_carlo_microgrid(
            MonteCarloConfig(trials=120, seed=99, pv_peak_kw=12.0, bess_cap_kwh=30.0, load_shedding_stage=6)
        )
        self.assertGreaterEqual(
            small["metrics"]["eens_kwh_per_day"]["mean"],
            large["metrics"]["eens_kwh_per_day"]["mean"],
        )
        self.assertGreaterEqual(small["metrics"]["lolp"], large["metrics"]["lolp"])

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
        self.assertEqual(len(ranking), 4)
        swings = [r["eens_swing_kwh"] for r in ranking]
        self.assertEqual(swings, sorted(swings, reverse=True))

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


if __name__ == "__main__":
    unittest.main()
