"""Command-line interface for ee-sim-lab."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from ee_sim_lab import __version__
from ee_sim_lab.benchmark import run_benchmark
from ee_sim_lab.monte_carlo import (
    MonteCarloConfig,
    run_convergence_study,
    run_monte_carlo_microgrid,
    run_sensitivity_analysis,
)
from ee_sim_lab.registry import list_simulations, run_all_simulations, run_simulation


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ee-sim-lab",
        description="EE Sim Lab — Reproducible Electrical Engineering & SA Power-Systems CLI.",
    )
    p.add_argument("--version", action="version", version=f"ee-sim-lab {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available Python engineering simulations.")

    p_run = sub.add_parser("run", help="Run one simulation by ID/prefix or --all.")
    p_run.add_argument("sim_id", nargs="?", help="Simulation ID or numeric prefix (e.g. 01).")
    p_run.add_argument("--all", action="store_true", help="Run all 10 simulations.")
    p_run.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_mc = sub.add_parser("monte-carlo", help="Run SA Solar+BESS Monte Carlo resilience study.")
    p_mc.add_argument("--trials", type=int, default=500)
    p_mc.add_argument("--seed", type=int, default=42)
    p_mc.add_argument("--pv-kw", type=float, default=8.0)
    p_mc.add_argument("--bess-kwh", type=float, default=15.0)
    p_mc.add_argument("--stage", type=int, default=4, help="Eskom load-shedding stage (0-8).")
    p_mc.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_sens = sub.add_parser("sensitivity", help="Run OAT sensitivity tornado analysis.")
    p_sens.add_argument("--trials", type=int, default=200)
    p_sens.add_argument("--seed", type=int, default=42)
    p_sens.add_argument("--stage", type=int, default=4)
    p_sens.add_argument("--json", action="store_true")

    p_bench = sub.add_parser("benchmark", help="Run reproducible Python + Node.js benchmark.")
    p_bench.add_argument("--trials", type=int, default=200)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--no-node", action="store_true", help="Skip Node.js physics suites.")
    p_bench.add_argument("--json", action="store_true")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "list":
        for item in list_simulations():
            print(f"{item['id']:34}  ({item['file']})")
        return 0

    if args.command == "run":
        if args.all:
            summary = run_all_simulations()
            if args.json:
                print(json.dumps(summary, indent=2, default=str))
            else:
                for s in summary["simulations"]:
                    status = "PASS" if s["validated"] else "FAIL"
                    print(f"[{status}] {s['id']:32}  {s['title']}")
                print(f"\nValidated: {summary['passed_validations']}/{summary['total_simulations']}")
            return 0 if summary["all_passed"] else 1
        if not args.sim_id:
            print("Specify a simulation ID (e.g. '01') or pass --all.", file=sys.stderr)
            return 2
        res = run_simulation(args.sim_id)
        print(json.dumps(res, indent=2, default=str))
        return 0 if res["validated"] else 1

    if args.command == "monte-carlo":
        cfg = MonteCarloConfig(
            trials=args.trials,
            seed=args.seed,
            pv_peak_kw=args.pv_kw,
            bess_cap_kwh=args.bess_kwh,
            load_shedding_stage=args.stage,
        )
        out = run_monte_carlo_microgrid(cfg)
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            m = out["metrics"]
            e = out["economics"]
            print(f"SA Solar+BESS Monte Carlo ({cfg.trials} trials, seed={cfg.seed}, Stage {cfg.load_shedding_stage})")
            print(f"  PV={cfg.pv_peak_kw} kWp | BESS={cfg.bess_cap_kwh} kWh")
            print(f"  Interval LOLP:        {m['lolp_interval']*100:.2f}% (Day-Cluster Bootstrap 95% CI: {m['lolp_interval_day_cluster_bootstrap_ci95'][0]*100:.2f}%–{m['lolp_interval_day_cluster_bootstrap_ci95'][1]*100:.2f}%)")
            print(f"  LOLE:                 {m['lole_hours_per_day']:.2f} h/day ({m['lole_hours_per_year']:.1f} h/yr)")
            print(f"  Daily Interruption:   {m['daily_interruption_prob']*100:.2f}% (Wilson 95% CI: {m['daily_interruption_wilson_ci95'][0]*100:.2f}%–{m['daily_interruption_wilson_ci95'][1]*100:.2f}%)")
            print(f"  EENS (kWh/day):       mean={m['eens_kwh_per_day']['mean']} ± {m['eens_kwh_per_day']['mcse']} MCSE  (P5={m['eens_kwh_per_day']['p5']}, P50={m['eens_kwh_per_day']['p50']}, P95={m['eens_kwh_per_day']['p95']})")
            print(f"  Grid Independence:    mean={m['grid_independence_pct']['mean']}%  P50={m['grid_independence_pct']['p50']}%")
            print(f"  Gross Bill Savings:   mean=R {m['gross_energy_bill_savings_zar_per_day']['mean']}/day (energy-only Megaflex TOU)")
            print(f"  Payback (Yr):         Gross Simple={e['gross_simple_payback_years']} | Operating CF={e['operating_cashflow_payback_years']} | Discounted={e['discounted_payback_years']}")
            print(f"  15-Yr Lifecycle:      NPV=R {e['npv_zar']:,.2f} | IRR={e['irr_pct']}% | Initial CAPEX=R {e['initial_capex_zar']:,.0f}")
            print(f"  Energy Conserved:     {out['invariants']['energy_conserved']} (max residual {out['invariants']['max_energy_balance_residual_kwh']:.2e} kWh)")
        return 0 if out["invariants"]["energy_conserved"] else 1

    if args.command == "sensitivity":
        cfg = MonteCarloConfig(trials=args.trials, seed=args.seed, load_shedding_stage=args.stage)
        out = run_sensitivity_analysis(cfg)
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print(f"Sensitivity Tornado (baseline EENS={out['baseline_eens_kwh']} kWh/day, Interval LOLP={out['baseline_lolp_interval']*100:.2f}%)")
            for row in out["tornado_ranking"]:
                print(f"  {row['parameter']:34} swing={row['eens_swing_kwh']:6.4f} kWh/day  (low={row['low_eens_kwh']}, high={row['high_eens_kwh']})")
        return 0

    if args.command == "benchmark":
        out = run_benchmark(mc_trials=args.trials, seed=args.seed, include_node=not args.no_node)
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            py_s = out["python_titan_sims"]
            mc_s = out["monte_carlo_microgrid"]
            print(f"Python TITAN Sims: {py_s['passed']}/{py_s['total']} PASS ({py_s['elapsed_ms']} ms)")
            print(f"Monte Carlo ({mc_s['trials']} trials): Interval LOLP={mc_s['lolp_interval']*100:.2f}%, LOLE={mc_s['lole_hours_per_day']:.2f} h/d, conserved={mc_s['energy_conserved']} ({mc_s['elapsed_ms']} ms)")
            for nr in out["node_physics_suites"]:
                st = "PASS" if nr["passed"] else "FAIL"
                print(f"Node [{st}] {nr['suite']:30} ({nr['elapsed_ms']} ms)  {nr['summary']}")
        return 0 if out["all_passed"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
