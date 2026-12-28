"""Reproducible cross-runtime benchmark runner for EE Sim Lab (Python + Node.js)."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from ee_sim_lab.monte_carlo import MonteCarloConfig, run_monte_carlo_microgrid
from ee_sim_lab.registry import run_all_simulations


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "lab-physics.js").exists():
            return parent
    return Path.cwd()


def run_benchmark(mc_trials: int = 200, seed: int = 42, include_node: bool = True) -> dict[str, Any]:
    """Run Python simulations, Monte Carlo study, and Node.js physics suites with timing."""
    t0 = time.perf_counter()
    sims = run_all_simulations()
    sims_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    mc = run_monte_carlo_microgrid(MonteCarloConfig(trials=mc_trials, seed=seed))
    mc_ms = (time.perf_counter() - t1) * 1000.0

    node_results: list[dict[str, Any]] = []
    node_bin = shutil.which("node")
    repo_root = _find_repo_root()
    if include_node and node_bin and (repo_root / "tests" / "check_published.js").exists():
        for script in [
            "tests/check_published.js",
            "tests/check_modules.js",
            "tests/check_clearing_time.js",
            "tests/check_faults.js",
        ]:
            ts = time.perf_counter()
            proc = subprocess.run(
                [node_bin, script],
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=30,
            )
            elapsed_ms = (time.perf_counter() - ts) * 1000.0
            last_line = (proc.stdout.strip().splitlines() or [""])[-1]
            node_results.append({
                "suite": script,
                "passed": proc.returncode == 0,
                "elapsed_ms": round(elapsed_ms, 2),
                "summary": last_line,
            })

    all_node_ok = all(r["passed"] for r in node_results) if node_results else True
    return {
        "python_titan_sims": {
            "passed": sims["passed_validations"],
            "total": sims["total_simulations"],
            "all_passed": sims["all_passed"],
            "elapsed_ms": round(sims_ms, 2),
        },
        "monte_carlo_microgrid": {
            "trials": mc_trials,
            "seed": seed,
            "lolp_interval": mc["metrics"]["lolp_interval"],
            "lole_hours_per_day": mc["metrics"]["lole_hours_per_day"],
            "daily_interruption_prob": mc["metrics"]["daily_interruption_prob"],
            "eens_mean_kwh": mc["metrics"]["eens_kwh_per_day"]["mean"],
            "energy_conserved": mc["invariants"]["energy_conserved"],
            "elapsed_ms": round(mc_ms, 2),
        },
        "node_physics_suites": node_results,
        "all_passed": bool(
            sims["all_passed"]
            and mc["invariants"]["energy_conserved"]
            and all_node_ok
        ),
    }
