"""Reproducible ACM-Style Benchmark Runner for ee-sim-lab.

Usage:
    python scripts/run_acm_benchmarks.py [--reps 40] [--warmup 5] [--json-out path.json]
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ee_sim_lab.economic_dispatch import ThermalUnit, solve_economic_dispatch
from ee_sim_lab.protection_relays import IDMTRelay, calculate_required_tms, verify_radial_coordination
from ee_sim_lab.reliability_adequacy import GeneratingUnit, evaluate_adequacy
from ee_sim_lab.state_estimation import Branch, Measurement, solve_dc_wls_state_estimation
from ee_sim_lab.synchronous_machine import equal_area_critical_clearing, generator_capability_curve


def run_benchmark(name: str, fn, *, warmup: int, reps: int) -> dict[str, object]:
    for _ in range(warmup):
        fn()
    samples_ms: list[float] = []
    tracemalloc.start()
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    s = sorted(samples_ms)
    return {
        "experiment": name,
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "warmup": warmup,
        "reps": reps,
        "mean_ms": round(statistics.mean(s), 4),
        "median_ms": round(statistics.median(s), 4),
        "stdev_ms": round(statistics.stdev(s), 4) if len(s) > 1 else 0.0,
        "p95_ms": round(s[max(0, int(0.95 * len(s)) - 1)], 4),
        "p99_ms": round(s[max(0, int(0.99 * len(s)) - 1)], 4),
        "python_traced_peak_kb": round(peak_bytes / 1024.0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run reproducible ACM-style ee-sim-lab benchmarks")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    branches = [Branch(0, 1, 0.1), Branch(0, 2, 0.2), Branch(1, 2, 0.25)]
    meas = [
        Measurement("P01", "flow", 0, 1, 0.50, 0.01),
        Measurement("P02", "flow", 0, 2, 0.40, 0.01),
        Measurement("P12_BAD", "flow", 1, 2, 0.37, 0.01),
        Measurement("P0", "injection", 0, None, 0.90, 0.01),
        Measurement("P1", "injection", 1, None, -0.38, 0.01),
        Measurement("P2", "injection", 2, None, -0.52, 0.01),
    ]
    fleet = [
        ThermalUnit("Coal_1", 500.0, 5.3, 0.004, 200.0, 450.0, 0.0001),
        ThermalUnit("Coal_2", 400.0, 5.5, 0.006, 150.0, 350.0, 0.00015),
        ThermalUnit("OCGT_3", 200.0, 5.8, 0.009, 100.0, 225.0, 0.0),
    ]
    r1 = IDMTRelay("R1", "SI", 300.0, 0.10)
    copt_units = [GeneratingUnit(f"U{i}", 100, 0.12) for i in range(6)]
    copt_loads = [350.0 + (i % 24) * 8.0 for i in range(24)]

    results = [
        run_benchmark("wls_state_estimation_3bus", lambda: solve_dc_wls_state_estimation(3, branches, meas), warmup=args.warmup, reps=args.reps),
        run_benchmark("economic_dispatch_kron_3unit", lambda: solve_economic_dispatch(fleet, 800.0), warmup=args.warmup, reps=args.reps),
        run_benchmark("sync_gen_eac_pq", lambda: (equal_area_critical_clearing(0.8, 1.1, 1.0, 0.45, 0.55), generator_capability_curve()), warmup=args.warmup, reps=args.reps),
        run_benchmark("iec60255_relay_grading", lambda: verify_radial_coordination(r1, IDMTRelay("R2", "SI", 450.0, calculate_required_tms("SI", 450.0, 3000.0, r1.operating_time_s(3000.0) + 0.30)), 3000.0), warmup=args.warmup, reps=args.reps),
        run_benchmark("copt_adequacy_6unit_24h", lambda: evaluate_adequacy(copt_units, copt_loads), warmup=args.warmup, reps=args.reps),
    ]

    for r in results:
        print(f"{r['experiment']:30s} | med={r['median_ms']:7.4f}ms | p95={r['p95_ms']:7.4f}ms | p99={r['p99_ms']:7.4f}ms | heap={r['python_traced_peak_kb']}KB")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
