"""08_harmonic_thd_filter.py — Nonlinear rectifier load harmonic spectrum & passive LC filter THD reduction (IEEE 519)."""

from __future__ import annotations

import math


def compute_thd_percent(fundamental: float, harmonics: dict[int, float]) -> float:
    rss = math.sqrt(sum(v * v for h, v in harmonics.items() if h > 1))
    return 100.0 * rss / fundamental


def run_simulation() -> dict:
    # 6-pulse VFD/rectifier load current harmonics (relative to I1 = 100 A at 50 Hz)
    i1 = 100.0
    raw_harmonics = {5: 22.0, 7: 14.0, 11: 8.5, 13: 6.2, 17: 3.8, 19: 2.9}
    thd_before = compute_thd_percent(i1, raw_harmonics)

    # Single-tuned 5th-harmonic LC shunt filter (tuned to 4.85 * 50 = 242.5 Hz, Q = 40)
    f0 = 50.0
    f_tune = 4.85 * f0
    z_source_50 = 0.08  # 8% source reactance
    filtered: dict[int, float] = {}
    for h, ih in raw_harmonics.items():
        fh = h * f0
        # Shunt filter impedance ratio vs source reactance
        detune = abs(fh / f_tune - f_tune / fh)
        z_filter = 0.015 + 0.12 * detune
        z_src = h * z_source_50
        # Current divider into grid
        grid_share = z_filter / (z_filter + z_src)
        filtered[h] = round(ih * grid_share, 3)

    thd_after = compute_thd_percent(i1, filtered)
    return {
        "id": "08_harmonic_thd_filter",
        "title": "6-Pulse Rectifier Harmonic Spectrum & Passive LC Filter (IEEE 519)",
        "thd_before_pct": round(thd_before, 2),
        "thd_after_pct": round(thd_after, 2),
        "thd_reduction_pct": round(thd_before - thd_after, 2),
        "ieee_519_compliant_under_8pct": thd_after < 8.0,
        "filtered_harmonics_a": filtered,
        "validated": thd_after < thd_before and thd_after < 8.0,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_simulation(), indent=2))
