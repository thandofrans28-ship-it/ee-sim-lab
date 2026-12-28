"""Circuit Theory (AC RLC Resonance), Signal Processing (DFT + Parseval),
and Electricity Markets (Merit-Order Economic Dispatch & SMP) for ee-sim-lab.

Zero external dependencies (pure Python stdlib); deterministic textbook physics.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Sequence


def rlc_series_analysis(r_ohm: float, l_henry: float, c_farad: float, f_hz: float) -> dict[str, float]:
    """AC series RLC impedance, resonance frequency f0, quality factor Q, and bandwidth."""
    if r_ohm <= 0 or l_henry <= 0 or c_farad <= 0 or f_hz <= 0:
        raise ValueError("R, L, C, and f_hz must be strictly positive")
    omega = 2.0 * math.pi * f_hz
    xl = omega * l_henry
    xc = 1.0 / (omega * c_farad)
    z = complex(r_ohm, xl - xc)
    f0 = 1.0 / (2.0 * math.pi * math.sqrt(l_henry * c_farad))
    q_factor = (1.0 / r_ohm) * math.sqrt(l_henry / c_farad)
    bw_hz = f0 / q_factor
    return {
        "z_mag_ohm": round(abs(z), 6),
        "z_phase_deg": round(math.degrees(cmath.phase(z)), 6),
        "xl_ohm": round(xl, 6),
        "xc_ohm": round(xc, 6),
        "f_resonant_hz": round(f0, 6),
        "q_factor": round(q_factor, 6),
        "bandwidth_hz": round(bw_hz, 6),
    }


def dft_spectrum(samples: Sequence[float], sample_rate_hz: float) -> dict:
    """Exact Discrete Fourier Transform with Parseval energy conservation check."""
    n = len(samples)
    if n == 0 or sample_rate_hz <= 0:
        raise ValueError("Non-empty samples and positive sample_rate_hz required")
    X: list[complex] = []
    for k in range(n):
        acc = 0j
        for t, x_t in enumerate(samples):
            acc += x_t * cmath.exp(-2j * math.pi * k * t / n)
        X.append(acc)

    time_energy = sum(x * x for x in samples)
    freq_energy = sum(abs(c) ** 2 for c in X) / n
    parseval_err = abs(time_energy - freq_energy)

    # Single-sided magnitude spectrum (0 .. Nyquist)
    half = n // 2 + 1
    freqs = [k * sample_rate_hz / n for k in range(half)]
    mags = [abs(X[k]) / n * (2.0 if 0 < k < n / 2 else 1.0) for k in range(half)]
    peak_idx = max(range(1, half), key=lambda i: mags[i]) if half > 1 else 0

    return {
        "n_samples": n,
        "peak_freq_hz": round(freqs[peak_idx], 4),
        "peak_amplitude": round(mags[peak_idx], 6),
        "time_energy": round(time_energy, 8),
        "freq_energy": round(freq_energy, 8),
        "parseval_residual": parseval_err,
    }


@dataclass(frozen=True)
class GeneratorBid:
    name: str
    p_max_mw: float
    marginal_cost_zar_per_mwh: float


def merit_order_market_clearing(
    bids: Sequence[GeneratorBid],
    demand_mw: float,
    voll_zar_per_mwh: float = 15000.0,
) -> dict:
    """Single-period uniform-price merit-order electricity market clearing."""
    if demand_mw < 0:
        raise ValueError("demand_mw must be non-negative")
    ordered = sorted(bids, key=lambda b: b.marginal_cost_zar_per_mwh)
    remaining = demand_mw
    dispatch: dict[str, float] = {}
    smp = 0.0
    total_prod_cost = 0.0

    for g in ordered:
        if remaining <= 1e-12:
            dispatch[g.name] = 0.0
            continue
        take = min(g.p_max_mw, remaining)
        dispatch[g.name] = round(take, 6)
        remaining -= take
        total_prod_cost += take * g.marginal_cost_zar_per_mwh
        if take > 0:
            smp = g.marginal_cost_zar_per_mwh

    unserved = max(0.0, remaining)
    if unserved > 1e-9:
        smp = voll_zar_per_mwh

    total_dispatched = sum(dispatch.values())
    market_revenue = total_dispatched * smp
    producer_surplus = market_revenue - total_prod_cost

    return {
        "demand_mw": demand_mw,
        "dispatched_mw": round(total_dispatched, 6),
        "unserved_mw": round(unserved, 6),
        "smp_zar_per_mwh": round(smp, 4),
        "total_production_cost_zar": round(total_prod_cost, 2),
        "producer_surplus_zar": round(producer_surplus, 2),
        "dispatch_mw": dispatch,
    }
