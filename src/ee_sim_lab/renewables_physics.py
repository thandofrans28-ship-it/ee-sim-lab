"""Renewable Energy Physics: Solar PV Single-Diode I-V / MPPT Solver
and Wind Turbine Betz-Limited Power Curve for ee-sim-lab.

Zero external dependencies (pure Python stdlib).
"""

from __future__ import annotations

import math


BETZ_LIMIT = 16.0 / 27.0  # ~0.59259259


def solve_pv_iv_current(
    v_volt: float,
    i_ph: float,
    i_0: float,
    r_s: float,
    r_sh: float,
    n_ns_vth: float,
    tol: float = 1e-10,
    max_iter: int = 60,
) -> float:
    """Solve implicit single-diode PV equation for current I at voltage V via Newton-Raphson."""
    i_val = max(0.0, i_ph)
    for _ in range(max_iter):
        arg = min(80.0, (v_volt + i_val * r_s) / n_ns_vth)
        exp_term = math.exp(arg)
        f = i_ph - i_0 * (exp_term - 1.0) - (v_volt + i_val * r_s) / r_sh - i_val
        df = -i_0 * exp_term * (r_s / n_ns_vth) - (r_s / r_sh) - 1.0
        step = f / df
        i_val -= step
        if abs(step) < tol:
            break
    return max(0.0, i_val)


def pv_single_diode_characteristics(
    i_ph: float = 9.5,
    i_0: float = 1e-9,
    r_s: float = 0.25,
    r_sh: float = 400.0,
    n_ns_vth: float = 1.85,
    n_points: int = 200,
) -> dict[str, float]:
    """Compute Isc, Voc, Vmp, Imp, Pmp, and Fill Factor for a PV module."""
    if i_ph <= 0 or i_0 <= 0 or r_s < 0 or r_sh <= 0 or n_ns_vth <= 0:
        raise ValueError("Invalid PV single-diode parameters")

    i_sc = solve_pv_iv_current(0.0, i_ph, i_0, r_s, r_sh, n_ns_vth)
    # Approximate Voc from ideal diode equation, then refine via bisection
    v_oc_est = n_ns_vth * math.log(i_ph / i_0 + 1.0)
    lo, hi = 0.0, v_oc_est * 1.05
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if solve_pv_iv_current(mid, i_ph, i_0, r_s, r_sh, n_ns_vth) > 0.0:
            lo = mid
        else:
            hi = mid
    v_oc = 0.5 * (lo + hi)

    best_p, best_v, best_i = 0.0, 0.0, 0.0
    for k in range(n_points + 1):
        v = v_oc * (k / n_points)
        i_cur = solve_pv_iv_current(v, i_ph, i_0, r_s, r_sh, n_ns_vth)
        p = v * i_cur
        if p > best_p:
            best_p, best_v, best_i = p, v, i_cur

    ff = best_p / max(1e-12, v_oc * i_sc)
    return {
        "i_sc_a": round(i_sc, 5),
        "v_oc_v": round(v_oc, 5),
        "v_mp_v": round(best_v, 5),
        "i_mp_a": round(best_i, 5),
        "p_mp_w": round(best_p, 4),
        "fill_factor": round(ff, 5),
    }


def wind_turbine_power_kw(
    wind_speed_m_s: float,
    rotor_radius_m: float = 45.0,
    c_p: float = 0.45,
    air_density_kg_m3: float = 1.225,
    v_cut_in: float = 3.0,
    v_rated: float = 12.0,
    v_cut_out: float = 25.0,
) -> float:
    """Betz-limited horizontal-axis wind turbine mechanical/electrical power output [kW]."""
    if c_p <= 0 or c_p > BETZ_LIMIT:
        raise ValueError(f"c_p must be in (0, Betz limit {BETZ_LIMIT:.4f}]")
    if wind_speed_m_s < v_cut_in or wind_speed_m_s >= v_cut_out:
        return 0.0
    v_eff = min(wind_speed_m_s, v_rated)
    area = math.pi * (rotor_radius_m ** 2)
    p_watts = 0.5 * air_density_kg_m3 * area * c_p * (v_eff ** 3)
    return round(p_watts / 1000.0, 4)
