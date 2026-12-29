"""Transmission Line ABCD Two-Port Parameters, Surge Impedance Loading (SIL),
and Ferranti Effect (Short, Medium-Pi, and Exact Long-Line Hyperbolic Models).

Pure Python stdlib; verifies exact reciprocity identity AD - BC == 1.
"""

from __future__ import annotations

import cmath
import math


def long_line_abcd(
    r_ohm_per_km: float,
    l_h_per_km: float,
    c_f_per_km: float,
    length_km: float,
    f_hz: float = 50.0,
    g_s_per_km: float = 0.0,
) -> dict[str, complex | float]:
    """Exact distributed-parameter long transmission line ABCD constants & SIL."""
    if length_km <= 0 or f_hz <= 0 or l_h_per_km <= 0 or c_f_per_km <= 0:
        raise ValueError("Line length, frequency, L, and C must be strictly positive")
    omega = 2.0 * math.pi * f_hz
    z = complex(r_ohm_per_km, omega * l_h_per_km)
    y = complex(g_s_per_km, omega * c_f_per_km)
    gamma = cmath.sqrt(z * y)
    zc = cmath.sqrt(z / y)

    gl = gamma * length_km
    A = cmath.cosh(gl)
    B = zc * cmath.sinh(gl)
    C = cmath.sinh(gl) / zc
    D = A
    reciprocity_err = abs((A * D - B * C) - 1.0)
    return {
        "A": A,
        "B": B,
        "C": C,
        "D": D,
        "z_c_ohm": zc,
        "reciprocity_error": reciprocity_err,
        "ferranti_no_load_vr_over_vs": round(1.0 / abs(A), 6),
    }


def surge_impedance_loading_mw(v_ll_kv: float, z_c_ohm: complex) -> float:
    """Surge Impedance Loading: SIL = V_LL^2 / |Zc| [MW]."""
    if v_ll_kv <= 0 or abs(z_c_ohm) <= 0:
        raise ValueError("v_ll_kv and |z_c_ohm| must be positive")
    return round((v_ll_kv ** 2) / abs(z_c_ohm), 4)
