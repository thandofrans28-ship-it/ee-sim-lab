"""Power Transformer Equivalent Circuit, Fortescue Symmetrical Components,
and Numerical Verification Mathematics (RK4 & Simpson Quadrature) for ee-sim-lab.

Zero external dependencies (pure Python stdlib).
"""

from __future__ import annotations

import cmath
import math
from typing import Callable


def transformer_performance(
    s_rated_va: float,
    v_secondary_v: float,
    r_eq_sec_ohm: float,
    x_eq_sec_ohm: float,
    p_core_w: float,
    load_fraction: float,
    power_factor: float,
    lagging: bool = True,
) -> dict[str, float]:
    """Transformer efficiency, voltage regulation, and max-efficiency load fraction."""
    if s_rated_va <= 0 or v_secondary_v <= 0 or not (0.0 <= load_fraction <= 1.5) or not (0.0 < power_factor <= 1.0):
        raise ValueError("Invalid transformer parameters")

    i_fl = s_rated_va / v_secondary_v
    p_cu_fl = (i_fl ** 2) * r_eq_sec_ohm
    p_out = load_fraction * s_rated_va * power_factor
    p_cu = (load_fraction ** 2) * p_cu_fl
    p_in = p_out + p_core_w + p_cu
    efficiency_pct = (100.0 * p_out / p_in) if p_in > 0 else 0.0

    sin_phi = math.sqrt(max(0.0, 1.0 - power_factor ** 2))
    sign = 1.0 if lagging else -1.0
    i_load = load_fraction * i_fl
    v_reg_pct = 100.0 * (i_load * (r_eq_sec_ohm * power_factor + sign * x_eq_sec_ohm * sin_phi)) / v_secondary_v

    x_max_eff = math.sqrt(p_core_w / p_cu_fl) if p_cu_fl > 0 else 0.0

    return {
        "p_out_w": round(p_out, 3),
        "p_copper_loss_w": round(p_cu, 3),
        "p_core_loss_w": round(p_core_w, 3),
        "efficiency_pct": round(efficiency_pct, 5),
        "voltage_regulation_pct": round(v_reg_pct, 5),
        "max_efficiency_load_fraction": round(x_max_eff, 6),
    }


def fortescue_abc_to_012(va: complex, vb: complex, vc: complex) -> tuple[complex, complex, complex]:
    """Fortescue symmetrical components transformation: (Va, Vb, Vc) -> (V0, V1, V2)."""
    a = cmath.exp(2j * math.pi / 3.0)
    a2 = a * a
    v0 = (va + vb + vc) / 3.0
    v1 = (va + a * vb + a2 * vc) / 3.0
    v2 = (va + a2 * vb + a * vc) / 3.0
    return v0, v1, v2


def fortescue_012_to_abc(v0: complex, v1: complex, v2: complex) -> tuple[complex, complex, complex]:
    """Inverse Fortescue transformation: (V0, V1, V2) -> (Va, Vb, Vc)."""
    a = cmath.exp(2j * math.pi / 3.0)
    a2 = a * a
    va = v0 + v1 + v2
    vb = v0 + a2 * v1 + a * v2
    vc = v0 + a * v1 + a2 * v2
    return va, vb, vc


def simpson_integrate(fn: Callable[[float], float], a: float, b: float, n_even: int = 100) -> float:
    """Composite Simpson's 1/3 numerical quadrature (O(h^4) accuracy)."""
    if n_even <= 0 or n_even % 2 != 0:
        raise ValueError("n_even must be a positive even integer")
    h = (b - a) / n_even
    total = fn(a) + fn(b)
    for i in range(1, n_even):
        weight = 4.0 if i % 2 == 1 else 2.0
        total += weight * fn(a + i * h)
    return total * h / 3.0


def rk4_scalar_ode(
    rhs: Callable[[float, float], float],
    y0: float,
    t0: float,
    t_end: float,
    steps: int = 200,
) -> float:
    """Classical 4th-order Runge-Kutta integrator for dy/dt = rhs(t, y)."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    h = (t_end - t0) / steps
    t = t0
    y = y0
    for _ in range(steps):
        k1 = rhs(t, y)
        k2 = rhs(t + 0.5 * h, y + 0.5 * h * k1)
        k3 = rhs(t + 0.5 * h, y + 0.5 * h * k2)
        k4 = rhs(t + h, y + h * k3)
        y += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += h
    return y
