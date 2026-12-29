"""Voltage Stability & Analytical Two-Bus P-V Nose-Curve Saddle-Node Bifurcation.

Models a lossless transmission corridor (Thevenin source E, reactance X) feeding
a constant-power-factor load P + j*P*tan(phi):
    V^4 + (2*P*X*tan(phi) - E^2)*V^2 + (P*X)^2 * (1 + tan^2(phi)) = 0

Computes:
- Exact maximum transferable active power P_max (nose point / saddle-node bifurcation)
- Critical receiving-end voltage V_crit at P_max
- Upper (stable) and lower (unstable) P-V curve voltage branches
- Loadability margin percentage: (P_max - P_op) / P_max * 100%
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PVCurvePoint:
    p_pu: float
    v_upper_pu: float
    v_lower_pu: float


@dataclass(frozen=True)
class VoltageStabilityResult:
    p_max_pu: float
    v_crit_pu: float
    v_operating_pu: float | None
    loadability_margin_pct: float
    is_feasible: bool
    curve: list[PVCurvePoint]


def analyze_pv_nose_curve(
    e_source_pu: float,
    x_line_pu: float,
    power_factor: float = 0.95,
    leading: bool = False,
    p_operating_pu: float = 0.0,
    n_points: int = 25,
) -> VoltageStabilityResult:
    """Compute exact P-V nose curve, P_max, V_crit, and loadability margin."""
    if e_source_pu <= 0 or x_line_pu <= 0:
        raise ValueError("e_source_pu and x_line_pu must be positive")
    if not (0.0 < power_factor <= 1.0):
        raise ValueError("power_factor must be in (0, 1]")
    if p_operating_pu < 0:
        raise ValueError("p_operating_pu must be non-negative")

    phi = math.acos(power_factor)
    if leading:
        phi = -phi
    tan_phi = math.tan(phi)
    sec_phi = 1.0 / math.cos(phi)

    # Exact saddle-node bifurcation (discriminant = 0):
    # P_max = (E^2 / (2 * X)) * (cos(phi) / (1 + sin(phi)))
    p_max = (e_source_pu ** 2 / (2.0 * x_line_pu)) * (math.cos(phi) / (1.0 + math.sin(phi)))
    v_crit = e_source_pu / math.sqrt(2.0 * (1.0 + math.sin(phi)))

    def solve_v(p: float) -> tuple[float, float] | None:
        b = 2.0 * p * x_line_pu * tan_phi - (e_source_pu ** 2)
        c = (p * x_line_pu * sec_phi) ** 2
        disc = b * b - 4.0 * c
        if disc < -1e-12:
            return None
        sqrt_d = math.sqrt(max(0.0, disc))
        v2_hi = 0.5 * (-b + sqrt_d)
        v2_lo = 0.5 * (-b - sqrt_d)
        if v2_hi < 0 or v2_lo < 0:
            return None
        return math.sqrt(v2_hi), math.sqrt(v2_lo)

    curve: list[PVCurvePoint] = []
    for i in range(n_points):
        p = p_max * i / max(1, n_points - 1)
        sol = solve_v(p)
        if sol is not None:
            curve.append(PVCurvePoint(p_pu=p, v_upper_pu=sol[0], v_lower_pu=sol[1]))

    op_sol = solve_v(p_operating_pu)
    is_feasible = op_sol is not None and p_operating_pu <= p_max + 1e-12
    v_op = op_sol[0] if op_sol is not None else None
    margin = ((p_max - p_operating_pu) / p_max) * 100.0 if p_max > 0 else 0.0

    return VoltageStabilityResult(
        p_max_pu=p_max,
        v_crit_pu=v_crit,
        v_operating_pu=v_op,
        loadability_margin_pct=margin,
        is_feasible=is_feasible,
        curve=curve,
    )
