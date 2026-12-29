"""Synchronous Generator Capability Curve & Equal-Area Criterion Transient Stability.

Implements:
- Round-rotor synchronous generator steady-state power-angle relation:
      P(delta) = (E_f * V_t / X_s) * sin(delta)
- Generator P-Q capability limits (stator thermal MVA limit, rotor field
  excitation limit, and steady-state stability / under-excitation limit).
- Analytical Equal-Area Criterion (EAC) Critical Clearing Angle (delta_cr)
  for a bolted 3-phase fault at the generator terminals (P_e = 0 during fault)
  with post-fault transfer reactance X_post.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class EqualAreaResult:
    p_mech_pu: float
    p_max_pre_pu: float
    p_max_post_pu: float
    delta_0_deg: float
    delta_max_deg: float
    delta_cr_deg: float
    stable_post_fault: bool
    critical_clearing_time_est_s: float | None


@dataclass(frozen=True)
class CapabilityPoint:
    p_pu: float
    q_max_pu: float  # over-excited (lagging) limit
    q_min_pu: float  # under-excited (leading) limit


def equal_area_critical_clearing(
    p_mech_pu: float,
    e_prime_pu: float,
    v_inf_pu: float,
    x_pre_pu: float,
    x_post_pu: float,
    h_inertia_s: float = 5.0,
    f_hz: float = 50.0,
) -> EqualAreaResult:
    """Compute exact Critical Clearing Angle (EAC) for a 3-phase bolted terminal fault.

    During the fault P_e = 0, so accelerating area A1 = P_m * (delta_cr - delta_0).
    After fault clearance at delta_cr, decelerating area is:
        A2 = integral_{delta_cr}^{delta_max} (P_max_post * sin(d) - P_m) dd
           = P_max_post * (cos(delta_cr) - cos(delta_max)) - P_m * (delta_max - delta_cr)
    Setting A1 = A2 yields the closed-form solution:
        cos(delta_cr) = (P_m * (delta_max - delta_0) + P_max_post * cos(delta_max)) / P_max_post
    """
    if p_mech_pu <= 0 or e_prime_pu <= 0 or v_inf_pu <= 0 or x_pre_pu <= 0 or x_post_pu <= 0:
        raise ValueError("All electrical and mechanical parameters must be positive")
    if h_inertia_s <= 0 or f_hz <= 0:
        raise ValueError("h_inertia_s and f_hz must be positive")

    p_max_pre = (e_prime_pu * v_inf_pu) / x_pre_pu
    p_max_post = (e_prime_pu * v_inf_pu) / x_post_pu

    if p_mech_pu >= p_max_pre:
        raise ValueError("Pre-fault operating point exceeds pre-fault P_max")

    delta_0 = math.asin(p_mech_pu / p_max_pre)

    if p_mech_pu >= p_max_post:
        return EqualAreaResult(
            p_mech_pu=p_mech_pu,
            p_max_pre_pu=p_max_pre,
            p_max_post_pu=p_max_post,
            delta_0_deg=math.degrees(delta_0),
            delta_max_deg=90.0,
            delta_cr_deg=math.degrees(delta_0),
            stable_post_fault=False,
            critical_clearing_time_est_s=0.0,
        )

    delta_max = math.pi - math.asin(p_mech_pu / p_max_post)
    cos_dcr = (p_mech_pu * (delta_max - delta_0) + p_max_post * math.cos(delta_max)) / p_max_post

    if cos_dcr > 1.0 or cos_dcr < -1.0:
        return EqualAreaResult(
            p_mech_pu=p_mech_pu,
            p_max_pre_pu=p_max_pre,
            p_max_post_pu=p_max_post,
            delta_0_deg=math.degrees(delta_0),
            delta_max_deg=math.degrees(delta_max),
            delta_cr_deg=math.degrees(delta_0),
            stable_post_fault=False,
            critical_clearing_time_est_s=0.0,
        )

    delta_cr = math.acos(cos_dcr)
    # During bolted fault (P_e = 0), constant acceleration alpha = pi * f * P_m / H
    # => delta(t) = delta_0 + 0.5 * alpha * t^2  =>  t_cr = sqrt(2 * H * (delta_cr - delta_0) / (pi * f * P_m))
    if delta_cr > delta_0:
        t_cr = math.sqrt(2.0 * h_inertia_s * (delta_cr - delta_0) / (math.pi * f_hz * p_mech_pu))
    else:
        t_cr = 0.0

    return EqualAreaResult(
        p_mech_pu=p_mech_pu,
        p_max_pre_pu=p_max_pre,
        p_max_post_pu=p_max_post,
        delta_0_deg=math.degrees(delta_0),
        delta_max_deg=math.degrees(delta_max),
        delta_cr_deg=math.degrees(delta_cr),
        stable_post_fault=delta_cr > delta_0,
        critical_clearing_time_est_s=t_cr,
    )


def generator_capability_curve(
    s_rated_pu: float = 1.0,
    e_f_max_pu: float = 1.8,
    v_t_pu: float = 1.0,
    x_s_pu: float = 1.2,
    p_max_turbine_pu: float = 0.85,
    n_points: int = 10,
) -> list[CapabilityPoint]:
    """Compute round-rotor synchronous generator P-Q capability envelope."""
    if s_rated_pu <= 0 or e_f_max_pu <= 0 or v_t_pu <= 0 or x_s_pu <= 0:
        raise ValueError("Machine parameters must be positive")
    points: list[CapabilityPoint] = []
    q_center = -(v_t_pu ** 2) / x_s_pu
    r_field = (e_f_max_pu * v_t_pu) / x_s_pu
    p_top = min(s_rated_pu, p_max_turbine_pu)

    for i in range(n_points + 1):
        p = p_top * i / max(1, n_points)
        q_arm = math.sqrt(max(0.0, s_rated_pu ** 2 - p ** 2))
        q_field = q_center + math.sqrt(max(0.0, r_field ** 2 - p ** 2)) if r_field >= p else q_center
        q_max = min(q_arm, q_field)
        # Under-excited limit bounded by stator thermal circle and practical 85 deg stability margin
        q_stab = max(-q_arm, q_center * 0.85)
        points.append(CapabilityPoint(p_pu=p, q_max_pu=q_max, q_min_pu=q_stab))
    return points
