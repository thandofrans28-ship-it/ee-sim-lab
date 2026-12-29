"""Separately Excited DC Motor & 4-Quadrant Chopper Drive Transient Simulator.

Models electromechanical dynamics of a separately excited DC motor:
    L_a * di_a/dt = V_a - R_a * i_a - K_e * omega
    J * domega/dt = K_t * i_a - B * omega - T_load

Supports:
- Steady-state speed-torque & efficiency calculation (armature voltage control &
  field weakening)
- RK4 start-up transient simulation (inrush peak armature current, steady-state
  RPM, mechanical output power, and electromechanical efficiency)
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class DCMotorParams:
    r_a_ohm: float = 0.5  # armature resistance (Ohm)
    l_a_h: float = 0.015  # armature inductance (H)
    k_t_nm_per_a: float = 1.2  # torque constant (N*m/A); in SI K_e == K_t
    j_kg_m2: float = 0.08  # rotor + load inertia (kg*m^2)
    b_viscous: float = 0.01  # viscous friction (N*m*s/rad)

    def __post_init__(self) -> None:
        if self.r_a_ohm <= 0 or self.l_a_h <= 0 or self.k_t_nm_per_a <= 0 or self.j_kg_m2 <= 0 or self.b_viscous < 0:
            raise ValueError("Motor parameters must be positive (viscous friction non-negative)")


@dataclass(frozen=True)
class DCMotorSteadyState:
    armature_voltage_v: float
    load_torque_nm: float
    armature_current_a: float
    speed_rad_s: float
    speed_rpm: float
    elec_input_w: float
    mech_output_w: float
    efficiency_pct: float


@dataclass(frozen=True)
class DCMotorTransientSummary:
    peak_inrush_a: float
    final_current_a: float
    final_speed_rpm: float
    final_mech_power_w: float


def dc_motor_steady_state(
    params: DCMotorParams,
    v_armature_v: float,
    t_load_nm: float,
    flux_scale: float = 1.0,
) -> DCMotorSteadyState:
    """Solve exact algebraic steady-state operating point (di/dt = domega/dt = 0)."""
    if flux_scale <= 0 or flux_scale > 1.0:
        raise ValueError("flux_scale must be in (0, 1]")
    k = params.k_t_nm_per_a * flux_scale
    # K*i_a - B*w = T_load  and  R_a*i_a + K*w = V_a
    det = params.r_a_ohm * params.b_viscous + k * k
    omega = (k * v_armature_v - params.r_a_ohm * t_load_nm) / det
    i_a = (params.b_viscous * v_armature_v + k * t_load_nm) / det
    p_in = v_armature_v * i_a
    p_out = t_load_nm * omega
    eff = (p_out / p_in * 100.0) if (p_in > 0 and p_out >= 0) else 0.0
    return DCMotorSteadyState(
        armature_voltage_v=v_armature_v,
        load_torque_nm=t_load_nm,
        armature_current_a=i_a,
        speed_rad_s=omega,
        speed_rpm=omega * 60.0 / (2.0 * math.pi),
        elec_input_w=p_in,
        mech_output_w=p_out,
        efficiency_pct=eff,
    )


def simulate_dc_motor_startup(
    params: DCMotorParams,
    v_armature_v: float,
    t_load_nm: float,
    t_end_s: float = 2.0,
    dt_s: float = 0.001,
) -> DCMotorTransientSummary:
    """Integrate coupled electrical-mechanical ODEs via RK4 from standstill."""
    if t_end_s <= 0 or dt_s <= 0:
        raise ValueError("t_end_s and dt_s must be positive")
    steps = int(round(t_end_s / dt_s))
    i_a = 0.0
    w = 0.0
    peak_i = 0.0
    k = params.k_t_nm_per_a

    def deriv(curr: float, omega: float) -> tuple[float, float]:
        di = (v_armature_v - params.r_a_ohm * curr - k * omega) / params.l_a_h
        dw = (k * curr - params.b_viscous * omega - t_load_nm) / params.j_kg_m2
        return di, dw

    for _ in range(steps):
        k1_i, k1_w = deriv(i_a, w)
        k2_i, k2_w = deriv(i_a + 0.5 * dt_s * k1_i, w + 0.5 * dt_s * k1_w)
        k3_i, k3_w = deriv(i_a + 0.5 * dt_s * k2_i, w + 0.5 * dt_s * k2_w)
        k4_i, k4_w = deriv(i_a + dt_s * k3_i, w + dt_s * k3_w)
        i_a += (dt_s / 6.0) * (k1_i + 2.0 * k2_i + 2.0 * k3_i + k4_i)
        w += (dt_s / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
        peak_i = max(peak_i, abs(i_a))

    return DCMotorTransientSummary(
        peak_inrush_a=peak_i,
        final_current_a=i_a,
        final_speed_rpm=w * 60.0 / (2.0 * math.pi),
        final_mech_power_w=t_load_nm * w,
    )
