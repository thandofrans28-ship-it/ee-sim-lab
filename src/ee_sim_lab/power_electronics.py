"""Power Electronics (DC-DC Converters), Electrical Machines (Induction Motor Steinmetz),
and Control Systems (Second-Order Step Response) simulation module for ee-sim-lab.

Zero external dependencies (pure Python stdlib); deterministic textbook physics.
"""

from __future__ import annotations

import math


def buck_converter_steady_state(
    v_in: float,
    duty: float,
    r_load: float,
    inductance_h: float,
    capacitance_f: float,
    f_sw_hz: float,
    r_l_ohm: float = 0.0,
) -> dict[str, float | bool]:
    """Ideal + inductor-ESR Buck converter steady-state analysis (CCM check)."""
    if not (0.0 < duty < 1.0) or v_in <= 0 or r_load <= 0 or inductance_h <= 0 or capacitance_f <= 0 or f_sw_hz <= 0:
        raise ValueError("Invalid buck converter parameters")
    # Effective voltage gain with inductor DCR: Vout / Vin = D * R / (R + R_L)
    v_out = v_in * duty * (r_load / (r_load + r_l_ohm))
    i_out = v_out / r_load
    delta_i_l = (v_in - v_out) * duty / (inductance_h * f_sw_hz)
    in_ccm = (i_out - 0.5 * delta_i_l) > 0.0
    delta_v_c = delta_i_l / (8.0 * capacitance_f * f_sw_hz)
    p_out = v_out * i_out
    p_loss_rl = (i_out ** 2) * r_l_ohm
    efficiency = p_out / (p_out + p_loss_rl)
    return {
        "v_out_v": round(v_out, 6),
        "i_out_a": round(i_out, 6),
        "delta_i_l_a": round(delta_i_l, 6),
        "delta_v_c_v": round(delta_v_c, 6),
        "in_ccm": in_ccm,
        "efficiency": round(efficiency, 6),
    }


def boost_converter_steady_state(
    v_in: float,
    duty: float,
    r_load: float,
    inductance_h: float,
    capacitance_f: float,
    f_sw_hz: float,
    r_l_ohm: float = 0.0,
) -> dict[str, float | bool]:
    """Boost converter steady-state analysis with inductor DCR loss model."""
    if not (0.0 < duty < 0.95) or v_in <= 0 or r_load <= 0 or inductance_h <= 0 or capacitance_f <= 0 or f_sw_hz <= 0:
        raise ValueError("Invalid boost converter parameters")
    d_prime = 1.0 - duty
    # Non-ideal gain: Vout / Vin = (1 / (1-D)) * (1 / (1 + R_L / ((1-D)^2 * R)))
    v_out = (v_in / d_prime) / (1.0 + r_l_ohm / ((d_prime ** 2) * r_load))
    i_out = v_out / r_load
    i_l_avg = i_out / d_prime
    delta_i_l = (v_in * duty) / (inductance_h * f_sw_hz)
    in_ccm = (i_l_avg - 0.5 * delta_i_l) > 0.0
    delta_v_c = (i_out * duty) / (capacitance_f * f_sw_hz)
    p_out = v_out * i_out
    p_loss_rl = (i_l_avg ** 2) * r_l_ohm
    efficiency = p_out / (p_out + p_loss_rl)
    return {
        "v_out_v": round(v_out, 6),
        "i_l_avg_a": round(i_l_avg, 6),
        "delta_i_l_a": round(delta_i_l, 6),
        "delta_v_c_v": round(delta_v_c, 6),
        "in_ccm": in_ccm,
        "efficiency": round(efficiency, 6),
    }


def induction_motor_torque_slip(
    v_ll_v: float,
    f_hz: float,
    poles: int,
    r1: float,
    x1: float,
    r2: float,
    x2: float,
    xm: float,
    slip: float,
) -> dict[str, float]:
    """3-phase induction motor Thevenin equivalent circuit torque at given slip (50 Hz SA default)."""
    if v_ll_v <= 0 or f_hz <= 0 or poles <= 0 or poles % 2 != 0:
        raise ValueError("Invalid motor nameplate parameters")
    v_ph = v_ll_v / math.sqrt(3.0)
    n_sync_rpm = 120.0 * f_hz / poles
    omega_sync = 2.0 * math.pi * n_sync_rpm / 60.0

    # Thevenin equivalent looking back from rotor terminals
    z1 = complex(r1, x1)
    zm = complex(0.0, xm)
    v_th = abs(v_ph * zm / (z1 + zm))
    z_th = (z1 * zm) / (z1 + zm)
    r_th, x_th = z_th.real, z_th.imag

    # Breakdown slip and maximum torque
    s_max = r2 / math.sqrt(r_th ** 2 + (x_th + x2) ** 2)
    t_max = (3.0 * v_th ** 2) / (2.0 * omega_sync * (r_th + math.sqrt(r_th ** 2 + (x_th + x2) ** 2)))

    if abs(slip) < 1e-12:
        torque_nm = 0.0
    else:
        denom = (r_th + r2 / slip) ** 2 + (x_th + x2) ** 2
        torque_nm = (3.0 * (v_th ** 2) * (r2 / slip)) / (omega_sync * denom)

    return {
        "n_sync_rpm": round(n_sync_rpm, 3),
        "n_rotor_rpm": round(n_sync_rpm * (1.0 - slip), 3),
        "torque_nm": round(torque_nm, 5),
        "breakdown_slip": round(s_max, 6),
        "breakdown_torque_nm": round(t_max, 5),
    }


def second_order_step_metrics(zeta: float, omega_n: float) -> dict[str, float | str]:
    """Canonical second-order control system G(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2)."""
    if zeta < 0 or omega_n <= 0:
        raise ValueError("zeta >= 0 and omega_n > 0 required")
    if zeta < 1.0:
        regime = "underdamped"
        omega_d = omega_n * math.sqrt(1.0 - zeta ** 2)
        overshoot_pct = 100.0 * math.exp(-math.pi * zeta / math.sqrt(1.0 - zeta ** 2))
        t_peak_s = math.pi / omega_d
        t_settle_2pct_s = 4.0 / (zeta * omega_n) if zeta > 0 else float("inf")
    elif math.isclose(zeta, 1.0, abs_tol=1e-9):
        regime = "critically_damped"
        overshoot_pct = 0.0
        t_peak_s = float("inf")
        t_settle_2pct_s = 5.833 / omega_n
    else:
        regime = "overdamped"
        overshoot_pct = 0.0
        t_peak_s = float("inf")
        slow_pole = omega_n * (zeta - math.sqrt(zeta ** 2 - 1.0))
        t_settle_2pct_s = 4.0 / slow_pole
    return {
        "regime": regime,
        "overshoot_pct": round(overshoot_pct, 4),
        "t_peak_s": round(t_peak_s, 6) if math.isfinite(t_peak_s) else float("inf"),
        "t_settle_2pct_s": round(t_settle_2pct_s, 6) if math.isfinite(t_settle_2pct_s) else float("inf"),
    }
