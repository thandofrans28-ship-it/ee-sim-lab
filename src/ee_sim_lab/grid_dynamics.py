"""IEEE 9-Bus (WSCC) & IEEE 14-Bus Benchmarks, Fast Decoupled Load Flow (XB),
Grid Frequency Response (Swing Equation + Primary Droop), and Voltage-Level
IEEE 519-2022 Harmonic Compliance for ee-sim-lab.

Pure Python stdlib — zero external dependencies, deterministic, cross-validatable
against MATPOWER / pandapower.
"""

from __future__ import annotations

import math
from typing import Sequence

from ee_sim_lab.ieee_power_flow import (
    BranchSpec,
    BusSpec,
    _solve_linear,
    build_ybus,
    compute_thd_ieee519,
)


def ieee_9bus_wscc() -> tuple[list[BusSpec], list[BranchSpec]]:
    """WSCC 3-machine, 9-bus benchmark system (Anderson & Fouad, 100 MVA base)."""
    buses = [
        BusSpec(0, "Bus 1 Slack", "SLACK", v_pu=1.04, angle_rad=0.0),
        BusSpec(1, "Bus 2 Gen2", "PV", v_pu=1.025, p_gen_pu=1.63),
        BusSpec(2, "Bus 3 Gen3", "PV", v_pu=1.025, p_gen_pu=0.85),
        BusSpec(3, "Bus 4", "PQ"),
        BusSpec(4, "Bus 5 LoadA", "PQ", p_load_pu=1.25, q_load_pu=0.50),
        BusSpec(5, "Bus 6 LoadB", "PQ", p_load_pu=0.90, q_load_pu=0.30),
        BusSpec(6, "Bus 7", "PQ"),
        BusSpec(7, "Bus 8 LoadC", "PQ", p_load_pu=1.00, q_load_pu=0.35),
        BusSpec(8, "Bus 9", "PQ"),
    ]
    branches = [
        BranchSpec(0, 3, 0.0, 0.0576, 0.0),
        BranchSpec(1, 6, 0.0, 0.0625, 0.0),
        BranchSpec(2, 8, 0.0, 0.0586, 0.0),
        BranchSpec(3, 4, 0.010, 0.085, 0.176),
        BranchSpec(3, 5, 0.017, 0.092, 0.158),
        BranchSpec(4, 6, 0.032, 0.161, 0.306),
        BranchSpec(5, 8, 0.039, 0.170, 0.358),
        BranchSpec(6, 7, 0.0085, 0.072, 0.149),
        BranchSpec(7, 8, 0.0119, 0.1008, 0.209),
    ]
    return buses, branches


def ieee_14bus_benchmark() -> tuple[list[BusSpec], list[BranchSpec]]:
    """IEEE 14-bus transmission benchmark (100 MVA base), standard data: off-nominal taps
    0.978 (4-7), 0.969 (4-9), 0.932 (5-6) and 19 MVAr shunt capacitor at bus 9."""
    buses = [
        BusSpec(0, "Bus 1 Slack", "SLACK", v_pu=1.060, angle_rad=0.0),
        BusSpec(1, "Bus 2 Gen", "PV", v_pu=1.045, p_gen_pu=0.40, p_load_pu=0.217, q_load_pu=0.127),
        BusSpec(2, "Bus 3 Cond", "PV", v_pu=1.010, p_load_pu=0.942, q_load_pu=0.190),
        BusSpec(3, "Bus 4", "PQ", p_load_pu=0.478, q_load_pu=-0.039),
        BusSpec(4, "Bus 5", "PQ", p_load_pu=0.076, q_load_pu=0.016),
        BusSpec(5, "Bus 6 Cond", "PV", v_pu=1.070, p_load_pu=0.112, q_load_pu=0.075),
        BusSpec(6, "Bus 7", "PQ"),
        BusSpec(7, "Bus 8 Cond", "PV", v_pu=1.090),
        BusSpec(8, "Bus 9", "PQ", p_load_pu=0.295, q_load_pu=0.166, b_shunt_pu=0.19),
        BusSpec(9, "Bus 10", "PQ", p_load_pu=0.090, q_load_pu=0.058),
        BusSpec(10, "Bus 11", "PQ", p_load_pu=0.035, q_load_pu=0.018),
        BusSpec(11, "Bus 12", "PQ", p_load_pu=0.061, q_load_pu=0.016),
        BusSpec(12, "Bus 13", "PQ", p_load_pu=0.135, q_load_pu=0.058),
        BusSpec(13, "Bus 14", "PQ", p_load_pu=0.149, q_load_pu=0.050),
    ]
    branches = [
        BranchSpec(0, 1, 0.01938, 0.05917, 0.0528),
        BranchSpec(0, 4, 0.05403, 0.22304, 0.0492),
        BranchSpec(1, 2, 0.04699, 0.19797, 0.0438),
        BranchSpec(1, 3, 0.05811, 0.17632, 0.0340),
        BranchSpec(1, 4, 0.05695, 0.17388, 0.0346),
        BranchSpec(2, 3, 0.06701, 0.17103, 0.0128),
        BranchSpec(3, 4, 0.01335, 0.04211, 0.0),
        BranchSpec(3, 6, 0.0, 0.20912, 0.0, tap=0.978),
        BranchSpec(3, 8, 0.0, 0.55618, 0.0, tap=0.969),
        BranchSpec(4, 5, 0.0, 0.25202, 0.0, tap=0.932),
        BranchSpec(5, 10, 0.09498, 0.19890, 0.0),
        BranchSpec(5, 11, 0.12291, 0.25581, 0.0),
        BranchSpec(5, 12, 0.06615, 0.13027, 0.0),
        BranchSpec(6, 7, 0.0, 0.17615, 0.0),
        BranchSpec(6, 8, 0.0, 0.11001, 0.0),
        BranchSpec(8, 9, 0.03181, 0.08450, 0.0),
        BranchSpec(8, 13, 0.12711, 0.27038, 0.0),
        BranchSpec(9, 10, 0.08205, 0.19207, 0.0),
        BranchSpec(11, 12, 0.22092, 0.19988, 0.0),
        BranchSpec(12, 13, 0.17093, 0.34802, 0.0),
    ]
    return buses, branches


def solve_fast_decoupled_xb(
    buses: Sequence[BusSpec],
    branches: Sequence[BranchSpec],
    tol: float = 1e-8,
    max_iter: int = 80,
) -> dict:
    """Stott & Alsac Fast Decoupled Load Flow (XB variant) for differential validation vs NR."""
    n = len(buses)
    Y = build_ybus(n, branches, buses)
    G = [[Y[i][j].real for j in range(n)] for i in range(n)]
    B = [[Y[i][j].imag for j in range(n)] for i in range(n)]

    non_slack = [i for i, b in enumerate(buses) if b.bus_type != "SLACK"]
    pq_buses = [i for i, b in enumerate(buses) if b.bus_type == "PQ"]

    # B' (neglects resistance & shunt) for P-theta
    Bp_full = [[0.0] * n for _ in range(n)]
    for br in branches:
        inv_x = 1.0 / br.x_pu
        i, j = br.from_bus, br.to_bus
        Bp_full[i][i] += inv_x
        Bp_full[j][j] += inv_x
        Bp_full[i][j] -= inv_x
        Bp_full[j][i] -= inv_x
    Bp = [[Bp_full[r][c] for c in non_slack] for r in non_slack]

    # B'' (-Im(Ybus)) for Q-V
    Bpp = [[-B[r][c] for c in pq_buses] for r in pq_buses]

    V = [b.v_pu for b in buses]
    theta = [b.angle_rad for b in buses]
    P_spec = [b.p_gen_pu - b.p_load_pu for b in buses]
    Q_spec = [b.q_gen_pu - b.q_load_pu for b in buses]

    converged = False
    max_mismatch = float("inf")
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        # P-theta half-iteration
        P_calc = [0.0] * n
        for i in range(n):
            for j in range(n):
                ang = theta[i] - theta[j]
                P_calc[i] += V[i] * V[j] * (G[i][j] * math.cos(ang) + B[i][j] * math.sin(ang))
        dP_v = [(P_spec[i] - P_calc[i]) / V[i] for i in non_slack]
        dtheta = _solve_linear(Bp, dP_v)
        for idx, i in enumerate(non_slack):
            theta[i] += dtheta[idx]

        # Q-V half-iteration
        Q_calc = [0.0] * n
        for i in range(n):
            for j in range(n):
                ang = theta[i] - theta[j]
                Q_calc[i] += V[i] * V[j] * (G[i][j] * math.sin(ang) - B[i][j] * math.cos(ang))
        if pq_buses:
            dQ_v = [(Q_spec[i] - Q_calc[i]) / V[i] for i in pq_buses]
            dV = _solve_linear(Bpp, dQ_v)
            for idx, i in enumerate(pq_buses):
                V[i] += dV[idx]

        # Check full mismatch
        P_chk = [0.0] * n
        Q_chk = [0.0] * n
        for i in range(n):
            for j in range(n):
                ang = theta[i] - theta[j]
                P_chk[i] += V[i] * V[j] * (G[i][j] * math.cos(ang) + B[i][j] * math.sin(ang))
                Q_chk[i] += V[i] * V[j] * (G[i][j] * math.sin(ang) - B[i][j] * math.cos(ang))
        max_mismatch = max(
            [abs(P_spec[i] - P_chk[i]) for i in non_slack]
            + [abs(Q_spec[i] - Q_chk[i]) for i in pq_buses],
            default=0.0,
        )
        if max_mismatch < tol:
            converged = True
            break

    return {
        "converged": converged,
        "iterations": iters,
        "max_mismatch_pu": max_mismatch,
        "vm_pu": [round(v, 6) for v in V],
        "angles_deg": [round(math.degrees(a), 6) for a in theta],
    }


def simulate_frequency_response(
    delta_p_pu: float,
    inertia_h_s: float = 4.5,
    damping_d_pu: float = 1.0,
    droop_r: float = 0.05,
    governor_tau_s: float = 0.8,
    f_nominal_hz: float = 50.0,
    duration_s: float = 20.0,
    dt_s: float = 0.01,
) -> dict:
    """Single-area swing equation + first-order primary governor droop (RK4).

    2H * d(df_pu)/dt = delta_pm - delta_p_pu - D * df_pu
    tau_g * d(delta_pm)/dt = -(df_pu / R) - delta_pm

    delta_p_pu > 0 represents a sudden generation loss (or load step increase).
    """
    if inertia_h_s <= 0 or droop_r <= 0 or governor_tau_s <= 0 or dt_s <= 0:
        raise ValueError("Physical parameters must be strictly positive")

    df_pu = 0.0
    dpm = 0.0
    n_steps = int(round(duration_s / dt_s))

    min_f = f_nominal_hz
    t_nadir = 0.0
    max_abs_rocof = 0.0

    def derivs(f_val: float, pm_val: float) -> tuple[float, float]:
        ddf = (pm_val - delta_p_pu - damping_d_pu * f_val) / (2.0 * inertia_h_s)
        ddpm = (-(f_val / droop_r) - pm_val) / governor_tau_s
        return ddf, ddpm

    for step in range(n_steps + 1):
        t = step * dt_s
        f_hz = f_nominal_hz * (1.0 + df_pu)
        if f_hz < min_f:
            min_f = f_hz
            t_nadir = t
        ddf_now, _ = derivs(df_pu, dpm)
        rocof = abs(ddf_now * f_nominal_hz)
        if rocof > max_abs_rocof:
            max_abs_rocof = rocof

        k1_f, k1_p = derivs(df_pu, dpm)
        k2_f, k2_p = derivs(df_pu + 0.5 * dt_s * k1_f, dpm + 0.5 * dt_s * k1_p)
        k3_f, k3_p = derivs(df_pu + 0.5 * dt_s * k2_f, dpm + 0.5 * dt_s * k2_p)
        k4_f, k4_p = derivs(df_pu + dt_s * k3_f, dpm + dt_s * k3_p)
        df_pu += (dt_s / 6.0) * (k1_f + 2 * k2_f + 2 * k3_f + k4_f)
        dpm += (dt_s / 6.0) * (k1_p + 2 * k2_p + 2 * k3_p + k4_p)

    # Analytical steady-state frequency deviation: df_ss_pu = -delta_p / (D + 1/R)
    df_ss_analytical_hz = f_nominal_hz * (-delta_p_pu / (damping_d_pu + 1.0 / droop_r))
    f_final_hz = f_nominal_hz * (1.0 + df_pu)

    return {
        "f_nominal_hz": f_nominal_hz,
        "nadir_hz": round(min_f, 4),
        "t_nadir_s": round(t_nadir, 3),
        "max_rocof_hz_per_s": round(max_abs_rocof, 4),
        "final_hz": round(f_final_hz, 4),
        "analytical_steady_state_hz": round(f_nominal_hz + df_ss_analytical_hz, 4),
        "steady_state_error_hz": round(abs(f_final_hz - (f_nominal_hz + df_ss_analytical_hz)), 5),
    }


def ieee519_voltage_thd_limit_pct(bus_voltage_kv: float) -> float:
    """IEEE 519-2022 Table 1 voltage distortion THD limit by bus voltage at PCC."""
    if bus_voltage_kv <= 0:
        raise ValueError("bus_voltage_kv must be positive")
    if bus_voltage_kv <= 1.0:
        return 8.0
    if bus_voltage_kv <= 69.0:
        return 5.0
    if bus_voltage_kv <= 161.0:
        return 2.5
    return 1.5


def evaluate_ieee519_pcc_compliance(
    bus_voltage_kv: float,
    fundamental_rms: float,
    harmonics_rms: dict[int, float],
) -> dict:
    """Evaluate IEEE 519-2022 Table 1 voltage THD compliance for a specific PCC voltage level."""
    limit = ieee519_voltage_thd_limit_pct(bus_voltage_kv)
    res = compute_thd_ieee519(fundamental_rms, harmonics_rms, limit_pct=limit)
    return {
        "standard": "IEEE 519-2022 Table 1 (Voltage Distortion at PCC)",
        "bus_voltage_kv": bus_voltage_kv,
        **res,
    }
