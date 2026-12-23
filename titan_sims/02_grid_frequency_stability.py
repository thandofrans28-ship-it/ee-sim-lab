"""
02_grid_frequency_stability.py
50 Hz South African Grid Swing-Equation Frequency Stability with BESS PFR.

Simulates a sudden 900 MW synchronous generator contingency (e.g., Medupi/Kusile unit trip)
on a 30,000 MW 50 Hz synchronous grid. Compares thermal governor-only response against
thermal + 300 MW fast-acting BESS Primary Frequency Response (PFR).
Verifies initial RoCoF and steady-state frequency deviation against exact closed-form theory.
"""

from __future__ import annotations

import math
from typing import Any


def _integrate_swing(
    cfg: dict[str, float],
    enable_bess: bool,
) -> dict[str, Any]:
    f0 = cfg["f0_hz"]
    s_base = cfg["s_base_mw"]
    h_sys = cfg["h_inertia_s"]
    d_load = cfg["d_load_pu"]
    p_trip = cfg["p_trip_mw"]
    r_gov = cfg["r_gov_pu"]
    t_gov = cfg["t_gov_s"]
    r_bess = cfg["r_bess_pu"]
    t_bess = cfg["t_bess_s"]
    p_bess_max = cfg["p_bess_max_mw"] if enable_bess else 0.0
    db_bess = cfg["bess_deadband_hz"]
    dt = cfg["dt_s"]
    t_end = cfg["t_end_s"]

    # State: [df_hz, p_gov_mw, p_bess_mw]
    df = 0.0
    p_gov = 0.0
    p_bess = 0.0

    def deriv(state: tuple[float, float, float]) -> tuple[float, float, float]:
        df_s, pg_s, pb_s = state
        # Load damping power in MW: D * S_base * (df / f0)
        p_damp = d_load * s_base * (df_s / f0)
        # Swing equation: (2*H*S_base / f0) * d(df)/dt = p_gov + p_bess - p_trip - p_damp
        ddf_dt = (pg_s + pb_s - p_trip - p_damp) * f0 / (2.0 * h_sys * s_base)
        # Governor target (MW)
        pg_target = -(s_base / r_gov) * (df_s / f0)
        dpg_dt = (pg_target - pg_s) / t_gov
        # BESS PFR target (MW) with deadband and saturation
        if enable_bess and abs(df_s) > db_bess:
            eff_df = math.copysign(abs(df_s) - db_bess, df_s)
            pb_raw = -(s_base / r_bess) * (eff_df / f0)
            pb_target = max(-p_bess_max, min(p_bess_max, pb_raw))
        else:
            pb_target = 0.0
        dpb_dt = (pb_target - pb_s) / t_bess
        return ddf_dt, dpg_dt, dpb_dt

    n_steps = int(round(t_end / dt))
    t_arr: list[float] = []
    f_arr: list[float] = []
    rocof_arr: list[float] = []
    pbess_arr: list[float] = []

    min_f = f0
    t_nadir = 0.0
    rocof_initial = deriv((0.0, 0.0, 0.0))[0]

    stride = max(1, n_steps // 200)
    for k in range(n_steps + 1):
        t = k * dt
        f_now = f0 + df
        rocof_now = deriv((df, p_gov, p_bess))[0]
        if f_now < min_f:
            min_f = f_now
            t_nadir = t

        if k % stride == 0:
            t_arr.append(round(t, 2))
            f_arr.append(round(f_now, 4))
            rocof_arr.append(round(rocof_now, 4))
            pbess_arr.append(round(p_bess, 2))

        if k == n_steps:
            break

        # RK4 step
        s0 = (df, p_gov, p_bess)
        k1 = deriv(s0)
        k2 = deriv((s0[0] + 0.5 * dt * k1[0], s0[1] + 0.5 * dt * k1[1], s0[2] + 0.5 * dt * k1[2]))
        k3 = deriv((s0[0] + 0.5 * dt * k2[0], s0[1] + 0.5 * dt * k2[1], s0[2] + 0.5 * dt * k2[2]))
        k4 = deriv((s0[0] + dt * k3[0], s0[1] + dt * k3[1], s0[2] + dt * k3[2]))

        df += (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        p_gov += (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        p_bess += (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])

    f_final = f0 + df
    # Settling time (last time frequency is outside +/- 0.02 Hz of final steady value)
    t_settle = t_arr[-1]
    for idx in range(len(f_arr) - 1, -1, -1):
        if abs(f_arr[idx] - f_final) > 0.02:
            t_settle = t_arr[min(idx + 1, len(t_arr) - 1)]
            break

    return {
        "nadir_hz": round(min_f, 4),
        "t_nadir_s": round(t_nadir, 2),
        "initial_rocof_hz_s": round(rocof_initial, 5),
        "steady_state_hz": round(f_final, 4),
        "settling_time_s": round(t_settle, 2),
        "max_bess_mw": round(max(pbess_arr), 2),
        "series": {
            "t_s": t_arr,
            "f_hz": f_arr,
            "rocof_hz_s": rocof_arr,
            "p_bess_mw": pbess_arr,
        },
    }


def run_simulation(params: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg: dict[str, float] = {
        "f0_hz": 50.0,
        "s_base_mw": 30000.0,
        "h_inertia_s": 4.2,
        "d_load_pu": 1.5,
        "p_trip_mw": 900.0,
        "r_gov_pu": 0.05,
        "t_gov_s": 5.0,
        "r_bess_pu": 0.01,
        "t_bess_s": 0.15,
        "p_bess_max_mw": 300.0,
        "bess_deadband_hz": 0.015,
        "dt_s": 0.01,
        "t_end_s": 40.0,
    }
    if params:
        cfg.update(params)

    no_bess = _integrate_swing(cfg, enable_bess=False)
    with_bess = _integrate_swing(cfg, enable_bess=True)

    # Exact closed-form analytical checks
    theoretical_rocof = -cfg["p_trip_mw"] * cfg["f0_hz"] / (2.0 * cfg["h_inertia_s"] * cfg["s_base_mw"])
    # Thermal-only exact steady-state frequency: df_ss = -p_trip / ((S_base/f0) * (D + 1/R_gov))
    theoretical_df_ss_no_bess = -cfg["p_trip_mw"] / (
        (cfg["s_base_mw"] / cfg["f0_hz"]) * (cfg["d_load_pu"] + 1.0 / cfg["r_gov_pu"])
    )
    theoretical_f_ss_no_bess = cfg["f0_hz"] + theoretical_df_ss_no_bess

    rocof_err = abs(no_bess["initial_rocof_hz_s"] - theoretical_rocof)
    ss_err = abs(no_bess["steady_state_hz"] - theoretical_f_ss_no_bess)

    checks = {
        "initial_rocof_matches_swing_theory": rocof_err < 1e-4,
        "steady_state_freq_matches_droop_theory": ss_err < 1e-3,
        "bess_improves_frequency_nadir": with_bess["nadir_hz"] > no_bess["nadir_hz"],
        "sa_grid_code_ufls_margin_preserved": with_bess["nadir_hz"] > 49.2,
        "rocof_within_sa_limit": abs(with_bess["initial_rocof_hz_s"]) < 0.5,
    }

    return {
        "id": "02_grid_frequency_stability",
        "title": "50 Hz SA Grid Swing-Equation Frequency Stability & BESS PFR",
        "domain": "Power System Stability",
        "standard": "NERSA South African Grid Code / ENTSO-E",
        "summary": (
            f"Under a 900 MW unit trip, 300 MW BESS PFR lifts frequency nadir from "
            f"{no_bess['nadir_hz']} Hz to {with_bess['nadir_hz']} Hz "
            f"(initial RoCoF {with_bess['initial_rocof_hz_s']} Hz/s, safely above 49.2 Hz UFLS)."
        ),
        "parameters": cfg,
        "equations": [
            "(2*H*S_base / f0) * df/dt = P_gov + P_BESS - P_trip - D*S_base*(f - f0)/f0",
            "RoCoF(0+) = -P_trip * f0 / (2 * H * S_base)",
            "df_ss (thermal only) = -P_trip / ((S_base / f0) * (D + 1 / R_gov))",
        ],
        "assumptions": [
            "Single-bus center-of-inertia (COI) 50 Hz synchronous grid model (30 GW base, H = 4.2 s).",
            "First-order steam turbine governor lag (T_gov = 5.0 s, 5% droop) and 150 ms BESS PFR.",
            "RK4 fixed-step numerical integration at dt = 10 ms over 40 seconds.",
        ],
        "metrics": {
            "nadir_no_bess_hz": no_bess["nadir_hz"],
            "nadir_with_bess_hz": with_bess["nadir_hz"],
            "nadir_improvement_mhz": round((with_bess["nadir_hz"] - no_bess["nadir_hz"]) * 1000.0, 1),
            "initial_rocof_hz_s": with_bess["initial_rocof_hz_s"],
            "theoretical_rocof_hz_s": round(theoretical_rocof, 5),
            "steady_state_no_bess_hz": no_bess["steady_state_hz"],
            "theoretical_ss_no_bess_hz": round(theoretical_f_ss_no_bess, 4),
            "steady_state_with_bess_hz": with_bess["steady_state_hz"],
            "settling_time_with_bess_s": with_bess["settling_time_s"],
        },
        "series": {
            "x_label": "Time after contingency (s)",
            "y_label": "Grid Frequency (Hz)",
            "x": with_bess["series"]["t_s"],
            "traces": [
                {"name": "Thermal Only (Hz)", "y": no_bess["series"]["f_hz"], "color": "#ef4444"},
                {"name": "Thermal + 300 MW BESS PFR (Hz)", "y": with_bess["series"]["f_hz"], "color": "#10b981"},
            ],
        },
        "verification": {
            "passed": all(checks.values()),
            "checks": checks,
        },
    }


if __name__ == "__main__":
    res = run_simulation()
    print(f"[{res['id']}] PASS={res['verification']['passed']} | {res['summary']}")
