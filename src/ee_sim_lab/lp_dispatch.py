"""Continuous Linear Programming (HiGHS) Optimal Battery Dispatch Engine (Directive 014 §16).

Solves the exact convex LP for 24h..8,784h chronological solar + battery dispatch under
time-of-use (TOU) electricity tariffs (e.g., Eskom Megaflex Peak / Standard / Off-Peak):

    min  sum_t (c_imp[t] * P_imp[t] - c_exp[t] * P_exp[t]) * dt
    s.t. P_imp[t] - P_exp[t] - P_ch[t] + P_dis[t] == load[t] - pv[t]
         E[t+1] - E[t] - eta_ch * P_ch[t] * dt + (1 / eta_dis) * P_dis[t] * dt == 0
         E_min <= E[t] <= E_max
         0 <= P_ch[t] <= P_max,  0 <= P_dis[t] <= P_max,  P_imp[t] >= 0,  P_exp[t] >= 0

Uses `scipy.optimize.linprog(method="highs")` with sparse CSC constraint matrices for O(T) speed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


@dataclass(frozen=True)
class LPDispatchConfig:
    cap_kwh: float = 10.0
    soc_min_frac: float = 0.10
    soc_max_frac: float = 0.95
    soc_init_frac: float = 0.50
    p_max_kw: float = 5.0
    eta_ch: float = 0.95
    eta_dis: float = 0.95
    dt_hours: float = 1.0
    export_tariff_zar_per_kwh: float = 0.85
    wear_cost_zar_per_kwh: float = 0.0
    grid_max_kw: float = 50.0
    terminal_soc_gte_init: bool = True


def eskom_tou_import_tariffs(n_hours: int) -> np.ndarray:
    """Standard Eskom Megaflex-style hourly TOU import rates (ZAR/kWh) for `n_hours`."""
    # Off-peak (22:00-06:00): R1.45, Standard: R2.40, Peak (07-10, 18-20): R5.80
    day_profile = np.array([
        1.45, 1.45, 1.45, 1.45, 1.45, 1.45,  # 00-05 off-peak
        2.40, 5.80, 5.80, 5.80,              # 06 std, 07-09 morning peak
        2.40, 2.40, 2.40, 2.40, 2.40, 2.40, 2.40, 2.40,  # 10-17 standard
        5.80, 5.80,                          # 18-19 evening peak
        2.40, 2.40,                          # 20-21 standard
        1.45, 1.45,                          # 22-23 off-peak
    ], dtype=float)
    reps = (n_hours + 23) // 24
    return np.tile(day_profile, reps)[:n_hours]


def solve_lp_optimal_dispatch(
    pv_kw: Sequence[float],
    load_kw: Sequence[float],
    import_tariff_zar: Sequence[float],
    cfg: LPDispatchConfig | None = None,
) -> dict[str, Any]:
    """Solve exact optimal battery dispatch via SciPy HiGHS LP."""
    cfg = cfg or LPDispatchConfig()
    pv = np.asarray(pv_kw, dtype=float)
    load = np.asarray(load_kw, dtype=float)
    c_imp = np.asarray(import_tariff_zar, dtype=float)
    T = len(pv)
    if not (len(load) == T and len(c_imp) == T and T >= 1):
        raise ValueError("pv_kw, load_kw, and import_tariff_zar must have equal length >= 1")

    dt = cfg.dt_hours
    e_min = cfg.cap_kwh * cfg.soc_min_frac
    e_max = cfg.cap_kwh * cfg.soc_max_frac
    e_init = cfg.cap_kwh * cfg.soc_init_frac

    # Decision vector x of length 5*T:
    # [0..T-1]: P_imp, [T..2T-1]: P_exp, [2T..3T-1]: P_ch, [3T..4T-1]: P_dis, [4T..5T-1]: E_end[t]
    c_exp = np.minimum(c_imp, cfg.export_tariff_zar_per_kwh)
    n_vars = 5 * T
    c = np.zeros(n_vars, dtype=float)
    c[0:T] = c_imp * dt
    c[T:2 * T] = -c_exp * dt
    # Throughput wear cost + tiny regularization (1e-6) prevents simultaneous charge+discharge
    c[2 * T:3 * T] = (cfg.wear_cost_zar_per_kwh + 1e-6) * dt
    c[3 * T:4 * T] = 1e-6 * dt

    # Equality constraints (2*T rows):
    # Row 0..T-1: Power balance: P_imp - P_exp - P_ch + P_dis == load - pv
    # Row T..2T-1: SOC dynamics: E[t] - E[t-1] - eta_ch*dt*P_ch + (dt/eta_dis)*P_dis == 0
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b_eq = np.zeros(2 * T, dtype=float)

    for t in range(T):
        # Power balance row t
        rows.extend([t, t, t, t])
        cols.extend([t, T + t, 2 * T + t, 3 * T + t])
        vals.extend([1.0, -1.0, -1.0, 1.0])
        b_eq[t] = load[t] - pv[t]

        # SOC dynamics row T + t
        r = T + t
        rows.extend([r, r, r])
        cols.extend([4 * T + t, 2 * T + t, 3 * T + t])
        vals.extend([1.0, -cfg.eta_ch * dt, dt / cfg.eta_dis])
        if t == 0:
            b_eq[r] = e_init
        else:
            rows.append(r)
            cols.append(4 * T + (t - 1))
            vals.append(-1.0)
            b_eq[r] = 0.0

    A_eq = sparse.csc_matrix((vals, (rows, cols)), shape=(2 * T, n_vars))

    bounds: list[tuple[float | None, float | None]] = (
        [(0.0, cfg.grid_max_kw)] * T      # P_imp
        + [(0.0, cfg.grid_max_kw)] * T    # P_exp
        + [(0.0, cfg.p_max_kw)] * T       # P_ch
        + [(0.0, cfg.p_max_kw)] * T       # P_dis
        + [(e_min, e_max)] * T            # E[t]
    )
    if cfg.terminal_soc_gte_init:
        bounds[5 * T - 1] = (e_init, e_max)

    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"HiGHS LP dispatch failed: {res.message}")

    x = res.x
    p_imp = x[0:T]
    p_exp = x[T:2 * T]
    p_ch = x[2 * T:3 * T]
    p_dis = x[3 * T:4 * T]
    soc = x[4 * T:5 * T]

    # Exact conservation & physical simultaneous charge/discharge audit
    max_power_err = float(np.max(np.abs((p_imp - p_exp - p_ch + p_dis) - (load - pv))))
    max_simul_ch_dis = float(np.max(np.minimum(p_ch, p_dis)))
    net_bill = float(np.sum((c_imp * p_imp - c_exp * p_exp) * dt))
    wear_cost_total = float(np.sum(p_ch) * dt * cfg.wear_cost_zar_per_kwh)

    return {
        "status": "optimal",
        "solver": "scipy.optimize.linprog (HiGHS)",
        "hours": T,
        "net_bill_zar": round(net_bill, 2),
        "wear_cost_zar": round(wear_cost_total, 2),
        "total_lifecycle_cost_zar": round(net_bill + wear_cost_total, 2),
        "total_import_kwh": round(float(np.sum(p_imp) * dt), 2),
        "total_export_kwh": round(float(np.sum(p_exp) * dt), 2),
        "total_charge_kwh": round(float(np.sum(p_ch) * dt), 2),
        "total_discharge_kwh": round(float(np.sum(p_dis) * dt), 2),
        "final_soc_kwh": round(float(soc[-1]), 4),
        "max_power_balance_err_kw": max_power_err,
        "max_simultaneous_ch_dis_kw": max_simul_ch_dis,
        "soc_trace_kwh": soc.tolist() if T <= 168 else None,
        "p_ch_trace_kw": p_ch.tolist() if T <= 168 else None,
        "p_dis_trace_kw": p_dis.tolist() if T <= 168 else None,
    }


def solve_rolling_horizon_mpc(
    pv_kw: Sequence[float],
    load_kw: Sequence[float],
    import_tariff_zar: Sequence[float],
    cfg: LPDispatchConfig | None = None,
    *,
    horizon_hours: int = 24,
    step_hours: int = 6,
    forecast_mode: str = "persistence_24h",
) -> dict[str, Any]:
    """Chronological Rolling-Horizon Model Predictive Control (MPC) without future leakage.

    At each decision block `t0`, builds a strictly causal forecast for `[t0, t0 + H)`:
    - `persistence_24h`: predicts PV[t] = PV[t - 24] (prior day's actuals; zero future leakage).
    - `perfect`: exact future PV/load within horizon H (isolates horizon truncation vs forecast error).

    Solves the HiGHS LP over `[t0, t0 + H)` using forecasted PV/load, then applies the planned
    battery charge/discharge commands to the *actual* realized PV/load over `[t0, t0 + step_hours)`
    with hard physical SOC clamping and exact grid import/export settlement.
    """
    cfg = cfg or LPDispatchConfig()
    pv_act = np.asarray(pv_kw, dtype=float)
    ld_act = np.asarray(load_kw, dtype=float)
    c_imp = np.asarray(import_tariff_zar, dtype=float)
    T = len(pv_act)
    dt = cfg.dt_hours
    e_min = cfg.cap_kwh * cfg.soc_min_frac
    e_max = cfg.cap_kwh * cfg.soc_max_frac
    soc = cfg.cap_kwh * cfg.soc_init_frac

    tot_imp = tot_exp = tot_ch = tot_dis = net_bill = 0.0
    max_simul = 0.0
    fc_errs: list[float] = []

    for t0 in range(0, T, step_hours):
        h_end = min(T, t0 + horizon_hours)
        h_len = h_end - t0

        # CRIT-04 FIX: All forecast lookups MUST strictly reference indices < t0 (never future!)
        def _causal_same_hour_idx(t_fut: int, n_days: int = 1) -> list[int]:
            # Shift backward in multiples of 24h until strictly < t0
            steps_back = ((t_fut - t0) // 24) + 1
            first_past = t_fut - 24 * steps_back
            return [first_past - 24 * d for d in range(n_days) if first_past - 24 * d >= 0]

        if forecast_mode == "persistence_24h":
            pv_fc = np.array(
                [float(pv_act[idx[0]]) if (idx := _causal_same_hour_idx(t, 1)) else 0.0 for t in range(t0, h_end)],
                dtype=float,
            )
            ld_fc = np.array(
                [float(ld_act[idx[0]]) if (idx := _causal_same_hour_idx(t, 1)) else (float(ld_act[t0 - 1]) if t0 > 0 else 1.0) for t in range(t0, h_end)],
                dtype=float,
            )
        elif forecast_mode == "ma_7d":
            pv_fc = np.array(
                [float(np.mean(pv_act[idx])) if (idx := _causal_same_hour_idx(t, 7)) else 0.0 for t in range(t0, h_end)],
                dtype=float,
            )
            ld_fc = np.array(
                [float(ld_act[idx[0]]) if (idx := _causal_same_hour_idx(t, 1)) else (float(ld_act[t0 - 1]) if t0 > 0 else 1.0) for t in range(t0, h_end)],
                dtype=float,
            )
        elif forecast_mode == "perfect":
            pv_fc = pv_act[t0:h_end]
            ld_fc = ld_act[t0:h_end]
        else:
            raise ValueError(f"Unsupported forecast_mode: {forecast_mode}")

        sub_cfg = LPDispatchConfig(
            cap_kwh=cfg.cap_kwh,
            soc_min_frac=cfg.soc_min_frac,
            soc_max_frac=cfg.soc_max_frac,
            soc_init_frac=soc / cfg.cap_kwh,
            p_max_kw=cfg.p_max_kw,
            eta_ch=cfg.eta_ch,
            eta_dis=cfg.eta_dis,
            dt_hours=cfg.dt_hours,
            export_tariff_zar_per_kwh=cfg.export_tariff_zar_per_kwh,
            wear_cost_zar_per_kwh=cfg.wear_cost_zar_per_kwh,
            grid_max_kw=cfg.grid_max_kw,
            terminal_soc_gte_init=False,
        )
        plan = solve_lp_optimal_dispatch(pv_fc, ld_fc, c_imp[t0:h_end], sub_cfg)
        p_ch_plan = plan["p_ch_trace_kw"]
        p_dis_plan = plan["p_dis_trace_kw"]

        exec_steps = min(step_hours, h_len)
        for k in range(exec_steps):
            t = t0 + k
            fc_errs.append(float(pv_fc[k] - pv_act[t]))
            p_ch_cmd = float(p_ch_plan[k])
            p_dis_cmd = float(p_dis_plan[k])
            # Enforce physical SOC bounds on realized step
            p_ch = min(p_ch_cmd, cfg.p_max_kw, max(0.0, (e_max - soc) / (cfg.eta_ch * dt)))
            p_dis = min(p_dis_cmd, cfg.p_max_kw, max(0.0, (soc - e_min) * cfg.eta_dis / dt))
            max_simul = max(max_simul, min(p_ch, p_dis))
            soc += (p_ch * cfg.eta_ch - p_dis / cfg.eta_dis) * dt
            # Realized grid balance: P_imp - P_exp = load_act - pv_act + p_ch - p_dis
            grid_net = float(ld_act[t] - pv_act[t] + p_ch - p_dis)
            p_imp = max(0.0, grid_net)
            p_exp = max(0.0, -grid_net)
            tot_imp += p_imp * dt
            tot_exp += p_exp * dt
            tot_ch += p_ch * dt
            tot_dis += p_dis * dt
            net_bill += (c_imp[t] * p_imp - cfg.export_tariff_zar_per_kwh * p_exp) * dt

    wear_cost_total = tot_ch * cfg.wear_cost_zar_per_kwh
    errs_arr = np.asarray(fc_errs, dtype=float)
    return {
        "status": "mpc_realized",
        "forecast_mode": forecast_mode,
        "horizon_hours": horizon_hours,
        "step_hours": step_hours,
        "hours": T,
        "net_bill_zar": round(net_bill, 2),
        "wear_cost_zar": round(wear_cost_total, 2),
        "total_lifecycle_cost_zar": round(net_bill + wear_cost_total, 2),
        "total_import_kwh": round(tot_imp, 2),
        "total_export_kwh": round(tot_exp, 2),
        "total_charge_kwh": round(tot_ch, 2),
        "total_discharge_kwh": round(tot_dis, 2),
        "final_soc_kwh": round(soc, 4),
        "max_simultaneous_ch_dis_kw": max_simul,
        "pv_forecast_mae_kw": round(float(np.mean(np.abs(errs_arr))), 4),
        "pv_forecast_rmse_kw": round(float(np.sqrt(np.mean(errs_arr ** 2))), 4),
    }


def solve_heuristic_self_consumption_dispatch(
    pv_kw: Sequence[float],
    load_kw: Sequence[float],
    import_tariff_zar: Sequence[float],
    cfg: LPDispatchConfig | None = None,
) -> dict[str, Any]:
    """Baseline greedy self-consumption heuristic (no TOU tariff lookahead)."""
    cfg = cfg or LPDispatchConfig()
    dt = cfg.dt_hours
    e_min = cfg.cap_kwh * cfg.soc_min_frac
    e_max = cfg.cap_kwh * cfg.soc_max_frac
    soc = cfg.cap_kwh * cfg.soc_init_frac

    tot_imp = 0.0
    tot_exp = 0.0
    tot_ch = 0.0
    tot_dis = 0.0
    net_bill = 0.0

    for pv, ld, rate in zip(pv_kw, load_kw, import_tariff_zar):
        net = pv - ld
        if net >= 0:
            max_ch_kw = min(cfg.p_max_kw, (e_max - soc) / (cfg.eta_ch * dt))
            p_ch = min(net, max(0.0, max_ch_kw))
            p_exp = net - p_ch
            soc += p_ch * cfg.eta_ch * dt
            tot_ch += p_ch * dt
            tot_exp += p_exp * dt
            net_bill -= p_exp * cfg.export_tariff_zar_per_kwh * dt
        else:
            deficit = -net
            max_dis_kw = min(cfg.p_max_kw, (soc - e_min) * cfg.eta_dis / dt)
            p_dis = min(deficit, max(0.0, max_dis_kw))
            p_imp = deficit - p_dis
            soc -= (p_dis / cfg.eta_dis) * dt
            tot_dis += p_dis * dt
            tot_imp += p_imp * dt
            net_bill += p_imp * rate * dt

    return {
        "status": "heuristic",
        "solver": "greedy_self_consumption",
        "hours": len(pv_kw),
        "net_bill_zar": round(net_bill, 2),
        "total_import_kwh": round(tot_imp, 2),
        "total_export_kwh": round(tot_exp, 2),
        "total_charge_kwh": round(tot_ch, 2),
        "total_discharge_kwh": round(tot_dis, 2),
        "final_soc_kwh": round(soc, 4),
    }


def solve_milp_optimal_dispatch(
    pv_kw: Sequence[float],
    load_kw: Sequence[float],
    import_tariff_zar: Sequence[float],
    cfg: LPDispatchConfig | None = None,
) -> dict[str, Any]:
    """Mixed-Integer Linear Program (HiGHS MILP) enforcing strict non-simultaneous charge/discharge.

    Required under adverse negative electricity tariffs (c_imp[t] < 0) where an unguarded LP
    exploits battery round-trip losses (1 - eta_ch*eta_dis) by charging and discharging
    simultaneously to burn energy and collect negative-price payments!
    Adds binary variables z[t] in {0, 1}: P_ch[t] <= P_max * z[t], P_dis[t] <= P_max * (1 - z[t]).
    """
    from scipy.optimize import Bounds, LinearConstraint, milp

    cfg = cfg or LPDispatchConfig()
    pv = np.asarray(pv_kw, dtype=float)
    load = np.asarray(load_kw, dtype=float)
    c_imp = np.asarray(import_tariff_zar, dtype=float)
    T = len(pv)
    dt = cfg.dt_hours
    e_min = cfg.cap_kwh * cfg.soc_min_frac
    e_max = cfg.cap_kwh * cfg.soc_max_frac
    e_init = cfg.cap_kwh * cfg.soc_init_frac

    # Decision vector x of length 6*T:
    # [0..T-1]: P_imp, [T..2T-1]: P_exp, [2T..3T-1]: P_ch, [3T..4T-1]: P_dis, [4T..5T-1]: E[t], [5T..6T-1]: z[t] (binary)
    c_exp = np.minimum(c_imp, cfg.export_tariff_zar_per_kwh)
    n_vars = 6 * T
    c = np.zeros(n_vars, dtype=float)
    c[0:T] = c_imp * dt
    c[T:2 * T] = -c_exp * dt
    c[2 * T:3 * T] = (cfg.wear_cost_zar_per_kwh + 1e-6) * dt
    c[3 * T:4 * T] = 1e-6 * dt

    integrality = np.zeros(n_vars, dtype=int)
    integrality[5 * T:6 * T] = 1  # binary z[t]

    lb = np.concatenate([
        np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T),
        np.full(T, e_min), np.zeros(T),
    ])
    ub = np.concatenate([
        np.full(T, cfg.grid_max_kw), np.full(T, cfg.grid_max_kw), np.full(T, cfg.p_max_kw), np.full(T, cfg.p_max_kw),
        np.full(T, e_max), np.ones(T),
    ])
    if cfg.terminal_soc_gte_init:
        lb[5 * T - 1] = e_init

    # 2*T equality rows + 2*T inequality rows (P_ch - P_max*z <= 0; P_dis + P_max*z <= P_max)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    c_lb = np.zeros(4 * T, dtype=float)
    c_ub = np.zeros(4 * T, dtype=float)

    for t in range(T):
        # Power balance == load - pv
        rows.extend([t, t, t, t])
        cols.extend([t, T + t, 2 * T + t, 3 * T + t])
        vals.extend([1.0, -1.0, -1.0, 1.0])
        c_lb[t] = c_ub[t] = load[t] - pv[t]

        # SOC dynamics == e_init (t=0) or 0
        r = T + t
        rows.extend([r, r, r])
        cols.extend([4 * T + t, 2 * T + t, 3 * T + t])
        vals.extend([1.0, -cfg.eta_ch * dt, dt / cfg.eta_dis])
        if t == 0:
            c_lb[r] = c_ub[r] = e_init
        else:
            rows.append(r)
            cols.append(4 * T + (t - 1))
            vals.append(-1.0)
            c_lb[r] = c_ub[r] = 0.0

        # P_ch[t] - P_max * z[t] <= 0
        r_ch = 2 * T + t
        rows.extend([r_ch, r_ch])
        cols.extend([2 * T + t, 5 * T + t])
        vals.extend([1.0, -cfg.p_max_kw])
        c_lb[r_ch] = -np.inf
        c_ub[r_ch] = 0.0

        # P_dis[t] + P_max * z[t] <= P_max
        r_dis = 3 * T + t
        rows.extend([r_dis, r_dis])
        cols.extend([3 * T + t, 5 * T + t])
        vals.extend([1.0, cfg.p_max_kw])
        c_lb[r_dis] = -np.inf
        c_ub[r_dis] = cfg.p_max_kw

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(4 * T, n_vars))
    res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, c_lb, c_ub))
    if not res.success:
        raise RuntimeError(f"HiGHS MILP dispatch failed: {res.message}")

    x = res.x
    p_imp, p_exp, p_ch, p_dis, soc = x[0:T], x[T:2 * T], x[2 * T:3 * T], x[3 * T:4 * T], x[4 * T:5 * T]
    max_power_err = float(np.max(np.abs((p_imp - p_exp - p_ch + p_dis) - (load - pv))))
    max_simul = float(np.max(np.minimum(p_ch, p_dis)))
    net_bill = float(np.sum((c_imp * p_imp - c_exp * p_exp) * dt))
    wear_cost = float(np.sum(p_ch) * dt * cfg.wear_cost_zar_per_kwh)
    return {
        "status": "optimal_milp",
        "solver": "scipy.optimize.milp (HiGHS)",
        "hours": T,
        "net_bill_zar": round(net_bill, 2),
        "wear_cost_zar": round(wear_cost, 2),
        "total_lifecycle_cost_zar": round(net_bill + wear_cost, 2),
        "total_charge_kwh": round(float(np.sum(p_ch) * dt), 2),
        "total_discharge_kwh": round(float(np.sum(p_dis) * dt), 2),
        "final_soc_kwh": round(float(soc[-1]), 4),
        "max_power_balance_err_kw": max_power_err,
        "max_simultaneous_ch_dis_kw": max_simul,
    }
