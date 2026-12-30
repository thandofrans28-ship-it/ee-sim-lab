"""HiGHS LP, MILP, Rolling-Horizon MPC & Two-Stage Stochastic Battery Dispatch Engine.

Directive 014 §16 & Directive 016 §VII — Energy Optimisation Grand Challenge:
1. Exact convex LP (`solve_lp_optimal_dispatch`) with explicit PV curtailment slack
   (`0 <= P_curt[t] <= pv[t]`), optional peak demand charge (`demand_charge_zar_per_kw`),
   export capacity cap (`export_limit_kw`), and symmetric throughput wear pricing.
2. Exact Mixed-Integer LP (`solve_milp_optimal_dispatch`) enforcing binary charge/discharge
   mutual exclusivity (`z[t] in {0, 1}`) under adverse negative tariffs (`c_imp[t] < 0`).
3. Strictly causal Receding-Horizon MPC (`solve_rolling_horizon_mpc`) accepting built-in or
   arbitrary custom causal forecasts (`forecast_mode="custom"`) with automatic MILP guard
   under negative prices and unified export/curtailment settlement.
4. Two-Stage Scenario-Based Stochastic & Robust MPC (`solve_stochastic_scenario_mpc`)
   optimising a shared first-stage dispatch against P10/P50/P90 conformal scenarios with
   second-stage recourse over the remaining horizon.
5. Greedy Self-Consumption & Rule-Based TOU baselines under identical lifecycle accounting.

Equations (at each step t = 0..T-1, step dt):
    P_imp[t] - P_exp[t] - P_ch[t] + P_dis[t] - P_curt[t] == load[t] - pv[t]
    E[t] - E[t-1] - eta_ch * dt * P_ch[t] + (dt / eta_dis) * P_dis[t] == 0
    E_min <= E[t] <= E_max,   0 <= P_curt[t] <= pv[t]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

try:
    from scipy import sparse
    from scipy.optimize import Bounds, LinearConstraint, linprog, milp
except ImportError:  # pragma: no cover - optional for pure-NumPy greedy/TOU/tariff usage
    sparse = None  # type: ignore[assignment]
    Bounds = LinearConstraint = linprog = milp = None  # type: ignore[assignment]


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
    wear_mode: str = "symmetric"  # "symmetric" (0.5*ch + 0.5*dis) | "charge_only"
    grid_max_kw: float = 50.0
    export_limit_kw: float | None = None
    demand_charge_zar_per_kw: float = 0.0
    allow_pv_curtailment: bool = True
    terminal_soc_gte_init: bool = True

    def __post_init__(self) -> None:
        numerics = {
            "cap_kwh": self.cap_kwh,
            "soc_min_frac": self.soc_min_frac,
            "soc_max_frac": self.soc_max_frac,
            "soc_init_frac": self.soc_init_frac,
            "p_max_kw": self.p_max_kw,
            "eta_ch": self.eta_ch,
            "eta_dis": self.eta_dis,
            "dt_hours": self.dt_hours,
            "export_tariff_zar_per_kwh": self.export_tariff_zar_per_kwh,
            "wear_cost_zar_per_kwh": self.wear_cost_zar_per_kwh,
            "grid_max_kw": self.grid_max_kw,
            "demand_charge_zar_per_kw": self.demand_charge_zar_per_kw,
        }
        for name, val in numerics.items():
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}")
        if self.cap_kwh <= 0.0:
            raise ValueError("cap_kwh must be > 0")
        if not (0.0 < self.eta_ch <= 1.0 and 0.0 < self.eta_dis <= 1.0):
            raise ValueError("eta_ch and eta_dis must lie in (0, 1]")
        if not (0.0 <= self.soc_min_frac <= self.soc_max_frac <= 1.0):
            raise ValueError("0 <= soc_min_frac <= soc_max_frac <= 1 required")
        if not (self.soc_min_frac - 1e-12 <= self.soc_init_frac <= self.soc_max_frac + 1e-12):
            raise ValueError("soc_init_frac must lie within [soc_min_frac, soc_max_frac]")
        if self.p_max_kw < 0.0 or self.grid_max_kw < 0.0:
            raise ValueError("p_max_kw and grid_max_kw must be >= 0")
        if self.dt_hours <= 0.0:
            raise ValueError("dt_hours must be > 0")
        if self.wear_cost_zar_per_kwh < 0.0 or self.demand_charge_zar_per_kw < 0.0:
            raise ValueError("wear_cost_zar_per_kwh and demand_charge_zar_per_kw must be >= 0")
        if self.wear_mode not in ("symmetric", "charge_only"):
            raise ValueError("wear_mode must be 'symmetric' or 'charge_only'")
        if self.export_limit_kw is not None:
            if not math.isfinite(self.export_limit_kw) or self.export_limit_kw < 0.0:
                raise ValueError("export_limit_kw must be finite and >= 0")

    def effective_export_cap_kw(self) -> float:
        if self.export_limit_kw is None:
            return self.grid_max_kw
        return min(self.grid_max_kw, self.export_limit_kw)

    def wear_weights(self) -> tuple[float, float]:
        """Return (w_ch, w_dis) ZAR/kWh throughput weights."""
        if self.wear_mode == "charge_only":
            return (self.wear_cost_zar_per_kwh, 0.0)
        half = 0.5 * self.wear_cost_zar_per_kwh
        return (half, half)


def _validate_series(
    pv_kw: Sequence[float],
    load_kw: Sequence[float],
    import_tariff_zar: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pv = np.asarray(pv_kw, dtype=float)
    load = np.asarray(load_kw, dtype=float)
    c_imp = np.asarray(import_tariff_zar, dtype=float)
    T = len(pv)
    if pv.ndim != 1 or load.ndim != 1 or c_imp.ndim != 1:
        raise ValueError("pv_kw, load_kw, and import_tariff_zar must be 1D sequences")
    if not (len(load) == T and len(c_imp) == T and T >= 1):
        raise ValueError("pv_kw, load_kw, and import_tariff_zar must have equal length >= 1")
    if not (np.all(np.isfinite(pv)) and np.all(np.isfinite(load)) and np.all(np.isfinite(c_imp))):
        raise ValueError("pv_kw, load_kw, and import_tariff_zar must contain only finite values")
    if np.any(pv < -1e-12) or np.any(load < -1e-12):
        raise ValueError("pv_kw and load_kw must be non-negative")
    return np.maximum(0.0, pv), np.maximum(0.0, load), c_imp


def _clean_zero(val: float) -> float:
    return 0.0 if abs(val) < 1e-15 else float(val)


def eskom_tou_import_tariffs(n_hours: int) -> np.ndarray:
    """Simplified weekday-only Eskom-style TOU hourly import rates (ZAR/kWh) for `n_hours`.

    Off-peak (22:00-06:00): R1.45, Standard: R2.40, Peak (07-09, 18-19): R5.80.
    Use `eskom_seasonal_megaflex_tariffs` for High/Low-Demand season & weekend differentiation.
    """
    day_profile = np.array([
        1.45, 1.45, 1.45, 1.45, 1.45, 1.45,              # 00-05 off-peak
        2.40, 5.80, 5.80, 5.80,                          # 06 std, 07-09 morning peak
        2.40, 2.40, 2.40, 2.40, 2.40, 2.40, 2.40, 2.40,  # 10-17 standard
        5.80, 5.80,                                      # 18-19 evening peak
        2.40, 2.40,                                      # 20-21 standard
        1.45, 1.45,                                      # 22-23 off-peak
    ], dtype=float)
    reps = (n_hours + 23) // 24
    return np.tile(day_profile, reps)[:n_hours]


def eskom_seasonal_megaflex_tariffs(
    n_hours: int,
    *,
    start_day_of_year: int = 0,
    start_day_of_week: int = 0,
) -> np.ndarray:
    """Seasonal & weekend-aware Eskom Megaflex-style hourly TOU schedule (ZAR/kWh).

    - High-Demand Season (winter: Jun–Aug, day-of-year 151..242):
      Peak R7.10, Standard R2.55, Off-Peak R1.45.
    - Low-Demand Season (summer: Sep–May):
      Peak R2.75, Standard R1.95, Off-Peak R1.25.
    - Saturday: Standard (07-11, 18-19), Off-Peak otherwise.
    - Sunday: Off-Peak all 24 hours.
    """
    out = np.zeros(n_hours, dtype=float)
    for t in range(n_hours):
        day = t // 24
        hr = t % 24
        doy = (start_day_of_year + day) % 365
        dow = (start_day_of_week + day) % 7  # 0=Mon..5=Sat, 6=Sun
        is_winter = 151 <= doy <= 242
        r_peak = 7.10 if is_winter else 2.75
        r_std = 2.55 if is_winter else 1.95
        r_off = 1.45 if is_winter else 1.25
        if dow == 6:  # Sunday: all off-peak
            out[t] = r_off
        elif dow == 5:  # Saturday: standard 07-11 & 18-19, else off-peak
            out[t] = r_std if (7 <= hr <= 11 or 18 <= hr <= 19) else r_off
        else:  # Weekday
            if hr in (7, 8, 9, 18, 19):
                out[t] = r_peak
            elif hr in (0, 1, 2, 3, 4, 5, 22, 23):
                out[t] = r_off
            else:
                out[t] = r_std
    return out


def _soc_dynamics_max_err(
    soc: np.ndarray,
    p_ch: np.ndarray,
    p_dis: np.ndarray,
    e_init: float,
    cfg: LPDispatchConfig,
) -> float:
    dt = cfg.dt_hours
    prev = np.concatenate(([e_init], soc[:-1]))
    residual = soc - prev - cfg.eta_ch * dt * p_ch + (dt / cfg.eta_dis) * p_dis
    return _clean_zero(float(np.max(np.abs(residual))))


def solve_lp_optimal_dispatch(
    pv_kw: Sequence[float],
    load_kw: Sequence[float],
    import_tariff_zar: Sequence[float],
    cfg: LPDispatchConfig | None = None,
    *,
    _include_traces: bool = False,
) -> dict[str, Any]:
    """Solve exact optimal battery dispatch via SciPy HiGHS LP."""
    cfg = cfg or LPDispatchConfig()
    pv, load, c_imp = _validate_series(pv_kw, load_kw, import_tariff_zar)
    T = len(pv)
    dt = cfg.dt_hours
    e_min = cfg.cap_kwh * cfg.soc_min_frac
    e_max = cfg.cap_kwh * cfg.soc_max_frac
    e_init = min(e_max, max(e_min, cfg.cap_kwh * cfg.soc_init_frac))
    exp_cap = cfg.effective_export_cap_kw()
    w_ch, w_dis = cfg.wear_weights()
    has_dc = cfg.demand_charge_zar_per_kw > 0.0

    # Decision vector x:
    # [0..T-1]: P_imp, [T..2T-1]: P_exp, [2T..3T-1]: P_ch, [3T..4T-1]: P_dis,
    # [4T..5T-1]: E[t], [5T..6T-1]: P_curt, optional [6T]: P_peak
    c_exp = np.minimum(c_imp, cfg.export_tariff_zar_per_kwh)
    n_vars = 6 * T + (1 if has_dc else 0)
    c = np.zeros(n_vars, dtype=float)
    # Tiny 1e-7 tie-breaker prevents objective-neutral simultaneous P_imp=P_exp when c_imp == c_exp
    c[0:T] = (c_imp + 1e-7) * dt
    c[T:2 * T] = (-c_exp + 1e-7) * dt
    c[2 * T:3 * T] = (w_ch + 1e-6) * dt
    c[3 * T:4 * T] = (w_dis + 1e-6) * dt
    c[5 * T:6 * T] = 1e-8 * dt
    if has_dc:
        c[6 * T] = cfg.demand_charge_zar_per_kw

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b_eq = np.zeros(2 * T, dtype=float)

    for t in range(T):
        # Power balance: P_imp - P_exp - P_ch + P_dis - P_curt == load - pv
        rows.extend([t, t, t, t, t])
        cols.extend([t, T + t, 2 * T + t, 3 * T + t, 5 * T + t])
        vals.extend([1.0, -1.0, -1.0, 1.0, -1.0])
        b_eq[t] = load[t] - pv[t]

        # SOC dynamics: E[t] - E[t-1] - eta_ch*dt*P_ch + (dt/eta_dis)*P_dis == 0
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

    A_ub = None
    b_ub = None
    if has_dc:
        u_rows: list[int] = []
        u_cols: list[int] = []
        u_vals: list[float] = []
        for t in range(T):
            u_rows.extend([t, t])
            u_cols.extend([t, 6 * T])
            u_vals.extend([1.0, -1.0])
        A_ub = sparse.csc_matrix((u_vals, (u_rows, u_cols)), shape=(T, n_vars))
        b_ub = np.zeros(T, dtype=float)

    curt_bounds = [(0.0, float(pv[t])) if cfg.allow_pv_curtailment else (0.0, 0.0) for t in range(T)]
    bounds: list[tuple[float | None, float | None]] = (
        [(0.0, cfg.grid_max_kw)] * T
        + [(0.0, exp_cap)] * T
        + [(0.0, cfg.p_max_kw)] * T
        + [(0.0, cfg.p_max_kw)] * T
        + [(e_min, e_max)] * T
        + curt_bounds
    )
    if has_dc:
        bounds.append((0.0, cfg.grid_max_kw))
    if cfg.terminal_soc_gte_init:
        bounds[5 * T - 1] = (e_init, e_max)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"HiGHS LP dispatch failed: {res.message}")

    x = res.x
    p_imp = np.maximum(0.0, x[0:T])
    p_exp = np.maximum(0.0, x[T:2 * T])
    p_ch = np.maximum(0.0, x[2 * T:3 * T])
    p_dis = np.maximum(0.0, x[3 * T:4 * T])
    soc = x[4 * T:5 * T]
    p_curt = np.maximum(0.0, x[5 * T:6 * T])
    peak_imp = float(np.max(p_imp))

    max_power_err = _clean_zero(float(np.max(np.abs((p_imp - p_exp - p_ch + p_dis - p_curt) - (load - pv)))))
    max_soc_err = _soc_dynamics_max_err(soc, p_ch, p_dis, e_init, cfg)
    max_simul_ch_dis = _clean_zero(float(np.max(np.minimum(p_ch, p_dis))))
    max_simul_imp_exp = _clean_zero(float(np.max(np.minimum(p_imp, p_exp))))
    net_bill = float(np.sum((c_imp * p_imp - c_exp * p_exp) * dt))
    demand_charge = peak_imp * cfg.demand_charge_zar_per_kw
    wear_cost_total = float((np.sum(p_ch) * w_ch + np.sum(p_dis) * w_dis) * dt)

    keep_traces = _include_traces or T <= 168
    return {
        "status": "optimal",
        "solver": "scipy.optimize.linprog (HiGHS)",
        "hours": T,
        "wear_mode": cfg.wear_mode,
        "allow_pv_curtailment": cfg.allow_pv_curtailment,
        "net_bill_zar": round(net_bill, 2),
        "demand_charge_zar": round(demand_charge, 2),
        "wear_cost_zar": round(wear_cost_total, 2),
        "total_lifecycle_cost_zar": round(net_bill + demand_charge + wear_cost_total, 2),
        "peak_import_kw": round(peak_imp, 4),
        "total_import_kwh": round(float(np.sum(p_imp) * dt), 2),
        "total_export_kwh": round(float(np.sum(p_exp) * dt), 2),
        "total_curtailment_kwh": round(float(np.sum(p_curt) * dt), 2),
        "total_charge_kwh": round(float(np.sum(p_ch) * dt), 2),
        "total_discharge_kwh": round(float(np.sum(p_dis) * dt), 2),
        "final_soc_kwh": round(float(soc[-1]), 4),
        "max_power_balance_err_kw": max_power_err,
        "max_soc_dynamics_err_kwh": max_soc_err,
        "max_simultaneous_ch_dis_kw": max_simul_ch_dis,
        "max_simultaneous_imp_exp_kw": max_simul_imp_exp,
        "soc_trace_kwh": soc.tolist() if keep_traces else None,
        "p_ch_trace_kw": p_ch.tolist() if keep_traces else None,
        "p_dis_trace_kw": p_dis.tolist() if keep_traces else None,
        "p_curt_trace_kw": p_curt.tolist() if keep_traces else None,
    }


def solve_milp_optimal_dispatch(
    pv_kw: Sequence[float],
    load_kw: Sequence[float],
    import_tariff_zar: Sequence[float],
    cfg: LPDispatchConfig | None = None,
    *,
    _include_traces: bool = False,
) -> dict[str, Any]:
    """Mixed-Integer Linear Program (HiGHS MILP) enforcing strict non-simultaneous charge/discharge.

    Adds binary variables z[t] in {0, 1}: P_ch[t] <= P_max * z[t], P_dis[t] <= P_max * (1 - z[t]),
    plus explicit PV curtailment slack `0 <= P_curt[t] <= pv[t]` when `cfg.allow_pv_curtailment` is True.
    """
    cfg = cfg or LPDispatchConfig()
    pv, load, c_imp = _validate_series(pv_kw, load_kw, import_tariff_zar)
    T = len(pv)
    dt = cfg.dt_hours
    e_min = cfg.cap_kwh * cfg.soc_min_frac
    e_max = cfg.cap_kwh * cfg.soc_max_frac
    e_init = min(e_max, max(e_min, cfg.cap_kwh * cfg.soc_init_frac))
    exp_cap = cfg.effective_export_cap_kw()
    w_ch, w_dis = cfg.wear_weights()
    has_dc = cfg.demand_charge_zar_per_kw > 0.0

    # Decision vector x:
    # [0..T-1]: P_imp, [T..2T-1]: P_exp, [2T..3T-1]: P_ch, [3T..4T-1]: P_dis,
    # [4T..5T-1]: E[t], [5T..6T-1]: P_curt, [6T..7T-1]: z[t] (binary), optional [7T]: P_peak
    c_exp = np.minimum(c_imp, cfg.export_tariff_zar_per_kwh)
    n_vars = 7 * T + (1 if has_dc else 0)
    c = np.zeros(n_vars, dtype=float)
    c[0:T] = (c_imp + 1e-7) * dt
    c[T:2 * T] = (-c_exp + 1e-7) * dt
    c[2 * T:3 * T] = (w_ch + 1e-6) * dt
    c[3 * T:4 * T] = (w_dis + 1e-6) * dt
    c[5 * T:6 * T] = 1e-8 * dt
    if has_dc:
        c[7 * T] = cfg.demand_charge_zar_per_kw

    integrality = np.zeros(n_vars, dtype=int)
    integrality[6 * T:7 * T] = 1

    curt_ub = pv.copy() if cfg.allow_pv_curtailment else np.zeros(T, dtype=float)
    lb_parts = [np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T), np.full(T, e_min), np.zeros(T), np.zeros(T)]
    ub_parts = [
        np.full(T, cfg.grid_max_kw), np.full(T, exp_cap), np.full(T, cfg.p_max_kw), np.full(T, cfg.p_max_kw),
        np.full(T, e_max), curt_ub, np.ones(T),
    ]
    if has_dc:
        lb_parts.append(np.array([0.0]))
        ub_parts.append(np.array([cfg.grid_max_kw]))
    lb = np.concatenate(lb_parts)
    ub = np.concatenate(ub_parts)
    if cfg.terminal_soc_gte_init:
        lb[5 * T - 1] = e_init

    n_rows = 4 * T + (T if has_dc else 0)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    c_lb = np.zeros(n_rows, dtype=float)
    c_ub = np.zeros(n_rows, dtype=float)

    for t in range(T):
        # Power balance == load - pv
        rows.extend([t, t, t, t, t])
        cols.extend([t, T + t, 2 * T + t, 3 * T + t, 5 * T + t])
        vals.extend([1.0, -1.0, -1.0, 1.0, -1.0])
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
        cols.extend([2 * T + t, 6 * T + t])
        vals.extend([1.0, -cfg.p_max_kw])
        c_lb[r_ch] = -np.inf
        c_ub[r_ch] = 0.0

        # P_dis[t] + P_max * z[t] <= P_max
        r_dis = 3 * T + t
        rows.extend([r_dis, r_dis])
        cols.extend([3 * T + t, 6 * T + t])
        vals.extend([1.0, cfg.p_max_kw])
        c_lb[r_dis] = -np.inf
        c_ub[r_dis] = cfg.p_max_kw

        if has_dc:
            r_dc = 4 * T + t
            rows.extend([r_dc, r_dc])
            cols.extend([t, 7 * T])
            vals.extend([1.0, -1.0])
            c_lb[r_dc] = -np.inf
            c_ub[r_dc] = 0.0

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(n_rows, n_vars))
    res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, c_lb, c_ub))
    if not res.success:
        raise RuntimeError(f"HiGHS MILP dispatch failed: {res.message}")

    x = res.x
    p_imp = np.maximum(0.0, x[0:T])
    p_exp = np.maximum(0.0, x[T:2 * T])
    p_ch = np.maximum(0.0, x[2 * T:3 * T])
    p_dis = np.maximum(0.0, x[3 * T:4 * T])
    soc = x[4 * T:5 * T]
    p_curt = np.maximum(0.0, x[5 * T:6 * T])
    peak_imp = float(np.max(p_imp))

    max_power_err = _clean_zero(float(np.max(np.abs((p_imp - p_exp - p_ch + p_dis - p_curt) - (load - pv)))))
    max_soc_err = _soc_dynamics_max_err(soc, p_ch, p_dis, e_init, cfg)
    max_simul_ch_dis = _clean_zero(float(np.max(np.minimum(p_ch, p_dis))))
    max_simul_imp_exp = _clean_zero(float(np.max(np.minimum(p_imp, p_exp))))
    net_bill = float(np.sum((c_imp * p_imp - c_exp * p_exp) * dt))
    demand_charge = peak_imp * cfg.demand_charge_zar_per_kw
    wear_cost = float((np.sum(p_ch) * w_ch + np.sum(p_dis) * w_dis) * dt)

    keep_traces = _include_traces or T <= 168
    return {
        "status": "optimal_milp",
        "solver": "scipy.optimize.milp (HiGHS)",
        "hours": T,
        "wear_mode": cfg.wear_mode,
        "allow_pv_curtailment": cfg.allow_pv_curtailment,
        "net_bill_zar": round(net_bill, 2),
        "demand_charge_zar": round(demand_charge, 2),
        "wear_cost_zar": round(wear_cost, 2),
        "total_lifecycle_cost_zar": round(net_bill + demand_charge + wear_cost, 2),
        "peak_import_kw": round(peak_imp, 4),
        "total_import_kwh": round(float(np.sum(p_imp) * dt), 2),
        "total_export_kwh": round(float(np.sum(p_exp) * dt), 2),
        "total_curtailment_kwh": round(float(np.sum(p_curt) * dt), 2),
        "total_charge_kwh": round(float(np.sum(p_ch) * dt), 2),
        "total_discharge_kwh": round(float(np.sum(p_dis) * dt), 2),
        "final_soc_kwh": round(float(soc[-1]), 4),
        "max_power_balance_err_kw": max_power_err,
        "max_soc_dynamics_err_kwh": max_soc_err,
        "max_simultaneous_ch_dis_kw": max_simul_ch_dis,
        "max_simultaneous_imp_exp_kw": max_simul_imp_exp,
        "soc_trace_kwh": soc.tolist() if keep_traces else None,
        "p_ch_trace_kw": p_ch.tolist() if keep_traces else None,
        "p_dis_trace_kw": p_dis.tolist() if keep_traces else None,
        "p_curt_trace_kw": p_curt.tolist() if keep_traces else None,
    }


def _settle_realized_step(
    pv_t: float,
    ld_t: float,
    c_imp_t: float,
    p_ch_cmd: float,
    p_dis_cmd: float,
    soc: float,
    cfg: LPDispatchConfig,
) -> tuple[float, float, float, float, float, float, float]:
    """Apply physical battery & grid constraints on one realized step.

    Returns (new_soc, p_imp, p_exp, p_ch, p_dis, p_curt, step_bill_zar).
    Enforces strict non-simultaneous ch/dis by netting commands if both are positive,
    unified export tariff `c_exp = min(c_imp_t, export_tariff)`, export cap, and
    rational PV curtailment when exporting loses money or exceeds export_limit_kw.
    """
    dt = cfg.dt_hours
    e_min = cfg.cap_kwh * cfg.soc_min_frac
    e_max = cfg.cap_kwh * cfg.soc_max_frac
    exp_cap = cfg.effective_export_cap_kw()

    # Net battery command to guarantee physical non-simultaneity in realized execution
    if p_ch_cmd > 0.0 and p_dis_cmd > 0.0:
        if p_ch_cmd >= p_dis_cmd:
            p_ch_cmd -= p_dis_cmd
            p_dis_cmd = 0.0
        else:
            p_dis_cmd -= p_ch_cmd
            p_ch_cmd = 0.0

    p_ch = min(max(0.0, p_ch_cmd), cfg.p_max_kw, max(0.0, (e_max - soc) / (cfg.eta_ch * dt)))
    p_dis = min(max(0.0, p_dis_cmd), cfg.p_max_kw, max(0.0, (soc - e_min) * cfg.eta_dis / dt))
    new_soc = soc + (p_ch * cfg.eta_ch - p_dis / cfg.eta_dis) * dt

    c_exp_t = min(c_imp_t, cfg.export_tariff_zar_per_kwh)
    grid_net = ld_t - pv_t + p_ch - p_dis  # positive = import needed, negative = surplus export
    p_curt = 0.0
    if grid_net < 0.0:
        surplus = -grid_net
        if cfg.allow_pv_curtailment and c_exp_t < 0.0:
            # Curtail as much PV as possible rather than paying to export
            p_curt = min(pv_t, surplus)
            surplus -= p_curt
        if surplus > exp_cap and cfg.allow_pv_curtailment:
            extra_curt = min(pv_t - p_curt, surplus - exp_cap)
            p_curt += extra_curt
            surplus -= extra_curt
        p_exp = min(exp_cap, surplus)
        p_imp = 0.0
    else:
        p_imp = min(cfg.grid_max_kw, grid_net)
        p_exp = 0.0

    step_bill = (c_imp_t * p_imp - c_exp_t * p_exp) * dt
    # Track any grid-cap clipping explicitly so AC bus power conservation is never silently broken
    unserved_kw = max(0.0, grid_net - p_imp) if grid_net > 0.0 else 0.0
    excess_spill_kw = max(0.0, (-grid_net - p_curt) - p_exp) if grid_net < 0.0 else 0.0
    return new_soc, p_imp, p_exp, p_ch, p_dis, p_curt, step_bill, unserved_kw, excess_spill_kw


def solve_rolling_horizon_mpc(
    pv_kw: Sequence[float],
    load_kw: Sequence[float],
    import_tariff_zar: Sequence[float],
    cfg: LPDispatchConfig | None = None,
    *,
    horizon_hours: int = 24,
    step_hours: int = 6,
    forecast_mode: str = "persistence_24h",
    pv_forecast_kw: Sequence[float] | None = None,
    load_forecast_kw: Sequence[float] | None = None,
    use_milp: bool | None = None,
    _include_traces: bool = False,
) -> dict[str, Any]:
    """Chronological Rolling-Horizon Model Predictive Control (MPC) without future leakage.

    Supports:
    - `persistence_24h`, `ma_7d`, `perfect`
    - `custom`: uses caller-supplied strictly causal day-ahead `pv_forecast_kw` (and optional
      `load_forecast_kw`; defaults to strictly causal `persistence_24h` load). For `horizon_hours > 24`,
      blocks beyond `t0 + 24` cycle within `pv_forecast_kw[t0 : t0 + 24]` so zero data `>= t0` leaks!
    - `use_milp=None` automatically invokes `solve_milp_optimal_dispatch` on any horizon with `c_imp < 0`.
    - Enforces exact terminal-SoC parity (`E[T-1] >= e_init_global`) on the final horizon when
      `cfg.terminal_soc_gte_init=True`, guaranteeing `perfect_24h_mpc >= perfect_lp`.
    """
    cfg = cfg or LPDispatchConfig()
    pv_act, ld_act, c_imp = _validate_series(pv_kw, load_kw, import_tariff_zar)
    if horizon_hours < 1 or step_hours < 1:
        raise ValueError("horizon_hours and step_hours must be >= 1")
    T = len(pv_act)

    custom_pv = None
    custom_ld = None
    if forecast_mode == "custom":
        if pv_forecast_kw is None or len(pv_forecast_kw) != T:
            raise ValueError("forecast_mode='custom' requires pv_forecast_kw of equal length")
        raw_pv = np.asarray(pv_forecast_kw, dtype=float)
        if not np.all(np.isfinite(raw_pv)):
            raise ValueError("pv_forecast_kw must contain only finite values")
        custom_pv = np.maximum(0.0, raw_pv)
        if load_forecast_kw is not None:
            if len(load_forecast_kw) != T:
                raise ValueError("load_forecast_kw must match length of load_kw")
            raw_ld = np.asarray(load_forecast_kw, dtype=float)
            if not np.all(np.isfinite(raw_ld)):
                raise ValueError("load_forecast_kw must contain only finite values")
            custom_ld = np.maximum(0.0, raw_ld)

    dt = cfg.dt_hours
    w_ch, w_dis = cfg.wear_weights()
    e_init_global = min(cfg.cap_kwh * cfg.soc_max_frac, max(cfg.cap_kwh * cfg.soc_min_frac, cfg.cap_kwh * cfg.soc_init_frac))
    soc = e_init_global

    tot_imp = tot_exp = tot_ch = tot_dis = tot_curt = tot_unserved = tot_spill = net_bill = 0.0
    peak_imp = 0.0
    max_simul_ch_dis = 0.0
    max_simul_imp_exp = 0.0
    max_pb_err = 0.0
    fc_errs: list[float] = []
    p_ch_exec: list[float] = []
    p_dis_exec: list[float] = []
    soc_exec: list[float] = []

    def _causal_same_hour_idx(t0_ref: int, t_fut: int, n_days: int = 1) -> list[int]:
        steps_back = ((t_fut - t0_ref) // 24) + 1
        first_past = t_fut - 24 * steps_back
        return [first_past - 24 * d for d in range(n_days) if first_past - 24 * d >= 0]

    for t0 in range(0, T, step_hours):
        h_end = min(T, t0 + horizon_hours)
        h_len = h_end - t0

        if forecast_mode == "persistence_24h":
            pv_fc = np.array(
                [float(pv_act[idx[0]]) if (idx := _causal_same_hour_idx(t0, t, 1)) else 0.0 for t in range(t0, h_end)],
                dtype=float,
            )
            ld_fc = np.array(
                [float(ld_act[idx[0]]) if (idx := _causal_same_hour_idx(t0, t, 1)) else (float(ld_act[t0 - 1]) if t0 > 0 else 1.0) for t in range(t0, h_end)],
                dtype=float,
            )
        elif forecast_mode == "ma_7d":
            pv_fc = np.array(
                [float(np.mean(pv_act[idx])) if (idx := _causal_same_hour_idx(t0, t, 7)) else 0.0 for t in range(t0, h_end)],
                dtype=float,
            )
            ld_fc = np.array(
                [float(ld_act[idx[0]]) if (idx := _causal_same_hour_idx(t0, t, 1)) else (float(ld_act[t0 - 1]) if t0 > 0 else 1.0) for t in range(t0, h_end)],
                dtype=float,
            )
        elif forecast_mode == "custom":
            assert custom_pv is not None
            # For k >= 24, repeat the strictly-causal day-ahead block [t0, t0+24) so no t>=t0 leaks!
            pv_fc = np.array(
                [float(custom_pv[min(T - 1, t0 + (k % 24))]) for k in range(h_len)],
                dtype=float,
            )
            if custom_ld is not None:
                ld_fc = np.array(
                    [float(custom_ld[min(T - 1, t0 + (k % 24))]) for k in range(h_len)],
                    dtype=float,
                )
            else:
                ld_fc = np.array(
                    [float(ld_act[idx[0]]) if (idx := _causal_same_hour_idx(t0, t, 1)) else (float(ld_act[t0 - 1]) if t0 > 0 else 1.0) for t in range(t0, h_end)],
                    dtype=float,
                )
        elif forecast_mode == "perfect":
            pv_fc = pv_act[t0:h_end]
            ld_fc = ld_act[t0:h_end]
        else:
            raise ValueError(f"Unsupported forecast_mode: {forecast_mode}")

        # P2-MAJ-04 FIX: Enforce exact terminal_soc >= e_init_global parity on final horizon!
        enforce_final_soc = bool(cfg.terminal_soc_gte_init and h_end == T)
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
            wear_mode=cfg.wear_mode,
            grid_max_kw=cfg.grid_max_kw,
            export_limit_kw=cfg.export_limit_kw,
            demand_charge_zar_per_kw=0.0,  # monthly demand charge assessed on realized peak
            allow_pv_curtailment=cfg.allow_pv_curtailment,
            terminal_soc_gte_init=False,
        )
        c_slice = c_imp[t0:h_end]
        run_milp = bool(use_milp) if use_milp is not None else bool(np.any(c_slice < 0.0))
        if enforce_final_soc:
            # Solve final horizon with explicit terminal lower bound >= e_init_global
            plan = _solve_sub_with_terminal_floor(
                pv_fc, ld_fc, c_slice, sub_cfg, e_terminal_min=e_init_global, use_milp=run_milp,
            )
        elif run_milp:
            plan = solve_milp_optimal_dispatch(pv_fc, ld_fc, c_slice, sub_cfg, _include_traces=True)
        else:
            plan = solve_lp_optimal_dispatch(pv_fc, ld_fc, c_slice, sub_cfg, _include_traces=True)

        p_ch_plan = plan["p_ch_trace_kw"]
        p_dis_plan = plan["p_dis_trace_kw"]

        exec_steps = min(step_hours, h_len)
        for k in range(exec_steps):
            t = t0 + k
            fc_errs.append(float(pv_fc[k] - pv_act[t]))
            soc, p_imp, p_exp, p_ch, p_dis, p_curt, step_bill, unserved_kw, spill_kw = _settle_realized_step(
                float(pv_act[t]), float(ld_act[t]), float(c_imp[t]),
                float(p_ch_plan[k]), float(p_dis_plan[k]), soc, cfg,
            )
            pb_err = abs((p_imp + unserved_kw - p_exp - spill_kw - p_ch + p_dis - p_curt) - (float(ld_act[t]) - float(pv_act[t])))
            max_pb_err = max(max_pb_err, pb_err)
            max_simul_ch_dis = max(max_simul_ch_dis, min(p_ch, p_dis))
            max_simul_imp_exp = max(max_simul_imp_exp, min(p_imp, p_exp))
            peak_imp = max(peak_imp, p_imp)
            tot_imp += p_imp * dt
            tot_exp += p_exp * dt
            tot_ch += p_ch * dt
            tot_dis += p_dis * dt
            tot_curt += p_curt * dt
            tot_unserved += unserved_kw * dt
            tot_spill += spill_kw * dt
            net_bill += step_bill
            if _include_traces:
                p_ch_exec.append(p_ch)
                p_dis_exec.append(p_dis)
                soc_exec.append(soc)

    demand_charge = peak_imp * cfg.demand_charge_zar_per_kw
    wear_cost_total = tot_ch * w_ch + tot_dis * w_dis
    errs_arr = np.asarray(fc_errs, dtype=float)
    out_mpc: dict[str, Any] = {
        "status": "mpc_realized",
        "solver": "rolling_horizon_mpc (HiGHS)",
        "forecast_mode": forecast_mode,
        "horizon_hours": horizon_hours,
        "step_hours": step_hours,
        "hours": T,
        "wear_mode": cfg.wear_mode,
        "net_bill_zar": round(net_bill, 2),
        "demand_charge_zar": round(demand_charge, 2),
        "wear_cost_zar": round(wear_cost_total, 2),
        "total_lifecycle_cost_zar": round(net_bill + demand_charge + wear_cost_total, 2),
        "peak_import_kw": round(peak_imp, 4),
        "total_import_kwh": round(tot_imp, 2),
        "total_export_kwh": round(tot_exp, 2),
        "total_curtailment_kwh": round(tot_curt, 2),
        "total_unserved_load_kwh": round(tot_unserved, 4),
        "total_excess_spill_kwh": round(tot_spill, 4),
        "total_charge_kwh": round(tot_ch, 2),
        "total_discharge_kwh": round(tot_dis, 2),
        "final_soc_kwh": round(soc, 4),
        "max_power_balance_err_kw": _clean_zero(max_pb_err),
        "max_simultaneous_ch_dis_kw": _clean_zero(max_simul_ch_dis),
        "max_simultaneous_imp_exp_kw": _clean_zero(max_simul_imp_exp),
        "pv_forecast_mae_kw": round(float(np.mean(np.abs(errs_arr))), 4),
        "pv_forecast_rmse_kw": round(float(np.sqrt(np.mean(errs_arr ** 2))), 4),
    }
    if _include_traces:
        out_mpc["p_ch_trace_kw"] = p_ch_exec
        out_mpc["p_dis_trace_kw"] = p_dis_exec
        out_mpc["soc_trace_kwh"] = soc_exec
    return out_mpc


def _solve_sub_with_terminal_floor(
    pv_kw: np.ndarray,
    load_kw: np.ndarray,
    c_imp: np.ndarray,
    cfg: LPDispatchConfig,
    *,
    e_terminal_min: float,
    use_milp: bool,
) -> dict[str, Any]:
    """Solve horizon LP/MILP enforcing E[H-1] >= e_terminal_min (for global terminal-SoC parity)."""
    T = len(pv_kw)
    dt = cfg.dt_hours
    e_min = cfg.cap_kwh * cfg.soc_min_frac
    e_max = cfg.cap_kwh * cfg.soc_max_frac
    e_init = min(e_max, max(e_min, cfg.cap_kwh * cfg.soc_init_frac))
    # Cap terminal floor to physically reachable maximum from e_init in T steps
    max_reach = min(e_max, e_init + T * cfg.p_max_kw * cfg.eta_ch * dt)
    e_term = min(max_reach, max(e_min, e_terminal_min))
    exp_cap = cfg.effective_export_cap_kw()
    w_ch, w_dis = cfg.wear_weights()
    c_exp = np.minimum(c_imp, cfg.export_tariff_zar_per_kwh)

    n_vars = (7 if use_milp else 6) * T
    c = np.zeros(n_vars, dtype=float)
    c[0:T] = (c_imp + 1e-7) * dt
    c[T:2 * T] = (-c_exp + 1e-7) * dt
    c[2 * T:3 * T] = (w_ch + 1e-6) * dt
    c[3 * T:4 * T] = (w_dis + 1e-6) * dt
    c[5 * T:6 * T] = 1e-8 * dt

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    n_rows = (4 if use_milp else 2) * T
    c_lb = np.zeros(n_rows, dtype=float)
    c_ub = np.zeros(n_rows, dtype=float)
    for t in range(T):
        rows.extend([t, t, t, t, t])
        cols.extend([t, T + t, 2 * T + t, 3 * T + t, 5 * T + t])
        vals.extend([1.0, -1.0, -1.0, 1.0, -1.0])
        c_lb[t] = c_ub[t] = float(load_kw[t] - pv_kw[t])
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
        if use_milp:
            r_ch = 2 * T + t
            rows.extend([r_ch, r_ch])
            cols.extend([2 * T + t, 6 * T + t])
            vals.extend([1.0, -cfg.p_max_kw])
            c_lb[r_ch], c_ub[r_ch] = -np.inf, 0.0
            r_dis = 3 * T + t
            rows.extend([r_dis, r_dis])
            cols.extend([3 * T + t, 6 * T + t])
            vals.extend([1.0, cfg.p_max_kw])
            c_lb[r_dis], c_ub[r_dis] = -np.inf, cfg.p_max_kw

    curt_ub = pv_kw.copy() if cfg.allow_pv_curtailment else np.zeros(T, dtype=float)
    lb_parts = [np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T), np.full(T, e_min), np.zeros(T)]
    ub_parts = [np.full(T, cfg.grid_max_kw), np.full(T, exp_cap), np.full(T, cfg.p_max_kw), np.full(T, cfg.p_max_kw), np.full(T, e_max), curt_ub]
    if use_milp:
        lb_parts.append(np.zeros(T))
        ub_parts.append(np.ones(T))
    lb = np.concatenate(lb_parts)
    ub = np.concatenate(ub_parts)
    lb[5 * T - 1] = e_term

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(n_rows, n_vars))
    if use_milp:
        integ = np.zeros(n_vars, dtype=int)
        integ[6 * T:7 * T] = 1
        res = milp(c=c, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, c_lb, c_ub))
    else:
        res = linprog(c, A_eq=A, b_eq=c_lb, bounds=list(zip(lb, ub)), method="highs")
    if not res.success:
        raise RuntimeError(f"Terminal-floor MPC subproblem failed: {res.message}")
    x = res.x
    return {"p_ch_trace_kw": np.maximum(0.0, x[2 * T:3 * T]).tolist(), "p_dis_trace_kw": np.maximum(0.0, x[3 * T:4 * T]).tolist()}


def _solve_two_stage_stochastic_block(
    pv_scenarios: list[np.ndarray],
    weights: Sequence[float],
    ld_fc: np.ndarray,
    c_imp: np.ndarray,
    soc_init_kwh: float,
    step_hours: int,
    cfg: LPDispatchConfig,
    *,
    e_terminal_min: float | None = None,
    use_milp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-stage scenario LP/MILP over [0..H-1] with non-anticipative first-stage battery control on [0..step-1].

    When `use_milp=True` (auto-enabled on negative tariffs), adds binary charge/discharge mutual-exclusion
    variables `u[s, t] in {0, 1}` solved via HiGHS `scipy.optimize.milp` to prevent simultaneous ch/dis.
    """
    S = len(pv_scenarios)
    H = len(ld_fc)
    dt = cfg.dt_hours
    e_min = cfg.cap_kwh * cfg.soc_min_frac
    e_max = cfg.cap_kwh * cfg.soc_max_frac
    exp_cap = cfg.effective_export_cap_kw()
    w_ch, w_dis = cfg.wear_weights()
    c_exp = np.minimum(c_imp, cfg.export_tariff_zar_per_kwh)
    k_lock = min(step_hours, H)
    e_term = None
    if e_terminal_min is not None:
        max_reach = min(e_max, soc_init_kwh + H * cfg.p_max_kw * cfg.eta_ch * dt)
        e_term = min(max_reach, max(e_min, e_terminal_min))

    block = 7 * H if use_milp else 6 * H
    n_vars = S * block
    c = np.zeros(n_vars, dtype=float)
    lb_list: list[float] = []
    ub_list: list[float] = []

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    c_lb: list[float] = []
    c_ub: list[float] = []
    row_id = 0

    for s in range(S):
        off = s * block
        ws = float(weights[s])
        pv_s = pv_scenarios[s]
        c[off + 0:off + H] = ws * (c_imp + 1e-7) * dt
        c[off + H:off + 2 * H] = ws * (-c_exp + 1e-7) * dt
        c[off + 2 * H:off + 3 * H] = ws * (w_ch + 1e-6) * dt
        c[off + 3 * H:off + 4 * H] = ws * (w_dis + 1e-6) * dt
        c[off + 5 * H:off + 6 * H] = ws * 1e-8 * dt

        lb_list.extend([0.0] * H + [0.0] * H + [0.0] * H + [0.0] * H + [e_min] * H + [0.0] * H)
        ub_list.extend(
            [cfg.grid_max_kw] * H
            + [exp_cap] * H
            + [cfg.p_max_kw] * H
            + [cfg.p_max_kw] * H
            + [e_max] * H
            + [float(pv_s[t]) if cfg.allow_pv_curtailment else 0.0 for t in range(H)]
        )
        if e_term is not None:
            lb_list[off + 5 * H - 1] = e_term
        if use_milp:
            lb_list.extend([0.0] * H)
            ub_list.extend([1.0] * H)

        for t in range(H):
            rows.extend([row_id] * 5)
            cols.extend([off + t, off + H + t, off + 2 * H + t, off + 3 * H + t, off + 5 * H + t])
            vals.extend([1.0, -1.0, -1.0, 1.0, -1.0])
            rhs = float(ld_fc[t] - pv_s[t])
            c_lb.append(rhs)
            c_ub.append(rhs)
            row_id += 1

            rows.extend([row_id] * 3)
            cols.extend([off + 4 * H + t, off + 2 * H + t, off + 3 * H + t])
            vals.extend([1.0, -cfg.eta_ch * dt, dt / cfg.eta_dis])
            if t == 0:
                c_lb.append(soc_init_kwh)
                c_ub.append(soc_init_kwh)
            else:
                rows.append(row_id)
                cols.append(off + 4 * H + (t - 1))
                vals.append(-1.0)
                c_lb.append(0.0)
                c_ub.append(0.0)
            row_id += 1

            if use_milp:
                rows.extend([row_id, row_id])
                cols.extend([off + 2 * H + t, off + 6 * H + t])
                vals.extend([1.0, -cfg.p_max_kw])
                c_lb.append(-np.inf)
                c_ub.append(0.0)
                row_id += 1
                rows.extend([row_id, row_id])
                cols.extend([off + 3 * H + t, off + 6 * H + t])
                vals.extend([1.0, cfg.p_max_kw])
                c_lb.append(-np.inf)
                c_ub.append(cfg.p_max_kw)
                row_id += 1

        if s > 0:
            for k in range(k_lock):
                rows.extend([row_id, row_id])
                cols.extend([2 * H + k, off + 2 * H + k])
                vals.extend([1.0, -1.0])
                c_lb.append(0.0)
                c_ub.append(0.0)
                row_id += 1

                rows.extend([row_id, row_id])
                cols.extend([3 * H + k, off + 3 * H + k])
                vals.extend([1.0, -1.0])
                c_lb.append(0.0)
                c_ub.append(0.0)
                row_id += 1

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars))
    if use_milp:
        integ = np.zeros(n_vars, dtype=int)
        for s in range(S):
            off = s * block
            integ[off + 6 * H:off + 7 * H] = 1
        res = milp(
            c=c,
            integrality=integ,
            bounds=Bounds(np.asarray(lb_list, dtype=float), np.asarray(ub_list, dtype=float)),
            constraints=LinearConstraint(A, np.asarray(c_lb, dtype=float), np.asarray(c_ub, dtype=float)),
        )
    else:
        res = linprog(c, A_eq=A, b_eq=np.asarray(c_lb, dtype=float), bounds=list(zip(lb_list, ub_list)), method="highs")
    if not res.success:
        raise RuntimeError(f"Stochastic two-stage HiGHS solver failed: {res.message}")
    x = res.x
    return np.maximum(0.0, x[2 * H:2 * H + k_lock]), np.maximum(0.0, x[3 * H:3 * H + k_lock])


def solve_stochastic_scenario_mpc(
    pv_kw: Sequence[float],
    load_kw: Sequence[float],
    import_tariff_zar: Sequence[float],
    pv_lo_kw: Sequence[float],
    pv_mid_kw: Sequence[float],
    pv_hi_kw: Sequence[float],
    cfg: LPDispatchConfig | None = None,
    *,
    scenario_weights: tuple[float, float, float] = (0.25, 0.50, 0.25),
    horizon_hours: int = 24,
    step_hours: int = 6,
    load_forecast_kw: Sequence[float] | None = None,
    use_milp: bool | None = None,
) -> dict[str, Any]:
    """Two-Stage Scenario-Based Stochastic / Robust MPC over causal P10/P50/P90 PV forecasts.

    Setting `scenario_weights=(0.25, 0.50, 0.25)` solves risk-neutral expected-cost stochastic MPC;
    setting `scenario_weights=(0.70, 0.25, 0.05)` solves risk-averse (downside-weighted) robust MPC.
    """
    cfg = cfg or LPDispatchConfig()
    pv_act, ld_act, c_imp = _validate_series(pv_kw, load_kw, import_tariff_zar)
    T = len(pv_act)
    p10 = np.asarray(pv_lo_kw, dtype=float)
    p50 = np.asarray(pv_mid_kw, dtype=float)
    p90 = np.asarray(pv_hi_kw, dtype=float)
    if not (len(p10) == len(p50) == len(p90) == T):
        raise ValueError("pv_lo_kw, pv_mid_kw, pv_hi_kw must match length of pv_kw")
    if not (np.all(np.isfinite(p10)) and np.all(np.isfinite(p50)) and np.all(np.isfinite(p90))):
        raise ValueError("pv_lo_kw, pv_mid_kw, pv_hi_kw must contain only finite values")
    p10, p50, p90 = np.maximum(0.0, p10), np.maximum(0.0, p50), np.maximum(0.0, p90)
    if abs(sum(scenario_weights) - 1.0) > 1e-6 or any(w < 0.0 for w in scenario_weights):
        raise ValueError("scenario_weights must be non-negative and sum to 1.0")
    custom_ld = None
    if load_forecast_kw is not None:
        if len(load_forecast_kw) != T:
            raise ValueError("load_forecast_kw must match length of load_kw")
        raw_ld = np.asarray(load_forecast_kw, dtype=float)
        if not np.all(np.isfinite(raw_ld)):
            raise ValueError("load_forecast_kw must contain only finite values")
        custom_ld = np.maximum(0.0, raw_ld)

    dt = cfg.dt_hours
    w_ch, w_dis = cfg.wear_weights()
    e_init_global = min(cfg.cap_kwh * cfg.soc_max_frac, max(cfg.cap_kwh * cfg.soc_min_frac, cfg.cap_kwh * cfg.soc_init_frac))
    soc = e_init_global

    tot_imp = tot_exp = tot_ch = tot_dis = tot_curt = tot_unserved = tot_spill = net_bill = 0.0
    peak_imp = max_simul_ch_dis = max_simul_imp_exp = max_pb_err = 0.0

    for t0 in range(0, T, step_hours):
        h_end = min(T, t0 + horizon_hours)
        h_len = h_end - t0
        idx_blk = [min(T - 1, t0 + (k % 24)) for k in range(h_len)]
        scens = [p10[idx_blk], p50[idx_blk], p90[idx_blk]]
        if custom_ld is not None:
            ld_fc = custom_ld[idx_blk]
        else:
            ld_fc = np.array(
                [
                    float(ld_act[t - 24 * (((t - t0) // 24) + 1)])
                    if (t - 24 * (((t - t0) // 24) + 1)) >= 0
                    else (float(ld_act[t0 - 1]) if t0 > 0 else 1.0)
                    for t in range(t0, h_end)
                ],
                dtype=float,
            )

        term_floor = e_init_global if (cfg.terminal_soc_gte_init and h_end == T) else None
        sub_milp = bool(np.any(c_imp[t0:h_end] < 0.0)) if use_milp is None else bool(use_milp)
        p_ch_plan, p_dis_plan = _solve_two_stage_stochastic_block(
            scens, scenario_weights, ld_fc, c_imp[t0:h_end], soc, step_hours, cfg,
            e_terminal_min=term_floor, use_milp=sub_milp,
        )
        exec_steps = min(step_hours, h_len)
        for k in range(exec_steps):
            t = t0 + k
            soc, p_imp, p_exp, p_ch, p_dis, p_curt, step_bill, unserved_kw, spill_kw = _settle_realized_step(
                float(pv_act[t]), float(ld_act[t]), float(c_imp[t]),
                float(p_ch_plan[k]), float(p_dis_plan[k]), soc, cfg,
            )
            pb_err = abs((p_imp + unserved_kw - p_exp - spill_kw - p_ch + p_dis - p_curt) - (float(ld_act[t]) - float(pv_act[t])))
            max_pb_err = max(max_pb_err, pb_err)
            max_simul_ch_dis = max(max_simul_ch_dis, min(p_ch, p_dis))
            max_simul_imp_exp = max(max_simul_imp_exp, min(p_imp, p_exp))
            peak_imp = max(peak_imp, p_imp)
            tot_imp += p_imp * dt
            tot_exp += p_exp * dt
            tot_ch += p_ch * dt
            tot_dis += p_dis * dt
            tot_curt += p_curt * dt
            tot_unserved += unserved_kw * dt
            tot_spill += spill_kw * dt
            net_bill += step_bill

    demand_charge = peak_imp * cfg.demand_charge_zar_per_kw
    wear_cost = tot_ch * w_ch + tot_dis * w_dis
    return {
        "status": "stochastic_mpc_realized",
        "solver": "two_stage_stochastic_mpc (HiGHS)",
        "scenario_weights": list(scenario_weights),
        "horizon_hours": horizon_hours,
        "step_hours": step_hours,
        "hours": T,
        "wear_mode": cfg.wear_mode,
        "net_bill_zar": round(net_bill, 2),
        "demand_charge_zar": round(demand_charge, 2),
        "wear_cost_zar": round(wear_cost, 2),
        "total_lifecycle_cost_zar": round(net_bill + demand_charge + wear_cost, 2),
        "peak_import_kw": round(peak_imp, 4),
        "total_import_kwh": round(tot_imp, 2),
        "total_export_kwh": round(tot_exp, 2),
        "total_curtailment_kwh": round(tot_curt, 2),
        "total_unserved_kwh": round(tot_unserved, 2),
        "total_excess_spill_kwh": round(tot_spill, 2),
        "total_charge_kwh": round(tot_ch, 2),
        "total_discharge_kwh": round(tot_dis, 2),
        "final_soc_kwh": round(soc, 4),
        "max_power_balance_err_kw": _clean_zero(max_pb_err),
        "max_simultaneous_ch_dis_kw": _clean_zero(max_simul_ch_dis),
        "max_simultaneous_imp_exp_kw": _clean_zero(max_simul_imp_exp),
    }


def solve_heuristic_self_consumption_dispatch(
    pv_kw: Sequence[float],
    load_kw: Sequence[float],
    import_tariff_zar: Sequence[float],
    cfg: LPDispatchConfig | None = None,
) -> dict[str, Any]:
    """Baseline greedy self-consumption heuristic (no TOU tariff lookahead)."""
    cfg = cfg or LPDispatchConfig()
    pv, load, c_imp = _validate_series(pv_kw, load_kw, import_tariff_zar)
    T = len(pv)
    dt = cfg.dt_hours
    w_ch, w_dis = cfg.wear_weights()
    soc = min(cfg.cap_kwh * cfg.soc_max_frac, max(cfg.cap_kwh * cfg.soc_min_frac, cfg.cap_kwh * cfg.soc_init_frac))

    tot_imp = tot_exp = tot_ch = tot_dis = tot_curt = tot_unserved = tot_spill = net_bill = peak_imp = max_pb_err = 0.0
    for t in range(T):
        net = float(pv[t] - load[t])
        p_ch_cmd = net if net >= 0.0 else 0.0
        p_dis_cmd = -net if net < 0.0 else 0.0
        soc, p_imp, p_exp, p_ch, p_dis, p_curt, step_bill, unserved_kw, spill_kw = _settle_realized_step(
            float(pv[t]), float(load[t]), float(c_imp[t]), p_ch_cmd, p_dis_cmd, soc, cfg,
        )
        max_pb_err = max(max_pb_err, abs((p_imp + unserved_kw - p_exp - spill_kw - p_ch + p_dis - p_curt) - (float(load[t]) - float(pv[t]))))
        peak_imp = max(peak_imp, p_imp)
        tot_imp += p_imp * dt
        tot_exp += p_exp * dt
        tot_ch += p_ch * dt
        tot_dis += p_dis * dt
        tot_curt += p_curt * dt
        tot_unserved += unserved_kw * dt
        tot_spill += spill_kw * dt
        net_bill += step_bill

    demand_charge = peak_imp * cfg.demand_charge_zar_per_kw
    wear_cost = tot_ch * w_ch + tot_dis * w_dis
    return {
        "status": "heuristic",
        "solver": "greedy_self_consumption",
        "hours": T,
        "wear_mode": cfg.wear_mode,
        "net_bill_zar": round(net_bill, 2),
        "demand_charge_zar": round(demand_charge, 2),
        "wear_cost_zar": round(wear_cost, 2),
        "total_lifecycle_cost_zar": round(net_bill + demand_charge + wear_cost, 2),
        "peak_import_kw": round(peak_imp, 4),
        "total_import_kwh": round(tot_imp, 2),
        "total_export_kwh": round(tot_exp, 2),
        "total_curtailment_kwh": round(tot_curt, 2),
        "total_unserved_kwh": round(tot_unserved, 2),
        "total_excess_spill_kwh": round(tot_spill, 2),
        "total_charge_kwh": round(tot_ch, 2),
        "total_discharge_kwh": round(tot_dis, 2),
        "final_soc_kwh": round(soc, 4),
        "max_power_balance_err_kw": _clean_zero(max_pb_err),
        "max_simultaneous_ch_dis_kw": 0.0,
        "max_simultaneous_imp_exp_kw": 0.0,
    }


def solve_rule_based_tou_dispatch(
    pv_kw: Sequence[float],
    load_kw: Sequence[float],
    import_tariff_zar: Sequence[float],
    cfg: LPDispatchConfig | None = None,
    *,
    offpeak_charge_threshold_zar: float = 1.60,
    peak_discharge_threshold_zar: float = 2.60,
    offpeak_target_soc_frac: float = 0.85,
) -> dict[str, Any]:
    """Rule-based TOU arbitrage controller (charges during off-peak, discharges during peak)."""
    cfg = cfg or LPDispatchConfig()
    pv, load, c_imp = _validate_series(pv_kw, load_kw, import_tariff_zar)
    T = len(pv)
    dt = cfg.dt_hours
    w_ch, w_dis = cfg.wear_weights()
    soc = min(cfg.cap_kwh * cfg.soc_max_frac, max(cfg.cap_kwh * cfg.soc_min_frac, cfg.cap_kwh * cfg.soc_init_frac))
    target_e = cfg.cap_kwh * min(cfg.soc_max_frac, max(cfg.soc_min_frac, offpeak_target_soc_frac))

    tot_imp = tot_exp = tot_ch = tot_dis = tot_curt = tot_unserved = tot_spill = net_bill = peak_imp = max_pb_err = 0.0
    for t in range(T):
        rate = float(c_imp[t])
        net = float(pv[t] - load[t])
        if rate <= offpeak_charge_threshold_zar:
            # Top up battery from grid + any PV surplus toward off-peak target SOC
            need_kw = max(0.0, (target_e - soc) / (cfg.eta_ch * dt))
            p_ch_cmd = max(max(0.0, net), need_kw)
            p_dis_cmd = 0.0
        elif rate >= peak_discharge_threshold_zar:
            # Aggressively cover load deficit during peak TOU windows
            p_ch_cmd = max(0.0, net)
            p_dis_cmd = max(0.0, -net)
        else:
            # Standard period: store PV surplus, avoid depleting battery before evening peak
            p_ch_cmd = max(0.0, net)
            p_dis_cmd = 0.0

        soc, p_imp, p_exp, p_ch, p_dis, p_curt, step_bill, unserved_kw, spill_kw = _settle_realized_step(
            float(pv[t]), float(load[t]), rate, p_ch_cmd, p_dis_cmd, soc, cfg,
        )
        max_pb_err = max(max_pb_err, abs((p_imp + unserved_kw - p_exp - spill_kw - p_ch + p_dis - p_curt) - (float(load[t]) - float(pv[t]))))
        peak_imp = max(peak_imp, p_imp)
        tot_imp += p_imp * dt
        tot_exp += p_exp * dt
        tot_ch += p_ch * dt
        tot_dis += p_dis * dt
        tot_curt += p_curt * dt
        tot_unserved += unserved_kw * dt
        tot_spill += spill_kw * dt
        net_bill += step_bill

    demand_charge = peak_imp * cfg.demand_charge_zar_per_kw
    wear_cost = tot_ch * w_ch + tot_dis * w_dis
    return {
        "status": "rule_based_tou",
        "solver": "rule_based_tou_threshold",
        "hours": T,
        "wear_mode": cfg.wear_mode,
        "net_bill_zar": round(net_bill, 2),
        "demand_charge_zar": round(demand_charge, 2),
        "wear_cost_zar": round(wear_cost, 2),
        "total_lifecycle_cost_zar": round(net_bill + demand_charge + wear_cost, 2),
        "peak_import_kw": round(peak_imp, 4),
        "total_import_kwh": round(tot_imp, 2),
        "total_export_kwh": round(tot_exp, 2),
        "total_curtailment_kwh": round(tot_curt, 2),
        "total_unserved_kwh": round(tot_unserved, 2),
        "total_excess_spill_kwh": round(tot_spill, 2),
        "total_charge_kwh": round(tot_ch, 2),
        "total_discharge_kwh": round(tot_dis, 2),
        "final_soc_kwh": round(soc, 4),
        "max_power_balance_err_kw": _clean_zero(max_pb_err),
        "max_simultaneous_ch_dis_kw": 0.0,
        "max_simultaneous_imp_exp_kw": 0.0,
    }
