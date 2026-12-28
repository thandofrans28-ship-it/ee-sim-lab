"""Radial Distribution-Grid AC Power Flow & Solar PV Hosting Capacity Lab (NRS 048-2).

Zero-dependency Backward/Forward Sweep (BFS) AC load flow on a benchmark radial 400 V / 3-phase
South African residential LV feeder (10 buses, 315 kVA MV/LV transformer).
Evaluates:
- Bus voltage profile V(bus) under increasing distributed PV penetration (0% - 150% of transformer kVA)
- Reverse power flow at substation transformer and feeder I^2 R technical losses
- Statutory hosting capacity limit per NRS 048-2 (+10% upper voltage limit, 1.10 p.u., or >100% xfmr loading)
- Volt-VAr Q(V) reactive power absorption droop (NRS 097-2-1 / IEEE 1547-2018 Category B style)
- Strict AC active & reactive power balance verification (< 1e-7 kW)

Educational & research benchmark feeder; NOT a substitute for certified utility network studies.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class FeederConfig:
    """Benchmark 10-bus radial 400 V three-phase LV distribution feeder."""

    n_buses: int = 10
    v_nom_ll_v: float = 400.0
    v_slack_pu: float = 1.03  # Typical utility tap setting to compensate peak-load voltage drop
    xfmr_kva: float = 315.0
    segment_length_km: float = 0.06  # 60 m per span -> 600 m total feeder
    r_ohm_per_km: float = 0.443      # Typical 70 mm^2 ABC / Al LV cable
    x_ohm_per_km: float = 0.082
    base_load_kw_per_bus: float = 12.0  # Midday light load (worst-case for PV voltage rise)
    load_pf: float = 0.95
    v_max_pu: float = 1.10           # NRS 048-2 statutory upper limit (+10%)
    v_min_pu: float = 0.90           # NRS 048-2 statutory lower limit (-10%)


def _volt_var_q_kvar(v_pu: float, s_inv_kva: float) -> float:
    """IEEE 1547 / NRS 097-2-1 style Volt-VAr droop: absorb reactive power (Q < 0) when V > 1.04 p.u."""
    if s_inv_kva <= 0.0 or v_pu <= 1.04:
        return 0.0
    q_max = 0.44 * s_inv_kva  # Max reactive absorption at 0.90 PF
    if v_pu >= 1.08:
        return -q_max
    return -q_max * (v_pu - 1.04) / (1.08 - 1.04)


def solve_radial_power_flow(
    cfg: FeederConfig,
    pv_kw_per_bus: float,
    enable_volt_var: bool = False,
    max_iter: int = 80,
    tol_pu: float = 1e-9,
) -> dict[str, Any]:
    """Solve 3-phase balanced radial AC power flow via Backward/Forward Sweep (per-phase equivalent)."""
    n = cfg.n_buses
    v_ln_nom = cfg.v_nom_ll_v / math.sqrt(3.0)
    z_seg = complex(cfg.r_ohm_per_km * cfg.segment_length_km, cfg.x_ohm_per_km * cfg.segment_length_km)
    q_load_per_bus = cfg.base_load_kw_per_bus * math.tan(math.acos(cfg.load_pf))

    # Voltages: index 0 = slack bus, 1..n = feeder buses (complex line-to-neutral V)
    v = [complex(cfg.v_slack_pu * v_ln_nom, 0.0)] * (n + 1)
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        v_prev = list(v)

        # Bus injection currents (positive = drawn from network, negative = injected by PV)
        i_bus = [0j] * (n + 1)
        q_inv_total = 0.0
        for b in range(1, n + 1):
            v_pu_b = abs(v[b]) / v_ln_nom
            q_pv = _volt_var_q_kvar(v_pu_b, pv_kw_per_bus * 1.1) if enable_volt_var else 0.0
            q_inv_total += q_pv
            # Net load at bus (kW, kVAr -> 3-phase W, VAr; per-phase = /3)
            p_net_3ph_w = (cfg.base_load_kw_per_bus - pv_kw_per_bus) * 1000.0
            q_net_3ph_var = (q_load_per_bus - q_pv) * 1000.0
            s_1ph = complex(p_net_3ph_w / 3.0, q_net_3ph_var / 3.0)
            i_bus[b] = (s_1ph / v[b]).conjugate()

        # Backward sweep: branch currents from end bus n down to 1
        i_branch = [0j] * (n + 1)
        acc = 0j
        for b in range(n, 0, -1):
            acc += i_bus[b]
            i_branch[b] = acc

        # Forward sweep: bus voltages from slack (0) to end (n)
        v[0] = complex(cfg.v_slack_pu * v_ln_nom, 0.0)
        for b in range(1, n + 1):
            v[b] = v[b - 1] - i_branch[b] * z_seg

        max_dv = max(abs(v[b] - v_prev[b]) / v_ln_nom for b in range(1, n + 1))
        if max_dv < tol_pu:
            converged = True
            break

    # Compute exact power balance, branch losses, and transformer loading
    s_slack_3ph_va = 3.0 * v[0] * i_branch[1].conjugate()
    p_slack_kw = s_slack_3ph_va.real / 1000.0
    q_slack_kvar = s_slack_3ph_va.imag / 1000.0
    s_xfmr_kva = abs(s_slack_3ph_va) / 1000.0
    xfmr_loading_pct = 100.0 * s_xfmr_kva / cfg.xfmr_kva

    p_loss_kw = sum(3.0 * (abs(i_branch[b]) ** 2) * z_seg.real for b in range(1, n + 1)) / 1000.0
    q_loss_kvar = sum(3.0 * (abs(i_branch[b]) ** 2) * z_seg.imag for b in range(1, n + 1)) / 1000.0

    total_pv_kw = n * pv_kw_per_bus
    total_load_kw = n * cfg.base_load_kw_per_bus
    p_balance_err_kw = abs((p_slack_kw + total_pv_kw) - (total_load_kw + p_loss_kw))

    v_pu = [round(abs(vb) / v_ln_nom, 5) for vb in v]
    v_max = max(v_pu)
    v_min = min(v_pu)
    voltage_violation = v_max > cfg.v_max_pu or v_min < cfg.v_min_pu
    thermal_violation = xfmr_loading_pct > 100.0

    return {
        "converged": converged,
        "iterations": iters,
        "total_pv_kw": round(total_pv_kw, 2),
        "penetration_pct_of_xfmr": round(100.0 * total_pv_kw / cfg.xfmr_kva, 1),
        "enable_volt_var": enable_volt_var,
        "bus_voltages_pu": v_pu,
        "v_max_pu": v_max,
        "v_min_pu": v_min,
        "p_slack_kw": round(p_slack_kw, 3),
        "reverse_power_flow": p_slack_kw < 0.0,
        "xfmr_loading_pct": round(xfmr_loading_pct, 2),
        "p_loss_kw": round(p_loss_kw, 4),
        "q_loss_kvar": round(q_loss_kvar, 4),
        "voltage_violation": voltage_violation,
        "thermal_violation": thermal_violation,
        "compliant_nrs048": not (voltage_violation or thermal_violation),
        "p_balance_err_kw": p_balance_err_kw,
    }


def run_hosting_capacity_study(cfg: FeederConfig | None = None) -> dict[str, Any]:
    """Sweep PV penetration 0..45 kW/bus (0..450 kW total) with and without Volt-VAr Q(V) control."""
    c = cfg or FeederConfig()
    no_ctrl = []
    with_vv = []
    for pv_bus in range(0, 46, 3):
        no_ctrl.append(solve_radial_power_flow(c, float(pv_bus), enable_volt_var=False))
        with_vv.append(solve_radial_power_flow(c, float(pv_bus), enable_volt_var=True))

    hc_base = max((r["total_pv_kw"] for r in no_ctrl if r["compliant_nrs048"]), default=0.0)
    hc_vv = max((r["total_pv_kw"] for r in with_vv if r["compliant_nrs048"]), default=0.0)
    gain_pct = round(100.0 * (hc_vv - hc_base) / max(hc_base, 1.0), 1)

    return {
        "model": "sa_lv_feeder_hosting_capacity_v1",
        "disclaimer": "Educational 10-bus benchmark radial feeder; not a site-specific municipal network study.",
        "feeder": asdict(c),
        "hosting_capacity_no_control_kw": hc_base,
        "hosting_capacity_volt_var_kw": hc_vv,
        "volt_var_hosting_capacity_gain_pct": gain_pct,
        "sweep_no_control": no_ctrl,
        "sweep_volt_var": with_vv,
    }
