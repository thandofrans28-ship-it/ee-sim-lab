"""
01_solar_bess_microgrid.py
PV + BESS Microgrid Dispatch under Eskom Stage 4 & Stage 6 Load-Shedding (South Africa).

Models a 24-hour (15-minute resolution) Johannesburg commercial/residential hybrid
microgrid with PV generation, LiFePO4 BESS, and bidirectional inverter efficiency.
Verifies strict conservation of energy, SOC bounds, and zero grid import during outages.
"""

from __future__ import annotations

import math
from typing import Any


def _build_grid_availability(n_steps: int, outage_windows_h: list[tuple[float, float]]) -> list[int]:
    """Return 1 when Eskom grid is UP, 0 when load-shedding is active."""
    dt_h = 24.0 / n_steps
    avail = []
    for k in range(n_steps):
        t_mid = (k + 0.5) * dt_h
        is_down = any(start <= t_mid < end for start, end in outage_windows_h)
        avail.append(0 if is_down else 1)
    return avail


def _pv_and_load_kw(t_mid: float, pv_peak_kw: float) -> tuple[float, float]:
    # Johannesburg clear-sky PV profile (sunrise 06:00, sunset 18:00, temp derate 0.88)
    if 6.0 <= t_mid <= 18.0:
        irrad = math.sin(math.pi * (t_mid - 6.0) / 12.0) ** 1.15
        pv_kw = pv_peak_kw * 0.88 * irrad
    else:
        pv_kw = 0.0

    # SA commercial/residential diurnal load profile (kW)
    base_kw = 1.6
    morning_peak = 2.8 * math.exp(-0.5 * ((t_mid - 7.5) / 1.4) ** 2)
    midday_work = 2.4 * math.exp(-0.5 * ((t_mid - 13.0) / 2.8) ** 2)
    evening_peak = 4.6 * math.exp(-0.5 * ((t_mid - 19.5) / 1.8) ** 2)
    return pv_kw, base_kw + morning_peak + midday_work + evening_peak


def _outage_reserve_kwh(grid_up: list[int], params: dict[str, float]) -> list[float]:
    """Battery energy above SOC_min needed at the start of each step for the outages still to come."""
    n_steps = len(grid_up)
    dt_h = 24.0 / n_steps
    p_max = params["bess_p_max_kw"]
    usable = (params["soc_max"] - params["soc_min"]) * params["bess_cap_kwh"]
    reserve = [0.0] * (n_steps + 1)
    for k in reversed(range(n_steps)):
        pv_kw, load_kw = _pv_and_load_kw((k + 0.5) * dt_h, params["pv_peak_kw"])
        net_kw = pv_kw - load_kw
        need = reserve[k + 1]
        if net_kw >= 0.0:
            need -= min(net_kw, p_max) * params["eta_chg"] * dt_h
        elif grid_up[k] == 0:
            need += min(-net_kw, p_max) / params["eta_dis"] * dt_h
        reserve[k] = min(max(need, 0.0), usable)
    return reserve


def _simulate_scenario(
    name: str,
    outage_windows_h: list[tuple[float, float]],
    params: dict[str, float],
) -> dict[str, Any]:
    n_steps = int(params["n_steps"])
    dt_h = 24.0 / n_steps
    pv_peak_kw = params["pv_peak_kw"]
    bess_cap_kwh = params["bess_cap_kwh"]
    bess_p_max_kw = params["bess_p_max_kw"]
    soc_min = params["soc_min"]
    soc_max = params["soc_max"]
    soc_init = params["soc_init"]
    eta_chg = params["eta_chg"]
    eta_dis = params["eta_dis"]

    grid_up = _build_grid_availability(n_steps, outage_windows_h)
    reserve = _outage_reserve_kwh(grid_up, params)

    soc = soc_init
    times_h: list[float] = []
    pv_kw_arr: list[float] = []
    load_kw_arr: list[float] = []
    bess_kw_arr: list[float] = []  # +discharge, -charge (AC side)
    grid_kw_arr: list[float] = []
    curtail_kw_arr: list[float] = []
    unserved_kw_arr: list[float] = []
    soc_arr: list[float] = []

    e_pv = 0.0
    e_load = 0.0
    e_served = 0.0
    e_unserved = 0.0
    e_unserved_no_bess = 0.0
    e_grid_import = 0.0
    e_curtail = 0.0
    e_bess_chg_ac = 0.0
    e_bess_dis_ac = 0.0
    max_step_balance_err = 0.0
    grid_import_during_outage = 0.0

    for k in range(n_steps):
        t = k * dt_h
        t_mid = (k + 0.5) * dt_h
        times_h.append(round(t, 2))

        pv_kw, load_kw = _pv_and_load_kw(t_mid, pv_peak_kw)

        # Baseline unserved energy without BESS
        if grid_up[k] == 0:
            e_unserved_no_bess += max(0.0, load_kw - pv_kw) * dt_h

        net_kw = pv_kw - load_kw  # >0 surplus, <0 deficit
        bess_chg_ac = 0.0
        bess_dis_ac = 0.0
        grid_imp = 0.0
        curtail = 0.0
        unserved = 0.0

        if net_kw >= 0.0:
            # Surplus PV charges BESS up to power limit and SOC_max
            max_e_in_dc = (soc_max - soc) * bess_cap_kwh
            max_p_chg_ac = min(bess_p_max_kw, max_e_in_dc / (eta_chg * dt_h))
            bess_chg_ac = min(net_kw, max(0.0, max_p_chg_ac))
            soc += (bess_chg_ac * eta_chg * dt_h) / bess_cap_kwh
            curtail = net_kw - bess_chg_ac
        else:
            deficit_kw = -net_kw
            # Discharge BESS to cover deficit; while the grid is up, keep what the coming outages need
            max_e_out_dc = (soc - soc_min) * bess_cap_kwh
            if grid_up[k] == 1:
                max_e_out_dc -= reserve[k + 1]
            max_p_dis_ac = min(bess_p_max_kw, (max_e_out_dc * eta_dis) / dt_h)
            bess_dis_ac = min(deficit_kw, max(0.0, max_p_dis_ac))
            soc -= (bess_dis_ac / eta_dis) * dt_h / bess_cap_kwh
            rem_deficit = deficit_kw - bess_dis_ac
            if rem_deficit > 0.0:
                if grid_up[k] == 1:
                    grid_imp = rem_deficit
                else:
                    unserved = rem_deficit

        # Optional grid top-up when grid is UP before evening peak if SOC < 0.55
        if grid_up[k] == 1 and 14.0 <= t_mid < 17.0 and soc < 0.55 and bess_chg_ac == 0.0 and bess_dis_ac == 0.0:
            max_e_in_dc = (0.55 - soc) * bess_cap_kwh
            grid_chg = min(bess_p_max_kw * 0.5, max_e_in_dc / (eta_chg * dt_h))
            bess_chg_ac += grid_chg
            grid_imp += grid_chg
            soc += (grid_chg * eta_chg * dt_h) / bess_cap_kwh

        # Clamp numerical noise only at 1e-12
        if abs(soc - soc_min) < 1e-12:
            soc = soc_min
        if abs(soc - soc_max) < 1e-12:
            soc = soc_max

        load_served = load_kw - unserved
        # AC bus power balance: PV + Grid + BESS_dis == Load_served + BESS_chg + Curtail
        step_err = abs((pv_kw + grid_imp + bess_dis_ac) - (load_served + bess_chg_ac + curtail))
        max_step_balance_err = max(max_step_balance_err, step_err)

        if grid_up[k] == 0:
            grid_import_during_outage += grid_imp * dt_h

        e_pv += pv_kw * dt_h
        e_load += load_kw * dt_h
        e_served += load_served * dt_h
        e_unserved += unserved * dt_h
        e_grid_import += grid_imp * dt_h
        e_curtail += curtail * dt_h
        e_bess_chg_ac += bess_chg_ac * dt_h
        e_bess_dis_ac += bess_dis_ac * dt_h

        pv_kw_arr.append(round(pv_kw, 3))
        load_kw_arr.append(round(load_kw, 3))
        bess_kw_arr.append(round(bess_dis_ac - bess_chg_ac, 3))
        grid_kw_arr.append(round(grid_imp, 3))
        curtail_kw_arr.append(round(curtail, 3))
        unserved_kw_arr.append(round(unserved, 3))
        soc_arr.append(round(soc * 100.0, 2))

    # Global AC energy balance & internal battery energy balance
    ac_balance_residual_kwh = abs(
        (e_pv + e_grid_import + e_bess_dis_ac) - (e_served + e_bess_chg_ac + e_curtail)
    )
    bess_internal_delta_kwh = (soc - soc_init) * bess_cap_kwh
    bess_expected_delta_kwh = e_bess_chg_ac * eta_chg - (e_bess_dis_ac / eta_dis)
    bess_balance_residual_kwh = abs(bess_internal_delta_kwh - bess_expected_delta_kwh)

    self_sufficiency_pct = 100.0 * (1.0 - e_grid_import / e_load) if e_load > 0 else 0.0
    survivability_pct = 100.0 * (e_served / e_load) if e_load > 0 else 100.0

    return {
        "name": name,
        "outage_hours": sum(b - a for a, b in outage_windows_h),
        "pv_generation_kwh": round(e_pv, 3),
        "total_load_kwh": round(e_load, 3),
        "load_served_kwh": round(e_served, 3),
        "unserved_energy_kwh": round(e_unserved, 4),
        "unserved_without_bess_kwh": round(e_unserved_no_bess, 3),
        "grid_import_kwh": round(e_grid_import, 3),
        "pv_curtailed_or_exported_kwh": round(e_curtail, 3),
        "bess_charge_ac_kwh": round(e_bess_chg_ac, 3),
        "bess_discharge_ac_kwh": round(e_bess_dis_ac, 3),
        "soc_min_reached_pct": round(min(soc_arr), 2),
        "soc_max_reached_pct": round(max(soc_arr), 2),
        "soc_end_pct": round(soc * 100.0, 2),
        "self_sufficiency_pct": round(self_sufficiency_pct, 2),
        "survivability_pct": round(survivability_pct, 2),
        "ac_balance_residual_kwh": ac_balance_residual_kwh,
        "bess_balance_residual_kwh": bess_balance_residual_kwh,
        "max_step_balance_err_kw": max_step_balance_err,
        "grid_import_during_outage_kwh": grid_import_during_outage,
        "series": {
            "time_h": times_h,
            "pv_kw": pv_kw_arr,
            "load_kw": load_kw_arr,
            "bess_kw": bess_kw_arr,
            "grid_kw": grid_kw_arr,
            "soc_pct": soc_arr,
            "grid_up": grid_up,
        },
    }


def run_simulation(params: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg: dict[str, float] = {
        "n_steps": 96,
        "pv_peak_kw": 15.0,
        "bess_cap_kwh": 30.0,
        "bess_p_max_kw": 10.0,
        "soc_min": 0.15,
        "soc_max": 0.95,
        "soc_init": 0.55,
        "eta_chg": 0.94,
        "eta_dis": 0.94,
    }
    if params:
        cfg.update(params)

    # Realistic Eskom Stage 4 (5h) and Stage 6 (10h) blocks
    stage4_windows = [(6.0, 8.5), (18.0, 20.5)]
    stage6_windows = [(2.0, 4.5), (10.0, 12.5), (18.0, 20.5), (21.5, 24.0)]

    s4 = _simulate_scenario("Stage 4 Load-Shedding (5h)", stage4_windows, cfg)
    s6 = _simulate_scenario("Stage 6 Load-Shedding (10h)", stage6_windows, cfg)

    checks = {
        "ac_energy_conservation_stage4": s4["ac_balance_residual_kwh"] < 1e-9,
        "ac_energy_conservation_stage6": s6["ac_balance_residual_kwh"] < 1e-9,
        "bess_energy_conservation_stage4": s4["bess_balance_residual_kwh"] < 1e-9,
        "bess_energy_conservation_stage6": s6["bess_balance_residual_kwh"] < 1e-9,
        "soc_bounds_respected": (
            s4["soc_min_reached_pct"] >= cfg["soc_min"] * 100.0 - 1e-6
            and s4["soc_max_reached_pct"] <= cfg["soc_max"] * 100.0 + 1e-6
            and s6["soc_min_reached_pct"] >= cfg["soc_min"] * 100.0 - 1e-6
            and s6["soc_max_reached_pct"] <= cfg["soc_max"] * 100.0 + 1e-6
        ),
        "zero_grid_import_during_outages": (
            s4["grid_import_during_outage_kwh"] == 0.0
            and s6["grid_import_during_outage_kwh"] == 0.0
        ),
        "full_stage4_survivability": s4["survivability_pct"] == 100.0,
        "bess_reduces_stage6_unserved_energy": s6["unserved_energy_kwh"] < s6["unserved_without_bess_kwh"],
    }

    return {
        "id": "01_solar_bess_microgrid",
        "title": "PV + BESS Microgrid Dispatch (Eskom Stage 4 & 6)",
        "domain": "Microgrids & Energy Storage",
        "standard": "NRS 097-2-1 / IEEE 1547",
        "summary": (
            f"15 kWp PV + 30 kWh BESS achieves {s4['survivability_pct']}% load survivability "
            f"under Stage 4 and {s6['survivability_pct']}% under Stage 6 (reducing unserved "
            f"energy from {s6['unserved_without_bess_kwh']} kWh to {s6['unserved_energy_kwh']} kWh)."
        ),
        "parameters": cfg,
        "equations": [
            "P_PV(t) + P_grid(t) + P_BESS,dis(t) = P_load,served(t) + P_BESS,chg(t) + P_curtail(t)",
            "SOC(t+dt) = SOC(t) + (eta_chg * P_BESS,chg - P_BESS,dis / eta_dis) * dt / E_cap",
            "SOC_min <= SOC(t) <= SOC_max,   P_grid(t) = 0 during load-shedding blocks",
        ],
        "assumptions": [
            "Johannesburg clear-sky solar profile with 12% thermal/soiling derate.",
            "Constant bidirectional inverter efficiency (94% charge, 94% discharge, 88.36% RTE).",
            "Controller knows the published load-shedding schedule and the day's PV and load exactly (no forecast error).",
            "One day only, starting at 55% charge and ending at the 15% minimum: a second such day starting at 15% would not be fully covered.",
            "15-minute quasi-steady-state dispatch resolution (96 steps/day).",
        ],
        "metrics": {
            "stage4_survivability_pct": s4["survivability_pct"],
            "stage4_self_sufficiency_pct": s4["self_sufficiency_pct"],
            "stage4_grid_import_kwh": s4["grid_import_kwh"],
            "stage6_survivability_pct": s6["survivability_pct"],
            "stage6_unserved_kwh": s6["unserved_energy_kwh"],
            "stage6_unserved_no_bess_kwh": s6["unserved_without_bess_kwh"],
            "pv_daily_yield_kwh": s6["pv_generation_kwh"],
            "max_energy_residual_kwh": max(
                s4["ac_balance_residual_kwh"],
                s6["ac_balance_residual_kwh"],
                s4["bess_balance_residual_kwh"],
                s6["bess_balance_residual_kwh"],
            ),
        },
        "scenarios": {"stage4": s4, "stage6": s6},
        "series": {
            "x_label": "Time (hours)",
            "y_label": "Power (kW) / SOC (%)",
            "x": s6["series"]["time_h"],
            "traces": [
                {"name": "PV Generation (kW)", "y": s6["series"]["pv_kw"], "color": "#f59e0b"},
                {"name": "Load Demand (kW)", "y": s6["series"]["load_kw"], "color": "#38bdf8"},
                {"name": "BESS Power (kW)", "y": s6["series"]["bess_kw"], "color": "#10b981"},
                {"name": "SOC (%) / 10", "y": [round(v / 10.0, 2) for v in s6["series"]["soc_pct"]], "color": "#a855f7"},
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
