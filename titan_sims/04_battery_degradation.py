"""
04_battery_degradation.py
LiFePO4 (LFP) Calendar + Cycle Aging Model (10-Year SA Load-Shedding Projection).

Models Arrhenius temperature dependence, SOC calendar stress, and Depth-of-Discharge (DoD)
cycle aging over 10 years for South African stationary BESS installations:
  - Case A: Climate-controlled Johannesburg room (25 deg C, 80% DoD, 1.5 cycles/day)
  - Case B: Unconditioned hot garage / Limpopo (38 deg C, 80% DoD, 1.5 cycles/day)
  - Case C: Climate-controlled gentle cycling (25 deg C, 60% DoD, 1.5 cycles/day)
"""

from __future__ import annotations

import math
from typing import Any

R_GAS = 8.314462618  # J / (mol * K)


def _arrhenius_factor(temp_c: float, ea_j_mol: float, t_ref_c: float = 25.0) -> float:
    t_k = temp_c + 273.15
    t_ref_k = t_ref_c + 273.15
    return math.exp(-(ea_j_mol / R_GAS) * (1.0 / t_k - 1.0 / t_ref_k))


def _project_case(
    name: str,
    temp_c: float,
    dod: float,
    cycles_per_day: float,
    avg_soc: float,
    cfg: dict[str, float],
) -> dict[str, Any]:
    years = int(cfg["horizon_years"])
    ea_cal = cfg["ea_cal_j_mol"]
    ea_cyc = cfg["ea_cyc_j_mol"]
    k_cal = cfg["k_cal_pct_sqrt_day"]
    k_cyc = cfg["k_cyc_pct_power"]
    z_cyc = cfg["z_cyc_exp"]
    beta_dod = cfg["beta_dod"]

    arr_cal = _arrhenius_factor(temp_c, ea_cal)
    arr_cyc = _arrhenius_factor(temp_c, ea_cyc)
    soc_stress = 0.75 + 0.5 * avg_soc  # higher average SOC increases SEI growth

    year_axis: list[float] = []
    soh_arr: list[float] = []
    q_cal_arr: list[float] = []
    q_cyc_arr: list[float] = []
    eol_year: float | None = None

    # Monthly steps for smooth 10-year projection
    n_months = years * 12
    for m in range(n_months + 1):
        t_yr = m / 12.0
        t_days = t_yr * 365.25
        n_cycles = cycles_per_day * t_days
        efc = n_cycles * dod  # Equivalent Full Cycles

        q_cal = k_cal * arr_cal * soc_stress * math.sqrt(t_days)
        q_cyc = k_cyc * arr_cyc * (dod**beta_dod) * (efc**z_cyc) if efc > 0 else 0.0
        soh = max(0.0, 100.0 - q_cal - q_cyc)

        if eol_year is None and soh <= 80.0:
            eol_year = round(t_yr, 2)

        if m % 3 == 0:  # Quarterly samples for clean charting (41 points)
            year_axis.append(round(t_yr, 2))
            soh_arr.append(round(soh, 2))
            q_cal_arr.append(round(q_cal, 2))
            q_cyc_arr.append(round(q_cyc, 2))

    return {
        "name": name,
        "temp_c": temp_c,
        "dod": dod,
        "arrhenius_cal_factor": arr_cal,
        "arrhenius_cyc_factor": arr_cyc,
        "soh_year5_pct": soh_arr[len(soh_arr) // 2],
        "soh_year10_pct": soh_arr[-1],
        "q_cal_year10_pct": q_cal_arr[-1],
        "q_cyc_year10_pct": q_cyc_arr[-1],
        "eol_80pct_year": eol_year if eol_year is not None else ">10.0",
        "series": {
            "year": year_axis,
            "soh_pct": soh_arr,
        },
    }


def run_simulation(params: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg: dict[str, float] = {
        "horizon_years": 10,
        "cycles_per_day": 1.5,
        "avg_soc": 0.55,
        "ea_cal_j_mol": 24_500.0,
        "ea_cyc_j_mol": 31_500.0,
        "k_cal_pct_sqrt_day": 0.115,
        "k_cyc_pct_power": 0.075,
        "z_cyc_exp": 0.58,
        "beta_dod": 0.45,
    }
    if params:
        cfg.update(params)

    c_jhb = _project_case("JHB 25C / 80% DoD", 25.0, 0.80, cfg["cycles_per_day"], cfg["avg_soc"], cfg)
    c_hot = _project_case("Hot Garage 38C / 80% DoD", 38.0, 0.80, cfg["cycles_per_day"], cfg["avg_soc"], cfg)
    c_gentle = _project_case("JHB 25C / 60% DoD", 25.0, 0.60, cfg["cycles_per_day"], cfg["avg_soc"], cfg)

    # Exact Arrhenius ratio analytical check
    expected_arr_ratio = math.exp(
        -(cfg["ea_cyc_j_mol"] / R_GAS) * (1.0 / (38.0 + 273.15) - 1.0 / (25.0 + 273.15))
    )
    actual_arr_ratio = c_hot["arrhenius_cyc_factor"] / c_jhb["arrhenius_cyc_factor"]

    def _is_monotone_non_increasing(vals: list[float]) -> bool:
        return all(vals[i + 1] <= vals[i] + 1e-12 for i in range(len(vals) - 1))

    checks = {
        "arrhenius_ratio_exact": abs(actual_arr_ratio - expected_arr_ratio) < 1e-12,
        "soh_monotone_decreasing": (
            _is_monotone_non_increasing(c_jhb["series"]["soh_pct"])
            and _is_monotone_non_increasing(c_hot["series"]["soh_pct"])
            and _is_monotone_non_increasing(c_gentle["series"]["soh_pct"])
        ),
        "higher_temp_accelerates_aging": c_hot["soh_year10_pct"] < c_jhb["soh_year10_pct"],
        "lower_dod_preserves_soh": c_gentle["soh_year10_pct"] > c_jhb["soh_year10_pct"],
        "soh_within_physical_bounds": 0.0 <= c_hot["soh_year10_pct"] <= 100.0,
    }

    return {
        "id": "04_battery_degradation",
        "title": "LiFePO4 BESS Calendar + Cycle Aging (10-Year SA Projection)",
        "domain": "Electrochemical Storage & Reliability",
        "standard": "IEC 62620 / Wang et al. LFP Semi-Empirical Model",
        "summary": (
            f"At 1.5 cycles/day, JHB 25C (80% DoD) retains {c_jhb['soh_year10_pct']}% SOH at Year 10, "
            f"while 38C unconditioned storage drops to {c_hot['soh_year10_pct']}% SOH "
            f"(EoL 80% at Year {c_hot['eol_80pct_year']}); limiting DoD to 60% lifts Year-10 SOH to {c_gentle['soh_year10_pct']}%."
        ),
        "parameters": cfg,
        "equations": [
            "Q_cal(t, T, SOC) = k_cal * exp(-(E_a,cal/R)*(1/T - 1/T_ref)) * (0.75 + 0.5*SOC) * sqrt(t_days)",
            "Q_cyc(EFC, DoD, T) = k_cyc * exp(-(E_a,cyc/R)*(1/T - 1/T_ref)) * DoD^beta * EFC^z",
            "SOH(t) = 100% - Q_cal(t) - Q_cyc(t)",
        ],
        "assumptions": [
            "LiFePO4 cathode / graphite anode SEI-dominated calendar fade (sqrt(t)) and power-law cycle fade.",
            "Activation energies E_a,cal = 24.5 kJ/mol, E_a,cyc = 31.5 kJ/mol referenced to 25 deg C (298.15 K).",
            "Constant 1.5 Eskom load-shedding cycles/day at 0.5C nominal rate.",
        ],
        "metrics": {
            "jhb_25c_80dod_yr10_soh_pct": c_jhb["soh_year10_pct"],
            "hot_38c_80dod_yr10_soh_pct": c_hot["soh_year10_pct"],
            "jhb_25c_60dod_yr10_soh_pct": c_gentle["soh_year10_pct"],
            "hot_38c_eol_80pct_year": c_hot["eol_80pct_year"],
            "arrhenius_38c_vs_25c_cyc_ratio": round(actual_arr_ratio, 4),
        },
        "cases": {"jhb_25c_80dod": c_jhb, "hot_38c_80dod": c_hot, "jhb_25c_60dod": c_gentle},
        "series": {
            "x_label": "Service Life (Years)",
            "y_label": "State of Health (%)",
            "x": c_jhb["series"]["year"],
            "traces": [
                {"name": "JHB 25C / 60% DoD", "y": c_gentle["series"]["soh_pct"], "color": "#10b981"},
                {"name": "JHB 25C / 80% DoD", "y": c_jhb["series"]["soh_pct"], "color": "#38bdf8"},
                {"name": "Hot Garage 38C / 80% DoD", "y": c_hot["series"]["soh_pct"], "color": "#ef4444"},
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
