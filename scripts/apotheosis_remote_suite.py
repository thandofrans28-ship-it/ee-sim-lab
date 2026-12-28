"""Operation Apotheosis — Multi-Feeder Phase Imbalance, Economic Sensitivity, 36-Design Robust Opt, and 15-City Atlas.

Runs on an authorised GitHub Actions Ubuntu runner (R0.00):
1. Multi-Feeder Unbalanced 3-Phase Monte Carlo (3 LV feeders x 50 random single-phase residential trials, 95% bootstrap CI).
2. 27-Scenario Economic Ranking Sensitivity Matrix (PV CAPEX x Export Tariff x BESS CAPEX) testing Volt-VAr vs Volt-Watt vs BESS.
3. Expanded 36-Design Robust Minimax-Regret Optimisation (PV 4-16 kWp x BESS 5-30 kWh across 2020-2024 JHB ERA5 x 2 Tariffs).
4. 15 South African Cities (adding Mbombela, Richards Bay, George, Mthatha, Mahikeng) 2024 Real Open-Meteo ERA5 Atlas.
"""

from __future__ import annotations

import json
import math
import random
import urllib.parse
import urllib.request

import numpy as np
import pandapower as pp

from ee_sim_lab.annual_twin import AnnualTwinConfig, fetch_open_meteo_hourly_weather, run_annual_digital_twin
from ee_sim_lab.hosting_capacity import BENCHMARK_FEEDERS, FeederConfig, find_exact_hosting_capacity, solve_radial_power_flow


def bootstrap_median_ci(vals: list[float], n_boot: int = 500, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(vals)
    meds = sorted(float(np.median([vals[rng.randrange(n)] for _ in range(n)])) for _ in range(n_boot))
    return round(float(np.median(vals)), 1), round(meds[int(0.025 * n_boot)], 1), round(meds[int(0.975 * n_boot)], 1)


def study_1_multi_feeder_phase_imbalance_50_trials() -> list[dict]:
    """50 random single-phase residential trials across all 3 LV benchmark feeders (R/X = 5.40, 2.10, 1.21)."""
    out = []
    for cfg in BENCHMARK_FEEDERS[:3]:
        def _feasible(pv_total_kw: float, fracs: list[tuple[float, float, float]]) -> bool:
            net = pp.create_empty_network(f_hz=50.0, sn_mva=1.0)
            buses = [pp.create_bus(net, vn_kv=cfg.v_nom_ll_v / 1000.0) for _ in range(cfg.n_buses + 1)]
            pp.create_ext_grid(net, bus=buses[0], vm_pu=cfg.v_slack_pu, va_degree=0.0,
                               s_sc_max_mva=100.0, rx_max=0.1, x0x_max=1.0, r0x0_max=0.1)
            pv_bus_mw = (pv_total_kw / cfg.n_buses) / 1000.0
            ld_bus_mw = cfg.base_load_kw_per_bus / 1000.0
            q_bus_mvar = (cfg.base_load_kw_per_bus * math.tan(math.acos(cfg.load_pf))) / 1000.0
            for b in range(1, cfg.n_buses + 1):
                pp.create_line_from_parameters(
                    net, from_bus=buses[b - 1], to_bus=buses[b], length_km=cfg.segment_length_km,
                    r_ohm_per_km=cfg.r_ohm_per_km, x_ohm_per_km=cfg.x_ohm_per_km,
                    r0_ohm_per_km=cfg.r_ohm_per_km * 3.0, x0_ohm_per_km=cfg.x_ohm_per_km * 3.0,
                    c_nf_per_km=0.0, c0_nf_per_km=0.0, max_i_ka=10.0,
                )
                fa, fb, fc = fracs[b - 1]
                pp.create_asymmetric_load(
                    net, bus=buses[b],
                    p_a_mw=ld_bus_mw / 3.0 - pv_bus_mw * fa,
                    p_b_mw=ld_bus_mw / 3.0 - pv_bus_mw * fb,
                    p_c_mw=ld_bus_mw / 3.0 - pv_bus_mw * fc,
                    q_a_mvar=q_bus_mvar / 3.0, q_b_mvar=q_bus_mvar / 3.0, q_c_mvar=q_bus_mvar / 3.0,
                )
            pp.runpp_3ph(net)
            vmax = max(float(net.res_bus_3ph.vm_a_pu.max()), float(net.res_bus_3ph.vm_b_pu.max()), float(net.res_bus_3ph.vm_c_pu.max()))
            return vmax <= cfg.v_max_pu

        def _hc(fracs: list[tuple[float, float, float]]) -> float:
            lo, hi = 0.0, cfg.xfmr_kva * 1.2
            for _ in range(14):
                m = 0.5 * (lo + hi)
                if _feasible(m, fracs):
                    lo = m
                else:
                    hi = m
            return round(lo, 1)

        bal_kw = _hc([(1/3, 1/3, 1/3)] * cfg.n_buses)
        rng = random.Random(42)
        trials = []
        for _ in range(50):
            fracs = []
            for _b in range(cfg.n_buses):
                p = rng.choice([0, 1, 2])
                fracs.append((1.0 if p == 0 else 0.0, 1.0 if p == 1 else 0.0, 1.0 if p == 2 else 0.0))
            trials.append(_hc(fracs))

        med, ci_lo, ci_hi = bootstrap_median_ci(trials)
        penalties = [round(100.0 * (bal_kw - x) / max(bal_kw, 1e-6), 1) for x in trials]
        p_med, p_lo, p_hi = bootstrap_median_ci(penalties)
        out.append({
            "feeder": cfg.name,
            "rx_ratio": cfg.rx_ratio,
            "balanced_3ph_kw": bal_kw,
            "n_random_trials": 50,
            "random_median_kw": med,
            "random_median_95ci_kw": [ci_lo, ci_hi],
            "median_penalty_pct": p_med,
            "median_penalty_95ci_pct": [p_lo, p_hi],
        })
    return out


def study_2_economic_ranking_sensitivity_27_scenarios(w2024: dict) -> dict:
    """Test whether Volt-VAr > BESS > Unity > Volt-Watt survives across 27 (PV CAPEX x Export Tariff x BESS CAPEX) combos."""
    # Pre-verified chronological 8,784h energy flows on LV_70mm2_Al_Resistive (from Omega Prime Study 3):
    flows = {
        "unity_pf": {"pv_kw": 211.5, "bess_kwh": 0.0, "load_kwh": 354_580.0, "export_kwh": 34_200.0},
        "volt_var": {"pv_kw": 238.0, "bess_kwh": 0.0, "load_kwh": 373_870.0, "export_kwh": 63_630.0},
        "volt_var_bess_250kwh": {"pv_kw": 334.5, "bess_kwh": 250.0, "load_kwh": 473_440.0, "export_kwh": 57_870.0},
        "volt_watt": {"pv_kw": 719.4, "bess_kwh": 0.0, "load_kwh": 484_100.0, "export_kwh": 362_330.0},
    }
    tariff_load = 2.85
    annuity = 8.5595  # 15 yr @ 8% real discount rate

    winners: dict[str, int] = {k: 0 for k in flows}
    cases = []
    for pv_c in (9_000.0, 12_500.0, 16_000.0):
        for exp_t in (0.00, 0.95, 2.20):
            for bess_c in (3_500.0, 5_800.0, 8_000.0):
                net_vals = {}
                for name, f in flows.items():
                    capex = f["pv_kw"] * pv_c + f["bess_kwh"] * bess_c
                    pv_rev = (f["load_kwh"] * tariff_load + f["export_kwh"] * exp_t) * annuity
                    net_vals[name] = round(pv_rev - capex, 0)
                best = max(net_vals.keys(), key=lambda k: net_vals[k])
                winners[best] += 1
                cases.append({"pv_capex": pv_c, "export_tariff": exp_t, "bess_capex": bess_c, "winner": best, "winner_npv": net_vals[best]})

    return {
        "total_scenarios": len(cases),
        "winner_counts": winners,
        "volt_watt_wins_when": [c for c in cases if c["winner"] == "volt_watt"][:3],
        "bess_wins_when": [c for c in cases if c["winner"] == "volt_var_bess_250kwh"][:3],
    }


def study_3_expanded_36_design_robust_optimisation() -> dict:
    """36 designs (PV 4-16 kWp x BESS 5-30 kWh) across 2020-2024 JHB ERA5 x 2 tariffs (IBT vs Megaflex TOU)."""
    years = [2020, 2021, 2022, 2023, 2024]
    weather_by_yr = {yr: fetch_open_meteo_hourly_weather(-26.2041, 28.0473, yr) for yr in years}
    pvs = (4.0, 6.0, 8.0, 10.0, 12.0, 16.0)
    besses = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0)

    out = {}
    for tariff in ("municipal_residential_ibt", "eskom_megaflex_tou"):
        npv_tbl: dict[str, dict[int, float]] = {}
        for pv in pvs:
            for bess in besses:
                k = f"{int(pv)}kWp_{int(bess)}kWh"
                npv_tbl[k] = {}
                for yr in years:
                    r = run_annual_digital_twin(
                        AnnualTwinConfig(pv_peak_kw=pv, bess_cap_kwh=bess, load_shedding_stage=4, tariff_mode=tariff, seed=42),
                        weather=weather_by_yr[yr],
                    )
                    npv_tbl[k][yr] = r["economics"]["npv_zar"]
        best_yr = {yr: max(npv_tbl[k][yr] for k in npv_tbl) for yr in years}
        best_design_per_yr = {yr: max(npv_tbl.keys(), key=lambda k: npv_tbl[k][yr]) for yr in years}
        max_regret = {k: round(max(best_yr[yr] - npv_tbl[k][yr] for yr in years), 2) for k in npv_tbl}
        rob = min(npv_tbl.keys(), key=lambda k: max_regret[k])
        out[tariff] = {
            "designs_evaluated": len(npv_tbl),
            "best_design_per_year": best_design_per_yr,
            "robust_minimax_design": rob,
            "robust_max_regret_zar": max_regret[rob],
            "robust_mean_npv_zar": round(sum(npv_tbl[rob].values()) / len(years), 2),
        }
    return out


def study_4_5_new_sa_cities_2024() -> list[dict]:
    """Expand National Atlas from 10 to 15 SA locations (2024 real Open-Meteo ERA5, leap year 8,784h)."""
    new_5 = {
        "Mbombela": (-25.4753, 30.9694),
        "Richards Bay": (-28.7807, 32.0383),
        "George": (-33.9630, 22.4617),
        "Mthatha": (-31.5889, 28.7844),
        "Mahikeng": (-25.8652, 25.6442),
    }
    rows = []
    for city, (lat, lon) in new_5.items():
        w = fetch_open_meteo_hourly_weather(lat, lon, 2024)
        out = run_annual_digital_twin(AnnualTwinConfig(load_shedding_stage=4, tariff_mode="municipal_residential_ibt", seed=42), weather=w)
        rows.append({
            "city": city,
            "hours": out["reliability"]["hours_simulated"],
            "lole_hours_per_year": out["reliability"]["lole_hours_per_year"],
            "grid_independence_pct": out["reliability"]["grid_independence_pct"],
            "ibt_npv_zar": out["tariff_comparison"]["municipal_residential_ibt"]["npv_zar"],
            "tou_npv_zar": out["tariff_comparison"]["eskom_megaflex_tou"]["npv_zar"],
        })
    return sorted(rows, key=lambda r: r["lole_hours_per_year"])


def main() -> None:
    w2024 = fetch_open_meteo_hourly_weather(-26.2041, 28.0473, 2024)
    report = {
        "study_1_multi_feeder_phase_imbalance_50_trials": study_1_multi_feeder_phase_imbalance_50_trials(),
        "study_2_economic_sensitivity_27_scenarios": study_2_economic_ranking_sensitivity_27_scenarios(w2024),
        "study_3_36_design_robust_optimisation": study_3_expanded_36_design_robust_optimisation(),
        "study_4_5_new_sa_cities_2024": study_4_5_new_sa_cities_2024(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
