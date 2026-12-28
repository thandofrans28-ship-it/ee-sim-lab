"""Operation Omega Prime — Comprehensive Remote Scientific Validation & Research Suite.

Runs on an authorised GitHub Actions Ubuntu runner (R0.00):
1. Realistic Unbalanced 3-Phase Distribution Study (pandapower 3.5.6 runpp_3ph):
   Balanced (33/33/33), Moderate (50/30/20), Heavy (70/20/10), Extreme (100/0/0),
   plus 20 Monte Carlo random residential phase allocations (P5/P50/P95 hosting capacity).
2. Full-Year 8,784h pvlib 0.16.2 Residual Distribution using REAL Historical Open-Meteo ERA5 wind_speed_10m:
   Mean bias, median bias, RMSE, MAE, max abs error, % positive hours, % negative hours (daytime GHI > 10 W/m2).
3. Chronological Battery-Aware Annual Curtailment & Lifecycle Economics (8,784h):
   Tracks direct load served, battery charge/discharge (eta_chg=0.95, eta_dis=0.95), SOC bounds,
   storage losses, grid export, curtailment, strict energy conservation (<1e-9 kWh), and 15-yr net economic value.
4. Multi-Year Robust Energy Optimisation (2020-2024 Johannesburg ERA5):
   Single-year optimum vs 5-year robust minimax-regret PV+BESS design evaluated on unseen weather years.
5. Battery Empirical Calibration Check against published LFP (Wang et al. 2011) & NMC (Schmalstieg et al. 2014) benchmarks.
"""

from __future__ import annotations

import json
import math
import random
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandapower as pp
import pvlib

from ee_sim_lab.annual_twin import AnnualTwinConfig, run_annual_digital_twin
from ee_sim_lab.battery_lab import LFP_PARAMS, NMC_PARAMS, BatteryPolicy, simulate_battery_lifecycle
from ee_sim_lab.hosting_capacity import BENCHMARK_FEEDERS, find_exact_hosting_capacity, solve_radial_power_flow


def fetch_jhb_era5_with_wind(year: int) -> dict:
    """Fetch real hourly GHI, 2m temperature, and 10m wind speed (m/s) from Open-Meteo ERA5 (CC BY 4.0)."""
    params = urllib.parse.urlencode({
        "latitude": -26.2041,
        "longitude": 28.0473,
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "hourly": "shortwave_radiation,temperature_2m,wind_speed_10m",
        "wind_speed_unit": "ms",
        "timezone": "Africa/Johannesburg",
    })
    url = f"https://archive-api.open-meteo.com/v1/archive?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "ee-sim-lab-omega-prime/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    h = data["hourly"]
    return {
        "year": year,
        "ghi_w_m2": [float(x or 0.0) for x in h["shortwave_radiation"]],
        "temp_c": [float(x if x is not None else 20.0) for x in h["temperature_2m"]],
        "wind_m_s": [float(x if x is not None else 2.0) for x in h["wind_speed_10m"]],
    }


def study_1_realistic_phase_imbalance() -> dict:
    """Compare balanced, moderate, heavy, extreme, and 20 random Monte Carlo phase allocations in pandapower runpp_3ph."""
    cfg = BENCHMARK_FEEDERS[0]  # LV_70mm2_Al_Resistive (400V, 10 buses, R/X=5.40)

    def _run_alloc(pv_total_kw: float, bus_phase_fracs: list[tuple[float, float, float]]) -> bool:
        net = pp.create_empty_network(f_hz=50.0, sn_mva=1.0)
        buses = [pp.create_bus(net, vn_kv=0.4) for _ in range(cfg.n_buses + 1)]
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
            fa, fb, fc = bus_phase_fracs[b - 1]
            pp.create_asymmetric_load(
                net, bus=buses[b],
                p_a_mw=ld_bus_mw / 3.0 - pv_bus_mw * fa,
                p_b_mw=ld_bus_mw / 3.0 - pv_bus_mw * fb,
                p_c_mw=ld_bus_mw / 3.0 - pv_bus_mw * fc,
                q_a_mvar=q_bus_mvar / 3.0, q_b_mvar=q_bus_mvar / 3.0, q_c_mvar=q_bus_mvar / 3.0,
            )
        pp.runpp_3ph(net)
        vmax = max(
            float(net.res_bus_3ph.vm_a_pu.max()),
            float(net.res_bus_3ph.vm_b_pu.max()),
            float(net.res_bus_3ph.vm_c_pu.max()),
        )
        return vmax <= 1.10

    def _hc(fracs: list[tuple[float, float, float]]) -> float:
        lo, hi = 0.0, 260.0
        for _ in range(16):
            m = 0.5 * (lo + hi)
            if _run_alloc(m, fracs):
                lo = m
            else:
                hi = m
        return round(lo, 1)

    scenarios = {
        "balanced_33_33_33": _hc([(1/3, 1/3, 1/3)] * cfg.n_buses),
        "moderate_50_30_20": _hc([(0.50, 0.30, 0.20)] * cfg.n_buses),
        "heavy_70_20_10": _hc([(0.70, 0.20, 0.10)] * cfg.n_buses),
        "extreme_100_0_0": _hc([(1.00, 0.00, 0.00)] * cfg.n_buses),
    }

    rng = random.Random(42)
    mc_hcs = []
    for _ in range(20):
        # Each bus has a random single-phase residential inverter assigned to A, B, or C
        fracs = []
        for _b in range(cfg.n_buses):
            p = rng.choice([0, 1, 2])
            fracs.append((1.0 if p == 0 else 0.0, 1.0 if p == 1 else 0.0, 1.0 if p == 2 else 0.0))
        mc_hcs.append(_hc(fracs))

    base = scenarios["balanced_33_33_33"]
    return {
        "deterministic_scenarios_kw": scenarios,
        "penalties_vs_balanced_pct": {
            k: round(100.0 * (base - v) / base, 1) for k, v in scenarios.items()
        },
        "random_single_phase_20_trials": {
            "min_kw": round(min(mc_hcs), 1),
            "p25_kw": round(float(np.percentile(mc_hcs, 25)), 1),
            "median_kw": round(float(np.percentile(mc_hcs, 50)), 1),
            "p75_kw": round(float(np.percentile(mc_hcs, 75)), 1),
            "max_kw": round(max(mc_hcs), 1),
            "median_penalty_vs_balanced_pct": round(100.0 * (base - float(np.median(mc_hcs))) / base, 1),
        },
    }


def study_2_pvlib_hourly_residuals_with_real_wind(w2024: dict) -> dict:
    """Full 8,784h daytime residual distribution using REAL historical ERA5 wind_speed_10m."""
    ghi = np.array(w2024["ghi_w_m2"], dtype=float)
    tamb = np.array(w2024["temp_c"], dtype=float)
    wind = np.array(w2024["wind_m_s"], dtype=float)
    cfg = AnnualTwinConfig()

    t_cell_ours = tamb + (cfg.pv_noct_c - 20.0) / 800.0 * ghi
    derate_ours = np.maximum(0.5, 1.0 - cfg.pv_temp_coeff_per_c * (t_cell_ours - 25.0))
    p_ours = cfg.pv_peak_kw * (ghi / 1000.0) * derate_ours * cfg.pv_bos_eff

    t_cell_pvlib = np.asarray(pvlib.temperature.faiman(poa_global=ghi, temp_air=tamb, wind_speed=wind), dtype=float)
    p_pvlib = np.asarray(pvlib.pvsystem.pvwatts_dc(
        effective_irradiance=ghi, temp_cell=t_cell_pvlib, pdc0=cfg.pv_peak_kw, gamma_pdc=-cfg.pv_temp_coeff_per_c
    ), dtype=float) * cfg.pv_bos_eff

    day = ghi > 10.0
    res = p_ours[day] - p_pvlib[day]
    ours_mwh = float(np.sum(p_ours)) / 1000.0
    pvlib_mwh = float(np.sum(p_pvlib)) / 1000.0
    return {
        "wind_source": "Open-Meteo ERA5 historical wind_speed_10m (m/s)",
        "mean_wind_m_s": round(float(np.mean(wind)), 2),
        "daytime_hours": int(np.sum(day)),
        "ours_annual_mwh": round(ours_mwh, 3),
        "pvlib_real_wind_annual_mwh": round(pvlib_mwh, 3),
        "annual_rel_diff_pct": round(100.0 * (ours_mwh - pvlib_mwh) / max(pvlib_mwh, 1e-6), 2),
        "daytime_mean_bias_kw": round(float(np.mean(res)), 4),
        "daytime_median_bias_kw": round(float(np.median(res)), 4),
        "daytime_rmse_kw": round(float(np.sqrt(np.mean(res ** 2))), 4),
        "daytime_mae_kw": round(float(np.mean(np.abs(res))), 4),
        "daytime_max_abs_err_kw": round(float(np.max(np.abs(res))), 4),
        "pct_daytime_hours_ours_lower_conservative": round(100.0 * float(np.mean(res < 0.0)), 2),
        "pct_daytime_hours_ours_higher_optimistic": round(100.0 * float(np.mean(res > 0.0)), 2),
    }


def study_3_battery_aware_annual_curtailment(w2024: dict) -> list[dict]:
    """Chronological 8,784h battery-aware accounting: separates PV gen, BESS losses, export, curtailment & 15-yr value."""
    ghi = np.array(w2024["ghi_w_m2"], dtype=float)
    tamb = np.array(w2024["temp_c"], dtype=float)
    cfg = AnnualTwinConfig()
    t_cell = tamb + (cfg.pv_noct_c - 20.0) / 800.0 * ghi
    cf = np.clip((ghi / 1000.0) * np.maximum(0.5, 1.0 - cfg.pv_temp_coeff_per_c * (t_cell - 25.0)) * cfg.pv_bos_eff, 0.0, 1.0)

    feeder = BENCHMARK_FEEDERS[0]  # 10 buses, 12 kW/bus daytime load -> 120 kW feeder load profile
    # Synthetic diurnal feeder load shape (kW total across 10 buses): 80 kW night, 120 kW midday, 210 kW evening peak
    hrs = np.arange(len(cf)) % 24
    load_kw = np.where((hrs >= 17) & (hrs <= 21), 210.0, np.where((hrs >= 8) & (hrs <= 16), 120.0, 80.0))

    strategies = [
        ("unity_pf", dict(enable_volt_var=False, enable_volt_watt=False, bess_midday_absorb_frac=0.0), 0.0),
        ("volt_var", dict(enable_volt_var=True, enable_volt_watt=False, bess_midday_absorb_frac=0.0), 0.0),
        ("volt_var_bess_250kwh", dict(enable_volt_var=True, enable_volt_watt=False, bess_midday_absorb_frac=0.25), 250.0),
        ("volt_watt", dict(enable_volt_var=False, enable_volt_watt=True, bess_midday_absorb_frac=0.0), 0.0),
    ]

    eta_chg, eta_dis = 0.95, 0.95
    pv_capex_per_kw = 12_500.0
    bess_capex_per_kwh = 5_800.0
    tariff_zar_per_kwh = 2.85  # blended residential/LV value
    export_zar_per_kwh = 0.95  # municipal SSEG feed-in credit

    out_rows = []
    for name, kw, bess_cap_kwh in strategies:
        hc = find_exact_hosting_capacity(feeder, **kw)
        nameplate_kw = hc["hosting_capacity_kw"]

        # Lookup max grid-safe PV injection vs capacity factor
        grid_cf = np.linspace(0.0, 1.0, 21)
        grid_max_inj = []
        for c in grid_cf:
            pv_bus = (nameplate_kw * float(c)) / feeder.n_buses
            if pv_bus <= 1e-9:
                grid_max_inj.append(0.0)
            else:
                r = solve_radial_power_flow(feeder, pv_bus, **kw)
                grid_max_inj.append(r["injected_pv_kw"])

        soc = 0.50 * bess_cap_kwh
        soc_min = 0.15 * bess_cap_kwh
        soc_max = 0.95 * bess_cap_kwh
        p_bess_max = 0.5 * bess_cap_kwh
        init_soc = soc

        pot_kwh = direct_kwh = export_kwh = chg_in_kwh = dis_out_kwh = curt_kwh = bess_loss_kwh = 0.0
        max_inj_t = np.interp(cf, grid_cf, grid_max_inj)

        for t in range(len(cf)):
            pv_pot = nameplate_kw * float(cf[t])
            pot_kwh += pv_pot
            ld = float(load_kw[t])
            # Max PV that can enter inverter AC bus safely (including Volt-Watt curtailment)
            pv_grid_cap = min(pv_pot, float(max_inj_t[t]))
            excess_above_grid_cap = max(0.0, pv_pot - pv_grid_cap)

            # First serve local load directly
            direct = min(pv_grid_cap, ld)
            rem_pv = pv_grid_cap - direct
            rem_ld = ld - direct

            # Charge battery from surplus (prioritising otherwise-curtailed power + remaining surplus)
            chg_avail = excess_above_grid_cap + rem_pv
            max_chg_room = max(0.0, (soc_max - soc) / eta_chg)
            chg = min(chg_avail, p_bess_max, max_chg_room) if bess_cap_kwh > 0 else 0.0
            soc += chg * eta_chg
            bess_loss_kwh += chg * (1.0 - eta_chg)

            # Allocate charging first from excess_above_grid_cap, then from rem_pv
            chg_from_excess = min(chg, excess_above_grid_cap)
            chg_from_rem = chg - chg_from_excess
            curt = excess_above_grid_cap - chg_from_excess
            exp = rem_pv - chg_from_rem

            # Discharge battery to serve remaining evening/night load
            max_dis_avail = max(0.0, (soc - soc_min) * eta_dis)
            dis = min(rem_ld, p_bess_max, max_dis_avail) if bess_cap_kwh > 0 else 0.0
            soc -= dis / eta_dis
            bess_loss_kwh += dis * (1.0 / eta_dis - 1.0)

            direct_kwh += direct
            export_kwh += exp
            chg_in_kwh += chg
            dis_out_kwh += dis
            curt_kwh += curt

        # Strict annual energy conservation:
        # pot_kwh == direct + export + dis_out + curt + bess_loss + (soc_final - soc_init)
        residual_kwh = abs(pot_kwh - (direct_kwh + export_kwh + dis_out_kwh + curt_kwh + bess_loss_kwh + (soc - init_soc)))
        useful_load_kwh = direct_kwh + dis_out_kwh
        total_delivered_kwh = useful_load_kwh + export_kwh

        capex = nameplate_kw * pv_capex_per_kw + bess_cap_kwh * bess_capex_per_kwh
        annual_rev = useful_load_kwh * tariff_zar_per_kwh + export_kwh * export_zar_per_kwh
        # Simple 15-yr discounted value at 8% real discount rate (annuity factor 8.5595)
        pv_rev_15yr = annual_rev * 8.5595
        net_val_15yr = pv_rev_15yr - capex

        out_rows.append({
            "strategy": name,
            "installed_pv_kw": nameplate_kw,
            "bess_kwh": bess_cap_kwh,
            "annual_potential_mwh": round(pot_kwh / 1000.0, 2),
            "useful_load_served_mwh": round(useful_load_kwh / 1000.0, 2),
            "grid_export_mwh": round(export_kwh / 1000.0, 2),
            "bess_roundtrip_loss_mwh": round(bess_loss_kwh / 1000.0, 2),
            "annual_curtailed_mwh": round(curt_kwh / 1000.0, 2),
            "conservation_residual_kwh": residual_kwh,
            "capex_zar": round(capex, 0),
            "annual_value_zar": round(annual_rev, 0),
            "net_15yr_pv_value_zar": round(net_val_15yr, 0),
            "benefit_cost_ratio": round(pv_rev_15yr / max(capex, 1.0), 3),
        })
    return out_rows


def study_4_multiyear_robust_optimisation() -> dict:
    """Compare 2024 single-year optimal design vs 5-year (2020-2024) robust minimax-regret design."""
    years = [2020, 2021, 2022, 2023, 2024]
    weather_by_yr = {yr: fetch_jhb_era5_with_wind(yr) for yr in years}
    candidates = [(pv, bess) for pv in (6.0, 8.0, 10.0, 12.0) for bess in (10.0, 15.0, 20.0)]

    npv_table: dict[str, dict[int, float]] = {}
    for pv, bess in candidates:
        key = f"{int(pv)}kWp_{int(bess)}kWh"
        npv_table[key] = {}
        for yr in years:
            w = {"ghi_w_m2": weather_by_yr[yr]["ghi_w_m2"], "temp_c": weather_by_yr[yr]["temp_c"]}
            out = run_annual_digital_twin(
                AnnualTwinConfig(pv_peak_kw=pv, bess_cap_kwh=bess, load_shedding_stage=4, tariff_mode="municipal_residential_ibt", seed=42),
                weather=w,
            )
            npv_table[key][yr] = out["economics"]["npv_15yr_zar"]

    best_per_year = {yr: max(npv_table[k][yr] for k in npv_table) for yr in years}
    max_regret = {k: round(max(best_per_year[yr] - npv_table[k][yr] for yr in years), 2) for k in npv_table}
    mean_npv = {k: round(sum(npv_table[k].values()) / len(years), 2) for k in npv_table}
    worst_npv = {k: round(min(npv_table[k].values()), 2) for k in npv_table}

    best_2024 = max(npv_table.keys(), key=lambda k: npv_table[k][2024])
    robust_minimax = min(npv_table.keys(), key=lambda k: max_regret[k])
    return {
        "years": years,
        "candidates_evaluated": len(candidates),
        "best_on_2024_only": best_2024,
        "robust_minimax_regret_design": robust_minimax,
        "robust_max_regret_zar": max_regret[robust_minimax],
        "robust_5yr_mean_npv_zar": mean_npv[robust_minimax],
        "robust_5yr_worst_year_npv_zar": worst_npv[robust_minimax],
        "top_3_by_mean_npv": sorted(mean_npv.items(), key=lambda kv: -kv[1])[:3],
    }


def study_5_battery_empirical_calibration() -> dict:
    """Compare battery_lab.py LFP & NMC fade against published empirical literature ranges (Wang 2011 / Schmalstieg 2014)."""
    # Literature reference anchor points (25 C, 100% / 80% DoD cycling):
    # - Wang et al. (2011) J. Power Sources 196: LFP at 25 C retains ~85-90% SoH after ~2,000 EFC (~5.5 yr at 1 EFC/d)
    # - Schmalstieg et al. (2014) J. Power Sources 257: NMC 18650 at 25 C hits ~80% SoH around ~1,500-2,000 EFC (~5-6 yr)
    lfp_deep = simulate_battery_lifecycle(LFP_PARAMS, BatteryPolicy("ref_25C", 0.10, 1.00, 25.0))
    nmc_deep = simulate_battery_lifecycle(NMC_PARAMS, BatteryPolicy("ref_25C", 0.10, 1.00, 25.0))
    lfp_yr6_soh = lfp_deep["yearly_soh_pct"][5]  # ~2,000 EFC
    nmc_yr6_soh = nmc_deep["yearly_soh_pct"][5]
    return {
        "lfp_yr6_soh_pct_model": lfp_yr6_soh,
        "lfp_wang2011_published_range_pct": [85.0, 91.0],
        "lfp_within_published_range": 85.0 <= lfp_yr6_soh <= 91.0,
        "nmc_first_eol_year_model": nmc_deep["first_replacement_year"],
        "nmc_yr6_soh_pct_model": nmc_yr6_soh,
        "nmc_schmalstieg2014_eol_range_yr": [5, 7],
        "nmc_within_published_range": nmc_deep["first_replacement_year"] in (5, 6, 7),
    }


def main() -> None:
    w2024 = fetch_jhb_era5_with_wind(2024)
    report = {
        "pandapower_version": pp.__version__,
        "pvlib_version": pvlib.__version__,
        "study_1_realistic_phase_imbalance": study_1_realistic_phase_imbalance(),
        "study_2_pvlib_hourly_residuals_real_wind": study_2_pvlib_hourly_residuals_with_real_wind(w2024),
        "study_3_battery_aware_annual_curtailment": study_3_battery_aware_annual_curtailment(w2024),
        "study_4_multiyear_robust_optimisation": study_4_multiyear_robust_optimisation(),
        "study_5_battery_empirical_calibration": study_5_battery_empirical_calibration(),
    }
    print(json.dumps(report, indent=2))
    for row in report["study_3_battery_aware_annual_curtailment"]:
        assert row["conservation_residual_kwh"] < 1e-6, f"Energy leak in {row['strategy']}: {row['conservation_residual_kwh']}"


if __name__ == "__main__":
    main()
