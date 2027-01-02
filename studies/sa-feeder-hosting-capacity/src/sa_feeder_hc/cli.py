"""End-to-end reproducible runner for Project Hyperion #1."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .irradiance import (
    compute_clearsky_day,
    compute_pv_ac_per_kwp,
    load_open_meteo_east_london,
)
from .network import V_MAX_NRS048_PU, V_MAX_PLANNING_PU, THERMAL_MAX_PCT
from .plotting import (
    plot_diurnal_comparison,
    plot_irradiance_overview,
    plot_losses_and_trafo,
    plot_voltage_vs_penetration,
)
from .simulation import (
    interpolate_hosting_capacity,
    run_sensitivity_sweep,
    simulate_feeder_day,
)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    data_path = root / "data" / "east_london_2024_open_meteo.json"
    fig_dir = root / "figures"
    res_dir = root / "results"
    fig_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)

    weather_2024 = load_open_meteo_east_london(data_path)
    annual_pv = compute_pv_ac_per_kwp(weather_2024)

    daily_ghi = annual_pv["ghi"].resample("D").sum() / 1000.0
    peak_date = daily_ghi.idxmax().strftime("%Y-%m-%d")
    winter_date = "2024-06-21"

    peak_day_pv = annual_pv.loc[peak_date].iloc[:24]
    winter_day_pv = annual_pv.loc[winter_date].iloc[:24]
    clearsky_day = compute_clearsky_day("2024-12-21")
    clearsky_pv = compute_pv_ac_per_kwp(clearsky_day)

    annual_ghi_kwh_m2 = float(annual_pv["ghi"].sum() / 1000.0)
    annual_yield_kwh_kwp = float(annual_pv["p_ac_kw_per_kwp"].sum())
    capacity_factor_pct = 100.0 * annual_yield_kwh_kwp / len(annual_pv)

    penetrations = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140]
    bess_ratios = [0.0, 1.0, 2.0, 3.0]
    pfs = [1.0, 0.95]

    sweep_peak = run_sensitivity_sweep(
        pv_ac_per_kwp=peak_day_pv["p_ac_kw_per_kwp"].to_numpy(),
        penetrations_pct=penetrations,
        bess_ratios=bess_ratios,
        inverter_pfs=pfs,
    )
    sweep_peak.to_csv(res_dir / "sensitivity_sweep_peak2024.csv", index=False)

    sweep_cs = run_sensitivity_sweep(
        pv_ac_per_kwp=clearsky_pv["p_ac_kw_per_kwp"].to_numpy(),
        penetrations_pct=penetrations,
        bess_ratios=bess_ratios,
        inverter_pfs=pfs,
    )
    sweep_cs.to_csv(res_dir / "sensitivity_sweep_clearsky.csv", index=False)

    pv_arr = peak_day_pv["p_ac_kw_per_kwp"].to_numpy()
    d_base = simulate_feeder_day(pv_arr, pv_penetration_pct=0.0, bess_kwh_per_kwp=0.0)
    d_pv100 = simulate_feeder_day(pv_arr, pv_penetration_pct=100.0, bess_kwh_per_kwp=0.0)
    d_pv100_b2 = simulate_feeder_day(pv_arr, pv_penetration_pct=100.0, bess_kwh_per_kwp=2.0)
    d_winter = simulate_feeder_day(
        winter_day_pv["p_ac_kw_per_kwp"].to_numpy(), pv_penetration_pct=100.0, bess_kwh_per_kwp=0.0
    )

    hc_summary = {}
    for label, sw in [("open_meteo_peak2024", sweep_peak), ("clearsky_dec21", sweep_cs)]:
        hc_summary[label] = {}
        for pf in pfs:
            for bess in bess_ratios:
                key = f"pf{pf:.2f}_bess{bess:.0f}"
                hc_summary[label][key] = {
                    "hc_105pu_kwp": interpolate_hosting_capacity(sw, bess, pf, "v_max_pu", V_MAX_PLANNING_PU),
                    "hc_110pu_kwp": interpolate_hosting_capacity(sw, bess, pf, "v_max_pu", V_MAX_NRS048_PU),
                    "hc_thermal_trafo_kwp": interpolate_hosting_capacity(sw, bess, pf, "max_trafo_loading_pct", THERMAL_MAX_PCT),
                    "hc_thermal_line_kwp": interpolate_hosting_capacity(sw, bess, pf, "max_line_loading_pct", THERMAL_MAX_PCT),
                }

    summary = {
        "location": {
            "name": "East London, Eastern Cape, South Africa",
            "lat": -33.0153,
            "lon": 27.9116,
            "elevation_m": 43.0,
        },
        "solar_resource_2024_open_meteo": {
            "hours": int(len(annual_pv)),
            "annual_ghi_kwh_m2": round(annual_ghi_kwh_m2, 1),
            "annual_pv_yield_kwh_per_kwp": round(annual_yield_kwh_kwp, 1),
            "capacity_factor_pct": round(capacity_factor_pct, 2),
            "peak_ghi_date": peak_date,
            "peak_day_ghi_kwh_m2": round(float(daily_ghi.max()), 2),
            "peak_day_yield_kwh_per_kwp": round(float(peak_day_pv["p_ac_kw_per_kwp"].sum()), 2),
            "clearsky_dec21_yield_kwh_per_kwp": round(float(clearsky_pv["p_ac_kw_per_kwp"].sum()), 2),
        },
        "baseline_0pct_pv": {
            "v_min_pu": round(d_base.v_min_pu, 4),
            "v_max_pu": round(d_base.v_max_pu, 4),
            "max_trafo_loading_pct": round(d_base.max_trafo_loading_pct, 2),
            "daily_losses_kwh": round(d_base.total_res_loss_kwh, 2),
            "loss_pct_of_load": round(d_base.loss_pct_of_load, 2),
            "daily_load_kwh": round(d_base.total_res_load_kwh, 2),
        },
        "case_100pct_pv_no_bess_peak2024": {
            "v_min_pu": round(d_pv100.v_min_pu, 4),
            "v_max_pu": round(d_pv100.v_max_pu, 4),
            "max_trafo_loading_pct": round(d_pv100.max_trafo_loading_pct, 2),
            "max_line_loading_pct": round(d_pv100.max_line_loading_pct, 2),
            "daily_losses_kwh": round(d_pv100.total_res_loss_kwh, 2),
            "loss_pct_of_load": round(d_pv100.loss_pct_of_load, 2),
            "max_reverse_flow_kw": round(d_pv100.max_reverse_flow_kw, 2),
        },
        "case_100pct_pv_bess2_peak2024": {
            "v_min_pu": round(d_pv100_b2.v_min_pu, 4),
            "v_max_pu": round(d_pv100_b2.v_max_pu, 4),
            "max_trafo_loading_pct": round(d_pv100_b2.max_trafo_loading_pct, 2),
            "max_line_loading_pct": round(d_pv100_b2.max_line_loading_pct, 2),
            "daily_losses_kwh": round(d_pv100_b2.total_res_loss_kwh, 2),
            "loss_pct_of_load": round(d_pv100_b2.loss_pct_of_load, 2),
            "max_reverse_flow_kw": round(d_pv100_b2.max_reverse_flow_kw, 2),
        },
        "case_100pct_pv_no_bess_winter2024": {
            "date": winter_date,
            "v_max_pu": round(d_winter.v_max_pu, 4),
            "max_trafo_loading_pct": round(d_winter.max_trafo_loading_pct, 2),
            "daily_losses_kwh": round(d_winter.total_res_loss_kwh, 2),
        },
        "hosting_capacity_kwp": hc_summary,
    }

    with open(res_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_irradiance_overview(annual_pv, peak_day_pv, clearsky_pv, fig_dir / "fig1_east_london_irradiance.png")
    plot_voltage_vs_penetration(sweep_peak, fig_dir / "fig2_voltage_profile_and_penetration.png")
    plot_losses_and_trafo(sweep_peak, fig_dir / "fig3_feeder_losses_and_trafo_loading.png")
    plot_diurnal_comparison(d_base.hourly, d_pv100.hourly, d_pv100_b2.hourly, fig_dir / "fig4_diurnal_bus_R18_voltage.png")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
