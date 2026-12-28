"""Operation Genesis Independent Scientific Cross-Validation & Annual Curtailment Suite.

Runs on an authorised GitHub Actions Ubuntu runner (R0.00) with pandapower, pvlib, and numpy installed:
1. Balanced 3-phase AC power flow: ee-sim-lab BFS vs pandapower Newton-Raphson across all 4 benchmark feeders.
2. Unbalanced 3-phase LV feeder (pandapower runpp_3ph): Balanced 3-phase PV vs Single-phase Phase-A PV (neutral shift).
3. Full-year 8,784-hour pvlib vs ee-sim-lab PV generation comparison on real 2024 Johannesburg ERA5 weather.
4. Chronological 8,784-hour Annual Curtailment Illusion study: Nameplate kW vs Peak Curtailment % vs Annual MWh Delivered & Curtailed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandapower as pp
import pvlib

from ee_sim_lab.annual_twin import AnnualTwinConfig, fetch_open_meteo_hourly_weather
from ee_sim_lab.hosting_capacity import (
    BENCHMARK_FEEDERS,
    FeederConfig,
    find_exact_hosting_capacity,
    solve_radial_power_flow,
)


def build_pandapower_radial(cfg: FeederConfig, pv_kw_per_bus: float) -> pp.pandapowerNet:
    net = pp.create_empty_network(f_hz=50.0, sn_mva=1.0)
    vn_kv = cfg.v_nom_ll_v / 1000.0
    buses = [pp.create_bus(net, vn_kv=vn_kv, name=f"bus_{i}") for i in range(cfg.n_buses + 1)]
    pp.create_ext_grid(net, bus=buses[0], vm_pu=cfg.v_slack_pu, va_degree=0.0)
    q_load_mvar = (cfg.base_load_kw_per_bus * math.tan(math.acos(cfg.load_pf))) / 1000.0
    for b in range(1, cfg.n_buses + 1):
        pp.create_line_from_parameters(
            net, from_bus=buses[b - 1], to_bus=buses[b],
            length_km=cfg.segment_length_km,
            r_ohm_per_km=cfg.r_ohm_per_km, x_ohm_per_km=cfg.x_ohm_per_km,
            c_nf_per_km=0.0, max_i_ka=10.0, name=f"seg_{b}",
        )
        p_net_mw = (cfg.base_load_kw_per_bus - pv_kw_per_bus) / 1000.0
        pp.create_load(net, bus=buses[b], p_mw=p_net_mw, q_mvar=q_load_mvar, name=f"net_{b}")
    return net


def crossval_pandapower_balanced() -> list[dict]:
    results = []
    for cfg in BENCHMARK_FEEDERS:
        pv_per_bus = round((0.50 * cfg.xfmr_kva) / cfg.n_buses, 2)
        ours = solve_radial_power_flow(cfg, pv_per_bus, enable_volt_var=False)
        net = build_pandapower_radial(cfg, pv_per_bus)
        pp.runpp(net, algorithm="nr", numba=False)
        pp_v = [round(float(v), 5) for v in net.res_bus.vm_pu.tolist()]
        max_dv = max(abs(a - b) for a, b in zip(ours["bus_voltages_pu"], pp_v))
        pp_loss_kw = float(net.res_line.pl_mw.sum()) * 1000.0
        results.append({
            "feeder": cfg.name,
            "rx_ratio": cfg.rx_ratio,
            "ours_v_max_pu": ours["v_max_pu"],
            "pandapower_v_max_pu": max(pp_v),
            "max_abs_dv_pu": round(max_dv, 6),
            "abs_loss_diff_kw": round(abs(ours["p_loss_kw"] - pp_loss_kw), 5),
            "within_1e4_pu_tol": max_dv < 1e-4,
        })
    return results


def crossval_pandapower_unbalanced_3ph() -> dict:
    """Compare balanced 3-phase vs single-phase unbalanced PV on SA 400V LV 70mm2 feeder using pandapower runpp_3ph."""
    cfg = BENCHMARK_FEEDERS[0]  # LV_70mm2_Al_Resistive (400V, 10 buses, 60m/seg)

    def _run_3ph(pv_total_kw: float, single_phase_a_only: bool) -> dict:
        net = pp.create_empty_network(f_hz=50.0, sn_mva=1.0)
        buses = [pp.create_bus(net, vn_kv=0.4, name=f"b_{i}") for i in range(cfg.n_buses + 1)]
        pp.create_ext_grid(net, bus=buses[0], vm_pu=cfg.v_slack_pu, va_degree=0.0,
                           s_sc_max_mva=100.0, rx_max=0.1, x0x_max=1.0, r0x0_max=0.1)
        pv_bus_mw = (pv_total_kw / cfg.n_buses) / 1000.0
        ld_bus_mw = cfg.base_load_kw_per_bus / 1000.0
        q_bus_mvar = (cfg.base_load_kw_per_bus * math.tan(math.acos(cfg.load_pf))) / 1000.0
        for b in range(1, cfg.n_buses + 1):
            pp.create_line_from_parameters(
                net, from_bus=buses[b - 1], to_bus=buses[b],
                length_km=cfg.segment_length_km,
                r_ohm_per_km=cfg.r_ohm_per_km, x_ohm_per_km=cfg.x_ohm_per_km,
                r0_ohm_per_km=cfg.r_ohm_per_km * 3.0, x0_ohm_per_km=cfg.x_ohm_per_km * 3.0,
                c_nf_per_km=0.0, c0_nf_per_km=0.0, max_i_ka=10.0,
            )
            # Balanced base load across phases A, B, C
            p_a = ld_bus_mw / 3.0 - (pv_bus_mw if single_phase_a_only else pv_bus_mw / 3.0)
            p_b = ld_bus_mw / 3.0 - (0.0 if single_phase_a_only else pv_bus_mw / 3.0)
            p_c = ld_bus_mw / 3.0 - (0.0 if single_phase_a_only else pv_bus_mw / 3.0)
            pp.create_asymmetric_load(
                net, bus=buses[b],
                p_a_mw=p_a, p_b_mw=p_b, p_c_mw=p_c,
                q_a_mvar=q_bus_mvar / 3.0, q_b_mvar=q_bus_mvar / 3.0, q_c_mvar=q_bus_mvar / 3.0,
            )
        pp.runpp_3ph(net)
        va = float(net.res_bus_3ph.vm_a_pu.max())
        vb = float(net.res_bus_3ph.vm_b_pu.max())
        vc = float(net.res_bus_3ph.vm_c_pu.max())
        return {
            "v_max_a_pu": round(va, 5),
            "v_max_b_pu": round(vb, 5),
            "v_max_c_pu": round(vc, 5),
            "v_max_any_pu": round(max(va, vb, vc), 5),
            "compliant_1_10pu": max(va, vb, vc) <= 1.10,
        }

    # Test at 120 kW total PV (safe under balanced 3ph, overvoltage under single-phase unbalance!)
    bal_120 = _run_3ph(120.0, single_phase_a_only=False)
    unbal_120 = _run_3ph(120.0, single_phase_a_only=True)

    # Binary search hosting capacity for balanced vs unbalanced single-phase
    def _hc(unbal: bool) -> float:
        lo, hi = 0.0, 260.0
        for _ in range(18):
            m = 0.5 * (lo + hi)
            if _run_3ph(m, unbal)["compliant_1_10pu"]:
                lo = m
            else:
                hi = m
        return round(lo, 1)

    hc_bal = _hc(False)
    hc_unbal = _hc(True)
    return {
        "feeder": cfg.name,
        "at_120kw_balanced": bal_120,
        "at_120kw_single_phase_A": unbal_120,
        "hc_balanced_3ph_kw": hc_bal,
        "hc_single_phase_unbalanced_kw": hc_unbal,
        "unbalance_hosting_capacity_penalty_pct": round(100.0 * (hc_bal - hc_unbal) / max(hc_bal, 1e-6), 1),
    }


def crossval_full_year_pvlib_and_annual_curtailment() -> dict:
    """Full-year 8,784h Johannesburg 2024 ERA5: (A) ee-sim-lab vs pvlib, (B) Annual Curtailment Illusion."""
    weather = fetch_open_meteo_hourly_weather(-26.2041, 28.0473, 2024)
    ghi = np.array(weather["ghi_w_m2"], dtype=float)
    tamb = np.array(weather["temp_c"], dtype=float)
    n_hours = len(ghi)

    cfg = AnnualTwinConfig()
    # (A) Full-year PVlib vs ee-sim-lab
    t_cell_ours = tamb + (cfg.pv_noct_c - 20.0) / 800.0 * ghi
    derate_ours = np.maximum(0.5, 1.0 - cfg.pv_temp_coeff_per_c * (t_cell_ours - 25.0))
    p_ours_kw = cfg.pv_peak_kw * (ghi / 1000.0) * derate_ours * cfg.pv_bos_eff

    t_cell_pvlib = np.asarray(pvlib.temperature.faiman(poa_global=ghi, temp_air=tamb, wind_speed=2.0), dtype=float)
    p_pvlib_kw = np.asarray(pvlib.pvsystem.pvwatts_dc(
        effective_irradiance=ghi, temp_cell=t_cell_pvlib, pdc0=cfg.pv_peak_kw, gamma_pdc=-cfg.pv_temp_coeff_per_c
    ), dtype=float) * cfg.pv_bos_eff

    ours_mwh = float(np.sum(p_ours_kw)) / 1000.0
    pvlib_mwh = float(np.sum(p_pvlib_kw)) / 1000.0
    # Split winter (May-Aug, approx hours 2904..5832) vs summer
    winter_mask = np.zeros(n_hours, dtype=bool)
    winter_mask[2904:5832] = True
    ours_w = float(np.sum(p_ours_kw[winter_mask])) / 1000.0
    pvlib_w = float(np.sum(p_pvlib_kw[winter_mask])) / 1000.0
    ours_s = ours_mwh - ours_w
    pvlib_s = pvlib_mwh - pvlib_w

    # (B) Chronological 8,784h Annual Curtailment Illusion on LV_70mm2_Al_Resistive (R/X=5.40)
    # Use normalized hourly PV capacity factor cf_t = p_ours_kw / pv_peak_kw
    cf = np.clip(p_ours_kw / cfg.pv_peak_kw, 0.0, 1.0)
    feeder = BENCHMARK_FEEDERS[0]

    strategies = [
        ("unity_pf", dict(enable_volt_var=False, enable_volt_watt=False, bess_midday_absorb_frac=0.0)),
        ("volt_var", dict(enable_volt_var=True, enable_volt_watt=False, bess_midday_absorb_frac=0.0)),
        ("volt_watt", dict(enable_volt_var=False, enable_volt_watt=True, bess_midday_absorb_frac=0.0)),
        ("volt_var_bess25", dict(enable_volt_var=True, enable_volt_watt=False, bess_midday_absorb_frac=0.25)),
    ]

    # Build a 21-point lookup curve of injected_pv_kw(cf) for fast exact chronological integration
    annual_rows = []
    for name, kw in strategies:
        hc = find_exact_hosting_capacity(feeder, **kw)
        nameplate_kw = hc["hosting_capacity_kw"]
        bess_frac = kw["bess_midday_absorb_frac"]
        grid_cf = np.linspace(0.0, 1.0, 21)
        grid_usable = []
        for c in grid_cf:
            pv_bus = (nameplate_kw * float(c)) / feeder.n_buses
            if pv_bus <= 1e-9:
                grid_usable.append(0.0)
            else:
                r = solve_radial_power_flow(feeder, pv_bus, **kw)
                grid_usable.append(r["injected_pv_kw"] + (nameplate_kw * float(c) * bess_frac))
        potential_kw_t = nameplate_kw * cf
        usable_kw_t = np.interp(cf, grid_cf, grid_usable)
        curtailed_kw_t = np.maximum(0.0, potential_kw_t - usable_kw_t)
        pot_mwh = float(np.sum(potential_kw_t)) / 1000.0
        use_mwh = float(np.sum(usable_kw_t)) / 1000.0
        curt_mwh = float(np.sum(curtailed_kw_t)) / 1000.0
        annual_rows.append({
            "strategy": name,
            "installed_nameplate_kw": nameplate_kw,
            "peak_curtailment_pct": hc["curtailment_pct"],
            "annual_potential_mwh": round(pot_mwh, 2),
            "annual_usable_delivered_mwh": round(use_mwh, 2),
            "annual_curtailed_mwh": round(curt_mwh, 2),
            "annual_curtailment_pct": round(100.0 * curt_mwh / max(pot_mwh, 1e-6), 2),
        })

    base_mwh = annual_rows[0]["annual_usable_delivered_mwh"]
    for row in annual_rows:
        row["annual_usable_gain_vs_unity_pct"] = round(
            100.0 * (row["annual_usable_delivered_mwh"] - base_mwh) / max(base_mwh, 1e-6), 1
        )

    return {
        "full_year_pvlib_vs_ours_jhb_2024": {
            "hours": n_hours,
            "pvlib_version": pvlib.__version__,
            "ours_annual_mwh": round(ours_mwh, 3),
            "pvlib_annual_mwh": round(pvlib_mwh, 3),
            "annual_rel_diff_pct": round(100.0 * (ours_mwh - pvlib_mwh) / max(pvlib_mwh, 1e-6), 2),
            "winter_rel_diff_pct": round(100.0 * (ours_w - pvlib_w) / max(pvlib_w, 1e-6), 2),
            "summer_rel_diff_pct": round(100.0 * (ours_s - pvlib_s) / max(pvlib_s, 1e-6), 2),
            "hourly_rmse_kw": round(float(np.sqrt(np.mean((p_ours_kw - p_pvlib_kw) ** 2))), 4),
        },
        "annual_curtailment_illusion_lv_70mm2_jhb_2024": annual_rows,
    }


def main() -> None:
    report = {
        "pandapower_version": pp.__version__,
        "pandapower_balanced_4_feeders": crossval_pandapower_balanced(),
        "pandapower_unbalanced_3ph_lv": crossval_pandapower_unbalanced_3ph(),
        **crossval_full_year_pvlib_and_annual_curtailment(),
    }
    print(json.dumps(report, indent=2))
    Path("crossval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    for row in report["pandapower_balanced_4_feeders"]:
        assert row["within_1e4_pu_tol"], f"Voltage mismatch on {row['feeder']}: {row['max_abs_dv_pu']} p.u."


if __name__ == "__main__":
    main()
