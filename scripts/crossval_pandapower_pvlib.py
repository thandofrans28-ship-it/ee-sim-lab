"""Independent Scientific Cross-Validation: ee-sim-lab vs pandapower (AC Power Flow) and pvlib (PV Physics).

Intended to run on an authorised GitHub Actions Ubuntu runner (R0.00) with real pandapower and pvlib installed.
Compares:
1. Radial 10-bus balanced 3-phase AC power flow bus voltages (max |ΔV| p.u.) and active losses (|ΔP_loss| kW)
   against pandapower (Newton-Raphson runpp) across all 4 benchmark feeders.
2. NOCT PV cell temperature and DC output against pvlib.temperature.noct_sam / pvwatts_dc.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandapower as pp
import pvlib

from ee_sim_lab.hosting_capacity import BENCHMARK_FEEDERS, FeederConfig, solve_radial_power_flow
from ee_sim_lab.annual_twin import AnnualTwinConfig


def build_pandapower_radial(cfg: FeederConfig, pv_kw_per_bus: float) -> pp.pandapowerNet:
    net = pp.create_empty_network(f_hz=50.0, sn_mva=1.0)
    vn_kv = cfg.v_nom_ll_v / 1000.0
    buses = [pp.create_bus(net, vn_kv=vn_kv, name=f"bus_{i}") for i in range(cfg.n_buses + 1)]
    pp.create_ext_grid(net, bus=buses[0], vm_pu=cfg.v_slack_pu, va_degree=0.0)

    q_load_mvar = (cfg.base_load_kw_per_bus * math.tan(math.acos(cfg.load_pf))) / 1000.0
    for b in range(1, cfg.n_buses + 1):
        pp.create_line_from_parameters(
            net,
            from_bus=buses[b - 1],
            to_bus=buses[b],
            length_km=cfg.segment_length_km,
            r_ohm_per_km=cfg.r_ohm_per_km,
            x_ohm_per_km=cfg.x_ohm_per_km,
            c_nf_per_km=0.0,
            max_i_ka=10.0,
            name=f"seg_{b}",
        )
        # Net load = base_load - pv (constant-power S_net at unity PF PV)
        p_net_mw = (cfg.base_load_kw_per_bus - pv_kw_per_bus) / 1000.0
        pp.create_load(net, bus=buses[b], p_mw=p_net_mw, q_mvar=q_load_mvar, name=f"net_{b}")
    return net


def crossval_pandapower() -> list[dict]:
    results = []
    for cfg in BENCHMARK_FEEDERS:
        # Test at 50% of transformer kVA distributed across buses (clean reverse-power-flow regime)
        pv_per_bus = round((0.50 * cfg.xfmr_kva) / cfg.n_buses, 2)
        ours = solve_radial_power_flow(cfg, pv_per_bus, enable_volt_var=False)
        net = build_pandapower_radial(cfg, pv_per_bus)
        pp.runpp(net, algorithm="nr", numba=False)

        pp_v = [round(float(v), 5) for v in net.res_bus.vm_pu.tolist()]
        max_dv = max(abs(a - b) for a, b in zip(ours["bus_voltages_pu"], pp_v))
        pp_loss_kw = float(net.res_line.pl_mw.sum()) * 1000.0
        loss_diff_kw = abs(ours["p_loss_kw"] - pp_loss_kw)
        results.append({
            "feeder": cfg.name,
            "v_nom_v": cfg.v_nom_ll_v,
            "rx_ratio": cfg.rx_ratio,
            "pv_kw_per_bus": pv_per_bus,
            "ours_v_max_pu": ours["v_max_pu"],
            "pandapower_v_max_pu": max(pp_v),
            "max_abs_dv_pu": round(max_dv, 6),
            "ours_loss_kw": ours["p_loss_kw"],
            "pandapower_loss_kw": round(pp_loss_kw, 4),
            "abs_loss_diff_kw": round(loss_diff_kw, 5),
            "within_1e4_pu_tol": max_dv < 1e-4,
        })
    return results


def crossval_pvlib() -> dict:
    """Compare ee-sim-lab NOCT PV derating against pvlib.pvsystem.pvwatts_dc + faiman/noct temperature."""
    cfg = AnnualTwinConfig()
    # Representative SA midday conditions: GHI 900 W/m2, Tamb 28 C, wind 2 m/s
    test_points = [
        (200.0, 15.0),
        (600.0, 22.0),
        (900.0, 28.0),
        (1050.0, 36.0),
    ]
    rows = []
    for ghi, tamb in test_points:
        # ee-sim-lab formula from annual_twin.py
        t_cell_ours = tamb + (cfg.noct_c - 20.0) / 800.0 * ghi
        derate_ours = max(0.5, 1.0 + cfg.temp_coeff_per_c * (t_cell_ours - 25.0))
        p_ours_kw = cfg.pv_peak_kw * (ghi / 1000.0) * derate_ours * cfg.pv_derate

        # pvlib Faiman cell temperature + PVWatts DC (gamma_pdc = -0.0038/C, system losses = 1 - pv_derate)
        t_cell_pvlib = float(pvlib.temperature.faiman(poa_global=ghi, temp_air=tamb, wind_speed=2.0))
        p_pvlib_dc_kw = float(pvlib.pvsystem.pvwatts_dc(
            effective_irradiance=ghi,
            temp_cell=t_cell_pvlib,
            pdc0=cfg.pv_peak_kw,
            gamma_pdc=cfg.temp_coeff_per_c,
        )) * cfg.pv_derate

        rel_diff_pct = 100.0 * (p_ours_kw - p_pvlib_dc_kw) / max(p_pvlib_dc_kw, 1e-6)
        rows.append({
            "ghi_w_m2": ghi,
            "temp_air_c": tamb,
            "t_cell_ours_c": round(t_cell_ours, 2),
            "t_cell_pvlib_faiman_c": round(t_cell_pvlib, 2),
            "p_ours_kw": round(p_ours_kw, 3),
            "p_pvlib_kw": round(p_pvlib_dc_kw, 3),
            "rel_diff_pct": round(rel_diff_pct, 2),
        })
    return {
        "pvlib_version": pvlib.__version__,
        "pandapower_version": pp.__version__,
        "points": rows,
        "max_abs_rel_diff_pct": round(max(abs(r["rel_diff_pct"]) for r in rows), 2),
    }


def main() -> None:
    report = {
        "pandapower_ac_power_flow": crossval_pandapower(),
        "pvlib_pv_derating": crossval_pvlib(),
    }
    print(json.dumps(report, indent=2))
    out = Path("crossval_report.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Assert strict AC power-flow agreement (< 1e-4 p.u.) across all 4 benchmark feeders
    for row in report["pandapower_ac_power_flow"]:
        assert row["within_1e4_pu_tol"], f"Voltage mismatch on {row['feeder']}: {row['max_abs_dv_pu']} p.u."


if __name__ == "__main__":
    main()
