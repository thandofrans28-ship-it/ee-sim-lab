"""Time-series AC power-flow simulation and hosting capacity sweep for CIGRE LV feeder."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
import pandapower as pp

from .bess import BessParams, simulate_bess_day
from .network import (
    SA_RESIDENTIAL_LOAD_SHAPE,
    THERMAL_MAX_PCT,
    V_MAX_NRS048_PU,
    V_MAX_PLANNING_PU,
    V_MIN_NRS048_PU,
    build_cigre_lv_network,
    run_ac_power_flow,
)


@dataclass
class DaySimulationResult:
    pv_penetration_pct: float
    pv_installed_kwp: float
    bess_kwh_per_kwp: float
    inverter_pf: float
    hourly: pd.DataFrame
    v_max_pu: float
    v_min_pu: float
    max_trafo_loading_pct: float
    max_line_loading_pct: float
    total_res_loss_kwh: float
    total_res_load_kwh: float
    loss_pct_of_load: float
    max_reverse_flow_kw: float
    total_pv_kwh: float
    total_bess_loss_kwh: float
    compliant_nrs048_voltage: bool
    compliant_planning_105: bool
    compliant_thermal: bool


def simulate_feeder_day(
    pv_ac_per_kwp: np.ndarray,
    pv_penetration_pct: float,
    bess_kwh_per_kwp: float = 0.0,
    inverter_pf: float = 1.0,
    load_shape: np.ndarray = SA_RESIDENTIAL_LOAD_SHAPE,
    bess_c_rate: float = 0.5,
) -> DaySimulationResult:
    """Run a 24-hour quasi-static AC power-flow simulation on the CIGRE LV residential feeder.

    Parameters
    ----------
    pv_ac_per_kwp : np.ndarray
        24-element hourly PV AC output in kW per kWp installed.
    pv_penetration_pct : float
        Total residential PV installed kWp as a percentage of Trafo R0-R1 rating (500 kVA).
        Example: 100% => 500 kWp total distributed across Load R1, R11, R15, R16, R17, R18.
    bess_kwh_per_kwp : float
        Battery usable energy capacity in kWh per kWp of installed PV (0 => no battery).
    inverter_pf : float
        PV inverter power factor (1.0 = unity; <1.0 = inductive / absorbing Q to lower voltage).
    load_shape : np.ndarray
        24-element normalized load multiplier (0..1).
    bess_c_rate : float
        Battery C-rate (kW / kWh).
    """
    n_hours = len(pv_ac_per_kwp)
    net, meta = build_cigre_lv_network()

    trafo_sn_kva = meta["res_trafo_sn_kva"]
    total_pv_kwp = (pv_penetration_pct / 100.0) * trafo_sn_kva
    bus_pv_kwp = total_pv_kwp * meta["pv_weights"]

    # Pre-simulate BESS at each residential load bus
    n_loads = len(meta["res_load_indices"])
    bus_pv_kw = np.zeros((n_loads, n_hours), dtype=float)
    bus_load_kw = np.zeros((n_loads, n_hours), dtype=float)
    bus_bess_net_kw = np.zeros((n_loads, n_hours), dtype=float)
    bus_bess_loss_kwh = np.zeros((n_loads, n_hours), dtype=float)

    for i in range(n_loads):
        bus_pv_kw[i] = bus_pv_kwp[i] * pv_ac_per_kwp
        bus_load_kw[i] = (meta["base_p_mw"][i] * 1000.0) * load_shape
        bess_res = simulate_bess_day(
            pv_kw=bus_pv_kw[i],
            load_kw=bus_load_kw[i],
            params=BessParams(energy_kwh=bus_pv_kwp[i] * bess_kwh_per_kwp, c_rate=bess_c_rate),
        )
        bus_bess_net_kw[i] = bess_res["p_bess_net_kw"]
        bus_bess_loss_kwh[i] = bess_res["energy_loss_kwh"]

    # Add static generators (sgen) for PV + BESS at each residential load bus
    sgen_indices = []
    for i, bus_idx in enumerate(meta["res_load_buses"]):
        sg = pp.create_sgen(net, bus=int(bus_idx), p_mw=0.0, q_mvar=0.0, name=f"DER_R_{i}")
        sgen_indices.append(int(sg))

    tan_phi = math.tan(math.acos(inverter_pf)) if inverter_pf < 1.0 else 0.0

    rows = []
    res_buses = meta["res_bus_indices"]
    res_lines = meta["res_line_indices"]
    trafo_idx = meta["res_trafo_idx"]
    tail_bus = meta["tail_bus_idx"]

    for h in range(n_hours):
        # Update residential loads
        for i, l_idx in enumerate(meta["res_load_indices"]):
            net.load.at[l_idx, "p_mw"] = meta["base_p_mw"][i] * load_shape[h]
            net.load.at[l_idx, "q_mvar"] = meta["base_q_mvar"][i] * load_shape[h]

        # Update DER net active injection (PV + BESS net) and inductive Q absorption for PV
        for i, sg_idx in enumerate(sgen_indices):
            p_pv_mw = bus_pv_kw[i, h] / 1000.0
            p_bess_mw = bus_bess_net_kw[i, h] / 1000.0
            net.sgen.at[sg_idx, "p_mw"] = p_pv_mw + p_bess_mw
            # Negative q_mvar in sgen = inductive reactive power absorption (lowers voltage)
            net.sgen.at[sg_idx, "q_mvar"] = -p_pv_mw * tan_phi

        run_ac_power_flow(net)

        v_res = net.res_bus.loc[res_buses, "vm_pu"]
        trafo_loading = float(net.res_trafo.at[trafo_idx, "loading_percent"])
        trafo_p_hv_kw = float(net.res_trafo.at[trafo_idx, "p_hv_mw"] * 1000.0)
        trafo_loss_kw = float(net.res_trafo.at[trafo_idx, "pl_mw"] * 1000.0)
        line_loss_kw = float(net.res_line.loc[res_lines, "pl_mw"].sum() * 1000.0)
        max_line_loading = float(net.res_line.loc[res_lines, "loading_percent"].max())

        # Global network power balance residual (MW)
        p_ext_mw = float(net.res_ext_grid["p_mw"].sum())
        p_sgen_mw = float(net.res_sgen["p_mw"].sum())
        p_load_mw = float(net.res_load["p_mw"].sum())
        p_loss_total_mw = float(net.res_line["pl_mw"].sum() + net.res_trafo["pl_mw"].sum())
        balance_err_mw = abs((p_ext_mw + p_sgen_mw) - (p_load_mw + p_loss_total_mw))

        rows.append(
            {
                "hour": h,
                "v_max_pu": float(v_res.max()),
                "v_min_pu": float(v_res.min()),
                "v_tail_r18_pu": float(net.res_bus.at[tail_bus, "vm_pu"]),
                "trafo_loading_pct": trafo_loading,
                "trafo_p_hv_kw": trafo_p_hv_kw,
                "max_line_loading_pct": max_line_loading,
                "res_line_loss_kw": line_loss_kw,
                "res_trafo_loss_kw": trafo_loss_kw,
                "res_total_loss_kw": line_loss_kw + trafo_loss_kw,
                "res_load_kw": float(bus_load_kw[:, h].sum()),
                "res_pv_kw": float(bus_pv_kw[:, h].sum()),
                "res_bess_net_kw": float(bus_bess_net_kw[:, h].sum()),
                "balance_err_mw": balance_err_mw,
            }
        )

    hourly_df = pd.DataFrame(rows)
    v_max = float(hourly_df["v_max_pu"].max())
    v_min = float(hourly_df["v_min_pu"].min())
    max_trafo = float(hourly_df["trafo_loading_pct"].max())
    max_line = float(hourly_df["max_line_loading_pct"].max())
    total_loss_kwh = float(hourly_df["res_total_loss_kw"].sum())
    total_load_kwh = float(hourly_df["res_load_kw"].sum())
    max_rev_kw = float(max(0.0, -hourly_df["trafo_p_hv_kw"].min()))

    return DaySimulationResult(
        pv_penetration_pct=pv_penetration_pct,
        pv_installed_kwp=total_pv_kwp,
        bess_kwh_per_kwp=bess_kwh_per_kwp,
        inverter_pf=inverter_pf,
        hourly=hourly_df,
        v_max_pu=v_max,
        v_min_pu=v_min,
        max_trafo_loading_pct=max_trafo,
        max_line_loading_pct=max_line,
        total_res_loss_kwh=total_loss_kwh,
        total_res_load_kwh=total_load_kwh,
        loss_pct_of_load=100.0 * total_loss_kwh / total_load_kwh if total_load_kwh > 0 else 0.0,
        max_reverse_flow_kw=max_rev_kw,
        total_pv_kwh=float(hourly_df["res_pv_kw"].sum()),
        total_bess_loss_kwh=float(bus_bess_loss_kwh.sum()),
        compliant_nrs048_voltage=(v_min >= V_MIN_NRS048_PU) and (v_max <= V_MAX_NRS048_PU),
        compliant_planning_105=(v_min >= V_MIN_NRS048_PU) and (v_max <= V_MAX_PLANNING_PU),
        compliant_thermal=(max_trafo <= THERMAL_MAX_PCT) and (max_line <= THERMAL_MAX_PCT),
    )


def run_sensitivity_sweep(
    pv_ac_per_kwp: np.ndarray,
    penetrations_pct: list[float] | None = None,
    bess_ratios: list[float] | None = None,
    inverter_pfs: list[float] | None = None,
) -> pd.DataFrame:
    """Run sensitivity sweep across PV penetration, BESS size, and inverter power factor."""
    if penetrations_pct is None:
        penetrations_pct = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140]
    if bess_ratios is None:
        bess_ratios = [0.0, 1.0, 2.0, 3.0]
    if inverter_pfs is None:
        inverter_pfs = [1.0, 0.95]

    records = []
    for pf in inverter_pfs:
        for bess in bess_ratios:
            for pen in penetrations_pct:
                res = simulate_feeder_day(
                    pv_ac_per_kwp=pv_ac_per_kwp,
                    pv_penetration_pct=float(pen),
                    bess_kwh_per_kwp=float(bess),
                    inverter_pf=float(pf),
                )
                records.append(
                    {
                        "pv_penetration_pct": res.pv_penetration_pct,
                        "pv_installed_kwp": res.pv_installed_kwp,
                        "bess_kwh_per_kwp": res.bess_kwh_per_kwp,
                        "inverter_pf": res.inverter_pf,
                        "v_max_pu": round(res.v_max_pu, 5),
                        "v_min_pu": round(res.v_min_pu, 5),
                        "max_trafo_loading_pct": round(res.max_trafo_loading_pct, 2),
                        "max_line_loading_pct": round(res.max_line_loading_pct, 2),
                        "total_res_loss_kwh": round(res.total_res_loss_kwh, 3),
                        "loss_pct_of_load": round(res.loss_pct_of_load, 3),
                        "max_reverse_flow_kw": round(res.max_reverse_flow_kw, 2),
                        "total_pv_kwh": round(res.total_pv_kwh, 2),
                        "total_bess_loss_kwh": round(res.total_bess_loss_kwh, 2),
                        "compliant_nrs048_voltage": res.compliant_nrs048_voltage,
                        "compliant_planning_105": res.compliant_planning_105,
                        "compliant_thermal": res.compliant_thermal,
                    }
                )
    return pd.DataFrame(records)


def interpolate_hosting_capacity(
    sweep_df: pd.DataFrame,
    bess_kwh_per_kwp: float,
    inverter_pf: float,
    metric: str,
    limit: float,
) -> float | None:
    """Linearly interpolate the PV installed kWp where metric crosses limit."""
    sub = sweep_df[
        (sweep_df["bess_kwh_per_kwp"] == bess_kwh_per_kwp)
        & (sweep_df["inverter_pf"] == inverter_pf)
    ].sort_values("pv_installed_kwp")

    x = sub["pv_installed_kwp"].to_numpy(dtype=float)
    y = sub[metric].to_numpy(dtype=float)
    for i in range(len(x) - 1):
        if y[i] <= limit < y[i + 1]:
            frac = (limit - y[i]) / (y[i + 1] - y[i])
            return round(float(x[i] + frac * (x[i + 1] - x[i])), 1)
    if y[-1] <= limit:
        return round(float(x[-1]), 1)
    return None
