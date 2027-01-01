"""CIGRE LV residential distribution feeder setup and AC power flow helpers.

Uses pandapower.networks.create_cigre_network_lv() (400 V / 230 V, 50 Hz, 500 kVA
residential MV/LV transformer Trafo R0-R1, 19 LV residential buses R1..R18).

Regulatory thresholds (South Africa):
- NRS 048-2:2025 (Edition 5): +/-10% LV compatibility limits (0.90 to 1.10 p.u.).
- Planning / operational headroom threshold: 1.05 p.u. (+5% upper bound).
- Thermal limit: 100% rated current on LV lines and 100% rated MVA on Trafo R0-R1.
"""

from __future__ import annotations

import numpy as np
import pandapower as pp
import pandapower.networks as pn

# South African NRS 048-2:2025 voltage compatibility limits (p.u.)
V_MIN_NRS048_PU = 0.90
V_MAX_NRS048_PU = 1.10
V_MAX_PLANNING_PU = 1.05
THERMAL_MAX_PCT = 100.0

# Synthetic normalized 24-hour South African residential load profile (SAST, 00:00-23:00).
# Morning peak (~07:00), midday trough (~13:00, 0.35x peak), evening peak (~19:00, 1.00x peak).
# NOTE: Synthetic profile for reproducible simulation; not measured smart-meter data.
SA_RESIDENTIAL_LOAD_SHAPE = np.array(
    [
        0.38, 0.34, 0.32, 0.31, 0.33, 0.42,  # 00:00 - 05:00
        0.62, 0.78, 0.72, 0.56, 0.45, 0.39,  # 06:00 - 11:00
        0.36, 0.35, 0.37, 0.42, 0.54, 0.74,  # 12:00 - 17:00
        0.93, 1.00, 0.94, 0.80, 0.62, 0.48,  # 18:00 - 23:00
    ],
    dtype=float,
)


def build_cigre_lv_network() -> tuple[pp.pandapowerNet, dict]:
    """Create the CIGRE LV benchmark network and return metadata for the residential feeder."""
    net = pn.create_cigre_network_lv()

    # Residential LV buses (Bus R1..Bus R18)
    res_bus_mask = net.bus["name"].str.startswith("Bus R") & (net.bus["vn_kv"] < 1.0)
    res_bus_indices = net.bus.index[res_bus_mask].tolist()

    # Residential loads (Load R1, R11, R15, R16, R17, R18)
    res_load_mask = net.load["name"].str.startswith("Load R")
    res_load_indices = net.load.index[res_load_mask].tolist()

    # Residential transformer (Trafo R0-R1, 0.5 MVA)
    res_trafo_idx = int(net.trafo.index[net.trafo["name"] == "Trafo R0-R1"][0])
    res_trafo_sn_kva = float(net.trafo.loc[res_trafo_idx, "sn_mva"] * 1000.0)

    # Residential LV lines (both endpoints in res_bus_indices)
    res_bus_set = set(res_bus_indices)
    res_line_indices = [
        int(idx)
        for idx, row in net.line.iterrows()
        if int(row["from_bus"]) in res_bus_set and int(row["to_bus"]) in res_bus_set
    ]

    # Base nominal residential active/reactive loads (MW, Mvar)
    base_p_mw = net.load.loc[res_load_indices, "p_mw"].to_numpy(dtype=float)
    base_q_mvar = net.load.loc[res_load_indices, "q_mvar"].to_numpy(dtype=float)
    load_buses = net.load.loc[res_load_indices, "bus"].to_numpy(dtype=int)

    # Distribute residential PV proportionally to nominal bus load
    pv_weights = base_p_mw / base_p_mw.sum()

    # Tail bus (Bus R18)
    tail_bus_idx = int(net.bus.index[net.bus["name"] == "Bus R18"][0])

    meta = {
        "res_bus_indices": res_bus_indices,
        "res_load_indices": res_load_indices,
        "res_load_buses": load_buses,
        "res_trafo_idx": res_trafo_idx,
        "res_trafo_sn_kva": res_trafo_sn_kva,
        "res_line_indices": res_line_indices,
        "base_p_mw": base_p_mw,
        "base_q_mvar": base_q_mvar,
        "pv_weights": pv_weights,
        "total_nominal_load_kw": float(base_p_mw.sum() * 1000.0),
        "tail_bus_idx": tail_bus_idx,
    }
    return net, meta


def run_ac_power_flow(net: pp.pandapowerNet) -> None:
    """Run Newton-Raphson AC power flow with numba disabled for deterministic portability."""
    pp.runpp(net, algorithm="nr", numba=False, enforce_q_lims=False)
