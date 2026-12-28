"""Simplified South African Energy Digital Twin (Research & Education Model).

IMPORTANT TRANSPARENCY DISCLAIMER:
This is a simplified, reproducible 2-zone research model of South Africa's 50 Hz
electricity system using public aggregate assumptions (installed coal fleet,
Energy Availability Factor [EAF], Northern Cape renewable corridor transfer limit,
utility BESS dispatch, and diurnal demand profile). It is NOT an operational
Eskom/NTCSA SCADA or dispatch model and uses zero confidential grid data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SAGridScenario:
    name: str
    coal_installed_mw: float = 38000.0
    coal_eaf: float = 0.62  # Energy Availability Factor (0.50 - 0.75)
    nuclear_mw: float = 1860.0
    solar_pv_installed_mw: float = 6500.0
    wind_installed_mw: float = 3800.0
    corridor_limit_mw: float = 7500.0  # Northern/Eastern Cape -> Gauteng export limit
    bess_power_mw: float = 1500.0
    bess_energy_mwh: float = 6000.0
    bess_roundtrip_eff: float = 0.88
    peak_demand_mw: float = 32000.0
    ocgt_peaker_mw: float = 3400.0
    ocgt_cost_zar_per_mwh: float = 5800.0
    coal_cost_zar_per_mwh: float = 650.0


def simulate_sa_24h_dispatch(scenario: SAGridScenario) -> dict:
    """Simulate a 24-hour deterministic merit-order + corridor + BESS dispatch."""
    if not (0.0 <= scenario.coal_eaf <= 1.0):
        raise ValueError("coal_eaf must be in [0, 1]")

    coal_avail = scenario.coal_installed_mw * scenario.coal_eaf
    eta_ch = math.sqrt(scenario.bess_roundtrip_eff)
    eta_dis = math.sqrt(scenario.bess_roundtrip_eff)
    soc_mwh = 0.5 * scenario.bess_energy_mwh

    total_demand_mwh = 0.0
    total_re_gen_mwh = 0.0
    total_re_curtailed_mwh = 0.0
    total_ocgt_mwh = 0.0
    total_unserved_mwh = 0.0
    total_var_cost_zar = 0.0
    max_load_shedding_mw = 0.0

    for h in range(24):
        # Stylized SA residential/industrial double-peaked demand curve (morning 08:00, evening 19:00)
        d_factor = (
            0.70
            + 0.14 * math.exp(-((h - 9.0) ** 2) / 8.0)
            + 0.30 * math.exp(-((h - 19.0) ** 2) / 7.0)
        )
        demand_mw = scenario.peak_demand_mw * min(1.0, d_factor)

        # Stylized solar PV (bell 06:00-18:00) and wind (stronger evening/night)
        solar_cf = max(0.0, math.sin(math.pi * (h - 6.0) / 12.0)) if 6 <= h <= 18 else 0.0
        wind_cf = 0.32 + 0.14 * math.cos(2.0 * math.pi * (h - 21.0) / 24.0)

        raw_re_mw = scenario.solar_pv_installed_mw * solar_cf + scenario.wind_installed_mw * wind_cf
        delivered_re_mw = min(raw_re_mw, scenario.corridor_limit_mw)
        curtailed_mw = max(0.0, raw_re_mw - delivered_re_mw)

        # Baseload nuclear + available coal
        baseload_mw = scenario.nuclear_mw + coal_avail
        net_load = demand_mw - delivered_re_mw - baseload_mw

        ocgt_mw = 0.0
        unserved_mw = 0.0

        if net_load < 0.0:
            # Surplus energy -> charge BESS
            surplus_mw = -net_load
            max_charge = min(
                scenario.bess_power_mw,
                (scenario.bess_energy_mwh - soc_mwh) / eta_ch,
            )
            charge_mw = min(surplus_mw, max(0.0, max_charge))
            soc_mwh += charge_mw * eta_ch
        else:
            # Deficit -> discharge BESS first, then OCGT peakers, then load shedding
            max_dis = min(scenario.bess_power_mw, soc_mwh * eta_dis)
            dis_mw = min(net_load, max(0.0, max_dis))
            soc_mwh -= dis_mw / eta_dis
            rem = net_load - dis_mw

            ocgt_mw = min(rem, scenario.ocgt_peaker_mw)
            unserved_mw = max(0.0, rem - ocgt_mw)

        coal_used_mw = min(coal_avail, max(0.0, demand_mw - delivered_re_mw - scenario.nuclear_mw))
        total_demand_mwh += demand_mw
        total_re_gen_mwh += delivered_re_mw
        total_re_curtailed_mwh += curtailed_mw
        total_ocgt_mwh += ocgt_mw
        total_unserved_mwh += unserved_mw
        total_var_cost_zar += coal_used_mw * scenario.coal_cost_zar_per_mwh + ocgt_mw * scenario.ocgt_cost_zar_per_mwh
        max_load_shedding_mw = max(max_load_shedding_mw, unserved_mw)

    # Eskom Stage approximation: 1 Stage ~= 1,000 MW shed
    implied_max_stage = int(math.ceil(max_load_shedding_mw / 1000.0)) if max_load_shedding_mw > 1e-6 else 0

    return {
        "scenario": scenario.name,
        "total_demand_mwh": round(total_demand_mwh, 2),
        "delivered_re_mwh": round(total_re_gen_mwh, 2),
        "curtailed_re_mwh": round(total_re_curtailed_mwh, 2),
        "re_share_pct": round(100.0 * total_re_gen_mwh / max(1.0, total_demand_mwh), 2),
        "ocgt_mwh": round(total_ocgt_mwh, 2),
        "unserved_mwh": round(total_unserved_mwh, 2),
        "max_load_shedding_mw": round(max_load_shedding_mw, 2),
        "implied_max_stage": implied_max_stage,
        "variable_generation_cost_zar": round(total_var_cost_zar, 2),
        "final_bess_soc_mwh": round(soc_mwh, 2),
    }
