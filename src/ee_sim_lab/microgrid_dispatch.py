"""24-Hour TOU-Aware Microgrid Battery Dispatch & Peak-Shaving Controller for ee-sim-lab.

Compares naive self-consumption vs Eskom-style Time-of-Use (TOU) tariff-aware BESS
dispatch with strict energy conservation accounting. Zero external dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class MicrogridBessConfig:
    capacity_kwh: float = 15.0
    max_power_kw: float = 5.0
    soc_min_frac: float = 0.20
    soc_max_frac: float = 0.95
    soc_init_frac: float = 0.50
    roundtrip_eff: float = 0.90
    offpeak_zar_kwh: float = 0.95
    standard_zar_kwh: float = 1.65
    peak_zar_kwh: float = 4.20


def default_sa_tou_tariffs_24h(cfg: MicrogridBessConfig) -> list[float]:
    """24-hour Eskom-style weekday TOU tariff vector (Peak: 07-10 & 18-20, Off-Peak: 22-06)."""
    tariffs = []
    for h in range(24):
        if h in (7, 8, 9, 18, 19):
            tariffs.append(cfg.peak_zar_kwh)
        elif h < 6 or h >= 22:
            tariffs.append(cfg.offpeak_zar_kwh)
        else:
            tariffs.append(cfg.standard_zar_kwh)
    return tariffs


def simulate_microgrid_tou_dispatch(
    load_kw: Sequence[float],
    pv_kw: Sequence[float],
    cfg: MicrogridBessConfig = MicrogridBessConfig(),
    tou_arbitrage: bool = True,
) -> dict[str, float]:
    """Simulate 24-hour microgrid dispatch with strict energy-conservation residual check."""
    if len(load_kw) != 24 or len(pv_kw) != 24:
        raise ValueError("load_kw and pv_kw must each have 24 hourly entries")

    tariffs = default_sa_tou_tariffs_24h(cfg)
    eta_ch = math.sqrt(cfg.roundtrip_eff)
    eta_dis = math.sqrt(cfg.roundtrip_eff)
    soc_min = cfg.capacity_kwh * cfg.soc_min_frac
    soc_max = cfg.capacity_kwh * cfg.soc_max_frac
    soc = cfg.capacity_kwh * cfg.soc_init_frac
    soc_start = soc

    grid_import_kwh = 0.0
    grid_export_kwh = 0.0
    total_charge_in_kwh = 0.0
    total_discharge_out_kwh = 0.0
    total_bess_loss_kwh = 0.0
    bill_zar = 0.0

    for h in range(24):
        net_kw = load_kw[h] - pv_kw[h]
        price = tariffs[h]
        charge_kw = 0.0
        dis_kw = 0.0

        if net_kw < 0.0:
            # Excess PV charges BESS first
            surplus = -net_kw
            max_ch = min(cfg.max_power_kw, (soc_max - soc) / eta_ch)
            charge_kw = min(surplus, max(0.0, max_ch))
            soc += charge_kw * eta_ch
            total_charge_in_kwh += charge_kw
            total_bess_loss_kwh += charge_kw * (1.0 - eta_ch)
            grid_export_kwh += surplus - charge_kw
        else:
            # Deficit: if tou_arbitrage is enabled, pre-charge during early-morning off-peak (h < 6)
            # and reserve stored energy for high-cost Peak windows (R 4.20/kWh).
            if tou_arbitrage and h < 6 and price <= cfg.offpeak_zar_kwh + 1e-9:
                max_ch = min(cfg.max_power_kw, (soc_max - soc) / eta_ch)
                charge_kw = max(0.0, max_ch)
                soc += charge_kw * eta_ch
                total_charge_in_kwh += charge_kw
                total_bess_loss_kwh += charge_kw * (1.0 - eta_ch)
                imp = net_kw + charge_kw
                grid_import_kwh += imp
                bill_zar += imp * price
            elif (not tou_arbitrage) or price >= cfg.peak_zar_kwh - 1e-9:
                max_dis = min(cfg.max_power_kw, (soc - soc_min) * eta_dis)
                dis_kw = min(net_kw, max(0.0, max_dis))
                soc -= dis_kw / eta_dis
                total_discharge_out_kwh += dis_kw
                total_bess_loss_kwh += dis_kw * (1.0 / eta_dis - 1.0)
                imp = net_kw - dis_kw
                grid_import_kwh += imp
                bill_zar += imp * price
            else:
                grid_import_kwh += net_kw
                bill_zar += net_kw * price

    # Strict energy balance: PV + GridImport + (SoC_start - SoC_end) == Load + GridExport + BessLoss
    lhs = sum(pv_kw) + grid_import_kwh + (soc_start - soc)
    rhs = sum(load_kw) + grid_export_kwh + total_bess_loss_kwh
    residual = abs(lhs - rhs)

    return {
        "bill_zar": round(bill_zar, 2),
        "grid_import_kwh": round(grid_import_kwh, 4),
        "grid_export_kwh": round(grid_export_kwh, 4),
        "final_soc_kwh": round(soc, 4),
        "bess_loss_kwh": round(total_bess_loss_kwh, 4),
        "energy_balance_residual_kwh": residual,
    }
