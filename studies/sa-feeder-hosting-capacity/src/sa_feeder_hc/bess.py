"""Battery Energy Storage System (BESS) dispatch for LV feeder voltage mitigation.

Implements a deterministic solar self-consumption / midday peak-shaving controller:
- Charges during midday PV surplus (or when PV exceeds local load) up to rated C-rate and SoC_max.
- Discharges during evening peak hours (17:00-22:00 SAST) when load exceeds PV, down to SoC_min.
- Strictly enforces energy conservation and SoC bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class BessParams:
    """Parameters for a distributed residential BESS aggregated at a feeder bus."""

    energy_kwh: float  # Usable nominal energy capacity (kWh)
    c_rate: float = 0.5  # Max charge/discharge power as multiple of energy_kwh (kW/kWh)
    eta_ch: float = 0.95  # Charging efficiency (AC -> stored DC)
    eta_dis: float = 0.95  # Discharging efficiency (stored DC -> AC)
    soc_min: float = 0.10  # Minimum State of Charge (fraction)
    soc_max: float = 0.90  # Maximum State of Charge (fraction)
    soc_init: float = 0.25  # Initial State of Charge at hour 0 (fraction)
    discharge_start_hour: int = 17  # Evening discharge window start (SAST)
    discharge_end_hour: int = 23  # Evening discharge window end (exclusive, SAST)

    @property
    def p_max_kw(self) -> float:
        return self.energy_kwh * self.c_rate


def simulate_bess_day(
    pv_kw: np.ndarray,
    load_kw: np.ndarray,
    params: BessParams,
    dt_hours: float = 1.0,
) -> dict[str, np.ndarray]:
    """Simulate 24-hour (or N-step) BESS dispatch at a bus.

    Sign convention:
      p_bess_net_kw > 0 => discharging into the bus (acts like generation)
      p_bess_net_kw < 0 => charging from the bus (acts like load)

    Returns dict with keys: p_ch_kw, p_dis_kw, p_bess_net_kw, soc, energy_loss_kwh.
    """
    n = len(pv_kw)
    p_ch = np.zeros(n, dtype=float)
    p_dis = np.zeros(n, dtype=float)
    soc = np.zeros(n + 1, dtype=float)
    soc[0] = params.soc_init

    if params.energy_kwh <= 0.0:
        return {
            "p_ch_kw": p_ch,
            "p_dis_kw": p_dis,
            "p_bess_net_kw": np.zeros(n, dtype=float),
            "soc": soc[:-1],
            "soc_end": np.array([soc[0]]),
            "energy_loss_kwh": np.zeros(n, dtype=float),
        }

    p_max = params.p_max_kw
    e_cap = params.energy_kwh

    for t in range(n):
        hour = t % 24
        surplus = pv_kw[t] - load_kw[t]

        if surplus > 0.0:
            # Charge from PV surplus
            headroom_kwh = max(0.0, (params.soc_max - soc[t]) * e_cap)
            max_ac_in_kw = headroom_kwh / (params.eta_ch * dt_hours)
            ch = min(surplus, p_max, max_ac_in_kw)
            p_ch[t] = ch
            soc[t + 1] = soc[t] + (ch * params.eta_ch * dt_hours) / e_cap
        elif params.discharge_start_hour <= hour < params.discharge_end_hour and surplus < 0.0:
            # Discharge during evening peak to offset net load
            deficit = -surplus
            available_kwh = max(0.0, (soc[t] - params.soc_min) * e_cap)
            max_ac_out_kw = (available_kwh * params.eta_dis) / dt_hours
            dis = min(deficit, p_max, max_ac_out_kw)
            p_dis[t] = dis
            soc[t + 1] = soc[t] - (dis / params.eta_dis * dt_hours) / e_cap
        else:
            soc[t + 1] = soc[t]

    energy_loss = p_ch * (1.0 - params.eta_ch) * dt_hours + p_dis * (1.0 / params.eta_dis - 1.0) * dt_hours
    return {
        "p_ch_kw": p_ch,
        "p_dis_kw": p_dis,
        "p_bess_net_kw": p_dis - p_ch,
        "soc": soc[:-1],
        "soc_end": np.array([soc[-1]]),
        "energy_loss_kwh": energy_loss,
    }
