"""LiFePO4 (LFP) Battery 1st-Order Thevenin Equivalent-Circuit Model (ECM).

Models transient terminal voltage and thermal dissipation of a battery cell/pack:
    V_t(t) = V_oc(SOC) - I(t) * R0 - V_rc(t)
    dV_rc/dt = -V_rc / (R1 * C1) + I(t) / C1
    dSOC/dt = -eta_c * I(t) / (3600 * Q_ah)

Sign convention: I > 0 is discharge, I < 0 is charge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TheveninCellParams:
    q_nom_ah: float = 100.0  # nominal capacity (Ah)
    r0_ohm: float = 0.002  # ohmic internal resistance (Ohm)
    r1_ohm: float = 0.0015  # polarization resistance (Ohm)
    c1_farad: float = 15000.0  # polarization capacitance (F), tau = R1*C1 = 22.5 s
    coulombic_eff: float = 0.995  # charge Coulombic efficiency
    v_min_v: float = 2.50  # LFP lower cutoff (V)
    v_max_v: float = 3.65  # LFP upper cutoff (V)

    def __post_init__(self) -> None:
        if self.q_nom_ah <= 0 or self.r0_ohm < 0 or self.r1_ohm < 0 or self.c1_farad <= 0:
            raise ValueError("Cell parameters must be positive (resistances non-negative)")


@dataclass(frozen=True)
class ECMStepSummary:
    final_soc: float
    min_voltage_v: float
    max_voltage_v: float
    final_voltage_v: float
    energy_delivered_wh: float
    heat_loss_wh: float
    efficiency_pct: float


def lfp_ocv_curve(soc: float) -> float:
    """Piecewise-smooth open-circuit voltage curve for a single LiFePO4 (LFP) cell (V)."""
    s = max(0.0, min(1.0, soc))
    # Characteristic flat 3.25-3.33 V plateau with steep knees near 0% and 100% SOC
    return (
        3.20
        + 0.14 * s
        - 0.45 * math.exp(-18.0 * s)
        + 0.24 * math.exp(-18.0 * (1.0 - s))
    )


def simulate_thevenin_profile(
    params: TheveninCellParams,
    currents_a: list[float],
    dt_s: float = 1.0,
    initial_soc: float = 0.80,
) -> ECMStepSummary:
    """Simulate a 1st-order Thevenin ECM over a discrete current profile (I > 0 discharge)."""
    if not currents_a:
        raise ValueError("currents_a must not be empty")
    if dt_s <= 0 or not (0.0 <= initial_soc <= 1.0):
        raise ValueError("dt_s > 0 and initial_soc in [0, 1] required")

    soc = initial_soc
    v_rc = 0.0
    tau = params.r1_ohm * params.c1_farad
    exp_fac = math.exp(-dt_s / tau) if tau > 0 else 0.0

    min_v = float("inf")
    max_v = -float("inf")
    last_v = lfp_ocv_curve(soc)
    e_out_wh = 0.0
    e_heat_wh = 0.0

    for current in currents_a:
        eff = 1.0 if current >= 0 else params.coulombic_eff
        soc = max(0.0, min(1.0, soc - (eff * current * dt_s) / (3600.0 * params.q_nom_ah)))
        # Exact analytical ZOH update for the RC branch over dt_s
        v_rc = v_rc * exp_fac + current * params.r1_ohm * (1.0 - exp_fac)
        v_t = lfp_ocv_curve(soc) - current * params.r0_ohm - v_rc

        min_v = min(min_v, v_t)
        max_v = max(max_v, v_t)
        last_v = v_t

        e_out_wh += (v_t * current * dt_s) / 3600.0
        p_heat = (current * current * params.r0_ohm) + ((v_rc * v_rc) / params.r1_ohm if params.r1_ohm > 0 else 0.0)
        e_heat_wh += (p_heat * dt_s) / 3600.0

    # Discharge (net energy delivered > 0): eta = E_delivered / (E_delivered + E_heat).
    # Charge (net energy delivered < 0): the terminal energy includes the heat, so the
    # energy stored chemically is |E_terminal| - E_heat and eta = (|E_terminal| - E_heat) / |E_terminal|.
    if e_out_wh >= 0.0:
        total_internal = e_out_wh + e_heat_wh
        eff_pct = (e_out_wh / total_internal * 100.0) if total_internal > 0 else 100.0
    else:
        e_in_wh = -e_out_wh
        eff_pct = max(0.0, (e_in_wh - e_heat_wh) / e_in_wh * 100.0)
    return ECMStepSummary(
        final_soc=soc,
        min_voltage_v=min_v,
        max_voltage_v=max_v,
        final_voltage_v=last_v,
        energy_delivered_wh=e_out_wh,
        heat_loss_wh=e_heat_wh,
        efficiency_pct=eff_pct,
    )
