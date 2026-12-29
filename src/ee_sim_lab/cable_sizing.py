"""South African SANS 10142-1 Low-Voltage Cable Sizing & Voltage-Drop Calculator.

Educational & engineering verification toolkit for LV copper/aluminium feeders:
- Design current calculation (1-phase 230 V and 3-phase 400 V)
- Derated ampacity check (ambient temperature & grouping derating factors)
- Linear voltage-drop percentage check against SANS 10142-1 5% limit
- Adiabatic short-circuit thermal withstand check (I_sc * sqrt(t) <= k * S)

Note: Conductor R/X values and ampacity ratings are parameterized or use standard
textbook PVC/XLPE copper reference tables; always confirm against the latest
SANS 10142-1 & manufacturer datasheet for physical installations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CableSpec:
    size_mm2: float
    base_ampacity_a: float
    r_ohm_per_km: float  # AC resistance at operating temperature (Ohm/km)
    x_ohm_per_km: float  # inductive reactance (Ohm/km)
    k_thermal: float = 115.0  # adiabatic factor (A*s^0.5/mm^2, 115 for PVC Cu, 143 for XLPE Cu)


# Representative PVC-insulated copper multicore cable table (reference educational values)
STANDARD_PVC_CU_CABLES: tuple[CableSpec, ...] = (
    CableSpec(1.5, 17.5, 14.48, 0.115),
    CableSpec(2.5, 24.0, 8.87, 0.110),
    CableSpec(4.0, 32.0, 5.52, 0.105),
    CableSpec(6.0, 41.0, 3.69, 0.100),
    CableSpec(10.0, 57.0, 2.19, 0.094),
    CableSpec(16.0, 76.0, 1.38, 0.090),
    CableSpec(25.0, 101.0, 0.870, 0.086),
    CableSpec(35.0, 125.0, 0.627, 0.083),
    CableSpec(50.0, 151.0, 0.463, 0.082),
    CableSpec(70.0, 192.0, 0.321, 0.080),
    CableSpec(95.0, 232.0, 0.232, 0.079),
    CableSpec(120.0, 269.0, 0.184, 0.078),
)


@dataclass(frozen=True)
class CableSizingResult:
    selected_size_mm2: float
    design_current_a: float
    derated_ampacity_a: float
    voltage_drop_v: float
    voltage_drop_pct: float
    min_fault_size_mm2: float
    compliant: bool


def evaluate_cable(
    cable: CableSpec,
    load_kw: float,
    length_m: float,
    *,
    phases: int = 3,
    voltage_v: float = 400.0,
    power_factor: float = 0.85,
    derating_factor: float = 1.0,
    max_vdrop_pct: float = 5.0,
    fault_current_ka: float = 3.0,
    fault_clearing_s: float = 0.1,
) -> CableSizingResult:
    """Evaluate a candidate LV cable for ampacity, voltage drop, and fault withstand."""
    if load_kw <= 0 or length_m <= 0 or voltage_v <= 0 or not (0.0 < power_factor <= 1.0):
        raise ValueError("load_kw, length_m, voltage_v must be positive and power_factor in (0, 1]")
    if phases not in (1, 3):
        raise ValueError("phases must be 1 or 3")
    if derating_factor <= 0:
        raise ValueError("derating_factor must be positive")

    sin_phi = math.sqrt(max(0.0, 1.0 - power_factor * power_factor))
    length_km = length_m / 1000.0

    if phases == 3:
        i_design = (load_kw * 1000.0) / (math.sqrt(3.0) * voltage_v * power_factor)
        v_drop = math.sqrt(3.0) * i_design * length_km * (
            cable.r_ohm_per_km * power_factor + cable.x_ohm_per_km * sin_phi
        )
    else:
        i_design = (load_kw * 1000.0) / (voltage_v * power_factor)
        v_drop = 2.0 * i_design * length_km * (
            cable.r_ohm_per_km * power_factor + cable.x_ohm_per_km * sin_phi
        )

    v_drop_pct = (v_drop / voltage_v) * 100.0
    derated_amp = cable.base_ampacity_a * derating_factor
    min_fault_mm2 = (fault_current_ka * 1000.0 * math.sqrt(fault_clearing_s)) / cable.k_thermal

    compliant = (
        derated_amp >= i_design
        and v_drop_pct <= max_vdrop_pct + 1e-9
        and cable.size_mm2 >= min_fault_mm2
    )
    return CableSizingResult(
        selected_size_mm2=cable.size_mm2,
        design_current_a=i_design,
        derated_ampacity_a=derated_amp,
        voltage_drop_v=v_drop,
        voltage_drop_pct=v_drop_pct,
        min_fault_size_mm2=min_fault_mm2,
        compliant=compliant,
    )


def select_minimum_cable(
    load_kw: float,
    length_m: float,
    *,
    phases: int = 3,
    voltage_v: float = 400.0,
    power_factor: float = 0.85,
    derating_factor: float = 1.0,
    max_vdrop_pct: float = 5.0,
    fault_current_ka: float = 3.0,
    fault_clearing_s: float = 0.1,
    catalog: tuple[CableSpec, ...] = STANDARD_PVC_CU_CABLES,
) -> CableSizingResult:
    """Return the smallest cable in catalog satisfying ampacity, voltage-drop, and adiabatic fault limits."""
    for spec in catalog:
        res = evaluate_cable(
            spec,
            load_kw,
            length_m,
            phases=phases,
            voltage_v=voltage_v,
            power_factor=power_factor,
            derating_factor=derating_factor,
            max_vdrop_pct=max_vdrop_pct,
            fault_current_ka=fault_current_ka,
            fault_clearing_s=fault_clearing_s,
        )
        if res.compliant:
            return res
    raise ValueError("No cable in catalog satisfies all SANS 10142-1 constraints")
