"""IEEE Std 80 Substation Grounding Grid Resistance, GPR & Touch/Step Voltage Safety.

Implements educational substation earthing calculations per IEEE Std 80:
- Sverak grid resistance to remote earth R_g (Ohm)
- Ground Potential Rise: GPR = I_G * R_g (V)
- Surface-layer derating factor C_s for crushed-rock high-resistivity surfacing
- Tolerable Step and Touch voltages for 50 kg (k=0.116) and 70 kg (k=0.157) body
  weights given fault clearing duration t_s (s).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GroundingSafetyResult:
    grid_resistance_ohm: float
    gpr_v: float
    surface_derating_cs: float
    tolerable_touch_v: float
    tolerable_step_v: float
    gpr_below_touch_limit: bool


def surface_layer_derating_cs(
    soil_resistivity_ohm_m: float,
    surface_resistivity_ohm_m: float,
    surface_thickness_m: float,
) -> float:
    """IEEE Std 80 empirical approximation for crushed-rock surface-layer derating factor C_s."""
    if soil_resistivity_ohm_m <= 0 or surface_resistivity_ohm_m <= 0 or surface_thickness_m < 0:
        raise ValueError("Resistivities must be positive and thickness non-negative")
    if surface_thickness_m == 0.0:
        return 1.0
    return 1.0 - (0.09 * (1.0 - soil_resistivity_ohm_m / surface_resistivity_ohm_m)) / (
        2.0 * surface_thickness_m + 0.09
    )


def evaluate_substation_grounding(
    soil_resistivity_ohm_m: float,
    grid_area_m2: float,
    total_buried_conductor_m: float,
    burial_depth_m: float,
    max_grid_current_a: float,
    fault_duration_s: float = 0.5,
    *,
    body_mass_kg: int = 50,
    surface_resistivity_ohm_m: float | None = None,
    surface_thickness_m: float = 0.15,
) -> GroundingSafetyResult:
    """Compute Sverak grid resistance, GPR, and IEEE Std 80 tolerable touch & step voltages."""
    if (
        soil_resistivity_ohm_m <= 0
        or grid_area_m2 <= 0
        or total_buried_conductor_m <= 0
        or burial_depth_m < 0
        or max_grid_current_a < 0
        or fault_duration_s <= 0
    ):
        raise ValueError("Invalid physical parameters for grounding grid")
    if body_mass_kg not in (50, 70):
        raise ValueError("body_mass_kg must be 50 or 70 per IEEE Std 80")

    # Sverak equation
    term_area = 1.0 / math.sqrt(20.0 * grid_area_m2)
    depth_fac = 1.0 + 1.0 / (1.0 + burial_depth_m * math.sqrt(20.0 / grid_area_m2))
    r_g = soil_resistivity_ohm_m * ((1.0 / total_buried_conductor_m) + term_area * depth_fac)
    gpr = max_grid_current_a * r_g

    rho_s = surface_resistivity_ohm_m if surface_resistivity_ohm_m is not None else soil_resistivity_ohm_m
    cs = (
        surface_layer_derating_cs(soil_resistivity_ohm_m, rho_s, surface_thickness_m)
        if surface_resistivity_ohm_m is not None
        else 1.0
    )

    k_body = 0.116 if body_mass_kg == 50 else 0.157
    inv_sqrt_t = k_body / math.sqrt(fault_duration_s)
    e_touch = (1000.0 + 1.5 * cs * rho_s) * inv_sqrt_t
    e_step = (1000.0 + 6.0 * cs * rho_s) * inv_sqrt_t

    return GroundingSafetyResult(
        grid_resistance_ohm=r_g,
        gpr_v=gpr,
        surface_derating_cs=cs,
        tolerable_touch_v=e_touch,
        tolerable_step_v=e_step,
        gpr_below_touch_limit=gpr <= e_touch,
    )
