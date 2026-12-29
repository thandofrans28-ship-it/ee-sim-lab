"""Three-Phase Power-System Per-Unit (p.u.) Base & Multi-Zone Transformer Converter.

Implements standard power-system per-unit normalization (Glover, Sarma & Overbye):
- Z_base = V_LL_base^2 / S_base [Ohm]
- I_base = S_base / (sqrt(3) * V_LL_base) [A]
- Exact change-of-base: Z_pu_new = Z_pu_old * (S_new / S_old) * (V_old / V_new)^2
- Multi-zone voltage base propagation across step-up / step-down transformers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PerUnitBase:
    s_base_mva: float
    v_ll_base_kv: float

    def __post_init__(self) -> None:
        if self.s_base_mva <= 0 or self.v_ll_base_kv <= 0:
            raise ValueError("s_base_mva and v_ll_base_kv must be positive")

    @property
    def z_base_ohm(self) -> float:
        return (self.v_ll_base_kv ** 2) / self.s_base_mva

    @property
    def i_base_a(self) -> float:
        return (self.s_base_mva * 1000.0) / (math.sqrt(3.0) * self.v_ll_base_kv)

    def ohm_to_pu(self, z_ohm: complex | float) -> complex:
        return complex(z_ohm) / self.z_base_ohm

    def pu_to_ohm(self, z_pu: complex | float) -> complex:
        return complex(z_pu) * self.z_base_ohm

    def propagate_across_transformer(self, v_primary_kv: float, v_secondary_kv: float) -> PerUnitBase:
        """Compute secondary-zone PerUnitBase keeping S_base invariant across a transformer."""
        if v_primary_kv <= 0 or v_secondary_kv <= 0:
            raise ValueError("Transformer rated voltages must be positive")
        return PerUnitBase(
            s_base_mva=self.s_base_mva,
            v_ll_base_kv=self.v_ll_base_kv * (v_secondary_kv / v_primary_kv),
        )


def change_impedance_base(
    z_pu_old: complex | float,
    old_base: PerUnitBase,
    new_base: PerUnitBase,
) -> complex:
    """Convert per-unit impedance from old_base (equipment nameplate) to new_base (system)."""
    scale = (new_base.s_base_mva / old_base.s_base_mva) * (
        (old_base.v_ll_base_kv / new_base.v_ll_base_kv) ** 2
    )
    return complex(z_pu_old) * scale
