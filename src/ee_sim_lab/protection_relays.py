"""IEC 60255 Inverse-Time Overcurrent Relay (IDMT) & Radial Feeder Protection Grading.

Implements standard IEC 60255-151 inverse-time overcurrent relay characteristics:
    t(I) = TMS * k / ((I / I_pickup)^alpha - 1)

Curves supported:
- Standard Inverse (SI): k=0.14, alpha=0.02
- Very Inverse (VI): k=13.5, alpha=1.0
- Extremely Inverse (EI): k=80.0, alpha=2.0
- Long-Time Inverse (LTI): k=120.0, alpha=1.0

Includes radial feeder primary/backup TMS coordination to guarantee a minimum
Coordination Time Interval (CTI, typically 0.30 s on 11 kV / 22 kV MV feeders).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

IEC_CURVES: dict[str, tuple[float, float]] = {
    "SI": (0.14, 0.02),
    "VI": (13.5, 1.0),
    "EI": (80.0, 2.0),
    "LTI": (120.0, 1.0),
}


@dataclass(frozen=True)
class IDMTRelay:
    name: str
    curve: str  # "SI", "VI", "EI", "LTI"
    pickup_a: float  # primary pickup current (A)
    tms: float  # Time Multiplier Setting (typically 0.05 .. 1.0)
    instantaneous_a: float | None = None
    instantaneous_time_s: float = 0.02

    def __post_init__(self) -> None:
        if self.curve.upper() not in IEC_CURVES:
            raise ValueError(f"Unknown IEC curve '{self.curve}'. Choose from {sorted(IEC_CURVES)}")
        if self.pickup_a <= 0:
            raise ValueError("pickup_a must be positive")
        if self.tms <= 0:
            raise ValueError("tms must be positive")

    def operating_time_s(self, fault_current_a: float) -> float:
        """Return relay trip time in seconds (inf if fault current <= pickup)."""
        if fault_current_a <= self.pickup_a:
            return math.inf
        if self.instantaneous_a is not None and fault_current_a >= self.instantaneous_a:
            return self.instantaneous_time_s
        k, alpha = IEC_CURVES[self.curve.upper()]
        psm = fault_current_a / self.pickup_a  # Plug Setting Multiplier
        return self.tms * k / ((psm ** alpha) - 1.0)


@dataclass(frozen=True)
class CoordinationCheck:
    primary_name: str
    backup_name: str
    fault_current_a: float
    primary_time_s: float
    backup_time_s: float
    actual_cti_s: float
    required_cti_s: float
    coordinated: bool


def calculate_required_tms(
    curve: str,
    pickup_a: float,
    fault_current_a: float,
    target_time_s: float,
    min_tms: float = 0.05,
) -> float:
    """Solve for the exact TMS required to achieve target_time_s at fault_current_a."""
    if fault_current_a <= pickup_a:
        raise ValueError("fault_current_a must exceed pickup_a")
    if target_time_s <= 0:
        raise ValueError("target_time_s must be positive")
    k, alpha = IEC_CURVES[curve.upper()]
    psm = fault_current_a / pickup_a
    tms = target_time_s * ((psm ** alpha) - 1.0) / k
    return max(min_tms, tms)


def verify_radial_coordination(
    primary: IDMTRelay,
    backup: IDMTRelay,
    fault_current_a: float,
    required_cti_s: float = 0.30,
) -> CoordinationCheck:
    """Verify backup relay operates at least required_cti_s after primary relay."""
    t_prim = primary.operating_time_s(fault_current_a)
    t_back = backup.operating_time_s(fault_current_a)
    cti = t_back - t_prim
    return CoordinationCheck(
        primary_name=primary.name,
        backup_name=backup.name,
        fault_current_a=fault_current_a,
        primary_time_s=t_prim,
        backup_time_s=t_back,
        actual_cti_s=cti,
        required_cti_s=required_cti_s,
        coordinated=(math.isfinite(t_prim) and math.isfinite(t_back) and cti >= required_cti_s - 1e-9),
    )
