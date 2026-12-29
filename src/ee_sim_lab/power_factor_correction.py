"""Industrial Power Factor Correction (PFC), Maximum Demand Savings & Resonance Check.

Models 3-phase industrial/commercial power factor correction under South African
Eskom / municipal kVA Maximum Demand (MD) tariffs:
- Required reactive capacitor bank size Q_c = P * (tan(phi_1) - tan(phi_2)) [kVAr]
- Apparent power reduction Delta_S = S_1 - S_2 [kVA] and monthly ZAR demand savings
- Simple payback period (months)
- Parallel harmonic resonance order check: h_res = sqrt(S_sc_MVA * 1000 / Q_c_kvar)
  to flag dangerous proximity to 5th, 7th, 11th, or 13th VFD harmonics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PFCDesignResult:
    active_power_kw: float
    pf_initial: float
    pf_target: float
    s_initial_kva: float
    s_target_kva: float
    kva_saved: float
    required_qc_kvar: float
    monthly_saving_zar: float
    simple_payback_months: float | None
    parallel_resonance_order: float | None
    harmonic_resonance_risk: bool


def design_pfc_bank(
    active_power_kw: float,
    pf_initial: float,
    pf_target: float = 0.96,
    *,
    demand_charge_zar_per_kva_month: float = 280.0,
    cap_cost_zar_per_kvar: float = 650.0,
    fault_level_mva: float | None = None,
) -> PFCDesignResult:
    """Size a shunt capacitor bank for power factor correction and check harmonic resonance."""
    if active_power_kw <= 0:
        raise ValueError("active_power_kw must be positive")
    if not (0.1 <= pf_initial < pf_target <= 1.0):
        raise ValueError("Require 0.1 <= pf_initial < pf_target <= 1.0")
    if demand_charge_zar_per_kva_month < 0 or cap_cost_zar_per_kvar < 0:
        raise ValueError("Tariff and equipment costs must be non-negative")

    phi1 = math.acos(pf_initial)
    phi2 = math.acos(pf_target)
    qc_kvar = active_power_kw * (math.tan(phi1) - math.tan(phi2))

    s1 = active_power_kw / pf_initial
    s2 = active_power_kw / pf_target
    kva_saved = s1 - s2
    monthly_saving = kva_saved * demand_charge_zar_per_kva_month
    capex = qc_kvar * cap_cost_zar_per_kvar
    payback = (capex / monthly_saving) if monthly_saving > 0 else None

    h_res: float | None = None
    risk = False
    if fault_level_mva is not None:
        if fault_level_mva <= 0:
            raise ValueError("fault_level_mva must be positive")
        h_res = math.sqrt((fault_level_mva * 1000.0) / qc_kvar)
        # Flag if parallel resonance falls within +/-0.4 of characteristic 6-pulse harmonics
        risk = any(abs(h_res - h) <= 0.4 for h in (5.0, 7.0, 11.0, 13.0))

    return PFCDesignResult(
        active_power_kw=active_power_kw,
        pf_initial=pf_initial,
        pf_target=pf_target,
        s_initial_kva=s1,
        s_target_kva=s2,
        kva_saved=kva_saved,
        required_qc_kvar=qc_kvar,
        monthly_saving_zar=monthly_saving,
        simple_payback_months=payback,
        parallel_resonance_order=h_res,
        harmonic_resonance_risk=risk,
    )
