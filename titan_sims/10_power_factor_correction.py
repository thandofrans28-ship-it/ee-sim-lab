"""10_power_factor_correction.py — Industrial 3-phase power factor correction capacitor bank sizing & Eskom demand savings."""

from __future__ import annotations

import math


def run_simulation() -> dict:
    # 350 kW industrial workshop at PF = 0.74 lagging -> target PF = 0.96 lagging
    p_kw = 350.0
    pf_before = 0.74
    pf_target = 0.96
    demand_charge_zar_per_kva_mo = 265.0  # Indicative Eskom Megaflex network demand charge

    phi1 = math.acos(pf_before)
    phi2 = math.acos(pf_target)
    q_before_kvar = p_kw * math.tan(phi1)
    q_after_kvar = p_kw * math.tan(phi2)
    q_bank_kvar = q_before_kvar - q_after_kvar

    s_before_kva = p_kw / pf_before
    s_after_kva = p_kw / pf_target
    kva_saved = s_before_kva - s_after_kva
    monthly_savings_zar = kva_saved * demand_charge_zar_per_kva_mo
    annual_savings_zar = monthly_savings_zar * 12.0

    # Independent conservation check: S^2 = P^2 + Q^2
    s_check = math.hypot(p_kw, q_after_kvar)
    err_kva = abs(s_check - s_after_kva)

    return {
        "id": "10_power_factor_correction",
        "title": "3-Phase Industrial Power Factor Correction & Eskom kVA Demand Savings",
        "active_power_kw": p_kw,
        "pf_before": pf_before,
        "pf_target": pf_target,
        "required_capacitor_bank_kvar": round(q_bank_kvar, 2),
        "apparent_power_before_kva": round(s_before_kva, 2),
        "apparent_power_after_kva": round(s_after_kva, 2),
        "kva_demand_reduction": round(kva_saved, 2),
        "estimated_annual_savings_zar": round(annual_savings_zar, 2),
        "pythagorean_closure_error_kva": round(err_kva, 8),
        "validated": err_kva < 1e-6 and q_bank_kvar > 0 and s_after_kva < s_before_kva,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_simulation(), indent=2))
