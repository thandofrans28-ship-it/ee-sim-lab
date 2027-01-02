"""Optimal Power Flow (DC-OPF) with Transmission Thermal Congestion & LMP Calculation.

Solves a 3-bus meshed transmission network DC-OPF (classic Kirschen & Strbac /
Wood & Wollenberg congested 3-bus benchmark) with exact KKT optimality conditions,
computing optimal generator dispatch, line flows, Locational Marginal Prices (LMPs),
and merchandising/congestion surplus. Zero external dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThreeBusOPFSpec:
    """Symmetric or asymmetric 3-bus meshed triangle (Buses 1, 2, 3).

    Generators at Bus 1 (cheap, cost c1, limit p1_max) and Bus 2 (expensive, cost c2, limit p2_max).
    Load D at Bus 3. Line reactances x12, x13, x23 with thermal limit f12_max on line 1-2.
    """

    c1_zar_per_mwh: float = 500.0
    c2_zar_per_mwh: float = 1200.0
    p1_max_mw: float = 300.0
    p2_max_mw: float = 300.0
    demand_bus3_mw: float = 180.0
    x12: float = 0.1
    x13: float = 0.1
    x23: float = 0.1
    f12_max_mw: float = 40.0


def solve_three_bus_dc_opf(spec: ThreeBusOPFSpec) -> dict:
    """Exact KKT analytical solver for the 3-bus meshed DC-OPF with line 1-2 thermal limit.

    Using Bus 3 as reference (theta_3 = 0):
    Power Transfer Distribution Factors (PTDFs) to Bus 3 on line 1-2:
      ptdf_1_to_3_on_12 = x23 / (x12 + x13 + x23)
      ptdf_2_to_3_on_12 = -x13 / (x12 + x13 + x23)
    Wait: for equal reactances (x12=x13=x23), 1 MW from Bus 1 -> Bus 3 splits 2/3 direct (1->3)
    and 1/3 via 1->2->3 (f12 = +1/3 * P1). 1 MW from Bus 2 -> Bus 3 splits 2/3 direct (2->3)
    and 1/3 via 2->1->3 (f12 = -1/3 * P2).
    """
    if spec.demand_bus3_mw < 0 or spec.f12_max_mw < 0:
        raise ValueError("Demand and thermal limit must be non-negative")
    if spec.demand_bus3_mw > spec.p1_max_mw + spec.p2_max_mw:
        raise ValueError("Infeasible: demand exceeds total installed generation capacity")

    denom = spec.x12 + spec.x13 + spec.x23
    a1 = spec.x13 / denom  # shift factor of P1 on f12 (flow 1->2)
    a2 = -spec.x23 / denom  # shift factor of P2 on f12 (flow 1->2)
    # Wait: check KVL around loop 1-2-3:
    # f12*x12 + f23*x23 - f13*x13 = 0, with f13 + f12 = P1 and f23 - f12 = P2
    # => f12*(x12 + x23 + x13) = x13*P1 - x23*P2  => f12 = (x13*P1 - x23*P2) / (x12+x13+x23). Exact!

    # Merit order: the cheaper generator is dispatched first (ties keep the historical
    # preference for bus 1). Previously bus 1 was always assumed cheapest.
    d = spec.demand_bus3_mw
    if spec.c2_zar_per_mwh < spec.c1_zar_per_mwh:
        p2_unc = min(spec.p2_max_mw, d)
        p1_unc = d - p2_unc
    else:
        p1_unc = min(spec.p1_max_mw, d)
        p2_unc = d - p1_unc
    if p1_unc > spec.p1_max_mw + 1e-9 or p2_unc > spec.p2_max_mw + 1e-9:
        raise ValueError("Infeasible: demand exceeds total installed generation capacity")
    f12_unc = a1 * p1_unc + a2 * p2_unc

    congested = False
    if f12_unc <= spec.f12_max_mw + 1e-12:
        p1, p2 = p1_unc, p2_unc
        f12 = f12_unc
        # Marginal generator sets uniform LMP across all 3 buses
        # The marginal unit is the one that is running but not at its maximum.
        if p1 > 1e-9 and p2 > 1e-9:
            lmp = max(spec.c1_zar_per_mwh, spec.c2_zar_per_mwh)
        elif p2 <= 1e-9:
            lmp = spec.c1_zar_per_mwh
        else:
            lmp = spec.c2_zar_per_mwh
        lmp1 = lmp2 = lmp3 = lmp
        mu_12 = 0.0
    else:
        # Binding thermal constraint: a1*P1 + a2*P2 = f12_max and P1 + P2 = D
        # => (a1 - a2)*P1 + a2*D = f12_max => P1 = (f12_max - a2*D) / (a1 - a2)
        congested = True
        p1 = (spec.f12_max_mw - a2 * spec.demand_bus3_mw) / (a1 - a2)
        p2 = spec.demand_bus3_mw - p1
        if p1 < -1e-9 or p2 < -1e-9 or p1 > spec.p1_max_mw + 1e-9 or p2 > spec.p2_max_mw + 1e-9:
            raise ValueError("Infeasible: thermal constraint cannot be satisfied within generator bounds")
        f12 = a1 * p1 + a2 * p2

        # Exact KKT shadow price mu_12 for f12 <= f12_max:
        # dL/dP1 = c1 - lambda_3 + mu_12 * a1 = 0
        # dL/dP2 = c2 - lambda_3 + mu_12 * a2 = 0
        # Subtracting: (c2 - c1) = mu_12 * (a1 - a2) => mu_12 = (c2 - c1) / (a1 - a2)
        mu_12 = (spec.c2_zar_per_mwh - spec.c1_zar_per_mwh) / (a1 - a2)
        lmp3 = spec.c1_zar_per_mwh + mu_12 * a1
        lmp1 = spec.c1_zar_per_mwh
        lmp2 = spec.c2_zar_per_mwh

    f13 = p1 - f12
    f23 = p2 + f12
    total_cost = p1 * spec.c1_zar_per_mwh + p2 * spec.c2_zar_per_mwh
    load_payment = spec.demand_bus3_mw * lmp3
    gen_revenue = p1 * lmp1 + p2 * lmp2
    congestion_rent = load_payment - gen_revenue

    return {
        "congested": congested,
        "p1_mw": round(p1, 6),
        "p2_mw": round(p2, 6),
        "f12_mw": round(f12, 6),
        "f13_mw": round(f13, 6),
        "f23_mw": round(f23, 6),
        "lmp_bus1_zar_per_mwh": round(lmp1, 4),
        "lmp_bus2_zar_per_mwh": round(lmp2, 4),
        "lmp_bus3_zar_per_mwh": round(lmp3, 4),
        "shadow_price_mu12_zar_per_mwh": round(mu_12, 4),
        "total_generation_cost_zar": round(total_cost, 2),
        "congestion_rent_zar": round(congestion_rent, 2),
    }
