"""Energy Economics: Levelized Cost of Energy (LCOE), Storage (LCOS) & Discounted Payback.

Standard project-finance metrics for South African renewable & BESS evaluation:
- Capital Recovery Factor: CRF = r*(1+r)^N / ((1+r)^N - 1)
- LCOE = (Capex * CRF + Fixed_OM) / Annual_Energy_kWh + Variable_OM
- LCOS = (Capex * CRF + Fixed_OM + Annual_Charging_Cost) / Annual_Discharged_kWh
- Discounted Payback Period (years) with explicit WACC/discount rate
"""

from __future__ import annotations

from dataclasses import dataclass


def capital_recovery_factor(discount_rate: float, lifetime_years: int) -> float:
    """Compute Capital Recovery Factor (CRF) for annualizing capital expenditure."""
    if discount_rate < 0 or lifetime_years <= 0:
        raise ValueError("discount_rate >= 0 and lifetime_years > 0 required")
    if discount_rate == 0.0:
        return 1.0 / lifetime_years
    fac = (1.0 + discount_rate) ** lifetime_years
    return discount_rate * fac / (fac - 1.0)


@dataclass(frozen=True)
class LCOEResult:
    crf: float
    annualized_capex_zar: float
    total_annual_cost_zar: float
    lcoe_zar_per_kwh: float


def compute_lcoe(
    capex_zar: float,
    fixed_om_zar_per_year: float,
    annual_energy_kwh: float,
    *,
    discount_rate: float = 0.09,
    lifetime_years: int = 20,
    variable_om_zar_per_kwh: float = 0.0,
) -> LCOEResult:
    """Compute Levelized Cost of Energy (ZAR/kWh)."""
    if capex_zar < 0 or fixed_om_zar_per_year < 0 or annual_energy_kwh <= 0 or variable_om_zar_per_kwh < 0:
        raise ValueError("Costs must be non-negative and annual_energy_kwh > 0")
    crf = capital_recovery_factor(discount_rate, lifetime_years)
    ann_cap = capex_zar * crf
    tot_ann = ann_cap + fixed_om_zar_per_year + variable_om_zar_per_kwh * annual_energy_kwh
    return LCOEResult(
        crf=crf,
        annualized_capex_zar=ann_cap,
        total_annual_cost_zar=tot_ann,
        lcoe_zar_per_kwh=tot_ann / annual_energy_kwh,
    )


def compute_lcos(
    capex_zar: float,
    fixed_om_zar_per_year: float,
    annual_discharged_kwh: float,
    charging_price_zar_per_kwh: float,
    round_trip_efficiency: float = 0.88,
    *,
    discount_rate: float = 0.09,
    lifetime_years: int = 12,
) -> float:
    """Compute Levelized Cost of Storage (ZAR/kWh discharged) accounting for RTE losses."""
    if capex_zar < 0 or fixed_om_zar_per_year < 0 or annual_discharged_kwh <= 0 or charging_price_zar_per_kwh < 0:
        raise ValueError("Costs must be non-negative and annual_discharged_kwh > 0")
    if not (0.0 < round_trip_efficiency <= 1.0):
        raise ValueError("round_trip_efficiency must be in (0, 1]")
    crf = capital_recovery_factor(discount_rate, lifetime_years)
    charging_cost = (annual_discharged_kwh / round_trip_efficiency) * charging_price_zar_per_kwh
    annual_cost = capex_zar * crf + fixed_om_zar_per_year + charging_cost
    return annual_cost / annual_discharged_kwh


def discounted_payback_years(
    capex_zar: float,
    annual_net_savings_zar: float,
    discount_rate: float = 0.09,
    max_years: int = 30,
) -> float | None:
    """Return fractional discounted payback period in years, or None if never recovered."""
    if capex_zar <= 0 or annual_net_savings_zar <= 0 or discount_rate < 0:
        raise ValueError("capex_zar > 0, annual_net_savings_zar > 0, discount_rate >= 0 required")
    cum_pv = 0.0
    for yr in range(1, max_years + 1):
        pv = annual_net_savings_zar / ((1.0 + discount_rate) ** yr)
        if cum_pv + pv >= capex_zar:
            frac = (capex_zar - cum_pv) / pv
            return (yr - 1) + frac
        cum_pv += pv
    return None
