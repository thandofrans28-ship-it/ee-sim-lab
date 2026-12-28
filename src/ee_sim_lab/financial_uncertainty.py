"""Correlated Macroeconomic & Realistic Downside Financial Uncertainty Engine for SA Solar+BESS.

Addresses Directive 007 §6: challenges optimistic 100% positive-NPV models by explicitly
incorporating household consumption uncertainty, fixed municipal/solar charges, early inverter
failure risk, CAPEX overruns, and correlated inflation/tariff/WACC shocks.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any

from ee_sim_lab.monte_carlo import MonteCarloConfig, _percentile, compute_lifecycle_economics


@dataclass(frozen=True)
class FinancialUncertaintyConfig:
    trials: int = 1000
    seed: int = 42
    pv_peak_kw: float = 8.0
    bess_cap_kwh: float = 15.0
    year1_gross_savings_zar: float = 58_589.44
    inflation_mean: float = 0.055
    inflation_std: float = 0.015
    tariff_spread_over_infl_mean: float = 0.025
    tariff_spread_std: float = 0.025
    real_wacc_mean: float = 0.045
    real_wacc_std: float = 0.018
    capex_mult_mean: float = 1.00
    capex_mult_std: float = 0.10
    # Realistic downside stress parameters (defaults preserve backward-compatible baseline)
    demand_mult_mean: float = 1.00
    demand_mult_std: float = 0.0
    fixed_surcharge_zar_per_year_max: float = 0.0
    early_inverter_failure_prob: float = 0.0


def run_financial_uncertainty_study(cfg: FinancialUncertaintyConfig | None = None) -> dict[str, Any]:
    c = cfg or FinancialUncertaintyConfig()
    rng = random.Random(c.seed)

    npvs: list[float] = []
    irrs: list[float] = []
    paybacks_le_7 = 0
    positive_npvs = 0

    for _ in range(c.trials):
        infl = max(0.02, min(0.12, rng.gauss(c.inflation_mean, c.inflation_std)))
        tar_esc = max(0.01, min(0.18, infl + rng.gauss(c.tariff_spread_over_infl_mean, c.tariff_spread_std)))
        disc = max(0.04, min(0.22, infl + rng.gauss(c.real_wacc_mean, c.real_wacc_std)))
        capex_mult = max(0.75, min(1.45, rng.gauss(c.capex_mult_mean, c.capex_mult_std)))
        demand_mult = max(0.40, min(1.35, rng.gauss(c.demand_mult_mean, c.demand_mult_std))) if c.demand_mult_std > 0 else c.demand_mult_mean
        fixed_charge = rng.uniform(0.0, c.fixed_surcharge_zar_per_year_max) if c.fixed_surcharge_zar_per_year_max > 0 else 0.0
        inv_repl_yr = 6 if (c.early_inverter_failure_prob > 0 and rng.random() < c.early_inverter_failure_prob) else 12

        mc_cfg = MonteCarloConfig(
            pv_peak_kw=c.pv_peak_kw,
            bess_cap_kwh=c.bess_cap_kwh,
            pv_capex_zar_per_kwp=14_500.0 * capex_mult,
            bess_capex_zar_per_kwh=6_500.0 * capex_mult,
            inverter_bos_zar=28_000.0 * capex_mult,
            inverter_replacement_year=inv_repl_yr,
            discount_rate=disc,
            tariff_escalation_rate=tar_esc,
            om_escalation_rate=infl,
            incremental_fixed_charge_zar_per_year=fixed_charge,
        )
        econ = compute_lifecycle_economics(mc_cfg, (c.year1_gross_savings_zar * demand_mult) / 365.0)
        npv = econ["npv_zar"]
        npvs.append(npv)
        if npv > 0.0:
            positive_npvs += 1
        if econ["irr_pct"] is not None:
            irrs.append(econ["irr_pct"])
        if econ["discounted_payback_years"] is not None and econ["discounted_payback_years"] <= 7.0:
            paybacks_le_7 += 1

    npvs.sort()
    irrs.sort()
    return {
        "model": "sa_correlated_financial_uncertainty_v2",
        "disclaimer": "Scenario probabilities conditional on stated assumptions; NOT empirically calibrated forecasts.",
        "config": asdict(c),
        "prob_positive_npv_pct": round(100.0 * positive_npvs / c.trials, 2),
        "prob_discounted_payback_le_7yr_pct": round(100.0 * paybacks_le_7 / c.trials, 2),
        "npv_zar": {
            "mean": round(sum(npvs) / len(npvs), 2),
            "p5_downside": round(_percentile(npvs, 5.0), 2),
            "p50_median": round(_percentile(npvs, 50.0), 2),
            "p95_upside": round(_percentile(npvs, 95.0), 2),
        },
        "irr_pct": {
            "p5": round(_percentile(irrs, 5.0), 2) if irrs else None,
            "p50": round(_percentile(irrs, 50.0), 2) if irrs else None,
            "p95": round(_percentile(irrs, 95.0), 2) if irrs else None,
        },
    }
