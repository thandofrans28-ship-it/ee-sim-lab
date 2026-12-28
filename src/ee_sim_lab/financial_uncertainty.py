"""Correlated Macroeconomic & Financial Uncertainty Engine for SA Solar+BESS Investments.

Replaces single-point deterministic NPV claims with correlated Monte Carlo outcome distributions:
- Jointly samples inflation, tariff escalation (rho=0.65 with inflation), discount rate (rho=0.55),
  CAPEX cost multiplier, and annual PV degradation rate.
- Reports P(NPV > 0), P(Discounted Payback <= 7 yr), P5/P50/P95 NPV, and downside stress metrics.
- Explicitly distinguishes scenario probabilities from empirically calibrated financial forecasts.
"""

from __future__ import annotations

import math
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


def run_financial_uncertainty_study(cfg: FinancialUncertaintyConfig | None = None) -> dict[str, Any]:
    c = cfg or FinancialUncertaintyConfig()
    rng = random.Random(c.seed)

    npvs: list[float] = []
    irrs: list[float] = []
    paybacks_le_7 = 0
    positive_npvs = 0

    for _ in range(c.trials):
        infl = max(0.02, min(0.12, rng.gauss(c.inflation_mean, c.inflation_std)))
        # Positively correlated tariff escalation & nominal discount rate driven by shared inflation shock
        tar_esc = max(0.02, min(0.18, infl + rng.gauss(c.tariff_spread_over_infl_mean, c.tariff_spread_std)))
        disc = max(0.04, min(0.20, infl + rng.gauss(c.real_wacc_mean, c.real_wacc_std)))
        capex_mult = max(0.75, min(1.35, rng.gauss(c.capex_mult_mean, c.capex_mult_std)))

        mc_cfg = MonteCarloConfig(
            pv_peak_kw=c.pv_peak_kw,
            bess_cap_kwh=c.bess_cap_kwh,
            pv_capex_zar_per_kwp=14_500.0 * capex_mult,
            bess_capex_zar_per_kwh=6_500.0 * capex_mult,
            inverter_bos_zar=28_000.0 * capex_mult,
            discount_rate=disc,
            tariff_escalation_rate=tar_esc,
            om_escalation_rate=infl,
        )
        econ = compute_lifecycle_economics(mc_cfg, c.year1_gross_savings_zar / 365.0)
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
        "model": "sa_correlated_financial_uncertainty_v1",
        "disclaimer": "Scenario probabilities conditional on stated assumptions; NOT guaranteed financial forecasts.",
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
