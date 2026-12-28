"""Reproducible Monte Carlo, Convergence & Lifecycle-Economics Engine for SA Solar + BESS Microgrids.

Zero-dependency, deterministic (seeded) stochastic power-balance & engineering-economics model:
- True Interval LOLP (fraction of 15-min intervals with unserved load > 0)
- LOLE (Loss-of-Load Expectation in hours/day and hours/year)
- Daily Interruption Probability (days with >= 1 unserved interval, separately reported)
- Day-Cluster Percentile Bootstrap 95% CI (resamples whole 24h days, preserving intra-day
  96-step SOC/solar/load temporal dependence) & Wilson Score 95% CI (well-behaved at p=0, p=1)
- Explicit uncertainty scope: quantifies simulation uncertainty under stated model assumptions,
  NOT real-world predictive uncertainty.
- Full 15-year Engineering Economics: Gross Simple Payback, Operating-Cash-Flow Payback,
  Discounted Payback, Net Present Value (NPV, ZAR), and Internal Rate of Return (IRR, %),
  incorporating tariff escalation, O&M escalation, Year-10 BESS replacement, and Year-12 inverter replacement.
- Strict per-trial energy conservation residual (< 1e-9 kWh).

Simulation-only engineering model; results are synthetic projections, not utility-metered data.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any


def _megaflex_rate_zar(hour: int) -> float:
    """Indicative Eskom Megaflex High-Demand Season TOU active-energy rate (ZAR/kWh)."""
    if hour in (7, 8, 9, 18, 19):
        return 5.85  # Peak
    if hour in (6, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21):
        return 1.85  # Standard
    return 0.95  # Off-peak


STAGE_OUTAGE_BLOCKS: dict[int, int] = {i: i for i in range(9)}


@dataclass(frozen=True)
class MonteCarloConfig:
    """Configuration for deterministic Solar + BESS microgrid Monte Carlo simulation."""

    trials: int = 500
    seed: int = 42
    pv_peak_kw: float = 8.0
    bess_cap_kwh: float = 15.0
    bess_p_max_kw: float = 6.0
    soc_min: float = 0.15
    soc_max: float = 0.95
    soc_init: float = 0.65
    eta_chg: float = 0.95
    eta_dis: float = 0.95
    load_shedding_stage: int = 4
    irradiance_mean: float = 0.88
    irradiance_std: float = 0.14
    load_scale_mean: float = 1.00
    load_scale_std: float = 0.12
    bess_soh_min: float = 0.80
    bess_soh_max: float = 1.00
    n_steps: int = 96  # 15-minute resolution
    # Lifecycle economic assumptions (indicative South African 2026 ZAR)
    pv_capex_zar_per_kwp: float = 14_500.0
    bess_capex_zar_per_kwh: float = 6_500.0
    inverter_bos_zar: float = 28_000.0
    inverter_replacement_zar: float = 22_000.0
    discount_rate: float = 0.10
    tariff_escalation_rate: float = 0.08
    om_escalation_rate: float = 0.05
    project_life_years: int = 15
    bess_replacement_year: int = 10
    inverter_replacement_year: int = 12
    om_pct_of_capex_per_year: float = 0.015
    incremental_fixed_charge_zar_per_year: float = 0.0

    def validate(self) -> None:
        if self.trials < 1:
            raise ValueError("trials must be >= 1")
        if self.pv_peak_kw < 0:
            raise ValueError("pv_peak_kw must be >= 0")
        if self.bess_cap_kwh <= 0:
            raise ValueError("bess_cap_kwh must be > 0")
        if not (0.0 <= self.soc_min < self.soc_max <= 1.0):
            raise ValueError("Require 0 <= soc_min < soc_max <= 1")
        if not (self.soc_min <= self.soc_init <= self.soc_max):
            raise ValueError("Require soc_min <= soc_init <= soc_max")
        if self.load_shedding_stage not in STAGE_OUTAGE_BLOCKS:
            raise ValueError(f"load_shedding_stage must be in {sorted(STAGE_OUTAGE_BLOCKS)}")
        if not (0.0 < self.bess_soh_min <= self.bess_soh_max <= 1.0):
            raise ValueError("Require 0 < bess_soh_min <= bess_soh_max <= 1")
        if self.project_life_years < 1 or self.discount_rate < 0:
            raise ValueError("Require project_life_years >= 1 and discount_rate >= 0")


def _percentile(sorted_vals: list[float], p: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    idx = (p / 100.0) * (n - 1)
    lo = int(math.floor(idx))
    hi = min(n - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _wilson_ci95(successes: float, total: int, z: float = 1.959963984540054) -> list[float]:
    """Wilson score 95% CI for a binomial proportion (accurate near p=0 and p=1)."""
    if total <= 0:
        return [0.0, 1.0]
    p = max(0.0, min(1.0, successes / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _day_cluster_bootstrap_mean_ci95(daily_values: list[float], seed: int, resamples: int = 300) -> list[float]:
    """Day-cluster percentile bootstrap 95% CI (resamples whole 24h days to preserve intra-day autocorrelation)."""
    n = len(daily_values)
    if n == 1:
        return [round(daily_values[0], 4), round(daily_values[0], 4)]
    rng = random.Random(seed ^ 0x5A5A5A)
    means = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += daily_values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    return [round(_percentile(means, 2.5), 4), round(_percentile(means, 97.5), 4)]


def _summarize(values: list[float]) -> dict[str, float]:
    s = sorted(values)
    n = len(s)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / max(1, n - 1) if n > 1 else 0.0
    std = math.sqrt(var)
    mcse = std / math.sqrt(n)
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "mcse": round(mcse, 4),
        "p5": round(_percentile(s, 5.0), 4),
        "p50": round(_percentile(s, 50.0), 4),
        "p95": round(_percentile(s, 95.0), 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
    }


def _npv_for_rate(cashflows: list[float], rate: float) -> float:
    return sum(cf / ((1.0 + rate) ** t) for t, cf in enumerate(cashflows))


def _solve_irr(cashflows: list[float]) -> float | None:
    """Solve IRR via deterministic bisection on NPV(r)=0 over r in [-0.50, 2.00]."""
    lo, hi = -0.50, 2.00
    f_lo = _npv_for_rate(cashflows, lo)
    f_hi = _npv_for_rate(cashflows, hi)
    if f_lo == 0.0:
        return round(lo * 100.0, 2)
    if f_hi == 0.0:
        return round(hi * 100.0, 2)
    if f_lo * f_hi > 0:
        return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f_mid = _npv_for_rate(cashflows, mid)
        if abs(f_mid) < 1e-6 or (hi - lo) < 1e-8:
            return round(mid * 100.0, 2)
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return round(0.5 * (lo + hi) * 100.0, 2)


def compute_lifecycle_economics(cfg: MonteCarloConfig, mean_daily_gross_savings_zar: float) -> dict[str, Any]:
    """Compute full 15-year engineering economics: NPV, IRR, gross/operating/discounted payback."""
    pv_capex = cfg.pv_peak_kw * cfg.pv_capex_zar_per_kwp
    bess_capex = cfg.bess_cap_kwh * cfg.bess_capex_zar_per_kwh
    initial_capex = pv_capex + bess_capex + cfg.inverter_bos_zar
    yr1_gross = mean_daily_gross_savings_zar * 365.0
    yr1_om = initial_capex * cfg.om_pct_of_capex_per_year
    yr1_op_cf = yr1_gross - yr1_om - cfg.incremental_fixed_charge_zar_per_year

    cashflows: list[float] = [-initial_capex]
    cum_disc = -initial_capex
    discounted_payback: float | None = None

    for yr in range(1, cfg.project_life_years + 1):
        gross_t = yr1_gross * ((1.0 + cfg.tariff_escalation_rate) ** (yr - 1))
        om_t = yr1_om * ((1.0 + cfg.om_escalation_rate) ** (yr - 1))
        fixed_t = cfg.incremental_fixed_charge_zar_per_year * ((1.0 + cfg.om_escalation_rate) ** (yr - 1))
        repl_t = 0.0
        if yr == cfg.bess_replacement_year and yr < cfg.project_life_years:
            repl_t += bess_capex
        if yr == cfg.inverter_replacement_year and yr < cfg.project_life_years:
            repl_t += cfg.inverter_replacement_zar
        cf_t = gross_t - om_t - fixed_t - repl_t
        cashflows.append(cf_t)

        disc_cf_t = cf_t / ((1.0 + cfg.discount_rate) ** yr)
        prev_cum = cum_disc
        cum_disc += disc_cf_t
        if discounted_payback is None and cum_disc >= 0.0 and disc_cf_t > 0.0:
            frac = (-prev_cum) / disc_cf_t
            discounted_payback = round((yr - 1) + frac, 2)

    npv_zar = _npv_for_rate(cashflows, cfg.discount_rate)
    irr_pct = _solve_irr(cashflows)

    r = cfg.discount_rate
    n = cfg.project_life_years
    crf = (r * (1.0 + r) ** n) / ((1.0 + r) ** n - 1.0) if r > 0.0 else 1.0 / n
    bess_repl_npv = bess_capex / ((1.0 + r) ** cfg.bess_replacement_year) if cfg.bess_replacement_year < n else 0.0
    inv_repl_npv = cfg.inverter_replacement_zar / ((1.0 + r) ** cfg.inverter_replacement_year) if cfg.inverter_replacement_year < n else 0.0
    annualized_capex_om = (initial_capex + bess_repl_npv + inv_repl_npv) * crf + yr1_om + cfg.incremental_fixed_charge_zar_per_year
    annualized_daily_cost = annualized_capex_om / 365.0

    return {
        "initial_capex_zar": round(initial_capex, 2),
        "year1_gross_savings_zar": round(yr1_gross, 2),
        "year1_om_zar": round(yr1_om, 2),
        "year1_operating_cashflow_zar": round(yr1_op_cf, 2),
        "annualized_capex_and_om_zar_per_day": round(annualized_daily_cost, 4),
        "net_economic_benefit_zar_per_day": round(mean_daily_gross_savings_zar - annualized_daily_cost, 4),
        "gross_simple_payback_years": round(initial_capex / yr1_gross, 2) if yr1_gross > 0 else None,
        "operating_cashflow_payback_years": round(initial_capex / yr1_op_cf, 2) if yr1_op_cf > 0 else None,
        "discounted_payback_years": discounted_payback,
        "npv_zar": round(npv_zar, 2),
        "irr_pct": irr_pct,
        "tariff_basis": (
            f"Indicative Eskom Megaflex High-Demand TOU active-energy only "
            f"(escalation={cfg.tariff_escalation_rate*100:.1f}%/yr, discount={cfg.discount_rate*100:.1f}%/yr, "
            f"BESS repl yr {cfg.bess_replacement_year}, inverter repl yr {cfg.inverter_replacement_year})"
        ),
    }


def _sample_outage_mask(rng: random.Random, n_steps: int, stage: int) -> list[int]:
    blocks = STAGE_OUTAGE_BLOCKS[stage]
    avail = [1] * n_steps
    if blocks == 0:
        return avail
    chosen_slots = rng.sample(range(12), k=min(blocks, 12))
    dt_h = 24.0 / n_steps
    for k in range(n_steps):
        t_mid = (k + 0.5) * dt_h
        slot = min(11, int(t_mid // 2.0))
        if slot in chosen_slots:
            avail[k] = 0
    return avail


def _run_single_trial(
    cfg: MonteCarloConfig,
    irrad_factor: float,
    load_scale: float,
    soh: float,
    grid_up: list[int],
) -> dict[str, float]:
    dt_h = 24.0 / cfg.n_steps
    eff_cap_kwh = cfg.bess_cap_kwh * soh
    soc = cfg.soc_init
    soc_init_kwh = soc * eff_cap_kwh

    e_pv = 0.0
    e_load = 0.0
    e_served = 0.0
    e_unserved = 0.0
    e_grid_import = 0.0
    e_curtail = 0.0
    e_bess_loss = 0.0
    baseline_cost_zar = 0.0
    hybrid_cost_zar = 0.0
    unserved_steps = 0

    for k in range(cfg.n_steps):
        t_mid = (k + 0.5) * dt_h
        hour = min(23, int(t_mid))
        rate = _megaflex_rate_zar(hour)

        if 6.0 <= t_mid <= 18.0:
            irrad = math.sin(math.pi * (t_mid - 6.0) / 12.0) ** 1.15
            pv_kw = cfg.pv_peak_kw * irrad_factor * irrad
        else:
            pv_kw = 0.0

        base_kw = 1.4
        morning_peak = 2.4 * math.exp(-0.5 * ((t_mid - 7.5) / 1.4) ** 2)
        midday_work = 2.1 * math.exp(-0.5 * ((t_mid - 13.0) / 2.8) ** 2)
        evening_peak = 4.2 * math.exp(-0.5 * ((t_mid - 19.5) / 1.8) ** 2)
        load_kw = load_scale * (base_kw + morning_peak + midday_work + evening_peak)

        baseline_cost_zar += load_kw * dt_h * rate
        net_kw = pv_kw - load_kw

        bess_chg_ac = 0.0
        bess_dis_ac = 0.0
        grid_imp = 0.0
        curtail = 0.0
        unserved = 0.0

        if net_kw >= 0.0:
            max_e_in_dc = (cfg.soc_max - soc) * eff_cap_kwh
            max_p_chg_ac = min(cfg.bess_p_max_kw, max_e_in_dc / (cfg.eta_chg * dt_h))
            bess_chg_ac = min(net_kw, max(0.0, max_p_chg_ac))
            e_in_dc = bess_chg_ac * cfg.eta_chg * dt_h
            soc += e_in_dc / eff_cap_kwh
            e_bess_loss += bess_chg_ac * dt_h - e_in_dc
            curtail = net_kw - bess_chg_ac
        else:
            deficit_kw = -net_kw
            max_e_out_dc = (soc - cfg.soc_min) * eff_cap_kwh
            max_p_dis_ac = min(cfg.bess_p_max_kw, (max_e_out_dc * cfg.eta_dis) / dt_h)
            bess_dis_ac = min(deficit_kw, max(0.0, max_p_dis_ac))
            e_out_dc = (bess_dis_ac / cfg.eta_dis) * dt_h
            soc -= e_out_dc / eff_cap_kwh
            e_bess_loss += e_out_dc - bess_dis_ac * dt_h
            rem = deficit_kw - bess_dis_ac
            if rem > 0.0:
                if grid_up[k] == 1:
                    grid_imp = rem
                else:
                    unserved = rem

        if grid_up[k] == 1 and 14.0 <= t_mid < 17.0 and soc < 0.55 and bess_chg_ac == 0.0 and bess_dis_ac == 0.0:
            max_e_in_dc = (0.55 - soc) * eff_cap_kwh
            topup_ac = min(cfg.bess_p_max_kw * 0.5, max_e_in_dc / (cfg.eta_chg * dt_h))
            if topup_ac > 0.0:
                e_in_dc = topup_ac * cfg.eta_chg * dt_h
                soc += e_in_dc / eff_cap_kwh
                e_bess_loss += topup_ac * dt_h - e_in_dc
                grid_imp += topup_ac

        if unserved > 1e-6:
            unserved_steps += 1

        e_pv += pv_kw * dt_h
        e_load += load_kw * dt_h
        e_served += (load_kw - unserved) * dt_h
        e_unserved += unserved * dt_h
        e_grid_import += grid_imp * dt_h
        e_curtail += curtail * dt_h
        hybrid_cost_zar += grid_imp * dt_h * rate

    delta_stored = soc * eff_cap_kwh - soc_init_kwh
    balance_residual = abs((e_pv + e_grid_import) - (e_served + e_curtail + e_bess_loss + delta_stored))
    grid_independence_pct = 100.0 * max(0.0, (e_served - e_grid_import)) / max(e_load, 1e-9)

    return {
        "eens_kwh": e_unserved,
        "interval_lolp": unserved_steps / cfg.n_steps,
        "unserved_hours": unserved_steps * dt_h,
        "had_daily_interruption": 1.0 if unserved_steps > 0 else 0.0,
        "grid_independence_pct": grid_independence_pct,
        "gross_energy_savings_zar": baseline_cost_zar - hybrid_cost_zar,
        "balance_residual_kwh": balance_residual,
    }


def run_monte_carlo_microgrid(config: MonteCarloConfig | None = None) -> dict[str, Any]:
    """Run a deterministic Monte Carlo reliability & lifecycle-economics study for a SA PV+BESS microgrid."""
    cfg = config or MonteCarloConfig()
    cfg.validate()
    rng = random.Random(cfg.seed)

    eens_vals: list[float] = []
    interval_lolp_vals: list[float] = []
    unserved_hours_vals: list[float] = []
    daily_interruption_hits = 0
    indep_vals: list[float] = []
    gross_savings_vals: list[float] = []
    max_residual = 0.0

    for _ in range(cfg.trials):
        irrad = max(0.20, min(1.05, rng.gauss(cfg.irradiance_mean, cfg.irradiance_std)))
        load_s = max(0.60, min(1.50, rng.gauss(cfg.load_scale_mean, cfg.load_scale_std)))
        soh = rng.uniform(cfg.bess_soh_min, cfg.bess_soh_max)
        mask = _sample_outage_mask(rng, cfg.n_steps, cfg.load_shedding_stage)
        res = _run_single_trial(cfg, irrad, load_s, soh, mask)
        eens_vals.append(res["eens_kwh"])
        interval_lolp_vals.append(res["interval_lolp"])
        unserved_hours_vals.append(res["unserved_hours"])
        if res["had_daily_interruption"] > 0.5:
            daily_interruption_hits += 1
        indep_vals.append(res["grid_independence_pct"])
        gross_savings_vals.append(res["gross_energy_savings_zar"])
        max_residual = max(max_residual, res["balance_residual_kwh"])

    lolp_interval = sum(interval_lolp_vals) / cfg.trials
    lole_h_day = sum(unserved_hours_vals) / cfg.trials
    daily_interruption_prob = daily_interruption_hits / cfg.trials

    gross_summary = _summarize(gross_savings_vals)
    econ = compute_lifecycle_economics(cfg, gross_summary["mean"])

    return {
        "model": "sa_pv_bess_microgrid_monte_carlo_v3",
        "uncertainty_scope": "simulation_uncertainty_under_model_assumptions_not_real_world_predictive_uncertainty",
        "simulation_only_disclaimer": (
            "Synthetic engineering simulation assuming i.i.d. daily trials and indicative Eskom Megaflex "
            "High-Demand active-energy TOU rates; CIs reflect Monte Carlo sampling uncertainty only."
        ),
        "config": asdict(cfg),
        "metrics": {
            "lolp_interval": round(lolp_interval, 4),
            "lolp_interval_day_cluster_bootstrap_ci95": _day_cluster_bootstrap_mean_ci95(interval_lolp_vals, cfg.seed),
            "lole_hours_per_day": round(lole_h_day, 4),
            "lole_hours_per_year": round(lole_h_day * 365.0, 2),
            "daily_interruption_prob": round(daily_interruption_prob, 4),
            "daily_interruption_wilson_ci95": _wilson_ci95(daily_interruption_hits, cfg.trials),
            "eens_kwh_per_day": _summarize(eens_vals),
            "grid_independence_pct": _summarize(indep_vals),
            "gross_energy_bill_savings_zar_per_day": gross_summary,
        },
        "economics": econ,
        "invariants": {
            "max_energy_balance_residual_kwh": max_residual,
            "energy_conserved": max_residual < 1e-9,
            "lolp_bounded_by_daily_prob": lolp_interval <= daily_interruption_prob + 1e-12,
            "lole_consistent_with_lolp": abs(lole_h_day - lolp_interval * 24.0) < 1e-9,
        },
    }


def run_convergence_study(
    base_config: MonteCarloConfig | None = None,
    trial_counts: tuple[int, ...] = (500, 1000, 5000),
) -> dict[str, Any]:
    """Verify Monte Carlo Standard Error (MCSE) convergence as sample size N grows."""
    base = base_config or MonteCarloConfig(trials=500, seed=42)
    points = []
    for n in trial_counts:
        cfg = MonteCarloConfig(**{**asdict(base), "trials": n})
        out = run_monte_carlo_microgrid(cfg)
        eens = out["metrics"]["eens_kwh_per_day"]
        points.append({
            "trials": n,
            "lolp_interval": out["metrics"]["lolp_interval"],
            "lole_hours_per_day": out["metrics"]["lole_hours_per_day"],
            "eens_mean_kwh": eens["mean"],
            "eens_mcse_kwh": eens["mcse"],
            "npv_zar": out["economics"]["npv_zar"],
            "irr_pct": out["economics"]["irr_pct"],
        })
    return {
        "seed": base.seed,
        "load_shedding_stage": base.load_shedding_stage,
        "points": points,
        "mcse_reduced": points[-1]["eens_mcse_kwh"] < points[0]["eens_mcse_kwh"],
    }


def run_sensitivity_analysis(
    base_config: MonteCarloConfig | None = None,
) -> dict[str, Any]:
    """One-at-a-time (OAT) sensitivity tornado analysis ranking key microgrid design parameters."""
    base = base_config or MonteCarloConfig(trials=200, seed=42)
    base_out = run_monte_carlo_microgrid(base)
    base_eens = base_out["metrics"]["eens_kwh_per_day"]["mean"]

    perturbations: list[tuple[str, MonteCarloConfig, MonteCarloConfig]] = [
        (
            "pv_peak_kw (±25%)",
            MonteCarloConfig(**{**asdict(base), "pv_peak_kw": base.pv_peak_kw * 0.75}),
            MonteCarloConfig(**{**asdict(base), "pv_peak_kw": base.pv_peak_kw * 1.25}),
        ),
        (
            "bess_cap_kwh (±25%)",
            MonteCarloConfig(**{**asdict(base), "bess_cap_kwh": base.bess_cap_kwh * 0.75}),
            MonteCarloConfig(**{**asdict(base), "bess_cap_kwh": base.bess_cap_kwh * 1.25}),
        ),
        (
            "bess_soh_floor (0.70 vs 0.95)",
            MonteCarloConfig(**{**asdict(base), "bess_soh_min": 0.70, "bess_soh_max": 0.80}),
            MonteCarloConfig(**{**asdict(base), "bess_soh_min": 0.95, "bess_soh_max": 1.00}),
        ),
        (
            "load_shedding_stage (±2 stages)",
            MonteCarloConfig(**{**asdict(base), "load_shedding_stage": max(0, base.load_shedding_stage - 2)}),
            MonteCarloConfig(**{**asdict(base), "load_shedding_stage": min(8, base.load_shedding_stage + 2)}),
        ),
        (
            "discount_rate (6% vs 14%)",
            MonteCarloConfig(**{**asdict(base), "discount_rate": 0.06}),
            MonteCarloConfig(**{**asdict(base), "discount_rate": 0.14}),
        ),
        (
            "tariff_escalation (4% vs 12%)",
            MonteCarloConfig(**{**asdict(base), "tariff_escalation_rate": 0.04}),
            MonteCarloConfig(**{**asdict(base), "tariff_escalation_rate": 0.12}),
        ),
    ]

    ranked = []
    for label, low_cfg, high_cfg in perturbations:
        low_res = run_monte_carlo_microgrid(low_cfg)
        high_res = run_monte_carlo_microgrid(high_cfg)
        low_eens = low_res["metrics"]["eens_kwh_per_day"]["mean"]
        high_eens = high_res["metrics"]["eens_kwh_per_day"]["mean"]
        swing = abs(high_eens - low_eens)
        npv_swing = abs(high_res["economics"]["npv_zar"] - low_res["economics"]["npv_zar"])
        ranked.append({
            "parameter": label,
            "low_eens_kwh": low_eens,
            "high_eens_kwh": high_eens,
            "eens_swing_kwh": round(swing, 4),
            "low_npv_zar": low_res["economics"]["npv_zar"],
            "high_npv_zar": high_res["economics"]["npv_zar"],
            "npv_swing_zar": round(npv_swing, 2),
        })

    ranked.sort(key=lambda r: (r["eens_swing_kwh"], r["npv_swing_zar"]), reverse=True)
    return {
        "baseline_eens_kwh": base_eens,
        "baseline_npv_zar": base_out["economics"]["npv_zar"],
        "baseline_lolp_interval": base_out["metrics"]["lolp_interval"],
        "trials_per_point": base.trials,
        "seed": base.seed,
        "tornado_ranking": ranked,
    }
