"""Reproducible Monte Carlo, Convergence & Sensitivity Analysis for SA Solar + BESS Microgrids.

Zero-dependency, deterministic (seeded) stochastic power-balance & lifecycle-economics model:
- True Interval LOLP (fraction of 15-min intervals with unserved load > 0)
- LOLE (Loss-of-Load Expectation in hours/day and hours/year)
- Daily Interruption Probability (days with >= 1 unserved interval, separately reported)
- Wilson Score 95% CI & Percentile Bootstrap 95% CI (avoiding Wald boundary collapse)
- EENS (Expected Energy Not Served, kWh/day) with Monte Carlo Standard Error (MCSE)
- Gross Eskom Megaflex TOU energy bill reduction vs. annualized CAPEX + BESS replacement + O&M
- Strict per-trial energy conservation residual (< 1e-9 kWh)

Simulation-only engineering model; results are synthetic projections, not utility-metered data.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any


# Indicative Eskom Megaflex High-Demand Season TOU active-energy rates (ZAR/kWh).
# NOTE: Excludes fixed network/service/administration charges and municipal markups.
def _megaflex_rate_zar(hour: int) -> float:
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
    discount_rate: float = 0.10
    project_life_years: int = 15
    bess_replacement_year: int = 10
    om_pct_of_capex_per_year: float = 0.015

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
    """Wilson score 95% confidence interval for a binomial proportion (well-behaved at p=0 and p=1)."""
    if total <= 0:
        return [0.0, 1.0]
    p = max(0.0, min(1.0, successes / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _bootstrap_mean_ci95(values: list[float], seed: int, resamples: int = 300) -> list[float]:
    """Deterministic percentile bootstrap 95% CI for the sample mean."""
    n = len(values)
    if n == 1:
        return [round(values[0], 4), round(values[0], 4)]
    rng = random.Random(seed ^ 0x5A5A5A)
    means = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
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


def _annualized_system_cost_zar_per_day(cfg: MonteCarloConfig) -> dict[str, float]:
    """Compute initial CAPEX, discounted Year-10 BESS replacement, and annualized daily cost."""
    pv_capex = cfg.pv_peak_kw * cfg.pv_capex_zar_per_kwp
    bess_capex = cfg.bess_cap_kwh * cfg.bess_capex_zar_per_kwh
    initial_capex = pv_capex + bess_capex + cfg.inverter_bos_zar

    r = cfg.discount_rate
    n = cfg.project_life_years
    if r > 0.0:
        crf = (r * (1.0 + r) ** n) / ((1.0 + r) ** n - 1.0)
        bess_repl_npv = bess_capex / ((1.0 + r) ** cfg.bess_replacement_year) if cfg.bess_replacement_year < n else 0.0
    else:
        crf = 1.0 / n
        bess_repl_npv = bess_capex if cfg.bess_replacement_year < n else 0.0

    total_capex_npv = initial_capex + bess_repl_npv
    annual_capex = total_capex_npv * crf
    annual_om = initial_capex * cfg.om_pct_of_capex_per_year
    annual_total = annual_capex + annual_om
    return {
        "initial_capex_zar": round(initial_capex, 2),
        "total_capex_npv_zar": round(total_capex_npv, 2),
        "annualized_capex_and_om_zar_per_year": round(annual_total, 2),
        "annualized_capex_and_om_zar_per_day": round(annual_total / 365.0, 4),
    }


def _sample_outage_mask(rng: random.Random, n_steps: int, stage: int) -> list[int]:
    """Return 1=grid UP, 0=grid DOWN across n_steps for a sampled 2h-block schedule."""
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

    econ = _annualized_system_cost_zar_per_day(cfg)
    gross_summary = _summarize(gross_savings_vals)
    net_daily_benefit = gross_summary["mean"] - econ["annualized_capex_and_om_zar_per_day"]
    annual_gross = gross_summary["mean"] * 365.0
    simple_payback_yr = round(econ["initial_capex_zar"] / annual_gross, 2) if annual_gross > 0 else None

    return {
        "model": "sa_pv_bess_microgrid_monte_carlo_v2",
        "simulation_only_disclaimer": (
            "Synthetic engineering simulation assuming i.i.d. daily trials and indicative Eskom Megaflex "
            "High-Demand energy-only TOU rates (excluding fixed charges); not utility-metered data."
        ),
        "config": asdict(cfg),
        "metrics": {
            # Standard power-systems interval LOLP (fraction of 15-min intervals unserved)
            "lolp_interval": round(lolp_interval, 4),
            "lolp_interval_bootstrap_ci95": _bootstrap_mean_ci95(interval_lolp_vals, cfg.seed),
            "lole_hours_per_day": round(lole_h_day, 4),
            "lole_hours_per_year": round(lole_h_day * 365.0, 2),
            # Separately reported daily interruption probability (>=1 unserved interval in a day)
            "daily_interruption_prob": round(daily_interruption_prob, 4),
            "daily_interruption_wilson_ci95": _wilson_ci95(daily_interruption_hits, cfg.trials),
            "eens_kwh_per_day": _summarize(eens_vals),
            "grid_independence_pct": _summarize(indep_vals),
            "gross_energy_bill_savings_zar_per_day": gross_summary,
        },
        "economics": {
            **econ,
            "net_economic_benefit_zar_per_day": round(net_daily_benefit, 4),
            "simple_payback_years": simple_payback_yr,
            "tariff_basis": "Indicative Eskom Megaflex High-Demand TOU active-energy only (no fixed charges)",
        },
        "invariants": {
            "max_energy_balance_residual_kwh": max_residual,
            "energy_conserved": max_residual < 1e-9,
            "lolp_bounded_by_daily_prob": lolp_interval <= daily_interruption_prob + 1e-12,
            "lole_consistent_with_lolp": abs(lole_h_day - lolp_interval * 24.0) < 1e-9,
        },
    }


def run_convergence_study(
    base_config: MonteCarloConfig | None = None,
    trial_counts: tuple[int, ...] = (50, 100, 250, 500, 1000),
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
    ]

    ranked = []
    for label, low_cfg, high_cfg in perturbations:
        low_res = run_monte_carlo_microgrid(low_cfg)
        high_res = run_monte_carlo_microgrid(high_cfg)
        low_eens = low_res["metrics"]["eens_kwh_per_day"]["mean"]
        high_eens = high_res["metrics"]["eens_kwh_per_day"]["mean"]
        swing = abs(high_eens - low_eens)
        ranked.append({
            "parameter": label,
            "low_eens_kwh": low_eens,
            "high_eens_kwh": high_eens,
            "eens_swing_kwh": round(swing, 4),
            "low_lolp_interval": low_res["metrics"]["lolp_interval"],
            "high_lolp_interval": high_res["metrics"]["lolp_interval"],
        })

    ranked.sort(key=lambda r: r["eens_swing_kwh"], reverse=True)
    return {
        "baseline_eens_kwh": base_eens,
        "baseline_lolp_interval": base_out["metrics"]["lolp_interval"],
        "trials_per_point": base.trials,
        "seed": base.seed,
        "tornado_ranking": ranked,
    }
