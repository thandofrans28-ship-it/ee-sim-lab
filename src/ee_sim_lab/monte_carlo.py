"""Reproducible Monte Carlo & Sensitivity Analysis for South African Solar + BESS Microgrids.

Zero-dependency, deterministic (seeded) stochastic power-balance model evaluating:
- Loss-of-Load Probability (LOLP)
- Expected Energy Not Served (EENS, kWh/day)
- Grid independence ratio (%)
- Indicative Eskom Megaflex Time-of-Use daily cost savings (ZAR/day)
- Strict per-trial energy conservation residual (kWh)

Simulation-only engineering model; results are synthetic projections, not utility-metered data.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any


# Indicative Eskom Megaflex High-Demand Season TOU rates (ZAR/kWh)
def _megaflex_rate_zar(hour: int) -> float:
    if hour in (7, 8, 9, 18, 19):
        return 5.85  # Peak
    if hour in (6, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21):
        return 1.85  # Standard
    return 0.95  # Off-peak


# Approximate daily outage blocks (2h each) per Eskom load-shedding stage
STAGE_OUTAGE_BLOCKS: dict[int, int] = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    7: 7,
    8: 8,
}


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


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolated percentile (0 <= p <= 100) on a pre-sorted non-empty list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    idx = (p / 100.0) * (n - 1)
    lo = int(math.floor(idx))
    hi = min(n - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _summarize(values: list[float]) -> dict[str, float]:
    s = sorted(values)
    n = len(s)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / n
    return {
        "mean": round(mean, 4),
        "std": round(math.sqrt(var), 4),
        "p5": round(_percentile(s, 5.0), 4),
        "p50": round(_percentile(s, 50.0), 4),
        "p95": round(_percentile(s, 95.0), 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
    }


def _sample_outage_mask(rng: random.Random, n_steps: int, stage: int) -> list[int]:
    """Return 1=grid UP, 0=grid DOWN across n_steps for a sampled 2h-block schedule."""
    blocks = STAGE_OUTAGE_BLOCKS[stage]
    avail = [1] * n_steps
    if blocks == 0:
        return avail
    # 12 non-overlapping 2-hour slots in a 24h day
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

        # Pre-evening grid top-up when grid is UP if SOC < 0.55
        if grid_up[k] == 1 and 14.0 <= t_mid < 17.0 and soc < 0.55 and bess_chg_ac == 0.0 and bess_dis_ac == 0.0:
            max_e_in_dc = (0.55 - soc) * eff_cap_kwh
            topup_ac = min(cfg.bess_p_max_kw * 0.5, max_e_in_dc / (cfg.eta_chg * dt_h))
            if topup_ac > 0.0:
                e_in_dc = topup_ac * cfg.eta_chg * dt_h
                soc += e_in_dc / eff_cap_kwh
                e_bess_loss += topup_ac * dt_h - e_in_dc
                grid_imp += topup_ac

        e_pv += pv_kw * dt_h
        e_load += load_kw * dt_h
        e_served += (load_kw - unserved) * dt_h
        e_unserved += unserved * dt_h
        e_grid_import += grid_imp * dt_h
        e_curtail += curtail * dt_h
        hybrid_cost_zar += grid_imp * dt_h * rate

    delta_stored = soc * eff_cap_kwh - soc_init_kwh
    # Conservation: PV + Grid = Served + Curtail + BESS_Loss + Delta_Stored
    balance_residual = abs((e_pv + e_grid_import) - (e_served + e_curtail + e_bess_loss + delta_stored))
    grid_independence_pct = 100.0 * max(0.0, (e_served - e_grid_import)) / max(e_load, 1e-9)

    return {
        "eens_kwh": e_unserved,
        "had_outage_unserved": 1.0 if e_unserved > 1e-6 else 0.0,
        "grid_independence_pct": grid_independence_pct,
        "daily_savings_zar": baseline_cost_zar - hybrid_cost_zar,
        "balance_residual_kwh": balance_residual,
    }


def run_monte_carlo_microgrid(config: MonteCarloConfig | None = None) -> dict[str, Any]:
    """Run a deterministic Monte Carlo resilience study for a South African PV+BESS microgrid."""
    cfg = config or MonteCarloConfig()
    cfg.validate()
    rng = random.Random(cfg.seed)

    eens_vals: list[float] = []
    lolp_hits = 0
    indep_vals: list[float] = []
    savings_vals: list[float] = []
    max_residual = 0.0

    for _ in range(cfg.trials):
        irrad = max(0.20, min(1.05, rng.gauss(cfg.irradiance_mean, cfg.irradiance_std)))
        load_s = max(0.60, min(1.50, rng.gauss(cfg.load_scale_mean, cfg.load_scale_std)))
        soh = rng.uniform(cfg.bess_soh_min, cfg.bess_soh_max)
        mask = _sample_outage_mask(rng, cfg.n_steps, cfg.load_shedding_stage)
        res = _run_single_trial(cfg, irrad, load_s, soh, mask)
        eens_vals.append(res["eens_kwh"])
        if res["had_outage_unserved"] > 0.5:
            lolp_hits += 1
        indep_vals.append(res["grid_independence_pct"])
        savings_vals.append(res["daily_savings_zar"])
        max_residual = max(max_residual, res["balance_residual_kwh"])

    lolp = lolp_hits / cfg.trials
    # Wilson-like normal approx 95% CI half-width for LOLP
    se_lolp = math.sqrt(max(0.0, lolp * (1.0 - lolp)) / cfg.trials)
    ci95_lo = max(0.0, lolp - 1.96 * se_lolp)
    ci95_hi = min(1.0, lolp + 1.96 * se_lolp)

    return {
        "model": "sa_pv_bess_microgrid_monte_carlo_v1",
        "simulation_only_disclaimer": "Synthetic engineering simulation; not field-metered utility data.",
        "config": asdict(cfg),
        "metrics": {
            "lolp": round(lolp, 4),
            "lolp_ci95": [round(ci95_lo, 4), round(ci95_hi, 4)],
            "eens_kwh_per_day": _summarize(eens_vals),
            "grid_independence_pct": _summarize(indep_vals),
            "daily_savings_zar": _summarize(savings_vals),
        },
        "invariants": {
            "max_energy_balance_residual_kwh": max_residual,
            "energy_conserved": max_residual < 1e-9,
        },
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
            "low_lolp": low_res["metrics"]["lolp"],
            "high_lolp": high_res["metrics"]["lolp"],
        })

    ranked.sort(key=lambda r: r["eens_swing_kwh"], reverse=True)
    return {
        "baseline_eens_kwh": base_eens,
        "baseline_lolp": base_out["metrics"]["lolp"],
        "trials_per_point": base.trials,
        "seed": base.seed,
        "tornado_ranking": ranked,
    }
