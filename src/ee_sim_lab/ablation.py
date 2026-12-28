"""Scientific ablation engine isolating individual modelling decisions in ee-sim-lab."""
from __future__ import annotations

from typing import Any

from ee_sim_lab.annual_twin import (
    AnnualTwinConfig,
    build_synthetic_sa_weather_year,
    run_annual_digital_twin,
)


def run_ablation_study(
    weather: dict[str, Any] | None = None,
    stage: int = 4,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Change one modelling assumption at a time to quantify exact attribution of LOLE, EENS, and NPV shifts."""
    w = weather or build_synthetic_sa_weather_year(seed)
    steps = [
        ("0_baseline_daily_reset_high_tou", AnnualTwinConfig(load_shedding_stage=stage, tariff_mode="eskom_megaflex_tou", seed=seed), dict(daily_soc_reset=True, enable_temp_derating=False, enable_degradation=False, seasonal_megaflex=False)),
        ("1_plus_multiday_soc_carryover", AnnualTwinConfig(load_shedding_stage=stage, tariff_mode="eskom_megaflex_tou", seed=seed), dict(daily_soc_reset=False, enable_temp_derating=False, enable_degradation=False, seasonal_megaflex=False)),
        ("2_plus_noct_temp_derating", AnnualTwinConfig(load_shedding_stage=stage, tariff_mode="eskom_megaflex_tou", seed=seed), dict(daily_soc_reset=False, enable_temp_derating=True, enable_degradation=False, seasonal_megaflex=False)),
        ("3_plus_continuous_degradation", AnnualTwinConfig(load_shedding_stage=stage, tariff_mode="eskom_megaflex_tou", seed=seed), dict(daily_soc_reset=False, enable_temp_derating=True, enable_degradation=True, seasonal_megaflex=False)),
        ("4_plus_true_seasonal_megaflex", AnnualTwinConfig(load_shedding_stage=stage, tariff_mode="eskom_megaflex_tou", seed=seed), dict(daily_soc_reset=False, enable_temp_derating=True, enable_degradation=True, seasonal_megaflex=True)),
        ("5_switch_to_municipal_ibt", AnnualTwinConfig(load_shedding_stage=stage, tariff_mode="municipal_residential_ibt", seed=seed), dict(daily_soc_reset=False, enable_temp_derating=True, enable_degradation=True, seasonal_megaflex=True)),
    ]
    rows = []
    for label, cfg, kwargs in steps:
        out = run_annual_digital_twin(cfg, weather=w, **kwargs)
        rows.append({
            "step": label,
            "lole_hours": out["reliability"]["lole_hours_per_year"],
            "lolp_hourly": out["reliability"]["lolp_hourly"],
            "eens_kwh": out["reliability"]["annual_eens_kwh"],
            "soh_yr1_pct": out["battery_health"]["end_of_year1_soh_pct"],
            "annual_savings_zar": out["economics"]["year1_gross_savings_zar"],
            "npv_zar": out["economics"]["npv_zar"],
            "irr_pct": out["economics"]["irr_pct"],
            "discounted_payback_yr": out["economics"]["discounted_payback_years"],
            "energy_conserved": out["invariants"]["energy_conserved_8760h"],
        })
    return rows
