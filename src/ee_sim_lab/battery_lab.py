"""Battery Science & Storage Degradation Laboratory (Paper #3 Computational Engine).

Coupled empirical calendar + cycle ageing model comparing LiFePO4 (LFP) and NMC chemistries:
- Calendar ageing: Arrhenius temperature dependence exp(-Ea/R * (1/T - 1/T_ref)) * SOC stress factor * sqrt(t)
- Cycle ageing: Depth-of-Discharge (DoD) power-law stress (DoD^k) * throughput EFC * temperature accelerator
- Operating policy Pareto comparison: deep_backup (10-100%), balanced (20-90%), longevity (25-85%), hot_garage (35 C)
- Lifecycle economics: usable kWh delivered over 15 years, replacement year (SoH < 80%), levelised cost of storage (LCOS, ZAR/kWh)

Computational research model only; NOT hardware design or safety certification.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


R_GAS = 8.314462618  # J / (mol * K)
T_REF_K = 298.15     # 25 C


@dataclass(frozen=True)
class ChemistryParams:
    name: str
    ea_calendar_j_mol: float
    cal_rate_per_sqrt_yr: float     # fractional capacity fade per sqrt(year) at 25 C, 50% avg SOC
    cycle_fade_per_efc_100dod: float
    dod_exponent: float             # Wöhler-like DoD stress exponent
    round_trip_eff: float
    capex_zar_per_kwh: float
    eol_soh: float = 0.80


LFP_PARAMS = ChemistryParams(
    name="LiFePO4_LFP",
    ea_calendar_j_mol=24_500.0,
    cal_rate_per_sqrt_yr=0.016,     # ~5.1% calendar fade over 10 yr at 25 C, 50% SOC
    cycle_fade_per_efc_100dod=0.000045,  # ~4,400 EFC to 80% pure cycle
    dod_exponent=1.18,
    round_trip_eff=0.92,
    capex_zar_per_kwh=5_800.0,
)

NMC_PARAMS = ChemistryParams(
    name="LiNiMnCoO2_NMC",
    ea_calendar_j_mol=31_000.0,
    cal_rate_per_sqrt_yr=0.025,     # ~7.9% calendar fade over 10 yr at 25 C, 50% SOC
    cycle_fade_per_efc_100dod=0.000095,  # ~2,100 EFC to 80% pure cycle
    dod_exponent=1.45,
    round_trip_eff=0.94,
    capex_zar_per_kwh=6_400.0,
)


@dataclass(frozen=True)
class BatteryPolicy:
    name: str
    soc_min: float
    soc_max: float
    ambient_temp_c: float
    daily_cycles_at_window: float = 1.0  # typical SA daily solar+load-shedding cycle


POLICIES: tuple[BatteryPolicy, ...] = (
    BatteryPolicy("deep_backup_10_100_25C", soc_min=0.10, soc_max=1.00, ambient_temp_c=25.0),
    BatteryPolicy("balanced_20_90_25C", soc_min=0.20, soc_max=0.90, ambient_temp_c=25.0),
    BatteryPolicy("longevity_25_85_25C", soc_min=0.25, soc_max=0.85, ambient_temp_c=25.0),
    BatteryPolicy("hot_garage_10_100_35C", soc_min=0.10, soc_max=1.00, ambient_temp_c=35.0),
)


def simulate_battery_lifecycle(
    chem: ChemistryParams,
    policy: BatteryPolicy,
    nominal_kwh: float = 15.0,
    horizon_years: int = 15,
    discount_rate: float = 0.08,
) -> dict[str, Any]:
    """Simulate 15-year coupled calendar + cycle ageing, replacement timing, and LCOS (ZAR/kWh)."""
    dod = max(0.05, policy.soc_max - policy.soc_min)
    avg_soc = 0.5 * (policy.soc_min + policy.soc_max)
    temp_k = policy.ambient_temp_c + 273.15

    # Arrhenius thermal factor (>1 above 25 C)
    arrhenius = math.exp(-(chem.ea_calendar_j_mol / R_GAS) * (1.0 / temp_k - 1.0 / T_REF_K))
    # Higher average resting SOC accelerates SEI growth linearly around 50% SOC
    soc_stress = 0.65 + 0.70 * avg_soc
    # Cycle thermal accelerator (mildly milder than calendar)
    cycle_temp_factor = arrhenius ** 0.65
    dod_factor = dod ** chem.dod_exponent

    soh = 1.0
    age_yr = 0.0
    cum_cal_fade = 0.0
    cum_cyc_fade = 0.0
    total_throughput_kwh = 0.0
    total_efc = 0.0
    replacements = 0
    first_replacement_yr: int | None = None

    initial_capex = nominal_kwh * chem.capex_zar_per_kwh
    pv_cost = initial_capex
    pv_energy_kwh = 0.0
    yearly_soh: list[float] = []

    for yr in range(1, horizon_years + 1):
        usable_kwh_cycle = nominal_kwh * soh * dod
        yr_discharge_kwh = usable_kwh_cycle * policy.daily_cycles_at_window * 365.0
        yr_efc = yr_discharge_kwh / nominal_kwh

        # Incremental sqrt(t) calendar fade + incremental cycle fade
        prev_sqrt = math.sqrt(age_yr)
        age_yr += 1.0
        d_cal = chem.cal_rate_per_sqrt_yr * arrhenius * soc_stress * (math.sqrt(age_yr) - prev_sqrt)
        d_cyc = chem.cycle_fade_per_efc_100dod * dod_factor * cycle_temp_factor * yr_efc

        cum_cal_fade += d_cal
        cum_cyc_fade += d_cyc
        soh = max(0.0, soh - d_cal - d_cyc)
        total_throughput_kwh += yr_discharge_kwh
        total_efc += yr_efc

        df = (1.0 + discount_rate) ** yr
        pv_energy_kwh += yr_discharge_kwh / df
        yearly_soh.append(round(soh * 100.0, 2))

        if soh <= chem.eol_soh and yr < horizon_years:
            replacements += 1
            if first_replacement_yr is None:
                first_replacement_yr = yr
            # Real battery price declines 3%/yr
            repl_cost = initial_capex * (0.97 ** yr)
            pv_cost += repl_cost / df
            soh = 1.0
            age_yr = 0.0

    lcos_zar_per_kwh = pv_cost / max(pv_energy_kwh, 1e-6)
    return {
        "chemistry": chem.name,
        "policy": policy.name,
        "nominal_kwh": nominal_kwh,
        "dod_pct": round(dod * 100.0, 1),
        "ambient_temp_c": policy.ambient_temp_c,
        "total_efc_15yr": round(total_efc, 1),
        "total_delivered_mwh_15yr": round(total_throughput_kwh / 1000.0, 2),
        "first_replacement_year": first_replacement_yr,
        "replacements_in_15yr": replacements,
        "final_soh_pct": yearly_soh[-1],
        "calendar_fade_share_pct": round(100.0 * cum_cal_fade / max(cum_cal_fade + cum_cyc_fade, 1e-9), 1),
        "cycle_fade_share_pct": round(100.0 * cum_cyc_fade / max(cum_cal_fade + cum_cyc_fade, 1e-9), 1),
        "lcos_zar_per_kwh": round(lcos_zar_per_kwh, 2),
        "pv_total_cost_zar": round(pv_cost, 2),
        "yearly_soh_pct": yearly_soh,
    }


def run_battery_chemistry_policy_matrix(nominal_kwh: float = 15.0) -> list[dict[str, Any]]:
    """Run all 8 (2 chemistries x 4 policies) lifecycle degradation comparisons."""
    rows = []
    for chem in (LFP_PARAMS, NMC_PARAMS):
        for pol in POLICIES:
            rows.append(simulate_battery_lifecycle(chem, pol, nominal_kwh=nominal_kwh))
    return rows
