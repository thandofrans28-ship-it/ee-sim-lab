"""Continuous 8,760-hour South African Energy Digital Twin & Pareto Sizing Optimiser.

Addresses key limitations of independent-day Monte Carlo models:
- Continuous 8,760-hour (365-day) simulation with exact multi-day BESS SOC carryover
- Multi-day AR(1) weather persistence + Southern Hemisphere seasonality (or real Open-Meteo archive data)
- PV cell temperature derating (NOCT thermal model)
- Continuous throughput-based LiFePO4 battery degradation (SoH decline with EFC)
- Side-by-side tariff comparison: Eskom Megaflex TOU vs Municipal Residential Incline-Block Tariff (IBT)
- Strict 8,760-hour energy conservation check (< 1e-9 kWh)
- Pareto-optimal sizing frontier (CAPEX vs Annual LOLE vs 15-Year NPV)

Simulation-only engineering model; synthetic weather is explicitly distinguished from historical datasets.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from ee_sim_lab.monte_carlo import MonteCarloConfig, compute_lifecycle_economics


@dataclass(frozen=True)
class AnnualTwinConfig:
    """Configuration for continuous 8,760-hour South African PV+BESS Digital Twin."""

    pv_peak_kw: float = 8.0
    bess_cap_kwh: float = 15.0
    bess_p_max_kw: float = 6.0
    soc_min: float = 0.15
    soc_max: float = 0.95
    soc_init: float = 0.65
    eta_chg: float = 0.95
    eta_dis: float = 0.95
    pv_noct_c: float = 45.0
    pv_temp_coeff_per_c: float = 0.004
    pv_bos_eff: float = 0.90
    bess_rated_efc_to_80pct: float = 4000.0
    load_shedding_stage: int = 4
    tariff_mode: str = "municipal_residential_ibt"  # "municipal_residential_ibt" | "eskom_megaflex_tou"
    seed: int = 42


def fetch_open_meteo_hourly_weather(
    latitude: float = -26.2041,
    longitude: float = 28.0473,
    year: int = 2024,
) -> dict[str, Any]:
    """Retrieve real historical hourly GHI (W/m^2) and 2m temperature (C) from Open-Meteo Archive API (CC BY 4.0)."""
    params = urllib.parse.urlencode({
        "latitude": latitude,
        "longitude": longitude,
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "hourly": "shortwave_radiation,temperature_2m",
        "timezone": "Africa/Johannesburg",
    })
    url = f"https://archive-api.open-meteo.com/v1/archive?{params}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        raw = resp.read()
    sha256 = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    hourly = data.get("hourly", {})
    ghi = hourly.get("shortwave_radiation", [])
    temp = hourly.get("temperature_2m", [])
    missing_ghi = sum(1 for x in ghi if x is None)
    missing_temp = sum(1 for x in temp if x is None)
    return {
        "source": "Open-Meteo Historical Weather API (ERA5/ERA5-Land reanalysis)",
        "url": url,
        "licence": "CC BY 4.0",
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": sha256,
        "latitude": latitude,
        "longitude": longitude,
        "year": year,
        "hours": len(ghi),
        "missing_ghi": missing_ghi,
        "missing_temp": missing_temp,
        "ghi_w_m2": [0.0 if x is None else float(x) for x in ghi],
        "temp_c": [20.0 if x is None else float(x) for x in temp],
    }


def build_synthetic_sa_weather_year(seed: int = 42) -> dict[str, Any]:
    """Deterministic 8,760-hour Johannesburg weather with Southern Hemisphere seasonality & AR(1) cloud persistence."""
    rng = random.Random(seed)
    ghi_arr: list[float] = []
    temp_arr: list[float] = []
    cloud_state = 0.85  # AR(1) clear-sky transmission factor with multi-day persistence

    for day in range(365):
        # Southern Hemisphere: summer peak near day 355/0 (Dec-Jan), winter trough near day 172 (Jun)
        season = math.cos(2.0 * math.pi * (day - 355) / 365.0)
        daylight_h = 12.0 + 1.6 * season  # ~10.4h winter to ~13.6h summer
        sunrise = 12.0 - daylight_h / 2.0
        sunset = 12.0 + daylight_h / 2.0
        peak_ghi_clear = 920.0 + 160.0 * season  # W/m^2
        t_mean = 16.5 + 5.5 * season  # ~11 C winter mean to ~22 C summer mean

        # Multi-day persistent cloudiness (phi = 0.72 -> realistic 2-4 day cloudy spells)
        cloud_state = max(0.25, min(1.00, 0.72 * cloud_state + 0.28 * 0.86 + rng.gauss(0.0, 0.14)))

        for hr in range(24):
            t_mid = hr + 0.5
            if sunrise < t_mid < sunset:
                elev = math.sin(math.pi * (t_mid - sunrise) / daylight_h)
                ghi = peak_ghi_clear * (elev ** 1.15) * cloud_state
            else:
                ghi = 0.0
            temp_c = t_mean + 6.5 * math.sin(math.pi * (t_mid - 8.5) / 12.0)
            ghi_arr.append(ghi)
            temp_arr.append(temp_c)

    return {
        "source": "synthetic_sa_highveld_ar1_weather_v1",
        "disclaimer": "Synthetic seasonal AR(1) weather year; NOT metered historical TMY observations.",
        "seed": seed,
        "hours": 8760,
        "ghi_w_m2": ghi_arr,
        "temp_c": temp_arr,
    }


def _megaflex_hourly_rate_zar(day: int, hour: int) -> float:
    """Indicative Eskom Megaflex High-Demand (Jun-Aug) vs Low-Demand (Sep-May) active-energy TOU rate."""
    is_high_demand = 151 <= day < 243  # June, July, August
    if hour in (7, 8, 9, 18, 19):
        return 5.85 if is_high_demand else 2.25
    if hour in (6, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21):
        return 1.85 if is_high_demand else 1.48
    return 0.95 if is_high_demand else 0.82


def _municipal_ibt_monthly_cost_zar(monthly_kwh: float) -> float:
    """Indicative South African Municipal Residential Incline-Block Tariff (IBT) active-energy bill (ZAR/mo).
    Block 1: 0-350 kWh @ R2.65 | Block 2: 350-600 kWh @ R3.15 | Block 3: >600 kWh @ R3.75.
    """
    kwh = max(0.0, monthly_kwh)
    b1 = min(kwh, 350.0)
    b2 = min(max(0.0, kwh - 350.0), 250.0)
    b3 = max(0.0, kwh - 600.0)
    return b1 * 2.65 + b2 * 3.15 + b3 * 3.75


def run_annual_digital_twin(
    cfg: AnnualTwinConfig | None = None,
    weather: dict[str, Any] | None = None,
    *,
    daily_soc_reset: bool = False,
    enable_temp_derating: bool = True,
    enable_degradation: bool = True,
    seasonal_megaflex: bool = True,
) -> dict[str, Any]:
    """Run a continuous 8,760h / 8,784h (leap-year safe) PV+BESS simulation with ablation switches."""
    c = cfg or AnnualTwinConfig()
    w = weather or build_synthetic_sa_weather_year(c.seed)
    ghi_arr: list[float] = w["ghi_w_m2"]
    temp_arr: list[float] = w["temp_c"]
    n_days = min(len(ghi_arr), len(temp_arr)) // 24
    n_hours = n_days * 24
    rng = random.Random(c.seed ^ 0xA5A5)

    soh = 1.0
    eff_cap_kwh = c.bess_cap_kwh * soh
    soc_kwh = c.soc_init * eff_cap_kwh
    soc_start_kwh = soc_kwh
    cum_throughput_kwh = 0.0
    rated_life_throughput = c.bess_rated_efc_to_80pct * c.bess_cap_kwh * 0.80

    e_pv = 0.0
    e_load = 0.0
    e_served = 0.0
    e_unserved = 0.0
    e_grid_import = 0.0
    e_curtail = 0.0
    e_bess_loss = 0.0
    capacity_fade_shed_kwh = 0.0
    daily_reset_injection_kwh = 0.0
    unserved_hours = 0
    days_with_interruption = 0
    max_consecutive_unserved_h = 0
    cur_unserved_streak = 0

    tou_base_zar = 0.0
    tou_hyb_zar = 0.0
    monthly_base_kwh = [0.0] * 12
    monthly_hyb_kwh = [0.0] * 12

    for day in range(n_days):
        if daily_soc_reset and day > 0:
            target_reset = c.soc_init * c.bess_cap_kwh * soh
            daily_reset_injection_kwh += target_reset - soc_kwh
            soc_kwh = target_reset

        season = math.cos(2.0 * math.pi * (day - 355) / float(n_days))
        winter_boost = 1.0 + 0.14 * (-season)
        month = min(11, int(day * 12 / n_days))

        blocks = min(12, max(0, c.load_shedding_stage))
        outage_slots = set(rng.sample(range(12), k=blocks)) if blocks > 0 else set()
        day_had_unserved = False

        for hr in range(24):
            idx = day * 24 + hr
            t_mid = hr + 0.5
            ghi = ghi_arr[idx]
            t_amb = temp_arr[idx]

            if enable_temp_derating:
                t_cell = t_amb + ((c.pv_noct_c - 20.0) / 800.0) * ghi
                temp_factor = max(0.75, 1.0 - c.pv_temp_coeff_per_c * (t_cell - 25.0))
            else:
                temp_factor = 1.0
            pv_kw = c.pv_peak_kw * (ghi / 1000.0) * temp_factor * c.pv_bos_eff

            base_kw = 1.15
            morning = 2.1 * math.exp(-0.5 * ((t_mid - 7.5) / 1.4) ** 2)
            midday = 1.6 * math.exp(-0.5 * ((t_mid - 13.0) / 2.8) ** 2)
            evening = 3.8 * math.exp(-0.5 * ((t_mid - 19.5) / 1.8) ** 2)
            load_kw = winter_boost * (base_kw + morning + midday + evening)

            grid_up = 0 if (hr // 2) in outage_slots else 1
            eff_cap_kwh = c.bess_cap_kwh * soh
            soc_min_kwh = c.soc_min * eff_cap_kwh
            soc_max_kwh = c.soc_max * eff_cap_kwh
            if soc_kwh > soc_max_kwh:
                shed = soc_kwh - soc_max_kwh
                capacity_fade_shed_kwh += shed
                soc_kwh = soc_max_kwh

            net_kw = pv_kw - load_kw
            bess_chg_ac = 0.0
            bess_dis_ac = 0.0
            grid_imp = 0.0
            curtail = 0.0
            unserved = 0.0

            if net_kw >= 0.0:
                max_in_dc = max(0.0, soc_max_kwh - soc_kwh)
                bess_chg_ac = min(net_kw, c.bess_p_max_kw, max_in_dc / c.eta_chg)
                in_dc = bess_chg_ac * c.eta_chg
                soc_kwh += in_dc
                e_bess_loss += bess_chg_ac - in_dc
                cum_throughput_kwh += in_dc
                curtail = net_kw - bess_chg_ac
            else:
                deficit = -net_kw
                max_out_dc = max(0.0, soc_kwh - soc_min_kwh)
                bess_dis_ac = min(deficit, c.bess_p_max_kw, max_out_dc * c.eta_dis)
                out_dc = bess_dis_ac / c.eta_dis
                soc_kwh -= out_dc
                e_bess_loss += out_dc - bess_dis_ac
                cum_throughput_kwh += out_dc
                rem = deficit - bess_dis_ac
                if rem > 0.0:
                    if grid_up == 1:
                        grid_imp = rem
                    else:
                        unserved = rem

            target_kwh = 0.55 * eff_cap_kwh
            if grid_up == 1 and 14 <= hr < 17 and soc_kwh < target_kwh and bess_chg_ac == 0.0 and bess_dis_ac == 0.0:
                topup_ac = min(c.bess_p_max_kw * 0.5, (target_kwh - soc_kwh) / c.eta_chg)
                if topup_ac > 0.0:
                    in_dc = topup_ac * c.eta_chg
                    soc_kwh += in_dc
                    e_bess_loss += topup_ac - in_dc
                    cum_throughput_kwh += in_dc
                    grid_imp += topup_ac

            if enable_degradation:
                soh = max(0.60, 1.0 - 0.20 * (cum_throughput_kwh / max(rated_life_throughput, 1.0)))

            if unserved > 1e-6:
                unserved_hours += 1
                day_had_unserved = True
                cur_unserved_streak += 1
                max_consecutive_unserved_h = max(max_consecutive_unserved_h, cur_unserved_streak)
            else:
                cur_unserved_streak = 0

            e_pv += pv_kw
            e_load += load_kw
            e_served += load_kw - unserved
            e_unserved += unserved
            e_grid_import += grid_imp
            e_curtail += curtail

            rate = _megaflex_hourly_rate_zar(day if seasonal_megaflex else 180, hr)
            tou_base_zar += load_kw * rate
            tou_hyb_zar += grid_imp * rate
            monthly_base_kwh[month] += load_kw
            monthly_hyb_kwh[month] += grid_imp

        if day_had_unserved:
            days_with_interruption += 1

    delta_stored = soc_kwh - soc_start_kwh
    balance_residual = abs(
        (e_pv + e_grid_import + daily_reset_injection_kwh)
        - (e_served + e_curtail + e_bess_loss + capacity_fade_shed_kwh + delta_stored)
    )

    ibt_base_yr = sum(_municipal_ibt_monthly_cost_zar(m) for m in monthly_base_kwh)
    ibt_hyb_yr = sum(_municipal_ibt_monthly_cost_zar(m) for m in monthly_hyb_kwh)
    ibt_savings_yr = ibt_base_yr - ibt_hyb_yr
    tou_savings_yr = tou_base_zar - tou_hyb_zar

    chosen_savings_yr = ibt_savings_yr if c.tariff_mode == "municipal_residential_ibt" else tou_savings_yr
    econ_cfg = MonteCarloConfig(pv_peak_kw=c.pv_peak_kw, bess_cap_kwh=c.bess_cap_kwh)
    econ = compute_lifecycle_economics(econ_cfg, chosen_savings_yr / float(n_days))
    econ_ibt = compute_lifecycle_economics(econ_cfg, ibt_savings_yr / float(n_days))
    econ_tou = compute_lifecycle_economics(econ_cfg, tou_savings_yr / float(n_days))

    return {
        "model": "sa_energy_digital_twin_8760h_v2",
        "weather_source": w.get("source"),
        "config": asdict(c),
        "reliability": {
            "hours_simulated": n_hours,
            "days_simulated": n_days,
            "lolp_hourly": round(unserved_hours / n_hours, 4),
            "lole_hours_per_year": unserved_hours,
            "days_with_interruption": days_with_interruption,
            "max_consecutive_unserved_hours": max_consecutive_unserved_h,
            "annual_eens_kwh": round(e_unserved, 2),
            "grid_independence_pct": round(100.0 * max(0.0, e_served - e_grid_import) / max(e_load, 1e-9), 2),
        },
        "battery_health": {
            "end_of_year1_soh_pct": round(soh * 100.0, 2),
            "annual_dc_throughput_kwh": round(cum_throughput_kwh, 1),
            "equivalent_full_cycles_yr1": round(cum_throughput_kwh / (2.0 * c.bess_cap_kwh * 0.80), 1),
            "capacity_fade_shed_kwh": round(capacity_fade_shed_kwh, 6),
        },
        "tariff_comparison": {
            "municipal_residential_ibt": {
                "annual_gross_savings_zar": round(ibt_savings_yr, 2),
                "npv_zar": econ_ibt["npv_zar"],
                "irr_pct": econ_ibt["irr_pct"],
                "discounted_payback_years": econ_ibt["discounted_payback_years"],
            },
            "eskom_megaflex_tou": {
                "annual_gross_savings_zar": round(tou_savings_yr, 2),
                "npv_zar": econ_tou["npv_zar"],
                "irr_pct": econ_tou["irr_pct"],
                "discounted_payback_years": econ_tou["discounted_payback_years"],
            },
        },
        "economics": econ,
        "invariants": {
            "energy_balance_residual_kwh": balance_residual,
            "energy_conserved_8760h": balance_residual < 1e-9,
        },
    }


def compute_pareto_frontier(
    pv_grid_kw: tuple[float, ...] = (4.0, 6.0, 8.0, 10.0, 12.0),
    bess_grid_kwh: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 30.0),
    load_shedding_stage: int = 4,
    tariff_mode: str = "municipal_residential_ibt",
    seed: int = 42,
) -> dict[str, Any]:
    """Compute strictly non-dominated Pareto frontier minimizing (Initial CAPEX, Annual LOLE)."""
    weather = build_synthetic_sa_weather_year(seed)
    candidates = []
    for pv in pv_grid_kw:
        for bess in bess_grid_kwh:
            out = run_annual_digital_twin(
                AnnualTwinConfig(
                    pv_peak_kw=pv,
                    bess_cap_kwh=bess,
                    load_shedding_stage=load_shedding_stage,
                    tariff_mode=tariff_mode,
                    seed=seed,
                ),
                weather=weather,
            )
            candidates.append({
                "pv_kw": pv,
                "bess_kwh": bess,
                "initial_capex_zar": out["economics"]["initial_capex_zar"],
                "lole_hours_per_year": out["reliability"]["lole_hours_per_year"],
                "annual_eens_kwh": out["reliability"]["annual_eens_kwh"],
                "npv_zar": out["economics"]["npv_zar"],
                "irr_pct": out["economics"]["irr_pct"],
                "discounted_payback_years": out["economics"]["discounted_payback_years"],
            })

    pareto = []
    for a in candidates:
        dominated = any(
            (b["initial_capex_zar"] <= a["initial_capex_zar"] and b["lole_hours_per_year"] <= a["lole_hours_per_year"])
            and (b["initial_capex_zar"] < a["initial_capex_zar"] or b["lole_hours_per_year"] < a["lole_hours_per_year"])
            for b in candidates
        )
        if not dominated:
            pareto.append(a)
    pareto.sort(key=lambda x: x["initial_capex_zar"])
    return {
        "tariff_mode": tariff_mode,
        "load_shedding_stage": load_shedding_stage,
        "total_designs_evaluated": len(candidates),
        "pareto_optimal_count": len(pareto),
        "pareto_frontier": pareto,
    }
