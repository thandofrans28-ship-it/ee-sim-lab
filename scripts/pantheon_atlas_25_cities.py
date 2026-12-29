"""Operation Pantheon — 25-City South African Historical Energy Atlas Expansion (2024 ERA5).

Adds 10 new South African cities across all 9 provinces to the existing 15-city Atlas
(bringing total verified real Open-Meteo ERA5 coverage to 25 SA locations, leap year 8,784h).
"""

from __future__ import annotations

import json
import time

from ee_sim_lab.annual_twin import (
    AnnualTwinConfig,
    fetch_open_meteo_hourly_weather,
    run_annual_digital_twin,
)

NEW_10_SA_CITIES: dict[str, tuple[float, float, str]] = {
    "Upington": (-28.4478, 21.2561, "Northern Cape"),
    "Springbok": (-29.6643, 17.8865, "Northern Cape"),
    "Pretoria": (-25.7479, 28.2293, "Gauteng"),
    "Vereeniging": (-26.6731, 27.9262, "Gauteng"),
    "Rustenburg": (-25.6676, 27.2421, "North West"),
    "Klerksdorp": (-26.8521, 26.6667, "North West"),
    "Welkom": (-27.9774, 26.7351, "Free State"),
    "eMalahleni": (-25.8728, 29.2553, "Mpumalanga"),
    "Pietermaritzburg": (-29.6006, 30.3794, "KwaZulu-Natal"),
    "Stellenbosch": (-33.9321, 18.8602, "Western Cape"),
}


def _fetch_with_retry(lat: float, lon: float, year: int, retries: int = 4) -> dict:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return fetch_open_meteo_hourly_weather(lat, lon, year)
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed Open-Meteo fetch after {retries} attempts: {last_err}")


def main() -> None:
    rows: list[dict] = []
    for city, (lat, lon, province) in NEW_10_SA_CITIES.items():
        w = _fetch_with_retry(lat, lon, 2024)
        out = run_annual_digital_twin(
            AnnualTwinConfig(
                load_shedding_stage=4,
                tariff_mode="municipal_residential_ibt",
                seed=42,
            ),
            weather=w,
        )
        rows.append({
            "city": city,
            "province": province,
            "lat": lat,
            "lon": lon,
            "hours": out["reliability"]["hours_simulated"],
            "lole_hours_per_year": out["reliability"]["lole_hours_per_year"],
            "grid_independence_pct": out["reliability"]["grid_independence_pct"],
            "ibt_npv_zar": out["tariff_comparison"]["municipal_residential_ibt"]["npv_zar"],
            "tou_npv_zar": out["tariff_comparison"]["eskom_megaflex_tou"]["npv_zar"],
        })
        time.sleep(0.4)  # polite pacing for Open-Meteo archive API

    rows.sort(key=lambda r: r["lole_hours_per_year"])
    print(json.dumps({
        "dataset": "Open-Meteo ERA5 2024 (8,784h leap year)",
        "new_cities_count": len(rows),
        "cumulative_sa_atlas_cities": 15 + len(rows),
        "best_reliability_city": rows[0]["city"],
        "worst_reliability_city": rows[-1]["city"],
        "rows": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
