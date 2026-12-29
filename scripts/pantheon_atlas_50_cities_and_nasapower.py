"""Operation Pantheon Wave 2 — 50-City South African National Energy Atlas & NASA POWER Cross-Validation.

1. Expands verified SA Historical Energy Atlas from 25 -> 50 geographically diverse SA locations
   across all 9 provinces using Open-Meteo ERA5 2024 hourly weather (8,784h leap year).
2. Independent Weather-Source Cross-Validation (Directive 013 §VII & §VIII):
   Compares NASA POWER Hourly API (ALLSKY_SFC_SW_DWN, T2M) vs Open-Meteo ERA5 on Johannesburg
   and Cape Town for 2024, reporting GHI correlation, annual irradiation diff %, LOLE diff, and NPV diff.
"""

from __future__ import annotations

import json
import math
import time
import urllib.request

from ee_sim_lab.annual_twin import (
    AnnualTwinConfig,
    fetch_open_meteo_hourly_weather,
    run_annual_digital_twin,
)

# 25 additional distinct SA towns/cities (cities 26-50; zero overlap with prior 25)
NEXT_25_SA_CITIES: dict[str, tuple[float, float, str]] = {
    "Soweto": (-26.2678, 27.8585, "Gauteng"),
    "Benoni": (-26.1885, 28.3208, "Gauteng"),
    "Krugersdorp": (-26.0858, 27.7752, "Gauteng"),
    "Paarl": (-33.7342, 18.9621, "Western Cape"),
    "Worcester": (-33.6465, 19.4485, "Western Cape"),
    "Mossel Bay": (-34.1831, 22.1460, "Western Cape"),
    "Oudtshoorn": (-33.5907, 22.2014, "Western Cape"),
    "Knysna": (-34.0351, 23.0465, "Western Cape"),
    "Makhanda": (-33.3106, 26.5256, "Eastern Cape"),
    "Komani": (-31.8976, 26.8753, "Eastern Cape"),
    "Graaff-Reinet": (-32.2522, 24.5308, "Eastern Cape"),
    "Newcastle": (-27.7580, 29.9318, "KwaZulu-Natal"),
    "Ladysmith": (-28.5597, 29.7808, "KwaZulu-Natal"),
    "Port Shepstone": (-30.7414, 30.4550, "KwaZulu-Natal"),
    "Vryheid": (-27.7695, 30.7917, "KwaZulu-Natal"),
    "Bethlehem": (-28.2308, 28.3071, "Free State"),
    "Kroonstad": (-27.6504, 27.2349, "Free State"),
    "Sasolburg": (-26.8136, 27.8169, "Free State"),
    "Tzaneen": (-23.8332, 30.1635, "Limpopo"),
    "Mokopane": (-24.1944, 29.0097, "Limpopo"),
    "Thohoyandou": (-22.9456, 30.4850, "Limpopo"),
    "Secunda": (-26.5158, 29.1914, "Mpumalanga"),
    "Middelburg": (-25.7751, 29.4648, "Mpumalanga"),
    "Potchefstroom": (-26.7167, 27.1000, "North West"),
    "De Aar": (-30.6497, 24.0123, "Northern Cape"),
}


def _fetch_era5_retry(lat: float, lon: float, year: int, retries: int = 4) -> dict:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return fetch_open_meteo_hourly_weather(lat, lon, year)
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Open-Meteo fetch failed after {retries} attempts: {last_err}")


def fetch_nasa_power_hourly_2024(lat: float, lon: float, retries: int = 4) -> dict:
    """Fetch NASA POWER hourly ALLSKY_SFC_SW_DWN (W/m^2) and T2M (C) for 2024 (UTC)."""
    url = (
        "https://power.larc.nasa.gov/api/temporal/hourly/point"
        f"?parameters=ALLSKY_SFC_SW_DWN,T2M&community=RE&longitude={lon}&latitude={lat}"
        "&start=20240101&end=20241231&format=JSON"
    )
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ee-sim-lab-pantheon/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            params = payload["properties"]["parameter"]
            ghi_map = params["ALLSKY_SFC_SW_DWN"]
            t2m_map = params["T2M"]
            keys = sorted(ghi_map.keys())
            ghi = [max(0.0, float(ghi_map[k])) if float(ghi_map[k]) > -900 else 0.0 for k in keys]
            t2m = [float(t2m_map[k]) if float(t2m_map[k]) > -900 else 20.0 for k in keys]
            return {
                "source": "NASA POWER Hourly API (MERRA-2/CERES, public domain)",
                "timestamps": keys,
                "ghi_w_m2": ghi,
                "temp_c": t2m,
            }
        except Exception as exc:
            last_err = exc
            time.sleep(2.5 * attempt)
    raise RuntimeError(f"NASA POWER fetch failed after {retries} attempts: {last_err}")


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = min(len(xs), len(ys))
    if n == 0:
        return 0.0
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = math.sqrt(sum((xs[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ys[i] - my) ** 2 for i in range(n)))
    return round(num / (dx * dy), 4) if dx > 0 and dy > 0 else 0.0


def crossval_nasa_power_vs_era5() -> list[dict]:
    results = []
    for city, (lat, lon) in [("Johannesburg", (-26.2041, 28.0473)), ("Cape Town", (-33.9249, 18.4241))]:
        w_era5 = _fetch_era5_retry(lat, lon, 2024)
        w_nasa = fetch_nasa_power_hourly_2024(lat, lon)
        n = min(len(w_era5["ghi_w_m2"]), len(w_nasa["ghi_w_m2"]))
        era5_kwh_m2 = sum(w_era5["ghi_w_m2"][:n]) / 1000.0
        nasa_kwh_m2 = sum(w_nasa["ghi_w_m2"][:n]) / 1000.0
        diff_pct = 100.0 * (era5_kwh_m2 - nasa_kwh_m2) / max(nasa_kwh_m2, 1e-6)
        r_ghi = pearson_r(w_era5["ghi_w_m2"][:n], w_nasa["ghi_w_m2"][:n])

        sim_era5 = run_annual_digital_twin(AnnualTwinConfig(load_shedding_stage=4, seed=42), weather=w_era5)
        sim_nasa = run_annual_digital_twin(AnnualTwinConfig(load_shedding_stage=4, seed=42), weather=w_nasa)

        results.append({
            "city": city,
            "hours_compared": n,
            "era5_annual_ghi_kwh_m2": round(era5_kwh_m2, 1),
            "nasa_power_annual_ghi_kwh_m2": round(nasa_kwh_m2, 1),
            "ghi_diff_era5_vs_nasa_pct": round(diff_pct, 2),
            "hourly_ghi_pearson_r": r_ghi,
            "era5_lole_hours": sim_era5["reliability"]["lole_hours_per_year"],
            "nasa_lole_hours": sim_nasa["reliability"]["lole_hours_per_year"],
            "era5_ibt_npv_zar": sim_era5["tariff_comparison"]["municipal_residential_ibt"]["npv_zar"],
            "nasa_ibt_npv_zar": sim_nasa["tariff_comparison"]["municipal_residential_ibt"]["npv_zar"],
        })
    return results


def main() -> None:
    rows: list[dict] = []
    for city, (lat, lon, province) in NEXT_25_SA_CITIES.items():
        w = _fetch_era5_retry(lat, lon, 2024)
        out = run_annual_digital_twin(
            AnnualTwinConfig(load_shedding_stage=4, tariff_mode="municipal_residential_ibt", seed=42),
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
        time.sleep(0.35)

    rows.sort(key=lambda r: r["lole_hours_per_year"])
    nasa_xval = crossval_nasa_power_vs_era5()
    print(json.dumps({
        "dataset": "Open-Meteo ERA5 2024 (8,784h) + NASA POWER Independent Cross-Validation",
        "new_cities_count": len(rows),
        "cumulative_sa_atlas_cities": 25 + len(rows),
        "best_reliability_city": rows[0]["city"],
        "worst_reliability_city": rows[-1]["city"],
        "nasa_power_vs_era5_crossval": nasa_xval,
        "rows": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
