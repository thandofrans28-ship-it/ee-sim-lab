"""Operation Eternity Wave 1 — Multi-Source Weather Intelligence, International Benchmark & HiGHS LP Dispatch.

Runs on an authorised GitHub Actions Ubuntu runner (R0.00):
1. 10-City South African NASA POWER vs Open-Meteo ERA5 Independent Cross-Validation (8,784h 2024).
2. 4-City International Comparative Benchmark (Sydney, Munich, Jaipur, Phoenix) using identical hardware
   to test which South African solar + storage reliability findings generalise globally (§8).
3. Full-Year 8,784h HiGHS LP Optimal Battery Dispatch vs Greedy Self-Consumption under Eskom Megaflex TOU (§16).
"""

from __future__ import annotations

import json
import math
import time
import urllib.request

import numpy as np

from ee_sim_lab.annual_twin import (
    AnnualTwinConfig,
    fetch_open_meteo_hourly_weather,
    run_annual_digital_twin,
)
from ee_sim_lab.lp_dispatch import (
    LPDispatchConfig,
    eskom_tou_import_tariffs,
    solve_heuristic_self_consumption_dispatch,
    solve_lp_optimal_dispatch,
)


def _fetch_era5_retry(lat: float, lon: float, year: int, retries: int = 4) -> dict:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return fetch_open_meteo_hourly_weather(lat, lon, year)
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"ERA5 fetch failed: {last_err}")


def _fetch_nasa_power_2024(lat: float, lon: float, retries: int = 4) -> dict:
    url = (
        "https://power.larc.nasa.gov/api/temporal/hourly/point"
        f"?parameters=ALLSKY_SFC_SW_DWN,T2M&community=RE&longitude={lon}&latitude={lat}"
        "&start=20240101&end=20241231&format=JSON"
    )
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ee-sim-lab-eternity/1.0"})
            with urllib.request.urlopen(req, timeout=35) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            params = payload["properties"]["parameter"]
            ghi_map = params["ALLSKY_SFC_SW_DWN"]
            t2m_map = params["T2M"]
            keys = sorted(ghi_map.keys())
            ghi = [max(0.0, float(ghi_map[k])) if float(ghi_map[k]) > -900 else 0.0 for k in keys]
            t2m = [float(t2m_map[k]) if float(t2m_map[k]) > -900 else 20.0 for k in keys]
            return {"source": "NASA POWER 2024", "timestamps": keys, "ghi_w_m2": ghi, "temp_c": t2m}
        except Exception as exc:
            last_err = exc
            time.sleep(2.5 * attempt)
    raise RuntimeError(f"NASA POWER fetch failed: {last_err}")


def _pearson_r(xs: list[float], ys: list[float]) -> float:
    n = min(len(xs), len(ys))
    a = np.asarray(xs[:n], dtype=float)
    b = np.asarray(ys[:n], dtype=float)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def study_1_sa_10_city_nasa_vs_era5() -> list[dict]:
    sa_10 = {
        "Johannesburg": (-26.2041, 28.0473),
        "Cape Town": (-33.9249, 18.4241),
        "Durban": (-29.8587, 31.0218),
        "East London": (-33.0153, 27.9116),
        "Bloemfontein": (-29.0852, 26.1596),
        "Polokwane": (-23.9045, 29.4689),
        "Kimberley": (-28.7282, 24.7499),
        "Upington": (-28.4478, 21.2561),
        "Mbombela": (-25.4753, 30.9694),
        "George": (-33.9630, 22.4617),
    }
    rows = []
    for city, (lat, lon) in sa_10.items():
        w_e = _fetch_era5_retry(lat, lon, 2024)
        w_n = _fetch_nasa_power_2024(lat, lon)
        n = min(len(w_e["ghi_w_m2"]), len(w_n["ghi_w_m2"]))
        e_kwh = sum(w_e["ghi_w_m2"][:n]) / 1000.0
        n_kwh = sum(w_n["ghi_w_m2"][:n]) / 1000.0
        diff_pct = 100.0 * (e_kwh - n_kwh) / max(n_kwh, 1e-6)
        r = _pearson_r(w_e["ghi_w_m2"], w_n["ghi_w_m2"])
        s_e = run_annual_digital_twin(AnnualTwinConfig(load_shedding_stage=4, seed=42), weather=w_e)
        s_n = run_annual_digital_twin(AnnualTwinConfig(load_shedding_stage=4, seed=42), weather=w_n)
        rows.append({
            "city": city,
            "era5_ghi_kwh_m2": round(e_kwh, 1),
            "nasa_ghi_kwh_m2": round(n_kwh, 1),
            "era5_vs_nasa_ghi_pct": round(diff_pct, 2),
            "hourly_pearson_r": r,
            "era5_lole_h": s_e["reliability"]["lole_hours_per_year"],
            "nasa_lole_h": s_n["reliability"]["lole_hours_per_year"],
            "lole_spread_h": s_e["reliability"]["lole_hours_per_year"] - s_n["reliability"]["lole_hours_per_year"],
            "npv_spread_zar": round(
                s_e["tariff_comparison"]["municipal_residential_ibt"]["npv_zar"]
                - s_n["tariff_comparison"]["municipal_residential_ibt"]["npv_zar"],
                2,
            ),
        })
        time.sleep(0.3)
    return rows


def study_2_international_comparative_benchmark() -> list[dict]:
    intl = {
        "Sydney (Australia)": (-33.8688, 151.2093),
        "Munich (Germany)": (48.1351, 11.5820),
        "Jaipur (India)": (26.9124, 75.7873),
        "Phoenix (USA)": (33.4484, -112.0740),
    }
    rows = []
    for city, (lat, lon) in intl.items():
        w = _fetch_era5_retry(lat, lon, 2024)
        # Compare under zero-outage grid-tied (stage=0) and standardized Stage-4 stress test
        s0 = run_annual_digital_twin(AnnualTwinConfig(load_shedding_stage=0, seed=42), weather=w)
        s4 = run_annual_digital_twin(AnnualTwinConfig(load_shedding_stage=4, seed=42), weather=w)
        rows.append({
            "city": city,
            "annual_ghi_kwh_m2": round(sum(w["ghi_w_m2"]) / 1000.0, 1),
            "grid_independence_stage0_pct": s0["reliability"]["grid_independence_pct"],
            "lole_under_stage4_stress_h": s4["reliability"]["lole_hours_per_year"],
        })
        time.sleep(0.3)
    return rows


def study_3_highs_lp_vs_heuristic_full_year_jhb() -> dict:
    w = _fetch_era5_retry(-26.2041, 28.0473, 2024)
    ghi = np.asarray(w["ghi_w_m2"], dtype=float)
    temp = np.asarray(w["temp_c"], dtype=float)
    T = len(ghi)
    # 8 kWp PV with NOCT temperature derating & 0.85 BOS
    t_cell = temp + (45.0 - 20.0) / 800.0 * ghi
    pv_kw = np.maximum(0.0, 8.0 * (ghi / 1000.0) * (1.0 - 0.004 * (t_cell - 25.0)) * 0.85)
    # Realistic SA residential load profile (morning + evening peak, ~30 kWh/day)
    hr = np.arange(T) % 24
    load_kw = np.where((hr >= 18) & (hr <= 20), 3.4, np.where((hr >= 7) & (hr <= 9), 2.1, 0.85))
    tariffs = eskom_tou_import_tariffs(T)
    cfg = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, terminal_soc_gte_init=False)

    lp_res = solve_lp_optimal_dispatch(pv_kw, load_kw, tariffs, cfg)
    heur_res = solve_heuristic_self_consumption_dispatch(pv_kw, load_kw, tariffs, cfg)
    annual_saving = round(heur_res["net_bill_zar"] - lp_res["net_bill_zar"], 2)
    return {
        "hours": T,
        "lp_optimal": lp_res,
        "greedy_heuristic": heur_res,
        "annual_tou_arbitrage_saving_zar": annual_saving,
        "saving_pct": round(100.0 * annual_saving / max(abs(heur_res["net_bill_zar"]), 1e-6), 2),
    }


def main() -> None:
    report = {
        "study_1_sa_10_city_nasa_vs_era5": study_1_sa_10_city_nasa_vs_era5(),
        "study_2_international_comparative_benchmark": study_2_international_comparative_benchmark(),
        "study_3_highs_lp_vs_heuristic_8784h_jhb": study_3_highs_lp_vs_heuristic_full_year_jhb(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
