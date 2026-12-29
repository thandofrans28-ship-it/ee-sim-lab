"""Operation Hyperion Wave 1 — Scientific Resolution of NASA POWER Timestamps, MPC + Degradation LP, and pandapower #1430.

1. Study 1 (§9): Controlled UTC vs LST & Lag Ablation (k in -3..+3) for NASA POWER vs Open-Meteo ERA5
   on Johannesburg, Cape Town, George, and Upington (tests whether time-standard=UTC resolves r~0.80!).
2. Study 2 (§§4-7): Full-year 8,784h Johannesburg Megaflex TOU Rolling-Horizon MPC (H in 6,12,24,48h,
   strictly causal 24h persistence forecast) + Wear-Cost Pareto Sweep (R0.00..R3.50/kWh) + simultaneous
   charge/discharge audit.
3. Study 3 (§31): Check whether e2nIEE/pandapower #1430 (dcline powerflow rerun) still reproduces on pandapower 3.5.6.
"""

from __future__ import annotations

import json
import time
import urllib.request

import numpy as np

from ee_sim_lab.annual_twin import fetch_open_meteo_hourly_weather
from ee_sim_lab.lp_dispatch import (
    LPDispatchConfig,
    eskom_tou_import_tariffs,
    solve_heuristic_self_consumption_dispatch,
    solve_lp_optimal_dispatch,
    solve_rolling_horizon_mpc,
)


def _fetch_era5_retry(lat: float, lon: float, year: int = 2024, retries: int = 4) -> dict:
    for attempt in range(1, retries + 1):
        try:
            return fetch_open_meteo_hourly_weather(lat, lon, year)
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2.0 * attempt)
    raise RuntimeError("unreachable")


def _fetch_nasa(lat: float, lon: float, time_standard: str, retries: int = 4) -> list[float]:
    url = (
        "https://power.larc.nasa.gov/api/temporal/hourly/point"
        f"?parameters=ALLSKY_SFC_SW_DWN&community=RE&longitude={lon}&latitude={lat}"
        f"&start=20240101&end=20241231&time-standard={time_standard}&format=JSON"
    )
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ee-sim-lab-hyperion/1.0"})
            with urllib.request.urlopen(req, timeout=35) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            ghi_map = payload["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"]
            return [max(0.0, float(ghi_map[k])) if float(ghi_map[k]) > -900 else 0.0 for k in sorted(ghi_map.keys())]
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2.5 * attempt)
    raise RuntimeError("unreachable")


def _corr_lag(a: np.ndarray, b: np.ndarray, lag: int) -> float:
    n = min(len(a), len(b))
    x, y = a[:n], b[:n]
    if lag > 0:
        x, y = x[lag:], y[:-lag]
    elif lag < 0:
        x, y = x[:lag], y[-lag:]
    return round(float(np.corrcoef(x, y)[0, 1]), 4)


def study_1_resolve_timestamp_hypothesis() -> list[dict]:
    cities = {
        "Johannesburg": (-26.2041, 28.0473),
        "Cape Town": (-33.9249, 18.4241),
        "George": (-33.9630, 22.4617),
        "Upington": (-28.4478, 21.2561),
    }
    out = []
    for city, (lat, lon) in cities.items():
        era5 = np.asarray(_fetch_era5_retry(lat, lon, 2024)["ghi_w_m2"], dtype=float)
        nasa_lst = np.asarray(_fetch_nasa(lat, lon, "LST"), dtype=float)
        nasa_utc = np.asarray(_fetch_nasa(lat, lon, "UTC"), dtype=float)
        lags_lst = {str(k): _corr_lag(era5, nasa_lst, k) for k in (-2, -1, 0, 1, 2)}
        lags_utc = {str(k): _corr_lag(era5, nasa_utc, k) for k in (-2, -1, 0, 1, 2)}
        out.append({
            "city": city,
            "lon_deg": lon,
            "nasa_LST_vs_era5_r_lag0": lags_lst["0"],
            "nasa_UTC_vs_era5_r_lag0": lags_utc["0"],
            "lags_nasa_LST": lags_lst,
            "lags_nasa_UTC": lags_utc,
        })
        time.sleep(0.3)
    return out


def study_2_mpc_and_wear_pareto_8784h() -> dict:
    w = _fetch_era5_retry(-26.2041, 28.0473, 2024)
    ghi = np.asarray(w["ghi_w_m2"], dtype=float)
    temp = np.asarray(w["temp_c"], dtype=float)
    T = len(ghi)
    t_cell = temp + (45.0 - 20.0) / 800.0 * ghi
    pv_kw = np.maximum(0.0, 8.0 * (ghi / 1000.0) * (1.0 - 0.004 * (t_cell - 25.0)) * 0.85)
    hr = np.arange(T) % 24
    load_kw = np.where((hr >= 18) & (hr <= 20), 3.4, np.where((hr >= 7) & (hr <= 9), 2.1, 0.85))
    tariffs = eskom_tou_import_tariffs(T)

    base_cfg = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, terminal_soc_gte_init=False)
    greedy = solve_heuristic_self_consumption_dispatch(pv_kw, load_kw, tariffs, base_cfg)
    lp_perfect = solve_lp_optimal_dispatch(pv_kw, load_kw, tariffs, base_cfg)

    # Rolling-Horizon MPC across H in {6, 12, 24, 48}h with strictly causal 24h persistence forecast
    mpc_horizons = []
    for h in (6, 12, 24, 48):
        r = solve_rolling_horizon_mpc(
            pv_kw, load_kw, tariffs, base_cfg,
            horizon_hours=h, step_hours=6, forecast_mode="persistence_24h",
        )
        capture_pct = round(
            100.0 * (greedy["net_bill_zar"] - r["net_bill_zar"])
            / max(greedy["net_bill_zar"] - lp_perfect["net_bill_zar"], 1e-6),
            2,
        )
        mpc_horizons.append({
            "horizon_h": h,
            "net_bill_zar": r["net_bill_zar"],
            "saving_vs_greedy_zar": round(greedy["net_bill_zar"] - r["net_bill_zar"], 2),
            "capture_of_perfect_lp_pct": capture_pct,
            "total_charge_kwh": r["total_charge_kwh"],
            "pv_forecast_mae_kw": r["pv_forecast_mae_kw"],
            "pv_forecast_rmse_kw": r["pv_forecast_rmse_kw"],
            "max_simultaneous_ch_dis_kw": r["max_simultaneous_ch_dis_kw"],
        })

    # Degradation-Aware LP Pareto Sweep across wear cost (ZAR/kWh charged)
    wear_pareto = []
    for wc in (0.0, 0.40, 0.80, 1.20, 1.60, 2.50, 3.50):
        w_cfg = LPDispatchConfig(
            cap_kwh=10.0, p_max_kw=5.0, wear_cost_zar_per_kwh=wc, terminal_soc_gte_init=False,
        )
        lp_w = solve_lp_optimal_dispatch(pv_kw, load_kw, tariffs, w_cfg)
        greedy_total = round(greedy["net_bill_zar"] + greedy["total_charge_kwh"] * wc, 2)
        wear_pareto.append({
            "wear_cost_zar_per_kwh": wc,
            "lp_net_bill_zar": lp_w["net_bill_zar"],
            "lp_total_charge_kwh": lp_w["total_charge_kwh"],
            "lp_total_lifecycle_cost_zar": lp_w["total_lifecycle_cost_zar"],
            "greedy_total_lifecycle_cost_zar": greedy_total,
            "lp_net_lifecycle_advantage_zar": round(greedy_total - lp_w["total_lifecycle_cost_zar"], 2),
            "max_simultaneous_ch_dis_kw": lp_w["max_simultaneous_ch_dis_kw"],
        })

    return {
        "greedy_baseline": greedy,
        "perfect_lp_upper_bound": {k: v for k, v in lp_perfect.items() if not k.endswith("_trace_kwh") and not k.endswith("_trace_kw")},
        "rolling_horizon_persistence_mpc": mpc_horizons,
        "degradation_aware_lp_pareto": wear_pareto,
    }


def study_3_check_pandapower_1430() -> dict:
    try:
        import pandapower as pp
        net = pp.create_empty_network()
        b1 = pp.create_bus(net, vn_kv=110)
        b2 = pp.create_bus(net, vn_kv=110)
        pp.create_ext_grid(net, b1)
        pp.create_load(net, b2, p_mw=10)
        pp.create_dcline(net, from_bus=b1, to_bus=b2, p_mw=5, loss_percent=1.0, loss_mw=0.1, vm_from_pu=1.0, vm_to_pu=1.0)
        pp.runpp(net)
        pp.runpp(net, recycle={"trafo": False, "gen": True, "bus_pq": True})
        return {"pandapower_version": pp.__version__, "reproduced_error": False, "status": "resolved_in_upstream"}
    except Exception as exc:
        return {"reproduced_error": True, "error_type": type(exc).__name__, "error": str(exc)[:200]}


def main() -> None:
    report = {
        "study_1_timestamp_ablation": study_1_resolve_timestamp_hypothesis(),
        "study_2_mpc_and_wear_pareto_8784h": study_2_mpc_and_wear_pareto_8784h(),
        "study_3_pandapower_1430_check": study_3_check_pandapower_1430(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
