"""
05_transformer_thermal.py
IEEE Std C57.91 Distribution Transformer Top-Oil & Hot-Spot Thermal Model (40 deg C SA Summer).

Models a 500 kVA 11 kV / 400 V ONAN oil-immersed distribution transformer (SANS 780)
under South African 40 deg C summer ambient and a 24-hour diurnal load cycle with
post-load-shedding cold-load pickup overload (up to 1.25 pu).
Verifies exact IEEE C57.91 aging acceleration F_AA(110 C) == 1.0 and steady-state convergence.
"""

from __future__ import annotations

import math
from typing import Any


def ieee_c57_91_faa(theta_h_c: float) -> float:
    """IEEE Std C57.91-2011 Eq. (2) aging acceleration factor (reference 110 deg C)."""
    return math.exp(15000.0 / 383.0 - 15000.0 / (theta_h_c + 273.0))


def _integrate_thermal(
    load_pu_fn: Any,
    ambient_c_fn: Any,
    cfg: dict[str, float],
    hours: float,
    dt_h: float,
) -> dict[str, Any]:
    r_loss = cfg["r_loss_ratio"]
    d_to_r = cfg["dtheta_to_rated_c"]
    d_h_r = cfg["dtheta_h_rated_c"]
    n_exp = cfg["n_oil_exp"]
    m_exp = cfg["m_winding_exp"]
    tau_to = cfg["tau_to_h"]
    tau_h = cfg["tau_h_h"]

    # Initialize at t=0 steady state
    k0 = load_pu_fn(0.0)
    d_to = d_to_r * (((k0**2 * r_loss + 1.0) / (r_loss + 1.0)) ** n_exp)
    d_h = d_h_r * (k0 ** (2.0 * m_exp))

    n_steps = int(round(hours / dt_h))
    t_arr: list[float] = []
    k_arr: list[float] = []
    amb_arr: list[float] = []
    top_oil_arr: list[float] = []
    hot_spot_arr: list[float] = []
    faa_arr: list[float] = []

    faa_integral = 0.0
    max_hot_spot = -1e9
    max_top_oil = -1e9
    stride = max(1, n_steps // 96)

    for step in range(n_steps + 1):
        t = step * dt_h
        k_pu = load_pu_fn(t)
        amb = ambient_c_fn(t)
        top_oil = amb + d_to
        hot_spot = top_oil + d_h
        faa = ieee_c57_91_faa(hot_spot)

        max_top_oil = max(max_top_oil, top_oil)
        max_hot_spot = max(max_hot_spot, hot_spot)

        if step < n_steps:
            faa_integral += faa * dt_h

        if step % stride == 0:
            t_arr.append(round(t, 2))
            k_arr.append(round(k_pu, 3))
            amb_arr.append(round(amb, 2))
            top_oil_arr.append(round(top_oil, 2))
            hot_spot_arr.append(round(hot_spot, 2))
            faa_arr.append(round(faa, 3))

        if step == n_steps:
            break

        # Exact exponential update for each small dt step (unconditionally stable)
        d_to_u = d_to_r * (((k_pu**2 * r_loss + 1.0) / (r_loss + 1.0)) ** n_exp)
        d_h_u = d_h_r * (k_pu ** (2.0 * m_exp))
        d_to += (d_to_u - d_to) * (1.0 - math.exp(-dt_h / tau_to))
        d_h += (d_h_u - d_h) * (1.0 - math.exp(-dt_h / tau_h))

    f_eqa = faa_integral / hours
    # Normal insulation life = 180,000 hours (20.55 years) per IEEE C57.91
    lol_pct = f_eqa * hours * 100.0 / 180_000.0
    projected_life_years = (180_000.0 / 8760.0) / f_eqa if f_eqa > 0 else 999.0

    return {
        "max_top_oil_c": round(max_top_oil, 2),
        "max_hot_spot_c": round(max_hot_spot, 2),
        "final_hot_spot_c": round(hot_spot_arr[-1], 2),
        "f_eqa": round(f_eqa, 4),
        "daily_lol_pct": round(lol_pct, 5),
        "projected_insulation_life_years": round(projected_life_years, 2),
        "series": {
            "t_h": t_arr,
            "load_pu": k_arr,
            "ambient_c": amb_arr,
            "top_oil_c": top_oil_arr,
            "hot_spot_c": hot_spot_arr,
            "faa": faa_arr,
        },
    }


def run_simulation(params: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg: dict[str, float] = {
        "rating_kva": 500.0,
        "r_loss_ratio": 5.0,          # Load loss to no-load loss ratio at rated load
        "dtheta_to_rated_c": 52.0,    # Rated top-oil rise over ambient (K)
        "dtheta_h_rated_c": 23.0,     # Rated hot-spot rise over top-oil (K)
        "n_oil_exp": 0.8,             # ONAN oil exponent
        "m_winding_exp": 0.8,         # ONAN winding exponent
        "tau_to_h": 2.5,              # Top-oil thermal time constant (hours)
        "tau_h_h": 0.12,              # Winding hot-spot time constant (hours)
        "peak_ambient_c": 40.0,       # SA summer peak ambient
        "min_ambient_c": 24.0,
    }
    if params:
        cfg.update(params)

    def sa_summer_ambient(t_h: float) -> float:
        # Diurnal ambient peaking at 15:00 at 40 deg C
        mid = 0.5 * (cfg["peak_ambient_c"] + cfg["min_ambient_c"])
        amp = 0.5 * (cfg["peak_ambient_c"] - cfg["min_ambient_c"])
        return mid + amp * math.sin(2.0 * math.pi * (t_h - 9.0) / 24.0)

    def sa_load_profile(t_h: float) -> float:
        # Base industrial + evening post-loadshedding cold-load pickup surge (1.25 pu)
        base = 0.55
        day_load = 0.35 * math.exp(-0.5 * ((t_h - 12.5) / 3.5) ** 2)
        evening_surge = 0.68 * math.exp(-0.5 * ((t_h - 19.0) / 1.4) ** 2)
        return min(1.25, base + day_load + evening_surge)

    sim = _integrate_thermal(sa_load_profile, sa_summer_ambient, cfg, hours=24.0, dt_h=0.05)

    # Analytical verification 1: F_AA at 110 C == 1.0 exactly
    faa_at_110 = ieee_c57_91_faa(110.0)

    # Analytical verification 2: Constant K=1.0 pu at 30 C converges to 30 + 52 + 23 = 105.0 C
    ss_sim = _integrate_thermal(lambda _: 1.0, lambda _: 30.0, cfg, hours=24.0, dt_h=0.05)
    expected_ss_hs = 30.0 + cfg["dtheta_to_rated_c"] + cfg["dtheta_h_rated_c"]

    checks = {
        "ieee_c57_91_faa_reference_110c_exact": abs(faa_at_110 - 1.0) < 1e-12,
        "steady_state_rated_convergence": abs(ss_sim["final_hot_spot_c"] - expected_ss_hs) < 0.05,
        "top_oil_below_ieee_emergency_110c": sim["max_top_oil_c"] < 110.0,
        "hot_spot_below_ieee_emergency_140c": sim["max_hot_spot_c"] < 140.0,
        "positive_loss_of_life": sim["daily_lol_pct"] > 0.0,
    }

    return {
        "id": "05_transformer_thermal",
        "title": "IEEE C57.91 Transformer Thermal Rise & Loss-of-Life (40C SA Summer)",
        "domain": "High-Voltage & Thermal Asset Management",
        "standard": "IEEE Std C57.91-2011 / SANS 780",
        "summary": (
            f"500 kVA ONAN transformer under 40C SA summer ambient + 1.25 pu evening surge reaches "
            f"{sim['max_top_oil_c']}C top-oil and {sim['max_hot_spot_c']}C hot-spot "
            f"(F_EQA={sim['f_eqa']}, daily LOL={sim['daily_lol_pct']}%, projected life {sim['projected_insulation_life_years']} yr)."
        ),
        "parameters": cfg,
        "equations": [
            "dTheta_TO,U = dTheta_TO,R * ((K^2 * R + 1) / (R + 1))^n,   tau_TO * d(dTheta_TO)/dt = dTheta_TO,U - dTheta_TO",
            "dTheta_H,U = dTheta_H,R * K^(2*m),   Theta_H = Theta_A + dTheta_TO + dTheta_H",
            "F_AA = exp(15000/383 - 15000/(Theta_H + 273)),   %LOL = F_EQA * t * 100 / 180000",
        ],
        "assumptions": [
            "500 kVA ONAN oil-immersed transformer with 65C average winding rise (110C rated hot-spot).",
            "Diurnal SA summer ambient swinging from 24C (03:00) to 40C (15:00).",
            "Post-load-shedding cold-load pickup surge reaching 1.25 pu at 19:00.",
        ],
        "metrics": {
            "max_top_oil_c": sim["max_top_oil_c"],
            "max_hot_spot_c": sim["max_hot_spot_c"],
            "equivalent_aging_f_eqa": sim["f_eqa"],
            "daily_lol_pct": sim["daily_lol_pct"],
            "projected_life_years": sim["projected_insulation_life_years"],
            "faa_at_110c": round(faa_at_110, 6),
        },
        "series": {
            "x_label": "Time of Day (hours)",
            "y_label": "Temperature (deg C)",
            "x": sim["series"]["t_h"],
            "traces": [
                {"name": "Hot-Spot Temp (C)", "y": sim["series"]["hot_spot_c"], "color": "#ef4444"},
                {"name": "Top-Oil Temp (C)", "y": sim["series"]["top_oil_c"], "color": "#f59e0b"},
                {"name": "SA Summer Ambient (C)", "y": sim["series"]["ambient_c"], "color": "#38bdf8"},
            ],
        },
        "verification": {
            "passed": all(checks.values()),
            "checks": checks,
        },
    }


if __name__ == "__main__":
    res = run_simulation()
    print(f"[{res['id']}] PASS={res['verification']['passed']} | {res['summary']}")
