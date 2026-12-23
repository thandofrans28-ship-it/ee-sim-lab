"""07_eskom_tou_peak_shaving.py — Eskom Megaflex Time-of-Use tariff peak-shaving BESS optimiser."""

from __future__ import annotations


def run_simulation() -> dict:
    # Indicative Eskom Megaflex High-Demand Season TOU rates (ZAR/kWh, 2026)
    # Peak: 07-10, 18-20; Standard: 06-07, 10-18, 20-22; Off-peak: 22-06
    rate = []
    for h in range(24):
        if h in (7, 8, 9, 18, 19):
            rate.append(5.85)  # Peak
        elif h in (6, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21):
            rate.append(1.85)  # Standard
        else:
            rate.append(0.95)  # Off-peak

    # Commercial SME 24h load profile (kW)
    load_kw = [
        12, 11, 11, 11, 12, 16,
        28, 45, 52, 48, 42, 40,
        38, 39, 41, 43, 46, 50,
        55, 48, 30, 22, 16, 13,
    ]
    baseline_cost_zar = sum(load_kw[h] * rate[h] for h in range(24))

    # 100 kWh / 30 kW BESS (92% round-trip efficiency): charge off-peak, discharge peak
    cap_kwh = 100.0
    p_max_kw = 30.0
    eta_ch = 0.96
    eta_dis = 0.96
    soc = 20.0  # start at 20% min SOC
    min_soc = 20.0
    max_soc = 95.0

    opt_cost_zar = 0.0
    total_charged = 0.0
    total_discharged = 0.0
    for h in range(24):
        net_grid = load_kw[h]
        if rate[h] <= 1.0 and soc < max_soc:
            ch = min(p_max_kw, (max_soc - soc) / eta_ch)
            soc += ch * eta_ch
            net_grid += ch
            total_charged += ch
        elif rate[h] >= 5.0 and soc > min_soc:
            dis = min(p_max_kw, load_kw[h], (soc - min_soc) * eta_dis)
            soc -= dis / eta_dis
            net_grid -= dis
            total_discharged += dis
        opt_cost_zar += net_grid * rate[h]

    daily_savings_zar = baseline_cost_zar - opt_cost_zar
    annual_savings_zar = daily_savings_zar * 260.0  # weekdays
    return {
        "id": "07_eskom_tou_peak_shaving",
        "title": "Eskom Megaflex Time-of-Use Peak-Shaving BESS Optimiser",
        "baseline_daily_cost_zar": round(baseline_cost_zar, 2),
        "optimised_daily_cost_zar": round(opt_cost_zar, 2),
        "daily_savings_zar": round(daily_savings_zar, 2),
        "annual_weekday_savings_zar": round(annual_savings_zar, 2),
        "energy_charged_kwh": round(total_charged, 2),
        "energy_discharged_kwh": round(total_discharged, 2),
        "validated": daily_savings_zar > 0 and opt_cost_zar < baseline_cost_zar and total_discharged <= total_charged,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_simulation(), indent=2))
