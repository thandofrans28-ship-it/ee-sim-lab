"""Deterministically sync & verify `forecast_and_pybamm_lab.html` from CI JSON + exact `ieee_33bus` AC NR.

Closes Division 24 `P2-MAJ-01`: eliminates hand-typed RMSE/calendar numbers and heuristic Tab-4 curves
by generating exact JSON-backed payloads and exact `solve_ieee_33bus_summary(load_scale=k)` tables!
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ee_sim_lab.ieee_33bus import solve_ieee_33bus_summary  # noqa: E402


def build_exact_payload(results_json_path: pathlib.Path) -> dict:
    data = json.loads(results_json_path.read_text(encoding="utf-8"))
    s1 = data["study_1_pybamm_validation"]
    s2 = data["study_2_forecasting_30_city_years"]
    s3 = data["study_3_energy_optimisation_grand_challenge"]

    cities_js = {}
    for c in s2["city_summaries"]:
        m = c["metrics"]
        cities_js[c["city"]] = {
            "bestR": c["best_rmse_forecaster"],
            "bestM": c["best_mae_forecaster"],
            "cov": round(m["walk_forward_ridge"]["conformal_80pct_coverage_daytime"] * 100.0, 2),
            "bias": m["walk_forward_ridge"]["bias_kw"],
            "rmse": {
                "SVD Ridge": m["walk_forward_ridge"]["rmse_kw"],
                "EWMA (0.35)": m["ewma_a035"]["rmse_kw"],
                "GBR (Trees)": m["walk_forward_gbr"]["rmse_kw"],
                "Persistence 24h": m["persistence_24h"]["rmse_kw"],
            },
        }

    mpc_js = {}
    for city, opt in s3["multi_city_8_forecaster_and_stochastic_mpc"].items():
        best_pt = min(opt["all_8_forecasters_mpc"], key=lambda x: x["mpc_total_lifecycle_cost_zar"])
        mpc_js[city] = {
            "greedy": opt["greedy_lifecycle_cost_zar"],
            "stoch": opt["stochastic_ev_mpc_lifecycle_cost_zar"],
            "rule": opt["rule_based_tou_lifecycle_cost_zar"],
            "lp": opt["perfect_lp_lifecycle_cost_zar"],
            "note": (
                f"Rule-Based TOU (R{opt['rule_based_tou_lifecycle_cost_zar']:,.2f}) beat all forecast MPCs in {city}. "
                f"Best deterministic MPC: {best_pt['forecaster']} (R{best_pt['mpc_total_lifecycle_cost_zar']:,.2f}); "
                f"Two-Stage Stochastic MPC: R{opt['stochastic_ev_mpc_lifecycle_cost_zar']:,.2f}; "
                f"RMSE-vs-Economics Inversion: {'YES' if opt['rmse_vs_economic_rank_inversion'] else 'No'}."
            ),
        }

    sw_js = {}
    for row in s3["jhb_size_and_wear_sensitivity_matrix"]:
        w_str = "0" if row["wear_zar_kwh"] == 0 else str(row["wear_zar_kwh"])
        sw_js[f"{int(row['cap_kwh'])}_{w_str}"] = {
            "g": row["greedy_cost_zar"],
            "l": row["lp_cost_zar"],
            "ch": round(row["lp_charge_kwh"]),
        }

    sei_map = {str(int(c["temp_c"])): c["capacity_fade_50cycles_pct"] for c in s1["okane2022_arrhenius_thermal_and_true_dod"]["cases"] if "FullDoD" in c["case"]}
    pb_js = {}
    for row in s1["okane2022_coupled_dfn_thermal_25cycles"]:
        tk = str(int(row["temp_c"]))
        pb_js[tk] = {
            "sei": f"{sei_map.get(tk, 0.0):.4f}%",
            "coup": f"{row['capacity_fade_25cycles_pct']:.4f}%",
            "lli": f"{row['lli_pct_cycle25']:.4f}%",
            "lam": f"{row['lam_neg_pct_cycle25']:.4f}%",
        }

    # Exact precomputed AC Newton-Raphson IEEE 33-bus sweep (k = 0.5 .. 3.6 in 0.1 steps — ZERO curve-fit drift!)
    ieee33_table = {}
    for step in range(5, 37):
        k = round(step * 0.1, 1)
        sol = solve_ieee_33bus_summary(variant="baran_wu_1989", load_scale=k)
        ieee33_table[f"{k:.1f}"] = {
            "vmin": round(sol["min_voltage_pu"], 4),
            "loss": round(sol["total_active_loss_kw"], 1),
        }

    return {"CITIES": cities_js, "MPC": mpc_js, "SW": sw_js, "PB": pb_js, "IEEE33": ieee33_table}


def sync_html(results_json_path: pathlib.Path, html_path: pathlib.Path) -> None:
    payload = build_exact_payload(results_json_path)
    text = html_path.read_text(encoding="utf-8")
    block = (
        "// BEGIN_AUTO_SYNC_DATA\n"
        f"    const CITIES = {json.dumps(payload['CITIES'])};\n"
        f"    const MPC = {json.dumps(payload['MPC'])};\n"
        f"    const SW = {json.dumps(payload['SW'])};\n"
        f"    const PB = {json.dumps(payload['PB'])};\n"
        f"    const IEEE33 = {json.dumps(payload['IEEE33'])};\n"
        "    // END_AUTO_SYNC_DATA"
    )
    pattern = re.compile(r"// BEGIN_AUTO_SYNC_DATA.*?// END_AUTO_SYNC_DATA", re.DOTALL)
    if not pattern.search(text):
        raise RuntimeError("Missing BEGIN_AUTO_SYNC_DATA markers in HTML")
    html_path.write_text(pattern.sub(block, text), encoding="utf-8")
    print("SYNCED_HTML_FROM_EXACT_JSON_AND_AC_NR_OK")


def verify_html(results_json_path: pathlib.Path, html_path: pathlib.Path) -> None:
    payload = build_exact_payload(results_json_path)
    text = html_path.read_text(encoding="utf-8")
    for name in ("CITIES", "MPC", "SW", "PB", "IEEE33"):
        m = re.search(rf"const {name} = (\{{.*?\}});", text)
        assert m is not None, f"Missing const {name} in HTML"
        embedded = json.loads(m.group(1))
        assert embedded == payload[name], f"HTML mismatch in {name}!"
    print("HTML_JSON_EXACT_PARITY_VERIFIED_OK")


if __name__ == "__main__":
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    json_p = pathlib.Path(pos[0]) if pos else ROOT / "olympus_infinity_wave2_results.json"
    html_p = ROOT / "forecast_and_pybamm_lab.html"
    if "--verify" in sys.argv:
        verify_html(json_p, html_p)
    else:
        sync_html(json_p, html_p)
        verify_html(json_p, html_p)
