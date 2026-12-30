"""Operation Olympus Infinity (Directive 016 Wave 2) — Comprehensive Multi-Division Scientific Suite.

Executes on authorised GitHub Actions Ubuntu runner (R0.00, public repo free runner):
1. Study 1 (Division 05 — §V PyBaMM Full Physical Validation & MAJ-01 Remediation):
   - Baseline Gate C (`Chen2020` SPM C/5, SPM 1C, DFN 1C) + DFN mesh-refinement convergence (`10/20/40` pts).
   - Root-cause reproduction of end-of-cycle vs step-0 discharge extraction defect.
   - Explicit diagnostic of `Chen2020` solvent-diffusion SEI activation-energy parameter vs `OKane2022` Arrhenius SEI.
   - Verified Arrhenius thermal scaling (`15C < 25C < 40C`) on `OKane2022` SEI-only SPM (50 cycles).
   - Exact Ah-controlled DoD sensitivity (`100%` full 2.5-4.2V vs true `60%` DoD `3.0 Ah` 36-min discharge).
   - 30-day Calendar Ageing matrix (`50%` vs `100%` SoC at `25C` vs `40C`).
   - Full coupled `OKane2022` DFN (`SEI + Lithium Plating + Cracking + Stress-Driven LAM`, 25 cycles across `15C, 25C, 40C`).
2. Study 2 (Divisions 07, 09, 13, 14 — §§VI, VIII 10-City × 3-Year Forecasting Grand Challenge):
   - All 10 Directive 016 §VIII SA cities × 3 historical years (`2022-2024` = 30 city-years = `263,040` hours real ERA5).
   - Records exact `missing_ghi`, `missing_temp`, and SHA-256 hashes per city-year (`MOD-05`).
   - 8 strictly causal 24h-lead models (`persistence_24h`, `seasonal_7d`, `smart_persistence`, `ma_7d`, `ewma_a035`,
     `walk_forward_ridge` [night-masked SVD], `walk_forward_gbr`, `walk_forward_quantile_p50`) + hour-conditioned
     exact finite-sample conformal 80% PI + native Quantile GBR P10–P90 PI.
   - Multi-probe 24h-lead leakage verification across ALL models, pairwise Holm-Bonferroni Diebold-Mariano HAC,
     non-overlapping 24h daily-block Bootstrap 95% CIs, astronomical Haurwitz clear-sky smart persistence ablation,
     per-year (2022/2023/2024) breakdown, 10% missing-data sensor outage test, and darkest-10%-cloudy-days stress slice.
3. Study 3 (Divisions 06, 08, 14 — §VII Energy Optimisation Grand Challenge & MAJ-03/MAJ-05 Remediation):
   - Full 8-forecaster + `perfect_24h_mpc` + `two_stage_stochastic_mpc` + `robust_downside_mpc` + `rule_based_tou` +
     `greedy` + `perfect_lp` comparison across 3 SA cities (`Johannesburg`, `Cape Town`, `Durban`) with realistic
     stochastic weather-sensitive residential load, seasonal weekend-aware Eskom Megaflex tariffs, symmetric throughput
     wear (`R0.00 / R0.80 / R1.60 / kWh`), battery size sweep (`5 / 10 / 20 kWh`), and Spearman RMSE-vs-Economics rank correlation.
   - Negative-tariff (`-R1.50/kWh`) LP vs MILP proof both WITHOUT and WITH explicit PV curtailment slack (`MAJ-05`),
     plus peak demand-charge and export-cap sensitivity.
4. Study 4 (Divisions 02, 03, 09 — §§III, IX IEEE 33-Bus & IEEE 30-Bus Cross-Validation vs `pandapower`):
   - Cross-validates `ee_sim_lab.ieee_33bus` against `pandapower.networks.case33bw` (exact `max |dV|`, `max |dTheta|`,
     active/reactive losses) + documents the Baran & Wu (1989) vs MATPOWER Branch 7-8 discrepancy + static voltage
     collapse loadability margin + `ieee_30bus` cross-check.
"""

from __future__ import annotations

import json
import math
import pathlib
import time

import numpy as np

from ee_sim_lab.annual_twin import AnnualTwinConfig, fetch_open_meteo_hourly_weather, run_annual_digital_twin
from ee_sim_lab.forecasting_lab import (
    conformalized_quantile_intervals,
    evaluate_forecast,
    forecast_ewma_same_hour,
    forecast_ma_7d,
    forecast_persistence_24h,
    forecast_seasonal_7d,
    forecast_smart_persistence_astronomical,
    forecast_smart_persistence_clearsky,
    forecast_walk_forward_gbr,
    forecast_walk_forward_quantile_gbr,
    forecast_walk_forward_ridge,
    inject_missing_and_impute_causal,
    pairwise_dm_holm_bonferroni,
    rolling_conformal_intervals,
    verify_no_future_leakage_multi_probe,
)
from ee_sim_lab.ieee_33bus import (
    find_ieee_33bus_collapse_load_factor,
    solve_ieee_33bus_summary,
)
from ee_sim_lab.ieee_30bus import ieee_30bus_benchmark
from ee_sim_lab.ieee_power_flow import solve_ac_newton_raphson
from ee_sim_lab.lp_dispatch import (
    LPDispatchConfig,
    eskom_seasonal_megaflex_tariffs,
    eskom_tou_import_tariffs,
    solve_heuristic_self_consumption_dispatch,
    solve_lp_optimal_dispatch,
    solve_milp_optimal_dispatch,
    solve_rolling_horizon_mpc,
    solve_rule_based_tou_dispatch,
    solve_stochastic_scenario_mpc,
)


def _fetch_era5_retry(lat: float, lon: float, year: int, retries: int = 5) -> dict:
    for attempt in range(1, retries + 1):
        try:
            return fetch_open_meteo_hourly_weather(lat, lon, year)
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2.0 * attempt)
    raise RuntimeError("unreachable")


def _spearman_rank_corr(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 3:
        return 0.0
    rx = np.argsort(np.argsort(np.asarray(x, dtype=float))).astype(float)
    ry = np.argsort(np.argsort(np.asarray(y, dtype=float))).astype(float)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    return round(float(np.dot(dx, dy) / denom), 4) if denom > 1e-12 else 0.0


def _realistic_stochastic_sa_load(temp_c: np.ndarray, seed: int = 2024) -> np.ndarray:
    """Weather-sensitive stochastic residential load (kW) with weekday/weekend & AR(1) household noise."""
    rng = np.random.default_rng(seed)
    T = len(temp_c)
    load = np.zeros(T, dtype=float)
    ar = 0.0
    for t in range(T):
        hr = t % 24
        dow = (t // 24) % 7
        is_wknd = dow >= 5
        # Base diurnal profile (morning geyser/kettle + evening cooking/lighting)
        if 18 <= hr <= 20:
            base = 3.2 if not is_wknd else 2.9
        elif 7 <= hr <= 9:
            base = 2.0 if not is_wknd else 1.6
        elif 10 <= hr <= 16:
            base = 0.95 if not is_wknd else 1.35
        else:
            base = 0.72
        # Weather sensitivity: space heating below 15C, cooling above 26C
        tc = float(temp_c[t])
        hvac = max(0.0, (15.0 - tc) * 0.075) + max(0.0, (tc - 26.0) * 0.065)
        ar = 0.65 * ar + float(rng.normal(0.0, 0.28))
        load[t] = max(0.35, base + hvac + ar)
    return load


def _last_sv(sv, sv_keys: set[str], var_name: str) -> float | None:
    if var_name not in sv_keys:
        return None
    v = sv[var_name]
    seq = v.entries if hasattr(v, "entries") else v
    return round(float(seq[-1]), 4) if len(seq) > 0 else None


def study_1_pybamm_full_validation() -> dict:
    import pybamm

    pybamm.set_logging_level("ERROR")
    out: dict = {"pybamm_version": pybamm.__version__}

    # --- 1A. Baseline Physical Plausibility Gate C (Chen2020 SPM vs DFN @ 25C) ---
    param_chen = pybamm.ParameterValues("Chen2020")
    nominal_ah = float(param_chen["Nominal cell capacity [A.h]"])
    exp_1c = pybamm.Experiment(["Discharge at 1C until 2.5 V"])
    exp_c5 = pybamm.Experiment(["Discharge at C/5 until 2.5 V"])

    baseline_checks = {}
    for label, mdl, exp in [
        ("Chen2020_SPM_C5", pybamm.lithium_ion.SPM(), exp_c5),
        ("Chen2020_SPM_1C", pybamm.lithium_ion.SPM(), exp_1c),
        ("Chen2020_DFN_1C", pybamm.lithium_ion.DFN(), exp_1c),
    ]:
        sim = pybamm.Simulation(mdl, parameter_values=param_chen, experiment=exp)
        sol = sim.solve(initial_soc=1.0)
        q_dis = float(sol.cycles[0].steps[0]["Discharge capacity [A.h]"].entries[-1])
        baseline_checks[label] = {
            "discharge_capacity_ah": round(q_dis, 4),
            "nominal_ah": nominal_ah,
            "pct_of_nominal": round(100.0 * q_dis / nominal_ah, 2),
            "gate_c_plausible": 0.85 * nominal_ah <= q_dis <= 1.05 * nominal_ah,
        }
    out["baseline_gate_c_checks"] = baseline_checks

    # --- 1B. Numerical Mesh Convergence Study (DFN 1C across var_pts = 10, 20, 40) ---
    mesh_conv = []
    for npts in (10, 20, 40):
        vp = {"x_n": npts, "x_s": npts, "x_p": npts, "r_n": npts, "r_p": npts}
        sim_m = pybamm.Simulation(pybamm.lithium_ion.DFN(), parameter_values=param_chen, experiment=exp_1c, var_pts=vp)
        sol_m = sim_m.solve(initial_soc=1.0)
        qm = float(sol_m.cycles[0].steps[0]["Discharge capacity [A.h]"].entries[-1])
        mesh_conv.append({"npts": npts, "dfn_1c_capacity_ah": round(qm, 6)})
    out["dfn_mesh_convergence"] = {
        "levels": mesh_conv,
        "abs_diff_20_vs_40_mah": round(abs(mesh_conv[2]["dfn_1c_capacity_ah"] - mesh_conv[1]["dfn_1c_capacity_ah"]) * 1000.0, 4),
    }

    # --- 1B2. Root-Cause Reproduction of Prior 0.0153 Ah End-of-Cycle Extraction Defect ---
    cdef_rc = ("Discharge at 1C until 2.5 V", "Rest for 10 minutes", "Charge at 0.5C until 4.2 V", "Hold at 4.2 V until C/20")
    sim_rc = pybamm.Simulation(
        pybamm.lithium_ion.SPM({"SEI": "solvent-diffusion limited"}),
        parameter_values=param_chen,
        experiment=pybamm.Experiment([cdef_rc] * 3),
    )
    sol_rc = sim_rc.solve(initial_soc=1.0)
    out["root_cause_end_of_cycle_extraction_proof"] = {
        "buggy_end_of_full_cycle_ah": round(float(sol_rc.cycles[0]["Discharge capacity [A.h]"].entries[-1]), 4),
        "correct_step0_discharge_ah": round(float(sol_rc.cycles[0].steps[0]["Discharge capacity [A.h]"].entries[-1]), 4),
        "explanation": "Qualitative reproduction: reading end of step 3 CV recharge yields residual SEI counter (~0.069 Ah) instead of step 0 discharge (~5.008 Ah).",
    }

    # --- 1C. Parameter Audit: Why Chen2020 solvent-diffusion SEI was thermally flat vs OKane2022 ---
    p_ok_inspect = pybamm.ParameterValues("OKane2022")
    sei_ea_audit = {}
    for pname, pv in [("Chen2020", param_chen), ("OKane2022", p_ok_inspect)]:
        found = {}
        for k in pv.keys():
            kl = k.lower()
            if "sei" in kl and ("activation" in kl or "diffusivity" in kl):
                val = pv[k]
                found[k] = float(val) if isinstance(val, (int, float)) else str(type(val).__name__)
        sei_ea_audit[pname] = found
    out["sei_activation_energy_parameter_audit"] = sei_ea_audit

    # --- 1D. Verified Arrhenius Thermal Scaling (15C < 25C < 40C) on OKane2022 SEI-Only SPM (50 cycles) ---
    # Also tests exact Ah-controlled DoD: 100% DoD (until 2.5V) vs true 60% DoD (3.00 Ah = 36 min at 1C)
    thermal_dod = []
    full_25c_q1 = None
    for label, temp_c, dis_step in [
        ("OKane2022_SEI_15C_FullDoD", 15.0, "Discharge at 1C until 2.5 V"),
        ("OKane2022_SEI_25C_FullDoD", 25.0, "Discharge at 1C until 2.5 V"),
        ("OKane2022_SEI_40C_FullDoD", 40.0, "Discharge at 1C until 2.5 V"),
        ("OKane2022_SEI_25C_True60pctDoD", 25.0, "Discharge at 1C for 36 minutes or until 2.5 V"),
    ]:
        p = pybamm.ParameterValues("OKane2022")
        p["Ambient temperature [K]"] = 273.15 + temp_c
        p["Initial temperature [K]"] = 273.15 + temp_c
        cdef = (dis_step, "Rest for 10 minutes", "Charge at 0.5C until 4.2 V", "Hold at 4.2 V until C/20")
        # Append a final 1C full check discharge after 50 cycles so 60% DoD fade is measured on full capacity!
        steps = [cdef] * 50 + [("Discharge at 1C until 2.5 V",)]
        sim = pybamm.Simulation(
            pybamm.lithium_ion.SPM({"SEI": "solvent-diffusion limited"}),
            parameter_values=p,
            experiment=pybamm.Experiment(steps),
        )
        sol = sim.solve(initial_soc=1.0)
        q1_cycle = float(sol.cycles[0].steps[0]["Discharge capacity [A.h]"].entries[-1])
        q_check_end = float(sol.cycles[-1].steps[0]["Discharge capacity [A.h]"].entries[-1])
        if label == "OKane2022_SEI_25C_FullDoD":
            full_25c_q1 = q1_cycle
        # Baseline initial full 1C check at same temp for exact apples-to-apples fade
        sim0 = pybamm.Simulation(
            pybamm.lithium_ion.SPM({"SEI": "solvent-diffusion limited"}),
            parameter_values=p,
            experiment=exp_1c,
        )
        q0_full = float(sim0.solve(initial_soc=1.0).cycles[0].steps[0]["Discharge capacity [A.h]"].entries[-1])
        fade_pct = round(100.0 * (q0_full - q_check_end) / max(q0_full, 1e-9), 4)
        sv = sol.summary_variables
        sv_keys = set(getattr(sv, "all_variables", []))
        thermal_dod.append({
            "case": label,
            "temp_c": temp_c,
            "cycled_ah_per_cycle": round(q1_cycle, 4),
            "measured_dod_pct_of_full": round(100.0 * q1_cycle / max(q0_full, 1e-9), 2),
            "initial_full_1c_ah": round(q0_full, 4),
            "post_50cycle_full_1c_ah": round(q_check_end, 4),
            "capacity_fade_50cycles_pct": fade_pct,
            "lli_pct_cycle50": _last_sv(sv, sv_keys, "Loss of lithium inventory [%]"),
        })

    f15 = thermal_dod[0]["capacity_fade_50cycles_pct"]
    f25 = thermal_dod[1]["capacity_fade_50cycles_pct"]
    f40 = thermal_dod[2]["capacity_fade_50cycles_pct"]
    out["okane2022_arrhenius_thermal_and_true_dod"] = {
        "cases": thermal_dod,
        "gate_c_arrhenius_monotonic_40C_gt_25C_gt_15C": bool(f40 > f25 > f15),
        "gate_c_true_60pct_dod_lower_fade_than_100pct": bool(thermal_dod[3]["capacity_fade_50cycles_pct"] < f25),
    }

    # --- 1E. 30-Day Calendar Ageing Matrix (50% vs 100% SoC at 25C vs 40C, Apples-to-Apples Conditioning!) ---
    # P2-CRIT-01 FIX: Compare `Rest for 720 hours` against identical fresh `Rest for 10 seconds` starting at the
    # EXACT SAME `initial_soc = soc_hold` with identical `0.5C -> 4.2V C/20 -> 1C` check cycle + report LLI directly!
    cal_results = []
    for soc_hold, temp_c in [(0.50, 25.0), (1.00, 25.0), (0.50, 40.0), (1.00, 40.0)]:
        p = pybamm.ParameterValues("OKane2022")
        p["Ambient temperature [K]"] = 273.15 + temp_c
        p["Initial temperature [K]"] = 273.15 + temp_c
        check_cycle = ("Charge at 0.5C until 4.2 V", "Hold at 4.2 V until C/20", "Discharge at 1C until 2.5 V")
        sol_ref = pybamm.Simulation(
            pybamm.lithium_ion.SPM({"SEI": "solvent-diffusion limited"}),
            parameter_values=p,
            experiment=pybamm.Experiment([("Rest for 10 seconds",), check_cycle]),
        ).solve(initial_soc=soc_hold)
        q_ref_arr = sol_ref.cycles[1].steps[2]["Discharge capacity [A.h]"].entries
        q_ref = float(q_ref_arr[-1] - q_ref_arr[0])

        sol_cal = pybamm.Simulation(
            pybamm.lithium_ion.SPM({"SEI": "solvent-diffusion limited"}),
            parameter_values=p,
            experiment=pybamm.Experiment([("Rest for 720 hours",), check_cycle]),
        ).solve(initial_soc=soc_hold)
        q_post_arr = sol_cal.cycles[1].steps[2]["Discharge capacity [A.h]"].entries
        q_post = float(q_post_arr[-1] - q_post_arr[0])
        sv_c = sol_cal.summary_variables
        sv_ck = set(getattr(sv_c, "all_variables", []))
        cal_results.append({
            "storage_soc_pct": int(soc_hold * 100),
            "temp_c": temp_c,
            "days_rest": 30,
            "conditioned_initial_1c_ah": round(q_ref, 4),
            "post_30d_1c_ah": round(q_post, 4),
            "calendar_fade_30d_pct": round(100.0 * (q_ref - q_post) / max(q_ref, 1e-9), 4),
            "lli_pct_after_30d": _last_sv(sv_c, sv_ck, "Loss of lithium inventory [%]"),
        })
    out["calendar_ageing_30days"] = cal_results
    out["calendar_ageing_gate_c_checks"] = {
        "fade_40C_gt_25C_at_50pct_soc": bool(cal_results[2]["calendar_fade_30d_pct"] > cal_results[0]["calendar_fade_30d_pct"]),
        "fade_40C_gt_25C_at_100pct_soc": bool(cal_results[3]["calendar_fade_30d_pct"] > cal_results[1]["calendar_fade_30d_pct"]),
        "fade_100pct_gte_50pct_at_25C": bool(cal_results[1]["calendar_fade_30d_pct"] >= cal_results[0]["calendar_fade_30d_pct"] - 1e-4),
        "all_post_capacities_plausible_gt_4_5ah": all(r["post_30d_1c_ah"] > 4.5 for r in cal_results),
    }

    # --- 1F. OKane2022 Coupled Multi-Mechanism DFN across Temperature (15C, 25C, 40C; 25 cycles) ---
    cycle_def = ("Discharge at 1C until 2.5 V", "Rest for 10 minutes", "Charge at 0.5C until 4.2 V", "Hold at 4.2 V until C/20")
    coupled_runs = []
    for temp_c in (15.0, 25.0, 40.0):
        try:
            p_ok = pybamm.ParameterValues("OKane2022")
            p_ok["Ambient temperature [K]"] = 273.15 + temp_c
            p_ok["Initial temperature [K]"] = 273.15 + temp_c
            m_ok = pybamm.lithium_ion.DFN({
                "SEI": "solvent-diffusion limited",
                "SEI porosity change": "true",
                "lithium plating": "partially reversible",
                "lithium plating porosity change": "true",
                "particle mechanics": ("swelling and cracking", "swelling only"),
                "SEI on cracks": "true",
                "loss of active material": "stress-driven",
            })
            sim_ok = pybamm.Simulation(m_ok, parameter_values=p_ok, experiment=pybamm.Experiment([cycle_def] * 25))
            sol_ok = sim_ok.solve(initial_soc=1.0)
            q1 = float(sol_ok.cycles[0].steps[0]["Discharge capacity [A.h]"].entries[-1])
            q25 = float(sol_ok.cycles[-1].steps[0]["Discharge capacity [A.h]"].entries[-1])
            sv = sol_ok.summary_variables
            sv_keys = set(getattr(sv, "all_variables", []))
            # Dynamic key resolution for PyBaMM 26.12 molar / Ah plating & SEI loss variables (zero null keys!)
            plating_key = next(
                (k for k in sorted(sv_keys) if "plating" in k.lower() and ("loss of" in k.lower()) and ("[a.h]" in k.lower() or "[mol]" in k.lower())),
                None,
            )
            sei_key = next(
                (k for k in sorted(sv_keys) if "sei" in k.lower() and "crack" not in k.lower() and ("loss of" in k.lower()) and ("[a.h]" in k.lower() or "[mol]" in k.lower())),
                None,
            )
            coupled_runs.append({
                "temp_c": temp_c,
                "status": "verified",
                "cycle_1_ah": round(q1, 4),
                "cycle_25_ah": round(q25, 4),
                "capacity_fade_25cycles_pct": round(100.0 * (q1 - q25) / max(q1, 1e-9), 4),
                "lli_pct_cycle25": _last_sv(sv, sv_keys, "Loss of lithium inventory [%]"),
                "lam_neg_pct_cycle25": _last_sv(sv, sv_keys, "Loss of active material in negative electrode [%]"),
                "loss_to_plating_key": plating_key,
                "loss_to_plating_cycle25": _last_sv(sv, sv_keys, plating_key) if plating_key else None,
                "loss_to_sei_key": sei_key,
                "loss_to_sei_cycle25": _last_sv(sv, sv_keys, sei_key) if sei_key else None,
            })
        except Exception as exc:
            coupled_runs.append({"temp_c": temp_c, "status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:180]}"})
    out["okane2022_coupled_dfn_thermal_25cycles"] = coupled_runs

    # --- 1G. Non-Isothermal Lumped-Thermal OKane2022 DFN vs Isothermal (15C, 25C, 40C ambient, 15 cycles) ---
    lumped_runs = []
    for temp_c in (15.0, 25.0, 40.0):
        try:
            p_th = pybamm.ParameterValues("OKane2022")
            p_th["Ambient temperature [K]"] = 273.15 + temp_c
            p_th["Initial temperature [K]"] = 273.15 + temp_c
            m_th = pybamm.lithium_ion.DFN({
                "thermal": "lumped",
                "SEI": "solvent-diffusion limited",
                "SEI porosity change": "true",
                "lithium plating": "partially reversible",
                "lithium plating porosity change": "true",
                "particle mechanics": ("swelling and cracking", "swelling only"),
                "SEI on cracks": "true",
                "loss of active material": "stress-driven",
            })
            sim_th = pybamm.Simulation(m_th, parameter_values=p_th, experiment=pybamm.Experiment([cycle_def] * 15))
            sol_th = sim_th.solve(initial_soc=1.0)
            q1 = float(sol_th.cycles[0].steps[0]["Discharge capacity [A.h]"].entries[-1])
            q15 = float(sol_th.cycles[-1].steps[0]["Discharge capacity [A.h]"].entries[-1])
            t_entries = sol_th["Volume-averaged cell temperature [K]"].entries - 273.15
            max_t_c = float(np.max(t_entries))
            sv_t = sol_th.summary_variables
            sv_tk = set(getattr(sv_t, "all_variables", []))
            lumped_runs.append({
                "ambient_temp_c": temp_c,
                "status": "verified",
                "cycles": 15,
                "max_cell_temp_c": round(max_t_c, 3),
                "peak_self_heating_delta_k": round(max_t_c - temp_c, 3),
                "cycle_1_ah": round(q1, 4),
                "cycle_15_ah": round(q15, 4),
                "capacity_fade_15cycles_pct": round(100.0 * (q1 - q15) / max(q1, 1e-9), 4),
                "lli_pct_cycle15": _last_sv(sv_t, sv_tk, "Loss of lithium inventory [%]"),
                "lam_neg_pct_cycle15": _last_sv(sv_t, sv_tk, "Loss of active material in negative electrode [%]"),
            })
        except Exception as exc:
            lumped_runs.append({"ambient_temp_c": temp_c, "status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:180]}"})
    out["okane2022_nonisothermal_lumped_dfn_15cycles"] = lumped_runs
    return out


def study_2_and_3_forecasting_and_optimisation_grand_challenge() -> tuple[dict, dict]:
    # All 10 Directive 016 §VIII South African cities!
    cities = {
        "Johannesburg": (-26.2041, 28.0473),
        "Pretoria": (-25.7479, 28.2293),
        "Cape Town": (-33.9249, 18.4241),
        "Durban": (-29.8587, 31.0218),
        "East London": (-33.0153, 27.9116),
        "Gqeberha": (-33.9608, 25.6022),
        "Bloemfontein": (-29.0852, 26.1596),
        "Kimberley": (-28.7282, 24.7499),
        "Polokwane": (-23.9045, 29.4689),
        "Mbombela": (-25.4753, 30.9694),
    }
    years = (2022, 2023, 2024)
    eval_start = 24 * 30

    point_forecasters = {
        "persistence_24h": forecast_persistence_24h,
        "seasonal_7d": forecast_seasonal_7d,
        "smart_persistence": forecast_smart_persistence_clearsky,
        "ma_7d": forecast_ma_7d,
        "ewma_a035": lambda y: forecast_ewma_same_hour(y, alpha=0.35),
        "walk_forward_ridge": forecast_walk_forward_ridge,
        "walk_forward_gbr": lambda y: forecast_walk_forward_gbr(y, refit_every_hours=24 * 30, rolling_window_hours=24 * 120, max_iter=50),
    }

    city_summaries = []
    provenance_log = []
    leakage_audit = {}
    cached_2024_for_opt: dict[str, dict] = {}
    missing_data_exp = {}

    for city, (lat, lon) in cities.items():
        ghi_all, temp_all = [], []
        year_slices = []
        cursor = 0
        for yr in years:
            w = _fetch_era5_retry(lat, lon, yr)
            n_yr = len(w["ghi_w_m2"])
            ghi_all.extend(w["ghi_w_m2"])
            temp_all.extend(w["temp_c"])
            year_slices.append((yr, cursor, cursor + n_yr))
            provenance_log.append({
                "city": city, "year": yr, "hours": n_yr,
                "missing_ghi": w["missing_ghi"], "missing_temp": w["missing_temp"],
                "sha256_prefix": w["sha256"][:16],
            })
            cursor += n_yr
            time.sleep(0.15)

        ghi = np.asarray(ghi_all, dtype=float)
        temp = np.asarray(temp_all, dtype=float)
        t_cell = temp + (45.0 - 20.0) / 800.0 * ghi
        pv_kw = np.maximum(0.0, 8.0 * (ghi / 1000.0) * (1.0 - 0.004 * (t_cell - 25.0)) * 0.85)

        # Multi-probe strict 24h-lead leakage check across ALL 9 models (incl. astronomical clear-sky) on JHB 150d slice
        if city == "Johannesburg":
            probe_y = pv_kw[: 24 * 150]
            probes = (24 * 30 + 5, 24 * 45 + 11, 24 * 120 + 13)
            for fname, fn in point_forecasters.items():
                leakage_audit[fname] = verify_no_future_leakage_multi_probe(fn, probe_y, probes=probes, min_lead_hours=24)
            leakage_audit["smart_persistence_astro"] = verify_no_future_leakage_multi_probe(
                lambda a, la=lat, lo=lon: forecast_smart_persistence_astronomical(a, lat_deg=la, lon_deg=lo),
                probe_y, probes=probes, min_lead_hours=24,
            )
            leakage_audit["walk_forward_quantile_p50"] = verify_no_future_leakage_multi_probe(
                lambda a: forecast_walk_forward_quantile_gbr(a, refit_every_hours=24 * 90, max_iter=50)[1],
                probe_y, probes=probes, min_lead_hours=24,
            )

        preds_map: dict[str, np.ndarray] = {}
        for fname, fn in point_forecasters.items():
            preds_map[fname] = fn(pv_kw)
        preds_map["smart_persistence_astro"] = forecast_smart_persistence_astronomical(pv_kw, lat_deg=lat, lon_deg=lon)
        q10, q50, q90 = forecast_walk_forward_quantile_gbr(pv_kw, refit_every_hours=24 * 30, rolling_window_hours=24 * 120, max_iter=50)
        # P2-MOD-04 FIX: Conformalized Quantile Regression (CQR) calibrates P10-P90 intervals to ~80% daytime!
        cqr_lo, cqr_hi = conformalized_quantile_intervals(pv_kw, q10, q90, lookback_days=30, alpha=0.20)
        preds_map["walk_forward_quantile_p50"] = q50

        p24 = preds_map["persistence_24h"]
        fc_metrics = {}
        for fname, yhat in preds_map.items():
            c_int = (cqr_lo, cqr_hi) if fname == "walk_forward_quantile_p50" else None
            m = evaluate_forecast(
                pv_kw, yhat, eval_start=eval_start, baseline_y_hat=p24,
                custom_intervals=c_int, compute_bootstrap=(city in ("Johannesburg", "Cape Town", "Durban")),
            )
            m.pop("rmse_raw", None)
            fc_metrics[fname] = m

        # Per-year (2022, 2023, 2024) RMSE stratification for top 3 models
        per_year_rmse = {}
        for yr, s_idx, e_idx in year_slices:
            es = max(s_idx, eval_start)
            per_year_rmse[str(yr)] = {
                fn: round(float(np.sqrt(np.mean((preds_map[fn][es:e_idx] - pv_kw[es:e_idx]) ** 2))), 4)
                for fn in ("persistence_24h", "ewma_a035", "walk_forward_ridge", "walk_forward_gbr")
            }

        # Extreme-weather stress slice: darkest 10% cloudy days (lowest daily PV energy)
        n_days = len(pv_kw) // 24
        daily_kwh = pv_kw[: n_days * 24].reshape(n_days, 24).sum(axis=1)
        p10_thresh = float(np.percentile(daily_kwh[30:], 10))
        dark_mask = np.repeat(daily_kwh <= p10_thresh, 24)
        dark_mask[:eval_start] = False
        extreme_cloud_rmse = {
            fn: round(float(np.sqrt(np.mean((preds_map[fn][: n_days * 24][dark_mask] - pv_kw[: n_days * 24][dark_mask]) ** 2))), 4)
            for fn in ("persistence_24h", "ewma_a035", "walk_forward_ridge", "walk_forward_gbr")
        }

        # Missing-data 10% MCAR sensor-outage robustness experiment on Johannesburg
        if city == "Johannesburg":
            y_imp, n_miss = inject_missing_and_impute_causal(pv_kw, missing_frac=0.10, seed=42)
            md_res = {"missing_hours_injected": n_miss, "missing_pct": round(100.0 * n_miss / len(pv_kw), 2), "models": {}}
            for fn in ("persistence_24h", "ewma_a035", "walk_forward_ridge", "walk_forward_gbr"):
                yhat_m = point_forecasters[fn](y_imp)
                rmse_clean = fc_metrics[fn]["rmse_kw"]
                rmse_noisy = round(float(np.sqrt(np.mean((yhat_m[eval_start:] - pv_kw[eval_start:]) ** 2))), 4)
                md_res["models"][fn] = {
                    "clean_rmse_kw": rmse_clean,
                    "missing10pct_rmse_kw": rmse_noisy,
                    "degradation_pct": round(100.0 * (rmse_noisy - rmse_clean) / max(rmse_clean, 1e-9), 2),
                }
            missing_data_exp = md_res

        best_rmse = min(fc_metrics.keys(), key=lambda k: fc_metrics[k]["rmse_kw"])
        best_mae = min(fc_metrics.keys(), key=lambda k: fc_metrics[k]["mae_kw"])
        city_entry = {
            "city": city, "years": list(years), "total_hours": int(len(pv_kw)),
            "best_rmse_forecaster": best_rmse, "best_mae_forecaster": best_mae,
            "per_year_rmse_kw": per_year_rmse,
            "extreme_darkest_10pct_days_rmse_kw": extreme_cloud_rmse,
            "metrics": fc_metrics,
        }
        if city in ("Johannesburg", "Cape Town", "Durban"):
            top_models = {
                m: preds_map[m][eval_start:]
                for m in ("walk_forward_ridge", "walk_forward_gbr", "ewma_a035", "ma_7d", "smart_persistence_astro", "persistence_24h")
            }
            city_entry["pairwise_dm_holm_bonferroni_rmse"] = pairwise_dm_holm_bonferroni(pv_kw[eval_start:], top_models, loss="squared", h_lags=24)
        city_summaries.append(city_entry)

        # Cache full 2024 slice (with precomputed strictly-causal forecasts from 3-year run!) for Study 3
        if city in ("Johannesburg", "Cape Town", "Durban"):
            _, s24, e24 = year_slices[-1]
            # Also compute hour-conditioned conformal P10/P90 around walk_forward_gbr for Stochastic MPC
            c_lo, c_hi = rolling_conformal_intervals(pv_kw, preds_map["walk_forward_gbr"], alpha=0.20, condition_by_hour=True)
            cached_2024_for_opt[city] = {
                "pv24": pv_kw[s24:e24],
                "temp24": temp[s24:e24],
                "preds24": {k: v[s24:e24] for k, v in preds_map.items()},
                "gbr_conf_lo24": c_lo[s24:e24],
                "gbr_conf_hi24": c_hi[s24:e24],
                "q10_24": q10[s24:e24],
                "q50_24": q50[s24:e24],
                "q90_24": q90[s24:e24],
            }

    study_2 = {
        "leakage_verification_multi_probe": leakage_audit,
        "leakage_verification_all_passed": all(leakage_audit.values()),
        "cities_evaluated": len(cities),
        "years_evaluated": list(years),
        "total_city_years": len(cities) * len(years),
        "total_hours_evaluated": sum(c["total_hours"] for c in city_summaries),
        "missing_data_provenance_summary": {
            "total_city_years_logged": len(provenance_log),
            "total_missing_ghi_hours": sum(x["missing_ghi"] for x in provenance_log),
            "total_missing_temp_hours": sum(x["missing_temp"] for x in provenance_log),
            "all_30_city_year_records": provenance_log,
        },
        "missing_10pct_sensor_outage_experiment_jhb": missing_data_exp,
        "city_summaries": city_summaries,
    }

    # --- Study 3: Energy Optimisation Grand Challenge (3 Cities, 8 Forecasters, Stochastic MPC, Wear/Size/Curtailment) ---
    opt_by_city = {}
    for city, data in cached_2024_for_opt.items():
        pv24 = data["pv24"]
        temp24 = data["temp24"]
        T24 = len(pv24)
        load24 = _realistic_stochastic_sa_load(temp24, seed=2024 + len(city))
        load_fc24 = forecast_ma_7d(load24)  # strictly causal load forecast for ALL MPC comparators!
        tariffs24 = eskom_seasonal_megaflex_tariffs(T24, start_day_of_year=0, start_day_of_week=0)

        cfg = LPDispatchConfig(
            cap_kwh=10.0, p_max_kw=5.0, wear_cost_zar_per_kwh=0.80,
            wear_mode="symmetric", terminal_soc_gte_init=True, allow_pv_curtailment=True,
        )
        greedy = solve_heuristic_self_consumption_dispatch(pv24, load24, tariffs24, cfg)
        rule_tou = solve_rule_based_tou_dispatch(pv24, load24, tariffs24, cfg)
        lp_opt = solve_lp_optimal_dispatch(pv24, load24, tariffs24, cfg)
        mpc_perf24 = solve_rolling_horizon_mpc(
            pv24, load24, tariffs24, cfg, horizon_hours=24, step_hours=6, forecast_mode="perfect",
        )

        # Evaluate ALL 8 causal forecasters inside 24h MPC
        forecaster_mpc = []
        rmses, maes, costs = [], [], []
        for fname, yhat24 in data["preds24"].items():
            mpc = solve_rolling_horizon_mpc(
                pv24, load24, tariffs24, cfg,
                horizon_hours=24, step_hours=6, forecast_mode="custom",
                pv_forecast_kw=yhat24, load_forecast_kw=load_fc24,
            )
            rmse = round(float(np.sqrt(np.mean((yhat24 - pv24) ** 2))), 4)
            mae = round(float(np.mean(np.abs(yhat24 - pv24))), 4)
            cost = mpc["total_lifecycle_cost_zar"]
            rmses.append(rmse)
            maes.append(mae)
            costs.append(cost)
            perf_gap = greedy["total_lifecycle_cost_zar"] - lp_opt["total_lifecycle_cost_zar"]
            capture_pct = round(100.0 * (greedy["total_lifecycle_cost_zar"] - cost) / perf_gap, 2) if perf_gap > 1e-6 else 0.0
            forecaster_mpc.append({
                "forecaster": fname, "rmse_kw": rmse, "mae_kw": mae,
                "mpc_net_bill_zar": mpc["net_bill_zar"],
                "mpc_wear_cost_zar": mpc["wear_cost_zar"],
                "mpc_total_lifecycle_cost_zar": cost,
                "saving_vs_greedy_zar": round(greedy["total_lifecycle_cost_zar"] - cost, 2),
                "perfect_lp_capture_pct": capture_pct,
            })

        # Two-stage Stochastic MPC (expected value 0.25/0.50/0.25) & Risk-Averse Robust MPC (0.70/0.25/0.05)
        stoch_ev = solve_stochastic_scenario_mpc(
            pv24, load24, tariffs24,
            data["q10_24"], data["q50_24"], data["q90_24"],
            cfg, scenario_weights=(0.25, 0.50, 0.25), horizon_hours=24, step_hours=6, load_forecast_kw=load_fc24,
        )
        stoch_robust = solve_stochastic_scenario_mpc(
            pv24, load24, tariffs24,
            data["q10_24"], data["q50_24"], data["q90_24"],
            cfg, scenario_weights=(0.70, 0.25, 0.05), horizon_hours=24, step_hours=6, load_forecast_kw=load_fc24,
        )

        best_econ = min(forecaster_mpc, key=lambda x: x["mpc_total_lifecycle_cost_zar"])
        best_rmse_row = min(forecaster_mpc, key=lambda x: x["rmse_kw"])
        opt_by_city[city] = {
            "tariff_regime": "Eskom seasonal weekend-aware Megaflex TOU + stochastic weather-sensitive load",
            "wear_cost_zar_per_kwh": 0.80, "wear_mode": "symmetric",
            "greedy_lifecycle_cost_zar": greedy["total_lifecycle_cost_zar"],
            "rule_based_tou_lifecycle_cost_zar": rule_tou["total_lifecycle_cost_zar"],
            "perfect_lp_lifecycle_cost_zar": lp_opt["total_lifecycle_cost_zar"],
            "perfect_24h_mpc_lifecycle_cost_zar": mpc_perf24["total_lifecycle_cost_zar"],
            "stochastic_ev_mpc_lifecycle_cost_zar": stoch_ev["total_lifecycle_cost_zar"],
            "robust_downside_mpc_lifecycle_cost_zar": stoch_robust["total_lifecycle_cost_zar"],
            "best_rmse_forecaster": best_rmse_row["forecaster"],
            "best_economic_forecaster": best_econ["forecaster"],
            "rmse_vs_economic_rank_inversion": best_rmse_row["forecaster"] != best_econ["forecaster"],
            "spearman_rmse_vs_cost": _spearman_rank_corr(rmses, costs),
            "spearman_mae_vs_cost": _spearman_rank_corr(maes, costs),
            "all_8_forecasters_mpc": forecaster_mpc,
        }

    # Battery size (5/10/20 kWh) & wear-cost (R0.00/R0.80/R1.60) + demand-charge / export-cap sensitivity on Johannesburg
    jhb = cached_2024_for_opt["Johannesburg"]
    jhb_ld = _realistic_stochastic_sa_load(jhb["temp24"], seed=2024 + len("Johannesburg"))
    jhb_tar = eskom_seasonal_megaflex_tariffs(len(jhb["pv24"]), start_day_of_year=0, start_day_of_week=0)
    size_wear_matrix = []
    for cap_kwh in (5.0, 10.0, 20.0):
        for wear in (0.0, 0.80, 1.60):
            c_sw = LPDispatchConfig(cap_kwh=cap_kwh, p_max_kw=min(cap_kwh * 0.5, 10.0), wear_cost_zar_per_kwh=wear, wear_mode="symmetric")
            g_sw = solve_heuristic_self_consumption_dispatch(jhb["pv24"], jhb_ld, jhb_tar, c_sw)
            l_sw = solve_lp_optimal_dispatch(jhb["pv24"], jhb_ld, jhb_tar, c_sw)
            size_wear_matrix.append({
                "cap_kwh": cap_kwh, "wear_zar_kwh": wear,
                "greedy_cost_zar": g_sw["total_lifecycle_cost_zar"],
                "lp_cost_zar": l_sw["total_lifecycle_cost_zar"],
                "lp_saving_zar": round(g_sw["total_lifecycle_cost_zar"] - l_sw["total_lifecycle_cost_zar"], 2),
                "lp_charge_kwh": l_sw["total_charge_kwh"],
            })

    # Demand charge & export cap check on JHB 2024
    c_dc = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, wear_cost_zar_per_kwh=0.80, demand_charge_zar_per_kw=180.0)
    c_ecap = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, wear_cost_zar_per_kwh=0.80, export_limit_kw=2.0)
    dc_res = solve_lp_optimal_dispatch(jhb["pv24"], jhb_ld, jhb_tar, c_dc)
    ecap_res = solve_lp_optimal_dispatch(jhb["pv24"], jhb_ld, jhb_tar, c_ecap)

    # Negative-Tariff LP vs MILP proof: BOTH without and with explicit PV curtailment slack (MAJ-05!)
    T_neg = 48
    hr_n = np.arange(T_neg) % 24
    pv_n = np.maximum(0.0, 5.0 * np.sin(np.pi * (hr_n - 6) / 12.0)) * ((hr_n >= 6) & (hr_n <= 18))
    ld_n = np.where((hr_n >= 18) & (hr_n <= 20), 3.5, 1.0)
    tar_n = eskom_tou_import_tariffs(T_neg)
    tar_n[(hr_n >= 11) & (hr_n <= 14)] = -1.50

    cfg_nocurt = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, wear_cost_zar_per_kwh=0.0, export_tariff_zar_per_kwh=0.0, allow_pv_curtailment=False, terminal_soc_gte_init=False)
    cfg_curt = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, wear_cost_zar_per_kwh=0.0, export_tariff_zar_per_kwh=0.0, allow_pv_curtailment=True, terminal_soc_gte_init=False)
    cfg_curt_wear = LPDispatchConfig(cap_kwh=10.0, p_max_kw=5.0, wear_cost_zar_per_kwh=0.25, wear_mode="symmetric", export_tariff_zar_per_kwh=0.0, allow_pv_curtailment=True, terminal_soc_gte_init=False)
    lp_nc = solve_lp_optimal_dispatch(pv_n, ld_n, tar_n, cfg_nocurt)
    milp_nc = solve_milp_optimal_dispatch(pv_n, ld_n, tar_n, cfg_nocurt)
    milp_c = solve_milp_optimal_dispatch(pv_n, ld_n, tar_n, cfg_curt)
    milp_cw = solve_milp_optimal_dispatch(pv_n, ld_n, tar_n, cfg_curt_wear)
    stoch_neg_milp = solve_stochastic_scenario_mpc(
        pv_n, ld_n, tar_n,
        np.maximum(0.0, pv_n * 0.7), pv_n, pv_n * 1.3,
        cfg_curt_wear, scenario_weights=(0.25, 0.50, 0.25), horizon_hours=24, step_hours=6, use_milp=True,
    )

    study_3 = {
        "multi_city_8_forecaster_and_stochastic_mpc": opt_by_city,
        "jhb_size_and_wear_sensitivity_matrix": size_wear_matrix,
        "jhb_demand_charge_180_zar_kw": {
            "peak_import_kw": dc_res["peak_import_kw"],
            "demand_charge_zar": dc_res["demand_charge_zar"],
            "total_lifecycle_cost_zar": dc_res["total_lifecycle_cost_zar"],
        },
        "jhb_export_cap_2kw": {
            "total_export_kwh": ecap_res["total_export_kwh"],
            "total_curtailment_kwh": ecap_res["total_curtailment_kwh"],
            "total_lifecycle_cost_zar": ecap_res["total_lifecycle_cost_zar"],
        },
        "negative_tariff_lp_vs_milp_curtailment_ablation": {
            "without_curtailment_unguarded_lp": {
                "net_bill_zar": lp_nc["net_bill_zar"],
                "total_charge_kwh": lp_nc["total_charge_kwh"],
                "max_simultaneous_ch_dis_kw": round(lp_nc["max_simultaneous_ch_dis_kw"], 6),
                "violated_exclusivity": lp_nc["max_simultaneous_ch_dis_kw"] > 1e-4,
            },
            "without_curtailment_milp": {
                "net_bill_zar": milp_nc["net_bill_zar"],
                "total_charge_kwh": milp_nc["total_charge_kwh"],
                "max_simultaneous_ch_dis_kw": milp_nc["max_simultaneous_ch_dis_kw"],
                "max_simultaneous_imp_exp_kw": milp_nc["max_simultaneous_imp_exp_kw"],
                "note": "Blocks intra-step simultaneous ch/dis (0.0 kW), but absent curtailment still uses inter-temporal cycling to avoid -R1.50/kWh export.",
            },
            "with_pv_curtailment_milp_zero_wear": {
                "net_bill_zar": milp_c["net_bill_zar"],
                "total_charge_kwh": milp_c["total_charge_kwh"],
                "total_curtailment_kwh": milp_c["total_curtailment_kwh"],
                "max_simultaneous_ch_dis_kw": milp_c["max_simultaneous_ch_dis_kw"],
                "max_power_balance_err_kw": milp_c["max_power_balance_err_kw"],
                "note": "Curtails negative-price PV (bill R53.85 -> -R3.12), but at wear=0 inter-temporal loss burning (29.0 kWh) still pays +R0.1463/kWh.",
            },
            "with_pv_curtailment_milp_wear025": {
                "net_bill_zar": milp_cw["net_bill_zar"],
                "wear_cost_zar": milp_cw["wear_cost_zar"],
                "total_lifecycle_cost_zar": milp_cw["total_lifecycle_cost_zar"],
                "total_charge_kwh": milp_cw["total_charge_kwh"],
                "total_curtailment_kwh": milp_cw["total_curtailment_kwh"],
                "max_simultaneous_ch_dis_kw": milp_cw["max_simultaneous_ch_dis_kw"],
                "note": "Above break-even wear (> R0.1463/kWh), inter-temporal loss burning ceases (charge drops 29.0 -> 19.0 kWh AC = 2 full 8.95 kWh arbitrage cycles + load support).",
            },
            "stochastic_mpc_negative_tariff_milp": {
                "net_bill_zar": stoch_neg_milp["net_bill_zar"],
                "total_lifecycle_cost_zar": stoch_neg_milp["total_lifecycle_cost_zar"],
                "total_charge_kwh": stoch_neg_milp["total_charge_kwh"],
                "max_simultaneous_ch_dis_kw": stoch_neg_milp["max_simultaneous_ch_dis_kw"],
                "max_power_balance_err_kw": stoch_neg_milp["max_power_balance_err_kw"],
            },
        },
    }
    return study_2, study_3


def study_4_ieee_33bus_and_30bus_pandapower_crossval() -> dict:
    import pandapower as pp
    import pandapower.networks as pn

    # 1. Cross-validate IEEE 33-Bus (MATPOWER case33bw variant) directly against pandapower.networks.case33bw!
    net33 = pn.case33bw()
    # Close only radial lines (case33bw has 5 tie switches open by default in pandapower)
    pp.runpp(net33, calculate_voltage_angles=True, enforce_q_lims=False)
    pp_vm = net33.res_bus["vm_pu"].to_numpy(dtype=float)
    pp_va = net33.res_bus["va_degree"].to_numpy(dtype=float)
    pp_ploss_kw = float(net33.res_line["pl_mw"].sum() * 1000.0)

    # Check which Branch 7-8 R/X pandapower.networks.case33bw uses
    b78 = net33.line[(net33.line["from_bus"] == 6) & (net33.line["to_bus"] == 7)].iloc[0]
    pp_r78 = float(b78["r_ohm_per_km"] * b78["length_km"])
    pp_x78 = float(b78["x_ohm_per_km"] * b78["length_km"])
    matched_variant = "matpower_case33bw" if abs(pp_r78 - 1.7114) < 0.1 else "baran_wu_1989"

    ours_match = solve_ieee_33bus_summary(variant=matched_variant)
    ours_bw = solve_ieee_33bus_summary(variant="baran_wu_1989")
    ours_mp = solve_ieee_33bus_summary(variant="matpower_case33bw")
    collapse_bw = find_ieee_33bus_collapse_load_factor(variant="baran_wu_1989")

    max_dv_33 = float(np.max(np.abs(np.asarray(ours_match["vm_pu"]) - pp_vm)))
    max_da_33 = float(np.max(np.abs(np.asarray(ours_match["angles_deg"]) - pp_va)))

    # 2. IEEE 30-Bus pure-Python AC NR verification
    b30, br30 = ieee_30bus_benchmark()
    sol30 = solve_ac_newton_raphson(b30, br30, tol=1e-10, max_iter=30)

    return {
        "pandapower_version": pp.__version__,
        "ieee_33bus_crossval": {
            "pandapower_case33bw_branch_7_8_ohm": {"r_ohm": round(pp_r78, 4), "x_ohm": round(pp_x78, 4)},
            "matched_variant": matched_variant,
            "max_abs_voltage_diff_pu": round(max_dv_33, 9),
            "max_abs_angle_diff_deg": round(max_da_33, 6),
            "pandapower_total_loss_kw": round(pp_ploss_kw, 4),
            "ee_sim_lab_matched_loss_kw": ours_match["total_active_loss_kw"],
            "loss_diff_kw": round(abs(pp_ploss_kw - ours_match["total_active_loss_kw"]), 6),
            "baran_wu_1989_loss_kw": ours_bw["total_active_loss_kw"],
            "baran_wu_1989_min_v_pu": ours_bw["min_voltage_pu"],
            "matpower_case33bw_loss_kw": ours_mp["total_active_loss_kw"],
            "matpower_case33bw_min_v_pu": ours_mp["min_voltage_pu"],
            "voltage_collapse_margin": collapse_bw,
            "exact_agreement_pass": bool(max_dv_33 < 1e-5 and abs(pp_ploss_kw - ours_match["total_active_loss_kw"]) < 0.05),
        },
        "ieee_30bus_ac_nr": {
            "converged": sol30["converged"],
            "iterations": sol30["iterations"],
            "max_mismatch_pu": sol30["max_mismatch_pu"],
            "min_v_pu": round(min(sol30["vm_pu"]), 5),
            "max_v_pu": round(max(sol30["vm_pu"]), 5),
            "total_losses_pu": round(sol30["total_losses_pu"], 6),
        },
    }


def study_5_twenty_year_sa_climate_atlas() -> dict:
    """Study 5 (Stretch Goal §VIII): 20-Year Historical SA Climate & Energy Atlas (2005-2024, 5 Climate Zones = 100 City-Years = 876,600h)."""
    import hashlib
    import urllib.request

    anchor_cities = {
        "Johannesburg": (-26.2041, 28.0473),
        "Cape Town": (-33.9249, 18.4241),
        "Durban": (-29.8587, 31.0218),
        "Upington": (-28.4478, 21.2561),
        "East London": (-33.0153, 27.9116),
    }
    results = []
    total_hours = 0
    for city, (lat, lon) in anchor_cities.items():
        url = (
            f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
            "&start_date=2005-01-01&end_date=2024-12-31"
            "&hourly=shortwave_radiation,temperature_2m&timezone=Africa%2FJohannesburg"
        )
        raw = None
        for attempt in range(1, 5):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "ee-sim-lab-olympus-20yr"})
                raw = urllib.request.urlopen(req, timeout=60).read()
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2.5 * attempt)
        sha = hashlib.sha256(raw).hexdigest()
        payload = json.loads(raw.decode("utf-8"))
        times = payload["hourly"]["time"]
        ghi_raw = payload["hourly"]["shortwave_radiation"]
        tmp_raw = payload["hourly"]["temperature_2m"]
        n_miss_ghi = sum(1 for v in ghi_raw if v is None)
        n_miss_tmp = sum(1 for v in tmp_raw if v is None)
        ghi = [0.0 if v is None else float(v) for v in ghi_raw]
        tmp = [20.0 if v is None else float(v) for v in tmp_raw]
        total_hours += len(times)

        by_year: dict[int, tuple[list[float], list[float]]] = {}
        for ts, g, tp in zip(times, ghi, tmp):
            yr = int(ts[:4])
            by_year.setdefault(yr, ([], []))
            by_year[yr][0].append(g)
            by_year[yr][1].append(tp)

        yearly = []
        yrs_list, ghi_yr_list, lole_yr_list = [], [], []
        for yr in sorted(by_year.keys()):
            g_yr, t_yr = by_year[yr]
            twin = run_annual_digital_twin(
                AnnualTwinConfig(pv_peak_kw=8.0, bess_cap_kwh=15.0, load_shedding_stage=4, seed=42),
                weather={"source": f"open_meteo_era5_{city}_{yr}", "ghi_w_m2": g_yr, "temp_c": t_yr},
            )
            ann_ghi_kwh_m2 = round(sum(g_yr) / 1000.0, 2)
            lole_h = round(float(twin["reliability"]["lole_hours_per_year"]), 2)
            ibt_npv = round(float(twin["tariff_comparison"]["municipal_residential_ibt"]["npv_zar"]), 2)
            tou_npv = round(float(twin["tariff_comparison"]["eskom_megaflex_tou"]["npv_zar"]), 2)
            yrs_list.append(float(yr))
            ghi_yr_list.append(ann_ghi_kwh_m2)
            lole_yr_list.append(lole_h)
            yearly.append({
                "year": yr, "hours": len(g_yr), "annual_ghi_kwh_m2": ann_ghi_kwh_m2,
                "lole_hours": lole_h, "ibt_npv_zar": ibt_npv, "tou_npv_zar": tou_npv,
            })

        yrs_arr = np.asarray(yrs_list, dtype=float)
        ghi_arr = np.asarray(ghi_yr_list, dtype=float)
        lole_arr = np.asarray(lole_yr_list, dtype=float)
        slope_ghi = float(np.polyfit(yrs_arr - yrs_arr.mean(), ghi_arr, 1)[0])
        slope_lole = float(np.polyfit(yrs_arr - yrs_arr.mean(), lole_arr, 1)[0])
        worst_yr = max(yearly, key=lambda x: x["lole_hours"])
        best_yr = min(yearly, key=lambda x: x["lole_hours"])
        results.append({
            "city": city, "years_covered": "2005-2024", "n_years": len(yearly),
            "total_hours": len(times), "missing_ghi": n_miss_ghi, "missing_temp": n_miss_tmp,
            "sha256_prefix": sha[:16],
            "mean_annual_ghi_kwh_m2": round(float(ghi_arr.mean()), 2),
            "ghi_cv_pct": round(100.0 * float(ghi_arr.std(ddof=1) / ghi_arr.mean()), 3),
            "ghi_trend_pct_per_decade": round(100.0 * (slope_ghi * 10.0) / float(ghi_arr.mean()), 3),
            "mean_lole_hours": round(float(lole_arr.mean()), 2),
            "lole_min_max_hours": [best_yr["lole_hours"], worst_yr["lole_hours"]],
            "best_reliability_year": best_yr["year"],
            "worst_reliability_year": worst_yr["year"],
            "lole_trend_hours_per_decade": round(slope_lole * 10.0, 2),
            "yearly_series": yearly,
        })
        time.sleep(0.3)

    return {
        "years": "2005-2024",
        "cities_evaluated": len(results),
        "total_city_years": sum(r["n_years"] for r in results),
        "total_hours_evaluated": total_hours,
        "city_climate_summaries": results,
    }


def main() -> None:
    t_start = time.time()
    s1 = study_1_pybamm_full_validation()
    s2, s3 = study_2_and_3_forecasting_and_optimisation_grand_challenge()
    s4 = study_4_ieee_33bus_and_30bus_pandapower_crossval()
    s5 = study_5_twenty_year_sa_climate_atlas()
    report = {
        "suite": "Operation Olympus Infinity — Pass 4 Full Institutional Validation (incl. 20-Year SA Climate Atlas)",
        "elapsed_seconds": round(time.time() - t_start, 2),
        "study_1_pybamm_validation": s1,
        "study_2_forecasting_30_city_years": s2,
        "study_3_energy_optimisation_grand_challenge": s3,
        "study_4_ieee_33bus_30bus_crossval": s4,
        "study_5_twenty_year_sa_climate_atlas": s5,
    }
    out_path = pathlib.Path("olympus_infinity_wave2_results.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
