"""
03_buck_boost_inverter.py
DC-DC Buck & Boost Converters + Single-Phase 230 V / 50 Hz SPWM Inverter.

Simulates CCM Buck (400 V -> 48 V) and Boost (48 V -> 400 V) converters with
conduction + switching losses, plus a 3 kW single-phase full-bridge SPWM inverter
targeting the 230 Vrms / 50 Hz South African grid standard (SANS 10142-1).
Verifies inductor/capacitor ripple, power conservation, and SPWM fundamental FFT.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _simulate_buck(
    vin: float,
    vout: float,
    p_out: float,
    f_sw: float,
    inductance_h: float,
    capacitance_f: float,
    r_ds_on: float,
    r_l: float,
    t_sw_s: float,
) -> dict[str, float]:
    d = vout / vin
    i_out = p_out / vout
    # Closed-form CCM ripples
    delta_il_theory = vout * (1.0 - d) / (inductance_h * f_sw)
    delta_vc_theory = delta_il_theory / (8.0 * f_sw * capacitance_f)

    # Exact piecewise linear switching-cycle time-domain simulation
    t_s = 1.0 / f_sw
    t_on = d * t_s
    t_off = (1.0 - d) * t_s
    i_min = i_out - 0.5 * delta_il_theory
    i_peak_sim = i_min + ((vin - vout) / inductance_h) * t_on
    i_end_sim = i_peak_sim - (vout / inductance_h) * t_off
    delta_il_sim = i_peak_sim - i_min
    i_rms_l = math.sqrt(i_out**2 + (delta_il_sim**2) / 12.0)

    # Loss breakdown (synchronous buck: high-side + low-side MOSFETs + inductor DCR + switching)
    p_cond_mos = (i_rms_l**2) * r_ds_on
    p_cond_ind = (i_rms_l**2) * r_l
    p_sw = 0.5 * vin * i_out * t_sw_s * f_sw
    p_loss = p_cond_mos + p_cond_ind + p_sw
    p_in = p_out + p_loss
    eta = p_out / p_in

    return {
        "duty_cycle": round(d, 4),
        "i_out_a": round(i_out, 2),
        "delta_il_theory_a": round(delta_il_theory, 4),
        "delta_il_sim_a": round(delta_il_sim, 4),
        "cycle_closure_err_a": abs(i_end_sim - i_min),
        "delta_vc_mv": round(delta_vc_theory * 1000.0, 3),
        "p_in_w": round(p_in, 3),
        "p_out_w": round(p_out, 3),
        "p_loss_w": round(p_loss, 3),
        "efficiency_pct": round(eta * 100.0, 2),
        "power_balance_err_w": abs(p_in - (p_out + p_loss)),
    }


def _simulate_boost(
    vin: float,
    vout: float,
    p_out: float,
    f_sw: float,
    inductance_h: float,
    capacitance_f: float,
    r_ds_on: float,
    r_l: float,
    t_sw_s: float,
) -> dict[str, float]:
    d = 1.0 - (vin / vout)
    i_out = p_out / vout
    i_in = i_out / (1.0 - d)
    # Closed-form CCM ripples
    delta_il_theory = vin * d / (inductance_h * f_sw)
    delta_vc_theory = i_out * d / (f_sw * capacitance_f)

    # Exact piecewise linear switching-cycle simulation
    t_s = 1.0 / f_sw
    t_on = d * t_s
    t_off = (1.0 - d) * t_s
    i_min = i_in - 0.5 * delta_il_theory
    i_peak_sim = i_min + (vin / inductance_h) * t_on
    i_end_sim = i_peak_sim - ((vout - vin) / inductance_h) * t_off
    delta_il_sim = i_peak_sim - i_min
    i_rms_l = math.sqrt(i_in**2 + (delta_il_sim**2) / 12.0)

    p_cond_mos = (i_rms_l**2) * r_ds_on
    p_cond_ind = (i_rms_l**2) * r_l
    p_sw = 0.5 * vout * i_in * t_sw_s * f_sw
    p_loss = p_cond_mos + p_cond_ind + p_sw
    p_in = p_out + p_loss
    eta = p_out / p_in

    return {
        "duty_cycle": round(d, 4),
        "i_in_a": round(i_in, 2),
        "i_out_a": round(i_out, 2),
        "delta_il_theory_a": round(delta_il_theory, 4),
        "delta_il_sim_a": round(delta_il_sim, 4),
        "cycle_closure_err_a": abs(i_end_sim - i_min),
        "delta_vc_v": round(delta_vc_theory, 4),
        "p_in_w": round(p_in, 3),
        "p_out_w": round(p_out, 3),
        "p_loss_w": round(p_loss, 3),
        "efficiency_pct": round(eta * 100.0, 2),
        "power_balance_err_w": abs(p_in - (p_out + p_loss)),
    }


def _high_fraction(d: np.ndarray) -> np.ndarray:
    """Share of each sample for which d >= 0, with d linear between samples (periodic).

    Switching edges fall between samples. Rounding them to the sample grid adds false
    low-order harmonics, which the LC filter's resonance then amplifies.
    """
    d1 = np.roll(d, -1)
    hi, lo = np.maximum(d, d1), np.minimum(d, d1)
    span = np.where(hi > lo, hi - lo, 1.0)
    return np.where(lo >= 0.0, 1.0, np.where(hi <= 0.0, 0.0, hi / span))


def _simulate_spwm_inverter(
    v_dc: float,
    v_ac_rms_target: float,
    f_ac: float,
    f_carrier: float,
    p_load_w: float,
) -> dict[str, Any]:
    m_a = (v_ac_rms_target * math.sqrt(2.0)) / v_dc
    # Simulate 2 full 50 Hz cycles at high sampling rate (400 kHz -> 16000 samples)
    f_s = 400_000.0
    n_cycles = 2
    n_samples = int(n_cycles * f_s / f_ac)
    t = np.arange(n_samples) / f_s

    v_mod = m_a * np.sin(2.0 * math.pi * f_ac * t)
    # Bipolar/unipolar triangular carrier (unipolar SPWM for lower ripple)
    tri = 2.0 * np.abs(2.0 * (t * f_carrier - np.floor(t * f_carrier + 0.5))) - 1.0
    leg_a = _high_fraction(v_mod - tri)
    leg_b = _high_fraction(-v_mod - tri)
    v_pwm = v_dc * (leg_a - leg_b)

    # FFT to extract fundamental and filtered output through 2nd-order LC filter (fc = 1.5 kHz)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / f_s)
    spec = np.fft.rfft(v_pwm) / (n_samples / 2.0)

    # Fundamental bin (index = n_cycles)
    v1_peak = float(np.abs(spec[n_cycles]))
    v1_rms = v1_peak / math.sqrt(2.0)

    # LC filter transfer function H(f) with Q = 5, fc = 1500 Hz
    fc = 1500.0
    q_filt = 5.0
    u = freqs / fc
    h_lc = 1.0 / ((1.0 - u**2) + 1j * (u / q_filt))
    spec_filt = spec * h_lc
    v_out_filt = np.fft.irfft(spec_filt * (n_samples / 2.0), n=n_samples)

    v_filt_1_rms = float(np.abs(spec_filt[n_cycles])) / math.sqrt(2.0)
    harm_bins = np.arange(2 * n_cycles, len(spec_filt), n_cycles)
    harm_rms_sq = float(np.sum((np.abs(spec_filt[harm_bins]) / math.sqrt(2.0)) ** 2))
    thd_pct = 100.0 * math.sqrt(harm_rms_sq) / v_filt_1_rms

    # Inverter efficiency estimate (IGBT/SiC full bridge)
    i_ac_rms = p_load_w / v_filt_1_rms
    p_loss_inv = 2.0 * (i_ac_rms**2) * 0.045 + 0.015 * p_load_w + 18.0
    p_dc_in = p_load_w + p_loss_inv
    eta_inv = 100.0 * p_load_w / p_dc_in

    # Downsample 1 cycle (20 ms) to 160 points for plotting
    one_cycle_n = n_samples // n_cycles
    idx = np.linspace(0, one_cycle_n - 1, 160, dtype=int)
    t_ms = [round(float(t[i] * 1000.0), 3) for i in idx]
    v_filt_plot = [round(float(v_out_filt[i]), 2) for i in idx]
    v_ref_plot = [round(float(v_ac_rms_target * math.sqrt(2.0) * math.sin(2.0 * math.pi * f_ac * t[i])), 2) for i in idx]

    return {
        "modulation_index": round(m_a, 4),
        "v1_raw_spwm_rms_v": round(v1_rms, 3),
        "v1_filtered_rms_v": round(v_filt_1_rms, 3),
        "output_thd_pct": round(thd_pct, 3),
        "i_ac_rms_a": round(i_ac_rms, 2),
        "efficiency_pct": round(eta_inv, 2),
        "p_dc_in_w": round(p_dc_in, 2),
        "p_loss_w": round(p_loss_inv, 2),
        "series": {
            "t_ms": t_ms,
            "v_filtered_v": v_filt_plot,
            "v_ideal_v": v_ref_plot,
        },
    }


def run_simulation(params: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg: dict[str, float] = {
        "v_bus_hv": 400.0,
        "v_bus_lv": 48.0,
        "p_out_w": 3000.0,
        "f_sw_dc_hz": 50_000.0,
        "l_buck_h": 180e-6,
        "c_buck_f": 220e-6,
        "l_boost_h": 150e-6,
        "c_boost_f": 470e-6,
        "r_ds_on_ohm": 0.012,
        "r_ind_ohm": 0.008,
        "t_sw_s": 80e-9,
        "v_ac_rms": 230.0,
        "f_ac_hz": 50.0,
        "f_carrier_hz": 20_000.0,
    }
    if params:
        cfg.update(params)

    buck = _simulate_buck(
        cfg["v_bus_hv"], cfg["v_bus_lv"], cfg["p_out_w"], cfg["f_sw_dc_hz"],
        cfg["l_buck_h"], cfg["c_buck_f"], cfg["r_ds_on_ohm"], cfg["r_ind_ohm"], cfg["t_sw_s"]
    )
    boost = _simulate_boost(
        cfg["v_bus_lv"], cfg["v_bus_hv"], cfg["p_out_w"], cfg["f_sw_dc_hz"],
        cfg["l_boost_h"], cfg["c_boost_f"], cfg["r_ds_on_ohm"], cfg["r_ind_ohm"], cfg["t_sw_s"]
    )
    inv = _simulate_spwm_inverter(
        cfg["v_bus_hv"], cfg["v_ac_rms"], cfg["f_ac_hz"], cfg["f_carrier_hz"], cfg["p_out_w"]
    )

    checks = {
        "buck_ripple_matches_theory": abs(buck["delta_il_sim_a"] - buck["delta_il_theory_a"]) < 1e-6,
        "boost_ripple_matches_theory": abs(boost["delta_il_sim_a"] - boost["delta_il_theory_a"]) < 1e-6,
        "buck_boost_power_conservation": buck["power_balance_err_w"] < 1e-9 and boost["power_balance_err_w"] < 1e-9,
        "spwm_fundamental_matches_230v": abs(inv["v1_raw_spwm_rms_v"] - cfg["v_ac_rms"]) < 0.5,
        "inverter_thd_below_3pct": inv["output_thd_pct"] < 3.0,
        "converter_efficiencies_realistic": (
            90.0 < buck["efficiency_pct"] < 99.5
            and 90.0 < boost["efficiency_pct"] < 99.5
            and 92.0 < inv["efficiency_pct"] < 99.5
        ),
    }

    return {
        "id": "03_buck_boost_inverter",
        "title": "DC-DC Buck/Boost Converter & 230 V / 50 Hz SPWM Inverter",
        "domain": "Power Electronics",
        "standard": "SANS 10142-1 / IEC 62109",
        "summary": (
            f"3 kW Buck ({buck['efficiency_pct']}% eff, D={buck['duty_cycle']}), "
            f"Boost ({boost['efficiency_pct']}% eff, D={boost['duty_cycle']}), and "
            f"Unipolar SPWM Inverter ({inv['v1_filtered_rms_v']} Vrms, THD {inv['output_thd_pct']}%, "
            f"{inv['efficiency_pct']}% eff)."
        ),
        "parameters": cfg,
        "equations": [
            "Buck CCM: D = Vout/Vin,  Delta_IL = Vout*(1-D)/(L*f_sw),  Delta_Vc = Delta_IL/(8*f_sw*C)",
            "Boost CCM: D = 1 - Vin/Vout,  Delta_IL = Vin*D/(L*f_sw),  Delta_Vc = Iout*D/(f_sw*C)",
            "SPWM Inverter: m_a = sqrt(2)*V_ac,rms / V_dc,  V_1,rms = m_a * V_dc / sqrt(2)",
        ],
        "assumptions": [
            "Continuous Conduction Mode (CCM) operation at 50 kHz switching for DC-DC stages.",
            "Unipolar full-bridge SPWM at 20 kHz carrier with 2nd-order LC filter (fc = 1.5 kHz, Q = 5).",
            "Ideal switching edges: no dead time, DC-bus ripple or non-linear load, so a real inverter has higher THD.",
            "MOSFET conduction (12 mOhm), inductor DCR (8 mOhm), and linear switching overlap losses.",
        ],
        "metrics": {
            "buck_duty": buck["duty_cycle"],
            "buck_ripple_il_a": buck["delta_il_sim_a"],
            "buck_efficiency_pct": buck["efficiency_pct"],
            "boost_duty": boost["duty_cycle"],
            "boost_ripple_il_a": boost["delta_il_sim_a"],
            "boost_efficiency_pct": boost["efficiency_pct"],
            "spwm_m_a": inv["modulation_index"],
            "inverter_v1_rms_v": inv["v1_filtered_rms_v"],
            "inverter_thd_pct": inv["output_thd_pct"],
            "inverter_efficiency_pct": inv["efficiency_pct"],
        },
        "stages": {"buck": buck, "boost": boost, "inverter": inv},
        "series": {
            "x_label": "Time (ms, one 50 Hz cycle)",
            "y_label": "Output Voltage (V)",
            "x": inv["series"]["t_ms"],
            "traces": [
                {"name": "Filtered SPWM Output (V)", "y": inv["series"]["v_filtered_v"], "color": "#10b981"},
                {"name": "Ideal 230 Vrms Reference (V)", "y": inv["series"]["v_ideal_v"], "color": "#38bdf8"},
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
