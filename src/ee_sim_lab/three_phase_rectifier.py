"""Six-Pulse 3-Phase Controlled/Uncontrolled Bridge Rectifier & Commutation Overlap.

Models standard industrial 6-pulse power-electronics rectifiers (Mohan / Rashid):
- Ideal average DC output voltage: V_dc0 = (3 * sqrt(2) / pi) * V_LL * cos(alpha)
- Commutation voltage drop with source inductance L_s: Delta_V = (3 * w * L_s / pi) * I_d
- Commutation overlap angle mu from cos(alpha + mu) = cos(alpha) - (2 * w * L_s * I_d) / (sqrt(2) * V_LL)
- Idealized quasi-square-wave AC line current RMS & characteristic 6k +/- 1 harmonics
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SixPulseRectifierResult:
    v_dc_ideal_v: float
    commutation_drop_v: float
    v_dc_actual_v: float
    overlap_angle_deg: float
    ac_line_rms_a: float
    ac_fundamental_rms_a: float
    ideal_current_thd_pct: float
    harmonics_rms_a: dict[int, float]


def analyze_six_pulse_rectifier(
    v_ll_rms_v: float,
    i_dc_a: float,
    *,
    firing_angle_deg: float = 0.0,
    source_inductance_h: float = 0.0,
    freq_hz: float = 50.0,
) -> SixPulseRectifierResult:
    """Compute 6-pulse 3-phase bridge rectifier DC voltage, commutation overlap, and AC harmonics."""
    if v_ll_rms_v <= 0 or i_dc_a <= 0 or freq_hz <= 0 or source_inductance_h < 0:
        raise ValueError("v_ll_rms_v, i_dc_a, freq_hz must be positive and source_inductance_h >= 0")
    if not (0.0 <= firing_angle_deg <= 150.0):
        raise ValueError("firing_angle_deg must be in [0, 150]")

    alpha = math.radians(firing_angle_deg)
    v_do = (3.0 * math.sqrt(2.0) / math.pi) * v_ll_rms_v
    v_dc_ideal = v_do * math.cos(alpha)

    w = 2.0 * math.pi * freq_hz
    dv = (3.0 * w * source_inductance_h / math.pi) * i_dc_a
    v_dc_actual = v_dc_ideal - dv

    cos_alpha_mu = math.cos(alpha) - (2.0 * w * source_inductance_h * i_dc_a) / (math.sqrt(2.0) * v_ll_rms_v)
    if cos_alpha_mu < -1.0 or cos_alpha_mu > 1.0:
        raise ValueError("Commutation failure: source inductance or DC current too high for firing angle")
    mu_deg = math.degrees(math.acos(cos_alpha_mu) - alpha)

    # Ideal 120-deg quasi-square-wave line current
    i_rms = math.sqrt(2.0 / 3.0) * i_dc_a
    i_1 = (math.sqrt(6.0) / math.pi) * i_dc_a
    thd_pct = math.sqrt((i_rms / i_1) ** 2 - 1.0) * 100.0
    harmonics = {h: i_1 / h for h in (5, 7, 11, 13, 17, 19)}

    return SixPulseRectifierResult(
        v_dc_ideal_v=v_dc_ideal,
        commutation_drop_v=dv,
        v_dc_actual_v=v_dc_actual,
        overlap_angle_deg=mu_deg,
        ac_line_rms_a=i_rms,
        ac_fundamental_rms_a=i_1,
        ideal_current_thd_pct=thd_pct,
        harmonics_rms_a=harmonics,
    )
