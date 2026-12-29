"""Harmonic Power Quality Analysis & Single-Tuned Passive Shunt Filter Design.

Implements:
- True RMS current/voltage, Total Harmonic Distortion (THD), and True Power Factor
  (PF_true = PF_disp / sqrt(1 + THD_I^2)).
- Single-tuned RLC passive shunt harmonic filter sizing for industrial 50 Hz / 60 Hz
  systems (e.g. 5th / 7th / 11th harmonic mitigation on 6-pulse VFD rectifiers).
- Frequency-dependent filter impedance Z(f) = R + j*(w*L - 1/(w*C)) with exact
  series resonance check at tuning frequency f_n = h_tune * f_fundamental.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class HarmonicAnalysisResult:
    fundamental_rms: float
    total_rms: float
    thd_pct: float
    distortion_factor: float
    true_power_factor: float
    dominant_harmonic_order: int | None
    dominant_harmonic_pct: float


@dataclass(frozen=True)
class SingleTunedFilter:
    f_fundamental_hz: float
    h_tune: float
    v_ll_v: float
    q_c_var: float
    c_farads: float
    l_henries: float
    r_ohms: float
    quality_factor: float
    resonant_freq_hz: float

    def impedance(self, freq_hz: float) -> complex:
        if freq_hz <= 0:
            raise ValueError("freq_hz must be positive")
        w = 2.0 * math.pi * freq_hz
        return complex(self.r_ohms, w * self.l_henries - 1.0 / (w * self.c_farads))


def analyze_harmonics(
    fundamental_rms: float,
    harmonics_rms: dict[int, float],
    displacement_pf: float = 1.0,
) -> HarmonicAnalysisResult:
    """Compute THD, true RMS, distortion factor, and true power factor."""
    if fundamental_rms <= 0:
        raise ValueError("fundamental_rms must be positive")
    if not (0.0 <= displacement_pf <= 1.0):
        raise ValueError("displacement_pf must be in [0, 1]")

    harm_sq_sum = 0.0
    dom_order: int | None = None
    dom_val = 0.0
    for order, val in harmonics_rms.items():
        if order < 2:
            raise ValueError(f"Harmonic order must be >= 2, got {order}")
        if val < 0:
            raise ValueError("Harmonic RMS magnitude must be non-negative")
        harm_sq_sum += val * val
        if val > dom_val:
            dom_val = val
            dom_order = order

    thd_ratio = math.sqrt(harm_sq_sum) / fundamental_rms
    total_rms = math.sqrt(fundamental_rms * fundamental_rms + harm_sq_sum)
    distortion_factor = 1.0 / math.sqrt(1.0 + thd_ratio * thd_ratio)
    true_pf = displacement_pf * distortion_factor

    return HarmonicAnalysisResult(
        fundamental_rms=fundamental_rms,
        total_rms=total_rms,
        thd_pct=thd_ratio * 100.0,
        distortion_factor=distortion_factor,
        true_power_factor=true_pf,
        dominant_harmonic_order=dom_order,
        dominant_harmonic_pct=(dom_val / fundamental_rms) * 100.0 if dom_order is not None else 0.0,
    )


def design_single_tuned_filter(
    v_ll_v: float,
    q_c_var: float,
    h_tune: float = 4.7,
    f_fundamental_hz: float = 50.0,
    quality_factor: float = 50.0,
) -> SingleTunedFilter:
    """Size a 3-phase wye-equivalent single-tuned passive RLC shunt harmonic filter.

    Note: In practice filters are slightly detuned below the target harmonic
    (e.g. h_tune = 4.7 for a 5th harmonic) to avoid parallel resonance shifts.
    """
    if v_ll_v <= 0 or q_c_var <= 0 or h_tune <= 1.0 or f_fundamental_hz <= 0 or quality_factor <= 0:
        raise ValueError("All filter design parameters must be strictly positive (h_tune > 1)")

    w1 = 2.0 * math.pi * f_fundamental_hz
    # Per-phase capacitive reactance at fundamental: X_C = V_LL^2 / Q_c (3-phase wye)
    x_c = (v_ll_v ** 2) / q_c_var
    c_f = 1.0 / (w1 * x_c)
    # Series resonance at h_tune * f1 => X_L(f1) = X_C(f1) / h_tune^2
    x_l = x_c / (h_tune ** 2)
    l_h = x_l / w1
    # Characteristic impedance X_n = sqrt(L / C) = X_C / h_tune; R = X_n / Q
    x_n = math.sqrt(l_h / c_f)
    r_ohm = x_n / quality_factor
    f_res = 1.0 / (2.0 * math.pi * math.sqrt(l_h * c_f))

    return SingleTunedFilter(
        f_fundamental_hz=f_fundamental_hz,
        h_tune=h_tune,
        v_ll_v=v_ll_v,
        q_c_var=q_c_var,
        c_farads=c_f,
        l_henries=l_h,
        r_ohms=r_ohm,
        quality_factor=quality_factor,
        resonant_freq_hz=f_res,
    )
