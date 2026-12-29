"""Digital Signal Processing: Windowed-Sinc FIR & Bilinear Butterworth IIR Filters.

Implements zero-dependency pure-Python DSP filter synthesis and analysis:
- Hamming-windowed sinc FIR low-pass filter (linear phase, exact DC unity gain)
- 2nd-order Butterworth IIR low-pass filter via pre-warped bilinear transform
- Direct-form difference-equation filtering (lfilter)
- Analytical DTFT frequency response H(e^{jw}) magnitude (dB) and phase (rad)
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class DigitalFilter:
    b: tuple[float, ...]  # feedforward numerator coefficients
    a: tuple[float, ...]  # feedback denominator coefficients (a[0] == 1.0)
    sample_rate_hz: float

    def freq_response(self, freq_hz: float) -> complex:
        """Evaluate H(e^{j*2*pi*f/fs}) = sum(b_k z^-k) / sum(a_k z^-k)."""
        if freq_hz < 0 or freq_hz > 0.5 * self.sample_rate_hz:
            raise ValueError("freq_hz must be in [0, fs/2]")
        w = 2.0 * math.pi * freq_hz / self.sample_rate_hz
        num = sum(bk * cmath.exp(complex(0.0, -w * k)) for k, bk in enumerate(self.b))
        den = sum(ak * cmath.exp(complex(0.0, -w * k)) for k, ak in enumerate(self.a))
        return num / den

    def magnitude_db(self, freq_hz: float) -> float:
        mag = abs(self.freq_response(freq_hz))
        return 20.0 * math.log10(max(mag, 1e-15))

    def apply(self, x: list[float]) -> list[float]:
        """Apply causal direct-form difference equation to signal x."""
        y: list[float] = []
        nb = len(self.b)
        na = len(self.a)
        for n in range(len(x)):
            acc = 0.0
            for k in range(nb):
                if n - k >= 0:
                    acc += self.b[k] * x[n - k]
            for k in range(1, na):
                if n - k >= 0:
                    acc -= self.a[k] * y[n - k]
            y.append(acc / self.a[0])
        return y


def design_fir_lowpass(cutoff_hz: float, sample_rate_hz: float, num_taps: int = 31) -> DigitalFilter:
    """Design a Hamming-windowed sinc FIR low-pass filter (odd num_taps)."""
    if cutoff_hz <= 0 or cutoff_hz >= 0.5 * sample_rate_hz:
        raise ValueError("cutoff_hz must be in (0, fs/2)")
    if num_taps < 3 or num_taps % 2 == 0:
        raise ValueError("num_taps must be an odd integer >= 3")

    fc = cutoff_hz / sample_rate_hz
    m = num_taps - 1
    half = m / 2.0
    taps: list[float] = []
    for n in range(num_taps):
        k = n - half
        sinc = 2.0 * fc if k == 0.0 else math.sin(2.0 * math.pi * fc * k) / (math.pi * k)
        win = 0.54 - 0.46 * math.cos(2.0 * math.pi * n / m)
        taps.append(sinc * win)

    gain_dc = sum(taps)
    taps = [t / gain_dc for t in taps]
    return DigitalFilter(b=tuple(taps), a=(1.0,), sample_rate_hz=sample_rate_hz)


def design_butterworth_2nd_lowpass(cutoff_hz: float, sample_rate_hz: float) -> DigitalFilter:
    """Design a 2nd-order Butterworth IIR low-pass filter via pre-warped bilinear transform."""
    if cutoff_hz <= 0 or cutoff_hz >= 0.5 * sample_rate_hz:
        raise ValueError("cutoff_hz must be in (0, fs/2)")

    # Pre-warped analog cutoff K = tan(pi * fc / fs)
    k = math.tan(math.pi * cutoff_hz / sample_rate_hz)
    k2 = k * k
    sqrt2 = math.sqrt(2.0)
    norm = 1.0 + sqrt2 * k + k2

    b0 = k2 / norm
    b1 = 2.0 * k2 / norm
    b2 = k2 / norm
    a1 = 2.0 * (k2 - 1.0) / norm
    a2 = (1.0 - sqrt2 * k + k2) / norm
    return DigitalFilter(b=(b0, b1, b2), a=(1.0, a1, a2), sample_rate_hz=sample_rate_hz)
