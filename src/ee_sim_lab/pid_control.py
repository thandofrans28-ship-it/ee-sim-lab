"""Closed-Loop PID Control Systems & Frequency-Domain Stability Module.

Implements:
- Continuous-time PID controller with derivative-on-measurement, derivative
  low-pass filter, actuator saturation, and conditional-integration anti-windup.
- RK4 closed-loop time-domain simulation for 1st- and 2nd-order LTI plants
  (e.g. DC motor speed control, grid AGC governor, thermal chambers).
- Step-response performance metrics (rise time, settling time 2%, % overshoot,
  steady-state error, IAE, ISE, ITAE).
- Classical Ziegler-Nichols open-loop reaction-curve and closed-loop ultimate
  gain/period tuning rules.
- Frequency-domain open-loop Bode evaluation (gain margin, phase margin,
  gain/phase crossover frequencies).
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SecondOrderPlant:
    """Standard 2nd-order plant: G(s) = K * wn^2 / (s^2 + 2*zeta*wn*s + wn^2)."""

    gain: float
    wn: float  # natural frequency (rad/s)
    zeta: float  # damping ratio

    def __post_init__(self) -> None:
        if self.wn <= 0:
            raise ValueError("wn must be positive")
        if self.zeta < 0:
            raise ValueError("zeta must be non-negative")

    def freq_response(self, omega: float) -> complex:
        s = complex(0.0, omega)
        num = self.gain * (self.wn ** 2)
        den = (s * s) + (2.0 * self.zeta * self.wn * s) + (self.wn ** 2)
        return num / den


@dataclass(frozen=True)
class PIDGains:
    kp: float
    ki: float
    kd: float
    u_min: float = -float("inf")
    u_max: float = float("inf")
    tau_d: float = 0.01  # derivative filter time constant (s)


@dataclass(frozen=True)
class StepResponseMetrics:
    rise_time_s: float | None
    settling_time_2pct_s: float | None
    overshoot_pct: float
    steady_state_value: float
    steady_state_error: float
    iae: float
    ise: float
    itae: float
    peak_value: float
    peak_time_s: float


@dataclass(frozen=True)
class StabilityMargins:
    gain_margin_db: float | None
    phase_margin_deg: float | None
    gain_crossover_rad_s: float | None
    phase_crossover_rad_s: float | None
    is_stable: bool


def ziegler_nichols_ultimate(ku: float, tu: float, mode: str = "PID") -> PIDGains:
    """Classical Ziegler-Nichols closed-loop tuning from ultimate gain Ku & period Tu."""
    if ku <= 0 or tu <= 0:
        raise ValueError("ku and tu must be strictly positive")
    m = mode.upper()
    if m == "P":
        return PIDGains(kp=0.5 * ku, ki=0.0, kd=0.0)
    if m == "PI":
        kp = 0.45 * ku
        ti = tu / 1.2
        return PIDGains(kp=kp, ki=kp / ti, kd=0.0)
    if m == "PID":
        kp = 0.6 * ku
        ti = 0.5 * tu
        td = 0.125 * tu
        return PIDGains(kp=kp, ki=kp / ti, kd=kp * td)
    raise ValueError(f"Unsupported mode: {mode}. Use 'P', 'PI', or 'PID'.")


def simulate_pid_step(
    plant: SecondOrderPlant,
    gains: PIDGains,
    setpoint: float = 1.0,
    t_end: float = 10.0,
    dt: float = 0.002,
    disturbance_time: float | None = None,
    disturbance_mag: float = 0.0,
) -> tuple[list[float], list[float], list[float], StepResponseMetrics]:
    """Simulate closed-loop PID step response using RK4 plant integration."""
    if dt <= 0 or t_end <= 0:
        raise ValueError("dt and t_end must be positive")
    steps = int(round(t_end / dt))
    y = 0.0
    ydot = 0.0
    integral = 0.0
    d_filt = 0.0
    y_prev = 0.0

    times: list[float] = [0.0]
    outputs: list[float] = [0.0]
    controls: list[float] = [0.0]

    wn2 = plant.wn ** 2
    two_z_wn = 2.0 * plant.zeta * plant.wn

    def plant_deriv(y_val: float, ydot_val: float, u_val: float) -> tuple[float, float]:
        yddot = plant.gain * wn2 * u_val - two_z_wn * ydot_val - wn2 * y_val
        return ydot_val, yddot

    iae = 0.0
    ise = 0.0
    itae = 0.0

    for k in range(1, steps + 1):
        t = k * dt
        err = setpoint - y

        # Derivative on measurement with 1st-order low-pass filter (avoids derivative kick)
        dy_meas = (y - y_prev) / dt
        alpha = dt / (gains.tau_d + dt) if gains.tau_d > 0 else 1.0
        d_filt = d_filt + alpha * (-dy_meas - d_filt)
        y_prev = y

        u_unsat = gains.kp * err + gains.ki * integral + gains.kd * d_filt
        u = max(gains.u_min, min(gains.u_max, u_unsat))

        # Conditional-integration anti-windup: freeze integral when saturated in same direction
        saturated_high = u_unsat > gains.u_max and err > 0
        saturated_low = u_unsat < gains.u_min and err < 0
        if not (saturated_high or saturated_low):
            integral += err * dt

        d_load = disturbance_mag if (disturbance_time is not None and t >= disturbance_time) else 0.0
        u_eff = u + d_load

        # RK4 integration of 2nd-order plant
        k1_y, k1_v = plant_deriv(y, ydot, u_eff)
        k2_y, k2_v = plant_deriv(y + 0.5 * dt * k1_y, ydot + 0.5 * dt * k1_v, u_eff)
        k3_y, k3_v = plant_deriv(y + 0.5 * dt * k2_y, ydot + 0.5 * dt * k2_v, u_eff)
        k4_y, k4_v = plant_deriv(y + dt * k3_y, ydot + dt * k3_v, u_eff)

        y += (dt / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y)
        ydot += (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

        err_new = setpoint - y
        iae += abs(err_new) * dt
        ise += (err_new * err_new) * dt
        itae += t * abs(err_new) * dt

        times.append(t)
        outputs.append(y)
        controls.append(u)

    ss_val = outputs[-1]
    ss_err = setpoint - ss_val
    peak_val = max(outputs)
    peak_idx = outputs.index(peak_val)
    peak_time = times[peak_idx]

    overshoot = 0.0
    if setpoint != 0.0 and peak_val > setpoint:
        overshoot = ((peak_val - setpoint) / abs(setpoint)) * 100.0

    # Rise time (10% to 90% of setpoint)
    t10 = next((t for t, v in zip(times, outputs) if v >= 0.1 * setpoint), None)
    t90 = next((t for t, v in zip(times, outputs) if v >= 0.9 * setpoint), None)
    rise_time = (t90 - t10) if (t10 is not None and t90 is not None) else None

    # 2% settling time (last time outside +/-2% band of final value)
    band = 0.02 * abs(setpoint) if setpoint != 0 else 0.02
    settling_time: float | None = 0.0
    for t, v in zip(reversed(times), reversed(outputs)):
        if abs(v - setpoint) > band:
            settling_time = t
            break
    if abs(outputs[-1] - setpoint) > band:
        settling_time = None

    metrics = StepResponseMetrics(
        rise_time_s=rise_time,
        settling_time_2pct_s=settling_time,
        overshoot_pct=overshoot,
        steady_state_value=ss_val,
        steady_state_error=ss_err,
        iae=iae,
        ise=ise,
        itae=itae,
        peak_value=peak_val,
        peak_time_s=peak_time,
    )
    return times, outputs, controls, metrics


def compute_bode_margins(
    plant: SecondOrderPlant,
    gains: PIDGains,
    omega_min: float = 1e-2,
    omega_max: float = 1e3,
    n_points: int = 2000,
) -> StabilityMargins:
    """Evaluate open-loop L(jw) = C(jw) * G(jw) gain and phase margins."""
    log_min = math.log10(omega_min)
    log_max = math.log10(omega_max)
    omegas = [10.0 ** (log_min + (log_max - log_min) * i / (n_points - 1)) for i in range(n_points)]

    mags: list[float] = []
    phases_deg: list[float] = []

    for w in omegas:
        s = complex(0.0, w)
        c_jw = gains.kp + (gains.ki / s if gains.ki != 0 else 0.0) + (
            gains.kd * s / (1.0 + gains.tau_d * s) if gains.kd != 0 else 0.0
        )
        l_jw = c_jw * plant.freq_response(w)
        mags.append(abs(l_jw))
        ph = math.degrees(cmath.phase(l_jw))
        # Unwrap into (-360, 0] for standard minimum-phase open-loop interpretation
        if ph > 0.0:
            ph -= 360.0
        phases_deg.append(ph)

    w_gc: float | None = None
    pm_deg: float | None = None
    for i in range(len(omegas) - 1):
        if (mags[i] >= 1.0 and mags[i + 1] <= 1.0) or (mags[i] <= 1.0 and mags[i + 1] >= 1.0):
            frac = (1.0 - mags[i]) / (mags[i + 1] - mags[i]) if mags[i + 1] != mags[i] else 0.0
            w_gc = omegas[i] + frac * (omegas[i + 1] - omegas[i])
            ph_gc = phases_deg[i] + frac * (phases_deg[i + 1] - phases_deg[i])
            pm_deg = 180.0 + ph_gc
            break

    w_pc: float | None = None
    gm_db: float | None = None
    for i in range(len(omegas) - 1):
        if (phases_deg[i] >= -180.0 and phases_deg[i + 1] <= -180.0) or (
            phases_deg[i] <= -180.0 and phases_deg[i + 1] >= -180.0
        ):
            frac = (-180.0 - phases_deg[i]) / (phases_deg[i + 1] - phases_deg[i]) if phases_deg[i + 1] != phases_deg[i] else 0.0
            w_pc = omegas[i] + frac * (omegas[i + 1] - omegas[i])
            mag_pc = mags[i] + frac * (mags[i + 1] - mags[i])
            gm_db = -20.0 * math.log10(mag_pc) if mag_pc > 0 else float("inf")
            break

    is_stable = (pm_deg is None or pm_deg > 0.0) and (gm_db is None or gm_db > 0.0)
    return StabilityMargins(
        gain_margin_db=gm_db,
        phase_margin_deg=pm_deg,
        gain_crossover_rad_s=w_gc,
        phase_crossover_rad_s=w_pc,
        is_stable=is_stable,
    )
