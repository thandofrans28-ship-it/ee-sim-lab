"""06_induction_motor_vfd.py — 3-phase induction motor steady-state equivalent circuit & V/f VFD control."""

from __future__ import annotations

import math


def run_simulation() -> dict:
    # 4-pole, 400 V L-L, 50 Hz, 15 kW industrial squirrel-cage motor (SA standard)
    v_ll_rated = 400.0
    f_rated = 50.0
    poles = 4
    r1, x1_50 = 0.42, 1.10
    r2, x2_50 = 0.35, 1.10
    xm_50 = 32.0

    def torque_curve(freq_hz: float) -> dict:
        ratio = freq_hz / f_rated
        v_ph = (v_ll_rated * ratio) / math.sqrt(3.0)
        x1 = x1_50 * ratio
        x2 = x2_50 * ratio
        xm = xm_50 * ratio
        n_sync = 120.0 * freq_hz / poles
        w_sync = 2.0 * math.pi * n_sync / 60.0

        # Thevenin equivalent looking into stator + magnetising branch
        z_m = complex(0.0, xm)
        z_1 = complex(r1, x1)
        v_th = abs(v_ph * z_m / (z_1 + z_m))
        z_th = (z_1 * z_m) / (z_1 + z_m)
        r_th, x_th = z_th.real, z_th.imag

        s_max = r2 / math.hypot(r_th, x_th + x2)
        t_max = (3.0 * v_th**2) / (2.0 * w_sync * (r_th + math.hypot(r_th, x_th + x2)))

        # Rated operating point at 3% slip
        s_rated = 0.03
        denom = (r_th + r2 / s_rated) ** 2 + (x_th + x2) ** 2
        t_rated = (3.0 * v_th**2 * (r2 / s_rated)) / (w_sync * denom)
        p_mech_kw = t_rated * w_sync * (1.0 - s_rated) / 1000.0
        return {
            "freq_hz": freq_hz,
            "sync_rpm": round(n_sync, 1),
            "slip_at_tmax": round(s_max, 4),
            "max_torque_nm": round(t_max, 2),
            "rated_torque_nm": round(t_rated, 2),
            "mech_power_kw": round(p_mech_kw, 2),
        }

    c50 = torque_curve(50.0)
    c30 = torque_curve(30.0)
    # Constant V/f keeps max torque approximately constant in mid-band (within 15%)
    torque_ratio = c30["max_torque_nm"] / c50["max_torque_nm"]
    return {
        "id": "06_induction_motor_vfd",
        "title": "3-Phase Induction Motor Equivalent Circuit & V/f VFD",
        "at_50hz": c50,
        "at_30hz": c30,
        "vf_max_torque_retention_ratio": round(torque_ratio, 4),
        "validated": (0.80 <= torque_ratio <= 1.05) and c50["max_torque_nm"] > c50["rated_torque_nm"],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_simulation(), indent=2))
