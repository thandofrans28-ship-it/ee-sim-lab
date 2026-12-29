"""Power System Short-Circuit Fault Analysis (3-Phase, SLG, LL, DLG) via Sequence Networks.

Uses symmetrical component impedances (Z1, Z2, Z0) and fault impedance Zf in per-unit
to compute exact sequence currents and phase fault currents. Pure Python stdlib.
"""

from __future__ import annotations

import cmath
import math

from ee_sim_lab.transformers_and_math import fortescue_012_to_abc


def three_phase_fault(v_prefault_pu: complex, z1_pu: complex, zf_pu: complex = 0j) -> dict[str, float]:
    """Balanced three-phase bolted or impedance fault current in p.u."""
    i_a1 = v_prefault_pu / (z1_pu + zf_pu)
    return {
        "fault_type": "3PH",
        "i_fault_pu": round(abs(i_a1), 6),
        "i_angle_deg": round(math.degrees(cmath.phase(i_a1)), 4),
    }


def slg_fault(
    v_prefault_pu: complex,
    z1_pu: complex,
    z2_pu: complex,
    z0_pu: complex,
    zf_pu: complex = 0j,
) -> dict[str, float]:
    """Single-Line-to-Ground (SLG) fault on phase A: sequence networks in series."""
    i_seq = v_prefault_pu / (z1_pu + z2_pu + z0_pu + 3.0 * zf_pu)
    ia, ib, ic = fortescue_012_to_abc(i_seq, i_seq, i_seq)
    return {
        "fault_type": "SLG",
        "i_seq_pu": round(abs(i_seq), 6),
        "i_fault_a_pu": round(abs(ia), 6),
        "i_b_pu": round(abs(ib), 6),
        "i_c_pu": round(abs(ic), 6),
    }


def ll_fault(
    v_prefault_pu: complex,
    z1_pu: complex,
    z2_pu: complex,
    zf_pu: complex = 0j,
) -> dict[str, float]:
    """Line-to-Line (LL) fault between phases B and C."""
    i_a1 = v_prefault_pu / (z1_pu + z2_pu + zf_pu)
    ia, ib, ic = fortescue_012_to_abc(0j, i_a1, -i_a1)
    return {
        "fault_type": "LL",
        "i_a1_pu": round(abs(i_a1), 6),
        "i_a_pu": round(abs(ia), 6),
        "i_fault_b_pu": round(abs(ib), 6),
        "i_fault_c_pu": round(abs(ic), 6),
    }


def dlg_fault(
    v_prefault_pu: complex,
    z1_pu: complex,
    z2_pu: complex,
    z0_pu: complex,
    zf_pu: complex = 0j,
) -> dict[str, float]:
    """Double-Line-to-Ground (DLG) fault on phases B and C."""
    z0_eff = z0_pu + 3.0 * zf_pu
    z_par = (z2_pu * z0_eff) / (z2_pu + z0_eff)
    i_a1 = v_prefault_pu / (z1_pu + z_par)
    i_a2 = -i_a1 * (z0_eff / (z2_pu + z0_eff))
    i_a0 = -i_a1 * (z2_pu / (z2_pu + z0_eff))
    ia, ib, ic = fortescue_012_to_abc(i_a0, i_a1, i_a2)
    return {
        "fault_type": "DLG",
        "i_a_pu": round(abs(ia), 6),
        "i_b_pu": round(abs(ib), 6),
        "i_c_pu": round(abs(ic), 6),
        "i_ground_pu": round(abs(3.0 * i_a0), 6),
    }
