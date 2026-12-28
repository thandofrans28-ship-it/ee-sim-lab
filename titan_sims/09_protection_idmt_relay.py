"""09_protection_idmt_relay.py — IEC 60255 Standard Inverse IDMT overcurrent relay grading & CTI margin."""

from __future__ import annotations


def iec_si_trip_time(i_fault: float, i_pickup: float, tms: float) -> float:
    psm = i_fault / i_pickup
    if psm <= 1.0:
        return float("inf")
    return tms * 0.14 / ((psm ** 0.02) - 1.0)


def run_simulation() -> dict:
    # Downstream feeder relay R1 (pickup 200 A, TMS 0.10) vs upstream incomer R2 (pickup 400 A, TMS 0.25)
    fault_currents = [1200.0, 2500.0, 5000.0, 8000.0]
    min_cti_required = 0.30  # IEC/SANS standard coordination time interval (s)

    checks = []
    min_margin = float("inf")
    for ifault in fault_currents:
        t1 = iec_si_trip_time(ifault, 200.0, 0.10)
        t2 = iec_si_trip_time(ifault, 400.0, 0.25)
        margin = t2 - t1
        min_margin = min(min_margin, margin)
        checks.append({
            "fault_a": ifault,
            "r1_trip_s": round(t1, 4),
            "r2_trip_s": round(t2, 4),
            "cti_margin_s": round(margin, 4),
            "coordinated": margin >= min_cti_required,
        })

    return {
        "id": "09_protection_idmt_relay",
        "title": "IEC 60255 Standard Inverse IDMT Overcurrent Relay Coordination",
        "min_cti_required_s": min_cti_required,
        "min_observed_cti_s": round(min_margin, 4),
        "fault_points": checks,
        "validated": all(c["coordinated"] for c in checks) and min_margin >= min_cti_required,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_simulation(), indent=2))
