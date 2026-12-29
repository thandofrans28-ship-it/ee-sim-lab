"""IEEE 33-Bus Radial Distribution Benchmark (Baran & Wu 1989 / MATPOWER case33bw).

Provides exact 12.66 kV, 10 MVA base radial feeder parameters (33 buses, 32 branches,
total load 3.715 MW + j 2.300 MVAr) for pure-Python polar AC Newton-Raphson power flow
and independent cross-validation against `pandapower.networks.case33bw`.

Literature note:
- Baran & Wu (1989), IEEE Trans. Power Delivery 4(2):1401-1407 lists Branch 7-8 as
  R = 0.7114 Ohm, X = 0.2351 Ohm (yielding base-case losses ~202.68 kW, V_min = 0.9131 pu at Bus 18).
- MATPOWER `case33bw` / `pandapower.networks.case33bw` uses R = 1.7114 Ohm, X = 1.2351 Ohm
  on Branch 7-8 (yielding base-case losses ~210.99 kW, V_min = 0.9038 pu at Bus 18).
Both conventions are exposed explicitly via `variant="baran_wu_1989" | "matpower_case33bw"`.
"""

from __future__ import annotations

from ee_sim_lab.ieee_power_flow import BranchSpec, BusSpec, solve_ac_newton_raphson

S_BASE_MVA = 10.0
V_BASE_KV = 12.66
Z_BASE_OHM = (V_BASE_KV ** 2) / S_BASE_MVA  # 16.02756 Ohm

# (bus_1idx, p_kw, q_kvar)
_LOADS_33BUS: tuple[tuple[int, float, float], ...] = (
    (2, 100.0, 60.0), (3, 90.0, 40.0), (4, 120.0, 80.0), (5, 60.0, 30.0),
    (6, 60.0, 20.0), (7, 200.0, 100.0), (8, 200.0, 100.0), (9, 60.0, 20.0),
    (10, 60.0, 20.0), (11, 45.0, 30.0), (12, 60.0, 35.0), (13, 60.0, 35.0),
    (14, 120.0, 80.0), (15, 60.0, 10.0), (16, 60.0, 20.0), (17, 60.0, 20.0),
    (18, 90.0, 40.0), (19, 90.0, 40.0), (20, 90.0, 40.0), (21, 90.0, 40.0),
    (22, 90.0, 40.0), (23, 90.0, 50.0), (24, 420.0, 200.0), (25, 420.0, 200.0),
    (26, 60.0, 25.0), (27, 60.0, 25.0), (28, 60.0, 20.0), (29, 120.0, 70.0),
    (30, 200.0, 600.0), (31, 150.0, 70.0), (32, 210.0, 100.0), (33, 60.0, 40.0),
)

# (from_1idx, to_1idx, r_ohm, x_ohm) — Baran & Wu (1989) original paper
_BRANCHES_BARAN_WU: tuple[tuple[int, int, float, float], ...] = (
    (1, 2, 0.0922, 0.0470), (2, 3, 0.4930, 0.2511), (3, 4, 0.3660, 0.1864),
    (4, 5, 0.3811, 0.1941), (5, 6, 0.8190, 0.7070), (6, 7, 0.1872, 0.6188),
    (7, 8, 0.7114, 0.2351), (8, 9, 1.0300, 0.7400), (9, 10, 1.0440, 0.7400),
    (10, 11, 0.1966, 0.0650), (11, 12, 0.3744, 0.1238), (12, 13, 1.4680, 1.1550),
    (13, 14, 0.5416, 0.7129), (14, 15, 0.5910, 0.5260), (15, 16, 0.7463, 0.5450),
    (16, 17, 1.2890, 1.7210), (17, 18, 0.7320, 0.5740), (2, 19, 0.1640, 0.1565),
    (19, 20, 1.5042, 1.3554), (20, 21, 0.4095, 0.4784), (21, 22, 0.7089, 0.9373),
    (3, 23, 0.4512, 0.3083), (23, 24, 0.8980, 0.7091), (24, 25, 0.8960, 0.7011),
    (6, 26, 0.2030, 0.1034), (26, 27, 0.2842, 0.1447), (27, 28, 1.0590, 0.9337),
    (28, 29, 0.8042, 0.7006), (29, 30, 0.5075, 0.2585), (30, 31, 0.9744, 0.9630),
    (31, 32, 0.3105, 0.3619), (32, 33, 0.3410, 0.5302),
)


def ieee_33bus_benchmark(
    *,
    variant: str = "baran_wu_1989",
    load_scale: float = 1.0,
) -> tuple[list[BusSpec], list[BranchSpec]]:
    """Return `(buses, branches)` in per-unit on 10 MVA / 12.66 kV base."""
    if variant not in ("baran_wu_1989", "matpower_case33bw"):
        raise ValueError("variant must be 'baran_wu_1989' or 'matpower_case33bw'")
    if load_scale < 0.0:
        raise ValueError("load_scale must be non-negative")

    load_map = {b: (p_kw, q_kvar) for b, p_kw, q_kvar in _LOADS_33BUS}
    buses: list[BusSpec] = [BusSpec(0, "Bus 1 Substation", "SLACK", v_pu=1.0, angle_rad=0.0)]
    for b_1idx in range(2, 34):
        p_kw, q_kvar = load_map[b_1idx]
        buses.append(
            BusSpec(
                bus_id=b_1idx - 1,
                name=f"Bus {b_1idx}",
                bus_type="PQ",
                v_pu=1.0,
                p_load_pu=(p_kw * load_scale) / (S_BASE_MVA * 1000.0),
                q_load_pu=(q_kvar * load_scale) / (S_BASE_MVA * 1000.0),
            )
        )

    branches: list[BranchSpec] = []
    for f1, t1, r_ohm, x_ohm in _BRANCHES_BARAN_WU:
        if variant == "matpower_case33bw" and f1 == 7 and t1 == 8:
            r_ohm, x_ohm = 1.7114, 1.2351
        branches.append(
            BranchSpec(
                from_bus=f1 - 1,
                to_bus=t1 - 1,
                r_pu=r_ohm / Z_BASE_OHM,
                x_pu=x_ohm / Z_BASE_OHM,
                b_shunt_pu=0.0,
            )
        )
    return buses, branches


def solve_ieee_33bus_summary(*, variant: str = "baran_wu_1989", load_scale: float = 1.0) -> dict:
    """Solve IEEE 33-bus AC power flow and return key voltage, loss, and loadability metrics."""
    buses, branches = ieee_33bus_benchmark(variant=variant, load_scale=load_scale)
    sol = solve_ac_newton_raphson(buses, branches, tol=1e-11, max_iter=30)
    vm = sol["vm_pu"]
    min_v = min(vm)
    min_bus_1idx = vm.index(min_v) + 1
    p_loss_kw = sol["total_losses_pu"] * S_BASE_MVA * 1000.0
    return {
        "variant": variant,
        "load_scale": load_scale,
        "converged": sol["converged"],
        "iterations": sol["iterations"],
        "max_mismatch_pu": sol["max_mismatch_pu"],
        "min_voltage_pu": round(min_v, 6),
        "min_voltage_bus": min_bus_1idx,
        "total_active_loss_kw": round(p_loss_kw, 4),
        "total_load_kw": round(sum(b.p_load_pu for b in buses) * S_BASE_MVA * 1000.0, 2),
        "vm_pu": vm,
        "angles_deg": sol["angles_deg"],
    }


def find_ieee_33bus_collapse_load_factor(*, variant: str = "baran_wu_1989", tol: float = 1e-3) -> dict:
    """Binary search maximum feasible uniform load multiplier (static voltage collapse margin)."""
    lo, hi = 1.0, 6.0
    last_good = solve_ieee_33bus_summary(variant=variant, load_scale=1.0)
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        try:
            buses, branches = ieee_33bus_benchmark(variant=variant, load_scale=mid)
            sol = solve_ac_newton_raphson(buses, branches, tol=1e-9, max_iter=30)
            ok = bool(sol["converged"] and min(sol["vm_pu"]) > 0.2)
        except Exception:
            ok = False
        if ok:
            lo = mid
            last_good = {
                "load_scale": round(mid, 4),
                "min_voltage_pu": round(min(sol["vm_pu"]), 5),
                "min_voltage_bus": sol["vm_pu"].index(min(sol["vm_pu"])) + 1,
            }
        else:
            hi = mid
        if hi - lo < tol:
            break
    return {
        "variant": variant,
        "max_feasible_load_multiplier": round(lo, 4),
        "voltage_collapse_margin_pct": round((lo - 1.0) * 100.0, 2),
        "critical_point": last_good,
    }
