"""IEEE Benchmark AC Newton-Raphson vs DC Power-Flow, Voltage Stability (PV Curve),
and IEEE 519 / NRS 048-2 Harmonic Analysis module for ee-sim-lab.

Zero external dependencies (pure Python + math / stdlib linear solver) so it runs
anywhere deterministically and can be cross-validated against pandapower / MATPOWER.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class BusSpec:
    bus_id: int
    name: str
    bus_type: str  # "SLACK", "PV", "PQ"
    v_pu: float = 1.0
    angle_rad: float = 0.0
    p_gen_pu: float = 0.0
    q_gen_pu: float = 0.0
    p_load_pu: float = 0.0
    q_load_pu: float = 0.0
    g_shunt_pu: float = 0.0  # bus shunt conductance (p.u.)
    b_shunt_pu: float = 0.0  # bus shunt susceptance (p.u.); + = capacitor


@dataclass(frozen=True)
class BranchSpec:
    from_bus: int
    to_bus: int
    r_pu: float
    x_pu: float
    b_shunt_pu: float = 0.0
    tap: float = 1.0  # off-nominal turns ratio on the from_bus side (MATPOWER convention); 1.0 = nominal
    shift_deg: float = 0.0  # phase shift (degrees), positive advances from-side angle


def _solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (pure stdlib)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[pivot][col]) < 1e-15:
            raise ValueError("Singular Jacobian / admittance matrix")
        M[col], M[pivot] = M[pivot], M[col]
        div = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= div
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                factor = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def _branch_admittances(br: BranchSpec) -> tuple[complex, complex, complex, complex]:
    """Two-port admittances (Yff, Yft, Ytf, Ytt) of a branch with optional tap and phase shift.

    With t = tap * exp(j * shift) on the from side (MATPOWER convention):
        Yff = (y + jb/2) / |t|^2,  Ytt = y + jb/2,  Yft = -y / conj(t),  Ytf = -y / t
    For tap = 1 and shift = 0 this reduces to the plain pi-model.
    """
    y = 1.0 / complex(br.r_pu, br.x_pu)
    b_half = complex(0.0, br.b_shunt_pu / 2.0)
    if br.tap <= 0:
        raise ValueError("branch tap must be positive")
    t = br.tap * cmath.exp(1j * math.radians(br.shift_deg))
    yff = (y + b_half) / (abs(t) ** 2)
    ytt = y + b_half
    yft = -y / t.conjugate()
    ytf = -y / t
    return yff, yft, ytf, ytt


def build_ybus(
    n_bus: int,
    branches: Sequence[BranchSpec],
    buses: Sequence[BusSpec] | None = None,
) -> list[list[complex]]:
    Y = [[0j for _ in range(n_bus)] for _ in range(n_bus)]
    for br in branches:
        yff, yft, ytf, ytt = _branch_admittances(br)
        i, j = br.from_bus, br.to_bus
        Y[i][i] += yff
        Y[j][j] += ytt
        Y[i][j] += yft
        Y[j][i] += ytf
    if buses is not None:
        for k, b in enumerate(buses):
            Y[k][k] += complex(b.g_shunt_pu, b.b_shunt_pu)
    return Y


def solve_dc_power_flow(buses: Sequence[BusSpec], branches: Sequence[BranchSpec]) -> dict:
    """Lossless linearized DC power flow (B * theta = P_net, V = 1.0 p.u.)."""
    n = len(buses)
    slack_idx = next(i for i, b in enumerate(buses) if b.bus_type == "SLACK")
    non_slack = [i for i in range(n) if i != slack_idx]

    B = [[0.0 for _ in range(n)] for _ in range(n)]
    for br in branches:
        inv_x = 1.0 / br.x_pu
        i, j = br.from_bus, br.to_bus
        B[i][i] += inv_x
        B[j][j] += inv_x
        B[i][j] -= inv_x
        B[j][i] -= inv_x

    B_red = [[B[r][c] for c in non_slack] for r in non_slack]
    P_red = [buses[r].p_gen_pu - buses[r].p_load_pu for r in non_slack]
    theta_red = _solve_linear(B_red, P_red)

    angles_rad = [0.0] * n
    angles_rad[slack_idx] = buses[slack_idx].angle_rad
    for idx, val in zip(non_slack, theta_red):
        angles_rad[idx] = val + buses[slack_idx].angle_rad

    branch_flows = []
    for br in branches:
        p_ij = (angles_rad[br.from_bus] - angles_rad[br.to_bus]) / br.x_pu
        branch_flows.append({
            "from_bus": br.from_bus,
            "to_bus": br.to_bus,
            "p_from_pu": round(p_ij, 8),
        })

    return {
        "angles_deg": [round(math.degrees(a), 6) for a in angles_rad],
        "vm_pu": [1.0] * n,
        "branch_flows": branch_flows,
        "total_losses_pu": 0.0,
    }


def solve_ac_newton_raphson(
    buses: Sequence[BusSpec],
    branches: Sequence[BranchSpec],
    tol: float = 1e-10,
    max_iter: int = 30,
) -> dict:
    """Full polar AC Newton-Raphson power flow solver."""
    n = len(buses)
    Y = build_ybus(n, branches, buses)
    G = [[Y[i][j].real for j in range(n)] for i in range(n)]
    B = [[Y[i][j].imag for j in range(n)] for i in range(n)]

    V = [b.v_pu for b in buses]
    theta = [b.angle_rad for b in buses]
    P_spec = [b.p_gen_pu - b.p_load_pu for b in buses]
    Q_spec = [b.q_gen_pu - b.q_load_pu for b in buses]

    non_slack = [i for i, b in enumerate(buses) if b.bus_type != "SLACK"]
    pq_buses = [i for i, b in enumerate(buses) if b.bus_type == "PQ"]

    converged = False
    max_mismatch = float("inf")
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        P_calc = [0.0] * n
        Q_calc = [0.0] * n
        for i in range(n):
            for j in range(n):
                ang = theta[i] - theta[j]
                P_calc[i] += V[i] * V[j] * (G[i][j] * math.cos(ang) + B[i][j] * math.sin(ang))
                Q_calc[i] += V[i] * V[j] * (G[i][j] * math.sin(ang) - B[i][j] * math.cos(ang))

        dP = [P_spec[i] - P_calc[i] for i in non_slack]
        dQ = [Q_spec[i] - Q_calc[i] for i in pq_buses]
        mismatch = dP + dQ
        max_mismatch = max((abs(x) for x in mismatch), default=0.0)
        if max_mismatch < tol:
            converged = True
            break

        m_p = len(non_slack)
        m_q = len(pq_buses)
        dim = m_p + m_q
        J = [[0.0] * dim for _ in range(dim)]

        # J1 = dP/dtheta, J2 = dP/dV
        for r_idx, i in enumerate(non_slack):
            for c_idx, j in enumerate(non_slack):
                if i == j:
                    J[r_idx][c_idx] = -Q_calc[i] - B[i][i] * V[i] ** 2
                else:
                    ang = theta[i] - theta[j]
                    J[r_idx][c_idx] = V[i] * V[j] * (G[i][j] * math.sin(ang) - B[i][j] * math.cos(ang))
            for c_idx, j in enumerate(pq_buses):
                if i == j:
                    J[r_idx][m_p + c_idx] = P_calc[i] / V[i] + G[i][i] * V[i]
                else:
                    ang = theta[i] - theta[j]
                    J[r_idx][m_p + c_idx] = V[i] * (G[i][j] * math.cos(ang) + B[i][j] * math.sin(ang))

        # J3 = dQ/dtheta, J4 = dQ/dV
        for r_idx, i in enumerate(pq_buses):
            for c_idx, j in enumerate(non_slack):
                if i == j:
                    J[m_p + r_idx][c_idx] = P_calc[i] - G[i][i] * V[i] ** 2
                else:
                    ang = theta[i] - theta[j]
                    J[m_p + r_idx][c_idx] = -V[i] * V[j] * (G[i][j] * math.cos(ang) + B[i][j] * math.sin(ang))
            for c_idx, j in enumerate(pq_buses):
                if i == j:
                    J[m_p + r_idx][m_p + c_idx] = Q_calc[i] / V[i] - B[i][i] * V[i]
                else:
                    ang = theta[i] - theta[j]
                    J[m_p + r_idx][m_p + c_idx] = V[i] * (G[i][j] * math.sin(ang) - B[i][j] * math.cos(ang))

        dx = _solve_linear(J, mismatch)
        for idx, i in enumerate(non_slack):
            theta[i] += dx[idx]
        for idx, i in enumerate(pq_buses):
            V[i] += dx[m_p + idx]

    # Branch flows & total active losses
    total_loss = 0.0
    branch_flows = []
    for br in branches:
        i, j = br.from_bus, br.to_bus
        vi = complex(V[i] * math.cos(theta[i]), V[i] * math.sin(theta[i]))
        vj = complex(V[j] * math.cos(theta[j]), V[j] * math.sin(theta[j]))
        yff, yft, ytf, ytt = _branch_admittances(br)
        i_ij = vi * yff + vj * yft
        i_ji = vi * ytf + vj * ytt
        s_ij = vi * i_ij.conjugate()
        s_ji = vj * i_ji.conjugate()
        p_loss = s_ij.real + s_ji.real
        total_loss += p_loss
        branch_flows.append({
            "from_bus": i,
            "to_bus": j,
            "p_from_pu": round(s_ij.real, 8),
            "q_from_pu": round(s_ij.imag, 8),
            "p_loss_pu": round(p_loss, 8),
        })

    return {
        "converged": converged,
        "iterations": iters,
        "max_mismatch_pu": max_mismatch,
        "vm_pu": [round(v, 6) for v in V],
        "angles_deg": [round(math.degrees(a), 6) for a in theta],
        "branch_flows": branch_flows,
        "total_losses_pu": round(total_loss, 8),
    }


def ieee_5bus_benchmark() -> tuple[list[BusSpec], list[BranchSpec]]:
    """Classic Stagg & El-Abiad 5-bus benchmark network (100 MVA base)."""
    buses = [
        BusSpec(0, "North Slack", "SLACK", v_pu=1.06, angle_rad=0.0),
        BusSpec(1, "South Gen", "PV", v_pu=1.00, p_gen_pu=0.40, p_load_pu=0.20, q_load_pu=0.10),
        BusSpec(2, "Lake Load", "PQ", p_load_pu=0.45, q_load_pu=0.15),
        BusSpec(3, "Main Load", "PQ", p_load_pu=0.40, q_load_pu=0.05),
        BusSpec(4, "Elm Load", "PQ", p_load_pu=0.60, q_load_pu=0.10),
    ]
    branches = [
        BranchSpec(0, 1, 0.02, 0.06, 0.06),
        BranchSpec(0, 2, 0.08, 0.24, 0.05),
        BranchSpec(1, 2, 0.06, 0.18, 0.04),
        BranchSpec(1, 3, 0.06, 0.18, 0.04),
        BranchSpec(1, 4, 0.04, 0.12, 0.03),
        BranchSpec(2, 3, 0.01, 0.03, 0.02),
        BranchSpec(3, 4, 0.08, 0.24, 0.05),
    ]
    return buses, branches


def pv_nose_curve(
    buses: Sequence[BusSpec],
    branches: Sequence[BranchSpec],
    monitored_bus: int = 4,
    step: float = 0.25,
    max_lambda: float = 6.0,
) -> list[dict[str, float]]:
    """Trace voltage stability PV curve by scaling all loads by factor lambda."""
    curve: list[dict[str, float]] = []
    lam = 1.0
    while lam <= max_lambda + 1e-9:
        scaled = [
            BusSpec(
                b.bus_id, b.name, b.bus_type, b.v_pu, b.angle_rad,
                b.p_gen_pu, b.q_gen_pu, b.p_load_pu * lam, b.q_load_pu * lam,
            )
            for b in buses
        ]
        try:
            res = solve_ac_newton_raphson(scaled, branches, tol=1e-9, max_iter=25)
        except ValueError:
            break
        if not res["converged"] or res["vm_pu"][monitored_bus] < 0.5:
            break
        curve.append({
            "lambda": round(lam, 4),
            "v_monitored_pu": res["vm_pu"][monitored_bus],
            "total_losses_pu": res["total_losses_pu"],
        })
        lam += step
    return curve


def compute_thd_ieee519(fundamental_rms: float, harmonics_rms: dict[int, float], limit_pct: float = 8.0) -> dict:
    """Compute IEEE 519 / NRS 048-2 Total Harmonic Distortion (THD) & individual harmonic ratios."""
    if fundamental_rms <= 0:
        raise ValueError("fundamental_rms must be positive")
    sq_sum = sum(v * v for h, v in harmonics_rms.items() if h >= 2)
    thd_pct = 100.0 * math.sqrt(sq_sum) / fundamental_rms
    individual_pct = {h: round(100.0 * abs(v) / fundamental_rms, 4) for h, v in sorted(harmonics_rms.items()) if h >= 2}
    return {
        "thd_pct": round(thd_pct, 4),
        "limit_pct": limit_pct,
        "compliant": thd_pct <= limit_pct,
        "individual_harmonic_pct": individual_pct,
    }
