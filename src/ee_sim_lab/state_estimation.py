"""Weighted Least Squares (WLS) Power-System State Estimation & Bad-Data Detection.

Implements standard SCADA Energy Management System (EMS) DC State Estimation:
- Measurement model: z = H * x + e, with diagonal covariance R = diag(sigma^2)
- Normal equations: (H^T R^-1 H) x_hat = H^T R^-1 z (Gauss-Newton WLS)
- Redundancy & degrees of freedom: dof = m - n
- Weighted sum of squared residuals: J(x_hat) = sum(((z_i - h_i(x_hat)) / sigma_i)^2)
- Chi-squared bad-data detection and Largest Normalized Residual (r_N_max)
  identification using the residual sensitivity matrix S = I - H (H^T R^-1 H)^-1 H^T R^-1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Measurement:
    """A single SCADA telemetry measurement (power flow or bus injection)."""

    label: str
    kind: str  # "flow" or "injection"
    from_bus: int  # 0-based bus index (bus 0 is slack with theta_0 = 0)
    to_bus: int | None  # required for "flow", None for "injection"
    value_pu: float
    sigma_pu: float = 0.01


@dataclass(frozen=True)
class Branch:
    from_bus: int
    to_bus: int
    x_pu: float  # series reactance (pu)


@dataclass(frozen=True)
class StateEstimateResult:
    angles_rad: list[float]  # bus voltage angles (bus 0 = 0.0 rad)
    estimated_z: list[float]
    residuals: list[float]
    normalized_residuals: list[float]
    objective_j: float
    dof: int
    largest_nr_index: int
    largest_nr_value: float
    bad_data_suspected: bool


def _solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-14:
            raise ValueError("Singular gain matrix: system is unobservable")
        m[col], m[piv] = m[piv], m[col]
        div = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= div
        for r in range(n):
            if r != col:
                fac = m[r][col]
                for j in range(col, n + 1):
                    m[r][j] -= fac * m[col][j]
    return [m[i][n] for i in range(n)]


def _invert_matrix(a: list[list[float]]) -> list[list[float]]:
    n = len(a)
    cols = []
    for i in range(n):
        e = [1.0 if j == i else 0.0 for j in range(n)]
        cols.append(_solve_linear(a, e))
    return [[cols[c][r] for c in range(n)] for r in range(n)]


def build_dc_jacobian(
    n_buses: int,
    branches: list[Branch],
    measurements: list[Measurement],
) -> list[list[float]]:
    """Build m x (n_buses - 1) DC measurement Jacobian H (bus 0 is slack)."""
    n_states = n_buses - 1
    if n_states <= 0:
        raise ValueError("Network must have at least 2 buses")

    # Build bus susceptance map for flows and injections
    b_map: dict[tuple[int, int], float] = {}
    for br in branches:
        if br.x_pu <= 0:
            raise ValueError("Branch reactance must be positive")
        b = 1.0 / br.x_pu
        b_map[(br.from_bus, br.to_bus)] = b_map.get((br.from_bus, br.to_bus), 0.0) + b
        b_map[(br.to_bus, br.from_bus)] = b_map.get((br.to_bus, br.from_bus), 0.0) + b

    h_mat: list[list[float]] = []
    for meas in measurements:
        row = [0.0] * n_states
        if meas.kind == "flow":
            if meas.to_bus is None:
                raise ValueError(f"Flow measurement {meas.label} requires to_bus")
            b = b_map.get((meas.from_bus, meas.to_bus), 0.0)
            if b == 0.0:
                raise ValueError(f"No branch between {meas.from_bus} and {meas.to_bus}")
            # P_ij = b_ij * (theta_i - theta_j)
            if meas.from_bus > 0:
                row[meas.from_bus - 1] += b
            if meas.to_bus > 0:
                row[meas.to_bus - 1] -= b
        elif meas.kind == "injection":
            i = meas.from_bus
            for br in branches:
                b = 1.0 / br.x_pu
                if br.from_bus == i:
                    if i > 0:
                        row[i - 1] += b
                    if br.to_bus > 0:
                        row[br.to_bus - 1] -= b
                elif br.to_bus == i:
                    if i > 0:
                        row[i - 1] += b
                    if br.from_bus > 0:
                        row[br.from_bus - 1] -= b
        else:
            raise ValueError(f"Unsupported measurement kind: {meas.kind}")
        h_mat.append(row)
    return h_mat


def solve_dc_wls_state_estimation(
    n_buses: int,
    branches: list[Branch],
    measurements: list[Measurement],
    bad_data_nr_threshold: float = 3.0,
) -> StateEstimateResult:
    """Solve WLS DC state estimation and compute normalized residuals for bad-data ID."""
    m = len(measurements)
    n = n_buses - 1
    if m < n:
        raise ValueError(f"Underdetermined system: {m} measurements for {n} states")

    h = build_dc_jacobian(n_buses, branches, measurements)
    w = [1.0 / (meas.sigma_pu ** 2) for meas in measurements]
    z = [meas.value_pu for meas in measurements]

    # Gain matrix G = H^T W H
    g_mat = [[0.0] * n for _ in range(n)]
    rhs = [0.0] * n
    for k in range(m):
        wk = w[k]
        hk = h[k]
        for i in range(n):
            rhs[i] += hk[i] * wk * z[k]
            for j in range(n):
                g_mat[i][j] += hk[i] * wk * hk[j]

    x_hat = _solve_linear(g_mat, rhs)
    g_inv = _invert_matrix(g_mat)

    z_hat = [sum(h[k][j] * x_hat[j] for j in range(n)) for k in range(m)]
    residuals = [z[k] - z_hat[k] for k in range(m)]
    obj_j = sum((residuals[k] / measurements[k].sigma_pu) ** 2 for k in range(m))

    # Residual covariance diagonal: Omega_kk = R_kk - (H G^-1 H^T)_kk
    norm_res: list[float] = []
    for k in range(m):
        hk = h[k]
        h_ginv_ht_kk = sum(hk[i] * g_inv[i][j] * hk[j] for i in range(n) for j in range(n))
        omega_kk = (measurements[k].sigma_pu ** 2) - h_ginv_ht_kk
        if omega_kk > 1e-12:
            norm_res.append(abs(residuals[k]) / math.sqrt(omega_kk))
        else:
            norm_res.append(0.0)

    max_idx = max(range(m), key=lambda k: norm_res[k])
    max_nr = norm_res[max_idx]

    return StateEstimateResult(
        angles_rad=[0.0] + x_hat,
        estimated_z=z_hat,
        residuals=residuals,
        normalized_residuals=norm_res,
        objective_j=obj_j,
        dof=m - n,
        largest_nr_index=max_idx,
        largest_nr_value=max_nr,
        bad_data_suspected=max_nr > bad_data_nr_threshold,
    )
