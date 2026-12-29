"""Economic Dispatch with Generator Limits & Kron B-Coefficient Transmission Losses.

Solves the classical Power-System Economic Dispatch problem:
    min  sum_i (a_i + b_i * P_i + c_i * P_i^2)
    s.t. sum_i P_i = P_demand + P_loss(P)
         P_min_i <= P_i <= P_max_i

Uses exact lambda-iteration with generator limit clamping and optional diagonal
Kron transmission loss coefficients B_ii (P_loss = sum_i B_ii * P_i^2, penalty
factor PF_i = 1 / (1 - 2 * B_ii * P_i)).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThermalUnit:
    """Thermal generator with quadratic fuel cost curve C(P) = a + b*P + c*P^2."""

    name: str
    a: float  # fixed cost (currency/h)
    b: float  # linear marginal cost (currency/MWh)
    c: float  # quadratic cost coefficient (currency/MW^2/h), > 0
    p_min_mw: float
    p_max_mw: float
    b_loss_per_mw: float = 0.0  # diagonal Kron loss coefficient B_ii (1/MW)

    def __post_init__(self) -> None:
        if self.c <= 0:
            raise ValueError(f"Unit {self.name}: quadratic coefficient c must be > 0")
        if self.p_min_mw < 0 or self.p_max_mw < self.p_min_mw:
            raise ValueError(f"Unit {self.name}: invalid P_min/P_max bounds")
        if self.b_loss_per_mw < 0:
            raise ValueError(f"Unit {self.name}: b_loss_per_mw must be >= 0")

    def cost(self, p_mw: float) -> float:
        return self.a + self.b * p_mw + self.c * (p_mw ** 2)

    def incremental_cost(self, p_mw: float) -> float:
        return self.b + 2.0 * self.c * p_mw

    def penalty_factor(self, p_mw: float) -> float:
        denom = 1.0 - 2.0 * self.b_loss_per_mw * p_mw
        if denom <= 0.05:
            raise ValueError(f"Unit {self.name}: excessive loss factor at P={p_mw} MW")
        return 1.0 / denom


@dataclass(frozen=True)
class EconomicDispatchResult:
    lambda_marginal: float  # system marginal cost (currency/MWh)
    dispatch_mw: dict[str, float]
    total_generation_mw: float
    total_losses_mw: float
    demand_mw: float
    total_cost_per_h: float
    iterations: int
    converged: bool


def solve_economic_dispatch(
    units: list[ThermalUnit],
    demand_mw: float,
    tol_mw: float = 1e-6,
    max_iter: int = 200,
) -> EconomicDispatchResult:
    """Solve economic dispatch with generator bounds and optional Kron losses."""
    if not units:
        raise ValueError("At least one generating unit is required")
    if demand_mw < 0:
        raise ValueError("demand_mw must be non-negative")

    min_cap = sum(u.p_min_mw for u in units)
    max_cap = sum(u.p_max_mw for u in units)
    if demand_mw < min_cap - tol_mw:
        raise ValueError(f"Demand {demand_mw} MW is below fleet minimum {min_cap} MW")
    if demand_mw > max_cap + tol_mw:
        raise ValueError(f"Demand {demand_mw} MW exceeds fleet maximum {max_cap} MW")

    # Bracket lambda cleanly over all units' incremental cost ranges
    lam_lo = min(u.incremental_cost(u.p_min_mw) for u in units) * 0.5
    lam_hi = max(u.incremental_cost(u.p_max_mw) * u.penalty_factor(u.p_max_mw) for u in units) * 2.0

    def dispatch_for_lambda(lam: float) -> tuple[list[float], float]:
        powers: list[float] = []
        losses = 0.0
        for u in units:
            # From (b + 2*c*P) / (1 - 2*B*P) = lam  =>  P = (lam - b) / (2*(c + lam*B))
            denom = 2.0 * (u.c + lam * u.b_loss_per_mw)
            p_unc = (lam - u.b) / denom if denom > 0 else u.p_min_mw
            p = max(u.p_min_mw, min(u.p_max_mw, p_unc))
            powers.append(p)
            losses += u.b_loss_per_mw * (p ** 2)
        return powers, losses

    lam = 0.5 * (lam_lo + lam_hi)
    powers: list[float] = [u.p_min_mw for u in units]
    losses = 0.0
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        lam = 0.5 * (lam_lo + lam_hi)
        powers, losses = dispatch_for_lambda(lam)
        mismatch = sum(powers) - (demand_mw + losses)
        if abs(mismatch) <= tol_mw:
            converged = True
            break
        if mismatch < 0:
            lam_lo = lam
        else:
            lam_hi = lam

    total_gen = sum(powers)
    total_cost = sum(u.cost(p) for u, p in zip(units, powers))
    return EconomicDispatchResult(
        lambda_marginal=lam,
        dispatch_mw={u.name: p for u, p in zip(units, powers)},
        total_generation_mw=total_gen,
        total_losses_mw=losses,
        demand_mw=demand_mw,
        total_cost_per_h=total_cost,
        iterations=iters,
        converged=converged,
    )
