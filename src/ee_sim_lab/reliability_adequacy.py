"""Probabilistic Generation Adequacy: Capacity Outage Probability Table (COPT).

Computes exact discrete convolution of independent generating units with forced
outage rates (FOR), yielding standard IEEE / utility adequacy indices:
- LOLP: Loss of Load Probability (probability available capacity < load)
- LOLE: Loss of Load Expectation (hours/year across a load duration profile)
- EENS: Expected Energy Not Supplied (MWh/year)
- Reserve Margin (%)

Reference: Billinton & Allan, *Reliability Evaluation of Power Systems* (2nd ed.).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GeneratingUnit:
    name: str
    capacity_mw: int  # integer MW for exact discrete COPT convolution
    forced_outage_rate: float  # FOR in [0, 1]

    def __post_init__(self) -> None:
        if self.capacity_mw <= 0:
            raise ValueError(f"Unit {self.name}: capacity_mw must be positive integer")
        if not (0.0 <= self.forced_outage_rate <= 1.0):
            raise ValueError(f"Unit {self.name}: forced_outage_rate must be in [0, 1]")


@dataclass(frozen=True)
class COPTEntry:
    outage_mw: int
    available_mw: int
    individual_prob: float
    cumulative_prob: float  # P(outage >= outage_mw)


@dataclass(frozen=True)
class AdequacyIndices:
    installed_capacity_mw: int
    peak_load_mw: float
    reserve_margin_pct: float
    peak_lolp: float
    lole_hours_per_period: float
    eens_mwh_per_period: float
    copt_states: int


def build_copt(units: list[GeneratingUnit]) -> list[COPTEntry]:
    """Build exact discrete Capacity Outage Probability Table via recursive convolution."""
    if not units:
        raise ValueError("At least one generating unit is required")

    total_cap = sum(u.capacity_mw for u in units)
    dist: dict[int, float] = {0: 1.0}

    for u in units:
        q = u.forced_outage_rate
        p = 1.0 - q
        nxt: dict[int, float] = {}
        for out_mw, prob in dist.items():
            if p > 0.0:
                nxt[out_mw] = nxt.get(out_mw, 0.0) + prob * p
            if q > 0.0:
                nxt[out_mw + u.capacity_mw] = nxt.get(out_mw + u.capacity_mw, 0.0) + prob * q
        dist = nxt

    outages_desc = sorted(dist.keys(), reverse=True)
    cum = 0.0
    cum_map: dict[int, float] = {}
    for o in outages_desc:
        cum += dist[o]
        cum_map[o] = min(1.0, cum)

    return [
        COPTEntry(
            outage_mw=o,
            available_mw=total_cap - o,
            individual_prob=dist[o],
            cumulative_prob=cum_map[o],
        )
        for o in sorted(dist.keys())
    ]


def evaluate_adequacy(
    units: list[GeneratingUnit],
    hourly_loads_mw: list[float],
) -> AdequacyIndices:
    """Compute LOLP, LOLE (hours), and EENS (MWh) across an hourly load series."""
    if not hourly_loads_mw:
        raise ValueError("hourly_loads_mw must not be empty")

    copt = build_copt(units)
    installed = sum(u.capacity_mw for u in units)
    peak_load = max(hourly_loads_mw)
    reserve_margin = ((installed - peak_load) / peak_load) * 100.0 if peak_load > 0 else 0.0

    lole = 0.0
    eens = 0.0
    peak_lolp = 0.0

    for load in hourly_loads_mw:
        if load < 0:
            raise ValueError("Load values must be non-negative")
        lolp_h = 0.0
        eens_h = 0.0
        for row in copt:
            if row.available_mw < load:
                lolp_h += row.individual_prob
                eens_h += (load - row.available_mw) * row.individual_prob
        lole += lolp_h
        eens += eens_h
        if load == peak_load:
            peak_lolp = max(peak_lolp, lolp_h)

    return AdequacyIndices(
        installed_capacity_mw=installed,
        peak_load_mw=peak_load,
        reserve_margin_pct=reserve_margin,
        peak_lolp=peak_lolp,
        lole_hours_per_period=lole,
        eens_mwh_per_period=eens,
        copt_states=len(copt),
    )
