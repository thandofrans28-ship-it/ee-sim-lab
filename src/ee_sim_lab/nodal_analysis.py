"""Modified Nodal Analysis (MNA) Linear DC & AC Phasor Circuit Solver.

Solves arbitrary linear networks of:
- Resistors (R), Capacitors (C), Inductors (L)
- Independent current sources (I_src)
- Independent voltage sources (V_src, stamped via MNA augmented rows/columns)

Node 0 is the reference ground (V_0 = 0). Supports both DC (freq_hz = 0) and
steady-state AC phasor analysis (freq_hz > 0, complex admittance stamping).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Resistor:
    n1: int
    n2: int
    ohms: float


@dataclass(frozen=True)
class Capacitor:
    n1: int
    n2: int
    farads: float


@dataclass(frozen=True)
class Inductor:
    n1: int
    n2: int
    henries: float


@dataclass(frozen=True)
class CurrentSource:
    n_from: int  # current flows from n_from -> n_to
    n_to: int
    current_a: complex


@dataclass(frozen=True)
class VoltageSource:
    n_pos: int
    n_neg: int
    voltage_v: complex


@dataclass(frozen=True)
class MNAResult:
    node_voltages: dict[int, complex]  # includes node 0 = 0+0j
    source_currents_a: list[complex]  # current leaving n_pos of each VoltageSource


def _solve_complex_linear(a: list[list[complex]], b: list[complex]) -> list[complex]:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-15:
            raise ValueError("Singular MNA matrix: check floating nodes or voltage-source loops")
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


def solve_mna_circuit(
    n_nodes: int,
    *,
    resistors: list[Resistor] = (),
    capacitors: list[Capacitor] = (),
    inductors: list[Inductor] = (),
    current_sources: list[CurrentSource] = (),
    voltage_sources: list[VoltageSource] = (),
    freq_hz: float = 0.0,
) -> MNAResult:
    """Solve linear circuit using Modified Nodal Analysis at DC (freq_hz=0) or AC (freq_hz>0)."""
    if n_nodes < 1:
        raise ValueError("n_nodes (excluding ground 0) must be >= 1")
    if freq_hz < 0:
        raise ValueError("freq_hz must be non-negative")

    n_v = len(voltage_sources)
    size = n_nodes + n_v
    a: list[list[complex]] = [[0j] * size for _ in range(size)]
    rhs: list[complex] = [0j] * size

    def stamp_admittance(n1: int, n2: int, y: complex) -> None:
        if n1 > 0:
            a[n1 - 1][n1 - 1] += y
        if n2 > 0:
            a[n2 - 1][n2 - 1] += y
        if n1 > 0 and n2 > 0:
            a[n1 - 1][n2 - 1] -= y
            a[n2 - 1][n1 - 1] -= y

    w = 2.0 * math.pi * freq_hz
    for r in resistors:
        if r.ohms <= 0:
            raise ValueError("Resistor ohms must be positive")
        stamp_admittance(r.n1, r.n2, complex(1.0 / r.ohms, 0.0))

    for c in capacitors:
        if c.farads < 0:
            raise ValueError("Capacitor farads must be non-negative")
        if w > 0:
            stamp_admittance(c.n1, c.n2, complex(0.0, w * c.farads))

    for ind in inductors:
        if ind.henries <= 0:
            raise ValueError("Inductor henries must be positive")
        if w > 0:
            stamp_admittance(ind.n1, ind.n2, complex(0.0, -1.0 / (w * ind.henries)))
        else:
            # At DC, ideal inductor is a short circuit (large conductance approximation avoided; require AC or tiny R)
            raise ValueError("Ideal inductor at DC (freq_hz=0) requires series resistance or freq_hz > 0")

    for isrc in current_sources:
        if isrc.n_from > 0:
            rhs[isrc.n_from - 1] -= isrc.current_a
        if isrc.n_to > 0:
            rhs[isrc.n_to - 1] += isrc.current_a

    for idx, vsrc in enumerate(voltage_sources):
        row = n_nodes + idx
        if vsrc.n_pos > 0:
            a[row][vsrc.n_pos - 1] += 1.0
            a[vsrc.n_pos - 1][row] += 1.0
        if vsrc.n_neg > 0:
            a[row][vsrc.n_neg - 1] -= 1.0
            a[vsrc.n_neg - 1][row] -= 1.0
        rhs[row] = vsrc.voltage_v

    sol = _solve_complex_linear(a, rhs)
    voltages = {0: 0j}
    for i in range(1, n_nodes + 1):
        voltages[i] = sol[i - 1]
    v_currents = [-sol[n_nodes + idx] for idx in range(n_v)]
    return MNAResult(node_voltages=voltages, source_currents_a=v_currents)
