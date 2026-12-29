"""Unit tests for Modified Nodal Analysis (MNA) DC & AC Phasor Circuit Solver."""

from __future__ import annotations

import math
import unittest

from ee_sim_lab.nodal_analysis import (
    Capacitor,
    CurrentSource,
    Inductor,
    Resistor,
    VoltageSource,
    solve_mna_circuit,
)


class TestNodalAnalysis(unittest.TestCase):
    def test_dc_voltage_divider_and_current_conservation(self) -> None:
        # 12 V source -> R1=2 Ohm (node 1->2) -> R2=4 Ohm (node 2->0)
        res = solve_mna_circuit(
            n_nodes=2,
            resistors=[Resistor(1, 2, 2.0), Resistor(2, 0, 4.0)],
            voltage_sources=[VoltageSource(1, 0, 12.0)],
        )
        self.assertAlmostEqual(res.node_voltages[1].real, 12.0, places=9)
        self.assertAlmostEqual(res.node_voltages[2].real, 8.0, places=9)
        # Current leaving 12 V source = 12 / (2+4) = 2.0 A
        self.assertAlmostEqual(res.source_currents_a[0].real, 2.0, places=9)

    def test_ac_rc_lowpass_exact_minus_3db_at_cutoff(self) -> None:
        # R = 1000 Ohm, C = 1/(2*pi*1000*100) F => fc = 100 Hz => |V_out/V_in| = 1/sqrt(2), phase = -45 deg
        r_val = 1000.0
        fc = 100.0
        c_val = 1.0 / (2.0 * math.pi * r_val * fc)
        res = solve_mna_circuit(
            n_nodes=2,
            resistors=[Resistor(1, 2, r_val)],
            capacitors=[Capacitor(2, 0, c_val)],
            voltage_sources=[VoltageSource(1, 0, 1.0 + 0j)],
            freq_hz=fc,
        )
        v_out = res.node_voltages[2]
        self.assertAlmostEqual(abs(v_out), 1.0 / math.sqrt(2.0), places=9)
        self.assertAlmostEqual(math.degrees(math.atan2(v_out.imag, v_out.real)), -45.0, places=6)

    def test_ac_parallel_rlc_resonance_impedance_equals_r(self) -> None:
        # At f0 = 1/(2*pi*sqrt(LC)), parallel L & C admittances cancel -> V = I * R
        l_val = 0.01
        c_val = 1e-4
        f0 = 1.0 / (2.0 * math.pi * math.sqrt(l_val * c_val))
        res = solve_mna_circuit(
            n_nodes=1,
            resistors=[Resistor(1, 0, 50.0)],
            inductors=[Inductor(1, 0, l_val)],
            capacitors=[Capacitor(1, 0, c_val)],
            current_sources=[CurrentSource(0, 1, 2.0 + 0j)],
            freq_hz=f0,
        )
        self.assertAlmostEqual(res.node_voltages[1].real, 100.0, places=6)
        self.assertAlmostEqual(res.node_voltages[1].imag, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
