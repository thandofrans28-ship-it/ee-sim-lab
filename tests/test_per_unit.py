"""Unit tests for 3-Phase Per-Unit Base & Change-of-Base Converter."""

from __future__ import annotations

import unittest

from ee_sim_lab.per_unit import PerUnitBase, change_impedance_base


class TestPerUnit(unittest.TestCase):
    def test_100mva_132kv_base_and_roundtrip_conversion(self) -> None:
        base = PerUnitBase(s_base_mva=100.0, v_ll_base_kv=132.0)
        self.assertAlmostEqual(base.z_base_ohm, (132.0 ** 2) / 100.0, places=9)
        z_ohm = complex(4.5, 22.0)
        self.assertAlmostEqual(base.pu_to_ohm(base.ohm_to_pu(z_ohm)), z_ohm, places=10)

    def test_change_of_base_preserves_physical_ohms(self) -> None:
        # 50 MVA, 11 kV generator with X'' = j0.15 pu -> 100 MVA, 11.5 kV system base
        old_b = PerUnitBase(50.0, 11.0)
        new_b = PerUnitBase(100.0, 11.5)
        x_old = complex(0.0, 0.15)
        x_new = change_impedance_base(x_old, old_b, new_b)
        self.assertAlmostEqual(old_b.pu_to_ohm(x_old), new_b.pu_to_ohm(x_new), places=10)

    def test_transformer_zone_propagation(self) -> None:
        gen_zone = PerUnitBase(100.0, 11.0)
        tx_zone = gen_zone.propagate_across_transformer(11.0, 400.0)
        self.assertAlmostEqual(tx_zone.s_base_mva, 100.0, places=9)
        self.assertAlmostEqual(tx_zone.v_ll_base_kv, 400.0, places=9)


if __name__ == "__main__":
    unittest.main()
