"""Unit tests for COPT Generation Adequacy (LOLP, LOLE, EENS)."""

from __future__ import annotations

import unittest

from ee_sim_lab.reliability_adequacy import (
    GeneratingUnit,
    build_copt,
    evaluate_adequacy,
)


class TestReliabilityAdequacy(unittest.TestCase):
    def test_copt_probabilities_sum_to_one_and_match_billinton_example(self) -> None:
        # Classic Billinton & Allan 3-unit example: 2x25 MW (FOR=0.01), 1x50 MW (FOR=0.02)
        units = [
            GeneratingUnit("U1", 25, 0.01),
            GeneratingUnit("U2", 25, 0.01),
            GeneratingUnit("U3", 50, 0.02),
        ]
        copt = build_copt(units)
        self.assertAlmostEqual(sum(r.individual_prob for r in copt), 1.0, places=12)
        self.assertAlmostEqual(copt[0].cumulative_prob, 1.0, places=12)
        # P(0 MW outage) = 0.99 * 0.99 * 0.98 = 0.960498
        self.assertAlmostEqual(copt[0].individual_prob, 0.99 * 0.99 * 0.98, places=10)
        # P(100 MW outage) = 0.01 * 0.01 * 0.02 = 2e-6
        self.assertAlmostEqual(copt[-1].individual_prob, 2e-6, places=12)

    def test_adding_peaking_unit_strictly_reduces_lole_and_eens(self) -> None:
        base_fleet = [
            GeneratingUnit("Coal_1", 100, 0.15),
            GeneratingUnit("Coal_2", 100, 0.15),
            GeneratingUnit("Coal_3", 100, 0.15),
        ]
        augmented_fleet = base_fleet + [GeneratingUnit("BESS_Peaker", 50, 0.02)]
        loads = [180.0, 210.0, 240.0, 260.0, 280.0, 250.0, 220.0, 190.0]

        res_base = evaluate_adequacy(base_fleet, loads)
        res_aug = evaluate_adequacy(augmented_fleet, loads)

        self.assertLess(res_aug.lole_hours_per_period, res_base.lole_hours_per_period)
        self.assertLess(res_aug.eens_mwh_per_period, res_base.eens_mwh_per_period)
        self.assertGreater(res_aug.reserve_margin_pct, res_base.reserve_margin_pct)


if __name__ == "__main__":
    unittest.main()
