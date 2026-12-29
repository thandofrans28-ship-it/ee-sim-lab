"""Unit tests for Synchronous Generator Capability Curve & Equal-Area Criterion."""

from __future__ import annotations

import unittest

from ee_sim_lab.synchronous_machine import (
    equal_area_critical_clearing,
    generator_capability_curve,
)


class TestSynchronousMachine(unittest.TestCase):
    def test_equal_area_criterion_classic_50hz_generator(self) -> None:
        # Classic Saadat/Kundur single-machine infinite-bus benchmark
        res = equal_area_critical_clearing(
            p_mech_pu=0.8,
            e_prime_pu=1.1,
            v_inf_pu=1.0,
            x_pre_pu=0.45,
            x_post_pu=0.55,
            h_inertia_s=5.0,
            f_hz=50.0,
        )
        self.assertTrue(res.stable_post_fault)
        self.assertGreater(res.delta_cr_deg, res.delta_0_deg)
        self.assertLess(res.delta_cr_deg, res.delta_max_deg)
        assert res.critical_clearing_time_est_s is not None
        self.assertGreater(res.critical_clearing_time_est_s, 0.10)
        self.assertLess(res.critical_clearing_time_est_s, 0.40)

    def test_higher_inertia_increases_critical_clearing_time(self) -> None:
        low_h = equal_area_critical_clearing(0.8, 1.1, 1.0, 0.45, 0.55, h_inertia_s=3.0)
        high_h = equal_area_critical_clearing(0.8, 1.1, 1.0, 0.45, 0.55, h_inertia_s=6.0)
        assert low_h.critical_clearing_time_est_s is not None
        assert high_h.critical_clearing_time_est_s is not None
        # t_cr scales with sqrt(H) => sqrt(2) ratio
        self.assertAlmostEqual(
            high_h.critical_clearing_time_est_s / low_h.critical_clearing_time_est_s,
            2.0 ** 0.5,
            places=6,
        )

    def test_generator_capability_curve_respects_mva_limit(self) -> None:
        pts = generator_capability_curve(s_rated_pu=1.0, e_f_max_pu=1.8, v_t_pu=1.0, x_s_pu=1.2)
        self.assertEqual(len(pts), 11)
        for pt in pts:
            self.assertLessEqual(pt.p_pu ** 2 + pt.q_max_pu ** 2, 1.0 + 1e-9)
            self.assertGreaterEqual(pt.q_max_pu, pt.q_min_pu)


if __name__ == "__main__":
    unittest.main()
