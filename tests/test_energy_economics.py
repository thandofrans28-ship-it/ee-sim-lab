"""Unit tests for Energy Economics (LCOE, LCOS, CRF & Discounted Payback)."""

from __future__ import annotations

import unittest

from ee_sim_lab.energy_economics import (
    capital_recovery_factor,
    compute_lcoe,
    compute_lcos,
    discounted_payback_years,
)


class TestEnergyEconomics(unittest.TestCase):
    def test_zero_discount_rate_crf_equals_inverse_lifetime(self) -> None:
        self.assertAlmostEqual(capital_recovery_factor(0.0, 20), 0.05, places=12)

    def test_rooftop_solar_pv_lcoe_and_discounted_payback(self) -> None:
        # 10 kWp SA commercial PV: R140,000 capex, R2,000/yr O&M, 16,500 kWh/yr
        res = compute_lcoe(140_000.0, 2_000.0, 16_500.0, discount_rate=0.09, lifetime_years=20)
        self.assertGreater(res.lcoe_zar_per_kwh, 0.80)
        self.assertLess(res.lcoe_zar_per_kwh, 1.50)

        # At R2.80/kWh avoided Eskom tariff => ~R44,200/yr net saving -> payback ~4 years
        pb = discounted_payback_years(140_000.0, 16_500.0 * 2.80 - 2_000.0, discount_rate=0.09)
        assert pb is not None
        self.assertGreater(pb, 3.0)
        self.assertLess(pb, 5.0)

    def test_lcos_increases_when_round_trip_efficiency_drops(self) -> None:
        lcos_hi = compute_lcos(120_000.0, 1_500.0, 5_000.0, charging_price_zar_per_kwh=1.10, round_trip_efficiency=0.90)
        lcos_lo = compute_lcos(120_000.0, 1_500.0, 5_000.0, charging_price_zar_per_kwh=1.10, round_trip_efficiency=0.75)
        self.assertGreater(lcos_lo, lcos_hi)


if __name__ == "__main__":
    unittest.main()
