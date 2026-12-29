"""Unit tests for South African IBT & Eskom-Style TOU Tariff Calculator."""

from __future__ import annotations

import unittest

from ee_sim_lab.sa_tariffs import (
    IBTBlock,
    TOUSchedule,
    calculate_ibt_bill_zar,
    calculate_tou_daily_bill_zar,
)


class TestSATariffs(unittest.TestCase):
    def test_residential_ibt_two_tier_calculation_with_15pct_vat(self) -> None:
        blocks = [
            IBTBlock(upper_kwh=600.0, rate_zar_per_kwh=2.80),
            IBTBlock(upper_kwh=None, rate_zar_per_kwh=3.60),
        ]
        # 750 kWh = 600*2.80 (1680) + 150*3.60 (540) = 2220 + 250 fixed = 2470 ex VAT
        bill = calculate_ibt_bill_zar(750.0, blocks, fixed_monthly_zar=250.0, vat_rate=0.15)
        self.assertAlmostEqual(bill["energy_zar"], 2220.0, places=2)
        self.assertAlmostEqual(bill["ex_vat_zar"], 2470.0, places=2)
        self.assertAlmostEqual(bill["vat_zar"], 370.50, places=2)
        self.assertAlmostEqual(bill["total_inc_vat_zar"], 2840.50, places=2)

    def test_tou_load_shifting_from_peak_to_offpeak_reduces_bill(self) -> None:
        sched = TOUSchedule(peak_zar_per_kwh=5.20, standard_zar_per_kwh=2.10, offpeak_zar_per_kwh=1.15)
        peak_heavy = [0.5] * 24
        peak_heavy[18] = 6.0  # 18:00 evening peak geyser/stove
        shifted = [0.5] * 24
        shifted[2] = 6.0  # 02:00 off-peak load shift

        b_peak = calculate_tou_daily_bill_zar(peak_heavy, sched)
        b_shift = calculate_tou_daily_bill_zar(shifted, sched)
        self.assertLess(b_shift["total_energy_zar"], b_peak["total_energy_zar"])
        # Exact unrounded saving = (6.0 - 0.5) * (5.20 - 1.15) = 22.275 ZAR (22.27-22.28 after 2dp rounding)
        self.assertAlmostEqual(b_peak["total_energy_zar"] - b_shift["total_energy_zar"], 22.275, delta=0.01)


if __name__ == "__main__":
    unittest.main()
