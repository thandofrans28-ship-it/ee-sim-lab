"""Verification tests for 24-hour TOU microgrid BESS dispatch & energy conservation."""

from __future__ import annotations

import unittest

from ee_sim_lab.microgrid_dispatch import MicrogridBessConfig, simulate_microgrid_tou_dispatch


class TestMicrogridDispatch(unittest.TestCase):
    def test_tou_arbitrage_reduces_bill_and_conserves_energy_strictly(self) -> None:
        # Typical residential profile with morning & evening peaks during TOU peak hours
        load_kw = [
            0.8, 0.8, 0.8, 0.8, 0.9, 1.2,
            2.0, 3.5, 3.2, 2.5, 1.5, 1.2,
            1.2, 1.2, 1.3, 1.6, 2.2, 3.0,
            4.5, 4.2, 2.8, 1.8, 1.1, 0.9,
        ]
        pv_kw = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.2, 0.8, 1.8, 2.8, 3.4, 3.8,
            3.9, 3.6, 2.9, 1.9, 0.8, 0.1,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
        cfg = MicrogridBessConfig(soc_init_frac=0.25)
        naive = simulate_microgrid_tou_dispatch(load_kw, pv_kw, cfg=cfg, tou_arbitrage=False)
        smart = simulate_microgrid_tou_dispatch(load_kw, pv_kw, cfg=cfg, tou_arbitrage=True)

        self.assertLess(naive["energy_balance_residual_kwh"], 1e-12)
        self.assertLess(smart["energy_balance_residual_kwh"], 1e-12)
        self.assertLess(smart["bill_zar"], naive["bill_zar"])


if __name__ == "__main__":
    unittest.main()
