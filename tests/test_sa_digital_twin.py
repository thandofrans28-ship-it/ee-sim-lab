"""Verification tests for the simplified South African Energy Digital Twin."""

from __future__ import annotations

import unittest

from ee_sim_lab.sa_digital_twin import SAGridScenario, simulate_sa_24h_dispatch


class TestSADigitalTwin(unittest.TestCase):
    def test_higher_eaf_reduces_unserved_energy_and_ocgt_spend(self) -> None:
        low_eaf = simulate_sa_24h_dispatch(SAGridScenario(name="EAF_55", coal_eaf=0.55))
        high_eaf = simulate_sa_24h_dispatch(SAGridScenario(name="EAF_70", coal_eaf=0.70))
        self.assertGreaterEqual(low_eaf["unserved_mwh"], high_eaf["unserved_mwh"])
        self.assertGreaterEqual(low_eaf["ocgt_mwh"], high_eaf["ocgt_mwh"])

    def test_corridor_congestion_triggers_renewable_curtailment(self) -> None:
        tight = simulate_sa_24h_dispatch(
            SAGridScenario(name="Tight_Corridor", solar_pv_installed_mw=12000.0, corridor_limit_mw=4000.0)
        )
        wide = simulate_sa_24h_dispatch(
            SAGridScenario(name="Wide_Corridor", solar_pv_installed_mw=12000.0, corridor_limit_mw=15000.0)
        )
        self.assertGreater(tight["curtailed_re_mwh"], 0.0)
        self.assertEqual(wide["curtailed_re_mwh"], 0.0)
        self.assertGreater(wide["delivered_re_mwh"], tight["delivered_re_mwh"])

    def test_bess_deployment_reduces_evening_peak_deficit(self) -> None:
        no_bess = simulate_sa_24h_dispatch(
            SAGridScenario(name="No_BESS", coal_eaf=0.56, bess_power_mw=0.0, bess_energy_mwh=0.0)
        )
        with_bess = simulate_sa_24h_dispatch(
            SAGridScenario(name="With_BESS", coal_eaf=0.56, bess_power_mw=2500.0, bess_energy_mwh=10000.0)
        )
        self.assertLessEqual(
            with_bess["unserved_mwh"] + with_bess["ocgt_mwh"],
            no_bess["unserved_mwh"] + no_bess["ocgt_mwh"],
        )


if __name__ == "__main__":
    unittest.main()
