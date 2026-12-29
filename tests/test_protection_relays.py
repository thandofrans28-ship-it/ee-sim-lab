"""Unit tests for IEC 60255 Overcurrent Relays & Radial Feeder Coordination."""

from __future__ import annotations

import math
import unittest

from ee_sim_lab.protection_relays import (
    IDMTRelay,
    calculate_required_tms,
    verify_radial_coordination,
)


class TestProtectionRelays(unittest.TestCase):
    def test_iec_standard_inverse_reference_operating_time(self) -> None:
        # IEC 60255 SI at PSM = 10, TMS = 1.0 => t = 0.14 / (10^0.02 - 1) ≈ 2.9706 s
        relay = IDMTRelay("R_Feeder", curve="SI", pickup_a=400.0, tms=1.0)
        t = relay.operating_time_s(4000.0)
        self.assertAlmostEqual(t, 2.97056, places=4)
        self.assertTrue(math.isinf(relay.operating_time_s(350.0)))

    def test_radial_feeder_grading_achieves_exact_cti(self) -> None:
        # Downstream relay R1 graded at TMS=0.10 for 3000 A max fault
        r1 = IDMTRelay("R1_Downstream", curve="SI", pickup_a=300.0, tms=0.10)
        t1 = r1.operating_time_s(3000.0)
        # Upstream backup relay R2 must trip at t1 + 0.30 s for the same 3000 A fault
        tms2 = calculate_required_tms("SI", pickup_a=450.0, fault_current_a=3000.0, target_time_s=t1 + 0.30)
        r2 = IDMTRelay("R2_Upstream", curve="SI", pickup_a=450.0, tms=tms2)

        chk = verify_radial_coordination(r1, r2, fault_current_a=3000.0, required_cti_s=0.30)
        self.assertTrue(chk.coordinated)
        self.assertAlmostEqual(chk.actual_cti_s, 0.30, places=6)

    def test_instantaneous_element_trips_at_high_fault_current(self) -> None:
        relay = IDMTRelay("R_Inst", curve="VI", pickup_a=200.0, tms=0.2, instantaneous_a=4000.0, instantaneous_time_s=0.025)
        self.assertAlmostEqual(relay.operating_time_s(5000.0), 0.025)


if __name__ == "__main__":
    unittest.main()
