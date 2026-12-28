"""Unit tests verifying all 10 TITAN Electrical Engineering simulations and HTML dashboard."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from run_all_and_validate import _is_valid, run_all

SIM_DIR = Path(__file__).resolve().parent


class TestTitanEESims(unittest.TestCase):
    def test_a_failed_or_missing_check_never_counts_as_passed(self):
        self.assertFalse(_is_valid({}))
        self.assertFalse(_is_valid({"verification": {"passed": False}}))
        self.assertFalse(_is_valid({"verification": {}}))
        self.assertTrue(_is_valid({"verification": {"passed": True}}))

    def test_all_10_simulations_run_and_the_two_known_failures_are_reported(self):
        summary = run_all()
        self.assertEqual(summary["total_simulations"], 10)
        # Update this only when a model is really repaired, never by loosening its check.
        failed = [r["file"][:2] for r in summary["simulations"] if not r["validated"]]
        self.assertEqual(failed, ["01", "03"])
        self.assertFalse(summary["all_passed"])
        self.assertTrue((SIM_DIR / "titan_sims_results.json").exists())
        loaded = json.loads((SIM_DIR / "titan_sims_results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(loaded["simulations"]), 10)

    def test_interactive_portfolio_html_generated_with_csp(self):
        run_all()
        html_path = SIM_DIR / "index.html"
        self.assertTrue(html_path.exists())
        txt = html_path.read_text(encoding="utf-8")
        self.assertIn("Content-Security-Policy", txt)
        self.assertIn("8 of 10 pass their own built-in checks, not checked by anyone else", txt)
        self.assertEqual(txt.count("OWN CHECK FAILED"), 2)
        self.assertNotIn("Independently validated", txt)


if __name__ == "__main__":
    unittest.main()
