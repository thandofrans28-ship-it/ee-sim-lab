"""Unit tests verifying all 10 TITAN Electrical Engineering simulations and HTML dashboard."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from run_all_and_validate import run_all

SIM_DIR = Path(__file__).resolve().parent


class TestTitanEESims(unittest.TestCase):
    def test_all_10_simulations_execute_and_validate(self):
        summary = run_all()
        self.assertEqual(summary["total_simulations"], 10)
        self.assertEqual(summary["passed_validations"], 10)
        self.assertTrue(summary["all_passed"])
        self.assertTrue((SIM_DIR / "titan_sims_results.json").exists())
        loaded = json.loads((SIM_DIR / "titan_sims_results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(loaded["simulations"]), 10)

    def test_interactive_portfolio_html_generated_with_csp(self):
        run_all()
        html_path = SIM_DIR / "index.html"
        self.assertTrue(html_path.exists())
        txt = html_path.read_text(encoding="utf-8")
        self.assertIn("Content-Security-Policy", txt)
        self.assertIn("10 of 10 pass their own built-in checks, not checked by anyone else", txt)
        self.assertNotIn("Independently validated", txt)


if __name__ == "__main__":
    unittest.main()
