"""Unit tests, multi-probe 24h leakage verification & conformal calibration checks for forecasting_lab.py."""

import importlib.util
import unittest

import numpy as np

from ee_sim_lab.forecasting_lab import (
    astronomical_clearsky_ghi_wm2,
    block_bootstrap_rmse_ci,
    diebold_mariano_test,
    evaluate_forecast,
    forecast_ewma_same_hour,
    forecast_ma_7d,
    forecast_persistence_24h,
    forecast_seasonal_7d,
    forecast_smart_persistence_astronomical,
    forecast_smart_persistence_clearsky,
    forecast_walk_forward_ridge,
    inject_missing_and_impute_causal,
    pairwise_dm_holm_bonferroni,
    verify_no_future_leakage,
    verify_no_future_leakage_multi_probe,
)

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


class TestForecastingLab(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        T = 24 * 75  # 75 days
        hr = np.arange(T) % 24
        clear = np.maximum(0.0, 6.0 * np.sin(np.pi * (hr - 6) / 12.0)) * ((hr >= 6) & (hr <= 18))
        cloud = np.clip(1.0 - 0.35 * rng.beta(1.5, 4.0, size=T), 0.15, 1.0)
        self.y = clear * cloud

    def test_leakage_verifier_rejects_identity_and_lag1_oracles(self):
        self.assertFalse(verify_no_future_leakage(lambda arr: arr.copy(), self.y, 24 * 45, min_lead_hours=24))
        self.assertFalse(
            verify_no_future_leakage(lambda arr: np.concatenate(([0.0], arr[:-1])), self.y, 24 * 45, min_lead_hours=24)
        )
        # P2-MOD-01: Short series must raise ValueError instead of returning vacuous True; late leak caught!
        with self.assertRaises(ValueError):
            verify_no_future_leakage_multi_probe(lambda arr: arr.copy(), self.y[:20], min_lead_hours=24)
        def late_leaker(arr):
            out = forecast_persistence_24h(arr)
            if len(arr) > 24 * 60:
                out[24 * 60:] = arr[24 * 60:]
            return out
        self.assertFalse(verify_no_future_leakage_multi_probe(late_leaker, self.y, min_lead_hours=24))

    def test_dm_and_ridge_input_validation(self):
        # P2-MOD-03: DM rejects mismatched lengths; Ridge rejects NaN cleanly with ValueError
        with self.assertRaises(ValueError):
            diebold_mariano_test([1.0, 2.0], [1.0], [1.0, 2.0])
        y_nan = self.y.copy()
        y_nan[100] = float("nan")
        with self.assertRaises(ValueError):
            forecast_walk_forward_ridge(y_nan)

    def test_zero_future_leakage_multi_probe_across_all_causal_forecasters(self):
        probes = (24 * 30 + 1, 24 * 37 + 5, 24 * 44 + 13, 24 * 55 + 19)
        forecasters = [
            ("persistence_24h", forecast_persistence_24h),
            ("seasonal_7d", forecast_seasonal_7d),
            ("smart_persistence", forecast_smart_persistence_clearsky),
            ("ma_7d", forecast_ma_7d),
            ("ewma", forecast_ewma_same_hour),
            ("walk_forward_ridge", forecast_walk_forward_ridge),
        ]
        if HAS_SKLEARN:
            from ee_sim_lab.forecasting_lab import forecast_walk_forward_gbr
            forecasters.append(("walk_forward_gbr", forecast_walk_forward_gbr))

        for name, fn in forecasters:
            with self.subTest(forecaster=name):
                self.assertTrue(
                    verify_no_future_leakage_multi_probe(fn, self.y, probes=probes, min_lead_hours=24),
                    f"24h-lead future leakage detected in {name}!",
                )

    def test_ridge_night_mask_and_small_warmup_stability(self):
        # MOD-03: warmup_hours < 24 raises ValueError instead of LinAlgError; warmup=24 succeeds cleanly
        with self.assertRaises(ValueError):
            forecast_walk_forward_ridge(self.y[:300], warmup_hours=10)
        preds_min = forecast_walk_forward_ridge(self.y[:300], warmup_hours=24, refit_every_hours=24)
        self.assertEqual(len(preds_min), 300)

        # MAJ-04: Causal night mask ensures zero solar prediction during true dark hours (00:00-04:00)
        preds = forecast_walk_forward_ridge(self.y)
        hr = np.arange(len(self.y)) % 24
        night_eval = (np.arange(len(self.y)) >= 24 * 35) & ((hr <= 4) | (hr >= 20))
        self.assertAlmostEqual(float(np.max(preds[night_eval])), 0.0, places=12)

    def test_metrics_self_skill_exact_zero_and_daytime_conformal_coverage(self):
        p24 = forecast_persistence_24h(self.y)
        base = evaluate_forecast(self.y, p24, eval_start=24 * 30, baseline_y_hat=p24, compute_bootstrap=True)
        # MIN-02: persistence self-skill must be identically 0.0
        self.assertEqual(base["rmse_skill_vs_persistence"], 0.0)
        self.assertIn("rmse_95ci_block_bootstrap_kw", base)

        ewma = evaluate_forecast(self.y, forecast_ewma_same_hour(self.y), eval_start=24 * 30, baseline_y_hat=p24)
        ridge = evaluate_forecast(self.y, forecast_walk_forward_ridge(self.y), eval_start=24 * 30, baseline_y_hat=p24)
        self.assertGreater(ewma["rmse_skill_vs_persistence"], 0.05)
        self.assertGreater(ridge["rmse_skill_vs_persistence"], 0.05)
        # CRIT-03: hour-conditioned daytime coverage must be well calibrated (~74%-88% on 45-day synthetic eval)
        self.assertGreaterEqual(ewma["conformal_80pct_coverage_daytime"], 0.72)
        self.assertLessEqual(ewma["conformal_80pct_coverage_daytime"], 0.90)
        self.assertTrue(ewma["dm_vs_persistence_rmse"]["model_better"])

    def test_diebold_mariano_bootstrap_and_causal_missing_imputation(self):
        p24 = forecast_persistence_24h(self.y)
        ma7 = forecast_ma_7d(self.y)
        dm = diebold_mariano_test(self.y[24 * 30:], ma7[24 * 30:], p24[24 * 30:])
        self.assertLess(dm["dm_stat"], -2.0)
        self.assertTrue(dm["significant_p05"])

        pt, lo, hi = block_bootstrap_rmse_ci(self.y[24 * 30:], ma7[24 * 30:])
        self.assertLessEqual(lo, pt)
        self.assertLessEqual(pt, hi)

        imp, n_miss = inject_missing_and_impute_causal(self.y, missing_frac=0.10, seed=42)
        self.assertGreater(n_miss, 50)
        self.assertTrue(np.all(np.isfinite(imp)))

    def test_astronomical_clearsky_pairwise_dm_and_last_index_leak_guard(self):
        # Pass-4 P2-MOD-02: deterministic Haurwitz astronomical clear-sky geometry (JHB summer noon > 900 W/m^2, midnight = 0)
        ghi_jhb = astronomical_clearsky_ghi_wm2(24 * 60, -26.2041, 28.0473, tz_offset_hours=2.0)
        self.assertEqual(float(ghi_jhb[2]), 0.0)
        self.assertGreater(float(np.max(ghi_jhb[:24])), 900.0)

        astro_fn = lambda a: forecast_smart_persistence_astronomical(a, lat_deg=-26.2041, lon_deg=28.0473)
        self.assertTrue(verify_no_future_leakage_multi_probe(astro_fn, self.y, min_lead_hours=24))

        # Pass-4 end_probe = n - 1 catches a leak confined EXCLUSIVELY to the very last element y[-1]!
        def last_elem_leaker(arr):
            out = forecast_persistence_24h(arr).copy()
            out[-1] = arr[-1]
            return out

        self.assertFalse(verify_no_future_leakage_multi_probe(last_elem_leaker, self.y, min_lead_hours=24))

        # Pass-4 P2-MOD-03: pairwise Newey-West HAC DM matrix with Holm-Bonferroni adjustment
        preds = {
            "p24": forecast_persistence_24h(self.y)[24 * 30:],
            "ma7": forecast_ma_7d(self.y)[24 * 30:],
            "ewma": forecast_ewma_same_hour(self.y)[24 * 30:],
        }
        pw = pairwise_dm_holm_bonferroni(self.y[24 * 30:], preds, loss="squared", h_lags=24)
        self.assertEqual(len(pw), 3)
        for row in pw:
            self.assertGreaterEqual(row["holm_p_value"], row["raw_p_value"])
            self.assertLessEqual(row["holm_p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
