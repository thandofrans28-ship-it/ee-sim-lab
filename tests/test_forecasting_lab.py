"""Unit tests & strict future-leakage verification for forecasting_lab.py."""

import unittest

import numpy as np

from ee_sim_lab.forecasting_lab import (
    evaluate_forecast,
    forecast_ewma_same_hour,
    forecast_ma_7d,
    forecast_persistence_24h,
    forecast_seasonal_7d,
    forecast_walk_forward_ridge,
    verify_no_future_leakage,
)


class TestForecastingLab(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        T = 24 * 60  # 60 days
        hr = np.arange(T) % 24
        clear = np.maximum(0.0, 6.0 * np.sin(np.pi * (hr - 6) / 12.0)) * ((hr >= 6) & (hr <= 18))
        cloud = np.clip(1.0 - 0.35 * rng.beta(1.5, 4.0, size=T), 0.15, 1.0)
        self.y = clear * cloud

    def test_zero_future_leakage_across_all_five_forecasters(self):
        probe = 24 * 45
        for name, fn in [
            ("persistence_24h", forecast_persistence_24h),
            ("seasonal_7d", forecast_seasonal_7d),
            ("ma_7d", forecast_ma_7d),
            ("ewma", forecast_ewma_same_hour),
            ("walk_forward_ridge", forecast_walk_forward_ridge),
        ]:
            with self.subTest(forecaster=name):
                self.assertTrue(
                    verify_no_future_leakage(fn, self.y, probe),
                    f"Future leakage detected in {name}!",
                )

    def test_smoothing_and_ridge_beat_naive_persistence_on_noisy_solar(self):
        p24 = forecast_persistence_24h(self.y)
        base = evaluate_forecast(self.y, p24, eval_start=24 * 30)
        ma7 = evaluate_forecast(self.y, forecast_ma_7d(self.y), eval_start=24 * 30, baseline_rmse=base["rmse_kw"])
        ewma = evaluate_forecast(self.y, forecast_ewma_same_hour(self.y), eval_start=24 * 30, baseline_rmse=base["rmse_kw"])
        ridge = evaluate_forecast(self.y, forecast_walk_forward_ridge(self.y), eval_start=24 * 30, baseline_rmse=base["rmse_kw"])

        self.assertGreater(ma7["rmse_skill_vs_persistence"], 0.05)
        self.assertGreater(ewma["rmse_skill_vs_persistence"], 0.05)
        self.assertGreater(ridge["rmse_skill_vs_persistence"], 0.05)
        self.assertGreater(ma7["conformal_80pct_coverage_all"], 0.70)


if __name__ == "__main__":
    unittest.main()
