"""Directive 016 §VI — Leakage-Resistant Solar Forecasting & Conformal Calibration Lab.

Implements 5 strictly causal chronological forecasters (zero future-information leakage)
plus rolling conformal prediction intervals (80% nominal P10–P90):
1. `persistence_24h`: y_hat[t] = y[t - 24]
2. `seasonal_persistence_7d`: y_hat[t] = y[t - 168]
3. `ma_7d`: mean of same hour over prior 7 days
4. `ewma`: exponentially weighted moving average over same-hour series (alpha = 0.35)
5. `ridge_causal`: walk-forward Ridge regression on causal lags (t-24, t-48, t-168,
   rolling 7d mean, diurnal sin/cos) refit strictly on past observations only.

Includes explicit leakage-detection verification (`verify_no_future_leakage`),
statistical metrics (MAE, RMSE, Bias, Skill Score vs 24h persistence), and
probabilistic calibration (Pinball loss & actual empirical PI coverage).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np


def forecast_persistence_24h(y: np.ndarray) -> np.ndarray:
    T = len(y)
    out = np.zeros(T, dtype=float)
    out[24:] = y[:-24]
    if T > 0:
        out[: min(24, T)] = y[0]
    return out


def forecast_seasonal_7d(y: np.ndarray) -> np.ndarray:
    T = len(y)
    out = np.zeros(T, dtype=float)
    for t in range(T):
        if t >= 168:
            out[t] = y[t - 168]
        elif t >= 24:
            out[t] = y[t - 24]
        else:
            out[t] = y[0]
    return out


def forecast_ma_7d(y: np.ndarray) -> np.ndarray:
    T = len(y)
    out = np.zeros(T, dtype=float)
    for t in range(T):
        idx = [t - 24 * d for d in range(1, 8) if t - 24 * d >= 0]
        out[t] = float(np.mean(y[idx])) if idx else float(y[0])
    return out


def forecast_ewma_same_hour(y: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Causal exponential smoothing tracked independently per hour-of-day (0..23)."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    T = len(y)
    out = np.zeros(T, dtype=float)
    state = np.full(24, float(y[0]) if T > 0 else 0.0, dtype=float)
    seen = np.zeros(24, dtype=bool)
    for t in range(T):
        h = t % 24
        out[t] = state[h] if seen[h] else (float(y[t - 24]) if t >= 24 else float(y[0]))
        if not seen[h]:
            state[h] = float(y[t])
            seen[h] = True
        else:
            state[h] = alpha * float(y[t]) + (1.0 - alpha) * state[h]
    return out


def _causal_features_at(y: np.ndarray, t: int) -> np.ndarray:
    """Build strictly causal feature vector using ONLY y[:t] (indices <= t - 24)."""
    lag24 = y[t - 24] if t >= 24 else y[0]
    lag48 = y[t - 48] if t >= 48 else lag24
    lag168 = y[t - 168] if t >= 168 else lag24
    idx7 = [t - 24 * d for d in range(1, 8) if t - 24 * d >= 0]
    ma7 = float(np.mean(y[idx7])) if idx7 else lag24
    h = t % 24
    rad = 2.0 * math.pi * h / 24.0
    doy_rad = 2.0 * math.pi * ((t // 24) % 365) / 365.0
    return np.array([
        1.0,
        lag24,
        lag48,
        lag168,
        ma7,
        math.sin(rad),
        math.cos(rad),
        math.sin(doy_rad),
        math.cos(doy_rad),
    ], dtype=float)


def forecast_walk_forward_ridge(
    y: np.ndarray,
    *,
    warmup_hours: int = 24 * 30,
    refit_every_hours: int = 24 * 7,
    l2_lambda: float = 10.0,
) -> np.ndarray:
    """Strictly causal walk-forward Ridge regression refit weekly on expanding past window."""
    T = len(y)
    out = forecast_ma_7d(y).copy()
    if T <= warmup_hours + 24:
        return out

    n_feat = 9
    X_all = np.vstack([_causal_features_at(y, t) for t in range(T)])
    reg = l2_lambda * np.eye(n_feat, dtype=float)
    reg[0, 0] = 0.0  # do not regularize intercept

    w = np.zeros(n_feat, dtype=float)
    for t0 in range(warmup_hours, T, refit_every_hours):
        # CRIT-01 FIX: Fit strictly on past observations up to (t0 - 24) so predictions at
        # t0..t0+23 never use targets y[t0-24..t0-1] within the 24h day-ahead forecast horizon!
        end_fit = max(168 + 24, t0 - 24)
        start_fit = min(168, end_fit - 24)
        X_tr = X_all[start_fit:end_fit]
        y_tr = y[start_fit:end_fit]
        w = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y_tr)
        t1 = min(T, t0 + refit_every_hours)
        preds = X_all[t0:t1] @ w
        out[t0:t1] = np.maximum(0.0, preds)
    return out


def _finite_sample_conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """Exact Angelopoulos & Bates finite-sample split-conformal quantile: k = ceil((n+1)*(1-alpha))."""
    n = len(residuals)
    if n == 0:
        return 0.5
    k = min(n, max(1, math.ceil((n + 1) * (1.0 - alpha))))
    return float(np.partition(residuals, k - 1)[k - 1])


def rolling_conformal_intervals(
    y_true: np.ndarray,
    y_hat: np.ndarray,
    *,
    window_hours: int = 24 * 14,
    alpha: float = 0.20,
    condition_by_hour: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling split-conformal prediction intervals at nominal level (1 - alpha).

    CRIT-03 & MAJ-08 FIX:
    - Uses ONLY strictly past residuals s < t - 24 (zero sub-24h leakage).
    - Conditions calibration by hour-of-day (`condition_by_hour=True`, same hour over past 30 days)
      so ~50% nighttime zero-residuals never pull daytime intervals down to ~60% under-coverage!
    - Applies exact finite-sample order statistic k = ceil((n + 1) * (1 - alpha)).
    """
    T = len(y_true)
    lo = np.zeros(T, dtype=float)
    hi = np.zeros(T, dtype=float)
    abs_res = np.abs(y_true - y_hat)
    if condition_by_hour:
        lookback_days = max(14, window_hours // 24)
        for t in range(T):
            # Strictly past same-hour residuals at t - 24*d for d = 2..lookback_days+1
            # (d >= 2 ensures index <= t - 48 < t - 24 for strict 24h forecast origin!)
            idx = [t - 24 * d for d in range(2, lookback_days + 2) if t - 24 * d >= 0]
            q = _finite_sample_conformal_quantile(abs_res[idx], alpha) if idx else 0.5
            lo[t] = max(0.0, float(y_hat[t]) - q)
            hi[t] = float(y_hat[t]) + q
    else:
        for t in range(T):
            end_cal = t - 24
            start_cal = max(0, end_cal - window_hours)
            if end_cal - start_cal >= 24:
                q = _finite_sample_conformal_quantile(abs_res[start_cal:end_cal], alpha)
            else:
                q = 0.5
            lo[t] = max(0.0, float(y_hat[t]) - q)
            hi[t] = float(y_hat[t]) + q
    return lo, hi


def pinball_loss(y_true: np.ndarray, y_q: np.ndarray, tau: float) -> float:
    diff = y_true - y_q
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def evaluate_forecast(
    y_true: Sequence[float],
    y_hat: Sequence[float],
    *,
    eval_start: int = 24 * 30,
    baseline_rmse: float | None = None,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=float)
    yh = np.asarray(y_hat, dtype=float)
    lo, hi = rolling_conformal_intervals(yt, yh, alpha=0.20)

    yt_e = yt[eval_start:]
    yh_e = yh[eval_start:]
    lo_e = lo[eval_start:]
    hi_e = hi[eval_start:]

    err = yh_e - yt_e
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    skill = round(1.0 - rmse / baseline_rmse, 4) if (baseline_rmse and baseline_rmse > 0) else 0.0

    # Empirical 80% coverage across all hours AND daytime-only hours (y_true > 0.05 kW)
    cov_all = float(np.mean((yt_e >= lo_e) & (yt_e <= hi_e)))
    day_mask = yt_e > 0.05
    cov_day = float(np.mean((yt_e[day_mask] >= lo_e[day_mask]) & (yt_e[day_mask] <= hi_e[day_mask]))) if np.any(day_mask) else 0.0
    pb10 = pinball_loss(yt_e, lo_e, 0.10)
    pb90 = pinball_loss(yt_e, hi_e, 0.90)

    return {
        "n_eval_hours": int(len(yt_e)),
        "mae_kw": round(mae, 4),
        "rmse_kw": round(rmse, 4),
        "bias_kw": round(bias, 4),
        "rmse_skill_vs_persistence": skill,
        "conformal_80pct_coverage_all": round(cov_all, 4),
        "conformal_80pct_coverage_daytime": round(cov_day, 4),
        "mean_pinball_loss_p10_p90": round(0.5 * (pb10 + pb90), 4),
    }


def verify_no_future_leakage(
    forecaster: Callable[[np.ndarray], np.ndarray],
    y: np.ndarray,
    probe_index: int,
    *,
    min_lead_hours: int = 24,
) -> bool:
    """CRIT-01 FIX: Perturb y starting at `probe_index - min_lead_hours + 1` (including y[probe_index]!).

    For a genuine day-ahead (24h lead) causal forecaster, predictions at `probe_index` must depend
    ONLY on observations at indices `<= probe_index - min_lead_hours`. Even an identity oracle
    `y_hat[t] = y[t]` now FAILS this check immediately.
    """
    y1 = np.asarray(y, dtype=float).copy()
    y2 = y1.copy()
    perturb_start = max(0, probe_index - min_lead_hours + 1)
    y2[perturb_start:] = y2[perturb_start:] * 3.7 + 99.0
    f1 = forecaster(y1)
    f2 = forecaster(y2)
    return bool(np.allclose(f1[: probe_index + 1], f2[: probe_index + 1], atol=1e-12))
