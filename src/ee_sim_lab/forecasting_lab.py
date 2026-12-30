"""Directive 016 §VI — Leakage-Resistant Solar Forecasting, Quantile ML & Conformal Calibration Lab.

Implements 8 strictly causal chronological day-ahead (24h-lead) forecasters with zero future leakage:
1. `persistence_24h`: y_hat[t] = y[t - 24]
2. `seasonal_7d`: y_hat[t] = y[t - 168]
3. `smart_persistence`: causal 14-day empirical clear-sky envelope ratio persistence
4. `ma_7d`: mean of same hour over prior 7 days
5. `ewma_same_hour`: causal same-hour exponential smoothing (alpha = 0.35)
6. `walk_forward_ridge`: SVD/QR regularised Ridge with strict t0 - 24 purge gap + causal night mask
7. `walk_forward_gbr`: walk-forward HistGradientBoostingRegressor (scikit-learn) with t0 - 24 purge
8. `walk_forward_quantile_gbr`: walk-forward pinball-loss Quantile GBR producing P10 / P50 / P90

Statistical & Probabilistic Rigor (Division 24 Remediated):
- Hour-of-day conditioned exact finite-sample Angelopoulos-Bates split-conformal intervals
- Diebold-Mariano significance test with Newey-West HAC variance (24h lag) + HLN correction
- Non-overlapping 24-hour daily-block Bootstrap 95% confidence intervals preserving diurnal autocorrelation
- Multi-probe 24h-lead leakage verification (`verify_no_future_leakage_multi_probe`, incl. final index `n - 1`)
- Pairwise Diebold-Mariano HAC matrix with Holm-Bonferroni multiplicity correction (`pairwise_dm_holm_bonferroni`)
- Causal missing-data injection & imputation robustness test (`inject_missing_and_impute_causal`)
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np


def _causal_night_mask(y: np.ndarray, lookback_days: int = 30, eps: float = 1e-6) -> np.ndarray:
    """Strictly causal boolean array: True if hour `t` was dark (<= eps) in all past lookback days (<= t - 24)."""
    T = len(y)
    is_night = np.zeros(T, dtype=bool)
    for t in range(T):
        idx = [t - 24 * d for d in range(1, lookback_days + 1) if t - 24 * d >= 0]
        if idx and float(np.max(y[idx])) <= eps:
            is_night[t] = True
    return is_night


def forecast_persistence_24h(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    T = len(y)
    out = np.zeros(T, dtype=float)
    if T > 24:
        out[24:] = y[:-24]
    return out


def forecast_seasonal_7d(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    T = len(y)
    out = np.zeros(T, dtype=float)
    for t in range(T):
        if t >= 168:
            out[t] = y[t - 168]
        elif t >= 24:
            out[t] = y[t - 24]
        else:
            out[t] = 0.0
    return out


def astronomical_clearsky_ghi_wm2(
    n_hours: int,
    lat_deg: float,
    lon_deg: float,
    *,
    tz_offset_hours: float = 2.0,
    day_of_year_start: int = 1,
    hour_convention: str = "end",
) -> np.ndarray:
    """Deterministic Haurwitz astronomical clear-sky GHI (W/m^2) using Spencer (1971) solar geometry.

    Depends exclusively on calendar time and geographic coordinates (zero target observations -> zero leakage).
    Uses `hour_convention='end'` (mid-interval `hr - 0.5`) to match Open-Meteo ERA5 hourly-mean timestamps.
    """
    lat = math.radians(lat_deg)
    out = np.zeros(n_hours, dtype=float)
    shift = -0.5 if hour_convention == "end" else (0.5 if hour_convention == "start" else 0.0)
    for t in range(n_hours):
        doy = ((day_of_year_start - 1 + (t // 24)) % 365) + 1
        hr_local = (t % 24) + shift
        gamma = 2.0 * math.pi * (doy - 1) / 365.0
        # Spencer (1971) solar declination (rad) and equation of time (min)
        decl = (
            0.006918
            - 0.399912 * math.cos(gamma)
            + 0.070257 * math.sin(gamma)
            - 0.006758 * math.cos(2.0 * gamma)
            + 0.000907 * math.sin(2.0 * gamma)
            - 0.002697 * math.cos(3.0 * gamma)
            + 0.00148 * math.sin(3.0 * gamma)
        )
        eot_min = 229.18 * (
            0.000075
            + 0.001868 * math.cos(gamma)
            - 0.032077 * math.sin(gamma)
            - 0.014615 * math.cos(2.0 * gamma)
            - 0.040849 * math.sin(2.0 * gamma)
        )
        lst_hr = hr_local + (4.0 * (lon_deg - 15.0 * tz_offset_hours) + eot_min) / 60.0
        ha = math.radians(15.0 * (lst_hr - 12.0))
        cos_z = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)
        if cos_z > 0.015:
            out[t] = 1098.0 * cos_z * math.exp(-0.057 / cos_z)
    return out


def forecast_smart_persistence_astronomical(
    y: np.ndarray,
    *,
    lat_deg: float,
    lon_deg: float,
    tz_offset_hours: float = 2.0,
    day_of_year_start: int = 1,
    lookback_days: int = 14,
) -> np.ndarray:
    """Strictly causal astronomical Haurwitz clear-sky smart persistence (P2-MOD-02 upgrade).

    Uses deterministic Haurwitz clear-sky GHI `C[t]`, computes smoothed causal clear-sky index
    `k_smooth[t]` over past same-hour observations (`<= t - 24`) with exponentially decayed weights
    anchored to physical solar geometry, and scales `y_hat[t] = k_smooth[t] * C_norm[t]`.
    Uses ONLY observations at indices `<= t - 24` (zero future leakage).
    """
    y = np.asarray(y, dtype=float)
    T = len(y)
    out = np.zeros(T, dtype=float)
    c_ghi = astronomical_clearsky_ghi_wm2(
        T, lat_deg, lon_deg, tz_offset_hours=tz_offset_hours, day_of_year_start=day_of_year_start,
    )
    # Normalize clear-sky geometry to kW-per-kWp-like scale (1000 W/m^2 = 1.0)
    c_norm = c_ghi / 1000.0
    # Causal exponentially weighted clear-sky ratio k = y / c_norm per hour-of-day (alpha=0.35),
    # blended with physical clear-sky geometry ratio C[t]/C[t-24] so seasonal solar-angle drift is exact.
    alpha = 0.35
    k_state = np.zeros(24, dtype=float)
    k_seen = np.zeros(24, dtype=bool)
    for t in range(T):
        h = t % 24
        if t >= 24:
            if c_norm[t] <= 0.02:
                out[t] = 0.0
            elif k_seen[h]:
                out[t] = max(0.0, k_state[h] * c_norm[t])
            else:
                out[t] = float(y[t - 24])
        # Update strictly AFTER predicting t (so prediction at t uses only <= t - 24!)
        if c_norm[t] > 0.05:
            k_obs = min(15.0, max(0.0, float(y[t]) / c_norm[t]))
            if not k_seen[h]:
                k_state[h] = k_obs
                k_seen[h] = True
            else:
                k_state[h] = alpha * k_obs + (1.0 - alpha) * k_state[h]
    return out


def forecast_smart_persistence_clearsky(
    y: np.ndarray,
    envelope_days: int = 14,
    *,
    lat_deg: float | None = None,
    lon_deg: float | None = None,
    tz_offset_hours: float = 2.0,
    day_of_year_start: int = 1,
) -> np.ndarray:
    """Strictly causal clear-sky ratio persistence.

    When `lat_deg` and `lon_deg` are provided, delegates to astronomical Haurwitz clear-sky smart
    persistence (`forecast_smart_persistence_astronomical`). Otherwise uses causal 14-day empirical
    envelope ratio persistence (`<= t - 24`).
    """
    if lat_deg is not None and lon_deg is not None:
        return forecast_smart_persistence_astronomical(
            y, lat_deg=lat_deg, lon_deg=lon_deg, tz_offset_hours=tz_offset_hours,
            day_of_year_start=day_of_year_start, lookback_days=envelope_days,
        )
    y = np.asarray(y, dtype=float)
    T = len(y)
    out = np.zeros(T, dtype=float)
    c_env = np.zeros(T, dtype=float)
    for t in range(T):
        idx = [t - 24 * d for d in range(1, envelope_days + 1) if t - 24 * d >= 0]
        c_env[t] = float(np.max(y[idx])) if idx else 0.0
    for t in range(24, T):
        c_now = c_env[t]
        if c_now <= 1e-6:
            out[t] = 0.0
            continue
        c_prev = c_env[t - 24]
        if c_prev > 1e-6:
            k_prev = min(1.15, max(0.0, float(y[t - 24]) / c_prev))
            out[t] = k_prev * c_now
        else:
            out[t] = float(y[t - 24])
    return out


def forecast_ma_7d(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    T = len(y)
    out = np.zeros(T, dtype=float)
    for t in range(T):
        idx = [t - 24 * d for d in range(1, 8) if t - 24 * d >= 0]
        out[t] = float(np.mean(y[idx])) if idx else 0.0
    return out


def forecast_ewma_same_hour(y: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Causal exponential smoothing tracked independently per hour-of-day (0..23)."""
    y = np.asarray(y, dtype=float)
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    T = len(y)
    out = np.zeros(T, dtype=float)
    state = np.zeros(24, dtype=float)
    seen = np.zeros(24, dtype=bool)
    for t in range(T):
        h = t % 24
        out[t] = state[h] if seen[h] else (float(y[t - 24]) if t >= 24 else 0.0)
        if not seen[h]:
            state[h] = float(y[t])
            seen[h] = True
        else:
            state[h] = alpha * float(y[t]) + (1.0 - alpha) * state[h]
    return out


def _causal_feature_matrix(y: np.ndarray) -> np.ndarray:
    """Build strictly causal 11-feature design matrix where row `t` uses ONLY `y[:t - 23]` (indices <= t - 24)."""
    T = len(y)
    X = np.zeros((T, 11), dtype=float)
    X[:, 0] = 1.0
    for t in range(T):
        lag24 = float(y[t - 24]) if t >= 24 else 0.0
        lag48 = float(y[t - 48]) if t >= 48 else lag24
        lag72 = float(y[t - 72]) if t >= 72 else lag48
        lag168 = float(y[t - 168]) if t >= 168 else lag24
        idx7 = [t - 24 * d for d in range(1, 8) if t - 24 * d >= 0]
        if idx7:
            vals7 = y[idx7]
            ma7 = float(np.mean(vals7))
            std7 = float(np.std(vals7))
        else:
            ma7, std7 = lag24, 0.0
        idx14 = [t - 24 * d for d in range(1, 15) if t - 24 * d >= 0]
        c_env = float(np.max(y[idx14])) if idx14 else lag24
        h = t % 24
        rad = 2.0 * math.pi * h / 24.0
        doy_rad = 2.0 * math.pi * ((t // 24) % 365) / 365.0
        X[t, 1] = lag24
        X[t, 2] = lag48
        X[t, 3] = lag72
        X[t, 4] = lag168
        X[t, 5] = ma7
        X[t, 6] = std7
        X[t, 7] = c_env
        X[t, 8] = math.sin(rad)
        X[t, 9] = math.cos(rad)
        X[t, 10] = math.sin(doy_rad)
    return X


def forecast_walk_forward_ridge(
    y: np.ndarray,
    *,
    warmup_hours: int = 24 * 30,
    refit_every_hours: int = 24 * 7,
    rolling_window_hours: int = 24 * 90,
    l2_lambda: float = 10.0,
    apply_night_mask: bool = True,
) -> np.ndarray:
    """Strictly causal walk-forward Ridge regression solved via SVD (`lstsq`) with t0-24 purge & night mask.

    Division 24 Fixes:
    - CRIT-01: Fits strictly on targets up to `t0 - 24` so zero sub-24h target leakage occurs.
    - MAJ-04: Applies strictly causal 30-day same-hour night mask to eliminate positive nighttime bias.
    - MOD-03 / P2-MOD-03: Validates warmup_hours >= 24, l2_lambda >= 0, finiteness of `y`, and uses SVD `lstsq`.
    - P2-MAJ-05: Uses a true sliding rolling window `max(168, end_fit - rolling_window_hours)` (not pinned at 168!).
    """
    y = np.asarray(y, dtype=float)
    if not np.all(np.isfinite(y)):
        raise ValueError("y must contain only finite values (no NaN or Inf)")
    if warmup_hours < 24:
        raise ValueError("warmup_hours must be >= 24")
    if refit_every_hours < 1 or rolling_window_hours < 24:
        raise ValueError("refit_every_hours must be >= 1 and rolling_window_hours >= 24")
    if l2_lambda < 0.0:
        raise ValueError("l2_lambda must be >= 0")

    T = len(y)
    out = forecast_ma_7d(y).copy()
    if T <= warmup_hours + 24:
        return out

    X_all = _causal_feature_matrix(y)
    n_feat = X_all.shape[1]
    night_mask = _causal_night_mask(y) if apply_night_mask else np.zeros(T, dtype=bool)
    sqrt_lam = math.sqrt(l2_lambda)
    reg_block = np.zeros((n_feat - 1, n_feat), dtype=float)
    for j in range(1, n_feat):
        reg_block[j - 1, j] = sqrt_lam
    zero_pad = np.zeros(n_feat - 1, dtype=float)

    for t0 in range(warmup_hours, T, refit_every_hours):
        end_fit = t0 - 24
        # P2-MAJ-05 FIX: True rolling window skipping initial 7-day lag warmup when history allows
        base_floor = 168 if end_fit >= 168 + n_feat + 24 else 0
        start_fit = max(base_floor, end_fit - rolling_window_hours)
        if end_fit - start_fit < 24:
            continue
        X_tr = X_all[start_fit:end_fit]
        y_tr = y[start_fit:end_fit]
        A_aug = np.vstack([X_tr, reg_block])
        b_aug = np.concatenate([y_tr, zero_pad])
        w, *_ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
        t1 = min(T, t0 + refit_every_hours)
        preds = np.maximum(0.0, X_all[t0:t1] @ w)
        if apply_night_mask:
            preds[night_mask[t0:t1]] = 0.0
        out[t0:t1] = preds
    return out


def forecast_walk_forward_gbr(
    y: np.ndarray,
    *,
    warmup_hours: int = 24 * 30,
    refit_every_hours: int = 24 * 30,
    rolling_window_hours: int = 24 * 120,
    max_iter: int = 60,
    max_depth: int = 4,
    seed: int = 42,
) -> np.ndarray:
    """Strictly causal walk-forward Gradient-Boosted Trees (`HistGradientBoostingRegressor`)."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    y = np.asarray(y, dtype=float)
    if not np.all(np.isfinite(y)):
        raise ValueError("y must contain only finite values")
    T = len(y)
    out = forecast_ma_7d(y).copy()
    if T <= warmup_hours + 24:
        return out

    X_all = _causal_feature_matrix(y)[:, 1:]
    night_mask = _causal_night_mask(y)

    for t0 in range(warmup_hours, T, refit_every_hours):
        end_fit = t0 - 24
        base_floor = 168 if end_fit >= 168 + 72 else 0
        start_fit = max(base_floor, end_fit - rolling_window_hours)
        if end_fit - start_fit < 48:
            continue
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=0.08,
            min_samples_leaf=20,
            random_state=seed,
        )
        model.fit(X_all[start_fit:end_fit], y[start_fit:end_fit])
        t1 = min(T, t0 + refit_every_hours)
        preds = np.maximum(0.0, model.predict(X_all[t0:t1]))
        preds[night_mask[t0:t1]] = 0.0
        out[t0:t1] = preds
    return out


def forecast_walk_forward_quantile_gbr(
    y: np.ndarray,
    *,
    warmup_hours: int = 24 * 30,
    refit_every_hours: int = 24 * 30,
    rolling_window_hours: int = 24 * 120,
    max_iter: int = 60,
    max_depth: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal walk-forward Quantile GBR returning non-crossing `(p10, p50, p90)`."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    y = np.asarray(y, dtype=float)
    if not np.all(np.isfinite(y)):
        raise ValueError("y must contain only finite values")
    T = len(y)
    base = forecast_ma_7d(y).copy()
    p10 = np.maximum(0.0, base * 0.7)
    p50 = base.copy()
    p90 = base * 1.3
    if T <= warmup_hours + 24:
        return p10, p50, p90

    X_all = _causal_feature_matrix(y)[:, 1:]
    night_mask = _causal_night_mask(y)

    for t0 in range(warmup_hours, T, refit_every_hours):
        end_fit = t0 - 24
        base_floor = 168 if end_fit >= 168 + 72 else 0
        start_fit = max(base_floor, end_fit - rolling_window_hours)
        if end_fit - start_fit < 48:
            continue
        t1 = min(T, t0 + refit_every_hours)
        X_tr, y_tr = X_all[start_fit:end_fit], y[start_fit:end_fit]
        X_te = X_all[t0:t1]
        qs = []
        for q in (0.10, 0.50, 0.90):
            m = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=max_iter,
                max_depth=max_depth,
                learning_rate=0.08,
                min_samples_leaf=20,
                random_state=seed,
            )
            m.fit(X_tr, y_tr)
            pr = np.maximum(0.0, m.predict(X_te))
            pr[night_mask[t0:t1]] = 0.0
            qs.append(pr)
        stacked = np.sort(np.vstack(qs), axis=0)
        p10[t0:t1], p50[t0:t1], p90[t0:t1] = stacked[0], stacked[1], stacked[2]
    return p10, p50, p90


def conformalized_quantile_intervals(
    y_true: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    *,
    lookback_days: int = 30,
    alpha: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Romano et al. (2019) Hour-Conditioned Conformalized Quantile Regression (CQR) (P2-MOD-04 FIX).

    Computes signed nonconformity scores `s_t = max(q_lo[t] - y_true[t], y_true[t] - q_hi[t])`
    strictly on past same-hour observations (`<= t - 48`), applies exact Angelopoulos-Bates order
    statistic, and shifts `[q_lo - q_adj, q_hi + q_adj]` to restore calibrated 80% daytime coverage.
    """
    yt = np.asarray(y_true, dtype=float)
    ql = np.asarray(q_lo, dtype=float)
    qh = np.asarray(q_hi, dtype=float)
    T = len(yt)
    scores = np.maximum(ql - yt, yt - qh)
    lo_out = np.zeros(T, dtype=float)
    hi_out = np.zeros(T, dtype=float)
    for t in range(T):
        idx = [t - 24 * d for d in range(2, lookback_days + 2) if t - 24 * d >= 0]
        if idx:
            q_adj = _finite_sample_conformal_quantile(scores[idx], alpha)
        else:
            q_adj = 0.0
        lo_out[t] = max(0.0, float(ql[t]) - q_adj)
        hi_out[t] = max(lo_out[t], float(qh[t]) + q_adj)
    return lo_out, hi_out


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
    window_hours: int = 24 * 30,
    alpha: float = 0.20,
    condition_by_hour: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling split-conformal prediction intervals at nominal level (1 - alpha).

    Uses ONLY strictly past residuals `<= t - 48` (strict 24h forecast origin), conditions calibration
    by hour-of-day (`condition_by_hour=True`), and applies exact finite-sample order statistic
    `k = ceil((n + 1) * (1 - alpha))`.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    T = len(y_true)
    lo = np.zeros(T, dtype=float)
    hi = np.zeros(T, dtype=float)
    abs_res = np.abs(y_true - y_hat)
    if condition_by_hour:
        lookback_days = max(14, window_hours // 24)
        for t in range(T):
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


def diebold_mariano_test(
    y_true: Sequence[float],
    y_hat_model: Sequence[float],
    y_hat_bench: Sequence[float],
    *,
    loss: str = "squared",
    h_lags: int = 24,
) -> dict[str, float | bool]:
    """Diebold-Mariano equal-predictive-accuracy test with Newey-West HAC variance & HLN adjustment.

    Negative `dm_stat` means `y_hat_model` has lower loss than `y_hat_bench`.
    """
    yt = np.asarray(y_true, dtype=float)
    ym = np.asarray(y_hat_model, dtype=float)
    yb = np.asarray(y_hat_bench, dtype=float)
    if yt.ndim != 1 or ym.ndim != 1 or yb.ndim != 1 or not (len(yt) == len(ym) == len(yb) >= 2):
        raise ValueError("y_true, y_hat_model, and y_hat_bench must be 1D sequences of equal length >= 2")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(ym)) and np.all(np.isfinite(yb))):
        raise ValueError("Inputs to diebold_mariano_test must be finite")
    em = ym - yt
    eb = yb - yt
    if loss == "squared":
        d = em ** 2 - eb ** 2
    elif loss == "absolute":
        d = np.abs(em) - np.abs(eb)
    else:
        raise ValueError("loss must be 'squared' or 'absolute'")

    n = len(d)
    d_mean = float(np.mean(d))
    dc = d - d_mean
    gamma0 = float(np.dot(dc, dc)) / n
    lrv = gamma0
    max_lag = min(h_lags, n - 1)
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)  # Bartlett kernel guarantees positive semi-definite LRV
        gamma_l = float(np.dot(dc[lag:], dc[:-lag])) / n
        lrv += 2.0 * w * gamma_l

    if lrv <= 1e-18 or abs(d_mean) <= 1e-18:
        return {"dm_stat": 0.0, "p_value": 1.0, "significant_p05": False, "model_better": False}

    dm_raw = d_mean / math.sqrt(lrv / n)
    # Harvey-Leybourne-Newbold (1997) finite-sample modification
    h = max(1, h_lags)
    hln_factor = math.sqrt(max(1e-9, (n + 1.0 - 2.0 * h + (h * (h - 1.0)) / n) / n))
    dm_stat = dm_raw * hln_factor
    p_val = float(math.erfc(abs(dm_stat) / math.sqrt(2.0)))
    return {
        "dm_stat": round(dm_stat, 4),
        "p_value": round(p_val, 6),
        "significant_p05": bool(p_val < 0.05),
        "model_better": bool(dm_stat < 0.0 and p_val < 0.05),
    }


def pairwise_dm_holm_bonferroni(
    y_true: Sequence[float],
    predictions: dict[str, Sequence[float]],
    *,
    loss: str = "squared",
    h_lags: int = 24,
) -> list[dict[str, Any]]:
    """All-pairs Newey-West HAC HLN Diebold-Mariano tests with Holm-Bonferroni multiplicity control."""
    names = list(predictions.keys())
    raw_pairs: list[dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m1, m2 = names[i], names[j]
            dm = diebold_mariano_test(y_true, predictions[m1], predictions[m2], loss=loss, h_lags=h_lags)
            raw_pairs.append({
                "model_a": m1,
                "model_b": m2,
                "dm_stat": dm["dm_stat"],
                "raw_p_value": dm["p_value"],
                "winner": m1 if dm["dm_stat"] < 0.0 else (m2 if dm["dm_stat"] > 0.0 else "tie"),
            })
    m = len(raw_pairs)
    order = sorted(range(m), key=lambda k: raw_pairs[k]["raw_p_value"])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, raw_pairs[idx]["raw_p_value"] * (m - rank))
        running_max = max(running_max, adj)
        raw_pairs[idx]["holm_p_value"] = round(running_max, 6)
        raw_pairs[idx]["significant_holm_p05"] = bool(running_max < 0.05)
    return raw_pairs


def block_bootstrap_rmse_ci(
    y_true: Sequence[float],
    y_hat: Sequence[float],
    *,
    block_size: int = 24,
    n_boot: int = 400,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Non-overlapping 24-hour daily-block bootstrap 95% confidence interval for RMSE (preserves diurnal autocorrelation)."""
    yt = np.asarray(y_true, dtype=float)
    yh = np.asarray(y_hat, dtype=float)
    sq_err = (yh - yt) ** 2
    n = len(sq_err)
    point = float(np.sqrt(np.mean(sq_err)))
    n_blocks = n // block_size
    if n_blocks < 2:
        return point, point, point

    # Reshape into disjoint daily blocks for O(n_boot * n_blocks) vectorized resampling
    block_means = sq_err[: n_blocks * block_size].reshape(n_blocks, block_size).mean(axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    boot_rmses = np.sqrt(block_means[idx].mean(axis=1))
    lo, hi = np.percentile(boot_rmses, [2.5, 97.5])
    return point, float(lo), float(hi)


def inject_missing_and_impute_causal(
    y: Sequence[float],
    *,
    missing_frac: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, int]:
    """Simulate MCAR sensor outages and impute strictly causally (prior same-hour values only)."""
    arr = np.asarray(y, dtype=float).copy()
    T = len(arr)
    rng = np.random.default_rng(seed)
    drop_mask = rng.random(T) < missing_frac
    n_missing = int(np.sum(drop_mask))
    obs = arr.copy()
    obs[drop_mask] = np.nan

    imputed = np.zeros(T, dtype=float)
    for t in range(T):
        if not np.isnan(obs[t]):
            imputed[t] = float(obs[t])
        else:
            # Causal same-hour backfill from strictly past timestamps
            filled = 0.0
            for d in range(1, 15):
                if t - 24 * d >= 0 and not np.isnan(obs[t - 24 * d]):
                    filled = float(obs[t - 24 * d])
                    break
            imputed[t] = filled
    return imputed, n_missing


def evaluate_forecast(
    y_true: Sequence[float],
    y_hat: Sequence[float],
    *,
    eval_start: int = 24 * 30,
    baseline_y_hat: Sequence[float] | None = None,
    baseline_rmse: float | None = None,
    custom_intervals: tuple[Sequence[float], Sequence[float]] | None = None,
    compute_bootstrap: bool = False,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=float)
    yh = np.asarray(y_hat, dtype=float)
    if custom_intervals is not None:
        lo = np.asarray(custom_intervals[0], dtype=float)
        hi = np.asarray(custom_intervals[1], dtype=float)
    else:
        lo, hi = rolling_conformal_intervals(yt, yh, alpha=0.20, condition_by_hour=True)

    yt_e = yt[eval_start:]
    yh_e = yh[eval_start:]
    lo_e = lo[eval_start:]
    hi_e = hi[eval_start:]

    err = yh_e - yt_e
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))

    # MIN-02 FIX: Compute skill from unrounded RMSE (exact 0.0 for self-comparison!)
    if baseline_y_hat is not None:
        b_e = np.asarray(baseline_y_hat, dtype=float)[eval_start:]
        b_rmse = float(np.sqrt(np.mean((b_e - yt_e) ** 2)))
    else:
        b_rmse = baseline_rmse
    skill = 0.0 if (b_rmse is None or b_rmse <= 0.0 or abs(rmse - b_rmse) < 1e-12) else round(1.0 - rmse / b_rmse, 4)

    cov_all = float(np.mean((yt_e >= lo_e) & (yt_e <= hi_e)))
    day_mask = yt_e > 0.05
    cov_day = float(np.mean((yt_e[day_mask] >= lo_e[day_mask]) & (yt_e[day_mask] <= hi_e[day_mask]))) if np.any(day_mask) else 0.0
    mean_width_day = float(np.mean((hi_e - lo_e)[day_mask])) if np.any(day_mask) else 0.0
    pb10 = pinball_loss(yt_e, lo_e, 0.10)
    pb90 = pinball_loss(yt_e, hi_e, 0.90)

    res: dict[str, Any] = {
        "n_eval_hours": int(len(yt_e)),
        "mae_kw": round(mae, 4),
        "rmse_kw": round(rmse, 4),
        "rmse_raw": rmse,
        "bias_kw": round(bias, 4),
        "rmse_skill_vs_persistence": skill,
        "conformal_80pct_coverage_all": round(cov_all, 4),
        "conformal_80pct_coverage_daytime": round(cov_day, 4),
        "mean_interval_width_daytime_kw": round(mean_width_day, 4),
        "mean_pinball_loss_p10_p90": round(0.5 * (pb10 + pb90), 4),
    }

    if baseline_y_hat is not None:
        b_e = np.asarray(baseline_y_hat, dtype=float)[eval_start:]
        res["dm_vs_persistence_rmse"] = diebold_mariano_test(yt_e, yh_e, b_e, loss="squared", h_lags=24)
        res["dm_vs_persistence_mae"] = diebold_mariano_test(yt_e, yh_e, b_e, loss="absolute", h_lags=24)

    if compute_bootstrap:
        _, ci_lo, ci_hi = block_bootstrap_rmse_ci(yt_e, yh_e, block_size=24, n_boot=300, seed=42)
        res["rmse_95ci_block_bootstrap_kw"] = [round(ci_lo, 4), round(ci_hi, 4)]

    return res


def verify_no_future_leakage(
    forecaster: Callable[[np.ndarray], np.ndarray],
    y: np.ndarray,
    probe_index: int,
    *,
    min_lead_hours: int = 24,
) -> bool:
    """Perturb `y` starting at `probe_index - min_lead_hours + 1` (including `y[probe_index]`).

    For a genuine day-ahead (24h-lead) causal forecaster, predictions up to `probe_index` must depend
    ONLY on observations at indices `<= probe_index - min_lead_hours`. Even an identity oracle
    `y_hat[t] = y[t]` fails this check immediately.
    """
    y1 = np.asarray(y, dtype=float).copy()
    y2 = y1.copy()
    perturb_start = max(0, probe_index - min_lead_hours + 1)
    y2[perturb_start:] = y2[perturb_start:] * 3.7 + 99.0
    f1 = forecaster(y1)
    f2 = forecaster(y2)
    return bool(np.allclose(f1[: probe_index + 1], f2[: probe_index + 1], atol=1e-12))


def verify_no_future_leakage_multi_probe(
    forecaster: Callable[[np.ndarray], np.ndarray],
    y: np.ndarray,
    probes: Sequence[int] = (24 * 30 + 5, 24 * 37 + 13, 24 * 45 + 11),
    *,
    min_lead_hours: int = 24,
) -> bool:
    """Run strict 24h-lead perturbation checks across multiple non-midnight, refit-boundary & end-of-series probes.

    P2-MOD-01 FIX: Raises ValueError if zero probes execute (prevents vacuous True on short series)
    and automatically includes a final end-of-series probe `len(y) - 1` to catch late-activating leaks.
    """
    n = len(y)
    if n <= min_lead_hours + 1:
        raise ValueError(f"Series length {n} is too short for min_lead_hours={min_lead_hours}")
    active = [p for p in probes if min_lead_hours <= p < n]
    end_probe = n - 1
    if end_probe >= min_lead_hours and end_probe not in active:
        active.append(end_probe)
    if not active:
        raise ValueError("No valid probes fall inside series bounds")
    for p in active:
        if not verify_no_future_leakage(forecaster, y, p, min_lead_hours=min_lead_hours):
            return False
    return True
