#!/usr/bin/env python3
"""ECHO Strictly Offline Rolling 30-60 Day EMOS & Quantile-Mapping Calibrator (Wave 4.2).

Keeps ECHO's C++20/Kokkos prognostic core 100% pure physics while providing optional,
strictly offline statistical post-processing for sub-2 km station micro-siting:
  1. Gaussian EMOS (`GaussianEMOS`) for near-surface temperature (`T2m`):
       Y ~ N(a + b * ens_mean, c + d * ens_var), fitted by minimizing exact Gaussian CRPS.
  2. Zero-Truncated Normal EMOS (`TruncatedNormalEMOS`) for 10 m wind speed (`wind10m >= 0`):
       Y ~ N_0(a + b * ens_mean, c + d * ens_var), Thorarinsdottir & Gneiting (2010) CRPS.
  3. Rolling Empirical Quantile Mapping (`QuantileMappingQPF`) for precipitation (`QPF >= 0`):
       Calibrates dry-day frequency and wet-day intensity distribution monotonically.

Zero external ML or SciPy dependencies (pure NumPy + Python stdlib).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRTPI = 1.0 / math.sqrt(math.pi)
_ERF_VEC = np.vectorize(math.erf, otypes=[np.float64])


# ============================================================================
# Pure-NumPy Normal PDF / CDF / Inverse CDF & Verification Metrics
# ============================================================================
def norm_pdf(z: np.ndarray) -> np.ndarray:
    z_a = np.asarray(z, dtype=np.float64)
    return _INV_SQRT2PI * np.exp(-0.5 * np.clip(z_a, -30.0, 30.0) ** 2)


def norm_cdf(z: np.ndarray) -> np.ndarray:
    z_a = np.asarray(z, dtype=np.float64)
    return 0.5 * (1.0 + _ERF_VEC(np.clip(z_a, -12.0, 12.0) * _INV_SQRT2))


def norm_ppf(p: np.ndarray) -> np.ndarray:
    """Acklam's rational approximation to standard normal inverse CDF (< 1.15e-9 error)."""
    p_a = np.clip(np.asarray(p, dtype=np.float64), 1.0e-12, 1.0 - 1.0e-12)
    a = (
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e00, 3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    out = np.empty_like(p_a)

    lo = p_a < p_low
    hi = p_a > p_high
    mid = (~lo) & (~hi)

    if np.any(lo):
        q = np.sqrt(-2.0 * np.log(p_a[lo]))
        out[lo] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if np.any(mid):
        q = p_a[mid] - 0.5
        r = q * q
        out[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    if np.any(hi):
        q = np.sqrt(-2.0 * np.log(1.0 - p_a[hi]))
        out[hi] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    return out


def fair_crps(members: np.ndarray, obs: np.ndarray) -> float:
    """Exact unbiased finite-ensemble Fair CRPS (Ferro 2014) for shape (N, M) vs (N,)."""
    x = np.asarray(members, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n_obs, m_ens = x.shape
    if n_obs == 0 or m_ens == 0:
        return 0.0
    term1 = np.mean(np.abs(x - y[:, None]), axis=1)
    if m_ens == 1:
        return float(np.mean(term1))
    xs = np.sort(x, axis=1)
    weights = (2.0 * np.arange(m_ens, dtype=np.float64) - float(m_ens) + 1.0)
    term2 = np.sum(xs * weights[None, :], axis=1) / float(m_ens * (m_ens - 1))
    return float(np.mean(term1 - term2))


def spread_skill_metrics(members: np.ndarray, obs: np.ndarray) -> dict[str, float]:
    """Compute RMSE, bias, Fortin (2014) corrected RMS spread, Spread-Skill Ratio, and Fair CRPS."""
    x = np.asarray(members, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    n_obs, m_ens = x.shape
    ens_mean = np.mean(x, axis=1)
    err = ens_mean - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    if m_ens > 1:
        var = np.var(x, axis=1, ddof=1)
        spread_raw = float(np.sqrt(np.mean(var)))
        spread_corr = spread_raw * math.sqrt((m_ens + 1.0) / float(m_ens))
    else:
        spread_raw = 0.0
        spread_corr = 0.0
    ssr = (spread_corr / rmse) if rmse > 1.0e-12 else 0.0
    return {
        "n_samples": float(n_obs),
        "n_members": float(m_ens),
        "rmse": rmse,
        "bias": bias,
        "spread_raw": spread_raw,
        "spread_corrected": spread_corr,
        "spread_skill_ratio": ssr,
        "fair_crps": fair_crps(x, y),
    }


def brier_skill_score(prob: np.ndarray, obs: np.ndarray, threshold: float) -> float:
    """Compute Brier Skill Score (1 - BS / BS_climo) for event (obs >= threshold)."""
    p = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    o = (np.asarray(obs, dtype=np.float64) >= float(threshold)).astype(np.float64)
    bs = float(np.mean((p - o) ** 2))
    br = float(np.mean(o))
    bs_ref = br * (1.0 - br)
    if bs_ref <= 1.0e-12:
        return 1.0 if bs <= 1.0e-12 else -1.0
    return 1.0 - bs / bs_ref


def select_rolling_window(
    timestamps_utc: Sequence[datetime],
    target_utc: datetime,
    *,
    window_days: int = 45,
    min_days: int = 30,
    max_days: int = 60,
) -> np.ndarray:
    """Return boolean mask of training records strictly within [target - window_days, target)."""
    wd = int(np.clip(window_days, min_days, max_days))
    t_end = target_utc.astimezone(timezone.utc)
    t_start = t_end - timedelta(days=wd)
    mask = np.zeros(len(timestamps_utc), dtype=bool)
    for idx, ts in enumerate(timestamps_utc):
        t_u = ts.astimezone(timezone.utc)
        if t_start <= t_u < t_end:
            mask[idx] = True
    return mask


# ============================================================================
# 1. Gaussian EMOS for T2m (Exact Analytical CRPS + Gradient)
# ============================================================================
def gaussian_crps(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> np.ndarray:
    sig = np.maximum(1.0e-5, np.asarray(sigma, dtype=np.float64))
    z = (np.asarray(y, dtype=np.float64) - np.asarray(mu, dtype=np.float64)) / sig
    return sig * (z * (2.0 * norm_cdf(z) - 1.0) + 2.0 * norm_pdf(z) - _INV_SQRTPI)


@dataclass
class GaussianEMOS:
    """Gaussian EMOS: Y ~ N(a + b * ens_mean, c + d * ens_var), c > 0, d >= 0."""

    a: float = 0.0
    b: float = 1.0
    c: float = 0.25
    d: float = 1.0
    window_days: int = 45
    train_crps: float = 0.0

    def fit(
        self,
        members: np.ndarray,
        obs: np.ndarray,
        *,
        window_days: int = 45,
        max_iter: int = 400,
    ) -> "GaussianEMOS":
        x = np.asarray(members, dtype=np.float64)
        y = np.asarray(obs, dtype=np.float64)
        m_bar = np.mean(x, axis=1)
        s2 = np.var(x, axis=1, ddof=1) if x.shape[1] > 1 else np.zeros_like(m_bar)

        # OLS warm start for (a, b) and residual variance for (c, d)
        var_m = float(np.var(m_bar))
        if var_m > 1.0e-8:
            b0 = float(np.cov(m_bar, y, ddof=0)[0, 1] / var_m)
            b0 = float(np.clip(b0, 0.2, 2.5))
        else:
            b0 = 1.0
        a0 = float(np.mean(y) - b0 * np.mean(m_bar))
        res2 = (y - (a0 + b0 * m_bar)) ** 2
        mean_res2 = max(1.0e-4, float(np.mean(res2)))
        mean_s2 = max(1.0e-4, float(np.mean(s2)))
        c0 = 0.35 * mean_res2
        d0 = 0.65 * mean_res2 / mean_s2

        # Optimize theta = [a, b, log_c, log_d] with exact analytical CRPS gradients (Adam)
        theta = np.array([a0, b0, math.log(max(1.0e-5, c0)), math.log(max(1.0e-5, d0))], dtype=np.float64)
        m_adam = np.zeros(4, dtype=np.float64)
        v_adam = np.zeros(4, dtype=np.float64)
        lr = 0.04
        best_loss = float("inf")
        best_theta = theta.copy()

        for step in range(1, max_iter + 1):
            a_v, b_v = theta[0], theta[1]
            c_v = math.exp(float(np.clip(theta[2], -12.0, 8.0)))
            d_v = math.exp(float(np.clip(theta[3], -12.0, 8.0)))

            mu = a_v + b_v * m_bar
            var = c_v + d_v * s2
            sig = np.sqrt(np.maximum(1.0e-8, var))
            z = (y - mu) / sig
            phi_z = norm_pdf(z)
            Phi_z = norm_cdf(z)

            loss = float(np.mean(sig * (z * (2.0 * Phi_z - 1.0) + 2.0 * phi_z - _INV_SQRTPI)))
            if loss < best_loss:
                best_loss = loss
                best_theta = theta.copy()

            # Exact derivatives: dCRPS/dmu = 1 - 2*Phi(z), dCRPS/dsigma = 2*phi(z) - 1/sqrt(pi)
            d_mu = (1.0 - 2.0 * Phi_z) / float(len(y))
            d_sig = (2.0 * phi_z - _INV_SQRTPI) / float(len(y))
            d_var = d_sig / (2.0 * sig)

            grad = np.array([
                float(np.sum(d_mu)),
                float(np.sum(d_mu * m_bar)),
                float(np.sum(d_var)) * c_v,
                float(np.sum(d_var * s2)) * d_v,
            ], dtype=np.float64)
            grad = np.clip(grad, -50.0, 50.0)

            m_adam = 0.9 * m_adam + 0.1 * grad
            v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
            m_hat = m_adam / (1.0 - 0.9 ** step)
            v_hat = v_adam / (1.0 - 0.999 ** step)
            theta -= lr * m_hat / (np.sqrt(v_hat) + 1.0e-8)

        self.a = float(best_theta[0])
        self.b = float(best_theta[1])
        self.c = float(math.exp(float(np.clip(best_theta[2], -12.0, 8.0))))
        self.d = float(math.exp(float(np.clip(best_theta[3], -12.0, 8.0))))
        self.window_days = int(window_days)
        self.train_crps = float(best_loss)
        return self

    def predict_params(self, members: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(members, dtype=np.float64)
        m_bar = np.mean(x, axis=1)
        s2 = np.var(x, axis=1, ddof=1) if x.shape[1] > 1 else np.zeros_like(m_bar)
        mu = self.a + self.b * m_bar
        sigma = np.sqrt(np.maximum(1.0e-6, self.c + self.d * s2))
        return mu, sigma

    def calibrate_members(self, members: np.ndarray) -> np.ndarray:
        """Map raw ensemble members to calibrated N(mu, sigma^2) preserving member rank order."""
        x = np.asarray(members, dtype=np.float64)
        n_obs, m_ens = x.shape
        mu, sigma = self.predict_params(x)
        probs = (np.arange(1, m_ens + 1, dtype=np.float64) - 0.5) / float(m_ens)
        q_std = norm_ppf(probs)
        order = np.argsort(x, axis=1)
        out = np.empty_like(x)
        rows = np.arange(n_obs)[:, None]
        out[rows, order] = mu[:, None] + sigma[:, None] * q_std[None, :]
        return out


# ============================================================================
# 2. Zero-Truncated Normal EMOS for 10 m Wind Speed (wind10m >= 0)
# ============================================================================
def truncated_normal_crps(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact zero-truncated normal CRPS (Thorarinsdottir & Gneiting 2010, Eq. 6)."""
    sig = np.maximum(1.0e-5, np.asarray(sigma, dtype=np.float64))
    y_pos = np.maximum(0.0, np.asarray(y, dtype=np.float64))
    mu_a = np.asarray(mu, dtype=np.float64)
    z = (y_pos - mu_a) / sig
    a0 = mu_a / sig
    Phi_a0 = np.maximum(1.0e-6, norm_cdf(a0))
    Phi_z = norm_cdf(z)
    phi_z = norm_pdf(z)
    Phi_2a0 = norm_cdf(math.sqrt(2.0) * a0)
    term = (
        z * (2.0 * Phi_z + Phi_a0 - 2.0)
        + 2.0 * phi_z
        - (Phi_2a0 / (math.sqrt(math.pi) * Phi_a0))
    )
    return np.maximum(0.0, (sig / Phi_a0) * term)


@dataclass
class TruncatedNormalEMOS:
    """Zero-truncated Normal EMOS for non-negative 10 m wind speed [m/s]."""

    a: float = 0.0
    b: float = 1.0
    c: float = 0.5
    d: float = 1.0
    window_days: int = 45
    train_crps: float = 0.0

    def fit(
        self,
        members: np.ndarray,
        obs: np.ndarray,
        *,
        window_days: int = 45,
        max_iter: int = 350,
    ) -> "TruncatedNormalEMOS":
        x = np.maximum(0.0, np.asarray(members, dtype=np.float64))
        y = np.maximum(0.0, np.asarray(obs, dtype=np.float64))
        m_bar = np.mean(x, axis=1)
        s2 = np.var(x, axis=1, ddof=1) if x.shape[1] > 1 else np.zeros_like(m_bar)

        # OLS warm start
        var_m = float(np.var(m_bar))
        b0 = float(np.clip(np.cov(m_bar, y, ddof=0)[0, 1] / var_m, 0.2, 2.5)) if var_m > 1.0e-8 else 1.0
        a0 = float(np.mean(y) - b0 * np.mean(m_bar))
        res2 = (y - np.maximum(0.0, a0 + b0 * m_bar)) ** 2
        mean_res2 = max(1.0e-3, float(np.mean(res2)))
        mean_s2 = max(1.0e-3, float(np.mean(s2)))

        theta = np.array([a0, b0, math.log(0.4 * mean_res2), math.log(0.6 * mean_res2 / mean_s2)], dtype=np.float64)

        def _obj(th: np.ndarray) -> float:
            c_v = math.exp(float(np.clip(th[2], -10.0, 7.0)))
            d_v = math.exp(float(np.clip(th[3], -10.0, 7.0)))
            mu = th[0] + th[1] * m_bar
            sig = np.sqrt(np.maximum(1.0e-6, c_v + d_v * s2))
            return float(np.mean(truncated_normal_crps(mu, sig, y)))

        # Central finite-difference Adam (4 parameters -> instant in NumPy)
        m_adam = np.zeros(4, dtype=np.float64)
        v_adam = np.zeros(4, dtype=np.float64)
        lr = 0.04
        eps = 1.0e-4
        best_loss = _obj(theta)
        best_theta = theta.copy()

        for step in range(1, max_iter + 1):
            grad = np.zeros(4, dtype=np.float64)
            for k in range(4):
                tp = theta.copy()
                tm = theta.copy()
                tp[k] += eps
                tm[k] -= eps
                grad[k] = (_obj(tp) - _obj(tm)) / (2.0 * eps)
            grad = np.clip(grad, -50.0, 50.0)
            m_adam = 0.9 * m_adam + 0.1 * grad
            v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
            m_hat = m_adam / (1.0 - 0.9 ** step)
            v_hat = v_adam / (1.0 - 0.999 ** step)
            theta -= lr * m_hat / (np.sqrt(v_hat) + 1.0e-8)
            cur = _obj(theta)
            if cur < best_loss:
                best_loss = cur
                best_theta = theta.copy()

        self.a = float(best_theta[0])
        self.b = float(best_theta[1])
        self.c = float(math.exp(float(np.clip(best_theta[2], -10.0, 7.0))))
        self.d = float(math.exp(float(np.clip(best_theta[3], -10.0, 7.0))))
        self.window_days = int(window_days)
        self.train_crps = float(best_loss)
        return self

    def predict_params(self, members: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.maximum(0.0, np.asarray(members, dtype=np.float64))
        m_bar = np.mean(x, axis=1)
        s2 = np.var(x, axis=1, ddof=1) if x.shape[1] > 1 else np.zeros_like(m_bar)
        mu = self.a + self.b * m_bar
        sigma = np.sqrt(np.maximum(1.0e-6, self.c + self.d * s2))
        return mu, sigma

    def calibrate_members(self, members: np.ndarray) -> np.ndarray:
        """Map raw wind ensemble onto exact zero-truncated normal quantiles (strictly >= 0)."""
        x = np.maximum(0.0, np.asarray(members, dtype=np.float64))
        n_obs, m_ens = x.shape
        mu, sigma = self.predict_params(x)
        probs = (np.arange(1, m_ens + 1, dtype=np.float64) - 0.5) / float(m_ens)
        cdf0 = norm_cdf(-mu / sigma)
        # Inverse CDF of N_0(mu, sigma^2): mu + sigma * Phi^{-1}(cdf0 + p * (1 - cdf0))
        u = np.clip(cdf0[:, None] + probs[None, :] * (1.0 - cdf0[:, None]), 1.0e-12, 1.0 - 1.0e-12)
        q_vals = np.maximum(0.0, mu[:, None] + sigma[:, None] * norm_ppf(u))
        order = np.argsort(x, axis=1)
        out = np.empty_like(x)
        rows = np.arange(n_obs)[:, None]
        out[rows, order] = q_vals
        return out

    def exceedance_prob(self, members: np.ndarray, threshold: float) -> np.ndarray:
        mu, sigma = self.predict_params(members)
        t = max(0.0, float(threshold))
        cdf0 = norm_cdf(-mu / sigma)
        cdf_t = norm_cdf((t - mu) / sigma)
        surv = (1.0 - cdf_t) / np.maximum(1.0e-9, 1.0 - cdf0)
        return np.clip(surv, 0.0, 1.0)


# ============================================================================
# 3. Empirical Quantile Mapping for Non-Negative Precipitation (QPF)
# ============================================================================
@dataclass
class QuantileMappingQPF:
    """Rolling 30-60 day empirical quantile mapper for precipitation [mm] with dry-day guard.

    Preserves exact 0.0 -> 0.0 on strictly dry cells in ALL regimes (zero phantom rain!):
      - Wet-biased forecast (P(fcst==0) <= P(obs==0)): unconditional quantile mapping trims
        false drizzle cleanly to 0.0 while de-biasing wet intensities.
      - Dry-biased forecast (P(fcst==0) > P(obs==0)): dry cells stay strictly 0.0 while positive
        rain maps via conditional wet-day quantiles anchored at (0, 0).
    """

    fcst_quantiles: list[float] | None = None
    obs_quantiles: list[float] | None = None
    wet_fcst_quantiles: list[float] | None = None
    wet_obs_quantiles: list[float] | None = None
    is_dry_biased: bool = False
    dry_thresh_mm: float = 0.1
    tail_ratio: float = 1.0
    window_days: int = 45

    def fit(
        self,
        members: np.ndarray,
        obs: np.ndarray,
        *,
        n_quantiles: int = 101,
        dry_thresh_mm: float = 0.1,
        window_days: int = 45,
    ) -> "QuantileMappingQPF":
        x = np.maximum(0.0, np.asarray(members, dtype=np.float64))
        y = np.maximum(0.0, np.asarray(obs, dtype=np.float64))
        self.dry_thresh_mm = float(dry_thresh_mm)
        self.window_days = int(window_days)

        probs = np.linspace(0.0, 1.0, max(11, int(n_quantiles)))
        x_pool = x.ravel()
        p_dry_fcst = float(np.mean(x_pool <= self.dry_thresh_mm))
        p_dry_obs = float(np.mean(y <= self.dry_thresh_mm))
        self.is_dry_biased = bool(p_dry_fcst > p_dry_obs + 1.0e-6)

        fq = np.quantile(x_pool, probs)
        oq = np.quantile(y, probs)
        oq = np.where(oq < self.dry_thresh_mm, 0.0, oq)
        # Ensure dry plateau in fq never maps 0.0 to positive rain
        oq = np.where(fq <= 0.0, 0.0, oq)

        # Conditional wet-day quantiles anchored at (0.0, 0.0) for dry-biased regime
        x_wet = x_pool[x_pool > self.dry_thresh_mm]
        y_wet = y[y > self.dry_thresh_mm]
        if x_wet.size >= 5 and y_wet.size >= 5:
            wet_probs = np.linspace(0.0, 1.0, max(11, int(n_quantiles)))
            wfq = np.concatenate(([0.0], np.quantile(x_wet, wet_probs)))
            woq = np.concatenate(([0.0], np.quantile(y_wet, wet_probs)))
            hi_f = float(np.quantile(x_wet, 0.90))
            hi_o = float(np.quantile(y_wet, 0.90))
        else:
            wfq = fq.copy()
            woq = oq.copy()
            hi_f = float(np.quantile(x_pool, 0.95))
            hi_o = float(np.quantile(y, 0.95))

        self.tail_ratio = float(np.clip(hi_o / hi_f, 0.25, 3.0)) if hi_f > 0.5 else 1.0
        self.fcst_quantiles = [float(v) for v in fq]
        self.obs_quantiles = [float(v) for v in oq]
        self.wet_fcst_quantiles = [float(v) for v in wfq]
        self.wet_obs_quantiles = [float(v) for v in woq]
        return self

    def calibrate(self, values: np.ndarray) -> np.ndarray:
        """Apply monotonic quantile mapping to 1D/2D/3D precipitation array [mm] (exact 0 -> 0)."""
        if not self.fcst_quantiles or not self.obs_quantiles:
            raise RuntimeError("QuantileMappingQPF must be fitted before calling calibrate()")
        arr = np.maximum(0.0, np.asarray(values, dtype=np.float64))
        if self.is_dry_biased and self.wet_fcst_quantiles and self.wet_obs_quantiles:
            fq = np.asarray(self.wet_fcst_quantiles, dtype=np.float64)
            oq = np.asarray(self.wet_obs_quantiles, dtype=np.float64)
        else:
            fq = np.asarray(self.fcst_quantiles, dtype=np.float64)
            oq = np.asarray(self.obs_quantiles, dtype=np.float64)

        mapped = np.interp(arr, fq, oq)
        above = arr > fq[-1]
        if np.any(above):
            mapped = np.where(above, oq[-1] + (arr - fq[-1]) * self.tail_ratio, mapped)
        # Strictly guarantee zero phantom rain on dry (0.0 mm) cells
        mapped = np.where(arr <= 0.0, 0.0, np.maximum(0.0, mapped))
        return mapped


# ============================================================================
# Serialization & Built-In Quantitative Self-Test
# ============================================================================
def save_calibration_params(
    path: str | Path,
    *,
    t2m_emos: GaussianEMOS | None = None,
    wind10m_emos: TruncatedNormalEMOS | None = None,
    qpf_qm: QuantileMappingQPF | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    payload: dict[str, Any] = {
        "schema_version": "echo.emos.v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "meta": meta or {},
    }
    if t2m_emos is not None:
        payload["t2m_emos"] = asdict(t2m_emos)
    if wind10m_emos is not None:
        payload["wind10m_emos"] = asdict(wind10m_emos)
    if qpf_qm is not None:
        payload["qpf_qm"] = asdict(qpf_qm)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return p


def load_calibration_params(path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, Any] = {"meta": raw.get("meta", {})}
    if "t2m_emos" in raw:
        out["t2m_emos"] = GaussianEMOS(**raw["t2m_emos"])
    if "wind10m_emos" in raw:
        out["wind10m_emos"] = TruncatedNormalEMOS(**raw["wind10m_emos"])
    if "qpf_qm" in raw:
        out["qpf_qm"] = QuantileMappingQPF(**raw["qpf_qm"])
    return out


def run_self_test() -> int:
    """Quantitative verification proving Fair CRPS & Spread-Skill improvement on biased/under-dispersed ensembles."""
    rng = np.random.default_rng(202612)
    n_train, n_test, m_ens = 1200, 600, 16

    # 1. Synthetic biased (+2.1 K) & under-dispersed (0.4x true spread) T2m ensemble
    def _gen_t2m(n: int) -> tuple[np.ndarray, np.ndarray]:
        base = rng.normal(288.0, 6.0, size=n)
        true_err = rng.normal(0.0, 1.8, size=n)
        obs = base + true_err
        raw_mem = (base + 2.1)[:, None] + rng.normal(0.0, 0.55, size=(n, m_ens))
        return raw_mem, obs

    x_tr, y_tr = _gen_t2m(n_train)
    x_te, y_te = _gen_t2m(n_test)
    t_emos = GaussianEMOS().fit(x_tr, y_tr, window_days=45)
    raw_t = spread_skill_metrics(x_te, y_te)
    cal_t = spread_skill_metrics(t_emos.calibrate_members(x_te), y_te)

    # 2. Synthetic positively-biased & under-dispersed 10 m wind speed ensemble (>= 0)
    def _gen_wind(n: int) -> tuple[np.ndarray, np.ndarray]:
        base = rng.gamma(shape=3.0, scale=2.2, size=n)
        obs = np.maximum(0.0, base + rng.normal(0.0, 1.6, size=n))
        raw_mem = np.maximum(0.0, (1.28 * base + 1.2)[:, None] + rng.normal(0.0, 0.45, size=(n, m_ens)))
        return raw_mem, obs

    wx_tr, wy_tr = _gen_wind(n_train)
    wx_te, wy_te = _gen_wind(n_test)
    w_emos = TruncatedNormalEMOS().fit(wx_tr, wy_tr, window_days=45)
    raw_w = spread_skill_metrics(wx_te, wy_te)
    w_cal_mem = w_emos.calibrate_members(wx_te)
    cal_w = spread_skill_metrics(w_cal_mem, wy_te)

    # 3. Realistic non-inverse-crime QPF ensembles (shared latent signal + INDEPENDENT obs & forecast errors
    #    producing genuine false alarms & misses!) for BOTH wet-biased and dry-biased regimes:
    def _gen_qpf(n: int, *, wet_biased: bool) -> tuple[np.ndarray, np.ndarray]:
        z_lat = rng.normal(0.0, 1.0, size=n)
        # Observed precipitation driven by latent moisture + independent obs realization noise
        obs_sig = z_lat + rng.normal(0.0, 0.50, size=n) - 0.35
        obs = np.where(obs_sig > 0.0, (4.0 * np.maximum(0.0, obs_sig)) ** 1.35, 0.0)
        # Forecast ensemble has independent synoptic error + member spread + systematic wet or dry bias
        fcst_err = rng.normal(0.0, 0.45, size=n)
        mem_sig = (z_lat + fcst_err)[:, None] + rng.normal(0.0, 0.35, size=(n, m_ens))
        if wet_biased:
            # Wet-biased: lower trigger threshold (false alarms) + 1.65x intensity over-prediction + drizzle
            raw_mem = np.where(mem_sig > -0.05, 1.65 * (4.0 * np.maximum(0.0, mem_sig + 0.05)) ** 1.35 + 0.5, 0.0)
        else:
            # Dry-biased: higher trigger threshold (misses, P(fcst==0) > P(obs==0)) + 0.55x intensity under-prediction
            raw_mem = np.where(mem_sig > 0.70, 0.55 * (4.0 * np.maximum(0.0, mem_sig - 0.70)) ** 1.35, 0.0)
        return raw_mem, obs

    qx_tr, qy_tr = _gen_qpf(n_train, wet_biased=True)
    qx_te, qy_te = _gen_qpf(n_test, wet_biased=True)
    qm_wet = QuantileMappingQPF().fit(qx_tr, qy_tr, window_days=45)
    raw_q_wet = fair_crps(qx_te, qy_te)
    cal_q_wet = fair_crps(qm_wet.calibrate(qx_te), qy_te)

    dx_tr, dy_tr = _gen_qpf(n_train, wet_biased=False)
    dx_te, dy_te = _gen_qpf(n_test, wet_biased=False)
    qm_dry = QuantileMappingQPF().fit(dx_tr, dy_tr, window_days=45)
    raw_q_dry = fair_crps(dx_te, dy_te)
    cal_q_dry_arr = qm_dry.calibrate(dx_te)
    cal_q_dry = fair_crps(cal_q_dry_arr, dy_te)
    dry_zero_val = float(qm_dry.calibrate(np.array([0.0]))[0])

    print("====================================================================")
    print("  ECHO Wave 4.2 Offline Rolling EMOS / Quantile-Mapping Self-Test")
    print("====================================================================")
    print(
        f"  T2m EMOS      : Fair CRPS {raw_t['fair_crps']:.3f} -> {cal_t['fair_crps']:.3f} K | "
        f"SSR {raw_t['spread_skill_ratio']:.3f} -> {cal_t['spread_skill_ratio']:.3f} | "
        f"Bias {raw_t['bias']:+.2f} -> {cal_t['bias']:+.2f} K"
    )
    print(
        f"  Wind10m EMOS  : Fair CRPS {raw_w['fair_crps']:.3f} -> {cal_w['fair_crps']:.3f} m/s | "
        f"SSR {raw_w['spread_skill_ratio']:.3f} -> {cal_w['spread_skill_ratio']:.3f} | "
        f"min={float(np.min(w_cal_mem)):.3f} m/s"
    )
    print(
        f"  QPF QM (wet)  : Fair CRPS {raw_q_wet:.3f} -> {cal_q_wet:.3f} mm "
        f"({100.0 * (1.0 - cal_q_wet / max(1e-9, raw_q_wet)):.1f}% reduction)"
    )
    print(
        f"  QPF QM (dry)  : Fair CRPS {raw_q_dry:.3f} -> {cal_q_dry:.3f} mm "
        f"({100.0 * (1.0 - cal_q_dry / max(1e-9, raw_q_dry)):.1f}% reduction) | cal(0.0)={dry_zero_val:.6f} mm"
    )

    ok = True
    ok &= cal_t["fair_crps"] < 0.65 * raw_t["fair_crps"]
    ok &= 0.85 <= cal_t["spread_skill_ratio"] <= 1.15
    ok &= abs(cal_t["bias"]) < 0.30
    ok &= cal_w["fair_crps"] < 0.65 * raw_w["fair_crps"]
    ok &= 0.80 <= cal_w["spread_skill_ratio"] <= 1.20
    ok &= float(np.min(w_cal_mem)) >= 0.0
    ok &= cal_q_wet < 0.70 * raw_q_wet
    ok &= cal_q_dry < raw_q_dry
    ok &= (dry_zero_val == 0.0) and float(np.min(cal_q_dry_arr)) >= 0.0
    print("  [PASS] All EMOS & QPF quantile-mapping checks passed!" if ok else "  [FAIL] Calibration check failed!")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="ECHO Offline Rolling 30-60 Day EMOS / Quantile-Mapping Calibrator")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic biased/under-dispersed EMOS verification")
    ap.add_argument("--fit-npz", default=None, help="Input NPZ with t2m_mem/t2m_obs, wind_mem/wind_obs, qpf_mem/qpf_obs")
    ap.add_argument("--apply-npz", default=None, help="Input NPZ to calibrate using --params")
    ap.add_argument("--params", default="emos_params.json", help="Calibration JSON path (write for --fit, read for --apply)")
    ap.add_argument("--out-npz", default=None, help="Output calibrated NPZ path for --apply-npz")
    ap.add_argument("--window-days", type=int, default=45, help="Rolling training window [30..60 days]")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.fit_npz:
        data = np.load(args.fit_npz)
        t_em = GaussianEMOS().fit(data["t2m_mem"], data["t2m_obs"], window_days=args.window_days) if "t2m_mem" in data else None
        w_em = TruncatedNormalEMOS().fit(data["wind_mem"], data["wind_obs"], window_days=args.window_days) if "wind_mem" in data else None
        q_qm = QuantileMappingQPF().fit(data["qpf_mem"], data["qpf_obs"], window_days=args.window_days) if "qpf_mem" in data else None
        save_calibration_params(args.params, t2m_emos=t_em, wind10m_emos=w_em, qpf_qm=q_qm, meta={"window_days": args.window_days})
        print(f"[calibrate_emos] Saved rolling {args.window_days}-day parameters -> {args.params}")
        return 0

    if args.apply_npz:
        params = load_calibration_params(args.params)
        data = np.load(args.apply_npz)
        out_dict: dict[str, np.ndarray] = {}
        if "t2m_mem" in data and "t2m_emos" in params:
            out_dict["t2m_cal"] = params["t2m_emos"].calibrate_members(data["t2m_mem"])
        if "wind_mem" in data and "wind10m_emos" in params:
            out_dict["wind_cal"] = params["wind10m_emos"].calibrate_members(data["wind_mem"])
        if "qpf_mem" in data and "qpf_qm" in params:
            out_dict["qpf_cal"] = params["qpf_qm"].calibrate(data["qpf_mem"])
        out_p = Path(args.out_npz or "calibrated_forecast.npz")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_p, **out_dict)
        print(f"[calibrate_emos] Wrote calibrated outputs -> {out_p} ({list(out_dict.keys())})")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
