#!/usr/bin/env python3
"""Blind probabilistic, deterministic & spatial-pluminess verification suite for ECHO forecasts.

Evaluates ECHO CF-1.10 NetCDF-4 ensemble forecasts against held-out SWOB-ML / NDBC buoy
stations (holdout == 1 in echo_obs.csv, or all rows with --include-all), computing:
  - Multi-variable verification (T2m, Q2m, U10m, V10m, wind10m, dbz, precip)
  - Deterministic Ensemble-Mean RMSE, MAE, Bias, Pearson r, and Wind-Direction Bias
  - Ensemble Spread, Spread-Skill Ratio, and Fair Ensemble CRPS (Gneiting & Raftery 2007)
  - Brier Score & Brier Skill Score (BSS) for threshold exceedances
  - Head-to-head skill gain vs. coarse baseline driver (--lbc-baseline echo_lbc.nc)
    evaluated at the exact same stations & valid forecast lead time
  - Spatial pluminess & grid-scale noise diagnostics (2dx checkerboard ratio,
    2D FFT [2dx-4dx] energy tail & spectral slope, horizontal gradient roughness,
    and isolated popcorn-plume spike fraction)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import LambertConformalProjection, build_sleve_z_s
from fetch_drivers import rotate_grid_winds_to_earth

try:
    import hdf5plugin as _hdf5plugin  # noqa: F401  # Registers HDF5 Zstd (32015) plugin if installed
except ImportError:
    _hdf5plugin = None

try:
    from netCDF4 import Dataset
except ImportError:
    Dataset = None

try:
    import requests
except ImportError:
    requests = None

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None


DEFAULT_MULTI_VARS = ("T2m", "Q2m", "U10m", "V10m", "wind10m")

VAR_MAP: dict[str, tuple[str, str, str]] = {
    "t2m": ("t2m_mean", "member_t2m", "K"),
    "q2m": ("q2m_mean", "member_q2m", "kg/kg"),
    "u10m": ("u10m_mean", "member_u10m", "m/s"),
    "v10m": ("v10m_mean", "member_v10m", "m/s"),
    "wind10m": ("wind10m_mean", "member_wind10m", "m/s"),
    "dbz": ("dbz_comp_mean", "member_dbz_comp", "dBZ"),
    "precip": ("precip_total_mean", "member_precip_total", "mm"),
}

SPREAD_VAR_MAP: dict[str, str] = {
    "t2m": "t2m_spread",
    "q2m": "q2m_spread",
    "u10m": "u10m_spread",
    "v10m": "v10m_spread",
    "wind10m": "wind10m_spread",
    "dbz": "dbz_comp_spread",
    "precip": "precip_total_spread",
}


def fair_ensemble_crps(members: np.ndarray, obs: np.ndarray) -> float:
    """Exact fair CRPS for ensemble members shape (n_obs, n_ens) vs obs shape (n_obs,)."""
    n_obs, m = members.shape
    if n_obs == 0 or m == 0:
        return float("nan")
    term1 = np.mean(np.abs(members - obs[:, None]), axis=1)
    if m < 2:
        return float(np.mean(term1))
    diffs = np.abs(members[:, :, None] - members[:, None, :])
    term2 = np.sum(diffs, axis=(1, 2)) / (2.0 * m * (m - 1))
    return float(np.mean(term1 - term2))


def brier_skill_score(probs: np.ndarray, obs_binary: np.ndarray) -> tuple[float, float]:
    """Return (Brier Score, Brier Skill Score vs climatology)."""
    if len(probs) == 0:
        return float("nan"), float("nan")
    bs = float(np.mean((probs - obs_binary) ** 2))
    clim = float(np.mean(obs_binary))
    bs_clim = float(np.mean((clim - obs_binary) ** 2))
    bss = (1.0 - bs / bs_clim) if bs_clim > 1e-12 else 0.0
    return bs, bss


def _parse_iso_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).strip().replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def _compute_zeta_w(nz: int, z_top: float, dz_stretch: float) -> np.ndarray:
    """Mirror prep/grid.py controlled-dz_min vertical level spacing."""
    eta_w = np.arange(nz + 1, dtype=np.float64) / float(nz)
    stretch = max(1.0, float(dz_stretch))
    if stretch > 1.01 and nz > 1:
        eta1 = 1.0 / float(nz)
        dz_unif = float(z_top) * eta1
        dz_pow = float(z_top) * (eta1 ** stretch)
        dz_floor = (
            max(18.0, min(25.0, 0.0375 * dz_unif))
            if z_top >= 12000.0
            else min(25.0, 0.0375 * dz_unif)
        )
        dz_floor = min(dz_floor, dz_unif)
        blend_a = 1.0
        if dz_pow < dz_floor and dz_unif > dz_pow + 1.0e-12:
            blend_a = max(0.0, min(1.0, (dz_unif - dz_floor) / (dz_unif - dz_pow)))
        return float(z_top) * ((1.0 - blend_a) * eta_w + blend_a * (eta_w ** stretch))
    return float(z_top) * (eta_w ** stretch)


def _compute_ref_pi_bar_level0(
    z_s_0: np.ndarray,
    theta_prof_or_3d: np.ndarray,
    qv_prof_or_3d: np.ndarray,
    zeta_s: np.ndarray,
    p_sfc_ref: float = 100000.0,
) -> np.ndarray:
    """Compute reference hydrostatic Exner pi_bar at k=0 matching C++ ReferenceState::init_from_profile."""
    g_c = 9.80665
    cp_c = 1004.5
    rd_c = 287.05
    rv_rd_m1 = (461.50 / rd_c) - 1.0
    nz = len(zeta_s)

    th_prof = (
        np.mean(theta_prof_or_3d, axis=(1, 2)).astype(np.float64)
        if theta_prof_or_3d.ndim == 3
        else np.asarray(theta_prof_or_3d, dtype=np.float64).copy()
    )
    qv_prof = (
        np.maximum(0.0, np.mean(qv_prof_or_3d, axis=(1, 2)).astype(np.float64))
        if qv_prof_or_3d.ndim == 3
        else np.maximum(0.0, np.asarray(qv_prof_or_3d, dtype=np.float64))
    )
    for k in range(1, nz):
        if th_prof[k] < th_prof[k - 1] + 0.05:
            th_prof[k] = th_prof[k - 1] + 0.05

    z_max = float(max(float(np.max(z_s_0)), float(zeta_s[-1])) + 500.0)
    z_fine = np.linspace(0.0, z_max, 4001, dtype=np.float64)
    th_f = np.interp(z_fine, zeta_s, th_prof)
    qv_f = np.interp(z_fine, zeta_s, qv_prof)
    thv_f = th_f * (1.0 + rv_rd_m1 * qv_f)

    pi_fine = np.empty_like(z_fine)
    pi_fine[0] = (p_sfc_ref / 100000.0) ** (rd_c / cp_c)
    dz_f = z_fine[1] - z_fine[0]
    inv_thv = 1.0 / np.maximum(150.0, thv_f)
    pi_fine[1:] = pi_fine[0] - (g_c / cp_c) * 0.5 * dz_f * np.cumsum(inv_thv[:-1] + inv_thv[1:])
    return np.interp(z_s_0, z_fine, pi_fine)


def _bilinear_upsample_2d(src: np.ndarray, ny: int, nx: int) -> np.ndarray:
    """Bilinearly upsample (ny_s, nx_s) coarse synoptic slice to (ny, nx)."""
    ny_s, nx_s = src.shape
    if ny_s == ny and nx_s == nx:
        return src.astype(np.float64, copy=False)
    fy = np.linspace(0.0, max(0, ny_s - 1), ny, dtype=np.float64)
    fx = np.linspace(0.0, max(0, nx_s - 1), nx, dtype=np.float64)
    j0 = np.clip(np.floor(fy).astype(int), 0, ny_s - 1)
    j1 = np.clip(j0 + 1, 0, ny_s - 1)
    i0 = np.clip(np.floor(fx).astype(int), 0, nx_s - 1)
    i1 = np.clip(i0 + 1, 0, nx_s - 1)
    wy = (fy - j0)[:, None]
    wx = (fx - i0)[None, :]
    f00 = src[j0[:, None], i0[None, :]]
    f01 = src[j0[:, None], i1[None, :]]
    f10 = src[j1[:, None], i0[None, :]]
    f11 = src[j1[:, None], i1[None, :]]
    return (1.0 - wy) * ((1.0 - wx) * f00 + wx * f01) + wy * ((1.0 - wx) * f10 + wx * f11)


def _read_lbc_var_at_time(
    lbc_nc: Any,
    base_name: str,
    t_idx: int,
    ny: int,
    nx: int,
    k_only: int | None = None,
) -> np.ndarray | None:
    """Read either standard 4D (time, z, y, x) or ECHO_COMPACT_LBC_V1 variable at time index t_idx."""
    is_compact = (
        f"{base_name}_syn" in lbc_nc.variables
        and base_name not in lbc_nc.variables
    )
    if not is_compact:
        if base_name not in lbc_nc.variables:
            return None
        var = lbc_nc.variables[base_name]
        if k_only is not None:
            return np.asarray(var[t_idx, k_only, :, :], dtype=np.float64)
        return np.asarray(var[t_idx, :, :, :], dtype=np.float64)

    syn_var = lbc_nc.variables[f"{base_name}_syn"]
    if k_only is not None:
        syn2 = np.asarray(syn_var[t_idx, k_only, :, :], dtype=np.float64)
        out2 = _bilinear_upsample_2d(syn2, ny, nx)
        if f"{base_name}_south" in lbc_nc.variables:
            s_arr = np.asarray(lbc_nc.variables[f"{base_name}_south"][t_idx, k_only], dtype=np.float64)
            n_arr = np.asarray(lbc_nc.variables[f"{base_name}_north"][t_idx, k_only], dtype=np.float64)
            w_arr = np.asarray(lbc_nc.variables[f"{base_name}_west"][t_idx, k_only], dtype=np.float64)
            e_arr = np.asarray(lbc_nc.variables[f"{base_name}_east"][t_idx, k_only], dtype=np.float64)
            nr = min(s_arr.shape[0], ny, nx)
            out2[:nr, :] = s_arr[:nr, :]
            out2[ny - nr :, :] = n_arr[:nr, :]
            out2[:, :nr] = w_arr[:, :nr]
            out2[:, nx - nr :] = e_arr[:, :nr]
        return out2

    syn3 = np.asarray(syn_var[t_idx, :, :, :], dtype=np.float64)
    nz = syn3.shape[0]
    out3 = np.empty((nz, ny, nx), dtype=np.float64)
    for k in range(nz):
        out3[k] = _bilinear_upsample_2d(syn3[k], ny, nx)
    return out3


def _read_lbc_mean_profile(lbc_nc: Any, base_name: str, t_idx: int, nz: int) -> np.ndarray:
    """Compute domain-mean vertical profile (nz,) in O(1) RAM (no full 3D upsampling on continental grids)."""
    if f"{base_name}_syn" in lbc_nc.variables and base_name not in lbc_nc.variables:
        syn3 = np.asarray(lbc_nc.variables[f"{base_name}_syn"][t_idx, :, :, :], dtype=np.float64)
        return np.mean(syn3, axis=(1, 2))
    var = lbc_nc.variables[base_name]
    prof = np.empty(nz, dtype=np.float64)
    for k in range(nz):
        prof[k] = float(np.mean(np.asarray(var[t_idx, k, :, :], dtype=np.float64)))
    return prof


def load_lbc_surface_baseline(
    lbc_nc_path: str | Path,
    target_time_s: float,
    h_topo: np.ndarray,
    land_mask: np.ndarray,
    init_nc_path: str | Path | None = None,
) -> dict[str, Any]:
    """Extract time-interpolated RDPS/GDPS surface baseline fields (T2m, Q2m, U10m, V10m, wind10m)
    from echo_lbc.nc at target_time_s, using exact thermodynamic T = theta * (pi_bar + pi_p) + lapse
    from lowest SLEVE level z_s[0] to 2 m AGL and neutral log-law wind scaling to 10 m AGL.
    """
    if Dataset is None:
        raise RuntimeError("netCDF4 package is required for LBC baseline evaluation")

    ny, nx = h_topo.shape
    z_top = 20000.0
    dz_stretch = 2.2
    p_sfc_ref = 100000.0
    if init_nc_path is not None and Path(init_nc_path).exists():
        with Dataset(str(init_nc_path), "r") as inc:
            z_top = float(getattr(inc, "z_top", z_top))
            dz_stretch = float(getattr(inc, "dz_stretch", getattr(inc, "z_stretch", dz_stretch)))
            p_sfc_ref = float(getattr(inc, "p_sfc_ref", p_sfc_ref))

    with Dataset(str(lbc_nc_path), "r") as lnc:
        if hasattr(lnc, "z_top"):
            z_top = float(getattr(lnc, "z_top"))
        if hasattr(lnc, "dz_stretch"):
            dz_stretch = float(getattr(lnc, "dz_stretch"))
        nz = len(lnc.dimensions["z"])
        t_var = "time_s" if "time_s" in lnc.variables else "time"
        times_s = np.asarray(lnc.variables[t_var][:], dtype=np.float64)
        nt = len(times_s)

        if target_time_s <= times_s[0] or nt == 1:
            i0, i1, alpha = 0, 0, 0.0
        elif target_time_s >= times_s[-1]:
            i0, i1, alpha = nt - 1, nt - 1, 0.0
        else:
            i1 = int(np.searchsorted(times_s, target_time_s, side="right"))
            i1 = max(1, min(nt - 1, i1))
            i0 = i1 - 1
            alpha = float(
                np.clip((target_time_s - times_s[i0]) / max(1.0e-6, times_s[i1] - times_s[i0]), 0.0, 1.0)
            )

        zeta_w = _compute_zeta_w(nz, z_top, dz_stretch)
        zeta_s = 0.5 * (zeta_w[:-1] + zeta_w[1:])
        z_s_0 = build_sleve_z_s(zeta_w[:2], h_topo, z_top, s1=12000.0, s2=3500.0)[0]
        z1_agl = np.maximum(5.0, z_s_0 - h_topo)

        # Log-law 10m wind scale from z1_agl (~30 m): z0=0.25 m land, z0=0.0005 m water
        z0 = np.where(land_mask > 0.5, 0.25, 0.0005)
        u10_scale = np.clip(np.log(10.0 / z0) / np.log(np.maximum(12.0, z1_agl) / z0), 0.5, 1.0)
        lapse_2m = (9.80665 / 1004.5) * np.maximum(0.0, z1_agl - 2.0)

        def _extract_sfc_slice(ti: int) -> dict[str, np.ndarray]:
            th_prof = _read_lbc_mean_profile(lnc, "theta", ti, nz)
            qv_prof = _read_lbc_mean_profile(lnc, "qv", ti, nz)
            th0 = _read_lbc_var_at_time(lnc, "theta", ti, ny, nx, k_only=0)
            qv0 = _read_lbc_var_at_time(lnc, "qv", ti, ny, nx, k_only=0)
            u0 = _read_lbc_var_at_time(lnc, "u", ti, ny, nx, k_only=0)
            v0 = _read_lbc_var_at_time(lnc, "v", ti, ny, nx, k_only=0)
            pip0 = _read_lbc_var_at_time(lnc, "pi_p", ti, ny, nx, k_only=0)
            assert th0 is not None and qv0 is not None and u0 is not None and v0 is not None
            pi_bar0 = _compute_ref_pi_bar_level0(z_s_0, th_prof, qv_prof, zeta_s, p_sfc_ref)
            pi0 = pi_bar0 + (pip0 if pip0 is not None else 0.0)
            t2m = (
                np.asarray(lnc.variables["t2m"][ti], dtype=np.float64)
                if "t2m" in lnc.variables
                else (th0 * pi0 + lapse_2m)
            )
            q2m = (
                np.asarray(lnc.variables["q2m"][ti], dtype=np.float64)
                if "q2m" in lnc.variables
                else np.maximum(0.0, qv0)
            )
            u10m = (
                np.asarray(lnc.variables["u10m"][ti], dtype=np.float64)
                if "u10m" in lnc.variables
                else (u10_scale * u0)
            )
            v10m = (
                np.asarray(lnc.variables["v10m"][ti], dtype=np.float64)
                if "v10m" in lnc.variables
                else (u10_scale * v0)
            )
            return {
                "t2m": t2m,
                "q2m": q2m,
                "u10m": u10m,
                "v10m": v10m,
                "wind10m": np.hypot(u10m, v10m),
            }

        s0 = _extract_sfc_slice(i0)
        if i1 == i0 or alpha <= 1.0e-9:
            out = s0
        else:
            s1 = _extract_sfc_slice(i1)
            out = {k: (1.0 - alpha) * s0[k] + alpha * s1[k] for k in ("t2m", "q2m", "u10m", "v10m")}
            out["wind10m"] = np.hypot(out["u10m"], out["v10m"])

        return {
            "fields": out,
            "lbc_time_bracket_s": (float(times_s[i0]), float(times_s[i1])),
            "lbc_alpha": alpha,
            "source_model": str(getattr(lnc, "source_model", "LBC_DRIVER")),
        }


def load_holdout_obs(csv_path: str | Path, var_type: str = "T2m", only_holdout: bool = True) -> list[dict]:
    rows = []
    u_by_stn: dict[str, dict] = {}
    v_by_stn: dict[str, dict] = {}
    want = var_type.strip().lower()
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if only_holdout and int(r.get("holdout", 0)) != 1:
                continue
            rtype = r["type"].strip().lower()
            entry = {
                "station_id": r["station_id"],
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "value": float(r["value"]),
                "land_mask": float(r.get("land_mask", 1.0)),
            }
            if rtype == want:
                rows.append(entry)
            elif want == "wind10m" and rtype == "u10m":
                u_by_stn[r["station_id"]] = entry
            elif want == "wind10m" and rtype == "v10m":
                v_by_stn[r["station_id"]] = entry
    if not rows and want == "wind10m":
        for sid, u_ent in u_by_stn.items():
            v_ent = v_by_stn.get(sid)
            if v_ent is not None:
                rows.append({
                    "station_id": sid,
                    "lat": u_ent["lat"],
                    "lon": u_ent["lon"],
                    "value": float(np.hypot(u_ent["value"], v_ent["value"])),
                    "land_mask": u_ent["land_mask"],
                })
    return rows


def load_paired_wind_obs(csv_path: str | Path, only_holdout: bool = True) -> list[dict]:
    """Load stations that have both U10m and V10m for vector wind-direction diagnostics."""
    u_map: dict[str, dict] = {}
    v_map: dict[str, dict] = {}
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if only_holdout and int(r.get("holdout", 0)) != 1:
                continue
            rtype = r["type"].strip().lower()
            if rtype not in ("u10m", "v10m"):
                continue
            ent = {
                "station_id": r["station_id"],
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "value": float(r["value"]),
                "land_mask": float(r.get("land_mask", 1.0)),
            }
            if rtype == "u10m":
                u_map[r["station_id"]] = ent
            else:
                v_map[r["station_id"]] = ent
    paired = []
    for sid, ue in u_map.items():
        ve = v_map.get(sid)
        if ve is not None:
            paired.append({
                "station_id": sid,
                "lat": ue["lat"],
                "lon": ue["lon"],
                "u": ue["value"],
                "v": ve["value"],
                "land_mask": ue["land_mask"],
            })
    return paired


def _resolve_lead_idx(times_s: np.ndarray, lead_idx: int | None, lead_hours: float | None) -> int:
    nt = len(times_s)
    if nt == 0:
        raise ValueError("Forecast file has zero time levels")
    if lead_hours is not None:
        target_s = float(lead_hours) * 3600.0
        idx = int(np.argmin(np.abs(times_s - target_s)))
        return idx
    idx = -1 if lead_idx is None else int(lead_idx)
    if idx < 0:
        idx = nt + idx
    if idx < 0 or idx >= nt:
        raise IndexError(f"lead_idx={lead_idx} out of range for nt={nt}")
    return idx


def _bilin_sample_points(
    field2d: np.ndarray,
    fi: np.ndarray,
    fj: np.ndarray,
) -> np.ndarray:
    ny, nx = field2d.shape
    i0 = np.floor(fi).astype(int)
    j0 = np.floor(fj).astype(int)
    i1 = np.minimum(nx - 1, i0 + 1)
    j1 = np.minimum(ny - 1, j0 + 1)
    wx = fi - i0
    wy = fj - j0
    return (
        (1.0 - wy) * ((1.0 - wx) * field2d[j0, i0] + wx * field2d[j0, i1])
        + wy * ((1.0 - wx) * field2d[j1, i0] + wx * field2d[j1, i1])
    )


def _sample_mask_aware(
    field2d: np.ndarray,
    fi: np.ndarray,
    fj: np.ndarray,
    grid_land_mask: np.ndarray | None,
    obs_land_mask: np.ndarray | None,
) -> np.ndarray:
    """Land/water-aware bilinear sampling with 3x3 coastal neighborhood fallback.

    - Interior stations (all 4 corners match station land/water type): exact bilinear interpolation.
    - Shoreline stations (1-3 matching corners): mask-weighted bilinear over matching corners only.
    - Coastal/island stations sitting on a 2 km opposite-type pixel: snaps to the nearest matching
      land/water cell within the 3x3 (+/-1 cell, ~+/-2 km) neighborhood.
    - Excludes CF-1.10 void values (<= -900.0 or non-finite).
    """
    base = _bilin_sample_points(field2d, fi, fj)
    if grid_land_mask is None or obs_land_mask is None or len(fi) == 0:
        return base

    ny, nx = field2d.shape
    out = base.copy()
    i0 = np.floor(fi).astype(int)
    j0 = np.floor(fj).astype(int)
    i1 = np.minimum(nx - 1, i0 + 1)
    j1 = np.minimum(ny - 1, j0 + 1)
    wx = fi - i0
    wy = fj - j0

    for k in range(len(fi)):
        want_land = obs_land_mask[k] >= 0.5
        ci = (i0[k], i1[k], i0[k], i1[k])
        cj = (j0[k], j0[k], j1[k], j1[k])
        cw = (
            (1.0 - wy[k]) * (1.0 - wx[k]),
            (1.0 - wy[k]) * wx[k],
            wy[k] * (1.0 - wx[k]),
            wy[k] * wx[k],
        )
        w_sum = 0.0
        v_sum = 0.0
        n_match = 0
        for jj, ii, w in zip(cj, ci, cw):
            v = float(field2d[jj, ii])
            if not math.isfinite(v) or v <= -900.0:
                continue
            cell_land = grid_land_mask[jj, ii] >= 0.5
            if cell_land == want_land:
                w_sum += w
                v_sum += w * v
                n_match += 1
        if n_match == 4:
            continue  # Exact bilinear already in out[k]
        if n_match > 0 and w_sum > 1.0e-9:
            out[k] = v_sum / w_sum
            continue
        # 0 matching corners -> search 3x3 (+/-2 km) neighborhood for nearest matching land/water cell
        ic = int(round(float(fi[k])))
        jc = int(round(float(fj[k])))
        best_d2 = 1.0e18
        best_val = None
        for dj in (-1, 0, 1):
            jj = jc + dj
            if jj < 0 or jj >= ny:
                continue
            for di in (-1, 0, 1):
                ii = ic + di
                if ii < 0 or ii >= nx:
                    continue
                if (grid_land_mask[jj, ii] >= 0.5) != want_land:
                    continue
                v = float(field2d[jj, ii])
                if not math.isfinite(v) or v <= -900.0:
                    continue
                d2 = (ii - float(fi[k])) ** 2 + (jj - float(fj[k])) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_val = v
        if best_val is not None:
            out[k] = best_val
    return out


def _station_grid_coords(
    obs_rows: list[dict],
    proj: LambertConformalProjection,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not obs_rows:
        return np.array([], dtype=int), np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    lats = np.array([r["lat"] for r in obs_rows], dtype=np.float64)
    lons = np.array([r["lon"] for r in obs_rows], dtype=np.float64)
    xc, yc = proj.latlon_to_xy(lats, lons)
    lx, ly = nx * dx, ny * dy
    fi = (xc + 0.5 * lx) / dx - 0.5
    fj = (yc + 0.5 * ly) / dy - 0.5
    in_dom = (fi >= 0.0) & (fi <= nx - 1.0) & (fj >= 0.0) & (fj <= ny - 1.0)
    idx = np.where(in_dom)[0]
    return idx, fi[idx], fj[idx]


def _score_deterministic(fcst: np.ndarray, obs: np.ndarray) -> dict[str, float]:
    err = fcst - obs
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    if len(obs) >= 2 and np.std(fcst) > 1.0e-12 and np.std(obs) > 1.0e-12:
        corr = float(np.corrcoef(fcst, obs)[0, 1])
    else:
        corr = float("nan")
    return {"rmse": rmse, "mae": mae, "bias": bias, "corr": corr}


def _wind_dir_stats(
    u_fcst: np.ndarray,
    v_fcst: np.ndarray,
    u_obs: np.ndarray,
    v_obs: np.ndarray,
    min_speed_ms: float = 2.0,
) -> dict[str, float]:
    """Compute vector wind direction bias & MAE [deg] for winds >= min_speed_ms.

    Positive angle_bias_deg means forecast wind vector is rotated counter-clockwise
    relative to observed wind vector (helps detect LCC/PS grid-rotation mismatches).
    """
    spd_o = np.hypot(u_obs, v_obs)
    spd_f = np.hypot(u_fcst, v_fcst)
    mask = (spd_o >= min_speed_ms) & (spd_f >= min_speed_ms)
    if not np.any(mask):
        return {"n_vec": 0.0, "vec_rmse": float("nan"), "dir_bias_deg": float("nan"), "dir_mae_deg": float("nan")}
    uf, vf = u_fcst[mask], v_fcst[mask]
    uo, vo = u_obs[mask], v_obs[mask]
    # Signed angle from obs vector -> forecast vector in (-180, 180] deg
    cross = uo * vf - vo * uf
    dot = uo * uf + vo * vf
    ang_deg = np.rad2deg(np.arctan2(cross, dot))
    # Circular mean angle
    rad = np.deg2rad(ang_deg)
    mean_deg = float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))))
    vec_rmse = float(np.sqrt(np.mean((u_fcst - u_obs) ** 2 + (v_fcst - v_obs) ** 2)))
    return {
        "n_vec": float(np.sum(mask)),
        "vec_rmse": vec_rmse,
        "dir_bias_deg": mean_deg,
        "dir_mae_deg": float(np.mean(np.abs(ang_deg))),
    }


def compute_field_pluminess(
    field2d: np.ndarray,
    dx_m: float,
    dy_m: float,
    rim_cells: int = 12,
    active_thresh: float | None = None,
) -> dict[str, float]:
    """Compute quantitative spatial-pluminess & grid-scale noise metrics on a 2D forecast field.

    Metrics:
      - min, p50, p95, p99, max, std: interior distribution
      - grad_rms_per_km, grad_p99_per_km: horizontal gradient roughness [units / km]
      - r_2dx_lap: normalized 2dx checkerboard ratio in [0, 1]:
            RMS(d2x + d2y) / (2*sqrt(2) * RMS(sqrt(dx^2 + dy^2)))
            (1.00 = pure 2dx checkerboard; ~0.10-0.30 = clean mesoscale field)
      - fft_2_4dx_pct: % of 2D Hann-windowed variance in wavelengths [2dx, 4dx]
      - spec_slope: log-log radial variance spectral slope over wavelengths [4dx, 16dx]
            (healthy WRF/atmospheric spectrum ~ -1.7 to -3.5; plumy/noisy -> > -1.0)
      - active_frac_pct & spike_pct (when active_thresh is set):
            fraction of active cells exceeding 2x their 8-neighbor median ("popcorn plumes")
    """
    arr = np.asarray(field2d, dtype=np.float64)
    ny, nx = arr.shape
    rim = min(rim_cells, max(0, min(ny, nx) // 6))
    sub = arr[rim : ny - rim, rim : nx - rim] if rim > 0 else arr
    valid = np.isfinite(sub)
    if not np.any(valid):
        return {"n_valid": 0.0}
    if not np.all(valid):
        sub = np.where(valid, sub, float(np.nanmedian(sub)))

    dx_km = max(1.0e-6, dx_m / 1000.0)
    dy_km = max(1.0e-6, dy_m / 1000.0)

    # First-order forward gradients
    gx = (sub[:, 1:] - sub[:, :-1]) / dx_km
    gy = (sub[1:, :] - sub[:-1, :]) / dy_km
    gmag = np.hypot(gx[:-1, :], gy[:, :-1])
    grad_rms = float(np.sqrt(np.mean(gmag ** 2)))
    grad_p99 = float(np.percentile(gmag, 99.0))

    # Normalized 2dx checkerboard ratio using discrete Laplacian vs first differences
    dxf = sub[1:-1, 1:] - sub[1:-1, :-1]
    dyf = sub[1:, 1:-1] - sub[:-1, 1:-1]
    grad_step_rms = float(np.sqrt(0.5 * (np.mean(dxf ** 2) + np.mean(dyf ** 2)) * 2.0))
    lap = (
        sub[1:-1, 2:] + sub[1:-1, :-2] + sub[2:, 1:-1] + sub[:-2, 1:-1] - 4.0 * sub[1:-1, 1:-1]
    )
    lap_rms = float(np.sqrt(np.mean(lap ** 2)))
    r_2dx_lap = (lap_rms / (2.0 * math.sqrt(2.0) * grad_step_rms)) if grad_step_rms > 1.0e-12 else 0.0

    # 2D FFT radial variance spectrum (Hann-windowed, demeaned)
    sy, sx = sub.shape
    fft_2_4dx_pct = float("nan")
    spec_slope = float("nan")
    if sy >= 16 and sx >= 16:
        wy = np.hanning(sy)[:, None]
        wx = np.hanning(sx)[None, :]
        win = wy * wx
        centered = (sub - np.mean(sub)) * win
        psd = np.abs(np.fft.rfft2(centered)) ** 2
        ky = np.fft.fftfreq(sy, d=1.0)[:, None]  # cycles per grid cell in [-0.5, 0.5]
        kx = np.fft.rfftfreq(sx, d=1.0)[None, :]  # cycles per grid cell in [0, 0.5]
        kr = np.hypot(kx, ky)
        # Weight interior kx > 0 (and < Nyquist) by 2 for full 2D conjugate symmetry
        wt = np.full(psd.shape, 2.0, dtype=np.float64)
        wt[:, 0] = 1.0
        if sx % 2 == 0:
            wt[:, -1] = 1.0
        e2d = psd * wt
        e2d[0, 0] = 0.0
        tot_e = float(np.sum(e2d))
        if tot_e > 1.0e-20:
            # Wavelength lambda = 1 / kr [cells]; <= 4*dx -> kr >= 0.25 (incl. 2D diagonal 2dx at kr=0.707)
            hi_e = float(np.sum(e2d[kr >= 0.25]))
            fft_2_4dx_pct = 100.0 * hi_e / tot_e

            # Radial 1D energy spectrum E(k) over 12 log-spaced bins in [1/16, 1/4] cycles/dx
            k_edges = np.geomspace(1.0 / 16.0, 0.25, 13)
            k_mid = []
            e_bin = []
            for b in range(len(k_edges) - 1):
                m = (kr >= k_edges[b]) & (kr < k_edges[b + 1])
                if np.any(m):
                    dk = k_edges[b + 1] - k_edges[b]
                    eb = float(np.sum(e2d[m])) / dk
                    if eb > 0.0:
                        k_mid.append(0.5 * (k_edges[b] + k_edges[b + 1]))
                        e_bin.append(eb)
            if len(k_mid) >= 4:
                slope, _intercept = np.polyfit(np.log(k_mid), np.log(e_bin), 1)
                spec_slope = float(slope)

    res: dict[str, float] = {
        "n_valid": float(sub.size),
        "min": float(np.min(sub)),
        "p50": float(np.percentile(sub, 50.0)),
        "p95": float(np.percentile(sub, 95.0)),
        "p99": float(np.percentile(sub, 99.0)),
        "max": float(np.max(sub)),
        "std": float(np.std(sub)),
        "grad_rms_per_km": grad_rms,
        "grad_p99_per_km": grad_p99,
        "r_2dx_lap": float(r_2dx_lap),
        "fft_2_4dx_pct": fft_2_4dx_pct,
        "spec_slope": spec_slope,
    }

    if active_thresh is not None and sy >= 3 and sx >= 3:
        center = sub[1:-1, 1:-1]
        active = center >= active_thresh
        n_act = int(np.sum(active))
        res["active_frac_pct"] = 100.0 * n_act / float(center.size)
        if n_act > 0:
            nbrs = np.stack(
                [
                    sub[:-2, :-2], sub[:-2, 1:-1], sub[:-2, 2:],
                    sub[1:-1, :-2],                sub[1:-1, 2:],
                    sub[2:, :-2],  sub[2:, 1:-1],  sub[2:, 2:],
                ],
                axis=0,
            )
            med8 = np.median(nbrs, axis=0)
            # For dBZ fields (logarithmic), flag > +15 dBZ above 8-neighbor median;
            # for linear positive fields (w, precip), flag > 2x 8-neighbor median.
            if active_thresh >= 10.0:
                spikes = active & ((center - med8) > 15.0)
            else:
                spikes = active & (center > 2.0 * np.maximum(0.25 * active_thresh, med8))
            res["spike_pct"] = 100.0 * float(np.sum(spikes)) / float(n_act)
        else:
            res["spike_pct"] = 0.0

    return res


def analyze_forecast_pluminess(
    forecast_nc: str | Path,
    lead_idx: int | None = -1,
    lead_hours: float | None = None,
    rim_cells: int = 12,
) -> dict[str, Any]:
    """Compute spatial pluminess / grid-scale noise metrics across key forecast fields."""
    if Dataset is None:
        raise RuntimeError("netCDF4 package is required for pluminess diagnostics")

    with Dataset(str(forecast_nc), "r") as nc:
        times_s = np.asarray(nc.variables["time_s"][:], dtype=np.float64)
        idx = _resolve_lead_idx(times_s, lead_idx, lead_hours)
        dx = float(nc.dx)
        dy = float(nc.dy)

        candidates = [
            ("t2m_mean", "K", None),
            ("wind10m_mean", "m/s", None),
            ("dbz_comp_mean", "dBZ", 15.0),
            ("dbz_comp_max", "dBZ", 15.0),
            ("swath_w_up_max", "m/s", 1.0),
            ("hfx_mean", "W/m2", None),
            ("precip_total_mean", "mm", 0.5),
        ]
        metrics: dict[str, dict[str, Any]] = {}
        for vname, units, act_thr in candidates:
            if vname not in nc.variables:
                continue
            arr = np.asarray(nc.variables[vname][idx], dtype=np.float64)
            m = compute_field_pluminess(arr, dx, dy, rim_cells=rim_cells, active_thresh=act_thr)
            m["units"] = units
            metrics[vname] = m

        return {
            "lead_idx": idx,
            "lead_s": float(times_s[idx]),
            "lead_h": float(times_s[idx]) / 3600.0,
            "fields": metrics,
        }


def verify_forecast(
    forecast_nc: str | Path,
    obs_csv: str | Path,
    lead_idx: int | None = -1,
    var_type: str = "T2m",
    only_holdout: bool = True,
    threshold: float | None = None,
    lead_hours: float | None = None,
    lbc_baseline_nc: str | Path | None = None,
    init_nc: str | Path | None = None,
    _lbc_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if Dataset is None:
        raise RuntimeError("netCDF4 package is required for verification")

    obs_rows = load_holdout_obs(obs_csv, var_type=var_type, only_holdout=only_holdout)
    if not obs_rows:
        raise ValueError(f"No matching observations for type={var_type} in {obs_csv}")

    with Dataset(str(forecast_nc), "r") as nc:
        proj = LambertConformalProjection(
            float(nc.ref_lat), float(nc.ref_lon), float(nc.truelat1), float(nc.truelat2)
        )
        dx = float(nc.dx)
        dy = float(nc.dy)
        ny = len(nc.dimensions["y"])
        nx = len(nc.dimensions["x"])
        times_s = np.asarray(nc.variables["time_s"][:], dtype=np.float64)
        idx = _resolve_lead_idx(times_s, lead_idx, lead_hours)
        lead_s = float(times_s[idx])
        init_utc_str = str(getattr(nc, "valid_time_init_utc", ""))
        init_dt = _parse_iso_utc(init_utc_str)
        valid_utc_str = (
            (init_dt + timedelta(seconds=lead_s)).strftime("%Y-%m-%dT%H:%M:%SZ")
            if init_dt is not None
            else ""
        )

        vkey = var_type.strip().lower()
        mean_name, mem_name, units = VAR_MAP.get(vkey, ("t2m_mean", "member_t2m", ""))
        spread_name = SPREAD_VAR_MAP.get(vkey, f"{vkey}_spread")
        mean_field = np.asarray(nc.variables[mean_name][idx], dtype=np.float64)
        has_members = mem_name in nc.variables
        mem_field = (
            np.asarray(nc.variables[mem_name][idx], dtype=np.float64)
            if has_members
            else mean_field[None, :, :]
        )
        spread_field = (
            np.asarray(nc.variables[spread_name][idx], dtype=np.float64)
            if (not has_members and spread_name in nc.variables)
            else None
        )
        h_topo = np.asarray(nc.variables["h_topo"][:], dtype=np.float64) if "h_topo" in nc.variables else np.zeros((ny, nx))
        land_mask = np.asarray(nc.variables["land_mask"][:], dtype=np.float64) if "land_mask" in nc.variables else np.ones((ny, nx))

    keep_idx, fi, fj = _station_grid_coords(obs_rows, proj, nx, ny, dx, dy)
    if len(keep_idx) == 0:
        raise ValueError(f"No in-domain observations for type={var_type} in {obs_csv}")

    ov = np.array([obs_rows[i]["value"] for i in keep_idx], dtype=np.float64)
    lm = np.array([obs_rows[i]["land_mask"] for i in keep_idx], dtype=np.float64)
    fm = _sample_mask_aware(mean_field, fi, fj, land_mask, lm)
    fe = np.stack([_sample_mask_aware(mem_field[e], fi, fj, land_mask, lm) for e in range(mem_field.shape[0])], axis=1)

    det = _score_deterministic(fm, ov)
    if fe.shape[1] > 1:
        spread = float(np.mean(np.std(fe, axis=1, ddof=1)))
    elif spread_field is not None:
        fs = _sample_mask_aware(spread_field, fi, fj, land_mask, lm)
        valid_s = np.isfinite(fs) & (fs >= 0.0) & (fs < 1.0e5)
        spread = float(np.mean(fs[valid_s])) if np.any(valid_s) else 0.0
    else:
        spread = 0.0
    crps = fair_ensemble_crps(fe, ov)

    out: dict[str, Any] = {
        "var": var_type,
        "units": units,
        "lead_idx": idx,
        "lead_s": lead_s,
        "lead_h": lead_s / 3600.0,
        "init_utc": init_utc_str,
        "valid_utc": valid_utc_str,
        "n_obs": float(len(ov)),
        "n_land": float(np.sum(lm >= 0.5)),
        "n_water": float(np.sum(lm < 0.5)),
        "rmse": det["rmse"],
        "mae": det["mae"],
        "bias": det["bias"],
        "corr": det["corr"],
        "spread": spread,
        "spread_skill_ratio": spread / max(1e-9, det["rmse"]),
        "crps": crps,
    }
    # Land vs. Water/Buoy stratification (exposes coastal/lake MOST & stable-PBL biases immediately)
    land_m = lm >= 0.5
    water_m = lm < 0.5
    if np.any(land_m) and np.any(water_m):
        ld = _score_deterministic(fm[land_m], ov[land_m])
        wd = _score_deterministic(fm[water_m], ov[water_m])
        out["land_rmse"] = ld["rmse"]
        out["land_bias"] = ld["bias"]
        out["water_rmse"] = wd["rmse"]
        out["water_bias"] = wd["bias"]
    if threshold is not None:
        probs = np.mean(fe >= threshold, axis=1)
        obs_bin = (ov >= threshold).astype(np.float64)
        bs, bss = brier_skill_score(probs, obs_bin)
        out["brier_score"] = bs
        out["brier_skill_score"] = bss

    # Optional RDPS / GDPS LBC baseline evaluation on the exact same stations
    if lbc_baseline_nc is not None:
        lbc_info = _lbc_cache
        if lbc_info is None:
            lbc_info = load_lbc_surface_baseline(
                lbc_baseline_nc, lead_s, h_topo, land_mask, init_nc_path=init_nc
            )
        base_field = lbc_info["fields"].get(vkey)
        if base_field is not None:
            bm = _sample_mask_aware(base_field, fi, fj, land_mask, lm)
            bdet = _score_deterministic(bm, ov)
            gain_pct = 100.0 * (1.0 - det["rmse"] / bdet["rmse"]) if bdet["rmse"] > 1.0e-12 else 0.0
            out["lbc_source"] = lbc_info["source_model"]
            out["lbc_rmse"] = bdet["rmse"]
            out["lbc_mae"] = bdet["mae"]
            out["lbc_bias"] = bdet["bias"]
            out["lbc_corr"] = bdet["corr"]
            out["rmse_skill_gain_pct"] = gain_pct
            out["bias_delta"] = abs(det["bias"]) - abs(bdet["bias"])

    return out


def verify_wind_vectors(
    forecast_nc: str | Path,
    obs_csv: str | Path,
    lead_idx: int | None = -1,
    lead_hours: float | None = None,
    only_holdout: bool = True,
    lbc_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute paired (U10m, V10m) vector RMSE & circular wind-direction bias for ECHO and LBC baseline."""
    paired = load_paired_wind_obs(obs_csv, only_holdout=only_holdout)
    if not paired:
        return {}
    with Dataset(str(forecast_nc), "r") as nc:
        if "u10m_mean" not in nc.variables or "v10m_mean" not in nc.variables:
            return {}
        proj = LambertConformalProjection(
            float(nc.ref_lat), float(nc.ref_lon), float(nc.truelat1), float(nc.truelat2)
        )
        dx = float(nc.dx)
        dy = float(nc.dy)
        ny = len(nc.dimensions["y"])
        nx = len(nc.dimensions["x"])
        times_s = np.asarray(nc.variables["time_s"][:], dtype=np.float64)
        idx = _resolve_lead_idx(times_s, lead_idx, lead_hours)
        u_f = np.asarray(nc.variables["u10m_mean"][idx], dtype=np.float64)
        v_f = np.asarray(nc.variables["v10m_mean"][idx], dtype=np.float64)
        land_mask = np.asarray(nc.variables["land_mask"][:], dtype=np.float64) if "land_mask" in nc.variables else np.ones((ny, nx))

    keep_idx, fi, fj = _station_grid_coords(paired, proj, nx, ny, dx, dy)
    if len(keep_idx) == 0:
        return {}
    uo = np.array([paired[i]["u"] for i in keep_idx], dtype=np.float64)
    vo = np.array([paired[i]["v"] for i in keep_idx], dtype=np.float64)
    lm = np.array([paired[i]["land_mask"] for i in keep_idx], dtype=np.float64)
    uf = _sample_mask_aware(u_f, fi, fj, land_mask, lm)
    vf = _sample_mask_aware(v_f, fi, fj, land_mask, lm)
    res: dict[str, Any] = {"echo": _wind_dir_stats(uf, vf, uo, vo)}
    if lbc_cache is not None and "u10m" in lbc_cache["fields"] and "v10m" in lbc_cache["fields"]:
        ub = _sample_mask_aware(lbc_cache["fields"]["u10m"], fi, fj, land_mask, lm)
        vb = _sample_mask_aware(lbc_cache["fields"]["v10m"], fi, fj, land_mask, lm)
        res["lbc"] = _wind_dir_stats(ub, vb, uo, vo)
    return res


# ============================================================================
# Lightweight Live HRDPS 2.5 km & HRRR 3 km 2D Surface Head-to-Head Baselines
# ============================================================================
HRDPS_DATAMART_DIRS = (
    "https://dd.weather.gc.ca/today/model_hrdps/continental/2.5km",
    "https://dd.weather.gc.ca/model_hrdps/continental/grib2",
)
HRRR_AWS_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"


def _dpt_to_q2m(dpt_k: np.ndarray, p_pa: float = 101325.0) -> np.ndarray:
    td_c = np.clip(dpt_k - 273.15, -70.0, 45.0)
    es = 611.2 * np.exp(17.67 * td_c / np.maximum(30.0, td_c + 243.5))
    return np.clip(0.62199 * es / np.maximum(1000.0, p_pa - es), 0.0, 0.035)


def _extract_2d_surface_grib(grib_path: Path, bbox: tuple[float, float, float, float], rotate_hrrr: bool = False) -> dict[str, Any] | None:
    """Read 2D surface (t2m, q2m, u10m, v10m, wind10m) from a small GRIB2 subset cropped to bbox."""
    try:
        import cfgrib as _cfgrib
        ds_list = _cfgrib.open_datasets(str(grib_path), backend_kwargs={"indexpath": "", "errors": "ignore"})
    except Exception:
        return None
    if not ds_list:
        return None

    lat_min, lon_min, lat_max, lon_max = bbox
    fields: dict[str, np.ndarray] = {}
    lat_ref = lon_ref = None
    dpt2 = ws10 = wd10 = None
    u_is_grid_rel = False

    def _crop(lat2: np.ndarray, lon2: np.ndarray, arr2: np.ndarray):
        in_b = (
            (lat2 >= lat_min - 0.6) & (lat2 <= lat_max + 0.6) &
            (lon2 >= lon_min - 0.6) & (lon2 <= lon_max + 0.6)
        )
        if not np.any(in_b):
            return None
        jj, ii = np.where(in_b)
        sl = (slice(int(jj.min()), int(jj.max()) + 1), slice(int(ii.min()), int(ii.max()) + 1))
        return lat2[sl], lon2[sl], arr2[sl]

    for ds in ds_list:
        for vname, da in ds.data_vars.items():
            vals = np.asarray(da.values, dtype=np.float64)
            while vals.ndim > 2:
                vals = vals[0]
            if vals.ndim != 2:
                continue
            slat = np.asarray(da["latitude"].values, dtype=np.float64)
            slon = ((np.asarray(da["longitude"].values, dtype=np.float64) + 180.0) % 360.0) - 180.0
            if slat.ndim == 1:
                slon, slat = np.meshgrid(slon, slat)
            cropped = _crop(slat, slon, vals)
            if cropped is None:
                continue
            clat, clon, cval = cropped
            if lat_ref is None:
                lat_ref, lon_ref = clat, clon
            if clat.shape != lat_ref.shape:
                continue
            sname = str(da.attrs.get("GRIB_shortName", vname)).lower()
            lvl_raw = str(da.attrs.get("GRIB_typeOfLevel", ""))
            lvl = lvl_raw.lower()
            lvl_val = float(da.coords[lvl_raw].values) if (lvl_raw in da.coords and np.ndim(da.coords[lvl_raw].values) == 0) else -1.0

            if sname in ("2t", "t2m") or (sname == "t" and lvl == "heightaboveground" and abs(lvl_val - 2.0) < 0.5):
                fields["t2m"] = cval + 273.15 if float(np.nanmedian(cval)) < 150.0 else cval
            elif sname in ("2sh", "sh2") or (sname == "q" and lvl == "heightaboveground" and abs(lvl_val - 2.0) < 0.5):
                fields["q2m"] = np.clip(cval, 0.0, 0.035)
            elif sname in ("2d", "d2m", "dpt"):
                dpt2 = cval + 273.15 if float(np.nanmedian(cval)) < 150.0 else cval
            elif sname in ("10u", "u10") or (sname == "u" and lvl == "heightaboveground" and abs(lvl_val - 10.0) < 0.5):
                fields["u10m"] = cval
                if int(da.attrs.get("GRIB_uvRelativeToGrid", 0)) == 1:
                    u_is_grid_rel = True
            elif sname in ("10v", "v10") or (sname == "v" and lvl == "heightaboveground" and abs(lvl_val - 10.0) < 0.5):
                fields["v10m"] = cval
            elif sname in ("10si", "si10", "ws"):
                ws10 = cval
            elif sname in ("10wdir", "wdir10", "wdir"):
                wd10 = cval
        try:
            ds.close()
        except Exception:
            pass

    if lat_ref is None or not fields and ws10 is None:
        return None
    if "q2m" not in fields and dpt2 is not None:
        fields["q2m"] = _dpt_to_q2m(dpt2)
    # Prefer True-North WindSpeed + WindDir when present; otherwise rotate grid-relative winds
    # via exact projection-agnostic Jacobian (handles HRRR LCC, HRDPS rotated lat-lon, RDPS PS!)
    if ws10 is not None and wd10 is not None:
        rad = np.deg2rad(wd10)
        fields["u10m"] = -ws10 * np.sin(rad)
        fields["v10m"] = -ws10 * np.cos(rad)
    elif (u_is_grid_rel or rotate_hrrr) and "u10m" in fields and "v10m" in fields and lat_ref.ndim == 2:
        fields["u10m"], fields["v10m"] = rotate_grid_winds_to_earth(
            fields["u10m"], fields["v10m"], lat_ref, lon_ref
        )
    if "u10m" in fields and "v10m" in fields:
        fields["wind10m"] = np.hypot(fields["u10m"], fields["v10m"])
    elif ws10 is not None:
        fields["wind10m"] = ws10

    return {"lat": lat_ref, "lon": lon_ref, "fields": fields}


def fetch_hrdps_surface_baseline(
    init_dt: datetime,
    lead_h: float,
    bbox: tuple[float, float, float, float],
    cache_dir: Path,
    timeout: int = 20,
) -> dict[str, Any] | None:
    """Fetch lightweight 2D surface HRDPS 2.5 km (T2m, Q2m/DPT2m, 10m wind) for head-to-head scoring."""
    if requests is None or cKDTree is None:
        return None
    cyc = init_dt.astimezone(timezone.utc)
    hh = f"{cyc.hour:02d}"
    fff = f"{int(round(lead_h)):03d}"
    stamp_iso = cyc.strftime("%Y%m%dT%HZ")
    stamp_old = cyc.strftime("%Y%m%d%H")
    cache_dir.mkdir(parents=True, exist_ok=True)
    merged = cache_dir / f"hrdps_sfc_{stamp_old}_f{fff}.grib2"

    if not (merged.exists() and merged.stat().st_size > 4096):
        found_dir, links = None, []
        for base in HRDPS_DATAMART_DIRS:
            durl = f"{base}/{hh}/{fff}"
            try:
                r = requests.get(durl + "/", timeout=timeout)
                if r.status_code == 200:
                    ls = re.findall(r'href="([^"]+\.grib2)"', r.text)
                    if ls:
                        found_dir, links = durl, ls
                        break
            except Exception:
                continue
        if not found_dir:
            return None
        dated = [f for f in links if (stamp_iso in f or stamp_old in f)]
        pool = dated if dated else links
        agl2 = ("_AGL-2m_", "_TGL_2_", "_TGL-2m_")
        agl10 = ("_AGL-10m_", "_TGL_10_", "_TGL-10m_")

        def _pick(names: tuple[str, ...], lvls: tuple[str, ...]) -> str | None:
            for vn in names:
                tok = f"_{vn}_"
                for fn in pool:
                    if tok in fn and any(lp in fn for lp in lvls):
                        return fn
            return None

        # Prefer WindSpeed+WindDir (Earth-relative True North) over rotated-pole U/V
        picks = [
            _pick(("TMP", "AirTemp", "Temp"), agl2),
            _pick(("SPFH", "SpecificHumidity"), agl2) or _pick(("DPT", "DewPoint", "DewPointTemp"), agl2),
            _pick(("WIND", "WindSpeed"), agl10),
            _pick(("WDIR", "WindDir"), agl10),
        ]
        if not (picks[2] and picks[3]):
            picks.extend([_pick(("UGRD", "WindU"), agl10), _pick(("VGRD", "WindV"), agl10)])
        urls = [f"{found_dir}/{fn}" for fn in dict.fromkeys(p for p in picks if p)]
        if not urls:
            return None

        def _get_bytes(u: str) -> bytes:
            try:
                resp = requests.get(u, timeout=timeout)
                return resp.content if resp.status_code == 200 else b""
            except Exception:
                return b""

        with ThreadPoolExecutor(max_workers=4) as ex:
            blobs = [b for b in ex.map(_get_bytes, urls) if b]
        if not blobs:
            return None
        tmp = merged.with_suffix(".grib2.tmp")
        with open(tmp, "wb") as fout:
            for b in blobs:
                fout.write(b)
        tmp.replace(merged)

    res = _extract_2d_surface_grib(merged, bbox, rotate_hrrr=False)
    if res is not None:
        res["model"] = "HRDPS-2.5km"
    return res


def fetch_hrrr_surface_baseline(
    init_dt: datetime,
    lead_h: float,
    bbox: tuple[float, float, float, float],
    cache_dir: Path,
    timeout: int = 20,
) -> dict[str, Any] | None:
    """Fetch ONLY 4 byte-ranged 2D surface GRIB2 messages (<4 MB) from NOAA AWS HRRR 3 km via .idx."""
    if requests is None or cKDTree is None:
        return None
    cyc = init_dt.astimezone(timezone.utc)
    ymd = cyc.strftime("%Y%m%d")
    hh = f"{cyc.hour:02d}"
    ff = f"{int(round(lead_h)):02d}"
    base_url = f"{HRRR_AWS_BASE}/hrrr.{ymd}/conus/hrrr.t{hh}z.wrfsfcf{ff}.grib2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    merged = cache_dir / f"hrrr_sfc_{ymd}{hh}_f{ff}.grib2"

    if not (merged.exists() and merged.stat().st_size > 4096):
        try:
            r_idx = requests.get(base_url + ".idx", timeout=timeout)
            if r_idx.status_code != 200:
                return None
            lines = [ln for ln in r_idx.text.splitlines() if ln.strip()]
            offsets: list[tuple[int, str]] = []
            for ln in lines:
                parts = ln.split(":")
                if len(parts) >= 5:
                    offsets.append((int(parts[1]), ln))
            targets = (":TMP:2 m above ground:", ":SPFH:2 m above ground:", ":DPT:2 m above ground:", ":UGRD:10 m above ground:", ":VGRD:10 m above ground:")
            ranges: list[tuple[int, int | None]] = []
            for i, (start, ln) in enumerate(offsets):
                if any(t in ln for t in targets):
                    end = (offsets[i + 1][0] - 1) if (i + 1 < len(offsets)) else None
                    ranges.append((start, end))
            if not ranges:
                return None

            def _get_range(rg: tuple[int, int | None]) -> bytes:
                s, e = rg
                hdr = {"Range": f"bytes={s}-{e}" if e is not None else f"bytes={s}-"}
                try:
                    rr = requests.get(base_url, headers=hdr, timeout=timeout)
                    return rr.content if rr.status_code in (200, 206) else b""
                except Exception:
                    return b""

            with ThreadPoolExecutor(max_workers=4) as ex:
                blobs = [b for b in ex.map(_get_range, ranges) if b]
            if not blobs:
                return None
            tmp = merged.with_suffix(".grib2.tmp")
            with open(tmp, "wb") as fout:
                for b in blobs:
                    fout.write(b)
            tmp.replace(merged)
        except Exception:
            return None

    res = _extract_2d_surface_grib(merged, bbox, rotate_hrrr=True)
    if res is not None:
        res["model"] = "HRRR-3km"
    return res


def _sample_external_at_obs(ext: dict[str, Any], vkey: str, lats: np.ndarray, lons: np.ndarray) -> np.ndarray | None:
    arr = ext["fields"].get(vkey)
    if arr is None or cKDTree is None:
        return None
    if "_tree" not in ext:
        ext["_tree"] = cKDTree(np.column_stack([ext["lat"].ravel(), ext["lon"].ravel()]))
    k = min(4, ext["lat"].size)
    dists, nn = ext["_tree"].query(np.column_stack([lats, lons]), k=k)
    flat = arr.ravel()
    if k == 1:
        return flat[nn]
    w = 1.0 / np.maximum(dists, 1.0e-9) ** 2
    w /= np.sum(w, axis=-1, keepdims=True)
    return np.sum(flat[nn] * w, axis=-1)


def verify_multi(
    forecast_nc: str | Path,
    obs_csv: str | Path,
    variables: list[str],
    lead_idx: int | None = -1,
    lead_hours: float | None = None,
    only_holdout: bool = True,
    threshold: float | None = None,
    lbc_baseline_nc: str | Path | None = None,
    init_nc: str | Path | None = None,
    compute_pluminess: bool = True,
    rim_cells: int = 12,
    compare_hrdps: bool = False,
    compare_hrrr: bool = False,
    cache_dir: str | Path = "/tmp/echo_verify_cache",
) -> dict[str, Any]:
    """Run multi-variable verification + optional LBC/HRDPS/HRRR head-to-head + spatial pluminess audit."""
    if Dataset is None:
        raise RuntimeError("netCDF4 package is required for verification")

    with Dataset(str(forecast_nc), "r") as nc:
        times_s = np.asarray(nc.variables["time_s"][:], dtype=np.float64)
        idx = _resolve_lead_idx(times_s, lead_idx, lead_hours)
        lead_s = float(times_s[idx])
        init_utc_str = str(getattr(nc, "valid_time_init_utc", ""))
        init_dt = _parse_iso_utc(init_utc_str)
        valid_utc_str = (
            (init_dt + timedelta(seconds=lead_s)).strftime("%Y-%m-%dT%H:%M:%SZ")
            if init_dt is not None
            else ""
        )
        proj = LambertConformalProjection(
            float(nc.ref_lat), float(nc.ref_lon), float(nc.truelat1), float(nc.truelat2)
        )
        dx = float(nc.dx)
        dy = float(nc.dy)
        ny = len(nc.dimensions["y"])
        nx = len(nc.dimensions["x"])
        h_topo = np.asarray(nc.variables["h_topo"][:], dtype=np.float64) if "h_topo" in nc.variables else np.zeros((ny, nx))
        land_mask = np.asarray(nc.variables["land_mask"][:], dtype=np.float64) if "land_mask" in nc.variables else np.ones((ny, nx))
        if "lat" in nc.variables and "lon" in nc.variables:
            la_all = np.asarray(nc.variables["lat"][:], dtype=np.float64)
            lo_all = np.asarray(nc.variables["lon"][:], dtype=np.float64)
            dom_bbox = (float(np.min(la_all)), float(np.min(lo_all)), float(np.max(la_all)), float(np.max(lo_all)))
        else:
            dom_bbox = (float(nc.ref_lat) - 8.0, float(nc.ref_lon) - 12.0, float(nc.ref_lat) + 8.0, float(nc.ref_lon) + 12.0)

    lbc_cache = None
    if lbc_baseline_nc is not None:
        lbc_cache = load_lbc_surface_baseline(
            lbc_baseline_nc, lead_s, h_topo, land_mask, init_nc_path=init_nc
        )

    ext_models: list[dict[str, Any]] = []
    if init_dt is not None and (compare_hrdps or compare_hrrr):
        cdir = Path(cache_dir)
        if compare_hrdps:
            m = fetch_hrdps_surface_baseline(init_dt, lead_s / 3600.0, dom_bbox, cdir)
            if m is not None:
                ext_models.append(m)
            else:
                print("[verify] Warning: HRDPS 2.5 km comparison unavailable for this cycle/lead", flush=True)
        if compare_hrrr:
            m = fetch_hrrr_surface_baseline(init_dt, lead_s / 3600.0, dom_bbox, cdir)
            if m is not None:
                ext_models.append(m)
            else:
                print("[verify] Warning: HRRR 3 km comparison unavailable for this cycle/lead", flush=True)

    var_results: dict[str, dict[str, Any]] = {}
    for v in variables:
        try:
            res = verify_forecast(
                forecast_nc,
                obs_csv,
                lead_idx=idx,
                var_type=v,
                only_holdout=only_holdout,
                threshold=threshold if len(variables) == 1 else None,
                lbc_baseline_nc=lbc_baseline_nc,
                init_nc=init_nc,
                _lbc_cache=lbc_cache,
            )
            if ext_models:
                obs_rows = load_holdout_obs(obs_csv, var_type=v, only_holdout=only_holdout)
                keep_idx, _, _ = _station_grid_coords(obs_rows, proj, nx, ny, dx, dy)
                if len(keep_idx) > 0:
                    st_lat = np.array([obs_rows[i]["lat"] for i in keep_idx], dtype=np.float64)
                    st_lon = np.array([obs_rows[i]["lon"] for i in keep_idx], dtype=np.float64)
                    ov = np.array([obs_rows[i]["value"] for i in keep_idx], dtype=np.float64)
                    ext_scores: dict[str, dict[str, float]] = {}
                    for em in ext_models:
                        pred = _sample_external_at_obs(em, v.strip().lower(), st_lat, st_lon)
                        if pred is not None and np.all(np.isfinite(pred)):
                            ed = _score_deterministic(pred, ov)
                            gain = 100.0 * (1.0 - res["rmse"] / ed["rmse"]) if ed["rmse"] > 1.0e-12 else 0.0
                            ext_scores[em["model"]] = {
                                "rmse": ed["rmse"], "bias": ed["bias"], "mae": ed["mae"], "gain_pct": gain,
                            }
                    if ext_scores:
                        res["external"] = ext_scores
            var_results[v] = res
        except ValueError as exc:
            var_results[v] = {"var": v, "error": str(exc), "n_obs": 0.0}

    wind_vec = verify_wind_vectors(
        forecast_nc, obs_csv, lead_idx=idx, only_holdout=only_holdout, lbc_cache=lbc_cache
    )
    pluminess = (
        analyze_forecast_pluminess(forecast_nc, lead_idx=idx, rim_cells=rim_cells)
        if compute_pluminess
        else None
    )

    return {
        "forecast": str(forecast_nc),
        "obs": str(obs_csv),
        "lbc_baseline": str(lbc_baseline_nc) if lbc_baseline_nc is not None else None,
        "external_models": [m["model"] for m in ext_models],
        "only_holdout": only_holdout,
        "lead_idx": idx,
        "lead_s": lead_s,
        "lead_h": lead_s / 3600.0,
        "init_utc": init_utc_str,
        "valid_utc": valid_utc_str,
        "variables": var_results,
        "wind_vectors": wind_vec,
        "pluminess": pluminess,
    }


def _fmt_val(v: float, scale: float = 1.0, signed: bool = False, prec: int = 3) -> str:
    if v is None or not math.isfinite(v):
        return "nan"
    x = v * scale
    return f"{x:+.{prec}f}" if signed else f"{x:.{prec}f}"


def print_report(report: dict[str, Any]) -> None:
    lead_h = report["lead_h"]
    idx = report["lead_idx"]
    valid = report["valid_utc"] or "unknown"
    init = report["init_utc"] or "unknown"
    subset = "holdout==1" if report["only_holdout"] else "ALL obs"
    has_lbc = report["lbc_baseline"] is not None

    print(f"=== ECHO Forecast Verification | lead=+{lead_h:.2f}h (idx={idx}) | valid={valid} (init={init}) | {subset} ===")
    if has_lbc:
        print(
            f"{'Var':<9} {'Units':<6} {'N':>4} | {'ECHO RMSE':>9} {'Bias':>8} {'MAE':>8} {'r':>6} {'Sprd':>6} {'CRPS':>7} | "
            f"{'LBC RMSE':>9} {'LBC Bias':>8} {'Gain%':>7}"
        )
        print("-" * 106)
    else:
        print(
            f"{'Var':<9} {'Units':<6} {'N':>4} | {'ECHO RMSE':>9} {'Bias':>8} {'MAE':>8} {'r':>6} {'Sprd':>6} {'S/S':>5} {'CRPS':>7}"
        )
        print("-" * 78)

    for vname, res in report["variables"].items():
        if "error" in res:
            print(f"{vname:<9} {'-':<6} {0:>4} | {res['error']}")
            continue
        is_q = vname.lower() == "q2m"
        scale = 1000.0 if is_q else 1.0
        unit_lbl = "g/kg" if is_q else res.get("units", "")
        prec = 3
        if has_lbc and "lbc_rmse" in res:
            print(
                f"{vname:<9} {unit_lbl:<6} {int(res['n_obs']):>4} | "
                f"{_fmt_val(res['rmse'], scale, False, prec):>9} "
                f"{_fmt_val(res['bias'], scale, True, prec):>8} "
                f"{_fmt_val(res['mae'], scale, False, prec):>8} "
                f"{_fmt_val(res['corr'], 1.0, False, 3):>6} "
                f"{_fmt_val(res['spread'], scale, False, prec):>6} "
                f"{_fmt_val(res['crps'], scale, False, prec):>7} | "
                f"{_fmt_val(res['lbc_rmse'], scale, False, prec):>9} "
                f"{_fmt_val(res['lbc_bias'], scale, True, prec):>8} "
                f"{_fmt_val(res['rmse_skill_gain_pct'], 1.0, True, 1):>6}%"
            )
        else:
            print(
                f"{vname:<9} {unit_lbl:<6} {int(res['n_obs']):>4} | "
                f"{_fmt_val(res['rmse'], scale, False, prec):>9} "
                f"{_fmt_val(res['bias'], scale, True, prec):>8} "
                f"{_fmt_val(res['mae'], scale, False, prec):>8} "
                f"{_fmt_val(res['corr'], 1.0, False, 3):>6} "
                f"{_fmt_val(res['spread'], scale, False, prec):>6} "
                f"{_fmt_val(res['spread_skill_ratio'], 1.0, False, 2):>5} "
                f"{_fmt_val(res['crps'], scale, False, prec):>7}"
            )
        if "brier_skill_score" in res:
            print(f"  Brier Score / BSS  : {res['brier_score']:.4f} / {res['brier_skill_score']:+.3f}")

    # Land vs. Water/Buoy stratification summary
    strat_lines = []
    for vname, res in report["variables"].items():
        if "land_rmse" in res and "water_rmse" in res:
            sc = 1000.0 if vname.lower() == "q2m" else 1.0
            strat_lines.append(
                f"  {vname:<8} | Land (n={int(res['n_land']):>3}): RMSE={_fmt_val(res['land_rmse'], sc, False, 3)} Bias={_fmt_val(res['land_bias'], sc, True, 3)}"
                f" | Water/Buoy (n={int(res['n_water']):>3}): RMSE={_fmt_val(res['water_rmse'], sc, False, 3)} Bias={_fmt_val(res['water_bias'], sc, True, 3)}"
            )
    if strat_lines:
        print("  --- Land vs. Water/Buoy Breakdown ---")
        for ln in strat_lines:
            print(ln)

    # Head-to-head external NWP comparison table (HRDPS-2.5km / HRRR-3km)
    ext_names = report.get("external_models") or []
    if ext_names:
        print("\n=== Head-to-Head Operational NWP Comparison (Exact Same Stations) ===")
        hdr = f"{'Var':<9} {'Units':<6} {'N':>4} | {'ECHO RMSE':>9} {'Bias':>7}"
        for em in ext_names:
            hdr += f" | {em + ' RMSE':>14} {'Bias':>7} {'Gain%':>7}"
        print(hdr)
        print("-" * len(hdr))
        for vname, res in report["variables"].items():
            ext_d = res.get("external") or {}
            if not ext_d:
                continue
            sc = 1000.0 if vname.lower() == "q2m" else 1.0
            ul = "g/kg" if vname.lower() == "q2m" else res.get("units", "")
            row = f"{vname:<9} {ul:<6} {int(res['n_obs']):>4} | {_fmt_val(res['rmse'], sc, False, 3):>9} {_fmt_val(res['bias'], sc, True, 3):>7}"
            for em in ext_names:
                if em in ext_d:
                    ed = ext_d[em]
                    row += f" | {_fmt_val(ed['rmse'], sc, False, 3):>14} {_fmt_val(ed['bias'], sc, True, 3):>7} {_fmt_val(ed['gain_pct'], 1.0, True, 1):>6}%"
                else:
                    row += f" | {'n/a':>14} {'n/a':>7} {'n/a':>7}"
            print(row)

    wvec = report.get("wind_vectors") or {}
    if "echo" in wvec and wvec["echo"].get("n_vec", 0) > 0:
        ew = wvec["echo"]
        line = (
            f"  10m Wind Vector (n={int(ew['n_vec'])}, >=2 m/s): "
            f"ECHO vecRMSE={ew['vec_rmse']:.3f} m/s, dirBias={ew['dir_bias_deg']:+.1f} deg, dirMAE={ew['dir_mae_deg']:.1f} deg"
        )
        if "lbc" in wvec and wvec["lbc"].get("n_vec", 0) > 0:
            lw = wvec["lbc"]
            line += (
                f" | LBC vecRMSE={lw['vec_rmse']:.3f} m/s, "
                f"dirBias={lw['dir_bias_deg']:+.1f} deg, dirMAE={lw['dir_mae_deg']:.1f} deg"
            )
        print(line)

    plum = report.get("pluminess")
    if plum and plum.get("fields"):
        print(f"\n=== Spatial Pluminess & Grid-Scale Noise Diagnostics (lead=+{plum['lead_h']:.2f}h, interior excl. Davies rim) ===")
        print(
            f"{'Field':<18} {'Units':<5} | {'p50':>7} {'p95':>7} {'p99':>7} {'max':>7} | "
            f"{'gradRMS':>7} {'gradP99':>7} {'2dxLap':>6} {'FFT2-4%':>7} {'Slope':>6} {'Spike%':>6}"
        )
        print("-" * 108)
        for fname, m in plum["fields"].items():
            sp = _fmt_val(m.get("spike_pct", float("nan")), 1.0, False, 1) if "spike_pct" in m else "   -"
            print(
                f"{fname:<18} {m.get('units',''):<5} | "
                f"{_fmt_val(m['p50'], 1.0, False, 2):>7} "
                f"{_fmt_val(m['p95'], 1.0, False, 2):>7} "
                f"{_fmt_val(m['p99'], 1.0, False, 2):>7} "
                f"{_fmt_val(m['max'], 1.0, False, 2):>7} | "
                f"{_fmt_val(m['grad_rms_per_km'], 1.0, False, 3):>7} "
                f"{_fmt_val(m['grad_p99_per_km'], 1.0, False, 3):>7} "
                f"{_fmt_val(m['r_2dx_lap'], 1.0, False, 3):>6} "
                f"{_fmt_val(m['fft_2_4dx_pct'], 1.0, False, 2):>7} "
                f"{_fmt_val(m['spec_slope'], 1.0, True, 2):>6} "
                f"{sp:>6}"
            )


def main() -> int:
    p = argparse.ArgumentParser(description="Blind verification & spatial pluminess suite for ECHO forecasts")
    p.add_argument("--forecast", required=True, help="ECHO CF-1.10 forecast NetCDF-4 file")
    p.add_argument("--obs", default=None, help="Verification CSV (echo_obs.csv / obs_f003.csv); optional if --pluminess-only")
    p.add_argument("--lead-idx", type=int, default=None, help="Time index in forecast file (default: -1 unless --lead-hours set)")
    p.add_argument("--lead-hours", type=float, default=None, help="Select forecast slice closest to this lead hour (e.g. 0, 3, 6)")
    p.add_argument(
        "--var",
        default="all",
        help="Variable(s): 'all' (T2m,Q2m,U10m,V10m,wind10m), comma-separated list, or single var (T2m, Q2m, U10m, V10m, wind10m, dbz, precip)",
    )
    p.add_argument("--include-all", action="store_true", help="Score all rows (not just holdout==1)")
    p.add_argument("--threshold", type=float, default=None, help="Optional exceedance threshold for BSS (single-var mode)")
    p.add_argument("--lbc-baseline", default=None, help="Optional echo_lbc.nc for head-to-head RDPS/GDPS baseline skill gain")
    p.add_argument("--init", default=None, help="Optional echo_init.nc (provides exact z_top/dz_stretch/p_sfc_ref for LBC baseline)")
    p.add_argument("--compare-hrdps", action="store_true", help="Fetch lightweight 2D ECCC HRDPS 2.5 km surface fields for head-to-head scoring")
    p.add_argument("--compare-hrrr", action="store_true", help="Fetch lightweight byte-ranged NOAA AWS HRRR 3 km surface fields for head-to-head scoring")
    p.add_argument("--cache-dir", default="/tmp/echo_verify_cache", help="Cache directory for lightweight HRDPS/HRRR comparison GRIB2 subsets")
    p.add_argument("--pluminess", action="store_true", help="Always include spatial pluminess diagnostics (default ON for --var all)")
    p.add_argument("--no-pluminess", action="store_true", help="Disable spatial pluminess diagnostics")
    p.add_argument("--pluminess-only", action="store_true", help="Run only spatial pluminess diagnostics without --obs")
    p.add_argument("--rim-cells", type=int, default=12, help="Davies boundary rim cells excluded from spatial pluminess stats")
    p.add_argument("--json", dest="json_out", default=None, help="Optional path to write full JSON verification report")
    args = p.parse_args()

    if args.pluminess_only:
        plum = analyze_forecast_pluminess(
            args.forecast, lead_idx=args.lead_idx, lead_hours=args.lead_hours, rim_cells=args.rim_cells
        )
        rep = {
            "forecast": str(args.forecast),
            "obs": None,
            "lbc_baseline": None,
            "only_holdout": False,
            "lead_idx": plum["lead_idx"],
            "lead_s": plum["lead_s"],
            "lead_h": plum["lead_h"],
            "init_utc": "",
            "valid_utc": "",
            "variables": {},
            "wind_vectors": {},
            "pluminess": plum,
        }
        print_report(rep)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(rep, indent=2))
        return 0

    if not args.obs:
        p.error("--obs is required unless --pluminess-only is specified")

    if args.var.strip().lower() == "all":
        variables = list(DEFAULT_MULTI_VARS)
        do_plum = not args.no_pluminess
    else:
        variables = [v.strip() for v in args.var.split(",") if v.strip()]
        do_plum = args.pluminess and not args.no_pluminess

    report = verify_multi(
        args.forecast,
        args.obs,
        variables=variables,
        lead_idx=args.lead_idx,
        lead_hours=args.lead_hours,
        only_holdout=not args.include_all,
        threshold=args.threshold,
        lbc_baseline_nc=args.lbc_baseline,
        init_nc=args.init,
        compute_pluminess=do_plum,
        rim_cells=args.rim_cells,
        compare_hrdps=args.compare_hrdps,
        compare_hrrr=args.compare_hrrr,
        cache_dir=args.cache_dir,
    )
    print_report(report)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
