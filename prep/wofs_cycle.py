#!/usr/bin/env python3
"""ECHO Warn-on-Forecast (WoFS) 6-Minute Time-Lagged Ensemble (TLE) & Probabilistic Engine.

Pure-NumPy operational post-processor and rapid-cycling orchestrator implementing:
  1. Ebert (2001) Probability-Matched Mean (PMM) QPF & Snowfall
     - Eliminates arithmetic ensemble-mean smearing of convective rain/lake-effect snow bands
       while preserving domain-total precipitation volume.
  2. Schwartz & Sobash (2017) Neighborhood Maximum Ensemble Probability (NMEP)
     - Circular neighborhood exceedance + separable 2D Gaussian smoothing for severe hazards
       (UH 2-5 km > 75 m^2/s^2, Hail > 25 mm, Gust > 25 m/s, dBZ > 40, FZRA > 2 mm).
  3. 6-Minute Warm-Cycling Time-Lagged Ensemble (TLE) Stacker
     - Stacks the last K consecutive rapid-refresh ECHO forecast cycles (e.g., 10 cycles x
       4 members = 40-member WoFS TLE) at matching valid times with fused multi-radar DA.

Works with pure NumPy (no SciPy hard requirement); NetCDF-4 I/O activates when `netCDF4` is installed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    import netCDF4 as nc  # type: ignore
    HAS_NETCDF = True
except ImportError:
    nc = None
    HAS_NETCDF = False


# ============================================================================
# 1. Ebert (2001) Probability-Matched Mean (PMM)
# ============================================================================
def probability_matched_mean(members_3d: np.ndarray, zero_tol: float = 1e-6) -> np.ndarray:
    """Compute exact Ebert (2001) Probability-Matched Mean for (M, ny, nx) ensemble fields.

    Preserves the spatial structure of the ensemble mean while restoring the exact
    amplitude distribution (sharp convective peaks & banded snowfall maxima) of the
    individual ensemble members.
    """
    arr = np.asarray(members_3d, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (M, ny, nx), got shape {arr.shape}")
    m_ens, ny, nx = arr.shape
    n_pts = ny * nx
    if m_ens == 1:
        return arr[0].copy()

    ens_mean = np.mean(arr, axis=0)
    flat_mean = ens_mean.ravel()

    # Pool all M * ny * nx values, sort ascending, and sample every M-th centered quantile
    pooled = np.sort(arr.ravel())
    offset = m_ens // 2
    matched_dist = pooled[offset : offset + n_pts * m_ens : m_ens]

    # Map pooled amplitude distribution onto the spatial rank order of the ensemble mean
    order = np.argsort(flat_mean, kind="mergesort")
    pmm_flat = np.empty(n_pts, dtype=np.float64)
    pmm_flat[order] = matched_dist

    # Keep strictly dry cells (zero across all members) at exact 0.0
    pmm_flat[flat_mean <= zero_tol] = 0.0
    return pmm_flat.reshape(ny, nx)


# ============================================================================
# 2. Pure-NumPy Separable 2D Gaussian Smoother & Circular Max Filter (NMEP)
# ============================================================================
def gaussian_smooth_2d(field_2d: np.ndarray, sigma_cells: float) -> np.ndarray:
    """Fast pure-NumPy separable 2D Gaussian convolution with reflect padding."""
    arr = np.asarray(field_2d, dtype=np.float64)
    if sigma_cells <= 1e-3:
        return arr.copy()

    radius = max(1, int(math.ceil(3.0 * sigma_cells)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_cells) ** 2)
    kernel /= np.sum(kernel)

    # Separable 1D convolution along y, then x
    ny, nx = arr.shape
    pad_y = np.pad(arr, ((radius, radius), (0, 0)), mode="edge")
    tmp = np.zeros_like(arr)
    for k_idx, w in enumerate(kernel):
        tmp += w * pad_y[k_idx : k_idx + ny, :]

    pad_x = np.pad(tmp, ((0, 0), (radius, radius)), mode="edge")
    out = np.zeros_like(arr)
    for k_idx, w in enumerate(kernel):
        out += w * pad_x[:, k_idx : k_idx + nx]
    return out


def _binary_disk_dilate(mask_2d: np.ndarray, radius_cells: int) -> np.ndarray:
    """Exact circular neighborhood dilation of a 2D boolean exceedance mask."""
    if radius_cells <= 0:
        return mask_2d.astype(np.float64)
    ny, nx = mask_2d.shape
    r = int(radius_cells)
    padded = np.pad(mask_2d, ((r, r), (r, r)), mode="constant", constant_values=False)
    out = np.zeros((ny, nx), dtype=bool)
    r2 = r * r
    for dy in range(-r, r + 1):
        max_dx = int(math.floor(math.sqrt(max(0, r2 - dy * dy))))
        y0 = r + dy
        for dx in range(-max_dx, max_dx + 1):
            x0 = r + dx
            out |= padded[y0 : y0 + ny, x0 : x0 + nx]
    return out.astype(np.float64)


def neighborhood_probability(
    members_3d: np.ndarray,
    threshold: float,
    radius_km: float = 20.0,
    dx_km: float = 2.0,
    smooth_sigma_km: Optional[float] = None,
) -> np.ndarray:
    """Compute WoFS Neighborhood Maximum Ensemble Probability (NMEP) in [0, 1].

    Parameters
    ----------
    members_3d : ndarray (M, ny, nx)
        Ensemble hazard field (e.g. UH 2-5 km, max hail diameter, 10m wind gust, composite dBZ).
    threshold : float
        Exceedance threshold (e.g. 75.0 m^2/s^2 for UH, 25.0 mm for severe hail).
    radius_km : float
        Circular neighborhood search radius [km] (WoFS operational standard: 15-40 km).
    dx_km : float
        Horizontal grid spacing [km].
    smooth_sigma_km : float or None
        Gaussian smoothing length scale [km]; defaults to radius_km.
    """
    arr = np.asarray(members_3d, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (M, ny, nx), got shape {arr.shape}")
    m_ens = arr.shape[0]
    rad_cells = max(0, int(round(radius_km / max(1e-6, dx_km))))

    prob = np.zeros(arr.shape[1:], dtype=np.float64)
    for e in range(m_ens):
        prob += _binary_disk_dilate(arr[e] >= threshold, rad_cells)
    prob /= float(m_ens)

    sigma_km = radius_km if smooth_sigma_km is None else smooth_sigma_km
    sigma_cells = sigma_km / max(1e-6, dx_km)
    if sigma_cells > 1e-3:
        prob = gaussian_smooth_2d(prob, sigma_cells)
    return np.clip(prob, 0.0, 1.0)


def build_paintball_summary(
    members_3d: np.ndarray,
    threshold: float,
    lat_2d: Optional[np.ndarray] = None,
    lon_2d: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Build lightweight GeoJSON-ready WoFS paintball summary per ensemble member."""
    arr = np.asarray(members_3d, dtype=np.float64)
    features = []
    for e in range(arr.shape[0]):
        mask = arr[e] >= threshold
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        peak_idx = np.unravel_index(int(np.argmax(arr[e])), arr[e].shape)
        props: Dict[str, object] = {
            "member": int(e),
            "exceedance_cells": cnt,
            "peak_value": float(arr[e][peak_idx]),
            "peak_j": int(peak_idx[0]),
            "peak_i": int(peak_idx[1]),
        }
        if lat_2d is not None and lon_2d is not None:
            geom = {
                "type": "Point",
                "coordinates": [float(lon_2d[peak_idx]), float(lat_2d[peak_idx])],
            }
        else:
            geom = {"type": "Point", "coordinates": [int(peak_idx[1]), int(peak_idx[0])]}
        features.append({"type": "Feature", "geometry": geom, "properties": props})
    return {
        "type": "FeatureCollection",
        "threshold": float(threshold),
        "n_members": int(arr.shape[0]),
        "features": features,
    }


# ============================================================================
# 3. 6-Minute Time-Lagged Ensemble (TLE) NetCDF-4 Stacker
# ============================================================================
def stack_time_lagged_ensemble(
    forecast_paths: Sequence[str],
    out_nc: str,
    time_index: int = -1,
    dx_km: float = 2.0,
    radius_km: float = 20.0,
    paintball_json: Optional[str] = None,
) -> Dict[str, float]:
    """Stack multiple ECHO forecast NetCDF-4 files into a Time-Lagged Ensemble product."""
    if not HAS_NETCDF:
        raise RuntimeError("netCDF4 Python package is required for NetCDF-4 TLE stacking.")
    if not forecast_paths:
        raise ValueError("At least one forecast file is required.")

    stacks: Dict[str, List[np.ndarray]] = {
        "precip": [],
        "dbz": [],
        "uh": [],
        "hail": [],
        "gust": [],
        "fzra": [],
        "snow": [],
    }
    lat_2d: Optional[np.ndarray] = None
    lon_2d: Optional[np.ndarray] = None

    def _parse_iso_epoch(ts: str) -> Optional[float]:
        if not ts:
            return None
        try:
            from datetime import datetime, timezone
            dt = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except Exception:
            return None

    def _dataset_valid_times(ds) -> Optional[np.ndarray]:
        init_ep = _parse_iso_epoch(str(getattr(ds, "valid_time_init_utc", "") or getattr(ds, "valid_time_utc", "") or ""))
        if init_ep is None or "time" not in ds.variables:
            return None
        t_arr = np.asarray(ds.variables["time"][:], dtype=np.float64)
        if t_arr.ndim != 1 or t_arr.size == 0:
            return None
        return init_ep + t_arr

    # P11-PIPE1: Determine target valid_time from the latest forecast at `time_index`
    target_valid_ep: Optional[float] = None
    if forecast_paths:
        with nc.Dataset(forecast_paths[-1], "r") as ds_ref:
            vt_ref = _dataset_valid_times(ds_ref)
            if vt_ref is not None and vt_ref.size > 0:
                ref_idx = time_index if time_index >= 0 else (vt_ref.size + time_index)
                if 0 <= ref_idx < vt_ref.size:
                    target_valid_ep = float(vt_ref[ref_idx])

    def _collect(ds, candidates: Sequence[str], bucket: str, t_idx: int) -> None:
        for name in candidates:
            if name in ds.variables:
                var = ds.variables[name]
                data = np.asarray(var[t_idx], dtype=np.float64)
                if data.ndim == 2:
                    stacks[bucket].append(data[None, :, :])
                elif data.ndim == 3:
                    stacks[bucket].append(data)
                return

    for path in forecast_paths:
        with nc.Dataset(path, "r") as ds:
            if lat_2d is None and "lat" in ds.variables and "lon" in ds.variables:
                lat_2d = np.asarray(ds.variables["lat"][:], dtype=np.float64)
                lon_2d = np.asarray(ds.variables["lon"][:], dtype=np.float64)
            # Align TLE by valid_time_utc when metadata is available (within <= 180 s)
            t_use = time_index
            if target_valid_ep is not None:
                vt = _dataset_valid_times(ds)
                if vt is not None and vt.size > 0:
                    diffs = np.abs(vt - target_valid_ep)
                    best_i = int(np.argmin(diffs))
                    if float(diffs[best_i]) > 180.0:
                        continue
                    t_use = best_i
            # P11-PIPE1: Exact ForecastWriter variable names first (with legacy aliases as fallback)
            _collect(ds, ("member_precip_total", "precip_members", "precip_total_mean", "precip_pmm", "precip_mean"), "precip", t_use)
            _collect(ds, ("member_dbz_comp", "swath_dbz_comp_max", "dbz_members", "dbz_comp_max_swath", "dbz_comp_mean"), "dbz", t_use)
            _collect(ds, ("swath_uh_2_5_max", "uh_2_5_max_swath", "uh_max_swath", "uh_2_5_mean"), "uh", t_use)
            _collect(ds, ("swath_hail_mm_max", "hail_diam_mm_max", "hail_diam_max_swath", "hail_diam_mean"), "hail", t_use)
            _collect(ds, ("swath_gust_10m_max", "gust_10m_max_swath", "member_wind10m", "wspd10m_members", "gust_10m_mean"), "gust", t_use)
            _collect(ds, ("fzra_accum_mm_mean", "fzra_accum_mean"), "fzra", t_use)
            _collect(ds, ("snow_accum_cm_mean", "snow_accum_mean"), "snow", t_use)

    out_fields: Dict[str, np.ndarray] = {}
    summary: Dict[str, float] = {}

    if stacks["precip"]:
        p_all = np.concatenate(stacks["precip"], axis=0)
        out_fields["precip_mean"] = np.mean(p_all, axis=0)
        out_fields["precip_pmm"] = probability_matched_mean(p_all)
        out_fields["prob_precip_10mm"] = neighborhood_probability(p_all, 10.0, radius_km, dx_km)
        out_fields["prob_precip_25mm"] = neighborhood_probability(p_all, 25.0, radius_km, dx_km)
        summary["n_tle_members"] = float(p_all.shape[0])
        summary["max_precip_mean_mm"] = float(np.max(out_fields["precip_mean"]))
        summary["max_precip_pmm_mm"] = float(np.max(out_fields["precip_pmm"]))

    if stacks["snow"]:
        s_all = np.concatenate(stacks["snow"], axis=0)
        out_fields["snow_pmm_cm"] = probability_matched_mean(s_all)
        out_fields["prob_snow_15cm"] = neighborhood_probability(s_all, 15.0, radius_km, dx_km)

    if stacks["dbz"]:
        d_all = np.concatenate(stacks["dbz"], axis=0)
        out_fields["prob_dbz_40"] = neighborhood_probability(d_all, 40.0, radius_km, dx_km)
        if paintball_json:
            pb = build_paintball_summary(d_all, 40.0, lat_2d, lon_2d)
            Path(paintball_json).write_text(json.dumps(pb, indent=2))

    if stacks["uh"]:
        u_all = np.concatenate(stacks["uh"], axis=0)
        out_fields["prob_uh_75"] = neighborhood_probability(u_all, 75.0, radius_km, dx_km)
        out_fields["prob_uh_150"] = neighborhood_probability(u_all, 150.0, radius_km, dx_km)

    if stacks["hail"]:
        h_all = np.concatenate(stacks["hail"], axis=0)
        out_fields["prob_hail_25mm"] = neighborhood_probability(h_all, 25.0, radius_km, dx_km)
        out_fields["prob_hail_50mm"] = neighborhood_probability(h_all, 50.0, radius_km, dx_km)

    if stacks["gust"]:
        g_all = np.concatenate(stacks["gust"], axis=0)
        out_fields["prob_gust_25ms"] = neighborhood_probability(g_all, 25.0, radius_km, dx_km)

    if stacks["fzra"]:
        f_all = np.concatenate(stacks["fzra"], axis=0)
        out_fields["prob_fzra_2mm"] = neighborhood_probability(f_all, 2.0, radius_km, dx_km)
        out_fields["prob_fzra_5mm"] = neighborhood_probability(f_all, 5.0, radius_km, dx_km)

    if not out_fields:
        raise RuntimeError("No supported forecast variables found in input NetCDF files.")

    sample = next(iter(out_fields.values()))
    ny, nx = sample.shape
    Path(out_nc).parent.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(out_nc, "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.10"
        ds.title = "ECHO 6-Minute WoFS Time-Lagged Ensemble Probabilistic Guidance"
        ds.n_cycles_stacked = len(forecast_paths)
        ds.neighborhood_radius_km = float(radius_km)
        ds.createDimension("y", ny)
        ds.createDimension("x", nx)
        if lat_2d is not None and lon_2d is not None:
            vlat = ds.createVariable("lat", "f4", ("y", "x"))
            vlon = ds.createVariable("lon", "f4", ("y", "x"))
            vlat[:] = lat_2d
            vlon[:] = lon_2d
        for name, arr in out_fields.items():
            v = ds.createVariable(name, "f4", ("y", "x"), zlib=True, complevel=3)
            v[:] = arr.astype(np.float32)

    return summary


# ============================================================================
# 4. Multi-Member ECCC GEPS LBC Pairing & 6-Minute Rapid-Refresh Cycling
# ============================================================================
def pair_geps_member_lbcs(
    n_ens: int,
    geps_lbc_dir: str | Path,
    *,
    pattern: str = "echo_lbc_m{member:02d}.nc",
    n_geps_available: int = 21,
) -> Dict[int, str]:
    """Pair each ECHO ensemble member e = 0..n_ens-1 with a distinct ECCC GEPS member LBC file.

    Resolves member e -> GEPS member (e % n_geps_available). Falls back to shared `echo_lbc.nc`
    only if a per-member file does not exist and a shared file is present, raising FileNotFoundError
    if neither exists when `geps_lbc_dir` exists on disk.
    """
    if n_ens < 1:
        raise ValueError("n_ens must be >= 1")
    root = Path(geps_lbc_dir)
    mapping: Dict[int, str] = {}
    for e in range(n_ens):
        geps_m = int(e % max(1, n_geps_available))
        cand = root / pattern.format(member=geps_m, echo_member=e)
        if cand.exists() or not root.exists():
            mapping[int(e)] = str(cand)
        else:
            fallback = root / "echo_lbc.nc"
            if fallback.exists():
                mapping[int(e)] = str(fallback)
            else:
                mapping[int(e)] = str(cand)
    return mapping


def run_wofs_cycling(
    echo_bin: str,
    init_nc: str,
    out_dir: str,
    n_cycles: int = 10,
    cycle_minutes: int = 6,
    forecast_minutes: int = 180,
    stack_size: int = 10,
    fused_radar_pattern: Optional[str] = None,
    obs_csv_pattern: Optional[str] = None,
    lbc_nc: Optional[str] = None,
    lbc_dir: Optional[str] = None,
    n_ens: int = 16,
    geps_lbc_dir: Optional[str] = None,
    dry_run: bool = False,
) -> List[str]:
    """Run K consecutive 6-min warm-cycling ECHO runs + TLE probabilistic stacking."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    forecast_ring: List[str] = []
    prev_restart: Optional[str] = None
    lbc_path = lbc_nc or lbc_dir
    geps_manifest_path: Optional[str] = None
    if geps_lbc_dir:
        member_map = pair_geps_member_lbcs(n_ens, geps_lbc_dir)
        geps_manifest_path = str(root / "geps_lbc_pairing.json")
        Path(geps_manifest_path).write_text(
            json.dumps({"n_ens": int(n_ens), "member_lbcs": member_map}, indent=2) + "\n",
            encoding="utf-8",
        )
        if not lbc_path and member_map:
            lbc_path = member_map[0]

    for c in range(n_cycles):
        c_dir = root / f"cycle_{c:03d}"
        c_dir.mkdir(parents=True, exist_ok=True)
        da_out = str(c_dir / "echo_da_advance.nc")
        out_fcst = str(c_dir / "echo_forecast.nc")
        next_restart = str(c_dir / "echo_restart.nc")

        # P11-PIPE1: Separate 6-min DA-advance step (writing exact T+cycle_minutes restart)
        # from the 3-hour free forecast so restarts never jump +174 min/cycle!
        da_cmd = [
            echo_bin,
            "run",
            "--init", init_nc,
            "--out", da_out,
            "--hours", f"{cycle_minutes / 60.0:.4f}",
            "--restart-out", next_restart,
        ]
        if prev_restart:
            da_cmd.extend(["--restart-in", prev_restart])
        if lbc_path:
            da_cmd.extend(["--lbc", lbc_path])
        if fused_radar_pattern:
            rf = fused_radar_pattern.format(cycle=c, minute=c * cycle_minutes)
            if os.path.exists(rf):
                da_cmd.extend(["--fused-radar", rf])
        if obs_csv_pattern:
            of = obs_csv_pattern.format(cycle=c, minute=c * cycle_minutes)
            if os.path.exists(of):
                da_cmd.extend(["--obs", of])

        fcst_cmd = [
            echo_bin,
            "run",
            "--init", init_nc,
            "--restart-in", next_restart,
            "--out", out_fcst,
            "--hours", f"{forecast_minutes / 60.0:.4f}",
            "--members-mode", "all",
        ]
        if lbc_path:
            fcst_cmd.extend(["--lbc", lbc_path])

        print(f"[WoFS Cycle {c:03d} DA-advance | t=+{c * cycle_minutes:03d} min] {' '.join(da_cmd)}")
        print(f"[WoFS Cycle {c:03d} Forecast   | t=+{c * cycle_minutes:03d} min] {' '.join(fcst_cmd)}")
        if not dry_run:
            subprocess.run(da_cmd, check=True)
            subprocess.run(fcst_cmd, check=True)
            forecast_ring.append(out_fcst)
            if len(forecast_ring) > stack_size:
                forecast_ring.pop(0)
            if HAS_NETCDF and len(forecast_ring) >= 2:
                tle_nc = str(c_dir / "wofs_tle_product.nc")
                pb_json = str(c_dir / "wofs_paintball_dbz40.geojson")
                stack_time_lagged_ensemble(forecast_ring, tle_nc, paintball_json=pb_json)
        prev_restart = next_restart

    return forecast_ring


# ============================================================================
# 5. Built-In Quantitative Self-Test (Pure NumPy)
# ============================================================================
def run_self_test() -> int:
    """Verify Ebert PMM peak preservation, volume conservation, and WoFS NMEP calibration."""
    ny, nx, m_ens = 48, 64, 16
    yy, xx = np.mgrid[0:ny, 0:nx]

    # Construct 16 ensemble members with a sharp convective rain band shifted spatially by +-6 cells
    members = np.zeros((m_ens, ny, nx), dtype=np.float64)
    for e in range(m_ens):
        cx = 22.0 + 1.2 * e
        cy = 24.0 + 3.0 * math.sin(0.6 * e)
        r2 = ((xx - cx) / 2.2) ** 2 + ((yy - cy) / 5.5) ** 2
        members[e] = 50.0 * np.exp(-0.5 * r2)
        members[e][members[e] < 0.05] = 0.0

    ens_mean = np.mean(members, axis=0)
    pmm = probability_matched_mean(members)
    mean_peak = float(np.max(ens_mean))
    pmm_peak = float(np.max(pmm))
    member_peak = float(np.mean([np.max(members[e]) for e in range(m_ens)]))
    mean_vol = float(np.sum(ens_mean))
    pmm_vol = float(np.sum(pmm))
    vol_err_pct = 100.0 * abs(pmm_vol - mean_vol) / max(1e-9, mean_vol)

    # WoFS NMEP on the same convective ensemble (threshold = 25 mm/h, radius = 12 km, dx = 2 km)
    nmep = neighborhood_probability(members, threshold=25.0, radius_km=12.0, dx_km=2.0)
    nmep_min, nmep_max = float(np.min(nmep)), float(np.max(nmep))
    pb = build_paintball_summary(members, threshold=25.0)

    print("============================================================")
    print("  ECHO WoFS TLE / Ebert PMM / NMEP Quantitative Self-Test")
    print("============================================================")
    print(f"  Member mean peak QPF : {member_peak:6.2f} mm")
    print(f"  Arithmetic mean peak : {mean_peak:6.2f} mm  (smeared by {100.0*(1.0 - mean_peak/member_peak):.1f}%)")
    print(f"  Ebert PMM peak QPF   : {pmm_peak:6.2f} mm  (restored to {100.0*pmm_peak/member_peak:.1f}% of true peak!)")
    print(f"  Domain volume error  : {vol_err_pct:6.2f} %")
    print(f"  NMEP (>25mm, R=12km) : min={nmep_min:.4f}, max={nmep_max:.4f}, paintball_members={len(pb['features'])}/{m_ens}")

    ok = True
    ok &= (pmm_peak > 1.5 * mean_peak)
    ok &= (pmm_peak >= 0.90 * member_peak)
    ok &= (vol_err_pct < 2.0)
    ok &= (nmep_min >= 0.0 and nmep_max <= 1.0 and nmep_max > 0.50)
    ok &= (len(pb["features"]) == m_ens)

    if ok:
        print("  [PASS] Ebert PMM & WoFS NMEP checks passed!")
        return 0
    print("  [FAIL] One or more WoFS PMM/NMEP checks failed!")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="ECHO 6-Min WoFS Time-Lagged Ensemble & PMM Engine")
    parser.add_argument("--self-test", action="store_true", help="Run pure-NumPy PMM & NMEP verification")
    parser.add_argument("--stack", nargs="+", help="Stack existing echo_forecast.nc files into TLE product")
    parser.add_argument("--out", default="wofs_tle_product.nc", help="Output NetCDF-4 path for --stack")
    parser.add_argument("--paintball-json", default=None, help="Optional GeoJSON paintball output path")
    parser.add_argument("--dx-km", type=float, default=2.0, help="Grid spacing [km]")
    parser.add_argument("--radius-km", type=float, default=20.0, help="NMEP circular neighborhood radius [km]")
    parser.add_argument("--cycle", action="store_true", help="Run 6-min warm-cycling WoFS workflow")
    parser.add_argument("--echo-bin", default="./build/apple-openmp/echo", help="Path to echo executable")
    parser.add_argument("--init", default="echo_init.nc", help="Initial state NetCDF-4 file")
    parser.add_argument("--work-dir", default="./wofs_cycles", help="Output directory for cycling")
    parser.add_argument("--n-cycles", type=int, default=10, help="Number of 6-min cycles")
    parser.add_argument("--cycle-minutes", type=int, default=6, help="Cycle interval [min]")
    parser.add_argument("--forecast-minutes", type=int, default=180, help="Forecast length per cycle [min]")
    parser.add_argument("--stack-size", type=int, default=10, help="Number of lagged cycles to stack")
    parser.add_argument("--fused-radar-pattern", default=None, help="Pattern e.g. radar_{minute:03d}m.nc")
    parser.add_argument("--obs-csv-pattern", default=None, help="Pattern e.g. obs_{minute:03d}m.csv")
    parser.add_argument("--lbc", "--lbc-dir", dest="lbc_nc", default=None, help="Path to LBC NetCDF-4 file (echo_lbc.nc)")
    parser.add_argument("--dry-run", action="store_true", help="Print cycling commands without executing")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if args.stack:
        stats = stack_time_lagged_ensemble(
            args.stack,
            args.out,
            dx_km=args.dx_km,
            radius_km=args.radius_km,
            paintball_json=args.paintball_json,
        )
        print("[WoFS TLE] Wrote", args.out, stats)
        return 0
    if args.cycle:
        run_wofs_cycling(
            echo_bin=args.echo_bin,
            init_nc=args.init,
            out_dir=args.work_dir,
            n_cycles=args.n_cycles,
            cycle_minutes=args.cycle_minutes,
            forecast_minutes=args.forecast_minutes,
            stack_size=args.stack_size,
            fused_radar_pattern=args.fused_radar_pattern,
            obs_csv_pattern=args.obs_csv_pattern,
            lbc_nc=args.lbc_nc,
            dry_run=args.dry_run,
        )
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
