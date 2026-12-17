#!/usr/bin/env python3
"""Head-to-head Composite Reflectivity verification & CMRA-style comparison:
Observed NOAA MRMS vs. ECHO 2 km vs. NOAA HRRR 3 km (REFC).

Computes FSS (r=10, 20, 40 km) and CSI/POD/FAR/FBI at >=15, 25, 35 dBZ over valid
MRMS CONUS/Southern-Canada coverage, and renders crisp 3-pane minimal CMRA-style
comparison PNGs (f003, f006) + animated H.264 MP4 (or legacy GIF) at native 15-min
or hourly cadence with real Natural Earth 50m outlines.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import gzip
from pathlib import Path
import re
import sys
from typing import Any
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import LambertConformalProjection
from plot_branding import draw_branded_header
from ingest_fused_radar import MRMS_AWS_BASE, _read_mrms_grib2_grid, _s3_list_keys
from make_gifs import (
    MP4PipeWriter,
    _DBZ_CMAP,
    _FRAME_GRAY,
    _TEXT_DARK,
    _TEXT_MUTED,
    _fig_to_pil,
    _parse_init_utc,
    _save_gif,
    _to_rgba_with_alpha_ramp,
    build_projected_map_layers,
    format_lead_label,
    format_lead_tag,
    format_valid_lead,
    has_subhourly_cadence,
    infer_default_fps,
)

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

HRRR_AWS_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"


def _fetch_mrms_composite(valid_dt: datetime, cache_dir: Path, timeout: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fetch nearest NOAA MRMS MergedReflectivityQCComposite_00.50 within +-6 min of valid_dt."""
    if requests is None:
        return None
    v = valid_dt.astimezone(timezone.utc)
    ymd = v.strftime("%Y%m%d")
    gb_path = cache_dir / f"mrms_comp_{v.strftime('%Y%m%d%H%M')}.grib2"
    if not (gb_path.exists() and gb_path.stat().st_size > 4096):
        ts_re = re.compile(r"_(\d{8})-(\d{6})\.grib2\.gz$")
        keys = _s3_list_keys(MRMS_AWS_BASE, f"CONUS/MergedReflectivityQCComposite_00.50/{ymd}/", timeout=timeout)
        best_url, best_dt = None, 1.0e9
        for k in keys:
            m = ts_re.search(k)
            if not m:
                continue
            dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            diff = abs((dt - v).total_seconds())
            if diff < best_dt and diff <= 420.0:
                best_dt, best_url = diff, f"{MRMS_AWS_BASE}/{k}"
        if best_url is None:
            try:
                ncep = "https://mrms.ncep.noaa.gov/data/2D/MergedReflectivityQCComposite/"
                r = requests.get(ncep, timeout=timeout)
                if r.status_code == 200:
                    for fn in re.findall(r'href="([^"]+\.grib2\.gz)"', r.text):
                        m = ts_re.search(fn)
                        if not m:
                            continue
                        dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                        diff = abs((dt - v).total_seconds())
                        if diff < best_dt and diff <= 420.0:
                            best_dt, best_url = diff, f"{ncep}{fn}"
            except Exception:
                pass
        if best_url is None:
            return None
        cache_dir.mkdir(parents=True, exist_ok=True)
        gz_p = gb_path.with_suffix(".grib2.gz")
        with requests.get(best_url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            tmp = gz_p.with_suffix(".gz.part")
            with open(tmp, "wb") as f:
                for ch in r.iter_content(chunk_size=1 << 19):
                    if ch:
                        f.write(ch)
            tmp.replace(gz_p)
        with gzip.open(gz_p, "rb") as fin, open(gb_path, "wb") as fout:
            fout.write(fin.read())
    return _read_mrms_grib2_grid(gb_path)


def _fetch_hrrr_refc(init_dt: datetime, lead_h: float | int, cache_dir: Path, timeout: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fetch ONLY the :REFC:entire atmosphere: byte range (~1-2 MB) from NOAA AWS HRRR 3 km.

    Uses hourly `wrfsfcf{HH}.grib2` on exact integer hours and 15-min sub-hourly
    `wrfsubhf{HH}.grib2` (up to f18) for fractional-hour leads (:15, :30, :45).
    """
    if requests is None:
        return None
    cyc = init_dt.astimezone(timezone.utc)
    ymd, hh = cyc.strftime("%Y%m%d"), f"{cyc.hour:02d}"
    total_min = max(0, int(round(float(lead_h) * 60.0)))
    h_int, m_rem = divmod(total_min, 60)
    is_subh = (m_rem != 0)
    if is_subh:
        file_hr = h_int + 1
        if file_hr > 18:
            return None
        base_url = f"{HRRR_AWS_BASE}/hrrr.{ymd}/conus/hrrr.t{hh}z.wrfsubhf{file_hr:02d}.grib2"
        cache_name = f"hrrr_refc_{ymd}{hh}_f{h_int:02d}m{m_rem:02d}.grib2"
        subh_tok = f":{total_min} min fcst"
    else:
        base_url = f"{HRRR_AWS_BASE}/hrrr.{ymd}/conus/hrrr.t{hh}z.wrfsfcf{h_int:02d}.grib2"
        cache_name = f"hrrr_refc_{ymd}{hh}_f{h_int:02d}.grib2"
        subh_tok = None
    cache_dir.mkdir(parents=True, exist_ok=True)
    gb_path = cache_dir / cache_name
    if not (gb_path.exists() and gb_path.stat().st_size > 4096):
        r_idx = requests.get(base_url + ".idx", timeout=timeout)
        if r_idx.status_code != 200:
            return None
        lines = [ln for ln in r_idx.text.splitlines() if ln.strip()]
        offsets = [(int(ln.split(":")[1]), ln) for ln in lines if len(ln.split(":")) >= 5]
        rg = None
        for i, (start, ln) in enumerate(offsets):
            if ":REFC:entire atmosphere:" in ln and (subh_tok is None or subh_tok in ln):
                end = (offsets[i + 1][0] - 1) if (i + 1 < len(offsets)) else None
                rg = (start, end)
                break
        if rg is None:
            return None
        hdr = {"Range": f"bytes={rg[0]}-{rg[1]}" if rg[1] is not None else f"bytes={rg[0]}-"}
        rr = requests.get(base_url, headers=hdr, timeout=timeout)
        if rr.status_code not in (200, 206) or len(rr.content) < 1024:
            return None
        gb_path.write_bytes(rr.content)
    try:
        import cfgrib as _cfgrib
        ds_list = _cfgrib.open_datasets(str(gb_path), backend_kwargs={"indexpath": "", "errors": "ignore"})
        if not ds_list:
            return None
        ds = ds_list[0]
        da = ds[next(iter(ds.data_vars))]
        lat = np.asarray(da["latitude"].values, dtype=np.float64)
        lon = ((np.asarray(da["longitude"].values, dtype=np.float64) + 180.0) % 360.0) - 180.0
        vals = np.asarray(da.values, dtype=np.float32)
        while vals.ndim > 2:
            vals = vals[0]
        ds.close()
        return lat, lon, vals
    except Exception:
        return None


def _sample_regular_latlon(slat: np.ndarray, slon: np.ndarray, vals: np.ndarray, q_lat: np.ndarray, q_lon: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy nearest sampling of regular 0.01 deg MRMS onto target 2D (q_lat, q_lon)."""
    slat = np.asarray(slat, dtype=np.float64)
    slon = ((np.asarray(slon, dtype=np.float64) + 180.0) % 360.0) - 180.0
    if slat[0] > slat[-1]:
        slat, vals = slat[::-1], vals[::-1, :]
    if slon[0] > slon[-1]:
        slon, vals = slon[::-1], vals[:, ::-1]
    dlat = (slat[-1] - slat[0]) / max(1, len(slat) - 1)
    dlon = (slon[-1] - slon[0]) / max(1, len(slon) - 1)
    inside = (q_lat >= slat[0]) & (q_lat <= slat[-1]) & (q_lon >= slon[0]) & (q_lon <= slon[-1])
    iy = np.clip(np.rint((q_lat - slat[0]) / dlat).astype(np.int32), 0, len(slat) - 1)
    ix = np.clip(np.rint((q_lon - slon[0]) / dlon).astype(np.int32), 0, len(slon) - 1)
    out = np.full(q_lat.shape, -999.0, dtype=np.float32)
    out[inside] = vals[iy[inside], ix[inside]]
    return out


def _box_mean_2d(field: np.ndarray, half_w: int) -> np.ndarray:
    """Exact O(ny*nx) 2D box-average via summed-area table (zero scipy dependency)."""
    r = max(0, int(half_w))
    if r == 0:
        return field.astype(np.float64, copy=False)
    ny, nx = field.shape
    p = np.pad(field.astype(np.float64), ((r, r), (r, r)), mode="edge")
    cs = np.pad(p, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    win = 2 * r + 1
    return (cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]) / float(win * win)


def compute_radar_metrics(
    pred_dbz: np.ndarray,
    obs_dbz: np.ndarray,
    valid_mask: np.ndarray,
    dx_km: float,
    thresholds: tuple[float, ...] = (15.0, 25.0, 35.0),
    radii_km: tuple[float, ...] = (10.0, 20.0, 40.0),
) -> dict[float, dict[str, float]]:
    """Compute CSI, POD, FAR, FBI, and Roberts-Lean FSS at multiple thresholds & radii."""
    vm = valid_mask & np.isfinite(pred_dbz) & np.isfinite(obs_dbz)
    out: dict[float, dict[str, float]] = {}
    for th in thresholds:
        f_bin = (pred_dbz >= th) & vm
        o_bin = (obs_dbz >= th) & vm
        hits = float(np.sum(f_bin & o_bin))
        fa = float(np.sum(f_bin & (~o_bin)))
        miss = float(np.sum((~f_bin) & o_bin))
        csi = hits / max(1.0, hits + fa + miss)
        pod = hits / max(1.0, hits + miss)
        far = fa / max(1.0, hits + fa)
        fbi = (hits + fa) / max(1.0, hits + miss)
        row: dict[str, float] = {"csi": csi, "pod": pod, "far": far, "fbi": fbi, "n_obs": hits + miss}
        f_fl = f_bin.astype(np.float64)
        o_fl = o_bin.astype(np.float64)
        for rad in radii_km:
            hw = max(0, int(round(rad / max(0.5, dx_km))))
            pf = _box_mean_2d(f_fl, hw)[vm]
            po = _box_mean_2d(o_fl, hw)[vm]
            den = float(np.sum(pf * pf + po * po))
            row[f"fss_{int(rad)}"] = (1.0 - float(np.sum((pf - po) ** 2)) / den) if den > 1.0e-12 else float("nan")
        out[th] = row
    return out


def run_comparison(
    forecast_nc: str | Path,
    out_dir: str | Path,
    cache_dir: str | Path = "/tmp/echo_mrms_hrrr_cache",
    lead_hours: tuple[float, ...] | None = None,
    eval_leads: tuple[float, ...] = (3.0, 6.0, 9.0, 12.0),
    stride: int = 2,
    dpi: int = 120,
    ne_cache_dir: str | Path | None = None,
    forecast_radar_nc: str | Path | None = None,
    fmt: str = "mp4",
    fps: float | None = None,
    crf: int = 20,
    duration_ms: int | None = None,
    max_lead_h: float = 6.0,
) -> dict[Any, dict[str, Any]]:
    if Dataset is None:
        raise RuntimeError("netCDF4 required for compare_mrms_hrrr.py")
    if fmt not in ("mp4", "gif"):
        raise ValueError(f"Unsupported format {fmt!r}; expected 'mp4' or 'gif'")
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    c_p = Path(cache_dir)
    c_p.mkdir(parents=True, exist_ok=True)
    ne_dir = Path(ne_cache_dir) if ne_cache_dir is not None else (Path(__file__).resolve().parent / ".ne50m_cache")

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"]})

    with Dataset(str(forecast_nc), "r") as nc:
        times_s = np.asarray(nc.variables["time_s"][:], dtype=np.float64)
        init_dt = _parse_init_utc(nc)
        if init_dt is None:
            raise ValueError("Forecast NetCDF missing valid_time_init_utc attribute")

        if lead_hours is None:
            sel_s = times_s[(times_s > 0.0) & (times_s <= max_lead_h * 3600.0 + 30.0)]
            if sel_s.size == 0:
                sel_s = times_s[times_s >= 0.0]
            target_leads_s = [float(s) for s in sel_s]
        else:
            target_leads_s = [float(lh) * 3600.0 for lh in lead_hours]

        subhourly = has_subhourly_cadence(target_leads_s)
        diffs_s = np.diff(times_s)
        pos_diffs = diffs_s[diffs_s > 0.0]
        dt_cadence_s = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 3600.0
        match_tol_s = min(420.0, max(60.0, 0.45 * dt_cadence_s))

        if fps is not None:
            eff_fps = max(0.5, float(fps))
        elif duration_ms is not None:
            eff_fps = 1000.0 / max(1.0, float(duration_ms))
        else:
            eff_fps = infer_default_fps(target_leads_s, hourly_fps=2.0, half_hourly_fps=5.0, quarter_hourly_fps=8.0)
        eff_dur_ms = int(duration_ms) if (duration_ms is not None and fps is None) else max(20, int(round(1000.0 / eff_fps)))

        lat_full = np.asarray(nc.variables["lat"][:], dtype=np.float32)
        lon_full = np.asarray(nc.variables["lon"][:], dtype=np.float32)
        ny, nx = lat_full.shape
        dx = float(getattr(nc, "dx", 2000.0))
        dy = float(getattr(nc, "dy", 2000.0))
        proj = LambertConformalProjection(
            float(getattr(nc, "ref_lat", 46.0)),
            float(getattr(nc, "ref_lon", -97.0)),
            float(getattr(nc, "truelat1", 35.0)),
            float(getattr(nc, "truelat2", 57.0)),
        )

        # Stride-sample ECHO grid (e.g. stride=2 -> 4 km) & crop strictly to MRMS CONUS+S.Canada coverage
        lat_ds = lat_full[::stride, ::stride]
        lon_ds = lon_full[::stride, ::stride]
        conus_box = (lat_ds >= 21.5) & (lat_ds <= 53.5) & (lon_ds >= -128.5) & (lon_ds <= -64.5)
        jj, ii = np.where(conus_box)
        j0, j1 = int(jj.min()), int(jj.max()) + 1
        i0, i1 = int(ii.min()), int(ii.max()) + 1
        lat_c = lat_ds[j0:j1, i0:i1].astype(np.float64)
        lon_c = lon_ds[j0:j1, i0:i1].astype(np.float64)
        ny_c, nx_c = lat_c.shape
        dx_km = (dx * stride) / 1000.0

        # Project real Natural Earth 50m outlines once and shift into cropped (i0..i1, j0..j1) pixel frame
        raw_layers = build_projected_map_layers(proj, nx, ny, dx, dy, stride, ne_dir)
        crop_layers = [
            ([seg - np.array([i0, j0], dtype=np.float64) for seg in segs], col, lw, zo)
            for segs, col, lw, zo in raw_layers
        ]

        nc_rad = Dataset(str(forecast_radar_nc), "r") if forecast_radar_nc is not None else None
        rad_times_s = np.asarray(nc_rad.variables["time_s"][:], dtype=np.float64) if nc_rad is not None else None
        stem = "compare_mrms_hrrr_ab" if forecast_radar_nc is not None else "compare_mrms_hrrr"
        anim_p = out_p / f"{stem}.{fmt}"
        mp4_writer = MP4PipeWriter(anim_p, fps=eff_fps, crf=crf) if fmt == "mp4" else None
        gif_frames: list[Any] = []
        n_frames = 0
        try:
            hrrr_nn = None
            hrrr_in = None
            all_scores: dict[Any, dict[str, Any]] = {}

            for lead_s in target_leads_s:
                ti = int(np.argmin(np.abs(times_s - lead_s)))
                if abs(float(times_s[ti]) - lead_s) > match_tol_s:
                    continue
                actual_s = float(times_s[ti])
                lh_f = actual_s / 3600.0
                score_key: int | float = int(round(lh_f)) if abs(actual_s - round(lh_f) * 3600.0) <= 30.0 else round(lh_f, 4)
                lead_lbl = format_lead_label(actual_s, include_minutes_always=subhourly)
                ftag = format_lead_tag(actual_s)
                hdr_time = format_valid_lead(actual_s, init_dt, subhourly=subhourly)
                is_eval = any(abs(actual_s - float(eh) * 3600.0) <= 30.0 for eh in eval_leads)

                vdt = init_dt + timedelta(seconds=actual_s)
                echo_dbz = np.asarray(nc.variables["dbz_comp_mean"][ti, ::stride, ::stride], dtype=np.float32)[j0:j1, i0:i1]
                echo_rad_dbz = None
                if nc_rad is not None and rad_times_s is not None:
                    tir = int(np.argmin(np.abs(rad_times_s - actual_s)))
                    if abs(float(rad_times_s[tir]) - actual_s) <= match_tol_s:
                        echo_rad_dbz = np.asarray(nc_rad.variables["dbz_comp_mean"][tir, ::stride, ::stride], dtype=np.float32)[j0:j1, i0:i1]

                mrms_raw = _fetch_mrms_composite(vdt, c_p)
                hrrr_raw = _fetch_hrrr_refc(init_dt, lh_f, c_p)
                if mrms_raw is None:
                    print(f"[compare] Warning: MRMS unavailable at {lead_lbl} ({vdt.strftime('%H:%MZ')})", flush=True)
                    continue
                mrms_dbz = _sample_regular_latlon(mrms_raw[0], mrms_raw[1], mrms_raw[2], lat_c, lon_c)
                hrrr_dbz = np.full((ny_c, nx_c), -999.0, dtype=np.float32)
                if hrrr_raw is not None and cKDTree is not None:
                    if hrrr_nn is None:
                        hlat, hlon = hrrr_raw[0], hrrr_raw[1]
                        tree = cKDTree(np.column_stack([hlat.ravel(), hlon.ravel()]))
                        dists, hrrr_nn = tree.query(np.column_stack([lat_c.ravel(), lon_c.ravel()]), k=1)
                        hrrr_in = (dists <= 0.12).reshape(ny_c, nx_c)
                    h_vals = hrrr_raw[2].ravel()[hrrr_nn].reshape(ny_c, nx_c)
                    hrrr_dbz = np.where(hrrr_in, h_vals, -999.0).astype(np.float32)

                # Valid mask: inside MRMS radar coverage (clear-sky is -99 dBZ; no-coverage is -999/-9999) & HRRR CONUS domain
                hrrr_ok = hrrr_raw is not None and cKDTree is not None
                valid_m = (mrms_dbz > -500.0) & (hrrr_dbz > -500.0 if hrrr_ok else True)
                echo_m = compute_radar_metrics(echo_dbz, mrms_dbz, valid_m, dx_km)
                echo_rad_m = compute_radar_metrics(echo_rad_dbz, mrms_dbz, valid_m, dx_km) if echo_rad_dbz is not None else None
                hrrr_m = compute_radar_metrics(hrrr_dbz, mrms_dbz, valid_m, dx_km) if hrrr_ok else None
                all_scores[score_key] = {"echo": echo_m, "echo_radar": echo_rad_m, "hrrr": hrrr_m, "valid_cells": int(np.sum(valid_m))}

                if is_eval:
                    print(f"\n=== Radar Reflectivity Verification vs. Observed MRMS | {lead_lbl} ({vdt.strftime('%Y-%m-%d %H:%MZ')}) | n_valid={int(np.sum(valid_m)):,} ({dx_km:.0f} km) ===", flush=True)
                    print(f"{'Thresh':<7} {'Model':<11} | {'FSS10':>6} {'FSS20':>6} {'FSS40':>6} | {'CSI':>6} {'POD':>6} {'FAR':>6} {'FBI':>6}")
                    print("-" * 72)
                    rows = (
                        (("ECHO NoRad", echo_m), ("ECHO +Rad", echo_rad_m), ("HRRR 3km", hrrr_m))
                        if echo_rad_m is not None
                        else (("ECHO 2km", echo_m), ("HRRR 3km", hrrr_m))
                    )
                    for th in (15.0, 25.0, 35.0):
                        for mname, md in rows:
                            if md is None:
                                continue
                            r = md[th]
                            print(f">={int(th):2d}dBZ {mname:<11} | {r['fss_10']:6.3f} {r['fss_20']:6.3f} {r['fss_40']:6.3f} | {r['csi']:6.3f} {r['pod']:6.3f} {r['far']:6.3f} {r['fbi']:6.2f}")

                # Render minimal CMRA-style figure: 3-pane row OR 4-pane 2x2 A/B grid when --forecast-radar is provided
                aspect = float(ny_c) / float(max(1, nx_c))
                if echo_rad_dbz is not None:
                    fig_w, pw = 12.6, 0.445
                    ph = min(0.41, (fig_w * pw * aspect) / 7.8)
                    fig_h = max(6.6, min(9.2, (2.0 * fig_w * pw * aspect) / 0.80))
                    ph = (fig_w * pw * aspect) / fig_h
                    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#FFFFFF")
                    draw_branded_header(fig, "Composite Reflectivity \u00b7 MRMS vs. ECHO (No-Radar / +Radar) vs. HRRR 3 km", hdr_time, y_center=0.962, logo_height=0.044, title_fontsize=10.8, right_fontsize=9.6, text_dark=_TEXT_DARK, text_muted=_TEXT_MUTED)
                    cax = fig.add_axes([0.044, 0.055, 0.014, 0.855])
                    y_bot = 0.055
                    y_top = min(0.91 - ph, y_bot + ph + 0.055)
                    panel_specs = [
                        ("Observed MRMS", mrms_dbz, [0.072, y_top, pw, ph]),
                        ("HRRR 3 km", hrrr_dbz, [0.535, y_top, pw, ph]),
                        ("ECHO 2 km (No-Radar)", echo_dbz, [0.072, y_bot, pw, ph]),
                        ("ECHO 2 km (+MRMS/GOES Radar)", echo_rad_dbz, [0.535, y_bot, pw, ph]),
                    ]
                else:
                    fig_w, panel_w = 15.2, 0.296
                    panel_h_in = (fig_w * panel_w) * aspect
                    fig_h = max(3.6, min(6.2, panel_h_in / 0.78))
                    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#FFFFFF")
                    draw_branded_header(fig, "Composite Reflectivity \u00b7 MRMS vs. ECHO 2 km vs. HRRR 3 km", hdr_time, y_center=0.946, logo_height=0.058, title_fontsize=11.0, right_fontsize=9.8, text_dark=_TEXT_DARK, text_muted=_TEXT_MUTED)
                    cax = fig.add_axes([0.042, 0.06, 0.012, 0.78])
                    panel_specs = [
                        ("Observed MRMS", mrms_dbz, [0.068, 0.06, panel_w, 0.78]),
                        ("ECHO 2 km", echo_dbz, [0.378, 0.06, panel_w, 0.78]),
                        ("HRRR 3 km", hrrr_dbz, [0.688, 0.06, panel_w, 0.78]),
                    ]

                sm = plt.cm.ScalarMappable(norm=Normalize(vmin=0.0, vmax=75.0), cmap=_DBZ_CMAP)
                sm.set_array([])
                cb = fig.colorbar(sm, cax=cax, orientation="vertical", ticks=[0, 10, 20, 30, 40, 50, 60, 70])
                cax.yaxis.set_ticks_position("left")
                cax.yaxis.set_label_position("left")
                cb.set_label("dBZ", fontsize=9.0, color=_TEXT_MUTED, labelpad=4)
                cb.ax.tick_params(labelsize=8.0, length=2.5, width=0.6, color=_FRAME_GRAY, labelcolor=_TEXT_MUTED)
                cb.outline.set_edgecolor(_FRAME_GRAY)
                cb.outline.set_linewidth(0.6)

                for ptitle, pdata, rect in panel_specs:
                    ax = fig.add_axes(rect, facecolor="#FFFFFF")
                    rgba = _to_rgba_with_alpha_ramp(pdata, _DBZ_CMAP, 0.0, 75.0, alpha_lo=6.0, alpha_hi=16.0, min_alpha=0.0)
                    ax.imshow(rgba, origin="lower", interpolation="bilinear", zorder=2)
                    for segs, col, lw, zo in crop_layers:
                        if segs:
                            ax.add_collection(LineCollection(segs, colors=col, linewidths=lw * 0.8, zorder=zo, antialiased=True))
                    ax.set_title(ptitle, fontsize=9.8, fontweight="bold", color=_TEXT_DARK, pad=5)
                    ax.set_xlim(-0.5, nx_c - 0.5)
                    ax.set_ylim(-0.5, ny_c - 0.5)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_edgecolor(_FRAME_GRAY)
                        sp.set_linewidth(0.6)

                im_pil = _fig_to_pil(fig, dpi=dpi)
                plt.close(fig)
                if is_eval:
                    eval_stem = "compare_mrms_hrrr_ab" if echo_rad_dbz is not None else "compare_mrms_hrrr"
                    png_p = out_p / f"{eval_stem}_{ftag}.png"
                    im_pil.save(str(png_p))
                    print(f"[compare] Wrote {png_p}", flush=True)

                if mp4_writer is not None:
                    mp4_writer.write_frame(im_pil)
                    im_pil.close()
                else:
                    gif_frames.append(im_pil)
                n_frames += 1

            if n_frames > 0:
                if mp4_writer is not None:
                    mp4_writer.close()
                elif gif_frames:
                    _save_gif(gif_frames, anim_p, duration_ms=eff_dur_ms)
                    for gf in gif_frames:
                        if hasattr(gf, "close"):
                            gf.close()
                if anim_p.exists():
                    print(f"[compare] Wrote {anim_p} ({n_frames} frames @ {eff_fps:g} fps, {anim_p.stat().st_size / 1e6:.2f} MB)", flush=True)
        finally:
            if mp4_writer is not None:
                mp4_writer.close()
            if nc_rad is not None:
                nc_rad.close()

    return all_scores


def main() -> int:
    ap = argparse.ArgumentParser(description="Head-to-head ECHO 2 km vs. MRMS vs. HRRR 3 km reflectivity comparison (MP4/GIF)")
    ap.add_argument("--forecast", required=True, help="ECHO continental forecast NetCDF-4 file (Run A / baseline)")
    ap.add_argument("--forecast-radar", default=None, help="Optional ECHO +MRMS/GOES radar spin-up forecast NetCDF-4 (enables 4-pane A/B)")
    ap.add_argument("--out-dir", default="./viz_na", help="Output directory for PNGs & MP4/GIF")
    ap.add_argument("--cache-dir", default="/tmp/echo_mrms_hrrr_cache", help="Cache directory for MRMS/HRRR downloads")
    ap.add_argument("--leads", default="auto", help="Comma-separated float lead hours (e.g. 0.25,0.5,0.75,1 or 1,2,3,4,5,6) or 'auto' for all steps up to --max-lead-h")
    ap.add_argument("--max-lead-h", type=float, default=6.0, help="Max lead hour when --leads auto (default: 6.0)")
    ap.add_argument("--eval-leads", default="3,6,9,12", help="Comma-separated lead hours to print scorecards & save PNGs")
    ap.add_argument("--stride", type=int, default=2, help="Pool stride on ECHO 2 km grid (default 2 = 4 km)")
    ap.add_argument("--dpi", type=int, default=120, help="Output DPI")
    ap.add_argument("--format", choices=("mp4", "gif"), default="mp4", help="Animation format (default: mp4)")
    ap.add_argument("--gif", action="store_true", help="Shorthand for --format gif (legacy GIF export)")
    ap.add_argument("--fps", type=float, default=None, help="Playback FPS (default: auto 8 fps @ 15-min, 5 fps @ 30-min, 2 fps @ 1-h)")
    ap.add_argument("--crf", type=int, default=20, help="H.264 CRF quality for MP4 (default: 20)")
    ap.add_argument("--duration-ms", type=int, default=None, help="Legacy frame duration [ms] (overrides auto FPS if --fps unset)")
    ap.add_argument("--ne-cache", default=None, help="Cache directory for Natural Earth 50m GeoJSON")
    args = ap.parse_args()
    leads = None if args.leads.strip().lower() == "auto" else tuple(float(x) for x in args.leads.split(",") if x.strip())
    eval_leads = tuple(float(x) for x in args.eval_leads.split(",") if x.strip())
    fmt = "gif" if args.gif else args.format
    run_comparison(
        args.forecast, args.out_dir, cache_dir=args.cache_dir,
        lead_hours=leads, eval_leads=eval_leads,
        stride=args.stride, dpi=args.dpi, ne_cache_dir=args.ne_cache,
        forecast_radar_nc=args.forecast_radar,
        fmt=fmt, fps=args.fps, crf=args.crf, duration_ms=args.duration_ms,
        max_lead_h=args.max_lead_h,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
