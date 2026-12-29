#!/usr/bin/env python3
"""High-resolution (~1.8 km) static terrain & 2 km water-mask builder for ECHO.

Provides:
  1. NOAA ETOPO 2022 60-arcsec (~1.8 km) surface elevation DEM (cached once as a compact
     North America ~28 MB .npz subset; pure-NumPy bilinear sampling + 2-pass 1-2-1 SLEVE
     smoothing to ~4 km effective scale, ocean clamped to 0 m).
  2. Natural Earth 10m (50m fallback) vector land + lakes rasterized directly into ECHO's
     native LCC grid via PIL.ImageDraw.polygon (<0.3 s on 3200x2560), resolving Bruce
     Peninsula, Manitoulin Island, Lake Simcoe, Lake Nipigon, Finger Lakes, Puget Sound,
     Chesapeake Bay, Long Island Sound, and St. Lawrence River at crisp 2 km resolution.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import time
from typing import Any
from urllib.request import Request, urlopen
import numpy as np

from grid import LambertConformalProjection

try:
    from netCDF4 import Dataset
except ImportError:
    Dataset = None

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None
    ImageDraw = None

try:
    from scipy.ndimage import label as _ndimage_label
except ImportError:
    _ndimage_label = None

ETOPO_NA_URLS = (
    # Fast ~1.8 km (1-arcmin) North America subsets (~30-60 MB, seconds vs 475 MB global)
    "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc?altitude[(12):1:(72)][(-165):1:(-30)]",
    "https://upwell.pfeg.noaa.gov/erddap/griddap/etopo180.nc?altitude[(12):1:(72)][(-165):1:(-30)]",
    "https://www.ncei.noaa.gov/erddap/griddap/etopo_2022_60s.nc?z[(12):1:(72)][(-165):1:(-30)]",
    "https://www.ngdc.noaa.gov/thredds/ncss/grid/global/ETOPO2022/60s/"
    "60s_surface_elev_netcdf/ETOPO_2022_v1_60s_N90W180_surface.nc"
    "?var=z&north=72&west=-165&east=-30&south=12&accept=netcdf4",
)
_NE_MIRRORS = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson",
    "https://cdn.jsdelivr.net/gh/nvkelso/natural-earth-vector@master/geojson",
)
# EarthEnv Global 1 km Consensus Land Cover (Tuanmu & Jetz 2014, 30-arcsec, 11 land classes)
# Class ID -> (z0_sum, z0_win, soil_sum, soil_win, emiss_sum, emiss_win, alb_sum, alb_win, veg_sum, veg_win)
_EARTHENV_SEASONAL_CLASSES: tuple[tuple[int, float, float, float, float, float, float, float, float, float, float], ...] = (
    (1,  1.00,  0.95,  0.55, 0.50, 0.975, 0.975, 0.12, 0.13,  0.90, 0.88),  # Evergreen Needleleaf (Boreal)
    (2,  1.10,  1.05,  0.65, 0.62, 0.980, 0.980, 0.13, 0.13,  0.92, 0.90),  # Evergreen Broadleaf
    (3,  0.90,  0.45,  0.60, 0.40, 0.975, 0.955, 0.14, 0.155, 0.88, 0.25),  # Deciduous Broadleaf (v5.4.2 #338: 0.20->0.155)
    (4,  0.90,  0.65,  0.58, 0.45, 0.975, 0.965, 0.14, 0.145, 0.88, 0.55),  # Mixed Trees (v5.4.2 #338: 0.17->0.145)
    (5,  0.20,  0.08,  0.30, 0.18, 0.960, 0.945, 0.18, 0.22,  0.65, 0.20),  # Shrubs (untouched: 0.22)
    (6,  0.10,  0.055, 0.45, 0.22, 0.965, 0.945, 0.18, 0.200, 0.78, 0.18),  # Herbaceous / Grasslands (v5.4.2 #338: alb 0.23->0.200; v5.4.3 #369 F2: z0_win 0.025->0.055)
    (7,  0.18,  0.060, 0.55, 0.25, 0.970, 0.945, 0.17, 0.180, 0.85, 0.12),  # Cultivated / Crops (v5.4.2 #338: alb 0.22->0.180; v5.4.3 #369 F2: z0_win 0.030->0.060)
    (8,  0.15,  0.050, 0.85, 0.75, 0.980, 0.970, 0.14, 0.17,  0.75, 0.20),  # Regularly Flooded / Wetlands
    (9,  0.85,  0.85,  0.18, 0.18, 0.950, 0.950, 0.16, 0.16,  0.15, 0.10),  # Urban / Built-up (invariant)
    (10, 0.005, 0.005, 0.50, 0.50, 0.975, 0.975, 0.72, 0.75,  0.00, 0.00),  # Permanent Snow / Ice (invariant)
    (11, 0.015, 0.015, 0.10, 0.10, 0.935, 0.935, 0.28, 0.28,  0.03, 0.02),  # Barren / Desert / Rock (untouched: 0.28)
)

# Per-class winter albedo deltas (v5.4.2 #338) applied at runtime when loading pre-baked v2 na_landcover_1km.npz
# (only Deciduous=3, Mixed=4, Grass=6, Crop=7; Shrub=5 and Barren=11 are 0.0 untouched!)
_V542_WINTER_ALBEDO_DELTA_LUT: np.ndarray = np.array(
    [0.0, 0.0, 0.0, -0.045, -0.025, 0.0, -0.030, -0.040, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float32,
)

# Per-class winter ln(z0_win) deltas (v5.4.3 #369 F2) applied at runtime when loading pre-baked v2/v3 na_landcover_1km.npz
# (ONLY Grass=6: 0.025->0.055 m and Crop=7: 0.030->0.060 m; all other biomes & DOY=172 summer z0_sum untouched!)
_V543_WINTER_LZ0_DELTA_LUT: np.ndarray = np.array(
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, math.log(0.055 / 0.025), math.log(0.060 / 0.030), 0.0, 0.0, 0.0, 0.0],
    dtype=np.float32,
)


def seasonal_greenness(
    lat: np.ndarray,
    cycle_utc: datetime | None = None,
    *,
    soil_sum: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth latitude- and hemisphere-aware seasonal phenology curve g(lat, doy) in [0, 1].

    Peaks mid-July (DOY 196) in Northern Hemisphere, trough mid-January (DOY 15).
    Stays evergreen (~0.88..1.0) in humid frost-free tropics (|lat| <= 19 deg), transitioning smoothly
    to full temperate winter dormancy (0.0..1.0) poleward of 32 deg (SEB-1b).
    When `soil_sum` is supplied (v5.4.2 #338), the subtropical evergreen boost (|lat| < 32 deg)
    is gated by biome humidity `f_hum = clip((soil_sum - 0.45) / 0.15, 0, 1)` so arid subtropical
    shrublands/deserts (e.g. Chihuahuan Desert / MEX_STX, soil_sum <= 0.45) remain winter-dormant
    while humid tropical forests stay evergreen and temperate/boreal (|lat| >= 32 deg) are 0-ULP untouched.
    """
    doy = float(cycle_utc.timetuple().tm_yday) if cycle_utc is not None else 172.0
    lat_f = np.asarray(lat, dtype=np.float32)
    phase_nh = np.float32(0.5 * (1.0 + np.cos(2.0 * np.pi * (doy - 196.0) / 365.25)))
    phase_sh = np.float32(0.5 * (1.0 + np.cos(2.0 * np.pi * (doy - 13.5) / 365.25)))
    phase = np.where(lat_f >= 0.0, phase_nh, phase_sh).astype(np.float32)
    f_mid = np.clip((np.abs(lat_f) - np.float32(19.0)) / np.float32(13.0), np.float32(0.0), np.float32(1.0))
    g_trop = np.float32(0.88) + np.float32(0.12) * phase
    g_lat = ((np.float32(1.0) - f_mid) * g_trop + f_mid * phase).astype(np.float32)
    if soil_sum is not None:
        so_s = np.asarray(soil_sum, dtype=np.float32)
        f_hum = np.clip((so_s - np.float32(0.45)) / np.float32(0.15), np.float32(0.0), np.float32(1.0)).astype(np.float32)
        return (f_hum * g_lat + (np.float32(1.0) - f_hum) * phase).astype(np.float32)
    return g_lat

# NOAA GFS 0.25 deg public AWS S3 (zero Cloudflare): MODIS/IGBP 20-class land cover & roughness
# IGBP class ID (1..20) -> (z0_veg [m], soil_avail, emiss, albedo_snowfree)
GFS_AWS_BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
_IGBP_LUT: dict[int, tuple[float, float, float, float]] = {
    1:  (1.00, 0.55, 0.975, 0.12),  # Evergreen Needleleaf Forest
    2:  (1.20, 0.65, 0.980, 0.13),  # Evergreen Broadleaf Forest
    3:  (0.85, 0.55, 0.970, 0.14),  # Deciduous Needleleaf Forest
    4:  (0.80, 0.55, 0.970, 0.16),  # Deciduous Broadleaf Forest
    5:  (0.90, 0.55, 0.975, 0.14),  # Mixed Forests
    6:  (0.20, 0.25, 0.955, 0.20),  # Closed Shrublands
    7:  (0.12, 0.20, 0.950, 0.22),  # Open Shrublands
    8:  (0.45, 0.40, 0.965, 0.18),  # Woody Savannas
    9:  (0.22, 0.35, 0.960, 0.20),  # Savannas
    10: (0.06, 0.35, 0.955, 0.20),  # Grasslands / Prairies
    11: (0.25, 0.85, 0.980, 0.14),  # Permanent Wetlands
    12: (0.14, 0.45, 0.965, 0.19),  # Croplands
    13: (1.05, 0.18, 0.950, 0.16),  # Urban & Built-Up
    14: (0.25, 0.45, 0.965, 0.18),  # Cropland / Natural Veg Mosaic
    15: (0.01, 0.50, 0.975, 0.72),  # Snow & Ice
    16: (0.03, 0.10, 0.935, 0.28),  # Barren / Sparsely Vegetated
    18: (0.18, 0.45, 0.965, 0.18),  # Wooded Tundra
    19: (0.09, 0.45, 0.960, 0.19),  # Mixed Tundra
    20: (0.04, 0.35, 0.950, 0.22),  # Barren Tundra
}


def _download_url(url: str, dst: Path, timeout: int = 30, max_wall_s: float = 30.0) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    t0 = time.monotonic()
    try:
        with urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as fout:
            while True:
                if time.monotonic() - t0 > max_wall_s:
                    raise TimeoutError(f"Download exceeded {max_wall_s:.0f}s wall limit: {url}")
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fout.write(chunk)
        tmp.replace(dst)
        return dst
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _ensure_ne_geojson(candidates: tuple[str, ...], cache_dir: Path, timeout: int = 30) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for fname in candidates:
        p = cache_dir / fname
        if p.exists() and p.stat().st_size > 4096:
            return p
    last_err: Exception | None = None
    for fname in candidates:
        dst = cache_dir / fname
        for base in _NE_MIRRORS:
            try:
                _download_url(f"{base}/{fname}", dst, timeout=timeout)
                if dst.stat().st_size > 4096:
                    return dst
            except Exception as exc:
                last_err = exc
    # Offline fallback to bundled prep/.ne50m_cache if present
    bundled_dir = Path(__file__).resolve().parent / ".ne50m_cache"
    for fname in candidates:
        bp = bundled_dir / fname
        if bp.exists() and bp.stat().st_size > 4096:
            return bp
    raise RuntimeError(f"Failed to fetch Natural Earth vector {candidates}: {last_err}")


def _smooth_121(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    """Gentle 1-2-1 2D binomial smoothing (~4 km effective scale at dx=2 km, prevents 2dx ringing)."""
    out = arr.astype(np.float64, copy=True)
    for _ in range(max(0, passes)):
        p = np.pad(out, ((1, 1), (1, 1)), mode="edge")
        out = (
            0.25 * p[1:-1, 1:-1]
            + 0.125 * (p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1])
            + 0.0625 * (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
        )
    return out.astype(np.float32)


def _load_or_build_na_dem(cache_dir: Path, timeout: int = 25, max_wall_s: float = 30.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load cached North America 1-arcmin (~1.8 km) ETOPO DEM (lat_1d, lon_1d, z_2d) or fetch & cache once."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / "na_dem_60s.npz"
    if npz_path.exists() and npz_path.stat().st_size > 4096:
        d = np.load(str(npz_path))
        return d["lat"].astype(np.float64), d["lon"].astype(np.float64), d["z"].astype(np.float32)

    if Dataset is None:
        raise RuntimeError("netCDF4 required to extract 1-arcmin ETOPO NetCDF")

    tmp_nc = cache_dir / "etopo_na_60s_tmp.nc"
    fetched = False
    last_err: Exception | None = None
    for url in ETOPO_NA_URLS:
        try:
            _download_url(url, tmp_nc, timeout=timeout, max_wall_s=max_wall_s)
            if tmp_nc.stat().st_size > 65536:
                fetched = True
                break
        except Exception as exc:
            last_err = exc
            tmp_nc.unlink(missing_ok=True)
    if not fetched:
        raise RuntimeError(f"Unable to download North America 1-arcmin ETOPO DEM ({last_err})")

    try:
        with Dataset(str(tmp_nc), "r") as nc:
            lat_k = next((k for k in ("latitude", "lat", "y") if k in nc.variables), None)
            lon_k = next((k for k in ("longitude", "lon", "x") if k in nc.variables), None)
            z_k = next((k for k in ("altitude", "z", "elevation", "Band1") if k in nc.variables), None)
            if lat_k is None or lon_k is None or z_k is None:
                raise KeyError(f"Unexpected ETOPO variables: {list(nc.variables.keys())}")
            lat_all = np.asarray(nc.variables[lat_k][:], dtype=np.float64)
            lon_all = ((np.asarray(nc.variables[lon_k][:], dtype=np.float64) + 180.0) % 360.0) - 180.0
            j_idx = np.where((lat_all >= 12.0) & (lat_all <= 72.0))[0]
            i_idx = np.where((lon_all >= -165.0) & (lon_all <= -30.0))[0]
            j0, j1 = int(j_idx[0]), int(j_idx[-1]) + 1
            i0, i1 = int(i_idx[0]), int(i_idx[-1]) + 1
            z_sub = np.asarray(nc.variables[z_k][j0:j1, i0:i1], dtype=np.float32)
            lat_sub = lat_all[j0:j1]
            lon_sub = lon_all[i0:i1]
    finally:
        tmp_nc.unlink(missing_ok=True)

    if lat_sub[0] > lat_sub[-1]:
        lat_sub = lat_sub[::-1]
        z_sub = z_sub[::-1, :]
    if lon_sub[0] > lon_sub[-1]:
        lon_sub = lon_sub[::-1]
        z_sub = z_sub[:, ::-1]

    np.savez_compressed(str(npz_path), lat=lat_sub.astype(np.float32), lon=lon_sub.astype(np.float32), z=z_sub)
    return lat_sub, lon_sub, z_sub


def _box_mean_2d(arr: np.ndarray, half_w: int = 2) -> np.ndarray:
    """Exact O(ny*nx) 2D box average via summed-area table (zero scipy dependency)."""
    r = max(0, int(half_w))
    if r == 0:
        return arr.astype(np.float64, copy=False)
    p = np.pad(arr.astype(np.float64), ((r, r), (r, r)), mode="edge")
    cs = np.pad(p, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    win = 2 * r + 1
    return (cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]) / float(win * win)


def _local_terrain_std(z_raw: np.ndarray, half_w: int = 2) -> np.ndarray:
    """Compute plane-detrended local subgrid terrain std sigma_h [m] over (2*half_w+1)^2 window (P6-SFC1 / WIND-TOPO3).

    Removes the resolved local best-fit plane so tilted linear ramps (including borders) have
    exact sigma_h == 0.0 m, isolating genuine subgrid roughness / valley-ridge variability.
    """
    zf = np.asarray(z_raw, dtype=np.float64)
    r = max(0, int(half_w))
    if r == 0 or zf.size == 0 or zf.ndim != 2:
        return np.zeros_like(zf, dtype=np.float32)
    ny, nx = zf.shape
    if ny < 2 or nx < 2:
        return np.zeros_like(zf, dtype=np.float32)

    # Linear-extrapolation padding so planar ramps have exact 0.0 sigma_h even on borders
    p = np.empty((ny + 2 * r, nx + 2 * r), dtype=np.float64)
    p[r : r + ny, r : r + nx] = zf
    for k in range(1, r + 1):
        p[r - k, r : r + nx] = zf[0, :] - float(k) * (zf[1, :] - zf[0, :])
        p[r + ny - 1 + k, r : r + nx] = zf[-1, :] + float(k) * (zf[-1, :] - zf[-2, :])
    for k in range(1, r + 1):
        p[:, r - k] = p[:, r] - float(k) * (p[:, r + 1] - p[:, r])
        p[:, r + nx - 1 + k] = p[:, r + nx - 1] + float(k) * (p[:, r + nx - 1] - p[:, r + nx - 2])

    win = 2 * r + 1
    inv_n = 1.0 / float(win * win)
    var_d = float(r * (r + 1)) / 3.0  # mean(di^2) == mean(dj^2) on symmetric [-r..r] grid

    dm1 = np.zeros((ny, nx), dtype=np.float64)
    mx = np.zeros((ny, nx), dtype=np.float64)
    my = np.zeros((ny, nx), dtype=np.float64)
    for dj in range(-r, r + 1):
        j0 = r + dj
        for di in range(-r, r + 1):
            i0 = r + di
            ds = p[j0 : j0 + ny, i0 : i0 + nx] - zf
            dm1 += ds
            if di != 0:
                mx += float(di) * ds
            if dj != 0:
                my += float(dj) * ds
    dm1 *= inv_n
    bx = (mx * inv_n) / var_d
    by = (my * inv_n) / var_d

    res2 = np.zeros((ny, nx), dtype=np.float64)
    for dj in range(-r, r + 1):
        j0 = r + dj
        for di in range(-r, r + 1):
            i0 = r + di
            ds = p[j0 : j0 + ny, i0 : i0 + nx] - zf
            diff = ds - dm1 - bx * float(di) - by * float(dj)
            res2 += diff * diff
    return np.sqrt(np.maximum(0.0, res2 * inv_n)).astype(np.float32)


def sample_etopo_dem(
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    cache_dir: Path,
    smooth_passes: int = 2,
    return_std: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Bilinearly sample 1-arcmin (~1.8 km) ETOPO DEM onto ECHO's (ny, nx) grid (pure NumPy, ocean=0 m)."""
    lat_1d, lon_1d, z_2d = _load_or_build_na_dem(cache_dir)
    q_lat = np.clip(dst_lat.astype(np.float64), lat_1d[0], lat_1d[-1])
    q_lon = np.clip(dst_lon.astype(np.float64), lon_1d[0], lon_1d[-1])

    dlat = (lat_1d[-1] - lat_1d[0]) / max(1, len(lat_1d) - 1)
    dlon = (lon_1d[-1] - lon_1d[0]) / max(1, len(lon_1d) - 1)
    fy = np.clip((q_lat - lat_1d[0]) / dlat, 0.0, len(lat_1d) - 1.000001)
    fx = np.clip((q_lon - lon_1d[0]) / dlon, 0.0, len(lon_1d) - 1.000001)
    j0 = fy.astype(np.int32)
    i0 = fx.astype(np.int32)
    wy = (fy - j0).astype(np.float32)
    wx = (fx - i0).astype(np.float32)

    z_interp = (
        (1.0 - wy) * ((1.0 - wx) * z_2d[j0, i0] + wx * z_2d[j0, i0 + 1])
        + wy * ((1.0 - wx) * z_2d[j0 + 1, i0] + wx * z_2d[j0 + 1, i0 + 1])
    )
    # Clamp ocean (<= 0 m) to 0 m while keeping elevated inland lakes smooth with shorelines
    z_raw = np.where(np.isfinite(z_interp), np.clip(z_interp, 0.0, 6500.0), 0.0).astype(np.float32)
    sigma_h = _local_terrain_std(z_raw, half_w=2) if return_std else None
    z_pos = z_raw
    if smooth_passes > 0:
        ocean = z_interp <= 0.0
        z_pos = _smooth_121(z_pos, passes=smooth_passes)
        z_pos = np.where(ocean, 0.0, z_pos).astype(np.float32)
    if return_std:
        assert sigma_h is not None
        return z_pos, sigma_h
    return z_pos


def rasterize_ne_land_mask(
    proj: LambertConformalProjection,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    cache_dir: Path,
    oversample: int = 1,
) -> np.ndarray:
    """Rasterize Natural Earth 10m land + lakes polygons directly onto ECHO's LCC grid (<0.5 s on 3200x2560).

    Default `oversample=1` (v5.4.2 #338) produces crisp strictly binary `{0.0, 1.0}` coastal masks,
    recovering +559..+707 K^2 coastal MSE on piers, coastal METARs, and fractional-land airports vs
    `oversample=4`. Pass `oversample > 1` only when explicitly requesting sub-pixel coastal fractions.
    """
    if Image is None or ImageDraw is None:
        raise RuntimeError("Pillow (PIL) required for fast high-res land_mask polygon rasterization")

    os_f = max(1, int(oversample))
    nx_hr = int(nx) * os_f
    ny_hr = int(ny) * os_f

    land_p = _ensure_ne_geojson(("ne_10m_land.geojson", "ne_50m_land.geojson"), cache_dir)
    lakes_p = _ensure_ne_geojson(("ne_10m_lakes.geojson", "ne_50m_lakes.geojson"), cache_dir)

    img = Image.new("L", (nx_hr, ny_hr), 0)
    draw = ImageDraw.Draw(img)
    half_lx = 0.5 * nx * dx
    half_ly = 0.5 * ny * dy
    inv_dx_hr = float(os_f) / float(dx)
    inv_dy_hr = float(os_f) / float(dy)
    pad_hr = 50.0 * float(os_f)

    def _draw_geojson(path: Path, outer_val: int, hole_val: int) -> None:
        gj = json.loads(path.read_text(encoding="utf-8"))
        for feat in gj.get("features", []):
            geom = feat.get("geometry") or {}
            gtype = geom.get("type", "")
            polys = [geom["coordinates"]] if gtype == "Polygon" else (geom["coordinates"] if gtype == "MultiPolygon" else [])
            for poly in polys:
                for r_idx, ring in enumerate(poly):
                    pts = np.asarray(ring, dtype=np.float64)
                    if pts.ndim != 2 or len(pts) < 3:
                        continue
                    lons = pts[:, 0]
                    lats = pts[:, 1]
                    if float(np.max(lats)) < 5.0 or float(np.min(lats)) > 86.0:
                        continue
                    # Skip Eastern-Hemisphere polygons far from North America (avoids anti-meridian cut streaks)
                    if float(np.min(lons)) > -15.0 and float(np.max(lons)) < 160.0:
                        continue
                    xm, ym = proj.latlon_to_xy(lats, lons)
                    px = (xm + half_lx) * inv_dx_hr - 0.5
                    # PIL y=0 is top (north), ECHO j=0 is south -> flip y during draw
                    py = (ny_hr - 1.0) - ((ym + half_ly) * inv_dy_hr - 0.5)
                    if (
                        float(np.max(px)) < -pad_hr or float(np.min(px)) > nx_hr + pad_hr
                        or float(np.max(py)) < -pad_hr or float(np.min(py)) > ny_hr + pad_hr
                    ):
                        continue
                    if len(lons) > 1 and float(np.max(np.abs(np.diff(lons)))) > 120.0:
                        continue
                    xy_list = list(zip(px.tolist(), py.tolist()))
                    draw.polygon(xy_list, fill=outer_val if r_idx == 0 else hole_val)

    _draw_geojson(land_p, outer_val=1, hole_val=0)
    _draw_geojson(lakes_p, outer_val=0, hole_val=1)
    # Flip vertical back to ECHO j=0 (south) .. ny-1 (north) and downsample exact sub-pixel counts
    if os_f == 1:
        return np.asarray(img, dtype=np.float32)[::-1, :].copy()
    arr_hr = np.asarray(img, dtype=np.uint8)[::-1, :]
    counts = arr_hr.reshape(int(ny), os_f, int(nx), os_f).sum(axis=(1, 3), dtype=np.uint16)
    inv_n = np.float32(1.0 / float(os_f * os_f))
    return (counts.astype(np.float32) * inv_n).copy()


def rasterize_ne_urban_mask(
    proj: LambertConformalProjection,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    cache_dir: Path,
) -> np.ndarray:
    """Rasterize Natural Earth 10m urban_areas polygons onto ECHO's LCC grid (non-fatal, <0.1 s)."""
    if Image is None or ImageDraw is None:
        return np.zeros((ny, nx), dtype=np.float32)
    try:
        urb_p = _ensure_ne_geojson(("ne_10m_urban_areas.geojson", "ne_50m_urban_areas.geojson"), cache_dir)
    except Exception:
        return np.zeros((ny, nx), dtype=np.float32)

    img = Image.new("L", (nx, ny), 0)
    draw = ImageDraw.Draw(img)
    half_lx, half_ly = 0.5 * nx * dx, 0.5 * ny * dy
    inv_dx, inv_dy = 1.0 / dx, 1.0 / dy
    gj = json.loads(urb_p.read_text(encoding="utf-8"))
    for feat in gj.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type", "")
        polys = [geom["coordinates"]] if gtype == "Polygon" else (geom["coordinates"] if gtype == "MultiPolygon" else [])
        for poly in polys:
            for r_idx, ring in enumerate(poly):
                pts = np.asarray(ring, dtype=np.float64)
                if pts.ndim != 2 or len(pts) < 3:
                    continue
                lons, lats = pts[:, 0], pts[:, 1]
                if float(np.max(lats)) < 5.0 or float(np.min(lats)) > 86.0:
                    continue
                if float(np.min(lons)) > -15.0 and float(np.max(lons)) < 160.0:
                    continue
                xm, ym = proj.latlon_to_xy(lats, lons)
                px = (xm + half_lx) * inv_dx - 0.5
                py = (ny - 1.0) - ((ym + half_ly) * inv_dy - 0.5)
                if float(np.max(px)) < -50.0 or float(np.min(px)) > nx + 50.0 or float(np.max(py)) < -50.0 or float(np.min(py)) > ny + 50.0:
                    continue
                if len(lons) > 1 and float(np.max(np.abs(np.diff(lons)))) > 120.0:
                    continue
                draw.polygon(list(zip(px.tolist(), py.tolist())), fill=1 if r_idx == 0 else 0)
    return np.asarray(img, dtype=np.float32)[::-1, :].copy()


def compute_topo_radiation_fields(
    h_topo: np.ndarray,
    land_mask: np.ndarray,
    lon_2d: np.ndarray,
    proj: LambertConformalProjection,
    dx: float,
    dy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Earth-relative (slope_x=dh/dE, slope_y=dh/dN) and 8-dir Dozier-Frew sky_view [0.55..1.0]."""
    h = h_topo.astype(np.float64)
    water = land_mask <= 0.01
    dh_dy_g, dh_dx_g = np.gradient(h, float(dy), float(dx))

    # Exact LCC grid -> Earth-relative (East, North) gradient rotation
    dlon = ((np.deg2rad(lon_2d.astype(np.float64)) - proj.lon0 + np.pi) % (2.0 * np.pi)) - np.pi
    theta = proj.cone_n * dlon
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    slope_x = np.clip(dh_dx_g * cos_t + dh_dy_g * sin_t, -0.8, 0.8)
    slope_y = np.clip(-dh_dx_g * sin_t + dh_dy_g * cos_t, -0.8, 0.8)
    slope_x = np.where(water, 0.0, slope_x).astype(np.float32)
    slope_y = np.where(water, 0.0, slope_y).astype(np.float32)

    # Dozier & Frew (1990) 8-azimuth horizon sky-view factor: mean_8(1 / (1 + max_tan_h^2))
    ny, nx = h.shape
    dirs = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
    radii = (1, 2, 3, 5, 8, 12)
    sv_acc = np.zeros((ny, nx), dtype=np.float64)
    for dj, di in dirs:
        step_m = float(np.hypot(di * dx, dj * dy))
        max_tan = np.zeros((ny, nx), dtype=np.float64)
        for r in radii:
            sj, si = dj * r, di * r
            j_src0, j_src1 = max(0, sj), min(ny, ny + sj)
            i_src0, i_src1 = max(0, si), min(nx, nx + si)
            j_dst0, j_dst1 = max(0, -sj), min(ny, ny - sj)
            i_dst0, i_dst1 = max(0, -si), min(nx, nx - si)
            if j_dst1 <= j_dst0 or i_dst1 <= i_dst0:
                continue
            dh = h[j_src0:j_src1, i_src0:i_src1] - h[j_dst0:j_dst1, i_dst0:i_dst1]
            tan_h = np.maximum(0.0, dh / (step_m * float(r)))
            max_tan[j_dst0:j_dst1, i_dst0:i_dst1] = np.maximum(max_tan[j_dst0:j_dst1, i_dst0:i_dst1], tan_h)
        sv_acc += 1.0 / (1.0 + max_tan * max_tan)
    sky_view = np.where(water, 1.0, np.clip(sv_acc / 8.0, 0.55, 1.0)).astype(np.float32)
    return slope_x, slope_y, sky_view


def _dilate_land_into_water(arr: np.ndarray, valid_mask: np.ndarray, passes: int = 3) -> np.ndarray:
    """Fast low-RAM 4-neighbor nearest-land dilation so coastal bilinear sampling never pulls ocean z0."""
    out = np.where(valid_mask, arr, np.nan).astype(np.float32)
    for _ in range(passes):
        miss = ~np.isfinite(out)
        if not np.any(miss):
            break
        acc = np.zeros_like(out, dtype=np.float32)
        cnt = np.zeros_like(out, dtype=np.uint8)
        for src_sl, dst_sl in (
            ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
            ((slice(1, None), slice(None)),  (slice(None, -1), slice(None))),
            ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
            ((slice(None), slice(1, None)),  (slice(None), slice(None, -1))),
        ):
            nb = out[src_sl]
            ok = np.isfinite(nb)
            acc[dst_sl] += np.where(ok, nb, 0.0)
            cnt[dst_sl] += ok.astype(np.uint8)
        fill = miss & (cnt > 0)
        out[fill] = acc[fill] / cnt[fill].astype(np.float32)
    return out


def _fetch_gfs_modis_landcover_npz(npz_path: Path, timeout: int = 20) -> dict[str, np.ndarray] | None:
    """Fetch MODIS/IGBP VGTYP, VEG, SFCR via .idx byte-range from NOAA AWS S3 (~1.5 MB, ~2 s)."""
    try:
        import cfgrib  # type: ignore
    except ImportError:
        return None

    now = datetime.now(timezone.utc)
    base_hr = (now.hour // 6) * 6
    anchor = now.replace(hour=base_hr, minute=0, second=0, microsecond=0)
    idx_text = None
    grib_url = None
    for back_h in (6, 12, 18, 24, 30):
        cyc = anchor - timedelta(hours=back_h)
        ymd, hh = cyc.strftime("%Y%m%d"), f"{cyc.hour:02d}"
        url = f"{GFS_AWS_BASE}/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f000"
        try:
            with urlopen(url + ".idx", timeout=timeout) as resp:
                idx_text = resp.read().decode("utf-8", errors="ignore")
            grib_url = url
            break
        except Exception:
            continue
    if not idx_text or not grib_url:
        return None

    # Parse byte ranges for VGTYP:surface, SFCR:surface, VEG:surface
    entries: list[tuple[int, str]] = []
    for line in idx_text.splitlines():
        parts = line.split(":")
        if len(parts) >= 5:
            try:
                entries.append((int(parts[1]), f":{parts[3]}:{parts[4]}:"))
            except ValueError:
                pass
    wanted = {":VGTYP:surface:": "vgtyp", ":SFCR:surface:": "sfcr", ":VEG:surface:": "veg"}
    ranges: list[tuple[str, int, int | None]] = []
    for i, (start_b, key) in enumerate(entries):
        if key in wanted:
            end_b = entries[i + 1][0] - 1 if i + 1 < len(entries) else None
            ranges.append((wanted[key], start_b, end_b))
    if not ranges:
        return None

    fields: dict[str, np.ndarray] = {}
    lat_g, lon_g = None, None
    tmp_grib = npz_path.with_suffix(".grib2.tmp")
    try:
        for tag, sb, eb in ranges:
            rng = f"bytes={sb}-{eb}" if eb is not None else f"bytes={sb}-"
            req = Request(grib_url, headers={"Range": rng})
            with urlopen(req, timeout=timeout) as resp:
                tmp_grib.write_bytes(resp.read())
            for ds in cfgrib.open_datasets(str(tmp_grib), backend_kwargs={"indexpath": ""}):
                if lat_g is None and "latitude" in ds.coords:
                    lat_g = np.asarray(ds.coords["latitude"].values, dtype=np.float64)
                    lon_g = np.asarray(ds.coords["longitude"].values, dtype=np.float64)
                for vname in ds.data_vars:
                    arr = np.asarray(ds[vname].values, dtype=np.float32)
                    if arr.ndim == 2:
                        fields[tag] = arr
                        break
                ds.close()
    except Exception:
        return None
    finally:
        tmp_grib.unlink(missing_ok=True)
        for idx_p in npz_path.parent.glob("*.idx"):
            idx_p.unlink(missing_ok=True)

    if lat_g is None or lon_g is None or not fields:
        return None

    # Normalize to ascending lat [-90..90] and lon [-180..180), then crop to North America [12..72, -165..-30]
    flip_y = bool(lat_g[0] > lat_g[-1])
    if flip_y:
        lat_g = lat_g[::-1]
    lon_w = ((lon_g + 180.0) % 360.0) - 180.0
    order_x = np.argsort(lon_w)
    lon_w = lon_w[order_x]
    jm = (lat_g >= 12.0) & (lat_g <= 72.0)
    im = (lon_w >= -165.0) & (lon_w <= -30.0)
    lat_na = lat_g[jm].astype(np.float32)
    lon_na = lon_w[im].astype(np.float32)

    def _sub(arr: np.ndarray) -> np.ndarray:
        a = arr[::-1, :] if flip_y else arr
        return a[:, order_x][np.ix_(jm, im)].astype(np.float32)

    vgtyp = _sub(fields["vgtyp"]) if "vgtyp" in fields else None
    sfcr = _sub(fields["sfcr"]) if "sfcr" in fields else (_sub(fields["sr"]) if "sr" in fields else None)
    veg = _sub(fields["veg"]) if "veg" in fields else None

    ny_s, nx_s = len(lat_na), len(lon_na)
    z0_lut = np.full((ny_s, nx_s), np.nan, dtype=np.float32)
    soil_a = np.full((ny_s, nx_s), np.nan, dtype=np.float32)
    emiss  = np.full((ny_s, nx_s), np.nan, dtype=np.float32)
    albedo = np.full((ny_s, nx_s), np.nan, dtype=np.float32)

    if vgtyp is not None:
        vt = np.rint(np.nan_to_num(vgtyp, nan=0.0)).astype(np.int32)
        for cid, (z0_c, s_c, e_c, a_c) in _IGBP_LUT.items():
            m = vt == cid
            if np.any(m):
                z0_lut[m] = z0_c
                soil_a[m] = s_c
                emiss[m]  = e_c
                albedo[m] = a_c

    land_ok = np.isfinite(z0_lut)
    if sfcr is not None:
        sfcr_ok = np.isfinite(sfcr) & (sfcr >= 0.008) & (land_ok if np.any(land_ok) else (sfcr >= 0.015))
        z0_veg = np.where(sfcr_ok, np.clip(sfcr, 0.015, 2.2), z0_lut).astype(np.float32)
        land_ok = land_ok | sfcr_ok
    else:
        z0_veg = z0_lut

    if not np.any(land_ok):
        return None

    if veg is not None:
        vf = np.clip(np.nan_to_num(veg, nan=50.0) * 0.01, 0.0, 1.0).astype(np.float32)
        soil_a = np.where(np.isfinite(soil_a), np.clip(soil_a + 0.08 * (vf - 0.5), 0.08, 0.85), soil_a)

    # Dilate land values into coastal ocean pixels before saving so bilinear interp on 2 km coastlines stays pure land
    z0_veg = np.nan_to_num(_dilate_land_into_water(z0_veg, np.isfinite(z0_veg)), nan=0.22).astype(np.float32)
    soil_a = np.nan_to_num(_dilate_land_into_water(soil_a, np.isfinite(soil_a)), nan=0.40).astype(np.float32)
    emiss  = np.nan_to_num(_dilate_land_into_water(emiss,  np.isfinite(emiss)),  nan=0.962).astype(np.float32)
    albedo = np.nan_to_num(_dilate_land_into_water(albedo, np.isfinite(albedo)), nan=0.19).astype(np.float32)

    np.savez_compressed(
        str(npz_path),
        lat=lat_na, lon=lon_na, z0_veg=z0_veg, soil_avail=soil_a, emiss=emiss, albedo=albedo,
    )
    print(f"[static_geo] Cached NOAA GFS MODIS/IGBP land cover ({ny_s}x{nx_s}) -> {npz_path}", flush=True)
    return {"lat": lat_na, "lon": lon_na, "z0_veg": z0_veg, "soil_avail": soil_a, "emiss": emiss, "albedo": albedo}


def _read_local_geotiff_crop(
    tif_path: Path,
    lat_bounds: tuple[float, float] = (10.0, 78.0),
    lon_bounds: tuple[float, float] = (-175.0, -35.0),
    decimate: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a North America crop from a local EarthEnv 30-arcsec global GeoTIFF (rasterio/tifffile/PIL)."""
    lat_min, lat_max = float(lat_bounds[0]), float(lat_bounds[1])
    lon_min, lon_max = float(lon_bounds[0]), float(lon_bounds[1])
    dec = max(1, int(decimate))

    # Default EarthEnv georeferencing: 30 arcsec (1/120 deg), UL=(-180, 90), 43200x17520
    x_ul, y_ul = -180.0, 90.0
    dx_deg, dy_deg = 1.0 / 120.0, 1.0 / 120.0
    sub = None

    try:
        import rasterio
        from rasterio.windows import Window
        with rasterio.open(str(tif_path)) as src:
            tr = src.transform
            x_ul, y_ul = float(tr.c), float(tr.f)
            dx_deg, dy_deg = abs(float(tr.a)), abs(float(tr.e))
            w_img, h_img = src.width, src.height
            i0 = max(0, min(w_img - 1, int(round((lon_min - x_ul) / dx_deg))))
            i1 = max(i0 + 1, min(w_img, int(round((lon_max - x_ul) / dx_deg))))
            j0 = max(0, min(h_img - 1, int(round((y_ul - lat_max) / dy_deg))))
            j1 = max(j0 + 1, min(h_img, int(round((y_ul - lat_min) / dy_deg))))
            sub = src.read(1, window=Window(i0, j0, i1 - i0, j1 - j0))[::dec, ::dec]
    except Exception:
        pass

    if sub is None:
        try:
            import tifffile
            with tifffile.TiffFile(str(tif_path)) as tf:
                page = tf.pages[0]
                if 33550 in page.tags and 33922 in page.tags:
                    sc = page.tags[33550].value
                    tp = page.tags[33922].value
                    dx_deg, dy_deg = abs(float(sc[0])), abs(float(sc[1]))
                    x_ul, y_ul = float(tp[3]), float(tp[4])
                h_img, w_img = page.shape[:2]
                i0 = max(0, min(w_img - 1, int(round((lon_min - x_ul) / dx_deg))))
                i1 = max(i0 + 1, min(w_img, int(round((lon_max - x_ul) / dx_deg))))
                j0 = max(0, min(h_img - 1, int(round((y_ul - lat_max) / dy_deg))))
                j1 = max(j0 + 1, min(h_img, int(round((y_ul - lat_min) / dy_deg))))
                sub = page.asarray()[j0:j1:dec, i0:i1:dec]
        except Exception:
            pass

    if sub is None and Image is not None:
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(str(tif_path)) as im:
            tags = getattr(im, "tag_v2", {})
            if 33550 in tags and 33922 in tags:
                sc = tags[33550]
                tp = tags[33922]
                dx_deg, dy_deg = abs(float(sc[0])), abs(float(sc[1]))
                x_ul, y_ul = float(tp[3]), float(tp[4])
            w_img, h_img = im.size
            i0 = max(0, min(w_img - 1, int(round((lon_min - x_ul) / dx_deg))))
            i1 = max(i0 + 1, min(w_img, int(round((lon_max - x_ul) / dx_deg))))
            j0 = max(0, min(h_img - 1, int(round((y_ul - lat_max) / dy_deg))))
            j1 = max(j0 + 1, min(h_img, int(round((y_ul - lat_min) / dy_deg))))
            crop = im.crop((i0, j0, i1, j1))
            sub = np.asarray(crop, dtype=np.uint8)[::dec, ::dec]

    if sub is None:
        raise RuntimeError(f"Unable to read GeoTIFF {tif_path} (need rasterio, tifffile, or Pillow)")

    # Pixel-center coordinates, flipped South-to-North (ascending latitude)
    lon_1d = (x_ul + (np.arange(i0, i1, dec, dtype=np.float64) + 0.5) * dx_deg).astype(np.float32)
    lat_n2s = y_ul - (np.arange(j0, j1, dec, dtype=np.float64) + 0.5) * dy_deg
    lat_1d = lat_n2s[::-1].astype(np.float32)
    sub_s2n = np.asarray(sub, dtype=np.uint8)[::-1, :]
    return lat_1d, lon_1d, sub_s2n


def bake_earthenv_1km(
    earthenv_dir: str | Path,
    out_npz: str | Path,
    lat_bounds: tuple[float, float] = (10.0, 78.0),
    lon_bounds: tuple[float, float] = (-175.0, -35.0),
    decimate: int = 1,
) -> Path:
    """Bake local EarthEnv 1 km Consensus Land Cover GeoTIFFs (classes 1..11) into seasonal North America .npz.

    Stores exact 11-class mixtures for both summer (leaf-on, g=1) and winter (leaf-off/dormant, g=0)
    so runtime sampling with seasonal_greenness(lat, doy) is mathematically exact (zero approximation!)
    for any forecast date in any season!
    """
    src_dir = Path(earthenv_dir)
    dst_p = Path(out_npz)
    dst_p.parent.mkdir(parents=True, exist_ok=True)

    lat_1d = lon_1d = None
    w_tot = None
    acc: dict[str, np.ndarray] = {}
    dom_class = dom_max = None
    loaded = 0

    for cid, z0_s, z0_w, so_s, so_w, em_s, em_w, al_s, al_w, vg_s, vg_w in _EARTHENV_SEASONAL_CLASSES:
        cands = [
            src_dir / f"consensus_full_class_{cid}.tif",
            src_dir / f"Consensus_reduced_class_{cid}.tif",
            src_dir / f"consensus_full_class_{cid}.tiff",
        ]
        tif_p = next((p for p in cands if p.exists() and p.stat().st_size > 128), None)
        if tif_p is None:
            print(f"[static_geo] Note: class {cid} GeoTIFF missing in {src_dir}, skipping", flush=True)
            continue
        la, lo, pct_u8 = _read_local_geotiff_crop(tif_p, lat_bounds=lat_bounds, lon_bounds=lon_bounds, decimate=decimate)
        frac = np.clip(pct_u8, 0, 100).astype(np.float32) * np.float32(0.01)
        if w_tot is None:
            lat_1d, lon_1d = la, lo
            shp = frac.shape
            w_tot = np.zeros(shp, dtype=np.float32)
            for k in ("lz0_s", "lz0_w", "so_s", "so_w", "em_s", "em_w", "al_s", "al_w", "vg_s", "vg_w"):
                acc[k] = np.zeros(shp, dtype=np.float32)
            dom_class = np.zeros(shp, dtype=np.uint8)
            dom_max = np.zeros(shp, dtype=np.uint8)
        w_tot += frac
        acc["lz0_s"] += frac * np.float32(np.log(max(1.0e-3, z0_s)))
        acc["lz0_w"] += frac * np.float32(np.log(max(1.0e-3, z0_w)))
        acc["so_s"]  += frac * np.float32(so_s)
        acc["so_w"]  += frac * np.float32(so_w)
        acc["em_s"]  += frac * np.float32(em_s)
        acc["em_w"]  += frac * np.float32(em_w)
        acc["al_s"]  += frac * np.float32(al_s)
        acc["al_w"]  += frac * np.float32(al_w)
        acc["vg_s"]  += frac * np.float32(vg_s)
        acc["vg_w"]  += frac * np.float32(vg_w)
        better = pct_u8 > dom_max
        dom_max = np.where(better, pct_u8, dom_max)
        dom_class = np.where(better, np.uint8(cid), dom_class)
        loaded += 1
        print(f"[static_geo] Loaded EarthEnv class {cid:2d} ({tif_p.name}, shape={frac.shape})", flush=True)

    if loaded < 6 or w_tot is None or lat_1d is None or lon_1d is None:
        raise FileNotFoundError(
            f"Found only {loaded} EarthEnv class GeoTIFFs in {src_dir}; need at least 6 of consensus_full_class_{{1..11}}.tif"
        )

    has_land = w_tot > 0.05
    inv_w = np.where(has_land, 1.0 / np.maximum(0.05, w_tot), 0.0).astype(np.float32)
    del w_tot, dom_max

    def _finish(key: str, default_val: float, is_log: bool = False) -> np.ndarray:
        raw = np.where(has_land, acc.pop(key) * inv_w, np.nan).astype(np.float32)
        if is_log:
            raw = np.exp(raw).astype(np.float32)
        return np.nan_to_num(_dilate_land_into_water(raw, has_land, passes=2), nan=default_val).astype(np.float32)

    def _q_z0(a: np.ndarray) -> np.ndarray:
        # ln(z0) in [-6.0, 0.5] -> z0 in [0.00248, 1.649 m]
        return np.clip(np.rint((np.log(np.clip(a, 0.0025, 1.648)) + 6.0) * (255.0 / 6.5)), 0, 255).astype(np.uint8)

    def _q_unit(a: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(np.clip(a, 0.0, 1.0) * 250.0), 0, 250).astype(np.uint8)

    def _q_em(a: np.ndarray) -> np.ndarray:
        return np.clip(np.rint((np.clip(a, 0.90, 1.00) - 0.90) * 2500.0), 0, 250).astype(np.uint8)

    z0_sum_u8 = _q_z0(_finish("lz0_s", 0.25, is_log=True))
    z0_win_u8 = _q_z0(_finish("lz0_w", 0.12, is_log=True))
    soil_sum_u8 = _q_unit(_finish("so_s", 0.45))
    soil_win_u8 = _q_unit(_finish("so_w", 0.28))
    emiss_sum_u8 = _q_em(_finish("em_s", 0.965))
    emiss_win_u8 = _q_em(_finish("em_w", 0.950))
    alb_sum_u8 = _q_unit(_finish("al_s", 0.17))
    alb_win_u8 = _q_unit(_finish("al_w", 0.21))
    veg_sum_u8 = _q_unit(_finish("vg_s", 0.65))
    veg_win_u8 = _q_unit(_finish("vg_w", 0.25))

    np.savez_compressed(
        str(dst_p),
        lat=lat_1d,
        lon=lon_1d,
        z0_sum_u8=z0_sum_u8,
        z0_win_u8=z0_win_u8,
        soil_sum_u8=soil_sum_u8,
        soil_win_u8=soil_win_u8,
        emiss_sum_u8=emiss_sum_u8,
        emiss_win_u8=emiss_win_u8,
        alb_sum_u8=alb_sum_u8,
        alb_win_u8=alb_win_u8,
        veg_sum_u8=veg_sum_u8,
        veg_win_u8=veg_win_u8,
        dom_class_u8=dom_class,
        source=np.array("EarthEnv_1km_Consensus_Seasonal_v4"),
    )
    mb = dst_p.stat().st_size / (1024.0 * 1024.0)
    print(f"[static_geo] Baked seasonal EarthEnv 1 km NA land cover ({len(lat_1d)}x{len(lon_1d)}, {loaded} classes) -> {dst_p} ({mb:.1f} MB)", flush=True)
    return dst_p


def _decode_landcover_npz(p: Path) -> dict[str, Any]:
    """Decode seasonal v2, legacy uint8 v1, or float32 land-cover .npz cleanly (lazy u8 decode on 2 km crop!)."""
    d = np.load(str(p))
    if "z0_sum_u8" in d:
        src_s = str(d["source"].item()) if ("source" in d and np.ndim(d["source"]) == 0) else ""
        return {
            "mode": "seasonal_u8",
            "source": src_s,
            "lat": d["lat"], "lon": d["lon"],
            "z0_sum_u8": d["z0_sum_u8"], "z0_win_u8": d["z0_win_u8"],
            "soil_sum_u8": d["soil_sum_u8"], "soil_win_u8": d["soil_win_u8"],
            "emiss_sum_u8": d["emiss_sum_u8"], "emiss_win_u8": d["emiss_win_u8"],
            "alb_sum_u8": d["alb_sum_u8"], "alb_win_u8": d["alb_win_u8"],
            "veg_sum_u8": d["veg_sum_u8"], "veg_win_u8": d["veg_win_u8"],
            "dom_class_u8": d["dom_class_u8"],
        }
    if "z0_log_u8" in d:
        z0_veg = np.exp(d["z0_log_u8"].astype(np.float32) * np.float32(6.0 / 255.0) - np.float32(5.0)).astype(np.float32)
        soil_a = (d["soil_u8"].astype(np.float32) / np.float32(250.0)).astype(np.float32)
        emiss = (np.float32(0.90) + d["emiss_u8"].astype(np.float32) / np.float32(2500.0)).astype(np.float32)
        albedo = (d["albedo_u8"].astype(np.float32) / np.float32(250.0)).astype(np.float32)
        return {"mode": "static", "lat": d["lat"], "lon": d["lon"], "z0_veg": z0_veg, "soil_avail": soil_a, "emiss": emiss, "albedo": albedo}
    return {"mode": "static", **{k: d[k] for k in ("lat", "lon", "z0_veg", "soil_avail", "emiss", "albedo")}}


def _load_or_build_na_landcover(cache_dir: Path, timeout: int = 20) -> dict[str, np.ndarray] | None:
    """Load North America satellite land cover LUT: prefers EarthEnv 1 km -> GFS MODIS -> AWS S3 fetch."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    repo_sg = Path(__file__).resolve().parent.parent / "static_geo"
    candidates = (
        cache_dir / "na_landcover_1km.npz",
        repo_sg / "na_landcover_1km.npz",
        cache_dir / "na_landcover_gfs_modis.npz",
        repo_sg / "na_landcover_gfs_modis.npz",
    )
    for p in candidates:
        if p.exists() and p.stat().st_size > 1024:
            print(f"[static_geo] Using satellite land cover LUT: {p}", flush=True)
            return _decode_landcover_npz(p)
    return _fetch_gfs_modis_landcover_npz(cache_dir / "na_landcover_gfs_modis.npz", timeout=timeout)


def _sample_reg_2d(lat_1d: np.ndarray, lon_1d: np.ndarray, vals: np.ndarray, dst_lat: np.ndarray, dst_lon: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy bilinear sampling from regular 1D (lat_1d, lon_1d) onto 2D (dst_lat, dst_lon)."""
    q_lat = np.clip(dst_lat.astype(np.float64), float(lat_1d[0]), float(lat_1d[-1]))
    q_lon = np.clip(dst_lon.astype(np.float64), float(lon_1d[0]), float(lon_1d[-1]))
    dlat = (float(lat_1d[-1]) - float(lat_1d[0])) / max(1, len(lat_1d) - 1)
    dlon = (float(lon_1d[-1]) - float(lon_1d[0])) / max(1, len(lon_1d) - 1)
    fy = np.clip((q_lat - float(lat_1d[0])) / dlat, 0.0, len(lat_1d) - 1.000001)
    fx = np.clip((q_lon - float(lon_1d[0])) / dlon, 0.0, len(lon_1d) - 1.000001)
    j0, i0 = fy.astype(np.int32), fx.astype(np.int32)
    wy, wx = (fy - j0).astype(np.float32), (fx - i0).astype(np.float32)
    return (
        (1.0 - wy) * ((1.0 - wx) * vals[j0, i0] + wx * vals[j0, i0 + 1])
        + wy * ((1.0 - wx) * vals[j0 + 1, i0] + wx * vals[j0 + 1, i0 + 1])
    ).astype(np.float32)


def _sample_reg_2d_nn(lat_1d: np.ndarray, lon_1d: np.ndarray, vals: np.ndarray, dst_lat: np.ndarray, dst_lon: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy nearest-neighbor sampling for integer class maps from regular 1D (lat_1d, lon_1d)."""
    q_lat = np.clip(dst_lat.astype(np.float64), float(lat_1d[0]), float(lat_1d[-1]))
    q_lon = np.clip(dst_lon.astype(np.float64), float(lon_1d[0]), float(lon_1d[-1]))
    dlat = (float(lat_1d[-1]) - float(lat_1d[0])) / max(1, len(lat_1d) - 1)
    dlon = (float(lon_1d[-1]) - float(lon_1d[0])) / max(1, len(lon_1d) - 1)
    j_nn = np.clip(np.rint((q_lat - float(lat_1d[0])) / dlat).astype(np.int32), 0, len(lat_1d) - 1)
    i_nn = np.clip(np.rint((q_lon - float(lon_1d[0])) / dlon).astype(np.int32), 0, len(lon_1d) - 1)
    return vals[j_nn, i_nn]


def _boundary_connected_water_mask(water: np.ndarray) -> np.ndarray:
    """Identify all 4-connected water components touching the domain boundary (ocean water).

    Uses scipy.ndimage.label when installed (C-speed on 3200x2560 grids), with an exact
    pure-Python 4-connected BFS fallback when scipy is absent.
    """
    w = np.asarray(water, dtype=bool)
    ny, nx = w.shape
    if ny == 0 or nx == 0 or not np.any(w):
        return np.zeros_like(w, dtype=bool)

    if _ndimage_label is not None:
        labels, n_comp = _ndimage_label(w)
        if n_comp == 0:
            return np.zeros_like(w, dtype=bool)
        is_border = np.zeros(int(n_comp) + 1, dtype=bool)
        is_border[labels[0, :]] = True
        is_border[labels[-1, :]] = True
        is_border[labels[:, 0]] = True
        is_border[labels[:, -1]] = True
        is_border[0] = False
        return is_border[labels]

    # Exact 4-connected BFS fallback from all water cells on the outer border
    ocean = np.zeros((ny, nx), dtype=bool)
    w_list = w.tolist()
    visited = ocean.tolist()
    q: deque[tuple[int, int]] = deque()
    for i in range(nx):
        if w_list[0][i] and not visited[0][i]:
            visited[0][i] = True
            q.append((0, i))
        if ny > 1 and w_list[ny - 1][i] and not visited[ny - 1][i]:
            visited[ny - 1][i] = True
            q.append((ny - 1, i))
    for j in range(1, ny - 1):
        if w_list[j][0] and not visited[j][0]:
            visited[j][0] = True
            q.append((j, 0))
        if nx > 1 and w_list[j][nx - 1] and not visited[j][nx - 1]:
            visited[j][nx - 1] = True
            q.append((j, nx - 1))
    while q:
        cj, ci = q.popleft()
        if cj > 0 and w_list[cj - 1][ci] and not visited[cj - 1][ci]:
            visited[cj - 1][ci] = True
            q.append((cj - 1, ci))
        if cj + 1 < ny and w_list[cj + 1][ci] and not visited[cj + 1][ci]:
            visited[cj + 1][ci] = True
            q.append((cj + 1, ci))
        if ci > 0 and w_list[cj][ci - 1] and not visited[cj][ci - 1]:
            visited[cj][ci - 1] = True
            q.append((cj, ci - 1))
        if ci + 1 < nx and w_list[cj][ci + 1] and not visited[cj][ci + 1]:
            visited[cj][ci + 1] = True
            q.append((cj, ci + 1))
    return np.asarray(visited, dtype=bool)


def estimate_grid_dx_km(lat: np.ndarray | None, lon: np.ndarray | None, default_dx_km: float = 2.0) -> float:
    """Estimate physical grid cell spacing [km] from 2D (lat, lon) arrays (defaults to 2.0 km)."""
    if lat is None or lon is None:
        return float(default_dx_km)
    la = np.asarray(lat, dtype=np.float64)
    lo = np.asarray(lon, dtype=np.float64)
    if la.ndim != 2 or lo.ndim != 2 or la.shape != lo.shape or min(la.shape) < 2:
        return float(default_dx_km)
    jc, ic = la.shape[0] // 2, la.shape[1] // 2
    j1 = min(la.shape[0] - 1, jc + 1)
    i1 = min(lo.shape[1] - 1, ic + 1)
    cos_lat = max(0.15, float(np.cos(np.deg2rad(float(la[jc, ic])))))
    dy_km = 111.195 * math.hypot(float(la[j1, ic] - la[jc, ic]), float((lo[j1, ic] - lo[jc, ic]) * cos_lat))
    dx_km = 111.195 * math.hypot(float(la[jc, i1] - la[jc, ic]), float((lo[jc, i1] - lo[jc, ic]) * cos_lat))
    vals = [v for v in (dx_km, dy_km) if np.isfinite(v) and v > 0.05]
    return float(0.5 * sum(vals) / len(vals)) if len(vals) == 2 else (float(vals[0]) if vals else float(default_dx_km))


def exact_edt_2d(
    seed_mask: np.ndarray,
    *,
    return_indices: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2D Euclidean Distance Transform in grid cells (uses SciPy C fast-path or pure-NumPy FH12)."""
    m = np.asarray(seed_mask, dtype=bool)
    ny, nx = m.shape
    if not np.any(m):
        inf_d = np.full((ny, nx), 1.0e9, dtype=np.float32)
        if not return_indices:
            return inf_d
        jj, ii = np.meshgrid(np.arange(ny, dtype=np.int32), np.arange(nx, dtype=np.int32), indexing="ij")
        return inf_d, jj, ii
    if np.all(m):
        z_d = np.zeros((ny, nx), dtype=np.float32)
        if not return_indices:
            return z_d
        jj, ii = np.meshgrid(np.arange(ny, dtype=np.int32), np.arange(nx, dtype=np.int32), indexing="ij")
        return z_d, jj, ii
    try:
        from scipy.ndimage import distance_transform_edt as _scipy_edt  # type: ignore
        if return_indices:
            d, inds = _scipy_edt(~m, return_distances=True, return_indices=True)
            return d.astype(np.float32), inds[0].astype(np.int32), inds[1].astype(np.int32)
        return _scipy_edt(~m, return_distances=True).astype(np.float32)
    except Exception:
        pass

    # Pure-NumPy exact 2D separable Felzenszwalb & Huttenlocher (2012) lower-envelope transform
    inf = 1.0e12
    f1d = np.where(m, 0.0, inf)
    d_col = np.empty((ny, nx), dtype=np.float64)
    ny_idx = np.empty((ny, nx), dtype=np.int32)
    y_idx = np.arange(ny, dtype=np.float64)[:, None]
    best_d = f1d.copy()
    best_y = np.broadcast_to(np.arange(ny, dtype=np.int32)[:, None], (ny, nx)).copy()
    for y in range(1, ny):
        cand = best_d[y - 1] + 2.0 * (y - best_y[y - 1]) - 1.0
        upd = cand < best_d[y]
        best_d[y] = np.where(upd, cand, best_d[y])
        best_y[y] = np.where(upd, best_y[y - 1], best_y[y])
    for y in range(ny - 2, -1, -1):
        cand = (y - best_y[y + 1].astype(np.float64)) ** 2 + f1d[best_y[y + 1], np.arange(nx)]
        upd = cand < best_d[y]
        best_d[y] = np.where(upd, cand, best_d[y])
        best_y[y] = np.where(upd, best_y[y + 1], best_y[y])
    d_col[:] = (y_idx - best_y.astype(np.float64)) ** 2 + f1d[best_y, np.arange(nx)[None, :]]
    ny_idx[:] = best_y

    best_d2 = d_col.copy()
    best_x = np.broadcast_to(np.arange(nx, dtype=np.int32)[None, :], (ny, nx)).copy()
    rows = np.arange(ny)
    for x in range(1, nx):
        cand = (x - best_x[:, x - 1].astype(np.float64)) ** 2 + d_col[rows, best_x[:, x - 1]]
        upd = cand < best_d2[:, x]
        best_d2[:, x] = np.where(upd, cand, best_d2[:, x])
        best_x[:, x] = np.where(upd, best_x[:, x - 1], best_x[:, x])
    for x in range(nx - 2, -1, -1):
        cand = (x - best_x[:, x + 1].astype(np.float64)) ** 2 + d_col[rows, best_x[:, x + 1]]
        upd = cand < best_d2[:, x]
        best_d2[:, x] = np.where(upd, cand, best_d2[:, x])
        best_x[:, x] = np.where(upd, best_x[:, x + 1], best_x[:, x])
    dist = np.sqrt(np.maximum(0.0, best_d2)).astype(np.float32)
    if not return_indices:
        return dist
    src_y = ny_idx[rows[:, None], best_x]
    return dist, src_y.astype(np.int32), best_x.astype(np.int32)


def build_marine_water_mask(
    land_mask: np.ndarray,
    h_topo_m: np.ndarray | None = None,
    *,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    dx_km: float | None = None,
    max_coastal_dist_km: float = 15.0,
    bridge_km: float = 4.0,
    max_estuary_elev_m: float = 15.0,
) -> np.ndarray:
    """Identify ocean & sea-level tidal estuary water pixels eligible for global ocean SST (OSTIA/MUR/RIOPS).

    1. Bridges narrow (`<= bridge_km`, e.g. 1-2 cells at 2 km: Golden Gate, Bolivar Roads, Outer Banks)
       sea-level (`h_topo <= max_estuary_elev_m`) coastal inlets before 8-connected boundary flood-fill
       so tidal bays (SF/San Pablo/Suisun Bay, Puget Sound, Galveston Bay, Laguna Madre, Pontchartrain,
       Pamlico/Albemarle Sound, Chesapeake, Delaware, Long Island Sound) stay connected to the ocean.
    2. Includes low-elevation (`h_topo <= max_estuary_elev_m`) coastal lagoons within `max_coastal_dist_km`
       (~15 km) of boundary-connected marine water.
    3. When `h_topo_m` is supplied, seeds boundary flood-fill only from sea-level (`h_topo <= max_estuary_elev_m`)
       border water cells so elevated lakes touching a regional subdomain border (e.g. Lake Superior at 183 m)
       are never misclassified as ocean, and excludes 100% of continental inland lakes & reservoirs
       (including -72 m Salton Sea across mountains, 4 m Lake Okeechobee 73 km inland, Mead, Tahoe,
       Powell, Pyramid, Great Salt Lake, Yellowstone, Champlain, Texoma, Winnipeg, and the 5 Great Lakes).
    """
    w = np.asarray(land_mask, dtype=np.float32) < 0.5
    ny, nx = w.shape
    if ny == 0 or nx == 0 or not np.any(w):
        return np.zeros_like(w, dtype=bool)

    eff_dx_km = float(dx_km) if (dx_km is not None and dx_km > 0.0) else estimate_grid_dx_km(lat, lon, default_dx_km=2.0)
    low_elev = (
        (np.asarray(h_topo_m, dtype=np.float32) <= float(max_estuary_elev_m))
        if h_topo_m is not None
        else np.ones((ny, nx), dtype=bool)
    )

    n_bridge = max(0, int(round(float(bridge_km) / max(0.25, eff_dx_km))))
    cur = w & low_elev if h_topo_m is not None else w.copy()
    for _ in range(n_bridge):
        p = np.pad(cur, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        dil = (
            p[1:-1, 1:-1]
            | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
        )
        cur = (w & low_elev) | (dil & low_elev)
    passable = cur

    # 8-connected flood-fill from sea-level outer boundary water/bridge cells
    seed_border = np.zeros((ny, nx), dtype=bool)
    seed_border[0, :] = True
    seed_border[-1, :] = True
    seed_border[:, 0] = True
    seed_border[:, -1] = True
    has_border_seed = bool(np.any(w & low_elev & seed_border))

    vis = np.zeros((ny, nx), dtype=bool)
    if has_border_seed:
        if _ndimage_label is not None:
            labels, n_comp = _ndimage_label(passable, structure=np.ones((3, 3), dtype=np.int32))
            if n_comp > 0:
                border_ids = np.unique(labels[w & low_elev & seed_border])
                is_ocean_id = np.zeros(int(n_comp) + 1, dtype=bool)
                is_ocean_id[border_ids] = True
                is_ocean_id[0] = False
                vis = is_ocean_id[labels]
        else:
            p_list = passable.tolist()
            vis_list = vis.tolist()
            q: deque[tuple[int, int]] = deque()
            sy, sx = np.where(w & low_elev & seed_border)
            for j0, i0 in zip(sy.tolist(), sx.tolist()):
                if not vis_list[j0][i0]:
                    vis_list[j0][i0] = True
                    q.append((j0, i0))
            while q:
                cj, ci = q.popleft()
                ja = cj - 1 if cj > 0 else 0
                jb = cj + 1 if cj + 1 < ny else ny - 1
                ia = ci - 1 if ci > 0 else 0
                ib = ci + 1 if ci + 1 < nx else nx - 1
                for nj in range(ja, jb + 1):
                    row_p = p_list[nj]
                    row_v = vis_list[nj]
                    for ni in range(ia, ib + 1):
                        if row_p[ni] and not row_v[ni]:
                            row_v[ni] = True
                            q.append((nj, ni))
            vis = np.asarray(vis_list, dtype=bool)

    marine_core = w & vis
    if not np.any(marine_core) or max_coastal_dist_km <= 0.0:
        return marine_core
    max_cells = float(max_coastal_dist_km) / max(0.25, eff_dx_km)
    if max_cells < 1.0:
        return marine_core
    dist_cells = exact_edt_2d(marine_core, return_indices=False)
    assert isinstance(dist_cells, np.ndarray)
    return w & (marine_core | ((dist_cells <= max_cells) & low_elev))


def build_glsea_great_lakes_mask(
    lat: np.ndarray,
    lon: np.ndarray,
    land_mask: np.ndarray,
    h_topo_m: np.ndarray | None = None,
    *,
    marine_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Identify the 5 Laurentian Great Lakes + Lake St. Clair water cells covered by 1.3 km NOAA GLSEA."""
    la = np.asarray(lat, dtype=np.float32)
    lo = np.asarray(lon, dtype=np.float32)
    w = np.asarray(land_mask, dtype=np.float32) < 0.5
    if marine_mask is None:
        marine_mask = build_marine_water_mask(land_mask, h_topo_m, lat=la, lon=lo)
    elev_ok = (np.asarray(h_topo_m, dtype=np.float32) <= 215.0) if h_topo_m is not None else np.ones_like(w, dtype=bool)
    gl_box = (la >= 41.2) & (la <= 49.2) & (lo >= -92.5) & (lo <= -75.8)
    return w & (~marine_mask) & gl_box & elev_ok


def estimate_lake_depth_2d(
    lat: np.ndarray,
    lon: np.ndarray,
    land_mask: np.ndarray,
    h_topo: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate physical 2D inland lake column depth [m] for W3.4 FLake-lite thermal column.

    Returns strictly 0.0 m on ALL land cells (land_mask >= 0.5) AND ALL ocean water components
    connected to the domain boundary (keeping fixed-SST ocean strictly untouched by FLake-lite),
    and realistic positive depth [2..250 m] on enclosed inland/Great Lakes water bodies using
    known North American lake basin depths combined with a smooth distance-from-shore profile.
    """
    _ = h_topo  # Kept for signature compatibility; ocean is identified topologically via boundary connectivity
    lat_f = np.asarray(lat, dtype=np.float32)
    lon_f = np.asarray(lon, dtype=np.float32)
    water = np.asarray(land_mask, dtype=np.float32) < 0.5
    depth = np.zeros_like(lat_f, dtype=np.float32)
    if not np.any(water):
        return depth

    # Zero lake_depth on ALL boundary-connected ocean water so FLake-lite runs ONLY on enclosed lakes
    ocean = _boundary_connected_water_mask(water)
    inland_lake = water & (~ocean)
    if not np.any(inland_lake):
        return depth

    # Iterative shoreline distance approximation on enclosed lakes (pure NumPy, ~12 grid cells inward)
    dist_cells = np.zeros_like(lat_f, dtype=np.float32)
    interior = inland_lake.copy()
    for step in range(1, 13):
        if not np.any(interior):
            break
        p = np.pad(interior, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        eroded = interior & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        ring = interior & (~eroded)
        dist_cells[ring] = float(step)
        interior = eroded
    dist_cells[interior] = 13.0
    shore_frac = np.clip(dist_cells / 10.0, 0.15, 1.0).astype(np.float32)

    # Known North American major inland lake characteristic max depths [m]
    basin_max = np.full_like(lat_f, 18.0, dtype=np.float32)
    # Lake Superior (~147 m mean, 406 m max -> capped 250 m for FLake-lite mixed layer)
    sup = inland_lake & (lat_f >= 46.3) & (lat_f <= 49.1) & (lon_f >= -92.3) & (lon_f <= -84.3)
    basin_max = np.where(sup, np.float32(180.0), basin_max)
    # Lake Michigan (~85 m mean)
    mic = inland_lake & (lat_f >= 41.5) & (lat_f <= 46.2) & (lon_f >= -88.2) & (lon_f <= -84.7)
    basin_max = np.where(mic, np.float32(110.0), basin_max)
    # Lake Huron & Georgian Bay (~59 m mean)
    hur = inland_lake & (lat_f >= 43.0) & (lat_f <= 46.4) & (lon_f >= -84.7) & (lon_f <= -79.7)
    basin_max = np.where(hur, np.float32(80.0), basin_max)
    # Lake Erie (~19 m mean, shallow!)
    eri = inland_lake & (lat_f >= 41.3) & (lat_f <= 43.0) & (lon_f >= -83.6) & (lon_f <= -78.8)
    basin_max = np.where(eri, np.float32(24.0), basin_max)
    # Lake Ontario (~86 m mean)
    ont = inland_lake & (lat_f >= 43.1) & (lat_f <= 44.3) & (lon_f >= -79.9) & (lon_f <= -76.0)
    basin_max = np.where(ont, np.float32(115.0), basin_max)
    # Lake Winnipeg (~12 m mean)
    wpg = inland_lake & (lat_f >= 50.3) & (lat_f <= 54.0) & (lon_f >= -99.5) & (lon_f <= -96.2)
    basin_max = np.where(wpg, np.float32(14.0), basin_max)
    # Great Slave & Great Bear Lakes (~70 m)
    boreal = inland_lake & (lat_f >= 60.5) & (lat_f <= 67.2) & (lon_f >= -125.5) & (lon_f <= -108.5)
    basin_max = np.where(boreal, np.float32(85.0), basin_max)
    # Lake Tahoe (~300 m mean -> capped 250 m), Lake Champlain (~122 m), Great Salt Lake (~5 m)
    tahoe = inland_lake & (lat_f >= 38.85) & (lat_f <= 39.35) & (lon_f >= -120.25) & (lon_f <= -119.85)
    basin_max = np.where(tahoe, np.float32(250.0), basin_max)
    champlain = inland_lake & (lat_f >= 43.5) & (lat_f <= 45.15) & (lon_f >= -73.55) & (lon_f <= -73.0)
    basin_max = np.where(champlain, np.float32(122.0), basin_max)
    gsl = inland_lake & (lat_f >= 40.55) & (lat_f <= 41.85) & (lon_f >= -113.2) & (lon_f <= -111.8)
    basin_max = np.where(gsl, np.float32(5.0), basin_max)

    raw_depth = np.clip(basin_max * (0.20 + 0.80 * shore_frac), 2.0, 250.0).astype(np.float32)
    depth = np.where(inland_lake, raw_depth, np.float32(0.0)).astype(np.float32)
    return depth


def classify_na_biome_surface_params(
    lat: np.ndarray,
    lon: np.ndarray,
    land_mask: np.ndarray,
    h_topo: np.ndarray,
    sigma_h: np.ndarray | None = None,
    urban_mask: np.ndarray | None = None,
    driver_albedo: np.ndarray | None = None,
    snow_swe: np.ndarray | None = None,
    cache_dir: str | Path | None = None,
    cycle_utc: datetime | None = None,
) -> dict[str, np.ndarray]:
    """Build smooth physical 2 km surface parameters (z0_land, albedo_land, emiss_land, soil_avail).

    Primary: Seasonal EarthEnv 1 km Consensus Land Cover (`na_landcover_1km.npz`, 11 fractional classes)
    with latitude-aware seasonal phenology g(lat, doy) + snow-burial smoothing on low vegetation.
    Secondary: NOAA AWS S3 GFS MODIS/IGBP (`na_landcover_gfs_modis.npz`).
    Fallback (ZERO lat/lon rectangles!): smooth continuous physical derivation from live GDPS Albedo_Sfc
    + snowpack canopy-masking + ETOPO alpine treeline + Natural Earth 10m urban polygons.
    """
    # v5.4.0: populate land-tile properties on ALL cells with fractional land_mask > 0.01;
    # open-water pixels (<= 0.01) stay untouched with ocean defaults.
    water = np.asarray(land_mask, dtype=np.float32) <= np.float32(0.01)
    cdir = Path(cache_dir) if cache_dir is not None else (Path(__file__).resolve().parent / ".static_geo")
    lc = _load_or_build_na_landcover(cdir)
    veg_frac = None
    earthenv_urban = None
    soil_avail_sum = None

    if lc is not None:
        if lc.get("mode") == "seasonal_u8":
            # Sample compact uint8 fields directly onto 2 km grid (low RAM!) and blend with g(lat, doy, soil_sum)
            la_lc, lo_lc = lc["lat"], lc["lon"]
            so_s = _sample_reg_2d(la_lc, lo_lc, lc["soil_sum_u8"], lat, lon) / np.float32(250.0)
            so_w = _sample_reg_2d(la_lc, lo_lc, lc["soil_win_u8"], lat, lon) / np.float32(250.0)
            soil_avail_sum = so_s

            # v5.4.2 (#338): Gate subtropical evergreen phenology (|lat| < 32 deg) by biome humidity
            # f_hum = clip((so_s - 0.45) / 0.15, 0, 1) so arid subtropical shrub/deserts stay winter-dormant.
            g = seasonal_greenness(lat, cycle_utc, soil_sum=so_s)

            src_lc = str(lc.get("source", ""))
            has_v542_alb_baked = src_lc.endswith("_v3") or src_lc.endswith("_v4")
            has_v543_z0_baked = src_lc.endswith("_v4")
            dom_nn: np.ndarray | None = None
            if (
                (not has_v542_alb_baked or not has_v543_z0_baked)
                and "dom_class_u8" in lc
                and lc["dom_class_u8"] is not None
            ):
                dom_nn = np.clip(
                    _sample_reg_2d_nn(la_lc, lo_lc, np.asarray(lc["dom_class_u8"]), lat, lon).astype(np.int32),
                    0,
                    len(_V542_WINTER_ALBEDO_DELTA_LUT) - 1,
                )

            lz0_s = _sample_reg_2d(la_lc, lo_lc, lc["z0_sum_u8"], lat, lon) * np.float32(6.5 / 255.0) - np.float32(6.0)
            lz0_w = _sample_reg_2d(la_lc, lo_lc, lc["z0_win_u8"], lat, lon) * np.float32(6.5 / 255.0) - np.float32(6.0)
            # v5.4.3 (#369 F2): Raise winter snow-free roughness ONLY on Grass=6 (0.025->0.055 m) & Crop=7 (0.030->0.060 m)
            # on pre-baked v2/v3 .npz files while keeping DOY=172 Summer Solstice z0_sum untouched!
            if (not has_v543_z0_baked) and dom_nn is not None:
                lz0_w = np.minimum(lz0_s, lz0_w + _V543_WINTER_LZ0_DELTA_LUT[dom_nn]).astype(np.float32)
            z0_veg = np.exp((np.float32(1.0) - g) * lz0_w + g * lz0_s).astype(np.float32)

            # v5.4.2 (#338): Revert so_w_mod -> so_w on Shrub/Grass/Barren (so_s <= 0.45 -> f_hum = 0),
            # while keeping moderated winter conductance on humid forests/wetlands (f_hum -> 1) and
            # preserving DOY=172 Summer Solstice (g -> 1 -> so_s).
            f_hum = np.clip((so_s - np.float32(0.45)) / np.float32(0.15), np.float32(0.0), np.float32(1.0)).astype(np.float32)
            so_w_eff = (so_w + np.float32(0.5) * f_hum * (so_s - so_w)).astype(np.float32)
            soil_a = ((np.float32(1.0) - g) * so_w_eff + g * so_s).astype(np.float32)

            em_s = np.float32(0.90) + _sample_reg_2d(la_lc, lo_lc, lc["emiss_sum_u8"], lat, lon) / np.float32(2500.0)
            em_w = np.float32(0.90) + _sample_reg_2d(la_lc, lo_lc, lc["emiss_win_u8"], lat, lon) / np.float32(2500.0)
            emiss = ((np.float32(1.0) - g) * em_w + g * em_s).astype(np.float32)

            al_s = _sample_reg_2d(la_lc, lo_lc, lc["alb_sum_u8"], lat, lon) / np.float32(250.0)
            al_w = _sample_reg_2d(la_lc, lo_lc, lc["alb_win_u8"], lat, lon) / np.float32(250.0)
            # v5.4.2 (#338): Apply biome-targeted winter albedo adjustment on pre-baked v2 .npz files
            # (ONLY Deciduous=3, Mixed=4, Grass=6, Crop=7; Shrub=5 & Barren=11 untouched, DOY=172 preserved).
            if (not has_v542_alb_baked) and dom_nn is not None:
                al_w = np.maximum(al_s, al_w + _V542_WINTER_ALBEDO_DELTA_LUT[dom_nn]).astype(np.float32)
            albedo = ((np.float32(1.0) - g) * al_w + g * al_s).astype(np.float32)

            vg_s = _sample_reg_2d(la_lc, lo_lc, lc["veg_sum_u8"], lat, lon) / np.float32(250.0)
            vg_w = _sample_reg_2d(la_lc, lo_lc, lc["veg_win_u8"], lat, lon) / np.float32(250.0)
            veg_frac = np.clip((np.float32(1.0) - g) * vg_w + g * vg_s, 0.0, 1.0).astype(np.float32)
            if "dom_class_u8" in lc and lc["dom_class_u8"] is not None:
                urb_cls9 = (np.asarray(lc["dom_class_u8"]) == 9).astype(np.float32)
                if np.any(urb_cls9 > 0.0):
                    earthenv_urban = np.clip(_sample_reg_2d(la_lc, lo_lc, urb_cls9, lat, lon), 0.0, 1.0).astype(np.float32)
            doy_i = cycle_utc.timetuple().tm_yday if cycle_utc is not None else 172
            print(f"[static_geo] Applied seasonal EarthEnv 1 km phenology (DOY={doy_i}, g_mean={float(np.mean(g[~water])):.2f})", flush=True)
        else:
            z0_veg = _sample_reg_2d(lc["lat"], lc["lon"], lc["z0_veg"], lat, lon)
            soil_a = _sample_reg_2d(lc["lat"], lc["lon"], lc["soil_avail"], lat, lon)
            emiss  = _sample_reg_2d(lc["lat"], lc["lon"], lc["emiss"], lat, lon)
            albedo = _sample_reg_2d(lc["lat"], lc["lon"], lc["albedo"], lat, lon)
        if snow_swe is not None:
            # Physical winter snow-burial smoothing on low vegetation (prairies/crops/tundra) while tall trees poke through!
            # v5.4.3 (#369 F3): Sync snowpack fractional cover swe / 40.0 with surface_column.hpp & pbl_tke.cpp.
            f_snow = np.clip(snow_swe.astype(np.float32) / np.float32(40.0), 0.0, 1.0)
            f_open = np.clip((0.35 - z0_veg) / 0.25, 0.0, 1.0)
            w_sn = f_snow * f_open
            z0_veg = np.exp((1.0 - w_sn) * np.log(np.maximum(0.005, z0_veg)) + w_sn * np.log(0.015)).astype(np.float32)
    else:
        # Smooth continuous physical fallback — STRICTLY ZERO lat/lon boxes or latitude hinges!
        # Alpine treeline taper strictly from ETOPO elevation (0 below 2200 m -> 1 above 3200 m)
        f_barren = np.clip((h_topo.astype(np.float32) - 2200.0) / 1000.0, 0.0, 1.0)

        if driver_albedo is not None:
            alb_d = np.clip(driver_albedo.astype(np.float32), 0.06, 0.85)
            f_snow = np.clip(snow_swe.astype(np.float32) / 20.0, 0.0, 1.0) if snow_swe is not None else np.zeros_like(alb_d)
            # Over snowpack: low albedo (~0.25) = dense forest canopy masking snow; high albedo (~0.70) = open prairie/tundra
            f_canopy_sn = np.clip((0.58 - alb_d) / 0.32, 0.0, 1.0)
            # Snow-free: dark albedo (~0.12) = forest; bright (~0.28) = arid/grassland
            f_canopy_sf = np.clip((0.26 - alb_d) / 0.14, 0.0, 1.0)
            f_canopy = ((1.0 - f_snow) * f_canopy_sf + f_snow * f_canopy_sn) * (1.0 - f_barren)
            f_arid = np.clip((alb_d - 0.22) / 0.10, 0.0, 1.0) * (1.0 - f_snow) * (1.0 - f_barren)
        else:
            f_canopy = np.full_like(lat, 0.35, dtype=np.float32) * (1.0 - f_barren)
            f_arid = np.zeros_like(lat, dtype=np.float32)

        # Log-smooth aerodynamic vegetation roughness [0.04 m barren/open -> 0.85 m dense canopy]
        z0_veg = np.exp(
            np.log(0.14) * (1.0 - f_canopy - f_barren)
            + np.log(0.85) * f_canopy
            + np.log(0.04) * f_barren
        ).astype(np.float32)
        z0_veg = np.where(f_arid > 0.0, z0_veg * (1.0 - 0.6 * f_arid), z0_veg).astype(np.float32)
        soil_a = np.clip(0.42 + 0.14 * f_canopy - 0.12 * f_barren - 0.30 * f_arid, 0.10, 0.65).astype(np.float32)
        emiss  = np.clip(0.960 + 0.015 * f_canopy - 0.025 * f_arid, 0.935, 0.980).astype(np.float32)
        albedo = np.clip(0.19 - 0.05 * f_canopy + 0.05 * f_barren + 0.09 * f_arid, 0.12, 0.30).astype(np.float32)

    # PHYS-S7c: Preserve pre-urban natural tree-canopy roughness z0_veg_nat BEFORE applying
    # aerodynamic building roughness z0 = 0.85 m so grassland/cropland airports & cities
    # never acquire fake boreal-forest transpiration canopy!
    z0_veg_nat = z0_veg.copy()
    if earthenv_urban is not None:
        u9 = np.clip(earthenv_urban, 0.0, 1.0).astype(np.float32)
        z0_veg_nat = np.exp(
            (np.float32(1.0) - u9) * np.log(np.maximum(np.float32(0.005), z0_veg_nat))
            + u9 * np.float32(math.log(0.10))
        ).astype(np.float32)

    # Wave 3.1 / 3.4 2D static fields: urban_frac [0,1], forest_frac [0,1], lake_depth [m]
    urb_raw: np.ndarray | None = None
    if urban_mask is not None:
        urb_raw = np.clip(np.asarray(urban_mask, dtype=np.float32), 0.0, 1.0)
    if earthenv_urban is not None:
        urb_raw = earthenv_urban if urb_raw is None else np.maximum(urb_raw, earthenv_urban)
    if urb_raw is not None:
        urban_frac = np.where(water, np.float32(0.0), _smooth_121(urb_raw, passes=1)).astype(np.float32)
        urban_frac = np.clip(urban_frac, 0.0, 1.0).astype(np.float32)
        # v5.4.3 (#369 F1b): Cap urban_frac <= 0.35 over grass-sited airport runway & non-core
        # suburban complexes so METAR airports are not over-dried as impervious urban tiles,
        # while preserving dense downtown urban cores (>= 0.75 EarthEnv or >= 0.95 NE core).
        if earthenv_urban is not None:
            is_airport_or_suburb = earthenv_urban < np.float32(0.75)
            urban_frac = np.where(
                is_airport_or_suburb,
                np.minimum(urban_frac, np.float32(0.35)),
                urban_frac,
            ).astype(np.float32)
        else:
            is_airport_or_suburb = urban_frac < np.float32(0.95)
            urban_frac = np.where(
                is_airport_or_suburb,
                np.minimum(urban_frac, np.float32(0.35)),
                urban_frac,
            ).astype(np.float32)
    else:
        urban_frac = np.zeros_like(lat, dtype=np.float32)

    if urban_mask is not None:
        is_urb = (urban_mask > 0.5) & (~water)
        z0_veg = np.where(is_urb, np.maximum(z0_veg, 0.85), z0_veg)
        # v5.4.3 (#369 F1b): Do NOT degrade soil_a = (1 - u)*soil_a + u*0.18 here; urban impervious
        # soil evaporation reduction is single-counted cleanly in surface_column.hpp!
        emiss  = np.where(is_urb, 0.950, emiss)
        albedo = np.where(is_urb, 0.16, albedo)

    # P6-SFC1: Keep z0_land = z0_veg (do NOT bake +0.002*sigma_h into z0_land;
    # Beljaars TOFD + Lott-Miller OGWD + Jimenez-Dudhia ctopo handle orographic form drag
    # without inflating alpine C_H / z0_snow!).
    _ = sigma_h
    z0_oro = np.clip(z0_veg, 0.005, 2.5)

    # Forest canopy fraction [0, 1] from pre-urban natural tree-canopy roughness z0_veg_nat,
    # scaled by (1 - urban_frac) and bounded <= (1 - urban_frac)^2 on urban_frac >= 0.15 (0-ULP on rural land!)
    log_z0_nat = np.log(np.clip(z0_veg_nat, 0.02, 1.5))
    forest_raw = np.clip((log_z0_nat - np.log(0.14)) / (np.log(0.85) - np.log(0.14)), 0.0, 1.0).astype(np.float32)
    one_minus_urb = np.float32(1.0) - urban_frac
    forest_scaled = (forest_raw * one_minus_urb).astype(np.float32)
    forest_cap = np.where(urban_frac >= np.float32(0.15), one_minus_urb * one_minus_urb, one_minus_urb).astype(np.float32)
    forest_frac = np.where(water, np.float32(0.0), np.minimum(forest_scaled, forest_cap)).astype(np.float32)
    lake_depth = estimate_lake_depth_2d(lat, lon, land_mask, h_topo=h_topo)

    out = {
        "z0_land": np.where(water, 0.001, z0_oro).astype(np.float32),
        "albedo_land": np.where(water, 0.08, albedo).astype(np.float32),
        "emiss_land": np.where(water, 0.985, emiss).astype(np.float32),
        "soil_avail": np.where(water, 1.0, soil_a).astype(np.float32),
        "urban_frac": urban_frac,
        "forest_frac": forest_frac,
        "lake_depth": lake_depth,
    }
    if veg_frac is not None:
        out["veg_frac"] = np.where(water, 0.0, veg_frac).astype(np.float32)
    if soil_avail_sum is not None:
        out["soil_avail_sum"] = np.where(water, 1.0, soil_avail_sum).astype(np.float32)
    return out


def build_highres_static_geography(
    preset: Any,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    cache_dir: str | Path | None = None,
    smooth_passes: int = 2,
    cycle_utc: datetime | None = None,
) -> dict[str, np.ndarray]:
    """Build ~1.8 km ETOPO 60s h_topo + 2 km NE 10m land/lakes/urban + seasonal 1 km EarthEnv + L4 topo radiation."""
    cdir = Path(cache_dir) if cache_dir is not None else (Path(__file__).resolve().parent / ".static_geo")
    proj = LambertConformalProjection(preset.ref_lat, preset.ref_lon, preset.truelat1, preset.truelat2)
    land_mask = rasterize_ne_land_mask(proj, preset.nx, preset.ny, preset.dx, preset.dy, cdir)
    urban_mask = rasterize_ne_urban_mask(proj, preset.nx, preset.ny, preset.dx, preset.dy, cdir)
    out: dict[str, np.ndarray] = {"land_mask": land_mask, "urban_mask": urban_mask}
    sigma_h = None
    try:
        h_topo, sigma_h = sample_etopo_dem(dst_lat, dst_lon, cdir, smooth_passes=smooth_passes, return_std=True)
        out["h_topo"] = h_topo
        out["sigma_h"] = sigma_h
        slope_x, slope_y, sky_view = compute_topo_radiation_fields(h_topo, land_mask, dst_lon, proj, preset.dx, preset.dy)
        out["slope_x"] = slope_x
        out["slope_y"] = slope_y
        out["sky_view"] = sky_view
    except Exception as exc:
        print(f"[static_geo] Warning: 1-arcmin ETOPO DEM unavailable ({exc}); keeping 2 km NE 10m water mask + driver OROG", flush=True)
    h_ref = out.get("h_topo", np.zeros_like(dst_lat, dtype=np.float32))
    out.update(classify_na_biome_surface_params(dst_lat, dst_lon, land_mask, h_ref, sigma_h=sigma_h, urban_mask=urban_mask, cache_dir=cdir, cycle_utc=cycle_utc))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="ECHO static geography & EarthEnv 1 km land-cover baker")
    ap.add_argument("--bake-earthenv", default=None, help="Directory containing consensus_full_class_{1..11}.tif")
    ap.add_argument("--out", default="./static_geo/na_landcover_1km.npz", help="Output compact North America .npz")
    ap.add_argument("--decimate", type=int, default=1, help="Spatial decimation factor (1=full 1 km, 2=~1.8 km)")
    args = ap.parse_args()
    if args.bake_earthenv:
        bake_earthenv_1km(args.bake_earthenv, args.out, decimate=args.decimate)
        return 0
    ap.error("Specify --bake-earthenv <dir>")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
