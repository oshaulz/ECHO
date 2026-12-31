"""Backend-agnostic fused 3D/4D multi-radar CF-1.10 normalizer for ECHO Gridded DA.

Accepts NetCDF-4 multi-radar 4D analyses from any retrieval engine (PyDDA, SAMURAI,
FRACTL, variational dual-Doppler solvers, or MRMS-like 3D mosaics) and normalizes
mixed-resolution grids (e.g., 1.5 km winds + 750 m high-resolution reflectivity/dual-pol),
projected CRS coordinates, variable names, and null masks into ECHO's standard CF-1.10
Gridded DA schema.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import io
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any
import zlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import LambertConformalProjection

try:
    from netCDF4 import Dataset
except ImportError:
    Dataset = None

try:
    import requests
except ImportError:
    requests = None

MRMS_AWS_BASE = "https://noaa-mrms-pds.s3.amazonaws.com"
FILL_VALUE = -9999.0


VAR_ALIASES: dict[str, tuple[str, ...]] = {
    "u": ("u", "U", "eastward_wind", "u_wind"),
    "v": ("v", "V", "northward_wind", "v_wind"),
    "w": ("w", "W", "upward_air_velocity", "w_wind"),
    "reflectivity": ("reflectivity", "DBZH", "dbz", "REFL", "reflectivity_3d"),
    "zdr": ("zdr", "ZDR"),
    "rhohv": ("rhohv", "RHOHV", "cc"),
    "kdp": ("kdp", "KDP"),
    "support_class": ("support_class", "radar_support", "n_radars", "cmra_support_class", "support"),
}

OPTIONAL_2D_ALIASES: dict[str, tuple[tuple[str, ...], str, str]] = {
    "zdr_col_depth": (("zdr_col_depth", "ZDR_COL_DEPTH", "zdr_column_depth", "ZDR_COLUMN_DEPTH"), "m", "max"),
    "echo_top_msl": (("echo_top_msl", "ETOP18_MSL"), "m", "max"),
    "echo_top_agl": (("echo_top_agl", "ETOP18"), "m", "max"),
    "convective_gust": (("convective_gust", "CONV_GUST", "gust_envelope", "GUST_ENV"), "m s-1", "max"),
    "goes_ir_bt": (("goes_ir_bt", "ir_bt"), "K", "mean"),
}


def _find_var(ds: Any, aliases: tuple[str, ...]) -> Any:
    for name in aliases:
        if name in ds.variables:
            return ds.variables[name]
    return None


def _read_masked_float32(var: Any, fill: float = FILL_VALUE) -> np.ndarray:
    """Read NetCDF variable as float32, converting any masked entries cleanly to fill."""
    raw = var[:]
    if np.ma.isMaskedArray(raw):
        return np.asarray(raw.filled(fill), dtype=np.float32)
    return np.asarray(raw, dtype=np.float32)


def _coord_to_meters(var: Any) -> np.ndarray:
    arr = np.asarray(var[:], dtype=np.float64)
    units = str(getattr(var, "units", "m")).strip().lower()
    if units in ("km", "kilometer", "kilometers", "kilometre", "kilometres"):
        arr = arr * 1000.0
    return arr


def _tangent_plane_latlon_2d(
    x_m: np.ndarray, y_m: np.ndarray, origin_lat: float, origin_lon: float
) -> tuple[np.ndarray, np.ndarray]:
    """Convert projected local tangent-plane (x, y) [m] -> 2D (lat, lon) [deg]."""
    r_earth = 6371000.0
    lat_1d = float(origin_lat) + np.rad2deg(np.asarray(y_m, dtype=np.float64) / r_earth)
    cos_lat0 = max(1.0e-6, float(np.cos(np.deg2rad(float(origin_lat)))))
    lon_1d = float(origin_lon) + np.rad2deg(np.asarray(x_m, dtype=np.float64) / (r_earth * cos_lat0))
    lat_2d = np.broadcast_to(lat_1d[:, None], (len(lat_1d), len(lon_1d))).astype(np.float32)
    lon_2d = np.broadcast_to(lon_1d[None, :], (len(lat_1d), len(lon_1d))).astype(np.float32)
    return lat_2d, lon_2d


def _resolve_latlon_coords(src: Any) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Resolve (lat, lon, ny, nx) from explicit lat/lon or projected (y, x) + CF CRS / origin attrs."""
    # 1. Explicit 1D or 2D lat/lon on the wind grid
    lat_var = _find_var(src, ("lat", "latitude", "point_latitude"))
    lon_var = _find_var(src, ("lon", "longitude", "point_longitude"))
    if lat_var is not None and lon_var is not None:
        lat_arr = np.asarray(lat_var[:], dtype=np.float32)
        lon_arr = np.asarray(lon_var[:], dtype=np.float32)
        if lat_arr.ndim == 2 and lon_arr.ndim == 2 and lat_arr.shape == lon_arr.shape:
            return lat_arr, lon_arr, int(lat_arr.shape[0]), int(lat_arr.shape[1])
        if lat_arr.ndim == 1 and lon_arr.ndim == 1:
            return lat_arr, lon_arr, int(lat_arr.shape[0]), int(lon_arr.shape[0])

    # 2. Projected (y, x) meters + CF grid-mapping variable or global origin_lat/origin_lon
    y_var = _find_var(src, ("y", "projection_y_coordinate"))
    x_var = _find_var(src, ("x", "projection_x_coordinate"))
    if y_var is None or x_var is None:
        raise ValueError("Missing lat/lon and projected (y, x) coordinates in radar analysis")
    y_m = _coord_to_meters(y_var)
    x_m = _coord_to_meters(x_var)
    if y_m.ndim != 1 or x_m.ndim != 1:
        raise ValueError(f"Expected 1D projected (y, x), got shapes {y_m.shape} and {x_m.shape}")

    # Inspect CF grid-mapping variable if present
    gm_var = None
    for vname, vobj in src.variables.items():
        if hasattr(vobj, "grid_mapping_name"):
            gm_var = vobj
            break
    if gm_var is not None:
        gname = str(getattr(gm_var, "grid_mapping_name", "")).strip().lower()
        fe = float(getattr(gm_var, "false_easting", 0.0))
        fn = float(getattr(gm_var, "false_northing", 0.0))
        if gname == "lambert_conformal_conic":
            ref_lat = float(getattr(gm_var, "latitude_of_projection_origin"))
            ref_lon = float(getattr(gm_var, "longitude_of_central_meridian"))
            sp = getattr(gm_var, "standard_parallel", (ref_lat, ref_lat))
            sp_arr = np.atleast_1d(np.asarray(sp, dtype=np.float64))
            tl1 = float(sp_arr[0])
            tl2 = float(sp_arr[1]) if sp_arr.size >= 2 else tl1
            proj = LambertConformalProjection(ref_lat, ref_lon, tl1, tl2)
            xx, yy = np.meshgrid(x_m - fe, y_m - fn)
            lat_2d, lon_2d = proj.xy_to_latlon(xx, yy)
            return lat_2d.astype(np.float32), lon_2d.astype(np.float32), int(len(y_m)), int(len(x_m))
        lat0 = getattr(gm_var, "latitude_of_projection_origin", None)
        lon0 = getattr(gm_var, "longitude_of_projection_origin", getattr(gm_var, "longitude_of_central_meridian", None))
        if lat0 is not None and lon0 is not None:
            lat_2d, lon_2d = _tangent_plane_latlon_2d(x_m - fe, y_m - fn, float(lat0), float(lon0))
            return lat_2d, lon_2d, int(len(y_m)), int(len(x_m))

    # Global origin/reference lat/lon attributes fallback
    origin_lat = None
    origin_lon = None
    for k in ("origin_lat", "ref_lat", "center_lat", "latitude_of_projection_origin"):
        if hasattr(src, k):
            origin_lat = float(getattr(src, k))
            break
    for k in ("origin_lon", "ref_lon", "center_lon", "longitude_of_projection_origin"):
        if hasattr(src, k):
            origin_lon = float(getattr(src, k))
            break
    if origin_lat is not None and origin_lon is not None:
        lat_2d, lon_2d = _tangent_plane_latlon_2d(x_m, y_m, origin_lat, origin_lon)
        return lat_2d, lon_2d, int(len(y_m)), int(len(x_m))

    raise ValueError("Missing lat/lon coordinates and no CF grid-mapping or origin_lat/origin_lon attributes")


def _bin_indices_1d(src_len: int, dst_len: int, src_coord: np.ndarray | None, dst_coord: np.ndarray | None) -> np.ndarray:
    """Map each HR 1D index to its nearest coarse grid index."""
    if src_coord is not None and dst_coord is not None and len(src_coord) == src_len and len(dst_coord) == dst_len and dst_len > 1:
        asc = bool(dst_coord[-1] >= dst_coord[0])
        dc = dst_coord if asc else dst_coord[::-1]
        idx = np.searchsorted(dc, src_coord, side="left")
        idx = np.clip(idx, 0, dst_len - 1)
        prev = np.clip(idx - 1, 0, dst_len - 1)
        use_prev = np.abs(src_coord - dc[prev]) < np.abs(src_coord - dc[idx])
        best = np.where(use_prev, prev, idx)
        return (best if asc else (dst_len - 1 - best)).astype(np.int32)
    return np.clip(np.floor(np.arange(src_len, dtype=np.float64) * dst_len / max(1, src_len)).astype(np.int32), 0, dst_len - 1)


def pool_hr_reflectivity_linear_z(
    arr_hr: np.ndarray,
    ny: int,
    nx: int,
    y_hr: np.ndarray | None = None,
    x_hr: np.ndarray | None = None,
    y_dst: np.ndarray | None = None,
    x_dst: np.ndarray | None = None,
) -> np.ndarray:
    """Pool high-resolution reflectivity (nz, ny_hr, nx_hr) -> (nz, ny, nx) in linear Z = 10^(dBZ/10).

    Strictly ignores -9999.0 / NaN nulls, bounds pooled echoes to [0.0, 75.0] dBZ, preserves
    clear-air (-99.0 dBZ) when a cell contains only valid clear-air samples, and writes -9999.0
    where no valid samples exist.
    """
    a = np.asarray(arr_hr, dtype=np.float32)
    nz, ny_hr, nx_hr = a.shape
    valid = np.isfinite(a) & (a > -900.0) & (a < 900.0)
    is_echo = valid & (a >= -30.0)
    is_clear = valid & (a > -200.0) & (a < -30.0)
    z_lin = np.where(is_echo, np.power(10.0, np.clip(a.astype(np.float64), -30.0, 85.0) * 0.1), 0.0)

    if ny_hr % ny == 0 and nx_hr % nx == 0 and ny_hr >= ny and nx_hr >= nx:
        fy, fx = ny_hr // ny, nx_hr // nx
        z_sum = z_lin.reshape(nz, ny, fy, nx, fx).sum(axis=(2, 4))
        n_echo = is_echo.reshape(nz, ny, fy, nx, fx).sum(axis=(2, 4))
        n_clear = is_clear.reshape(nz, ny, fy, nx, fx).sum(axis=(2, 4))
    else:
        jy = _bin_indices_1d(ny_hr, ny, y_hr, y_dst)
        ix = _bin_indices_1d(nx_hr, nx, x_hr, x_dst)
        z_sum = np.zeros((nz, ny, nx), dtype=np.float64)
        n_echo = np.zeros((nz, ny, nx), dtype=np.int32)
        n_clear = np.zeros((nz, ny, nx), dtype=np.int32)
        jj, ii = np.broadcast_arrays(jy[:, None], ix[None, :])
        for k in range(nz):
            np.add.at(z_sum[k], (jj, ii), z_lin[k])
            np.add.at(n_echo[k], (jj, ii), is_echo[k].astype(np.int32))
            np.add.at(n_clear[k], (jj, ii), is_clear[k].astype(np.int32))

    mean_z = z_sum / np.maximum(n_echo, 1)
    echo_dbz = np.clip(10.0 * np.log10(np.maximum(mean_z, 1.0e-12)), 0.0, 75.0)
    out = np.where(n_echo > 0, echo_dbz, np.where(n_clear > 0, -99.0, FILL_VALUE))
    return out.astype(np.float32)


def pool_hr_valid_stat(
    arr_hr: np.ndarray,
    ny: int,
    nx: int,
    mode: str = "mean",
    y_hr: np.ndarray | None = None,
    x_hr: np.ndarray | None = None,
    y_dst: np.ndarray | None = None,
    x_dst: np.ndarray | None = None,
) -> np.ndarray:
    """Pool 3D (nz, ny_hr, nx_hr) or 2D (ny_hr, nx_hr) HR fields onto (..., ny, nx) ignoring nulls."""
    a = np.asarray(arr_hr, dtype=np.float32)
    is_2d = a.ndim == 2
    if is_2d:
        a = a[None, :, :]
    nz, ny_hr, nx_hr = a.shape
    valid = np.isfinite(a) & (a > -9000.0) & (a < 1.0e6)

    if ny_hr % ny == 0 and nx_hr % nx == 0 and ny_hr >= ny and nx_hr >= nx:
        fy, fx = ny_hr // ny, nx_hr // nx
        v_blk = valid.reshape(nz, ny, fy, nx, fx)
        cnt = v_blk.sum(axis=(2, 4))
        if mode == "max":
            a_fill = np.where(valid, a, -np.inf).reshape(nz, ny, fy, nx, fx)
            res = np.max(a_fill, axis=(2, 4))
            out = np.where(cnt > 0, res, FILL_VALUE).astype(np.float32)
        else:
            a_sum = np.where(valid, a.astype(np.float64), 0.0).reshape(nz, ny, fy, nx, fx).sum(axis=(2, 4))
            out = np.where(cnt > 0, a_sum / np.maximum(cnt, 1), FILL_VALUE).astype(np.float32)
    else:
        jy = _bin_indices_1d(ny_hr, ny, y_hr, y_dst)
        ix = _bin_indices_1d(nx_hr, nx, x_hr, x_dst)
        jj, ii = np.broadcast_arrays(jy[:, None], ix[None, :])
        cnt = np.zeros((nz, ny, nx), dtype=np.int32)
        if mode == "max":
            res = np.full((nz, ny, nx), -np.inf, dtype=np.float32)
            for k in range(nz):
                np.add.at(cnt[k], (jj, ii), valid[k].astype(np.int32))
                np.maximum.at(res[k], (jj, ii), np.where(valid[k], a[k], -np.inf))
            out = np.where(cnt > 0, res, FILL_VALUE).astype(np.float32)
        else:
            acc = np.zeros((nz, ny, nx), dtype=np.float64)
            for k in range(nz):
                np.add.at(cnt[k], (jj, ii), valid[k].astype(np.int32))
                np.add.at(acc[k], (jj, ii), np.where(valid[k], a[k].astype(np.float64), 0.0))
            out = np.where(cnt > 0, acc / np.maximum(cnt, 1), FILL_VALUE).astype(np.float32)

    return out[0] if is_2d else out


def normalize_fused_radar(src_path: str | Path, dst_path: str | Path) -> dict[str, list[int]]:
    """Normalize any multi-radar 4D NetCDF-4 analysis into ECHO's CF-1.10 Gridded DA schema.

    Handles:
      - Explicit 1D/2D `lat`/`lon` OR projected `(y, x)` meters + CF CRS / `origin_lat`/`origin_lon`
      - Mixed-resolution wind `(y, x)` + high-res radar `(y_hr, x_hr)` via linear-Z reflectivity
        pooling (bounded `[0, 75] dBZ`) and valid-mean pooling for `zdr`, `rhohv`, `kdp`
      - Optional 2D convective analysis fields (`zdr_col_depth`, `echo_top_msl`, `echo_top_agl`,
        `convective_gust`, `goes_ir_bt`) with standardized `-9999.0` fill values.
    """
    if Dataset is None:
        raise RuntimeError("netCDF4 package is required for normalize_fused_radar")

    summary: dict[str, list[int]] = {}
    with Dataset(str(src_path), "r") as src, Dataset(str(dst_path), "w", format="NETCDF4") as dst:
        dst.Conventions = "CF-1.10"
        dst.source_radar_analysis = str(Path(src_path).name)
        for attr in ("valid_time_utc", "ground_msl_m", "origin_lat", "origin_lon", "radars"):
            if hasattr(src, attr):
                setattr(dst, attr, getattr(src, attr))

        z_var = _find_var(src, ("z", "altitude", "height", "level"))
        if z_var is None:
            raise ValueError(f"Missing z/altitude coordinate in {src_path}")
        z_arr = _coord_to_meters(z_var).astype(np.float32)
        nz = int(z_arr.shape[0])

        lat_arr, lon_arr, ny, nx = _resolve_latlon_coords(src)
        y_dst = _coord_to_meters(src.variables["y"]) if "y" in src.variables and src.variables["y"].ndim == 1 else None
        x_dst = _coord_to_meters(src.variables["x"]) if "x" in src.variables and src.variables["x"].ndim == 1 else None
        y_hr = _coord_to_meters(src.variables["y_hr"]) if "y_hr" in src.variables and src.variables["y_hr"].ndim == 1 else None
        x_hr = _coord_to_meters(src.variables["x_hr"]) if "x_hr" in src.variables and src.variables["x_hr"].ndim == 1 else None

        dst.createDimension("z", nz)
        dst.createDimension("y", ny)
        dst.createDimension("x", nx)

        vz = dst.createVariable("z", "f4", ("z",))
        vz[:] = z_arr
        vz.units = "m"
        vz.positive = "up"
        vz.standard_name = "altitude"

        if lat_arr.ndim == 2:
            vlat = dst.createVariable("lat", "f4", ("y", "x"))
            vlon = dst.createVariable("lon", "f4", ("y", "x"))
            vlat[:] = lat_arr
            vlon[:] = lon_arr
        else:
            vlat = dst.createVariable("lat", "f4", ("y",))
            vlon = dst.createVariable("lon", "f4", ("x",))
            vlat[:] = lat_arr
            vlon[:] = lon_arr
        vlat.units = "degrees_north"
        vlon.units = "degrees_east"

        for std_name, aliases in VAR_ALIASES.items():
            sv = _find_var(src, aliases)
            if sv is None:
                continue
            arr = _read_masked_float32(sv, fill=0.0 if std_name == "support_class" else FILL_VALUE)
            if arr.ndim == 4:
                arr = arr[-1]  # Latest analysis time slice
            if arr.ndim != 3 or arr.shape[0] != nz:
                continue

            if arr.shape == (nz, ny, nx):
                if std_name == "support_class":
                    arr = np.where(np.isfinite(arr) & (arr >= 0.0) & (arr < 1.0e6), np.clip(np.rint(arr), 0.0, 2.0), 0.0).astype(np.float32)
                else:
                    arr = np.where(np.isfinite(arr) & (arr > -9000.0) & (arr < 1.0e6), arr, FILL_VALUE).astype(np.float32)
            elif std_name == "reflectivity" and arr.shape[1] >= ny and arr.shape[2] >= nx:
                arr = pool_hr_reflectivity_linear_z(arr, ny, nx, y_hr=y_hr, x_hr=x_hr, y_dst=y_dst, x_dst=x_dst)
            elif std_name in ("zdr", "rhohv", "kdp") and arr.shape[1] >= ny and arr.shape[2] >= nx:
                arr = pool_hr_valid_stat(arr, ny, nx, mode="mean", y_hr=y_hr, x_hr=x_hr, y_dst=y_dst, x_dst=x_dst)
            else:
                continue

            dv = dst.createVariable(std_name, "f4", ("z", "y", "x"), fill_value=FILL_VALUE, zlib=True, complevel=2)
            dv[:] = arr
            summary[std_name] = list(arr.shape)

        # Pass through optional 2D convective / thermodynamic analysis fields onto (y, x)
        for std_name, (aliases, units, pool_mode) in OPTIONAL_2D_ALIASES.items():
            sv = _find_var(src, aliases)
            if sv is None:
                continue
            arr = _read_masked_float32(sv, fill=FILL_VALUE)
            if arr.ndim == 3:
                arr = arr[-1]  # Latest time slice
            if arr.ndim != 2:
                continue
            if arr.shape == (ny, nx):
                arr = np.where(np.isfinite(arr) & (arr > -9000.0) & (arr < 1.0e6), arr, FILL_VALUE).astype(np.float32)
            elif arr.shape[0] >= ny and arr.shape[1] >= nx:
                arr = pool_hr_valid_stat(arr, ny, nx, mode=pool_mode, y_hr=y_hr, x_hr=x_hr, y_dst=y_dst, x_dst=x_dst)
            else:
                continue
            if std_name == "zdr_col_depth":
                # Physical ZDR column depth bounds [0, 8000] m above melting level (preserve -9999 fill)
                valid_zdr = np.isfinite(arr) & (arr > -9000.0)
                arr = np.where(valid_zdr, np.clip(arr, 0.0, 8000.0), FILL_VALUE).astype(np.float32)
            dv = dst.createVariable(std_name, "f4", ("y", "x"), fill_value=FILL_VALUE, zlib=True, complevel=2)
            dv.units = units
            dv[:] = arr
            summary[std_name] = list(arr.shape)

    return summary


def blend_cmra_with_echo_prior(
    cmra_u: np.ndarray,
    cmra_v: np.ndarray,
    support_class: np.ndarray,
    echo_u_prior: np.ndarray,
    echo_v_prior: np.ndarray,
    *,
    single_radar_prior_weight: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Guarded two-way W2.3 prior handoff between ECHO 6-15 min forecast prior and CMRA V3.1.

    Strict W2.3 invariance contract:
      - support_class >= 2 (multi-Doppler core): 100% observation-dominated (0.0 prior weight, bit-exact!)
      - support_class == 1 (single-radar gap):   blends ECHO wind prior U_bg with weight w in [0, 1]
      - support_class == 0 (no radar support):   preserved as FILL_VALUE (-9999.0)
    """
    u_in = np.asarray(cmra_u, dtype=np.float32)
    v_in = np.asarray(cmra_v, dtype=np.float32)
    sup = np.rint(np.asarray(support_class, dtype=np.float32)).astype(np.int32)
    eu = np.asarray(echo_u_prior, dtype=np.float32)
    ev = np.asarray(echo_v_prior, dtype=np.float32)
    if not (u_in.shape == v_in.shape == sup.shape == eu.shape == ev.shape):
        raise ValueError(f"Shape mismatch in blend_cmra_with_echo_prior: cmra={u_in.shape}, sup={sup.shape}, echo={eu.shape}")

    w = float(np.clip(single_radar_prior_weight, 0.0, 1.0))
    u_out = u_in.copy()
    v_out = v_in.copy()

    valid_prior = np.isfinite(eu) & np.isfinite(ev) & (eu > -900.0) & (ev > -900.0)
    valid_cmra = np.isfinite(u_in) & np.isfinite(v_in) & (u_in > -900.0) & (v_in > -900.0)
    is_sup1 = (sup == 1) & valid_prior
    is_sup1_blend = is_sup1 & valid_cmra
    is_sup1_fill = is_sup1 & (~valid_cmra)

    u_out = np.where(is_sup1_blend, (1.0 - w) * u_in + w * eu, np.where(is_sup1_fill, eu, u_out)).astype(np.float32)
    v_out = np.where(is_sup1_blend, (1.0 - w) * v_in + w * ev, np.where(is_sup1_fill, ev, v_out)).astype(np.float32)

    # Strictly preserve support_class == 0 as FILL_VALUE and support_class >= 2 bit-exact untouched!
    is_sup0 = (sup <= 0)
    u_out = np.where(is_sup0, np.float32(FILL_VALUE), np.where(sup >= 2, u_in, u_out)).astype(np.float32)
    v_out = np.where(is_sup0, np.float32(FILL_VALUE), np.where(sup >= 2, v_in, v_out)).astype(np.float32)

    stats = {
        "n_sup2_untouched": int(np.sum(sup >= 2)),
        "n_sup1_blended": int(np.sum(is_sup1_blend)),
        "n_sup1_filled": int(np.sum(is_sup1_fill)),
        "n_sup0_masked": int(np.sum(is_sup0)),
    }
    return u_out, v_out, stats


def export_echo_wind_prior_for_cmra(
    echo_src_nc: str | Path,
    dst_prior_nc: str | Path,
    *,
    time_index: int = -1,
    valid_time_utc: str | None = None,
    dataset_cls: Any = None,
) -> dict[str, Any]:
    """Export an ECHO 6-15 min forecast/restart wind prior (u_bg, v_bg) NetCDF-4 for CMRA V3.1 handoff."""
    ds_cls = dataset_cls if dataset_cls is not None else Dataset
    if ds_cls is None:
        raise RuntimeError("netCDF4 package is required for export_echo_wind_prior_for_cmra")

    with ds_cls(str(echo_src_nc), "r") as src:
        u_var = _find_var(src, ("u", "u_mean", "u10m_mean", "u_3d"))
        v_var = _find_var(src, ("v", "v_mean", "v10m_mean", "v_3d"))
        if u_var is None or v_var is None:
            raise ValueError(f"Missing wind prior variables (u/v) in {echo_src_nc}")
        u_arr = _read_masked_float32(u_var)
        v_arr = _read_masked_float32(v_var)
        if u_arr.ndim == 4:
            u_arr = u_arr[time_index]
            v_arr = v_arr[time_index]
        elif u_arr.ndim == 3 and "time" in getattr(u_var, "dimensions", ()):
            u_arr = u_arr[time_index][None, :, :]
            v_arr = v_arr[time_index][None, :, :]
        elif u_arr.ndim == 2:
            u_arr = u_arr[None, :, :]
            v_arr = v_arr[None, :, :]

        lat_var = _find_var(src, ("lat", "latitude"))
        lon_var = _find_var(src, ("lon", "longitude"))
        z_var = _find_var(src, ("z", "z_s", "altitude"))
        lat_arr = np.asarray(lat_var[:], dtype=np.float32) if lat_var is not None else None
        lon_arr = np.asarray(lon_var[:], dtype=np.float32) if lon_var is not None else None
        z_arr = np.asarray(z_var[:], dtype=np.float32) if z_var is not None else np.arange(u_arr.shape[0], dtype=np.float32) * 500.0
        vt = valid_time_utc or str(getattr(src, "valid_time_utc", ""))

    nz, ny, nx = u_arr.shape
    dst_path = Path(dst_prior_nc)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with ds_cls(str(dst_path), "w") as dst:
        dst.Conventions = "CF-1.10"
        dst.title = "ECHO Wind Prior U_bg for CMRA V3.1 Single-Radar Support Class Handoff"
        dst.prior_guard_policy = "support_class==1_only;sup>=2_obs_dominated"
        if vt:
            dst.valid_time_utc = vt
        dst.createDimension("z", nz)
        dst.createDimension("y", ny)
        dst.createDimension("x", nx)
        vz = dst.createVariable("z", "f4", ("z",))
        vz[:] = z_arr[:nz]
        if lat_arr is not None and lon_arr is not None:
            if lat_arr.ndim == 2:
                dst.createVariable("lat", "f4", ("y", "x"))[:] = lat_arr
                dst.createVariable("lon", "f4", ("y", "x"))[:] = lon_arr
            else:
                dst.createVariable("lat", "f4", ("y",))[:] = lat_arr
                dst.createVariable("lon", "f4", ("x",))[:] = lon_arr
        vu = dst.createVariable("u_bg", "f4", ("z", "y", "x"))
        vv = dst.createVariable("v_bg", "f4", ("z", "y", "x"))
        vu[:] = u_arr.astype(np.float32)
        vv[:] = v_arr.astype(np.float32)

    return {"path": str(dst_path), "shape": [int(nz), int(ny), int(nx)], "valid_time_utc": vt}


def _s3_list_keys(bucket_url: str, prefix: str, timeout: int = 12) -> list[str]:
    """List all object keys from a public AWS S3 bucket (handles >1000-key pagination)."""
    if requests is None:
        return []
    keys: list[str] = []
    token: str | None = None
    try:
        for _ in range(10):
            params: dict[str, str] = {"list-type": "2", "prefix": prefix}
            if token:
                params["continuation-token"] = token
            r = requests.get(bucket_url, params=params, timeout=timeout)
            if r.status_code != 200:
                break
            keys.extend(re.findall(r"<Key>([^<]+)</Key>", r.text))
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", r.text)
            if not m:
                break
            token = m.group(1)
        return keys
    except Exception:
        return keys


def _goes_xy_to_latlon(x_rad: np.ndarray, y_rad: np.ndarray, proj_attrs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Convert GOES-R ABI fixed-grid scan angles (x, y) [rad] -> (lat, lon) [deg] via NOAA PUG GRS80 math."""
    r_eq = float(proj_attrs.get("semi_major_axis", 6378137.0))
    r_pol = float(proj_attrs.get("semi_minor_axis", 6356752.31414))
    h_sat = float(proj_attrs.get("perspective_point_height", 35786023.0)) + r_eq
    lon0 = np.deg2rad(float(proj_attrs.get("longitude_of_projection_origin", -75.0)))
    x2, y2 = np.meshgrid(x_rad.astype(np.float64), y_rad.astype(np.float64))
    sin_x, cos_x = np.sin(x2), np.cos(x2)
    sin_y, cos_y = np.sin(y2), np.cos(y2)
    r_ratio = (r_eq / r_pol) ** 2
    a = sin_x ** 2 + (cos_x ** 2) * (cos_y ** 2 + r_ratio * (sin_y ** 2))
    b = -2.0 * h_sat * cos_x * cos_y
    c = h_sat ** 2 - r_eq ** 2
    disc = b ** 2 - 4.0 * a * c
    valid = disc >= 0.0
    rs = np.where(valid, (-b - np.sqrt(np.maximum(0.0, disc))) / (2.0 * a), np.nan)
    sx = rs * cos_x * cos_y
    sy = -rs * sin_x
    sz = rs * cos_x * sin_y
    lat = np.rad2deg(np.arctan(r_ratio * sz / np.sqrt(np.maximum(1.0e-12, (h_sat - sx) ** 2 + sy ** 2))))
    lon = np.rad2deg(lon0 - np.arctan2(sy, h_sat - sx))
    return np.where(valid, lat, np.nan), np.where(valid, lon, np.nan)


def _fetch_one_goes_sat_ir_bt(
    cyc: datetime,
    sat_candidates: tuple[str, ...],
    bbox: tuple[float, float, float, float],
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    raw_dir: Path,
    timeout: int = 15,
) -> tuple[np.ndarray | None, str, float]:
    """Fetch nearest Band-13 (10.3 um) Full Disk (`ABI-L2-CMIPF`, CONUS fallback) from one GOES group."""
    lat_min, lon_min, lat_max, lon_max = bbox
    ts_re = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")
    best_url, best_sat, best_prod, best_dt = None, "", "", 1.0e9
    # P12-DA1: Always prefer Full Disk ABI-L2-CMIPF so Canada, Alaska, Pacific, Baja & Atlantic are covered!
    for prod in ("ABI-L2-CMIPF", "ABI-L2-CMIPC"):
        prefix = f"{prod}/{cyc.strftime('%Y')}/{cyc.timetuple().tm_yday:03d}/{cyc.strftime('%H')}/OR_{prod}-"
        for sat in sat_candidates:
            keys = [
                k for k in _s3_list_keys(f"https://{sat}.s3.amazonaws.com", prefix, timeout=timeout)
                if "C13_" in k and k.endswith(".nc")
            ]
            for k in keys:
                m = ts_re.search(k)
                if not m:
                    continue
                yr, doy, hh, mm, ss = (int(g) for g in m.groups())
                scan_dt = datetime.strptime(f"{yr}{doy:03d}{hh:02d}{mm:02d}{ss:02d}", "%Y%j%H%M%S").replace(tzinfo=timezone.utc)
                diff = abs((scan_dt - cyc).total_seconds())
                if diff < best_dt and diff <= 1200.0:
                    best_dt = diff
                    best_url = f"https://{sat}.s3.amazonaws.com/{k}"
                    best_sat = sat
                    best_prod = prod
            if best_url is not None:
                break
        if best_url is not None:
            break
    if best_url is None:
        return None, "", 0.0

    nc_path = raw_dir / f"{best_sat}_{best_prod}_C13_{cyc.strftime('%Y%m%d%H%M')}.nc"
    nc_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not (nc_path.exists() and nc_path.stat().st_size > 16384):
            with requests.get(best_url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                tmp = nc_path.with_suffix(".nc.part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 19):
                        if chunk:
                            f.write(chunk)
                tmp.replace(nc_path)
        with Dataset(str(nc_path), "r") as ds:
            x_rad = np.asarray(ds.variables["x"][:], dtype=np.float64)
            y_rad = np.asarray(ds.variables["y"][:], dtype=np.float64)
            cmi = np.asarray(ds.variables["CMI"][:], dtype=np.float64)
            proj_v = ds.variables.get("goes_imager_projection")
            proj_attrs = {a: getattr(proj_v, a) for a in proj_v.ncattrs()} if proj_v is not None else {}
        sat_lon0 = float(proj_attrs.get("longitude_of_projection_origin", -75.0))
        glat, glon = _goes_xy_to_latlon(x_rad, y_rad, proj_attrs)
        mask = (
            np.isfinite(glat) & np.isfinite(glon) & np.isfinite(cmi) & (cmi > 160.0) & (cmi < 340.0) &
            (glat >= lat_min - 0.5) & (glat <= lat_max + 0.5) &
            (glon >= lon_min - 0.5) & (glon <= lon_max + 0.5)
        )
        if not np.any(mask):
            return None, "", sat_lon0
        from scipy.spatial import cKDTree
        tree = cKDTree(np.column_stack([glat[mask].ravel(), glon[mask].ravel()]))
        q_lon2, q_lat2 = np.meshgrid(dst_lon, dst_lat)
        q_pts = np.column_stack([q_lat2.ravel(), q_lon2.ravel()])
        try:
            dists, nn = tree.query(q_pts, k=1, workers=4)
        except TypeError:
            dists, nn = tree.query(q_pts, k=1)
        vals = cmi[mask].ravel()[nn]
        bt = np.where(dists <= 0.25, vals, -9999.0).reshape(len(dst_lat), len(dst_lon)).astype(np.float32)
        return bt, f"{best_sat}({best_prod})", sat_lon0
    except Exception:
        return None, "", 0.0


def _fetch_goes_ir_bt(
    cycle_utc: datetime,
    bbox: tuple[float, float, float, float],
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    raw_dir: Path,
    timeout: int = 15,
) -> tuple[np.ndarray | None, str]:
    """P12-DA1: Fetch & fuse dual-sat GOES-East (19/16) + GOES-West (18) Full Disk Band-13 IR BT [K]."""
    if requests is None or Dataset is None:
        return None, ""
    cyc = cycle_utc.astimezone(timezone.utc)
    _, lon_min, _, lon_max = bbox
    groups: list[tuple[str, ...]] = []
    if lon_max > -105.0:
        groups.append(("noaa-goes19", "noaa-goes16"))
    if lon_min < -100.0:
        groups.append(("noaa-goes18",))
    if not groups:
        groups = [("noaa-goes19", "noaa-goes16", "noaa-goes18")]

    fused_bt: np.ndarray | None = None
    best_dlon: np.ndarray | None = None
    sats_used: list[str] = []
    q_lon2 = np.broadcast_to(np.asarray(dst_lon, dtype=np.float64)[None, :], (len(dst_lat), len(dst_lon)))

    for grp in groups:
        bt_g, sat_g, lon0_g = _fetch_one_goes_sat_ir_bt(cyc, grp, bbox, dst_lat, dst_lon, raw_dir, timeout=timeout)
        if bt_g is None:
            continue
        sats_used.append(sat_g)
        valid_g = bt_g > -900.0
        dlon_g = np.abs(((q_lon2 - lon0_g + 180.0) % 360.0) - 180.0)
        if fused_bt is None:
            fused_bt = bt_g.copy()
            best_dlon = np.where(valid_g, dlon_g, 1.0e9)
        else:
            assert best_dlon is not None
            take = valid_g & ((fused_bt <= -900.0) | (dlon_g < best_dlon))
            fused_bt = np.where(take, bt_g, fused_bt).astype(np.float32)
            best_dlon = np.where(take, dlon_g, best_dlon)

    if fused_bt is None:
        return None, ""
    return fused_bt, "+".join(sats_used)


def _decode_png_bytes(png_bytes: bytes) -> np.ndarray:
    """Decode an 8-bit or 16-bit grayscale PNG stream (fast PIL path + pure-stdlib zlib fallback)."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(png_bytes)) as im:
            return np.asarray(im)
    except Exception:
        pass
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG signature in GRIB2 Section 7")
    pos = 8
    w = h = bit_depth = color_type = 0
    idat_chunks: list[bytes] = []
    while pos + 8 <= len(png_bytes):
        clen, ctype = struct.unpack(">I4s", png_bytes[pos : pos + 8])
        cdata = png_bytes[pos + 8 : pos + 8 + clen]
        pos += 12 + clen
        if ctype == b"IHDR":
            w, h, bit_depth, color_type = struct.unpack(">IIBB", cdata[:10])
        elif ctype == b"IDAT":
            idat_chunks.append(cdata)
        elif ctype == b"IEND":
            break
    if color_type != 0 or bit_depth not in (8, 16):
        raise ValueError(f"Unsupported PNG color_type={color_type}, bit_depth={bit_depth}")
    bpp = bit_depth // 8
    stride = w * bpp
    raw = zlib.decompress(b"".join(idat_chunks))
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(h, 1 + stride)
    out = np.empty((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint16)
    for y in range(h):
        ft = int(rows[y, 0])
        cur = rows[y, 1:].astype(np.uint16)
        if ft == 0:
            rec = cur
        elif ft == 1:
            rec = cur.copy()
            for x in range(bpp, stride):
                rec[x] = (rec[x] + rec[x - bpp]) & 0xFF
        elif ft == 2:
            rec = (cur + prev) & 0xFF
        elif ft == 3:
            rec = cur.copy()
            for x in range(stride):
                left = int(rec[x - bpp]) if x >= bpp else 0
                rec[x] = (int(rec[x]) + ((left + int(prev[x])) >> 1)) & 0xFF
        elif ft == 4:
            rec = cur.copy()
            for x in range(stride):
                a = int(rec[x - bpp]) if x >= bpp else 0
                b = int(prev[x])
                c = int(prev[x - bpp]) if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                rec[x] = (int(rec[x]) + pr) & 0xFF
        else:
            raise ValueError(f"Unknown PNG filter {ft}")
        out[y] = rec.astype(np.uint8)
        prev = rec
    if bit_depth == 16:
        return np.frombuffer(out.tobytes(), dtype=">u2").reshape(h, w)
    return out.reshape(h, w)


def _decode_grib2_png_template41(gb_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Pure-Python WMO GRIB2 Template 3.0 (Lat/Lon) + Template 5.41 (PNG) reader for NOAA MRMS."""
    buf = gb_path.read_bytes()
    if len(buf) < 16 or buf[:4] != b"GRIB":
        return None
    pos = 16
    nx = ny = 0
    lat1 = lat2 = lon1 = lon2 = 0.0
    ref_val = 0.0
    e_scale = d_scale = nbits = 0
    tmpl5 = -1
    png_bytes = b""
    bitmap: bytes | None = None

    def _s32(u: int) -> int:
        return -(u & 0x7FFFFFFF) if (u & 0x80000000) else u

    def _s16(u: int) -> int:
        return -(u & 0x7FFF) if (u & 0x8000) else u

    while pos + 5 <= len(buf):
        if buf[pos : pos + 4] == b"7777":
            break
        slen = struct.unpack(">I", buf[pos : pos + 4])[0]
        snum = buf[pos + 4]
        if slen < 5 or pos + slen > len(buf):
            break
        sec = buf[pos : pos + slen]
        pos += slen
        if snum == 3 and slen >= 72:
            tmpl3 = struct.unpack(">H", sec[12:14])[0]
            if tmpl3 != 0:
                return None
            nx, ny = struct.unpack(">II", sec[30:38])
            lat1_u, lon1_u = struct.unpack(">II", sec[46:54])
            lat2_u, lon2_u = struct.unpack(">II", sec[55:63])
            lat1, lon1 = _s32(lat1_u) * 1.0e-6, _s32(lon1_u) * 1.0e-6
            lat2, lon2 = _s32(lat2_u) * 1.0e-6, _s32(lon2_u) * 1.0e-6
        elif snum == 5 and slen >= 20:
            tmpl5 = struct.unpack(">H", sec[9:11])[0]
            ref_val = struct.unpack(">f", sec[11:15])[0]
            e_u, d_u = struct.unpack(">HH", sec[15:19])
            e_scale, d_scale = _s16(e_u), _s16(d_u)
            nbits = sec[19]
        elif snum == 6 and slen >= 6 and sec[5] == 0:
            bitmap = sec[6:]
        elif snum == 7 and slen > 5:
            png_bytes = sec[5:]

    if nx <= 0 or ny <= 0 or tmpl5 != 41:
        return None
    slat = np.linspace(lat1, lat2, ny, dtype=np.float64)
    slon = ((np.linspace(lon1, lon2, nx, dtype=np.float64) + 180.0) % 360.0) - 180.0
    if nbits == 0:
        vals = np.full((ny, nx), ref_val / (10.0 ** d_scale), dtype=np.float32)
        return slat, slon, vals
    if not png_bytes:
        return None
    raw_int = _decode_png_bytes(png_bytes)
    scale = (2.0 ** e_scale) / (10.0 ** d_scale)
    offset = ref_val / (10.0 ** d_scale)
    unpacked = (offset + raw_int.astype(np.float64) * scale).astype(np.float32)
    if bitmap is not None:
        bits = np.unpackbits(np.frombuffer(bitmap, dtype=np.uint8))[: nx * ny].astype(bool)
        full = np.full(nx * ny, -9999.0, dtype=np.float32)
        full[bits] = unpacked.ravel()[: int(np.sum(bits))]
        vals = full.reshape(ny, nx)
    else:
        vals = unpacked.reshape(ny, nx)
    return slat, slon, vals


def _read_mrms_grib2_grid(gb_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Read MRMS GRIB2 via pure-Python Template 5.41 PNG unpacker first, falling back to cfgrib."""
    try:
        dec = _decode_grib2_png_template41(gb_path)
        if dec is not None:
            return dec
    except Exception:
        pass
    try:
        import cfgrib as _cfgrib
        ds_list = _cfgrib.open_datasets(str(gb_path), backend_kwargs={"indexpath": "", "errors": "ignore"})
        if not ds_list:
            return None
        ds = ds_list[0]
        da = ds[next(iter(ds.data_vars))]
        slat = np.asarray(da["latitude"].values, dtype=np.float64)
        slon = ((np.asarray(da["longitude"].values, dtype=np.float64) + 180.0) % 360.0) - 180.0
        vals = np.asarray(da.values, dtype=np.float32)
        while vals.ndim > 2:
            vals = vals[0]
        ds.close()
        return slat, slon, vals
    except Exception:
        return None


def fetch_mrms_goes_fused_radar(
    cycle_utc: datetime,
    bbox: tuple[float, float, float, float],
    dst_path: str | Path,
    raw_dir: Path,
    levels_km: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0),
    stride: int = 2,
    timeout: int = 15,
    include_goes: bool = True,
    max_time_diff_s: float = 900.0,
) -> dict[str, Any] | None:
    """Fetch public NOAA MRMS 3D reflectivity + optional NOAA GOES-19/16/18 Band-13 IR into ECHO CF-1.10 NetCDF.

    Strictly uses NOAA MRMS (AWS S3 noaa-mrms-pds + mrms.ncep.noaa.gov fallback) and NOAA GOES ABI C13.
    When `include_goes=False`, writes native MRMS-only coverage without GOES download or bbox padding.
    Completely non-fatal: returns None if unreachable or missing dependencies.
    """
    if requests is None or Dataset is None:
        return None

    cyc = cycle_utc.astimezone(timezone.utc)
    ymd = cyc.strftime("%Y%m%d")
    lat_min, lon_min, lat_max, lon_max = bbox
    ts_re = re.compile(r"_(\d{8})-(\d{6})\.grib2\.gz$")
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    max_dt_s = max(0.0, float(max_time_diff_s))

    def _find_mrms_level(prod_prefix: str) -> tuple[str | None, float]:
        # Primary: NOAA MRMS AWS S3
        keys = _s3_list_keys(MRMS_AWS_BASE, f"CONUS/{prod_prefix}/{ymd}/", timeout=timeout)
        best_url, best_dt = None, 1.0e9
        for k in keys:
            m = ts_re.search(k)
            if not m:
                continue
            dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            diff = abs((dt - cyc).total_seconds())
            if diff < best_dt and diff <= max_dt_s:
                best_dt = diff
                best_url = f"{MRMS_AWS_BASE}/{k}"
        if best_url is not None:
            return best_url, best_dt
        # Fallback: live NCEP MRMS HTTP directory (latest ~2 h)
        try:
            ncep_dir = f"https://mrms.ncep.noaa.gov/data/3DRefl/{prod_prefix}/"
            r = requests.get(ncep_dir, timeout=timeout)
            if r.status_code == 200:
                for fn in re.findall(r'href="([^"]+\.grib2\.gz)"', r.text):
                    m = ts_re.search(fn)
                    if not m:
                        continue
                    dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                    diff = abs((dt - cyc).total_seconds())
                    if diff < best_dt and diff <= max_dt_s:
                        best_dt = diff
                        best_url = f"{ncep_dir}{fn}"
        except Exception:
            pass
        return best_url, best_dt

    def _fetch_one_level(lev_km: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray] | None:
        prod = f"MergedReflectivityQC_{lev_km:05.2f}"
        url, _ = _find_mrms_level(prod)
        if url is None:
            return None
        gz_path = raw_dir / f"mrms_{lev_km:05.2f}_{cyc.strftime('%Y%m%d%H%M')}.grib2.gz"
        gb_path = gz_path.with_suffix("")
        try:
            if not (gb_path.exists() and gb_path.stat().st_size > 4096):
                with requests.get(url, stream=True, timeout=timeout) as r:
                    r.raise_for_status()
                    tmp = gz_path.with_suffix(".gz.part")
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1 << 19):
                            if chunk:
                                f.write(chunk)
                    tmp.replace(gz_path)
                with gzip.open(gz_path, "rb") as fin, open(gb_path, "wb") as fout:
                    fout.write(fin.read())
            grid_data = _read_mrms_grib2_grid(gb_path)
            if grid_data is None:
                return None
            slat, slon, vals = grid_data
            # Ensure ascending lat/lon and crop to bbox with stride decimation (~2 km)
            if slat[0] > slat[-1]:
                slat = slat[::-1]
                vals = vals[::-1, :]
            if slon[0] > slon[-1]:
                slon = slon[::-1]
                vals = vals[:, ::-1]
            j_idx = np.where((slat >= lat_min) & (slat <= lat_max))[0][:: max(1, stride)]
            i_idx = np.where((slon >= lon_min) & (slon <= lon_max))[0][:: max(1, stride)]
            if len(j_idx) < 2 or len(i_idx) < 2:
                return None
            sub = vals[np.ix_(j_idx, i_idx)]
            # Preserve exact MRMS coverage states:
            #   >= -10 dBZ  : precipitation echo
            #   -200..-10   : valid MRMS clear-air coverage (-99.0 dBZ, enables clear-air drying!)
            #   <= -900/NaN : outside MRMS coverage (-9999.0, never touched!)
            is_echo = np.isfinite(sub) & (sub >= -10.0) & (sub <= 85.0)
            is_clear = np.isfinite(sub) & (sub > -200.0) & (sub < -10.0)
            sub = np.where(is_echo, sub, np.where(is_clear, np.float32(-99.0), np.float32(-9999.0))).astype(np.float32)
            return lev_km * 1000.0, slat[j_idx].astype(np.float32), slon[i_idx].astype(np.float32), sub
        except Exception:
            return None

    fetched: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
    with ThreadPoolExecutor(max_workers=min(4, len(levels_km))) as ex:
        for res in ex.map(_fetch_one_level, levels_km):
            if res is not None:
                fetched.append(res)

    if not fetched:
        return None

    fetched.sort(key=lambda t: t[0])
    z_arr = np.asarray([t[0] for t in fetched], dtype=np.float32)
    mrms_lat = fetched[0][1].astype(np.float64)
    mrms_lon = fetched[0][2].astype(np.float64)
    m_ny, m_nx = len(mrms_lat), len(mrms_lon)

    if include_goes:
        # P12-DA1: Span the FULL requested model bbox (not cropped to MRMS CONUS!) so dual-sat
        # GOES-East + GOES-West Full Disk goes_ir_bt covers Canada, Pacific, Baja & Atlantic too!
        dlat = float(np.median(np.diff(mrms_lat))) if len(mrms_lat) > 1 else 0.02
        dlon = float(np.median(np.diff(mrms_lon))) if len(mrms_lon) > 1 else 0.02
        dlat = max(0.005, abs(dlat))
        dlon = max(0.005, abs(dlon))
        lat_lo = min(float(lat_min), float(mrms_lat[0]))
        lat_hi = max(float(lat_max), float(mrms_lat[-1]))
        lon_lo = min(float(lon_min), float(mrms_lon[0]))
        lon_hi = max(float(lon_max), float(mrms_lon[-1]))
        # Anchor grid points to mrms_lat[0]/mrms_lon[0] so MRMS cells map 1:1 with zero resampling!
        n_south = max(0, int(math.ceil((float(mrms_lat[0]) - lat_lo) / dlat)))
        n_north = max(0, int(math.ceil((lat_hi - float(mrms_lat[-1])) / dlat)))
        n_west = max(0, int(math.ceil((float(mrms_lon[0]) - lon_lo) / dlon)))
        n_east = max(0, int(math.ceil((lon_hi - float(mrms_lon[-1])) / dlon)))
        lat_parts = []
        if n_south > 0:
            lat_parts.append(float(mrms_lat[0]) - dlat * np.arange(n_south, 0, -1, dtype=np.float64))
        lat_parts.append(mrms_lat)
        if n_north > 0:
            lat_parts.append(float(mrms_lat[-1]) + dlat * np.arange(1, n_north + 1, dtype=np.float64))
        lon_parts = []
        if n_west > 0:
            lon_parts.append(float(mrms_lon[0]) - dlon * np.arange(n_west, 0, -1, dtype=np.float64))
        lon_parts.append(mrms_lon)
        if n_east > 0:
            lon_parts.append(float(mrms_lon[-1]) + dlon * np.arange(1, n_east + 1, dtype=np.float64))
        lat_arr = np.concatenate(lat_parts).astype(np.float32)
        lon_arr = np.concatenate(lon_parts).astype(np.float32)
        ny, nx = len(lat_arr), len(lon_arr)
        refl_3d = np.full((len(z_arr), ny, nx), -9999.0, dtype=np.float32)
        for k, (_, la, lo, sub) in enumerate(fetched):
            if sub.shape == (m_ny, m_nx):
                refl_3d[k, n_south : n_south + m_ny, n_west : n_west + m_nx] = sub

        # Dual-sat NOAA GOES-19/16 + GOES-18 Full Disk Band-13 IR cloud-top brightness temperature [K]
        goes_bt, goes_sat = _fetch_goes_ir_bt(cyc, bbox, lat_arr, lon_arr, raw_dir, timeout=timeout)
        # Where MRMS has no coverage (-9999) and GOES C13 detects deep cold convective cloud top (< 235 K),
        # gently seed upper-level anvil/cloud echo (12 dBZ) at highest level without polluting clear/warm sky.
        if goes_bt is not None and len(z_arr) > 0:
            deep_cloud = (goes_bt > 160.0) & (goes_bt < 235.0)
            no_mrms = np.all(refl_3d < -900.0, axis=0)
            refl_3d[-1] = np.where(deep_cloud & no_mrms, np.float32(12.0), refl_3d[-1])
    else:
        lat_arr = mrms_lat.astype(np.float32)
        lon_arr = mrms_lon.astype(np.float32)
        ny, nx = m_ny, m_nx
        refl_3d = np.full((len(z_arr), ny, nx), -9999.0, dtype=np.float32)
        for k, (_, la, lo, sub) in enumerate(fetched):
            if sub.shape == (m_ny, m_nx):
                refl_3d[k] = sub
        goes_bt, goes_sat = None, None

    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(str(dst_path), "w", format="NETCDF4") as dst:
        dst.Conventions = "CF-1.10"
        dst.source_radar_analysis = f"NOAA_MRMS_3D+{goes_sat.upper()}" if goes_sat else "NOAA_MRMS_3D"
        dst.valid_time_utc = cyc.strftime("%Y-%m-%dT%H:%M:%SZ")
        dst.createDimension("z", len(z_arr))
        dst.createDimension("y", ny)
        dst.createDimension("x", nx)
        vz = dst.createVariable("z", "f4", ("z",))
        vz[:] = z_arr
        vz.units = "m"
        vlat = dst.createVariable("lat", "f4", ("y",))
        vlon = dst.createVariable("lon", "f4", ("x",))
        vlat[:] = lat_arr
        vlon[:] = lon_arr
        vr = dst.createVariable("reflectivity", "f4", ("z", "y", "x"), fill_value=-9999.0, zlib=True, complevel=2)
        vr[:] = refl_3d
        if goes_bt is not None:
            vg = dst.createVariable("goes_ir_bt", "f4", ("y", "x"), fill_value=-9999.0, zlib=True, complevel=2)
            vg[:] = goes_bt
            vg.units = "K"

    n_echo = int(np.sum(refl_3d >= 10.0))
    n_clear = int(np.sum((refl_3d > -150.0) & (refl_3d <= -50.0)))
    return {
        "path": str(dst_path),
        "shape": [int(len(z_arr)), int(ny), int(nx)],
        "echo_voxels_10dbz": n_echo,
        "clear_air_voxels": n_clear,
        "goes_satellite": goes_sat or "none",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Normalize multi-radar 4D Gridded DA NetCDF-4 or fetch live NOAA MRMS+GOES")
    ap.add_argument("--normalize", default=None, help="Normalize an existing multi-radar 4D NetCDF-4 file for Gridded DA")
    ap.add_argument("--cycle", default=None, help="UTC cycle timestamp for MRMS/GOES fetch, e.g. 2026-12-15T12:00:00Z")
    ap.add_argument("--bbox", default="20.0,-130.0,55.0,-60.0", help="lat_min,lon_min,lat_max,lon_max")
    ap.add_argument("--out", required=True, help="Output CF-1.10 fused_radar.nc path")
    ap.add_argument("--raw-dir", default="/tmp/echo_mrms_raw", help="Raw MRMS/GOES download cache dir")
    ap.add_argument("--levels", default="0.75,1.25,1.75,2.25,2.75,3.5,4.5,6.0", help="Comma-separated MRMS heights [km]")
    ap.add_argument("--stride", type=int, default=2, help="MRMS 0.01 deg decimation stride (2 = ~2.2 km)")
    args = ap.parse_args()

    if args.normalize:
        summary = normalize_fused_radar(args.normalize, args.out)
        print(f"[ingest_fused_radar] Normalized Gridded DA -> {args.out} ({summary})", flush=True)
        return 0
    if not args.cycle:
        ap.error("Provide --normalize <src.nc> or --cycle <ISO-UTC>")

    cyc = datetime.fromisoformat(args.cycle.replace("Z", "+00:00")).astimezone(timezone.utc)
    bbox = tuple(float(x) for x in args.bbox.split(","))
    if len(bbox) != 4:
        raise ValueError("--bbox must have 4 comma-separated floats: lat_min,lon_min,lat_max,lon_max")
    levels = tuple(float(x) for x in args.levels.split(",") if x.strip())

    res = fetch_mrms_goes_fused_radar(
        cycle_utc=cyc, bbox=bbox, dst_path=args.out, raw_dir=Path(args.raw_dir),
        levels_km=levels, stride=args.stride,
    )
    if res is None:
        print("[ingest_fused_radar] Failed to fetch MRMS/GOES fused radar volume.", flush=True)
        return 1
    print(
        f"[ingest_fused_radar] Wrote {res['path']} shape={res['shape']} "
        f"echo>=10dBZ={res['echo_voxels_10dbz']:,} clear_air={res['clear_air_voxels']:,} "
        f"goes={res['goes_satellite']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
