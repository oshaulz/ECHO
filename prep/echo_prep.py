#!/usr/bin/env python3
"""echo-prep: Unified real-case data preparation pipeline for ECHO.

Prepares:
  1. echo_init.nc       (DEM terrain, land/water mask, 1 km WCPS/GLERL SST & ice, 3D RDPS/RAP/RRFS IC)
  2. echo_lbc.nc        (Time-varying 3D lateral boundaries for Davies relaxation sponge)
  3. echo_obs.csv       (ECCC SWOB-ML + NDBC/GLOS buoys with mask tags & 20% blind holdout)
  4. fused_radar.nc     (Optional normalized CF-1.10 fused multi-radar 4D wind & dual-pol analysis)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import os
from pathlib import Path
import shutil
import sys
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_drivers import (
    build_great_lakes_static_geography,
    build_hrrr_grib_url,
    build_north_america_static_geography,
    build_rap_grib_url,
    build_rrfs_grib_url,
    build_synthetic_great_lakes_case,
    build_synthetic_north_america_case,
    check_eccc_cycle_ready,
    condition_cold_soil_moisture,
    download_file,
    estimate_compact_lbc_gb,
    extract_compact_lbc_slice,
    fetch_eccc_multilevel_grib,
    fetch_eccc_surface_grib,
    fetch_ecmwf_multilevel_grib,
    fetch_ecmwf_surface_grib,
    fetch_gfs_multilevel_grib,
    fetch_gfs_surface_grib,
    fetch_glsea_sst,
    fetch_highres_sst_ice_cascade,
    latest_valid_cycle,
    regrid_grib_to_compact_lbc,
    regrid_grib_to_echo,
    regrid_surface_grib_to_echo,
)
from fetch_obs import (
    fetch_acars_soundings,
    fetch_all_obs,
    fetch_amdar_obs,
    fetch_eccc_swob,
    fetch_goes_abi_radiance_obs,
    fetch_goes_amv_obs,
    fetch_gps_ipw_obs,
    fetch_gpsro_obs,
    fetch_madis_obs,
    fetch_mesonet_obs,
    fetch_microwave_obs,
    fetch_ndbc_buoys,
    fetch_nexrad_vad_obs,
    fetch_raob_sondes,
    fetch_us_metar_obs,
    mask_vad_inside_gridded_radar,
    write_obs_csv,
)
from fetch_surface_analysis import apply_highres_surface_analysis
from grid import PRESETS, LambertConformalProjection, build_grid_coords, build_sleve_z_s
from ingest_fused_radar import fetch_mrms_goes_fused_radar, normalize_fused_radar
from static_geo import (
    build_highres_static_geography,
    classify_na_biome_surface_params,
    estimate_lake_depth_2d,
    rasterize_ne_urban_mask,
    seasonal_greenness,
)

try:
    from netCDF4 import Dataset
except ImportError:
    import ctypes
    import ctypes.util

    def _load_libnetcdf():
        candidates = [
            "/opt/homebrew/opt/netcdf/lib/libnetcdf.dylib",
            "/usr/local/opt/netcdf/lib/libnetcdf.dylib",
            "/usr/lib/x86_64-linux-gnu/libnetcdf.so",
            "/usr/lib/aarch64-linux-gnu/libnetcdf.so",
            ctypes.util.find_library("netcdf"),
        ]
        for path in candidates:
            if not path:
                continue
            try:
                return ctypes.CDLL(path)
            except OSError:
                continue
        return None

    _LIBNC = _load_libnetcdf()

    if _LIBNC is not None:
        _NC_INT = 4
        _NC_FLOAT = 5
        _NC_DOUBLE = 6
        _NC_CLOBBER = 0x0000
        _NC_NETCDF4 = 0x1000
        _NC_GLOBAL = -1

        class _CtypesNC4Var:
            def __init__(self, ds, varid: int, dtype_code: int, shape: tuple[int, ...]):
                self._ds = ds
                self._varid = varid
                self._dtype_code = dtype_code
                self._shape = shape

            def __setitem__(self, key, value) -> None:
                self._ds._ensure_data_mode()
                if self._dtype_code == _NC_FLOAT:
                    arr = np.ascontiguousarray(value, dtype=np.float32)
                    c_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    put_all = _LIBNC.nc_put_var_float
                    put_slice = _LIBNC.nc_put_vara_float
                else:
                    arr = np.ascontiguousarray(value, dtype=np.float64)
                    c_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                    put_all = _LIBNC.nc_put_var_double
                    put_slice = _LIBNC.nc_put_vara_double

                if isinstance(key, slice) and key == slice(None):
                    rc = put_all(ctypes.c_int(self._ds._ncid), ctypes.c_int(self._varid), c_ptr)
                elif isinstance(key, int):
                    ndim = len(self._shape)
                    start = (ctypes.c_size_t * ndim)(key, *([0] * (ndim - 1)))
                    count = (ctypes.c_size_t * ndim)(1, *self._shape[1:])
                    rc = put_slice(
                        ctypes.c_int(self._ds._ncid), ctypes.c_int(self._varid), start, count, c_ptr
                    )
                else:
                    raise TypeError(f"Unsupported slice key in ctypes NetCDF4 writer: {key!r}")
                if rc != 0:
                    raise RuntimeError(f"libnetcdf write error (rc={rc})")

        class _CtypesNC4Dataset:
            """Zero-dependency ctypes fallback wrapping system libnetcdf when netCDF4 wheel is absent."""

            def __init__(self, path: str, mode: str = "w", format: str = "NETCDF4"):
                if mode != "w":
                    raise RuntimeError("ctypes NetCDF4 fallback only supports write mode 'w'")
                ncid = ctypes.c_int(-1)
                rc = _LIBNC.nc_create(
                    path.encode("utf-8"),
                    ctypes.c_int(_NC_NETCDF4 | _NC_CLOBBER),
                    ctypes.byref(ncid),
                )
                if rc != 0:
                    raise RuntimeError(f"nc_create failed for {path} (rc={rc})")
                object.__setattr__(self, "_ncid", ncid.value)
                object.__setattr__(self, "_dims", {})
                object.__setattr__(self, "_dim_lens", {})
                object.__setattr__(self, "_in_define", True)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                self.close()

            def _ensure_data_mode(self) -> None:
                if self._in_define:
                    rc = _LIBNC.nc_enddef(ctypes.c_int(self._ncid))
                    if rc != 0:
                        raise RuntimeError(f"nc_enddef failed (rc={rc})")
                    object.__setattr__(self, "_in_define", False)

            def createDimension(self, name: str, size: int) -> None:
                dimid = ctypes.c_int(-1)
                rc = _LIBNC.nc_def_dim(
                    ctypes.c_int(self._ncid),
                    name.encode("utf-8"),
                    ctypes.c_size_t(int(size)),
                    ctypes.byref(dimid),
                )
                if rc != 0:
                    raise RuntimeError(f"nc_def_dim failed for {name} (rc={rc})")
                self._dims[name] = dimid.value
                self._dim_lens[name] = int(size)

            def createVariable(
                self, name: str, dtype: str, dims: tuple[str, ...], zlib: bool = False, complevel: int = 0
            ) -> _CtypesNC4Var:
                code = _NC_FLOAT if dtype in ("f4", "float32") else _NC_DOUBLE
                dim_arr = (ctypes.c_int * len(dims))(*[self._dims[d] for d in dims])
                varid = ctypes.c_int(-1)
                rc = _LIBNC.nc_def_var(
                    ctypes.c_int(self._ncid),
                    name.encode("utf-8"),
                    ctypes.c_int(code),
                    ctypes.c_int(len(dims)),
                    dim_arr,
                    ctypes.byref(varid),
                )
                if rc != 0:
                    raise RuntimeError(f"nc_def_var failed for {name} (rc={rc})")
                if zlib and complevel > 0:
                    _LIBNC.nc_def_var_deflate(
                        ctypes.c_int(self._ncid),
                        varid,
                        ctypes.c_int(1),
                        ctypes.c_int(1),
                        ctypes.c_int(int(complevel)),
                    )
                shape = tuple(self._dim_lens[d] for d in dims)
                return _CtypesNC4Var(self, varid.value, code, shape)

            def __setattr__(self, name: str, value) -> None:
                if name.startswith("_"):
                    object.__setattr__(self, name, value)
                    return
                if isinstance(value, str):
                    enc = value.encode("utf-8")
                    rc = _LIBNC.nc_put_att_text(
                        ctypes.c_int(self._ncid),
                        ctypes.c_int(_NC_GLOBAL),
                        name.encode("utf-8"),
                        ctypes.c_size_t(len(enc)),
                        enc,
                    )
                elif isinstance(value, int):
                    v = ctypes.c_int(value)
                    rc = _LIBNC.nc_put_att_int(
                        ctypes.c_int(self._ncid),
                        ctypes.c_int(_NC_GLOBAL),
                        name.encode("utf-8"),
                        ctypes.c_int(_NC_INT),
                        ctypes.c_size_t(1),
                        ctypes.byref(v),
                    )
                else:
                    v = ctypes.c_double(float(value))
                    rc = _LIBNC.nc_put_att_double(
                        ctypes.c_int(self._ncid),
                        ctypes.c_int(_NC_GLOBAL),
                        name.encode("utf-8"),
                        ctypes.c_int(_NC_DOUBLE),
                        ctypes.c_size_t(1),
                        ctypes.byref(v),
                    )
                if rc != 0:
                    raise RuntimeError(f"nc_put_att failed for {name} (rc={rc})")

            def close(self) -> None:
                if self._ncid >= 0:
                    _LIBNC.nc_close(ctypes.c_int(self._ncid))
                    object.__setattr__(self, "_ncid", -1)

        Dataset = _CtypesNC4Dataset
    else:
        Dataset = None


def derive_v5_static_geo_fields(
    lat: np.ndarray,
    lon: np.ndarray,
    land_mask: np.ndarray,
    h_topo: np.ndarray,
    geo: dict[str, np.ndarray] | None = None,
    *,
    cycle_utc: datetime | None = None,
    cache_dir: str | Path | None = None,
    proj: LambertConformalProjection | None = None,
    dx: float | None = None,
    dy: float | None = None,
) -> dict[str, np.ndarray]:
    """Ensure all 5 ECHO v5 surface static geography fields are present and physically bounded.

    Produces (float32, shape (ny, nx)):
      - gvf         : green vegetation fraction in [0, 1] (0 on water)
      - forest_frac : forest canopy fraction in [0, 1] (0 on water, forest_frac + urban_frac <= 1)
      - urban_frac  : urban impervious fraction in [0, 1] (0 on water)
      - lake_depth  : FLake-lite water column depth [m] (0 on land & ocean, [2, 250] on enclosed inland lakes)
      - soil_type   : USDA 12-class soil texture ID (0 on water, 1..12 on land)
    """
    src = dict(geo) if geo else {}
    lm = np.asarray(land_mask, dtype=np.float32)
    # v5.4.0: populate land-tile properties on all cells with land_mask > 0.01
    # while preserving lake_depth topological separation on water-dominant cells (lm < 0.5).
    water = lm <= np.float32(0.01)
    water_lake = lm < np.float32(0.5)
    ht = np.asarray(h_topo, dtype=np.float32)

    if (
        "urban_frac" not in src
        and "urban_mask" not in src
        and proj is not None
        and dx is not None
        and dy is not None
    ):
        cdir = Path(cache_dir) if cache_dir is not None else (Path(__file__).resolve().parent / ".static_geo")
        try:
            ny, nx = lm.shape
            urb_mask = rasterize_ne_urban_mask(proj, nx, ny, float(dx), float(dy), cdir)
            if np.any(urb_mask > 0.0):
                src["urban_mask"] = urb_mask
        except Exception:
            pass

    if not all(k in src for k in ("forest_frac", "urban_frac", "lake_depth")):
        bio = classify_na_biome_surface_params(
            lat, lon, lm, ht,
            sigma_h=src.get("sigma_h"),
            urban_mask=src.get("urban_mask"),
            driver_albedo=src.get("albedo_land"),
            snow_swe=src.get("snow_swe"),
            cache_dir=cache_dir,
            cycle_utc=cycle_utc,
        )
    else:
        bio = {}

    urban_frac = np.clip(
        np.asarray(src.get("urban_frac", bio.get("urban_frac", np.zeros_like(lm))), dtype=np.float32),
        0.0, 1.0,
    )
    urban_frac = np.where(water, np.float32(0.0), urban_frac).astype(np.float32)

    forest_raw = np.clip(
        np.asarray(src.get("forest_frac", bio.get("forest_frac", np.zeros_like(lm))), dtype=np.float32),
        0.0, 1.0,
    )
    forest_frac = np.where(water, np.float32(0.0), np.minimum(forest_raw, np.float32(1.0) - urban_frac)).astype(np.float32)

    if "lake_depth" in src:
        lake_depth = np.asarray(src["lake_depth"], dtype=np.float32)
    elif "lake_depth" in bio:
        lake_depth = np.asarray(bio["lake_depth"], dtype=np.float32)
    else:
        lake_depth = estimate_lake_depth_2d(lat, lon, lm, h_topo=ht)
    lake_depth = np.where(
        water_lake & (lake_depth > np.float32(0.0)),
        np.clip(lake_depth, 2.0, 250.0),
        np.float32(0.0),
    ).astype(np.float32)

    if "gvf" in src:
        gvf = np.clip(np.asarray(src["gvf"], dtype=np.float32), 0.0, 1.0)
    elif "veg_frac" in src:
        gvf = np.clip(np.asarray(src["veg_frac"], dtype=np.float32), 0.0, 1.0)
    elif "veg_frac" in bio:
        gvf = np.clip(np.asarray(bio["veg_frac"], dtype=np.float32), 0.0, 1.0)
    else:
        g_seas = seasonal_greenness(lat, cycle_utc)
        soil_a = np.asarray(src.get("soil_avail", bio.get("soil_avail", np.full_like(lm, 0.45))), dtype=np.float32)
        gvf = np.clip(
            (0.15 + 0.65 * g_seas) * (0.45 + 0.55 * np.clip(soil_a / 0.55, 0.15, 1.0)) * (1.0 - 0.80 * urban_frac)
            + 0.25 * forest_frac,
            0.02, 0.95,
        ).astype(np.float32)
    gvf = np.where(water, np.float32(0.0), gvf).astype(np.float32)

    # Map physical land surface properties to Cosby (1984) / Noah-MP USDA 12-class soil texture
    # as fallback for drivers without native soil texture or coastal/missing driver cells:
    # 2=Loamy sand (arid), 3=Sandy loam (semi-arid/alpine), 4=Silt loam (plains/crops),
    # 6=Loam (forest/mixed), 8=Silty clay loam (moist/wetland)
    soil_a = np.asarray(src.get("soil_avail", bio.get("soil_avail", np.full_like(lm, 0.45))), dtype=np.float32)
    alb = np.asarray(src.get("albedo_land", bio.get("albedo_land", np.full_like(lm, 0.19))), dtype=np.float32)
    st_fallback = np.full_like(lm, 4.0, dtype=np.float32)  # Default 4 = Silt loam
    st_fallback = np.where(forest_frac >= 0.45, np.float32(6.0), st_fallback)
    st_fallback = np.where(soil_a >= 0.68, np.float32(8.0), st_fallback)
    st_fallback = np.where((soil_a <= 0.26) | (ht >= 2200.0), np.float32(3.0), st_fallback)
    st_fallback = np.where((soil_a <= 0.14) | (alb >= 0.26), np.float32(2.0), st_fallback)

    if "soil_type" in src:
        raw_st = np.asarray(src["soil_type"], dtype=np.float32)
        fin_st = np.isfinite(raw_st)
        r = np.rint(np.where(fin_st, raw_st, np.float32(0.0))).astype(np.float32)
        valid_st = fin_st & (r >= np.float32(1.0)) & (r <= np.float32(12.0))
        soil_type = np.where(water, np.float32(0.0), np.where(valid_st, r, st_fallback)).astype(np.float32)
    else:
        soil_type = np.where(water, np.float32(0.0), st_fallback).astype(np.float32)

    return {
        "gvf": gvf,
        "forest_frac": forest_frac,
        "urban_frac": urban_frac,
        "lake_depth": lake_depth,
        "soil_type": soil_type,
    }


def _nearest_land_neighbor_indices(
    land_src_mask: np.ndarray,
    max_iters: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (src_j, src_i) nearest-land indices for every cell (scipy EDT or pure-NumPy 8-nbr dilation)."""
    src = np.asarray(land_src_mask, dtype=bool)
    ny, nx = src.shape
    jj0, ii0 = np.meshgrid(np.arange(ny, dtype=np.int32), np.arange(nx, dtype=np.int32), indexing="ij")
    if not np.any(src) or np.all(src):
        return jj0, ii0
    try:
        from scipy.ndimage import distance_transform_edt
        inds = distance_transform_edt(~src, return_distances=False, return_indices=True)
        return inds[0].astype(np.int32), inds[1].astype(np.int32)
    except Exception:
        pass
    # Pure-NumPy 8-neighbor iterative index dilation (exact for coastal strips within max_iters cells)
    filled = src.copy()
    best_j = jj0.copy()
    best_i = ii0.copy()
    for _ in range(max_iters):
        if np.all(filled):
            break
        pf = np.pad(filled, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        pj = np.pad(best_j, ((1, 1), (1, 1)), mode="edge")
        pi = np.pad(best_i, ((1, 1), (1, 1)), mode="edge")
        new_f = filled.copy()
        new_j = best_j.copy()
        new_i = best_i.copy()
        # Orthogonal neighbors first, then diagonals
        for dj, di in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            sl_y = slice(1 + dj, 1 + dj + ny)
            sl_x = slice(1 + di, 1 + di + nx)
            take = (~new_f) & pf[sl_y, sl_x]
            if np.any(take):
                new_f[take] = True
                new_j[take] = pj[sl_y, sl_x][take]
                new_i[take] = pi[sl_y, sl_x][take]
        if np.array_equal(new_f, filled):
            break
        filled, best_j, best_i = new_f, new_j, new_i
    return best_j, best_i


def populate_fractional_coastal_land_tiles(
    fields: dict[str, Any],
    *,
    ref_land_mask: np.ndarray | None = None,
) -> int:
    """Populate land-tile properties on all fractional coastal cells (land_mask > 0.01).

    For cells with `land_mask > 0.01` that lack core land properties (e.g. newly fractional
    coastal pixels with `0.01 < land_mask < 0.5`, or water-sentinel soil/static values from
    coarse drivers), fills from the nearest core land neighbor (`land_mask >= 0.5`, or
    `ref_land_mask >= 0.5` when upgrading a cached binary mask).
    Strictly preserves open-water pixels (`land_mask <= 0.01`) bit-for-bit.
    """
    if "land_mask" not in fields:
        return 0
    lm = np.asarray(fields["land_mask"], dtype=np.float32)
    has_land = lm > np.float32(0.01)
    core_land = (
        (np.asarray(ref_land_mask, dtype=np.float32) >= np.float32(0.5))
        if ref_land_mask is not None
        else (lm >= np.float32(0.5))
    )
    newly_coastal = has_land & (~core_land)
    if not np.any(core_land):
        return 0
    if not np.any(newly_coastal) and ref_land_mask is not None:
        return 0

    src_j, src_i = _nearest_land_neighbor_indices(core_land)
    n_updated = int(np.sum(newly_coastal))

    # 2D static land-tile properties: fill newly fractional pixels + any water-sentinel gaps on has_land
    static_sentinel_checks: dict[str, Any] = {
        "z0_land": lambda a: (~np.isfinite(a)) | (a <= np.float32(0.002)),
        "albedo_land": lambda a: (~np.isfinite(a)) | (a <= np.float32(0.09)),
        "emiss_land": lambda a: (~np.isfinite(a)) | (a < np.float32(0.85)) | (a > np.float32(0.995)),
        "soil_avail": lambda a: (~np.isfinite(a)) | (a >= np.float32(0.99)) | (a <= np.float32(0.0)),
        "gvf": lambda a: (~np.isfinite(a)) | (a < np.float32(0.0)),
        "forest_frac": lambda a: (~np.isfinite(a)) | (a < np.float32(0.0)),
        "urban_frac": lambda a: (~np.isfinite(a)) | (a < np.float32(0.0)),
        "soil_type": lambda a: (~np.isfinite(a)) | (a < np.float32(0.5)),
    }
    force_newly = ref_land_mask is not None
    for k, bad_fn in static_sentinel_checks.items():
        if k not in fields:
            continue
        arr = np.asarray(fields[k], dtype=np.float32).copy()
        fill_mask = (newly_coastal if force_newly else np.zeros_like(has_land)) | (has_land & bad_fn(arr))
        if np.any(fill_mask):
            arr[fill_mask] = arr[src_j[fill_mask], src_i[fill_mask]]
            if k == "soil_type":
                arr = np.where(has_land & (arr < np.float32(0.5)), np.float32(4.0), arr).astype(np.float32)
            fields[k] = arr

    # Keep forest_frac + urban_frac <= 1.0 on all land-bearing cells
    if "forest_frac" in fields and "urban_frac" in fields:
        uf = np.clip(np.asarray(fields["urban_frac"], dtype=np.float32), 0.0, 1.0)
        ff = np.clip(np.asarray(fields["forest_frac"], dtype=np.float32), 0.0, 1.0)
        fields["forest_frac"] = np.where(has_land, np.minimum(ff, np.float32(1.0) - uf), np.float32(0.0)).astype(np.float32)

    # Land-tile skin temperature on newly fractional coastal cells (sst holds the water tile temp!)
    if "t_skin" in fields and np.any(newly_coastal):
        ts = np.asarray(fields["t_skin"], dtype=np.float32).copy()
        ts_fill = newly_coastal | (has_land & ((~np.isfinite(ts)) | (ts < np.float32(150.0)) | (ts > np.float32(360.0))))
        if np.any(ts_fill):
            ts[ts_fill] = ts[src_j[ts_fill], src_i[ts_fill]]
            fields["t_skin"] = ts

    # 3D multi-layer soil state (t_soil, q_soil) on newly fractional coastal pixels & driver-water gaps
    if "t_soil" in fields:
        t_soil = np.asarray(fields["t_soil"], dtype=np.float32).copy()
        if t_soil.ndim == 3:
            bad_ts = (~np.isfinite(t_soil[0])) | (t_soil[0] < np.float32(150.0)) | (t_soil[0] > np.float32(360.0))
            fill_ts = newly_coastal | (has_land & bad_ts)
            if np.any(fill_ts):
                for lvl in range(t_soil.shape[0]):
                    t_soil[lvl, fill_ts] = t_soil[lvl, src_j[fill_ts], src_i[fill_ts]]
                fields["t_soil"] = t_soil

    if "q_soil" in fields:
        q_soil = np.asarray(fields["q_soil"], dtype=np.float32).copy()
        if q_soil.ndim == 3:
            bad_qs = (~np.isfinite(q_soil[0])) | (q_soil[0] <= np.float32(0.01)) | (q_soil[0] >= np.float32(0.95))
            fill_qs = newly_coastal | (has_land & bad_qs)
            if np.any(fill_qs):
                for lvl in range(q_soil.shape[0]):
                    q_soil[lvl, fill_qs] = q_soil[lvl, src_j[fill_qs], src_i[fill_qs]]
                fields["q_soil"] = q_soil

    return n_updated


def anchor_low_level_qv_to_q2m(
    qv: np.ndarray,
    theta: np.ndarray,
    p_sfc: np.ndarray,
    z_s_3d: np.ndarray,
    h_topo: np.ndarray,
    q2m: np.ndarray,
    *,
    scale_m: float = 480.0,
    top_m: float = 1100.0,
    max_rh: float = 0.98,
) -> np.ndarray:
    """Smoothly anchor lowest-level qv (z_agl < top_m) to driver 2 m specific humidity q2m.

    Coarse isobaric pressure-level spacing near the surface (e.g., ECMWF 1000/925/850/700 hPa)
    can leave qv[0..5] ~0.2-0.3 g/kg drier than driver 2m dewpoint over complex terrain.
    Blends qv toward min(q2m, max_rh * qsat(T_k, p_k)) using a C0-smooth taper
    w(z) = exp(-z / scale_m) * max(0, 1 - z / top_m), leaving z_agl >= top_m untouched.
    """
    out = np.asarray(qv, dtype=np.float32).copy()
    q2 = np.asarray(q2m, dtype=np.float64)
    valid = np.isfinite(q2) & (q2 > 1.0e-6) & (q2 < 0.05)
    if not np.any(valid):
        return out
    ht = np.asarray(h_topo, dtype=np.float64)
    ps = np.clip(np.asarray(p_sfc, dtype=np.float64), 30000.0, 120000.0)
    pi_sfc = (ps / 100000.0) ** (287.05 / 1004.5)
    g_cp = 9.80665 / 1004.5
    cp_rd = 1004.5 / 287.05

    for k in range(out.shape[0]):
        z_agl = np.maximum(0.0, np.asarray(z_s_3d[k], dtype=np.float64) - ht)
        if float(np.min(z_agl)) >= top_m:
            break
        w = np.where(
            valid & (z_agl < top_m),
            np.exp(-z_agl / scale_m) * np.clip(1.0 - z_agl / top_m, 0.0, 1.0),
            0.0,
        )
        if not np.any(w > 0.0):
            continue
        th_k = np.maximum(150.0, np.asarray(theta[k], dtype=np.float64))
        pi_k = np.maximum(0.2, pi_sfc - g_cp * z_agl / th_k)
        p_k = 100000.0 * (pi_k ** cp_rd)
        T_k = th_k * pi_k
        # Bolton saturation vapor pressure over water/ice blended cleanly at T0
        tc = T_k - 273.15
        es = np.where(
            tc >= 0.0,
            611.2 * np.exp(17.67 * tc / (tc + 243.5)),
            611.2 * np.exp(22.46 * tc / (tc + 272.62)),
        )
        qsat_k = 0.62198 * es / np.maximum(1000.0, p_k - 0.378 * es)
        q_tgt = np.maximum(0.0, np.minimum(np.clip(q2, 1.0e-6, 0.05), max_rh * qsat_k))
        qv_k = np.asarray(out[k], dtype=np.float64)
        out[k] = np.where(w > 0.0, (1.0 - w) * qv_k + w * q_tgt, qv_k).astype(np.float32)
    return out


def condition_snow_skin_and_topsoil(
    fields: dict[str, Any],
    water: np.ndarray,
    t_skin_init: np.ndarray,
    t2m_init: np.ndarray,
    sst_use: np.ndarray,
) -> None:
    """Cap warm sub-snow t_soil[0] and t_skin at 273.15 K without pre-freezing thawed sub-snow soil.

    Over snowpack, only cap warm t_soil[0] (> 273.15 K) down to 273.15 K on the snow-covered
    fraction (preserving the ~0 C sub-snow geothermal soil buffer and never pulling sub-snow
    t_soil[0] down to cold snow-crust/air temperature!). Guard t_skin symmetrically with the
    < t2m - 1.5 K halfway blend before applying the <= 273.15 K melting cap over snowpack.
    On snow-free land (f_sn == 0), strictly preserve driver radiative t_skin_init and t_soil[0].
    """
    if "snow_swe" not in fields or "t_soil" not in fields:
        return
    land = ~water
    # v5.4.3 (#369 F3): Sync snowpack fractional cover swe / 40.0 with surface_column.hpp & pbl_tke.cpp.
    f_sn = np.clip(np.asarray(fields["snow_swe"], dtype=np.float32) / np.float32(40.0), 0.0, 1.0)
    t_soil_adj = np.asarray(fields["t_soil"], dtype=np.float32).copy()
    ts0 = t_soil_adj[0]
    cap_soil = land & (f_sn > np.float32(0.0)) & (ts0 > np.float32(273.15))
    t_soil_adj[0] = np.where(
        cap_soil,
        (np.float32(1.0) - f_sn) * ts0 + f_sn * np.float32(273.15),
        ts0,
    ).astype(np.float32)
    fields["t_soil"] = t_soil_adj

    t_sn_ref = np.minimum(np.float32(273.15), np.asarray(t2m_init, dtype=np.float32))
    t_skin_init = np.asarray(t_skin_init, dtype=np.float32)
    t_skin_guard = np.where(
        land & (f_sn > np.float32(0.0)) & (t_skin_init < (t_sn_ref - np.float32(1.5))),
        np.float32(0.5) * (t_skin_init + t_sn_ref),
        t_skin_init,
    ).astype(np.float32)
    t_sn_top = np.minimum(np.float32(273.15), t_skin_guard)
    fields["t_skin"] = np.where(
        water,
        np.asarray(sst_use, dtype=np.float32),
        (1.0 - f_sn) * t_skin_init + f_sn * t_sn_top,
    ).astype(np.float32)


def write_echo_init(path: Path, preset, fields: dict, *, dataset_cls=None) -> None:
    ds_opener = dataset_cls if dataset_cls is not None else Dataset
    if ds_opener is None:
        raise RuntimeError("netCDF4 package is required to write echo_init.nc")
    use_atomic = (dataset_cls is None)
    write_path = path.with_name(f"{path.name}.tmp.{os.getpid()}") if use_atomic else path
    try:
        with ds_opener(str(write_path), "w", format="NETCDF4") as nc:
            nc.createDimension("z", preset.nz)
            nc.createDimension("y", preset.ny)
            nc.createDimension("x", preset.nx)

            nc.dx = float(preset.dx)
            nc.dy = float(preset.dy)
            nc.z_top = float(preset.z_top)
            nc.dz_stretch = float(preset.dz_stretch)
            nc.ref_lat = float(preset.ref_lat)
            nc.ref_lon = float(preset.ref_lon)
            nc.truelat1 = float(preset.truelat1)
            nc.truelat2 = float(preset.truelat2)
            nc.day_of_year = float(fields["day_of_year"])
            nc.utc_hour = float(fields["utc_hour"])
            nc.p_sfc_ref = 100000.0
            nc.valid_time_utc = str(fields["valid_time_utc"])
            nc.source_model = str(fields["source_model"])
            nc.v532_snow_init = 1
            nc.v536_snow_init = 1
            nc.v537_init_repaired = 1
            nc.v538_init_repaired = 1
            nc.v539_init_repaired = 1
            nc.v540_grid_z10 = 1
            nc.v540_init_repaired = 1
            nc.v541_init_repaired = 1
            if int(fields.get("v537_smap_stamped", 0)) == 1:
                nc.v537_smap_stamped = 1
            if int(fields.get("echo_qv_anchored_deep", 0)) == 1:
                nc.echo_qv_anchored_deep = 1
            if int(fields.get("echo_htessel_qsoil_calibrated", 0)) == 1:
                nc.echo_htessel_qsoil_calibrated = 1
            if int(fields.get("v534_coastal_mask", 1)) == 1:
                nc.v534_coastal_mask = 1
            if int(fields.get("v535_binary_coast", 0)) == 1 and int(fields.get("v534_coastal_mask", 1)) != 1:
                nc.v535_binary_coast = 1

            for v3 in ("u", "v", "theta", "qv", "pi_p", "q_smoke"):
                if v3 in fields:
                    var = nc.createVariable(v3, "f4", ("z", "y", "x"))
                    var[:] = fields[v3].astype(np.float32)

            for v2 in (
                "h_topo", "sigma_h", "land_mask", "sst", "ice_frac", "p_sfc",
                "z0_land", "albedo_land", "emiss_land", "soil_avail",
                "slope_x", "slope_y", "sky_view",
                "gvf", "forest_frac", "urban_frac", "lake_depth", "soil_type",
                "snow_swe", "snow_depth", "snow_cover", "t_snow0", "t_snow1",
                "t_lake_ml", "h_ice", "t_skin", "t2m", "q2m", "u10m", "v10m",
            ):
                if v2 in fields:
                    var = nc.createVariable(v2, "f4", ("y", "x"))
                    var[:] = fields[v2].astype(np.float32)

            if "t_soil" in fields or "q_soil" in fields:
                nc.createDimension("soil", 4)
                for vs in ("t_soil", "q_soil"):
                    if vs in fields:
                        var = nc.createVariable(vs, "f4", ("soil", "y", "x"))
                        var[:] = fields[vs].astype(np.float32)
        if use_atomic:
            if path.is_symlink():
                path.unlink()
            write_path.replace(path)
    except BaseException:
        if use_atomic:
            write_path.unlink(missing_ok=True)
        raise


def stamp_v5_static_geo(
    init_nc: str | Path,
    *,
    cache_dir: str | Path | None = None,
    dataset_cls=None,
) -> dict[str, Any]:
    """Stamp real ECHO v5 static geo fields (gvf, forest_frac, urban_frac, lake_depth, soil_type) into an existing echo_init.nc."""
    ds_opener = dataset_cls if dataset_cls is not None else Dataset
    if ds_opener is None:
        raise RuntimeError("netCDF4 package is required to stamp echo_init.nc")
    p = Path(init_nc)
    with ds_opener(str(p), "r+") as nc:
        dim_y = nc.dimensions["y"]
        dim_x = nc.dimensions["x"]
        ny = int(dim_y) if isinstance(dim_y, (int, np.integer)) else len(dim_y)
        nx = int(dim_x) if isinstance(dim_x, (int, np.integer)) else len(dim_x)
        dx = float(getattr(nc, "dx", 2000.0))
        dy = float(getattr(nc, "dy", dx))
        ref_lat = float(getattr(nc, "ref_lat", 35.5))
        ref_lon = float(getattr(nc, "ref_lon", -95.0))
        truelat1 = float(getattr(nc, "truelat1", 30.0))
        truelat2 = float(getattr(nc, "truelat2", 42.0))
        vt_str = str(getattr(nc, "valid_time_utc", "") or "")
        cycle_utc: datetime | None = None
        if vt_str:
            try:
                cycle_utc = datetime.fromisoformat(vt_str.replace("Z", "+00:00"))
            except ValueError:
                cycle_utc = None

        proj = LambertConformalProjection(ref_lat, ref_lon, truelat1, truelat2)
        x_1d = (np.arange(nx, dtype=np.float64) + 0.5) * dx - 0.5 * nx * dx
        y_1d = (np.arange(ny, dtype=np.float64) + 0.5) * dy - 0.5 * ny * dy
        xm, ym = np.meshgrid(x_1d, y_1d)
        lat_2d, lon_2d = proj.xy_to_latlon(xm, ym)

        land_mask = np.asarray(nc.variables["land_mask"][:], dtype=np.float32)
        h_topo = np.asarray(nc.variables["h_topo"][:], dtype=np.float32)
        existing_geo: dict[str, np.ndarray] = {}
        for opt_k in ("albedo_land", "soil_avail", "z0_land", "snow_swe"):
            if opt_k in nc.variables:
                existing_geo[opt_k] = np.asarray(nc.variables[opt_k][:], dtype=np.float32)
        cdir = Path(cache_dir) if cache_dir is not None else (Path(__file__).resolve().parent / ".static_geo")
        try:
            urb_mask = rasterize_ne_urban_mask(proj, nx, ny, dx, dy, cdir)
            if np.any(urb_mask > 0.0):
                existing_geo["urban_mask"] = urb_mask
        except Exception:
            pass

        v5_fields = derive_v5_static_geo_fields(
            lat_2d.astype(np.float32),
            lon_2d.astype(np.float32),
            land_mask,
            h_topo,
            geo=existing_geo,
            cycle_utc=cycle_utc,
            cache_dir=cache_dir,
            proj=proj,
            dx=dx,
            dy=dy,
        )
        for name, arr in v5_fields.items():
            var = nc.variables[name] if name in nc.variables else nc.createVariable(name, "f4", ("y", "x"))
            var[:] = arr.astype(np.float32)

    return {
        "path": str(p),
        "shape": (int(ny), int(nx)),
        "variables": sorted(v5_fields.keys()),
        "gvf_mean_land": float(np.mean(v5_fields["gvf"][land_mask >= 0.5])) if np.any(land_mask >= 0.5) else 0.0,
        "forest_mean_land": float(np.mean(v5_fields["forest_frac"][land_mask >= 0.5])) if np.any(land_mask >= 0.5) else 0.0,
        "urban_max": float(np.max(v5_fields["urban_frac"])),
        "lake_depth_max": float(np.max(v5_fields["lake_depth"])),
    }


def collect_wave2_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime,
    *,
    fetch_gps_ipw: bool = False,
    fetch_mesonets: bool = False,
    fetch_goes_abi: bool = False,
    synoptic_token: str | None = None,
) -> list[dict]:
    """Collect optional Wave 2 high-impact observations (GPS-IPW, Mesonets/RWIS, GOES ABI radiances)."""
    rows: list[dict] = []
    if fetch_gps_ipw:
        try:
            ipw = fetch_gps_ipw_obs(bbox, cycle_utc=cycle_utc)
            rows.extend(ipw)
            if ipw:
                print(f"[echo-prep] Fetched {len(ipw)} GPS-IPW column water vapor observations")
        except Exception as exc:
            print(f"[echo-prep] Warning: GPS-IPW fetch failed ({exc})")
    if fetch_mesonets:
        try:
            meso = fetch_mesonet_obs(bbox, cycle_utc=cycle_utc, synoptic_token=synoptic_token)
            rows.extend(meso)
            if meso:
                print(f"[echo-prep] Fetched {len(meso)} QA-passed Mesonet/RWIS observations")
        except Exception as exc:
            print(f"[echo-prep] Warning: Mesonet fetch failed ({exc})")
    if fetch_goes_abi:
        try:
            abi = fetch_goes_abi_radiance_obs(bbox, cycle_utc=cycle_utc)
            rows.extend(abi)
            if abi:
                print(f"[echo-prep] Fetched {len(abi)} GOES ABI WV/IR radiance observations")
        except Exception as exc:
            print(f"[echo-prep] Warning: GOES ABI radiance fetch failed ({exc})")
    return rows


def collect_wave5_sat_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime,
    *,
    fetch_gpsro: bool = True,
    fetch_microwave: bool = True,
    gpsro_files: list[str | Path] | None = None,
    microwave_files: list[str | Path] | None = None,
    cache_dir: str | Path | None = None,
) -> list[dict]:
    """Collect Wave 5.1 public satellite sounder observations (COSMIC-2/NESDIS GPS-RO + JPSS ATMS / GPM GMI)."""
    rows: list[dict] = []
    if fetch_gpsro:
        try:
            ro = fetch_gpsro_obs(bbox, cycle_utc=cycle_utc, local_files=gpsro_files, cache_dir=cache_dir)
            rows.extend(ro)
            if ro:
                print(f"[echo-prep] Fetched {len(ro)} COSMIC-2/NESDIS GPS-RO bending-angle observations")
        except Exception as exc:
            print(f"[echo-prep] Warning: GPS-RO fetch failed ({exc})")
    if fetch_microwave:
        try:
            mw = fetch_microwave_obs(bbox, cycle_utc=cycle_utc, local_files=microwave_files, cache_dir=cache_dir)
            rows.extend(mw)
            if mw:
                print(f"[echo-prep] Fetched {len(mw)} polar-orbiter microwave ATMS/GMI observations")
        except Exception as exc:
            print(f"[echo-prep] Warning: Microwave ATMS/GMI fetch failed ({exc})")
    return rows


def write_echo_lbc(path: Path, preset, times_s: list[float], slices: list[dict[str, np.ndarray]]) -> None:
    if Dataset is None:
        raise RuntimeError("netCDF4 package is required to write echo_lbc.nc")
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with Dataset(str(tmp_path), "w", format="NETCDF4") as nc:
            nc.createDimension("time", len(times_s))
            nc.createDimension("z", preset.nz)
            nc.createDimension("y", preset.ny)
            nc.createDimension("x", preset.nx)
            nc.z_top = float(preset.z_top)
            nc.dz_stretch = float(preset.dz_stretch)
            nc.v540_grid_z10 = 1

            vt = nc.createVariable("time_s", "f8", ("time",))
            vt[:] = np.asarray(times_s, dtype=np.float64)

            lbc_vars = ("u", "v", "theta", "qv", "pi_p") if (slices and all("pi_p" in sl for sl in slices)) else ("u", "v", "theta", "qv")
            for name in lbc_vars:
                var = nc.createVariable(name, "f4", ("time", "z", "y", "x"))
                for ti, sl in enumerate(slices):
                    arr = np.asarray(sl[name], dtype=np.float32)
                    if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) >= 1.0e10:
                        raise ValueError(f"Non-finite or fill value in LBC '{name}' slice {ti}")
                    var[ti] = arr
        if path.is_symlink():
            path.unlink()
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _conform_compact_lbc_slice_rim(
    pk: dict[str, Any],
    target_n_rim: int,
    ny_e: int,
    nx_e: int,
) -> dict[str, Any]:
    """Conform a compact LBC slice (`nr <= target_n_rim` or `nr > target_n_rim`) to `target_n_rim`.

    When reusing cached `n_rim = 4` slices alongside `davies_width = 24` (`target_n_rim = 24`),
    preserves the outer `0..nr-1` full-res 2 km cells bit-for-bit and smoothly bilinearly prolongates
    `{var}_syn` onto `d = nr..target_n_rim-1` (matching C++ `RawCompactLBC::sample` with 0 ValueError).
    """
    nr = int(pk.get("n_rim", 0))
    tgt = max(0, min(int(target_n_rim), min(int(ny_e), int(nx_e))))
    if nr == tgt:
        return pk

    out: dict[str, Any] = dict(pk)
    out["n_rim"] = np.int32(tgt)
    nxs = int(pk["nx_syn"])
    nys = int(pk["ny_syn"])
    vnames = [
        k[:-4]
        for k, v in pk.items()
        if k.endswith("_syn") and k not in ("nx_syn", "ny_syn") and np.ndim(v) == 3
    ]

    if tgt == 0:
        for vn in vnames:
            for side in ("west", "east", "south", "north"):
                out.pop(f"{vn}_{side}", None)
        return out

    if nr > tgt:
        for vn in vnames:
            out[f"{vn}_west"] = np.asarray(pk[f"{vn}_west"][:, :, :tgt], dtype=np.float32).copy()
            out[f"{vn}_east"] = np.asarray(pk[f"{vn}_east"][:, :, nr - tgt :], dtype=np.float32).copy()
            out[f"{vn}_south"] = np.asarray(pk[f"{vn}_south"][:, :tgt, :], dtype=np.float32).copy()
            out[f"{vn}_north"] = np.asarray(pk[f"{vn}_north"][:, nr - tgt :, :], dtype=np.float32).copy()
        return out

    # nr < tgt: bilinearly sample `{vn}_syn` (nz, nys, nxs) at exact integer grid nodes (iy, ix)
    ix_nodes = np.rint(np.linspace(0, max(0, nx_e - 1), max(1, nxs))).astype(np.float64)
    iy_nodes = np.rint(np.linspace(0, max(0, ny_e - 1), max(1, nys))).astype(np.float64)

    def _axis_weights(nodes: np.ndarray, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(nodes) <= 1:
            z = np.zeros_like(coords, dtype=np.int32)
            return z, z, np.zeros_like(coords, dtype=np.float32)
        c = np.clip(coords.astype(np.float64), float(nodes[0]), float(nodes[-1]))
        hi = np.clip(np.searchsorted(nodes, c, side="right"), 1, len(nodes) - 1).astype(np.int32)
        lo = (hi - 1).astype(np.int32)
        denom = np.maximum(1.0e-9, nodes[hi] - nodes[lo])
        w = np.clip((c - nodes[lo]) / denom, 0.0, 1.0).astype(np.float32)
        return lo, hi, w

    def _syn_bilinear(syn: np.ndarray, jj: np.ndarray, ii: np.ndarray) -> np.ndarray:
        j0, j1, wy2 = _axis_weights(iy_nodes, jj)
        i0, i1, wx2 = _axis_weights(ix_nodes, ii)
        wy = wy2[None, :, :]
        wx = wx2[None, :, :]
        c00 = syn[:, j0, i0]
        c01 = syn[:, j0, i1]
        c10 = syn[:, j1, i0]
        c11 = syn[:, j1, i1]
        return ((1.0 - wy) * ((1.0 - wx) * c00 + wx * c01) + wy * ((1.0 - wx) * c10 + wx * c11)).astype(np.float32)

    all_y = np.arange(ny_e, dtype=np.int32)
    all_x = np.arange(nx_e, dtype=np.int32)
    yw_j, yw_i = np.meshgrid(all_y, np.arange(tgt, dtype=np.int32), indexing="ij")
    ye_j, ye_i = np.meshgrid(all_y, np.arange(nx_e - tgt, nx_e, dtype=np.int32), indexing="ij")
    ys_j, ys_i = np.meshgrid(np.arange(tgt, dtype=np.int32), all_x, indexing="ij")
    yn_j, yn_i = np.meshgrid(np.arange(ny_e - tgt, ny_e, dtype=np.int32), all_x, indexing="ij")

    for vn in vnames:
        syn = np.asarray(pk[f"{vn}_syn"], dtype=np.float32)
        w_pad = _syn_bilinear(syn, yw_j, yw_i)
        e_pad = _syn_bilinear(syn, ye_j, ye_i)
        s_pad = _syn_bilinear(syn, ys_j, ys_i)
        n_pad = _syn_bilinear(syn, yn_j, yn_i)
        if nr > 0:
            w_pad[:, :, :nr] = np.asarray(pk[f"{vn}_west"], dtype=np.float32)
            e_pad[:, :, tgt - nr :] = np.asarray(pk[f"{vn}_east"], dtype=np.float32)
            s_pad[:, :nr, :] = np.asarray(pk[f"{vn}_south"], dtype=np.float32)
            n_pad[:, tgt - nr :, :] = np.asarray(pk[f"{vn}_north"], dtype=np.float32)
        out[f"{vn}_west"] = w_pad
        out[f"{vn}_east"] = e_pad
        out[f"{vn}_south"] = s_pad
        out[f"{vn}_north"] = n_pad
    return out


def write_echo_compact_lbc(
    path: Path,
    preset,
    times_s: list[float],
    slices: list[dict[str, np.ndarray]],
    n_rim: int = 24,
    stride_syn: int = 8,
    source_model: str = "GDPS_10.0.0",
) -> None:
    """Write ECHO_COMPACT_LBC_V1 NetCDF-4 file (4 rim strips + coarse synoptic interior).

    Compresses a full 5-day (120 h) North America forecast into ~0.4-0.8 GB on disk!
    """
    if Dataset is None:
        raise RuntimeError("netCDF4 package is required to write compact echo_lbc.nc")
    target_nr = max(0, min(int(n_rim), min(int(preset.nx), int(preset.ny))))
    packed = [
        _conform_compact_lbc_slice_rim(sl, target_nr, int(preset.ny), int(preset.nx))
        if "u_syn" in sl
        else extract_compact_lbc_slice(sl, n_rim=target_nr, stride_syn=stride_syn)
        for sl in slices
    ]
    nr = int(packed[0]["n_rim"])
    nxs = int(packed[0]["nx_syn"])
    nys = int(packed[0]["ny_syn"])

    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with Dataset(str(tmp_path), "w", format="NETCDF4") as nc:
            nc.createDimension("time", len(times_s))
            nc.createDimension("z", preset.nz)
            nc.createDimension("y_e", preset.ny)
            nc.createDimension("x_e", preset.nx)
            nc.createDimension("y_syn", nys)
            nc.createDimension("x_syn", nxs)
            if nr > 0:
                nc.createDimension("rim", nr)

            nc.format = "ECHO_COMPACT_LBC_V1"
            nc.source_model = str(source_model)
            nc.nx_e = int(preset.nx)
            nc.ny_e = int(preset.ny)
            nc.nz = int(preset.nz)
            nc.n_rim = int(nr)
            nc.nx_syn = int(nxs)
            nc.ny_syn = int(nys)
            nc.dx_e = float(preset.dx)
            nc.dy_e = float(preset.dy)
            nc.z_top = float(preset.z_top)
            nc.dz_stretch = float(preset.dz_stretch)
            nc.v540_grid_z10 = 1

            vt = nc.createVariable("time_s", "f8", ("time",))
            vt[:] = np.asarray(times_s, dtype=np.float64)

            compact_vars = ["u", "v", "theta", "qv"]
            if packed and all("theta_p_syn" in pk for pk in packed):
                compact_vars.append("theta_p")
                nc.has_theta_p = 1
            if packed and all("pi_p_syn" in pk for pk in packed):
                compact_vars.append("pi_p")
            for name in compact_vars:
                vs = nc.createVariable(f"{name}_syn", "f4", ("time", "z", "y_syn", "x_syn"), zlib=True, complevel=1)
                for ti, pk in enumerate(packed):
                    arr_s = np.asarray(pk[f"{name}_syn"], dtype=np.float32)
                    if not np.isfinite(arr_s).all() or float(np.max(np.abs(arr_s))) >= 1.0e10:
                        raise ValueError(f"Non-finite or fill value in compact LBC '{name}_syn' slice {ti}")
                    vs[ti] = arr_s
                if nr > 0:
                    vw = nc.createVariable(f"{name}_west", "f4", ("time", "z", "y_e", "rim"), zlib=True, complevel=1)
                    ve = nc.createVariable(f"{name}_east", "f4", ("time", "z", "y_e", "rim"), zlib=True, complevel=1)
                    vs2 = nc.createVariable(f"{name}_south", "f4", ("time", "z", "rim", "x_e"), zlib=True, complevel=1)
                    vn = nc.createVariable(f"{name}_north", "f4", ("time", "z", "rim", "x_e"), zlib=True, complevel=1)
                    for ti, pk in enumerate(packed):
                        for side, vobj in (("west", vw), ("east", ve), ("south", vs2), ("north", vn)):
                            arr_r = np.asarray(pk[f"{name}_{side}"], dtype=np.float32)
                            if not np.isfinite(arr_r).all() or float(np.max(np.abs(arr_r))) >= 1.0e10:
                                raise ValueError(f"Non-finite or fill value in compact LBC '{name}_{side}' slice {ti}")
                            vobj[ti] = arr_r
        if path.is_symlink():
            path.unlink()
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def resolve_driver_cycle_offset(driver: str, cycle_utc: datetime) -> tuple[datetime, int]:
    """Map off-synoptic GDPS/GEPS/ECMWF cycle times (e.g. 21Z) to the parent synoptic cycle + lead offset.

    Returns `(driver_cycle_utc, lead_offset_h)`. For synoptic cycles or other drivers,
    returns `(cycle_utc, 0)`.
    """
    if driver in ("gdps", "geps") and (cycle_utc.hour % 12 != 0):
        lead_offset_h = int(cycle_utc.hour % 12)
        if lead_offset_h % 3 != 0:
            raise ValueError(
                f"Off-synoptic {driver.upper()} cycle {cycle_utc.strftime('%Y-%m-%dT%H:%MZ')} "
                f"has offset +{lead_offset_h}h which is not a multiple of the 3 h {driver.upper()} cadence"
            )
        driver_cycle = cycle_utc - timedelta(hours=lead_offset_h)
        return driver_cycle, lead_offset_h
    if driver == "ecmwf" and (cycle_utc.hour % 6 != 0):
        lead_offset_h = int(cycle_utc.hour % 6)
        if lead_offset_h % 3 != 0:
            raise ValueError(
                f"Off-synoptic ECMWF cycle {cycle_utc.strftime('%Y-%m-%dT%H:%MZ')} "
                f"has offset +{lead_offset_h}h which is not a multiple of the 3 h ECMWF cadence"
            )
        driver_cycle = cycle_utc - timedelta(hours=lead_offset_h)
        return driver_cycle, lead_offset_h
    return cycle_utc, 0


def resolve_driver_subhourly_bracket(
    driver: str, cycle_utc: datetime
) -> tuple[datetime, int, int, float] | None:
    """Resolve off-cadence/sub-hourly GDPS/GEPS/RDPS/GFS/ECMWF cycles (e.g. 19:00Z, 20:30Z) to bracketing leads.

    Returns `(parent_synoptic_utc, h_lo, h_hi, alpha)` where `alpha in (0, 1)` linearly blends
    `h_lo` and `h_hi` from `parent_synoptic_utc`, or `None` when exact driver-cadence handling applies.
    """
    if driver not in ("gdps", "geps", "rdps", "gfs", "ecmwf"):
        return None
    step_h = 1 if driver in ("rdps", "gfs") else 3
    if cycle_utc.minute == 0 and cycle_utc.second == 0 and (cycle_utc.hour % step_h == 0):
        return None
    cadence_h = 6 if driver in ("rdps", "gfs", "ecmwf") else 12
    parent_syn = cycle_utc.replace(
        hour=(cycle_utc.hour // cadence_h) * cadence_h, minute=0, second=0, microsecond=0
    )
    dt_h = (cycle_utc - parent_syn).total_seconds() / 3600.0
    h_lo = int(dt_h // float(step_h)) * step_h
    h_hi = h_lo + step_h
    alpha = (dt_h - float(h_lo)) / float(step_h)
    return parent_syn, h_lo, h_hi, alpha


def compute_lbc_lead_hours(driver: str, hours: int, lbc_step: int, lead_offset_h: int = 0) -> list[int]:
    """Compute LBC lead hours covering [0, hours] with >= 2 bracketing slices whenever hours > 0."""
    min_cadence = 3 if driver in ("gdps", "geps", "ecmwf") else 1
    step_h = max(min_cadence, int(lbc_step))
    h_end = max(0, int(hours))
    off = max(0, int(lead_offset_h))
    if driver == "ecmwf" and (h_end + off) > 144:
        # ECMWF IFS oper cadence: 3-hourly for parent 0..144h, 6-hourly for parent 150..240h
        lead_hours: list[int] = [0]
        step_hi = max(6, ((step_h + 5) // 6) * 6)
        while lead_hours[-1] < h_end:
            cur_drv = lead_hours[-1] + off
            if cur_drv < 144:
                nxt_drv = cur_drv + step_h
                if nxt_drv > 144:
                    nxt_drv = 144
            else:
                nxt_drv = ((cur_drv // 6) * 6) + step_hi
            lead_hours.append(nxt_drv - off)
        return lead_hours
    lead_hours = list(range(0, h_end + 1, step_h))
    if lead_hours[-1] < h_end:
        lead_hours.append(lead_hours[-1] + step_h)
    return lead_hours


def _compute_subhourly_driver_leads(
    driver: str,
    br_lo: int,
    br_hi: int,
    dt_cycle_h: float,
    hours: int,
    lbc_step: int,
) -> list[int]:
    """Compute parent driver lead hours for sub-hourly bracketed cycles, honoring ECMWF 6h cadence > 144h."""
    step_h = max(1 if driver in ("rdps", "gfs") else 3, int(lbc_step))
    step_hi = max(6, ((step_h + 5) // 6) * 6)
    drv_leads = [int(br_lo), int(br_hi)]
    while (drv_leads[-1] - dt_cycle_h) < float(hours) - 1.0e-6:
        cur_d = drv_leads[-1]
        if driver == "ecmwf" and cur_d >= 144:
            h_next = ((cur_d // 6) * 6) + step_hi
        elif driver == "ecmwf" and cur_d + step_h > 144:
            h_next = 144
        else:
            h_next = cur_d + step_h
        drv_leads.append(h_next)
    return drv_leads


def _read_init_htopo_and_ref_prof(init_nc: Path) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Read h_topo and frozen f000 hydrostatic (th_prof, qv_prof) from an existing echo_init.nc."""
    try:
        import h5py  # type: ignore[import-not-found]
        with h5py.File(str(init_nc), "r", locking=False) as f:
            h_topo = np.asarray(f["h_topo"][:], dtype=np.float32)
            th_prof = np.mean(np.asarray(f["theta"][:], dtype=np.float64), axis=(1, 2))
            qv_prof = np.maximum(0.0, np.mean(np.asarray(f["qv"][:], dtype=np.float64), axis=(1, 2)))
    except Exception:
        if Dataset is None:
            raise RuntimeError("h5py or netCDF4 required to read echo_init.nc for --lbc-only")
        with Dataset(str(init_nc), "r") as ds:
            h_topo = np.asarray(ds.variables["h_topo"][:], dtype=np.float32)
            th_prof = np.mean(np.asarray(ds.variables["theta"][:], dtype=np.float64), axis=(1, 2))
            qv_prof = np.maximum(0.0, np.mean(np.asarray(ds.variables["qv"][:], dtype=np.float64), axis=(1, 2)))
    for k in range(1, len(th_prof)):
        if th_prof[k] < th_prof[k - 1] + 0.05:
            th_prof[k] = th_prof[k - 1] + 0.05
    return h_topo, (th_prof, qv_prof)


def _load_compatible_existing_lbc_slices(
    lbc_nc: Path,
    preset,
    *,
    compact_lbc: bool,
    n_rim: int,
    stride_syn: int,
    expected_src_prefix: str,
) -> dict[int, dict[str, Any]]:
    """Load existing LBC slices keyed by integer seconds if format, grid, and driver match."""
    if not lbc_nc.exists() or lbc_nc.stat().st_size < 1024:
        return {}
    out: dict[int, dict[str, Any]] = {}
    try:
        try:
            import h5py  # type: ignore[import-not-found]
            with h5py.File(str(lbc_nc), "r", locking=False) as f:
                src_raw = f.attrs.get("source_model", "")
                src_str = src_raw.decode("utf-8", errors="ignore") if isinstance(src_raw, (bytes, bytearray)) else str(src_raw)
                fmt_raw = f.attrs.get("format", "")
                fmt_str = fmt_raw.decode("utf-8", errors="ignore") if isinstance(fmt_raw, (bytes, bytearray)) else str(fmt_raw)
                if expected_src_prefix and src_str and not src_str.upper().startswith(expected_src_prefix.upper()):
                    return {}
                is_cmp = (fmt_str == "ECHO_COMPACT_LBC_V1") or ("u_syn" in f)
                if bool(compact_lbc) != bool(is_cmp):
                    return {}
                ts_arr = np.asarray(f["time_s"][:], dtype=np.float64)
                if is_cmp:
                    nr = int(np.asarray(f.attrs.get("n_rim", n_rim)).flat[0])
                    if nr < 0 or nr > int(n_rim):
                        return {}
                    nxs = int(f["u_syn"].shape[-1])
                    nys = int(f["u_syn"].shape[-2])
                    nz = int(f["u_syn"].shape[1])
                    exp_nxs = len(range(0, preset.nx, max(1, int(stride_syn))))
                    exp_nys = len(range(0, preset.ny, max(1, int(stride_syn))))
                    if (nz, nys, nxs) != (int(preset.nz), exp_nys, exp_nxs):
                        return {}
                    vnames = [v for v in ("u", "v", "theta", "theta_p", "qv", "pi_p") if f"{v}_syn" in f]
                    if not {"u", "v", "theta", "qv"}.issubset(vnames):
                        return {}
                    for ti, ts in enumerate(ts_arr):
                        pk: dict[str, Any] = {"n_rim": nr, "nx_syn": nxs, "ny_syn": nys}
                        slice_ok = True
                        for vn in vnames:
                            arr_s = np.asarray(f[f"{vn}_syn"][ti], dtype=np.float32)
                            if not np.isfinite(arr_s).all() or float(np.max(np.abs(arr_s))) >= 1.0e10:
                                slice_ok = False
                                break
                            pk[f"{vn}_syn"] = arr_s
                            if nr > 0:
                                for side in ("west", "east", "south", "north"):
                                    arr_r = np.asarray(f[f"{vn}_{side}"][ti], dtype=np.float32)
                                    if not np.isfinite(arr_r).all() or float(np.max(np.abs(arr_r))) >= 1.0e10:
                                        slice_ok = False
                                        break
                                    pk[f"{vn}_{side}"] = arr_r
                                if not slice_ok:
                                    break
                        if slice_ok:
                            out[int(round(float(ts)))] = _conform_compact_lbc_slice_rim(
                                pk, int(n_rim), int(preset.ny), int(preset.nx)
                            )
                else:
                    if tuple(f["u"].shape[1:]) != (int(preset.nz), int(preset.ny), int(preset.nx)):
                        return {}
                    vnames = [v for v in ("u", "v", "theta", "theta_p", "qv", "pi_p") if v in f]
                    if not {"u", "v", "theta", "qv"}.issubset(vnames):
                        return {}
                    for ti, ts in enumerate(ts_arr):
                        sl_ok = True
                        sl_dict: dict[str, Any] = {}
                        for vn in vnames:
                            arr = np.asarray(f[vn][ti], dtype=np.float32)
                            if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) >= 1.0e10:
                                sl_ok = False
                                break
                            sl_dict[vn] = arr
                        if sl_ok:
                            out[int(round(float(ts)))] = sl_dict
        except ImportError:
            if Dataset is None:
                return {}
            with Dataset(str(lbc_nc), "r") as ds:
                if hasattr(ds, "set_auto_mask"):
                    ds.set_auto_mask(False)
                src_str = str(getattr(ds, "source_model", "") or "")
                fmt_str = str(getattr(ds, "format", "") or "")
                if expected_src_prefix and src_str and not src_str.upper().startswith(expected_src_prefix.upper()):
                    return {}
                is_cmp = (fmt_str == "ECHO_COMPACT_LBC_V1") or ("u_syn" in ds.variables)
                if bool(compact_lbc) != bool(is_cmp):
                    return {}
                ts_arr = np.asarray(ds.variables["time_s"][:], dtype=np.float64)
                if is_cmp:
                    nr = int(getattr(ds, "n_rim", n_rim))
                    if nr < 0 or nr > int(n_rim):
                        return {}
                    nxs = int(ds.variables["u_syn"].shape[-1])
                    nys = int(ds.variables["u_syn"].shape[-2])
                    nz = int(ds.variables["u_syn"].shape[1])
                    exp_nxs = len(range(0, preset.nx, max(1, int(stride_syn))))
                    exp_nys = len(range(0, preset.ny, max(1, int(stride_syn))))
                    if (nz, nys, nxs) != (int(preset.nz), exp_nys, exp_nxs):
                        return {}
                    vnames = [v for v in ("u", "v", "theta", "theta_p", "qv", "pi_p") if f"{v}_syn" in ds.variables]
                    if not {"u", "v", "theta", "qv"}.issubset(vnames):
                        return {}
                    for ti, ts in enumerate(ts_arr):
                        pk = {"n_rim": nr, "nx_syn": nxs, "ny_syn": nys}
                        slice_ok = True
                        for vn in vnames:
                            arr_s = np.asarray(ds.variables[f"{vn}_syn"][ti], dtype=np.float32)
                            if not np.isfinite(arr_s).all() or float(np.max(np.abs(arr_s))) >= 1.0e10:
                                slice_ok = False
                                break
                            pk[f"{vn}_syn"] = arr_s
                            if nr > 0:
                                for side in ("west", "east", "south", "north"):
                                    arr_r = np.asarray(ds.variables[f"{vn}_{side}"][ti], dtype=np.float32)
                                    if not np.isfinite(arr_r).all() or float(np.max(np.abs(arr_r))) >= 1.0e10:
                                        slice_ok = False
                                        break
                                    pk[f"{vn}_{side}"] = arr_r
                                if not slice_ok:
                                    break
                        if slice_ok:
                            out[int(round(float(ts)))] = _conform_compact_lbc_slice_rim(
                                pk, int(n_rim), int(preset.ny), int(preset.nx)
                            )
                else:
                    if tuple(ds.variables["u"].shape[1:]) != (int(preset.nz), int(preset.ny), int(preset.nx)):
                        return {}
                    vnames = [v for v in ("u", "v", "theta", "theta_p", "qv", "pi_p") if v in ds.variables]
                    if not {"u", "v", "theta", "qv"}.issubset(vnames):
                        return {}
                    for ti, ts in enumerate(ts_arr):
                        sl_ok = True
                        sl_dict = {}
                        for vn in vnames:
                            arr = np.asarray(ds.variables[vn][ti], dtype=np.float32)
                            if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) >= 1.0e10:
                                sl_ok = False
                                break
                            sl_dict[vn] = arr
                        if sl_ok:
                            out[int(round(float(ts)))] = sl_dict
    except Exception:
        return {}
    return out


def _fetch_driver_grib_for_lead(
    driver: str,
    driver_cycle_utc: datetime,
    cycle_utc: datetime,
    lead_h: int,
    drv_h: int,
    driver_raw_dir: Path,
    geps_member: int = 0,
    ecmwf_res: str = "auto",
) -> Path:
    """Fetch (or reuse cached) 3D driver GRIB2 file for a single forecast lead."""
    if driver in ("gdps", "geps", "rdps"):
        return fetch_eccc_multilevel_grib(driver, driver_cycle_utc, drv_h, driver_raw_dir, member=geps_member)
    if driver == "gfs":
        return fetch_gfs_multilevel_grib(driver_cycle_utc, drv_h, driver_raw_dir)
    if driver == "ecmwf":
        return fetch_ecmwf_multilevel_grib(driver_cycle_utc, drv_h, driver_raw_dir, ecmwf_res=ecmwf_res)
    if driver == "rap":
        url = build_rap_grib_url(cycle_utc, lead_h)
    elif driver == "rrfs":
        url = build_rrfs_grib_url(cycle_utc, lead_h)
    elif driver == "hrrr":
        url = build_hrrr_grib_url(cycle_utc, lead_h)
    else:
        raise ValueError(f"Unsupported driver: {driver}")
    return download_file(url, driver_raw_dir / f"{driver}_f{lead_h:03d}.grib2")


def rebuild_or_extend_lbc_only(
    *,
    preset,
    coords: dict[str, np.ndarray],
    driver: str,
    cycle_utc: datetime,
    hours: int,
    lbc_step: int,
    out_dir: Path,
    compact_lbc: bool = False,
    rim_width: int = 24,
    synoptic_stride: int = 8,
    geps_member: int = 0,
    driver_cache_dir: str | Path | None = None,
    ecmwf_res: str = "auto",
) -> Path:
    """Extend or rebuild echo_lbc.nc for --hours while strictly reusing existing echo_init.nc."""
    init_nc = out_dir / "echo_init.nc"
    lbc_nc = out_dir / "echo_lbc.nc"
    if not init_nc.exists():
        raise FileNotFoundError(f"--lbc-only requires existing {init_nc}")

    h_topo, f000_ref_prof = _read_init_htopo_and_ref_prof(init_nc)
    z_s_3d = build_sleve_z_s(coords["zeta_w"], h_topo, preset.z_top)
    raw_dir = out_dir / "raw_grib"
    raw_dir.mkdir(parents=True, exist_ok=True)
    driver_raw_dir = Path(driver_cache_dir) if driver_cache_dir else raw_dir
    driver_raw_dir.mkdir(parents=True, exist_ok=True)

    src_tag = (
        "GDPS_15km" if driver == "gdps" else (
            f"GEPS_MEM{geps_member:02d}" if driver == "geps" else (
                "GFS_0p25" if driver == "gfs" else (
                    "ECMWF_IFS_0p25" if driver == "ecmwf" else driver.upper()
                )
            )
        )
    )
    src_prefix = (
        "GDPS" if driver == "gdps" else (
            "GEPS" if driver == "geps" else (
                "GFS" if driver == "gfs" else (
                    "ECMWF" if driver == "ecmwf" else driver.upper()
                )
            )
        )
    )
    reused_by_ts = _load_compatible_existing_lbc_slices(
        lbc_nc,
        preset,
        compact_lbc=compact_lbc,
        n_rim=rim_width,
        stride_syn=synoptic_stride,
        expected_src_prefix=src_prefix,
    )

    if driver in ("rdps", "gfs") and (cycle_utc.hour % 6 != 0):
        lead_offset_h = int(cycle_utc.hour % 6)
        driver_cycle_utc = (cycle_utc - timedelta(hours=lead_offset_h)).replace(minute=0, second=0, microsecond=0)
    else:
        driver_cycle_utc, lead_offset_h = resolve_driver_cycle_offset(driver, cycle_utc)

    lead_hours = compute_lbc_lead_hours(driver, hours, lbc_step, lead_offset_h=lead_offset_h)
    times_s = [float(h * 3600) for h in lead_hours]
    slices: list[dict[str, Any]] = []
    n_reused = 0
    n_fetched = 0

    to_fetch = [h for h in lead_hours if int(h * 3600) not in reused_by_ts]
    prefetch_futs: dict[int, Any] = {}
    prefetch_depth = 2

    used_ecmwf_0p1 = False
    with ThreadPoolExecutor(max_workers=prefetch_depth) as dl_ex:
        for h_pf in to_fetch[:prefetch_depth]:
            prefetch_futs[h_pf] = dl_ex.submit(
                _fetch_driver_grib_for_lead,
                driver, driver_cycle_utc, cycle_utc, h_pf, h_pf + lead_offset_h, driver_raw_dir, geps_member, ecmwf_res,
            )
        next_pf_idx = prefetch_depth

        for h in lead_hours:
            ts_key = int(h * 3600)
            if ts_key in reused_by_ts:
                slices.append(reused_by_ts[ts_key])
                n_reused += 1
                continue
            drv_h = h + lead_offset_h
            print(
                f"[echo-prep] [lbc-only] Fetching & regridding {driver.upper()} f{h:03d} "
                f"(parent {driver_cycle_utc.strftime('%HZ')} f{drv_h:03d})...",
                flush=True,
            )
            grib_file = prefetch_futs.pop(h).result()
            if driver == "ecmwf" and "0p1" in grib_file.name:
                used_ecmwf_0p1 = True
            if next_pf_idx < len(to_fetch):
                h_pf = to_fetch[next_pf_idx]
                next_pf_idx += 1
                prefetch_futs[h_pf] = dl_ex.submit(
                    _fetch_driver_grib_for_lead,
                    driver, driver_cycle_utc, cycle_utc, h_pf, h_pf + lead_offset_h, driver_raw_dir, geps_member, ecmwf_res,
                )
            if compact_lbc and f000_ref_prof is not None:
                slices.append(
                    regrid_grib_to_compact_lbc(
                        grib_file,
                        coords["lat"],
                        coords["lon"],
                        coords["zeta_s"],
                        h_topo=h_topo,
                        z_s_3d=z_s_3d,
                        z_top=preset.z_top,
                        ref_prof=f000_ref_prof,
                        n_rim=rim_width,
                        stride_syn=synoptic_stride,
                    )
                )
            else:
                sl = regrid_grib_to_echo(
                    grib_file,
                    coords["lat"],
                    coords["lon"],
                    coords["zeta_s"],
                    h_topo=h_topo,
                    z_s_3d=z_s_3d,
                    z_top=preset.z_top,
                    ref_prof=f000_ref_prof,
                )
                slices.append(
                    extract_compact_lbc_slice(sl, n_rim=rim_width, stride_syn=synoptic_stride)
                    if compact_lbc
                    else sl
                )
            n_fetched += 1

    if driver == "ecmwf" and used_ecmwf_0p1:
        src_tag = "ECMWF_IFS_0p1"
    tmp_lbc = out_dir / "echo_lbc.nc.tmp"
    if compact_lbc:
        write_echo_compact_lbc(
            tmp_lbc, preset, times_s, slices,
            n_rim=rim_width, stride_syn=synoptic_stride, source_model=src_tag,
        )
    else:
        write_echo_lbc(tmp_lbc, preset, times_s, slices)
    if lbc_nc.is_symlink():
        lbc_nc.unlink()
    tmp_lbc.replace(lbc_nc)
    print(
        f"[echo-prep] [lbc-only] Wrote {src_tag} LBC ({len(times_s)} slices, 0..{int(times_s[-1] // 3600)}h; "
        f"reused={n_reused}, fetched={n_fetched}) -> {lbc_nc} (echo_init.nc untouched!)",
        flush=True,
    )
    return lbc_nc


def _interp_driver_slice(sl_lo: dict, sl_hi: dict, alpha: float) -> dict:
    """Linearly interpolate two regridded 3D driver slices in time."""
    w0 = np.float32(1.0 - alpha)
    w1 = np.float32(alpha)
    out: dict = {}
    for k, v0 in sl_lo.items():
        if k == "ref_prof" and isinstance(v0, dict) and k in sl_hi:
            out[k] = {
                rk: ((1.0 - alpha) * np.asarray(rv, dtype=np.float64)
                     + alpha * np.asarray(sl_hi[k][rk], dtype=np.float64)).astype(np.asarray(rv).dtype)
                if isinstance(rv, np.ndarray)
                else rv
                for rk, rv in v0.items()
            }
        elif isinstance(v0, np.ndarray) and k in sl_hi:
            out[k] = (w0 * v0.astype(np.float32) + w1 * sl_hi[k].astype(np.float32)).astype(np.float32)
        else:
            out[k] = v0
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="ECHO real-case data preparation pipeline (echo-prep)")
    p.add_argument("--preset", "--domain", dest="preset", choices=sorted(PRESETS.keys()), default="great_lakes_2km")
    p.add_argument("--driver", choices=["gdps", "geps", "rdps", "gfs", "ecmwf", "rap", "rrfs", "hrrr", "synthetic"], default="gdps")
    p.add_argument("--ecmwf-res", choices=["auto", "0p1", "0p25"], default="auto", help="ECMWF IFS deterministic resolution preference (default: auto = 0p1 with 0p25 fallback)")
    p.add_argument("--synthetic", action="store_true", help="Shorthand for --driver synthetic")
    p.add_argument("--synthetic-regime", choices=["auto", "lake_effect", "derecho", "north_america_5day"], default="auto")
    p.add_argument("--geps-member", type=int, default=0, help="GEPS ensemble member index (0=control, 1..20=perturbed)")
    p.add_argument("--cycle", default=None, help="Cycle UTC ISO timestamp, e.g. 2026-11-30T12:00Z")
    p.add_argument("--hours", type=int, default=6, help="LBC forecast horizon [hours] (use 120 for 5-day GDPS/GEPS)")
    p.add_argument("--lbc-step", type=int, default=3, help="LBC interval [hours]")
    p.add_argument("--compact-lbc", action="store_true", help="Write ECHO compact Rim + Coarse-Synoptic echo_lbc.nc")
    p.add_argument("--rim-width", type=int, default=24, help="Compact LBC lateral rim width in elements (default 24 for davies_width=24 C2 sponge)")
    p.add_argument("--synoptic-stride", type=int, default=8, help="Compact LBC synoptic interior stride (default 8 = ~96 km)")
    p.add_argument("--fetch-obs", action="store_true", help="Fetch live SWOB-ML, METAR, NDBC buoys + 24/7 upper-air (AMDAR/ACARS/VAD/AMV/RAOB)")
    p.add_argument("--fetch-upper-air", action="store_true", help="Fetch live AMDAR/ACARS aircraft, NEXRAD VAD, GOES AMV, & 00Z/12Z RAOB sondes")
    p.add_argument("--no-upper-air", action="store_true", help="Skip upper-air obs when --fetch-obs is set")
    p.add_argument("--no-madis", action="store_true", help="Disable default NOAA public MADIS NetCDF ingestion")
    p.add_argument("--no-vad", action="store_true", help="Skip NEXRAD Level-III VAD wind profiles")
    p.add_argument("--no-amv", action="store_true", help="Skip GOES-16/18 Atmospheric Motion Vectors (AMV)")
    p.add_argument("--no-gpsro", action="store_true", help="Skip UCAR COSMIC-2 / NOAA NESDIS GPS-RO bending-angle profiles")
    p.add_argument("--no-microwave", action="store_true", help="Skip NOAA JPSS ATMS / GPM GMI microwave brightness temperatures")
    p.add_argument("--fetch-cloud-obs", action="store_true", help="Emit METAR Ceil / ClrSky rows for HRRR cloud analysis")
    p.add_argument("--fetch-gps-ipw", action="store_true", help="Fetch GPS-IPW column precipitable water obs into echo_obs.csv")
    p.add_argument("--fetch-mesonets", action="store_true", help="Fetch high-density Mesonet (OK/NY/WTX/Synoptic/RWIS) obs into echo_obs.csv")
    p.add_argument("--synoptic-token", default=None, help="Optional Synoptic/MesoWest API token for --fetch-mesonets")
    p.add_argument("--fetch-goes-abi", action="store_true", help="Fetch GOES-16/18/19 ABI WV/IR radiance obs (C08/C09/C10/C13) into echo_obs.csv")
    p.add_argument("--stamp-static-v5", default=None, help="Standalone helper: stamp v5 static geo (gvf, forest_frac, urban_frac, lake_depth, soil_type) into an existing echo_init.nc and exit")
    p.add_argument("--lbc-only", action="store_true", help="Reuse existing echo_init.nc (h_topo & f000 ref_prof) and only extend/rebuild echo_lbc.nc for --hours")
    p.add_argument("--surface-analysis", dest="surface_analysis", action="store_true", default=True, help="Enable direct W5.3 high-res IMS/SNODAS snow, SMAP soil, and GLSEA/OSTIA lake SST/ice analysis (default ON for real cases)")
    p.add_argument("--no-surface-analysis", dest="surface_analysis", action="store_false", help="Disable W5.3 high-res IMS/SNODAS/SMAP/GLSEA/OSTIA surface analysis")
    p.add_argument("--ims-file", default=None, help="Optional local IMS 1 km snow cover file (.nc/.asc/.tif/.npz) for deterministic offline runs")
    p.add_argument("--snodas-file", default=None, help="Optional local NOHRSC SNODAS 1 km SWE/depth file (.tar/.bil/.nc/.npz) for deterministic offline runs")
    p.add_argument("--smap-file", default=None, help="Optional local NASA SMAP L4 soil moisture file (.h5/.nc/.npz) for deterministic offline runs")
    p.add_argument("--glsea-file", default=None, help="Optional local NOAA GLSEA Great Lakes SST/ice file (.nc/.npz) for deterministic offline runs")
    p.add_argument("--ostia-file", default=None, help="Optional local OSTIA global SST/sea-ice file (.nc/.npz) for deterministic offline runs")
    p.add_argument("--holdout-frac", type=float, default=0.20, help="Fraction of obs stations held out blindly")
    p.add_argument("--fetch-radar", action="store_true", help="Fetch live NOAA MRMS 3D reflectivity + GOES ABI C13 IR -> mrms_goes.nc")
    p.add_argument("--fused-radar", "--gridded-da", dest="fused_radar", default=None, help="Optional raw multi-radar 4D analysis NetCDF-4 to normalize for Gridded DA")
    p.add_argument("--highres-geo", action="store_true", help="Use cached ~1.8 km NOAA ETOPO 2022 DEM + 2 km Natural Earth 10m water mask + high-res SST/ice cascade")
    p.add_argument("--highres-sst", action="store_true", help="Enable RIOPS -> RTG/OSTIA -> GLSEA high-res SST/ice cascade")
    p.add_argument("--static-geo-dir", default=None, help="Cache directory for ETOPO 2022 DEM & Natural Earth 10m polygons (default: prep/.static_geo)")
    p.add_argument("--driver-cache-dir", default=os.environ.get("ECHO_DRIVER_CACHE_DIR") or None, help="Optional domain-agnostic cache directory for raw global driver GRIB2 files (e.g. GDPS/GFS/ECMWF)")
    p.add_argument("--out-dir", default="./echo_case", help="Output directory for prepared case files")
    args = p.parse_args()
    if args.stamp_static_v5:
        info = stamp_v5_static_geo(args.stamp_static_v5, cache_dir=args.static_geo_dir)
        print(
            f"[echo-prep] Stamped v5 static geo ({', '.join(info['variables'])}) -> {info['path']} "
            f"(gvf_land={info['gvf_mean_land']:.2f}, forest_land={info['forest_mean_land']:.2f}, "
            f"urban_max={info['urban_max']:.2f}, lake_depth_max={info['lake_depth_max']:.1f} m)",
            flush=True,
        )
        return 0
    if args.synthetic:
        args.driver = "synthetic"

    preset = PRESETS[args.preset]
    if args.synthetic_regime == "auto":
        args.synthetic_regime = (
            "north_america_5day"
            if (preset.name.startswith("hrrr_hrdps") or preset.z_top >= 25000.0)
            else "lake_effect"
        )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    coords = build_grid_coords(preset)
    bbox = tuple(coords["bbox"].tolist())

    if args.cycle:
        cycle_utc = datetime.fromisoformat(args.cycle.replace("Z", "+00:00"))
    else:
        cycle_utc = latest_valid_cycle(args.driver, hours=args.hours)
        if args.driver in ("rdps", "gdps", "geps") and not check_eccc_cycle_ready(args.driver, cycle_utc, args.hours):
            step_h = 6 if args.driver == "rdps" else 12
            fallback = cycle_utc - timedelta(hours=step_h)
            print(
                f"[echo-prep] Cycle {cycle_utc.strftime('%Y-%m-%dT%H:%MZ')} incomplete at f{args.hours:03d}; "
                f"falling back to {fallback.strftime('%Y-%m-%dT%H:%MZ')}",
                flush=True,
            )
            cycle_utc = fallback

    print(f"[echo-prep] Preset={preset.name} ({preset.nx}x{preset.ny}x{preset.nz}, dx={preset.dx}m, z_top={preset.z_top}m)")
    print(f"[echo-prep] Driver={args.driver} | Cycle={cycle_utc.strftime('%Y-%m-%dT%H:%MZ')} | Horizon={args.hours}h (step={args.lbc_step}h)")
    print(f"[echo-prep] BBox: lat [{bbox[0]:.2f}, {bbox[2]:.2f}], lon [{bbox[1]:.2f}, {bbox[3]:.2f}]")

    if args.lbc_only:
        rebuild_or_extend_lbc_only(
            preset=preset,
            coords=coords,
            driver=args.driver,
            cycle_utc=cycle_utc,
            hours=args.hours,
            lbc_step=args.lbc_step,
            out_dir=out_dir,
            compact_lbc=bool(args.compact_lbc),
            rim_width=int(args.rim_width),
            synoptic_stride=int(args.synoptic_stride),
            geps_member=int(args.geps_member),
            driver_cache_dir=args.driver_cache_dir,
            ecmwf_res=str(args.ecmwf_res),
        )
        return 0

    if args.driver == "synthetic":
        if args.synthetic_regime == "north_america_5day":
            fields, times_s, slices = build_synthetic_north_america_case(
                preset, coords, hours=args.hours, lbc_step_hr=args.lbc_step,
                member=args.geps_member, cycle_utc=cycle_utc,
            )
            fields.update(
                derive_v5_static_geo_fields(
                    coords["lat"], coords["lon"], fields["land_mask"], fields["h_topo"],
                    geo=fields, cycle_utc=cycle_utc, cache_dir=args.static_geo_dir,
                )
            )
            if any(getattr(args, k, None) is not None for k in ("ims_file", "snodas_file", "smap_file", "glsea_file", "ostia_file")):
                apply_highres_surface_analysis(
                    fields, coords["lat"], coords["lon"], cycle_utc,
                    ims_file=args.ims_file, snodas_file=args.snodas_file,
                    smap_file=args.smap_file, glsea_file=args.glsea_file,
                    ostia_file=args.ostia_file, allow_remote=False,
                )
                fields.pop("_smap_valid_mask", None)
            write_echo_init(out_dir / "echo_init.nc", preset, fields)
            if args.compact_lbc:
                write_echo_compact_lbc(
                    out_dir / "echo_lbc.nc", preset, times_s, slices,
                    n_rim=args.rim_width, stride_syn=args.synoptic_stride,
                    source_model=fields["source_model"],
                )
                est_gb = estimate_compact_lbc_gb(preset.nx, preset.ny, preset.nz, args.rim_width, args.synoptic_stride, len(times_s))
                print(f"[echo-prep] Wrote compact LBC ({len(times_s)} slices, {est_gb*1024:.2f} MB raw) -> {out_dir / 'echo_lbc.nc'}")
            else:
                write_echo_lbc(out_dir / "echo_lbc.nc", preset, times_s, slices)
        else:
            fields = build_synthetic_great_lakes_case(preset, coords, args.synthetic_regime, cycle_utc)
            fields.update(
                derive_v5_static_geo_fields(
                    coords["lat"], coords["lon"], fields["land_mask"], fields["h_topo"],
                    geo=fields, cycle_utc=cycle_utc, cache_dir=args.static_geo_dir,
                )
            )
            if any(getattr(args, k, None) is not None for k in ("ims_file", "snodas_file", "smap_file", "glsea_file", "ostia_file")):
                apply_highres_surface_analysis(
                    fields, coords["lat"], coords["lon"], cycle_utc,
                    ims_file=args.ims_file, snodas_file=args.snodas_file,
                    smap_file=args.smap_file, glsea_file=args.glsea_file,
                    ostia_file=args.ostia_file, allow_remote=False,
                )
                fields.pop("_smap_valid_mask", None)
            write_echo_init(out_dir / "echo_init.nc", preset, fields)
            times_s = [float(h * 3600) for h in range(0, args.hours + 1, max(1, args.lbc_step))]
            slices = []
            for ts in times_s:
                drift = 0.05 * (ts / 3600.0)
                sl_item = {
                    "u": fields["u"] + drift,
                    "v": fields["v"],
                    "theta": fields["theta"] - 0.1 * (ts / 3600.0),
                    "qv": fields["qv"],
                }
                if "pi_p" in fields:
                    sl_item["pi_p"] = fields["pi_p"]
                slices.append(sl_item)
            if args.compact_lbc:
                write_echo_compact_lbc(out_dir / "echo_lbc.nc", preset, times_s, slices,
                                       n_rim=args.rim_width, stride_syn=args.synoptic_stride,
                                       source_model=fields["source_model"])
            else:
                write_echo_lbc(out_dir / "echo_lbc.nc", preset, times_s, slices)
        print(f"[echo-prep] Wrote synthetic {args.synthetic_regime} init & {len(times_s)}-slice LBC -> {out_dir}")
    else:
        is_continental = (
            preset.name.startswith("hrrr_hrdps")
            or preset.name.startswith("canada")
            or preset.z_top >= 25000.0
        )
        geo = (
            build_north_america_static_geography(coords["lat"], coords["lon"])
            if is_continental
            else build_great_lakes_static_geography(coords["lat"], coords["lon"])
        )
        using_highres_mask = False
        using_highres_dem = False
        if args.highres_geo:
            try:
                hr_geo = build_highres_static_geography(
                    preset, coords["lat"], coords["lon"], cache_dir=args.static_geo_dir, cycle_utc=cycle_utc
                )
                geo.update(hr_geo)
                using_highres_mask = True
                using_highres_dem = "h_topo" in hr_geo
                w_pct = 100.0 * float(np.mean(geo["land_mask"] < 0.5))
                if using_highres_dem:
                    print(
                        f"[echo-prep] Loaded high-res ~1.8 km ETOPO DEM (max={float(np.max(geo['h_topo'])):.0f} m) "
                        f"+ 2 km Natural Earth 10m water mask ({w_pct:.1f}% water)",
                        flush=True,
                    )
                else:
                    print(
                        f"[echo-prep] Loaded 2 km Natural Earth 10m water mask ({w_pct:.1f}% water); "
                        f"using driver OROG for terrain",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[echo-prep] Warning: --highres-geo unavailable ({exc}); falling back to driver 15 km geography", flush=True)

        raw_dir = out_dir / "raw_grib"
        raw_dir.mkdir(parents=True, exist_ok=True)
        driver_raw_dir = Path(args.driver_cache_dir) if args.driver_cache_dir else raw_dir
        driver_raw_dir.mkdir(parents=True, exist_ok=True)
        sub_bracket = resolve_driver_subhourly_bracket(args.driver, cycle_utc)
        if sub_bracket is not None:
            driver_cycle_utc, br_lo, br_hi, br_alpha = sub_bracket
            lead_offset_h = br_lo if br_alpha < 0.5 else br_hi
            print(
                f"[echo-prep] Sub-hourly {args.driver.upper()} cycle {cycle_utc.strftime('%Y-%m-%dT%H:%MZ')} -> "
                f"linearly interpolating parent {driver_cycle_utc.strftime('%Y-%m-%dT%H:%MZ')} "
                f"f{br_lo:03d}..f{br_hi:03d} (alpha={br_alpha:.3f}, sfc=f{lead_offset_h:03d})",
                flush=True,
            )
        else:
            if args.driver in ("rdps", "gfs") and (cycle_utc.hour % 6 != 0):
                lead_offset_h = int(cycle_utc.hour % 6)
                driver_cycle_utc = (cycle_utc - timedelta(hours=lead_offset_h)).replace(minute=0, second=0, microsecond=0)
            else:
                driver_cycle_utc, lead_offset_h = resolve_driver_cycle_offset(args.driver, cycle_utc)
            if lead_offset_h > 0:
                print(
                    f"[echo-prep] Off-synoptic {args.driver.upper()} cycle {cycle_utc.strftime('%Y-%m-%dT%H:%MZ')} -> "
                    f"fetching parent {driver_cycle_utc.strftime('%Y-%m-%dT%H:%MZ')} with lead offset +{lead_offset_h}h "
                    f"(valid time remains {cycle_utc.strftime('%Y-%m-%dT%H:%MZ')})",
                    flush=True,
                )
        # Fetch real winter/summer surface state (OROG terrain, snowpack SWE, skin/soil temp, SST, ice, 2m/10m) at f000
        # BEFORE building 3D SLEVE z_s_3d so real terrain feeds consistently into every vertical interpolation!
        sfc_obs: dict[str, np.ndarray] = {}
        h_topo_driver: np.ndarray | None = None
        if args.driver in ("gdps", "geps", "rdps", "gfs", "ecmwf"):
            try:
                if args.driver == "gfs":
                    sfc_grib = fetch_gfs_surface_grib(driver_cycle_utc, lead_offset_h, driver_raw_dir)
                elif args.driver == "ecmwf":
                    sfc_grib = fetch_ecmwf_surface_grib(
                        driver_cycle_utc, lead_offset_h, driver_raw_dir, ecmwf_res=str(args.ecmwf_res)
                    )
                else:
                    sfc_grib = fetch_eccc_surface_grib(
                        args.driver, driver_cycle_utc, lead_offset_h, driver_raw_dir, member=args.geps_member
                    )
                if sfc_grib is not None:
                    p_est = (101325.0 * (1.0 - 2.25577e-5 * np.clip(geo["h_topo"].astype(np.float64), 0.0, 6500.0)) ** 5.25588).astype(np.float32)
                    sfc_obs = regrid_surface_grib_to_echo(
                        sfc_grib, coords["lat"], coords["lon"], geo["land_mask"],
                        p_sfc=p_est, preserve_land_mask=using_highres_mask,
                        apply_cold_soil_floor=False,
                    )
                    if "h_topo" in sfc_obs:
                        h_topo_driver = sfc_obs["h_topo"]
                    if not using_highres_mask and "land_mask" in sfc_obs:
                        lm_real = sfc_obs["land_mask"]
                        w_real = lm_real < 0.5
                        geo["land_mask"] = lm_real
                        geo["z0_land"] = np.where(w_real, 0.001, 0.38).astype(np.float32)
                        geo["albedo_land"] = np.where(w_real, 0.08, 0.20).astype(np.float32)
                        geo["emiss_land"] = np.where(w_real, 0.985, 0.96).astype(np.float32)
                        geo["soil_avail"] = np.where(w_real, 1.0, 0.45).astype(np.float32)
                    if not using_highres_dem and "h_topo" in sfc_obs:
                        geo["h_topo"] = np.where(geo["land_mask"] < 0.5, 0.0, sfc_obs["h_topo"]).astype(np.float32)
                    if using_highres_mask and ("albedo_land" in sfc_obs or "snow_swe" in sfc_obs):
                        bio = classify_na_biome_surface_params(
                            coords["lat"], coords["lon"], geo["land_mask"], geo["h_topo"],
                            sigma_h=geo.get("sigma_h"), urban_mask=geo.get("urban_mask"),
                            driver_albedo=sfc_obs.get("albedo_land"), snow_swe=sfc_obs.get("snow_swe"),
                            cache_dir=args.static_geo_dir, cycle_utc=cycle_utc,
                        )
                        geo["z0_land"] = bio["z0_land"]
                        geo["emiss_land"] = bio["emiss_land"]
                        geo["soil_avail"] = bio["soil_avail"]
                        # Preserve 1 km snow-free EarthEnv albedo_land so radiation_column.hpp can
                        # dynamically blend live snowpack albedo without coarse 15 km GDPS artifacts.
                        geo["albedo_land"] = bio["albedo_land"]
                        for v5_k in ("urban_frac", "forest_frac", "lake_depth", "veg_frac"):
                            if v5_k in bio:
                                geo[v5_k] = bio[v5_k]
                    elif not using_highres_mask and "albedo_land" in sfc_obs:
                        geo["albedo_land"] = np.where(geo["land_mask"] < 0.5, 0.08, sfc_obs["albedo_land"]).astype(np.float32)
                    if sfc_obs:
                        print(f"[echo-prep] Ingested live {args.driver.upper()} surface fields: {sorted(sfc_obs.keys())}", flush=True)
            except Exception as exc:
                print(f"[echo-prep] Warning: surface GRIB fetch/regrid skipped ({exc})", flush=True)

        z_s_3d = build_sleve_z_s(coords["zeta_w"], geo["h_topo"], preset.z_top)
        slices = []
        times_s: list[float] = []
        s0 = None
        f000_ref_prof = None
        if sub_bracket is not None:
            _, br_lo, br_hi, br_alpha = sub_bracket
            br_span = float(br_hi - br_lo)
            dt_cycle_h = float(br_lo) + br_span * br_alpha
            # Fetch bracketing leads for exact t=0 interpolation, then continue through forecast horizon
            drv_leads = _compute_subhourly_driver_leads(
                args.driver, br_lo, br_hi, dt_cycle_h, args.hours, args.lbc_step
            )
            regridded_by_drv: dict[int, dict] = {}
            pf_depth = 2
            used_ecmwf_0p1 = False
            with ThreadPoolExecutor(max_workers=pf_depth) as dl_ex:
                pf_futs = {
                    dh: dl_ex.submit(
                        _fetch_driver_grib_for_lead,
                        args.driver, driver_cycle_utc, cycle_utc, dh, dh, driver_raw_dir, args.geps_member, str(args.ecmwf_res),
                    )
                    for dh in drv_leads[:pf_depth]
                }
                next_pf = pf_depth
                for idx_drv, drv_h in enumerate(drv_leads):
                    print(
                        f"[echo-prep] Fetching & regridding {args.driver.upper()} "
                        f"parent {driver_cycle_utc.strftime('%HZ')} f{drv_h:03d}...",
                        flush=True,
                    )
                    grib_file = pf_futs.pop(drv_h).result()
                    if args.driver == "ecmwf" and "0p1" in grib_file.name:
                        used_ecmwf_0p1 = True
                    if next_pf < len(drv_leads):
                        dh_next = drv_leads[next_pf]
                        next_pf += 1
                        pf_futs[dh_next] = dl_ex.submit(
                            _fetch_driver_grib_for_lead,
                            args.driver, driver_cycle_utc, cycle_utc, dh_next, dh_next, driver_raw_dir, args.geps_member, str(args.ecmwf_res),
                        )
                    if idx_drv >= 2 and args.compact_lbc and f000_ref_prof is not None:
                        sl = regrid_grib_to_compact_lbc(
                            grib_file,
                            coords["lat"],
                            coords["lon"],
                            coords["zeta_s"],
                            h_topo=geo["h_topo"],
                            z_s_3d=z_s_3d,
                            z_top=preset.z_top,
                            ref_prof=f000_ref_prof,
                            n_rim=args.rim_width,
                            stride_syn=args.synoptic_stride,
                        )
                    else:
                        sl = regrid_grib_to_echo(
                            grib_file,
                            coords["lat"],
                            coords["lon"],
                            coords["zeta_s"],
                            h_topo=geo["h_topo"],
                            z_s_3d=z_s_3d,
                            z_top=preset.z_top,
                            ref_prof=f000_ref_prof,
                        )
                        if f000_ref_prof is None and "ref_prof" in sl:
                            f000_ref_prof = sl["ref_prof"]
                    regridded_by_drv[drv_h] = sl
            s0 = _interp_driver_slice(regridded_by_drv[br_lo], regridded_by_drv[br_hi], br_alpha)
            del regridded_by_drv[br_lo]
            times_s.append(0.0)
            slices.append(
                extract_compact_lbc_slice(s0, n_rim=args.rim_width, stride_syn=args.synoptic_stride)
                if args.compact_lbc
                else s0
            )
            for drv_h in drv_leads[1:]:
                sl = regridded_by_drv.pop(drv_h)
                times_s.append(float((float(drv_h) - dt_cycle_h) * 3600.0))
                if args.compact_lbc and "u_syn" not in sl:
                    slices.append(extract_compact_lbc_slice(sl, n_rim=args.rim_width, stride_syn=args.synoptic_stride))
                else:
                    slices.append(sl)
        else:
            lead_hours = compute_lbc_lead_hours(args.driver, args.hours, args.lbc_step, lead_offset_h=lead_offset_h)
            times_s = [float(h * 3600) for h in lead_hours]
            pf_depth = 2
            used_ecmwf_0p1 = False
            with ThreadPoolExecutor(max_workers=pf_depth) as dl_ex:
                pf_futs = {
                    h_pf: dl_ex.submit(
                        _fetch_driver_grib_for_lead,
                        args.driver, driver_cycle_utc, cycle_utc, h_pf, h_pf + lead_offset_h, driver_raw_dir, args.geps_member, str(args.ecmwf_res),
                    )
                    for h_pf in lead_hours[:pf_depth]
                }
                next_pf = pf_depth
                for h in lead_hours:
                    drv_h = h + lead_offset_h
                    if lead_offset_h > 0:
                        print(
                            f"[echo-prep] Fetching & regridding {args.driver.upper()} f{h:03d} "
                            f"(parent {driver_cycle_utc.strftime('%HZ')} f{drv_h:03d})...",
                            flush=True,
                        )
                    else:
                        print(f"[echo-prep] Fetching & regridding {args.driver.upper()} f{h:03d}...", flush=True)
                    grib_file = pf_futs.pop(h).result()
                    if args.driver == "ecmwf" and "0p1" in grib_file.name:
                        used_ecmwf_0p1 = True
                    if next_pf < len(lead_hours):
                        h_next = lead_hours[next_pf]
                        next_pf += 1
                        pf_futs[h_next] = dl_ex.submit(
                            _fetch_driver_grib_for_lead,
                            args.driver, driver_cycle_utc, cycle_utc, h_next, h_next + lead_offset_h, driver_raw_dir, args.geps_member, str(args.ecmwf_res),
                        )
                    if s0 is not None and args.compact_lbc and f000_ref_prof is not None:
                        slices.append(
                            regrid_grib_to_compact_lbc(
                                grib_file,
                                coords["lat"],
                                coords["lon"],
                                coords["zeta_s"],
                                h_topo=geo["h_topo"],
                                z_s_3d=z_s_3d,
                                z_top=preset.z_top,
                                ref_prof=f000_ref_prof,
                                n_rim=args.rim_width,
                                stride_syn=args.synoptic_stride,
                            )
                        )
                    else:
                        sl = regrid_grib_to_echo(
                            grib_file,
                            coords["lat"],
                            coords["lon"],
                            coords["zeta_s"],
                            h_topo=geo["h_topo"],
                            z_s_3d=z_s_3d,
                            z_top=preset.z_top,
                            ref_prof=f000_ref_prof,
                        )
                        if f000_ref_prof is None and "ref_prof" in sl:
                            f000_ref_prof = sl["ref_prof"]
                        if s0 is None:
                            s0 = sl
                        if args.compact_lbc:
                            slices.append(extract_compact_lbc_slice(sl, n_rim=args.rim_width, stride_syn=args.synoptic_stride))
                            if sl is not s0:
                                del sl
                        else:
                            slices.append(sl)

        src_tag = (
            "GDPS_15km" if args.driver == "gdps" else (
                f"GEPS_MEM{args.geps_member:02d}" if args.driver == "geps" else (
                    "GFS_0p25" if args.driver == "gfs" else (
                        ("ECMWF_IFS_0p1" if used_ecmwf_0p1 else "ECMWF_IFS_0p25") if args.driver == "ecmwf" else args.driver.upper()
                    )
                )
            )
        )
        water = geo["land_mask"] <= 0.01
        water_dom = geo["land_mask"] < 0.5
        water_sst = geo["land_mask"] < 0.99
        # Convert lowest-level potential temperature theta[0] to true sensible 2m air temperature
        # using hydrostatic surface Exner pi_sfc = (p_sfc / p0)^(Rd/cp) (fallback when driver 2m T absent)
        p_sfc_arr = np.clip(s0["p_sfc"].astype(np.float64), 30000.0, 120000.0)
        pi_sfc = (p_sfc_arr / 100000.0) ** (287.05 / 1004.5)
        pi_2m = pi_sfc - (9.80665 / (1004.5 * np.maximum(150.0, s0["theta"][0].astype(np.float64)))) * 2.0
        t2m_air = (s0["theta"][0].astype(np.float64) * pi_2m).astype(np.float32)

        from static_geo import build_marine_water_mask, build_glsea_great_lakes_mask
        dx_km_init = float(preset.dx) * 1.0e-3
        marine_init = build_marine_water_mask(
            geo["land_mask"], geo.get("h_topo"), lat=coords["lat"], lon=coords["lon"], dx_km=dx_km_init
        )
        glsea_box_init = build_glsea_great_lakes_mask(
            coords["lat"], coords["lon"], geo["land_mask"], geo.get("h_topo"), marine_mask=marine_init
        )
        inland_non_glsea = water_dom & (~marine_init) & (~glsea_box_init)

        # Elevation-aware fallback SST: ocean uses marine lat profile, inland non-GLSEA lakes use cooled local air/skin >= 273.15 K!
        sst_marine_def = np.clip(301.0 - 0.55 * np.maximum(0.0, coords["lat"] - 22.0), 271.5, 303.0).astype(np.float32)
        sst_inland_def = np.clip(np.maximum(273.15, sfc_obs.get("t_skin", t2m_air)), 273.15, 303.0).astype(np.float32)
        sst_def = np.where(inland_non_glsea, sst_inland_def, sst_marine_def).astype(np.float32)
        ice_def = np.where(water_dom & (coords["lat"] > 62.0), np.clip((coords["lat"] - 62.0) / 10.0, 0.0, 1.0), 0.0).astype(np.float32)
        sst_base = sfc_obs.get("sst", sst_def if is_continental else np.full_like(coords["lat"], 278.0, dtype=np.float32))
        ice_base = sfc_obs.get("ice_frac", ice_def if is_continental else np.zeros_like(coords["lat"], dtype=np.float32))
        # Multi-source high-res SST & sea-ice cascade (RIOPS 1/12 deg -> NOAA RTG/OSTIA [marine only!] -> GLSEA 1.3 km Great Lakes)
        if args.highres_sst or args.highres_geo or np.any(water_sst & (coords["lat"] >= 41.0) & (coords["lat"] <= 49.5) & (coords["lon"] >= -93.0) & (coords["lon"] <= -75.5)):
            sst_use, ice_use, sst_prov = fetch_highres_sst_ice_cascade(
                cycle_utc, coords["lat"], coords["lon"], geo["land_mask"], raw_dir,
                sst_base, ice_base, h_topo=geo.get("h_topo"), dx_km=dx_km_init, is_continental=is_continental,
            )
            print(
                f"[echo-prep] SST/Ice cascade ({', '.join(sst_prov['sources'])}): "
                f"RIOPS={sst_prov['riops_cells']:,}, RTG/OSTIA={sst_prov['rtg_ostia_cells']:,}, "
                f"GLSEA={sst_prov['glsea_cells']:,}, driver_fallback={sst_prov['driver_fallback_cells']:,}",
                flush=True,
            )
        else:
            sst_use, ice_use = sst_base, ice_base
        t2m_init = sfc_obs.get("t2m", np.where(water, 0.65 * t2m_air + 0.35 * sst_use, t2m_air).astype(np.float32))
        t_skin_init = sfc_obs.get("t_skin", np.where(water, sst_use, t2m_air).astype(np.float32))
        if "t_skin" in sfc_obs:
            t_skin_init = np.where(water, sst_use, t_skin_init).astype(np.float32)
        # Hydrostatic lapse-rate adjustment (-6.5 K/km) when 1.8 km ETOPO terrain differs from 15 km driver terrain
        dt_elev = None
        if using_highres_dem and h_topo_driver is not None:
            dh = geo["h_topo"].astype(np.float64) - h_topo_driver.astype(np.float64)
            dt_elev_all = np.clip(-0.0065 * dh, -12.0, 12.0).astype(np.float32)
            dt_elev = np.where(water, 0.0, dt_elev_all).astype(np.float32)
            if "t2m" in sfc_obs:
                t2m_init = np.clip(t2m_init + dt_elev, 200.0, 340.0).astype(np.float32)
            if "t_skin" in sfc_obs:
                t_skin_init = np.clip(t_skin_init + dt_elev, 200.0, 340.0).astype(np.float32)
            if np.any(inland_non_glsea):
                sst_use = np.where(
                    inland_non_glsea,
                    np.clip(sst_use + dt_elev_all, 273.15, 305.0),
                    sst_use,
                ).astype(np.float32)
                t_skin_init = np.where(inland_non_glsea, sst_use, t_skin_init).astype(np.float32)
        z1_agl = np.maximum(5.0, z_s_3d[0] - geo["h_topo"].astype(np.float64))
        z0_eff = np.where(water, 0.0005, np.maximum(1.0e-4, geo["z0_land"].astype(np.float64)))
        u10_fac = np.clip(np.log(10.0 / z0_eff) / np.log(np.maximum(12.0, z1_agl) / z0_eff), 0.5, 1.0).astype(np.float32)
        qv_anchored = bool("q2m" in sfc_obs and "qv" in s0 and "theta" in s0)
        qv_init = (
            anchor_low_level_qv_to_q2m(
                s0["qv"], s0["theta"], p_sfc_arr, z_s_3d, geo["h_topo"], sfc_obs["q2m"]
            )
            if qv_anchored
            else s0.get("qv")
        )
        fields = {
            **geo,
            **s0,
            **({"qv": qv_init} if qv_init is not None else {}),
            **({"echo_qv_anchored_deep": 1} if qv_anchored else {}),
            "sst": sst_use,
            "ice_frac": ice_use,
            "t_skin": t_skin_init,
            "t2m": t2m_init,
            "q2m": sfc_obs.get("q2m", s0["qv"][0].copy()),
            "u10m": sfc_obs.get("u10m", (u10_fac * s0["u"][0]).astype(np.float32)),
            "v10m": sfc_obs.get("v10m", (u10_fac * s0["v"][0]).astype(np.float32)),
            "day_of_year": float(cycle_utc.timetuple().tm_yday),
            "utc_hour": float(cycle_utc.hour + cycle_utc.minute / 60.0),
            "valid_time_utc": cycle_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_model": src_tag,
            "v534_coastal_mask": 1,
            "v540_grid_z10": 1,
            "v540_init_repaired": 1,
            "v541_init_repaired": 1,
        }
        for opt_k in ("snow_swe", "snow_depth", "t_soil", "q_soil", "soil_type"):
            if opt_k in sfc_obs:
                fields[opt_k] = sfc_obs[opt_k]
        if dt_elev is not None and "t_soil" in fields:
            fields["t_soil"] = np.clip(fields["t_soil"] + dt_elev[None, :, :], 200.0, 340.0).astype(np.float32)
        if "snow_swe" in fields:
            fields["snow_swe"] = np.where(water, 0.0, fields["snow_swe"]).astype(np.float32)
        # Preserve the sub-snow ~0 C geothermal soil buffer: only cap warm sub-snow t_soil[0]
        # (> 273.15 K) down to 273.15 K (never pull sub-snow t_soil[0] down to cold skin/air!).
        # On snow-free land (f_sn == 0), strictly preserve GDPS radiative t_skin_init & t_soil[0].
        condition_snow_skin_and_topsoil(fields, water, t_skin_init, t2m_init, sst_use)
        proj_init = LambertConformalProjection(preset.ref_lat, preset.ref_lon, preset.truelat1, preset.truelat2)
        fields.update(
            derive_v5_static_geo_fields(
                coords["lat"], coords["lon"], fields["land_mask"], fields["h_topo"],
                geo=fields, cycle_utc=cycle_utc, cache_dir=args.static_geo_dir,
                proj=proj_init, dx=preset.dx, dy=preset.dy,
            )
        )
        if "q_soil" in fields and args.driver != "ecmwf":
            fields["q_soil"] = condition_cold_soil_moisture(
                fields["q_soil"],
                fields["land_mask"],
                t_soil=fields.get("t_soil"),
                snow_swe=fields.get("snow_swe"),
                soil_type=fields.get("soil_type"),
                soil_avail=fields.get("soil_avail"),
                t2m=fields.get("t2m"),
            )
        has_local_sfc = any(
            getattr(args, k, None) is not None
            for k in ("ims_file", "snodas_file", "smap_file", "glsea_file", "ostia_file")
        )
        smap_valid_mask = None
        smap_cells = 0
        if args.surface_analysis or has_local_sfc:
            try:
                sfc_sum = apply_highres_surface_analysis(
                    fields,
                    coords["lat"],
                    coords["lon"],
                    cycle_utc,
                    raw_dir=raw_dir,
                    ims_file=args.ims_file,
                    snodas_file=args.snodas_file,
                    smap_file=args.smap_file,
                    glsea_file=args.glsea_file,
                    ostia_file=args.ostia_file,
                    allow_remote=bool(args.surface_analysis),
                )
                smap_valid_mask = fields.pop("_smap_valid_mask", None)
                snow_s = sfc_sum.get("snow", {})
                soil_s = sfc_sum.get("soil", {})
                smap_cells = int(soil_s.get("smap_cells", 0))
                if smap_cells > 0:
                    fields["v537_smap_stamped"] = 1
                wat_s = sfc_sum.get("water", {})
                print(
                    f"[echo-prep] W5.3 Surface Analysis: "
                    f"snow(snodas={snow_s.get('snodas_cells', 0)}, ims_clr={snow_s.get('ims_cleared_cells', 0)}, "
                    f"ims_add={snow_s.get('ims_added_cells', 0)}) | "
                    f"soil(smap={smap_cells}) | "
                    f"water(glsea={wat_s.get('glsea_cells', 0)}, ostia={wat_s.get('ostia_cells', 0)})",
                    flush=True,
                )
            except Exception as exc:
                print(f"[echo-prep] Warning: W5.3 surface analysis skipped ({exc})", flush=True)
        # v5.3.9 (#258): Restore ISBA -> USDA PHYS-S7b soil-moisture porosity translation
        # (w_blend = 0.65 * w_sub) whenever SMAP L4 is absent on ECCC ISBA/GDPS drivers.
        is_isba_driver = args.driver in ("gdps", "geps", "rdps")
        if "q_soil" in fields and smap_cells == 0 and is_isba_driver:
            from fetch_drivers import calibrate_driver_isba_to_usda_soil_moisture
            fields["q_soil"] = calibrate_driver_isba_to_usda_soil_moisture(
                fields["q_soil"],
                fields["land_mask"],
                soil_type=fields.get("soil_type"),
                soil_avail=fields.get("soil_avail"),
                smap_valid_mask=smap_valid_mask,
            )
        if "q_soil" in fields and smap_cells == 0 and args.driver == "ecmwf":
            from fetch_drivers import calibrate_driver_htessel_to_usda_soil_moisture
            fields["q_soil"] = calibrate_driver_htessel_to_usda_soil_moisture(
                fields["q_soil"],
                fields["land_mask"],
                soil_type=fields.get("soil_type"),
                smap_valid_mask=smap_valid_mask,
            )
            fields["echo_htessel_qsoil_calibrated"] = 1
        n_coast_filled = populate_fractional_coastal_land_tiles(fields)
        if n_coast_filled > 0:
            print(
                f"[echo-prep] Populated calibrated land-tile properties on {n_coast_filled:,} fractional coastal pixels (0.01 < lm < 0.5)",
                flush=True,
            )
        write_echo_init(out_dir / "echo_init.nc", preset, fields)
        del fields, s0
        if args.compact_lbc:
            write_echo_compact_lbc(
                out_dir / "echo_lbc.nc", preset, times_s, slices,
                n_rim=args.rim_width, stride_syn=args.synoptic_stride, source_model=src_tag,
            )
        else:
            write_echo_lbc(out_dir / "echo_lbc.nc", preset, times_s, slices)
        print(f"[echo-prep] Wrote live {src_tag} init & {len(times_s)}-slice LBC -> {out_dir}")

    # Normalize regional 4D multi-radar analysis BEFORE writing echo_obs.csv so VAD winds
    # inside valid multi-radar wind coverage can be cleanly excluded (zero double-counting).
    gridded_da_nc: Path | None = None
    if args.fused_radar:
        gridded_da_nc = out_dir / "fused_radar.nc"
        summary = normalize_fused_radar(args.fused_radar, gridded_da_nc)
        print(f"[echo-prep] Normalized fused radar -> {gridded_da_nc} ({summary})")

    if args.fetch_obs or args.fetch_upper_air or args.fetch_gps_ipw or args.fetch_mesonets or args.fetch_goes_abi:
        rows = []
        madis_got_sfc = False
        madis_got_ua = False
        if args.fetch_obs:
            swob_coords: list[tuple[float, float]] = []
            try:
                swob = fetch_eccc_swob(bbox, cycle_utc=cycle_utc)
                rows.extend(swob)
                swob_coords = list({(float(r["lat"]), float(r["lon"])) for r in swob})
                print(f"[echo-prep] Fetched {len(swob)} QA-passed ECCC SWOB-ML observations (cycle-matched)")
            except Exception as exc:
                print(f"[echo-prep] Warning: SWOB-ML fetch failed ({exc})")
            if not getattr(args, "no_madis", False):
                try:
                    mds = ("metar", "hfmetar", "maritime", "mesonet") if args.no_upper_air else (
                        "metar", "hfmetar", "maritime", "mesonet", "acars", "raob"
                    )
                    madis_rows = fetch_madis_obs(
                        bbox, cycle_utc, datasets=mds, include_cloud_obs=args.fetch_cloud_obs,
                    )
                    if madis_rows:
                        swob_bins = {
                            (int(round(lat / 0.02)), int(round(lon / 0.02))) for lat, lon in swob_coords
                        }
                        kept_m = [
                            r for r in madis_rows
                            if not (
                                r["type"] in ("T2m", "Q2m", "U10m", "V10m", "Psfc")
                                and (int(round(r["lat"] / 0.02)), int(round(r["lon"] / 0.02))) in swob_bins
                            )
                        ]
                        rows.extend(kept_m)
                        madis_got_sfc = any(r["station_id"].startswith("METAR_") for r in kept_m)
                        madis_got_ua = any(r["station_id"].startswith(("ACARS_", "RAOB_")) for r in kept_m)
                        print(f"[echo-prep] Fetched {len(kept_m)} NOAA MADIS observations (metar/hfmetar/maritime/mesonet/acars/raob)", flush=True)
                except Exception as exc:
                    print(f"[echo-prep] Warning: MADIS fetch failed ({exc})", flush=True)
            if not madis_got_sfc:
                try:
                    metar = fetch_us_metar_obs(
                        bbox, cycle_utc=cycle_utc, existing_coords=swob_coords,
                        include_cloud_obs=args.fetch_cloud_obs,
                    )
                    rows.extend(metar)
                    print(f"[echo-prep] Fetched {len(metar)} QA-passed US/CA ASOS/METAR observations (deduplicated)", flush=True)
                except Exception as exc:
                    print(f"[echo-prep] Warning: US METAR fetch failed ({exc})", flush=True)
                try:
                    buoys = fetch_ndbc_buoys(bbox, cycle_utc=cycle_utc)
                    rows.extend(buoys)
                    print(f"[echo-prep] Fetched {len(buoys)} cycle-matched NDBC/GLOS buoy observations", flush=True)
                except Exception as exc:
                    print(f"[echo-prep] Warning: NDBC buoy fetch failed ({exc})", flush=True)
        if (args.fetch_upper_air or (args.fetch_obs and not args.no_upper_air)):
            if not madis_got_ua:
                try:
                    amdar = fetch_amdar_obs(bbox, cycle_utc=cycle_utc)
                    rows.extend(amdar)
                    print(f"[echo-prep] Fetched {len(amdar)} QA-passed AMDAR/PIREP upper-air observations", flush=True)
                except Exception as exc:
                    print(f"[echo-prep] Warning: AMDAR fetch failed ({exc})", flush=True)
                try:
                    acars = fetch_acars_soundings(bbox, cycle_utc=cycle_utc)
                    rows.extend(acars)
                    if acars:
                        print(f"[echo-prep] Fetched {len(acars)} QA-passed ACARS ascent/descent sounding observations", flush=True)
                except Exception as exc:
                    print(f"[echo-prep] Warning: ACARS fetch failed ({exc})", flush=True)
            if not args.no_vad:
                try:
                    vad = fetch_nexrad_vad_obs(bbox, cycle_utc=cycle_utc)
                    rows.extend(vad)
                    if vad:
                        print(f"[echo-prep] Fetched {len(vad)} QA-passed NEXRAD Level-III VAD wind observations", flush=True)
                except Exception as exc:
                    print(f"[echo-prep] Warning: NEXRAD VAD fetch failed ({exc})", flush=True)
            if not args.no_amv:
                try:
                    amv = fetch_goes_amv_obs(bbox, cycle_utc=cycle_utc)
                    rows.extend(amv)
                    if amv:
                        print(f"[echo-prep] Fetched {len(amv)} QA-passed GOES-16/18 AMV wind observations", flush=True)
                except Exception as exc:
                    print(f"[echo-prep] Warning: GOES AMV fetch failed ({exc})", flush=True)
            if not madis_got_ua:
                try:
                    raob = fetch_raob_sondes(bbox, cycle_utc=cycle_utc)
                    rows.extend(raob)
                    if raob:
                        print(f"[echo-prep] Fetched {len(raob)} synoptic 00Z/12Z RAOB radiosonde observations", flush=True)
                except Exception as exc:
                    print(f"[echo-prep] Warning: RAOB fetch failed ({exc})", flush=True)
        rows.extend(
            collect_wave2_obs(
                bbox,
                cycle_utc,
                fetch_gps_ipw=args.fetch_gps_ipw,
                fetch_mesonets=args.fetch_mesonets,
                fetch_goes_abi=args.fetch_goes_abi,
                synoptic_token=args.synoptic_token,
            )
        )
        if args.fetch_obs or args.fetch_upper_air:
            rows.extend(
                collect_wave5_sat_obs(
                    bbox,
                    cycle_utc,
                    fetch_gpsro=not args.no_gpsro,
                    fetch_microwave=not args.no_microwave,
                    cache_dir=raw_dir / "sat_obs",
                )
            )

        if rows and gridded_da_nc is not None and gridded_da_nc.exists():
            rows, n_vad_excl = mask_vad_inside_gridded_radar(rows, gridded_da_nc)
            if n_vad_excl > 0:
                print(f"[echo-prep] Excluded {n_vad_excl} NEXRAD VAD obs inside 4D multi-radar coverage (no double-counting)", flush=True)
        if rows:
            n_a, n_h = write_obs_csv(out_dir / "echo_obs.csv", rows, holdout_frac=args.holdout_frac)
            print(f"[echo-prep] Wrote echo_obs.csv ({n_a} assimilated, {n_h} blind holdout)", flush=True)

    if args.fetch_radar:
        mrms_path = out_dir / "mrms_goes.nc"
        try:
            r_summary = fetch_mrms_goes_fused_radar(
                cycle_utc, bbox, mrms_path, out_dir / "raw_radar"
            )
            if r_summary is not None:
                print(f"[echo-prep] Wrote live MRMS+GOES {mrms_path.name} ({r_summary})", flush=True)
                # Preserve legacy single-flag callers expecting fused_radar.nc when --gridded-da is unset
                if not args.fused_radar:
                    shutil.copy2(mrms_path, out_dir / "fused_radar.nc")
                    print(f"[echo-prep] Copied live MRMS+GOES -> {out_dir / 'fused_radar.nc'}", flush=True)
            else:
                print("[echo-prep] Warning: live MRMS+GOES radar unavailable/offline; skipped mrms_goes.nc", flush=True)
        except Exception as exc:
            print(f"[echo-prep] Warning: MRMS+GOES radar fetch skipped ({exc})", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
