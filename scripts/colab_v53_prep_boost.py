#!/usr/bin/env python3
"""Turnkey ECHO v5.3 Case & 4-Leg Sub-Hourly-FGAT Boost Prep for Google Colab / Standalone GPU.

Prepares:
  1) Base case via prep/echo_prep.py (pure ECCC GDPS with graceful GFS fallback if past 30-day
     Datamart retention, W5.3 high-res IMS/SNODAS/SMAP/GLSEA surface analysis, high-res geo,
     compact LBCs on continental domains).
  2) Clean 4-leg hourly sub-hourly-FGAT Boost observations (00Z, 01Z, 02Z, 03Z relative to cycle)
     combining paginated ECCC SWOB-ML, NOAA MADIS (with HRRR/GSI mesonet T2m/Psfc-only QC),
     147 US WSR-88D NEXRAD VAD sites, GOES-19 East + GOES-18 West Full-Disk ABI & AMVs, and
     Wave 5.1 GPS-RO + ATMS/GMI microwave sounders.
  3) 4x 10-level MRMS+GOES fused radar NetCDFs + clean 4-leg boost_manifest.json (25% LH-IAU duty cycle).

Idempotent and fault-tolerant: skips cached outputs on re-run and catches per-feed network errors.
"""
from __future__ import annotations

import argparse
import collections
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

_repo_root = Path(__file__).resolve().parent.parent


def parse_cycle(s: str) -> datetime:
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


_SURFACE_DEDUP_TYPES = ("T2m", "Q2m", "U10m", "V10m", "Psfc", "SkyCover")


def _surface_bin_candidates(lat: float, lon: float, tp: str, bin_deg: float, border_frac: float = 0.25) -> list[tuple[int, int, str]]:
    """Primary rounded bin plus cross-boundary neighbor when within `border_frac * bin_deg` of a bin edge."""
    ulat = float(lat) / float(bin_deg)
    ulon = float(lon) / float(bin_deg)
    blat = int(round(ulat))
    blon = int(round(ulon))
    lat_bins = [blat]
    lon_bins = [blon]
    dlat = ulat - blat
    dlon = ulon - blon
    if abs(dlat) >= border_frac:
        lat_bins.append(blat + (1 if dlat > 0.0 else -1))
    if abs(dlon) >= border_frac:
        lon_bins.append(blon + (1 if dlon > 0.0 else -1))
    return [(la, lo, tp) for la in lat_bins for lo in lon_bins]


def dedup_surface_against(new_rows, existing_bins, bin_deg=0.02, target_time_s=0.0):
    """Deduplicate surface reports against `existing_bins` AND intra-list (e.g. hfmetar + metar).

    Among duplicate reports in the same `(lat_bin, lon_bin, type)` (including co-located stations
    straddling a `0.02 deg` rounding boundary, such as 2-decimal MADIS METAR vs 4-decimal SWOB-ML)
    or `(station_id, type)`, selects the single best observation minimizing
    `(error_std, abs(time_s - target_time_s))` while preserving original order of first appearance.
    """
    best_by_bin: dict[tuple[int, int, str], tuple[tuple[float, float], int, dict]] = {}
    best_bin_for_stn: dict[tuple[str, str], tuple[int, int, str]] = {}
    passthrough: list[tuple[int, dict]] = []

    for idx, r in enumerate(new_rows):
        tp = r["type"]
        if tp not in _SURFACE_DEDUP_TYPES:
            passthrough.append((idx, r))
            continue
        cand_bins = _surface_bin_candidates(r["lat"], r["lon"], tp, bin_deg)
        if any(cb in existing_bins for cb in cand_bins):
            continue
        bk = cand_bins[0]
        stn = str(r.get("station_id", "")).strip()
        sk = (stn, tp) if stn else None
        if sk is not None and sk in best_bin_for_stn:
            bk = best_bin_for_stn[sk]
        else:
            for cb in cand_bins:
                if cb in best_by_bin:
                    bk = cb
                    break

        err = float(r.get("error_std", 1.0e9))
        if not (err > 0.0 and err < 1.0e9):
            err = 1.0e9
        dt = abs(float(r.get("time_s", 0.0)) - float(target_time_s))
        rank = (err, dt)

        prev = best_by_bin.get(bk)
        if prev is None:
            best_by_bin[bk] = (rank, idx, r)
            if sk is not None:
                best_bin_for_stn[sk] = bk
        elif rank < prev[0]:
            best_by_bin[bk] = (rank, prev[1], r)
            if sk is not None:
                best_bin_for_stn[sk] = bk

    merged = [(first_idx, row) for _, first_idx, row in best_by_bin.values()] + passthrough
    merged.sort(key=lambda pair: pair[0])
    return [row for _, row in merged]


def add_bins(rows, bins, bin_deg=0.02):
    for r in rows:
        tp = r["type"]
        if tp in _SURFACE_DEDUP_TYPES:
            bins.add((int(round(r["lat"] / bin_deg)), int(round(r["lon"] / bin_deg)), tp))


def heal_v532_snow_init(
    init_nc: Path,
    *,
    dataset_cls=None,
) -> dict[str, int | bool]:
    """Ensure cached echo_init.nc has v532_snow_init=1 and heal crushed sub-snow t_soil[0]/t_snow0/t_snow1.

    Older v5.3/v5.3.1 echo_init.nc files (reused from Drive cache) had sub-snow t_soil[0]
    pre-frozen to cold snow-crust temperatures and double-chilled t_snow1. This mirrors
    ECHO v5.3.2 C++ order-safe cold-start recovery:
      - Preserves genuine permafrost (only heals where t_soil[0] < min(273.15, ts1_eff) - 1.0 K)
      - Respects single-level soil 274.65 K zero-curtain buffer when computing ts1_eff
      - Guards t_snow0 symmetrically with t2m (halfway blend when < min(273.15, t2m) - 1.5 K)
      - Floors double-chilled t_snow1 to min(273.15, 0.5 * (t_sn0_ref + min(273.15, t_soil[0])))
      - Stamps global attribute v532_snow_init=1 so subsequent runs skip in O(1)
    """
    import numpy as np

    if dataset_cls is None:
        import netCDF4 as nc4
        ds_opener = nc4.Dataset
    else:
        ds_opener = dataset_cls

    n_tsn0 = 0
    n_tsoil0 = 0
    n_tsn1 = 0
    with ds_opener(str(init_nc), "r+") as ds:
        if int(getattr(ds, "v532_snow_init", 0)) == 1:
            return {
                "already_upgraded": True,
                "healed_tsoil0_cells": 0,
                "healed_tsnow0_cells": 0,
                "healed_tsnow1_cells": 0,
            }

        if "land_mask" in ds.variables and "snow_swe" in ds.variables:
            land = np.asarray(ds.variables["land_mask"][:], dtype=np.float32) >= np.float32(0.5)
            snow = np.asarray(ds.variables["snow_swe"][:], dtype=np.float32)
            has_snow = land & (snow > np.float32(1.0))
            f_sn = np.clip(snow / np.float32(25.0), np.float32(0.0), np.float32(1.0)).astype(np.float32)

            t2m = (
                np.asarray(ds.variables["t2m"][:], dtype=np.float32)
                if "t2m" in ds.variables
                else None
            )
            t_skin = (
                np.asarray(ds.variables["t_skin"][:], dtype=np.float32)
                if "t_skin" in ds.variables
                else None
            )

            # 1) Symmetric t_snow0 consistency guard
            tsn0 = None
            if "t_snow0" in ds.variables:
                tsn0 = np.asarray(ds.variables["t_snow0"][:], dtype=np.float32).copy()
                if t2m is not None:
                    valid_tsn0 = has_snow & np.isfinite(tsn0) & (tsn0 > np.float32(150.0)) & (tsn0 < np.float32(320.0))
                    t_sn_ref = np.minimum(np.float32(273.15), t2m)
                    cold_tsn0 = valid_tsn0 & (tsn0 < (t_sn_ref - np.float32(1.5)))
                    n_tsn0 = int(np.sum(cold_tsn0))
                    if n_tsn0 > 0:
                        tsn0 = np.where(
                            cold_tsn0,
                            np.minimum(np.float32(273.15), np.float32(0.5) * (tsn0 + t_sn_ref)),
                            tsn0,
                        ).astype(np.float32)
                        ds.variables["t_snow0"][:] = tsn0

            # 2) Order-safe heal of crushed sub-snow t_soil[0] (preserving permafrost & water)
            t_soil0 = None
            if "t_soil" in ds.variables:
                t_soil = np.asarray(ds.variables["t_soil"][:], dtype=np.float32).copy()
                if t_soil.ndim == 3 and t_soil.shape[0] >= 4:
                    single_lvl = (
                        (np.abs(t_soil[1] - t_soil[2]) < np.float32(1.0e-3))
                        & (np.abs(t_soil[2] - t_soil[3]) < np.float32(1.0e-3))
                    )
                    ts1_eff = np.where(
                        single_lvl & (t_soil[1] < np.float32(274.65)),
                        np.float32(0.65) * t_soil[1] + np.float32(0.35) * np.float32(274.65),
                        t_soil[1],
                    ).astype(np.float32)
                    t_sub_ref = np.minimum(np.float32(273.15), ts1_eff)
                    crushed = has_snow & (t_soil[0] < (t_sub_ref - np.float32(1.0)))
                    n_tsoil0 = int(np.sum(crushed))
                    if n_tsoil0 > 0:
                        t_soil[0] = np.where(
                            crushed,
                            (np.float32(1.0) - f_sn) * t_soil[0] + f_sn * t_sub_ref,
                            t_soil[0],
                        ).astype(np.float32)
                    warm_sub = has_snow & (t_soil[0] > np.float32(273.15))
                    if np.any(warm_sub):
                        t_soil[0] = np.where(
                            warm_sub,
                            (np.float32(1.0) - f_sn) * t_soil[0] + f_sn * np.float32(273.15),
                            t_soil[0],
                        ).astype(np.float32)
                    if n_tsoil0 > 0 or np.any(warm_sub):
                        ds.variables["t_soil"][:] = t_soil
                    t_soil0 = t_soil[0]

            # 3) Heal double-chilled t_snow1 after t_soil[0] recovery
            if "t_snow1" in ds.variables and t_soil0 is not None:
                tsn1 = np.asarray(ds.variables["t_snow1"][:], dtype=np.float32).copy()
                valid_tsn1 = has_snow & np.isfinite(tsn1) & (tsn1 > np.float32(150.0)) & (tsn1 < np.float32(320.0))
                if tsn0 is not None:
                    valid_top = np.isfinite(tsn0) & (tsn0 > np.float32(150.0)) & (tsn0 < np.float32(320.0))
                    fallback_top = np.minimum(np.float32(273.15), t_skin) if t_skin is not None else np.minimum(np.float32(273.15), t_soil0)
                    t_top_ref = np.where(valid_top, np.minimum(np.float32(273.15), tsn0), fallback_top)
                elif t_skin is not None:
                    t_top_ref = np.minimum(np.float32(273.15), t_skin)
                else:
                    t_top_ref = np.minimum(np.float32(273.15), t_soil0)
                tsn1_floor = np.minimum(
                    np.float32(273.15),
                    np.float32(0.5) * (t_top_ref + np.minimum(np.float32(273.15), t_soil0)),
                ).astype(np.float32)
                chilled_tsn1 = valid_tsn1 & (tsn1 < (tsn1_floor - np.float32(1.0e-3)))
                n_tsn1 = int(np.sum(chilled_tsn1))
                if n_tsn1 > 0:
                    tsn1 = np.where(chilled_tsn1, tsn1_floor, tsn1).astype(np.float32)
                    ds.variables["t_snow1"][:] = tsn1

        ds.v532_snow_init = np.int32(1)

    return {
        "already_upgraded": False,
        "healed_tsoil0_cells": n_tsoil0,
        "healed_tsnow0_cells": n_tsn0,
        "healed_tsnow1_cells": n_tsn1,
    }


def upgrade_v534_coastal_land_mask(
    init_nc: Path,
    *,
    cache_dir: Path | None = None,
    dataset_cls=None,
    land_mask_fn=None,
) -> dict[str, int | bool]:
    """Idempotently upgrade cached echo_init.nc to 4x4 supersampled fractional coastal land_mask.

    - Checks global attr `v534_coastal_mask == 1` for O(1) idempotent skip on re-runs.
    - Recomputes exact 4x4 supersampled Natural Earth `land_mask in [0.0, 1.0]` in <2 s with
      ZERO GDPS re-download (open-water pixels >2 km offshore remain exact IEEE-754 0.0f).
    - Populates land-tile properties (`z0_land`, `albedo_land`, `emiss_land`, `soil_avail`,
      `gvf`, `forest_frac`, `urban_frac`, `soil_type`, `t_skin`, `t_soil`, `q_soil`) ONLY on
      newly fractional coastal pixels (`lm_old < 0.5` & `lm_new > 0.01`) via nearest land neighbor.
    - Stamps `v534_coastal_mask = 1`.
    """
    import numpy as np

    if dataset_cls is None:
        import netCDF4 as nc4
        ds_opener = nc4.Dataset
    else:
        ds_opener = dataset_cls

    n_fractional = 0
    n_newly_coastal = 0
    with ds_opener(str(init_nc), "r+") as ds:
        if int(getattr(ds, "v534_coastal_mask", 0)) == 1:
            return {
                "already_upgraded": True,
                "fractional_cells": 0,
                "newly_coastal_cells": 0,
            }

        if "land_mask" in ds.variables:
            lm_old = np.asarray(ds.variables["land_mask"][:], dtype=np.float32)
            ny, nx = lm_old.shape
            dx = float(getattr(ds, "dx", 2000.0))
            dy = float(getattr(ds, "dy", dx))
            ref_lat = float(getattr(ds, "ref_lat", 35.5))
            ref_lon = float(getattr(ds, "ref_lon", -95.0))
            truelat1 = float(getattr(ds, "truelat1", 30.0))
            truelat2 = float(getattr(ds, "truelat2", 42.0))

            if land_mask_fn is not None:
                lm_new = np.asarray(land_mask_fn(nx, ny, dx, dy, ref_lat, ref_lon, truelat1, truelat2), dtype=np.float32)
            else:
                from grid import LambertConformalProjection
                from static_geo import rasterize_ne_land_mask

                cdir = Path(cache_dir) if cache_dir is not None else (Path(__file__).resolve().parent.parent / "prep" / ".static_geo")
                proj = LambertConformalProjection(ref_lat, ref_lon, truelat1, truelat2)
                lm_new = rasterize_ne_land_mask(proj, nx, ny, dx, dy, cdir, oversample=4)

            lm_new = np.where(lm_new <= np.float32(0.01), np.float32(0.0), np.clip(lm_new, np.float32(0.0), np.float32(1.0))).astype(np.float32)
            n_fractional = int(np.sum((lm_new > np.float32(0.01)) & (lm_new < np.float32(0.99))))
            ds.variables["land_mask"][:] = lm_new

            from echo_prep import populate_fractional_coastal_land_tiles

            land_prop_vars = (
                "z0_land", "albedo_land", "emiss_land", "soil_avail",
                "gvf", "forest_frac", "urban_frac", "soil_type",
                "t_skin", "t_soil", "q_soil",
            )
            fields: dict[str, np.ndarray] = {"land_mask": lm_new}
            for vn in land_prop_vars:
                if vn in ds.variables:
                    fields[vn] = np.asarray(ds.variables[vn][:], dtype=np.float32)
            n_newly_coastal = populate_fractional_coastal_land_tiles(fields, ref_land_mask=lm_old)
            if n_newly_coastal > 0:
                for vn in land_prop_vars:
                    if vn in ds.variables and vn in fields:
                        ds.variables[vn][:] = np.asarray(fields[vn], dtype=np.float32)

        ds.v534_coastal_mask = np.int32(1)

    return {
        "already_upgraded": False,
        "fractional_cells": n_fractional,
        "newly_coastal_cells": n_newly_coastal,
    }


def repair_v535_binary_coastal_land_mask(
    init_nc: Path,
    *,
    cache_dir: Path | None = None,
    dataset_cls=None,
    land_mask_fn=None,
) -> dict[str, int | bool]:
    """Idempotently restore a v5.3.4-upgraded (or fractional) cached echo_init.nc to clean binary land_mask.

    - O(1) 0-ULP fast skip when `v534_coastal_mask == 0` and `land_mask` has zero fractional cells
      (stamps `v535_binary_coast = 1` without touching any variable array).
    - Recomputes exact `oversample=1` Natural Earth binary `land_mask in {0.0, 1.0}` in <0.5 s with
      ZERO GDPS re-download (recovering all 27,698 PIL-quantized coastal cells vs `lm_4x >= 0.5`).
    - Restores exact water sentinels (`z0_land=0.001, albedo_land=0.08, emiss_land=0.985, soil_avail=1.0,
      gvf=0, forest_frac=0, urban_frac=0, soil_type=0, slope_x=0, slope_y=0, sky_view=1, snow_*=0`),
      exact `t_skin` from untouched `sst`/`ice_frac`/`t2m` (0-ULP `sst` on ice-free water), and clean
      water `t_soil`/`q_soil` on every restored water cell (`(lm_bin < 0.5) & (lm_cur > 0.01)`).
    - Guards reverse-direction land cells (`lm_bin >= 0.5`) against any water-sentinel land properties
      via nearest trusted core-land (`(lm_bin >= 0.5) & (lm_cur >= 0.5)`) neighbor fill.
    - Stamps `v534_coastal_mask = 0` and `v535_binary_coast = 1`.
    """
    import numpy as np

    if dataset_cls is None:
        import netCDF4 as nc4
        ds_opener = nc4.Dataset
    else:
        ds_opener = dataset_cls

    with ds_opener(str(init_nc), "r+") as ds:
        v534_flag = int(getattr(ds, "v534_coastal_mask", 0))
        v535_flag = int(getattr(ds, "v535_binary_coast", 0))
        if "land_mask" not in ds.variables:
            ds.v534_coastal_mask = np.int32(0)
            ds.v535_binary_coast = np.int32(1)
            return {
                "already_binary": True,
                "had_v534_attr": bool(v534_flag == 1),
                "repaired_water_cells": 0,
                "repaired_land_cells": 0,
            }

        lm_cur = np.asarray(ds.variables["land_mask"][:], dtype=np.float32).copy()
        has_fractional = bool(np.any((lm_cur > np.float32(0.0)) & (lm_cur < np.float32(1.0))))
        if v534_flag == 0 and not has_fractional:
            if v535_flag != 1:
                ds.v535_binary_coast = np.int32(1)
            return {
                "already_binary": True,
                "had_v534_attr": False,
                "repaired_water_cells": 0,
                "repaired_land_cells": 0,
            }

        ny, nx = lm_cur.shape
        dx = float(getattr(ds, "dx", 2000.0))
        dy = float(getattr(ds, "dy", dx))
        ref_lat = float(getattr(ds, "ref_lat", 35.5))
        ref_lon = float(getattr(ds, "ref_lon", -95.0))
        truelat1 = float(getattr(ds, "truelat1", 30.0))
        truelat2 = float(getattr(ds, "truelat2", 42.0))

        if land_mask_fn is not None:
            lm_raw = np.asarray(land_mask_fn(nx, ny, dx, dy, ref_lat, ref_lon, truelat1, truelat2), dtype=np.float32)
        else:
            try:
                from grid import LambertConformalProjection
                from static_geo import rasterize_ne_land_mask

                cdir = Path(cache_dir) if cache_dir is not None else (Path(__file__).resolve().parent.parent / "prep" / ".static_geo")
                proj = LambertConformalProjection(ref_lat, ref_lon, truelat1, truelat2)
                lm_raw = rasterize_ne_land_mask(proj, nx, ny, dx, dy, cdir, oversample=1)
            except Exception:
                lm_raw = lm_cur

        lm_bin = np.where(lm_raw >= np.float32(0.5), np.float32(1.0), np.float32(0.0)).astype(np.float32)

        water_bin = lm_bin < np.float32(0.5)
        land_bin = ~water_bin
        restored_water = water_bin & ((lm_cur > np.float32(0.01)) | (lm_cur != lm_bin))
        ds.variables["land_mask"][:] = lm_bin
        n_repaired_water = int(np.sum(restored_water))

        if n_repaired_water > 0:
            water_static_defaults = {
                "z0_land": np.float32(0.001),
                "albedo_land": np.float32(0.08),
                "emiss_land": np.float32(0.985),
                "soil_avail": np.float32(1.0),
                "gvf": np.float32(0.0),
                "forest_frac": np.float32(0.0),
                "urban_frac": np.float32(0.0),
                "soil_type": np.float32(0.0),
                "slope_x": np.float32(0.0),
                "slope_y": np.float32(0.0),
                "sky_view": np.float32(1.0),
                "snow_swe": np.float32(0.0),
                "snow_depth": np.float32(0.0),
                "snow_cover": np.float32(0.0),
            }
            for vn, dval in water_static_defaults.items():
                if vn in ds.variables:
                    arr = np.asarray(ds.variables[vn][:], dtype=np.float32).copy()
                    arr[restored_water] = dval
                    ds.variables[vn][:] = arr

            sst_arr = np.asarray(ds.variables["sst"][:], dtype=np.float32) if "sst" in ds.variables else None
            if "t_skin" in ds.variables and sst_arr is not None:
                ts_arr = np.asarray(ds.variables["t_skin"][:], dtype=np.float32).copy()
                if "snow_cover" in ds.variables and "ice_frac" in ds.variables:
                    ice_arr = np.clip(np.asarray(ds.variables["ice_frac"][:], dtype=np.float32), 0.0, 1.0)
                    t2_arr = np.asarray(ds.variables["t2m"][:], dtype=np.float32) if "t2m" in ds.variables else sst_arr
                    t_ice_sfc = np.minimum(np.float32(271.35), np.minimum(np.float32(273.15), t2_arr)).astype(np.float32)
                    ts_wat = np.where(
                        ice_arr > np.float32(0.0),
                        (np.float32(1.0) - ice_arr) * sst_arr + ice_arr * t_ice_sfc,
                        sst_arr,
                    ).astype(np.float32)
                else:
                    ts_wat = sst_arr
                ts_arr[restored_water] = ts_wat[restored_water]
                ds.variables["t_skin"][:] = ts_arr

            if "t_soil" in ds.variables:
                t_soil = np.asarray(ds.variables["t_soil"][:], dtype=np.float32).copy()
                if t_soil.ndim == 3:
                    t_wat_fill = sst_arr[restored_water] if sst_arr is not None else np.float32(273.15)
                    for lvl in range(t_soil.shape[0]):
                        t_soil[lvl, restored_water] = t_wat_fill
                    ds.variables["t_soil"][:] = t_soil

            if "q_soil" in ds.variables:
                q_soil = np.asarray(ds.variables["q_soil"][:], dtype=np.float32).copy()
                if q_soil.ndim == 3:
                    for lvl in range(q_soil.shape[0]):
                        q_soil[lvl, restored_water] = np.float32(0.0)
                    ds.variables["q_soil"][:] = q_soil

        # Reverse-direction guard: if any binary-land pixel had lm_cur < 0.5 and lacks valid land props
        # (e.g. a file built from scratch in v5.3.4 where 4,483 PIL-shifted cells had lm_4x <= 0.01),
        # fill ONLY sentinel-invalid land properties from nearest trusted core-land neighbor.
        n_repaired_land = 0
        cand_land = land_bin & (lm_cur < np.float32(0.5))
        trusted_land = land_bin & (lm_cur >= np.float32(0.5))
        if "soil_type" in ds.variables:
            st_cur = np.asarray(ds.variables["soil_type"][:], dtype=np.float32)
            trusted_land = trusted_land & (st_cur >= np.float32(0.5))
        if np.any(cand_land) and np.any(trusted_land):
            from echo_prep import _nearest_land_neighbor_indices

            src_j, src_i = _nearest_land_neighbor_indices(trusted_land)
            sentinel_checks = {
                "z0_land": lambda a: (~np.isfinite(a)) | (a <= np.float32(0.002)),
                "albedo_land": lambda a: (~np.isfinite(a)) | (a <= np.float32(0.09)),
                "emiss_land": lambda a: (~np.isfinite(a)) | (a < np.float32(0.85)) | (a > np.float32(0.995)),
                "soil_avail": lambda a: (~np.isfinite(a)) | (a >= np.float32(0.99)) | (a <= np.float32(0.0)),
                "gvf": lambda a: (~np.isfinite(a)) | (a < np.float32(0.0)),
                "forest_frac": lambda a: (~np.isfinite(a)) | (a < np.float32(0.0)),
                "urban_frac": lambda a: (~np.isfinite(a)) | (a < np.float32(0.0)),
                "soil_type": lambda a: (~np.isfinite(a)) | (a < np.float32(0.5)),
            }
            repaired_land_mask = np.zeros_like(cand_land)
            for vn, bad_fn in sentinel_checks.items():
                if vn not in ds.variables:
                    continue
                arr = np.asarray(ds.variables[vn][:], dtype=np.float32).copy()
                fix = cand_land & bad_fn(arr)
                if np.any(fix):
                    arr[fix] = arr[src_j[fix], src_i[fix]]
                    if vn == "soil_type":
                        arr = np.where(fix & (arr < np.float32(0.5)), np.float32(4.0), arr).astype(np.float32)
                    ds.variables[vn][:] = arr
                    repaired_land_mask |= fix

            if np.any(repaired_land_mask):
                if "t_skin" in ds.variables:
                    ts = np.asarray(ds.variables["t_skin"][:], dtype=np.float32).copy()
                    ts[repaired_land_mask] = ts[src_j[repaired_land_mask], src_i[repaired_land_mask]]
                    ds.variables["t_skin"][:] = ts
                if "t_soil" in ds.variables:
                    t_soil = np.asarray(ds.variables["t_soil"][:], dtype=np.float32).copy()
                    if t_soil.ndim == 3:
                        for lvl in range(t_soil.shape[0]):
                            t_soil[lvl, repaired_land_mask] = t_soil[lvl, src_j[repaired_land_mask], src_i[repaired_land_mask]]
                        ds.variables["t_soil"][:] = t_soil
                if "q_soil" in ds.variables:
                    q_soil = np.asarray(ds.variables["q_soil"][:], dtype=np.float32).copy()
                    if q_soil.ndim == 3:
                        bad_q = cand_land & ((~np.isfinite(q_soil[0])) | (q_soil[0] <= np.float32(0.01)))
                        fix_q = repaired_land_mask | bad_q
                        for lvl in range(q_soil.shape[0]):
                            q_soil[lvl, fix_q] = q_soil[lvl, src_j[fix_q], src_i[fix_q]]
                        ds.variables["q_soil"][:] = q_soil
            n_repaired_land = int(np.sum(repaired_land_mask))

        ds.v534_coastal_mask = np.int32(0)
        ds.v535_binary_coast = np.int32(1)

    return {
        "already_binary": False,
        "had_v534_attr": bool(v534_flag == 1),
        "repaired_water_cells": n_repaired_water,
        "repaired_land_cells": n_repaired_land,
    }


def repair_v536_ims_snow_margin(
    init_nc: Path,
    *,
    domain: str = "hrrr_hrdps_2km",
    cycle_utc: datetime | None = None,
    sfc_cache_dir: Path | None = None,
    snodas_data: dict | None = None,
    allow_remote_snodas: bool = False,
    ims_fallback_swe_kgm2: float = 3.5,
    ims_max_temp_k: float = 273.65,
    dataset_cls=None,
) -> dict[str, int | bool]:
    """Idempotently repair binary-IMS over-stamped marginal snow cells on a cached Drive echo_init.nc.

    In pre-v5.3.6 `stamp_ims_snodas_snow`, binary IMS `code == 4` unconditionally stamped
    `snow_cover = 1.0`, `snow_swe = max(snow_swe, 10.0)`, and `snow_depth = max(snow_depth, 0.04)`
    across all `ims_r >= 0.5` cells, overwriting valid `0..9.9 kg/m^2` 1 km NOHRSC SNODAS cells and
    warm (`T > 273.65 K`) trace/frost margins. Because genuine GDPS/SNODAS cells with `SWE < 25` and
    `depth < 0.10` always obey `snow_cover = max(SWE/25, depth/0.10) < 1.0`, any land pixel with
    `snow_cover > 0.99 & snow_swe < 24.9 & snow_depth < 0.099` is uniquely identified as an old
    binary-IMS override:
      - O(1) 0-ULP fast skip when `v536_snow_init == 1` or zero IMS-overstamped pixels exist.
      - Where 1 km SNODAS is available (passed via `snodas_data` or cached in `sfc_cache_dir`),
        restores exact SNODAS `snow_swe`, `snow_depth`, and fractional `snow_cover`.
      - Outside SNODAS (`~snodas_valid`), clears warm marginal (`t2m > 273.65 K`, or warm sub-soil
        `t_soil[1] > 274.65 K` with `t2m > 273.15 K`) `10 kg/m^2` IMS stamps to `0.0` and trims cold
        IMS-floored `10 kg/m^2` margins to conservative `3.5 kg/m^2` (`depth = 0.014 m`, `cover = 0.14`).
      - Un-clamps warm `t_skin` / `t_soil[0]` on cleared/partial cells while preserving water cells,
        snow-free land, and deep snowpack (`>= 25 kg/m^2`) 0-ULP bit-for-bit.
      - Stamps `v536_snow_init = 1`.
    """
    import numpy as np

    if dataset_cls is None:
        import netCDF4 as nc4
        ds_opener = nc4.Dataset
    else:
        ds_opener = dataset_cls

    with ds_opener(str(init_nc), "r+") as ds:
        if int(getattr(ds, "v536_snow_init", 0)) == 1:
            return {
                "already_repaired": True,
                "snodas_restored_cells": 0,
                "warm_cleared_cells": 0,
                "cold_trimmed_cells": 0,
            }

        if not all(v in ds.variables for v in ("land_mask", "snow_swe", "snow_cover")):
            ds.v536_snow_init = np.int32(1)
            return {
                "already_repaired": True,
                "snodas_restored_cells": 0,
                "warm_cleared_cells": 0,
                "cold_trimmed_cells": 0,
            }

        lm = np.asarray(ds.variables["land_mask"][:], dtype=np.float32)
        land = lm >= np.float32(0.5)
        swe_old = np.asarray(ds.variables["snow_swe"][:], dtype=np.float32)
        cov_old = np.asarray(ds.variables["snow_cover"][:], dtype=np.float32)
        dep_old = (
            np.asarray(ds.variables["snow_depth"][:], dtype=np.float32)
            if "snow_depth" in ds.variables
            else (swe_old / np.float32(250.0)).astype(np.float32)
        )

        ims_overstamped = land & (cov_old > np.float32(0.99)) & (swe_old < np.float32(24.9)) & (dep_old < np.float32(0.099))
        if not np.any(ims_overstamped):
            ds.v536_snow_init = np.int32(1)
            return {
                "already_repaired": True,
                "snodas_restored_cells": 0,
                "warm_cleared_cells": 0,
                "cold_trimmed_cells": 0,
            }

        ny, nx = lm.shape
        swe_new = swe_old.copy()
        dep_new = dep_old.copy()
        cov_new = cov_old.copy()

        # Try loading local cached SNODAS (or explicit snodas_data) if available
        sn_use = snodas_data
        if sn_use is None and sfc_cache_dir is not None and Path(sfc_cache_dir).is_dir():
            try:
                from fetch_surface_analysis import fetch_snodas_snow, load_snodas_file

                if cycle_utc is not None:
                    ymd = cycle_utc.strftime("%Y%m%d")
                    for cand_name in (f"SNODAS_{ymd}.tar", f"SNODAS_unmasked_{ymd}.tar"):
                        cand_p = Path(sfc_cache_dir) / cand_name
                        if cand_p.exists() and cand_p.stat().st_size > 1024:
                            sn_use = load_snodas_file(cand_p)
                            break
                if sn_use is None and allow_remote_snodas and cycle_utc is not None:
                    sn_use = fetch_snodas_snow(cycle_utc, Path(sfc_cache_dir), allow_remote=True, timeout=6)
            except Exception:
                sn_use = None

        snodas_valid = np.zeros((ny, nx), dtype=bool)
        n_snodas_restored = 0
        if sn_use is not None:
            try:
                from fetch_surface_analysis import regrid_latlon_to_echo
                from grid import LambertConformalProjection, PRESETS, build_grid_coords

                if "lat" in ds.variables and "lon" in ds.variables:
                    dst_lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
                    dst_lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
                elif hasattr(ds, "dx") and hasattr(ds, "ref_lat"):
                    dx = float(getattr(ds, "dx", 2000.0))
                    dy = float(getattr(ds, "dy", dx))
                    proj = LambertConformalProjection(
                        float(getattr(ds, "ref_lat", 35.5)),
                        float(getattr(ds, "ref_lon", -95.0)),
                        float(getattr(ds, "truelat1", 30.0)),
                        float(getattr(ds, "truelat2", 42.0)),
                    )
                    x_1d = (np.arange(nx, dtype=np.float64) + 0.5) * dx - 0.5 * nx * dx
                    y_1d = (np.arange(ny, dtype=np.float64) + 0.5) * dy - 0.5 * ny * dy
                    xm, ym = np.meshgrid(x_1d, y_1d)
                    la2, lo2 = proj.xy_to_latlon(xm, ym)
                    dst_lat, dst_lon = la2.astype(np.float32), lo2.astype(np.float32)
                else:
                    coords = build_grid_coords(PRESETS[domain])
                    dst_lat = np.asarray(coords["lat"], dtype=np.float32)
                    dst_lon = np.asarray(coords["lon"], dtype=np.float32)

                s_lat, s_lon = sn_use["lat"], sn_use["lon"]
                swe_r = dep_r = None
                swe_v = np.zeros((ny, nx), dtype=bool)
                dep_v = np.zeros((ny, nx), dtype=bool)
                if sn_use.get("snow_swe") is not None:
                    swe_r, swe_v = regrid_latlon_to_echo(s_lat, s_lon, sn_use["snow_swe"], dst_lat, dst_lon, method="linear")
                    swe_v &= land & np.isfinite(swe_r)
                if sn_use.get("snow_depth") is not None:
                    dep_r, dep_v = regrid_latlon_to_echo(s_lat, s_lon, sn_use["snow_depth"], dst_lat, dst_lon, method="linear")
                    dep_v &= land & np.isfinite(dep_r)
                snodas_valid = swe_v | dep_v
                fix_sn = ims_overstamped & snodas_valid
                if np.any(fix_sn):
                    if swe_r is not None:
                        swe_new = np.where(fix_sn & swe_v, np.clip(swe_r, 0.0, 3000.0), swe_new).astype(np.float32)
                    if dep_r is not None:
                        dep_new = np.where(fix_sn & dep_v, np.clip(dep_r, 0.0, 12.0), dep_new).astype(np.float32)
                    elif swe_r is not None:
                        dep_new = np.where(fix_sn & swe_v, swe_new / np.float32(250.0), dep_new).astype(np.float32)
                    cov_new = np.where(
                        fix_sn,
                        np.clip(np.maximum(swe_new / np.float32(25.0), dep_new / np.float32(0.10)), 0.0, 1.0),
                        cov_new,
                    ).astype(np.float32)
                    n_snodas_restored = int(np.sum(fix_sn))
            except Exception:
                snodas_valid = np.zeros((ny, nx), dtype=bool)

        # Outside SNODAS (~snodas_valid), repair IMS-overstamped pixels directly using untouched t2m / t_soil[1]
        t_skin_old = np.asarray(ds.variables["t_skin"][:], dtype=np.float32) if "t_skin" in ds.variables else None
        t2m = np.asarray(ds.variables["t2m"][:], dtype=np.float32) if "t2m" in ds.variables else t_skin_old
        t_soil = np.asarray(ds.variables["t_soil"][:], dtype=np.float32) if "t_soil" in ds.variables else None
        t_soil1 = t_soil[1] if (t_soil is not None and t_soil.ndim == 3 and t_soil.shape[0] >= 2) else None

        warm_margin = np.zeros((ny, nx), dtype=bool)
        if t2m is not None:
            warm_margin |= t2m > np.float32(ims_max_temp_k)
        if t_skin_old is not None:
            warm_margin |= t_skin_old > np.float32(ims_max_temp_k)
        if t_soil1 is not None and t2m is not None:
            warm_margin |= (t_soil1 > np.float32(274.65)) & (t2m > np.float32(273.15))
        if t_soil1 is not None:
            # SNOW-1: Unfrozen 10-40 cm root-zone soil (> +3 C) guards against nocturnal valley drainage
            warm_margin |= (swe_old < np.float32(0.5)) & (t_soil1 > np.float32(276.15))

        rem_ims = ims_overstamped & (~snodas_valid)
        ims_floored_10 = rem_ims & (swe_old <= np.float32(10.05)) & (dep_old <= np.float32(0.0405))
        warm_clear = ims_floored_10 & warm_margin
        cold_trim = ims_floored_10 & (~warm_margin)
        mid_cov_fix = rem_ims & (~ims_floored_10)

        fb_swe = np.float32(ims_fallback_swe_kgm2)
        fb_dep = np.float32(float(ims_fallback_swe_kgm2) / 250.0)
        fb_cov = np.float32(min(1.0, max(float(fb_swe) / 25.0, float(fb_dep) / 0.10)))

        if np.any(warm_clear):
            swe_new = np.where(warm_clear, np.float32(0.0), swe_new).astype(np.float32)
            dep_new = np.where(warm_clear, np.float32(0.0), dep_new).astype(np.float32)
            cov_new = np.where(warm_clear, np.float32(0.0), cov_new).astype(np.float32)
        if np.any(cold_trim):
            swe_new = np.where(cold_trim, fb_swe, swe_new).astype(np.float32)
            dep_new = np.where(cold_trim, fb_dep, dep_new).astype(np.float32)
            cov_new = np.where(cold_trim, fb_cov, cov_new).astype(np.float32)
        if np.any(mid_cov_fix):
            cov_new = np.where(
                mid_cov_fix,
                np.clip(np.maximum(swe_new / np.float32(25.0), dep_new / np.float32(0.10)), 0.0, 1.0),
                cov_new,
            ).astype(np.float32)

        changed = (swe_new != swe_old) | (dep_new != dep_old) | (cov_new != cov_old)
        if np.any(changed):
            ds.variables["snow_swe"][:] = swe_new
            if "snow_depth" in ds.variables:
                ds.variables["snow_depth"][:] = dep_new
            ds.variables["snow_cover"][:] = cov_new

            cleared_now = changed & (swe_new <= np.float32(0.1)) & (dep_new <= np.float32(1.0e-4))
            partial_now = changed & (~cleared_now)

            if "t_snow0" in ds.variables and np.any(cleared_now):
                tsn0 = np.asarray(ds.variables["t_snow0"][:], dtype=np.float32).copy()
                tsn0[cleared_now] = np.float32(0.0)
                ds.variables["t_snow0"][:] = tsn0
            if "t_snow1" in ds.variables and np.any(cleared_now):
                tsn1 = np.asarray(ds.variables["t_snow1"][:], dtype=np.float32).copy()
                tsn1[cleared_now] = np.float32(0.0)
                ds.variables["t_snow1"][:] = tsn1

            # Restore artificially clamped sub-snow t_soil[0] on cleared/partial warm cells
            t_soil0_ref = None
            if t_soil is not None and t_soil.ndim == 3 and t_soil.shape[0] >= 2:
                ts_upd = t_soil.copy()
                warm_sub = changed & (ts_upd[1] > np.float32(273.15)) & (ts_upd[0] <= np.float32(273.16))
                if np.any(warm_sub):
                    ts_upd[0] = np.where(
                        warm_sub,
                        (np.float32(1.0) - cov_new) * ts_upd[1] + cov_new * np.float32(273.15),
                        ts_upd[0],
                    ).astype(np.float32)
                    ds.variables["t_soil"][:] = ts_upd
                t_soil0_ref = ts_upd[0]

            # Restore artificially clamped t_skin on cleared/partial warm cells (water strictly untouched!)
            if t_skin_old is not None and t2m is not None:
                ts_prior_est = (
                    np.float32(0.5) * (t2m + t_soil0_ref)
                    if t_soil0_ref is not None
                    else t2m
                )
                warm_skin_clamped = changed & (t2m > np.float32(273.15)) & (t_skin_old <= np.float32(273.16))
                if np.any(warm_skin_clamped):
                    ts_new = t_skin_old.copy()
                    ts_restored = np.maximum(t_skin_old, ts_prior_est)
                    ts_new = np.where(
                        warm_skin_clamped & cleared_now,
                        ts_restored,
                        ts_new,
                    ).astype(np.float32)
                    ts_new = np.where(
                        warm_skin_clamped & partial_now,
                        (np.float32(1.0) - cov_new) * ts_restored + cov_new * np.minimum(np.float32(273.15), t_skin_old),
                        ts_new,
                    ).astype(np.float32)
                    ds.variables["t_skin"][:] = ts_new

        ds.v536_snow_init = np.int32(1)

    return {
        "already_repaired": False,
        "snodas_restored_cells": n_snodas_restored,
        "warm_cleared_cells": int(np.sum(warm_clear)),
        "cold_trimmed_cells": int(np.sum(cold_trim)),
    }


def repair_v537_cached_init(
    init_nc: Path,
    *,
    domain: str = "hrrr_hrdps_2km",
    smap_valid_mask=None,
    dataset_cls=None,
) -> dict[str, int | bool]:
    """Unified idempotent <1 s in-place v5.3.7 repair for cached Drive `echo_init.nc`.

    Applies all three v5.3.7 initialization repairs in a single fast pass (`v537_init_repaired = 1`):
      (a) Bridged-marine `inland_non_glsea` warm-lake SST heal: identifies non-GLSEA continental
          inland lakes (`land_mask < 0.5 & ~build_marine_water_mask & ~glsea_5lakes`) contaminated
          by `jplMURSST41` ocean-OI-prior / nearest-neighbor coastal extrapolation (`16-22 C` in
          winter onto alpine/desert lakes such as Tahoe, Mead, Powell, Pyramid, Great Salt Lake,
          Yellowstone) and heals `sst`, `t_lake_ml`, `t_skin`, `ice_frac`, and `h_ice` uniformly
          across each contaminated lake while leaving 100% of oceans, bridged tidal estuaries,
          land cells, and the 5 Laurentian Great Lakes (`GLSEA`) 0-ULP bit-for-bit untouched.
      (b) `PHYS-S7b`: Non-SMAP sub-humid/humid (`soil_avail > 0.25`) GDPS ISBA (`fc ~ 0.22`) ->
          USDA (`theta_fc`) porosity translation (`max(q_raw, ...)`), strictly 0-ULP on arid deserts
          & semi-arid West TX (`soil_avail <= 0.25`), water, and SMAP-stamped cells.
      (c) `PHYS-S7c`: Clamps fake urban forest canopy (`forest_frac <= (1 - urban_frac)^2` where
          `urban_frac >= 0.15`), preserving rural `urban_frac < 0.15` 0-ULP untouched.
    """
    from collections import deque
    import numpy as np
    from fetch_drivers import calibrate_driver_isba_to_usda_soil_moisture
    from grid import LambertConformalProjection, PRESETS, build_grid_coords
    from static_geo import build_glsea_great_lakes_mask, build_marine_water_mask, exact_edt_2d

    if dataset_cls is None:
        try:
            import netCDF4 as nc4
            ds_opener = nc4.Dataset
        except ImportError:
            import h5py

            class _H5CompatDataset:
                def __init__(self, p: str, mode: str = "r+") -> None:
                    object.__setattr__(self, "_h5", h5py.File(p, mode))
                    object.__setattr__(self, "variables", self._h5)

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc_val, exc_tb):
                    self._h5.close()
                    return False

                def __getattr__(self, name: str):
                    h5 = object.__getattribute__(self, "_h5")
                    if name in h5.attrs:
                        v = h5.attrs[name]
                        if hasattr(v, "flat") and getattr(v, "size", 0) == 1:
                            v = v.flat[0]
                        if isinstance(v, (bytes, np.bytes_)):
                            v = v.decode("utf-8", errors="replace")
                        return v
                    raise AttributeError(name)

                def __setattr__(self, name: str, value) -> None:
                    if name.startswith("_") or name == "variables":
                        object.__setattr__(self, name, value)
                    else:
                        object.__getattribute__(self, "_h5").attrs[name] = value

            ds_opener = _H5CompatDataset
    else:
        ds_opener = dataset_cls

    with ds_opener(str(init_nc), "r+") as ds:
        if int(getattr(ds, "v537_init_repaired", 0)) == 1:
            return {
                "already_repaired": True,
                "inland_lake_repaired_cells": 0,
                "qsoil_calibrated_cells": 0,
                "urban_forest_clamped_cells": 0,
            }

        if "land_mask" not in ds.variables:
            ds.v537_init_repaired = np.int32(1)
            ds.v537_inland_lake_sst = np.int32(1)
            return {
                "already_repaired": True,
                "inland_lake_repaired_cells": 0,
                "qsoil_calibrated_cells": 0,
                "urban_forest_clamped_cells": 0,
            }

        lm = np.asarray(ds.variables["land_mask"][:], dtype=np.float32)
        ny, nx = lm.shape
        water = lm < np.float32(0.5)
        land = ~water

        # Resolve 2D (lat, lon) and grid spacing dx_km
        dx_m = float(getattr(ds, "dx", PRESETS.get(domain, PRESETS["hrrr_hrdps_2km"]).dx))
        dy_m = float(getattr(ds, "dy", dx_m))
        dx_km = max(0.25, 0.5 * (dx_m + dy_m) * 1.0e-3)
        if "lat" in ds.variables and "lon" in ds.variables:
            dst_lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
            dst_lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
        elif hasattr(ds, "ref_lat") and hasattr(ds, "ref_lon"):
            proj = LambertConformalProjection(
                float(getattr(ds, "ref_lat", 35.5)),
                float(getattr(ds, "ref_lon", -95.0)),
                float(getattr(ds, "truelat1", 30.0)),
                float(getattr(ds, "truelat2", 42.0)),
            )
            x_1d = (np.arange(nx, dtype=np.float64) + 0.5) * dx_m - 0.5 * nx * dx_m
            y_1d = (np.arange(ny, dtype=np.float64) + 0.5) * dy_m - 0.5 * ny * dy_m
            xm, ym = np.meshgrid(x_1d, y_1d)
            la2, lo2 = proj.xy_to_latlon(xm, ym)
            dst_lat, dst_lon = la2.astype(np.float32), lo2.astype(np.float32)
        elif domain in PRESETS and (PRESETS[domain].ny, PRESETS[domain].nx) == (ny, nx):
            coords = build_grid_coords(PRESETS[domain])
            dst_lat = np.asarray(coords["lat"], dtype=np.float32)
            dst_lon = np.asarray(coords["lon"], dtype=np.float32)
        else:
            la1 = np.linspace(25.0, 50.0, ny, dtype=np.float32)
            lo1 = np.linspace(-125.0, -70.0, nx, dtype=np.float32)
            dst_lon, dst_lat = np.meshgrid(lo1, la1)

        h_topo = np.asarray(ds.variables["h_topo"][:], dtype=np.float32) if "h_topo" in ds.variables else None

        # --------------------------------------------------------------------
        # (a) Bridged-marine `inland_non_glsea` warm-lake SST heal (#109)
        # --------------------------------------------------------------------
        n_lake_rep = 0
        if "sst" in ds.variables and np.any(water) and np.any(land):
            marine = build_marine_water_mask(
                lm, h_topo, lat=dst_lat, lon=dst_lon, dx_km=dx_km, max_coastal_dist_km=15.0
            )
            glsea_5lakes = build_glsea_great_lakes_mask(
                dst_lat, dst_lon, lm, h_topo, marine_mask=marine
            )
            inland_non_glsea = water & (~marine) & (~glsea_5lakes)
            if np.any(inland_non_glsea):
                sst_old = np.asarray(ds.variables["sst"][:], dtype=np.float32)
                t2m_arr = (
                    np.asarray(ds.variables["t2m"][:], dtype=np.float32)
                    if "t2m" in ds.variables
                    else (
                        np.asarray(ds.variables["t_skin"][:], dtype=np.float32)
                        if "t_skin" in ds.variables
                        else np.full((ny, nx), 278.0, dtype=np.float32)
                    )
                )
                t_soil_arr = np.asarray(ds.variables["t_soil"][:], dtype=np.float32) if "t_soil" in ds.variables else None
                if t_soil_arr is not None and t_soil_arr.ndim == 3 and t_soil_arr.shape[0] >= 1:
                    t_soil_deep = t_soil_arr[-1]
                elif t_soil_arr is not None and t_soil_arr.ndim == 2:
                    t_soil_deep = t_soil_arr
                else:
                    t_soil_deep = None

                edt_res = exact_edt_2d(land, return_indices=True)
                assert isinstance(edt_res, tuple)
                _, lj, li = edt_res
                t_air_near = t2m_arr[lj, li]
                t_land_ref = (
                    (np.float32(0.65) * t_soil_deep[lj, li] + np.float32(0.35) * t_air_near).astype(np.float32)
                    if t_soil_deep is not None
                    else t_air_near.astype(np.float32)
                )

                h_lake = (
                    np.asarray(ds.variables["lake_depth"][:], dtype=np.float32)
                    if "lake_depth" in ds.variables
                    else np.where(inland_non_glsea, np.float32(15.0), np.float32(0.0)).astype(np.float32)
                )
                f_deep = np.clip((h_lake - np.float32(8.0)) / np.float32(35.0), np.float32(0.0), np.float32(1.0))
                t_turnover = np.where(
                    t_land_ref >= np.float32(272.15),
                    np.float32(273.15) + np.float32(5.5) * f_deep,
                    np.where(
                        t_land_ref >= np.float32(269.15),
                        np.float32(273.15) + np.float32(5.5) * f_deep * ((t_land_ref - np.float32(269.15)) / np.float32(3.0)),
                        np.float32(273.15),
                    ),
                ).astype(np.float32)
                t_lake_eq = np.clip(np.maximum(t_land_ref, t_turnover), 273.15, 303.15).astype(np.float32)

                seed_anom = inland_non_glsea & (sst_old > np.maximum(np.float32(277.15), t_lake_eq + np.float32(3.5)))
                if np.any(seed_anom):
                    # Propagate across 8-connected anomalous inland lake basins to heal 15 K MUR 0.05-deg stride cliffs!
                    in_anom_basin = seed_anom.copy()
                    try:
                        from scipy.ndimage import label as _sp_label  # type: ignore
                        lbls, n_c = _sp_label(inland_non_glsea, structure=np.ones((3, 3), dtype=np.int32))
                        if n_c > 0:
                            hit_ids = np.unique(lbls[seed_anom])
                            hit_lut = np.zeros(int(n_c) + 1, dtype=bool)
                            hit_lut[hit_ids] = True
                            hit_lut[0] = False
                            in_anom_basin = hit_lut[lbls]
                    except Exception:
                        inl_l = inland_non_glsea.tolist()
                        vis_l = in_anom_basin.tolist()
                        q: deque[tuple[int, int]] = deque(zip(*np.where(seed_anom)))
                        while q:
                            cj, ci = q.popleft()
                            for nj in range(max(0, cj - 1), min(ny, cj + 2)):
                                for ni in range(max(0, ci - 1), min(nx, ci + 2)):
                                    if inl_l[nj][ni] and not vis_l[nj][ni]:
                                        vis_l[nj][ni] = True
                                        q.append((nj, ni))
                        in_anom_basin = np.asarray(vis_l, dtype=bool)

                    fix_lake = in_anom_basin & (sst_old > t_lake_eq + np.float32(0.25))
                    if np.any(fix_lake):
                        n_lake_rep = int(np.sum(fix_lake))
                        sst_new = np.where(fix_lake, t_lake_eq, sst_old).astype(np.float32)
                        ds.variables["sst"][:] = sst_new

                        ice_old = (
                            np.asarray(ds.variables["ice_frac"][:], dtype=np.float32)
                            if "ice_frac" in ds.variables
                            else np.zeros((ny, nx), dtype=np.float32)
                        )
                        ice_diag = np.where(
                            t_land_ref < np.float32(270.15),
                            np.clip((np.float32(270.65) - t_land_ref) / np.float32(6.0), 0.0, 0.85),
                            ice_old,
                        ).astype(np.float32)
                        ice_new = np.where(fix_lake, np.maximum(ice_old, ice_diag), ice_old).astype(np.float32)
                        if "ice_frac" in ds.variables and np.any(ice_new != ice_old):
                            ds.variables["ice_frac"][:] = ice_new

                        if "h_ice" in ds.variables:
                            hi_old = np.asarray(ds.variables["h_ice"][:], dtype=np.float32)
                            hi_diag = np.where(
                                ice_new > np.float32(0.02),
                                np.float32(0.08) * ice_new + np.float32(0.25) * (ice_new ** 2),
                                np.float32(0.0),
                            ).astype(np.float32)
                            hi_new = np.where(fix_lake, np.maximum(hi_old, hi_diag), hi_old).astype(np.float32)
                            if np.any(hi_new != hi_old):
                                ds.variables["h_ice"][:] = hi_new

                        if "t_lake_ml" in ds.variables:
                            tml_old = np.asarray(ds.variables["t_lake_ml"][:], dtype=np.float32)
                            tml_new = np.where(fix_lake, np.maximum(np.float32(273.15), sst_new), tml_old).astype(np.float32)
                            ds.variables["t_lake_ml"][:] = tml_new

                        if "t_skin" in ds.variables:
                            tsk_old = np.asarray(ds.variables["t_skin"][:], dtype=np.float32)
                            t_ice_sfc = np.minimum(np.float32(273.15), t2m_arr).astype(np.float32)
                            tsk_wat = ((np.float32(1.0) - ice_new) * sst_new + ice_new * t_ice_sfc).astype(np.float32)
                            ds.variables["t_skin"][:] = np.where(fix_lake, tsk_wat, tsk_old).astype(np.float32)

        # --------------------------------------------------------------------
        # (b) PHYS-S7b: Non-SMAP sub-humid/humid ISBA -> USDA q_soil (#113)
        # --------------------------------------------------------------------
        n_qsoil_cal = 0
        has_smap_attr = int(getattr(ds, "v537_smap_stamped", 0)) == 1
        already_s7b = int(getattr(ds, "v539_qsoil_s7b_applied", 0)) == 1
        src_model_str = str(getattr(ds, "source_model", "") or "").upper()
        is_isba_drv = not any(tok in src_model_str for tok in ("GFS", "HRRR", "RAP", "RRFS", "ERA5", "ECMWF", "IFS"))
        if (
            "q_soil" in ds.variables
            and "soil_avail" in ds.variables
            and (not has_smap_attr)
            and (not already_s7b)
            and is_isba_drv
        ):
            q_old = np.asarray(ds.variables["q_soil"][:], dtype=np.float32)
            sa_arr = np.asarray(ds.variables["soil_avail"][:], dtype=np.float32)
            st_arr = np.asarray(ds.variables["soil_type"][:], dtype=np.float32) if "soil_type" in ds.variables else None
            q_new = calibrate_driver_isba_to_usda_soil_moisture(
                q_old,
                lm,
                soil_type=st_arr,
                soil_avail=sa_arr,
                smap_valid_mask=smap_valid_mask,
            )
            diff_q = (
                np.any(np.abs(q_new - q_old) > np.float32(1.0e-7), axis=0)
                if q_new.ndim == 3
                else (np.abs(q_new - q_old) > np.float32(1.0e-7))
            )
            if np.any(diff_q):
                n_qsoil_cal = int(np.sum(diff_q))
                ds.variables["q_soil"][:] = q_new
            ds.v539_qsoil_s7b_applied = np.int32(1)

        # --------------------------------------------------------------------
        # (c) PHYS-S7c: Urban fake-forest clamp on urban_frac >= 0.15 (#113)
        # --------------------------------------------------------------------
        n_urb_clamp = 0
        if "urban_frac" in ds.variables and "forest_frac" in ds.variables:
            uf = np.clip(np.asarray(ds.variables["urban_frac"][:], dtype=np.float32), 0.0, 1.0)
            ff = np.asarray(ds.variables["forest_frac"][:], dtype=np.float32)
            urb_gate = land & (uf >= np.float32(0.15))
            if np.any(urb_gate):
                cap_sq = ((np.float32(1.0) - uf) ** 2).astype(np.float32)
                ff_new = np.where(urb_gate, np.minimum(ff, cap_sq), ff).astype(np.float32)
                clamped = ff_new < (ff - np.float32(1.0e-7))
                if np.any(clamped):
                    n_urb_clamp = int(np.sum(clamped))
                    ds.variables["forest_frac"][:] = ff_new

        ds.v537_inland_lake_sst = np.int32(1)
        ds.v537_init_repaired = np.int32(1)

    return {
        "already_repaired": False,
        "inland_lake_repaired_cells": n_lake_rep,
        "qsoil_calibrated_cells": n_qsoil_cal,
        "urban_forest_clamped_cells": n_urb_clamp,
    }


repair_v537_inland_lake_sst = repair_v537_cached_init


def invert_v537_qsoil_calibration(
    q_cal: np.ndarray,
    land_mask: np.ndarray,
    *,
    soil_type: np.ndarray | None = None,
    soil_avail: np.ndarray | None = None,
    n_iters: int = 22,
) -> np.ndarray:
    """SEB-1b: Exact 22-step vectorized bisection inverse of v5.3.7 PHYS-S7b `calibrate_driver_isba_to_usda_soil_moisture`.

    Restores single-counted raw driver `q_soil` to < 2e-7 m^3/m^3 precision on sub-humid/humid
    non-SMAP land (`soil_avail > 0.25`) while leaving arid land (`soil_avail <= 0.25`) and water
    0-ULP bit-for-bit untouched.
    """
    import numpy as np
    from fetch_drivers import _USDA_SOIL_HYDRAULICS

    q_arr = np.asarray(q_cal, dtype=np.float32)
    q_out = q_arr.copy()
    if soil_avail is None:
        return q_out

    is_3d = q_arr.ndim == 3
    q2 = q_out[0] if is_3d else q_out
    land = np.asarray(land_mask, dtype=np.float32) >= np.float32(0.5)
    sa = np.asarray(soil_avail, dtype=np.float32)
    w_sub = np.clip((sa - np.float32(0.25)) / np.float32(0.16), np.float32(0.0), np.float32(1.0)).astype(np.float64)
    active = land & (w_sub > 0.0)
    if not np.any(active):
        return q_out

    theta_wilt = np.full(q2.shape, 0.10, dtype=np.float64)
    theta_fc = np.full(q2.shape, 0.36, dtype=np.float64)
    theta_sat = np.full(q2.shape, 0.485, dtype=np.float64)
    if soil_type is not None:
        st_int = np.rint(np.asarray(soil_type, dtype=np.float32)).astype(np.int32)
        for cid, (tw, tfc, tsat) in _USDA_SOIL_HYDRAULICS.items():
            m = st_int == cid
            if np.any(m):
                theta_wilt[m] = float(tw)
                theta_fc[m] = float(tfc)
                theta_sat[m] = float(tsat)

    w_blend = 0.65 * w_sub
    one_m_w = 1.0 - w_blend
    span_fc = theta_fc - theta_wilt

    def _inv_layer(layer: np.ndarray) -> np.ndarray:
        tgt = layer.astype(np.float64)
        lo = np.full(tgt.shape, 0.02, dtype=np.float64)
        hi = np.minimum(0.60, tgt)
        for _ in range(max(1, int(n_iters))):
            mid = 0.5 * (lo + hi)
            s_isba = np.clip((mid - 0.06) / 0.16, 0.0, 1.0)
            q_usda = theta_wilt + s_isba * span_fc
            f_mid = np.minimum(theta_sat, np.maximum(mid, one_m_w * mid + w_blend * q_usda))
            go_hi = f_mid < tgt
            lo = np.where(go_hi, mid, lo)
            hi = np.where(go_hi, hi, mid)
        q_inv = (0.5 * (lo + hi)).astype(np.float32)
        return np.where(active, q_inv, layer).astype(np.float32)

    if is_3d:
        for k in range(q_out.shape[0]):
            q_out[k] = _inv_layer(q_out[k])
    else:
        q_out = _inv_layer(q_out)
    return q_out


def repair_v538_cached_init(
    init_nc: Path,
    *,
    domain: str = "hrrr_hrdps_2km",
    cycle_utc: datetime | None = None,
    static_geo_dir: Path | None = None,
    dataset_cls=None,
) -> dict[str, int | bool]:
    """Idempotent v5.3.8 cached-init repair (`v538_init_repaired = 1`, SEB-1b + P6-SFC1 + P7-SFC1).

    Applied safely to reused `echo_init.nc` files:
      (a) `SEB-1b` inverse: if `v537_init_repaired == 1` and `v537_smap_stamped == 0`, runs exact
          22-step bisection `invert_v537_qsoil_calibration` (using pre-refresh `soil_avail`) to
          restore raw single-counted driver `q_soil`.
      (b) `SEB-1b` + `P6-SFC1`: refreshes `(soil_avail, gvf, albedo_land, emiss_land, z0_land)`
          with corrected `seasonal_greenness` `(lat-19)/13` and un-inflated `z0_land = z0_veg`
          (no `+0.002*sigma_h`), and writes plane-detrended 5x5 `sigma_h` into `echo_init.nc`.
      (c) Deep monomictic inland lakes (`lake_depth > 25 m`, e.g. Tahoe/Champlain): applies
          depth-lagged thermal inertia floor so deep lakes never freeze at 0 C.
      (d) `P7-SFC1`: diagnoses `h_ice` from `ice_frac` on any frozen water cell missing `h_ice`.
    """
    import numpy as np
    from grid import LambertConformalProjection, PRESETS, build_grid_coords
    from static_geo import (
        _local_terrain_std,
        build_glsea_great_lakes_mask,
        build_marine_water_mask,
        classify_na_biome_surface_params,
        estimate_lake_depth_2d,
        exact_edt_2d,
    )

    if dataset_cls is None:
        try:
            import netCDF4 as nc4
            ds_opener = nc4.Dataset
        except ImportError:
            import h5py

            class _H5CompatDataset:
                def __init__(self, p: str, mode: str = "r+") -> None:
                    object.__setattr__(self, "_h5", h5py.File(p, mode))
                    object.__setattr__(self, "variables", self._h5)

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc_val, exc_tb):
                    self._h5.close()
                    return False

                def __getattr__(self, name: str):
                    h5 = object.__getattribute__(self, "_h5")
                    if name in h5.attrs:
                        v = h5.attrs[name]
                        if hasattr(v, "flat") and getattr(v, "size", 0) == 1:
                            v = v.flat[0]
                        if isinstance(v, (bytes, np.bytes_)):
                            v = v.decode("utf-8", errors="replace")
                        return v
                    raise AttributeError(name)

                def __setattr__(self, name: str, value) -> None:
                    if name.startswith("_") or name == "variables":
                        object.__setattr__(self, name, value)
                    else:
                        object.__getattribute__(self, "_h5").attrs[name] = value

            ds_opener = _H5CompatDataset
    else:
        ds_opener = dataset_cls

    with ds_opener(str(init_nc), "r+") as ds:
        if int(getattr(ds, "v538_init_repaired", 0)) == 1:
            return {
                "already_repaired": True,
                "qsoil_inverted_cells": 0,
                "phenology_refreshed": False,
                "sigma_h_written": False,
                "deep_lake_warmed_cells": 0,
                "frozen_lake_hice_restored": 0,
            }

        if "land_mask" not in ds.variables:
            ds.v538_init_repaired = np.int32(1)
            return {
                "already_repaired": True,
                "qsoil_inverted_cells": 0,
                "phenology_refreshed": False,
                "sigma_h_written": False,
                "deep_lake_warmed_cells": 0,
                "frozen_lake_hice_restored": 0,
            }

        lm = np.asarray(ds.variables["land_mask"][:], dtype=np.float32)
        ny, nx = lm.shape
        water = lm < np.float32(0.5)
        land = ~water

        dx_m = float(getattr(ds, "dx", PRESETS.get(domain, PRESETS["hrrr_hrdps_2km"]).dx))
        dy_m = float(getattr(ds, "dy", dx_m))
        dx_km = max(0.25, 0.5 * (dx_m + dy_m) * 1.0e-3)
        if "lat" in ds.variables and "lon" in ds.variables:
            dst_lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
            dst_lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
        elif hasattr(ds, "ref_lat") and hasattr(ds, "ref_lon"):
            proj = LambertConformalProjection(
                float(getattr(ds, "ref_lat", 35.5)),
                float(getattr(ds, "ref_lon", -95.0)),
                float(getattr(ds, "truelat1", 30.0)),
                float(getattr(ds, "truelat2", 42.0)),
            )
            x_1d = (np.arange(nx, dtype=np.float64) + 0.5) * dx_m - 0.5 * nx * dx_m
            y_1d = (np.arange(ny, dtype=np.float64) + 0.5) * dy_m - 0.5 * ny * dy_m
            xm, ym = np.meshgrid(x_1d, y_1d)
            la2, lo2 = proj.xy_to_latlon(xm, ym)
            dst_lat, dst_lon = la2.astype(np.float32), lo2.astype(np.float32)
        elif domain in PRESETS and (PRESETS[domain].ny, PRESETS[domain].nx) == (ny, nx):
            coords = build_grid_coords(PRESETS[domain])
            dst_lat = np.asarray(coords["lat"], dtype=np.float32)
            dst_lon = np.asarray(coords["lon"], dtype=np.float32)
        else:
            la1 = np.linspace(25.0, 50.0, ny, dtype=np.float32)
            lo1 = np.linspace(-125.0, -70.0, nx, dtype=np.float32)
            dst_lon, dst_lat = np.meshgrid(lo1, la1)

        cyc = cycle_utc
        if cyc is None:
            vt_str = str(getattr(ds, "valid_time_utc", "") or "")
            if vt_str:
                try:
                    cyc = datetime.fromisoformat(vt_str.replace("Z", "+00:00"))
                except ValueError:
                    cyc = None

        # (a) v5.3.9 (#258): Keep PHYS-S7b ISBA->USDA q_soil intact (do NOT invert q_soil).
        n_qinv = 0

        # (b) Plane-detrended 5x5 sigma_h + refreshed seasonal_greenness & P6-SFC1 z0_land
        h_topo = np.asarray(ds.variables["h_topo"][:], dtype=np.float32) if "h_topo" in ds.variables else None
        sigma_h_written = False
        if h_topo is not None:
            sig_h = np.where(water, np.float32(0.0), _local_terrain_std(h_topo, half_w=2)).astype(np.float32)
            if "sigma_h" in ds.variables:
                ds.variables["sigma_h"][:] = sig_h
            elif hasattr(ds, "createVariable"):
                v_sig = ds.createVariable("sigma_h", "f4", ("y", "x"))
                v_sig[:] = sig_h
            elif hasattr(ds, "_h5"):
                ds._h5.create_dataset("sigma_h", data=sig_h, dtype="f4")
            sigma_h_written = True

        phenology_refreshed = False
        _repo_root = Path(__file__).resolve().parent.parent
        cdir = static_geo_dir if static_geo_dir is not None else (_repo_root / "prep" / ".static_geo")
        has_lc = any(
            (base / fname).exists()
            for base in (cdir, _repo_root / "static_geo")
            for fname in ("na_landcover_1km.npz", "na_landcover_gfs_modis.npz")
        )
        if h_topo is not None and has_lc:
            urb_in = np.asarray(ds.variables["urban_frac"][:], dtype=np.float32) if "urban_frac" in ds.variables else None
            swe_in = np.asarray(ds.variables["snow_swe"][:], dtype=np.float32) if "snow_swe" in ds.variables else None
            refreshed = classify_na_biome_surface_params(
                dst_lat,
                dst_lon,
                lm,
                h_topo,
                urban_mask=urb_in,
                snow_swe=swe_in,
                cache_dir=cdir,
                cycle_utc=cyc,
            )
            for k_ref in ("soil_avail", "albedo_land", "emiss_land", "z0_land", "lake_depth"):
                if k_ref in refreshed and k_ref in ds.variables:
                    ds.variables[k_ref][:] = refreshed[k_ref]
            if "veg_frac" in refreshed and "gvf" in ds.variables:
                ds.variables["gvf"][:] = refreshed["veg_frac"]
            phenology_refreshed = True
        elif "lake_depth" in ds.variables and h_topo is not None:
            ds.variables["lake_depth"][:] = estimate_lake_depth_2d(dst_lat, dst_lon, lm, h_topo=h_topo)

        # (c) Deep monomictic inland lakes (h_lake > 25 m, e.g. Tahoe 250 m, Champlain 122 m) thermal inertia
        n_deep_lake = 0
        if "sst" in ds.variables and "lake_depth" in ds.variables and np.any(water) and np.any(land):
            marine = build_marine_water_mask(lm, h_topo, lat=dst_lat, lon=dst_lon, dx_km=dx_km, max_coastal_dist_km=15.0)
            glsea_5 = build_glsea_great_lakes_mask(dst_lat, dst_lon, lm, h_topo, marine_mask=marine)
            inland_non_glsea = water & (~marine) & (~glsea_5)
            h_lake = np.asarray(ds.variables["lake_depth"][:], dtype=np.float32)
            deep_lake = inland_non_glsea & (h_lake > np.float32(25.0))
            if np.any(deep_lake):
                sst_cur = np.asarray(ds.variables["sst"][:], dtype=np.float32)
                t2m_arr = (
                    np.asarray(ds.variables["t2m"][:], dtype=np.float32)
                    if "t2m" in ds.variables
                    else np.full((ny, nx), 275.0, dtype=np.float32)
                )
                edt_res = exact_edt_2d(land, return_indices=True)
                assert isinstance(edt_res, tuple)
                _, lj, li = edt_res
                t_air_near = t2m_arr[lj, li]
                f_deep = np.clip((h_lake - np.float32(25.0)) / np.float32(100.0), np.float32(0.0), np.float32(1.0))
                t_floor = np.where(
                    t_air_near >= np.float32(265.0),
                    np.float32(276.65) + np.float32(4.0) * f_deep,
                    np.float32(273.15) + np.float32(3.5) * f_deep,
                ).astype(np.float32)
                fix_deep = deep_lake & (sst_cur < t_floor - np.float32(0.25))
                if np.any(fix_deep):
                    n_deep_lake = int(np.sum(fix_deep))
                    sst_new = np.where(fix_deep, t_floor, sst_cur).astype(np.float32)
                    ds.variables["sst"][:] = sst_new
                    if "t_lake_ml" in ds.variables:
                        tml = np.asarray(ds.variables["t_lake_ml"][:], dtype=np.float32)
                        ds.variables["t_lake_ml"][:] = np.where(fix_deep, sst_new, tml).astype(np.float32)
                    if "t_skin" in ds.variables:
                        tsk = np.asarray(ds.variables["t_skin"][:], dtype=np.float32)
                        ds.variables["t_skin"][:] = np.where(fix_deep, sst_new, tsk).astype(np.float32)
                    if "ice_frac" in ds.variables:
                        ice_c = np.asarray(ds.variables["ice_frac"][:], dtype=np.float32)
                        ds.variables["ice_frac"][:] = np.where(fix_deep & (sst_new > np.float32(274.5)), np.float32(0.0), ice_c).astype(np.float32)
                    if "h_ice" in ds.variables:
                        hi_c = np.asarray(ds.variables["h_ice"][:], dtype=np.float32)
                        ds.variables["h_ice"][:] = np.where(fix_deep & (sst_new > np.float32(274.5)), np.float32(0.0), hi_c).astype(np.float32)

        # (d) P7-SFC1: Preserve frozen inland lake ice_frac -> h_ice
        n_hice_fix = 0
        if "ice_frac" in ds.variables and "h_ice" in ds.variables and np.any(water):
            ice_c = np.asarray(ds.variables["ice_frac"][:], dtype=np.float32)
            hi_c = np.asarray(ds.variables["h_ice"][:], dtype=np.float32)
            need_hi = water & (ice_c > np.float32(0.02)) & (hi_c <= np.float32(1.0e-5))
            if np.any(need_hi):
                hi_diag = (np.float32(0.10) * ice_c + np.float32(0.35) * (ice_c ** 2)).astype(np.float32)
                if "lake_depth" in ds.variables:
                    ld_a = np.asarray(ds.variables["lake_depth"][:], dtype=np.float32)
                    is_lk = water & (ld_a > np.float32(0.0))
                    hi_max = np.where(is_lk, np.minimum(np.float32(2.5), np.float32(0.5) * ld_a), np.float32(4.0))
                    hi_diag = np.minimum(hi_diag, hi_max).astype(np.float32)
                n_hice_fix = int(np.sum(need_hi))
                ds.variables["h_ice"][:] = np.where(need_hi, hi_diag, hi_c).astype(np.float32)

        ds.v538_init_repaired = np.int32(1)
        if int(getattr(ds, "v537_init_repaired", 0)) == 1:
            ds.v539_init_repaired = np.int32(1)

    return {
        "already_repaired": False,
        "qsoil_inverted_cells": n_qinv,
        "phenology_refreshed": phenology_refreshed,
        "sigma_h_written": sigma_h_written,
        "deep_lake_warmed_cells": n_deep_lake,
        "frozen_lake_hice_restored": n_hice_fix,
    }


def repair_v539_cached_init(
    init_nc: Path,
    *,
    domain: str = "hrrr_hrdps_2km",
    cycle_utc: datetime | None = None,
    static_geo_dir: Path | None = None,
    smap_valid_mask=None,
    dataset_cls=None,
) -> dict[str, int | bool]:
    """Idempotent v5.3.9 cached-init repair (`v539_init_repaired = 1`, #258 ISBA->USDA PHYS-S7b restore).

    Re-applies `calibrate_driver_isba_to_usda_soil_moisture` (`w_blend = 0.65 * w_sub`) onto
    `v538_init_repaired == 1` non-SMAP ISBA/GDPS cached `echo_init.nc` files (whose `q_soil` was
    inverted to raw ISBA units by v5.3.8) while strictly preserving v5.3.8's `seasonal_greenness`,
    plane-detrended `sigma_h`, `P6-SFC1 z0_land`, deep monomictic lakes, and `P7-SFC1 h_ice` 0-ULP!
    """
    import numpy as np
    from fetch_drivers import calibrate_driver_isba_to_usda_soil_moisture

    _repo_root = Path(__file__).resolve().parent.parent
    cdir = static_geo_dir if static_geo_dir is not None else (_repo_root / "prep" / ".static_geo")

    if dataset_cls is None:
        try:
            import netCDF4 as nc4
            ds_opener = nc4.Dataset
        except ImportError:
            import h5py

            class _H5CompatDataset:
                def __init__(self, p: str, mode: str = "r+") -> None:
                    object.__setattr__(self, "_h5", h5py.File(p, mode))
                    object.__setattr__(self, "variables", self._h5)

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc_val, exc_tb):
                    self._h5.close()
                    return False

                def __getattr__(self, name: str):
                    h5 = object.__getattribute__(self, "_h5")
                    if name in h5.attrs:
                        v = h5.attrs[name]
                        if hasattr(v, "flat") and getattr(v, "size", 0) == 1:
                            v = v.flat[0]
                        if isinstance(v, (bytes, np.bytes_)):
                            v = v.decode("utf-8", errors="replace")
                        return v
                    raise AttributeError(name)

                def __setattr__(self, name: str, value) -> None:
                    if name.startswith("_") or name == "variables":
                        object.__setattr__(self, name, value)
                    else:
                        object.__getattribute__(self, "_h5").attrs[name] = value

            ds_opener = _H5CompatDataset
    else:
        ds_opener = dataset_cls

    with ds_opener(str(init_nc), "r+") as ds:
        if int(getattr(ds, "v539_init_repaired", 0)) == 1:
            return {
                "already_repaired": True,
                "qsoil_calibrated_cells": 0,
            }
        was_v538 = int(getattr(ds, "v538_init_repaired", 0)) == 1
        was_v537 = int(getattr(ds, "v537_init_repaired", 0)) == 1

    # Ensure v5.3.8 static-geo/lake/h_ice upgrades exist on pre-v5.3.8 files (without inverting q_soil)
    if not was_v538:
        repair_v538_cached_init(
            init_nc,
            domain=domain,
            cycle_utc=cycle_utc,
            static_geo_dir=cdir,
            dataset_cls=dataset_cls,
        )

    with ds_opener(str(init_nc), "r+") as ds:
        if int(getattr(ds, "v539_init_repaired", 0)) == 1:
            return {
                "already_repaired": True,
                "qsoil_calibrated_cells": 0,
            }

        if "land_mask" not in ds.variables:
            ds.v539_init_repaired = np.int32(1)
            return {
                "already_repaired": True,
                "qsoil_calibrated_cells": 0,
            }

        n_qsoil_cal = 0
        has_smap = int(getattr(ds, "v537_smap_stamped", 0)) == 1
        already_s7b = int(getattr(ds, "v539_qsoil_s7b_applied", 0)) == 1
        src_model_str = str(getattr(ds, "source_model", "") or "").upper()
        is_isba_drv = not any(tok in src_model_str for tok in ("GFS", "HRRR", "RAP", "RRFS", "ERA5", "ECMWF", "IFS"))
        # Re-apply S7b on v538_init_repaired==1 files (inverted by v5.3.8) or pre-v5.3.7 files
        needs_s7b = (was_v538 or (not was_v537)) and (not already_s7b)
        if (
            needs_s7b
            and (not has_smap)
            and is_isba_drv
            and "q_soil" in ds.variables
            and "soil_avail" in ds.variables
        ):
            lm = np.asarray(ds.variables["land_mask"][:], dtype=np.float32)
            q_old = np.asarray(ds.variables["q_soil"][:], dtype=np.float32)
            sa_arr = np.asarray(ds.variables["soil_avail"][:], dtype=np.float32)
            st_arr = np.asarray(ds.variables["soil_type"][:], dtype=np.float32) if "soil_type" in ds.variables else None
            q_new = calibrate_driver_isba_to_usda_soil_moisture(
                q_old,
                lm,
                soil_type=st_arr,
                soil_avail=sa_arr,
                smap_valid_mask=smap_valid_mask,
            )
            diff_q = (
                np.any(np.abs(q_new - q_old) > np.float32(1.0e-7), axis=0)
                if q_new.ndim == 3
                else (np.abs(q_new - q_old) > np.float32(1.0e-7))
            )
            if np.any(diff_q):
                n_qsoil_cal = int(np.sum(diff_q))
                ds.variables["q_soil"][:] = q_new
            ds.v539_qsoil_s7b_applied = np.int32(1)

        ds.v539_init_repaired = np.int32(1)

    return {
        "already_repaired": False,
        "qsoil_calibrated_cells": n_qsoil_cal,
    }


def invert_v540_qsoil_calibration(
    q_cal: np.ndarray,
    land_mask: np.ndarray,
    *,
    soil_type: np.ndarray | None = None,
    w_blend_max: float = 0.35,
    n_iters: int = 22,
) -> np.ndarray:
    """Exact 22-step vectorized bisection inverse of v5.4.0 PHYS-S7b (`w_blend=0.35`, wetness-gated).

    Recovers raw ISBA `q_soil` to < 2e-7 m^3/m^3 precision so `repair_v541_cached_init` can
    cleanly re-apply v5.4.1's `soil_avail`-gated `w_blend=0.50` S7b without double-calibration.
    """
    import numpy as np
    from fetch_drivers import _USDA_SOIL_HYDRAULICS

    q_arr = np.asarray(q_cal, dtype=np.float32)
    q_out = q_arr.copy()
    is_3d = q_arr.ndim == 3
    q2 = q_out[0] if is_3d else q_out
    land = np.asarray(land_mask, dtype=np.float32) >= np.float32(0.5)
    if not np.any(land):
        return q_out

    theta_wilt = np.full(q2.shape, 0.10, dtype=np.float64)
    theta_fc = np.full(q2.shape, 0.36, dtype=np.float64)
    theta_sat = np.full(q2.shape, 0.485, dtype=np.float64)
    if soil_type is not None:
        st_int = np.rint(np.asarray(soil_type, dtype=np.float32)).astype(np.int32)
        for cid, (tw, tfc, tsat) in _USDA_SOIL_HYDRAULICS.items():
            m = st_int == cid
            if np.any(m):
                theta_wilt[m] = float(tw)
                theta_fc[m] = float(tfc)
                theta_sat[m] = float(tsat)

    w_max = float(np.clip(float(w_blend_max), 0.0, 1.0))
    span_fc = theta_fc - theta_wilt

    def _inv_layer(layer: np.ndarray) -> np.ndarray:
        tgt = layer.astype(np.float64)
        active = land & (tgt > 0.08)
        if not np.any(active):
            return layer
        lo = np.full(tgt.shape, 0.02, dtype=np.float64)
        hi = np.minimum(0.60, tgt)
        for _ in range(max(1, int(n_iters))):
            mid = 0.5 * (lo + hi)
            w_wet = np.clip((mid - 0.08) / 0.10, 0.0, 1.0)
            w_blend = w_max * w_wet
            s_isba = np.clip((mid - 0.06) / 0.16, 0.0, 1.0)
            q_usda = theta_wilt + s_isba * span_fc
            f_mid = np.minimum(theta_sat, np.maximum(mid, (1.0 - w_blend) * mid + w_blend * q_usda))
            go_hi = f_mid < tgt
            lo = np.where(go_hi, mid, lo)
            hi = np.where(go_hi, hi, mid)
        q_inv = (0.5 * (lo + hi)).astype(np.float32)
        return np.where(active, q_inv, layer).astype(np.float32)

    if is_3d:
        for k in range(q_out.shape[0]):
            q_out[k] = _inv_layer(q_out[k])
    else:
        q_out = _inv_layer(q_out)
    return q_out


def repair_v541_cached_init(
    init_nc: Path,
    *,
    domain: str = "hrrr_hrdps_2km",
    cycle_utc: datetime | None = None,
    static_geo_dir: Path | None = None,
    smap_valid_mask=None,
    dataset_cls=None,
) -> dict[str, int | bool]:
    """Fast (<5 s) idempotent v5.4.1 in-place cached-init repair (`v541_init_repaired = 1`, #312).

    Repairs an already-cached `v540` `z_1 = 10 m` `echo_init.nc` in-place with zero re-download:
      (a) Patches every fractional coastal land pixel (`0.50 <= land_mask < 0.99`) whose `sst`
          had the `277.5 K` shoreline moat sentinel via exact nearest-neighbor fill from valid
          open-water (`land_mask < 0.5`) SST cells (0-ULP untouched on `< 0.5` and `>= 0.99`).
      (b) Re-stamps moderated seasonal `soil_avail` (via `static_geo.py`) and cleanly upgrades
          non-SMAP ISBA `q_soil` from v5.4.0 (`w_blend=0.35`, un-gated) to v5.4.1 (`w_blend=0.50`,
          `soil_avail`-gated) without double-calibration.
    """
    import numpy as np
    from fetch_drivers import calibrate_driver_isba_to_usda_soil_moisture
    from grid import LambertConformalProjection, PRESETS, build_grid_coords
    from static_geo import classify_na_biome_surface_params, exact_edt_2d

    _repo_root = Path(__file__).resolve().parent.parent
    cdir = static_geo_dir if static_geo_dir is not None else (_repo_root / "prep" / ".static_geo")

    if dataset_cls is None:
        try:
            import netCDF4 as nc4
            ds_opener = nc4.Dataset
        except ImportError:
            import h5py

            class _H5CompatDataset:
                def __init__(self, p: str, mode: str = "r+") -> None:
                    object.__setattr__(self, "_h5", h5py.File(p, mode))
                    object.__setattr__(self, "variables", self._h5)

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc_val, exc_tb):
                    self._h5.close()
                    return False

                def __getattr__(self, name: str):
                    h5 = object.__getattribute__(self, "_h5")
                    if name in h5.attrs:
                        v = h5.attrs[name]
                        if hasattr(v, "flat") and getattr(v, "size", 0) == 1:
                            v = v.flat[0]
                        if isinstance(v, (bytes, np.bytes_)):
                            v = v.decode("utf-8", errors="replace")
                        return v
                    raise AttributeError(name)

                def __setattr__(self, name: str, value) -> None:
                    if name.startswith("_") or name == "variables":
                        object.__setattr__(self, name, value)
                    else:
                        object.__getattribute__(self, "_h5").attrs[name] = value

            ds_opener = _H5CompatDataset
    else:
        ds_opener = dataset_cls

    with ds_opener(str(init_nc), "r+") as ds:
        if int(getattr(ds, "v541_init_repaired", 0)) == 1:
            return {
                "already_repaired": True,
                "coastal_sst_repaired_cells": 0,
                "soil_avail_refreshed": False,
                "qsoil_calibrated_cells": 0,
            }

        if "land_mask" not in ds.variables:
            ds.v541_init_repaired = np.int32(1)
            return {
                "already_repaired": True,
                "coastal_sst_repaired_cells": 0,
                "soil_avail_refreshed": False,
                "qsoil_calibrated_cells": 0,
            }

        lm = np.asarray(ds.variables["land_mask"][:], dtype=np.float32)
        ny, nx = lm.shape

        # (a) Patch 277.5 K shoreline moat on all 0.50 <= land_mask < 0.99 cells via exact NN from valid water (< 0.5)
        n_coast_sst = 0
        if "sst" in ds.variables:
            sst_cur = np.asarray(ds.variables["sst"][:], dtype=np.float32)
            coastal_moat = (lm >= np.float32(0.5)) & (lm < np.float32(0.99))
            valid_water = (
                (lm < np.float32(0.5))
                & np.isfinite(sst_cur)
                & (sst_cur > np.float32(265.0))
                & (sst_cur < np.float32(315.0))
            )
            if np.any(coastal_moat) and np.any(valid_water):
                edt_res = exact_edt_2d(valid_water, return_indices=True)
                assert isinstance(edt_res, tuple)
                _, sy, sx = edt_res
                sst_nn = sst_cur[sy, sx]
                sst_new = np.where(coastal_moat, sst_nn, sst_cur).astype(np.float32)
                diff_sst = coastal_moat & (np.abs(sst_new - sst_cur) > np.float32(1.0e-5))
                n_coast_sst = int(np.sum(diff_sst))
                if n_coast_sst > 0:
                    ds.variables["sst"][:] = sst_new

        # (b) Re-stamp moderated seasonal soil_avail via static_geo.py
        soil_avail_refreshed = False
        dx_m = float(getattr(ds, "dx", PRESETS.get(domain, PRESETS["hrrr_hrdps_2km"]).dx))
        dy_m = float(getattr(ds, "dy", dx_m))
        if "lat" in ds.variables and "lon" in ds.variables:
            dst_lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
            dst_lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
        elif hasattr(ds, "ref_lat") and hasattr(ds, "ref_lon"):
            proj = LambertConformalProjection(
                float(getattr(ds, "ref_lat", 35.5)),
                float(getattr(ds, "ref_lon", -95.0)),
                float(getattr(ds, "truelat1", 30.0)),
                float(getattr(ds, "truelat2", 42.0)),
            )
            x_1d = (np.arange(nx, dtype=np.float64) + 0.5) * dx_m - 0.5 * nx * dx_m
            y_1d = (np.arange(ny, dtype=np.float64) + 0.5) * dy_m - 0.5 * ny * dy_m
            xm, ym = np.meshgrid(x_1d, y_1d)
            la2, lo2 = proj.xy_to_latlon(xm, ym)
            dst_lat, dst_lon = la2.astype(np.float32), lo2.astype(np.float32)
        elif domain in PRESETS and (PRESETS[domain].ny, PRESETS[domain].nx) == (ny, nx):
            coords = build_grid_coords(PRESETS[domain])
            dst_lat = np.asarray(coords["lat"], dtype=np.float32)
            dst_lon = np.asarray(coords["lon"], dtype=np.float32)
        else:
            la1 = np.linspace(25.0, 50.0, ny, dtype=np.float32)
            lo1 = np.linspace(-125.0, -70.0, nx, dtype=np.float32)
            dst_lon, dst_lat = np.meshgrid(lo1, la1)

        cyc = cycle_utc
        if cyc is None:
            vt_str = str(getattr(ds, "valid_time_utc", "") or "")
            if vt_str:
                try:
                    cyc = datetime.fromisoformat(vt_str.replace("Z", "+00:00"))
                except ValueError:
                    cyc = None

        has_lc = any(
            (base / fname).exists()
            for base in (cdir, _repo_root / "static_geo")
            for fname in ("na_landcover_1km.npz", "na_landcover_gfs_modis.npz")
        )
        if has_lc and "h_topo" in ds.variables and "soil_avail" in ds.variables:
            h_topo = np.asarray(ds.variables["h_topo"][:], dtype=np.float32)
            urb_in = np.asarray(ds.variables["urban_frac"][:], dtype=np.float32) if "urban_frac" in ds.variables else None
            swe_in = np.asarray(ds.variables["snow_swe"][:], dtype=np.float32) if "snow_swe" in ds.variables else None
            refreshed = classify_na_biome_surface_params(
                dst_lat,
                dst_lon,
                lm,
                h_topo,
                urban_mask=urb_in,
                snow_swe=swe_in,
                cache_dir=cdir,
                cycle_utc=cyc,
            )
            if "soil_avail" in refreshed:
                ds.variables["soil_avail"][:] = refreshed["soil_avail"]
                soil_avail_refreshed = True

        # (c) Re-apply rebalanced v5.4.1 S7b (w_blend=0.50, soil_avail-gated) cleanly without double-calibration
        n_qsoil_cal = 0
        has_smap = int(getattr(ds, "v537_smap_stamped", 0)) == 1
        was_v540 = int(getattr(ds, "v540_init_repaired", 0)) == 1
        src_model_str = str(getattr(ds, "source_model", "") or "").upper()
        is_isba_drv = not any(tok in src_model_str for tok in ("GFS", "HRRR", "RAP", "RRFS", "ERA5", "ECMWF", "IFS"))
        if (not has_smap) and is_isba_drv and "q_soil" in ds.variables:
            q_old = np.asarray(ds.variables["q_soil"][:], dtype=np.float32)
            st_arr = np.asarray(ds.variables["soil_type"][:], dtype=np.float32) if "soil_type" in ds.variables else None
            sa_arr = np.asarray(ds.variables["soil_avail"][:], dtype=np.float32) if "soil_avail" in ds.variables else None
            # Invert v5.4.0's w_blend=0.35 calibration first so we never double-calibrate!
            q_base = (
                invert_v540_qsoil_calibration(q_old, lm, soil_type=st_arr, w_blend_max=0.35)
                if was_v540
                else q_old
            )
            q_new = calibrate_driver_isba_to_usda_soil_moisture(
                q_base,
                lm,
                soil_type=st_arr,
                soil_avail=sa_arr,
                smap_valid_mask=smap_valid_mask,
                w_blend_max=0.50,
            )
            diff_q = (
                np.any(np.abs(q_new - q_old) > np.float32(1.0e-7), axis=0)
                if q_new.ndim == 3
                else (np.abs(q_new - q_old) > np.float32(1.0e-7))
            )
            if np.any(diff_q):
                n_qsoil_cal = int(np.sum(diff_q))
                ds.variables["q_soil"][:] = q_new

        ds.v541_init_repaired = np.int32(1)

    return {
        "already_repaired": False,
        "coastal_sst_repaired_cells": n_coast_sst,
        "soil_avail_refreshed": soil_avail_refreshed,
        "qsoil_calibrated_cells": n_qsoil_cal,
    }


def invert_v541_qsoil_calibration(
    q_cal: np.ndarray,
    land_mask: np.ndarray,
    *,
    soil_type: np.ndarray | None = None,
    soil_avail: np.ndarray | None = None,
    w_blend_max: float = 0.50,
    n_iters: int = 22,
) -> np.ndarray:
    """Exact 22-step vectorized bisection inverse of v5.4.1 PHYS-S7b (`w_blend=0.50`, wetness * soil_avail gated).

    Recovers raw ISBA `q_soil` to < 2e-7 m^3/m^3 precision so `repair_v542_cached_init` can
    cleanly upgrade cached v5.4.1 inits to v5.4.2 single-count `S7b` without double-calibration.
    """
    import numpy as np
    from fetch_drivers import _USDA_SOIL_HYDRAULICS

    q_arr = np.asarray(q_cal, dtype=np.float32)
    q_out = q_arr.copy()
    is_3d = q_arr.ndim == 3
    q2 = q_out[0] if is_3d else q_out
    land = np.asarray(land_mask, dtype=np.float32) >= np.float32(0.5)
    if not np.any(land):
        return q_out

    if soil_avail is not None:
        sa = np.asarray(soil_avail, dtype=np.float64)
        w_sa = np.clip((sa - 0.25) / 0.16, 0.0, 1.0)
    else:
        w_sa = np.ones(q2.shape, dtype=np.float64)

    theta_wilt = np.full(q2.shape, 0.10, dtype=np.float64)
    theta_fc = np.full(q2.shape, 0.36, dtype=np.float64)
    theta_sat = np.full(q2.shape, 0.485, dtype=np.float64)
    if soil_type is not None:
        st_int = np.rint(np.asarray(soil_type, dtype=np.float32)).astype(np.int32)
        for cid, (tw, tfc, tsat) in _USDA_SOIL_HYDRAULICS.items():
            m = st_int == cid
            if np.any(m):
                theta_wilt[m] = float(tw)
                theta_fc[m] = float(tfc)
                theta_sat[m] = float(tsat)

    w_max = float(np.clip(float(w_blend_max), 0.0, 1.0))
    span_fc = theta_fc - theta_wilt

    def _inv_layer(layer: np.ndarray) -> np.ndarray:
        tgt = layer.astype(np.float64)
        active = land & (w_sa > 0.0) & (tgt > 0.08)
        if not np.any(active):
            return layer
        lo = np.full(tgt.shape, 0.02, dtype=np.float64)
        hi = np.minimum(0.60, tgt)
        for _ in range(max(1, int(n_iters))):
            mid = 0.5 * (lo + hi)
            w_wet = np.clip((mid - 0.08) / 0.10, 0.0, 1.0)
            w_blend = w_max * w_wet * w_sa
            s_isba = np.clip((mid - 0.06) / 0.16, 0.0, 1.0)
            q_usda = theta_wilt + s_isba * span_fc
            f_mid = np.minimum(theta_sat, np.maximum(mid, (1.0 - w_blend) * mid + w_blend * q_usda))
            go_hi = f_mid < tgt
            lo = np.where(go_hi, mid, lo)
            hi = np.where(go_hi, hi, mid)
        q_inv = (0.5 * (lo + hi)).astype(np.float32)
        return np.where(active, q_inv, layer).astype(np.float32)

    if is_3d:
        for k in range(q_out.shape[0]):
            q_out[k] = _inv_layer(q_out[k])
    else:
        q_out = _inv_layer(q_out)
    return q_out


def invert_v542_qsoil_calibration(
    q_cal: np.ndarray,
    land_mask: np.ndarray,
    *,
    soil_type: np.ndarray | None = None,
    soil_sum: np.ndarray | None = None,
    soil_avail: np.ndarray | None = None,
    w_blend_max: float = 0.70,
    n_iters: int = 22,
) -> np.ndarray:
    """Exact 22-step vectorized bisection inverse of v5.4.2 single-count PHYS-S7b (`w_blend=0.70`)."""
    import numpy as np
    from fetch_drivers import _USDA_SOIL_HYDRAULICS

    q_arr = np.asarray(q_cal, dtype=np.float32)
    q_out = q_arr.copy()
    is_3d = q_arr.ndim == 3
    q2 = q_out[0] if is_3d else q_out
    land = np.asarray(land_mask, dtype=np.float32) >= np.float32(0.5)
    if not np.any(land):
        return q_out

    aridity_ref = soil_sum if soil_sum is not None else soil_avail
    if aridity_ref is not None:
        sa = np.asarray(aridity_ref, dtype=np.float64)
        w_arid = np.clip((sa - 0.30) / 0.16, 0.0, 1.0)
    else:
        w_arid = np.ones(q2.shape, dtype=np.float64)

    theta_wilt = np.full(q2.shape, 0.10, dtype=np.float64)
    theta_fc = np.full(q2.shape, 0.36, dtype=np.float64)
    theta_sat = np.full(q2.shape, 0.485, dtype=np.float64)
    if soil_type is not None:
        st_int = np.rint(np.asarray(soil_type, dtype=np.float32)).astype(np.int32)
        for cid, (tw, tfc, tsat) in _USDA_SOIL_HYDRAULICS.items():
            m = st_int == cid
            if np.any(m):
                theta_wilt[m] = float(tw)
                theta_fc[m] = float(tfc)
                theta_sat[m] = float(tsat)

    w_max = float(np.clip(float(w_blend_max), 0.0, 1.0))
    span_fc = theta_fc - theta_wilt

    def _inv_layer(layer: np.ndarray) -> np.ndarray:
        tgt = layer.astype(np.float64)
        active = land & (w_arid > 0.0) & (tgt > 0.12)
        if not np.any(active):
            return layer
        lo = np.full(tgt.shape, 0.02, dtype=np.float64)
        hi = np.minimum(0.60, tgt)
        for _ in range(max(1, int(n_iters))):
            mid = 0.5 * (lo + hi)
            w_wet = np.clip((mid - 0.12) / 0.08, 0.0, 1.0)
            w_blend = w_max * w_wet * w_arid
            s_isba = np.clip((mid - 0.06) / 0.16, 0.0, 1.0)
            q_usda = theta_wilt + s_isba * span_fc
            f_mid = np.minimum(theta_sat, np.maximum(mid, (1.0 - w_blend) * mid + w_blend * q_usda))
            go_hi = f_mid < tgt
            lo = np.where(go_hi, mid, lo)
            hi = np.where(go_hi, hi, mid)
        q_inv = (0.5 * (lo + hi)).astype(np.float32)
        return np.where(active, q_inv, layer).astype(np.float32)

    if is_3d:
        for k in range(q_out.shape[0]):
            q_out[k] = _inv_layer(q_out[k])
    else:
        q_out = _inv_layer(q_out)
    return q_out


def repair_v542_cached_init(
    init_nc: Path,
    *,
    domain: str = "hrrr_hrdps_2km",
    cycle_utc: datetime | None = None,
    static_geo_dir: Path | None = None,
    smap_valid_mask=None,
    dataset_cls=None,
) -> dict[str, int | bool]:
    """Fast (<20 s) 0-ULP idempotent v5.4.2 in-place cached-init repair (`v542_init_repaired = 1`, #338/#339).

    Upgrades a cached `v540` or `v541` `z_1 = 10 m` `echo_init.nc` on Google Drive with ZERO re-download:
      (a) Reverts `oversample=4` fractional coastal `land_mask` -> crisp binary `oversample=1` `{0.0, 1.0}`
          and cleans coastal `sst`/`t_skin`/`t_soil`/`q_soil` with ZERO `277.5 K` shoreline moat!
      (b) Refreshes v5.4.2 static geo (`albedo_land`, `soil_avail`, `gvf`, `emiss_land`, `z0_land`,
          `lake_depth`) with biome-targeted winter albedo, aridity-gated subtropical `seasonal_greenness`,
          and reverted `so_w` on Shrub/Grass/Barren, extracting climatological `soil_avail_sum`.
      (c) Cleanly inverts cached v5.4.0 (`w_blend=0.35`, un-gated) or v5.4.1 (`w_blend=0.50`, `soil_avail`-gated)
          `S7b` via 22-step bisection and applies v5.4.2 true single-count `S7b` (`w_blend=0.70`, gated by
          `soil_avail_sum` aridity * ISBA wetness) with ZERO double-calibration.
      (d) Flags `v542_single_lvl_soil` when deep `t_soil[1..3]` is single-level broadcast so
          `real_case_io.cpp`'s extended deep-soil thermal buffer runs cleanly once (never double-buffered).
      (e) Converts cached specific humidity `q` -> mixing ratio `r = q / (1 - q)` on `q2m` and level-streamed
          `qv` (guarded by `v542_qv_mixing_ratio = 1` so never double-converted).
    """
    import numpy as np
    from fetch_drivers import calibrate_driver_isba_to_usda_soil_moisture
    from grid import LambertConformalProjection, PRESETS, build_grid_coords
    from static_geo import classify_na_biome_surface_params, exact_edt_2d, rasterize_ne_land_mask

    _repo_root = Path(__file__).resolve().parent.parent
    cdir = static_geo_dir if static_geo_dir is not None else (_repo_root / "prep" / ".static_geo")

    if dataset_cls is None:
        try:
            import netCDF4 as nc4
            ds_opener = nc4.Dataset
        except ImportError:
            import h5py

            class _H5CompatDataset:
                def __init__(self, p: str, mode: str = "r+") -> None:
                    object.__setattr__(self, "_h5", h5py.File(p, mode))
                    object.__setattr__(self, "variables", self._h5)

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc_val, exc_tb):
                    self._h5.close()
                    return False

                def __getattr__(self, name: str):
                    h5 = object.__getattribute__(self, "_h5")
                    if name in h5.attrs:
                        v = h5.attrs[name]
                        if hasattr(v, "flat") and getattr(v, "size", 0) == 1:
                            v = v.flat[0]
                        if isinstance(v, (bytes, np.bytes_)):
                            v = v.decode("utf-8", errors="replace")
                        return v
                    raise AttributeError(name)

                def __setattr__(self, name: str, value) -> None:
                    if name.startswith("_") or name == "variables":
                        object.__setattr__(self, name, value)
                    else:
                        object.__getattribute__(self, "_h5").attrs[name] = value

            ds_opener = _H5CompatDataset
    else:
        ds_opener = dataset_cls

    with ds_opener(str(init_nc), "r+") as ds:
        if int(getattr(ds, "v542_init_repaired", 0)) == 1:
            return {
                "already_repaired": True,
                "restored_water_cells": 0,
                "restored_land_cells": 0,
                "static_geo_refreshed": False,
                "qsoil_calibrated_cells": 0,
                "single_lvl_soil": bool(int(getattr(ds, "v542_single_lvl_soil", 0)) == 1),
                "qv_converted": False,
            }

        if "land_mask" not in ds.variables:
            ds.v542_init_repaired = np.int32(1)
            return {
                "already_repaired": True,
                "restored_water_cells": 0,
                "restored_land_cells": 0,
                "static_geo_refreshed": False,
                "qsoil_calibrated_cells": 0,
                "single_lvl_soil": False,
                "qv_converted": False,
            }

        lm_old = np.asarray(ds.variables["land_mask"][:], dtype=np.float32).copy()
        ny, nx = lm_old.shape
        sa_old = np.asarray(ds.variables["soil_avail"][:], dtype=np.float32).copy() if "soil_avail" in ds.variables else None
        st_arr = np.asarray(ds.variables["soil_type"][:], dtype=np.float32).copy() if "soil_type" in ds.variables else None

        was_v541 = int(getattr(ds, "v541_init_repaired", 0)) == 1
        was_v540 = int(getattr(ds, "v540_init_repaired", 0)) == 1
        has_smap = int(getattr(ds, "v537_smap_stamped", 0)) == 1
        already_qv_r = int(getattr(ds, "v542_qv_mixing_ratio", 0)) == 1
        src_model_str = str(getattr(ds, "source_model", "") or "").upper()
        is_isba_drv = not any(tok in src_model_str for tok in ("GFS", "HRRR", "RAP", "RRFS", "ERA5", "ECMWF", "IFS"))

        preset_fallback = PRESETS.get(domain, PRESETS["hrrr_hrdps_2km"])
        dx_m = float(getattr(ds, "dx", preset_fallback.dx))
        dy_m = float(getattr(ds, "dy", dx_m))
        proj: LambertConformalProjection | None = None
        if hasattr(ds, "ref_lat") and hasattr(ds, "ref_lon"):
            proj = LambertConformalProjection(
                float(getattr(ds, "ref_lat", preset_fallback.ref_lat)),
                float(getattr(ds, "ref_lon", preset_fallback.ref_lon)),
                float(getattr(ds, "truelat1", preset_fallback.truelat1)),
                float(getattr(ds, "truelat2", preset_fallback.truelat2)),
            )
        elif domain in PRESETS and (PRESETS[domain].ny, PRESETS[domain].nx) == (ny, nx):
            p = PRESETS[domain]
            proj = LambertConformalProjection(p.ref_lat, p.ref_lon, p.truelat1, p.truelat2)

        if "lat" in ds.variables and "lon" in ds.variables:
            dst_lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
            dst_lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
        elif proj is not None:
            x_1d = (np.arange(nx, dtype=np.float64) + 0.5) * dx_m - 0.5 * nx * dx_m
            y_1d = (np.arange(ny, dtype=np.float64) + 0.5) * dy_m - 0.5 * ny * dy_m
            xm, ym = np.meshgrid(x_1d, y_1d)
            la2, lo2 = proj.xy_to_latlon(xm, ym)
            dst_lat, dst_lon = la2.astype(np.float32), lo2.astype(np.float32)
        else:
            la1 = np.linspace(25.0, 50.0, ny, dtype=np.float32)
            lo1 = np.linspace(-125.0, -70.0, nx, dtype=np.float32)
            dst_lon, dst_lat = np.meshgrid(lo1, la1)

        cyc = cycle_utc
        if cyc is None:
            vt_str = str(getattr(ds, "valid_time_utc", "") or "")
            if vt_str:
                try:
                    cyc = datetime.fromisoformat(vt_str.replace("Z", "+00:00"))
                except ValueError:
                    cyc = None

        # --------------------------------------------------------------------
        # (a) Revert oversample=4 fractional coastal mask -> strict binary oversample=1
        # --------------------------------------------------------------------
        has_frac = bool(np.any((lm_old > np.float32(1.0e-3)) & (lm_old < np.float32(1.0 - 1.0e-3))))
        lm_new = lm_old.copy()
        if has_frac or int(getattr(ds, "v542_binary_coast", 0)) != 1:
            if proj is not None:
                try:
                    lm_raw = rasterize_ne_land_mask(proj, nx, ny, dx_m, dy_m, cdir, oversample=1)
                    lm_new = (lm_raw >= np.float32(0.5)).astype(np.float32)
                except Exception:
                    lm_new = (lm_old >= np.float32(0.5)).astype(np.float32)
            else:
                lm_new = (lm_old >= np.float32(0.5)).astype(np.float32)
            if np.any(lm_new != lm_old):
                ds.variables["land_mask"][:] = lm_new

        water_new = lm_new < np.float32(0.5)
        land_new = ~water_new
        restored_water = water_new & (lm_old > np.float32(0.01))
        restored_land = land_new & (lm_old < np.float32(0.99))
        newly_land = land_new & (lm_old < np.float32(0.5))
        n_restored_water = int(np.sum(restored_water))
        n_restored_land = int(np.sum(restored_land))

        # Clean coastal SST / t_skin / t_soil / snow on restored_water (ZERO 277.5 K shoreline moat!)
        sst_cur = np.asarray(ds.variables["sst"][:], dtype=np.float32) if "sst" in ds.variables else None
        if sst_cur is not None and np.any(water_new):
            bad_water_sst = water_new & (
                (~np.isfinite(sst_cur))
                | (sst_cur <= np.float32(265.0))
                | (sst_cur >= np.float32(315.0))
                | (lm_old >= np.float32(0.5))
                | (restored_water & (np.abs(sst_cur - np.float32(277.5)) < np.float32(0.05)))
            )
            valid_open_water = (
                water_new
                & (~bad_water_sst)
                & (lm_old <= np.float32(0.01))
                & np.isfinite(sst_cur)
                & (sst_cur > np.float32(265.0))
                & (sst_cur < np.float32(315.0))
            )
            if not np.any(valid_open_water):
                valid_open_water = (
                    water_new
                    & (~bad_water_sst)
                    & np.isfinite(sst_cur)
                    & (sst_cur > np.float32(265.0))
                    & (sst_cur < np.float32(315.0))
                )
            if np.any(bad_water_sst) and np.any(valid_open_water):
                edt_w = exact_edt_2d(valid_open_water, return_indices=True)
                assert isinstance(edt_w, tuple)
                _, wy, wx = edt_w
                sst_cur = np.where(bad_water_sst, sst_cur[wy, wx], sst_cur).astype(np.float32)
                ds.variables["sst"][:] = sst_cur

        if n_restored_water > 0:
            t_wat_fill = sst_cur[restored_water] if sst_cur is not None else np.full(n_restored_water, 278.0, dtype=np.float32)
            if "t_skin" in ds.variables:
                tsk = np.asarray(ds.variables["t_skin"][:], dtype=np.float32).copy()
                ice_c = (
                    np.asarray(ds.variables["ice_frac"][:], dtype=np.float32)
                    if "ice_frac" in ds.variables
                    else np.zeros((ny, nx), dtype=np.float32)
                )
                t2_c = (
                    np.asarray(ds.variables["t2m"][:], dtype=np.float32)
                    if "t2m" in ds.variables
                    else np.full((ny, nx), 278.0, dtype=np.float32)
                )
                ice_rw = np.clip(ice_c[restored_water], 0.0, 1.0)
                t_ice_rw = np.minimum(np.float32(273.15), t2_c[restored_water])
                tsk[restored_water] = ((np.float32(1.0) - ice_rw) * t_wat_fill + ice_rw * t_ice_rw).astype(np.float32)
                ds.variables["t_skin"][:] = tsk
            if "t_soil" in ds.variables:
                ts_a = np.asarray(ds.variables["t_soil"][:], dtype=np.float32).copy()
                if ts_a.ndim == 3:
                    for lvl in range(ts_a.shape[0]):
                        ts_a[lvl, restored_water] = t_wat_fill
                    ds.variables["t_soil"][:] = ts_a
            for sn_k in ("snow_swe", "snow_depth", "snow_cover"):
                if sn_k in ds.variables:
                    arr_sn = np.asarray(ds.variables[sn_k][:], dtype=np.float32).copy()
                    arr_sn[restored_water] = np.float32(0.0)
                    ds.variables[sn_k][:] = arr_sn
            for f_k in ("urban_frac", "forest_frac"):
                if f_k in ds.variables:
                    arr_f = np.asarray(ds.variables[f_k][:], dtype=np.float32).copy()
                    arr_f[restored_water] = np.float32(0.0)
                    ds.variables[f_k][:] = arr_f

        # Clean newly-land / restored_land cells via exact NN from pure inland (lm_old >= 0.99 & land_new)
        pure_inland = land_new & (lm_old >= np.float32(0.99))
        src_ly = src_lx = None
        if n_restored_land > 0 and np.any(pure_inland):
            edt_l = exact_edt_2d(pure_inland, return_indices=True)
            assert isinstance(edt_l, tuple)
            _, src_ly, src_lx = edt_l
            if np.any(newly_land):
                if "t_skin" in ds.variables:
                    tsk = np.asarray(ds.variables["t_skin"][:], dtype=np.float32).copy()
                    tsk[newly_land] = tsk[src_ly[newly_land], src_lx[newly_land]]
                    ds.variables["t_skin"][:] = tsk
                if "t_soil" in ds.variables:
                    ts_a = np.asarray(ds.variables["t_soil"][:], dtype=np.float32).copy()
                    if ts_a.ndim == 3:
                        for lvl in range(ts_a.shape[0]):
                            ts_a[lvl, newly_land] = ts_a[lvl, src_ly[newly_land], src_lx[newly_land]]
                        ds.variables["t_soil"][:] = ts_a
                if "soil_type" in ds.variables and st_arr is not None:
                    st_new = st_arr.copy()
                    st_new[newly_land] = st_new[src_ly[newly_land], src_lx[newly_land]]
                    ds.variables["soil_type"][:] = st_new
                    st_arr = st_new
                for f_k in ("urban_frac", "forest_frac"):
                    if f_k in ds.variables:
                        arr_f = np.asarray(ds.variables[f_k][:], dtype=np.float32).copy()
                        arr_f[newly_land] = arr_f[src_ly[newly_land], src_lx[newly_land]]
                        ds.variables[f_k][:] = arr_f

        # --------------------------------------------------------------------
        # (b) Refresh v5.4.2 static geo (albedo_land, soil_avail, gvf, emiss_land, z0_land, lake_depth)
        # --------------------------------------------------------------------
        static_geo_refreshed = False
        so_sum_arr = None
        has_lc = any(
            (base / fname).exists()
            for base in (cdir, _repo_root / "static_geo")
            for fname in ("na_landcover_1km.npz", "na_landcover_gfs_modis.npz")
        )
        if has_lc and "h_topo" in ds.variables:
            h_topo = np.asarray(ds.variables["h_topo"][:], dtype=np.float32)
            urb_in = np.asarray(ds.variables["urban_frac"][:], dtype=np.float32) if "urban_frac" in ds.variables else None
            swe_in = np.asarray(ds.variables["snow_swe"][:], dtype=np.float32) if "snow_swe" in ds.variables else None
            refreshed = classify_na_biome_surface_params(
                dst_lat,
                dst_lon,
                lm_new,
                h_topo,
                urban_mask=urb_in,
                snow_swe=swe_in,
                cache_dir=cdir,
                cycle_utc=cyc,
            )
            for k_ref in ("soil_avail", "albedo_land", "emiss_land", "z0_land", "lake_depth"):
                if k_ref in refreshed and k_ref in ds.variables:
                    ds.variables[k_ref][:] = refreshed[k_ref]
            if "veg_frac" in refreshed and "gvf" in ds.variables:
                ds.variables["gvf"][:] = refreshed["veg_frac"]
            so_sum_arr = refreshed.get("soil_avail_sum")
            static_geo_refreshed = True
        else:
            # Fallback water/land sentinels when offline land-cover .npz is absent
            wat_sentinels = {
                "z0_land": np.float32(0.001),
                "albedo_land": np.float32(0.08),
                "emiss_land": np.float32(0.985),
                "soil_avail": np.float32(1.0),
                "gvf": np.float32(0.0),
            }
            if n_restored_water > 0:
                for k_s, v_s in wat_sentinels.items():
                    if k_s in ds.variables:
                        arr_s = np.asarray(ds.variables[k_s][:], dtype=np.float32).copy()
                        arr_s[restored_water] = v_s
                        ds.variables[k_s][:] = arr_s
            if n_restored_land > 0 and src_ly is not None and src_lx is not None and np.any(newly_land):
                for k_s in wat_sentinels:
                    if k_s in ds.variables:
                        arr_s = np.asarray(ds.variables[k_s][:], dtype=np.float32).copy()
                        arr_s[newly_land] = arr_s[src_ly[newly_land], src_lx[newly_land]]
                        ds.variables[k_s][:] = arr_s

        # --------------------------------------------------------------------
        # (c) Single-count v5.4.2 S7b soil moisture (invert v540/v541 cleanly, ZERO double-calibration!)
        # --------------------------------------------------------------------
        n_qsoil_cal = 0
        if "q_soil" in ds.variables:
            q_old = np.asarray(ds.variables["q_soil"][:], dtype=np.float32)
            q_work = q_old.copy()
            if (not has_smap) and is_isba_drv:
                # Invert prior S7b using pre-repair land_mask & soil_avail to recover exact raw ISBA q_soil
                if was_v541:
                    q_work = invert_v541_qsoil_calibration(
                        q_work, lm_old, soil_type=st_arr, soil_avail=sa_old, w_blend_max=0.50
                    )
                elif was_v540:
                    q_work = invert_v540_qsoil_calibration(
                        q_work, lm_old, soil_type=st_arr, w_blend_max=0.35
                    )
            # Clean coastal restored_water / newly_land on raw q_soil BEFORE v5.4.2 calibration
            if q_work.ndim == 3:
                if n_restored_water > 0:
                    for lvl in range(q_work.shape[0]):
                        q_work[lvl, restored_water] = np.float32(0.0)
                if n_restored_land > 0 and src_ly is not None and src_lx is not None:
                    bad_q = restored_land & (newly_land | (~np.isfinite(q_work[0])) | (q_work[0] <= np.float32(0.01)))
                    if np.any(bad_q):
                        for lvl in range(q_work.shape[0]):
                            q_work[lvl, bad_q] = q_work[lvl, src_ly[bad_q], src_lx[bad_q]]
            if (not has_smap) and is_isba_drv:
                sa_new = np.asarray(ds.variables["soil_avail"][:], dtype=np.float32) if "soil_avail" in ds.variables else None
                q_new = calibrate_driver_isba_to_usda_soil_moisture(
                    q_work,
                    lm_new,
                    soil_type=st_arr,
                    soil_avail=sa_new,
                    soil_sum=so_sum_arr,
                    smap_valid_mask=smap_valid_mask,
                    w_blend_max=0.70,
                )
                ds.v542_qsoil_s7b_applied = np.int32(1)
                ds.v542_qsoil_s7b_w_blend = np.float32(0.70)
            else:
                q_new = q_work
            diff_q = (
                np.any(np.abs(q_new - q_old) > np.float32(1.0e-7), axis=0)
                if q_new.ndim == 3
                else (np.abs(q_new - q_old) > np.float32(1.0e-7))
            )
            if np.any(diff_q):
                n_qsoil_cal = int(np.sum(diff_q))
                ds.variables["q_soil"][:] = q_new

        # --------------------------------------------------------------------
        # (d) Deep t_soil check: flag single_lvl_soil so real_case_io.cpp's deep buffer fires ONCE
        # --------------------------------------------------------------------
        is_single_lvl_soil = False
        if "t_soil" in ds.variables:
            ts_chk = np.asarray(ds.variables["t_soil"][:], dtype=np.float32)
            if ts_chk.ndim == 3 and ts_chk.shape[0] >= 4 and np.any(land_new):
                eq12 = np.abs(ts_chk[1] - ts_chk[2]) < np.float32(1.0e-3)
                eq23 = np.abs(ts_chk[2] - ts_chk[3]) < np.float32(1.0e-3)
                is_single_lvl_soil = bool(np.mean((eq12 & eq23)[land_new]) > 0.5)
        ds.v542_single_lvl_soil = np.int32(1 if is_single_lvl_soil else 0)

        # --------------------------------------------------------------------
        # (e) Moisture unit consistency: cached q -> mixing ratio r = q / (1 - q) on q2m & qv (#339)
        # --------------------------------------------------------------------
        qv_converted = False
        if not already_qv_r:
            if "q2m" in ds.variables:
                q2_arr = np.asarray(ds.variables["q2m"][:], dtype=np.float64)
                q2_sp = np.clip(q2_arr, 0.0, 0.04)
                r2_arr = np.where(np.isfinite(q2_arr), q2_sp / np.maximum(1.0 - q2_sp, 1.0e-6), q2_arr).astype(np.float32)
                ds.variables["q2m"][:] = r2_arr
                qv_converted = True
            if "qv" in ds.variables:
                qv_var = ds.variables["qv"]
                qv_shape = getattr(qv_var, "shape", None)
                if qv_shape is not None and len(qv_shape) == 3:
                    for k_lvl in range(int(qv_shape[0])):
                        qk = np.asarray(qv_var[k_lvl], dtype=np.float64)
                        qk_sp = np.clip(qk, 0.0, 0.04)
                        rk = np.where(np.isfinite(qk), qk_sp / np.maximum(1.0 - qk_sp, 1.0e-6), qk).astype(np.float32)
                        qv_var[k_lvl] = rk
                    qv_converted = True
                else:
                    qk = np.asarray(qv_var[:], dtype=np.float64)
                    qk_sp = np.clip(qk, 0.0, 0.04)
                    qv_var[:] = np.where(np.isfinite(qk), qk_sp / np.maximum(1.0 - qk_sp, 1.0e-6), qk).astype(np.float32)
                    qv_converted = True
            ds.v542_qv_mixing_ratio = np.int32(1)

        ds.v542_binary_coast = np.int32(1)
        ds.v541_init_repaired = np.int32(1)
        ds.v542_init_repaired = np.int32(1)

    return {
        "already_repaired": False,
        "restored_water_cells": n_restored_water,
        "restored_land_cells": n_restored_land,
        "static_geo_refreshed": static_geo_refreshed,
        "qsoil_calibrated_cells": n_qsoil_cal,
        "single_lvl_soil": is_single_lvl_soil,
        "qv_converted": qv_converted,
    }


def _finalize_fresh_v542_init(
    init_nc: Path,
    *,
    domain: str = "hrrr_hrdps_2km",
    cycle_utc: datetime | None = None,
    static_geo_dir: Path | None = None,
    dataset_cls=None,
) -> None:
    """Stamp v5.4.2 flags on a freshly generated echo_prep.py init (already r & oversample=1) and align S7b to soil_avail_sum."""
    import numpy as np
    from fetch_drivers import calibrate_driver_isba_to_usda_soil_moisture
    from grid import PRESETS, build_grid_coords
    from static_geo import classify_na_biome_surface_params

    if dataset_cls is None:
        try:
            import netCDF4 as nc4
            ds_opener = nc4.Dataset
        except ImportError:
            import h5py

            class _H5CompatDataset:
                def __init__(self, p: str, mode: str = "r+") -> None:
                    object.__setattr__(self, "_h5", h5py.File(p, mode))
                    object.__setattr__(self, "variables", self._h5)

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc_val, exc_tb):
                    self._h5.close()
                    return False

                def __getattr__(self, name: str):
                    h5 = object.__getattribute__(self, "_h5")
                    if name in h5.attrs:
                        v = h5.attrs[name]
                        if hasattr(v, "flat") and getattr(v, "size", 0) == 1:
                            v = v.flat[0]
                        if isinstance(v, (bytes, np.bytes_)):
                            v = v.decode("utf-8", errors="replace")
                        return v
                    raise AttributeError(name)

                def __setattr__(self, name: str, value) -> None:
                    if name.startswith("_") or name == "variables":
                        object.__setattr__(self, name, value)
                    else:
                        object.__getattribute__(self, "_h5").attrs[name] = value

            ds_opener = _H5CompatDataset
    else:
        ds_opener = dataset_cls

    _repo_root = Path(__file__).resolve().parent.parent
    cdir = static_geo_dir if static_geo_dir is not None else (_repo_root / "prep" / ".static_geo")
    with ds_opener(str(init_nc), "r+") as ds:
        if int(getattr(ds, "v542_init_repaired", 0)) == 1:
            return
        lm = np.asarray(ds.variables["land_mask"][:], dtype=np.float32)
        land = lm >= np.float32(0.5)
        has_smap = int(getattr(ds, "v537_smap_stamped", 0)) == 1
        src_model_str = str(getattr(ds, "source_model", "") or "").upper()
        is_isba_drv = not any(tok in src_model_str for tok in ("GFS", "HRRR", "RAP", "RRFS", "ERA5", "ECMWF", "IFS"))
        has_lc = any(
            (base / fname).exists()
            for base in (cdir, _repo_root / "static_geo")
            for fname in ("na_landcover_1km.npz", "na_landcover_gfs_modis.npz")
        )
        if (not has_smap) and is_isba_drv and has_lc and "q_soil" in ds.variables and "h_topo" in ds.variables:
            if "lat" in ds.variables and "lon" in ds.variables:
                dst_lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
                dst_lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
            else:
                coords = build_grid_coords(PRESETS.get(domain, PRESETS["hrrr_hrdps_2km"]))
                dst_lat = np.asarray(coords["lat"], dtype=np.float32)
                dst_lon = np.asarray(coords["lon"], dtype=np.float32)
            h_topo = np.asarray(ds.variables["h_topo"][:], dtype=np.float32)
            urb_in = np.asarray(ds.variables["urban_frac"][:], dtype=np.float32) if "urban_frac" in ds.variables else None
            swe_in = np.asarray(ds.variables["snow_swe"][:], dtype=np.float32) if "snow_swe" in ds.variables else None
            bio = classify_na_biome_surface_params(
                dst_lat, dst_lon, lm, h_topo, urban_mask=urb_in, snow_swe=swe_in, cache_dir=cdir, cycle_utc=cycle_utc
            )
            so_sum = bio.get("soil_avail_sum")
            if so_sum is not None:
                q_cur = np.asarray(ds.variables["q_soil"][:], dtype=np.float32)
                st_arr = np.asarray(ds.variables["soil_type"][:], dtype=np.float32) if "soil_type" in ds.variables else None
                sa_arr = np.asarray(ds.variables["soil_avail"][:], dtype=np.float32) if "soil_avail" in ds.variables else None
                q_raw = invert_v542_qsoil_calibration(q_cur, lm, soil_type=st_arr, soil_avail=sa_arr, w_blend_max=0.70)
                ds.variables["q_soil"][:] = calibrate_driver_isba_to_usda_soil_moisture(
                    q_raw, lm, soil_type=st_arr, soil_avail=sa_arr, soil_sum=so_sum, w_blend_max=0.70
                )
        is_single_lvl = False
        if "t_soil" in ds.variables:
            ts_chk = np.asarray(ds.variables["t_soil"][:], dtype=np.float32)
            if ts_chk.ndim == 3 and ts_chk.shape[0] >= 4 and np.any(land):
                eq12 = np.abs(ts_chk[1] - ts_chk[2]) < np.float32(1.0e-3)
                eq23 = np.abs(ts_chk[2] - ts_chk[3]) < np.float32(1.0e-3)
                is_single_lvl = bool(np.mean((eq12 & eq23)[land]) > 0.5)
        ds.v542_single_lvl_soil = np.int32(1 if is_single_lvl else 0)
        ds.v542_qv_mixing_ratio = np.int32(1)
        ds.v542_binary_coast = np.int32(1)
        ds.v542_qsoil_s7b_applied = np.int32(1 if (is_isba_drv and not has_smap) else 0)
        ds.v542_qsoil_s7b_w_blend = np.float32(0.70)
        ds.v541_init_repaired = np.int32(1)
        ds.v542_init_repaired = np.int32(1)


def repair_v543_cached_init(
    init_nc: Path,
    *,
    domain: str = "hrrr_hrdps_2km",
    cycle_utc: datetime | None = None,
    static_geo_dir: Path | None = None,
    smap_valid_mask=None,
    dataset_cls=None,
) -> dict[str, int | bool]:
    """Fast (<20 s) 0-ULP idempotent v5.4.3 in-place cached-init repair (`v543_init_repaired = 1`, #367/#369).

    Upgrades any cached `v540`, `v541`, or `v542` `z_1 = 10 m` `echo_init.nc` on Google Drive with ZERO re-download:
      (0) Automatically invokes `repair_v542_cached_init` first if `v542_init_repaired != 1`.
      (a) Trims thin non-SNODAS warm-margin IMS fallback snow (`<= 3.5 mm` where `T2m > 274.15 K` and
          outside CONUS SNODAS) cleanly if present, and syncs `snow_cover = min(1, max(swe/40, depth/0.16))`
          (`F3` `swe / 40.0` matching `surface_column.hpp` & `pbl_tke.cpp`).
      (b) Refreshes static geo (`z0_land` with `F2` winter Grass/Crop `0.055/0.060 m` & `F3` `swe/40` snow burial,
          `soil_avail` without `F1b` urban double-penalty, `urban_frac` capped `<= 0.35` on non-core airports/suburbs
          while preserving dense downtown urban cores `>= 0.75`, `forest_frac`, `albedo_land`, `emiss_land`, `gvf`).
      (c) Re-computes `q_soil` cleanly from raw/inverted driver moisture if `soil_avail` changed on urban pixels
          (preserving exact `S7b` monotonicity & ZERO double-conversion of `q -> r`!).
      (d) Stamps `v541_init_repaired = 1`, `v542_init_repaired = 1`, `v543_init_repaired = 1`.
    """
    import numpy as np
    from echo_prep import anchor_low_level_qv_to_q2m
    from fetch_drivers import (
        calibrate_driver_htessel_to_usda_soil_moisture,
        calibrate_driver_isba_to_usda_soil_moisture,
    )
    from grid import LambertConformalProjection, PRESETS, build_sleve_z_s, build_zeta_w
    from static_geo import classify_na_biome_surface_params, rasterize_ne_urban_mask

    _repo_root = Path(__file__).resolve().parent.parent
    cdir = static_geo_dir if static_geo_dir is not None else (_repo_root / "prep" / ".static_geo")

    def _apply_moisture_and_htessel_parity(ds_obj) -> tuple[int, int]:
        n_qv_anc = 0
        n_ht_cal = 0
        preset_fb = PRESETS.get(domain, PRESETS["hrrr_hrdps_2km"])
        if int(getattr(ds_obj, "echo_qv_anchored_deep", 0)) != 1:
            req_qv = ("qv", "theta", "p_sfc", "h_topo", "q2m")
            if all(k in ds_obj.variables for k in req_qv):
                qv_var = ds_obj.variables["qv"]
                th_var = ds_obj.variables["theta"]
                qv_shape = getattr(qv_var, "shape", None)
                th_shape = getattr(th_var, "shape", None)
                if qv_shape is not None and th_shape is not None:
                    nz_v = int(qv_shape[0]) if len(qv_shape) == 3 and tuple(th_shape) == tuple(qv_shape) else 0
                else:
                    qv_full = np.asarray(qv_var[:], dtype=np.float32)
                    th_full = np.asarray(th_var[:], dtype=np.float32)
                    nz_v = int(qv_full.shape[0]) if (qv_full.ndim == 3 and th_full.shape == qv_full.shape) else 0
                if nz_v > 0:
                    ps_arr = np.asarray(ds_obj.variables["p_sfc"][:], dtype=np.float32)
                    ht_arr = np.asarray(ds_obj.variables["h_topo"][:], dtype=np.float32)
                    q2_arr = np.asarray(ds_obj.variables["q2m"][:], dtype=np.float32)
                    z_top_v = float(getattr(ds_obj, "z_top", preset_fb.z_top))
                    dz_str_v = float(getattr(ds_obj, "dz_stretch", preset_fb.dz_stretch))
                    zeta_w_v = build_zeta_w(nz_v, z_top_v, dz_str_v)
                    # Exact SLEVE lower bound on z_agl(k) slices only levels that can fall below top_m=1100 m.
                    b1_w = np.sinh((z_top_v - zeta_w_v) / 12000.0) / np.sinh(z_top_v / 12000.0)
                    b2_w = np.sinh((z_top_v - zeta_w_v) / 3500.0) / np.sinh(z_top_v / 3500.0)
                    zeta_s_v = 0.5 * (zeta_w_v[:-1] + zeta_w_v[1:])
                    b1_s = 0.5 * (b1_w[:-1] + b1_w[1:])
                    b2_s = 0.5 * (b2_w[:-1] + b2_w[1:])
                    h_max_v = max(0.0, float(np.nanmax(ht_arr))) if ht_arr.size else 0.0
                    h_neg_v = max(0.0, -float(np.nanmin(ht_arr))) if ht_arr.size else 0.0
                    z_agl_lb = zeta_s_v - h_max_v * (1.0 - b2_s) - h_neg_v * np.maximum(0.0, b1_s - b2_s)
                    below_top = np.nonzero(z_agl_lb < 1100.0)[0]
                    k_lim = int(below_top[-1]) + 1 if below_top.size > 0 else 1
                    qv_sub = np.asarray(qv_var[:k_lim], dtype=np.float32) if qv_shape is not None else qv_full[:k_lim]
                    th_sub = np.asarray(th_var[:k_lim], dtype=np.float32) if th_shape is not None else th_full[:k_lim]
                    z_s_sub = build_sleve_z_s(zeta_w_v[: k_lim + 1], ht_arr, z_top_v)
                    qv_new = anchor_low_level_qv_to_q2m(qv_sub, th_sub, ps_arr, z_s_sub, ht_arr, q2_arr)
                    diff_qv = np.any(np.abs(qv_new - qv_sub) > np.float32(1.0e-7), axis=0)
                    if np.any(diff_qv):
                        n_qv_anc = int(np.sum(diff_qv))
                        qv_var[:k_lim] = qv_new
            ds_obj.echo_qv_anchored_deep = np.int32(1)
        if int(getattr(ds_obj, "echo_htessel_qsoil_calibrated", 0)) != 1:
            has_sm = int(getattr(ds_obj, "v537_smap_stamped", 0)) == 1
            src_s = str(getattr(ds_obj, "source_model", "") or "").upper()
            is_ec = ("ECMWF" in src_s) or ("IFS" in src_s)
            if is_ec and (not has_sm) and ("q_soil" in ds_obj.variables) and ("land_mask" in ds_obj.variables):
                lm_v = np.asarray(ds_obj.variables["land_mask"][:], dtype=np.float32)
                q_old_v = np.asarray(ds_obj.variables["q_soil"][:], dtype=np.float32)
                st_v = np.asarray(ds_obj.variables["soil_type"][:], dtype=np.float32) if "soil_type" in ds_obj.variables else None
                q_ht = calibrate_driver_htessel_to_usda_soil_moisture(
                    q_old_v, lm_v, soil_type=st_v, smap_valid_mask=smap_valid_mask
                )
                diff_ht = (
                    np.any(np.abs(q_ht - q_old_v) > np.float32(1.0e-7), axis=0)
                    if q_ht.ndim == 3
                    else (np.abs(q_ht - q_old_v) > np.float32(1.0e-7))
                )
                if np.any(diff_ht):
                    n_ht_cal = int(np.sum(diff_ht))
                    ds_obj.variables["q_soil"][:] = q_ht
            ds_obj.echo_htessel_qsoil_calibrated = np.int32(1)
        return n_qv_anc, n_ht_cal

    if dataset_cls is None:
        try:
            import netCDF4 as nc4
            ds_opener = nc4.Dataset
        except ImportError:
            import h5py

            class _H5CompatDataset:
                def __init__(self, p: str, mode: str = "r+") -> None:
                    object.__setattr__(self, "_h5", h5py.File(p, mode))
                    object.__setattr__(self, "variables", self._h5)

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc_val, exc_tb):
                    self._h5.close()
                    return False

                def __getattr__(self, name: str):
                    h5 = object.__getattribute__(self, "_h5")
                    if name in h5.attrs:
                        v = h5.attrs[name]
                        if hasattr(v, "flat") and getattr(v, "size", 0) == 1:
                            v = v.flat[0]
                        if isinstance(v, (bytes, np.bytes_)):
                            v = v.decode("utf-8", errors="replace")
                        return v
                    raise AttributeError(name)

                def __setattr__(self, name: str, value) -> None:
                    if name.startswith("_") or name == "variables":
                        object.__setattr__(self, name, value)
                    else:
                        object.__getattribute__(self, "_h5").attrs[name] = value

            ds_opener = _H5CompatDataset
    else:
        ds_opener = dataset_cls

    # O(1) fast skip if already fully repaired; upgrade cached v543 inits idempotently if needed
    with ds_opener(str(init_nc), "r+") as ds:
        has_v543 = int(getattr(ds, "v543_init_repaired", 0)) == 1
        has_qv_a = int(getattr(ds, "echo_qv_anchored_deep", 0)) == 1
        has_ht_c = int(getattr(ds, "echo_htessel_qsoil_calibrated", 0)) == 1
        if has_v543 and has_qv_a and has_ht_c:
            return {
                "already_repaired": True,
                "ims_warm_trimmed_cells": 0,
                "snow_cover_synced_cells": 0,
                "static_geo_refreshed": False,
                "urban_capped_cells": 0,
                "qsoil_recalibrated_cells": 0,
                "qv_anchored_cells": 0,
                "htessel_qsoil_cells": 0,
            }
        if has_v543:
            n_qv_anc, n_ht_cal = _apply_moisture_and_htessel_parity(ds)
            return {
                "already_repaired": False,
                "ims_warm_trimmed_cells": 0,
                "snow_cover_synced_cells": 0,
                "static_geo_refreshed": False,
                "urban_capped_cells": 0,
                "qsoil_recalibrated_cells": 0,
                "qv_anchored_cells": n_qv_anc,
                "htessel_qsoil_cells": n_ht_cal,
            }
        has_v542 = int(getattr(ds, "v542_init_repaired", 0)) == 1

    if not has_v542:
        repair_v542_cached_init(
            init_nc,
            domain=domain,
            cycle_utc=cycle_utc,
            static_geo_dir=cdir,
            smap_valid_mask=smap_valid_mask,
            dataset_cls=dataset_cls,
        )

    with ds_opener(str(init_nc), "r+") as ds:
        if int(getattr(ds, "v543_init_repaired", 0)) == 1:
            n_qv_anc, n_ht_cal = _apply_moisture_and_htessel_parity(ds)
            return {
                "already_repaired": (n_qv_anc == 0 and n_ht_cal == 0),
                "ims_warm_trimmed_cells": 0,
                "snow_cover_synced_cells": 0,
                "static_geo_refreshed": False,
                "urban_capped_cells": 0,
                "qsoil_recalibrated_cells": 0,
                "qv_anchored_cells": n_qv_anc,
                "htessel_qsoil_cells": n_ht_cal,
            }

        if "land_mask" not in ds.variables:
            ds.v541_init_repaired = np.int32(1)
            ds.v542_init_repaired = np.int32(1)
            ds.v543_init_repaired = np.int32(1)
            ds.echo_qv_anchored_deep = np.int32(1)
            ds.echo_htessel_qsoil_calibrated = np.int32(1)
            return {
                "already_repaired": True,
                "ims_warm_trimmed_cells": 0,
                "snow_cover_synced_cells": 0,
                "static_geo_refreshed": False,
                "urban_capped_cells": 0,
                "qsoil_recalibrated_cells": 0,
                "qv_anchored_cells": 0,
                "htessel_qsoil_cells": 0,
            }

        lm = np.asarray(ds.variables["land_mask"][:], dtype=np.float32).copy()
        ny, nx = lm.shape
        land = lm >= np.float32(0.5)
        water = ~land
        sa_old = np.asarray(ds.variables["soil_avail"][:], dtype=np.float32).copy() if "soil_avail" in ds.variables else None
        st_arr = np.asarray(ds.variables["soil_type"][:], dtype=np.float32).copy() if "soil_type" in ds.variables else None
        uf_old = np.asarray(ds.variables["urban_frac"][:], dtype=np.float32).copy() if "urban_frac" in ds.variables else None

        has_smap = int(getattr(ds, "v537_smap_stamped", 0)) == 1
        src_model_str = str(getattr(ds, "source_model", "") or "").upper()
        is_isba_drv = not any(tok in src_model_str for tok in ("GFS", "HRRR", "RAP", "RRFS", "ERA5", "ECMWF", "IFS"))

        preset_fallback = PRESETS.get(domain, PRESETS["hrrr_hrdps_2km"])
        dx_m = float(getattr(ds, "dx", preset_fallback.dx))
        dy_m = float(getattr(ds, "dy", dx_m))
        proj: LambertConformalProjection | None = None
        if hasattr(ds, "ref_lat") and hasattr(ds, "ref_lon"):
            proj = LambertConformalProjection(
                float(getattr(ds, "ref_lat", preset_fallback.ref_lat)),
                float(getattr(ds, "ref_lon", preset_fallback.ref_lon)),
                float(getattr(ds, "truelat1", preset_fallback.truelat1)),
                float(getattr(ds, "truelat2", preset_fallback.truelat2)),
            )
        elif domain in PRESETS and (PRESETS[domain].ny, PRESETS[domain].nx) == (ny, nx):
            p = PRESETS[domain]
            proj = LambertConformalProjection(p.ref_lat, p.ref_lon, p.truelat1, p.truelat2)

        if "lat" in ds.variables and "lon" in ds.variables:
            dst_lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
            dst_lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
        elif proj is not None:
            x_1d = (np.arange(nx, dtype=np.float64) + 0.5) * dx_m - 0.5 * nx * dx_m
            y_1d = (np.arange(ny, dtype=np.float64) + 0.5) * dy_m - 0.5 * ny * dy_m
            xm, ym = np.meshgrid(x_1d, y_1d)
            la2, lo2 = proj.xy_to_latlon(xm, ym)
            dst_lat, dst_lon = la2.astype(np.float32), lo2.astype(np.float32)
        else:
            la1 = np.linspace(25.0, 50.0, ny, dtype=np.float32)
            lo1 = np.linspace(-125.0, -70.0, nx, dtype=np.float32)
            dst_lon, dst_lat = np.meshgrid(lo1, la1)

        cyc = cycle_utc
        if cyc is None:
            vt_str = str(getattr(ds, "valid_time_utc", "") or "")
            if vt_str:
                try:
                    cyc = datetime.fromisoformat(vt_str.replace("Z", "+00:00"))
                except ValueError:
                    cyc = None

        # --------------------------------------------------------------------
        # (a) Trim thin non-SNODAS warm-margin IMS fallback snow (<= 3.5 mm where T2m > 274.15 K
        #     outside CONUS SNODAS) AND sync F3 snow_cover = min(1, max(swe/40, depth/0.16))
        # --------------------------------------------------------------------
        n_ims_trimmed = 0
        n_scov_synced = 0
        swe_cur = np.asarray(ds.variables["snow_swe"][:], dtype=np.float32).copy() if "snow_swe" in ds.variables else None
        if swe_cur is not None:
            dep_cur = (
                np.asarray(ds.variables["snow_depth"][:], dtype=np.float32).copy()
                if "snow_depth" in ds.variables
                else (swe_cur / np.float32(250.0)).astype(np.float32)
            )
            outside_conus_snodas = (
                (dst_lat > np.float32(49.0))
                | (dst_lat < np.float32(24.9))
                | (dst_lon < np.float32(-125.0))
                | (dst_lon > np.float32(-66.9))
            )
            t2m_arr = np.asarray(ds.variables["t2m"][:], dtype=np.float32) if "t2m" in ds.variables else None
            if t2m_arr is not None:
                trim_mask = (
                    land
                    & outside_conus_snodas
                    & (swe_cur > np.float32(0.0))
                    & (swe_cur <= np.float32(3.55))
                    & (t2m_arr > np.float32(274.15))
                )
                n_ims_trimmed = int(np.sum(trim_mask))
                if n_ims_trimmed > 0:
                    swe_cur[trim_mask] = np.float32(0.0)
                    dep_cur[trim_mask] = np.float32(0.0)
                    ds.variables["snow_swe"][:] = swe_cur
                    if "snow_depth" in ds.variables:
                        ds.variables["snow_depth"][:] = dep_cur
                    for tsn_k in ("t_snow0", "t_snow1"):
                        if tsn_k in ds.variables:
                            tsn = np.asarray(ds.variables[tsn_k][:], dtype=np.float32).copy()
                            tsn[trim_mask] = np.float32(0.0)
                            ds.variables[tsn_k][:] = tsn
                    t_soil0_ref = None
                    if "t_soil" in ds.variables:
                        ts_a = np.asarray(ds.variables["t_soil"][:], dtype=np.float32).copy()
                        if ts_a.ndim == 3 and ts_a.shape[0] >= 2:
                            warm_sub = trim_mask & (ts_a[1] > np.float32(273.15)) & (ts_a[0] <= np.float32(273.16))
                            if np.any(warm_sub):
                                ts_a[0] = np.where(warm_sub, ts_a[1], ts_a[0]).astype(np.float32)
                                ds.variables["t_soil"][:] = ts_a
                            t_soil0_ref = ts_a[0]
                    if "t_skin" in ds.variables:
                        tsk = np.asarray(ds.variables["t_skin"][:], dtype=np.float32).copy()
                        ts_est = np.float32(0.5) * (t2m_arr + t_soil0_ref) if t_soil0_ref is not None else t2m_arr
                        warm_sk = trim_mask & (tsk <= np.float32(273.16))
                        if np.any(warm_sk):
                            tsk = np.where(warm_sk, np.maximum(tsk, ts_est), tsk).astype(np.float32)
                            ds.variables["t_skin"][:] = tsk

            # Sync snow_cover to F3 swe / 40.0 (and depth / 0.16)
            if "snow_cover" in ds.variables:
                cov_old = np.asarray(ds.variables["snow_cover"][:], dtype=np.float32)
                cov_new = np.where(
                    land & (swe_cur > np.float32(0.0)),
                    np.clip(np.maximum(swe_cur / np.float32(40.0), dep_cur / np.float32(0.16)), 0.0, 1.0),
                    np.float32(0.0),
                ).astype(np.float32)
                diff_cov = np.abs(cov_new - cov_old) > np.float32(1.0e-6)
                n_scov_synced = int(np.sum(diff_cov))
                if n_scov_synced > 0:
                    ds.variables["snow_cover"][:] = cov_new

        # --------------------------------------------------------------------
        # (b) Refresh static geo: F1b (no urban soil_avail double-penalty + non-core f_urb <= 0.35),
        #     F2 (winter Grass/Crop z0_win 0.055/0.060 m), F3 (swe/40 snow burial)
        # --------------------------------------------------------------------
        static_geo_refreshed = False
        n_urb_capped = 0
        so_sum_arr = None
        has_lc = any(
            (base / fname).exists()
            for base in (cdir, _repo_root / "static_geo")
            for fname in ("na_landcover_1km.npz", "na_landcover_gfs_modis.npz")
        )
        if has_lc and "h_topo" in ds.variables:
            h_topo = np.asarray(ds.variables["h_topo"][:], dtype=np.float32)
            # Prefer locally cached Natural Earth urban polygons (0 network!), else cached urban_frac
            urb_mask_in = uf_old
            if proj is not None:
                ne_urb_dir = next(
                    (
                        d
                        for d in (cdir, _repo_root / "prep" / ".ne50m_cache")
                        if any(
                            (d / fn).exists() and (d / fn).stat().st_size > 4096
                            for fn in ("ne_10m_urban_areas.geojson", "ne_50m_urban_areas.geojson")
                        )
                    ),
                    None,
                )
                if ne_urb_dir is not None:
                    try:
                        urb_mask_in = rasterize_ne_urban_mask(proj, nx, ny, dx_m, dy_m, ne_urb_dir)
                    except Exception:
                        urb_mask_in = uf_old
            refreshed = classify_na_biome_surface_params(
                dst_lat,
                dst_lon,
                lm,
                h_topo,
                urban_mask=urb_mask_in,
                snow_swe=swe_cur,
                cache_dir=cdir,
                cycle_utc=cyc,
            )
            for k_ref in ("soil_avail", "albedo_land", "emiss_land", "z0_land", "urban_frac", "forest_frac", "lake_depth"):
                if k_ref in refreshed and k_ref in ds.variables:
                    ds.variables[k_ref][:] = refreshed[k_ref]
            if "veg_frac" in refreshed and "gvf" in ds.variables:
                ds.variables["gvf"][:] = refreshed["veg_frac"]
            if uf_old is not None and "urban_frac" in refreshed:
                n_urb_capped = int(np.sum(land & (refreshed["urban_frac"] < (uf_old - np.float32(1.0e-5)))))
            so_sum_arr = refreshed.get("soil_avail_sum")
            static_geo_refreshed = True
        else:
            # Offline fallback when EarthEnv .npz is absent: cap non-core f_urb <= 0.35 (preserving >= 0.75 cores)
            # and undo v5.4.0-v5.4.2 urban soil_avail double-penalty (soil_a = (1-u)*nat + u*0.18) cleanly!
            if uf_old is not None and "urban_frac" in ds.variables:
                is_non_core = land & (uf_old < np.float32(0.75))
                uf_new = np.where(is_non_core, np.minimum(uf_old, np.float32(0.35)), np.where(water, np.float32(0.0), uf_old)).astype(np.float32)
                capped = land & (uf_new < (uf_old - np.float32(1.0e-5)))
                n_urb_capped = int(np.sum(capped))
                if n_urb_capped > 0:
                    ds.variables["urban_frac"][:] = uf_new
                if sa_old is not None and "soil_avail" in ds.variables:
                    # Invert (1 - u_old)*sa_nat + u_old*0.18 on previously urban-degraded pixels (u_old >= 0.50)
                    urb_deg = land & (uf_old >= np.float32(0.50)) & (uf_old < np.float32(0.95)) & (sa_old > np.float32(0.18))
                    if np.any(urb_deg):
                        denom = np.maximum(np.float32(0.05), np.float32(1.0) - uf_old)
                        sa_inv = np.clip((sa_old - uf_old * np.float32(0.18)) / denom, np.float32(0.10), np.float32(0.85)).astype(np.float32)
                        sa_upd = np.where(urb_deg, np.maximum(sa_old, sa_inv), sa_old).astype(np.float32)
                        if np.any(np.abs(sa_upd - sa_old) > np.float32(1.0e-6)):
                            ds.variables["soil_avail"][:] = sa_upd

        # --------------------------------------------------------------------
        # (c) Re-compute q_soil cleanly from raw/inverted driver moisture if soil_avail changed on urban pixels
        #     (preserves exact S7b monotonicity & ZERO double-conversion of q -> r!)
        # --------------------------------------------------------------------
        n_qsoil_recal = 0
        sa_new = np.asarray(ds.variables["soil_avail"][:], dtype=np.float32) if "soil_avail" in ds.variables else None
        if (not has_smap) and is_isba_drv and "q_soil" in ds.variables:
            already_v542_s7b = int(getattr(ds, "v542_qsoil_s7b_applied", 0)) == 1
            w_blend_v542 = float(getattr(ds, "v542_qsoil_s7b_w_blend", 0.70))
            q_old = np.asarray(ds.variables["q_soil"][:], dtype=np.float32)
            if not already_v542_s7b:
                q_new = calibrate_driver_isba_to_usda_soil_moisture(
                    q_old,
                    lm,
                    soil_type=st_arr,
                    soil_avail=sa_new,
                    soil_sum=so_sum_arr,
                    smap_valid_mask=smap_valid_mask,
                    w_blend_max=0.70,
                )
                diff_q = (
                    np.any(np.abs(q_new - q_old) > np.float32(1.0e-7), axis=0)
                    if q_new.ndim == 3
                    else (np.abs(q_new - q_old) > np.float32(1.0e-7))
                )
                if np.any(diff_q):
                    n_qsoil_recal = int(np.sum(diff_q))
                    ds.variables["q_soil"][:] = q_new
                ds.v542_qsoil_s7b_applied = np.int32(1)
                ds.v542_qsoil_s7b_w_blend = np.float32(0.70)
            elif so_sum_arr is None and sa_old is not None and sa_new is not None:
                # Cached init had S7b applied using degraded urban sa_old (no soil_avail_sum available);
                # cleanly invert with sa_old and re-apply single-count S7b with restored sa_new ONLY where soil_avail changed!
                sa_changed = land & (np.abs(sa_new - sa_old) > np.float32(1.0e-5))
                if np.any(sa_changed):
                    q_raw = invert_v542_qsoil_calibration(
                        q_old, lm, soil_type=st_arr, soil_avail=sa_old, w_blend_max=w_blend_v542
                    )
                    q_recal = calibrate_driver_isba_to_usda_soil_moisture(
                        q_raw,
                        lm,
                        soil_type=st_arr,
                        soil_avail=sa_new,
                        smap_valid_mask=smap_valid_mask,
                        w_blend_max=w_blend_v542,
                    )
                    mask_q = sa_changed[None, :, :] if q_old.ndim == 3 else sa_changed
                    q_new = np.where(mask_q, q_recal, q_old).astype(np.float32)
                    diff_q = (
                        np.any(np.abs(q_new - q_old) > np.float32(1.0e-7), axis=0)
                        if q_new.ndim == 3
                        else (np.abs(q_new - q_old) > np.float32(1.0e-7))
                    )
                    if np.any(diff_q):
                        n_qsoil_recal = int(np.sum(diff_q))
                        ds.variables["q_soil"][:] = q_new

        n_qv_anc, n_ht_cal = _apply_moisture_and_htessel_parity(ds)
        ds.v541_init_repaired = np.int32(1)
        ds.v542_init_repaired = np.int32(1)
        ds.v543_init_repaired = np.int32(1)

    return {
        "already_repaired": False,
        "ims_warm_trimmed_cells": n_ims_trimmed,
        "snow_cover_synced_cells": n_scov_synced,
        "static_geo_refreshed": static_geo_refreshed,
        "urban_capped_cells": n_urb_capped,
        "qsoil_recalibrated_cells": n_qsoil_recal,
        "qv_anchored_cells": n_qv_anc,
        "htessel_qsoil_cells": n_ht_cal,
    }


def _finalize_fresh_v543_init(
    init_nc: Path,
    *,
    domain: str = "hrrr_hrdps_2km",
    cycle_utc: datetime | None = None,
    static_geo_dir: Path | None = None,
    dataset_cls=None,
) -> None:
    """Stamp v5.4.3 flags (`v541_init_repaired=1`, `v542_init_repaired=1`, `v543_init_repaired=1`) on a fresh echo_prep.py init."""
    import numpy as np

    _finalize_fresh_v542_init(
        init_nc,
        domain=domain,
        cycle_utc=cycle_utc,
        static_geo_dir=static_geo_dir,
        dataset_cls=dataset_cls,
    )
    if dataset_cls is None:
        try:
            import netCDF4 as nc4
            ds_opener = nc4.Dataset
        except ImportError:
            import h5py

            class _H5CompatDataset:
                def __init__(self, p: str, mode: str = "r+") -> None:
                    object.__setattr__(self, "_h5", h5py.File(p, mode))
                    object.__setattr__(self, "variables", self._h5)

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc_val, exc_tb):
                    self._h5.close()
                    return False

                def __getattr__(self, name: str):
                    h5 = object.__getattribute__(self, "_h5")
                    if name in h5.attrs:
                        v = h5.attrs[name]
                        if hasattr(v, "flat") and getattr(v, "size", 0) == 1:
                            v = v.flat[0]
                        if isinstance(v, (bytes, np.bytes_)):
                            v = v.decode("utf-8", errors="replace")
                        return v
                    raise AttributeError(name)

                def __setattr__(self, name: str, value) -> None:
                    if name.startswith("_") or name == "variables":
                        object.__setattr__(self, name, value)
                    else:
                        object.__getattribute__(self, "_h5").attrs[name] = value

            ds_opener = _H5CompatDataset
    else:
        ds_opener = dataset_cls

    with ds_opener(str(init_nc), "r+") as ds:
        ds.v541_init_repaired = np.int32(1)
        ds.v542_init_repaired = np.int32(1)
        ds.v543_init_repaired = np.int32(1)
        ds.echo_qv_anchored_deep = np.int32(1)
        ds.echo_htessel_qsoil_calibrated = np.int32(1)


def inspect_lbc_coverage(lbc_nc: Path, *, dataset_cls=None) -> tuple[int, float]:
    """Return (n_times, max_span_hours) for an existing echo_lbc.nc file."""
    import numpy as np

    if dataset_cls is not None:
        with dataset_cls(str(lbc_nc), "r") as ds:
            if "time_s" not in ds.variables:
                return 0, 0.0
            ts = np.asarray(ds.variables["time_s"][:], dtype=np.float64)
    else:
        if not lbc_nc.exists() or lbc_nc.stat().st_size < 1024:
            return 0, 0.0
        try:
            import h5py
            with h5py.File(str(lbc_nc), "r", locking=False) as f:
                if "time_s" not in f:
                    return 0, 0.0
                ts = np.asarray(f["time_s"][:], dtype=np.float64)
        except Exception:
            import netCDF4 as nc4
            with nc4.Dataset(str(lbc_nc), "r") as ds:
                if "time_s" not in ds.variables:
                    return 0, 0.0
                ts = np.asarray(ds.variables["time_s"][:], dtype=np.float64)
    n_times = int(ts.size)
    if n_times == 0:
        return 0, 0.0
    span_h = float(ts[-1] - ts[0]) / 3600.0
    return n_times, span_h


def lbc_needs_extension(
    lbc_nc: Path,
    driver: str,
    total_hours: int,
    *,
    lbc_step: int = 3,
    dataset_cls=None,
) -> tuple[bool, int, float, int]:
    """Check whether cached echo_lbc.nc covers the required boost+forecast horizon.

    Returns `(needs_extension, current_n_times, current_max_hours, required_min_times)`.
    """
    n_times, max_h = inspect_lbc_coverage(lbc_nc, dataset_cls=dataset_cls)
    min_cadence = 3 if driver in ("gdps", "geps", "ecmwf") else 1
    step_h = max(min_cadence, int(lbc_step))
    h_end = max(0, int(total_hours))
    if driver == "ecmwf" and h_end > 144:
        req_leads = list(range(0, 144 + 1, step_h))
        if req_leads[-1] < 144:
            req_leads.append(144)
        step_hi = max(6, ((step_h + 5) // 6) * 6)
        h_cur = 144 + step_hi
        while h_cur <= h_end:
            req_leads.append(h_cur)
            h_cur += step_hi
        if req_leads[-1] < h_end:
            req_leads.append(req_leads[-1] + step_hi)
    else:
        req_leads = list(range(0, h_end + 1, step_h))
        if req_leads[-1] < int(total_hours):
            req_leads.append(req_leads[-1] + step_h)
    req_min_times = len(req_leads)
    # Must cover at least total_hours AND have at least the cadence slice count (or hourly >= total_hours+1)
    sufficient = (n_times >= req_min_times) and (max_h + 1.0e-6 >= float(total_hours))
    return (not sufficient), n_times, max_h, req_min_times


def is_lbc_data_valid(
    lbc_nc: Path,
    *,
    dataset_cls=None,
) -> bool:
    """Return True iff `lbc_nc` has finite, non-fill (< 1e10) data across all LBC variables at t=0 and t=-1."""
    import numpy as np

    def _check_slice(arr) -> bool:
        a = np.asarray(arr, dtype=np.float32)
        return a.size > 0 and bool(np.isfinite(a).all()) and float(np.max(np.abs(a))) < 1.0e10

    if dataset_cls is not None:
        try:
            with dataset_cls(str(lbc_nc), "r") as ds:
                if hasattr(ds, "set_auto_mask"):
                    ds.set_auto_mask(False)
                if "time_s" not in ds.variables or len(ds.variables["time_s"]) == 0:
                    return False
                nt = len(ds.variables["time_s"])
                t_idxs = (0,) if nt == 1 else (0, nt - 1)
                found_var = False
                for vname, var in ds.variables.items():
                    if vname == "time_s" or getattr(var, "ndim", 0) < 3:
                        continue
                    found_var = True
                    for ti in t_idxs:
                        if not _check_slice(var[ti]):
                            return False
                return found_var
        except Exception:
            return False

    if not lbc_nc.exists() or lbc_nc.stat().st_size < 1024:
        return False
    try:
        import h5py
        with h5py.File(str(lbc_nc), "r", locking=False) as f:
            if "time_s" not in f or int(f["time_s"].shape[0]) == 0:
                return False
            nt = int(f["time_s"].shape[0])
            t_idxs = (0,) if nt == 1 else (0, nt - 1)
            found_var = False
            for vname in f.keys():
                if vname == "time_s":
                    continue
                dset = f[vname]
                if not isinstance(dset, h5py.Dataset) or len(dset.shape) < 3:
                    continue
                found_var = True
                for ti in t_idxs:
                    if not _check_slice(dset[ti]):
                        return False
            return found_var
    except Exception:
        try:
            import netCDF4 as nc4
            with nc4.Dataset(str(lbc_nc), "r") as ds:
                ds.set_auto_mask(False)
                if "time_s" not in ds.variables or len(ds.variables["time_s"]) == 0:
                    return False
                nt = len(ds.variables["time_s"])
                t_idxs = (0,) if nt == 1 else (0, nt - 1)
                found_var = False
                for vname, var in ds.variables.items():
                    if vname == "time_s" or var.ndim < 3:
                        continue
                    found_var = True
                    for ti in t_idxs:
                        if not _check_slice(var[ti]):
                            return False
                return found_var
        except Exception:
            return False


def is_v540_grid_z10_compatible(
    nc_path: Path,
    *,
    dataset_cls=None,
) -> bool:
    """Return True iff `nc_path` carries `v540_grid_z10 == 1` (z_1 = 10 m vertical grid)."""
    if dataset_cls is not None:
        try:
            with dataset_cls(str(nc_path), "r") as ds:
                return int(getattr(ds, "v540_grid_z10", 0)) == 1
        except Exception:
            return False
    if not nc_path.exists() or nc_path.stat().st_size < 1024:
        return False
    try:
        import h5py
        with h5py.File(str(nc_path), "r", locking=False) as f:
            raw = f.attrs.get("v540_grid_z10", 0)
            return int(raw.flat[0] if hasattr(raw, "flat") else raw) == 1
    except Exception:
        try:
            import netCDF4 as nc4
            with nc4.Dataset(str(nc_path), "r") as ds:
                return int(getattr(ds, "v540_grid_z10", 0)) == 1
        except Exception:
            return False


def ensure_v53_init_upgraded(
    repo_root: Path,
    init_nc: Path,
    domain: str,
    cycle_utc: datetime,
    cache_dir: Path,
    enable_surface_analysis: bool,
) -> None:
    """Upgrade a reused older echo_init.nc (e.g. from Drive archive) with v5 static geo, W5.3 surface analysis, and v5.3.2 sub-snow heal."""
    import h5py

    with h5py.File(init_nc, "r", locking=False) as f:
        existing = set(f.keys())
        _v532_raw = f.attrs.get("v532_snow_init", 0)
        has_v532_snow = int(_v532_raw.flat[0] if hasattr(_v532_raw, "flat") else _v532_raw) == 1
        _v534_raw = f.attrs.get("v534_coastal_mask", 0)
        has_v534_coast = int(_v534_raw.flat[0] if hasattr(_v534_raw, "flat") else _v534_raw) == 1
        _v535_raw = f.attrs.get("v535_binary_coast", 0)
        has_v535_binary = int(_v535_raw.flat[0] if hasattr(_v535_raw, "flat") else _v535_raw) == 1
        _v536_raw = f.attrs.get("v536_snow_init", 0)
        has_v536_snow = int(_v536_raw.flat[0] if hasattr(_v536_raw, "flat") else _v536_raw) == 1
        _v537_raw = f.attrs.get("v537_init_repaired", 0)
        has_v537_init = int(_v537_raw.flat[0] if hasattr(_v537_raw, "flat") else _v537_raw) == 1
        _v538_raw = f.attrs.get("v538_init_repaired", 0)
        has_v538_init = int(_v538_raw.flat[0] if hasattr(_v538_raw, "flat") else _v538_raw) == 1
        _v539_raw = f.attrs.get("v539_init_repaired", 0)
        has_v539_init = int(_v539_raw.flat[0] if hasattr(_v539_raw, "flat") else _v539_raw) == 1
        _v540_raw = f.attrs.get("v540_init_repaired", 0)
        has_v540_init = int(_v540_raw.flat[0] if hasattr(_v540_raw, "flat") else _v540_raw) == 1
        _v542_raw = f.attrs.get("v542_init_repaired", 0)
        has_v542_init = int(_v542_raw.flat[0] if hasattr(_v542_raw, "flat") else _v542_raw) == 1
        _v543_raw = f.attrs.get("v543_init_repaired", 0)
        has_v543_init = int(_v543_raw.flat[0] if hasattr(_v543_raw, "flat") else _v543_raw) == 1

    # 1) Stamp v5 static geo (gvf, forest_frac, urban_frac, lake_depth, soil_type) if missing
    needed_v5 = {"gvf", "forest_frac", "urban_frac", "lake_depth", "soil_type"}
    if not needed_v5.issubset(existing):
        print(f"[v53-prep] Stamping v5 static geo onto reused {init_nc.name}...", flush=True)
        subprocess.run(
            [sys.executable, str(repo_root / "prep" / "echo_prep.py"), "--stamp-static-v5", str(init_nc)],
            cwd=str(repo_root),
            check=False,
        )

    # 1b) Legacy v5.3.5 binary coastal land_mask repair — SKIP on v5.4.0 inits which intentionally restore oversample=4!
    if (not has_v540_init) and (has_v534_coast or not has_v535_binary):
        try:
            t_c0 = time.time()
            coast_info = repair_v535_binary_coastal_land_mask(
                init_nc, cache_dir=repo_root / "prep" / ".static_geo"
            )
            if not coast_info["already_binary"]:
                print(
                    f"[v53-prep] v5.3.5 binary coastal land_mask repair on {init_nc.name} in {time.time() - t_c0:.2f}s: "
                    f"repaired_water={coast_info['repaired_water_cells']:,}, "
                    f"repaired_land={coast_info['repaired_land_cells']:,} cells (v534_coastal_mask=0, v535_binary_coast=1)",
                    flush=True,
                )
        except Exception as exc:
            print(f"[v53-prep] Note: v5.3.5 binary coastal land_mask check skipped ({exc})", flush=True)

    # 2) Heal crushed sub-snow t_soil[0]/t_snow0/t_snow1 BEFORE W5.3 stamping (or on already-stamped v5.3/v5.3.1 files)
    if not has_v532_snow:
        try:
            heal_info = heal_v532_snow_init(init_nc)
            print(
                f"[v53-prep] v5.3.2 sub-snow init heal on {init_nc.name}: "
                f"t_soil[0]={heal_info['healed_tsoil0_cells']:,}, "
                f"t_snow0={heal_info['healed_tsnow0_cells']:,}, "
                f"t_snow1={heal_info['healed_tsnow1_cells']:,} cells (v532_snow_init=1)",
                flush=True,
            )
        except Exception as exc:
            print(f"[v53-prep] Note: v5.3.2 sub-snow heal skipped ({exc})", flush=True)

    # 3) Apply W5.3 IMS/SNODAS/SMAP/GLSEA surface analysis onto reused init if not yet stamped
    if enable_surface_analysis and "snow_cover" not in existing:
        try:
            import netCDF4 as nc4
            import numpy as np
            from grid import PRESETS, build_grid_coords
            from fetch_surface_analysis import apply_highres_surface_analysis

            print(f"[v53-prep] Applying W5.3 IMS/SNODAS/SMAP/GLSEA surface analysis onto reused {init_nc.name}...", flush=True)
            coords = build_grid_coords(PRESETS[domain])
            lat = np.asarray(coords["lat"], dtype=np.float32)
            lon = np.asarray(coords["lon"], dtype=np.float32)
            sfc_cache = cache_dir / "sfc_analysis"
            sfc_cache.mkdir(parents=True, exist_ok=True)
            with nc4.Dataset(init_nc, "r+") as ds:
                land = np.asarray(ds.variables["land_mask"][:], dtype=np.float32)
                fields = {
                    "land_mask": land,
                    "snow_swe": np.asarray(ds.variables["snow_swe"][:], dtype=np.float32) if "snow_swe" in ds.variables else np.zeros_like(lat),
                    "t_skin": np.asarray(ds.variables["t_skin"][:], dtype=np.float32) if "t_skin" in ds.variables else np.full_like(lat, 280.0),
                    "sst": np.asarray(ds.variables["sst"][:], dtype=np.float32) if "sst" in ds.variables else np.full_like(lat, 280.0),
                    "ice_frac": np.asarray(ds.variables["ice_frac"][:], dtype=np.float32) if "ice_frac" in ds.variables else np.zeros_like(lat),
                }
                if "t_soil" in ds.variables:
                    fields["t_soil"] = np.asarray(ds.variables["t_soil"][:], dtype=np.float32)
                if "t2m" in ds.variables:
                    fields["t2m"] = np.asarray(ds.variables["t2m"][:], dtype=np.float32)
                if "q_soil" in ds.variables:
                    fields["q_soil"] = np.asarray(ds.variables["q_soil"][:], dtype=np.float32)
                if "soil_type" in ds.variables:
                    fields["soil_type"] = np.asarray(ds.variables["soil_type"][:], dtype=np.float32)
                if "soil_avail" in ds.variables:
                    fields["soil_avail"] = np.asarray(ds.variables["soil_avail"][:], dtype=np.float32)
                if "lake_depth" in ds.variables:
                    fields["lake_depth"] = np.asarray(ds.variables["lake_depth"][:], dtype=np.float32)

                summary = apply_highres_surface_analysis(
                    fields, lat, lon, cycle_utc, raw_dir=sfc_cache, allow_remote=True
                )
                smap_mask_up = fields.pop("_smap_valid_mask", None)
                smap_cells_up = int(summary.get("soil", {}).get("smap_cells", 0))
                if smap_cells_up > 0:
                    ds.v537_smap_stamped = np.int32(1)
                # v5.3.9 (#258): Restore ISBA -> USDA PHYS-S7b soil-moisture porosity translation
                # whenever SMAP L4 is absent on ECCC ISBA/GDPS drivers.
                src_model_up = str(getattr(ds, "source_model", "") or "").upper()
                is_isba_up = not any(tok in src_model_up for tok in ("GFS", "HRRR", "RAP", "RRFS", "ERA5", "ECMWF", "IFS"))
                if (
                    smap_cells_up == 0
                    and is_isba_up
                    and "q_soil" in fields
                    and "soil_avail" in fields
                    and int(getattr(ds, "v537_init_repaired", 0)) == 0
                    and int(getattr(ds, "v539_qsoil_s7b_applied", 0)) == 0
                ):
                    from fetch_drivers import calibrate_driver_isba_to_usda_soil_moisture
                    fields["q_soil"] = calibrate_driver_isba_to_usda_soil_moisture(
                        fields["q_soil"],
                        fields["land_mask"],
                        soil_type=fields.get("soil_type"),
                        soil_avail=fields.get("soil_avail"),
                        smap_valid_mask=smap_mask_up,
                    )
                    ds.v539_qsoil_s7b_applied = np.int32(1)
                for vname in ("snow_swe", "t_skin", "t_soil", "sst", "ice_frac", "q_soil"):
                    if vname in fields and vname in ds.variables:
                        ds.variables[vname][:] = np.asarray(fields[vname], dtype=np.float32)
                for opt2d in ("snow_depth", "snow_cover", "t_snow0", "t_snow1", "t_lake_ml", "h_ice"):
                    if opt2d in fields:
                        if opt2d not in ds.variables:
                            ds.createVariable(opt2d, "f4", ("y", "x"), zlib=True, complevel=1)
                        ds.variables[opt2d][:] = np.asarray(fields[opt2d], dtype=np.float32)
                ds.v532_snow_init = np.int32(1)
                ds.v536_snow_init = np.int32(1)
            print(f"[v53-prep] W5.3 surface analysis stamped cleanly onto {init_nc.name}! ({summary})", flush=True)
        except Exception as exc:
            print(f"[v53-prep] Note: W5.3 upgrade on reused init skipped ({exc})", flush=True)
    elif enable_surface_analysis and not has_v536_snow:
        try:
            t_s0 = time.time()
            snow_rep = repair_v536_ims_snow_margin(
                init_nc,
                domain=domain,
                cycle_utc=cycle_utc,
                sfc_cache_dir=cache_dir / "sfc_analysis",
                allow_remote_snodas=True,
            )
            if not snow_rep["already_repaired"]:
                print(
                    f"[v53-prep] v5.3.6 IMS snow-margin repair on {init_nc.name} in {time.time() - t_s0:.2f}s: "
                    f"snodas_restored={snow_rep['snodas_restored_cells']:,}, "
                    f"warm_cleared={snow_rep['warm_cleared_cells']:,}, "
                    f"cold_trimmed={snow_rep['cold_trimmed_cells']:,} cells (v536_snow_init=1)",
                    flush=True,
                )
        except Exception as exc:
            print(f"[v53-prep] Note: v5.3.6 IMS snow-margin check skipped ({exc})", flush=True)

    # 4) Unified v5.3.7 cached-init repair (inland-lake warm-SST heal + PHYS-S7b ISBA->USDA q_soil + PHYS-S7c urban forest clamp)
    if not has_v537_init:
        try:
            t_v7 = time.time()
            rep_v7 = repair_v537_cached_init(init_nc, domain=domain)
            if not rep_v7["already_repaired"]:
                print(
                    f"[v53-prep] v5.3.7 cached-init repair on {init_nc.name} in {time.time() - t_v7:.2f}s: "
                    f"inland_lake_sst={rep_v7['inland_lake_repaired_cells']:,}, "
                    f"qsoil_isba_usda={rep_v7['qsoil_calibrated_cells']:,}, "
                    f"urban_forest_clamp={rep_v7['urban_forest_clamped_cells']:,} cells (v537_init_repaired=1)",
                    flush=True,
                )
        except Exception as exc:
            print(f"[v53-prep] Note: v5.3.7 cached-init repair skipped ({exc})", flush=True)

    # 5) Unified v5.3.8 cached-init repair (seasonal_greenness + sigma_h + P6-SFC1 z0_land + deep lakes + P7-SFC1 h_ice)
    if not has_v538_init:
        try:
            t_v8 = time.time()
            rep_v8 = repair_v538_cached_init(
                init_nc,
                domain=domain,
                cycle_utc=cycle_utc,
                static_geo_dir=repo_root / "prep" / ".static_geo",
            )
            if not rep_v8["already_repaired"]:
                print(
                    f"[v53-prep] v5.3.8 cached-init repair on {init_nc.name} in {time.time() - t_v8:.2f}s: "
                    f"phenology={rep_v8['phenology_refreshed']}, "
                    f"sigma_h={rep_v8['sigma_h_written']}, "
                    f"deep_lakes={rep_v8['deep_lake_warmed_cells']:,}, "
                    f"h_ice={rep_v8['frozen_lake_hice_restored']:,} (v538_init_repaired=1)",
                    flush=True,
                )
        except Exception as exc:
            print(f"[v53-prep] Note: v5.3.8 cached-init repair skipped ({exc})", flush=True)

    # 6) Unified v5.3.9 cached-init repair (#258: restore ISBA->USDA PHYS-S7b onto v538_init_repaired==1 inits)
    if not has_v539_init:
        try:
            t_v9 = time.time()
            rep_v9 = repair_v539_cached_init(
                init_nc,
                domain=domain,
                cycle_utc=cycle_utc,
                static_geo_dir=repo_root / "prep" / ".static_geo",
            )
            if not rep_v9["already_repaired"]:
                print(
                    f"[v53-prep] v5.3.9 cached-init repair on {init_nc.name} in {time.time() - t_v9:.2f}s: "
                    f"qsoil_isba_usda={rep_v9['qsoil_calibrated_cells']:,} cells (v539_init_repaired=1)",
                    flush=True,
                )
        except Exception as exc:
            print(f"[v53-prep] Note: v5.3.9 cached-init repair skipped ({exc})", flush=True)

    # 7) Fast (<20 s) in-place v5.4.2 cached-init repair (#338/#339: supersedes v5.4.1 repair cleanly!)
    if not has_v542_init:
        try:
            t_v42 = time.time()
            rep_v42 = repair_v542_cached_init(
                init_nc,
                domain=domain,
                cycle_utc=cycle_utc,
                static_geo_dir=repo_root / "prep" / ".static_geo",
            )
            if not rep_v42["already_repaired"]:
                print(
                    f"[v542-prep] v5.4.2 cached-init repair on {init_nc.name} in {time.time() - t_v42:.2f}s: "
                    f"restored_water={rep_v42['restored_water_cells']:,}, "
                    f"restored_land={rep_v42['restored_land_cells']:,}, "
                    f"static_geo={rep_v42['static_geo_refreshed']}, "
                    f"qsoil_s7b={rep_v42['qsoil_calibrated_cells']:,}, "
                    f"single_lvl_soil={rep_v42['single_lvl_soil']}, "
                    f"qv_r={rep_v42['qv_converted']} (v542_init_repaired=1)",
                    flush=True,
                )
        except Exception as exc:
            print(f"[v542-prep] Note: v5.4.2 cached-init repair skipped ({exc})", flush=True)

    # 8) Fast (<20 s) in-place v5.4.3 cached-init repair (#367/#369: F1b urban/soil_avail, F2 z0_win, F3 swe/40, IMS trim)
    if not has_v543_init:
        try:
            t_v43 = time.time()
            rep_v43 = repair_v543_cached_init(
                init_nc,
                domain=domain,
                cycle_utc=cycle_utc,
                static_geo_dir=repo_root / "prep" / ".static_geo",
            )
            if not rep_v43["already_repaired"]:
                print(
                    f"[v543-prep] v5.4.3 cached-init repair on {init_nc.name} in {time.time() - t_v43:.2f}s: "
                    f"ims_warm_trim={rep_v43['ims_warm_trimmed_cells']:,}, "
                    f"snow_cover_sync={rep_v43['snow_cover_synced_cells']:,}, "
                    f"static_geo={rep_v43['static_geo_refreshed']}, "
                    f"urban_capped={rep_v43['urban_capped_cells']:,}, "
                    f"qsoil_recal={rep_v43['qsoil_recalibrated_cells']:,} (v543_init_repaired=1)",
                    flush=True,
                )
        except Exception as exc:
            print(f"[v543-prep] Note: v5.4.3 cached-init repair skipped ({exc})", flush=True)


COMPACT_LBC_DOMAINS = (
    "hrrr_hrdps_2km",
    "hrrr_conus_2km",
    "canada_severe_2km",
    "ne_pacific_2km",
    "canada_2p5km",
)


def run_base_prep(
    repo_root: Path,
    domain: str,
    driver: str,
    cycle_iso: str,
    cycle_utc: datetime,
    total_hours: int,
    case_dir: Path,
    cache_dir: Path,
    enable_surface_analysis: bool,
    driver_cache_dir: Path | None = None,
    fetch_base_obs: bool = True,
) -> str:
    init_nc = case_dir / "echo_init.nc"
    lbc_nc = case_dir / "echo_lbc.nc"
    drivers_to_try = [driver]
    if driver in ("gdps", "ecmwf"):
        drivers_to_try.append("gfs")

    if init_nc.exists() and init_nc.stat().st_size > 1_000_000:
        if not is_v540_grid_z10_compatible(init_nc):
            print(
                f"[v540-prep] Incompatible legacy z_1=21.3m {init_nc.name} detected (missing v540_grid_z10=1) "
                f"-> rebuilding fresh z_1=10m echo_init.nc & echo_lbc.nc!",
                flush=True,
            )
            init_nc.unlink(missing_ok=True)
            if lbc_nc.exists() and not is_v540_grid_z10_compatible(lbc_nc):
                lbc_nc.unlink(missing_ok=True)
        else:
            ensure_v53_init_upgraded(repo_root, init_nc, domain, cycle_utc, cache_dir, enable_surface_analysis)
            lbc_z10_ok = lbc_nc.exists() and lbc_nc.stat().st_size > 1_000_000 and is_v540_grid_z10_compatible(lbc_nc)
            lbc_data_ok = lbc_z10_ok and is_lbc_data_valid(lbc_nc)
            if lbc_z10_ok and not lbc_data_ok:
                print(
                    f"[v540-prep] Corrupted/incomplete {lbc_nc.name} detected (contains fill or non-finite values) "
                    f"-> removing and regenerating fresh {lbc_nc.name} while reusing {init_nc.name}...",
                    flush=True,
                )
                lbc_nc.unlink(missing_ok=True)
                lbc_z10_ok = False
            needs_ext, cur_n, cur_h, req_n = lbc_needs_extension(lbc_nc, driver, total_hours)
            if lbc_z10_ok and lbc_data_ok and not needs_ext:
                print(
                    f"[v540-prep] Reusing v540_grid_z10=1 {init_nc.name} & {lbc_nc.name} in {case_dir} "
                    f"(LBC covers {cur_h:.1f}h / {cur_n} slices >= {total_hours}h)",
                    flush=True,
                )
                return driver

            if not lbc_z10_ok and lbc_nc.exists():
                print(
                    f"[v540-prep] Incompatible legacy z_1=21.3m {lbc_nc.name} detected (missing v540_grid_z10=1) "
                    f"-> regenerating z_1=10m {lbc_nc.name} while reusing {init_nc.name}...",
                    flush=True,
                )
            else:
                print(
                    f"[v540-prep] Reusing existing {init_nc.name} (ZERO init re-download!); "
                    f"{lbc_nc.name} covers {cur_h:.1f}h ({cur_n} slices) < required {total_hours}h ({req_n} slices) "
                    f"-> extending {lbc_nc.name} to cover full {total_hours}h window...",
                    flush=True,
                )
            for drv in drivers_to_try:
                cmd = [
                    sys.executable,
                    str(repo_root / "prep" / "echo_prep.py"),
                    "--domain", domain,
                    "--driver", drv,
                    "--cycle", cycle_iso,
                    "--hours", str(total_hours),
                    "--lbc-only",
                    "--out-dir", str(case_dir),
                ]
                if domain in COMPACT_LBC_DOMAINS:
                    cmd.append("--compact-lbc")
                if driver_cache_dir is not None:
                    cmd.extend(["--driver-cache-dir", str(driver_cache_dir)])
                print(f"[v540-prep] Extending LBC only ({drv}): {' '.join(cmd)}", flush=True)
                rc = subprocess.run(cmd, cwd=str(repo_root)).returncode
                if rc == 0 and lbc_nc.exists() and is_v540_grid_z10_compatible(lbc_nc):
                    ext_still, new_n, new_h, _ = lbc_needs_extension(lbc_nc, drv, total_hours)
                    if not ext_still:
                        print(
                            f"[v540-prep] Extended {lbc_nc.name} cleanly via {drv.upper()} "
                            f"({new_n} slices, 0..{new_h:.1f}h, v540_grid_z10=1) while reusing {init_nc.name}!",
                            flush=True,
                        )
                        return drv
                print(f"[v540-prep] LBC-only extension with driver={drv} returned rc={rc}; trying fallback if available...", flush=True)
            raise RuntimeError(f"LBC extension failed for all drivers: {drivers_to_try}")

    for drv in drivers_to_try:
        cmd = [
            sys.executable,
            str(repo_root / "prep" / "echo_prep.py"),
            "--domain", domain,
            "--driver", drv,
            "--cycle", cycle_iso,
            "--hours", str(total_hours),
            "--highres-geo",
            "--highres-sst",
            "--out-dir", str(case_dir),
        ]
        if fetch_base_obs:
            cmd.extend([
                "--fetch-obs",
                "--fetch-cloud-obs",
                "--fetch-goes-abi",
                "--fetch-radar",
            ])
        if enable_surface_analysis:
            cmd.append("--surface-analysis")
        else:
            cmd.append("--no-surface-analysis")
        if domain in COMPACT_LBC_DOMAINS:
            cmd.append("--compact-lbc")
        if driver_cache_dir is not None:
            cmd.extend(["--driver-cache-dir", str(driver_cache_dir)])

        print(f"[v53-prep] Running base prep ({drv}): {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd, cwd=str(repo_root)).returncode
        if rc == 0 and init_nc.exists() and lbc_nc.exists():
            try:
                _finalize_fresh_v543_init(
                    init_nc,
                    domain=domain,
                    cycle_utc=cycle_utc,
                    static_geo_dir=repo_root / "prep" / ".static_geo",
                )
            except Exception as exc:
                print(f"[v543-prep] Note: fresh init v5.4.3 finalize skipped ({exc})", flush=True)
            return drv
        print(f"[v53-prep] Base prep with driver={drv} returned rc={rc}; trying fallback if available...", flush=True)

    raise RuntimeError(f"Base echo_prep.py failed for all drivers: {drivers_to_try}")


def build_leg_obs(
    name: str,
    bbox: tuple[float, float, float, float],
    t_start: datetime,
    t_end: datetime,
    out_csv: Path,
    cache_dir: Path,
    *,
    is_init_leg: bool = False,
    enable_w51: bool = True,
    enable_gpsro: bool | None = None,
    enable_atms: bool | None = None,
    enable_goes_tpw: bool = False,
    case_dir: Path | None = None,
) -> int:
    if out_csv.exists() and out_csv.stat().st_size > 10_000:
        raw_txt = out_csv.read_text(encoding="utf-8", errors="ignore")
        if "METAR_" in raw_txt:
            n_lines = max(0, raw_txt.count("\n") - 1)
            print(f"  [{name}] Reusing cached {out_csv.name} ({n_lines:,} rows)", flush=True)
            return n_lines
        print(f"  [{name}] Regenerating incomplete cached {out_csv.name} (missing MADIS METARs)...", flush=True)

    from fetch_obs import (
        fetch_eccc_swob,
        fetch_madis_obs,
        fetch_nexrad_vad_obs,
        fetch_goes_abi_radiance_obs,
        fetch_goes_amv_obs,
        fetch_goes_tpw_obs,
        fetch_gps_ipw_obs,
        fetch_gpsro_obs,
        fetch_microwave_obs,
        write_obs_csv,
    )

    t0 = time.time()
    dur_s = (t_end - t_start).total_seconds()
    center = t_end if is_init_leg else (t_start + timedelta(seconds=0.5 * dur_s))
    half_win_min = 25 if is_init_leg else max(15, int(round(dur_s / 120.0)) + 2)
    cache_madis = cache_dir / "madis"
    cache_goes = cache_dir / "goes"
    cache_madis.mkdir(parents=True, exist_ok=True)
    cache_goes.mkdir(parents=True, exist_ok=True)

    all_rows = []
    seen_sfc: set = set()

    # 1) Paginated ECCC SWOB-ML (Canada)
    try:
        swob_win = 25 if is_init_leg else max(15, int(round(dur_s / 60.0)))
        swob = fetch_eccc_swob(bbox, cycle_utc=t_end, window_min=swob_win)
        dt_shift = (t_end - center).total_seconds()
        for r in swob:
            r["time_s"] = float(r.get("time_s", 0.0)) + dt_shift
        all_rows.extend(swob)
        add_bins(swob, seen_sfc, 0.02)
        print(f"  [{name}] SWOB-ML: {len(swob):,} rows", flush=True)
    except Exception as exc:
        print(f"  [{name}] SWOB-ML skipped ({exc})", flush=True)

    # 2) NOAA MADIS NetCDF:
    #    - WMO-grade research mesonets: T2m/Psfc/Q2m/U10m/V10m at finer 0.08 deg thinning
    #    - Standard mesonets: T2m/Psfc only at 0.15 deg thinning (CWOP/backyard excluded)
    madis_ds = ("metar", "hfmetar", "maritime", "mesonet", "acars", "raob") if is_init_leg else (
        "hfmetar", "metar", "maritime", "mesonet", "acars"
    )
    try:
        m_rows = fetch_madis_obs(
            bbox,
            center,
            datasets=madis_ds,
            window_min=half_win_min,
            mesonet_thin_deg=0.15,
            mesonet_wmo_thin_deg=0.08,
            mesonet_allow_wmo_q2m_wind=True,
            acars_thin_deg=0.35,
            acars_thin_dz_m=600.0,
            exclude_cwop=True,
            include_cloud_obs=True,
            cache_dir=cache_madis,
        )
        target_dt_s = (t_end - center).total_seconds()
        metar_r = dedup_surface_against(
            [r for r in m_rows if r["station_id"].startswith("METAR_")],
            seen_sfc,
            0.02,
            target_time_s=target_dt_s,
        )
        add_bins(metar_r, seen_sfc, 0.02)
        buoy_r = dedup_surface_against(
            [r for r in m_rows if r["station_id"].startswith("BUOY_")],
            seen_sfc,
            0.02,
            target_time_s=target_dt_s,
        )
        add_bins(buoy_r, seen_sfc, 0.02)
        meso_wmo_r = dedup_surface_against(
            [
                r for r in m_rows
                if r["station_id"].startswith("MESO_")
                and r.get("mesonet_tier") == "wmo"
                and r["type"] in ("T2m", "Psfc", "Q2m", "U10m", "V10m")
            ],
            seen_sfc,
            0.02,
            target_time_s=target_dt_s,
        )
        add_bins(meso_wmo_r, seen_sfc, 0.02)
        meso_std_r = dedup_surface_against(
            [
                r for r in m_rows
                if r["station_id"].startswith("MESO_")
                and r.get("mesonet_tier") != "wmo"
                and r["type"] in ("T2m", "Psfc")
            ],
            seen_sfc,
            0.02,
            target_time_s=target_dt_s,
        )
        add_bins(meso_std_r, seen_sfc, 0.02)
        meso_r = meso_wmo_r + meso_std_r
        ua_r = [r for r in m_rows if r["station_id"].startswith(("ACARS_", "RAOB_"))]
        for grp in (metar_r, buoy_r, meso_r, ua_r):
            all_rows.extend(grp)
        print(
            f"  [{name}] MADIS: metar={len(metar_r):,}, buoy={len(buoy_r):,}, "
            f"meso={len(meso_r):,} (wmo={len(meso_wmo_r):,}), acars/raob={len(ua_r):,}",
            flush=True,
        )
    except Exception as exc:
        print(f"  [{name}] MADIS skipped ({exc})", flush=True)

    # 2b) NOAA MADIS GPS-IPW + live AWS S3 GOES-19/18 ABI-L2-TPWF (ObsType::IPW) fallback
    ipw: list[dict] = []
    try:
        ipw = fetch_gps_ipw_obs(bbox, cycle_utc=t_end, window_min=30, cache_dir=cache_madis)
        if ipw:
            dt_shift = (t_end - center).total_seconds()
            for r in ipw:
                r["time_s"] = float(r.get("time_s", 0.0)) + dt_shift
            all_rows.extend(ipw)
        print(f"  [{name}] GPS-IPW: {len(ipw):,} rows", flush=True)
    except Exception as exc:
        print(f"  [{name}] GPS-IPW skipped ({exc})", flush=True)

    if enable_goes_tpw and not ipw:
        try:
            goes_tpw = fetch_goes_tpw_obs(
                bbox, cycle_utc=t_end, thin_deg=0.45, window_min=25, cache_dir=cache_goes
            )
            if goes_tpw:
                dt_shift = (t_end - center).total_seconds()
                for r in goes_tpw:
                    r["time_s"] = float(r.get("time_s", 0.0)) + dt_shift
                all_rows.extend(goes_tpw)
            print(f"  [{name}] GOES E+W Full-Disk TPW (IPW): {len(goes_tpw):,} rows", flush=True)
        except Exception as exc:
            print(f"  [{name}] GOES TPW skipped ({exc})", flush=True)

    # 3) NEXRAD WSR-88D 147-site VAD wind profiles
    try:
        vad = fetch_nexrad_vad_obs(bbox, cycle_utc=t_end, window_min=20, max_sites=160)
        dt_shift = (t_end - center).total_seconds()
        for r in vad:
            r["time_s"] = float(r.get("time_s", 0.0)) + dt_shift
        all_rows.extend(vad)
        print(f"  [{name}] NEXRAD VAD: {len(vad):,} rows", flush=True)
    except Exception as exc:
        print(f"  [{name}] NEXRAD VAD skipped ({exc})", flush=True)

    # 4) GOES-19 East + GOES-18 West Full-Disk ABI & AMVs
    try:
        abi = fetch_goes_abi_radiance_obs(
            bbox, cycle_utc=t_end, thin_deg=0.40, window_min=25, cache_dir=cache_goes
        )
        dt_shift = (t_end - center).total_seconds()
        for r in abi:
            r["time_s"] = float(r.get("time_s", 0.0)) + dt_shift
        all_rows.extend(abi)
        print(f"  [{name}] GOES E+W Full-Disk ABI: {len(abi):,} rows", flush=True)
    except Exception as exc:
        print(f"  [{name}] GOES ABI skipped ({exc})", flush=True)

    try:
        amv = fetch_goes_amv_obs(
            bbox, cycle_utc=t_end, thin_deg=0.60, window_min=45, cache_dir=cache_goes
        )
        dt_shift = (t_end - center).total_seconds()
        for r in amv:
            r["time_s"] = float(r.get("time_s", 0.0)) + dt_shift
        all_rows.extend(amv)
        print(f"  [{name}] GOES E+W Full-Disk AMV: {len(amv):,} rows", flush=True)
    except Exception as exc:
        print(f"  [{name}] GOES AMV skipped ({exc})", flush=True)

    # 5) Wave 5.1 Satellite Sounders (independently toggleable: GPS-RO vs fast AWS S3 ATMS)
    run_gpsro = enable_w51 if enable_gpsro is None else bool(enable_gpsro)
    run_atms = enable_w51 if enable_atms is None else bool(enable_atms)
    if run_gpsro:
        try:
            gpsro_cache = cache_dir / "gpsro"
            sat_obs_dir = (case_dir if case_dir is not None else (cache_dir.parent / "case")) / "raw_grib" / "sat_obs"
            if (
                not (gpsro_cache.is_dir() and any(gpsro_cache.glob("atmPrf_nrt_*.tar.gz")))
                and sat_obs_dir.is_dir()
                and any(sat_obs_dir.glob("atmPrf_nrt_*.tar.gz"))
            ):
                gpsro_cache = sat_obs_dir
            ro = fetch_gpsro_obs(
                bbox,
                cycle_utc=center,
                window_min=max(45, half_win_min),
                cache_dir=gpsro_cache,
                max_files=80,
            )
            all_rows.extend(ro)
            print(f"  [{name}] W5.1 GPS-RO: {len(ro):,} rows", flush=True)
        except Exception as exc:
            print(f"  [{name}] W5.1 GPS-RO skipped ({exc})", flush=True)
    if run_atms:
        try:
            mw = fetch_microwave_obs(
                bbox,
                cycle_utc=center,
                window_min=max(90 if is_init_leg else 45, half_win_min),
                cache_dir=cache_dir / "atms",
                max_files=64,
            )
            all_rows.extend(mw)
            print(f"  [{name}] W5.1 ATMS/GMI MW_TB: {len(mw):,} rows", flush=True)
        except Exception as exc:
            print(f"  [{name}] W5.1 MW_TB skipped ({exc})", flush=True)

    # Re-anchor time_s to end-of-leg (t_end = 0.0 s) and clamp within [-dur_s, 0] for FGAT
    if not is_init_leg and dur_s > 0.0:
        for r in all_rows:
            ts_end = float(r.get("time_s", 0.0)) + (center - t_end).total_seconds()
            r["time_s"] = max(-dur_s, min(0.0, ts_end))
    else:
        for r in all_rows:
            r["time_s"] = 0.0

    write_obs_csv(out_csv, all_rows)
    counts = collections.Counter(r["type"] for r in all_rows)
    print(
        f"  [{name}] Wrote {len(all_rows):,} rows -> {out_csv.name} in {time.time() - t0:.1f}s "
        f"(top: {dict(counts.most_common(6))})",
        flush=True,
    )
    return len(all_rows)


def make_boost_leg_entry(
    h: int,
    obs_csv: Path | str,
    rad_str: str,
    prev_rad: str,
    lh_iau_minutes: float = 60.0,
    lh_iau_radar_waypoints: list[dict] | None = None,
    *,
    duration_min: float | None = None,
    rapid_refresh: bool = False,
) -> dict:
    """Build a single Boost manifest leg entry (100% 60-min moving-storm LH-IAU duty cycle by default)."""
    dur = (0.0 if h == 0 else 60.0) if duration_min is None else float(duration_min)
    moving_lh_iau = bool(dur > 0.0 and prev_rad and rad_str)
    lh_min_eff = min(float(lh_iau_minutes), dur) if moving_lh_iau else 0.0
    entry: dict = {
        "duration_min": dur,
        "obs_csv": str(obs_csv),
        "mrms_goes": rad_str,
        "fused_radar": "",
        "lh_iau_radar": prev_rad if moving_lh_iau else "",
        "lh_iau_radar_end": rad_str if moving_lh_iau else "",
        "lh_iau_minutes": float(lh_min_eff),
        "use_fgat": (dur > 0.0),
    }
    if rapid_refresh:
        entry["rapid_refresh"] = True
    if moving_lh_iau and lh_iau_radar_waypoints:
        valid_wps = [
            {"time_min": float(wp["time_min"]), "path": str(wp["path"])}
            for wp in lh_iau_radar_waypoints
            if isinstance(wp, dict) and wp.get("path")
        ]
        if len(valid_wps) >= 3:
            entry["lh_iau_radar_waypoints"] = valid_wps
    return entry


def is_subhourly_lh_iau_leg(
    h: int,
    boost_hours: int,
    mode: str,
    step_min: int = 15,
    *,
    leg_duration_min: int = 60,
    is_final_hour: bool | None = None,
) -> bool:
    """Return True when Boost leg `h` should fetch sub-hourly MRMS-only LH-IAU waypoints."""
    if h <= 0 or boost_hours <= 0:
        return False
    if step_min <= 0 or step_min >= int(leg_duration_min):
        return False
    mode_norm = str(mode or "off").strip().lower()
    if mode_norm == "all":
        return True
    if mode_norm == "final":
        return bool(is_final_hour) if is_final_hour is not None else (h == boost_hours)
    return False


def build_boost_leg_schedule(
    t0_cycle: datetime,
    boost_hours: int,
    *,
    rapid_refresh_final_hour: bool = False,
) -> list[dict]:
    """Build ordered Boost leg schedule; optionally splits the final hour into two 30-min rapid-refresh legs."""
    n_hrs = max(0, int(boost_hours))
    schedule: list[dict] = [
        {
            "leg_index": 0,
            "t_start": t0_cycle,
            "t_end": t0_cycle,
            "duration_min": 0.0,
            "is_init_leg": True,
            "rapid_refresh": False,
            "is_final_hour": False,
            "tag": t0_cycle.strftime("%H%Mz"),
        }
    ]
    if n_hrs == 0:
        return schedule

    for h in range(1, n_hrs + 1):
        t_hr_start = t0_cycle + timedelta(hours=h - 1)
        t_hr_end = t0_cycle + timedelta(hours=h)
        is_last_hr = (h == n_hrs)
        if rapid_refresh_final_hour and is_last_hr:
            t_mid = t_hr_start + timedelta(minutes=30)
            schedule.append({
                "leg_index": len(schedule),
                "t_start": t_hr_start,
                "t_end": t_mid,
                "duration_min": 30.0,
                "is_init_leg": False,
                "rapid_refresh": True,
                "is_final_hour": True,
                "tag": t_mid.strftime("%H%Mz"),
            })
            schedule.append({
                "leg_index": len(schedule),
                "t_start": t_mid,
                "t_end": t_hr_end,
                "duration_min": 30.0,
                "is_init_leg": False,
                "rapid_refresh": True,
                "is_final_hour": True,
                "tag": t_hr_end.strftime("%H%Mz"),
            })
        else:
            schedule.append({
                "leg_index": len(schedule),
                "t_start": t_hr_start,
                "t_end": t_hr_end,
                "duration_min": 60.0,
                "is_init_leg": False,
                "rapid_refresh": False,
                "is_final_hour": is_last_hr,
                "tag": t_hr_end.strftime("%H%Mz"),
            })
    return schedule


def resolve_ecmwf_ens_cycle_and_leads(
    t0_cycle: datetime,
    boost_hours: int,
    leads_arg: str | None = None,
) -> tuple[datetime, list[int], list[float], int]:
    """Resolve parent 6-hourly ECMWF IFS ENS cycle, parent lead hours, relative time_s, and base_lead_hr."""
    cyc = t0_cycle.astimezone(timezone.utc)
    parent_hh = (cyc.hour // 6) * 6
    parent_cycle = cyc.replace(hour=parent_hh, minute=0, second=0, microsecond=0)
    off_h = int(round((cyc - parent_cycle).total_seconds() / 3600.0))

    if leads_arg is not None and str(leads_arg).strip():
        rel_leads = [int(tok.strip()) for tok in str(leads_arg).split(",") if tok.strip()]
        if not rel_leads:
            raise ValueError(f"Invalid --ecmwf-ens-leads specification: {leads_arg!r}")
    elif int(boost_hours) >= 1:
        end_rel = max(3, ((int(boost_hours) + 2) // 3) * 3)
        rel_leads = [0, end_rel]
    else:
        rel_leads = [0]

    parent_leads = [off_h + h for h in rel_leads]
    time_s = [float(h) * 3600.0 for h in rel_leads]
    return parent_cycle, parent_leads, time_s, off_h


def _read_init_htopo_optional(init_nc: Path) -> np.ndarray | None:
    """Read 2D h_topo from echo_init.nc if available (supports netCDF4 or h5py)."""
    if not init_nc.exists():
        return None
    try:
        import netCDF4 as nc4  # type: ignore
        with nc4.Dataset(str(init_nc), "r") as ds:
            if "h_topo" in ds.variables:
                return np.asarray(ds.variables["h_topo"][:], dtype=np.float64)
    except Exception:
        pass
    try:
        import h5py  # type: ignore
        with h5py.File(str(init_nc), "r") as f:
            if "h_topo" in f:
                return np.asarray(f["h_topo"][:], dtype=np.float64)
    except Exception:
        pass
    return None


def fetch_subhourly_lh_iau_waypoints(
    leg_label: str,
    t_leg_start: datetime,
    prev_rad: str,
    rad_str: str,
    bbox: tuple[float, float, float, float],
    rad_dir: Path,
    raw_rad: Path,
    *,
    levels_km: tuple[float, ...],
    stride: int,
    step_min: int = 15,
    leg_duration_min: int = 60,
    timeout: int = 20,
    min_bytes: int = 50_000,
    max_time_diff_s: float = 360.0,
    fetch_fn: object | None = None,
) -> list[dict] | None:
    """Fetch MRMS-only intermediate LH-IAU waypoints (e.g. :15/:30/:45 or :15 for 30-min legs).

    Preserves exact `time_min` offsets when individual slots fail or are unavailable, and returns
    None if endpoints are missing or zero intermediate slots succeed (caller falls back to 2-file mode).
    """
    dur_min = int(leg_duration_min)
    if not (prev_rad and rad_str) or step_min <= 0 or step_min >= dur_min:
        return None
    if fetch_fn is None:
        from ingest_fused_radar import fetch_mrms_goes_fused_radar
        fetch_fn = fetch_mrms_goes_fused_radar

    waypoints: list[dict] = [{"time_min": 0.0, "path": str(prev_rad)}]
    for offset_min in range(int(step_min), dur_min, int(step_min)):
        t_wp = t_leg_start + timedelta(minutes=offset_min)
        wp_tag = t_wp.strftime("%H%Mz")
        wp_nc = rad_dir / f"mrms_{wp_tag}.nc"
        if wp_nc.exists() and wp_nc.stat().st_size > min_bytes:
            waypoints.append({"time_min": float(offset_min), "path": str(wp_nc)})
            print(f"  [{leg_label}] Reusing cached sub-hourly waypoint {wp_nc.name}", flush=True)
            continue
        try:
            res = fetch_fn(  # type: ignore[operator]
                t_wp,
                bbox,
                wp_nc,
                raw_rad,
                levels_km=levels_km,
                stride=stride,
                timeout=timeout,
                include_goes=False,
                max_time_diff_s=max_time_diff_s,
            )
            if wp_nc.exists() and wp_nc.stat().st_size > min_bytes:
                waypoints.append({"time_min": float(offset_min), "path": str(wp_nc)})
                print(
                    f"  [{leg_label}] 10-lvl MRMS-only (+{offset_min:02d}m) -> {wp_nc.name} ({res})",
                    flush=True,
                )
            else:
                print(
                    f"  [{leg_label}] Sub-hourly MRMS (+{offset_min:02d}m) omitted (missing or <= {min_bytes} B)",
                    flush=True,
                )
        except Exception as exc:
            print(f"  [{leg_label}] Sub-hourly MRMS (+{offset_min:02d}m) skipped ({exc})", flush=True)

    waypoints.append({"time_min": float(dur_min), "path": str(rad_str)})
    return waypoints if len(waypoints) >= 3 else None


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Prepare ECHO v5.3 case + 4-leg 3h FGAT Boost Period")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--domain", default="hrrr_hrdps_2km")
    ap.add_argument("--driver", default="gdps")
    ap.add_argument("--cycle", required=True, help="Start of 3h boost (e.g. 2026-12-05T00:00:00Z)")
    ap.add_argument("--forecast-hours", type=int, default=18, help="Free forecast hours after 3h boost")
    ap.add_argument("--boost-hours", type=int, default=3, help="0 = cold start, 3 = clean 4-leg hourly FGAT boost")
    ap.add_argument(
        "--lh-iau-minutes",
        type=float,
        default=60.0,
        help="Moving-storm LH-IAU active window in minutes on 60-min Boost legs (default: 60.0 = 100%% duty cycle)",
    )
    ap.add_argument(
        "--lh-iau-subhourly-mode",
        choices=("final", "all", "off"),
        default="final",
        help="Sub-hourly MRMS-only LH-IAU waypoint mode: final boost hour ('final'), all moving legs ('all'), or 'off'",
    )
    ap.add_argument(
        "--lh-iau-subhourly-step-min",
        type=int,
        default=15,
        help="Sub-hourly MRMS LH-IAU waypoint interval in minutes (default: 15 -> :15/:30/:45)",
    )
    ap.add_argument(
        "--rapid-refresh-final-hour",
        action="store_true",
        default=False,
        help="Split final boost hour [t_end-60m, t_end] into two 30-min rapid-refresh legs with [0,15,30] min MRMS waypoints",
    )
    ap.add_argument(
        "--ecmwf-ens",
        action="store_true",
        default=False,
        help="Fetch ECMWF IFS ENS (enfo/pf) coarse DualRes-EnVar ensemble into case/echo_ecmwf_ens_coarse.nc",
    )
    ap.add_argument(
        "--ecmwf-ens-members",
        type=int,
        default=24,
        help="Number of ECMWF IFS ENS perturbed members to fetch (default: 24)",
    )
    ap.add_argument(
        "--ecmwf-ens-stride",
        type=int,
        default=10,
        help="Coarse DualRes horizontal stride for ECMWF IFS ENS NetCDF (default: 10 = 20 km on 2 km grid)",
    )
    ap.add_argument(
        "--ecmwf-ens-leads",
        default=None,
        help="Optional comma-separated relative lead hours for ECMWF IFS ENS (e.g. '0,3' or '3'; default auto)",
    )
    ap.add_argument(
        "--ecmwf-ens-res",
        choices=("0p25", "0p1"),
        default="0p25",
        help="ECMWF IFS ENS resolution: '0p25' (default, fast ~0.83 GB/lead) or '0p1' (0.1 deg split pl/sfc with 0p25 fallback)",
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--driver-cache-dir", default=None, help="Optional shared cache directory for global raw driver GRIB2 files")
    ap.add_argument("--no-surface-analysis", action="store_true")
    ap.add_argument(
        "--no-w51",
        action="store_true",
        help="Disable both Wave 5.1 GPS-RO and ATMS microwave sounders (backward-compatible umbrella flag)",
    )
    ap.add_argument(
        "--no-gpsro",
        action="store_true",
        help="Disable COSMIC-2 GPS-RO profiles while keeping fast AWS S3 ATMS enabled",
    )
    ap.add_argument(
        "--no-atms",
        action="store_true",
        help="Disable NOAA-20/21/SNPP ATMS microwave radiance ingestion",
    )
    ap.add_argument(
        "--enable-goes-tpw",
        action="store_true",
        default=False,
        help="Opt-in GOES ABI-L2-TPWF clear-sky IPW retrieval fallback when GPS-IPW is empty (default: off to avoid un-VarBC'd dry bias & double-counting with VarBC ABI WV radiances)",
    )
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root / "prep"))
    from grid import PRESETS, build_grid_coords
    from ingest_fused_radar import fetch_mrms_goes_fused_radar

    out_dir = Path(args.out_dir).resolve()
    case_dir = out_dir / "case"
    obs_dir = out_dir / "obs"
    rad_dir = out_dir / "radar"
    cache_dir = out_dir / "cache"
    for d in (case_dir, obs_dir, rad_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0_cycle = parse_cycle(args.cycle)
    cycle_iso = t0_cycle.strftime("%Y-%m-%dT%H:%M:%SZ")
    total_hours = args.forecast_hours + max(0, args.boost_hours)

    used_driver = run_base_prep(
        repo_root,
        args.domain,
        args.driver,
        cycle_iso,
        t0_cycle,
        total_hours,
        case_dir,
        cache_dir,
        enable_surface_analysis=not args.no_surface_analysis,
        driver_cache_dir=Path(args.driver_cache_dir).resolve() if args.driver_cache_dir else None,
        fetch_base_obs=(args.boost_hours <= 0),
    )

    ecmwf_ens_meta: dict | None = None
    if args.ecmwf_ens:
        ens_nc = case_dir / "echo_ecmwf_ens_coarse.nc"
        ens_cycle, ens_leads, ens_time_s, ens_base_lead = resolve_ecmwf_ens_cycle_and_leads(
            t0_cycle, args.boost_hours, args.ecmwf_ens_leads
        )
        if ens_nc.exists() and ens_nc.stat().st_size > 1_000_000:
            print(f"[v53-prep] Reusing cached ECMWF IFS ENS coarse ensemble -> {ens_nc.name}", flush=True)
            ecmwf_ens_meta = {
                "path": str(ens_nc),
                "n_members": int(args.ecmwf_ens_members),
                "dual_res_stride": int(args.ecmwf_ens_stride),
                "ecmwf_ens_res": str(args.ecmwf_ens_res),
                "lead_hours": ens_leads,
                "time_s": ens_time_s,
                "cycle_utc": ens_cycle.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        else:
            try:
                from fetch_drivers import fetch_and_build_ecmwf_ens_coarse_nc

                t_ens = time.time()
                ht_fine = _read_init_htopo_optional(case_dir / "echo_init.nc")
                ecmwf_ens_meta = fetch_and_build_ecmwf_ens_coarse_nc(
                    ens_cycle,
                    ens_leads,
                    ens_nc,
                    preset=PRESETS[args.domain],
                    domain=args.domain,
                    dual_res_stride=int(args.ecmwf_ens_stride),
                    n_members=int(args.ecmwf_ens_members),
                    ens_res=str(args.ecmwf_ens_res),
                    h_topo_fine=ht_fine,
                    time_s=ens_time_s,
                    base_lead_hr=ens_base_lead,
                )
                print(
                    f"[v53-prep] Built ECMWF IFS ENS ({ecmwf_ens_meta.get('ecmwf_ens_res', args.ecmwf_ens_res)}) "
                    f"coarse DualRes ensemble -> {ens_nc.name} "
                    f"in {time.time() - t_ens:.1f}s (shape={ecmwf_ens_meta['shape']}, "
                    f"stride={ecmwf_ens_meta['dual_res_stride']}, leads={ecmwf_ens_meta['lead_hours']})",
                    flush=True,
                )
            except Exception as exc:
                print(f"[v53-prep] Warning: ECMWF IFS ENS fetch skipped ({exc})", flush=True)

    coords = build_grid_coords(PRESETS[args.domain])
    bbox = (
        float(coords["lat"].min()),
        float(coords["lon"].min()),
        float(coords["lat"].max()),
        float(coords["lon"].max()),
    )

    if args.boost_hours <= 0:
        ens_note = f", ecmwf_ens={ecmwf_ens_meta['path']}" if ecmwf_ens_meta else ""
        print(f"[v53-prep] Cold-start case ready in {case_dir} (driver={used_driver}{ens_note})", flush=True)
        return 0

    # Hourly (or final-hour 30-min rapid-refresh) sub-hourly-FGAT boost
    levels_10 = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 9.0, 11.0)
    raw_rad = cache_dir / "mrms_raw"
    raw_rad.mkdir(parents=True, exist_ok=True)

    schedule = build_boost_leg_schedule(
        t0_cycle,
        args.boost_hours,
        rapid_refresh_final_hour=bool(args.rapid_refresh_final_hour),
    )

    legs = []
    rad_paths: list[str] = []
    for leg_spec in schedule:
        leg_idx = int(leg_spec["leg_index"])
        t_leg_start: datetime = leg_spec["t_start"]
        t_leg_end: datetime = leg_spec["t_end"]
        dur_min = float(leg_spec["duration_min"])
        is_init = bool(leg_spec["is_init_leg"])
        is_rr = bool(leg_spec["rapid_refresh"])
        is_final_hr = bool(leg_spec["is_final_hour"])
        tag = str(leg_spec["tag"])
        obs_csv = obs_dir / f"obs_hr_{tag}.csv"
        rad_nc = rad_dir / f"mrms_{tag}.nc"

        enable_gpsro = (not args.no_w51) and (not args.no_gpsro)
        enable_atms = (not args.no_w51) and (not args.no_atms)
        build_leg_obs(
            f"leg{leg_idx}_{tag}",
            bbox,
            t_leg_start,
            t_leg_end,
            obs_csv,
            cache_dir,
            is_init_leg=is_init,
            enable_w51=not args.no_w51,
            enable_gpsro=enable_gpsro,
            enable_atms=enable_atms,
            enable_goes_tpw=bool(args.enable_goes_tpw),
            case_dir=case_dir,
        )

        rad_str = ""
        stride = 2 if args.domain == "hrrr_hrdps_2km" else 1
        if rad_nc.exists() and rad_nc.stat().st_size > 200_000:
            rad_str = str(rad_nc)
            print(f"  [leg{leg_idx}_{tag}] Reusing cached {rad_nc.name}", flush=True)
        else:
            try:
                res = fetch_mrms_goes_fused_radar(
                    t_leg_end, bbox, rad_nc, raw_rad, levels_km=levels_10, stride=stride, timeout=20
                )
                if rad_nc.exists() and rad_nc.stat().st_size > 200_000:
                    rad_str = str(rad_nc)
                    print(f"  [leg{leg_idx}_{tag}] 10-lvl MRMS+GOES -> {rad_nc.name} ({res})", flush=True)
            except Exception as exc:
                print(f"  [leg{leg_idx}_{tag}] MRMS radar skipped ({exc})", flush=True)
        rad_paths.append(rad_str)

        prev_rad = rad_paths[leg_idx - 1] if leg_idx > 0 else ""
        lh_waypoints: list[dict] | None = None
        if (
            prev_rad
            and rad_str
            and dur_min > 0.0
            and float(args.lh_iau_minutes) > 0.0
            and is_subhourly_lh_iau_leg(
                leg_idx,
                args.boost_hours,
                args.lh_iau_subhourly_mode,
                args.lh_iau_subhourly_step_min,
                leg_duration_min=int(round(dur_min)),
                is_final_hour=is_final_hr,
            )
        ):
            lh_waypoints = fetch_subhourly_lh_iau_waypoints(
                f"leg{leg_idx}_{tag}",
                t_leg_start,
                prev_rad,
                rad_str,
                bbox,
                rad_dir,
                raw_rad,
                levels_km=levels_10,
                stride=stride,
                step_min=int(args.lh_iau_subhourly_step_min),
                leg_duration_min=int(round(dur_min)),
                timeout=20,
                min_bytes=50_000,
                max_time_diff_s=360.0,
                fetch_fn=fetch_mrms_goes_fused_radar,
            )
        legs.append(
            make_boost_leg_entry(
                leg_idx,
                obs_csv,
                rad_str,
                prev_rad,
                lh_iau_minutes=float(args.lh_iau_minutes),
                lh_iau_radar_waypoints=lh_waypoints,
                duration_min=dur_min,
                rapid_refresh=is_rr,
            )
        )

    manifest = {
        "description": (
            f"ECHO v5.3 {used_driver.upper()} {args.boost_hours}h Clean Hourly Sub-Hourly-FGAT Boost "
            f"({t0_cycle.strftime('%Y-%m-%d %HZ')} -> {(t0_cycle + timedelta(hours=args.boost_hours)).strftime('%HZ')})"
        ),
        "domain": args.domain,
        "driver": used_driver,
        "boost_start_utc": cycle_iso,
        "free_forecast_start_utc": (t0_cycle + timedelta(hours=args.boost_hours)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lh_iau_subhourly_mode": args.lh_iau_subhourly_mode,
        "lh_iau_subhourly_step_min": int(args.lh_iau_subhourly_step_min),
        "legs": legs,
    }
    if args.rapid_refresh_final_hour:
        manifest["rapid_refresh_final_hour"] = True
    if ecmwf_ens_meta is not None:
        manifest["ecmwf_ens_nc"] = ecmwf_ens_meta["path"]
        manifest["ecmwf_ens_members"] = ecmwf_ens_meta["n_members"]
        manifest["ecmwf_ens_stride"] = ecmwf_ens_meta["dual_res_stride"]
        manifest["ecmwf_ens_res"] = ecmwf_ens_meta.get("ecmwf_ens_res", str(args.ecmwf_ens_res))
        manifest["ecmwf_ens_leads"] = ecmwf_ens_meta["lead_hours"]
        manifest["ecmwf_ens_time_s"] = ecmwf_ens_meta["time_s"]
    manifest_path = out_dir / "boost_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[v53-prep] Wrote {len(legs)}-leg manifest -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
