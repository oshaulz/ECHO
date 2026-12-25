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


def parse_cycle(s: str) -> datetime:
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def dedup_surface_against(new_rows, existing_bins, bin_deg=0.02):
    out = []
    for r in new_rows:
        tp = r["type"]
        if tp in ("T2m", "Q2m", "U10m", "V10m", "Psfc"):
            bk = (int(round(r["lat"] / bin_deg)), int(round(r["lon"] / bin_deg)), tp)
            if bk in existing_bins:
                continue
        out.append(r)
    return out


def add_bins(rows, bins, bin_deg=0.02):
    for r in rows:
        tp = r["type"]
        if tp in ("T2m", "Q2m", "U10m", "V10m", "Psfc"):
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
    min_cadence = 3 if driver in ("gdps", "geps") else 1
    step_h = max(min_cadence, int(lbc_step))
    req_leads = list(range(0, max(0, int(total_hours)) + 1, step_h))
    if req_leads[-1] < int(total_hours):
        req_leads.append(req_leads[-1] + step_h)
    req_min_times = len(req_leads)
    # Must cover at least total_hours AND have at least the cadence slice count (or hourly >= total_hours+1)
    sufficient = (n_times >= req_min_times) and (max_h + 1.0e-6 >= float(total_hours))
    return (not sufficient), n_times, max_h, req_min_times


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

    # 1) Stamp v5 static geo (gvf, forest_frac, urban_frac, lake_depth, soil_type) if missing
    needed_v5 = {"gvf", "forest_frac", "urban_frac", "lake_depth", "soil_type"}
    if not needed_v5.issubset(existing):
        print(f"[v53-prep] Stamping v5 static geo onto reused {init_nc.name}...", flush=True)
        subprocess.run(
            [sys.executable, str(repo_root / "prep" / "echo_prep.py"), "--stamp-static-v5", str(init_nc)],
            cwd=str(repo_root),
            check=False,
        )

    # 1b) Upgrade cached echo_init.nc to v5.3.4 4x4 supersampled fractional coastal land_mask (<2 s, ZERO GDPS re-download!)
    if not has_v534_coast:
        try:
            t_c0 = time.time()
            coast_info = upgrade_v534_coastal_land_mask(
                init_nc, cache_dir=repo_root / "prep" / ".static_geo"
            )
            print(
                f"[v53-prep] v5.3.4 4x4 coastal land_mask upgrade on {init_nc.name} in {time.time() - t_c0:.2f}s: "
                f"fractional={coast_info['fractional_cells']:,}, "
                f"newly_coastal_filled={coast_info['newly_coastal_cells']:,} cells (v534_coastal_mask=1)",
                flush=True,
            )
        except Exception as exc:
            print(f"[v53-prep] Note: v5.3.4 coastal land_mask upgrade skipped ({exc})", flush=True)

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
                if "lake_depth" in ds.variables:
                    fields["lake_depth"] = np.asarray(ds.variables["lake_depth"][:], dtype=np.float32)

                summary = apply_highres_surface_analysis(
                    fields, lat, lon, cycle_utc, raw_dir=sfc_cache, allow_remote=True
                )
                fields.pop("_smap_valid_mask", None)
                for vname in ("snow_swe", "t_skin", "t_soil", "sst", "ice_frac", "q_soil"):
                    if vname in fields and vname in ds.variables:
                        ds.variables[vname][:] = np.asarray(fields[vname], dtype=np.float32)
                for opt2d in ("snow_depth", "snow_cover", "t_snow0", "t_snow1", "t_lake_ml", "h_ice"):
                    if opt2d in fields:
                        if opt2d not in ds.variables:
                            ds.createVariable(opt2d, "f4", ("y", "x"), zlib=True, complevel=1)
                        ds.variables[opt2d][:] = np.asarray(fields[opt2d], dtype=np.float32)
                ds.v532_snow_init = np.int32(1)
            print(f"[v53-prep] W5.3 surface analysis stamped cleanly onto {init_nc.name}! ({summary})", flush=True)
        except Exception as exc:
            print(f"[v53-prep] Note: W5.3 upgrade on reused init skipped ({exc})", flush=True)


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
) -> str:
    init_nc = case_dir / "echo_init.nc"
    lbc_nc = case_dir / "echo_lbc.nc"
    drivers_to_try = [driver]
    if driver == "gdps":
        drivers_to_try.append("gfs")

    if init_nc.exists() and init_nc.stat().st_size > 1_000_000:
        ensure_v53_init_upgraded(repo_root, init_nc, domain, cycle_utc, cache_dir, enable_surface_analysis)
        needs_ext, cur_n, cur_h, req_n = lbc_needs_extension(lbc_nc, driver, total_hours)
        if not needs_ext and lbc_nc.exists() and lbc_nc.stat().st_size > 1_000_000:
            print(
                f"[v53-prep] Reusing existing {init_nc.name} & {lbc_nc.name} in {case_dir} "
                f"(LBC covers {cur_h:.1f}h / {cur_n} slices >= {total_hours}h)",
                flush=True,
            )
            return driver

        print(
            f"[v53-prep] Reusing existing {init_nc.name} (ZERO init re-download!); "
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
            if domain == "hrrr_hrdps_2km":
                cmd.append("--compact-lbc")
            print(f"[v53-prep] Extending LBC only ({drv}): {' '.join(cmd)}", flush=True)
            rc = subprocess.run(cmd, cwd=str(repo_root)).returncode
            if rc == 0 and lbc_nc.exists():
                ext_still, new_n, new_h, _ = lbc_needs_extension(lbc_nc, drv, total_hours)
                if not ext_still:
                    print(
                        f"[v53-prep] Extended {lbc_nc.name} cleanly via {drv.upper()} "
                        f"({new_n} slices, 0..{new_h:.1f}h) while reusing {init_nc.name}!",
                        flush=True,
                    )
                    return drv
            print(f"[v53-prep] LBC-only extension with driver={drv} returned rc={rc}; trying fallback if available...", flush=True)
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
            "--fetch-obs",
            "--fetch-cloud-obs",
            "--fetch-goes-abi",
            "--fetch-radar",
            "--out-dir", str(case_dir),
        ]
        if enable_surface_analysis:
            cmd.append("--surface-analysis")
        else:
            cmd.append("--no-surface-analysis")
        if domain == "hrrr_hrdps_2km":
            cmd.append("--compact-lbc")

        print(f"[v53-prep] Running base prep ({drv}): {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd, cwd=str(repo_root)).returncode
        if rc == 0 and init_nc.exists() and lbc_nc.exists():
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

    # 2) NOAA MADIS NetCDF (HRRR/GSI mesonet QC: T2m/Psfc only, exclude non-10m wind & noisy Q2m)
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
            acars_thin_deg=0.35,
            acars_thin_dz_m=600.0,
            exclude_cwop=True,
            include_cloud_obs=True,
            cache_dir=cache_madis,
        )
        metar_r = dedup_surface_against([r for r in m_rows if r["station_id"].startswith("METAR_")], seen_sfc, 0.02)
        add_bins(metar_r, seen_sfc, 0.02)
        buoy_r = [r for r in m_rows if r["station_id"].startswith("BUOY_")]
        meso_r = dedup_surface_against(
            [r for r in m_rows if r["station_id"].startswith("MESO_") and r["type"] in ("T2m", "Psfc")],
            seen_sfc,
            0.02,
        )
        add_bins(meso_r, seen_sfc, 0.02)
        ua_r = [r for r in m_rows if r["station_id"].startswith(("ACARS_", "RAOB_"))]
        for grp in (metar_r, buoy_r, meso_r, ua_r):
            all_rows.extend(grp)
        print(
            f"  [{name}] MADIS: metar={len(metar_r):,}, buoy={len(buoy_r):,}, "
            f"meso={len(meso_r):,}, acars/raob={len(ua_r):,}",
            flush=True,
        )
    except Exception as exc:
        print(f"  [{name}] MADIS skipped ({exc})", flush=True)

    # 2b) NOAA GPS-IPW (ground-based GNSS precipitable water)
    try:
        ipw = fetch_gps_ipw_obs(bbox, cycle_utc=t_end, window_min=30)
        if ipw:
            dt_shift = (t_end - center).total_seconds()
            for r in ipw:
                r["time_s"] = float(r.get("time_s", 0.0)) + dt_shift
            all_rows.extend(ipw)
            print(f"  [{name}] GPS-IPW: {len(ipw):,} rows", flush=True)
    except Exception:
        pass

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

    # 5) Wave 5.1 Satellite Sounders: COSMIC-2 GPS-RO + NOAA-20/21/SNPP ATMS Microwave
    if enable_w51:
        try:
            ro = fetch_gpsro_obs(
                bbox,
                cycle_utc=center,
                window_min=max(45, half_win_min),
                cache_dir=cache_dir / "gpsro",
                max_files=80,
            )
            all_rows.extend(ro)
            print(f"  [{name}] W5.1 GPS-RO: {len(ro):,} rows", flush=True)
        except Exception as exc:
            print(f"  [{name}] W5.1 GPS-RO skipped ({exc})", flush=True)
        try:
            mw = fetch_microwave_obs(
                bbox,
                cycle_utc=center,
                window_min=max(45, half_win_min),
                cache_dir=cache_dir / "atms",
                max_files=32,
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare ECHO v5.3 case + 4-leg 3h FGAT Boost Period")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--domain", default="hrrr_hrdps_2km")
    ap.add_argument("--driver", default="gdps")
    ap.add_argument("--cycle", required=True, help="Start of 3h boost (e.g. 2026-12-05T00:00:00Z)")
    ap.add_argument("--forecast-hours", type=int, default=18, help="Free forecast hours after 3h boost")
    ap.add_argument("--boost-hours", type=int, default=3, help="0 = cold start, 3 = clean 4-leg hourly FGAT boost")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-surface-analysis", action="store_true")
    ap.add_argument("--no-w51", action="store_true")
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
    )

    coords = build_grid_coords(PRESETS[args.domain])
    bbox = (
        float(coords["lat"].min()),
        float(coords["lon"].min()),
        float(coords["lat"].max()),
        float(coords["lon"].max()),
    )

    if args.boost_hours <= 0:
        print(f"[v53-prep] Cold-start case ready in {case_dir} (driver={used_driver})", flush=True)
        return 0

    # Clean 4-leg hourly sub-hourly-FGAT boost (00Z, 01Z, 02Z, 03Z; 25% LH-IAU duty cycle)
    levels_10 = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 9.0, 11.0)
    raw_rad = cache_dir / "mrms_raw"
    raw_rad.mkdir(parents=True, exist_ok=True)

    legs = []
    rad_paths: list[str] = []
    for h in range(args.boost_hours + 1):
        t_leg_end = t0_cycle + timedelta(hours=h)
        t_leg_start = t0_cycle if h == 0 else (t_leg_end - timedelta(hours=1))
        tag = t_leg_end.strftime("%H%Mz")
        obs_csv = obs_dir / f"obs_hr_{tag}.csv"
        rad_nc = rad_dir / f"mrms_{tag}.nc"

        build_leg_obs(
            f"leg{h}_{tag}",
            bbox,
            t_leg_start,
            t_leg_end,
            obs_csv,
            cache_dir,
            is_init_leg=(h == 0),
            enable_w51=not args.no_w51,
        )

        rad_str = ""
        if rad_nc.exists() and rad_nc.stat().st_size > 200_000:
            rad_str = str(rad_nc)
            print(f"  [leg{h}_{tag}] Reusing cached {rad_nc.name}", flush=True)
        else:
            try:
                stride = 2 if args.domain == "hrrr_hrdps_2km" else 1
                res = fetch_mrms_goes_fused_radar(
                    t_leg_end, bbox, rad_nc, raw_rad, levels_km=levels_10, stride=stride, timeout=20
                )
                if rad_nc.exists() and rad_nc.stat().st_size > 200_000:
                    rad_str = str(rad_nc)
                    print(f"  [leg{h}_{tag}] 10-lvl MRMS+GOES -> {rad_nc.name} ({res})", flush=True)
            except Exception as exc:
                print(f"  [leg{h}_{tag}] MRMS radar skipped ({exc})", flush=True)
        rad_paths.append(rad_str)

        prev_rad = rad_paths[h - 1] if h > 0 else ""
        legs.append({
            "duration_min": 0.0 if h == 0 else 60.0,
            "obs_csv": str(obs_csv),
            "mrms_goes": rad_str,
            "fused_radar": "",
            "lh_iau_radar": prev_rad if (h > 0 and prev_rad and rad_str) else "",
            "lh_iau_radar_end": rad_str if (h > 0 and prev_rad and rad_str) else "",
            "lh_iau_minutes": 15.0 if (h > 0 and prev_rad and rad_str) else 0.0,
            "use_fgat": (h > 0),
        })

    manifest = {
        "description": (
            f"ECHO v5.3 {used_driver.upper()} {args.boost_hours}h Clean Hourly Sub-Hourly-FGAT Boost "
            f"({t0_cycle.strftime('%Y-%m-%d %HZ')} -> {(t0_cycle + timedelta(hours=args.boost_hours)).strftime('%HZ')})"
        ),
        "domain": args.domain,
        "driver": used_driver,
        "boost_start_utc": cycle_iso,
        "free_forecast_start_utc": (t0_cycle + timedelta(hours=args.boost_hours)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "legs": legs,
    }
    manifest_path = out_dir / "boost_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[v53-prep] Wrote {len(legs)}-leg manifest -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
