#!/usr/bin/env python3
"""Turnkey ECHO v5.3 Case & 4-Leg Sub-Hourly-FGAT Boost Prep for Google Colab / Standalone GPU.

Prepares:
  1) Base case via prep/echo_prep.py (pure ECCC GDPS with graceful GFS fallback if past 30-day
     Datamart retention, high-res IMS/SNODAS/SMAP/GLSEA surface analysis, high-res geo,
     compact LBCs on continental domains).
  2) Clean 4-leg hourly sub-hourly-FGAT Boost observations (00Z, 01Z, 02Z, 03Z relative to cycle)
     combining paginated ECCC SWOB-ML, NOAA MADIS (with HRRR/GSI mesonet T2m/Psfc-only QC),
     147 US WSR-88D NEXRAD VAD sites, GOES-19 East + GOES-18 West Full-Disk ABI & AMVs, and
     GPS-RO + ATMS/GMI microwave sounders.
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


if __package__:
    from .boost_init_repairs import (  # noqa: E402, F401
        heal_v532_snow_init,
        upgrade_v534_coastal_land_mask,
        repair_v535_binary_coastal_land_mask,
        repair_v536_ims_snow_margin,
        repair_v537_cached_init,
        invert_v537_qsoil_calibration,
        repair_v538_cached_init,
        repair_v539_cached_init,
        invert_v540_qsoil_calibration,
        repair_v541_cached_init,
        invert_v541_qsoil_calibration,
        invert_v542_qsoil_calibration,
        repair_v542_cached_init,
        _finalize_fresh_v542_init,
        repair_v543_cached_init,
        _finalize_fresh_v543_init,
    )
else:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from boost_init_repairs import (  # noqa: E402, F401
        heal_v532_snow_init,
        upgrade_v534_coastal_land_mask,
        repair_v535_binary_coastal_land_mask,
        repair_v536_ims_snow_margin,
        repair_v537_cached_init,
        invert_v537_qsoil_calibration,
        repair_v538_cached_init,
        repair_v539_cached_init,
        invert_v540_qsoil_calibration,
        repair_v541_cached_init,
        invert_v541_qsoil_calibration,
        invert_v542_qsoil_calibration,
        repair_v542_cached_init,
        _finalize_fresh_v542_init,
        repair_v543_cached_init,
        _finalize_fresh_v543_init,
    )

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
    """Upgrade a reused older echo_init.nc (e.g. from Drive archive) with static geo, high-res surface analysis, and sub-snow repair."""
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

    # 1b) Legacy binary coastal land_mask repair — skip on oversample=4 inits!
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

    # 2) Heal crushed sub-snow t_soil[0]/t_snow0/t_snow1 before surface stamping (or on already-stamped files)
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

    # 3) Apply IMS/SNODAS/SMAP/GLSEA surface analysis onto reused init if not yet stamped
    if enable_surface_analysis and "snow_cover" not in existing:
        try:
            import netCDF4 as nc4
            import numpy as np
            from grid import PRESETS, build_grid_coords
            from fetch_surface_analysis import apply_highres_surface_analysis

            print(f"[v53-prep] Applying IMS/SNODAS/SMAP/GLSEA surface analysis onto reused {init_nc.name}...", flush=True)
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
                # Restore ISBA -> USDA soil-moisture porosity translation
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
            print(f"[v53-prep] Surface analysis stamped cleanly onto {init_nc.name}! ({summary})", flush=True)
        except Exception as exc:
            print(f"[v53-prep] Note: surface analysis upgrade on reused init skipped ({exc})", flush=True)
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

    # 4) Unified cached-init repair (inland-lake warm-SST heal + ISBA->USDA q_soil + urban forest clamp)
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

    # 5) Unified cached-init repair (seasonal_greenness + sigma_h + z0_land + deep lakes + h_ice)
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

    # 6) Unified cached-init repair (restore ISBA->USDA onto v538_init_repaired==1 inits)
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

    # 7) Fast (<20 s) in-place cached-init repair (supersedes earlier init repair cleanly!)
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

    # 8) Fast (<20 s) in-place cached-init repair (urban/soil_avail, winter z0, snow cover, IMS trim)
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

    # 5) Satellite Sounders (independently toggleable: GPS-RO vs fast AWS S3 ATMS)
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
            print(f"  [{name}] GPS-RO: {len(ro):,} rows", flush=True)
        except Exception as exc:
            print(f"  [{name}] GPS-RO skipped ({exc})", flush=True)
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
            print(f"  [{name}] ATMS/GMI MW_TB: {len(mw):,} rows", flush=True)
        except Exception as exc:
            print(f"  [{name}] MW_TB skipped ({exc})", flush=True)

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
        help="Disable both GPS-RO and ATMS microwave sounders (backward-compatible umbrella flag)",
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
