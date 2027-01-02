#!/usr/bin/env python3
"""Head-to-head blind verification & dashboard plotter for ECHO v5.3 vs Operational NOAA HRRR.

Downloads operational NOAA HRRR (AWS noaa-hrrr-bdp-pds), NOAA MRMS REFC & QPE (AWS noaa-mrms-pds),
and blind surface stations (METAR/ASOS/SWOB/buoys) on the fly, computes domain-wide head-to-head
scorecards (Radar FSS/FBI, QPF 1/5/10 mm, Blind Surface T2m with land_snow/land_nosnow/water split,
Q2m, U10m/V10m/WSPD10m, and storm hazards), writes JSON, and saves a 6-panel PNG dashboard.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import gzip
import json
import math
import os
from pathlib import Path
import sys
from typing import Any
import urllib.request

import numpy as np

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"


def parse_utc(s: str) -> datetime:
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def download_file(url: str, dst: Path, timeout: int = 30) -> bool:
    if dst.exists() and dst.stat().st_size > 1024:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ECHO-v53-Verify/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
                f.write(resp.read())
            if tmp.stat().st_size > 1024:
                tmp.replace(dst)
                return True
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    return False


def fetch_mrms_field(dt_utc: datetime, product: str, cache_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    import eccodes
    import xml.etree.ElementTree as ET

    ymd = dt_utc.strftime("%Y%m%d")
    hms = dt_utc.strftime("%H%M%S")
    hh = dt_utc.strftime("%H")
    # Try exact :00:00 first (QPE is always exact :00:00), then list S3 hour prefix for nearest REFC (:00:34..:01:59)
    gz_path = None
    exact_fn = f"MRMS_{product}_{ymd}-{hms}.grib2.gz"
    exact_url = f"https://noaa-mrms-pds.s3.amazonaws.com/CONUS/{product}/{ymd}/{exact_fn}"
    exact_dst = cache_dir / "mrms" / exact_fn
    if download_file(exact_url, exact_dst, timeout=25):
        gz_path = exact_dst
    else:
        try:
            pref = f"CONUS/{product}/{ymd}/MRMS_{product}_{ymd}-{hh}"
            list_url = f"https://noaa-mrms-pds.s3.amazonaws.com/?list-type=2&prefix={pref}&max-keys=12"
            req = urllib.request.Request(list_url, headers={"User-Agent": "ECHO-v53-Verify/1.0"})
            xml_bytes = urllib.request.urlopen(req, timeout=15).read()
            root = ET.fromstring(xml_bytes)
            ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
            keys = [e.text for e in root.findall(".//s:Contents/s:Key", ns) if e.text and e.text.endswith(".grib2.gz")]
            if keys:
                key = keys[0]
                fn = Path(key).name
                url = f"https://noaa-mrms-pds.s3.amazonaws.com/{key.lstrip('/')}"
                dst = cache_dir / "mrms" / fn
                if download_file(url, dst, timeout=25):
                    gz_path = dst
        except Exception:
            pass
    if gz_path is None:
        return None
    grib_path = gz_path.with_suffix("")
    if not grib_path.exists():
        with gzip.open(gz_path, "rb") as fin, open(grib_path, "wb") as fout:
            fout.write(fin.read())
    with open(grib_path, "rb") as f:
        gid = eccodes.codes_grib_new_from_file(f)
        if gid is None:
            return None
        try:
            ni = int(eccodes.codes_get(gid, "Ni"))
            nj = int(eccodes.codes_get(gid, "Nj"))
            la1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lo1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            la2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
            lo2 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
            vals = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
        finally:
            eccodes.codes_release(gid)
    if lo1 > 180.0:
        lo1 -= 360.0
    if lo2 > 180.0:
        lo2 -= 360.0
    lats = np.linspace(la1, la2, nj, dtype=np.float32)
    lons = np.linspace(lo1, lo2, ni, dtype=np.float32)
    # P9-VER1: Keep MRMS -99.0 dBZ radar-confirmed clear air valid; mask only < -900 (no coverage).
    vals = np.where((vals < -900.0) | ~np.isfinite(vals), np.nan, vals)
    return lats, lons, vals


def _download_idx_subset(
    base_url: str,
    dst: Path,
    lead_h: int,
    *,
    full_dst: Path | None = None,
    label: str = "HRRR",
    timeout: int = 30,
) -> Path | None:
    """Download the 8 needed surface GRIB2 fields via .idx HTTP Range requests (~8 MB vs 157+ MB)."""
    if dst.exists() and dst.stat().st_size > 10_000:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(base_url + ".idx", headers={"User-Agent": "ECHO-v53-Verify/1.0"})
        idx_txt = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="ignore")
        entries: list[tuple[int, str]] = []
        for ln in idx_txt.splitlines():
            parts = ln.split(":")
            if len(parts) >= 6 and parts[1].isdigit():
                entries.append((int(parts[1]), ln))
        if not entries:
            raise RuntimeError("Empty .idx")
        want_patterns = (
            ":REFC:entire atmosphere",
            ":TMP:2 m above ground:",
            ":SPFH:2 m above ground:",
            ":UGRD:10 m above ground:",
            ":VGRD:10 m above ground:",
            f":APCP:surface:0-{lead_h} hour acc",
            ":CAPE:surface:",
            ":GUST:surface:",
        )
        chunks = bytearray()
        for i, (start_b, ln) in enumerate(entries):
            if any(pat in ln for pat in want_patterns):
                end_b = entries[i + 1][0] - 1 if (i + 1) < len(entries) else ""
                r_req = urllib.request.Request(
                    base_url,
                    headers={
                        "User-Agent": "ECHO-v53-Verify/1.0",
                        "Range": f"bytes={start_b}-{end_b}",
                    },
                )
                with urllib.request.urlopen(r_req, timeout=timeout) as resp:
                    chunks.extend(resp.read())
        if len(chunks) > 10_000:
            tmp = dst.with_suffix(".sub.part")
            tmp.write_bytes(bytes(chunks))
            tmp.replace(dst)
            return dst
    except Exception as exc:
        print(f"[v53-score] Note: {label} .idx range fetch fallback for {dst.name} ({exc})", flush=True)

    if full_dst is not None and download_file(base_url, full_dst, timeout=90):
        return full_dst
    return None


def download_hrrr_subset(init_utc: datetime, lead_h: int, cache_dir: Path, timeout: int = 30) -> Path | None:
    """Download only the 8 needed HRRR surface fields via .idx HTTP Range requests (~8 MB vs 157 MB!)."""
    ymd = init_utc.strftime("%Y%m%d")
    hh = init_utc.strftime("%H")
    fn = f"hrrr.t{hh}z.wrfsfcf{lead_h:02d}.grib2"
    base_url = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{ymd}/conus/{fn}"
    dst = cache_dir / "hrrr" / f"{ymd}_{fn}.sub"
    full_dst = cache_dir / "hrrr" / f"{ymd}_{fn}"
    return _download_idx_subset(base_url, dst, lead_h, full_dst=full_dst, label="HRRR", timeout=timeout)


def download_rrfs_subset(init_utc: datetime, lead_h: int, cache_dir: Path, timeout: int = 30) -> Path | None:
    """Download the 8 needed operational NOAA RRFS 3 km CONUS surface fields via .idx Range requests."""
    ymd = init_utc.strftime("%Y%m%d")
    hh = init_utc.strftime("%H")
    fn = f"rrfs.t{hh}z.2dfld.3km.f{lead_h:03d}.conus.grib2"
    base_url = f"https://noaa-rrfs-ops-pds.s3.amazonaws.com/rrfs.{ymd}/{hh}/{fn}"
    dst = cache_dir / "rrfs" / f"{ymd}_{fn}.sub"
    # Skip full 300+ MB fallback for RRFS: if .idx isn't present, RRFS isn't available for this date/lead.
    return _download_idx_subset(base_url, dst, lead_h, full_dst=None, label="RRFS", timeout=timeout)


def _read_grib2_sfc_vars(dst: Path) -> dict[str, np.ndarray] | None:
    import eccodes

    out: dict[str, np.ndarray] = {}
    uv_grid_rel = False
    with open(dst, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                sn = eccodes.codes_get(gid, "shortName")
                tol = eccodes.codes_get(gid, "typeOfLevel")
                lvl = int(eccodes.codes_get(gid, "level"))
                step_type = eccodes.codes_get(gid, "stepType")
                ni = int(eccodes.codes_get(gid, "Ni"))
                nj = int(eccodes.codes_get(gid, "Nj"))
                if "lat" not in out:
                    out["lat"] = eccodes.codes_get_array(gid, "latitudes").reshape(nj, ni).astype(np.float32)
                    lo = eccodes.codes_get_array(gid, "longitudes").reshape(nj, ni).astype(np.float32)
                    out["lon"] = np.where(lo > 180.0, lo - 360.0, lo)
                is_refc = (
                    sn in ("refc", "maxref")
                    or (sn == "unknown" and "atmosphere" in str(tol).lower())
                )
                if not is_refc:
                    try:
                        if (
                            int(eccodes.codes_get(gid, "discipline")) == 0
                            and int(eccodes.codes_get(gid, "parameterCategory")) == 16
                            and int(eccodes.codes_get(gid, "parameterNumber")) in (5, 196)
                        ):
                            is_refc = True
                    except Exception:
                        pass
                if is_refc:
                    out["refc"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                elif sn == "2t" and tol == "heightAboveGround" and lvl == 2:
                    out["t2m"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                elif sn == "2sh" and tol == "heightAboveGround" and lvl == 2:
                    out["q2m"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32) * 1000.0
                elif sn == "10u" and tol == "heightAboveGround" and lvl == 10:
                    out["u10m"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                    try:
                        if int(eccodes.codes_get(gid, "uvRelativeToGrid")) == 1:
                            uv_grid_rel = True
                    except Exception:
                        pass
                elif sn == "10v" and tol == "heightAboveGround" and lvl == 10:
                    out["v10m"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                    try:
                        if int(eccodes.codes_get(gid, "uvRelativeToGrid")) == 1:
                            uv_grid_rel = True
                    except Exception:
                        pass
                elif sn == "tp" and step_type == "accum":
                    sr = str(eccodes.codes_get(gid, "stepRange"))
                    if sr.startswith("0-") or "tp" not in out:
                        out["tp"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                elif sn == "cape" and tol == "surface":
                    out["cape"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                elif sn == "gust" and tol == "surface":
                    out["gust"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
            except Exception:
                pass
            finally:
                eccodes.codes_release(gid)
    # P3-VER1: Rotate HRRR/RRFS grid-relative 10u/10v to Earth-relative (u_E, v_N) before scoring
    # against Earth-relative MADIS/SWOB obs!
    if uv_grid_rel and "u10m" in out and "v10m" in out and "lat" in out and "lon" in out:
        prep_dir = str(Path(__file__).resolve().parent.parent / "prep")
        if prep_dir not in sys.path:
            sys.path.insert(0, prep_dir)
        from fetch_drivers import rotate_grid_winds_to_earth
        u_e, v_n = rotate_grid_winds_to_earth(
            out["u10m"].astype(np.float64),
            out["v10m"].astype(np.float64),
            out["lat"].astype(np.float64),
            out["lon"].astype(np.float64),
        )
        out["u10m"] = u_e.astype(np.float32)
        out["v10m"] = v_n.astype(np.float32)
    return out if "lat" in out else None


def read_hrrr_vars(init_utc: datetime, lead_h: int, cache_dir: Path) -> dict[str, np.ndarray] | None:
    dst = download_hrrr_subset(init_utc, lead_h, cache_dir)
    return _read_grib2_sfc_vars(dst) if dst is not None else None


def read_rrfs_vars(init_utc: datetime, lead_h: int, cache_dir: Path) -> dict[str, np.ndarray] | None:
    dst = download_rrfs_subset(init_utc, lead_h, cache_dir)
    return _read_grib2_sfc_vars(dst) if dst is not None else None


def _fetch_zarr_array_slice(
    base_url: str,
    rel_path: str,
    t_idx: int | None,
    timeout: int = 20,
) -> np.ndarray | None:
    """Fetch a single 2D slice (or full 2D array) from a public Zarr v2 HTTP store using numcodecs."""
    try:
        import numcodecs
    except Exception:
        return None

    arr_url = f"{base_url.rstrip('/')}/{rel_path.strip('/')}"
    try:
        req = urllib.request.Request(arr_url + "/.zarray", headers={"User-Agent": "ECHO-v532-Verify/1.0"})
        meta = json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8"))
    except Exception:
        return None

    shape = tuple(int(s) for s in meta["shape"])
    chunks = tuple(int(c) for c in meta["chunks"])
    dtype = np.dtype(meta["dtype"])
    order = meta.get("order", "C")
    sep = meta.get("dimension_separator", ".")
    comp_cfg = meta.get("compressor")
    compressor = numcodecs.get_codec(comp_cfg) if comp_cfg is not None else None
    fill_val = meta.get("fill_value", np.nan)

    if len(shape) == 3:
        if t_idx is None or t_idx < 0 or t_idx >= shape[0]:
            return None
        ny, nx = shape[1], shape[2]
        ct, cy, cx = chunks
        it_c = t_idx // ct
        it_in = t_idx % ct
        n_cy = (ny + cy - 1) // cy
        n_cx = (nx + cx - 1) // cx
        keys = [(iy, ix, f"{it_c}{sep}{iy}{sep}{ix}") for iy in range(n_cy) for ix in range(n_cx)]
    elif len(shape) == 2:
        ny, nx = shape[0], shape[1]
        cy, cx = chunks
        it_in = None
        n_cy = (ny + cy - 1) // cy
        n_cx = (nx + cx - 1) // cx
        keys = [(iy, ix, f"{iy}{sep}{ix}") for iy in range(n_cy) for ix in range(n_cx)]
    else:
        return None

    out = np.full((ny, nx), np.nan if np.issubdtype(dtype, np.floating) else 0, dtype=np.float32)

    def _get_chunk(item: tuple[int, int, str]) -> tuple[int, int, np.ndarray | None]:
        iy, ix, key = item
        url = f"{arr_url}/{key}"
        for _ in range(2):
            try:
                rq = urllib.request.Request(url, headers={"User-Agent": "ECHO-v532-Verify/1.0"})
                raw = urllib.request.urlopen(rq, timeout=timeout).read()
                buf = compressor.decode(raw) if compressor is not None else raw
                arr = np.frombuffer(buf, dtype=dtype).reshape(chunks, order=order)
                slc = arr[it_in] if it_in is not None else arr
                return iy, ix, np.asarray(slc, dtype=np.float32)
            except Exception:
                pass
        return iy, ix, None

    ok_chunks = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        for iy, ix, blk in pool.map(_get_chunk, keys):
            if blk is None:
                continue
            ok_chunks += 1
            y0, y1 = iy * cy, min(ny, (iy + 1) * cy)
            x0, x1 = ix * cx, min(nx, (ix + 1) * cx)
            out[y0:y1, x0:x1] = blk[: y1 - y0, : x1 - x0]

    if ok_chunks == 0:
        return None
    if fill_val is not None and isinstance(fill_val, (int, float)) and not math.isnan(float(fill_val)):
        out = np.where(out == np.float32(fill_val), np.nan, out)
    return out


_HRRR_SEB_IDX_PATTERNS = (
    ":DSWRF:surface:",
    ":SHTFL:surface:",
    ":LHTFL:surface:",
    ":HPBL:surface:",
    ":TMP:surface:",
    ":TMP:2 m above ground:",
    ":SPFH:2 m above ground:",
    ":WEASD:surface:",
    ":LAND:surface:",
)


def _match_hrrr_seb_idx_line(ln: str) -> bool:
    """Match instantaneous HRRR SEB records in .idx (excluding 1-h accumulated snowfall WEASD 'acc fcst')."""
    return any(pat in ln for pat in _HRRR_SEB_IDX_PATTERNS) and ("acc fcst" not in ln)


def _read_hrrr_seb_grib2(init_utc: datetime, lead_h: int, cache_dir: Path, timeout: int = 30) -> dict[str, np.ndarray] | None:
    """Fallback HRRR SEB reader via .idx HTTP Range requests on noaa-hrrr-bdp-pds."""
    try:
        import eccodes
    except Exception:
        return None

    ymd = init_utc.strftime("%Y%m%d")
    hh = init_utc.strftime("%H")
    fn = f"hrrr.t{hh}z.wrfsfcf{lead_h:02d}.grib2"
    base_url = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{ymd}/conus/{fn}"
    dst = cache_dir / "hrrr_seb" / f"{ymd}_{fn}.seb"
    if not (dst.exists() and dst.stat().st_size > 10_000):
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            req = urllib.request.Request(base_url + ".idx", headers={"User-Agent": "ECHO-v532-Verify/1.0"})
            idx_txt = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="ignore")
            entries: list[tuple[int, str]] = []
            for ln in idx_txt.splitlines():
                parts = ln.split(":")
                if len(parts) >= 6 and parts[1].isdigit():
                    entries.append((int(parts[1]), ln))
            chunks = bytearray()
            for i, (start_b, ln) in enumerate(entries):
                if _match_hrrr_seb_idx_line(ln):
                    end_b = entries[i + 1][0] - 1 if (i + 1) < len(entries) else ""
                    r_req = urllib.request.Request(
                        base_url,
                        headers={"User-Agent": "ECHO-v532-Verify/1.0", "Range": f"bytes={start_b}-{end_b}"},
                    )
                    with urllib.request.urlopen(r_req, timeout=timeout) as resp:
                        chunks.extend(resp.read())
            if len(chunks) <= 10_000:
                return None
            tmp = dst.with_suffix(".seb.part")
            tmp.write_bytes(bytes(chunks))
            tmp.replace(dst)
        except Exception:
            return None

    out: dict[str, np.ndarray] = {}
    with open(dst, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                sn = str(eccodes.codes_get(gid, "shortName")).lower()
                tol = str(eccodes.codes_get(gid, "typeOfLevel"))
                lvl = int(eccodes.codes_get(gid, "level"))
                step_type = str(eccodes.codes_get(gid, "stepType")).lower()
                ni = int(eccodes.codes_get(gid, "Ni"))
                nj = int(eccodes.codes_get(gid, "Nj"))
                vals = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                if sn in ("sdswrf", "dswrf") and tol == "surface":
                    out["dswrf"] = vals
                elif sn in ("ishf", "shtfl") and tol == "surface":
                    out["hfx"] = vals
                elif sn in ("slhtf", "lhtfl") and tol == "surface":
                    out["lhfx"] = vals
                elif sn in ("blh", "hpbl") and tol == "surface":
                    out["pblh"] = vals
                elif sn in ("t", "tmp") and tol == "surface":
                    out["t_skin"] = vals
                elif sn == "2t" and tol == "heightAboveGround" and lvl == 2:
                    out["t2m"] = vals
                elif sn == "2sh" and tol == "heightAboveGround" and lvl == 2:
                    out["q2m"] = vals * np.float32(1000.0)
                elif sn in ("sdwe", "weasd") and tol == "surface" and step_type == "instant":
                    out["swe"] = vals
                elif sn in ("lsm", "land") and tol == "surface":
                    out["land"] = vals
            except Exception:
                pass
            finally:
                eccodes.codes_release(gid)
    return out if ("hfx" in out and "t2m" in out) else None


def fetch_hrrr_seb_hour(
    init_utc: datetime,
    lead_h: int,
    cache_dir: Path,
    *,
    land_cache: dict[str, np.ndarray | None] | None = None,
) -> dict[str, np.ndarray] | None:
    """Fetch HRRR hourly SEB fields (DSWRF, SHTFL, LHTFL, HPBL, T2m, Q2m, Tsfc, WEASD, LAND).

    Tries public HRRR Zarr (s3://hrrrzarr) first with local .npz caching, gracefully falls back
    to HRRR GRIB2 .idx byte-range downloads, and returns None cleanly if unavailable/offline.
    """
    ymd = init_utc.strftime("%Y%m%d")
    hh = init_utc.strftime("%H")
    npz_path = cache_dir / "hrrr_seb" / f"{ymd}_{hh}z_f{lead_h:02d}_seb.npz"
    if npz_path.exists() and npz_path.stat().st_size > 10_000:
        try:
            with np.load(npz_path) as d:
                return {k: d[k].astype(np.float32) for k in d.files}
        except Exception:
            pass

    seb: dict[str, np.ndarray] = {}
    base_fcst = f"https://hrrrzarr.s3.amazonaws.com/sfc/{ymd}/{ymd}_{hh}z_fcst.zarr"
    base_anl = f"https://hrrrzarr.s3.amazonaws.com/sfc/{ymd}/{ymd}_{hh}z_anl.zarr"
    t_idx = lead_h - 1  # hrrrzarr forecast_period starts at 1 (f001 -> idx 0)

    zarr_vars = {
        "dswrf": "surface/DSWRF/surface/DSWRF",
        "hfx": "surface/SHTFL/surface/SHTFL",
        "lhfx": "surface/LHTFL/surface/LHTFL",
        "pblh": "surface/HPBL/surface/HPBL",
        "t2m": "2m_above_ground/TMP/2m_above_ground/TMP",
        "q2m": "2m_above_ground/SPFH/2m_above_ground/SPFH",
        "t_skin": "surface/TMP/surface/TMP",
        "swe": "surface/WEASD/surface/WEASD",
    }
    if lead_h >= 1:
        probe = _fetch_zarr_array_slice(base_fcst, zarr_vars["hfx"], t_idx)
        if probe is not None:
            seb["hfx"] = probe
            for key, rel in zarr_vars.items():
                if key == "hfx":
                    continue
                arr = _fetch_zarr_array_slice(base_fcst, rel, t_idx)
                if arr is not None:
                    seb[key] = arr * np.float32(1000.0) if key == "q2m" else arr
            if land_cache is not None and land_cache.get("land") is not None:
                seb["land"] = land_cache["land"]
            else:
                l_arr = _fetch_zarr_array_slice(base_fcst, "surface/LAND/surface/LAND", t_idx)
                if l_arr is None:
                    l_arr = _fetch_zarr_array_slice(base_anl, "surface/LAND/surface/LAND", None)
                if l_arr is not None:
                    seb["land"] = l_arr
                    if land_cache is not None:
                        land_cache["land"] = l_arr

    # Graceful fallback to HRRR GRIB2 .idx range download if Zarr unavailable or missing core vars
    if not ("hfx" in seb and "lhfx" in seb and "t2m" in seb):
        grib_seb = _read_hrrr_seb_grib2(init_utc, lead_h, cache_dir)
        if grib_seb is not None:
            for k, v in grib_seb.items():
                seb.setdefault(k, v)
            if land_cache is not None and "land" in seb and land_cache.get("land") is None:
                land_cache["land"] = seb["land"]

    if "hfx" not in seb or "t2m" not in seb:
        return None

    try:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz_path, **seb)
    except Exception:
        pass
    return seb


def fss_and_fbi(fcst: np.ndarray, obs: np.ndarray, thresh: float, radius_cells: int, mask: np.ndarray) -> tuple[float, float, float]:
    from scipy.ndimage import uniform_filter

    valid = mask & np.isfinite(fcst) & np.isfinite(obs)
    if valid.sum() < 100:
        return float("nan"), float("nan"), float("nan")
    fb = np.where(valid & (fcst >= thresh), 1.0, 0.0)
    ob = np.where(valid & (obs >= thresh), 1.0, 0.0)
    size = 2 * radius_cells + 1
    ff = uniform_filter(fb, size=size, mode="constant")
    of = uniform_filter(ob, size=size, mode="constant")
    num = float(np.mean((ff[valid] - of[valid]) ** 2))
    den = float(np.mean(ff[valid] ** 2 + of[valid] ** 2))
    fss = 1.0 - num / den if den > 1e-12 else float("nan")
    n_f = float(fb[valid].sum())
    n_o = float(ob[valid].sum())
    fbi = n_f / n_o if n_o > 0 else float("nan")
    hits = float((fb[valid] * ob[valid]).sum())
    n_tot = float(valid.sum())
    rand = (n_f * n_o) / max(1.0, n_tot)
    denom_ets = n_f + n_o - hits - rand
    ets = (hits - rand) / denom_ets if denom_ets > 1e-9 else float("nan")
    return fss, fbi, ets


def ll_to_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la = np.deg2rad(lat)
    lo = np.deg2rad(lon)
    cl = np.cos(la)
    return np.column_stack([cl * np.cos(lo), cl * np.sin(lo), np.sin(la)])


def sample_mrms_to_grid(m_lats: np.ndarray, m_lons: np.ndarray, m_vals: np.ndarray, glat: np.ndarray, glon: np.ndarray) -> np.ndarray:
    ascending_lat = m_lats[-1] > m_lats[0]
    la_min, la_max = (m_lats[0], m_lats[-1]) if ascending_lat else (m_lats[-1], m_lats[0])
    lo_min, lo_max = m_lons[0], m_lons[-1]
    dlat = (m_lats[-1] - m_lats[0]) / max(1, len(m_lats) - 1)
    dlon = (m_lons[-1] - m_lons[0]) / max(1, len(m_lons) - 1)
    iy = np.rint((glat - m_lats[0]) / dlat).astype(np.int32)
    ix = np.rint((glon - m_lons[0]) / dlon).astype(np.int32)
    inb = (glat >= la_min) & (glat <= la_max) & (glon >= lo_min) & (glon <= lo_max) & (iy >= 0) & (iy < len(m_lats)) & (ix >= 0) & (ix < len(m_lons))
    out = np.full(glat.shape, np.nan, dtype=np.float32)
    out[inb] = m_vals[iy[inb], ix[inb]]
    return out


def compute_common_snowfree_mask(
    echo_land: np.ndarray,
    echo_swe: np.ndarray,
    hrrr_land_on_echo: np.ndarray | None,
    hrrr_swe_on_echo: np.ndarray | None,
    in_common_domain: np.ndarray | None = None,
    swe_thresh: float = 1.0,
) -> tuple[np.ndarray, float, float | None, float]:
    """Compute Simpson-free intersected snow-free mask and snow footprint percentages.

    Returns `(nosnow_common_mask, f_snow_echo_pct, f_snow_hrrr_pct, f_nosnow_common_pct)`.
    """
    e_land = np.asarray(echo_land, dtype=bool)
    e_swe = np.asarray(echo_swe, dtype=np.float32)
    n_e_land = int(np.sum(e_land))
    f_snow_e = (100.0 * float(np.sum(e_land & (e_swe >= np.float32(swe_thresh)))) / float(n_e_land)) if n_e_land > 0 else 0.0

    dom = np.asarray(in_common_domain, dtype=bool) if in_common_domain is not None else np.ones_like(e_land, dtype=bool)
    if hrrr_land_on_echo is not None:
        h_land = np.asarray(hrrr_land_on_echo, dtype=bool)
    else:
        h_land = np.ones_like(e_land, dtype=bool)
    common_land = e_land & dom & h_land

    if hrrr_swe_on_echo is not None:
        h_swe = np.asarray(hrrr_swe_on_echo, dtype=np.float32)
        h_valid_land = dom & h_land
        n_h_land = int(np.sum(h_valid_land))
        f_snow_h: float | None = (
            100.0 * float(np.sum(h_valid_land & (h_swe >= np.float32(swe_thresh)))) / float(n_h_land)
            if n_h_land > 0
            else 0.0
        )
        nosnow_common = common_land & (e_swe < np.float32(swe_thresh)) & (h_swe < np.float32(swe_thresh))
    else:
        f_snow_h = None
        nosnow_common = common_land & (e_swe < np.float32(swe_thresh))

    n_common_land = int(np.sum(common_land))
    f_ns_common = (100.0 * float(np.sum(nosnow_common)) / float(n_common_land)) if n_common_land > 0 else 0.0
    return nosnow_common, round(f_snow_e, 2), (round(f_snow_h, 2) if f_snow_h is not None else None), round(f_ns_common, 2)


def plot_dashboard(scorecard: dict, out_png: Path, *, version_label: str = "v5.4.4") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
    })
    leads = sorted(scorecard["surface"].keys(), key=lambda s: int(s[1:]))
    if not leads:
        return
    x = np.arange(len(leads))
    lbls = [f"{l}\n({scorecard['surface'][l]['valid_utc']})" for l in leads]
    has_rrfs = bool(scorecard.get("meta", {}).get("rrfs_leads")) or any(
        scorecard["radar"][k].get("rrfs") is not None for k in scorecard.get("radar", {})
    ) or any(
        any(isinstance(v, dict) and v.get("rrfs") is not None for v in scorecard["surface"][k].values())
        for k in scorecard.get("surface", {})
    )
    w = 0.25 if has_rrfs else 0.34

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.4), dpi=160)
    vs_lbl = "Operational NOAA HRRR & RRFS" if has_rrfs else "Operational NOAA HRRR"
    fig.suptitle(
        f"ECHO {version_label} ({scorecard['meta']['domain']}, {scorecard['meta']['init_utc']}) vs. {vs_lbl} & Blind Obs",
        fontsize=13.5, fontweight="bold", y=0.985, color="#0f172a",
    )

    # (a) Radar FSS40 (>=35 dBZ)
    ax = axes[0, 0]
    rleads = sorted(scorecard["radar"].keys(), key=lambda s: int(s[1:]))
    if rleads:
        xr = np.arange(len(rleads))
        ev = [scorecard["radar"][l]["echo"]["fss40_35"] for l in rleads]
        h_idx = [i for i, l in enumerate(rleads) if scorecard["radar"][l].get("hrrr") is not None]
        r_idx = [i for i, l in enumerate(rleads) if scorecard["radar"][l].get("rrfs") is not None]
        if has_rrfs and r_idx:
            ax.bar(xr - w, ev, w, color="#2563eb", label=f"ECHO {version_label} (2 km)")
            if h_idx:
                ax.bar(np.asarray(h_idx), [scorecard["radar"][rleads[i]]["hrrr"]["fss40_35"] for i in h_idx], w, color="#94a3b8", label="NOAA HRRR (3 km)")
            ax.bar(np.asarray(r_idx) + w, [scorecard["radar"][rleads[i]]["rrfs"]["fss40_35"] for i in r_idx], w, color="#f97316", label="NOAA RRFS (3 km)")
        else:
            ax.bar(xr - w / 2, ev, w, color="#2563eb", label=f"ECHO {version_label} (2 km)")
            if h_idx:
                ax.bar(np.asarray(h_idx) + w / 2, [scorecard["radar"][rleads[i]]["hrrr"]["fss40_35"] for i in h_idx], w, color="#94a3b8", label="NOAA HRRR (3 km)")
        ax.set_xticks(xr); ax.set_xticklabels([f"{l}\n({scorecard['radar'][l]['valid_utc']})" for l in rleads], fontsize=8.0)
        ax.legend(fontsize=8.2)
    ax.set_ylabel("FSS40 (≥35 dBZ)")
    ax.set_title("(a) Heavy Radar (≥35 dBZ) FSS40 vs MRMS")
    ax.grid(axis="y", alpha=0.25)

    # (b) Radar FSS20 (>=15 dBZ)
    ax = axes[0, 1]
    if rleads:
        xr = np.arange(len(rleads))
        ax.plot(xr, [scorecard["radar"][l]["echo"]["fss20_15"] for l in rleads], "o-", color="#2563eb", lw=2.3, label="ECHO FSS20(15)")
        h_idx = [i for i, l in enumerate(rleads) if scorecard["radar"][l].get("hrrr") is not None]
        if h_idx:
            ax.plot(h_idx, [scorecard["radar"][rleads[i]]["hrrr"]["fss20_15"] for i in h_idx], "s--", color="#64748b", lw=2.0, label="HRRR FSS20(15)")
        r_idx = [i for i, l in enumerate(rleads) if scorecard["radar"][l].get("rrfs") is not None]
        if r_idx:
            ax.plot(r_idx, [scorecard["radar"][rleads[i]]["rrfs"]["fss20_15"] for i in r_idx], "^:", color="#f97316", lw=2.1, label="RRFS FSS20(15)")
        ax.set_xticks(xr); ax.set_xticklabels([f"{l}\n({scorecard['radar'][l]['valid_utc']})" for l in rleads], fontsize=8.0)
        ax.legend(fontsize=8.2)
    ax.set_ylabel("FSS20 (≥15 dBZ)")
    ax.set_title("(b) Radar Shield FSS20 (≥15 dBZ) vs MRMS")
    ax.grid(alpha=0.25)

    # (c) QPF FSS20 (1 mm & 5 mm)
    ax = axes[0, 2]
    qkeys = list(scorecard["qpf"].keys())
    if qkeys:
        xq = np.arange(len(qkeys))
        qh_idx = [i for i, k in enumerate(qkeys) if scorecard["qpf"][k].get("hrrr") is not None]
        qr_idx = [i for i, k in enumerate(qkeys) if scorecard["qpf"][k].get("rrfs") is not None]
        if has_rrfs and qr_idx:
            wq = 0.13
            ax.bar(xq - 2.5 * wq, [scorecard["qpf"][k]["echo"]["fss20_1mm"] for k in qkeys], wq, color="#2563eb", label="ECHO ≥1 mm")
            if qh_idx:
                ax.bar(np.asarray(qh_idx) - 1.5 * wq, [scorecard["qpf"][qkeys[i]]["hrrr"]["fss20_1mm"] for i in qh_idx], wq, color="#93c5fd", label="HRRR ≥1 mm")
            ax.bar(np.asarray(qr_idx) - 0.5 * wq, [scorecard["qpf"][qkeys[i]]["rrfs"]["fss20_1mm"] for i in qr_idx], wq, color="#fdba74", label="RRFS ≥1 mm")
            ax.bar(xq + 0.5 * wq, [scorecard["qpf"][k]["echo"]["fss20_5mm"] for k in qkeys], wq, color="#0d9488", label="ECHO ≥5 mm")
            if qh_idx:
                ax.bar(np.asarray(qh_idx) + 1.5 * wq, [scorecard["qpf"][qkeys[i]]["hrrr"]["fss20_5mm"] for i in qh_idx], wq, color="#99f6e4", label="HRRR ≥5 mm")
            ax.bar(np.asarray(qr_idx) + 2.5 * wq, [scorecard["qpf"][qkeys[i]]["rrfs"]["fss20_5mm"] for i in qr_idx], wq, color="#ea580c", label="RRFS ≥5 mm")
            ax.legend(fontsize=7.2, ncol=2)
        else:
            wq = 0.19
            ax.bar(xq - 1.5 * wq, [scorecard["qpf"][k]["echo"]["fss20_1mm"] for k in qkeys], wq, color="#2563eb", label="ECHO ≥1 mm")
            if qh_idx:
                ax.bar(np.asarray(qh_idx) - 0.5 * wq, [scorecard["qpf"][qkeys[i]]["hrrr"]["fss20_1mm"] for i in qh_idx], wq, color="#93c5fd", label="HRRR ≥1 mm")
            ax.bar(xq + 0.5 * wq, [scorecard["qpf"][k]["echo"]["fss20_5mm"] for k in qkeys], wq, color="#0d9488", label="ECHO ≥5 mm")
            if qh_idx:
                ax.bar(np.asarray(qh_idx) + 1.5 * wq, [scorecard["qpf"][qkeys[i]]["hrrr"]["fss20_5mm"] for i in qh_idx], wq, color="#99f6e4", label="HRRR ≥5 mm")
            ax.legend(fontsize=8.0, ncol=2)
        ax.set_xticks(xq); ax.set_xticklabels(qkeys, fontsize=8.0)
    ax.set_ylabel("QPF FSS20")
    ax.set_title("(c) Precipitation QPF vs MRMS QPE")
    ax.grid(axis="y", alpha=0.25)

    def _plot_sfc_trio(
        ax_i,
        vname: str,
        color_e: str,
        color_h: str,
        color_r: str,
        lbl_e: str,
        lbl_h: str,
        lbl_r: str,
        marker_e: str = "o-",
        marker_h: str = "s--",
        marker_r: str = "^:",
    ) -> None:
        e_idx = [i for i, l in enumerate(leads) if vname in scorecard["surface"][l] and scorecard["surface"][l][vname].get("echo") is not None]
        h_idx = [i for i, l in enumerate(leads) if vname in scorecard["surface"][l] and scorecard["surface"][l][vname].get("hrrr") is not None]
        r_idx = [i for i, l in enumerate(leads) if vname in scorecard["surface"][l] and scorecard["surface"][l][vname].get("rrfs") is not None]
        if e_idx:
            ax_i.plot(e_idx, [scorecard["surface"][leads[i]][vname]["echo"]["rmse"] for i in e_idx], marker_e, color=color_e, lw=2.3, label=lbl_e)
        if h_idx:
            ax_i.plot(h_idx, [scorecard["surface"][leads[i]][vname]["hrrr"]["rmse"] for i in h_idx], marker_h, color=color_h, lw=2.0, label=lbl_h)
        if r_idx:
            ax_i.plot(r_idx, [scorecard["surface"][leads[i]][vname]["rrfs"]["rmse"] for i in r_idx], marker_r, color=color_r, lw=2.1, label=lbl_r)

    # (d) T2m RMSE
    ax = axes[1, 0]
    _plot_sfc_trio(ax, "T2m", "#2563eb", "#0f172a", "#f97316", f"ECHO {version_label} T2m RMSE", "HRRR T2m RMSE", "RRFS T2m RMSE")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.0)
    ax.set_ylabel("Blind T2m RMSE (K)")
    ax.set_title(f"(d) Blind Surface T2m RMSE ({'vs HRRR & RRFS' if has_rrfs else 'f003–f018 vs HRRR + Extended'})")
    ax.legend(fontsize=8.2); ax.grid(alpha=0.25)

    # (e) Q2m RMSE
    ax = axes[1, 1]
    _plot_sfc_trio(ax, "Q2m", "#059669", "#0f172a", "#f97316", f"ECHO {version_label} Q2m RMSE", "HRRR Q2m RMSE", "RRFS Q2m RMSE")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.0)
    ax.set_ylabel("Blind Q2m RMSE (g/kg)")
    ax.set_title("(e) Blind Surface Q2m RMSE")
    ax.legend(fontsize=8.2); ax.grid(alpha=0.25)

    # (f) 10 m Winds RMSE
    ax = axes[1, 2]
    _plot_sfc_trio(ax, "U10m", "#2563eb", "#93c5fd", "#f97316", "ECHO U10m", "HRRR U10m", "RRFS U10m", "o-", "o--", "^:")
    _plot_sfc_trio(ax, "V10m", "#7c3aed", "#c4b5fd", "#dc2626", "ECHO V10m", "HRRR V10m", "RRFS V10m", "s-", "s--", "v:")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.0)
    ax.set_ylabel("10 m Wind RMSE (m/s)")
    ax.set_title("(f) Blind 10 m Wind RMSE (U10m & V10m)")
    ax.legend(fontsize=7.6, ncol=2); ax.grid(alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"[v53-score] Saved dashboard -> {out_png}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Score ECHO v5.4.4 forecast head-to-head vs Operational NOAA HRRR + extended blind MADIS/MRMS")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--forecast-nc", required=True)
    ap.add_argument("--init-utc", required=True, help="Free forecast start UTC (e.g. 2026-12-05T03:00:00Z)")
    ap.add_argument("--domain", default="hrrr_hrdps_2km")
    ap.add_argument("--leads", default="3,6,9,12,15,18", help="Comma-separated forecast leads in hours (supports >18h extended leads too)")
    ap.add_argument("--extended-leads", default="", help="Optional extra extended leads beyond HRRR 18h limit (e.g. 21,24,27,30,32)")
    ap.add_argument("--version-label", default="v5.4.4", help="ECHO version label for console & dashboard headers (default: v5.4.4)")
    ap.add_argument("--no-rrfs", action="store_true", help="Skip operational NOAA RRFS 3 km comparison (score vs HRRR only)")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    import h5py
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root / "prep"))
    from fetch_obs import fetch_eccc_swob, fetch_madis_obs

    init_utc = parse_utc(args.init_utc)
    cache_dir = Path(args.cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    leads = [int(x.strip()) for x in args.leads.split(",") if x.strip()]
    if args.extended_leads.strip():
        leads = sorted(set(leads + [int(x.strip()) for x in args.extended_leads.split(",") if x.strip()]))
    else:
        leads = sorted(set(leads))

    f = h5py.File(args.forecast_nc, "r", locking=False)
    lat = f["lat"][:].astype(np.float32)
    lon = f["lon"][:].astype(np.float32)
    land = f["land_mask"][:].astype(np.float32)
    snow_swe = f["snow_swe_mean"][:] if "snow_swe_mean" in f else None
    if "time_s" in f:
        times_s = np.asarray(f["time_s"][:], dtype=np.float64)
    elif "time" in f and float(np.nanmax(np.abs(f["time"][:]))) > 0.0:
        times_s = np.asarray(f["time"][:], dtype=np.float64)
    else:
        times_s = np.arange(f["t2m_mean"].shape[0], dtype=np.float64) * 3600.0
    times_s = times_s - times_s[0]
    # P17-VER1: Select exact-hour indices minimizing |times_s[i] - h*3600| within <= 30 s tolerance
    # so default 900s/1800s sub-hourly NetCDFs never overwrite exact-hour leads with lagged frames!
    _best_lead: dict[int, tuple[float, int]] = {}
    for i, t in enumerate(times_s):
        rel_s = float(t)
        h = int(round(rel_s / 3600.0))
        err_s = abs(rel_s - float(h) * 3600.0)
        if err_s > 30.0:
            continue
        prev = _best_lead.get(h)
        if prev is None or err_s < prev[0]:
            _best_lead[h] = (err_s, i)
    lead_to_idx = {h: idx_i for h, (_, idx_i) in _best_lead.items()}
    print(f"[v53-score] Forecast time leads (h): {sorted(lead_to_idx.keys())}", flush=True)
    leads = [l for l in leads if l in lead_to_idx]
    ny, nx = lat.shape

    # Build coarse KDTree for fast station lookup on ECHO native grid
    step = 4 if ny * nx > 1_000_000 else 2
    echo_tree = cKDTree(ll_to_xyz(lat[::step, ::step].ravel(), lon[::step, ::step].ravel()))
    nx_c = lat[::step, ::step].shape[1]

    def sample_echo_pts(field2d: np.ndarray, lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, idx = echo_tree.query(ll_to_xyz(lats, lons))
        iy0 = (idx // nx_c) * step
        ix0 = (idx % nx_c) * step
        vals = np.full(len(lats), np.nan, dtype=np.float32)
        ok = np.zeros(len(lats), dtype=bool)
        for m in range(len(lats)):
            y0, y1 = max(0, int(iy0[m]) - step), min(ny, int(iy0[m]) + step + 1)
            x0, x1 = max(0, int(ix0[m]) - step), min(nx, int(ix0[m]) + step + 1)
            d2 = (lat[y0:y1, x0:x1] - lats[m]) ** 2 + ((lon[y0:y1, x0:x1] - lons[m]) * math.cos(math.radians(lats[m]))) ** 2
            fl = int(np.argmin(d2))
            if d2.ravel()[fl] <= 0.06 ** 2:
                dy, dx_ = divmod(fl, x1 - x0)
                vals[m] = field2d[y0 + dy, x0 + dx_]
                ok[m] = True
        return vals, ok

    # Precompute Euclidean distance to nearest model land pixel [km] for open-water (>9 km) vs coastal-pier (<=9 km) split
    dx_attr = float(np.asarray(f.attrs["dx"]).flat[0]) if "dx" in f.attrs else None
    if dx_attr is not None and np.isfinite(dx_attr) and dx_attr > 10.0:
        dx_km = dx_attr / 1000.0
    else:
        dlat_km = float(np.nanmedian(np.abs(np.diff(lat, axis=0)))) * 111.195
        dx_km = max(0.5, dlat_km)
    dist_to_land_km = (distance_transform_edt(land < 0.5) * dx_km).astype(np.float32)

    # Fetch HRRR & operational RRFS for requested leads within their forecast horizons (off-synoptic t03z
    # stops at f18; synoptic 00/06/12/18Z run to f48 HRRR / f60 RRFS).
    hrrr_max_lead = 48 if (init_utc.hour % 6 == 0) else 18
    rrfs_max_lead = 60 if (init_utc.hour % 6 == 0) else 18
    hrrr_data: dict[int, dict[str, np.ndarray]] = {}
    rrfs_data: dict[int, dict[str, np.ndarray]] = {}
    for l in leads:
        if l <= hrrr_max_lead:
            hd = read_hrrr_vars(init_utc, l, cache_dir)
            if hd is not None:
                hrrr_data[l] = hd
                print(f"[v53-score] Loaded HRRR {init_utc.strftime('t%Hz')} f{l:02d}", flush=True)
        if (not args.no_rrfs) and l <= rrfs_max_lead:
            try:
                rd = read_rrfs_vars(init_utc, l, cache_dir)
            except Exception as exc:
                print(f"[v53-score] Note: RRFS {init_utc.strftime('t%Hz')} f{l:02d} unavailable ({exc})", flush=True)
                rd = None
            if rd is not None:
                rrfs_data[l] = rd
                print(f"[v53-score] Loaded RRFS {init_utc.strftime('t%Hz')} f{l:02d}", flush=True)

    ext_only_leads = [l for l in leads if (l not in hrrr_data and l not in rrfs_data)]
    if ext_only_leads:
        print(
            f"[v53-score] Extended ECHO-only leads (beyond HRRR/RRFS {init_utc.strftime('t%Hz')}): "
            f"{[f'f{l:03d}' for l in ext_only_leads]} -> scoring vs live blind MADIS/SWOB & MRMS",
            flush=True,
        )

    # Sub-box of ECHO inside CONUS HRRR/RRFS bounds for fast radar/QPF regridding
    in_hrrr_box = (lat >= 23.0) & (lat <= 50.0) & (lon >= -126.0) & (lon <= -66.0)
    ys, xs = np.where(in_hrrr_box)
    y0b, y1b = int(ys.min()), int(ys.max()) + 1
    x0b, x1b = int(xs.min()), int(xs.max()) + 1
    lat_b = lat[y0b:y1b, x0b:x1b]
    lon_b = lon[y0b:y1b, x0b:x1b]

    h_lat: np.ndarray | None = None
    h_lon: np.ndarray | None = None
    h_tree = None
    idx_h: np.ndarray | None = None
    if hrrr_data:
        ref_h = next(iter(hrrr_data.values()))
        h_lat, h_lon = ref_h["lat"], ref_h["lon"]
        h_tree = cKDTree(ll_to_xyz(h_lat.ravel(), h_lon.ravel()))
        d_h, idx_h = h_tree.query(ll_to_xyz(lat_b.ravel(), lon_b.ravel()))
        idx_h = idx_h.reshape(lat_b.shape)
        common_mask = (d_h.reshape(lat_b.shape) < 0.0012)  # ~7.5 km max nearest-neighbor distance
    else:
        print("[v53-score] Warning: No HRRR files available; running ECHO-only verification over CONUS box.", flush=True)
        common_mask = in_hrrr_box[y0b:y1b, x0b:x1b]

    r_tree = None
    idx_r: np.ndarray | None = None
    if rrfs_data:
        ref_r = next(iter(rrfs_data.values()))
        r_lat, r_lon = ref_r["lat"], ref_r["lon"]
        r_tree = cKDTree(ll_to_xyz(r_lat.ravel(), r_lon.ravel()))
        d_r, idx_r = r_tree.query(ll_to_xyz(lat_b.ravel(), lon_b.ravel()))
        idx_r = idx_r.reshape(lat_b.shape)
        if not hrrr_data:
            common_mask = (d_r.reshape(lat_b.shape) < 0.0012)
    print(f"[v53-score] Common CONUS verification box: {lat_b.shape[0]}x{lat_b.shape[1]} ({int(common_mask.sum()):,} cells)", flush=True)

    scorecard = {
        "meta": {
            "domain": args.domain,
            "init_utc": init_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "common_cells": int(common_mask.sum()),
            "leads": leads,
            "hrrr_leads": sorted(hrrr_data.keys()),
            "rrfs_leads": sorted(rrfs_data.keys()),
            "extended_echo_only_leads": ext_only_leads,
        },
        "radar": {},
        "qpf": {},
        "surface": {},
    }

    # 1) Composite Reflectivity vs MRMS (head-to-head vs HRRR & RRFS + extended ECHO-only vs MRMS)
    print("\n=== 1. COMPOSITE REFLECTIVITY vs NOAA MRMS ===", flush=True)
    for l in leads:
        vutc = init_utc + timedelta(hours=l)
        mrms = fetch_mrms_field(vutc, "MergedReflectivityQCComposite_00.50", cache_dir)
        if mrms is None:
            continue
        obs_b = sample_mrms_to_grid(mrms[0], mrms[1], mrms[2], lat_b, lon_b)
        echo_b = f["dbz_comp_mean"][lead_to_idx[l], y0b:y1b, x0b:x1b].astype(np.float32)
        e15, ef15, _ = fss_and_fbi(echo_b, obs_b, 15.0, 5, common_mask)
        e35_20, ef35, _ = fss_and_fbi(echo_b, obs_b, 35.0, 5, common_mask)
        e35_40, _, _ = fss_and_fbi(echo_b, obs_b, 35.0, 10, common_mask)
        k = f"f{l:03d}"
        h_rec = None
        if l in hrrr_data and "refc" in hrrr_data[l] and idx_h is not None:
            hrrr_b = hrrr_data[l]["refc"].ravel()[idx_h]
            h15, hf15, _ = fss_and_fbi(hrrr_b, obs_b, 15.0, 5, common_mask)
            h35_20, hf35, _ = fss_and_fbi(hrrr_b, obs_b, 35.0, 5, common_mask)
            h35_40, _, _ = fss_and_fbi(hrrr_b, obs_b, 35.0, 10, common_mask)
            h_rec = {"fss20_15": round(h15, 4), "fbi15": round(hf15, 2), "fss20_35": round(h35_20, 4), "fss40_35": round(h35_40, 4), "fbi35": round(hf35, 2)}
        r_rec = None
        if l in rrfs_data and "refc" in rrfs_data[l] and idx_r is not None:
            rrfs_b = rrfs_data[l]["refc"].ravel()[idx_r]
            r15, rf15, _ = fss_and_fbi(rrfs_b, obs_b, 15.0, 5, common_mask)
            r35_20, rf35, _ = fss_and_fbi(rrfs_b, obs_b, 35.0, 5, common_mask)
            r35_40, _, _ = fss_and_fbi(rrfs_b, obs_b, 35.0, 10, common_mask)
            r_rec = {"fss20_15": round(r15, 4), "fbi15": round(rf15, 2), "fss20_35": round(r35_20, 4), "fss40_35": round(r35_40, 4), "fbi35": round(rf35, 2)}

        rec_rad: dict[str, Any] = {
            "valid_utc": vutc.strftime("%HZ"),
            "echo": {"fss20_15": round(e15, 4), "fbi15": round(ef15, 2), "fss20_35": round(e35_20, 4), "fss40_35": round(e35_40, 4), "fbi35": round(ef35, 2)},
            "hrrr": h_rec,
            "rrfs": r_rec,
        }
        if h_rec is None and r_rec is None:
            rec_rad["echo_only"] = True
        scorecard["radar"][k] = rec_rad

        h15_s = f"{h_rec['fss20_15']:.4f}" if h_rec else "  N/A "
        h40_s = f"{h_rec['fss40_35']:.4f} (FBI {h_rec['fbi35']:.2f})" if h_rec else "  N/A  "
        r15_s = f" vs RRFS {r_rec['fss20_15']:.4f}" if r_rec else ""
        r40_s = f" vs RRFS {r_rec['fss40_35']:.4f} (FBI {r_rec['fbi35']:.2f})" if r_rec else ""
        ext_s = " [ECHO-only extended]" if (h_rec is None and r_rec is None) else ""
        print(
            f"  {k} ({vutc.strftime('%HZ')}) | FSS20(15): ECHO {e15:.4f} vs HRRR {h15_s}{r15_s} | "
            f"FSS40(35): ECHO {e35_40:.4f} (FBI {ef35:.2f}) vs HRRR {h40_s}{r40_s}{ext_s}",
            flush=True,
        )

    # 2) QPF vs MRMS MultiSensor QPE (00-06h, 06-12h, 12-18h, 00-18h + extended windows >18h)
    print("\n=== 2. CONUS QPF vs NOAA MRMS QPE ===", flush=True)
    mrms_qpe_1h: dict[int, np.ndarray] = {}
    max_lead = max(leads) if leads else 0
    for hh in range(1, max_lead + 1):
        vutc = init_utc + timedelta(hours=hh)
        q = fetch_mrms_field(vutc, "MultiSensor_QPE_01H_Pass2_00.00", cache_dir)
        if q is None:
            q = fetch_mrms_field(vutc, "RadarOnly_QPE_01H_00.00", cache_dir)
        if q is not None:
            arr = sample_mrms_to_grid(q[0], q[1], q[2], lat_b, lon_b)
            mrms_qpe_1h[hh] = np.where(np.isfinite(arr) & (arr >= 0.0), arr, np.nan)

    qpf_var = next(
        (v for v in ("precip_total_mean", "precip_mm_mean", "rain_accum_mean") if v in f),
        None,
    )
    qpf_windows: list[tuple[int, int]] = [(0, 6), (6, 12), (12, 18), (0, 18)]
    if max_lead > 18:
        for ext_w in ((18, 24), (24, 30), (18, 30), (0, 24), (0, max_lead)):
            if ext_w[1] <= max_lead and ext_w not in qpf_windows:
                qpf_windows.append(ext_w)
    for w0, w1 in qpf_windows:
        if qpf_var is None or w1 not in lead_to_idx:
            continue
        if w0 > 0 and w0 not in lead_to_idx:
            continue
        if not all(h in mrms_qpe_1h for h in range(w0 + 1, w1 + 1)):
            continue
        obs_acc = np.zeros(lat_b.shape, dtype=np.float32)
        valid_q = common_mask.copy()
        for h in range(w0 + 1, w1 + 1):
            valid_q &= np.isfinite(mrms_qpe_1h[h])
            obs_acc += np.nan_to_num(mrms_qpe_1h[h], nan=0.0)
        e_acc = f[qpf_var][lead_to_idx[w1], y0b:y1b, x0b:x1b].astype(np.float32) - (
            f[qpf_var][lead_to_idx[w0], y0b:y1b, x0b:x1b].astype(np.float32) if w0 in lead_to_idx else 0.0
        )
        e1, ef1, ee1 = fss_and_fbi(e_acc, obs_acc, 1.0, 5, valid_q)
        e5, ef5, ee5 = fss_and_fbi(e_acc, obs_acc, 5.0, 5, valid_q)
        e10, _, _ = fss_and_fbi(e_acc, obs_acc, 10.0, 5, valid_q)
        wk = f"{w0:02d}-{w1:02d}h"
        has_hrrr_q = (
            idx_h is not None
            and w1 in hrrr_data and "tp" in hrrr_data[w1]
            and (w0 == 0 or (w0 in hrrr_data and "tp" in hrrr_data[w0]))
        )
        has_rrfs_q = (
            idx_r is not None
            and w1 in rrfs_data and "tp" in rrfs_data[w1]
            and (w0 == 0 or (w0 in rrfs_data and "tp" in rrfs_data[w0]))
        )
        h_qrec = None
        if has_hrrr_q:
            h_acc = hrrr_data[w1]["tp"].ravel()[idx_h] - (hrrr_data[w0]["tp"].ravel()[idx_h] if w0 > 0 else 0.0)
            h1, hf1, he1 = fss_and_fbi(h_acc, obs_acc, 1.0, 5, valid_q)
            h5, hf5, he5 = fss_and_fbi(h_acc, obs_acc, 5.0, 5, valid_q)
            h10, _, _ = fss_and_fbi(h_acc, obs_acc, 10.0, 5, valid_q)
            h_qrec = {"fss20_1mm": round(h1, 4), "ets1": round(he1, 3), "fbi1": round(hf1, 2), "fss20_5mm": round(h5, 4), "ets5": round(he5, 3), "fbi5": round(hf5, 2), "fss20_10mm": round(h10, 4)}
        r_qrec = None
        if has_rrfs_q:
            r_acc = rrfs_data[w1]["tp"].ravel()[idx_r] - (rrfs_data[w0]["tp"].ravel()[idx_r] if w0 > 0 else 0.0)
            r1, rf1, re1 = fss_and_fbi(r_acc, obs_acc, 1.0, 5, valid_q)
            r5, rf5, re5 = fss_and_fbi(r_acc, obs_acc, 5.0, 5, valid_q)
            r10, _, _ = fss_and_fbi(r_acc, obs_acc, 10.0, 5, valid_q)
            r_qrec = {"fss20_1mm": round(r1, 4), "ets1": round(re1, 3), "fbi1": round(rf1, 2), "fss20_5mm": round(r5, 4), "ets5": round(re5, 3), "fbi5": round(rf5, 2), "fss20_10mm": round(r10, 4)}

        rec_qpf: dict[str, Any] = {
            "echo": {"fss20_1mm": round(e1, 4), "ets1": round(ee1, 3), "fbi1": round(ef1, 2), "fss20_5mm": round(e5, 4), "ets5": round(ee5, 3), "fbi5": round(ef5, 2), "fss20_10mm": round(e10, 4)},
            "hrrr": h_qrec,
            "rrfs": r_qrec,
        }
        if h_qrec is None and r_qrec is None:
            rec_qpf["echo_only"] = True
        scorecard["qpf"][wk] = rec_qpf

        h1_s = f"{h_qrec['fss20_1mm']:.4f}" if h_qrec else "  N/A "
        h5_s = f"{h_qrec['fss20_5mm']:.4f} (FBI {h_qrec['fbi5']:.2f})" if h_qrec else "  N/A  "
        r1_s = f" vs RRFS {r_qrec['fss20_1mm']:.4f}" if r_qrec else ""
        r5_s = f" vs RRFS {r_qrec['fss20_5mm']:.4f} (FBI {r_qrec['fbi5']:.2f})" if r_qrec else ""
        ext_s = " [ECHO-only extended]" if (h_qrec is None and r_qrec is None) else ""
        print(
            f"  {wk} | 1mm FSS20: ECHO {e1:.4f} vs HRRR {h1_s}{r1_s} | "
            f"5mm FSS20: ECHO {e5:.4f} (FBI {ef5:.2f}) vs HRRR {h5_s}{r5_s}{ext_s}",
            flush=True,
        )

    # 3) Blind Surface METAR/SWOB/Buoy Verification (head-to-head vs HRRR & RRFS + extended ECHO-only vs MADIS/SWOB)
    vs_sfc_hdr = "HRRR & RRFS" if rrfs_data else "HRRR"
    print(f"\n=== 3. BLIND SURFACE VERIFICATION (ECHO {args.version_label} vs {vs_sfc_hdr} + Extended MADIS/SWOB) ===", flush=True)
    bbox_conus = (float(lat_b.min()), float(lon_b.min()), float(lat_b.max()), float(lon_b.max()))
    for l in leads:
        vutc = init_utc + timedelta(hours=l)
        swob_rows = []
        madis_rows = []
        try:
            swob_rows = fetch_eccc_swob(bbox_conus, cycle_utc=vutc, window_min=20)
        except Exception:
            pass
        try:
            madis_rows = fetch_madis_obs(bbox_conus, vutc, datasets=("metar", "maritime"), window_min=20, cache_dir=cache_dir / "madis")
        except Exception:
            pass
        us_madis_missing = (len(madis_rows) == 0)
        if us_madis_missing:
            print(
                f"  [WARN] f{l:03d} ({vutc.strftime('%HZ')}): 0 US MADIS stations fetched "
                f"(Canada-only SWOB rows={len(swob_rows)}; surface verification is not CONUS-representative)",
                flush=True,
            )
        # P14-PREP1: Deduplicate MADIS vs SWOB co-located Canadian stations (0.02 deg bin) + (station_id, type)
        swob_bins = {
            (int(round(float(r["lat"]) / 0.02)), int(round(float(r["lon"]) / 0.02)), str(r["type"]))
            for r in swob_rows
        }
        rows = list(swob_rows)
        for r in madis_rows:
            bin_k = (int(round(float(r["lat"]) / 0.02)), int(round(float(r["lon"]) / 0.02)), str(r["type"]))
            if bin_k not in swob_bins:
                rows.append(r)
        if rows:
            best_sfc: dict[tuple[str, str], dict] = {}
            for r in rows:
                sk = (str(r.get("station_id", "")), str(r.get("type", "")))
                prev = best_sfc.get(sk)
                if prev is None or abs(float(r.get("time_s", 0.0))) < abs(float(prev.get("time_s", 0.0))):
                    best_sfc[sk] = r
            rows = list(best_sfc.values())
        if not rows:
            continue
        k = f"f{l:03d}"
        has_hrrr_lead = l in hrrr_data
        has_rrfs_lead = l in rrfs_data
        scorecard["surface"][k] = {
            "valid_utc": vutc.strftime("%HZ"),
            "echo_only": (not has_hrrr_lead and not has_rrfs_lead),
            "us_madis_missing": us_madis_missing,
        }
        idx_e = lead_to_idx[l]
        e_fields = {
            "T2m": f["t2m_mean"][idx_e].astype(np.float32),
            "Q2m": f["q2m_mean"][idx_e].astype(np.float32) * 1000.0,
            "U10m": f["u10m_mean"][idx_e].astype(np.float32),
            "V10m": f["v10m_mean"][idx_e].astype(np.float32),
        }
        h_fields = {
            "T2m": hrrr_data[l].get("t2m") if has_hrrr_lead else None,
            "Q2m": hrrr_data[l].get("q2m") if has_hrrr_lead else None,
            "U10m": hrrr_data[l].get("u10m") if has_hrrr_lead else None,
            "V10m": hrrr_data[l].get("v10m") if has_hrrr_lead else None,
        }
        r_fields = {
            "T2m": rrfs_data[l].get("t2m") if has_rrfs_lead else None,
            "Q2m": rrfs_data[l].get("q2m") if has_rrfs_lead else None,
            "U10m": rrfs_data[l].get("u10m") if has_rrfs_lead else None,
            "V10m": rrfs_data[l].get("v10m") if has_rrfs_lead else None,
        }
        hdr_sfx = "" if (has_hrrr_lead or has_rrfs_lead) else " [ECHO-only extended vs live MADIS/SWOB]"
        print(f"--- {k} (valid {vutc.strftime('%HZ')}){hdr_sfx} ---", flush=True)
        for vname in ("T2m", "Q2m", "U10m", "V10m"):
            vr = [r for r in rows if r["type"] == vname and np.isfinite(r["value"])]
            if len(vr) < 20:
                continue
            la = np.array([r["lat"] for r in vr], dtype=np.float32)
            lo = np.array([r["lon"] for r in vr], dtype=np.float32)
            ov = np.array([r["value"] for r in vr], dtype=np.float32)
            if vname == "Q2m":
                ov = ov * 1000.0
            ev, ok_e = sample_echo_pts(e_fields[vname], la, lo)
            lim = 15.0 if vname == "T2m" else (10.0 if vname == "Q2m" else 25.0)

            hv = None
            if h_fields[vname] is not None and h_tree is not None:
                dh, ih = h_tree.query(ll_to_xyz(la, lo))
                hv = h_fields[vname].ravel()[ih]
                ok = ok_e & (dh < 0.0012) & np.isfinite(ev) & np.isfinite(hv)
                ok &= (np.abs(ev - ov) < lim) & (np.abs(hv - ov) < lim)
            else:
                ok = ok_e & np.isfinite(ev) & (np.abs(ev - ov) < lim)
                if h_tree is not None:
                    dh, _ = h_tree.query(ll_to_xyz(la, lo))
                    ok &= (dh < 0.0012)

            rv = None
            ok_r = None
            if r_fields[vname] is not None and r_tree is not None:
                dr, ir = r_tree.query(ll_to_xyz(la, lo))
                rv = r_fields[vname].ravel()[ir]
                if hv is None and h_tree is None:
                    ok &= (dr < 0.0012)
                ok_r = ok & (dr < 0.0012) & np.isfinite(rv) & (np.abs(rv - ov) < lim)
            if ok.sum() < 20:
                continue
            de = ev[ok] - ov[ok]
            e_rmse, e_bias = float(np.sqrt(np.mean(de ** 2))), float(np.mean(de))
            r_rec_v = None
            if rv is not None and ok_r is not None and ok_r.sum() >= 20:
                dr_err = rv[ok_r] - ov[ok_r]
                r_rmse, r_bias = float(np.sqrt(np.mean(dr_err ** 2))), float(np.mean(dr_err))
                r_rec_v = {"rmse": round(r_rmse, 3), "bias": round(r_bias, 3)}
            if hv is not None:
                dh_err = hv[ok] - ov[ok]
                h_rmse, h_bias = float(np.sqrt(np.mean(dh_err ** 2))), float(np.mean(dh_err))
                v_entry: dict[str, Any] = {
                    "n": int(ok.sum()),
                    "echo": {"rmse": round(e_rmse, 3), "bias": round(e_bias, 3)},
                    "hrrr": {"rmse": round(h_rmse, 3), "bias": round(h_bias, 3)},
                    "delta_rmse": round(e_rmse - h_rmse, 3),
                }
                if r_rec_v is not None:
                    v_entry["rrfs"] = r_rec_v
                    v_entry["delta_rmse_rrfs"] = round(e_rmse - r_rec_v["rmse"], 3)
                scorecard["surface"][k][vname] = v_entry
                rrfs_str = f" vs RRFS {r_rec_v['rmse']:.3f} ({r_rec_v['bias']:+.3f})" if r_rec_v is not None else ""
                if r_rec_v is not None:
                    best_m = min(("ECHO", e_rmse), ("HRRR", h_rmse), ("RRFS", r_rec_v["rmse"]), key=lambda t: t[1])[0]
                    tag = "ECHO WIN!" if best_m == "ECHO" else best_m
                else:
                    tag = "ECHO WIN!" if e_rmse < h_rmse else "HRRR"
                print(
                    f"  {vname:4s} (n={int(ok.sum()):4d}) | ECHO {e_rmse:.3f} ({e_bias:+.3f}) vs HRRR {h_rmse:.3f} ({h_bias:+.3f}){rrfs_str} | dH={e_rmse - h_rmse:+.3f} ({tag})",
                    flush=True,
                )
            else:
                v_entry = {
                    "n": int(ok.sum()),
                    "echo": {"rmse": round(e_rmse, 3), "bias": round(e_bias, 3)},
                    "hrrr": None,
                    "delta_rmse": None,
                }
                if r_rec_v is not None:
                    v_entry["rrfs"] = r_rec_v
                    v_entry["delta_rmse_rrfs"] = round(e_rmse - r_rec_v["rmse"], 3)
                else:
                    v_entry["echo_only"] = True
                scorecard["surface"][k][vname] = v_entry
                rrfs_str = f" vs RRFS {r_rec_v['rmse']:.3f} ({r_rec_v['bias']:+.3f})" if r_rec_v is not None else " | [ECHO-only extended]"
                print(
                    f"  {vname:4s} (n={int(ok.sum()):4d}) | ECHO {e_rmse:.3f} ({e_bias:+.3f}) vs HRRR   N/A (   N/A){rrfs_str}",
                    flush=True,
                )
            if vname == "T2m":
                lm_v, _ = sample_echo_pts(land, la, lo)
                sw_v = sample_echo_pts(snow_swe[idx_e].astype(np.float32), la, lo)[0] if snow_swe is not None else np.zeros_like(lm_v)
                dist_v, _ = sample_echo_pts(dist_to_land_km, la, lo)
                is_buoy = np.array([str(r.get("station_id", "")).startswith("BUOY_") for r in vr], dtype=bool)
                splits = {}
                for sname, smask, min_n in [
                    ("land_snow", ok & (lm_v >= 0.5) & (sw_v >= 1.0), 10),
                    ("land_nosnow", ok & (lm_v >= 0.5) & (sw_v < 1.0), 10),
                    ("water", ok & (lm_v < 0.5), 10),
                    ("open_water", ok & (lm_v < 0.5) & is_buoy & (dist_v > 9.0), 5),
                    ("coastal_pier", ok & (lm_v < 0.5) & is_buoy & (dist_v <= 9.0), 5),
                    ("metar_on_water", ok & (lm_v < 0.5) & (~is_buoy), 5),
                ]:
                    if smask.sum() >= min_n:
                        sde = ev[smask] - ov[smask]
                        rec_sp: dict[str, Any] = {
                            "n": int(smask.sum()),
                            "echo_rmse": round(float(np.sqrt(np.mean(sde ** 2))), 2),
                            "echo_bias": round(float(np.mean(sde)), 2),
                        }
                        if hv is not None:
                            sdh = hv[smask] - ov[smask]
                            rec_sp["hrrr_rmse"] = round(float(np.sqrt(np.mean(sdh ** 2))), 2)
                            rec_sp["hrrr_bias"] = round(float(np.mean(sdh)), 2)
                        else:
                            rec_sp["hrrr_rmse"] = None
                            rec_sp["hrrr_bias"] = None
                        splits[sname] = rec_sp
                scorecard["surface"][k]["T2m_split"] = splits
                primary_keys = [sn for sn in ("land_snow", "land_nosnow", "water") if sn in splits]
                water_keys = [sn for sn in ("open_water", "coastal_pier", "metar_on_water") if sn in splits]
                if primary_keys:
                    if hv is not None:
                        sp_str = " | ".join(
                            f"{sn}(n={splits[sn]['n']}): ECHO {splits[sn]['echo_rmse']:.2f}/{splits[sn]['echo_bias']:+.2f} vs HRRR {splits[sn]['hrrr_rmse']:.2f}/{splits[sn]['hrrr_bias']:+.2f}"
                            for sn in primary_keys
                        )
                    else:
                        sp_str = " | ".join(
                            f"{sn}(n={splits[sn]['n']}): ECHO {splits[sn]['echo_rmse']:.2f}/{splits[sn]['echo_bias']:+.2f}"
                            for sn in primary_keys
                        )
                    print(f"       split: {sp_str}", flush=True)
                if water_keys:
                    if hv is not None:
                        w_str = " | ".join(
                            f"{sn}(n={splits[sn]['n']}): ECHO {splits[sn]['echo_rmse']:.2f}/{splits[sn]['echo_bias']:+.2f} vs HRRR {splits[sn]['hrrr_rmse']:.2f}/{splits[sn]['hrrr_bias']:+.2f}"
                            for sn in water_keys
                        )
                    else:
                        w_str = " | ".join(
                            f"{sn}(n={splits[sn]['n']}): ECHO {splits[sn]['echo_rmse']:.2f}/{splits[sn]['echo_bias']:+.2f}"
                            for sn in water_keys
                        )
                    print(f"       water_split (>9km/<=9km/METAR): {w_str}", flush=True)

    # 4) CONUS Diurnal Surface Energy Balance & PBL Diagnostic Table (v5.3.2 Hourly SEB vs HRRR Zarr)
    if "hfx_mean" in f and "lhfx_mean" in f and "pblh_mean" in f:
        print("\n=== 4. CONUS DIURNAL FLUX, RADIATION & PBLH DIAGNOSTICS (ECHO vs HRRR) ===", flush=True)
        has_swd = "sw_down_mean" in f
        has_tskin = "t_skin_mean" in f
        has_swe = "snow_swe_mean" in f

        seb_leads = sorted({h for h in (3, 6, 9, 10, 11, 12, 13, 14, 15, 18, *leads) if h in lead_to_idx})

        lat_s = lat[::4, ::4]
        lon_s = lon[::4, ::4]
        lm_s = land[::4, ::4]
        in_conus_e = (lat_s >= 25.0) & (lat_s <= 49.0) & (lon_s >= -124.0) & (lon_s <= -68.0)
        c_land = in_conus_e & (lm_s >= 0.5)
        c_wat = in_conus_e & (lm_s < 0.5)
        c_e = c_land & (lon_s >= -90.0)
        c_c = c_land & (lon_s >= -105.0) & (lon_s < -90.0)
        c_w = c_land & (lon_s < -105.0)

        # Map HRRR grid onto ECHO subsampled CONUS grid once for domain-clipped SEB & [NOSNOW_COMMON] intersection
        idx_hs: np.ndarray | None = None
        in_h_s: np.ndarray | None = None
        if h_tree is not None:
            d_hs, idx_hs_flat = h_tree.query(ll_to_xyz(lat_s.ravel(), lon_s.ravel()))
            idx_hs = idx_hs_flat.reshape(lat_s.shape)
            in_h_s = (d_hs.reshape(lat_s.shape) < 0.0012)

        def _safe_mean(arr: np.ndarray | None, mask: np.ndarray, nd: int) -> float | None:
            if arr is None or not np.any(mask):
                return None
            vals = arr[mask]
            vals = vals[np.isfinite(vals)]
            return round(float(np.mean(vals)), nd) if vals.size > 0 else None

        def _fmt(val: float | None, spec: str, width: int) -> str:
            return format(val, spec) if val is not None else "N/A".rjust(width)

        def _seb_stats(
            swd: np.ndarray | None,
            hfx: np.ndarray | None,
            lhfx: np.ndarray | None,
            pblh: np.ndarray | None,
            t2c: np.ndarray | None,
            q2g: np.ndarray | None,
            ts_t2: np.ndarray | None,
            mask: np.ndarray,
        ) -> dict[str, float | None]:
            return {
                "sw_dn": _safe_mean(swd, mask, 1),
                "hfx": _safe_mean(hfx, mask, 1),
                "lhfx": _safe_mean(lhfx, mask, 1),
                "pblh": _safe_mean(pblh, mask, 1),
                "t2m_c": _safe_mean(t2c, mask, 2),
                "q2m_gkg": _safe_mean(q2g, mask, 3),
                "ts_minus_t2": _safe_mean(ts_t2, mask, 2),
            }

        def _sample_hrrr_on_s(arr: np.ndarray | None) -> np.ndarray | None:
            if arr is None or idx_hs is None:
                return None
            return arr.ravel()[idx_hs]

        scorecard["diurnal_diag"] = {}
        scorecard["seb_vs_hrrr"] = {}
        hrrr_land_cache: dict[str, np.ndarray | None] = {"land": None}
        hrrr_seb_by_lead: dict[int, dict[str, np.ndarray]] = {}
        for l in seb_leads:
            if l > hrrr_max_lead:
                continue
            hs = fetch_hrrr_seb_hour(init_utc, l, cache_dir, land_cache=hrrr_land_cache)
            if hs is not None:
                hrrr_seb_by_lead[l] = hs

        print(f"  -- 4A. ECHO CONUS Summary (f{seb_leads[0]:03d}..f{seb_leads[-1]:03d}) --", flush=True)
        print("  lead(UTC) |  SW_dn HFX_land LHFX_land PBLH_land  Ts-T2 | HFX_E HFX_C HFX_W |  T2m_E  T2m_C  T2m_W | Q2m_land | HFX_wat PBLH_wat", flush=True)
        for l in seb_leads:
            idx_e = lead_to_idx[l]
            vutc = init_utc + timedelta(hours=l)
            hfx = f["hfx_mean"][idx_e, ::4, ::4].astype(np.float32)
            lhfx = f["lhfx_mean"][idx_e, ::4, ::4].astype(np.float32)
            pblh = f["pblh_mean"][idx_e, ::4, ::4].astype(np.float32)
            t2k = f["t2m_mean"][idx_e, ::4, ::4].astype(np.float32)
            t2c = t2k - np.float32(273.15)
            q2g = f["q2m_mean"][idx_e, ::4, ::4].astype(np.float32) * np.float32(1000.0)
            swd = f["sw_down_mean"][idx_e, ::4, ::4].astype(np.float32) if has_swd else None
            ts_t2 = (f["t_skin_mean"][idx_e, ::4, ::4].astype(np.float32) - t2k) if has_tskin else None
            swe_s = f["snow_swe_mean"][idx_e, ::4, ::4].astype(np.float32) if has_swe else np.zeros_like(lm_s)
            c_snow = c_land & (swe_s >= np.float32(1.0))
            c_nosnow = c_land & (swe_s < np.float32(1.0))

            rec = {
                "valid_utc": vutc.strftime("%HZ"),
                "sw_down_land": _safe_mean(swd, c_land, 1),
                "hfx_land": _safe_mean(hfx, c_land, 1),
                "lhfx_land": _safe_mean(lhfx, c_land, 1),
                "pblh_land": _safe_mean(pblh, c_land, 1),
                "ts_minus_t2_land": _safe_mean(ts_t2, c_land, 2),
                "hfx_east": _safe_mean(hfx, c_e, 1),
                "hfx_cent": _safe_mean(hfx, c_c, 1),
                "hfx_west": _safe_mean(hfx, c_w, 1),
                "t2m_east_c": _safe_mean(t2c, c_e, 2),
                "t2m_cent_c": _safe_mean(t2c, c_c, 2),
                "t2m_west_c": _safe_mean(t2c, c_w, 2),
                "q2m_land_gkg": _safe_mean(q2g, c_land, 3),
                "hfx_wat": _safe_mean(hfx, c_wat, 1),
                "pblh_wat": _safe_mean(pblh, c_wat, 1),
            }
            scorecard["diurnal_diag"][f"f{l:03d}"] = rec
            print(
                f"  f{l:03d} ({rec['valid_utc']}) | {_fmt(rec['sw_down_land'], '6.1f', 6)} {_fmt(rec['hfx_land'], '+8.1f', 8)} "
                f"{_fmt(rec['lhfx_land'], '+9.1f', 9)} {_fmt(rec['pblh_land'], '9.1f', 9)} {_fmt(rec['ts_minus_t2_land'], '+6.2f', 6)} | "
                f"{_fmt(rec['hfx_east'], '+5.1f', 5)} {_fmt(rec['hfx_cent'], '+5.1f', 5)} {_fmt(rec['hfx_west'], '+5.1f', 5)} | "
                f"{_fmt(rec['t2m_east_c'], '+6.2f', 6)} {_fmt(rec['t2m_cent_c'], '+6.2f', 6)} {_fmt(rec['t2m_west_c'], '+6.2f', 6)} | "
                f"{_fmt(rec['q2m_land_gkg'], '8.3f', 8)} | {_fmt(rec['hfx_wat'], '+7.1f', 7)} {_fmt(rec['pblh_wat'], '8.1f', 8)}",
                flush=True,
            )

            c_land_cmp = (c_land & in_h_s) if in_h_s is not None else c_land
            c_e_cmp = c_land_cmp & (lon_s >= -90.0)
            c_c_cmp = c_land_cmp & (lon_s >= -105.0) & (lon_s < -90.0)
            c_w_cmp = c_land_cmp & (lon_s < -105.0)
            c_snow_cmp = c_land_cmp & (swe_s >= np.float32(1.0))
            c_nosnow_cmp = c_land_cmp & (swe_s < np.float32(1.0))
            e_reg = {
                "all_land": _seb_stats(swd, hfx, lhfx, pblh, t2c, q2g, ts_t2, c_land_cmp),
                "east": _seb_stats(swd, hfx, lhfx, pblh, t2c, q2g, ts_t2, c_e_cmp),
                "cent": _seb_stats(swd, hfx, lhfx, pblh, t2c, q2g, ts_t2, c_c_cmp),
                "west": _seb_stats(swd, hfx, lhfx, pblh, t2c, q2g, ts_t2, c_w_cmp),
                "snow": _seb_stats(swd, hfx, lhfx, pblh, t2c, q2g, ts_t2, c_snow_cmp),
                "nosnow": _seb_stats(swd, hfx, lhfx, pblh, t2c, q2g, ts_t2, c_nosnow_cmp),
            }
            h_reg: dict[str, dict[str, float | None]] = {}
            hs = hrrr_seb_by_lead.get(l)
            f_snow_e_pct = round(100.0 * float(np.sum(c_snow_cmp)) / max(1, int(np.sum(c_land_cmp))), 2)
            f_snow_h_pct: float | None = None
            f_ns_common_pct: float | None = None
            if hs is not None and h_lat is not None and h_lon is not None and idx_hs is not None and in_h_s is not None:
                hlm = hs.get("land")
                hswe = hs.get("swe")
                ht2k = hs.get("t2m")
                ht2c = (ht2k - np.float32(273.15)) if ht2k is not None else None
                hts_t2 = (hs["t_skin"] - ht2k) if ("t_skin" in hs and ht2k is not None) else None

                # Clip HRRR SEB & snow footprint to the overlapping ECHO+HRRR CONUS domain so regional
                # domains (e.g. ne_pacific_2km, southern_plains_2km) never average out-of-domain states.
                in_conus_common = in_conus_e & in_h_s
                h_land_on_e = (_sample_hrrr_on_s(hlm) >= np.float32(0.5)) if (hlm is not None and hlm.shape == h_lat.shape) else None
                h_swe_on_e = _sample_hrrr_on_s(hswe)
                h_land_s = in_conus_common & (h_land_on_e if h_land_on_e is not None else True)
                h_e_s = h_land_s & (lon_s >= -90.0)
                h_c_s = h_land_s & (lon_s >= -105.0) & (lon_s < -90.0)
                h_w_s = h_land_s & (lon_s < -105.0)
                h_snow_s = h_land_s & (h_swe_on_e >= np.float32(1.0)) if h_swe_on_e is not None else np.zeros_like(h_land_s)
                h_nosnow_s = h_land_s & (h_swe_on_e < np.float32(1.0)) if h_swe_on_e is not None else h_land_s

                c_ns_common, f_snow_e_pct, f_snow_h_pct, f_ns_common_pct = compute_common_snowfree_mask(
                    c_land_cmp, swe_s, h_land_on_e, h_swe_on_e, in_common_domain=in_conus_common,
                )
                e_reg["nosnow_common"] = _seb_stats(swd, hfx, lhfx, pblh, t2c, q2g, ts_t2, c_ns_common)

                h_dswrf_s = _sample_hrrr_on_s(hs.get("dswrf"))
                h_hfx_s = _sample_hrrr_on_s(hs.get("hfx"))
                h_lhfx_s = _sample_hrrr_on_s(hs.get("lhfx"))
                h_pblh_s = _sample_hrrr_on_s(hs.get("pblh"))
                h_t2c_s = _sample_hrrr_on_s(ht2c)
                h_q2m_s = _sample_hrrr_on_s(hs.get("q2m"))
                h_ts_t2_s = _sample_hrrr_on_s(hts_t2)
                h_reg = {
                    "all_land": _seb_stats(h_dswrf_s, h_hfx_s, h_lhfx_s, h_pblh_s, h_t2c_s, h_q2m_s, h_ts_t2_s, h_land_s),
                    "east": _seb_stats(h_dswrf_s, h_hfx_s, h_lhfx_s, h_pblh_s, h_t2c_s, h_q2m_s, h_ts_t2_s, h_e_s),
                    "cent": _seb_stats(h_dswrf_s, h_hfx_s, h_lhfx_s, h_pblh_s, h_t2c_s, h_q2m_s, h_ts_t2_s, h_c_s),
                    "west": _seb_stats(h_dswrf_s, h_hfx_s, h_lhfx_s, h_pblh_s, h_t2c_s, h_q2m_s, h_ts_t2_s, h_w_s),
                    "snow": _seb_stats(h_dswrf_s, h_hfx_s, h_lhfx_s, h_pblh_s, h_t2c_s, h_q2m_s, h_ts_t2_s, h_snow_s),
                    "nosnow": _seb_stats(h_dswrf_s, h_hfx_s, h_lhfx_s, h_pblh_s, h_t2c_s, h_q2m_s, h_ts_t2_s, h_nosnow_s),
                    "nosnow_common": _seb_stats(h_dswrf_s, h_hfx_s, h_lhfx_s, h_pblh_s, h_t2c_s, h_q2m_s, h_ts_t2_s, c_ns_common),
                }
            else:
                e_reg["nosnow_common"] = e_reg["nosnow"]

            scorecard["seb_vs_hrrr"][f"f{l:03d}"] = {
                "valid_utc": vutc.strftime("%HZ"),
                "f_snow_echo_pct": f_snow_e_pct,
                "f_snow_hrrr_pct": f_snow_h_pct,
                "f_nosnow_common_pct": f_ns_common_pct,
                "echo": e_reg,
                "hrrr": h_reg if h_reg else None,
            }

        # Print Section 4B side-by-side Regional (E/C/W) & Snow/Nosnow/Nosnow-Common SEB comparison vs HRRR
        print("\n  -- 4B. Regional (E/C/W) & Snow/Nosnow Diurnal SEB: ECHO vs HRRR --", flush=True)
        print("  [SNOW FOOTPRINT (% of CONUS land): f_snow_E vs f_snow_H & intersected f_nosnow_common]", flush=True)
        for l in seb_leads:
            entry = scorecard["seb_vs_hrrr"][f"f{l:03d}"]
            fse = entry.get("f_snow_echo_pct")
            fsh = entry.get("f_snow_hrrr_pct")
            fnc = entry.get("f_nosnow_common_pct")
            print(
                f"    f{l:03d} ({entry['valid_utc']}) | f_snow_E={_fmt(fse, '5.1f', 5)}%  vs  f_snow_H={_fmt(fsh, '5.1f', 5)}%  "
                f"| f_nosnow_common={_fmt(fnc, '5.1f', 5)}%",
                flush=True,
            )
        for reg_key, reg_label in (
            ("all_land", "CONUS LAND ALL"),
            ("east", "EAST (lon >= -90)"),
            ("cent", "CENTRAL (-105 <= lon < -90)"),
            ("west", "WEST (lon < -105)"),
            ("snow", "SNOW (SWE >= 1 kg/m2)"),
            ("nosnow", "SNOW-FREE (own SWE < 1 kg/m2)"),
            ("nosnow_common", "NOSNOW_COMMON (both SWE < 1 kg/m2, Simpson-free)"),
        ):
            print(f"  [{reg_label}]", flush=True)
            print("    lead(UTC) |     SW_dn (E / H) |       HFX (E / H) |      LHFX (E / H) |      PBLH (E / H) |       T2m (E / H) |      Q2m (E / H) |     Ts-T2 (E / H)", flush=True)
            for l in seb_leads:
                entry = scorecard["seb_vs_hrrr"][f"f{l:03d}"]
                er = entry["echo"][reg_key]
                hr = entry["hrrr"][reg_key] if (entry["hrrr"] is not None and reg_key in entry["hrrr"]) else {}
                print(
                    f"    f{l:03d} ({entry['valid_utc']}) | "
                    f"{_fmt(er.get('sw_dn'), '6.1f', 6)} / {_fmt(hr.get('sw_dn'), '6.1f', 6)} | "
                    f"{_fmt(er.get('hfx'), '+6.1f', 6)} / {_fmt(hr.get('hfx'), '+6.1f', 6)} | "
                    f"{_fmt(er.get('lhfx'), '+6.1f', 6)} / {_fmt(hr.get('lhfx'), '+6.1f', 6)} | "
                    f"{_fmt(er.get('pblh'), '6.1f', 6)} / {_fmt(hr.get('pblh'), '6.1f', 6)} | "
                    f"{_fmt(er.get('t2m_c'), '+6.2f', 6)} / {_fmt(hr.get('t2m_c'), '+6.2f', 6)} | "
                    f"{_fmt(er.get('q2m_gkg'), '5.2f', 5)} / {_fmt(hr.get('q2m_gkg'), '5.2f', 5)} | "
                    f"{_fmt(er.get('ts_minus_t2'), '+5.2f', 5)} / {_fmt(hr.get('ts_minus_t2'), '+5.2f', 5)}",
                    flush=True,
                )

    f.close()
    Path(args.out_json).write_text(json.dumps(scorecard, indent=2) + "\n")
    print(f"\n[v53-score] Saved JSON scorecard -> {args.out_json}", flush=True)
    plot_dashboard(scorecard, Path(args.out_png), version_label=args.version_label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
