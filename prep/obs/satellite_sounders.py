"""Public GNSS-RO (COSMIC-2) and microwave sounder (ATMS/GMI) observation fetchers."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import ssl
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import numpy as np

try:
    from netCDF4 import Dataset as _NC4Dataset
except ImportError:
    _NC4Dataset = None

_FACADE: Any = None


def _facade() -> Any:
    global _FACADE
    if _FACADE is None:
        import importlib
        if __package__ and __package__.startswith("prep."):
            _FACADE = importlib.import_module("prep.fetch_obs")
        else:
            _prep = str(Path(__file__).resolve().parent.parent)
            if _prep not in sys.path:
                sys.path.insert(0, _prep)
            _FACADE = importlib.import_module("fetch_obs")
    return _FACADE


def _http_get(*args: Any, **kwargs: Any) -> Any:
    return _facade()._http_get(*args, **kwargs)


def _parse_iso_utc(ts: str | None) -> datetime | None:
    return _facade()._parse_iso_utc(ts)


def dewpoint_to_qv(td_c: float, p_pa: float = 101325.0) -> float:
    return _facade().dewpoint_to_qv(td_c, p_pa)


def altim_hpa_to_station_pa(altim_hpa: float, elev_m: float) -> float:
    return _facade().altim_hpa_to_station_pa(altim_hpa, elev_m)


def mslp_pa_to_station_pa(mslp_pa: float, elev_m: float, temp_k: float | None = None) -> float:
    return _facade().mslp_pa_to_station_pa(mslp_pa, elev_m, temp_k)


def qc_surface_obs_rows(*args: Any, **kwargs: Any) -> Any:
    return _facade().qc_surface_obs_rows(*args, **kwargs)


def _wind_to_ms(val: float, uom: str | None) -> float:
    return _facade()._wind_to_ms(val, uom)


def _pres_to_pa(val: float, uom: str | None) -> float:
    return _facade()._pres_to_pa(val, uom)


def _pressure_hpa_to_msl_m(p_hpa: float) -> float:
    return _facade()._pressure_hpa_to_msl_m(p_hpa)


def _msl_m_to_pressure_hpa(z_m: float) -> float:
    return _facade()._msl_m_to_pressure_hpa(z_m)


def reduce_marine_wind_to_10m(*args: Any, **kwargs: Any) -> Any:
    return _facade().reduce_marine_wind_to_10m(*args, **kwargs)


def list_goes_s3_keys(bucket: str, prefix: str, *, timeout: int = 12) -> list[str]:
    return _facade().list_goes_s3_keys(bucket, prefix, timeout=timeout)


def build_goes_s3_object_url(bucket: str, key: str) -> str:
    return _facade().build_goes_s3_object_url(bucket, key)


_HTTP_HEADERS = {"User-Agent": "ECHO-NWP/1.0 (+https://github.com/echo-nwp)"}
_DEAD_S3_BUCKETS = frozenset({"noaa-nesdis-ro-pds"})


# =============================================================================
# Public Satellite Sounder Fetchers:
#   1. UCAR COSMIC-2 / NOAA NESDIS GPS-RO Bending-Angle Profiles (`obs_type = GPSRO`)
#   2. Polar-Orbiter Microwave Sounders: NOAA JPSS ATMS / GPM GMI (`obs_type = MW_TB`)
# =============================================================================
# Live public AWS S3 bucket for GNSS-RO (noaa-nesdis-ro-pds does not exist)
GPSRO_S3_BUCKET = "gnss-ro-data"
UCAR_COSMIC2_BASE = "https://data.cosmic.ucar.edu/gnss-ro/cosmic2"
NOAA_JPSS_S3_BUCKET = "noaa-jpss"

_GPSRO_KEY_TS_RE = re.compile(r"\.(\d{4})\.(\d{3})\.(\d{2})\.(\d{2})\.")
_JPSS_KEY_TS_RE = re.compile(r"_d(\d{8})_t(\d{6})")

# Canonical ECHO Microwave Sounder channels (matching src/io/satellite_ops.hpp MicrowaveSounderOp):
#   channel_id (stored in CSV col 3 `z_m`) -> metadata & native ATMS / GMI 1-based channel mapping
# GPM GMI L1C S1/Tc channels are 1=10.65V, 2=10.65H, 3=18.7V, 4=18.7H, 5=23.8V, 6=36.64V,
# 7=36.64H, 8=89.0V, 9=89.0H; S2/Tc channels are 10=166V, 11=166H, 12=183.31+-3V, 13=183.31+-7V.
# Therefore GMI ch 5 -> ECHO ch 0 (23.8 GHz), GMI has no 31.4 GHz (None -> ECHO ch 1),
# GMI ch 8 -> ECHO ch 4 (89.0 GHz), and GMI S2 ch 12 (S2/Tc[:,:,2]) -> ECHO ch 5 (183.3+-3 GHz).
MW_CHANNEL_TABLE: dict[int, dict[str, Any]] = {
    0: {"freq_ghz": 23.8,  "atms_ch": 1,  "gmi_ch": 5,    "sigma_tb": 2.0, "desc": "23.8 GHz WV/TPW"},
    1: {"freq_ghz": 31.4,  "atms_ch": 2,  "gmi_ch": None, "sigma_tb": 2.5, "desc": "31.4 GHz window/CLW"},
    2: {"freq_ghz": 52.8,  "atms_ch": 5,  "gmi_ch": None, "sigma_tb": 1.2, "desc": "52.8 GHz lower-trop O2 T"},
    3: {"freq_ghz": 53.6,  "atms_ch": 6,  "gmi_ch": None, "sigma_tb": 0.8, "desc": "53.6 GHz mid-trop O2 T"},
    4: {"freq_ghz": 89.0,  "atms_ch": 16, "gmi_ch": 8,    "sigma_tb": 3.0, "desc": "89.0 GHz ice/precip scattering"},
    5: {"freq_ghz": 183.3, "atms_ch": 20, "gmi_ch": 12,   "sigma_tb": 2.5, "desc": "183.3+-3 GHz upper-trop WV/ice"},
}
_ATMS_CH_TO_ECHO: dict[int, int] = {
    int(v["atms_ch"]): cid for cid, v in MW_CHANNEL_TABLE.items() if v["atms_ch"] is not None
}
_GMI_CH_TO_ECHO: dict[int, int] = {
    int(v["gmi_ch"]): cid for cid, v in MW_CHANNEL_TABLE.items() if v["gmi_ch"] is not None
}
_NESDIS_ATMS_BUCKETS: dict[str, str] = {
    "NOAA20": "noaa-nesdis-n20-pds",
    "NOAA21": "noaa-nesdis-n21-pds",
    "SNPP":   "noaa-nesdis-snpp-pds",
}
_JPSS_SAT_PREFIXES: dict[str, str] = {
    "NOAA20": "ATMS-SDR",
    "NOAA21": "ATMS-SDR",
    "SNPP":   "ATMS-SDR",
}


def compute_gpsro_sigma(impact_height_m: float, bending_angle_rad: float) -> float:
    """Compute GPS-RO bending-angle observation error std [rad] (multipath-inflated below 10 km)."""
    z = max(0.0, float(impact_height_m))
    alpha = abs(float(bending_angle_rad))
    trop_frac = max(0.0, (10000.0 - z) / 10000.0)
    rel_err = 0.01 + 0.09 * (trop_frac ** 2)
    return max(1.0e-5, rel_err * alpha)


def build_gpsro_s3_prefixes(cycle_utc: datetime) -> list[str]:
    """Return candidate public NOAA NESDIS Open Data S3 prefixes for COSMIC-2 atmPrf/wetPf2."""
    cyc = cycle_utc.astimezone(timezone.utc)
    yr = cyc.year
    doy = cyc.timetuple().tm_yday
    return [
        f"COSMIC2/nrt/{yr}/{doy:03d}/atmPrf/",
        f"COSMIC2/nrt/{yr}/{doy:03d}/wetPf2/",
        f"COSMIC2/provisional/{yr}/{doy:03d}/atmPrf/",
        f"COSMIC2/provisional/{yr}/{doy:03d}/wetPf2/",
    ]


def build_ucar_cosmic2_url(cycle_utc: datetime, product: str = "atmPrf") -> str:
    """Build UCAR CDAAC public COSMIC-2 Level-2 profile directory URL."""
    cyc = cycle_utc.astimezone(timezone.utc)
    return f"{UCAR_COSMIC2_BASE}/nrt/level2/{cyc.year}/{cyc.timetuple().tm_yday:03d}/{product}/"


def _parse_gpsro_key_utc(key: str) -> datetime | None:
    m = _GPSRO_KEY_TS_RE.search(key)
    if not m:
        return None
    yr, doy, hh, mm = (int(g) for g in m.groups())
    try:
        return datetime.strptime(f"{yr}{doy:03d}{hh:02d}{mm:02d}", "%Y%j%H%M").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def parse_gpsro_profile(
    profile: dict[str, Any],
    bbox: tuple[float, float, float, float],
    *,
    cycle_utc: datetime | None = None,
    max_age_s: float = 10800.0,
    min_height_m: float = 500.0,
    max_height_m: float = 45000.0,
    thin_dz_m: float = 600.0,
    min_quality: float = 50.0,
) -> list[dict[str, Any]]:
    """Parse one GPS-RO occultation profile dict into thinned ECHO 12-col CSV rows (`type = GPSRO`).

    CSV schema mapping for `obs_type = GPSRO`:
      - `station_id` (col 0): `GPSRO_<occ_id>` (groups full occultation profile for holdout)
      - `lat`        (col 1): tangent-point latitude [deg]
      - `lon`        (col 2): tangent-point longitude [deg]
      - `z_m`        (col 3): `impact_height_m` [m] (impact parameter minus Earth curvature radius)
      - `type`       (col 4): `"GPSRO"`
      - `value`      (col 5): `bending_angle_rad` [rad]
      - `error_std`  (col 6): `sigma_ro` [rad]
      - `land_mask`  (col 7): `0.0` or `1.0` (default `1.0`)
      - `time_s`     (col 9): offset from `cycle_utc` [s]
      - `quality`    (col 10): profile quality `[0..100]`
      - `aux_param`  (col 11): occultation azimuth / zenith angle [deg]
    """
    lat_min, lon_min, lat_max, lon_max = bbox
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None

    bad_flag = profile.get("bad", 0)
    try:
        if bad_flag is not None and int(float(bad_flag)) != 0:
            return []
    except (TypeError, ValueError):
        pass

    time_s = float(profile.get("time_s", 0.0))
    ts_raw = profile.get("valid_utc") or profile.get("obs_time")
    if target_utc is not None and ts_raw is not None:
        odt = _parse_iso_utc(str(ts_raw))
        if odt is not None:
            time_s = (odt - target_utc).total_seconds()
    if abs(time_s) > max_age_s:
        return []

    # Resolve impact height [m] (supports impact_height_m, impact_param_m - r_curv_m, or msl_alt)
    h_raw = profile.get("impact_height_m")
    if h_raw is None:
        h_raw = profile.get("Impact_height")
    if h_raw is None and profile.get("Impact_parm") is not None and profile.get("r_curv_m") is not None:
        ip = np.asarray(profile["Impact_parm"], dtype=np.float64)
        rc = float(profile["r_curv_m"])
        # Handle km vs m consistently
        if np.any(np.isfinite(ip)) and float(np.nanmax(ip)) < 20000.0:
            ip = ip * 1000.0
        if rc < 20000.0:
            rc = rc * 1000.0
        h_raw = ip - rc
    if h_raw is None:
        h_raw = profile.get("MSL_alt")
    if h_raw is None:
        return []

    a_raw = profile.get("bending_angle_rad")
    if a_raw is None:
        a_raw = profile.get("Bend_ang")
    if a_raw is None:
        a_raw = profile.get("bending_angle")
    if a_raw is None:
        return []

    h_arr = np.asarray(h_raw, dtype=np.float64).ravel()
    a_arr = np.asarray(a_raw, dtype=np.float64).ravel()
    n = min(h_arr.size, a_arr.size)
    if n == 0:
        return []
    h_arr = h_arr[:n]
    a_arr = a_arr[:n]

    # Auto-convert km -> m when profile heights are given in km (typical in UCAR atmPrf/wetPf2)
    fin_h = h_arr[np.isfinite(h_arr) & (h_arr > -10.0) & (h_arr < 2.0e5)]
    if fin_h.size > 0 and float(np.nanmax(fin_h)) <= 120.0:
        h_arr = h_arr * 1000.0

    lat_raw = profile.get("lat", profile.get("Lat", profile.get("MSL_lat")))
    lon_raw = profile.get("lon", profile.get("Lon", profile.get("MSL_lon")))
    if lat_raw is None or lon_raw is None:
        return []
    lat_arr = np.broadcast_to(np.asarray(lat_raw, dtype=np.float64).ravel(), (n,)) if np.asarray(lat_raw).size == 1 else np.asarray(lat_raw, dtype=np.float64).ravel()[:n]
    lon_arr = np.broadcast_to(np.asarray(lon_raw, dtype=np.float64).ravel(), (n,)) if np.asarray(lon_raw).size == 1 else np.asarray(lon_raw, dtype=np.float64).ravel()[:n]
    lon_arr = ((lon_arr + 180.0) % 360.0) - 180.0

    sig_raw = profile.get("sigma_ro")
    sig_arr = (
        np.broadcast_to(np.asarray(sig_raw, dtype=np.float64).ravel(), (n,))
        if (sig_raw is not None and np.asarray(sig_raw).size == 1)
        else (np.asarray(sig_raw, dtype=np.float64).ravel()[:n] if sig_raw is not None else None)
    )

    qual_raw = profile.get("quality", profile.get("L2_qual", 100.0))
    qual_arr = (
        np.broadcast_to(np.asarray(qual_raw, dtype=np.float64).ravel(), (n,))
        if np.asarray(qual_raw).size == 1
        else np.asarray(qual_raw, dtype=np.float64).ravel()[:n]
    )

    aux_raw = profile.get("azimuth_deg", profile.get("Azim", profile.get("zenith_deg", 0.0)))
    aux_arr = (
        np.broadcast_to(np.asarray(aux_raw, dtype=np.float64).ravel(), (n,))
        if np.asarray(aux_raw).size == 1
        else np.asarray(aux_raw, dtype=np.float64).ravel()[:n]
    )
    lmask = float(profile.get("land_mask", 1.0))

    occ_id = str(profile.get("occ_id") or profile.get("station_id") or "C2_0000").strip()
    sid = occ_id if occ_id.startswith("GPSRO_") else f"GPSRO_{occ_id}"

    # Sort ascending by impact height and thin vertically by thin_dz_m
    order = np.argsort(h_arr)
    rows: list[dict[str, Any]] = []
    last_h = -1.0e9
    for idx in order:
        h_m = float(h_arr[idx])
        alpha = float(a_arr[idx])
        la = float(lat_arr[idx])
        lo = float(lon_arr[idx])
        qv = float(qual_arr[idx]) if idx < qual_arr.size else 100.0
        az = float(aux_arr[idx]) if idx < aux_arr.size else 0.0
        if not (math.isfinite(h_m) and math.isfinite(alpha) and math.isfinite(la) and math.isfinite(lo)):
            continue
        if not (lat_min <= la <= lat_max and lon_min <= lo <= lon_max):
            continue
        if not (min_height_m <= h_m <= max_height_m):
            continue
        if not (1.0e-6 <= alpha <= 0.10):
            continue
        if not math.isfinite(qv) or qv < min_quality:
            continue
        if h_m - last_h < max(0.0, float(thin_dz_m)):
            continue
        if sig_arr is not None and idx < sig_arr.size and math.isfinite(float(sig_arr[idx])) and float(sig_arr[idx]) > 0.0:
            s_ro = float(sig_arr[idx])
        else:
            s_ro = compute_gpsro_sigma(h_m, alpha)
        az_use = (az % 360.0) if math.isfinite(az) else 0.0
        rows.append({
            "station_id": sid,
            "lat": la,
            "lon": lo,
            "z_m": h_m,
            "type": "GPSRO",
            "value": alpha,
            "error_std": s_ro,
            "land_mask": lmask,
            "time_s": time_s,
            "quality": min(100.0, max(0.0, qv)),
            "aux_param": az_use,
            "source": "GPSRO",
        })
        last_h = h_m
    return rows


def parse_gpsro_netcdf_dataset(
    ds: Any,
    bbox: tuple[float, float, float, float],
    *,
    cycle_utc: datetime | None = None,
    occ_id: str | None = None,
    max_age_s: float = 10800.0,
    thin_dz_m: float = 600.0,
    min_quality: float = 50.0,
) -> list[dict[str, Any]]:
    """Parse an opened UCAR COSMIC-2 / NOAA NESDIS `atmPrf` or `wetPf2` NetCDF dataset."""
    vs = ds.variables

    def _get_var(*names: str) -> np.ndarray | None:
        for nm in names:
            if nm in vs:
                raw = vs[nm][:]
                arr = np.asarray(raw.filled(np.nan) if np.ma.isMaskedArray(raw) else raw, dtype=np.float64)
                return np.where(np.abs(arr) > 1.0e15, np.nan, arr)
        return None

    def _get_attr(*names: str, default: Any = None) -> Any:
        for nm in names:
            v = getattr(ds, nm, None)
            if v is not None:
                return v
        return default

    prof: dict[str, Any] = {
        "occ_id": occ_id or str(_get_attr("occ_id", "fileStamp", "conId", default="C2")),
        "bad": _get_attr("bad", default=0),
        "lat": _get_var("Lat", "lat", "MSL_lat") if _get_var("Lat", "lat", "MSL_lat") is not None else _get_attr("lat", "Lat"),
        "lon": _get_var("Lon", "lon", "MSL_lon") if _get_var("Lon", "lon", "MSL_lon") is not None else _get_attr("lon", "Lon"),
        "impact_height_m": _get_var("Impact_height", "impact_height_m", "impact_height"),
        "Impact_parm": _get_var("Impact_parm", "impact_parm", "impact_param_m"),
        "r_curv_m": _get_attr("rfict", "R_curv", "r_curv_m", default=6371000.0),
        "MSL_alt": _get_var("MSL_alt", "z_m", "alt"),
        "bending_angle_rad": _get_var("Bend_ang", "bending_angle_rad", "bending_angle", "Bend_ang_opt"),
        "sigma_ro": _get_var("Bend_ang_err", "sigma_ro"),
        "quality": _get_var("L2_qual", "quality") if _get_var("L2_qual", "quality") is not None else _get_attr("quality", default=100.0),
        "azimuth_deg": _get_var("Azim", "azimuth_deg") if _get_var("Azim", "azimuth_deg") is not None else _get_attr("azim", "azimuth_deg", default=0.0),
    }

    yr = _get_attr("year")
    mo = _get_attr("month")
    dy = _get_attr("day")
    hr = _get_attr("hour")
    mn = _get_attr("minute", default=0)
    sc = _get_attr("second", default=0)
    if yr is not None and mo is not None and dy is not None and hr is not None:
        try:
            odt = datetime(int(yr), int(mo), int(dy), int(hr), int(mn), int(float(sc)), tzinfo=timezone.utc)
            prof["valid_utc"] = odt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass
    elif _get_attr("valid_utc") is not None:
        prof["valid_utc"] = str(_get_attr("valid_utc"))

    return parse_gpsro_profile(
        prof, bbox, cycle_utc=cycle_utc, max_age_s=max_age_s,
        thin_dz_m=thin_dz_m, min_quality=min_quality,
    )


def fetch_gpsro_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    *,
    window_min: int = 180,
    thin_dz_m: float = 600.0,
    min_quality: float = 50.0,
    local_files: list[str | Path] | None = None,
    cache_dir: str | Path | None = None,
    timeout: int = 15,
    dataset_cls: Any = None,
    max_files: int = 40,
    allow_ucar_tarball: bool = False,
    max_ucar_tarball_mb: float = 250.0,
) -> list[dict[str, Any]]:
    """Fetch public UCAR COSMIC-2 / NOAA GNSS-RO bending-angle profiles (`obs_type = GPSRO`).

    Supports deterministic offline ingestion via `local_files` (NetCDF `.nc`, `.npz`, or `.json`),
    fast public AWS S3 lookup (`GPSRO_S3_BUCKET`, skipping known-dead buckets immediately), and
    pre-staged local UCAR CDAAC tarballs. Downloading an uncached monolithic ~1.8 GB UCAR daily
    tarball is disabled by default (`allow_ucar_tarball=False`) and size-guarded by
    `max_ucar_tarball_mb` so fast ATMS ingestion is never blocked.
    """
    import tempfile

    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else datetime.now(timezone.utc)
    max_age_s = float(window_min) * 60.0
    ds_opener = dataset_cls if dataset_cls is not None else _NC4Dataset

    def _parse_local(fpath: Path) -> list[dict[str, Any]]:
        suf = fpath.suffix.lower()
        if suf == ".json":
            payload = json.loads(fpath.read_text(encoding="utf-8"))
            profs = payload if isinstance(payload, list) else payload.get("profiles", [payload])
            out_j: list[dict[str, Any]] = []
            for idx, pr in enumerate(profs):
                if isinstance(pr, dict):
                    pr = dict(pr)
                    pr.setdefault("occ_id", f"{fpath.stem}_{idx:03d}")
                    out_j.extend(parse_gpsro_profile(
                        pr, bbox, cycle_utc=target_utc, max_age_s=max_age_s,
                        thin_dz_m=thin_dz_m, min_quality=min_quality,
                    ))
            return out_j
        if suf == ".npz":
            with np.load(str(fpath), allow_pickle=False) as z:
                pr = {k: z[k] for k in z.files}
                pr.setdefault("occ_id", fpath.stem)
                return parse_gpsro_profile(
                    pr, bbox, cycle_utc=target_utc, max_age_s=max_age_s,
                    thin_dz_m=thin_dz_m, min_quality=min_quality,
                )
        if ds_opener is not None:
            with ds_opener(str(fpath), "r") as ds:
                return parse_gpsro_netcdf_dataset(
                    ds, bbox, cycle_utc=target_utc, occ_id=fpath.stem,
                    max_age_s=max_age_s, thin_dz_m=thin_dz_m, min_quality=min_quality,
                )
        try:
            from scipy.io import netcdf_file
            with netcdf_file(str(fpath), "r", mmap=False) as ds:
                return parse_gpsro_netcdf_dataset(
                    ds, bbox, cycle_utc=target_utc, occ_id=fpath.stem,
                    max_age_s=max_age_s, thin_dz_m=thin_dz_m, min_quality=min_quality,
                )
        except Exception:
            return []

    rows: list[dict[str, Any]] = []
    if local_files:
        for lf in local_files:
            try:
                rows.extend(_parse_local(Path(lf)))
            except Exception:
                continue
        return rows

    if ds_opener is None:
        try:
            from scipy.io import netcdf_file as _  # noqa: F401
        except Exception:
            return []

    # Query public GNSS-RO Open Data S3 bucket first, failing fast on dead buckets
    matched_keys: list[tuple[float, str]] = []
    ro_bucket = getattr(_facade(), "GPSRO_S3_BUCKET", GPSRO_S3_BUCKET).strip()
    if ro_bucket.lower() in _DEAD_S3_BUCKETS:
        print(f"[fetch_obs] GPS-RO: skipping retired S3 bucket {ro_bucket!r}", flush=True)
    else:
        try:
            for prefix in build_gpsro_s3_prefixes(target_utc):
                for key in list_goes_s3_keys(ro_bucket, prefix, timeout=min(timeout, 8)):
                    if not (key.endswith("_nc") or key.endswith(".nc")):
                        continue
                    kdt = _parse_gpsro_key_utc(key)
                    dt_s = abs((kdt - target_utc).total_seconds()) if kdt is not None else 0.0
                    if dt_s <= max_age_s:
                        matched_keys.append((dt_s, key))
                if matched_keys:
                    break
        except Exception:
            matched_keys = []

    matched_keys.sort(key=lambda item: item[0])
    for _, key in matched_keys[:max(1, int(max_files))]:
        url = f"https://{ro_bucket}.s3.amazonaws.com/{key.lstrip('/')}"
        tmp_path: Path | None = None
        try:
            if cache_dir is not None:
                cdir = Path(cache_dir)
                cdir.mkdir(parents=True, exist_ok=True)
                nc_path = cdir / Path(key).name
            else:
                tf = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
                tf.close()
                nc_path = Path(tf.name)
                tmp_path = nc_path
            if not (nc_path.exists() and nc_path.stat().st_size > 256):
                resp = _http_get(url, timeout=timeout)
                if resp.status_code != 200 or not getattr(resp, "content", b""):
                    continue
                nc_path.write_bytes(resp.content)
            rows.extend(_parse_local(nc_path))
        except Exception:
            continue
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    # UCAR CDAAC COSMIC-2 NRT daily atmPrf tarball: always reuse pre-staged cache,
    # and skip multi-GB remote download unless explicitly enabled within max_ucar_tarball_mb.
    if not rows:
        import tarfile
        import urllib.request

        cdir = Path(cache_dir) if cache_dir is not None else (Path(tempfile.gettempdir()) / "echo_gpsro_ucar_cache")
        cdir.mkdir(parents=True, exist_ok=True)
        yr = target_utc.year
        doy = target_utc.timetuple().tm_yday
        tar_path = cdir / f"atmPrf_nrt_{yr}_{doy:03d}.tar.gz"
        ext_dir = cdir / f"atmPrf_nrt_{yr}_{doy:03d}_idx"
        if not (tar_path.exists() and tar_path.stat().st_size > 1_000_000):
            if not allow_ucar_tarball:
                print(
                    f"[fetch_obs] GPS-RO: no S3 keys or cached {tar_path.name}; "
                    f"skipping monolithic UCAR tarball download (pass allow_ucar_tarball=True to enable)",
                    flush=True,
                )
            else:
                url = f"{UCAR_COSMIC2_BASE}/nrt/level2/{yr}/{doy:03d}/atmPrf_nrt_{yr}_{doy:03d}.tar.gz"
                max_bytes = int(float(max_ucar_tarball_mb) * 1024.0 * 1024.0) if max_ucar_tarball_mb > 0 else 0
                try:
                    req = urllib.request.Request(url, headers=_HTTP_HEADERS)
                    with urllib.request.urlopen(req, timeout=max(15, timeout)) as resp:
                        if getattr(resp, "status", 200) == 200:
                            cl_hdr = resp.headers.get("Content-Length") if hasattr(resp, "headers") else None
                            if max_bytes > 0 and cl_hdr is not None:
                                try:
                                    if int(cl_hdr) > max_bytes:
                                        print(
                                            f"[fetch_obs] GPS-RO: skipping oversized UCAR tarball "
                                            f"({int(cl_hdr) / (1024 * 1024):.0f} MB > {max_ucar_tarball_mb:.0f} MB cap)",
                                            flush=True,
                                        )
                                        return rows
                                except ValueError:
                                    pass
                            tmp_tar = tar_path.with_suffix(".gz.part")
                            n_written = 0
                            aborted = False
                            with open(tmp_tar, "wb") as fout:
                                while True:
                                    blk = resp.read(1 << 20)
                                    if not blk:
                                        break
                                    n_written += len(blk)
                                    if max_bytes > 0 and n_written > max_bytes:
                                        aborted = True
                                        break
                                    fout.write(blk)
                            if aborted:
                                tmp_tar.unlink(missing_ok=True)
                                print(
                                    f"[fetch_obs] GPS-RO: aborted UCAR tarball download exceeding "
                                    f"{max_ucar_tarball_mb:.0f} MB cap",
                                    flush=True,
                                )
                            else:
                                tmp_tar.replace(tar_path)
                except Exception:
                    tar_path.with_suffix(".gz.part").unlink(missing_ok=True)

        if tar_path.exists() and tar_path.stat().st_size > 1_000_000:
            marker = ext_dir / ".ready"
            if not marker.exists():
                ext_dir.mkdir(parents=True, exist_ok=True)
                try:
                    with tarfile.open(tar_path, "r:gz") as tf:
                        for mem in tf:
                            if not mem.isfile():
                                continue
                            kdt = _parse_gpsro_key_utc(mem.name)
                            if kdt is None:
                                continue
                            if abs((kdt - target_utc).total_seconds()) <= max(max_age_s, 6 * 3600.0):
                                fh = tf.extractfile(mem)
                                if fh is not None:
                                    (ext_dir / Path(mem.name).name).write_bytes(fh.read())
                    marker.write_text("ok\n", encoding="utf-8")
                except Exception:
                    pass
            if ext_dir.exists():
                cand_files: list[tuple[float, Path]] = []
                for fp in ext_dir.iterdir():
                    if fp.name.startswith(".") or not fp.is_file():
                        continue
                    kdt = _parse_gpsro_key_utc(fp.name)
                    if kdt is None:
                        continue
                    dt_s = abs((kdt - target_utc).total_seconds())
                    if dt_s <= max_age_s:
                        cand_files.append((dt_s, fp))
                cand_files.sort(key=lambda x: x[0])
                n_parsed = 0
                for _, fp in cand_files:
                    try:
                        pr = _parse_local(fp)
                        if pr:
                            rows.extend(pr)
                            n_parsed += 1
                            if n_parsed >= max(1, int(max_files)):
                                break
                    except Exception:
                        continue

    return rows


def build_jpss_atms_s3_prefix(satellite: str, cycle_utc: datetime) -> str:
    """Build NOAA AWS S3 (`noaa-jpss`) prefix for JPSS ATMS SDR granules."""
    sat_key = satellite.strip().upper()
    base = _JPSS_SAT_PREFIXES.get(sat_key, f"{sat_key}/SOUNDINGS/{sat_key}_ATMS_SDR")
    cyc = cycle_utc.astimezone(timezone.utc)
    return f"{base}/{cyc.year}/{cyc.month:02d}/{cyc.day:02d}/"


def _parse_jpss_key_utc(key: str) -> datetime | None:
    m = _JPSS_KEY_TS_RE.search(key)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _resolve_mw_channel_id(rec: dict[str, Any], sensor: str) -> int | None:
    """Resolve canonical ECHO microwave channel_id (0..5) from echo id, ATMS ch, or GMI ch."""
    if rec.get("channel_id") is not None:
        try:
            cid = int(rec["channel_id"])
            return cid if cid in MW_CHANNEL_TABLE else None
        except (TypeError, ValueError):
            return None
    if rec.get("atms_ch") is not None:
        try:
            return _ATMS_CH_TO_ECHO.get(int(rec["atms_ch"]))
        except (TypeError, ValueError):
            return None
    if rec.get("gmi_ch") is not None:
        try:
            return _GMI_CH_TO_ECHO.get(int(rec["gmi_ch"]))
        except (TypeError, ValueError):
            return None
    if rec.get("channel") is not None:
        try:
            raw_c = int(rec["channel"])
            if sensor == "ATMS" and raw_c in _ATMS_CH_TO_ECHO:
                return _ATMS_CH_TO_ECHO[raw_c]
            if sensor == "GMI" and raw_c in _GMI_CH_TO_ECHO:
                return _GMI_CH_TO_ECHO[raw_c]
            return raw_c if raw_c in MW_CHANNEL_TABLE else None
        except (TypeError, ValueError):
            return None
    return None


def parse_microwave_records(
    records: list[dict[str, Any]],
    bbox: tuple[float, float, float, float],
    *,
    cycle_utc: datetime | None = None,
    thin_km: float = 50.0,
    max_zenith_deg: float | None = None,
    edge_skip: int = 6,
    n_scan_pos: int = 96,
    max_age_s: float = 10800.0,
    min_quality: float = 50.0,
    channels: tuple[int, ...] = (0, 1, 2, 3, 4, 5),
) -> list[dict[str, Any]]:
    """Apply scan-edge QC + 40-60 km spatial thinning and emit ECHO 12-col `MW_TB` rows.

    CSV schema mapping for `obs_type = MW_TB`:
      - `station_id` (col 0): `<SENSOR>_<SAT>_<FOV>` (groups channels at one footprint)
      - `lat`        (col 1): footprint latitude [deg]
      - `lon`        (col 2): footprint longitude [deg]
      - `z_m`        (col 3): canonical `channel_id` (0..5 matching `MicrowaveSounderOp`)
      - `type`       (col 4): `"MW_TB"`
      - `value`      (col 5): `Tb_K` brightness temperature [K]
      - `error_std`  (col 6): `sigma_tb` [K]
      - `land_mask`  (col 7): `0.0` (ocean) / `1.0` (land)
      - `time_s`     (col 9): offset from `cycle_utc` [s]
      - `quality`    (col 10): QC score `[0..100]`
      - `aux_param`  (col 11): `scan_zenith_deg` [deg]
    """
    lat_min, lon_min, lat_max, lon_max = bbox
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None
    allowed_ch = set(int(c) for c in channels)
    thin_km_use = max(5.0, float(thin_km))
    dlat_bin = thin_km_use / 111.32

    best_by_bin: dict[tuple[int, int, int], tuple[float, dict[str, Any]]] = {}

    for idx, rec in enumerate(records):
        sensor = str(rec.get("sensor") or "ATMS").strip().upper()
        cid = _resolve_mw_channel_id(rec, sensor)
        if cid is None or cid not in allowed_ch:
            continue

        # Quality flag check
        qc_flag = rec.get("qc_flag", 0)
        try:
            if qc_flag is not None and int(float(qc_flag)) != 0:
                continue
        except (TypeError, ValueError):
            continue

        try:
            lat = float(rec["lat"])
            lon = ((float(rec["lon"]) + 180.0) % 360.0) - 180.0
            tb_k = float(rec.get("tb_k", rec.get("Tb_K", rec.get("value"))))
            zen = float(rec.get("scan_zenith_deg", rec.get("sat_zenith_deg", 25.0)))
            qual = float(rec.get("quality", 100.0))
        except (KeyError, TypeError, ValueError):
            continue

        if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(tb_k) and math.isfinite(zen) and math.isfinite(qual)):
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue
        if not (100.0 <= tb_k <= 340.0):
            continue
        if qual < min_quality:
            continue

        # Scan-edge QC: reject extreme scan-edge beams and excessive viewing zenith
        zen_lim = float(max_zenith_deg) if max_zenith_deg is not None else (56.0 if sensor == "GMI" else 50.0)
        if zen < 0.0 or zen > zen_lim:
            continue
        beam_pos = rec.get("beam_pos", rec.get("scan_pos"))
        if beam_pos is not None:
            try:
                bp = int(beam_pos)
                npos = int(rec.get("n_scan_pos", 221 if sensor == "GMI" else n_scan_pos))
                eskip = int(rec.get("edge_skip", edge_skip))
                if bp < eskip or bp >= (npos - eskip):
                    continue
            except (TypeError, ValueError):
                pass

        time_s = float(rec.get("time_s", 0.0))
        ts_raw = rec.get("valid_utc") or rec.get("obs_time")
        if target_utc is not None and ts_raw is not None:
            odt = _parse_iso_utc(str(ts_raw))
            if odt is not None:
                time_s = (odt - target_utc).total_seconds()
        if abs(time_s) > max_age_s:
            continue

        iy = int(math.floor(lat / dlat_bin))
        lat_band_center = (iy + 0.5) * dlat_bin
        cos_lat = max(0.25, math.cos(math.radians(lat_band_center)))
        dlon_bin = dlat_bin / cos_lat
        ix = int(math.floor(lon / dlon_bin))
        bkey = (cid, iy, ix)

        # Prefer closest-in-time, lowest-zenith (near-nadir), highest-quality footprint per bin
        score = -0.02 * abs(time_s) - zen + 0.5 * qual
        prev = best_by_bin.get(bkey)
        if prev is not None and score <= prev[0]:
            continue

        if rec.get("sigma_tb") is not None:
            sigma_tb = max(0.2, float(rec["sigma_tb"]))
        else:
            base_err = float(MW_CHANNEL_TABLE[cid]["sigma_tb"])
            limb_fac = 1.0 + 0.15 * (1.0 / max(0.35, math.cos(math.radians(zen))) - 1.0)
            sigma_tb = round(base_err * limb_fac, 4)

        sat = str(rec.get("satellite") or ("GPM" if sensor == "GMI" else "N20")).upper().replace(" ", "")
        fov_id = str(rec.get("fov_id") or f"{iy:+d}_{ix:+d}")
        lmask = float(rec.get("land_mask", 1.0))
        best_by_bin[bkey] = (
            score,
            {
                "station_id": f"{sensor}_{sat}_{fov_id}",
                "lat": lat,
                "lon": lon,
                "z_m": float(cid),
                "type": "MW_TB",
                "value": tb_k,
                "error_std": sigma_tb,
                "land_mask": lmask,
                "time_s": time_s,
                "quality": min(100.0, max(0.0, qual)),
                "aux_param": zen,
                "source": f"MW_{sensor}",
            },
        )

    return [item for _, item in best_by_bin.values()]


def parse_atms_sdr_dataset(
    ds: Any,
    bbox: tuple[float, float, float, float],
    *,
    satellite: str = "N20",
    cycle_utc: datetime | None = None,
    scan_utc: datetime | None = None,
    thin_km: float = 50.0,
    max_zenith_deg: float = 50.0,
    edge_skip: int = 6,
) -> list[dict[str, Any]]:
    """Parse an opened NOAA JPSS ATMS SDR HDF5/NetCDF dataset into thinned `MW_TB` rows."""
    vs = ds.variables if hasattr(ds, "variables") else ds

    def _get_arr(*names: str) -> np.ndarray | None:
        for nm in names:
            if nm in vs:
                raw = vs[nm][:]
                return np.asarray(raw.filled(np.nan) if np.ma.isMaskedArray(raw) else raw, dtype=np.float64)
        return None

    lat = _get_arr("Latitude", "lat", "All_Data/ATMS-SDR-GEO_All/Latitude")
    lon = _get_arr("Longitude", "lon", "All_Data/ATMS-SDR-GEO_All/Longitude")
    bt = _get_arr("BrightnessTemperature", "tb_k", "All_Data/ATMS-SDR_All/BrightnessTemperature")
    zen = _get_arr("SatelliteZenithAngle", "scan_zenith_deg", "All_Data/ATMS-SDR-GEO_All/SatelliteZenithAngle")
    if lat is None or lon is None or bt is None:
        return []
    if lat.ndim != 2 or bt.ndim != 3:
        return []

    n_scan, n_beam = lat.shape
    if zen is None:
        # Cross-track ATMS scan angles span approximately -52.7 deg to +52.7 deg across 96 beams
        beam_angles = np.abs(np.linspace(-52.7, 52.7, n_beam, dtype=np.float64))
        zen = np.broadcast_to(beam_angles[None, :], (n_scan, n_beam))

    lmask_arr = _get_arr("LandSeaMask", "land_mask")
    qf_arr = _get_arr("QF1_ATMSSDRGEO", "qc_flag")

    lat_min, lon_min, lat_max, lon_max = bbox
    lon_n = ((lon + 180.0) % 360.0) - 180.0
    in_box = (
        np.isfinite(lat) & np.isfinite(lon_n) & np.isfinite(zen)
        & (lat >= lat_min) & (lat <= lat_max)
        & (lon_n >= lon_min) & (lon_n <= lon_max)
        & (zen >= 0.0) & (zen <= max_zenith_deg)
    )
    js, is_ = np.nonzero(in_box)
    if js.size == 0:
        return []

    time_s = 0.0
    if cycle_utc is not None and scan_utc is not None:
        time_s = (scan_utc.astimezone(timezone.utc) - cycle_utc.astimezone(timezone.utc)).total_seconds()

    n_ch_avail = bt.shape[2]
    _mw_surface_window_cids = {0, 1, 2, 4}
    recs: list[dict[str, Any]] = []
    for j, i in zip(js.tolist(), is_.tolist()):
        if i < edge_skip or i >= (n_beam - edge_skip):
            continue
        if qf_arr is not None:
            qfv = float(qf_arr[j]) if qf_arr.ndim == 1 else float(qf_arr[j, i])
            if math.isfinite(qfv) and int(qfv) != 0:
                continue
        la, lo, zv = float(lat[j, i]), float(lon_n[j, i]), float(zen[j, i])
        if lmask_arr is not None and math.isfinite(float(lmask_arr[j, i])):
            lm = float(lmask_arr[j, i])
            # JPSS GATMO LandSeaMask (when present) is an 8-bit category enum:
            #   0=Shallow Ocean, 1=Land, 2=Coast, 3-5=Inland Water, 6=Moderate Ocean, 7=Deep Ocean.
            # Mark enum ocean categories {0, 6, 7} (or fractional land_mask <= 0.01) as clean ocean;
            # screen surface-sensitive MW window channels (ch 0,1,2,4) over land/coast/inland-water/sea-ice.
            lm_is_enum = abs(lm - round(lm)) <= 0.01
            is_ocean_fov = (lm_is_enum and int(round(lm)) in (0, 6, 7)) or (0.0 <= lm <= 0.01)
        elif lmask_arr is None:
            # Live NOAA JPSS GATMO HDF5 granules omit LandSeaMask. Default to ocean (lm_norm=0.0)
            # unless the spectral land/sea-ice screen fires; C++ eval_mw_obs_gpu hard-screens
            # ch 0, 1, 2, 4 on the exact 2 km model land_mask / ice_frac / snow_swe grid.
            is_ocean_fov = True
        else:
            is_ocean_fov = False
        is_surface_contaminated = not is_ocean_fov
        lm_norm = 0.0 if is_ocean_fov else 1.0
        if not is_surface_contaminated and abs(la) >= 45.0 and n_ch_avail >= 2:
            tb23_chk = float(bt[j, i, 0])
            tb31_chk = float(bt[j, i, 1])
            tb89_chk = float(bt[j, i, 15]) if n_ch_avail >= 16 else math.nan
            if (
                math.isfinite(tb23_chk)
                and math.isfinite(tb31_chk)
                and tb23_chk >= 230.0
                and tb31_chk >= 220.0
            ):
                # Grody/Weng spectral gradient check: warm moist atmospheric rivers exhibit
                # (Tb89 - Tb31) > +10 K or (Tb23 - Tb31) > +15 K, whereas dry land and
                # sea ice exhibit flat/negative gradients.
                grad89_31_flat = (not math.isfinite(tb89_chk)) or ((tb89_chk - tb31_chk) <= 10.0)
                grad23_31_flat = (tb23_chk - tb31_chk) <= 15.0
                if grad89_31_flat and grad23_31_flat:
                    is_surface_contaminated = True
                    lm_norm = 1.0
        for atms_ch, echo_cid in _ATMS_CH_TO_ECHO.items():
            if is_surface_contaminated and echo_cid in _mw_surface_window_cids:
                continue
            ch_idx = atms_ch - 1
            if ch_idx >= n_ch_avail:
                continue
            tbv = float(bt[j, i, ch_idx])
            if not (math.isfinite(tbv) and 100.0 <= tbv <= 340.0):
                continue
            recs.append({
                "sensor": "ATMS",
                "satellite": satellite,
                "fov_id": f"{j:04d}_{i:02d}",
                "lat": la,
                "lon": lo,
                "channel_id": echo_cid,
                "tb_k": tbv,
                "scan_zenith_deg": zv,
                "beam_pos": i,
                "n_scan_pos": n_beam,
                "edge_skip": edge_skip,
                "land_mask": lm_norm,
                "time_s": time_s,
                "quality": 100.0,
            })

    return parse_microwave_records(
        recs, bbox, cycle_utc=cycle_utc, thin_km=thin_km,
        max_zenith_deg=max_zenith_deg, edge_skip=edge_skip, n_scan_pos=n_beam,
    )


def parse_gmi_l1c_dataset(
    ds: Any,
    bbox: tuple[float, float, float, float],
    *,
    satellite: str = "GPM",
    cycle_utc: datetime | None = None,
    scan_utc: datetime | None = None,
    thin_km: float = 50.0,
    max_zenith_deg: float = 56.0,
    edge_skip: int = 4,
) -> list[dict[str, Any]]:
    """Parse an opened GPM GMI L1C HDF5/NetCDF dataset into thinned `MW_TB` rows."""
    vs = ds.variables if hasattr(ds, "variables") else ds

    def _get_arr(*names: str) -> np.ndarray | None:
        for nm in names:
            if nm in vs:
                raw = vs[nm][:]
                return np.asarray(raw.filled(np.nan) if np.ma.isMaskedArray(raw) else raw, dtype=np.float64)
        return None

    lat = _get_arr("S1/Latitude", "Latitude", "lat")
    lon = _get_arr("S1/Longitude", "Longitude", "lon")
    tc = _get_arr("S1/Tc", "Tc", "BrightnessTemperature", "tb_k")
    zen = _get_arr("S1/incidenceAngle", "incidenceAngle", "scan_zenith_deg")
    if lat is None or lon is None or tc is None:
        return []
    if lat.ndim != 2 or tc.ndim != 3:
        return []

    n_scan, n_beam = lat.shape
    if zen is None:
        zen = np.full((n_scan, n_beam), 52.8, dtype=np.float64)
    lmask_arr = _get_arr("S1/landMask", "land_mask")

    lat_min, lon_min, lat_max, lon_max = bbox
    lon_n = ((lon + 180.0) % 360.0) - 180.0
    in_box = (
        np.isfinite(lat) & np.isfinite(lon_n) & np.isfinite(zen)
        & (lat >= lat_min) & (lat <= lat_max)
        & (lon_n >= lon_min) & (lon_n <= lon_max)
        & (zen >= 0.0) & (zen <= max_zenith_deg)
    )
    js, is_ = np.nonzero(in_box)
    if js.size == 0:
        return []

    time_s = 0.0
    if cycle_utc is not None and scan_utc is not None:
        time_s = (scan_utc.astimezone(timezone.utc) - cycle_utc.astimezone(timezone.utc)).total_seconds()

    n_ch_avail = tc.shape[2]
    # Read high-frequency GMI S2/Tc group (ch 10..13 -> 0-based 0..3; index 2 = 183.31+-3V = ch 12)
    tc_s2 = _get_arr("S2/Tc", "Tc_S2")
    n_ch_s2 = tc_s2.shape[2] if (tc_s2 is not None and tc_s2.ndim == 3 and tc_s2.shape[:2] == (n_scan, n_beam)) else 0
    recs: list[dict[str, Any]] = []
    for j, i in zip(js.tolist(), is_.tolist()):
        if i < edge_skip or i >= (n_beam - edge_skip):
            continue
        la, lo, zv = float(lat[j, i]), float(lon_n[j, i]), float(zen[j, i])
        lm = float(lmask_arr[j, i]) if (lmask_arr is not None and math.isfinite(float(lmask_arr[j, i]))) else 1.0
        for gmi_ch, echo_cid in _GMI_CH_TO_ECHO.items():
            if gmi_ch <= 9:
                ch_idx = gmi_ch - 1
                if ch_idx >= n_ch_avail:
                    continue
                tbv = float(tc[j, i, ch_idx])
            elif n_ch_s2 > (gmi_ch - 10):
                tbv = float(tc_s2[j, i, gmi_ch - 10])
            elif (gmi_ch - 1) < n_ch_avail:
                tbv = float(tc[j, i, gmi_ch - 1])
            else:
                continue
            if not (math.isfinite(tbv) and 100.0 <= tbv <= 340.0):
                continue
            recs.append({
                "sensor": "GMI",
                "satellite": satellite,
                "fov_id": f"{j:04d}_{i:03d}",
                "lat": la,
                "lon": lo,
                "channel_id": echo_cid,
                "tb_k": tbv,
                "scan_zenith_deg": zv,
                "beam_pos": i,
                "n_scan_pos": n_beam,
                "edge_skip": edge_skip,
                "land_mask": lm,
                "time_s": time_s,
                "quality": 100.0,
            })

    return parse_microwave_records(
        recs, bbox, cycle_utc=cycle_utc, thin_km=thin_km,
        max_zenith_deg=max_zenith_deg, edge_skip=edge_skip, n_scan_pos=n_beam,
    )


def _dedup_mw_rows(
    mw_rows: list[dict[str, Any]],
    bbox: tuple[float, float, float, float],
    *,
    cycle_utc: datetime | None,
    thin_km: float,
    max_zenith_deg: float | None,
    edge_skip: int,
    max_age_s: float,
) -> list[dict[str, Any]]:
    """Cross-granule spatial thinning and deduplication of formatted `MW_TB` rows."""
    if len(mw_rows) <= 1:
        return mw_rows
    dedup_recs: list[dict[str, Any]] = []
    for r in mw_rows:
        sid = str(r.get("station_id") or "")
        parts = sid.split("_", 2)
        src = str(r.get("source") or "")
        sensor = parts[0] if len(parts) >= 1 and parts[0] else (src.replace("MW_", "") or "ATMS")
        sat = parts[1] if len(parts) >= 2 and parts[1] else ("GPM" if sensor == "GMI" else "N20")
        fov_id = parts[2] if len(parts) >= 3 and parts[2] else ""
        dedup_recs.append({
            "sensor": sensor,
            "satellite": sat,
            "fov_id": fov_id,
            "lat": r["lat"],
            "lon": r["lon"],
            "channel_id": int(round(float(r["z_m"]))),
            "tb_k": r["value"],
            "sigma_tb": r["error_std"],
            "land_mask": r["land_mask"],
            "time_s": r["time_s"],
            "quality": r["quality"],
            "scan_zenith_deg": r["aux_param"],
        })
    return parse_microwave_records(
        dedup_recs,
        bbox,
        cycle_utc=cycle_utc,
        thin_km=thin_km,
        max_zenith_deg=max_zenith_deg,
        edge_skip=edge_skip,
        max_age_s=max_age_s,
    )


def fetch_microwave_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    *,
    sensors: tuple[str, ...] = ("ATMS", "GMI"),
    satellites: tuple[str, ...] = ("NOAA20", "NOAA21", "SNPP"),
    thin_km: float = 50.0,
    window_min: int = 180,
    max_zenith_deg: float | None = None,
    edge_skip: int = 6,
    local_files: list[str | Path] | None = None,
    cache_dir: str | Path | None = None,
    timeout: int = 20,
    dataset_cls: Any = None,
    max_files: int = 64,
) -> list[dict[str, Any]]:
    """Fetch polar-orbiter microwave brightness temps (NOAA JPSS ATMS / GPM GMI -> `MW_TB`).

    Supports deterministic offline ingestion via `local_files` (NetCDF/HDF5/NPZ/JSON) and
    live/archive public NOAA AWS S3 (`noaa-jpss`) ATMS SDR granules with spatial thinning
    (default 50 km) and scan-edge QC. Graceful zero-crash fallback returns `[]` when offline.
    """
    import tempfile

    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else datetime.now(timezone.utc)
    max_age_s = float(window_min) * 60.0
    ds_opener = dataset_cls if dataset_cls is not None else _NC4Dataset

    def _parse_local(fpath: Path, sat_hint: str = "N20", scan_dt: datetime | None = None) -> list[dict[str, Any]]:
        suf = fpath.suffix.lower()
        is_gmi = "gmi" in fpath.name.lower() or "gpm" in fpath.name.lower()
        if suf == ".json":
            payload = json.loads(fpath.read_text(encoding="utf-8"))
            recs = payload if isinstance(payload, list) else payload.get("records", payload.get("data", []))
            if not isinstance(recs, list):
                return []
            return parse_microwave_records(
                recs, bbox, cycle_utc=target_utc, thin_km=thin_km,
                max_zenith_deg=max_zenith_deg, edge_skip=edge_skip, max_age_s=max_age_s,
            )
        if suf == ".npz":
            with np.load(str(fpath), allow_pickle=False) as z:
                arrs = {k: z[k] for k in z.files}
            if is_gmi:
                return parse_gmi_l1c_dataset(
                    arrs, bbox, satellite="GPM", cycle_utc=target_utc, scan_utc=scan_dt,
                    thin_km=thin_km, max_zenith_deg=max_zenith_deg or 56.0, edge_skip=edge_skip,
                )
            return parse_atms_sdr_dataset(
                arrs, bbox, satellite=sat_hint, cycle_utc=target_utc, scan_utc=scan_dt,
                thin_km=thin_km, max_zenith_deg=max_zenith_deg or 50.0, edge_skip=edge_skip,
            )
        if ds_opener is not None:
            with ds_opener(str(fpath), "r") as ds:
                if is_gmi:
                    return parse_gmi_l1c_dataset(
                        ds, bbox, satellite="GPM", cycle_utc=target_utc, scan_utc=scan_dt,
                        thin_km=thin_km, max_zenith_deg=max_zenith_deg or 56.0, edge_skip=edge_skip,
                    )
                return parse_atms_sdr_dataset(
                    ds, bbox, satellite=sat_hint, cycle_utc=target_utc, scan_utc=scan_dt,
                    thin_km=thin_km, max_zenith_deg=max_zenith_deg or 50.0, edge_skip=edge_skip,
                )
        try:
            import h5py
            with h5py.File(str(fpath), "r") as hf:
                if is_gmi:
                    return parse_gmi_l1c_dataset(
                        hf, bbox, satellite="GPM", cycle_utc=target_utc, scan_utc=scan_dt,
                        thin_km=thin_km, max_zenith_deg=max_zenith_deg or 56.0, edge_skip=edge_skip,
                    )
                return parse_atms_sdr_dataset(
                    hf, bbox, satellite=sat_hint, cycle_utc=target_utc, scan_utc=scan_dt,
                    thin_km=thin_km, max_zenith_deg=max_zenith_deg or 50.0, edge_skip=edge_skip,
                )
        except Exception:
            return []

    rows: list[dict[str, Any]] = []
    if local_files:
        for lf in local_files:
            try:
                rows.extend(_parse_local(Path(lf)))
            except Exception:
                continue
        if len(local_files) > 1 and rows:
            rows = _dedup_mw_rows(
                rows,
                bbox,
                cycle_utc=target_utc,
                thin_km=thin_km,
                max_zenith_deg=max_zenith_deg,
                edge_skip=edge_skip,
                max_age_s=max_age_s,
            )
        return rows

    sensor_set = {s.strip().upper() for s in sensors}
    if "ATMS" not in sensor_set:
        return []

    # Check if either netCDF4 or h5py is available before downloading granules
    has_reader = ds_opener is not None
    if not has_reader:
        try:
            import h5py as _  # noqa: F401
            has_reader = True
        except Exception:
            has_reader = False
    if not has_reader:
        return []

    # Query live public NOAA NESDIS Open Data S3 buckets (`noaa-nesdis-n20-pds`, `n21`, `snpp`)
    # Pair tiny 115 KB GATMO geolocation granules with 145 KB SATMS brightness-temperature granules!
    from concurrent.futures import ThreadPoolExecutor

    t_lo = target_utc - timedelta(minutes=window_min)
    t_hi = target_utc + timedelta(minutes=window_min)
    lat_min, lon_min, lat_max, lon_max = bbox

    hour_buckets: list[tuple[datetime, int]] = []
    cur = t_lo.replace(minute=0, second=0, microsecond=0)
    while cur <= t_hi:
        hour_buckets.append((cur, cur.hour))
        cur += timedelta(hours=1)

    def _h5_read_fields(fpath: Path, paths: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}

        def _read_via_ds() -> bool:
            if ds_opener is None:
                return False
            try:
                with ds_opener(str(fpath), "r") as ds:
                    for p in paths:
                        try:
                            parts = p.strip("/").split("/")
                            grp = ds
                            for g in parts[:-1]:
                                grp = grp.groups[g]
                            if parts[-1] in grp.variables:
                                out[p] = np.asarray(grp.variables[parts[-1]][:])
                        except Exception:
                            continue
                return bool(out)
            except Exception:
                return False

        if dataset_cls is not None and _read_via_ds():
            return out
        try:
            import h5py
            with h5py.File(str(fpath), "r") as hf:
                for p in paths:
                    if p in hf:
                        out[p] = np.asarray(hf[p][:])
            return out
        except Exception:
            pass
        if dataset_cls is None:
            _read_via_ds()
        return out

    def _fetch_cached(bucket: str, key: str) -> Path | None:
        url = f"https://{bucket}.s3.amazonaws.com/{key.lstrip('/')}"
        if cache_dir is not None:
            cdir = Path(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            fpath = cdir / f"{bucket}_{Path(key).name}"
            if fpath.exists() and fpath.stat().st_size > 256:
                return fpath
        else:
            tf = tempfile.NamedTemporaryFile(suffix=".h5", delete=False)
            tf.close()
            fpath = Path(tf.name)
        try:
            resp = _http_get(url, timeout=timeout)
            if resp.status_code != 200 or not getattr(resp, "content", b""):
                if cache_dir is None:
                    fpath.unlink(missing_ok=True)
                return None
            fpath.write_bytes(resp.content)
            return fpath
        except Exception:
            if cache_dir is None:
                fpath.unlink(missing_ok=True)
            return None

    paired_granules: list[tuple[float, str, str, str, str, datetime]] = []
    seen_granules: set[tuple[str, str]] = set()
    for sat in satellites:
        sat_tag = sat.strip().upper()
        bucket = _NESDIS_ATMS_BUCKETS.get(sat_tag)
        if not bucket:
            continue
        sat_short = {"NOAA20": "N20", "NOAA21": "N21", "SNPP": "NPP"}.get(sat_tag, sat_tag)
        sat_code = {"NOAA20": "j01", "NOAA21": "j02", "SNPP": "npp"}.get(sat_tag, "")
        for day_dt, hh in hour_buckets:
            ymd = day_dt.strftime("%Y%m%d")
            dpath = f"{day_dt.year}/{day_dt.month:02d}/{day_dt.day:02d}"
            geo_pref = f"ATMS-SDR-GEO/{dpath}/GATMO_{sat_code}_d{ymd}_t{hh:02d}"
            sdr_pref = f"ATMS-SDR/{dpath}/SATMS_{sat_code}_d{ymd}_t{hh:02d}"
            try:
                g_keys = list_goes_s3_keys(bucket, geo_pref, timeout=timeout)
                s_keys = list_goes_s3_keys(bucket, sdr_pref, timeout=timeout)
            except Exception:
                continue
            s_by_ts: dict[str, str] = {}
            for sk in s_keys:
                m = _JPSS_KEY_TS_RE.search(sk)
                if m and sk.endswith(".h5"):
                    s_by_ts[f"{m.group(1)}_{m.group(2)}"] = sk
            for gk in g_keys:
                m = _JPSS_KEY_TS_RE.search(gk)
                if not (m and gk.endswith(".h5")):
                    continue
                gkey = (bucket, gk)
                if gkey in seen_granules:
                    continue
                ts_tag = f"{m.group(1)}_{m.group(2)}"
                sk = s_by_ts.get(ts_tag)
                if not sk:
                    continue
                kdt = _parse_jpss_key_utc(gk)
                if kdt is None:
                    continue
                diff = abs((kdt - target_utc).total_seconds())
                if diff <= max_age_s:
                    seen_granules.add(gkey)
                    paired_granules.append((diff, sat_short, bucket, gk, sk, kdt))

    def _read_gatmo_in_bbox(
        item: tuple[float, str, str, str, str, datetime],
    ) -> dict[str, np.ndarray] | None:
        _, _, bucket, gk, _, _ = item
        gpath = _fetch_cached(bucket, gk)
        if gpath is None:
            return None
        try:
            gdata = _h5_read_fields(
                gpath,
                [
                    "All_Data/ATMS-SDR-GEO_All/Latitude",
                    "All_Data/ATMS-SDR-GEO_All/Longitude",
                    "All_Data/ATMS-SDR-GEO_All/SatelliteZenithAngle",
                    "All_Data/ATMS-SDR-GEO_All/QF1_ATMSSDRGEO",
                    "All_Data/ATMS-SDR-GEO_All/LandSeaMask",
                ],
            )
        finally:
            if cache_dir is None:
                gpath.unlink(missing_ok=True)
        lat_a = gdata.get("All_Data/ATMS-SDR-GEO_All/Latitude")
        lon_a = gdata.get("All_Data/ATMS-SDR-GEO_All/Longitude")
        if lat_a is None or lon_a is None:
            return None
        lat_f = np.asarray(lat_a, dtype=np.float64)
        lon_f = ((np.asarray(lon_a, dtype=np.float64) + 180.0) % 360.0) - 180.0
        good_geo = np.isfinite(lat_f) & np.isfinite(lon_f) & (np.abs(lat_f) <= 90.0)
        if not np.any(
            good_geo
            & (lat_f >= lat_min) & (lat_f <= lat_max)
            & (lon_f >= lon_min) & (lon_f <= lon_max)
        ):
            return None
        geo_out: dict[str, np.ndarray] = {"Latitude": lat_f, "Longitude": lon_f}
        zen_a = gdata.get("All_Data/ATMS-SDR-GEO_All/SatelliteZenithAngle")
        if zen_a is not None:
            geo_out["SatelliteZenithAngle"] = np.asarray(zen_a, dtype=np.float64)
        qf_a = gdata.get("All_Data/ATMS-SDR-GEO_All/QF1_ATMSSDRGEO")
        if qf_a is not None:
            geo_out["QF1_ATMSSDRGEO"] = np.asarray(qf_a, dtype=np.float64)
        lsm_a = gdata.get("All_Data/ATMS-SDR-GEO_All/LandSeaMask")
        if lsm_a is not None:
            geo_out["LandSeaMask"] = np.asarray(lsm_a, dtype=np.float64)
        return geo_out

    # Orbit-continuity coarse-to-fine scan: group by satellite sorted by timestamp, probe
    # 1-in-5 GATMO geolocation granules, then expand to 100% of consecutive granules within
    # +/- 8 min of any bounding-box hit.
    by_sat: dict[str, list[tuple[float, str, str, str, str, datetime]]] = {}
    for item in paired_granules:
        by_sat.setdefault(item[1], []).append(item)

    probe_step = 5
    probe_items: list[tuple[float, str, str, str, str, datetime]] = []
    for sat_items in by_sat.values():
        sat_items.sort(key=lambda it: it[5])
        if len(sat_items) <= probe_step:
            probe_items.extend(sat_items)
        else:
            p_idx = list(range(0, len(sat_items), probe_step))
            if p_idx[-1] != len(sat_items) - 1:
                p_idx.append(len(sat_items) - 1)
            probe_items.extend(sat_items[idx] for idx in p_idx)

    prefetched_geo: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    probed_misses: set[tuple[str, str]] = set()
    hit_times_by_sat: dict[str, list[datetime]] = {}
    if probe_items:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for item, ginfo in zip(probe_items, pool.map(_read_gatmo_in_bbox, probe_items)):
                gkey = (item[2], item[3])
                if ginfo is not None:
                    prefetched_geo[gkey] = ginfo
                    hit_times_by_sat.setdefault(item[1], []).append(item[5])
                else:
                    probed_misses.add(gkey)

    expand_window_s = 8.0 * 60.0
    scan_list: list[tuple[float, str, str, str, str, datetime]] = []
    for sat_short, sat_items in by_sat.items():
        hit_dts = hit_times_by_sat.get(sat_short)
        if not hit_dts:
            continue
        for item in sat_items:
            gkey = (item[2], item[3])
            if gkey in probed_misses:
                continue
            kdt = item[5]
            if any(abs((kdt - hdt).total_seconds()) <= expand_window_s for hdt in hit_dts):
                scan_list.append(item)
    scan_list.sort(key=lambda item: item[0])

    def _process_pair(item: tuple[float, str, str, str, str, datetime]) -> list[dict[str, Any]]:
        _, sat_short, bucket, gk, sk, kdt = item
        geo = prefetched_geo.get((bucket, gk))
        if geo is None:
            geo = _read_gatmo_in_bbox(item)
        if geo is None:
            return []

        spath = _fetch_cached(bucket, sk)
        if spath is None:
            return []
        try:
            sdata = _h5_read_fields(
                spath,
                [
                    "All_Data/ATMS-SDR_All/BrightnessTemperature",
                    "All_Data/ATMS-SDR_All/BrightnessTemperatureFactors",
                ],
            )
        finally:
            if cache_dir is None:
                spath.unlink(missing_ok=True)
        bt_raw = sdata.get("All_Data/ATMS-SDR_All/BrightnessTemperature")
        if bt_raw is None:
            return []
        bt_f = np.asarray(bt_raw, dtype=np.float64)
        fac = sdata.get("All_Data/ATMS-SDR_All/BrightnessTemperatureFactors")
        if fac is not None and np.asarray(fac).size >= 2 and bt_raw.dtype.kind in ("u", "i"):
            scale, offset = float(fac[0]), float(fac[1])
            bt_f = np.where(bt_raw >= 65528, np.nan, bt_f * scale + offset)

        arrs: dict[str, np.ndarray] = dict(geo)
        arrs["BrightnessTemperature"] = bt_f
        return parse_atms_sdr_dataset(
            arrs, bbox, satellite=sat_short, cycle_utc=target_utc, scan_utc=kdt,
            thin_km=thin_km, max_zenith_deg=max_zenith_deg or 50.0, edge_skip=edge_skip,
        )

    cap_hits = max(1, int(max_files))
    hits = 0
    if scan_list:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for gran_rows in pool.map(_process_pair, scan_list):
                if gran_rows:
                    rows.extend(gran_rows)
                    hits += 1
                    if hits >= cap_hits:
                        break

    if rows:
        rows = _dedup_mw_rows(
            rows,
            bbox,
            cycle_utc=target_utc,
            thin_km=thin_km,
            max_zenith_deg=max_zenith_deg,
            edge_skip=edge_skip,
            max_age_s=max_age_s,
        )

    return rows
