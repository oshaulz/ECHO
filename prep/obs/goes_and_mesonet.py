"""GOES ABI/AMV/TPW, GPS-IPW, and high-density mesonet observation fetchers."""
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


def _madis_float_array(*args: Any, **kwargs: Any) -> Any:
    return _facade()._madis_float_array(*args, **kwargs)


def _madis_decode_str_array(*args: Any, **kwargs: Any) -> Any:
    return _facade()._madis_decode_str_array(*args, **kwargs)


def _madis_decode_dd(*args: Any, **kwargs: Any) -> Any:
    return _facade()._madis_decode_dd(*args, **kwargs)


def build_madis_netcdf_url(*args: Any, **kwargs: Any) -> Any:
    return _facade().build_madis_netcdf_url(*args, **kwargs)


_MADIS_GOOD_DD = {"V", "S", "C", "G", "K", "T", "Z", ""}

GOES_AMV_API_URL = "https://mesonet.agron.iastate.edu/api/1/goes/amv.json"
GOES_ABI_RAD_API_URL = "https://mesonet.agron.iastate.edu/api/1/goes/abi_radiance.json"
GOES_S3_BUCKETS_EAST = ("noaa-goes19", "noaa-goes16", "noaa-goes18")
GOES_S3_BUCKETS_WEST = ("noaa-goes18", "noaa-goes19", "noaa-goes16")
GOES_S3_EAST_GROUP = ("noaa-goes19", "noaa-goes16")
GOES_S3_WEST_GROUP = ("noaa-goes18", "noaa-goes17")
_GOES_KEY_TS_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")
GPS_IPW_API_URL = "https://madis-data.ncep.noaa.gov/madisPublic1/data/LDAD/gpsmet/netCDF"
OK_MESONET_URL = "https://data.mesonet.org/data/public/mesonet/current/current.csv.txt"
NY_MESONET_URL = "https://api.nysmesonet.org/data/realtime/latest.json"
WTX_MESONET_URL = "https://www.mesonet.ttu.edu/data/current/current.json"
SYNOPTIC_API_URL = "https://api.synopticdata.com/v2/stations/latest"
IEM_RWIS_API_URL = "https://mesonet.agron.iastate.edu/api/1/rwis.json"


def parse_goes_amv_records(
    records: list[dict[str, Any]],
    bbox: tuple[float, float, float, float],
    *,
    cycle_utc: datetime | None = None,
    min_qi: float = 80.0,
    thin_deg: float = 0.75,
    max_age_s: float = 2700.0,
) -> list[dict[str, Any]]:
    """Parse GOES-16/18 Atmospheric Motion Vectors into horizontally thinned U3D/V3D rows (pressure -> MSL)."""
    lat_min, lon_min, lat_max, lon_max = bbox
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None
    best_by_bin: dict[tuple[int, int, int], tuple[float, dict[str, Any]]] = {}

    for idx, rec in enumerate(records):
        try:
            lat = float(rec["lat"])
            lon = float(rec["lon"])
            p_hpa = float(rec["p_hpa"])
            wdir = float(rec["wdir_deg"])
            spd = float(rec["wspd_ms"]) if rec.get("wspd_ms") is not None else float(rec["wspd_kt"]) * 0.514444
            qi = float(rec.get("qi", 100.0))
        except (KeyError, TypeError, ValueError):
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue
        if qi < min_qi or not (100.0 <= p_hpa <= 900.0) or not (0.0 <= spd <= 120.0 and 0.0 <= wdir <= 360.0):
            continue
        z_m = _pressure_hpa_to_msl_m(p_hpa)
        if not (1500.0 <= z_m <= 15500.0):
            continue
        time_s = float(rec.get("time_s", 0.0))
        ts_raw = rec.get("valid_utc") or rec.get("obs_time")
        if target_utc is not None and ts_raw is not None:
            odt = _parse_iso_utc(str(ts_raw))
            if odt is not None:
                time_s = (odt - target_utc).total_seconds()
        if abs(time_s) > max_age_s:
            continue

        bkey = (
            int(math.floor(lat / max(0.1, thin_deg))),
            int(math.floor(lon / max(0.1, thin_deg))),
            int(math.floor(z_m / 1500.0)),
        )
        prev = best_by_bin.get(bkey)
        if prev is None or qi > prev[0]:
            sat = str(rec.get("satellite") or "G16").upper().replace(" ", "")
            sig_z = 0.0
            if rec.get("sigma_z_m") is not None:
                try:
                    sig_z = max(0.0, float(rec["sigma_z_m"]))
                except (TypeError, ValueError):
                    sig_z = 0.0
            best_by_bin[bkey] = (qi, {
                "sid": f"AMV_{sat}_{idx:05d}",
                "lat": lat, "lon": lon, "z_m": z_m, "wdir": wdir, "spd": spd,
                "time_s": time_s, "qi": qi, "sigma_z_m": sig_z,
            })

    rows: list[dict[str, Any]] = []
    for _, item in best_by_bin.values():
        rad = math.radians(item["wdir"])
        err_uv = 2.2 if item["z_m"] < 5000.0 else 2.8
        rows.append({
            "station_id": item["sid"], "lat": item["lat"], "lon": item["lon"], "z_m": item["z_m"],
            "type": "U3D", "value": -item["spd"] * math.sin(rad), "error_std": err_uv,
            "land_mask": 1.0, "time_s": item["time_s"], "quality": item["qi"],
            "aux_param": item["sigma_z_m"], "source": "AMV",
        })
        rows.append({
            "station_id": item["sid"], "lat": item["lat"], "lon": item["lon"], "z_m": item["z_m"],
            "type": "V3D", "value": -item["spd"] * math.cos(rad), "error_std": err_uv,
            "land_mask": 1.0, "time_s": item["time_s"], "quality": item["qi"],
            "aux_param": item["sigma_z_m"], "source": "AMV",
        })
    return rows


def select_goes_s3_buckets(bbox: tuple[float, float, float, float]) -> tuple[str, ...]:
    """Choose priority-ordered NOAA GOES-R AWS S3 public buckets for a domain bbox."""
    lon_center = 0.5 * (float(bbox[1]) + float(bbox[3]))
    return GOES_S3_BUCKETS_WEST if lon_center < -105.0 else GOES_S3_BUCKETS_EAST


def select_goes_s3_bucket_groups(bbox: tuple[float, float, float, float]) -> tuple[tuple[str, ...], ...]:
    """Return GOES-R S3 bucket group(s) to fuse for a domain bbox.

    Continental/broad domains spanning the GOES-East (-75.2 W) / GOES-West (-137.2 W) seam
    fuse BOTH satellites so BC, Yukon/Alaska, and the upstream Pacific Ocean get low-zenith
    coverage alongside Eastern/Central North America.
    """
    lon_min, lon_max = float(bbox[1]), float(bbox[3])
    if lon_min < -105.0 and lon_max > -115.0:
        return (GOES_S3_EAST_GROUP, GOES_S3_WEST_GROUP)
    return (select_goes_s3_buckets(bbox),)


def select_goes_s3_products(base_product: str, bbox: tuple[float, float, float, float] | None = None) -> tuple[str, ...]:
    """Choose priority-ordered GOES-R scan sector products, defaulting to Full Disk (`*F`).

    Full Disk (`ABI-L2-CMIPF` / `ABI-L2-DMWF`) covers all of Canada up to the ~58-60 N
    geostationary limb cutoff plus the upstream Pacific/Atlantic, with graceful fallback to
    CONUS (`*C`) if Full Disk is unavailable.
    """
    _ = bbox
    base = base_product.strip().rstrip("CF")
    return (base + "F", base + "C")


def build_goes_s3_prefix(product: str, cycle_utc: datetime) -> str:
    """Build NOAA GOES-R AWS S3 key prefix for ABI-L2-CMIPC/F or ABI-L2-DMWC/F."""
    cyc = cycle_utc.astimezone(timezone.utc)
    prod = product.strip().strip("/")
    return f"{prod}/{cyc.strftime('%Y')}/{cyc.timetuple().tm_yday:03d}/{cyc.strftime('%H')}/OR_{prod}-"


def build_goes_s3_object_url(bucket: str, key: str) -> str:
    """Build public HTTPS URL for a NOAA GOES-R object in AWS S3."""
    return f"https://{bucket.strip()}.s3.amazonaws.com/{key.lstrip('/')}"


def _parse_goes_key_scan_utc(key: str) -> datetime | None:
    m = _GOES_KEY_TS_RE.search(key)
    if not m:
        return None
    yr, doy, hh, mm, ss = (int(g) for g in m.groups())
    try:
        return datetime.strptime(f"{yr}{doy:03d}{hh:02d}{mm:02d}{ss:02d}", "%Y%j%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


_DEAD_S3_BUCKETS: frozenset[str] = frozenset({"noaa-nesdis-ro-pds"})


def list_goes_s3_keys(bucket: str, prefix: str, *, timeout: int = 12) -> list[str]:
    """List matching keys in a public NOAA GOES-R AWS S3 bucket (handles ListObjectsV2 pagination)."""
    bname = bucket.strip()
    if bname.lower() in _DEAD_S3_BUCKETS:
        return []
    bucket_url = f"https://{bname}.s3.amazonaws.com"
    keys: list[str] = []
    token: str | None = None
    try:
        for _ in range(10):
            params: dict[str, Any] = {"list-type": "2", "prefix": prefix}
            if token:
                params["continuation-token"] = token
            r = _http_get(bucket_url, params=params, timeout=timeout)
            if r.status_code != 200 or not r.text:
                break
            keys.extend(re.findall(r"<Key>([^<]+)</Key>", r.text))
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", r.text)
            if not m:
                break
            token = m.group(1)
        return keys
    except Exception:
        return keys


def find_closest_goes_s3_object(
    product: str,
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime,
    *,
    channel_tag: str | None = None,
    window_min: int = 30,
    timeout: int = 12,
    buckets: tuple[str, ...] | None = None,
) -> tuple[str, str, str, datetime] | None:
    """Find the closest GOES-R AWS S3 NetCDF-4 object within window_min of cycle_utc.

    Returns `(bucket, key, url, scan_utc)` or `None` if unavailable.
    """
    target_utc = cycle_utc.astimezone(timezone.utc)
    max_dt_s = float(window_min) * 60.0
    hour_anchors: list[datetime] = []
    for dt_h in (target_utc - timedelta(minutes=window_min), target_utc, target_utc + timedelta(minutes=window_min)):
        anchor = dt_h.replace(minute=0, second=0, microsecond=0)
        if anchor not in hour_anchors:
            hour_anchors.append(anchor)

    ch_pat = f"{channel_tag.strip().upper()}_" if channel_tag else None
    best: tuple[float, str, str, str, datetime] | None = None
    bucket_list = buckets if buckets is not None else select_goes_s3_buckets(bbox)
    for bucket in bucket_list:
        for anchor in hour_anchors:
            prefix = build_goes_s3_prefix(product, anchor)
            for key in list_goes_s3_keys(bucket, prefix, timeout=timeout):
                if not key.endswith(".nc"):
                    continue
                if ch_pat is not None and ch_pat not in key:
                    continue
                scan_dt = _parse_goes_key_scan_utc(key)
                if scan_dt is None:
                    continue
                diff = abs((scan_dt - target_utc).total_seconds())
                if diff <= max_dt_s and (best is None or diff < best[0]):
                    best = (diff, bucket, key, build_goes_s3_object_url(bucket, key), scan_dt)
        if best is not None:
            break
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def _goes_abi_xy_to_latlon_zenith(
    x_rad: np.ndarray,
    y_rad: np.ndarray,
    proj_attrs: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert GOES-R ABI fixed-grid scan angles (x, y) [rad] -> (lat, lon, sat_zenith_deg) via NOAA PUG GRS80."""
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

    # Satellite zenith angle: angle between ellipsoid outward normal at P=(h_sat-sx, -sy, sz)
    # and line-of-sight vector V = S - P = (sx, sy, -sz).
    px, py, pz = h_sat - sx, -sy, sz
    nx_e, ny_e, nz_e = px / (r_eq * r_eq), py / (r_eq * r_eq), pz / (r_pol * r_pol)
    n_norm = np.sqrt(np.maximum(1.0e-30, nx_e * nx_e + ny_e * ny_e + nz_e * nz_e))
    v_norm = np.sqrt(np.maximum(1.0e-30, sx * sx + sy * sy + sz * sz))
    cos_z = np.clip((nx_e * sx + ny_e * sy - nz_e * sz) / (n_norm * v_norm), -1.0, 1.0)
    zen_deg = np.rad2deg(np.arccos(cos_z))
    return (
        np.where(valid, lat, np.nan),
        np.where(valid, lon, np.nan),
        np.where(valid, zen_deg, np.nan),
    )


def parse_goes_dmw_dataset(
    ds: Any,
    bbox: tuple[float, float, float, float],
    *,
    satellite: str = "G16",
    scan_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Extract GOES AMV record dicts from an opened GOES-R ABI-L2-DMWC NetCDF-4 dataset."""
    vs = ds.variables
    for req in ("lat", "lon", "pressure", "wind_speed", "wind_direction"):
        if req not in vs:
            return []

    def _arr(name: str) -> np.ndarray:
        raw = vs[name][:]
        return np.asarray(raw.filled(np.nan) if np.ma.isMaskedArray(raw) else raw, dtype=np.float64).ravel()

    lats = _arr("lat")
    lons = _arr("lon")
    pres = _arr("pressure")
    wspd = _arr("wind_speed")
    wdir = _arr("wind_direction")
    dqf = _arr("DQF") if "DQF" in vs else np.zeros_like(lats)
    qi_arr = _arr("QI") if "QI" in vs else None

    lat_min, lon_min, lat_max, lon_max = bbox
    valid_iso = scan_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if scan_utc is not None else None
    n = min(lats.size, lons.size, pres.size, wspd.size, wdir.size)
    recs: list[dict[str, Any]] = []
    for i in range(n):
        la, lo, pr, sp, wd = float(lats[i]), float(lons[i]), float(pres[i]), float(wspd[i]), float(wdir[i])
        if not (math.isfinite(la) and math.isfinite(lo) and math.isfinite(pr) and math.isfinite(sp) and math.isfinite(wd)):
            continue
        if not (lat_min <= la <= lat_max and lon_min <= lo <= lon_max):
            continue
        if pr > 2000.0:
            pr *= 0.01  # Pa -> hPa guard
        dq = float(dqf[i]) if i < dqf.size and math.isfinite(float(dqf[i])) else 0.0
        if dq > 0.5:
            continue
        qi = float(qi_arr[i]) if (qi_arr is not None and i < qi_arr.size and math.isfinite(float(qi_arr[i]))) else 92.0
        if 0.0 < qi <= 1.0:
            qi *= 100.0
        recs.append({
            "satellite": satellite,
            "lat": la,
            "lon": lo,
            "p_hpa": pr,
            "wspd_ms": sp,
            "wdir_deg": wd,
            "qi": qi,
            "valid_utc": valid_iso,
        })
    return recs


def parse_goes_abi_cmi_dataset(
    ds: Any,
    bbox: tuple[float, float, float, float],
    channel: str,
    *,
    satellite: str = "G16",
    scan_utc: datetime | None = None,
    stride: int = 8,
) -> list[dict[str, Any]]:
    """Extract subsampled GOES ABI brightness-temperature dicts from an ABI-L2-CMIPC NetCDF-4 dataset."""
    vs = ds.variables
    if "CMI" not in vs or "x" not in vs or "y" not in vs:
        return []
    st = max(1, int(stride))
    x_rad = np.asarray(vs["x"][::st], dtype=np.float64)
    y_rad = np.asarray(vs["y"][::st], dtype=np.float64)
    cmi_raw = vs["CMI"][::st, ::st]
    cmi = np.asarray(cmi_raw.filled(np.nan) if np.ma.isMaskedArray(cmi_raw) else cmi_raw, dtype=np.float64)
    proj_attrs: dict[str, Any] = {}
    if "goes_imager_projection" in vs:
        pv = vs["goes_imager_projection"]
        ncattrs = pv.ncattrs() if hasattr(pv, "ncattrs") else ()
        proj_attrs = {a: getattr(pv, a) for a in ncattrs}
    glat, glon, gzen = _goes_abi_xy_to_latlon_zenith(x_rad, y_rad, proj_attrs)

    lat_min, lon_min, lat_max, lon_max = bbox
    mask = (
        np.isfinite(glat) & np.isfinite(glon) & np.isfinite(cmi) & np.isfinite(gzen)
        & (cmi >= 170.0) & (cmi <= 340.0)
        & (glat >= lat_min) & (glat <= lat_max)
        & (glon >= lon_min) & (glon <= lon_max)
    )
    if not np.any(mask):
        return []
    valid_iso = scan_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if scan_utc is not None else None
    jj, ii = np.where(mask)
    recs: list[dict[str, Any]] = []
    for j, i in zip(jj.tolist(), ii.tolist()):
        recs.append({
            "satellite": satellite,
            "channel": channel.strip().upper(),
            "lat": float(glat[j, i]),
            "lon": float(glon[j, i]),
            "bt_k": float(cmi[j, i]),
            "sat_zenith_deg": float(gzen[j, i]),
            "valid_utc": valid_iso,
        })
    return recs


def fetch_goes_amv_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    *,
    min_qi: float = 80.0,
    thin_deg: float = 0.75,
    window_min: int = 45,
    timeout: int = 15,
    use_s3: bool = True,
    channels: tuple[str, ...] = ("C08", "C14"),
    cache_dir: str | Path | None = None,
    dataset_cls: Any = None,
) -> list[dict[str, Any]]:
    """Fetch GOES-16/18/19 AMVs via NOAA AWS S3 (ABI-L2-DMWC), with graceful JSON fallback."""
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else datetime.now(timezone.utc)
    lat_min, lon_min, lat_max, lon_max = bbox
    ds_opener = dataset_cls if dataset_cls is not None else _NC4Dataset

    # Primary: Public NOAA AWS S3 Full Disk ABI-L2-DMWF (fallback DMWC), fusing GOES-East + GOES-West
    if use_s3 and ds_opener is not None:
        import tempfile
        s3_recs: list[dict[str, Any]] = []
        dmw_products = select_goes_s3_products("ABI-L2-DMW", bbox)
        bucket_groups = select_goes_s3_bucket_groups(bbox)
        for bgroup in bucket_groups:
            for ch in channels:
                found = None
                for prod in dmw_products:
                    found = _facade().find_closest_goes_s3_object(
                        prod, bbox, target_utc, channel_tag=ch, window_min=window_min,
                        timeout=timeout, buckets=bgroup,
                    )
                    if found is not None:
                        break
                if found is None:
                    continue
                bucket, key, url, scan_dt = found
                sat_tag = "G" + bucket.split("goes")[-1] if "goes" in bucket else "G16"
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
                    with ds_opener(str(nc_path), "r") as ds:
                        s3_recs.extend(parse_goes_dmw_dataset(ds, bbox, satellite=sat_tag, scan_utc=scan_dt))
                except Exception:
                    continue
                finally:
                    if tmp_path is not None:
                        tmp_path.unlink(missing_ok=True)
        if s3_recs:
            return parse_goes_amv_records(
                s3_recs, bbox, cycle_utc=target_utc, min_qi=min_qi, thin_deg=thin_deg,
                max_age_s=float(window_min) * 60.0,
            )

    # Fallback: Legacy JSON API endpoint
    try:
        r = _http_get(
            GOES_AMV_API_URL,
            params={
                "bbox": f"{lat_min:.2f},{lon_min:.2f},{lat_max:.2f},{lon_max:.2f}",
                "valid": target_utc.strftime("%Y-%m-%dT%H:%MZ"),
                "window_min": str(window_min),
            },
            timeout=timeout,
        )
        if r.status_code != 200 or not r.text.strip():
            return []
        payload = r.json()
        recs = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(recs, list):
            return []
        return parse_goes_amv_records(
            recs, bbox, cycle_utc=target_utc, min_qi=min_qi, thin_deg=thin_deg,
            max_age_s=float(window_min) * 60.0,
        )
    except Exception:
        return []


def parse_gps_ipw_records(
    records: list[dict[str, Any]],
    bbox: tuple[float, float, float, float],
    *,
    cycle_utc: datetime | None = None,
    max_age_s: float = 2700.0,
) -> list[dict[str, Any]]:
    """Parse NOAA GSL/SuomiNet GPS-IPW integrated precipitable water [mm] records with QC."""
    lat_min, lon_min, lat_max, lon_max = bbox
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None
    out: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        try:
            lat = float(rec["lat"])
            lon = float(rec["lon"])
            ipw_mm = float(rec["ipw_mm"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue
        if not (0.5 <= ipw_mm <= 90.0):
            continue
        time_s = float(rec.get("time_s", 0.0))
        ts_raw = rec.get("valid_utc") or rec.get("obs_time")
        if target_utc is not None and ts_raw is not None:
            odt = _parse_iso_utc(str(ts_raw))
            if odt is not None:
                time_s = (odt - target_utc).total_seconds()
        if abs(time_s) > max_age_s:
            continue
        sid = str(rec.get("station_id") or f"GPS_{idx:04d}").strip()
        out.append({
            "station_id": sid if sid.upper().startswith("GPS_") else f"GPS_{sid}",
            "lat": lat, "lon": lon, "z_m": float(rec.get("elev_m", 0.0) or 0.0),
            "type": "PWAT", "value": ipw_mm, "error_std": 1.5, "land_mask": 1.0, "time_s": time_s,
        })
    return out


def parse_madis_gpsmet_dataset(
    ds: Any,
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime,
    *,
    window_min: int = 45,
) -> list[dict[str, Any]]:
    """Parse an opened NOAA MADIS `LDAD/gpsmet` NetCDF dataset into ECHO `PWAT` (ObsType::IPW) rows."""
    vs = ds.variables if hasattr(ds, "variables") else ds
    lat_var = next((k for k in ("latitude", "stationLat", "staLat") if k in vs), None)
    lon_var = next((k for k in ("longitude", "stationLon", "staLon") if k in vs), None)
    pwv_var = next((k for k in ("precipWater", "PWV", "pwv", "ipw", "IPW", "totalPrecipWater") if k in vs), None)
    if lat_var is None or lon_var is None or pwv_var is None:
        return []

    raw_lat = vs[lat_var][:]
    lats = np.asarray(raw_lat.filled(np.nan) if np.ma.isMaskedArray(raw_lat) else raw_lat, dtype=np.float64).ravel()
    raw_lon = vs[lon_var][:]
    lons = np.asarray(raw_lon.filled(np.nan) if np.ma.isMaskedArray(raw_lon) else raw_lon, dtype=np.float64).ravel()
    n = min(len(lats), len(lons))
    if n == 0:
        return []
    lats = lats[:n]
    lons = ((lons[:n] + 180.0) % 360.0) - 180.0

    pwv_raw = vs[pwv_var][:]
    pwv = np.asarray(pwv_raw.filled(np.nan) if np.ma.isMaskedArray(pwv_raw) else pwv_raw, dtype=np.float64).ravel()[:n]
    for _fv_attr in ("_FillValue", "missing_value"):
        fv = getattr(vs[pwv_var], _fv_attr, None)
        if fv is not None:
            try:
                fvf = float(np.asarray(fv).ravel()[0])
                if math.isfinite(fvf):
                    pwv = np.where(np.isclose(pwv, fvf, rtol=0.0, atol=1.0e-6), np.nan, pwv)
            except Exception:
                pass
    pwv = np.where((np.abs(pwv) > 1.0e15) | (pwv >= 1000.0), np.nan, pwv)

    raw_units = getattr(vs[pwv_var], "units", "")
    if isinstance(raw_units, (bytes, bytearray, np.bytes_)):
        units_str = bytes(raw_units).decode("ascii", errors="ignore").strip().lower()
    else:
        units_str = str(raw_units or "").strip().lower()
    if "cm" in units_str or "centimeter" in units_str:
        unit_scale = 10.0
    elif units_str in ("m", "meter", "meters", "metre", "metres"):
        unit_scale = 1000.0
    elif "mm" in units_str or "millimeter" in units_str or "kg" in units_str:
        unit_scale = 1.0
    else:
        fin = pwv[np.isfinite(pwv) & (pwv > 0.0) & (pwv < 1000.0)]
        med = float(np.median(fin)) if fin.size > 0 else 20.0
        if med < 0.12:
            unit_scale = 1000.0
        elif med < 7.0:
            unit_scale = 10.0
        else:
            unit_scale = 1.0
    pwv_mm = pwv * unit_scale

    elev = _madis_float_array(vs, "elevation", n)
    if elev is None:
        elev = _madis_float_array(vs, "stationElev", n)
    t_var = next((k for k in ("observationTime", "timeObs", "obsTime") if k in vs), None)
    t_obs = _madis_float_array(vs, t_var, n) if t_var is not None else None
    dd_var = next((k for k in (f"{pwv_var}DD", "precipWaterDD", "PWVDD") if k in vs), None)

    lat_min, lon_min, lat_max, lon_max = bbox
    target_epoch = cycle_utc.astimezone(timezone.utc).timestamp()
    max_age_s = float(window_min) * 60.0
    if t_obs is not None:
        dt_arr = t_obs - target_epoch
    else:
        dt_arr = np.zeros(n, dtype=np.float64)

    mask = (
        np.isfinite(lats) & np.isfinite(lons) & np.isfinite(pwv_mm) & np.isfinite(dt_arr)
        & (lats >= lat_min) & (lats <= lat_max)
        & (lons >= lon_min) & (lons <= lon_max)
        & (pwv_mm >= 0.5) & (pwv_mm <= 90.0)
        & (np.abs(dt_arr) <= max_age_s)
    )
    idxs = np.nonzero(mask)[0]
    if idxs.size == 0:
        return []

    id_var = next((k for k in ("stationId", "stationName", "staName") if k in vs), None)
    sids = _madis_decode_str_array(vs[id_var][idxs]) if id_var is not None else [f"GPS_{int(i):04d}" for i in idxs]
    dds = _madis_decode_dd(vs[dd_var][idxs]) if dd_var is not None else ["V"] * len(idxs)

    best_by_sid: dict[str, tuple[float, dict[str, Any]]] = {}
    for pos, i in enumerate(idxs):
        if dds[pos] and dds[pos] not in _MADIS_GOOD_DD:
            continue
        sid_raw = (sids[pos] or f"{int(i):04d}").strip()
        sid = sid_raw if sid_raw.upper().startswith("GPS_") else f"GPS_{sid_raw}"
        dts = float(dt_arr[i])
        score = (1000.0 if dds[pos] == "V" else 0.0) - abs(dts)
        prev = best_by_sid.get(sid)
        if prev is not None and score <= prev[0]:
            continue
        ev = float(elev[i]) if (elev is not None and math.isfinite(float(elev[i])) and -200.0 <= float(elev[i]) <= 6000.0) else 0.0
        best_by_sid[sid] = (
            score,
            {
                "station_id": sid,
                "lat": float(lats[i]),
                "lon": float(lons[i]),
                "z_m": ev,
                "type": "PWAT",
                "value": float(pwv_mm[i]),
                "error_std": 1.5,
                "land_mask": 1.0,
                "time_s": dts,
                "quality": 100.0 if dds[pos] == "V" else 90.0,
                "aux_param": 0.0,
            },
        )
    return [item for _, item in best_by_sid.values()]


def fetch_gps_ipw_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    *,
    window_min: int = 45,
    timeout: int = 15,
    cache_dir: str | Path | None = None,
    dataset_opener: Any = None,
) -> list[dict[str, Any]]:
    """Fetch GPS-IPW integrated precipitable water obs via NOAA MADIS `LDAD/gpsmet` NetCDF (non-fatal offline)."""
    import gzip
    import tempfile

    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else datetime.now(timezone.utc)
    age_h = abs((datetime.now(timezone.utc) - target_utc).total_seconds()) / 3600.0
    prefer_archive = age_h > 20.0

    hour_anchors: list[datetime] = []
    for dt_m in (-window_min, 0, window_min):
        h = (target_utc + timedelta(minutes=dt_m)).replace(minute=0, second=0, microsecond=0)
        if h not in hour_anchors:
            hour_anchors.append(h)

    def _open_nc(raw_bytes: bytes):
        if dataset_opener is not None:
            return dataset_opener(raw_bytes)
        try:
            from scipy.io import netcdf_file
            return netcdf_file(io.BytesIO(raw_bytes), "r", mmap=False)
        except Exception:
            if _NC4Dataset is not None:
                tf = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
                tf.write(raw_bytes)
                tf.close()
                try:
                    return _NC4Dataset(tf.name, "r")
                finally:
                    Path(tf.name).unlink(missing_ok=True)
            raise

    all_rows: list[dict[str, Any]] = []
    for h_utc in hour_anchors:
        raw_nc: bytes | None = None
        cpath: Path | None = None
        if cache_dir is not None:
            cdir = Path(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            cpath = cdir / f"madis_gpsmet_{h_utc.strftime('%Y%m%d_%H00')}.nc.gz"
            if cpath.exists() and cpath.stat().st_size > 128:
                try:
                    raw_nc = gzip.decompress(cpath.read_bytes())
                except Exception:
                    raw_nc = None
        if raw_nc is None:
            url_order = (
                (build_madis_netcdf_url("gpsmet", h_utc, archive=True),)
                if prefer_archive else
                (build_madis_netcdf_url("gpsmet", h_utc, archive=False),
                 build_madis_netcdf_url("gpsmet", h_utc, archive=True))
            )
            for url in url_order:
                try:
                    r = _http_get(url, timeout=timeout)
                    if r.status_code != 200:
                        continue
                    content = getattr(r, "content", b"")
                    if isinstance(content, (bytes, bytearray)) and len(content) >= 2 and content[:2] == b"\x1f\x8b":
                        raw_nc = gzip.decompress(content)
                        if cpath is not None:
                            cpath.write_bytes(content)
                        break
                    # Backwards-compatible JSON response fallback (for mocked/JSON endpoints)
                    if hasattr(r, "json"):
                        payload = r.json()
                        recs = payload.get("data") if isinstance(payload, dict) else payload
                        if isinstance(recs, list):
                            return parse_gps_ipw_records(
                                recs, bbox, cycle_utc=target_utc, max_age_s=float(window_min) * 60.0
                            )
                except Exception:
                    continue
        if raw_nc is None:
            continue
        try:
            nc_obj = _open_nc(raw_nc)
            try:
                all_rows.extend(
                    parse_madis_gpsmet_dataset(nc_obj, bbox, target_utc, window_min=window_min)
                )
            finally:
                if hasattr(nc_obj, "close"):
                    nc_obj.close()
        except Exception:
            continue

    # Deduplicate across bracketing hourly files by station_id (closest to cycle_utc)
    if len(all_rows) > 1:
        best: dict[str, dict[str, Any]] = {}
        for row in all_rows:
            sid = row["station_id"]
            prev = best.get(sid)
            if prev is None or abs(float(row["time_s"])) < abs(float(prev["time_s"])):
                best[sid] = row
        return list(best.values())
    return all_rows


def _goes_var_attr(var: Any, name: str, default: Any = None) -> Any:
    """Read a NetCDF4 or h5py variable attribute safely."""
    attrs = getattr(var, "attrs", None)
    if attrs is not None and name in attrs:
        val = attrs[name]
        return val.item() if hasattr(val, "item") and np.ndim(val) == 0 else val
    val = getattr(var, name, default)
    return val.item() if hasattr(val, "item") and np.ndim(val) == 0 else val


def _read_goes_var_scaled(
    vs: Any,
    name: str,
    slc: Any = None,
    *,
    apply_scale: bool = True,
) -> np.ndarray | None:
    """Read a GOES-R ABI variable from netCDF4, h5py, or dict mocks with scale/offset & fill handling."""
    if name not in vs:
        return None
    var = vs[name]
    raw = var[:] if slc is None else var[slc]
    if np.ma.isMaskedArray(raw):
        return np.asarray(raw.astype(np.float64).filled(np.nan), dtype=np.float64)

    arr_raw = np.asarray(raw)
    arr = arr_raw.astype(np.float64, copy=True)
    for fv_name in ("_FillValue", "missing_value"):
        fv = _goes_var_attr(var, fv_name, None)
        if fv is not None:
            try:
                fvf = float(np.asarray(fv).ravel()[0])
                if math.isfinite(fvf):
                    arr[np.isclose(arr, fvf, rtol=0.0, atol=1.0e-6)] = np.nan
            except Exception:
                pass
    if apply_scale and arr_raw.dtype.kind in ("i", "u"):
        sf = _goes_var_attr(var, "scale_factor", None)
        ao = _goes_var_attr(var, "add_offset", None)
        if sf is not None or ao is not None:
            scale = float(np.asarray(sf).ravel()[0]) if sf is not None else 1.0
            offset = float(np.asarray(ao).ravel()[0]) if ao is not None else 0.0
            arr = arr * scale + offset
    return arr


def _thin_goes_tpw_rows(
    rows: list[dict[str, Any]],
    thin_deg: float,
) -> list[dict[str, Any]]:
    """Thin GOES ABI TPW (IPW) rows to one obs per thin_deg cell, preferring lowest zenith angle."""
    if not rows or thin_deg <= 0.0:
        return rows
    best: dict[tuple[int, int], tuple[float, float, dict[str, Any]]] = {}
    inv_d = 1.0 / float(thin_deg)
    for r in rows:
        bkey = (int(math.floor(float(r["lat"]) * inv_d)), int(math.floor(float(r["lon"]) * inv_d)))
        zen = float(r.get("aux_param", 0.0))
        dt_abs = abs(float(r.get("time_s", 0.0)))
        prev = best.get(bkey)
        if prev is None or (zen, dt_abs) < (prev[0], prev[1]):
            best[bkey] = (zen, dt_abs, r)
    return [item[2] for item in best.values()]


def parse_goes_tpw_dataset(
    ds: Any,
    bbox: tuple[float, float, float, float],
    *,
    satellite: str = "G19",
    cycle_utc: datetime | None = None,
    scan_utc: datetime | None = None,
    thin_deg: float = 0.45,
    max_zenith_deg: float = 65.0,
    min_tpw_mm: float = 1.0,
    max_tpw_mm: float = 90.0,
    max_age_s: float = 2700.0,
    pixel_stride: int = 1,
) -> list[dict[str, Any]]:
    """Parse an opened GOES-19/18 `ABI-L2-TPWF`/`TPWC` NetCDF-4 dataset into ECHO `IPW` rows.

    Filters strictly to clear-sky good-quality retrievals (`DQF_Overall == 0`, and `DQF_Retrieval == 0`
    when present), converts geostationary fixed-grid `(x, y)` to `(lat, lon, sat_zenith_deg)`,
    vectorizes spatial thinning at `thin_deg`, and emits `type="IPW"` in mm (= kg/m^2) matching
    `src/io/real_case_io.cpp` (`ObsType::IPW`).
    """
    vs = ds.variables if hasattr(ds, "variables") else ds
    tpw_name = "TPW" if "TPW" in vs else ("tpw" if "tpw" in vs else None)
    if tpw_name is None or "x" not in vs or "y" not in vs:
        return []

    time_s = 0.0
    if cycle_utc is not None and scan_utc is not None:
        time_s = (scan_utc.astimezone(timezone.utc) - cycle_utc.astimezone(timezone.utc)).total_seconds()
    if abs(time_s) > float(max_age_s):
        return []

    st = max(1, int(pixel_stride))
    x_rad = _read_goes_var_scaled(vs, "x", slice(None, None, st), apply_scale=True)
    y_rad = _read_goes_var_scaled(vs, "y", slice(None, None, st), apply_scale=True)
    tpw = _read_goes_var_scaled(vs, tpw_name, (slice(None, None, st), slice(None, None, st)), apply_scale=True)
    if x_rad is None or y_rad is None or tpw is None or tpw.ndim != 2:
        return []

    # Unit guard: GOES ABI-L2-TPWF is in mm (= kg/m^2); handle cm or m if ever encountered
    raw_units = _goes_var_attr(vs[tpw_name], "units", "mm")
    if isinstance(raw_units, (bytes, bytearray, np.bytes_)):
        units_str = bytes(raw_units).decode("ascii", errors="ignore").strip().lower()
    else:
        units_str = str(raw_units or "mm").strip().lower()
    if "cm" in units_str or "centimeter" in units_str:
        tpw = tpw * 10.0
    elif units_str in ("m", "meter", "meters", "metre", "metres"):
        tpw = tpw * 1000.0

    dqf_name = "DQF_Overall" if "DQF_Overall" in vs else ("DQF" if "DQF" in vs else None)
    dqf_ok = np.ones(tpw.shape, dtype=bool)
    if dqf_name is not None:
        dqf = _read_goes_var_scaled(vs, dqf_name, (slice(None, None, st), slice(None, None, st)), apply_scale=False)
        if dqf is not None and dqf.shape == tpw.shape:
            dqf_ok &= np.isfinite(dqf) & (dqf == 0.0)
    if "DQF_Retrieval" in vs:
        dqf_r = _read_goes_var_scaled(
            vs, "DQF_Retrieval", (slice(None, None, st), slice(None, None, st)), apply_scale=False
        )
        if dqf_r is not None and dqf_r.shape == tpw.shape:
            dqf_ok &= np.isfinite(dqf_r) & (dqf_r == 0.0)

    proj_attrs: dict[str, Any] = {}
    if "goes_imager_projection" in vs:
        pv = vs["goes_imager_projection"]
        if hasattr(pv, "ncattrs"):
            proj_attrs = {a: getattr(pv, a) for a in pv.ncattrs()}
        elif hasattr(pv, "attrs"):
            proj_attrs = {a: pv.attrs[a] for a in pv.attrs}

    glat, glon, gzen = _goes_abi_xy_to_latlon_zenith(x_rad, y_rad, proj_attrs)
    lat_min, lon_min, lat_max, lon_max = bbox
    mask = (
        dqf_ok
        & np.isfinite(glat) & np.isfinite(glon) & np.isfinite(tpw) & np.isfinite(gzen)
        & (gzen >= 0.0) & (gzen <= float(max_zenith_deg))
        & (tpw >= float(min_tpw_mm)) & (tpw <= float(max_tpw_mm))
        & (glat >= lat_min) & (glat <= lat_max)
        & (glon >= lon_min) & (glon <= lon_max)
    )
    if not np.any(mask):
        return []

    jj, ii = np.nonzero(mask)
    lats_v = glat[jj, ii]
    lons_v = glon[jj, ii]
    tpw_v = tpw[jj, ii]
    zen_v = gzen[jj, ii]

    if thin_deg > 0.0 and lats_v.size > 1:
        inv_d = 1.0 / float(thin_deg)
        lat_bins = np.floor(lats_v * inv_d).astype(np.int64)
        lon_bins = np.floor(lons_v * inv_d).astype(np.int64)
        # Prefer lowest satellite zenith angle within each spatial thinning cell
        order = np.argsort(zen_v, kind="mergesort")
        cell_keys = (lat_bins[order] << 32) ^ (lon_bins[order] & 0xFFFFFFFF)
        _, first_idx = np.unique(cell_keys, return_index=True)
        keep = order[np.sort(first_idx)]
    else:
        keep = np.arange(lats_v.size, dtype=np.int64)

    sat_tag = satellite.strip().upper() or "G19"
    out: list[dict[str, Any]] = []
    for k in keep.tolist():
        zen_f = float(zen_v[k])
        err_mm = round(2.0 + 0.02 * max(0.0, zen_f - 40.0), 3)
        out.append({
            "station_id": f"{sat_tag}_TPW_{int(jj[k]) * st:04d}_{int(ii[k]) * st:04d}",
            "lat": float(lats_v[k]),
            "lon": float(lons_v[k]),
            "z_m": 0.0,
            "type": "IPW",
            "value": float(tpw_v[k]),
            "error_std": err_mm,
            "land_mask": 1.0,
            "time_s": float(time_s),
            "quality": 100.0,
            "aux_param": zen_f,
        })
    return out


def fetch_goes_tpw_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    *,
    thin_deg: float = 0.45,
    window_min: int = 30,
    max_zenith_deg: float = 65.0,
    min_tpw_mm: float = 1.0,
    max_tpw_mm: float = 90.0,
    pixel_stride: int = 1,
    timeout: int = 15,
    cache_dir: str | Path | None = None,
    dataset_cls: Any = None,
    local_files: list[str | Path] | None = None,
) -> list[dict[str, Any]]:
    """Fetch clear-sky GOES-19/18 `ABI-L2-TPWF` Total Precipitable Water obs (`type="IPW"`) from AWS S3.

    Fuses GOES-East (`noaa-goes19`, fallback `noaa-goes16`) and GOES-West (`noaa-goes18`, fallback
    `noaa-goes17`) Full-Disk 10 km TPW (~1.1 MB/file) with disk caching, strict `DQF_Overall == 0`
    clear-sky QC, zenith-optimal seam thinning (`thin_deg`, default 0.45 deg), and zero-crash
    offline fallback returning `[]`.
    """
    import tempfile

    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else datetime.now(timezone.utc)
    max_age_s = float(window_min) * 60.0

    ds_opener = dataset_cls if dataset_cls is not None else _NC4Dataset
    if ds_opener is None:
        try:
            import h5py
            ds_opener = h5py.File
        except Exception:
            ds_opener = None

    def _open_and_parse(nc_path: Path, sat_tag: str, scan_dt: datetime | None) -> list[dict[str, Any]]:
        if ds_opener is None:
            return []
        with ds_opener(str(nc_path), "r") as ds:
            return parse_goes_tpw_dataset(
                ds,
                bbox,
                satellite=sat_tag,
                cycle_utc=target_utc,
                scan_utc=scan_dt,
                thin_deg=thin_deg,
                max_zenith_deg=max_zenith_deg,
                min_tpw_mm=min_tpw_mm,
                max_tpw_mm=max_tpw_mm,
                max_age_s=max_age_s,
                pixel_stride=pixel_stride,
            )

    rows: list[dict[str, Any]] = []
    if local_files:
        for lf in local_files:
            fpath = Path(lf)
            try:
                scan_dt = _parse_goes_key_scan_utc(fpath.name)
                m_sat = re.search(r"_(G\d{2})_", fpath.name.upper())
                sat_tag = m_sat.group(1) if m_sat else "G19"
                rows.extend(_open_and_parse(fpath, sat_tag, scan_dt))
            except Exception:
                continue
        return _thin_goes_tpw_rows(rows, thin_deg) if len(local_files) > 1 else rows

    if ds_opener is None:
        return []

    tpw_products = select_goes_s3_products("ABI-L2-TPW", bbox)
    bucket_groups = select_goes_s3_bucket_groups(bbox)
    n_sats = 0
    for bgroup in bucket_groups:
        found = None
        for prod in tpw_products:
            try:
                found = _facade().find_closest_goes_s3_object(
                    prod, bbox, target_utc, window_min=window_min, timeout=timeout, buckets=bgroup
                )
            except Exception:
                found = None
            if found is not None:
                break
        if found is None:
            continue
        bucket, key, url, scan_dt = found
        sat_tag = "G" + bucket.split("goes")[-1] if "goes" in bucket else "G19"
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
            sat_rows = _open_and_parse(nc_path, sat_tag, scan_dt)
            if sat_rows:
                rows.extend(sat_rows)
                n_sats += 1
        except Exception:
            continue
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    return _thin_goes_tpw_rows(rows, thin_deg) if n_sats > 1 else rows


# ============================================================================
# High-Density Mesonets (OK/NY/WTX/Synoptic/RWIS) + Exposure QC
#           & GOES-16/18 ABI WV/IR Radiances CSV Output
# ============================================================================
_MESONET_PREFIX: dict[str, str] = {
    "okmesonet": "OKM",
    "nymesonet": "NYM",
    "wtxmesonet": "WTX",
    "synoptic": "SYN",
    "rwis": "RWIS",
    "mesonet": "MESO",
}

_MESONET_BAD_EXPOSURE = frozenset({
    "poor", "sheltered", "obstructed", "bad", "suspect", "failed", "road_only", "pavement_only",
})

_GOES_ABI_CHANNEL_TYPES: dict[str, tuple[str, float]] = {
    "C08": ("ABI_WV62", 1.6),   # 6.2 um upper-tropospheric water vapor [K]
    "C09": ("ABI_WV69", 1.6),   # 6.9 um mid-tropospheric water vapor [K]
    "C10": ("ABI_WV73", 1.8),   # 7.3 um lower-tropospheric water vapor [K]
    "C13": ("ABI_IR103", 2.0),  # 10.3 um clean LWIR window [K]
}


def _mesonet_temp_c(rec: dict[str, Any]) -> float | None:
    for key in ("temp_c", "tair_c", "air_temp_c", "t2m_c"):
        if rec.get(key) is not None:
            try:
                return float(rec[key])
            except (TypeError, ValueError):
                pass
    for key in ("temp_k", "t2m_k"):
        if rec.get(key) is not None:
            try:
                return float(rec[key]) - 273.15
            except (TypeError, ValueError):
                pass
    for key in ("temp_f", "tmpf"):
        if rec.get(key) is not None:
            try:
                return (float(rec[key]) - 32.0) * (5.0 / 9.0)
            except (TypeError, ValueError):
                pass
    return None


def _mesonet_dewp_c(rec: dict[str, Any], temp_c: float | None) -> float | None:
    for key in ("dewp_c", "td_c", "dewpoint_c"):
        if rec.get(key) is not None:
            try:
                return float(rec[key])
            except (TypeError, ValueError):
                pass
    for key in ("dewp_f", "dwpf"):
        if rec.get(key) is not None:
            try:
                return (float(rec[key]) - 32.0) * (5.0 / 9.0)
            except (TypeError, ValueError):
                pass
    if temp_c is not None and rec.get("rh_pct") is not None:
        try:
            rh = max(1.0, min(100.0, float(rec["rh_pct"])))
            gamma = math.log(rh / 100.0) + (17.625 * temp_c) / (243.04 + temp_c)
            return (243.04 * gamma) / max(1.0e-6, 17.625 - gamma)
        except (TypeError, ValueError):
            pass
    return None


def _extract_mesonet_timestamp_raw(rec: dict[str, Any]) -> str | None:
    """Extract an ISO/UTC timestamp string from Mesonet/IEM RWIS/OKM records when present."""
    for key in ("valid_utc", "valid", "obs_time", "timestamp", "date_time", "utc_valid", "VALID", "VALID_UTC"):
        val = rec.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    # Support OK Mesonet split UTC date/time columns (YEAR/MONTH/DAY/HOUR/MINUTE or YR/MO/DA/HR/MI)
    for yk, mk, dk, hk, mik in (
        ("YEAR", "MONTH", "DAY", "HOUR", "MINUTE"),
        ("YR", "MO", "DA", "HR", "MI"),
        ("year", "month", "day", "hour", "minute"),
    ):
        if all(rec.get(k) is not None and str(rec.get(k)).strip() != "" for k in (yk, mk, dk, hk, mik)):
            try:
                yr, mo, da = int(float(rec[yk])), int(float(rec[mk])), int(float(rec[dk]))
                hr, mi = int(float(rec[hk])), int(float(rec[mik]))
                if yr < 100:
                    yr += 2000
                return f"{yr:04d}-{mo:02d}-{da:02d}T{hr:02d}:{mi:02d}:00Z"
            except (TypeError, ValueError):
                return None
    # Fallback full datetime in TIME column (skip bare HH:MM without date)
    t_val = rec.get("TIME")
    if t_val is not None:
        ts = str(t_val).strip()
        if len(ts) >= 12 and ("-" in ts or "T" in ts or "/" in ts):
            return ts
    return None


def parse_okm_current_csv(csv_text: str) -> list[dict[str, Any]]:
    """Parse Oklahoma Mesonet current.csv.txt with strict F->C conversion & timestamp preservation.

    OK Mesonet current.csv.txt reports TAIR and TDEW in degrees Fahrenheit (with negative
    missing sentinels such as -996/-998/-999). Converts valid TAIR/TDEW via (val - 32) * 5 / 9
    and guards temperatures to [-60, +55] C.
    """
    def _clean_flt(raw: Any) -> float | None:
        if raw is None:
            return None
        s = str(raw).strip()
        if not s or s.upper() in ("M", "NA", "NAN", "NULL"):
            return None
        try:
            v = float(s)
            if not math.isfinite(v) or v <= -900.0:
                return None
            return v
        except ValueError:
            return None

    def _f_to_c(raw: Any) -> float | None:
        vf = _clean_flt(raw)
        if vf is None:
            return None
        vc = (vf - 32.0) * (5.0 / 9.0)
        return vc if -60.0 <= vc <= 55.0 else None

    recs: list[dict[str, Any]] = []
    for row in csv.DictReader(io.StringIO(csv_text)):
        lat = _clean_flt(row.get("LAT"))
        lon = _clean_flt(row.get("LON"))
        if lat is None or lon is None:
            continue
        rec: dict[str, Any] = {
            "station_id": (row.get("STID") or "").strip(),
            "lat": lat,
            "lon": lon,
            "elev_m": _clean_flt(row.get("ELEV")) or 0.0,
            "temp_c": _f_to_c(row.get("TAIR")),
            "dewp_c": _f_to_c(row.get("TDEW")),
            # Oklahoma Mesonet current.csv WSPD is in mph (not m/s)!
            "wspd_mph": _clean_flt(row.get("WSPD")),
            "wdir_deg": _clean_flt(row.get("WDIR")),
            "pres_hpa": _clean_flt(row.get("PRES")),
        }
        ts_raw = _extract_mesonet_timestamp_raw(row)
        if ts_raw is not None:
            rec["valid_utc"] = ts_raw
        recs.append(rec)
    return recs


def parse_mesonet_records(
    records: list[dict[str, Any]],
    bbox: tuple[float, float, float, float],
    *,
    network: str = "mesonet",
    cycle_utc: datetime | None = None,
    max_age_s: float = 1800.0,
    thin_km: float = 12.0,
    exposure_qc: bool = True,
    buddy_check_k: float = 5.0,
) -> list[dict[str, Any]]:
    """Parse high-density Mesonet / Synoptic / RWIS records with exposure QC & buddy-check thinning."""
    lat_min, lon_min, lat_max, lon_max = bbox
    net_key = network.strip().lower()
    prefix = _MESONET_PREFIX.get(net_key, "MESO")
    is_rwis = (net_key == "rwis")
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None

    candidates: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        try:
            lat = float(rec["lat"])
            lon = float(rec["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue

        # Station-exposure & QA QC
        exposure_raw = str(rec.get("exposure") or rec.get("exposure_class") or "open").strip().lower()
        qc_flag = str(rec.get("qc_flag") or rec.get("qa_flag") or "OK").strip().upper()
        sheltered = bool(rec.get("sheltered", False))
        road_only = bool(rec.get("road_sensor_only", False))
        if exposure_qc:
            if road_only or exposure_raw in _MESONET_BAD_EXPOSURE:
                continue
            if qc_flag in ("BAD", "FAIL", "FAILED", "REJECT", "SUSPECT", "3", "4", "9"):
                continue

        time_s = float(rec.get("time_s", 0.0))
        ts_raw = _extract_mesonet_timestamp_raw(rec)
        if target_utc is not None and ts_raw is not None:
            odt = _parse_iso_utc(ts_raw)
            if odt is None:
                continue  # Reject unparseable timestamps rather than silently using time_s = 0.0
            time_s = (odt - target_utc).total_seconds()
        if abs(time_s) > max_age_s:
            continue

        temp_c = _mesonet_temp_c(rec)
        if temp_c is not None and not (-60.0 <= temp_c <= 55.0):
            temp_c = None
        dewp_c = _mesonet_dewp_c(rec, temp_c)
        if dewp_c is not None:
            if not (-65.0 <= dewp_c <= 35.0):
                dewp_c = None
            elif temp_c is not None and dewp_c > temp_c + 1.0:
                dewp_c = None

        wspd: float | None = None
        wdir: float | None = None
        try:
            if rec.get("wspd_ms") is not None:
                wspd = float(rec["wspd_ms"])
            elif rec.get("wspd_kt") is not None:
                wspd = float(rec["wspd_kt"]) * 0.514444
            elif rec.get("sknt") is not None:
                wspd = float(rec["sknt"]) * 0.514444
            elif rec.get("wspd_mph") is not None:
                wspd = float(rec["wspd_mph"]) * 0.44704
            if rec.get("wdir_deg") is not None:
                wdir = float(rec["wdir_deg"])
            elif rec.get("drct") is not None:
                wdir = float(rec["drct"])
        except (TypeError, ValueError):
            wspd, wdir = None, None
        if wspd is not None and not (0.0 <= wspd <= 65.0):
            wspd = None
        if wdir is not None and not (0.0 <= wdir <= 360.0):
            wdir = None
        if exposure_qc and sheltered:
            # Sheltered sites keep thermodynamic obs with modest inflation but drop biased winds
            wspd, wdir = None, None

        p_pa: float | None = None
        elev_m = float(rec.get("elev_m", 0.0) or 0.0)
        try:
            if rec.get("pres_pa") is not None:
                p_pa = float(rec["pres_pa"])
            elif rec.get("pres_hpa") is not None:
                p_pa = float(rec["pres_hpa"]) * 100.0
            elif rec.get("altim_hpa") is not None:
                p_pa = altim_hpa_to_station_pa(float(rec["altim_hpa"]), elev_m)
        except (TypeError, ValueError):
            p_pa = None
        if p_pa is not None and not (60000.0 <= p_pa <= 108000.0):
            p_pa = None

        if temp_c is None and wspd is None and p_pa is None:
            continue

        raw_sid = str(rec.get("station_id") or rec.get("stid") or rec.get("station") or rec.get("nwsli") or f"{idx:04d}").strip()
        sid = raw_sid if raw_sid.upper().startswith(prefix + "_") else f"{prefix}_{raw_sid}"
        # Quality priority for thinning: standard research mesonets > synoptic > RWIS, open > sheltered
        qual = 3.0 if net_key in ("okmesonet", "nymesonet", "wtxmesonet") else (1.5 if is_rwis else 2.2)
        if sheltered or exposure_raw in ("urban", "suburban", "roadside"):
            qual -= 0.7
        if temp_c is not None and dewp_c is not None and wspd is not None:
            qual += 0.5
        # C++ mesonet exposure score [0..100] (Observation::quality, mesonet_min_exposure default = 60.0)
        if rec.get("quality") is not None:
            try:
                exp_score = max(0.0, min(100.0, float(rec["quality"])))
            except (TypeError, ValueError):
                exp_score = 95.0 if net_key in ("okmesonet", "nymesonet", "wtxmesonet") else (70.0 if is_rwis else 85.0)
        else:
            exp_score = 95.0 if net_key in ("okmesonet", "nymesonet", "wtxmesonet") else (70.0 if is_rwis else 85.0)
            if sheltered or exposure_raw in ("urban", "suburban", "roadside"):
                exp_score = max(60.0, exp_score - 20.0)
        candidates.append({
            "sid": sid, "lat": lat, "lon": lon, "elev_m": elev_m, "time_s": time_s,
            "temp_c": temp_c, "dewp_c": dewp_c, "wspd": wspd, "wdir": wdir, "p_pa": p_pa,
            "qual": qual, "exp_score": exp_score, "is_rwis": is_rwis, "sheltered": sheltered,
            "exposure": exposure_raw,
        })

    if not candidates:
        return []

    # Buddy-check spatial QC on T2m: reject gross isolated outliers > buddy_check_k from >= 3 neighbors
    if exposure_qc and buddy_check_k > 0.0 and len(candidates) >= 4:
        search_deg = max(0.15, (3.0 * max(5.0, thin_km)) / 111.0)
        keep: list[dict[str, Any]] = []
        for idx_c, c in enumerate(candidates):
            if c["temp_c"] is None:
                keep.append(c)
                continue
            nbr_t: list[float] = []
            for idx_o, o in enumerate(candidates):
                if idx_o == idx_c or o["temp_c"] is None:
                    continue
                if abs(o["lat"] - c["lat"]) <= search_deg and abs(o["lon"] - c["lon"]) <= search_deg * 1.4:
                    nbr_t.append(float(o["temp_c"]))
            if len(nbr_t) >= 3:
                med_t = float(np.median(nbr_t))
                if abs(float(c["temp_c"]) - med_t) > buddy_check_k:
                    continue
            keep.append(c)
        candidates = keep

    # Spatial bin thinning (~thin_km) keeping highest-quality station per cell
    if thin_km > 0.0:
        dlat = max(0.02, thin_km / 111.0)
        best_by_bin: dict[tuple[int, int], dict[str, Any]] = {}
        for c in candidates:
            cos_lat = max(0.25, math.cos(math.radians(c["lat"])))
            dlon = dlat / cos_lat
            bkey = (int(math.floor(c["lat"] / dlat)), int(math.floor(c["lon"] / dlon)))
            prev = best_by_bin.get(bkey)
            if prev is None or (c["qual"], -abs(c["time_s"])) > (prev["qual"], -abs(prev["time_s"])):
                best_by_bin[bkey] = c
        candidates = list(best_by_bin.values())

    rows: list[dict[str, Any]] = []
    for c in candidates:
        err_t = 1.2 if (c["is_rwis"] or c["sheltered"]) else 0.85
        err_uv = 2.2 if c["is_rwis"] else 1.4
        p_ref = float(c["p_pa"]) if c["p_pa"] is not None else altim_hpa_to_station_pa(1013.25, c["elev_m"])
        if c["temp_c"] is not None:
            rows.append({
                "station_id": c["sid"], "lat": c["lat"], "lon": c["lon"], "z_m": 2.0,
                "type": "T2m", "value": float(c["temp_c"]) + 273.15, "error_std": err_t,
                "land_mask": 1.0, "time_s": c["time_s"], "quality": c["exp_score"], "aux_param": 0.0,
                "source": prefix,
            })
        if c["dewp_c"] is not None:
            qv = dewpoint_to_qv(float(c["dewp_c"]), p_ref)
            rows.append({
                "station_id": c["sid"], "lat": c["lat"], "lon": c["lon"], "z_m": 2.0,
                "type": "Q2m", "value": qv, "error_std": 0.0008 if not c["is_rwis"] else 0.0011,
                "land_mask": 1.0, "time_s": c["time_s"], "quality": c["exp_score"], "aux_param": 0.0,
                "source": prefix,
            })
        if c["wspd"] is not None and c["wdir"] is not None:
            rad = math.radians(float(c["wdir"]))
            rows.append({
                "station_id": c["sid"], "lat": c["lat"], "lon": c["lon"], "z_m": 10.0,
                "type": "U10m", "value": -float(c["wspd"]) * math.sin(rad), "error_std": err_uv,
                "land_mask": 1.0, "time_s": c["time_s"], "quality": c["exp_score"], "aux_param": 0.0,
                "source": prefix,
            })
            rows.append({
                "station_id": c["sid"], "lat": c["lat"], "lon": c["lon"], "z_m": 10.0,
                "type": "V10m", "value": -float(c["wspd"]) * math.cos(rad), "error_std": err_uv,
                "land_mask": 1.0, "time_s": c["time_s"], "quality": c["exp_score"], "aux_param": 0.0,
                "source": prefix,
            })
        if c["p_pa"] is not None:
            rows.append({
                "station_id": c["sid"], "lat": c["lat"], "lon": c["lon"], "z_m": c["elev_m"],
                "type": "Psfc", "value": float(c["p_pa"]), "error_std": 100.0,
                "land_mask": 1.0, "time_s": c["time_s"], "quality": c["exp_score"], "aux_param": 0.0,
                "source": prefix,
            })
    return rows


def fetch_mesonet_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    *,
    networks: tuple[str, ...] = ("okmesonet", "nymesonet", "wtxmesonet", "synoptic", "rwis"),
    synoptic_token: str | None = None,
    thin_km: float = 12.0,
    window_min: int = 30,
    timeout: int = 15,
) -> list[dict[str, Any]]:
    """Fetch high-density Mesonet (OK/NY/WTX/Synoptic/RWIS) observations inside bbox (non-fatal offline).

    All configured mesonet endpoints (OKM current.csv.txt, NY/WTX latest, Synoptic latest, IEM RWIS)
    are live-only feeds; historical or non-realtime cycles (|target_utc - now| > 2 h) are skipped
    cleanly so hindcasts can never ingest future live weather.
    """
    now_utc = datetime.now(timezone.utc)
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else now_utc
    dt_live_s = abs((target_utc - now_utc).total_seconds())
    if cycle_utc is not None and dt_live_s > 7200.0:
        print(
            f"[fetch_obs] Skipping live-only mesonet feeds ({', '.join(networks)}) for historical/non-realtime "
            f"cycle {target_utc.strftime('%Y-%m-%dT%H:%M:%SZ')} (|dt|={dt_live_s / 3600.0:.1f}h > 2.0h)",
            flush=True,
        )
        return []

    lat_min, lon_min, lat_max, lon_max = bbox
    all_rows: list[dict[str, Any]] = []
    max_age_s = float(window_min) * 60.0

    for net in networks:
        nkey = net.strip().lower()
        try:
            recs: list[dict[str, Any]] = []
            if nkey == "okmesonet":
                r = _http_get(OK_MESONET_URL, timeout=timeout)
                if r.status_code == 200 and r.text.strip():
                    recs = parse_okm_current_csv(r.text)
            elif nkey == "nymesonet":
                r = _http_get(NY_MESONET_URL, timeout=timeout)
                if r.status_code == 200 and r.text.strip():
                    payload = r.json()
                    recs = payload.get("data", payload) if isinstance(payload, dict) else payload
            elif nkey == "wtxmesonet":
                r = _http_get(WTX_MESONET_URL, timeout=timeout)
                if r.status_code == 200 and r.text.strip():
                    payload = r.json()
                    recs = payload.get("data", payload) if isinstance(payload, dict) else payload
            elif nkey == "synoptic" and synoptic_token:
                r = _http_get(
                    SYNOPTIC_API_URL,
                    params={
                        "token": synoptic_token,
                        "bbox": f"{lon_min:.2f},{lat_min:.2f},{lon_max:.2f},{lat_max:.2f}",
                        "within": str(window_min),
                        "vars": "air_temp,dew_point_temperature,wind_speed,wind_direction,pressure",
                    },
                    timeout=timeout,
                )
                if r.status_code == 200 and r.text.strip():
                    payload = r.json()
                    for st in payload.get("STATION", []):
                        obs = st.get("OBSERVATIONS", {})
                        syn_dt = (
                            (obs.get("air_temp_value_1") or {}).get("date_time")
                            or (obs.get("wind_speed_value_1") or {}).get("date_time")
                            or obs.get("date_time")
                        )
                        recs.append({
                            "station_id": st.get("STID", ""),
                            "lat": st.get("LATITUDE"), "lon": st.get("LONGITUDE"),
                            "elev_m": float(st.get("ELEVATION", 0.0) or 0.0) * 0.3048,
                            "temp_c": (obs.get("air_temp_value_1") or {}).get("value"),
                            "dewp_c": (obs.get("dew_point_temperature_value_1d") or {}).get("value"),
                            "wspd_ms": (obs.get("wind_speed_value_1") or {}).get("value"),
                            "wdir_deg": (obs.get("wind_direction_value_1") or {}).get("value"),
                            "pres_pa": (obs.get("pressure_value_1") or {}).get("value"),
                            "valid_utc": syn_dt,
                        })
            elif nkey == "rwis":
                r = _http_get(
                    IEM_RWIS_API_URL,
                    params={"bbox": f"{lat_min:.2f},{lon_min:.2f},{lat_max:.2f},{lon_max:.2f}"},
                    timeout=timeout,
                )
                if r.status_code == 200 and r.text.strip():
                    payload = r.json()
                    recs = payload.get("data", payload) if isinstance(payload, dict) else payload

            if isinstance(recs, list) and recs:
                all_rows.extend(
                    parse_mesonet_records(
                        recs, bbox, network=nkey, cycle_utc=target_utc,
                        max_age_s=max_age_s, thin_km=thin_km, exposure_qc=True,
                    )
                )
        except Exception:
            continue
    return all_rows


def parse_goes_abi_radiance_records(
    records: list[dict[str, Any]],
    bbox: tuple[float, float, float, float],
    *,
    cycle_utc: datetime | None = None,
    channels: tuple[str, ...] = ("C08", "C09", "C10", "C13"),
    thin_deg: float = 0.40,
    max_age_s: float = 1800.0,
    max_zenith_deg: float = 65.0,
) -> list[dict[str, Any]]:
    """Parse GOES-16/18 ABI WV (6.2/6.9/7.3 um) & IR (10.3 um) brightness temps into echo_obs.csv rows."""
    lat_min, lon_min, lat_max, lon_max = bbox
    allowed = {ch.strip().upper() for ch in channels}
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None
    best_by_bin: dict[tuple[str, int, int], tuple[float, dict[str, Any]]] = {}

    for idx, rec in enumerate(records):
        ch = str(rec.get("channel") or rec.get("band") or "").strip().upper()
        if ch not in allowed or ch not in _GOES_ABI_CHANNEL_TYPES:
            continue
        try:
            lat = float(rec["lat"])
            lon = float(rec["lon"])
            bt_k = float(rec["bt_k"])
            zen = float(rec.get("sat_zenith_deg", 35.0))
        except (KeyError, TypeError, ValueError):
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue
        if not (170.0 <= bt_k <= 340.0) or zen > max_zenith_deg or zen < 0.0:
            continue

        time_s = float(rec.get("time_s", 0.0))
        ts_raw = rec.get("valid_utc") or rec.get("obs_time")
        if target_utc is not None and ts_raw is not None:
            odt = _parse_iso_utc(str(ts_raw))
            if odt is not None:
                time_s = (odt - target_utc).total_seconds()
        if abs(time_s) > max_age_s:
            continue

        bkey = (
            ch,
            int(math.floor(lat / max(0.05, thin_deg))),
            int(math.floor(lon / max(0.05, thin_deg))),
        )
        # Prioritize lower viewing zenith in GOES-East/West overlap (1 deg zenith ~= 50 s scan offset)
        score = -0.02 * abs(time_s) - zen
        prev = best_by_bin.get(bkey)
        if prev is None or score > prev[0]:
            obs_type, base_err = _GOES_ABI_CHANNEL_TYPES[ch]
            cloud_frac = float(rec.get("cloud_frac", 0.0) or 0.0)
            err_k = base_err + (0.8 if cloud_frac > 0.25 else 0.0)
            sat = str(rec.get("satellite") or "G16").upper().replace(" ", "")
            best_by_bin[bkey] = (score, {
                "station_id": f"ABI_{sat}_{ch}_{idx:05d}",
                "lat": lat, "lon": lon, "z_m": 0.0,
                "type": obs_type, "value": bt_k, "error_std": err_k,
                "land_mask": float(rec.get("land_mask", 1.0)), "time_s": time_s,
                "quality": 100.0, "aux_param": zen, "sat_zenith_deg": zen,
                "source": "GOES_ABI",
            })

    return [item for _, item in best_by_bin.values()]


def fetch_goes_abi_radiance_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    *,
    channels: tuple[str, ...] = ("C08", "C09", "C10", "C13"),
    thin_deg: float = 0.40,
    window_min: int = 30,
    timeout: int = 15,
    use_s3: bool = True,
    pixel_stride: int = 8,
    cache_dir: str | Path | None = None,
    dataset_cls: Any = None,
) -> list[dict[str, Any]]:
    """Fetch thinned GOES-16/18/19 ABI WV/IR radiances via NOAA AWS S3 (ABI-L2-CMIPC), with JSON fallback."""
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else datetime.now(timezone.utc)
    lat_min, lon_min, lat_max, lon_max = bbox
    ds_opener = dataset_cls if dataset_cls is not None else _NC4Dataset

    # Primary: Public NOAA AWS S3 Full Disk ABI-L2-CMIPF (fallback CMIPC), fusing GOES-East + GOES-West
    if use_s3 and ds_opener is not None:
        import tempfile
        s3_recs: list[dict[str, Any]] = []
        cmi_products = select_goes_s3_products("ABI-L2-CMIP", bbox)
        bucket_groups = select_goes_s3_bucket_groups(bbox)
        for bgroup in bucket_groups:
            for ch in channels:
                ch_up = ch.strip().upper()
                if ch_up not in _GOES_ABI_CHANNEL_TYPES:
                    continue
                found = None
                for prod in cmi_products:
                    found = _facade().find_closest_goes_s3_object(
                        prod, bbox, target_utc, channel_tag=ch_up, window_min=window_min,
                        timeout=timeout, buckets=bgroup,
                    )
                    if found is not None:
                        break
                if found is None:
                    continue
                bucket, key, url, scan_dt = found
                sat_tag = "G" + bucket.split("goes")[-1] if "goes" in bucket else "G16"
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
                    with ds_opener(str(nc_path), "r") as ds:
                        s3_recs.extend(
                            parse_goes_abi_cmi_dataset(
                                ds, bbox, ch_up, satellite=sat_tag, scan_utc=scan_dt, stride=pixel_stride,
                            )
                        )
                except Exception:
                    continue
                finally:
                    if tmp_path is not None:
                        tmp_path.unlink(missing_ok=True)
        if s3_recs:
            return parse_goes_abi_radiance_records(
                s3_recs, bbox, cycle_utc=target_utc, channels=channels,
                thin_deg=thin_deg, max_age_s=float(window_min) * 60.0,
            )

    # Fallback: Legacy JSON API endpoint
    try:
        r = _http_get(
            GOES_ABI_RAD_API_URL,
            params={
                "bbox": f"{lat_min:.2f},{lon_min:.2f},{lat_max:.2f},{lon_max:.2f}",
                "valid": target_utc.strftime("%Y-%m-%dT%H:%MZ"),
                "channels": ",".join(channels),
            },
            timeout=timeout,
        )
        if r.status_code != 200 or not r.text.strip():
            return []
        payload = r.json()
        recs = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(recs, list):
            return []
        return parse_goes_abi_radiance_records(
            recs, bbox, cycle_utc=target_utc, channels=channels,
            thin_deg=thin_deg, max_age_s=float(window_min) * 60.0,
        )
    except Exception:
        return []


_SURFACE_HOLDOUT_PREFIXES: tuple[str, ...] = (
    "METAR_", "SWOB_", "BUOY_", "MESO_", "OKM_", "NYSM_", "WXM_", "RWIS_", "SYNOP_", "MAR_", "CMAN_",
)
