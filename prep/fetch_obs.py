"""Live surface, buoy, AMDAR aircraft & radiosonde observation ingestion for ECHO."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import ssl
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import numpy as np

try:
    import requests
except ImportError:
    requests = None

try:
    import certifi
except ImportError:
    certifi = None

GEOMET_SWOB_URL   = "https://api.weather.gc.ca/collections/swob-realtime/items"
AWC_METAR_API     = "https://aviationweather.gov/api/data/metar"
IEM_ASOS_API      = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
NDBC_LATEST_URL   = "https://www.ndbc.noaa.gov/data/latest_obs/latest_obs.txt"
NDBC_REALTIME2_URL = "https://www.ndbc.noaa.gov/data/realtime2/{sid}.txt"
MADIS_AMDAR_API   = "https://aviationweather.gov/api/data/pirep"
ACARS_API_URL     = "https://madis-data.ncep.noaa.gov/madisPublic1/data/point/acarsProfiles/json"
NEXRAD_L3_S3_URL  = "https://unidata-nexrad-level3.s3.amazonaws.com"
NWS_TGFTP_VWP_URL = "https://tgftp.nws.noaa.gov/SL.us008001/DF.of/DC.radar/DS.48vwp"
GOES_AMV_API_URL  = "https://mesonet.agron.iastate.edu/api/1/goes/amv.json"
GOES_ABI_RAD_API_URL = "https://mesonet.agron.iastate.edu/api/1/goes/abi_radiance.json"
GOES_S3_BUCKETS_EAST = ("noaa-goes19", "noaa-goes16", "noaa-goes18")
GOES_S3_BUCKETS_WEST = ("noaa-goes18", "noaa-goes19", "noaa-goes16")
GOES_S3_EAST_GROUP   = ("noaa-goes19", "noaa-goes16")
GOES_S3_WEST_GROUP   = ("noaa-goes18", "noaa-goes17")
_GOES_KEY_TS_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")
GPS_IPW_API_URL   = "https://madis-data.ncep.noaa.gov/madisPublic1/data/LDAD/gpsmet/netCDF"
OK_MESONET_URL    = "https://data.mesonet.org/data/public/mesonet/current/current.csv.txt"
NY_MESONET_URL    = "https://api.nysmesonet.org/data/realtime/latest.json"
WTX_MESONET_URL   = "https://www.mesonet.ttu.edu/data/current/current.json"
SYNOPTIC_API_URL  = "https://api.synopticdata.com/v2/stations/latest"
IEM_RWIS_API_URL  = "https://mesonet.agron.iastate.edu/api/1/rwis.json"
UWYO_SONDE_URL    = "https://weather.uwyo.edu/cgi-bin/sounding"
_HTTP_HEADERS     = {"User-Agent": "ECHO-NWP/1.0 (+https://github.com/echo-nwp)"}

try:
    from netCDF4 import Dataset as _NC4Dataset
except ImportError:
    _NC4Dataset = None


class _UrllibResponse:
    """Minimal requests.Response-compatible wrapper for stdlib urllib fallback."""

    def __init__(self, status_code: int, text: str, url: str = "", content: bytes = b"") -> None:
        self.status_code = status_code
        self.text = text
        self.url = url
        self.content = content if content else text.encode("latin-1", errors="ignore")

    def json(self) -> Any:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code} for {self.url}: {self.text[:160].strip()}")


def _http_get(
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 15,
    headers: dict[str, str] | None = None,
) -> Any:
    """Perform an HTTP GET via requests when installed, falling back to stdlib urllib."""
    hdrs = dict(_HTTP_HEADERS)
    if headers:
        hdrs.update(headers)
    if requests is not None:
        return requests.get(url, params=params, timeout=timeout, headers=hdrs)

    full_url = f"{url}?{urllib.parse.urlencode(params)}" if params else url
    req = urllib.request.Request(full_url, headers=hdrs)
    ctx = ssl.create_default_context(cafile=certifi.where()) if certifi is not None else ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            raw = resp.read()
            return _UrllibResponse(int(resp.status), raw.decode("utf-8", errors="replace"), full_url, raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read() if exc.fp is not None else b""
        return _UrllibResponse(int(exc.code), raw.decode("utf-8", errors="replace"), full_url, raw)


def dewpoint_to_qv(td_c: float, p_pa: float = 101325.0) -> float:
    """Convert dewpoint temperature [C] and station pressure [Pa] to mixing ratio [kg/kg]."""
    es = 611.2 * math.exp(17.67 * td_c / (td_c + 243.5))
    return max(0.0, 0.62199 * es / max(1000.0, p_pa - es))


def altim_hpa_to_station_pa(altim_hpa: float, elev_m: float) -> float:
    """Exact ICAO inverse altimeter reduction from QNH/altimeter [hPa] & elevation [m MSL] to station pressure [Pa]."""
    a_c = max(800.0, min(1100.0, float(altim_hpa)))
    z_c = max(-100.0, min(5000.0, float(elev_m)))
    base = (a_c / 1013.25) ** 0.190284 - 2.25577e-5 * z_c
    return 101325.0 * (max(0.1, base) ** 5.255303)


def mslp_pa_to_station_pa(mslp_pa: float, elev_m: float, temp_k: float | None = None) -> float:
    """Reduce sea-level pressure [Pa] to station pressure [Pa] at elevation elev_m [m MSL]."""
    z_c = max(-200.0, min(5000.0, float(elev_m)))
    if temp_k is not None and math.isfinite(float(temp_k)) and 200.0 <= float(temp_k) <= 335.0:
        t_mean = max(210.0, min(330.0, float(temp_k) + 0.00325 * z_c))
        return float(mslp_pa) * math.exp(-9.80665 * z_c / (287.05 * t_mean))
    return altim_hpa_to_station_pa(float(mslp_pa) * 0.01, z_c)


def _parse_iso_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    s = str(ts).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y%m%d%H%M"):
            try:
                return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
        return None


def _swob_val(props: dict[str, Any], keys: tuple[str, ...], min_qa: int = 100) -> tuple[float | None, str | None, str | None]:
    """Extract (float_value, uom, matched_key) from ECCC SWOB-ML JSON only if MSC QA >= min_qa."""
    for key in keys:
        # Support both current GeoMet schema ('air_temp') and legacy schema ('air_temp-value')
        raw = props.get(key)
        qa_key = f"{key}-qa"
        uom_key = f"{key}-uom"
        if raw is None:
            raw = props.get(f"{key}-value")
            qa_key = f"{key}-qa_summary"
        if raw is None:
            continue
        qa_val = props.get(qa_key)
        if qa_val is None:
            qa_val = props.get(f"{key}-qa_summary")
        if qa_val is not None:
            try:
                if float(qa_val) < float(min_qa):
                    continue
            except (TypeError, ValueError):
                continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(val):
            continue
        uom = props.get(uom_key)
        return val, (str(uom) if uom is not None else None), key
    return None, None, None


def _wind_to_ms(val: float, uom: str | None) -> float:
    u = (uom or "km/h").strip().lower()
    if u in ("m/s", "m s-1", "ms-1"):
        return val
    if u in ("kt", "kts", "kn", "knot", "knots"):
        return val * 0.514444
    return val / 3.6  # ECCC SWOB default: km/h


def _pres_to_pa(val: float, uom: str | None) -> float:
    u = (uom or "hpa").strip().lower()
    if u == "kpa":
        return val * 1000.0
    if u == "pa":
        return val
    return val * 100.0  # hPa / mb


def qc_surface_obs_rows(
    rows: list[dict[str, Any]],
    buddy_radius_deg: float = 1.5,
) -> tuple[list[dict[str, Any]], int]:
    """Spatial buddy QC on surface obs (T2m, Q2m, U10m, V10m) to reject stuck/corrupt sensors."""
    if len(rows) < 4:
        return rows, 0
    max_dev = {"T2m": 10.0, "Q2m": 0.008, "U10m": 20.0, "V10m": 20.0}
    by_type: dict[str, list[int]] = {}
    for idx, r in enumerate(rows):
        by_type.setdefault(str(r["type"]), []).append(idx)

    keep = [True] * len(rows)
    n_rejected = 0
    r2_lim = buddy_radius_deg * buddy_radius_deg
    for otype, indices in by_type.items():
        thresh = max_dev.get(otype)
        if thresh is None or len(indices) < 4:
            continue
        lats = np.array([float(rows[i]["lat"]) for i in indices], dtype=np.float64)
        lons = np.array([float(rows[i]["lon"]) for i in indices], dtype=np.float64)
        vals = np.array([float(rows[i]["value"]) for i in indices], dtype=np.float64)
        for pos, idx in enumerate(indices):
            d2 = (lats - lats[pos]) ** 2 + ((lons - lons[pos]) * math.cos(math.radians(lats[pos]))) ** 2
            nbrs = vals[(d2 > 0.0) & (d2 <= r2_lim)]
            if len(nbrs) >= 3:
                med = float(np.median(nbrs))
                mad = float(np.median(np.abs(nbrs - med)))
                tol = max(thresh, 6.0 * 1.4826 * mad)
                if abs(vals[pos] - med) > tol:
                    keep[idx] = False
                    n_rejected += 1

    # Drop partner component if buddy QC rejected only one half of a (U10m, V10m) vector pair
    rejected_wind_keys = {
        (rows[i]["station_id"], round(float(rows[i].get("time_s", 0.0)), 2))
        for i, k in enumerate(keep)
        if (not k) and str(rows[i]["type"]) in ("U10m", "V10m")
    }
    if rejected_wind_keys:
        for i, r in enumerate(rows):
            if keep[i] and str(r["type"]) in ("U10m", "V10m"):
                if (r["station_id"], round(float(r.get("time_s", 0.0)), 2)) in rejected_wind_keys:
                    keep[i] = False
                    n_rejected += 1

    return [r for r, k in zip(rows, keep) if k], n_rejected


def fetch_eccc_swob(
    bbox: tuple[float, float, float, float],
    limit: int = 5000,
    cycle_utc: datetime | None = None,
    window_min: int = 25,
    min_qa: int = 100,
    max_pages: int = 6,
) -> list[dict[str, Any]]:
    """Fetch QA-filtered, cycle-matched ECCC SWOB-ML stations inside (lat_min, lon_min, lat_max, lon_max).

    Uses MSC's official GeoMet OGC Features API with full `next`-link pagination so all ~1,300+
    Canadian SWOB-ML stations are captured (not truncated at page 1 by 1-minute report spam).
    Enforces:
      - Cycle time window [cycle_utc - window_min, cycle_utc + 5 min] (closest report per station)
      - Strict MSC per-variable QA flag check (<var>-qa >= min_qa, default 100 = MSC pass)
      - Unit-aware conversion (<var>-uom: km/h, m/s, kt; hPa, kPa, Pa)
      - Physical & thermodynamic consistency (Td <= T + 0.5 C, 1 <= RH <= 102%, 0 <= spd <= 60 m/s)
      - Spatial buddy QC across neighboring stations
    """
    lat_min, lon_min, lat_max, lon_max = bbox
    params: dict[str, Any] = {
        "f": "json",
        "bbox": f"{lon_min:.3f},{lat_min:.3f},{lon_max:.3f},{lat_max:.3f}",
        "limit": limit,
        "sortby": "-date_tm-value",
    }
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None
    if target_utc is not None:
        t0 = (target_utc - timedelta(minutes=window_min)).strftime("%Y-%m-%dT%H:%M:%SZ")
        t1 = (target_utc + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        params["datetime"] = f"{t0}/{t1}"

    features: list[dict[str, Any]] = []
    next_url: str | None = GEOMET_SWOB_URL
    req_params: dict[str, Any] | None = params
    seen_urls: set[str] = set()
    for _page in range(max(1, int(max_pages))):
        if not next_url or next_url in seen_urls:
            break
        seen_urls.add(next_url)
        resp = _http_get(next_url, params=req_params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        page_feats = data.get("features", []) if isinstance(data, dict) else []
        if not page_feats:
            break
        features.extend(page_feats)
        links = data.get("links", []) if isinstance(data, dict) else []
        nxt = [
            str(lk.get("href"))
            for lk in links
            if isinstance(lk, dict) and lk.get("rel") == "next" and lk.get("href")
        ]
        if not nxt:
            break
        next_url = nxt[0]
        req_params = None

    # Select the single report closest to target_utc per unique station ID
    # (preferring 10-min averaged wind/hourly reports over 1-min reports when equidistant)
    best_per_stn: dict[str, tuple[float, int, float, dict[str, Any], float, float, float | None]] = {}
    for feat in features:
        props = feat.get("properties", {}) or {}
        coords = (feat.get("geometry") or {}).get("coordinates", [])
        if len(coords) < 2:
            continue
        try:
            lon, lat = float(coords[0]), float(coords[1])
        except (TypeError, ValueError):
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue
        sid = str(props.get("msc_id-value") or props.get("stn_id-value") or props.get("tc_id-value") or "")
        if not sid:
            continue

        obs_dt = _parse_iso_utc(props.get("date_tm-value") or props.get("obs_date_tm"))
        dt_s = (obs_dt - target_utc).total_seconds() if (target_utc is not None and obs_dt is not None) else 0.0
        dt_err = abs(dt_s)
        is_minute = 1 if "minute" in str(props.get("id", "")).lower() else 0
        elev_m: float | None = None
        if len(coords) >= 3 and coords[2] is not None:
            try:
                ev = float(coords[2])
                if math.isfinite(ev) and -100.0 <= ev <= 5000.0:
                    elev_m = ev
            except (TypeError, ValueError):
                pass
        if elev_m is None:
            for ek in (
                "elev", "elevation", "stn_elev", "stn_elev-value",
                "elev-value", "elevation-value", "baro_elev", "baro_elev-value",
            ):
                if props.get(ek) is not None:
                    try:
                        ev = float(props[ek])
                        if math.isfinite(ev) and -100.0 <= ev <= 5000.0:
                            elev_m = ev
                            break
                    except (TypeError, ValueError):
                        pass
        prev = best_per_stn.get(sid)
        if prev is None or (dt_err, is_minute) < (prev[0], prev[1]):
            best_per_stn[sid] = (dt_err, is_minute, dt_s, props, lat, lon, elev_m)

    rows: list[dict[str, Any]] = []
    for sid, (_dt_err, _is_min, dt_s, props, lat, lon, elev_m) in best_per_stn.items():
        t_c, _, _ = _swob_val(props, ("air_temp",), min_qa=min_qa)
        t_valid = False
        t_k_val: float | None = None
        if t_c is not None:
            t_k = t_c + 273.15
            if 210.0 <= t_k <= 330.0:
                t_valid = True
                t_k_val = t_k

        p_pa = altim_hpa_to_station_pa(1013.25, elev_m) if elev_m is not None else 101325.0
        p_val, p_uom, p_key = _swob_val(props, ("stn_pres", "altim_setng", "mslp", "pres_sl"), min_qa=min_qa)
        if p_val is not None:
            p_cand = _pres_to_pa(p_val, p_uom)
            if 60000.0 <= p_cand <= 108000.0:
                p_stn: float | None = None
                p_err = 80.0
                if p_key == "stn_pres":
                    p_stn = p_cand
                    p_pa = p_cand
                elif p_key == "altim_setng":
                    if elev_m is not None:
                        p_stn = altim_hpa_to_station_pa(p_cand * 0.01, elev_m)
                        p_pa = p_stn
                    else:
                        p_pa = p_cand
                else:
                    # mslp / pres_sl -> station pressure via hypsometric reduction when elevation is known
                    if elev_m is not None:
                        p_stn = mslp_pa_to_station_pa(p_cand, elev_m, temp_k=t_k_val)
                        p_pa = p_stn
                        p_err = 100.0
                    else:
                        p_pa = p_cand
                if p_stn is not None and elev_m is not None and 60000.0 <= p_stn <= 108000.0:
                    rows.append({
                        "station_id": f"SWOB_{sid}", "lat": lat, "lon": lon, "z_m": elev_m,
                        "type": "Psfc", "value": p_stn, "error_std": p_err, "land_mask": 1.0,
                        "time_s": dt_s,
                    })

        if t_valid and t_k_val is not None:
            rows.append({
                "station_id": f"SWOB_{sid}", "lat": lat, "lon": lon, "z_m": 2.0,
                "type": "T2m", "value": t_k_val, "error_std": 0.75, "land_mask": 1.0,
                "time_s": dt_s,
            })

        td_c, _, _ = _swob_val(props, ("dwpt_temp",), min_qa=min_qa)
        got_q = False
        if td_c is not None and -60.0 <= td_c <= 40.0:
            # Thermodynamic consistency: reject dewpoint > T + 0.5 C or > 60 C depression
            if (not t_valid) or (td_c <= t_c + 0.5 and (t_c - td_c) <= 60.0):
                td_use = min(td_c, t_c) if t_valid else td_c
                qv = dewpoint_to_qv(td_use, p_pa)
                if 0.0 <= qv <= 0.035:
                    got_q = True
                    rows.append({
                        "station_id": f"SWOB_{sid}", "lat": lat, "lon": lon, "z_m": 2.0,
                        "type": "Q2m", "value": qv, "error_std": 0.0008, "land_mask": 1.0,
                        "time_s": dt_s,
                    })
        if not got_q and t_valid:
            rh_val, _, _ = _swob_val(props, ("rel_hum",), min_qa=min_qa)
            if rh_val is not None and 1.0 <= rh_val <= 102.0:
                rh_frac = min(1.0, rh_val * 0.01)
                es = 611.2 * math.exp(17.67 * t_c / (t_c + 243.5))
                e_v = rh_frac * es
                qv = max(0.0, 0.62199 * e_v / max(1000.0, p_pa - e_v))
                if 0.0 <= qv <= 0.035:
                    rows.append({
                        "station_id": f"SWOB_{sid}", "lat": lat, "lon": lon, "z_m": 2.0,
                        "type": "Q2m", "value": qv, "error_std": 0.0009, "land_mask": 1.0,
                        "time_s": dt_s,
                    })

        wspd_val, wspd_uom, spd_key = _swob_val(
            props,
            ("avg_wnd_spd_10m_pst10mts", "avg_wnd_spd_10m_pst2mts", "avg_wnd_spd_10m_pst1mt", "wnd_spd"),
            min_qa=min_qa,
        )
        _dir_fallback = ("avg_wnd_dir_10m_pst10mts", "avg_wnd_dir_10m_pst2mts", "avg_wnd_dir_10m_pst1mt", "wnd_dir")
        _spd_to_dir = {
            "avg_wnd_spd_10m_pst10mts": "avg_wnd_dir_10m_pst10mts",
            "avg_wnd_spd_10m_pst2mts":  "avg_wnd_dir_10m_pst2mts",
            "avg_wnd_spd_10m_pst1mt":   "avg_wnd_dir_10m_pst1mt",
            "wnd_spd":                  "wnd_dir",
        }
        pref_dir = _spd_to_dir.get(spd_key or "")
        dir_keys = (
            (pref_dir,) + tuple(k for k in _dir_fallback if k != pref_dir)
            if pref_dir else _dir_fallback
        )
        wdir_val, _, _ = _swob_val(props, dir_keys, min_qa=min_qa)
        if wspd_val is not None:
            spd = _wind_to_ms(wspd_val, wspd_uom)
            if 0.0 <= spd <= 60.0:
                if spd < 0.05:
                    u10, v10 = 0.0, 0.0
                    valid_wind = True
                elif wdir_val is not None and 0.0 <= wdir_val <= 360.0:
                    rad = math.radians(wdir_val)
                    u10 = -spd * math.sin(rad)
                    v10 = -spd * math.cos(rad)
                    valid_wind = True
                else:
                    valid_wind = False
                if valid_wind:
                    rows.append({
                        "station_id": f"SWOB_{sid}", "lat": lat, "lon": lon, "z_m": 10.0,
                        "type": "U10m", "value": u10, "error_std": 1.5, "land_mask": 1.0,
                        "time_s": dt_s,
                    })
                    rows.append({
                        "station_id": f"SWOB_{sid}", "lat": lat, "lon": lon, "z_m": 10.0,
                        "type": "V10m", "value": v10, "error_std": 1.5, "land_mask": 1.0,
                        "time_s": dt_s,
                    })

    rows, _n_buddy = qc_surface_obs_rows(rows)
    return rows


# Approximate bounding boxes (lat_min, lon_min, lat_max, lon_max) of North American IEM ASOS networks
# Used ONLY as an archive fallback when AviationWeather.gov returns 0 records (e.g. hindcasts >30 days old).
_IEM_ASOS_NETWORKS: tuple[tuple[str, float, float, float, float], ...] = (
    ("AL_ASOS", 30.2, -88.5, 35.0, -84.9), ("AK_ASOS", 51.2, -179.2, 71.4, -129.9),
    ("AZ_ASOS", 31.3, -114.8, 37.0, -109.0), ("AR_ASOS", 33.0, -94.6, 36.5, -89.6),
    ("CA_ASOS", 32.5, -124.5, 42.0, -114.1), ("CO_ASOS", 37.0, -109.1, 41.0, -102.0),
    ("CT_ASOS", 41.0, -73.7, 42.1, -71.8), ("DE_ASOS", 38.4, -75.8, 39.8, -75.0),
    ("FL_ASOS", 24.5, -87.6, 31.0, -80.0), ("GA_ASOS", 30.4, -85.6, 35.0, -80.8),
    ("ID_ASOS", 42.0, -117.2, 49.0, -111.0), ("IL_ASOS", 37.0, -91.5, 42.5, -87.5),
    ("IN_ASOS", 37.8, -88.1, 41.8, -84.8), ("IA_ASOS", 40.4, -96.6, 43.5, -90.1),
    ("KS_ASOS", 37.0, -102.1, 40.0, -94.6), ("KY_ASOS", 36.5, -89.6, 39.1, -82.0),
    ("LA_ASOS", 28.9, -94.0, 33.0, -89.0), ("ME_ASOS", 43.0, -71.1, 47.5, -66.9),
    ("MD_ASOS", 37.9, -79.5, 39.7, -75.0), ("MA_ASOS", 41.2, -73.5, 42.9, -69.9),
    ("MI_ASOS", 41.7, -90.4, 48.3, -82.4), ("MN_ASOS", 43.5, -97.2, 49.4, -89.5),
    ("MS_ASOS", 30.2, -91.7, 35.0, -88.1), ("MO_ASOS", 36.0, -95.8, 40.6, -89.1),
    ("MT_ASOS", 44.4, -116.1, 49.0, -104.0), ("NE_ASOS", 40.0, -104.1, 43.0, -95.3),
    ("NV_ASOS", 35.0, -120.0, 42.0, -114.0), ("NH_ASOS", 42.7, -72.6, 45.3, -70.7),
    ("NJ_ASOS", 38.9, -75.6, 41.4, -73.9), ("NM_ASOS", 31.3, -109.1, 37.0, -103.0),
    ("NY_ASOS", 40.5, -79.8, 45.0, -71.8), ("NC_ASOS", 33.8, -84.3, 36.6, -75.5),
    ("ND_ASOS", 45.9, -104.1, 49.0, -96.6), ("OH_ASOS", 38.4, -84.8, 42.0, -80.5),
    ("OK_ASOS", 33.6, -103.0, 37.0, -94.4), ("OR_ASOS", 42.0, -124.6, 46.3, -116.5),
    ("PA_ASOS", 39.7, -80.5, 42.3, -74.7), ("RI_ASOS", 41.1, -71.9, 42.0, -71.1),
    ("SC_ASOS", 32.0, -83.4, 35.2, -78.5), ("SD_ASOS", 42.5, -104.1, 45.9, -96.4),
    ("TN_ASOS", 35.0, -90.3, 36.7, -81.6), ("TX_ASOS", 25.8, -106.6, 36.5, -93.5),
    ("UT_ASOS", 37.0, -114.1, 42.0, -109.0), ("VT_ASOS", 42.7, -73.4, 45.0, -71.5),
    ("VA_ASOS", 36.5, -83.7, 39.5, -75.2), ("WA_ASOS", 45.5, -124.8, 49.0, -116.9),
    ("WV_ASOS", 37.2, -82.6, 40.6, -77.7), ("WI_ASOS", 42.5, -92.9, 47.1, -86.8),
    ("WY_ASOS", 41.0, -111.1, 45.0, -104.0),
    ("ON_ASOS", 41.7, -95.2, 56.9, -74.3), ("QC_ASOS", 45.0, -79.8, 62.6, -57.1),
    ("BC_ASOS", 48.3, -139.1, 60.0, -114.0), ("AB_ASOS", 49.0, -120.0, 60.0, -110.0),
    ("SK_ASOS", 49.0, -110.0, 60.0, -101.4), ("MB_ASOS", 49.0, -102.0, 60.0, -89.0),
    ("NB_ASOS", 44.6, -69.1, 48.1, -63.8), ("NS_ASOS", 43.4, -66.4, 47.1, -59.7),
    ("PE_ASOS", 45.9, -64.5, 47.1, -61.9), ("NL_ASOS", 46.6, -67.8, 60.4, -52.6),
    ("YT_ASOS", 60.0, -141.0, 69.7, -123.8), ("NT_ASOS", 60.0, -136.5, 78.8, -102.0),
    ("NU_ASOS", 51.7, -120.7, 83.1, -61.0), ("MX_ASOS", 14.5, -118.4, 32.8, -86.7),
)


def _fetch_iem_asos_fallback(
    bbox: tuple[float, float, float, float],
    target_utc: datetime,
    window_min: int,
    timeout: int,
) -> list[dict[str, Any]]:
    """Fallback historical METAR/ASOS archive via Iowa Environmental Mesonet (IEM) CSV API."""
    lat_min, lon_min, lat_max, lon_max = bbox
    nets = [
        net for net, n_lat0, n_lon0, n_lat1, n_lon1 in _IEM_ASOS_NETWORKS
        if not (n_lat1 < lat_min or n_lat0 > lat_max or n_lon1 < lon_min or n_lon0 > lon_max)
    ]
    if not nets:
        return []

    t0 = target_utc - timedelta(minutes=window_min + 5)
    t1 = target_utc + timedelta(minutes=20)
    # IEM asos.py hour2 is exclusive on same day if equal; extend end hour cleanly by +1 h
    t1_q = (t1 + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)

    def _flt_m(val: str | None) -> float | None:
        if val is None:
            return None
        s = val.strip()
        if not s or s.upper() == "M":
            return None
        try:
            v = float(s)
            return v if math.isfinite(v) else None
        except ValueError:
            return None

    def _fetch_net(net: str) -> list[dict[str, Any]]:
        params = {
            "network": net,
            "data": "tmpf,dwpf,drct,sknt,alti,mslp,skyc1,skyc2,skyc3,skyl1,skyl2,skyl3",
            "year1": str(t0.year), "month1": str(t0.month), "day1": str(t0.day), "hour1": str(t0.hour),
            "year2": str(t1_q.year), "month2": str(t1_q.month), "day2": str(t1_q.day), "hour2": str(t1_q.hour),
            "tz": "Etc/UTC",
            "format": "onlycomma",
            "latlon": "yes",
            "elev": "yes",
            "missing": "M",
            "report_type": "3",
        }
        try:
            r = None
            for attempt in range(2):
                r = _http_get(IEM_ASOS_API, params=params, timeout=timeout)
                if r.status_code == 429 and attempt == 0:
                    time.sleep(0.6)
                    continue
                break
            if r is None or r.status_code != 200 or not r.text.strip():
                code = r.status_code if r is not None else "ERR"
                print(f"[fetch_obs] Warning: IEM ASOS {net} returned HTTP {code}", flush=True)
                return []
            out: list[dict[str, Any]] = []
            reader = csv.DictReader(io.StringIO(r.text))
            for rec in reader:
                sid = (rec.get("station") or "").strip()
                lat = _flt_m(rec.get("lat"))
                lon = _flt_m(rec.get("lon"))
                valid_s = (rec.get("valid") or "").strip()
                if not sid or lat is None or lon is None or not valid_s:
                    continue
                if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
                    continue
                try:
                    odt = datetime.strptime(valid_s, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
                except ValueError:
                    odt = _parse_iso_utc(valid_s)
                if odt is None:
                    continue
                tf = _flt_m(rec.get("tmpf"))
                df = _flt_m(rec.get("dwpf"))
                alti_inhg = _flt_m(rec.get("alti"))
                wspd_kt = _flt_m(rec.get("sknt"))
                wdir_raw = (rec.get("drct") or "").strip()
                wdir_val: Any = None
                if wdir_raw and wdir_raw.upper() != "M":
                    wdir_val = "VRB" if wdir_raw.upper() == "VRB" else _flt_m(wdir_raw)
                clouds_list: list[dict[str, Any]] = []
                for li in (1, 2, 3):
                    sc = (rec.get(f"skyc{li}") or "").strip().upper()
                    if not sc or sc == "M":
                        continue
                    sl_ft = _flt_m(rec.get(f"skyl{li}"))
                    clouds_list.append({"cover": sc, "base": sl_ft})
                out.append({
                    "icaoId": sid,
                    "lat": lat,
                    "lon": lon,
                    "elev": _flt_m(rec.get("elevation") or rec.get("elev")),
                    "altim": (alti_inhg * 33.86389) if alti_inhg is not None else None,
                    "slp": _flt_m(rec.get("mslp")),
                    "temp": ((tf - 32.0) * 5.0 / 9.0) if tf is not None else None,
                    "dewp": ((df - 32.0) * 5.0 / 9.0) if df is not None else None,
                    "wspd": wspd_kt,
                    "wdir": wdir_val,
                    "clouds": clouds_list,
                    "obsTime": odt.timestamp(),
                })
            return out
        except Exception as exc:
            print(f"[fetch_obs] Warning: IEM ASOS {net} failed ({exc})", flush=True)
            return []

    raw_items: list[dict[str, Any]] = []
    # IEM rate-limits >2 concurrent requests (HTTP 429); keep concurrency gentle
    with ThreadPoolExecutor(max_workers=min(2, len(nets))) as ex:
        for batch in ex.map(_fetch_net, nets):
            raw_items.extend(batch)
    return raw_items


def fetch_us_metar_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    window_min: int = 35,
    timeout: int = 15,
    existing_coords: list[tuple[float, float]] | None = None,
    include_cloud_obs: bool = False,
) -> list[dict[str, Any]]:
    """Fetch QA-filtered US/CA ASOS/AWOS METAR surface obs via NOAA AviationWeather.gov public JSON API.

    Uses ISO-8601 UTC date and integer hours required by AWC API v4, tiles wide bboxes (with adaptive
    subdivision on 400-record API caps), falls back to IEM ASOS archive if AWC returns 0 items
    (e.g. hindcasts >30 days old), selects the single report closest to cycle_utc per station,
    deduplicates against SWOB-ML within 0.02 deg, retains calm winds (wspd == 0), and applies buddy QC.
    """
    lat_min, lon_min, lat_max, lon_max = bbox
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else datetime.now(timezone.utc)
    end_dt = target_utc + timedelta(minutes=15)
    date_str = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    hours_int = max(1, int(math.ceil((window_min + 15) / 60.0)))

    # Tile wide bboxes so individual requests stay well under AWC's 400-record cap
    n_lat = max(1, int(math.ceil((lat_max - lat_min) / 12.5)))
    n_lon = max(1, int(math.ceil((lon_max - lon_min) / 16.5)))
    lat_edges = [lat_min + (lat_max - lat_min) * j / n_lat for j in range(n_lat + 1)]
    lon_edges = [lon_min + (lon_max - lon_min) * i / n_lon for i in range(n_lon + 1)]
    tiles = [
        (lat_edges[j], lon_edges[i], lat_edges[j + 1], lon_edges[i + 1])
        for j in range(n_lat) for i in range(n_lon)
    ]

    def _fetch_tile(tb: tuple[float, float, float, float], split_depth: int = 2) -> list[dict[str, Any]]:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                r = _http_get(
                    AWC_METAR_API,
                    params={
                        "bbox": f"{tb[0]:.2f},{tb[1]:.2f},{tb[2]:.2f},{tb[3]:.2f}",
                        "format": "json",
                        "date": date_str,
                        "hours": hours_int,
                    },
                    timeout=timeout,
                )
                if r.status_code == 204 or (r.status_code == 200 and not r.text.strip()):
                    return []
                if r.status_code == 429 and attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    print(
                        f"[fetch_obs] Warning: AWC METAR tile ({tb[0]:.1f},{tb[1]:.1f},{tb[2]:.1f},{tb[3]:.1f}) "
                        f"returned HTTP {r.status_code}: {r.text[:160].strip()}",
                        flush=True,
                    )
                    return []
                data = r.json()
                items = data if isinstance(data, list) else []
                # If a dense tile hit AWC's 400-record per-request cap, subdivide recursively (up to depth 2)
                if split_depth > 0 and len(items) >= 395 and (tb[2] - tb[0] > 2.0) and (tb[3] - tb[1] > 2.0):
                    mlat = 0.5 * (tb[0] + tb[2])
                    mlon = 0.5 * (tb[1] + tb[3])
                    sub = [
                        (tb[0], tb[1], mlat, mlon), (tb[0], mlon, mlat, tb[3]),
                        (mlat, tb[1], tb[2], mlon), (mlat, mlon, tb[2], tb[3]),
                    ]
                    merged: list[dict[str, Any]] = []
                    for stb in sub:
                        merged.extend(_fetch_tile(stb, split_depth=split_depth - 1))
                    return merged if merged else items
                return items
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.3 * (attempt + 1))
                    continue
        print(
            f"[fetch_obs] Warning: AWC METAR tile ({tb[0]:.1f},{tb[1]:.1f},{tb[2]:.1f},{tb[3]:.1f}) "
            f"failed ({last_exc})",
            flush=True,
        )
        return []

    raw_items: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(4, len(tiles))) as ex:
        for batch in ex.map(_fetch_tile, tiles):
            raw_items.extend(batch)

    if not raw_items and cycle_utc is not None:
        print(
            f"[fetch_obs] AWC METAR returned 0 records for {target_utc.strftime('%Y-%m-%dT%H:%MZ')}; "
            "trying IEM ASOS archive fallback...",
            flush=True,
        )
        raw_items = _fetch_iem_asos_fallback(bbox, target_utc, window_min, timeout)

    best: dict[str, tuple[float, dict[str, Any]]] = {}
    for item in raw_items:
        sid = str(item.get("icaoId") or "").strip()
        if not sid:
            continue
        try:
            lat, lon = float(item["lat"]), float(item["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue
        obs_t = item.get("obsTime")
        if obs_t is not None:
            try:
                odt = datetime.fromtimestamp(float(obs_t), tz=timezone.utc)
            except (TypeError, ValueError):
                odt = _parse_iso_utc(str(item.get("reportTime") or ""))
        else:
            odt = _parse_iso_utc(str(item.get("reportTime") or ""))
        if odt is None:
            continue
        dt_s = (odt - target_utc).total_seconds()
        if dt_s < -(window_min * 60.0) or dt_s > 900.0:
            continue
        prev = best.get(sid)
        if prev is None or abs(dt_s) < abs(prev[0]):
            best[sid] = (dt_s, item)

    # Optional spatial dedup against SWOB-ML stations within 0.02 deg (~2 km)
    ex_arr = np.asarray(existing_coords, dtype=np.float64) if existing_coords else None
    rows: list[dict[str, Any]] = []
    for sid, (dt_s, item) in best.items():
        lat, lon = float(item["lat"]), float(item["lon"])
        if ex_arr is not None and len(ex_arr) > 0:
            if np.any((np.abs(ex_arr[:, 0] - lat) < 0.02) & (np.abs(ex_arr[:, 1] - lon) < 0.02)):
                continue
        sky_info = parse_metar_sky_cover(item)
        row_start = len(rows)
        raw_elev = None
        for ek in ("elev", "elevation", "elev_m"):
            if item.get(ek) is not None:
                raw_elev = item.get(ek)
                break
        has_elev = False
        elev = 0.0
        if raw_elev is not None:
            try:
                ev = float(raw_elev)
                if math.isfinite(ev) and -100.0 <= ev <= 5000.0:
                    elev = ev
                    has_elev = True
            except (TypeError, ValueError):
                pass
        elif item.get("elev_ft") is not None:
            try:
                ev = float(item["elev_ft"]) * 0.3048
                if math.isfinite(ev) and -100.0 <= ev <= 5000.0:
                    elev = ev
                    has_elev = True
            except (TypeError, ValueError):
                pass

        tc = item.get("temp")
        tdc = item.get("dewp")
        t_val: float | None = None
        t_k_val: float | None = None
        if tc is not None:
            try:
                t_c = float(tc)
                t_k = t_c + 273.15
                if 205.0 <= t_k <= 330.0:
                    t_val = t_c
                    t_k_val = t_k
            except (TypeError, ValueError):
                pass

        p_pa = altim_hpa_to_station_pa(1013.25, elev)
        emitted_psfc = False
        altim = item.get("altim") if item.get("altim") is not None else item.get("altimeter")
        if altim is not None:
            try:
                a_v = float(altim)
                if 25.0 <= a_v <= 33.5:
                    a_v *= 33.86389  # inHg -> hPa
                if 870.0 <= a_v <= 1080.0:
                    p_pa = altim_hpa_to_station_pa(a_v, elev)
                    if has_elev and 60000.0 <= p_pa <= 108000.0:
                        rows.append({
                            "station_id": f"METAR_{sid}", "lat": lat, "lon": lon, "z_m": elev,
                            "type": "Psfc", "value": p_pa, "error_std": 80.0, "land_mask": 1.0, "time_s": dt_s,
                        })
                        emitted_psfc = True
            except (TypeError, ValueError):
                pass
        if not emitted_psfc:
            slp = item.get("slp") if item.get("slp") is not None else item.get("mslp")
            if slp is not None:
                try:
                    s_v = float(slp)
                    if 870.0 <= s_v <= 1080.0:
                        p_pa = mslp_pa_to_station_pa(s_v * 100.0, elev, temp_k=t_k_val)
                        if has_elev and 60000.0 <= p_pa <= 108000.0:
                            rows.append({
                                "station_id": f"METAR_{sid}", "lat": lat, "lon": lon, "z_m": elev,
                                "type": "Psfc", "value": p_pa, "error_std": 100.0, "land_mask": 1.0, "time_s": dt_s,
                            })
                except (TypeError, ValueError):
                    pass

        if t_k_val is not None:
            rows.append({
                "station_id": f"METAR_{sid}", "lat": lat, "lon": lon, "z_m": 2.0,
                "type": "T2m", "value": t_k_val, "error_std": 0.9, "land_mask": 1.0, "time_s": dt_s,
            })
        if tdc is not None:
            try:
                td_c = float(tdc)
                if -75.0 <= td_c <= 40.0 and (t_val is None or td_c <= t_val + 0.5):
                    qv = dewpoint_to_qv(td_c, p_pa)
                    if 0.0 <= qv <= 0.035:
                        rows.append({
                            "station_id": f"METAR_{sid}", "lat": lat, "lon": lon, "z_m": 2.0,
                            "type": "Q2m", "value": qv, "error_std": 0.0008, "land_mask": 1.0, "time_s": dt_s,
                        })
            except (TypeError, ValueError):
                pass

        wspd = item.get("wspd")
        wdir = item.get("wdir")
        if wspd is not None:
            try:
                spd_ms = float(wspd) * 0.514444
                if 0.0 <= spd_ms <= 60.0:
                    if spd_ms < 0.05:
                        u10, v10 = 0.0, 0.0
                        valid_wind = True
                    elif wdir is not None and str(wdir).upper() != "VRB":
                        dir_deg = float(wdir)
                        if 0.0 <= dir_deg <= 360.0:
                            rad = math.radians(dir_deg)
                            u10 = -spd_ms * math.sin(rad)
                            v10 = -spd_ms * math.cos(rad)
                            valid_wind = True
                        else:
                            valid_wind = False
                    else:
                        valid_wind = False
                    if valid_wind:
                        rows.append({
                            "station_id": f"METAR_{sid}", "lat": lat, "lon": lon, "z_m": 10.0,
                            "type": "U10m", "value": u10, "error_std": 1.6, "land_mask": 1.0, "time_s": dt_s,
                        })
                        rows.append({
                            "station_id": f"METAR_{sid}", "lat": lat, "lon": lon, "z_m": 10.0,
                            "type": "V10m", "value": v10, "error_std": 1.6, "land_mask": 1.0, "time_s": dt_s,
                        })
            except (TypeError, ValueError):
                pass

        if sky_info["sky_cover"] is not None:
            for r_added in rows[row_start:]:
                r_added["sky_cover"] = sky_info["sky_cover"]
                r_added["ceil_m"] = sky_info["ceil_m"]

    cleaned, _ = qc_surface_obs_rows(rows)
    if include_cloud_obs:
        cloud_items = [item for _, item in best.values()]
        cleaned.extend(build_cloud_obs_rows(cloud_items, bbox, cycle_utc=target_utc, max_age_s=float(window_min) * 60.0))
    return cleaned


def reduce_marine_wind_to_10m(
    wspd_ms: float | None,
    z_anem_m: float | None,
    *,
    z0_marine: float = 0.0005,
) -> float | None:
    """Neutral marine MOST logarithmic wind reduction from anemometer height z_anem_m to 10 m."""
    if wspd_ms is None or z_anem_m is None:
        return wspd_ms
    if not (math.isfinite(wspd_ms) and wspd_ms >= 0.0):
        return wspd_ms
    if not (math.isfinite(z_anem_m) and z_anem_m > 1.0):
        return wspd_ms
    z_clamped = max(2.0, min(100.0, float(z_anem_m)))
    # v5.4.1 (#313): Restrict marine wind reduction strictly to elevated towers (z > 12 m, e.g. C-MAN);
    # never scale 3-5 m NDBC buoys upward during DA while verification scores raw buoys.
    if z_clamped <= 12.0:
        return wspd_ms
    z0 = max(1.0e-5, float(z0_marine))
    return float(wspd_ms) * (math.log(10.0 / z0) / math.log(z_clamped / z0))


def _ndbc_obs_rows(
    sid: str,
    lat: float,
    lon: float,
    time_s: float,
    wdir: float | None,
    wspd: float | None,
    pres: float | None,
    atmp: float | None,
    dewp: float | None,
    *,
    anem_height_m: float | None = None,
) -> list[dict[str, Any]]:
    """Convert one QA-checked NDBC buoy / C-MAN record into ECHO surface obs rows (land_mask = 0.0).

    NCH-A3c: NDBC C-MAN coastal towers (alphanumeric IDs, e.g. ALSN6/DRYF1/PTGC1) mount anemometers
    20-60 m above MSL; reduce wind speed to 10 m via neutral marine MOST log-law and inflate
    wind error_std >= 2.0 m/s so elevated pier towers do not bias 10 m coastal winds.
    """
    out: list[dict[str, Any]] = []
    sid_clean = sid.strip()
    is_cman = (len(sid_clean) > 0) and (not sid_clean.isdigit())
    t_valid: float | None = None
    if atmp is not None and -50.0 <= atmp <= 50.0:
        t_valid = atmp
        out.append({
            "station_id": f"BUOY_{sid_clean}", "lat": lat, "lon": lon, "z_m": 2.0,
            "type": "T2m", "value": atmp + 273.15, "error_std": 0.6, "land_mask": 0.0, "time_s": time_s,
        })
    if pres is not None and 850.0 <= pres <= 1080.0:
        # Ocean buoys sit at 0 m MSL so PRES is true station pressure; Great Lakes buoys report MSLP
        in_great_lakes = (41.0 <= lat <= 49.5 and -93.0 <= lon <= -75.5)
        if not in_great_lakes:
            out.append({
                "station_id": f"BUOY_{sid_clean}", "lat": lat, "lon": lon, "z_m": 0.0,
                "type": "Psfc", "value": pres * 100.0, "error_std": 60.0, "land_mask": 0.0, "time_s": time_s,
            })
    if dewp is not None and -50.0 <= dewp <= 40.0 and (t_valid is None or dewp <= t_valid + 0.5):
        td_use = min(dewp, t_valid) if t_valid is not None else dewp
        p_pa = (pres * 100.0) if (pres is not None and 850.0 <= pres <= 1080.0) else 101325.0
        qv = dewpoint_to_qv(td_use, p_pa)
        if 0.0 <= qv <= 0.035:
            out.append({
                "station_id": f"BUOY_{sid_clean}", "lat": lat, "lon": lon, "z_m": 2.0,
                "type": "Q2m", "value": qv, "error_std": 0.0007, "land_mask": 0.0, "time_s": time_s,
            })
    if wspd is not None and 0.0 <= wspd <= 60.0:
        # MOST log-law height reduction to 10 m for elevated C-MAN towers / non-10m buoys (z0_marine = 5e-4 m)
        z_anem = float(anem_height_m) if anem_height_m is not None else (25.0 if is_cman else 10.0)
        wspd_10 = reduce_marine_wind_to_10m(wspd, z_anem) if (anem_height_m is not None or z_anem > 10.5) else wspd
        wind_err = 2.2 if (is_cman or z_anem > 15.0) else 1.2
        if wspd_10 < 0.05:
            u10, v10 = 0.0, 0.0
            valid_wind = True
        elif wdir is not None and 0.0 <= wdir <= 360.0:
            rad = math.radians(wdir)
            u10 = -wspd_10 * math.sin(rad)
            v10 = -wspd_10 * math.cos(rad)
            valid_wind = True
        else:
            valid_wind = False
        if valid_wind:
            out.append({
                "station_id": f"BUOY_{sid_clean}", "lat": lat, "lon": lon, "z_m": 10.0,
                "type": "U10m", "value": u10, "error_std": wind_err, "land_mask": 0.0, "time_s": time_s,
            })
            out.append({
                "station_id": f"BUOY_{sid_clean}", "lat": lat, "lon": lon, "z_m": 10.0,
                "type": "V10m", "value": v10, "error_std": wind_err, "land_mask": 0.0, "time_s": time_s,
            })
    return out


def fetch_ndbc_buoys(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    max_age_min: int = 90,
    max_hindcast_stations: int = 400,
) -> list[dict[str, Any]]:
    """Fetch NDBC / GLOS buoy observations (land_mask = 0.0), cycle-time filtered when cycle_utc is set.

    Uses latest_obs.txt for live cycles and automatically falls back to NDBC 45-day rolling
    realtime2/{STATION}.txt station histories for hindcast cycles (> max_age_min old, <= 45 days).
    """
    lat_min, lon_min, lat_max, lon_max = bbox
    resp = _http_get(NDBC_LATEST_URL, timeout=30)
    resp.raise_for_status()
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None

    def _flt(toks: list[str], idx: int | None) -> float | None:
        if idx is None or idx >= len(toks):
            return None
        tok = toks[idx]
        if tok == "MM":
            return None
        try:
            v = float(tok)
            return v if math.isfinite(v) else None
        except ValueError:
            return None

    # Dynamically parse column header (#STN LAT LON YYYY MM DD hh mm WDIR WSPD ... PRES PTDY ATMP WTMP DEWP ...)
    col_map: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    in_bbox_stations: list[tuple[str, float, float]] = []
    for line in resp.text.splitlines():
        if not line:
            continue
        if line.startswith("#"):
            if not col_map:
                hdr_toks = line.lstrip("#").split()
                if hdr_toks and hdr_toks[0].upper() in ("STN", "STATION"):
                    for idx, name in enumerate(hdr_toks):
                        col_map.setdefault(name.upper(), idx)
            continue
        toks = line.split()
        if len(toks) < 17:
            continue
        try:
            sid = toks[col_map.get("STN", 0)]
            lat = float(toks[col_map.get("LAT", 1)])
            lon = float(toks[col_map.get("LON", 2)])
        except (ValueError, IndexError):
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue
        in_bbox_stations.append((sid, lat, lon))

        time_s = 0.0
        if target_utc is not None:
            try:
                obs_dt = datetime(
                    int(toks[3]), int(toks[4]), int(toks[5]), int(toks[6]), int(toks[7]),
                    tzinfo=timezone.utc,
                )
                dt_s = (obs_dt - target_utc).total_seconds()
                if abs(dt_s) > float(max_age_min) * 60.0:
                    continue
                time_s = dt_s
            except (ValueError, IndexError):
                continue

        wdir = _flt(toks, col_map.get("WDIR", 8))
        wspd = _flt(toks, col_map.get("WSPD", 9))
        pres = _flt(toks, col_map.get("PRES", 15))
        atmp = _flt(toks, col_map.get("ATMP", 17))
        dewp = _flt(toks, col_map.get("DEWP", 19))
        rows.extend(_ndbc_obs_rows(sid, lat, lon, time_s, wdir, wspd, pres, atmp, dewp))

    # Hindcast path: latest_obs.txt only holds real-time (~1-2 h) obs -> query 45-day realtime2/{sid}.txt
    if not rows and target_utc is not None and in_bbox_stations:
        age_days = (datetime.now(timezone.utc) - target_utc).total_seconds() / 86400.0
        if age_days > 45.0:
            print(
                f"[fetch_obs] Warning: NDBC latest_obs is real-time only and realtime2 retains 45 days "
                f"(cycle {target_utc.strftime('%Y-%m-%dT%H:%MZ')} is {age_days:.1f} d old); 0 NDBC obs fetched.",
                flush=True,
            )
            return []
        if age_days < -0.5:
            print(
                f"[fetch_obs] Warning: NDBC cycle {target_utc.strftime('%Y-%m-%dT%H:%MZ')} is in the future; "
                "0 NDBC obs fetched.",
                flush=True,
            )
            return []

        cands = in_bbox_stations
        if len(cands) > max_hindcast_stations:
            step = len(cands) / float(max_hindcast_stations)
            cands = [cands[int(k * step)] for k in range(max_hindcast_stations)]

        max_age_s = float(max_age_min) * 60.0

        def _fetch_station_rt2(item: tuple[str, float, float]) -> list[dict[str, Any]]:
            sid, lat, lon = item
            try:
                r = _http_get(NDBC_REALTIME2_URL.format(sid=sid.upper()), timeout=8)
                if r.status_code != 200 or not r.text.strip():
                    return []
                rt_map: dict[str, int] = {}
                best_dt_abs = float("inf")
                best_rec: tuple[float, float | None, float | None, float | None, float | None, float | None] | None = None
                for ln in r.text.splitlines():
                    if not ln:
                        continue
                    if ln.startswith("#"):
                        if not rt_map:
                            ht = ln.lstrip("#").split()
                            if ht and ht[0].upper() in ("YY", "YYYY"):
                                for idx, name in enumerate(ht):
                                    rt_map.setdefault(name.upper(), idx)
                        continue
                    tks = ln.split()
                    if len(tks) < 16:
                        continue
                    try:
                        obs_dt = datetime(
                            int(tks[0]), int(tks[1]), int(tks[2]), int(tks[3]), int(tks[4]),
                            tzinfo=timezone.utc,
                        )
                    except ValueError:
                        continue
                    dt_s = (obs_dt - target_utc).total_seconds()
                    if dt_s < -max_age_s:
                        # realtime2 files are sorted newest-first; once past window we can stop early
                        break
                    if abs(dt_s) <= max_age_s and abs(dt_s) < best_dt_abs:
                        best_dt_abs = abs(dt_s)
                        best_rec = (
                            dt_s,
                            _flt(tks, rt_map.get("WDIR", 5)),
                            _flt(tks, rt_map.get("WSPD", 6)),
                            _flt(tks, rt_map.get("PRES", 12)),
                            _flt(tks, rt_map.get("ATMP", 13)),
                            _flt(tks, rt_map.get("DEWP", 15)),
                        )
                if best_rec is None:
                    return []
                return _ndbc_obs_rows(sid, lat, lon, *best_rec)
            except Exception:
                return []

        with ThreadPoolExecutor(max_workers=min(12, len(cands))) as ex:
            for batch in ex.map(_fetch_station_rt2, cands):
                rows.extend(batch)
        if not rows:
            print(
                f"[fetch_obs] Warning: NDBC realtime2 returned 0 obs within ±{max_age_min} min of "
                f"{target_utc.strftime('%Y-%m-%dT%H:%MZ')} across {len(cands)} in-bbox stations.",
                flush=True,
            )

    return rows


def parse_amdar_records(
    records: list[dict[str, Any]],
    bbox: tuple[float, float, float, float],
) -> list[dict[str, Any]]:
    """Normalize commercial aircraft (AMDAR / ACARS / PIREP) reports into ECHO 4D-LETKF obs rows.

    Each input record may contain: flight_id, lat, lon, alt_m (or fl_ft), temp_c,
    wdir_deg, wspd_ms (or wspd_kt), qv (optional), time_s (optional async offset [s]).
    """
    lat_min, lon_min, lat_max, lon_max = bbox
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        try:
            lat = float(rec["lat"])
            lon = float(rec["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue
        fid = str(rec.get("flight_id") or f"AMDAR_{idx:04d}")
        if "alt_m" in rec and rec["alt_m"] is not None:
            z_m = float(rec["alt_m"])
        elif "fl_ft" in rec and rec["fl_ft"] is not None:
            z_m = float(rec["fl_ft"]) * 0.3048
        else:
            continue
        if not (100.0 <= z_m <= 16000.0):
            continue
        time_s = float(rec.get("time_s", 0.0))

        if rec.get("temp_c") is not None:
            t_k = float(rec["temp_c"]) + 273.15
            if 185.0 <= t_k <= 330.0:
                rows.append({
                    "station_id": fid, "lat": lat, "lon": lon, "z_m": z_m,
                    "type": "T3D", "value": t_k, "error_std": 0.9, "land_mask": 1.0, "time_s": time_s,
                })
        if rec.get("wdir_deg") is not None and (rec.get("wspd_ms") is not None or rec.get("wspd_kt") is not None):
            spd = float(rec["wspd_ms"]) if rec.get("wspd_ms") is not None else float(rec["wspd_kt"]) * 0.514444
            if 0.0 <= spd <= 120.0:
                rad = math.radians(float(rec["wdir_deg"]))
                rows.append({
                    "station_id": fid, "lat": lat, "lon": lon, "z_m": z_m,
                    "type": "U3D", "value": -spd * math.sin(rad), "error_std": 1.8, "land_mask": 1.0, "time_s": time_s,
                })
                rows.append({
                    "station_id": fid, "lat": lat, "lon": lon, "z_m": z_m,
                    "type": "V3D", "value": -spd * math.cos(rad), "error_std": 1.8, "land_mask": 1.0, "time_s": time_s,
                })
        if rec.get("qv") is not None:
            qv = float(rec["qv"])
            if 0.0 <= qv <= 0.035:
                rows.append({
                    "station_id": fid, "lat": lat, "lon": lon, "z_m": z_m,
                    "type": "Qv3D", "value": qv, "error_std": 0.0008, "land_mask": 1.0, "time_s": time_s,
                })
    return rows


_FL_RAW_RE = re.compile(r"(?:\bF|/FL)(\d{3})\b")


def fetch_amdar_obs(
    bbox: tuple[float, float, float, float],
    hours_back: float = 1.5,
    cycle_utc: datetime | None = None,
    timeout: int = 20,
) -> list[dict[str, Any]]:
    """Fetch QA-filtered live or hindcast North America aircraft reports (AWC PIREP/AIREP JSON API)."""
    lat_min, lon_min, lat_max, lon_max = bbox
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None

    # Split wide continental bboxes into E/W halves to avoid AWC's 400-record per-request cap
    if (lon_max - lon_min) > 35.0:
        mid_lon = 0.5 * (lon_min + lon_max)
        tiles = [(lat_min, lon_min, lat_max, mid_lon), (lat_min, mid_lon, lat_max, lon_max)]
    else:
        tiles = [bbox]

    def _fetch_pirep_tile(tb: tuple[float, float, float, float]) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "format": "json",
            "bbox": f"{tb[0]:.2f},{tb[1]:.2f},{tb[2]:.2f},{tb[3]:.2f}",
        }
        if target_utc is not None:
            end_dt = target_utc + timedelta(minutes=30)
            params["date"] = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            params["age"] = str(max(1, int(math.ceil(hours_back + 0.5))))
        else:
            params["age"] = str(max(1, int(math.ceil(hours_back))))
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                resp = _http_get(MADIS_AMDAR_API, params=params, timeout=timeout)
                if resp.status_code == 204 or (resp.status_code == 200 and not resp.text.strip()):
                    return []
                if resp.status_code != 200:
                    print(
                        f"[fetch_obs] Warning: AWC PIREP tile ({tb[0]:.1f},{tb[1]:.1f},{tb[2]:.1f},{tb[3]:.1f}) "
                        f"returned HTTP {resp.status_code}: {resp.text[:160].strip()}",
                        flush=True,
                    )
                    return []
                data = resp.json()
                return data if isinstance(data, list) else []
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    continue
        print(
            f"[fetch_obs] Warning: AWC PIREP tile ({tb[0]:.1f},{tb[1]:.1f},{tb[2]:.1f},{tb[3]:.1f}) "
            f"failed ({last_exc})",
            flush=True,
        )
        return []

    raw: list[dict[str, Any]] = []
    if len(tiles) == 1:
        raw = _fetch_pirep_tile(tiles[0])
    else:
        with ThreadPoolExecutor(max_workers=len(tiles)) as ex:
            for batch in ex.map(_fetch_pirep_tile, tiles):
                raw.extend(batch)

    seen_keys: set[tuple[Any, ...]] = set()
    recs: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        try:
            lat = float(item["lat"])
            lon = float(item["lon"])
            if abs(lat) < 1.0e-3 and abs(lon) < 1.0e-3:
                continue
            fl: float | None = None
            if item.get("fltlvl") is not None:
                fl = float(item["fltlvl"]) * 100.0
            else:
                m_fl = _FL_RAW_RE.search(str(item.get("rawOb") or ""))
                if m_fl:
                    fl = float(m_fl.group(1)) * 100.0
            if fl is None or not (3000.0 <= fl <= 45000.0):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        time_s = 0.0
        ot = item.get("obsTime") or item.get("receiptTime")
        if target_utc is not None:
            obs_dt = None
            if isinstance(ot, (int, float)):
                obs_dt = datetime.fromtimestamp(float(ot), tz=timezone.utc)
            elif isinstance(ot, str):
                obs_dt = _parse_iso_utc(ot)
            if obs_dt is not None:
                dt_s = (obs_dt - target_utc).total_seconds()
                if dt_s < -5400.0 or dt_s > 1800.0:
                    continue
                time_s = dt_s
        temp_c = item.get("temp")
        if temp_c is not None:
            try:
                tc = float(temp_c)
                if not (-85.0 <= tc <= 45.0):
                    temp_c = None
            except (TypeError, ValueError):
                temp_c = None
        wspd_kt = item.get("wspd")
        wdir_deg = item.get("wdir")
        if wspd_kt is not None and wdir_deg is not None:
            try:
                if not (0.0 <= float(wspd_kt) <= 220.0 and 0.0 <= float(wdir_deg) <= 360.0):
                    wspd_kt, wdir_deg = None, None
            except (TypeError, ValueError):
                wspd_kt, wdir_deg = None, None
        else:
            wspd_kt, wdir_deg = None, None
        ac_raw = str(item.get("acType") or "AC").strip().replace(",", "_") or "AC"
        dedup_key = (ot, round(lat, 3), round(lon, 3), int(round(fl)), ac_raw)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        recs.append({
            "flight_id": f"AMDAR_{idx:04d}_{ac_raw}",
            "lat": lat,
            "lon": lon,
            "fl_ft": fl,
            "temp_c": temp_c,
            "wdir_deg": wdir_deg,
            "wspd_kt": wspd_kt,
            "time_s": time_s,
        })
    return parse_amdar_records(recs, bbox)


# Full North America synoptic 00Z/12Z RAOB network (68 US + Canada stations, coast to coast)
_NA_RAOB_STATIONS: tuple[tuple[str, float, float], ...] = (
    ("KUIL", 47.95, -124.55), ("KSLE", 44.91, -123.00), ("KMFR", 42.37, -122.87), ("KOAK", 37.73, -122.22),
    ("KVBG", 34.75, -120.57), ("KNKX", 32.85, -117.12), ("KOTX", 47.68, -117.63), ("KBOI", 43.56, -116.21),
    ("KLKN", 40.87, -115.73), ("KSLC", 40.77, -111.97), ("KFGZ", 35.23, -111.82), ("KTUS", 32.12, -110.93),
    ("KTFX", 47.46, -111.38), ("KRIW", 43.06, -108.47), ("KDNR", 39.75, -104.87), ("KABQ", 35.04, -106.62),
    ("KEPZ", 31.87, -106.70), ("KBIS", 46.77, -100.75), ("KUNR", 44.07, -103.21), ("KLBF", 41.13, -100.68),
    ("KDDC", 37.76, -99.97),  ("KAMA", 35.23, -101.70), ("KMAF", 31.94, -102.19), ("KDRT", 29.37, -100.92),
    ("KMPX", 44.85, -93.56),  ("KOAX", 41.32, -96.37),  ("KTOP", 39.07, -95.62),  ("KOUN", 35.18, -97.44),
    ("KFWD", 32.83, -97.30),  ("KCRP", 27.77, -97.50),  ("KINL", 48.57, -93.38),  ("KGRB", 44.49, -88.13),
    ("KDVN", 41.61, -90.58),  ("KSGF", 37.23, -93.40),  ("KLZK", 34.84, -92.26),  ("KSHV", 32.45, -93.84),
    ("KLCH", 30.12, -93.22),  ("KAPX", 44.91, -84.72),  ("KDTX", 42.70, -83.47),  ("KILX", 40.15, -89.34),
    ("KBNA", 36.25, -86.56),  ("KBMX", 33.17, -86.77),  ("KJAN", 32.32, -90.08),  ("KLIX", 30.34, -89.83),
    ("KBUF", 42.94, -78.74),  ("KPIT", 40.53, -80.22),  ("KILN", 39.42, -83.82),  ("KGSO", 36.09, -79.95),
    ("KFFC", 33.36, -84.57),  ("KTLH", 30.40, -84.35),  ("KJAX", 30.49, -81.69),  ("KMFL", 25.75, -80.38),
    ("KALY", 42.69, -73.83),  ("KGYX", 43.89, -70.26),  ("KCAR", 46.87, -68.01),  ("KOKX", 40.87, -72.86),
    ("KIAD", 38.98, -77.47),  ("KMHX", 34.78, -76.88),  ("KCHH", 41.67, -69.97),  ("WMW",  46.38, -75.97),
    ("WMO",  51.27, -80.65),  ("WPL",  51.45, -90.20),  ("CWSE", 53.55, -114.11), ("CWVK", 50.22, -119.28),
    ("CWZU", 50.68, -127.37), ("CYQD", 53.97, -101.10), ("CYYE", 58.84, -122.60), ("CWQI", 43.87, -66.10),
)


def fetch_raob_sondes(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    timeout: int = 8,
) -> list[dict[str, Any]]:
    """Fetch 00Z/12Z upper-air RAOB radiosondes inside bbox via parallel IEM JSON API (non-fatal, thinned >= 400 m)."""
    if cycle_utc is None:
        return []
    cyc = cycle_utc.astimezone(timezone.utc)
    if cyc.hour not in (0, 12) or cyc.minute > 30:
        return []
    lat_min, lon_min, lat_max, lon_max = bbox
    ts_str = cyc.strftime("%Y%m%d%H00")
    targets = [s for s in _NA_RAOB_STATIONS if (lat_min <= s[1] <= lat_max and lon_min <= s[2] <= lon_max)]

    def _fetch_one(item: tuple[str, float, float]) -> list[dict[str, Any]]:
        sid, slat, slon = item
        try:
            r = _http_get(
                "https://mesonet.agron.iastate.edu/json/raob.py",
                params={"ts": ts_str, "station": sid},
                timeout=timeout,
            )
            if r.status_code != 200:
                return []
            payload = r.json()
            profs = payload.get("profiles") or []
            if not profs:
                return []
            levels: list[dict[str, Any]] = []
            last_z = -1.0e9
            for lv in profs[0].get("profile", []):
                hght = lv.get("hght")
                pres = lv.get("pres")
                if hght is None or pres is None:
                    continue
                z_m = float(hght)
                p_hpa = float(pres)
                if not (250.0 <= z_m <= 18000.0 and 100.0 <= p_hpa <= 1050.0):
                    continue
                min_dz = 250.0 if z_m < 3000.0 else 400.0
                if z_m - last_z < min_dz:
                    continue
                sknt = lv.get("sknt")
                drct = lv.get("drct")
                levels.append({
                    "z_m": z_m,
                    "p_hpa": p_hpa,
                    "temp_c": lv.get("tmpc"),
                    "dewp_c": lv.get("dwpc"),
                    "wdir_deg": drct if (drct is not None and sknt is not None) else None,
                    "wspd_ms": float(sknt) * 0.514444 if (drct is not None and sknt is not None) else None,
                })
                last_z = z_m
            return parse_radiosonde_levels(f"RAOB_{sid}", slat, slon, levels, time_s=0.0) if levels else []
        except Exception:
            return []

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for batch in ex.map(_fetch_one, targets):
            rows.extend(batch)
    return rows


def parse_radiosonde_levels(
    station_id: str,
    lat: float,
    lon: float,
    levels: list[dict[str, Any]],
    time_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Convert an upper-air radiosonde profile (0..32 km) into ECHO 4D-LETKF observation rows."""
    rows: list[dict[str, Any]] = []
    for lv in levels:
        try:
            z_m = float(lv["z_m"])
            p_pa = float(lv.get("p_hpa", 1000.0)) * 100.0
        except (KeyError, TypeError, ValueError):
            continue
        if not (50.0 <= z_m <= 31500.0):
            continue
        if lv.get("temp_c") is not None:
            t_k = float(lv["temp_c"]) + 273.15
            if 180.0 <= t_k <= 330.0:
                pi_lv = (max(500.0, p_pa) / 100000.0) ** (287.05 / 1004.5)
                rows.append({
                    "station_id": station_id, "lat": lat, "lon": lon, "z_m": z_m,
                    "type": "Theta3D", "value": t_k / pi_lv, "error_std": 0.8, "land_mask": 1.0, "time_s": time_s,
                })
        if lv.get("dewp_c") is not None:
            qv = dewpoint_to_qv(float(lv["dewp_c"]), p_pa)
            if 0.0 <= qv <= 0.035:
                rows.append({
                    "station_id": station_id, "lat": lat, "lon": lon, "z_m": z_m,
                    "type": "Qv3D", "value": qv, "error_std": 0.0007, "land_mask": 1.0, "time_s": time_s,
                })
        if lv.get("wdir_deg") is not None and lv.get("wspd_ms") is not None:
            spd = float(lv["wspd_ms"])
            if 0.0 <= spd <= 120.0:
                rad = math.radians(float(lv["wdir_deg"]))
                rows.append({
                    "station_id": station_id, "lat": lat, "lon": lon, "z_m": z_m,
                    "type": "U3D", "value": -spd * math.sin(rad), "error_std": 1.5, "land_mask": 1.0, "time_s": time_s,
                })
                rows.append({
                    "station_id": station_id, "lat": lat, "lon": lon, "z_m": z_m,
                    "type": "V3D", "value": -spd * math.cos(rad), "error_std": 1.5, "land_mask": 1.0, "time_s": time_s,
                })
    return rows


# ============================================================================
# 24/7 Free-Troposphere & Cloud-Base Observations:
#   - METAR / SWOB Ceilometer Cloud-Base & Sky-Cover (clear-sky suppression aid)
#   - NEXRAD Level-III Clear-Air VAD Wind Profiles + non-double-counting mask
#   - ACARS Ascent/Descent Soundings (U3D/V3D/T3D/Qv3D with signed time_s)
#   - GOES-16/18 Atmospheric Motion Vectors (AMV, U3D/V3D)
#   - GPS-IPW Total Precipitable Water (PWAT diagnostic)
# ============================================================================

_SKY_COVER_FRAC: dict[str, float] = {
    "CLR": 0.0, "SKC": 0.0, "NCD": 0.0, "CAVOK": 0.0,
    "FEW": 0.1875, "SCT": 0.4375, "BKN": 0.75, "OVC": 1.0, "VV": 1.0, "OVX": 1.0,
}
_CEILING_CODES = frozenset(("BKN", "OVC", "VV", "OVX"))


def parse_metar_sky_cover(item: dict[str, Any]) -> dict[str, Any]:
    """Parse METAR/ASOS/SWOB cloud layers into (ceil_m, sky_cover, sky_frac, is_clear_sky).

    Supports AWC METAR JSON (`clouds: [{"cover": "BKN", "base": 2500}]`, `cover`),
    IEM ASOS CSV (`skyc1..3`, `skyl1..3`), and ECCC SWOB-ML (`cld_amt_code`, `cld_base_hgt`).
    """
    layers: list[tuple[str, float | None]] = []
    raw_clouds = item.get("clouds")
    if isinstance(raw_clouds, list):
        for cl in raw_clouds:
            if not isinstance(cl, dict):
                continue
            code = str(cl.get("cover") or "").strip().upper()
            if not code or code == "M":
                continue
            base_ft = cl.get("base")
            base_m: float | None = None
            if base_ft is not None:
                try:
                    bf = float(base_ft)
                    if math.isfinite(bf) and bf >= 0.0:
                        base_m = bf * 0.3048
                except (TypeError, ValueError):
                    pass
            layers.append((code, base_m))
    else:
        for li in (1, 2, 3, 4):
            code = str(item.get(f"skyc{li}") or "").strip().upper()
            if not code or code == "M":
                continue
            bf_raw = item.get(f"skyl{li}")
            base_m = None
            if bf_raw is not None and str(bf_raw).strip().upper() != "M":
                try:
                    bf = float(bf_raw)
                    if math.isfinite(bf) and bf >= 0.0:
                        base_m = bf * 0.3048
                except (TypeError, ValueError):
                    pass
            layers.append((code, base_m))

    # ECCC SWOB-ML / flat fallback
    if not layers:
        flat_code = str(item.get("cover") or item.get("cld_amt_code") or "").strip().upper()
        if flat_code and flat_code != "M":
            base_m = None
            if item.get("cld_base_hgt") is not None:
                try:
                    bm = float(item["cld_base_hgt"])
                    if math.isfinite(bm) and bm >= 0.0:
                        base_m = bm
                except (TypeError, ValueError):
                    pass
            elif item.get("ceil_m") is not None:
                try:
                    bm = float(item["ceil_m"])
                    if math.isfinite(bm) and bm >= 0.0:
                        base_m = bm
                except (TypeError, ValueError):
                    pass
            layers.append((flat_code, base_m))

    if not layers:
        return {"ceil_m": None, "sky_cover": None, "sky_frac": None, "is_clear_sky": False}

    ceil_candidates = [
        bm for code, bm in layers
        if code in _CEILING_CODES and bm is not None and bm <= 15000.0
    ]
    ceil_m = min(ceil_candidates) if ceil_candidates else None

    best_code = layers[0][0]
    best_frac = _SKY_COVER_FRAC.get(best_code, -1.0)
    for code, _ in layers[1:]:
        fr = _SKY_COVER_FRAC.get(code, -1.0)
        if fr > best_frac:
            best_frac = fr
            best_code = code

    sky_frac = best_frac if best_frac >= 0.0 else None
    is_clear = (best_code in ("CLR", "SKC", "NCD", "CAVOK")) or (
        sky_frac is not None and sky_frac <= 0.05 and ceil_m is None
    )
    return {
        "ceil_m": ceil_m,
        "sky_cover": best_code,
        "sky_frac": sky_frac,
        "is_clear_sky": is_clear,
    }


def extract_clear_sky_ceilometer_obs(
    raw_items: list[dict[str, Any]],
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    max_age_s: float = 2700.0,
) -> list[dict[str, Any]]:
    """Extract QA-checked METAR/SWOB ceilometer cloud-base & clear-sky station records for clear-sky checks."""
    lat_min, lon_min, lat_max, lon_max = bbox
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        try:
            lat = float(item["lat"])
            lon = float(item["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue
        time_s = float(item.get("time_s", 0.0))
        if target_utc is not None and "obsTime" in item and item["obsTime"] is not None:
            ot = item["obsTime"]
            odt = (
                datetime.fromtimestamp(float(ot), tz=timezone.utc)
                if isinstance(ot, (int, float))
                else _parse_iso_utc(str(ot))
            )
            if odt is not None:
                time_s = (odt - target_utc).total_seconds()
                if abs(time_s) > max_age_s:
                    continue
        sky = parse_metar_sky_cover(item)
        if sky["sky_cover"] is None:
            continue
        sid = str(item.get("icaoId") or item.get("station_id") or f"CEIL_{idx:04d}").strip()
        out.append({
            "station_id": f"CEIL_{sid}" if not sid.startswith("CEIL_") else sid,
            "lat": lat,
            "lon": lon,
            "ceil_m": sky["ceil_m"],
            "sky_cover": sky["sky_cover"],
            "sky_frac": sky["sky_frac"],
            "is_clear_sky": sky["is_clear_sky"],
            "time_s": time_s,
        })
    return out


def build_cloud_obs_rows(
    raw_items: list[dict[str, Any]],
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    max_age_s: float = 2700.0,
) -> list[dict[str, Any]]:
    """Convert METAR/SWOB ceilometer records into standard 10-col echo_obs.csv Ceil / ClrSky rows."""
    ceil_recs = extract_clear_sky_ceilometer_obs(raw_items, bbox, cycle_utc=cycle_utc, max_age_s=max_age_s)
    rows: list[dict[str, Any]] = []
    for c in ceil_recs:
        if c["is_clear_sky"]:
            rows.append({
                "station_id": c["station_id"], "lat": c["lat"], "lon": c["lon"], "z_m": 2.0,
                "type": "ClrSky", "value": 1.0, "error_std": 0.1, "land_mask": 1.0, "time_s": c["time_s"],
            })
        elif c["ceil_m"] is not None:
            rows.append({
                "station_id": c["station_id"], "lat": c["lat"], "lon": c["lon"], "z_m": 2.0,
                "type": "Ceil", "value": float(c["ceil_m"]), "error_std": 150.0,
                "land_mask": 1.0, "time_s": c["time_s"],
            })
    return rows


def parse_glm_fed_grid(
    fed_5m: np.ndarray,
    z_levels_m: np.ndarray,
    *,
    lcl_m: float | np.ndarray = 1500.0,
    cloud_top_m: float | np.ndarray = 11000.0,
    min_fed: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Map 5-min GOES-16/18 GLM Flash-Extent Density (FED) to 2D & 3D proxy convective reflectivity [dBZ].

    HRRR v4 / Fierro et al. (2019) formula:
      Z_GLM(j,i) = clamp(28 + 10*log10(max(0.1, FED_5m)), 28, 52) [dBZ]  for FED_5m >= min_fed
      Z_3D_GLM(k,j,i) = Z_GLM(j,i) * sin(pi * (z_k - z_base) / (z_top - z_base))^0.7
    anchored between z_base = max(LCL, 1500 m) and z_top = min(12000 m, cloud_top_m).
    Cells without lightning or outside (z_base, z_top) are filled with -9999.0.
    """
    fed = np.asarray(fed_5m, dtype=np.float32)
    z1d = np.asarray(z_levels_m, dtype=np.float32).ravel()
    ny, nx = fed.shape
    nz = z1d.size

    active = np.isfinite(fed) & (fed >= float(min_fed))
    z_2d = np.full((ny, nx), -9999.0, dtype=np.float32)
    if np.any(active):
        val = 28.0 + 10.0 * np.log10(np.maximum(0.1, fed[active]))
        z_2d[active] = np.clip(val, 28.0, 52.0).astype(np.float32)

    lcl_arr = np.nan_to_num(np.asarray(lcl_m, dtype=np.float32), nan=1500.0, posinf=1500.0, neginf=1500.0)
    ctop_arr = np.nan_to_num(np.asarray(cloud_top_m, dtype=np.float32), nan=11000.0, posinf=12000.0, neginf=1500.0)
    z_base = np.maximum(np.broadcast_to(lcl_arr, (ny, nx)), 1500.0)
    z_top = np.minimum(12000.0, np.maximum(z_base + 500.0, np.broadcast_to(ctop_arr, (ny, nx))))
    span = np.maximum(500.0, z_top - z_base)

    z_3d = np.full((nz, ny, nx), -9999.0, dtype=np.float32)
    if np.any(active):
        for k in range(nz):
            zk = float(z1d[k])
            in_col = active & (zk > z_base) & (zk < z_top)
            if np.any(in_col):
                frac = (zk - z_base[in_col]) / span[in_col]
                prof = np.power(np.sin(np.pi * frac), 0.7).astype(np.float32)
                z_3d[k, in_col] = z_2d[in_col] * prof
    return z_2d, z_3d


def merge_glm_proxy_into_radar_3d(
    radar_dbz_3d: np.ndarray,
    z_glm_3d: np.ndarray,
    *,
    z_levels_m: np.ndarray | None = None,
    temp_k_3d: np.ndarray | None = None,
    lat_2d: np.ndarray | None = None,
    lon_2d: np.ndarray | None = None,
    stride: int = 4,
    time_s: float = 0.0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Merge GOES GLM 3D proxy dBZ into radar 3D dBZ without double-counting covered radar volumes.

    - Strictly fills radar-gap cells (`radar_dbz <= -900` or non-finite) where `z_glm_3d > 0`.
    - When `temp_k_3d` is supplied, also applies an early-CI `max()` floor strictly in the
      `-25..-10 C` (`248.15..263.15 K`) mixed-phase charging zone.
    - Emits thinned (`stride x stride`) radar-gap `RadarDBZ` pseudo-obs (`sigma = 7.5 dBZ`) when
      `lat_2d`, `lon_2d`, and `z_levels_m` are provided.
    """
    rad = np.asarray(radar_dbz_3d, dtype=np.float32)
    glm = np.asarray(z_glm_3d, dtype=np.float32)
    if rad.shape != glm.shape:
        raise ValueError(f"Shape mismatch: radar {rad.shape} vs GLM {glm.shape}")

    merged = rad.copy()
    no_cov = (~np.isfinite(rad)) | (rad <= -900.0)
    glm_valid = np.isfinite(glm) & (glm > 0.0)
    gap_fill = no_cov & glm_valid
    merged[gap_fill] = glm[gap_fill]

    if temp_k_3d is not None:
        tk = np.asarray(temp_k_3d, dtype=np.float32)
        if tk.shape == rad.shape:
            chg_zone = (~no_cov) & glm_valid & np.isfinite(tk) & (tk >= 248.15) & (tk <= 263.15)
            merged[chg_zone] = np.maximum(merged[chg_zone], glm[chg_zone])

    pseudo_obs: list[dict[str, Any]] = []
    if lat_2d is not None and lon_2d is not None and z_levels_m is not None and np.any(gap_fill):
        nz, ny, nx = rad.shape
        z1d = np.asarray(z_levels_m, dtype=np.float64).ravel()
        lat = np.asarray(lat_2d, dtype=np.float64)
        lon = np.asarray(lon_2d, dtype=np.float64)
        st = max(1, int(stride))
        for k in range(nz):
            zk = float(z1d[k])
            for j in range(0, ny, st):
                for i in range(0, nx, st):
                    if gap_fill[k, j, i] and glm[k, j, i] >= 28.0:
                        pseudo_obs.append({
                            "station_id": f"GLM_{j:03d}_{i:03d}",
                            "lat": float(lat[j, i]),
                            "lon": float(lon[j, i]),
                            "z_m": zk,
                            "type": "RadarDBZ",
                            "value": float(glm[k, j, i]),
                            "error_std": 7.5,
                            "land_mask": 1.0,
                            "time_s": float(time_s),
                            "source": "GLM",
                        })
    return merged, pseudo_obs


def _pressure_hpa_to_msl_m(p_hpa: float) -> float:
    """Convert pressure [hPa] to standard-atmosphere altitude [m MSL] (ICAO troposphere + stratosphere)."""
    p = max(10.0, min(1080.0, float(p_hpa)))
    if p >= 226.3206:
        return 44330.77 * (1.0 - (p / 1013.25) ** 0.1902632)
    return 11000.0 + 6341.62 * math.log(226.3206 / p)


def _msl_m_to_pressure_hpa(z_m: float) -> float:
    """Exact analytical inverse of _pressure_hpa_to_msl_m: altitude [m MSL] -> ICAO pressure [hPa]."""
    z = max(-500.0, min(32000.0, float(z_m)))
    if z <= 11000.0:
        return 1013.25 * (max(0.05, 1.0 - z / 44330.77) ** (1.0 / 0.1902632))
    return 226.3206 * math.exp(-(z - 11000.0) / 6341.62)


# Curated CONUS WSR-88D NEXRAD sites for 24/7 clear-air Level-III VAD wind profiles (site, lat, lon, elev_m)
_NEXRAD_VAD_STATIONS: tuple[tuple[str, float, float, float], ...] = (
    ("KTLX", 35.333, -97.278, 370.0), ("KFWS", 32.573, -97.303, 208.0), ("KAMA", 35.233, -101.709, 1093.0),
    ("KLBB", 33.654, -101.814, 993.0), ("KMAF", 31.943, -102.189, 874.0), ("KVNX", 36.741, -98.128, 369.0),
    ("KICT", 37.655, -97.443, 407.0), ("KDDC", 37.761, -99.969, 790.0), ("KGLD", 39.367, -101.700, 1113.0),
    ("KTWX", 38.997, -96.232, 417.0), ("KEAX", 38.810, -94.264, 303.0), ("KSGF", 37.235, -93.400, 390.0),
    ("KINX", 36.175, -95.564, 203.0), ("KSRX", 35.290, -94.362, 195.0), ("KLZK", 34.836, -92.262, 173.0),
    ("KSHV", 32.451, -93.841, 83.0),  ("KFDR", 34.362, -98.976, 386.0), ("KDYX", 32.538, -99.254, 463.0),
    ("KGRK", 30.722, -97.383, 164.0), ("KEWX", 29.704, -98.029, 193.0), ("KHGX", 29.472, -95.079, 5.0),
    ("KCRP", 27.784, -97.511, 14.0),  ("KDFX", 29.273, -100.280, 345.0), ("KSJT", 31.371, -100.492, 576.0),
    ("KLCH", 30.125, -93.216, 4.0),   ("KPOE", 31.156, -92.976, 124.0), ("KLIX", 30.337, -89.825, 7.0),
    ("KDGX", 32.280, -89.984, 149.0), ("KNQA", 35.345, -89.873, 86.0),  ("KPAH", 37.068, -88.772, 119.0),
    ("KLSX", 38.699, -90.683, 185.0), ("KILX", 40.151, -89.337, 177.0), ("KDVN", 41.612, -90.581, 230.0),
    ("KDMX", 41.731, -93.723, 299.0), ("KOAX", 41.320, -96.367, 350.0), ("KUEX", 40.321, -98.442, 602.0),
    ("KLNX", 41.958, -100.576, 905.0), ("KFSD", 43.588, -96.729, 436.0), ("KABR", 45.456, -98.413, 397.0),
    ("KBIS", 46.771, -100.760, 505.0), ("KUDX", 44.125, -102.830, 919.0), ("KMPX", 44.849, -93.565, 288.0),
    ("KDLH", 46.837, -92.210, 435.0), ("KARX", 43.823, -91.191, 389.0), ("KMKX", 42.968, -88.551, 292.0),
    ("KGRB", 44.499, -88.111, 208.0), ("KMQT", 46.531, -87.548, 430.0), ("KLOT", 41.604, -88.085, 202.0),
    ("KGRR", 42.894, -85.545, 237.0), ("KAPX", 44.907, -84.720, 446.0), ("KDTX", 42.700, -83.472, 327.0),
    ("KIWX", 41.359, -85.700, 292.0), ("KIND", 39.708, -86.280, 241.0), ("KILN", 39.420, -83.822, 322.0),
    ("KCLE", 41.413, -81.860, 233.0), ("KPBZ", 40.532, -80.218, 361.0), ("KBUF", 42.949, -78.737, 211.0),
    ("KTYX", 43.756, -75.680, 562.0), ("KBGM", 42.200, -75.985, 490.0), ("KENX", 42.587, -74.064, 557.0),
    ("KBOX", 41.956, -71.137, 36.0),  ("KGYX", 43.891, -70.257, 125.0), ("KOKX", 40.866, -72.864, 26.0),
    ("KDIX", 39.947, -74.411, 45.0),  ("KLWX", 38.975, -77.478, 83.0),  ("KFCX", 37.024, -80.274, 874.0),
    ("KRAX", 35.665, -78.490, 106.0), ("KGSP", 34.883, -82.220, 287.0), ("KFFC", 33.364, -84.566, 262.0),
    ("KBMX", 33.172, -86.770, 197.0), ("KOHX", 36.247, -86.563, 177.0), ("KLVX", 37.975, -85.944, 219.0),
    ("KTLH", 30.398, -84.329, 19.0),  ("KJAX", 30.485, -81.702, 10.0),  ("KTBW", 27.706, -82.402, 12.0),
    ("KAMX", 25.611, -80.413, 4.0),   ("KFTG", 39.787, -104.546, 1675.0), ("KPUX", 38.460, -104.181, 1600.0),
    ("KABX", 35.150, -106.824, 1789.0), ("KEPZ", 31.873, -106.698, 1251.0), ("KMTX", 41.263, -112.448, 1969.0),
    ("KCBX", 43.491, -116.236, 933.0),  ("KOTX", 47.680, -117.627, 727.0),  ("KATX", 48.195, -122.496, 151.0),
    ("KRTX", 45.715, -122.965, 479.0),  ("KMUX", 37.155, -121.898, 1057.0), ("KVTX", 34.412, -119.179, 831.0),
    ("KNKX", 32.919, -117.042, 291.0),  ("KIWA", 33.289, -111.670, 412.0),  ("KESX", 35.701, -114.892, 1484.0),
    # Full Intermountain West, Rockies, Interior CA, Northern Plains, Coastal SE/NE & Alaska WSR-88D sites
    ("KSFX", 43.106, -112.686, 1364.0), ("KMSX", 47.041, -113.986, 2394.0), ("KTFX", 47.460, -111.385, 1132.0),
    ("KBLX", 45.854, -108.607, 1097.0), ("KGGW", 48.206, -106.625, 694.0),  ("KRIW", 43.066, -108.477, 1697.0),
    ("KCYS", 41.152, -104.806, 1868.0), ("KLRX", 40.740, -116.803, 2056.0), ("KRGX", 39.754, -119.462, 2530.0),
    ("KICX", 37.591, -112.862, 3231.0), ("KGJX", 39.062, -108.214, 3045.0), ("KMAX", 42.081, -122.717, 2290.0),
    ("KPDT", 45.691, -118.853, 462.0),  ("KLGX", 47.117, -124.107, 76.0),   ("KBHX", 40.499, -124.292, 732.0),
    ("KBBX", 39.496, -121.632, 53.0),   ("KDAX", 38.501, -121.678, 9.0),    ("KHNX", 36.314, -119.632, 74.0),
    ("KVBX", 34.838, -120.398, 376.0),  ("KEYX", 35.098, -117.561, 840.0),  ("KSOX", 33.818, -117.636, 923.0),
    ("KYUX", 32.495, -114.657, 53.0),   ("KEMX", 31.894, -110.630, 1586.0), ("KFSX", 34.574, -111.198, 2261.0),
    ("KHDX", 33.077, -106.120, 1287.0), ("KFDX", 34.634, -103.619, 1417.0), ("KMBX", 48.393, -100.865, 455.0),
    ("KMVX", 47.528, -97.325, 300.0),   ("KCBW", 46.039, -67.806, 227.0),   ("KCXX", 44.511, -73.166, 97.0),
    ("KCCX", 40.923, -78.004, 733.0),   ("KDOX", 38.826, -75.440, 15.0),    ("KAKQ", 36.984, -77.007, 34.0),
    ("KMHX", 34.776, -76.876, 9.0),     ("KLTX", 33.989, -78.429, 20.0),    ("KCLX", 32.655, -81.042, 30.0),
    ("KCAE", 33.949, -81.119, 70.0),    ("KJGX", 32.675, -83.351, 159.0),   ("KVAX", 30.890, -83.002, 55.0),
    ("KEOX", 31.460, -85.459, 132.0),   ("KMOB", 30.679, -88.240, 63.0),    ("KMXX", 32.537, -85.790, 122.0),
    ("KHTX", 34.931, -86.084, 536.0),   ("KMRX", 36.169, -83.402, 408.0),   ("KRLX", 38.311, -81.723, 329.0),
    ("KJKL", 37.591, -83.313, 416.0),   ("KHPX", 36.737, -87.285, 176.0),   ("KGWX", 33.897, -88.329, 145.0),
    ("KMLB", 28.113, -80.654, 11.0),    ("KBYX", 24.597, -81.703, 2.0),     ("KEVX", 30.564, -85.922, 43.0),
    ("KBRO", 25.916, -97.419, 7.0),     ("PAHG", 60.726, -151.351, 74.0),   ("PAPD", 65.035, -147.501, 789.0),
    ("PAKC", 58.679, -156.629, 19.0),   ("PAIH", 59.461, -146.303, 20.0),   ("PACG", 56.853, -135.529, 63.0),
)


def parse_nexrad_vad_profile(
    site_id: str,
    lat: float,
    lon: float,
    levels: list[dict[str, Any]],
    *,
    cycle_utc: datetime | None = None,
    max_rms_ms: float = 6.0,
    min_alt_m: float = 500.0,
    max_alt_m: float = 12000.0,
    max_age_s: float = 2700.0,
) -> list[dict[str, Any]]:
    """Parse NEXRAD Level-III VAD wind profile levels into ECHO U3D/V3D rows with RMS QC & signed time_s.

    Each level dict may provide:
      - `alt_m` (or `alt_ft` / `alt_kft`): altitude [m MSL]
      - `wdir_deg` (or `drct`): meteorological wind direction [deg]
      - `wspd_ms` (or `wspd_kt` / `sknt`): wind speed
      - `rms_ms` (or `rms_kt` / `rms`): VAD RMS fit residual (levels > max_rms_ms rejected)
      - `time_s` or `valid_utc` / `valid`: observation timestamp for signed 4D offset
    """
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None
    sid = f"VAD_{site_id.upper()}" if not site_id.upper().startswith("VAD_") else site_id.upper()
    rows: list[dict[str, Any]] = []
    for lv in levels:
        try:
            if lv.get("alt_m") is not None:
                z_m = float(lv["alt_m"])
            elif lv.get("alt_ft") is not None:
                z_m = float(lv["alt_ft"]) * 0.3048
            elif lv.get("alt_kft") is not None:
                z_m = float(lv["alt_kft"]) * 304.8
            else:
                continue
        except (TypeError, ValueError):
            continue
        if not (min_alt_m <= z_m <= max_alt_m):
            continue

        rms_ms = 2.0
        try:
            if lv.get("rms_ms") is not None:
                rms_ms = float(lv["rms_ms"])
            elif lv.get("rms_kt") is not None:
                rms_ms = float(lv["rms_kt"]) * 0.514444
            elif lv.get("rms") is not None:
                rms_ms = float(lv["rms"]) * 0.514444
        except (TypeError, ValueError):
            continue
        if not (0.0 <= rms_ms <= max_rms_ms):
            continue

        try:
            wdir_raw = lv.get("wdir_deg") if lv.get("wdir_deg") is not None else lv.get("drct")
            if wdir_raw is None:
                continue
            wdir = float(wdir_raw)
            if lv.get("wspd_ms") is not None:
                spd = float(lv["wspd_ms"])
            elif lv.get("wspd_kt") is not None:
                spd = float(lv["wspd_kt"]) * 0.514444
            elif lv.get("sknt") is not None:
                spd = float(lv["sknt"]) * 0.514444
            else:
                continue
        except (TypeError, ValueError):
            continue
        if not (0.0 <= spd <= 120.0 and 0.0 <= wdir <= 360.0):
            continue

        time_s = float(lv.get("time_s", 0.0))
        ts_raw = lv.get("valid_utc") or lv.get("valid")
        if target_utc is not None and ts_raw is not None:
            odt = _parse_iso_utc(str(ts_raw))
            if odt is not None:
                time_s = (odt - target_utc).total_seconds()
        if abs(time_s) > max_age_s:
            continue

        rad = math.radians(wdir)
        err_uv = max(1.6, min(4.0, 0.5 * rms_ms + 1.0))
        rows.append({
            "station_id": sid, "lat": float(lat), "lon": float(lon), "z_m": z_m,
            "type": "U3D", "value": -spd * math.sin(rad), "error_std": err_uv,
            "land_mask": 1.0, "time_s": time_s, "source": "VAD",
        })
        rows.append({
            "station_id": sid, "lat": float(lat), "lon": float(lon), "z_m": z_m,
            "type": "V3D", "value": -spd * math.cos(rad), "error_std": err_uv,
            "land_mask": 1.0, "time_s": time_s, "source": "VAD",
        })
    return rows


def _select_closest_vad_levels(
    data: list[dict[str, Any]],
    target_utc: datetime,
) -> list[dict[str, Any]]:
    """Select the VAD profile timestamp group closest to target_utc, skipping unparseable timestamps."""
    by_ts: dict[str, list[dict[str, Any]]] = {}
    for rec in data:
        if not isinstance(rec, dict):
            continue
        vk = str(rec.get("valid") or rec.get("valid_utc") or "").strip()
        by_ts.setdefault(vk, []).append(rec)
    best_lvls: list[dict[str, Any]] = []
    best_dt = float("inf")
    for vk, lvls in by_ts.items():
        odt = _parse_iso_utc(vk)
        if odt is None:
            continue
        dt_abs = abs((odt - target_utc).total_seconds())
        if dt_abs < best_dt:
            best_dt = dt_abs
            best_lvls = lvls
    return best_lvls


def parse_nws_level3_vwp_bytes(
    raw: bytes,
    *,
    fallback_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Parse NWS NEXRAD Level-III VWP (product 48 / NVW) tabular ASCII VAD block into level dicts."""
    if not raw:
        return []
    blob = raw
    if b"VAD Algorithm Output" not in blob:
        import zlib
        zidx = blob.find(b"\x78\x9c")
        if zidx >= 0:
            try:
                blob = zlib.decompress(blob[zidx:])
            except Exception:
                return []
    txt = blob.decode("latin-1", errors="ignore")
    pos = txt.find("VAD Algorithm Output")
    if pos < 0:
        return []
    # Level-III alphanumeric block ends before ADAPTABLE PARAMETERS
    end = txt.find("ADAPTABLE PARAMETERS", pos)
    section = txt[pos:end] if end > pos else txt[pos:pos + 8192]

    valid_iso: str | None = None
    m_ts = re.search(r"VAD Algorithm Output\s+(\d{2})/(\d{2})/(\d{2})\s+(\d{2}):(\d{2})", section)
    if m_ts:
        mm, dd, yy, hh, mi = (int(m_ts.group(i)) for i in range(1, 6))
        try:
            valid_iso = datetime(2000 + yy, mm, dd, hh, mi, tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            valid_iso = None
    if valid_iso is None and fallback_utc is not None:
        valid_iso = fallback_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Match rows: ALT(100ft) U(m/s) V(m/s) W(cm/s|NA) DIR(deg) SPD(kts) RMS(kts) ...
    row_re = re.compile(
        r"\b(\d{3})\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+(?:NA|[+-]?\d+(?:\.\d+)?)\s+"
        r"(\d{3})\s+(\d{2,3})\s+(\d+(?:\.\d+)?)"
    )
    levels: list[dict[str, Any]] = []
    seen_alt: set[int] = set()
    for m in row_re.finditer(section):
        alt_100ft = int(m.group(1))
        if alt_100ft <= 0 or alt_100ft > 600 or alt_100ft in seen_alt:
            continue
        seen_alt.add(alt_100ft)
        levels.append({
            "alt_ft": float(alt_100ft) * 100.0,
            "wdir_deg": float(m.group(4)),
            "wspd_kt": float(m.group(5)),
            "rms_kt": float(m.group(6)),
            "valid_utc": valid_iso,
        })
    return levels


def _parse_s3_nvw_key_utc(key: str) -> datetime | None:
    """Parse `{SITE}_NVW_YYYY_MM_DD_HH_MM_SS` S3 object key timestamp into UTC datetime."""
    m = re.search(r"_NVW_(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})$", key.strip())
    if not m:
        return None
    try:
        return datetime(*(int(m.group(i)) for i in range(1, 7)), tzinfo=timezone.utc)
    except ValueError:
        return None


def fetch_nexrad_vad_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    *,
    max_rms_ms: float = 6.0,
    window_min: int = 45,
    timeout: int = 10,
    max_sites: int = 160,
) -> list[dict[str, Any]]:
    """Fetch 24/7 NWS NEXRAD Level-III VWP (NVW / product 48) wind profiles inside bbox.

    Uses public unsigned AWS S3 (`unidata-nexrad-level3`) for both historical and live cycles,
    with real-time fallback to NWS TGFTP (`DS.48vwp`), parsing the built-in NWS WSR-88D RPG
    `VAD Algorithm Output` tabular ASCII block. Non-fatal when offline.
    """
    lat_min, lon_min, lat_max, lon_max = bbox
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else datetime.now(timezone.utc)
    sites = [s for s in _NEXRAD_VAD_STATIONS if (lat_min <= s[1] <= lat_max and lon_min <= s[2] <= lon_max)]
    if not sites:
        return []
    if len(sites) > max_sites:
        step = len(sites) / float(max_sites)
        sites = [sites[int(k * step)] for k in range(max_sites)]

    t0 = target_utc - timedelta(minutes=window_min)
    t1 = target_utc + timedelta(minutes=15)
    hour_prefixes: list[str] = []
    cur_h = t0.replace(minute=0, second=0, microsecond=0)
    end_h = t1.replace(minute=0, second=0, microsecond=0)
    while cur_h <= end_h:
        hour_prefixes.append(cur_h.strftime("%Y_%m_%d_%H"))
        cur_h += timedelta(hours=1)
    is_near_realtime = abs((datetime.now(timezone.utc) - target_utc).total_seconds()) <= 5400.0

    def _fetch_site(item: tuple[str, float, float, float]) -> list[dict[str, Any]]:
        sid, slat, slon, _ = item
        site3 = sid[1:] if len(sid) == 4 and sid[0] in ("K", "P") else sid
        best_key: str | None = None
        best_dt = float("inf")
        best_ts: datetime | None = None
        for hp in hour_prefixes:
            try:
                r = _http_get(
                    f"{NEXRAD_L3_S3_URL}/",
                    params={"list-type": "2", "prefix": f"{site3}_NVW_{hp}"},
                    timeout=timeout,
                )
                if r.status_code != 200 or not r.text:
                    continue
                for k in re.findall(r"<Key>([^<]+)</Key>", r.text):
                    kts = _parse_s3_nvw_key_utc(k)
                    if kts is None or kts < t0 or kts > t1:
                        continue
                    dt_abs = abs((kts - target_utc).total_seconds())
                    if dt_abs < best_dt:
                        best_dt = dt_abs
                        best_key = k
                        best_ts = kts
            except Exception:
                continue

        raw_bytes: bytes | None = None
        if best_key is not None:
            try:
                r = _http_get(f"{NEXRAD_L3_S3_URL}/{best_key}", timeout=timeout)
                if r.status_code == 200 and r.content:
                    raw_bytes = r.content
            except Exception:
                raw_bytes = None
        if raw_bytes is None and is_near_realtime:
            try:
                r = _http_get(f"{NWS_TGFTP_VWP_URL}/SI.{sid.lower()}/sn.last", timeout=timeout)
                if r.status_code == 200 and r.content:
                    raw_bytes = r.content
            except Exception:
                raw_bytes = None
        if not raw_bytes:
            return []
        lvls = parse_nws_level3_vwp_bytes(raw_bytes, fallback_utc=best_ts)
        if not lvls:
            return []
        return parse_nexrad_vad_profile(
            sid, slat, slon, lvls,
            cycle_utc=target_utc, max_rms_ms=max_rms_ms, max_age_s=float(window_min) * 60.0,
        )

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(16, len(sites))) as ex:
        for batch in ex.map(_fetch_site, sites):
            rows.extend(batch)
    return rows


def mask_vad_inside_gridded_radar(
    obs_rows: list[dict[str, Any]],
    gridded_radar_nc: str | Path,
    *,
    min_support: float = 1.0,
    pad_deg: float = 0.05,
    dataset_cls: Any = None,
) -> tuple[list[dict[str, Any]], int]:
    """Exclude NEXRAD VAD wind obs inside valid 4D multi-radar coverage to prevent double-counting.

    Inspects `gridded_radar_nc` (`lat`, `lon`, optional `z`, and `support_class` or `u`/`v`).
    Only rows tagged as VAD (`station_id.startswith("VAD_")` or `source == "VAD"`) falling within
    `pad_deg` of a valid multi-radar wind column/level (`support_class >= min_support`) are dropped.
    All non-VAD obs and clear-air VAD obs outside valid 4D radar coverage are preserved untouched.
    Returns `(filtered_rows, n_excluded)`.
    """
    ds_opener = dataset_cls if dataset_cls is not None else _NC4Dataset
    if ds_opener is None or not obs_rows:
        return list(obs_rows), 0
    nc_p = Path(gridded_radar_nc)
    if dataset_cls is None and not nc_p.exists():
        return list(obs_rows), 0

    def _mat(var: Any) -> np.ndarray:
        raw = var[:]
        return np.asarray(raw.filled(-9999.0) if np.ma.isMaskedArray(raw) else raw, dtype=np.float64)

    with ds_opener(str(nc_p), "r") as ds:
        vs = ds.variables
        if "lat" not in vs or "lon" not in vs:
            return list(obs_rows), 0
        lat = _mat(vs["lat"])
        lon = _mat(vs["lon"])
        if lat.ndim == 1 and lon.ndim == 1:
            lon, lat = np.meshgrid(lon, lat)
        z_1d = _mat(vs["z"]).ravel() if "z" in vs else None

        valid_3d: np.ndarray | None = None
        if "support_class" in vs:
            sup = _mat(vs["support_class"])
            while sup.ndim > 3:
                sup = sup[-1]
            valid_3d = np.isfinite(sup) & (sup >= float(min_support))
        elif "u" in vs and "v" in vs:
            u = _mat(vs["u"])
            v = _mat(vs["v"])
            while u.ndim > 3:
                u = u[-1]
            while v.ndim > 3:
                v = v[-1]
            valid_3d = np.isfinite(u) & np.isfinite(v) & (u > -9000.0) & (v > -9000.0)
        if valid_3d is None or not np.any(valid_3d):
            return list(obs_rows), 0

        valid_col = np.any(valid_3d, axis=0) if valid_3d.ndim == 3 else valid_3d
        # Auto-expand pad to cover at least 0.75 * cell diagonal so stations between grid centers are never missed
        cell_step = 0.0
        if lat.ndim == 2 and lat.shape[0] >= 2 and lat.shape[1] >= 2:
            dlat = float(np.nanmedian(np.abs(np.diff(lat, axis=0))))
            dlon = float(np.nanmedian(np.abs(np.diff(lon, axis=1))))
            cell_step = math.hypot(dlat, dlon)
        eff_pad = max(float(pad_deg), 0.75 * cell_step)
        lat_min = float(np.nanmin(lat)) - eff_pad
        lat_max = float(np.nanmax(lat)) + eff_pad
        lon_min = float(np.nanmin(lon)) - eff_pad
        lon_max = float(np.nanmax(lon)) + eff_pad
        pad2 = eff_pad * eff_pad

    kept: list[dict[str, Any]] = []
    n_excluded = 0
    for r in obs_rows:
        is_vad = str(r.get("station_id", "")).upper().startswith("VAD_") or str(r.get("source", "")).upper() == "VAD"
        if not is_vad:
            kept.append(r)
            continue
        rlat = float(r["lat"])
        rlon = float(r["lon"])
        if not (lat_min <= rlat <= lat_max and lon_min <= rlon <= lon_max):
            kept.append(r)
            continue
        d2 = (lat - rlat) ** 2 + (lon - rlon) ** 2
        flat_idx = int(np.argmin(d2))
        if float(d2.ravel()[flat_idx]) > pad2:
            kept.append(r)
            continue
        jj, ii = np.unravel_index(flat_idx, lat.shape)
        if valid_3d.ndim == 3 and z_1d is not None and z_1d.size == valid_3d.shape[0]:
            rz = float(r.get("z_m", 0.0))
            kz = int(np.argmin(np.abs(z_1d - rz)))
            in_z = abs(float(z_1d[kz]) - rz) <= 1500.0 and bool(valid_3d[kz, jj, ii])
        else:
            in_z = bool(valid_col[jj, ii])
        if in_z:
            n_excluded += 1
        else:
            kept.append(r)
    return kept, n_excluded


def parse_acars_soundings(
    records: list[dict[str, Any]],
    bbox: tuple[float, float, float, float],
    *,
    cycle_utc: datetime | None = None,
    max_age_s: float = 2700.0,
    min_dz_m: float = 150.0,
) -> list[dict[str, Any]]:
    """Parse ACARS ascent/descent aircraft soundings into thinned U3D/V3D/T3D/Qv3D obs with signed time_s."""
    lat_min, lon_min, lat_max, lon_max = bbox
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None
    rows: list[dict[str, Any]] = []
    last_z_by_flight: dict[str, list[float]] = {}

    for idx, rec in enumerate(records):
        try:
            lat = float(rec["lat"])
            lon = float(rec["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue

        z_m: float | None = None
        p_hpa: float | None = None
        try:
            if rec.get("p_hpa") is not None:
                p_hpa = float(rec["p_hpa"])
            if rec.get("alt_m") is not None:
                z_m = float(rec["alt_m"])
            elif rec.get("fl_ft") is not None:
                z_m = float(rec["fl_ft"]) * 0.3048
            elif p_hpa is not None and 100.0 <= p_hpa <= 1050.0:
                z_m = _pressure_hpa_to_msl_m(p_hpa)
        except (TypeError, ValueError):
            continue
        if z_m is None or not (100.0 <= z_m <= 15000.0):
            continue

        time_s = float(rec.get("time_s", 0.0))
        ts_raw = rec.get("obs_time") or rec.get("valid_utc")
        if target_utc is not None and ts_raw is not None:
            odt = (
                datetime.fromtimestamp(float(ts_raw), tz=timezone.utc)
                if isinstance(ts_raw, (int, float))
                else _parse_iso_utc(str(ts_raw))
            )
            if odt is not None:
                time_s = (odt - target_utc).total_seconds()
        if abs(time_s) > max_age_s:
            continue

        fid = str(rec.get("flight_id") or rec.get("airport") or f"ACARS_{idx:04d}").strip()
        sid = fid if fid.upper().startswith("ACARS_") else f"ACARS_{fid}"
        prev_zs = last_z_by_flight.setdefault(sid, [])
        if any(abs(z_m - pz) < min_dz_m for pz in prev_zs):
            continue
        prev_zs.append(z_m)

        t_k: float | None = None
        if rec.get("temp_c") is not None:
            try:
                tk = float(rec["temp_c"]) + 273.15
                if 185.0 <= tk <= 330.0:
                    t_k = tk
                    rows.append({
                        "station_id": sid, "lat": lat, "lon": lon, "z_m": z_m,
                        "type": "T3D", "value": tk, "error_std": 0.85, "land_mask": 1.0, "time_s": time_s,
                    })
            except (TypeError, ValueError):
                pass

        p_pa = (
            (p_hpa * 100.0)
            if (p_hpa is not None and 10.0 <= p_hpa <= 1080.0)
            else (_msl_m_to_pressure_hpa(z_m) * 100.0)
        )
        qv: float | None = None
        try:
            if rec.get("qv") is not None:
                qv = float(rec["qv"])
            elif rec.get("dewp_c") is not None:
                qv = dewpoint_to_qv(float(rec["dewp_c"]), p_pa)
            elif rec.get("rh_pct") is not None and t_k is not None:
                rh = max(0.0, min(100.0, float(rec["rh_pct"]))) * 0.01
                tc = t_k - 273.15
                es = 611.2 * math.exp(17.67 * tc / (tc + 243.5))
                e_v = rh * es
                qv = max(0.0, 0.62199 * e_v / max(1000.0, p_pa - e_v))
        except (TypeError, ValueError):
            qv = None
        if qv is not None and 0.0 <= qv <= 0.035:
            rows.append({
                "station_id": sid, "lat": lat, "lon": lon, "z_m": z_m,
                "type": "Qv3D", "value": qv, "error_std": 0.0007, "land_mask": 1.0, "time_s": time_s,
            })

        if rec.get("wdir_deg") is not None and (rec.get("wspd_ms") is not None or rec.get("wspd_kt") is not None):
            try:
                spd = float(rec["wspd_ms"]) if rec.get("wspd_ms") is not None else float(rec["wspd_kt"]) * 0.514444
                wdir = float(rec["wdir_deg"])
                if 0.0 <= spd <= 120.0 and 0.0 <= wdir <= 360.0:
                    rad = math.radians(wdir)
                    rows.append({
                        "station_id": sid, "lat": lat, "lon": lon, "z_m": z_m,
                        "type": "U3D", "value": -spd * math.sin(rad), "error_std": 1.6, "land_mask": 1.0, "time_s": time_s,
                    })
                    rows.append({
                        "station_id": sid, "lat": lat, "lon": lon, "z_m": z_m,
                        "type": "V3D", "value": -spd * math.cos(rad), "error_std": 1.6, "land_mask": 1.0, "time_s": time_s,
                    })
            except (TypeError, ValueError):
                pass
    return rows


def fetch_acars_soundings(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    *,
    window_min: int = 45,
    timeout: int = 15,
) -> list[dict[str, Any]]:
    """Fetch ascent/descent ACARS aircraft soundings inside bbox (non-fatal offline)."""
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else datetime.now(timezone.utc)
    lat_min, lon_min, lat_max, lon_max = bbox
    try:
        r = _http_get(
            ACARS_API_URL,
            params={
                "bbox": f"{lat_min:.2f},{lon_min:.2f},{lat_max:.2f},{lon_max:.2f}",
                "date": target_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "window_min": str(window_min),
            },
            timeout=timeout,
        )
        if r.status_code != 200 or not r.text.strip():
            return []
        payload = r.json()
        recs = payload.get("profiles") if isinstance(payload, dict) else payload
        if not isinstance(recs, list):
            return []
        return parse_acars_soundings(recs, bbox, cycle_utc=target_utc, max_age_s=float(window_min) * 60.0)
    except Exception:
        return []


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
                    found = find_closest_goes_s3_object(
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
                found = find_closest_goes_s3_object(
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
# Wave 2.2: High-Density Mesonets (OK/NY/WTX/Synoptic/RWIS) + Exposure QC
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
            # P10-PREP1: Oklahoma Mesonet current.csv WSPD is in mph (not m/s)!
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
                    found = find_closest_goes_s3_object(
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


def _is_surface_holdout_eligible(station_id: str) -> bool:
    """P14-DA1: Holdouts apply strictly to surface stations, never sparse RAOB/VAD/GPSRO/ATMS/ABI/ACARS."""
    return station_id.startswith(_SURFACE_HOLDOUT_PREFIXES)


def _deterministic_holdout(station_id: str, holdout_frac: float, seed: int) -> bool:
    """P14-DA1: Deterministic per-(station_id, seed) hash so blind holdouts stay invariant across DA legs."""
    frac = max(0.0, min(0.5, float(holdout_frac)))
    if frac <= 0.0 or not _is_surface_holdout_eligible(station_id):
        return False
    digest = hashlib.blake2b(f"{int(seed)}:{station_id}".encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest, "big") % 10000
    return bucket < int(round(frac * 10000.0))


def write_obs_csv(
    path: str | Path,
    rows: list[dict[str, Any]],
    holdout_frac: float = 0.20,
    seed: int = 42,
) -> tuple[int, int]:
    """Write 12-column ECHO echo_obs.csv matching src/io/real_case_io.cpp::load_obs_csv.

    Columns: station_id,lat,lon,z_m,type,value,error_std,land_mask,holdout,time_s,quality,aux_param
      - quality   (col 10): AMV QI [0..100] / mesonet exposure score [0..100] (default 100.0)
      - aux_param (col 11): GOES ABI satellite zenith angle [deg] / AMV sigma_z [m] (default 0.0)
    """
    holdout_set = {
        r["station_id"]
        for r in rows
        if _deterministic_holdout(str(r["station_id"]), holdout_frac, seed)
    }

    n_assim = 0
    n_hold_rows = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "station_id", "lat", "lon", "z_m", "type", "value", "error_std",
            "land_mask", "holdout", "time_s", "quality", "aux_param",
        ])
        for r in rows:
            is_hold = 1 if r["station_id"] in holdout_set else 0
            if is_hold:
                n_hold_rows += 1
            else:
                n_assim += 1
            qual_raw = r.get("quality", r.get("qi", 100.0))
            aux_raw = r.get("aux_param", r.get("sat_zenith_deg", 0.0))
            qual_v = float(qual_raw) if qual_raw is not None else 100.0
            aux_v = float(aux_raw) if aux_raw is not None else 0.0
            w.writerow([
                r["station_id"],
                f"{r['lat']:.5f}",
                f"{r['lon']:.5f}",
                f"{r['z_m']:.2f}",
                r["type"],
                f"{r['value']:.6g}",
                f"{r['error_std']:.5g}",
                f"{r['land_mask']:.2f}",
                is_hold,
                f"{float(r.get('time_s', 0.0)):.2f}",
                f"{qual_v:.5g}",
                f"{aux_v:.5g}",
            ])
    return n_assim, n_hold_rows


# =============================================================================
# NOAA Public MADIS NetCDF Fetcher (Live + Archive — zero auth, HRRR-grade obs)
# Supports: metar, hfmetar (5-min ASOS), maritime (buoys/ships), mesonet
# (MesoWest/Synoptic/RAWS/DOT/HADS, CWOP excluded), acars (hourly 3D aircraft),
# and raob (full North American radiosondes).
# =============================================================================
MADIS_PUBLIC_BASE = "https://madis-data.ncep.noaa.gov/madisPublic1/data"
_MADIS_REL_PATHS: dict[str, str] = {
    "metar":    "point/metar/netcdf",
    "maritime": "point/maritime/netcdf",
    "acars":    "point/acars/netcdf",
    "raob":     "point/raob/netcdf",
    "mesonet":  "LDAD/mesonet/netCDF",
    "hfmetar":  "LDAD/hfmetar/netCDF",
    "gpsmet":   "LDAD/gpsmet/netCDF",
}
_MADIS_GOOD_DD = {"V", "S"}
_MADIS_EXCLUDED_MESONET_PROVIDERS = ("APRSWXNET", "CWOP")
_MADIS_BACKYARD_BLOCKLIST = ("APRSWXNET", "CWOP", "PWS", "WUNDERGROUND", "AMBIENT")

# WMO-grade research / state / federal mesonet providers eligible for Q2m and 10 m wind
# assimilation at finer thinning (verified against live NOAA MADIS LDAD/mesonet namePST).
_MADIS_WMO_MESONET_PROVIDERS: tuple[str, ...] = (
    "OK-MESO",
    "OKMESO",
    "NYSM",
    "NYS-MESO",
    "NYSMESO",
    "WT-MESO",
    "WTXM",
    "WTXMESO",
    "USCRN",
    "CRN2",
    "KYMN",
    "KYMESO",
    "KY-MESO",
    "DEOS",
    "KSMESO",
    "KS-MESO",
    "NJWXNET",
    "NC-ECONET",
    "NE-MESO",
    "NEMESO",
    "SDSMESO",
    "SDMESO",
    "FL-MESO",
    "FAWN",
    "COAGMET",
    "MOCOMAGNET",
    "WSAGMET",
    "NDAWN",
    "IEM",
    "USOUTHAL",
    "NONFEDAWOS",
    "NOS-NWLON",
    "NOS-PORTS",
    "NERRS",
    "ARLFRD",
    "MQT-MESO",
    "MQT_MESO",
)


def is_wmo_research_mesonet_provider(
    provider: str,
    station_type: str = "",
    *,
    allowlist: tuple[str, ...] | set[str] | frozenset[str] | None = None,
) -> bool:
    """Return True iff MADIS `dataProvider`/`stationType` matches a WMO-grade research mesonet.

    Backyard / citizen-weather feeds (APRSWXNET, CWOP, PWS) are unconditionally rejected.
    """
    p_up = str(provider or "").strip().upper()
    s_up = str(station_type or "").strip().upper()
    if not p_up and not s_up:
        return False
    for bad in _MADIS_BACKYARD_BLOCKLIST:
        if bad in p_up or bad in s_up:
            return False

    raw_list = _MADIS_WMO_MESONET_PROVIDERS if allowlist is None else allowlist
    norm_tokens = {str(tok).strip().upper().replace("_", "-") for tok in raw_list if str(tok).strip()}
    for cand in (p_up, s_up):
        if not cand:
            continue
        c_norm = cand.replace("_", "-")
        if c_norm in norm_tokens:
            return True
        # Match MADIS suffixed provider/stationType tokens such as CRN2-AL, NC-ECONET2, OK-MESO2
        for tok in norm_tokens:
            if len(tok) >= 4 and c_norm.startswith(tok):
                rem = c_norm[len(tok):]
                if rem and (rem[0] in ("-", " ", "_") or rem.isdigit()):
                    return True
    return False


def build_madis_netcdf_url(
    dataset: str,
    hour_utc: datetime,
    *,
    archive: bool = True,
) -> str:
    """Build NOAA MADIS public gzipped NetCDF-3 URL for an hourly file."""
    ds_key = dataset.strip().lower()
    if ds_key not in _MADIS_REL_PATHS:
        raise ValueError(f"Unsupported MADIS dataset: {dataset!r}")
    h_utc = hour_utc.astimezone(timezone.utc)
    fname = h_utc.strftime("%Y%m%d_%H00.gz")
    rel = _MADIS_REL_PATHS[ds_key]
    if archive:
        return f"{MADIS_PUBLIC_BASE}/archive/{h_utc.strftime('%Y/%m/%d')}/{rel}/{fname}"
    return f"{MADIS_PUBLIC_BASE}/{rel}/{fname}"


def _madis_decode_str_array(arr: Any) -> list[str]:
    a = np.asarray(arr)
    if a.ndim == 1:
        out = []
        for x in a:
            if isinstance(x, (bytes, np.bytes_)):
                out.append(x.decode("ascii", "ignore").strip("\x00 "))
            elif isinstance(x, (int, np.integer)):
                out.append(chr(int(x)) if 32 <= int(x) < 127 else "")
            else:
                out.append(str(x).strip("\x00 "))
        return out
    out = []
    for row in a:
        if row.dtype.kind in ("S", "a"):
            out.append(b"".join(row.tolist()).decode("ascii", "ignore").strip("\x00 "))
        elif row.dtype.kind == "U":
            out.append("".join(row.tolist()).strip("\x00 "))
        else:
            out.append(bytes(int(c) for c in row if 0 < int(c) < 128).decode("ascii", "ignore").strip())
    return out


def _madis_decode_dd(arr: Any) -> list[str]:
    a = np.asarray(arr).ravel()
    out: list[str] = []
    for x in a:
        if isinstance(x, (bytes, np.bytes_)):
            out.append(x.decode("ascii", "ignore")[:1].upper())
        elif isinstance(x, (int, np.integer)):
            v = int(x)
            out.append(chr(v).upper() if 32 <= v < 127 else "")
        else:
            out.append(str(x)[:1].upper())
    return out


def _madis_float_array(vs: Any, name: str, n: int) -> np.ndarray | None:
    if name not in vs:
        return None
    raw = vs[name][:]
    arr = np.asarray(raw.filled(np.nan) if np.ma.isMaskedArray(raw) else raw, dtype=np.float64)
    if arr.ndim == 1 and len(arr) == n:
        arr = np.where(np.abs(arr) > 1.0e15, np.nan, arr)
    return arr


def parse_madis_netcdf_dataset(
    ds: Any,
    dataset: str,
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime,
    *,
    window_min: int = 30,
    mesonet_thin_deg: float = 0.15,
    mesonet_wmo_thin_deg: float = 0.08,
    acars_thin_deg: float = 0.35,
    acars_thin_dz_m: float = 600.0,
    exclude_cwop: bool = True,
    include_cloud_obs: bool = False,
    mesonet_include_wind: bool = False,
    mesonet_include_q2m: bool = False,
    mesonet_allow_wmo_q2m_wind: bool = True,
    wmo_mesonet_allowlist: tuple[str, ...] | set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Parse an opened NOAA MADIS NetCDF dataset into ECHO 12-col observation dicts."""
    ds_key = dataset.strip().lower()
    lat_min, lon_min, lat_max, lon_max = bbox
    target_ts = cycle_utc.astimezone(timezone.utc).timestamp()
    max_dt_s = float(window_min) * 60.0
    vs = ds.variables

    # --- RAOB mandatory profiles ---
    if ds_key == "raob":
        if "staLat" not in vs or "staLon" not in vs or "prMan" not in vs:
            return []
        lats = np.asarray(vs["staLat"][:], dtype=np.float64)
        lons = np.asarray(vs["staLon"][:], dtype=np.float64)
        n = len(lats)
        names = _madis_decode_str_array(vs["staName"][:]) if "staName" in vs else [f"R{i:04d}" for i in range(n)]
        pr_m = np.asarray(vs["prMan"][:], dtype=np.float64)
        ht_m = np.asarray(vs["htMan"][:], dtype=np.float64)
        tp_m = np.asarray(vs["tpMan"][:], dtype=np.float64)
        td_m = np.asarray(vs["tdMan"][:], dtype=np.float64) if "tdMan" in vs else None
        wd_m = np.asarray(vs["wdMan"][:], dtype=np.float64) if "wdMan" in vs else None
        ws_m = np.asarray(vs["wsMan"][:], dtype=np.float64) if "wsMan" in vs else None
        # MADIS RAOB tdMan is dewpoint depression (T - Td) in K when long_name mentions "depression"
        td_is_depr = True
        if td_m is not None and "tdMan" in vs:
            ln = str(getattr(vs["tdMan"], "long_name", "") or "").lower()
            if "dewpoint" in ln and "depress" not in ln:
                td_is_depr = False
        rows: list[dict[str, Any]] = []
        for i in range(n):
            la, lo = float(lats[i]), float(lons[i])
            if not (math.isfinite(la) and math.isfinite(lo) and lat_min <= la <= lat_max and lon_min <= lo <= lon_max):
                continue
            sid = f"RAOB_{names[i] or i}"
            levels: list[dict[str, Any]] = []
            last_z = -1.0e9
            for k in range(pr_m.shape[1]):
                p_raw = float(pr_m[i, k])
                z_raw = float(ht_m[i, k])
                if not (math.isfinite(p_raw) and math.isfinite(z_raw)) or abs(p_raw) > 1e15 or abs(z_raw) > 1e15:
                    continue
                p_hpa = p_raw / 100.0 if p_raw > 2000.0 else p_raw
                if not (100.0 <= p_hpa <= 1050.0 and 200.0 <= z_raw <= 18500.0):
                    continue
                min_dz = 250.0 if z_raw < 3000.0 else 400.0
                if z_raw - last_z < min_dz:
                    continue
                t_raw = float(tp_m[i, k])
                tc = (t_raw - 273.15) if (math.isfinite(t_raw) and 170.0 <= t_raw <= 340.0) else None
                tdc = None
                if tc is not None and td_m is not None:
                    d_raw = float(td_m[i, k])
                    if math.isfinite(d_raw) and abs(d_raw) < 1e15:
                        if td_is_depr and 0.0 <= d_raw <= 70.0:
                            tdc = tc - d_raw
                        elif not td_is_depr and 170.0 <= d_raw <= 340.0:
                            tdc = d_raw - 273.15
                wdir_v = None
                wspd_v = None
                if wd_m is not None and ws_m is not None:
                    wd_r, ws_r = float(wd_m[i, k]), float(ws_m[i, k])
                    if math.isfinite(wd_r) and math.isfinite(ws_r) and 0.0 <= wd_r <= 360.0 and 0.0 <= ws_r <= 140.0:
                        wdir_v, wspd_v = wd_r, ws_r
                if tc is not None or wspd_v is not None:
                    levels.append({
                        "z_m": z_raw, "p_hpa": p_hpa, "temp_c": tc, "dewp_c": tdc,
                        "wdir_deg": wdir_v, "wspd_ms": wspd_v,
                    })
                    last_z = z_raw
            if levels:
                rows.extend(parse_radiosonde_levels(sid, la, lo, levels, time_s=0.0))
        return rows

    # --- Point / LDAD flat-record datasets (metar, hfmetar, maritime, mesonet, acars) ---
    if "latitude" not in vs or "longitude" not in vs:
        return []
    lats = np.asarray(vs["latitude"][:], dtype=np.float64).ravel()
    lons = np.asarray(vs["longitude"][:], dtype=np.float64).ravel()
    n = len(lats)
    if n == 0:
        return []

    time_var = "observationTime" if "observationTime" in vs else ("timeObs" if "timeObs" in vs else None)
    times = _madis_float_array(vs, time_var, n) if time_var else None

    # Vectorized spatial + causal time mask BEFORE string decoding (huge speedup on 200k mesonet rows!)
    mask = (
        np.isfinite(lats) & np.isfinite(lons) &
        (lats >= lat_min) & (lats <= lat_max) &
        (lons >= lon_min) & (lons <= lon_max)
    )
    if times is not None:
        dt_arr = times - target_ts
        mask &= np.isfinite(dt_arr) & (np.abs(dt_arr) <= max_dt_s)
    else:
        dt_arr = np.zeros(n, dtype=np.float64)

    idxs = np.flatnonzero(mask)
    if len(idxs) == 0:
        return []

    temp = _madis_float_array(vs, "temperature", n)
    dewp = _madis_float_array(vs, "dewpoint", n)
    wdir = _madis_float_array(vs, "windDir", n)
    wspd = _madis_float_array(vs, "windSpeed", n)
    t_dd = _madis_decode_dd(vs["temperatureDD"][idxs]) if "temperatureDD" in vs else ["S"] * len(idxs)
    d_dd = _madis_decode_dd(vs["dewpointDD"][idxs]) if "dewpointDD" in vs else ["S"] * len(idxs)
    wd_dd = _madis_decode_dd(vs["windDirDD"][idxs]) if "windDirDD" in vs else ["S"] * len(idxs)
    ws_dd = _madis_decode_dd(vs["windSpeedDD"][idxs]) if "windSpeedDD" in vs else ["S"] * len(idxs)

    # --- ACARS hourly 3D aircraft observations ---
    if ds_key == "acars":
        alt = _madis_float_array(vs, "altitude", n)
        if alt is None:
            alt = _madis_float_array(vs, "baroAltitude", n)
        if alt is None:
            return []
        alt_dd = _madis_decode_dd(vs["altitudeDD"][idxs]) if "altitudeDD" in vs else ["S"] * len(idxs)
        wvmr = _madis_float_array(vs, "waterVaporMR", n)
        # 3D-thin into (acars_thin_deg, acars_thin_deg, acars_thin_dz_m) keeping report closest to cycle_utc
        bins: dict[tuple[int, int, int], tuple[float, list[dict[str, Any]]]] = {}
        for pos, i in enumerate(idxs):
            if alt_dd[pos] not in _MADIS_GOOD_DD:
                continue
            z_m = float(alt[i])
            if not (math.isfinite(z_m) and 300.0 <= z_m <= 15500.0):
                continue
            la, lo, dts = float(lats[i]), float(lons[i]), float(dt_arr[i])
            bkey = (
                int(math.floor(la / max(0.05, acars_thin_deg))),
                int(math.floor(lo / max(0.05, acars_thin_deg))),
                int(math.floor(z_m / max(100.0, acars_thin_dz_m))),
            )
            score = -abs(dts)
            prev = bins.get(bkey)
            if prev is not None and score <= prev[0]:
                continue
            sid = f"ACARS_{i:06d}"
            cell_rows: list[dict[str, Any]] = []
            if temp is not None and t_dd[pos] in _MADIS_GOOD_DD:
                tk = float(temp[i])
                if math.isfinite(tk) and 185.0 <= tk <= 325.0:
                    cell_rows.append({
                        "station_id": sid, "lat": la, "lon": lo, "z_m": z_m,
                        "type": "T3D", "value": tk, "error_std": 1.0, "land_mask": 1.0,
                        "time_s": dts, "quality": 100.0, "aux_param": 0.0, "source": "MADIS_ACARS",
                    })
            if wvmr is not None:
                qv = float(wvmr[i])
                if math.isfinite(qv) and 0.0 <= qv <= 0.030:
                    cell_rows.append({
                        "station_id": sid, "lat": la, "lon": lo, "z_m": z_m,
                        "type": "Qv3D", "value": qv, "error_std": 0.0008, "land_mask": 1.0,
                        "time_s": dts, "quality": 100.0, "aux_param": 0.0, "source": "MADIS_ACARS",
                    })
            if wdir is not None and wspd is not None and wd_dd[pos] in _MADIS_GOOD_DD and ws_dd[pos] in _MADIS_GOOD_DD:
                wd_v, ws_v = float(wdir[i]), float(wspd[i])
                if math.isfinite(wd_v) and math.isfinite(ws_v) and 0.0 <= wd_v <= 360.0 and 0.0 <= ws_v <= 130.0:
                    rad = math.radians(wd_v)
                    cell_rows.append({
                        "station_id": sid, "lat": la, "lon": lo, "z_m": z_m,
                        "type": "U3D", "value": -ws_v * math.sin(rad), "error_std": 2.2, "land_mask": 1.0,
                        "time_s": dts, "quality": 100.0, "aux_param": 0.0, "source": "MADIS_ACARS",
                    })
                    cell_rows.append({
                        "station_id": sid, "lat": la, "lon": lo, "z_m": z_m,
                        "type": "V3D", "value": -ws_v * math.cos(rad), "error_std": 2.2, "land_mask": 1.0,
                        "time_s": dts, "quality": 100.0, "aux_param": 0.0, "source": "MADIS_ACARS",
                    })
            if cell_rows:
                bins[bkey] = (score, cell_rows)
        out_acars: list[dict[str, Any]] = []
        for _, rlist in bins.values():
            out_acars.extend(rlist)
        return out_acars

    # --- Surface MADIS datasets: metar, hfmetar, maritime, mesonet ---
    elev = _madis_float_array(vs, "elevation", n)
    p_stn = _madis_float_array(vs, "stationPressure", n)
    if p_stn is None:
        p_stn = _madis_float_array(vs, "stationPress", n)
    p_stn_dd = (
        _madis_decode_dd(vs["stationPressureDD"][idxs]) if "stationPressureDD" in vs
        else (_madis_decode_dd(vs["stationPressDD"][idxs]) if "stationPressDD" in vs else ["S"] * len(idxs))
    )
    altim = _madis_float_array(vs, "altimeter", n)
    altim_dd = _madis_decode_dd(vs["altimeterDD"][idxs]) if "altimeterDD" in vs else ["S"] * len(idxs)
    slp = _madis_float_array(vs, "seaLevelPressure", n)
    if slp is None:
        slp = _madis_float_array(vs, "seaLevelPress", n)
    slp_dd = (
        _madis_decode_dd(vs["seaLevelPressureDD"][idxs]) if "seaLevelPressureDD" in vs
        else (_madis_decode_dd(vs["seaLevelPressDD"][idxs]) if "seaLevelPressDD" in vs else ["S"] * len(idxs))
    )

    id_var = "stationId" if "stationId" in vs else ("stationName" if "stationName" in vs else None)
    sids = _madis_decode_str_array(vs[id_var][idxs]) if id_var else [f"{ds_key.upper()}_{i}" for i in idxs]
    provs = _madis_decode_str_array(vs["dataProvider"][idxs]) if "dataProvider" in vs else [""] * len(idxs)
    stypes = _madis_decode_str_array(vs["stationType"][idxs]) if "stationType" in vs else [""] * len(idxs)
    anem_h = None
    for _ah_key in ("anemometerHeight", "windSensorHeight", "platformAnemometerHeight"):
        anem_h = _madis_float_array(vs, _ah_key, n)
        if anem_h is not None:
            break

    is_marine = (ds_key == "maritime")
    is_meso = (ds_key == "mesonet")
    lmask = 0.0 if is_marine else 1.0
    prefix = "BUOY_" if is_marine else ("MESO_" if is_meso else "METAR_")
    t_err = 0.6 if is_marine else (1.4 if is_meso else 0.75)
    q_err = 0.0007 if is_marine else (0.0012 if is_meso else 0.0008)
    w_err = 1.2 if is_marine else (2.5 if is_meso else 1.5)
    p_err = 60.0 if is_marine else (100.0 if is_meso else 75.0)

    # Deduplicate: per station ID for metar/hfmetar/maritime, and per thinning bin for mesonet
    # (finer mesonet_wmo_thin_deg bin namespace for WMO-grade research mesonets)
    best_by_key: dict[Any, tuple[float, list[dict[str, Any]]]] = {}
    for pos, i in enumerate(idxs):
        prov = provs[pos].upper()
        stype = stypes[pos].upper()
        if is_meso and exclude_cwop and any(
            bad in prov or bad in stype for bad in _MADIS_EXCLUDED_MESONET_PROVIDERS
        ):
            continue
        is_wmo_meso = (
            is_meso
            and mesonet_allow_wmo_q2m_wind
            and is_wmo_research_mesonet_provider(prov, stype, allowlist=wmo_mesonet_allowlist)
        )
        t_err_i = 1.0 if is_wmo_meso else t_err
        q_err_i = 0.0010 if is_wmo_meso else q_err
        w_err_i = 1.8 if is_wmo_meso else w_err
        p_err_i = 85.0 if is_wmo_meso else p_err
        meso_meta: dict[str, Any] = (
            {"mesonet_tier": "wmo" if is_wmo_meso else "standard", "provider": prov or stype}
            if is_meso else {}
        )
        la, lo, dts = float(lats[i]), float(lons[i]), float(dt_arr[i])
        sid_raw = sids[pos] or f"{i}"
        sid = f"{prefix}{sid_raw}"
        ev = float(elev[i]) if (elev is not None and math.isfinite(float(elev[i])) and -100.0 <= float(elev[i]) <= 5000.0) else None
        if is_marine and ev is None:
            ev = 0.0

        # Quality-prefer DD == 'V' (spatial buddy verified) and closest timestamp
        n_v = int(t_dd[pos] == "V") + int(d_dd[pos] == "V") + int(ws_dd[pos] == "V")
        score = 1000.0 * n_v - abs(dts)
        if is_meso:
            if is_wmo_meso:
                thin_step = max(0.03, float(mesonet_wmo_thin_deg))
                key: Any = ("wmo", int(math.floor(la / thin_step)), int(math.floor(lo / thin_step)))
            else:
                thin_step = max(0.05, float(mesonet_thin_deg))
                key = ("gen", int(math.floor(la / thin_step)), int(math.floor(lo / thin_step)))
        else:
            key = sid
        prev = best_by_key.get(key)
        if prev is not None and score <= prev[0]:
            continue

        s_rows: list[dict[str, Any]] = []
        t_k_val: float | None = None
        if temp is not None and t_dd[pos] in _MADIS_GOOD_DD:
            tk = float(temp[i])
            if math.isfinite(tk) and 210.0 <= tk <= 330.0:
                t_k_val = tk
                s_rows.append({
                    "station_id": sid, "lat": la, "lon": lo, "z_m": 2.0,
                    "type": "T2m", "value": tk, "error_std": t_err_i, "land_mask": lmask,
                    "time_s": dts, "quality": (95.0 if is_wmo_meso else 100.0) if t_dd[pos] == "V" else (85.0 if is_wmo_meso else 90.0), "aux_param": 0.0,
                    **meso_meta,
                })

        # True station pressure (Pa) for Psfc + exact qv conversion
        p_pa: float | None = None
        if p_stn is not None and p_stn_dd[pos] in _MADIS_GOOD_DD:
            pv = float(p_stn[i])
            if math.isfinite(pv) and 50000.0 <= pv <= 108000.0:
                p_pa = pv
        if p_pa is None and altim is not None and altim_dd[pos] in _MADIS_GOOD_DD and ev is not None:
            av = float(altim[i])
            if math.isfinite(av) and 85000.0 <= av <= 108000.0:
                p_pa = altim_hpa_to_station_pa(av / 100.0, ev)
        if p_pa is None and slp is not None and slp_dd[pos] in _MADIS_GOOD_DD and ev is not None and ev <= 300.0:
            sv = float(slp[i])
            if math.isfinite(sv) and 85000.0 <= sv <= 108000.0:
                t_ref = t_k_val if t_k_val is not None else 288.15
                p_pa = sv * math.exp(-9.80665 * ev / (287.05 * t_ref))

        in_gl = is_marine and (41.0 <= la <= 49.5 and -93.0 <= lo <= -75.5)
        if p_pa is not None and ev is not None and 50000.0 <= p_pa <= 108000.0:
            if not in_gl:
                s_rows.append({
                    "station_id": sid, "lat": la, "lon": lo, "z_m": ev,
                    "type": "Psfc", "value": p_pa, "error_std": p_err_i, "land_mask": lmask,
                    "time_s": dts, "quality": 95.0 if is_wmo_meso else 100.0, "aux_param": 0.0,
                    **meso_meta,
                })

        if dewp is not None and d_dd[pos] in _MADIS_GOOD_DD and (not is_meso or mesonet_include_q2m or is_wmo_meso):
            tdk = float(dewp[i])
            if math.isfinite(tdk) and 200.0 <= tdk <= 315.0 and (t_k_val is None or tdk <= t_k_val + 0.5):
                td_use = min(tdk, t_k_val) if t_k_val is not None else tdk
                p_for_q = p_pa if p_pa is not None else (altim_hpa_to_station_pa(1013.25, ev) if ev is not None else 101325.0)
                qv = dewpoint_to_qv(td_use - 273.15, p_for_q)
                if 0.0 <= qv <= 0.035:
                    s_rows.append({
                        "station_id": sid, "lat": la, "lon": lo, "z_m": 2.0,
                        "type": "Q2m", "value": qv, "error_std": q_err_i, "land_mask": lmask,
                        "time_s": dts, "quality": (95.0 if is_wmo_meso else 100.0) if d_dd[pos] == "V" else (85.0 if is_wmo_meso else 90.0), "aux_param": 0.0,
                        **meso_meta,
                    })

        if wdir is not None and wspd is not None and wd_dd[pos] in _MADIS_GOOD_DD and ws_dd[pos] in _MADIS_GOOD_DD and (not is_meso or mesonet_include_wind or is_wmo_meso):
            wd_v, ws_v = float(wdir[i]), float(wspd[i])
            if math.isfinite(ws_v) and 0.0 <= ws_v <= 60.0:
                w_err_use = w_err_i
                if is_marine:
                    # Logarithmic anemometer-height reduction to 10 m for NDBC/C-MAN marine buoys & ships
                    sid_tok = sid_raw.strip()
                    is_cman_id = (len(sid_tok) > 0) and (not sid_tok.isdigit())
                    z_anem_m: float | None = None
                    if anem_h is not None and math.isfinite(float(anem_h[i])) and 1.5 <= float(anem_h[i]) <= 100.0:
                        z_anem_m = float(anem_h[i])
                    elif (not in_gl) and ev is not None and 10.5 < ev <= 80.0:
                        z_anem_m = ev
                    elif is_cman_id:
                        z_anem_m = 25.0
                    if z_anem_m is not None and z_anem_m > 12.0:
                        ws_v = reduce_marine_wind_to_10m(ws_v, z_anem_m)
                        if is_cman_id or z_anem_m > 15.0:
                            w_err_use = max(w_err_use, 2.2)
                if ws_v < 0.05:
                    u10, v10, ok_w = 0.0, 0.0, True
                elif math.isfinite(wd_v) and 0.0 <= wd_v <= 360.0:
                    rad = math.radians(wd_v)
                    u10, v10, ok_w = -ws_v * math.sin(rad), -ws_v * math.cos(rad), True
                else:
                    ok_w = False
                if ok_w:
                    q_w = (95.0 if is_wmo_meso else 100.0) if ws_dd[pos] == "V" else (85.0 if is_wmo_meso else 90.0)
                    s_rows.append({
                        "station_id": sid, "lat": la, "lon": lo, "z_m": 10.0,
                        "type": "U10m", "value": u10, "error_std": w_err_use, "land_mask": lmask,
                        "time_s": dts, "quality": q_w, "aux_param": 0.0,
                        **meso_meta,
                    })
                    s_rows.append({
                        "station_id": sid, "lat": la, "lon": lo, "z_m": 10.0,
                        "type": "V10m", "value": v10, "error_std": w_err_use, "land_mask": lmask,
                        "time_s": dts, "quality": q_w, "aux_param": 0.0,
                        **meso_meta,
                    })

        if include_cloud_obs and ds_key == "metar" and "skyCover" in vs:
            try:
                sc_row = vs["skyCover"][i]
                sb_row = vs["skyLayerBase"][i] if "skyLayerBase" in vs else None
                covs = [
                    (b"".join(sc_row[k]).decode("ascii", "ignore") if hasattr(sc_row[k], "__iter__") and not isinstance(sc_row[k], (bytes, str)) else str(sc_row[k])).strip("\x00 ").upper()
                    for k in range(len(sc_row))
                ]
                ceil_m: float | None = None
                is_clear = False
                for k, cv in enumerate(covs):
                    if cv in ("CLR", "SKC"):
                        is_clear = True
                    elif cv in ("BKN", "OVC", "VV") and sb_row is not None:
                        bh = float(sb_row[k])
                        if math.isfinite(bh) and 0.0 <= bh <= 15000.0:
                            ceil_m = bh if ceil_m is None else min(ceil_m, bh)
                if ceil_m is not None:
                    s_rows.append({
                        "station_id": sid, "lat": la, "lon": lo, "z_m": ceil_m,
                        "type": "Ceil", "value": ceil_m, "error_std": 150.0, "land_mask": 1.0,
                        "time_s": dts, "quality": 100.0, "aux_param": 0.0,
                    })
                elif is_clear:
                    s_rows.append({
                        "station_id": sid, "lat": la, "lon": lo, "z_m": 0.0,
                        "type": "ClrSky", "value": 0.0, "error_std": 1.0, "land_mask": 1.0,
                        "time_s": dts, "quality": 100.0, "aux_param": 0.0,
                    })
            except Exception:
                pass

        if s_rows:
            best_by_key[key] = (score, s_rows)

    out_sfc: list[dict[str, Any]] = []
    for _, rlist in best_by_key.values():
        out_sfc.extend(rlist)
    if out_sfc:
        out_sfc, _ = qc_surface_obs_rows(out_sfc)
    return out_sfc


def fetch_madis_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime,
    *,
    datasets: tuple[str, ...] = ("metar", "hfmetar", "maritime", "mesonet", "acars", "raob"),
    window_min: int = 30,
    mesonet_thin_deg: float = 0.15,
    mesonet_wmo_thin_deg: float = 0.08,
    acars_thin_deg: float = 0.35,
    acars_thin_dz_m: float = 600.0,
    exclude_cwop: bool = True,
    include_cloud_obs: bool = True,
    mesonet_allow_wmo_q2m_wind: bool = True,
    wmo_mesonet_allowlist: tuple[str, ...] | set[str] | frozenset[str] | None = None,
    cache_dir: str | Path | None = None,
    timeout: int = 30,
    dataset_opener: Any = None,
) -> list[dict[str, Any]]:
    """Fetch QA-verified NOAA MADIS public gzipped NetCDF observations (live or archive).

    Automatically queries the hourly MADIS files bracketing [cycle_utc - window_min, cycle_utc + window_min],
    uses live endpoints within 24 h (with archive fallback) or archive directly for historical cycles,
    and parses with netCDF4 or scipy.io.netcdf_file. Non-fatal on individual dataset errors.
    """
    import gzip
    import tempfile

    target_utc = cycle_utc.astimezone(timezone.utc)
    age_h = abs((datetime.now(timezone.utc) - target_utc).total_seconds()) / 3600.0
    prefer_archive = age_h > 20.0

    # Hourly files covering [cycle - window_min, cycle + window_min]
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
    for ds_name in datasets:
        ds_key = ds_name.strip().lower()
        if ds_key not in _MADIS_REL_PATHS:
            continue
        if ds_key == "raob" and (target_utc.hour not in (0, 12) or target_utc.minute > 30):
            continue
        anchors = [target_utc.replace(minute=0, second=0, microsecond=0)] if ds_key == "raob" else hour_anchors
        ds_rows: list[dict[str, Any]] = []
        for h_utc in anchors:
            raw_nc: bytes | None = None
            cpath: Path | None = None
            if cache_dir is not None:
                cdir = Path(cache_dir)
                cdir.mkdir(parents=True, exist_ok=True)
                cpath = cdir / f"madis_{ds_key}_{h_utc.strftime('%Y%m%d_%H00')}.nc.gz"
                if cpath.exists() and cpath.stat().st_size > 128:
                    try:
                        raw_nc = gzip.decompress(cpath.read_bytes())
                    except Exception:
                        raw_nc = None
            if raw_nc is None:
                url_order = (
                    (build_madis_netcdf_url(ds_key, h_utc, archive=True),)
                    if prefer_archive else
                    (build_madis_netcdf_url(ds_key, h_utc, archive=False),
                     build_madis_netcdf_url(ds_key, h_utc, archive=True))
                )
                for url in url_order:
                    try:
                        r = _http_get(url, timeout=timeout)
                        if r.status_code == 200 and getattr(r, "content", b""):
                            raw_nc = gzip.decompress(r.content)
                            if cpath is not None:
                                cpath.write_bytes(r.content)
                            break
                    except Exception:
                        continue
            if raw_nc is None:
                continue
            try:
                nc_obj = _open_nc(raw_nc)
                try:
                    ds_rows.extend(
                        parse_madis_netcdf_dataset(
                            nc_obj, ds_key, bbox, target_utc,
                            window_min=window_min,
                            mesonet_thin_deg=mesonet_thin_deg,
                            mesonet_wmo_thin_deg=mesonet_wmo_thin_deg,
                            acars_thin_deg=acars_thin_deg,
                            acars_thin_dz_m=acars_thin_dz_m,
                            exclude_cwop=exclude_cwop,
                            include_cloud_obs=include_cloud_obs,
                            mesonet_allow_wmo_q2m_wind=mesonet_allow_wmo_q2m_wind,
                            wmo_mesonet_allowlist=wmo_mesonet_allowlist,
                        )
                    )
                finally:
                    if hasattr(nc_obj, "close"):
                        nc_obj.close()
            except Exception as exc:
                print(f"[fetch_obs] Warning: MADIS {ds_key} parse failed ({exc})", flush=True)
        if ds_rows:
            print(f"[fetch_obs] MADIS {ds_key}: {len(ds_rows)} obs", flush=True)
            all_rows.extend(ds_rows)
    # P14-PREP1: Deduplicate across [H-1, H] hourly files AND metar+hfmetar by (station_id, type)
    # (plus rounded altitude bin for 3D upper-air profiles), keeping the observation closest to cycle time.
    if all_rows:
        _sfc_types = {"T2m", "Q2m", "U10m", "V10m", "Psfc", "CLD_FRAC", "CLD_BASE", "PWAT"}
        best_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
        for row in all_rows:
            rtype = str(row.get("type", ""))
            sid = str(row.get("station_id", ""))
            if rtype in _sfc_types:
                key: tuple[Any, ...] = (sid, rtype)
            else:
                key = (sid, rtype, int(round(float(row.get("z_m", 0.0)) / 10.0)))
            prev = best_by_key.get(key)
            if prev is None or abs(float(row.get("time_s", 0.0))) < abs(float(prev.get("time_s", 0.0))):
                best_by_key[key] = row
        all_rows = list(best_by_key.values())
    return all_rows


# =============================================================================
# Wave 5.1 — Public Satellite Sounder Fetchers:
#   1. UCAR COSMIC-2 / NOAA NESDIS GPS-RO Bending-Angle Profiles (`obs_type = GPSRO`)
#   2. Polar-Orbiter Microwave Sounders: NOAA JPSS ATMS / GPM GMI (`obs_type = MW_TB`)
# =============================================================================
# P10-PREP2: Live public AWS S3 bucket for GNSS-RO (noaa-nesdis-ro-pds does not exist)
GPSRO_S3_BUCKET = "gnss-ro-data"
UCAR_COSMIC2_BASE = "https://data.cosmic.ucar.edu/gnss-ro/cosmic2"
NOAA_JPSS_S3_BUCKET = "noaa-jpss"

_GPSRO_KEY_TS_RE = re.compile(r"\.(\d{4})\.(\d{3})\.(\d{2})\.(\d{2})\.")
_JPSS_KEY_TS_RE = re.compile(r"_d(\d{8})_t(\d{6})")

# Canonical ECHO Microwave Sounder channels (matching src/io/satellite_ops.hpp MicrowaveSounderOp):
#   channel_id (stored in CSV col 3 `z_m`) -> metadata & native ATMS / GMI 1-based channel mapping
# P9-DA1: GPM GMI L1C S1/Tc channels are 1=10.65V, 2=10.65H, 3=18.7V, 4=18.7H, 5=23.8V, 6=36.64V,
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
    ro_bucket = GPSRO_S3_BUCKET.strip()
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
    # P9-DA1: Read high-frequency GMI S2/Tc group (ch 10..13 -> 0-based 0..3; index 2 = 183.31+-3V = ch 12)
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


def fetch_all_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime,
    *,
    include_surface: bool = True,
    include_upper_air: bool = True,
    include_madis: bool = True,
    include_vad: bool = True,
    include_amv: bool = True,
    include_cloud_obs: bool = False,
    include_gps_ipw: bool = False,
    include_mesonets: bool = False,
    include_goes_abi: bool = False,
    include_gpsro: bool = True,
    include_microwave: bool = True,
    synoptic_token: str | None = None,
    gridded_da_mask: str | Path | None = None,
    gpsro_files: list[str | Path] | None = None,
    microwave_files: list[str | Path] | None = None,
) -> list[dict[str, Any]]:
    """Unified ECHO observation aggregator (surface + upper-air + Wave 2 + Wave 5.1 GPS-RO/MW).

    Gracefully catches per-feed network/archive failures so offline or partial-feed cycles
    never crash the preparation pipeline.
    """
    cyc = cycle_utc.astimezone(timezone.utc) if cycle_utc.tzinfo is not None else cycle_utc.replace(tzinfo=timezone.utc)
    rows: list[dict[str, Any]] = []
    swob_coords: list[tuple[float, float]] = []
    madis_got_sfc = False
    madis_got_ua = False

    if include_surface:
        try:
            swob = fetch_eccc_swob(bbox, cycle_utc=cyc)
            rows.extend(swob)
            swob_coords = list({(float(r["lat"]), float(r["lon"])) for r in swob})
            print(f"[fetch_obs] SWOB-ML: {len(swob)} obs", flush=True)
        except Exception as exc:
            print(f"[fetch_obs] Warning: SWOB-ML skipped ({exc})", flush=True)

        if include_madis:
            try:
                mds = ("metar", "hfmetar", "maritime", "mesonet") if not include_upper_air else (
                    "metar", "hfmetar", "maritime", "mesonet", "acars", "raob"
                )
                madis_rows = fetch_madis_obs(bbox, cyc, datasets=mds, include_cloud_obs=include_cloud_obs)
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
                    print(f"[fetch_obs] NOAA MADIS total kept: {len(kept_m)} obs", flush=True)
            except Exception as exc:
                print(f"[fetch_obs] Warning: MADIS skipped ({exc})", flush=True)

        if not madis_got_sfc:
            for name, fn in (
                ("US-METAR", lambda: fetch_us_metar_obs(bbox, cycle_utc=cyc, existing_coords=swob_coords, include_cloud_obs=include_cloud_obs)),
                ("NDBC", lambda: fetch_ndbc_buoys(bbox, cycle_utc=cyc)),
            ):
                try:
                    got = fn()
                    rows.extend(got)
                    print(f"[fetch_obs] {name}: {len(got)} obs", flush=True)
                except Exception as exc:
                    print(f"[fetch_obs] Warning: {name} skipped ({exc})", flush=True)

    if include_mesonets and not madis_got_sfc:
        try:
            got = fetch_mesonet_obs(bbox, cycle_utc=cyc, synoptic_token=synoptic_token)
            rows.extend(got)
            print(f"[fetch_obs] Mesonets: {len(got)} obs", flush=True)
        except Exception as exc:
            print(f"[fetch_obs] Warning: Mesonets skipped ({exc})", flush=True)

    if include_gps_ipw:
        got_ipw: list[dict[str, Any]] = []
        try:
            got_ipw = fetch_gps_ipw_obs(bbox, cycle_utc=cyc)
            rows.extend(got_ipw)
            print(f"[fetch_obs] GPS-IPW: {len(got_ipw)} obs", flush=True)
        except Exception as exc:
            print(f"[fetch_obs] Warning: GPS-IPW skipped ({exc})", flush=True)
        if not got_ipw:
            try:
                got_tpw = fetch_goes_tpw_obs(bbox, cycle_utc=cyc)
                rows.extend(got_tpw)
                if got_tpw:
                    print(f"[fetch_obs] GOES ABI-L2-TPWF (IPW): {len(got_tpw)} obs", flush=True)
            except Exception as exc:
                print(f"[fetch_obs] Warning: GOES TPW skipped ({exc})", flush=True)

    if include_goes_abi:
        try:
            got = fetch_goes_abi_radiance_obs(bbox, cycle_utc=cyc)
            rows.extend(got)
            print(f"[fetch_obs] GOES-ABI: {len(got)} obs", flush=True)
        except Exception as exc:
            print(f"[fetch_obs] Warning: GOES-ABI skipped ({exc})", flush=True)

    if include_upper_air:
        ua_feeds: list[tuple[str, Any]] = []
        if not madis_got_ua:
            ua_feeds.extend([
                ("AMDAR", lambda: fetch_amdar_obs(bbox, cycle_utc=cyc)),
                ("ACARS", lambda: fetch_acars_soundings(bbox, cycle_utc=cyc)),
                ("RAOB", lambda: fetch_raob_sondes(bbox, cycle_utc=cyc)),
            ])
        if include_vad:
            ua_feeds.append(("NEXRAD-VAD", lambda: fetch_nexrad_vad_obs(bbox, cycle_utc=cyc)))
        if include_amv:
            ua_feeds.append(("GOES-AMV", lambda: fetch_goes_amv_obs(bbox, cycle_utc=cyc)))
        for name, fn in ua_feeds:
            try:
                got = fn()
                rows.extend(got)
                print(f"[fetch_obs] {name}: {len(got)} obs", flush=True)
            except Exception as exc:
                print(f"[fetch_obs] Warning: {name} skipped ({exc})", flush=True)

    if include_gpsro:
        try:
            got = fetch_gpsro_obs(bbox, cycle_utc=cyc, local_files=gpsro_files)
            rows.extend(got)
            if got:
                print(f"[fetch_obs] GPS-RO: {len(got)} obs", flush=True)
        except Exception as exc:
            print(f"[fetch_obs] Warning: GPS-RO skipped ({exc})", flush=True)

    if include_microwave:
        try:
            got = fetch_microwave_obs(bbox, cycle_utc=cyc, local_files=microwave_files)
            rows.extend(got)
            if got:
                print(f"[fetch_obs] Microwave ATMS/GMI: {len(got)} obs", flush=True)
        except Exception as exc:
            print(f"[fetch_obs] Warning: Microwave ATMS/GMI skipped ({exc})", flush=True)

    if gridded_da_mask:
        rows, n_vad_masked = mask_vad_inside_gridded_radar(rows, gridded_da_mask)
        if n_vad_masked > 0:
            print(f"[fetch_obs] Excluded {n_vad_masked} VAD obs overlapping 4D multi-radar coverage", flush=True)

    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch QA-filtered live SWOB-ML, NDBC, AMDAR, RAOB, GPS-RO, and ATMS/GMI obs into echo_obs.csv")
    ap.add_argument("--cycle", required=True, help="UTC cycle timestamp, e.g. 2026-12-15T12:00:00Z")
    ap.add_argument("--bbox", default="18.0,-145.0,68.0,-48.0", help="lat_min,lon_min,lat_max,lon_max")
    ap.add_argument("--out", required=True, help="Output echo_obs.csv path")
    ap.add_argument("--holdout-frac", type=float, default=0.20, help="Station-level blind holdout fraction (default 0.20)")
    ap.add_argument("--seed", type=int, default=42, help="Holdout split PRNG seed")
    ap.add_argument("--no-upper-air", action="store_true", help="Skip upper-air (AMDAR/ACARS/VAD/AMV/RAOB) obs")
    ap.add_argument("--no-gpsro", action="store_true", help="Skip UCAR COSMIC-2 / NOAA NESDIS GPS-RO profiles")
    ap.add_argument("--no-microwave", action="store_true", help="Skip NOAA JPSS ATMS / GPM GMI microwave brightness temperatures")
    ap.add_argument("--fetch-cloud-obs", action="store_true", help="Emit METAR Ceil / ClrSky rows for cloud analysis")
    ap.add_argument("--fetch-mesonets", action="store_true", help="Fetch high-density Mesonet (OK/NY/WTX/Synoptic/RWIS) obs")
    ap.add_argument("--fetch-gps-ipw", action="store_true", help="Fetch NOAA/SuomiNet GPS-IPW column water vapor obs")
    ap.add_argument("--fetch-goes-abi", action="store_true", help="Fetch GOES-16/18/19 ABI WV/IR radiance rows (ABI_WV62..IR103)")
    ap.add_argument("--no-madis", action="store_true", help="Disable default NOAA public MADIS NetCDF ingestion (metar/hfmetar/mesonet/maritime/acars/raob)")
    ap.add_argument("--synoptic-token", default=None, help="Optional Synoptic/MesoWest API token")
    ap.add_argument("--gridded-da-mask", default=None, help="Optional normalized fused_radar.nc to exclude overlapping VAD obs")
    args = ap.parse_args()

    cyc = datetime.fromisoformat(args.cycle.replace("Z", "+00:00")).astimezone(timezone.utc)
    bbox = tuple(float(x) for x in args.bbox.split(","))
    if len(bbox) != 4:
        raise ValueError("--bbox must be lat_min,lon_min,lat_max,lon_max")

    rows = fetch_all_obs(
        bbox,
        cyc,
        include_surface=True,
        include_upper_air=not args.no_upper_air,
        include_madis=not args.no_madis,
        include_cloud_obs=args.fetch_cloud_obs,
        include_gps_ipw=args.fetch_gps_ipw,
        include_mesonets=args.fetch_mesonets,
        include_goes_abi=args.fetch_goes_abi,
        include_gpsro=not args.no_gpsro,
        include_microwave=not args.no_microwave,
        synoptic_token=args.synoptic_token,
        gridded_da_mask=args.gridded_da_mask,
    )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    n_a, n_h = write_obs_csv(out_p, rows, holdout_frac=args.holdout_frac, seed=args.seed)
    print(f"[fetch_obs] Wrote {out_p} ({n_a} assimilated, {n_h} blind holdout)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
