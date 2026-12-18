"""Live surface, buoy, AMDAR aircraft & radiosonde observation ingestion for ECHO."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import csv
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
UWYO_SONDE_URL    = "https://weather.uwyo.edu/cgi-bin/sounding"
_HTTP_HEADERS     = {"User-Agent": "ECHO-NWP/1.0 (+https://github.com/echo-nwp)"}


class _UrllibResponse:
    """Minimal requests.Response-compatible wrapper for stdlib urllib fallback."""

    def __init__(self, status_code: int, text: str, url: str = "") -> None:
        self.status_code = status_code
        self.text = text
        self.url = url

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
            body = resp.read().decode("utf-8", errors="replace")
            return _UrllibResponse(int(resp.status), body, full_url)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
        return _UrllibResponse(int(exc.code), body, full_url)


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


def _parse_iso_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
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
    limit: int = 3000,
    cycle_utc: datetime | None = None,
    window_min: int = 35,
    min_qa: int = 100,
) -> list[dict[str, Any]]:
    """Fetch QA-filtered, cycle-matched ECCC SWOB-ML stations inside (lat_min, lon_min, lat_max, lon_max).

    Enforces:
      - Cycle time window [cycle_utc - window_min, cycle_utc + 15 min] (closest report per station)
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
        t1 = (target_utc + timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
        params["datetime"] = f"{t0}/{t1}"

    resp = _http_get(GEOMET_SWOB_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    # Select the single report closest to target_utc per unique station ID
    # (preferring 10-min averaged wind/hourly reports over 1-min reports when equidistant)
    best_per_stn: dict[str, tuple[float, int, float, dict[str, Any], float, float, float | None]] = {}
    for feat in data.get("features", []):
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
            for ek in ("elev", "elevation", "stn_elev"):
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
        p_pa = 101325.0
        p_val, p_uom, p_key = _swob_val(props, ("stn_pres", "mslp"), min_qa=min_qa)
        if p_val is not None:
            p_cand = _pres_to_pa(p_val, p_uom)
            if 60000.0 <= p_cand <= 108000.0:
                p_pa = p_cand
                if p_key == "stn_pres" and elev_m is not None:
                    rows.append({
                        "station_id": f"SWOB_{sid}", "lat": lat, "lon": lon, "z_m": elev_m,
                        "type": "Psfc", "value": p_cand, "error_std": 80.0, "land_mask": 1.0,
                        "time_s": dt_s,
                    })

        t_c, _, _ = _swob_val(props, ("air_temp",), min_qa=min_qa)
        t_valid = False
        if t_c is not None:
            t_k = t_c + 273.15
            if 210.0 <= t_k <= 330.0:
                t_valid = True
                rows.append({
                    "station_id": f"SWOB_{sid}", "lat": lat, "lon": lon, "z_m": 2.0,
                    "type": "T2m", "value": t_k, "error_std": 0.75, "land_mask": 1.0,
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
    ("NL_ASOS", 46.6, -67.8, 60.4, -52.6),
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
            "data": "tmpf,dwpf,drct,sknt,alti",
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
                out.append({
                    "icaoId": sid,
                    "lat": lat,
                    "lon": lon,
                    "elev": _flt_m(rec.get("elevation")),
                    "altim": (alti_inhg * 33.86389) if alti_inhg is not None else None,
                    "temp": ((tf - 32.0) * 5.0 / 9.0) if tf is not None else None,
                    "dewp": ((df - 32.0) * 5.0 / 9.0) if df is not None else None,
                    "wspd": wspd_kt,
                    "wdir": wdir_val,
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

    def _fetch_tile(tb: tuple[float, float, float, float], allow_split: bool = True) -> list[dict[str, Any]]:
        last_exc: Exception | None = None
        for attempt in range(2):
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
                if r.status_code != 200:
                    print(
                        f"[fetch_obs] Warning: AWC METAR tile ({tb[0]:.1f},{tb[1]:.1f},{tb[2]:.1f},{tb[3]:.1f}) "
                        f"returned HTTP {r.status_code}: {r.text[:160].strip()}",
                        flush=True,
                    )
                    return []
                data = r.json()
                items = data if isinstance(data, list) else []
                # If a dense tile hit AWC's 400-record per-request cap, subdivide into 4 quadrants once
                if allow_split and len(items) >= 395 and (tb[2] - tb[0] > 3.0) and (tb[3] - tb[1] > 3.0):
                    mlat = 0.5 * (tb[0] + tb[2])
                    mlon = 0.5 * (tb[1] + tb[3])
                    sub = [
                        (tb[0], tb[1], mlat, mlon), (tb[0], mlon, mlat, tb[3]),
                        (mlat, tb[1], tb[2], mlon), (mlat, mlon, tb[2], tb[3]),
                    ]
                    merged: list[dict[str, Any]] = []
                    for stb in sub:
                        merged.extend(_fetch_tile(stb, allow_split=False))
                    return merged if merged else items
                return items
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    continue
        print(
            f"[fetch_obs] Warning: AWC METAR tile ({tb[0]:.1f},{tb[1]:.1f},{tb[2]:.1f},{tb[3]:.1f}) "
            f"failed ({last_exc})",
            flush=True,
        )
        return []

    raw_items: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(8, len(tiles))) as ex:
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
        raw_elev = item.get("elev")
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
        p_pa = altim_hpa_to_station_pa(1013.25, elev)
        altim = item.get("altim")
        if altim is not None:
            try:
                a_v = float(altim)
                if 870.0 <= a_v <= 1080.0:
                    p_pa = altim_hpa_to_station_pa(a_v, elev)
                    if has_elev and 60000.0 <= p_pa <= 108000.0:
                        rows.append({
                            "station_id": f"METAR_{sid}", "lat": lat, "lon": lon, "z_m": elev,
                            "type": "Psfc", "value": p_pa, "error_std": 80.0, "land_mask": 1.0, "time_s": dt_s,
                        })
            except (TypeError, ValueError):
                pass

        tc = item.get("temp")
        tdc = item.get("dewp")
        t_val: float | None = None
        if tc is not None:
            try:
                t_c = float(tc)
                t_k = t_c + 273.15
                if 205.0 <= t_k <= 330.0:
                    t_val = t_c
                    rows.append({
                        "station_id": f"METAR_{sid}", "lat": lat, "lon": lon, "z_m": 2.0,
                        "type": "T2m", "value": t_k, "error_std": 0.9, "land_mask": 1.0, "time_s": dt_s,
                    })
            except (TypeError, ValueError):
                pass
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

    cleaned, _ = qc_surface_obs_rows(rows)
    return cleaned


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
) -> list[dict[str, Any]]:
    """Convert one QA-checked NDBC buoy record into ECHO surface obs rows (land_mask = 0.0)."""
    out: list[dict[str, Any]] = []
    t_valid: float | None = None
    if atmp is not None and -50.0 <= atmp <= 50.0:
        t_valid = atmp
        out.append({
            "station_id": f"BUOY_{sid}", "lat": lat, "lon": lon, "z_m": 2.0,
            "type": "T2m", "value": atmp + 273.15, "error_std": 0.6, "land_mask": 0.0, "time_s": time_s,
        })
    if pres is not None and 850.0 <= pres <= 1080.0:
        # Ocean buoys sit at 0 m MSL so PRES is true station pressure; Great Lakes buoys report MSLP
        in_great_lakes = (41.0 <= lat <= 49.5 and -93.0 <= lon <= -75.5)
        if not in_great_lakes:
            out.append({
                "station_id": f"BUOY_{sid}", "lat": lat, "lon": lon, "z_m": 0.0,
                "type": "Psfc", "value": pres * 100.0, "error_std": 60.0, "land_mask": 0.0, "time_s": time_s,
            })
    if dewp is not None and -50.0 <= dewp <= 40.0 and (t_valid is None or dewp <= t_valid + 0.5):
        td_use = min(dewp, t_valid) if t_valid is not None else dewp
        p_pa = (pres * 100.0) if (pres is not None and 850.0 <= pres <= 1080.0) else 101325.0
        qv = dewpoint_to_qv(td_use, p_pa)
        if 0.0 <= qv <= 0.035:
            out.append({
                "station_id": f"BUOY_{sid}", "lat": lat, "lon": lon, "z_m": 2.0,
                "type": "Q2m", "value": qv, "error_std": 0.0007, "land_mask": 0.0, "time_s": time_s,
            })
    if wspd is not None and 0.0 <= wspd <= 60.0:
        if wspd < 0.05:
            u10, v10 = 0.0, 0.0
            valid_wind = True
        elif wdir is not None and 0.0 <= wdir <= 360.0:
            rad = math.radians(wdir)
            u10 = -wspd * math.sin(rad)
            v10 = -wspd * math.cos(rad)
            valid_wind = True
        else:
            valid_wind = False
        if valid_wind:
            out.append({
                "station_id": f"BUOY_{sid}", "lat": lat, "lon": lon, "z_m": 10.0,
                "type": "U10m", "value": u10, "error_std": 1.2, "land_mask": 0.0, "time_s": time_s,
            })
            out.append({
                "station_id": f"BUOY_{sid}", "lat": lat, "lon": lon, "z_m": 10.0,
                "type": "V10m", "value": v10, "error_std": 1.2, "land_mask": 0.0, "time_s": time_s,
            })
    return out


def fetch_ndbc_buoys(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    max_age_min: int = 90,
    max_hindcast_stations: int = 120,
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
                if z_m - last_z < 400.0:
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


def write_obs_csv(
    path: str | Path,
    rows: list[dict[str, Any]],
    holdout_frac: float = 0.20,
    seed: int = 42,
) -> tuple[int, int]:
    """Write ECHO echo_obs.csv with deterministic station-level blind holdout split & 4D time_s."""
    rng = np.random.default_rng(seed)
    stations = sorted({r["station_id"] for r in rows})
    n_hold = int(round(len(stations) * max(0.0, min(0.5, holdout_frac))))
    holdout_set = set(rng.choice(stations, size=n_hold, replace=False).tolist()) if n_hold > 0 else set()

    n_assim = 0
    n_hold_rows = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station_id", "lat", "lon", "z_m", "type", "value", "error_std", "land_mask", "holdout", "time_s"])
        for r in rows:
            is_hold = 1 if r["station_id"] in holdout_set else 0
            if is_hold:
                n_hold_rows += 1
            else:
                n_assim += 1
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
            ])
    return n_assim, n_hold_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch QA-filtered live SWOB-ML, NDBC, AMDAR, and RAOB obs into echo_obs.csv")
    ap.add_argument("--cycle", required=True, help="UTC cycle timestamp, e.g. 2026-12-15T12:00:00Z")
    ap.add_argument("--bbox", default="18.0,-145.0,68.0,-48.0", help="lat_min,lon_min,lat_max,lon_max")
    ap.add_argument("--out", required=True, help="Output echo_obs.csv path")
    ap.add_argument("--holdout-frac", type=float, default=0.20, help="Station-level blind holdout fraction (default 0.20)")
    ap.add_argument("--seed", type=int, default=42, help="Holdout split PRNG seed")
    ap.add_argument("--no-upper-air", action="store_true", help="Skip AMDAR/RAOB upper-air obs")
    args = ap.parse_args()

    cyc = datetime.fromisoformat(args.cycle.replace("Z", "+00:00")).astimezone(timezone.utc)
    bbox = tuple(float(x) for x in args.bbox.split(","))
    if len(bbox) != 4:
        raise ValueError("--bbox must be lat_min,lon_min,lat_max,lon_max")

    rows: list[dict[str, Any]] = []
    swob_coords: list[tuple[float, float]] = []
    try:
        swob = fetch_eccc_swob(bbox, cycle_utc=cyc)
        rows.extend(swob)
        swob_coords = list({(float(r["lat"]), float(r["lon"])) for r in swob})
        print(f"[fetch_obs] SWOB-ML: {len(swob)} obs", flush=True)
    except Exception as exc:
        print(f"[fetch_obs] Warning: SWOB-ML skipped ({exc})", flush=True)
    for name, fn in (
        ("US-METAR", lambda: fetch_us_metar_obs(bbox, cycle_utc=cyc, existing_coords=swob_coords)),
        ("NDBC", lambda: fetch_ndbc_buoys(bbox, cycle_utc=cyc)),
    ):
        try:
            got = fn()
            rows.extend(got)
            print(f"[fetch_obs] {name}: {len(got)} obs", flush=True)
        except Exception as exc:
            print(f"[fetch_obs] Warning: {name} skipped ({exc})", flush=True)
    if not args.no_upper_air:
        for name, fn in (
            ("AMDAR", lambda: fetch_amdar_obs(bbox, cycle_utc=cyc)),
            ("RAOB", lambda: fetch_raob_sondes(bbox, cycle_utc=cyc)),
        ):
            try:
                got = fn()
                rows.extend(got)
                print(f"[fetch_obs] {name}: {len(got)} obs", flush=True)
            except Exception as exc:
                print(f"[fetch_obs] Warning: {name} skipped ({exc})", flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    n_a, n_h = write_obs_csv(out_p, rows, holdout_frac=args.holdout_frac, seed=args.seed)
    print(f"[fetch_obs] Wrote {out_p} ({n_a} assimilated, {n_h} blind holdout)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
