"""Live surface, buoy, AMDAR aircraft & radiosonde observation ingestion for ECHO."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import csv
import math
from pathlib import Path
from typing import Any
import numpy as np

try:
    import requests
except ImportError:
    requests = None

GEOMET_SWOB_URL = "https://api.weather.gc.ca/collections/swob-realtime/items"
AWC_METAR_API   = "https://aviationweather.gov/api/data/metar"
NDBC_LATEST_URL = "https://www.ndbc.noaa.gov/data/latest_obs/latest_obs.txt"
MADIS_AMDAR_API = "https://aviationweather.gov/api/data/pirep"
UWYO_SONDE_URL  = "https://weather.uwyo.edu/cgi-bin/sounding"


def dewpoint_to_qv(td_c: float, p_pa: float = 101325.0) -> float:
    """Convert dewpoint temperature [C] and station pressure [Pa] to mixing ratio [kg/kg]."""
    es = 611.2 * math.exp(17.67 * td_c / (td_c + 243.5))
    return max(0.0, 0.62199 * es / max(1000.0, p_pa - es))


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
    if requests is None:
        raise RuntimeError("requests package required for live ECCC SWOB-ML fetch")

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

    resp = requests.get(GEOMET_SWOB_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    # Select the single report closest to target_utc per unique station ID
    # (preferring 10-min averaged wind/hourly reports over 1-min reports when equidistant)
    best_per_stn: dict[str, tuple[float, int, dict[str, Any], float, float]] = {}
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
        dt_err = abs((obs_dt - target_utc).total_seconds()) if (target_utc is not None and obs_dt is not None) else 0.0
        is_minute = 1 if "minute" in str(props.get("id", "")).lower() else 0
        prev = best_per_stn.get(sid)
        if prev is None or (dt_err, is_minute) < (prev[0], prev[1]):
            best_per_stn[sid] = (dt_err, is_minute, props, lat, lon)

    rows: list[dict[str, Any]] = []
    for sid, (_dt_err, _is_min, props, lat, lon) in best_per_stn.items():
        p_pa = 101325.0
        p_val, p_uom, _ = _swob_val(props, ("stn_pres", "mslp"), min_qa=min_qa)
        if p_val is not None:
            p_cand = _pres_to_pa(p_val, p_uom)
            if 80000.0 <= p_cand <= 108000.0:
                p_pa = p_cand

        t_c, _, _ = _swob_val(props, ("air_temp",), min_qa=min_qa)
        t_valid = False
        if t_c is not None:
            t_k = t_c + 273.15
            if 210.0 <= t_k <= 330.0:
                t_valid = True
                rows.append({
                    "station_id": f"SWOB_{sid}", "lat": lat, "lon": lon, "z_m": 2.0,
                    "type": "T2m", "value": t_k, "error_std": 0.75, "land_mask": 1.0,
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
                    })

        wspd_val, wspd_uom, spd_key = _swob_val(
            props,
            ("avg_wnd_spd_10m_pst10mts", "avg_wnd_spd_10m_pst2mts", "avg_wnd_spd_10m_pst1mt", "wnd_spd"),
            min_qa=min_qa,
        )
        dir_keys = (
            ("avg_wnd_dir_10m_pst10mts", "avg_wnd_dir_10m_pst2mts", "avg_wnd_dir_10m_pst1mt", "wnd_dir")
            if spd_key != "avg_wnd_spd_10m_pst1mt"
            else ("avg_wnd_dir_10m_pst1mt", "avg_wnd_dir_10m_pst10mts", "wnd_dir")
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
                    })
                    rows.append({
                        "station_id": f"SWOB_{sid}", "lat": lat, "lon": lon, "z_m": 10.0,
                        "type": "V10m", "value": v10, "error_std": 1.5, "land_mask": 1.0,
                    })

    rows, _n_buddy = qc_surface_obs_rows(rows)
    return rows


def fetch_us_metar_obs(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    window_min: int = 35,
    timeout: int = 15,
    existing_coords: list[tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Fetch QA-filtered US/CA ASOS/AWOS METAR surface obs via NOAA AviationWeather.gov public JSON API.

    Tiles large continental bboxes into 6 parallel tiles to avoid API result caps (~2,000+ stations in <2 s),
    selects the single report closest to cycle_utc per ICAO station, deduplicates against SWOB-ML within 0.02 deg,
    and applies spatial buddy QC.
    """
    if requests is None:
        return []
    lat_min, lon_min, lat_max, lon_max = bbox
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else datetime.now(timezone.utc)
    end_dt = target_utc + timedelta(minutes=15)
    date_str = end_dt.strftime("%Y%m%d_%H%M%SZ")

    # Split wide continental bbox into <=6 tiles to avoid single-request station limits
    lat_edges = [lat_min, 40.0, lat_max] if (lat_max - lat_min > 16.0 and lat_min < 38.0 and lat_max > 42.0) else [lat_min, lat_max]
    lon_edges = [lon_min, -105.0, -85.0, lon_max] if (lon_max - lon_min > 30.0 and lon_min < -108.0 and lon_max > -82.0) else [lon_min, lon_max]
    tiles = [
        (lat_edges[j], lon_edges[i], lat_edges[j + 1], lon_edges[i + 1])
        for j in range(len(lat_edges) - 1) for i in range(len(lon_edges) - 1)
    ]

    def _fetch_tile(tb: tuple[float, float, float, float]) -> list[dict[str, Any]]:
        try:
            r = requests.get(
                AWC_METAR_API,
                params={"bbox": f"{tb[0]:.2f},{tb[1]:.2f},{tb[2]:.2f},{tb[3]:.2f}", "format": "json", "date": date_str, "hours": 1.25},
                timeout=timeout,
            )
            if r.status_code != 200 or not r.text.strip():
                return []
            data = r.json()
            return data if isinstance(data, list) else []
        except Exception:
            return []

    raw_items: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(6, len(tiles))) as ex:
        for batch in ex.map(_fetch_tile, tiles):
            raw_items.extend(batch)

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
        elev = float(item.get("elev") or 0.0)
        p_pa = 101325.0 * (1.0 - 2.25577e-5 * max(0.0, min(5000.0, elev))) ** 5.25588
        altim = item.get("altim")
        if altim is not None:
            try:
                a_v = float(altim)
                if 870.0 <= a_v <= 1080.0:
                    p_pa = a_v * 100.0 * (1.0 - 2.25577e-5 * max(0.0, min(5000.0, elev))) ** 5.25588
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


def fetch_ndbc_buoys(
    bbox: tuple[float, float, float, float],
    cycle_utc: datetime | None = None,
    max_age_min: int = 90,
) -> list[dict[str, Any]]:
    """Fetch NDBC / GLOS buoy observations (land_mask = 0.0), cycle-time filtered when cycle_utc is set."""
    if requests is None:
        raise RuntimeError("requests package required for live NDBC buoy fetch")

    lat_min, lon_min, lat_max, lon_max = bbox
    resp = requests.get(NDBC_LATEST_URL, timeout=30)
    resp.raise_for_status()
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None

    rows: list[dict[str, Any]] = []
    for line in resp.text.splitlines():
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        if len(toks) < 17:
            continue
        try:
            sid = toks[0]
            lat = float(toks[1])
            lon = float(toks[2])
        except ValueError:
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue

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
            except ValueError:
                pass

        def _flt(tok: str) -> float | None:
            if tok == "MM":
                return None
            try:
                return float(tok)
            except ValueError:
                return None

        wdir = _flt(toks[8])
        wspd = _flt(toks[9])
        pres = _flt(toks[14])
        atmp = _flt(toks[16])
        dewp = _flt(toks[18]) if len(toks) > 18 else None

        if atmp is not None and -50.0 <= atmp <= 50.0:
            rows.append({
                "station_id": f"BUOY_{sid}", "lat": lat, "lon": lon, "z_m": 2.0,
                "type": "T2m", "value": atmp + 273.15, "error_std": 0.6, "land_mask": 0.0, "time_s": time_s,
            })
        if dewp is not None and -50.0 <= dewp <= 40.0:
            p_pa = (pres * 100.0) if (pres is not None and 850.0 <= pres <= 1080.0) else 101325.0
            rows.append({
                "station_id": f"BUOY_{sid}", "lat": lat, "lon": lon, "z_m": 2.0,
                "type": "Q2m", "value": dewpoint_to_qv(dewp, p_pa), "error_std": 0.0007, "land_mask": 0.0, "time_s": time_s,
            })
        if wdir is not None and wspd is not None and 0.0 <= wspd <= 60.0:
            rad = math.radians(wdir)
            rows.append({
                "station_id": f"BUOY_{sid}", "lat": lat, "lon": lon, "z_m": 10.0,
                "type": "U10m", "value": -wspd * math.sin(rad), "error_std": 1.2, "land_mask": 0.0, "time_s": time_s,
            })
            rows.append({
                "station_id": f"BUOY_{sid}", "lat": lat, "lon": lon, "z_m": 10.0,
                "type": "V10m", "value": -wspd * math.cos(rad), "error_std": 1.2, "land_mask": 0.0, "time_s": time_s,
            })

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


def fetch_amdar_obs(
    bbox: tuple[float, float, float, float],
    hours_back: float = 1.5,
    cycle_utc: datetime | None = None,
    timeout: int = 12,
) -> list[dict[str, Any]]:
    """Fetch QA-filtered live North America aircraft reports (AviationWeather PIREP/AMDAR JSON API)."""
    if requests is None:
        raise RuntimeError("requests package required for live AMDAR fetch")
    lat_min, lon_min, lat_max, lon_max = bbox
    params = {
        "format": "json",
        "bbox": f"{lat_min:.2f},{lon_min:.2f},{lat_max:.2f},{lon_max:.2f}",
        "age": f"{hours_back:.1f}",
    }
    resp = requests.get(MADIS_AMDAR_API, params=params, timeout=timeout)
    resp.raise_for_status()
    raw = resp.json() if resp.text.strip() else []
    target_utc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else None
    recs: list[dict[str, Any]] = []
    for idx, item in enumerate(raw if isinstance(raw, list) else []):
        try:
            lat = float(item["lat"])
            lon = float(item["lon"])
            if abs(lat) < 1.0e-3 and abs(lon) < 1.0e-3:
                continue
            fl = float(item["fltlvl"]) * 100.0 if item.get("fltlvl") is not None else None
            if fl is None or not (3000.0 <= fl <= 45000.0):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        time_s = 0.0
        if target_utc is not None:
            ot = item.get("obsTime") or item.get("receiptTime")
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
        ac_raw = str(item.get("acType") or "AC").strip().replace(",", "_") or "AC"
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
    if requests is None or cycle_utc is None:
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
            r = requests.get(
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
