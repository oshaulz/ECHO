"""NOAA Public MADIS NetCDF observation parser and fetcher."""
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


def parse_radiosonde_levels(*args: Any, **kwargs: Any) -> Any:
    return _facade().parse_radiosonde_levels(*args, **kwargs)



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
    # Deduplicate across [H-1, H] hourly files AND metar+hfmetar by (station_id, type)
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
