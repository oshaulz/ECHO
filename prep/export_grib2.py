#!/usr/bin/env python3
"""ECHO NOAA HRRR/NOMADS-Compatible GRIB2 + .grib2.idx Exporter & Byte-Range Reader (SFE 2027).

Exports ECHO CF-1.10 NetCDF-4 forecast slices (`echo_v537_forecast.nc` / `echo_forecast.nc`) into:
  1. WMO FM 92 GRIB Edition 2 (`echo.t{HH}z.wrfsfcf{FF}.grib2`) with operational NOAA HRRR/UPP
     parameter codes (Discipline, Category, Parameter, Fixed Surfaces, Forecast / Interval PDT):
     - Full 30-variable surface, thermodynamic (including on-the-fly Bolton 1980 `DPT` & `RH` using
       dynamic `p_sfc_mean` when present), wind/gust, pressure (`PRMSL`, `PRES`), surface energy
       balance (`DSWRF`, `DLWRF`, `ULWRF`, `SHTFL`, `LHTFL`, `HPBL`), radar/severe (`REFC`, `REFD`,
       `MXUPHL`, `APCP`, `CAPE`, `CIN`, `PWAT`, `HAIL`, `SNOD`, `ASNOW`, `FRZR`), and simulated
       GOES-R ABI Band 13 Clean IR (`BRTMP:top of atmosphere`) diagnostic coverage.
     - Pure-Python/NumPy WMO GRIB2 binary encoder & decoder (Sections 0..8, LCC GDT 3.30,
       PDT 4.0 instantaneous & PDT 4.8 accumulation/maximum intervals, DRT 5.0 simple packing,
       Section 6 missing-value bitmap) with zero mandatory C-library dependencies.
  2. Exact NCEP/NOMADS `wgrib2 -s` colon-delimited byte-offset inventory (`*.grib2.idx`) compatible
     out-of-the-box with `Herbie`, `wgrib2`, `cfgrib`, `pygrib`, and HTTP `Range` subsetting, plus
     O(1) single-message byte-range query & extraction (`parse_grib2_idx`, `query_grib2_idx`,
     `read_grib2_field_by_idx`, `--inspect-idx`, `--extract`).
  3. Live mid-run streaming from chunked `3200 x 2560` NetCDF-4 files via
     `h5py.File(..., "r", locking=False)` (1 2D slice in RAM at a time, with `netCDF4`, `scipy`,
     and pure-Python NetCDF-3 fallbacks), `--leads` filtering, atomic `--drive-dir` `.part`
     Google Drive auto-save, and Cloudflare R2 / AWS S3 hourly uploader with `status.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
from typing import Any, Callable, Iterable, Sequence

import numpy as np

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

try:
    import hdf5plugin as _hdf5plugin  # type: ignore  # noqa: F401  # Registers HDF5 Zstd (32015) filter
except Exception:
    _hdf5plugin = None

try:
    import h5py as _h5py  # type: ignore
    HAS_H5PY = True
except Exception:
    _h5py = None
    HAS_H5PY = False

try:
    from netCDF4 import Dataset as _NC4Dataset  # type: ignore
except ImportError:
    _NC4Dataset = None

try:
    import eccodes as _eccodes  # type: ignore
    HAS_ECCODES = True
except Exception:
    _eccodes = None
    HAS_ECCODES = False

try:
    import pygrib as _pygrib  # type: ignore
    HAS_PYGRIB = True
except Exception:
    _pygrib = None
    HAS_PYGRIB = False

try:
    import boto3 as _boto3  # type: ignore
    HAS_BOTO3 = True
except Exception:
    _boto3 = None
    HAS_BOTO3 = False

_R_EARTH_ECHO_M = 6371229.0


# ============================================================================
# HRRR / UPP WMO GRIB2 Parameter Registry
# ============================================================================
@dataclass(frozen=True)
class GRIB2VarSpec:
    nc_candidates: tuple[str, ...]
    short_name: str
    level_desc: str
    discipline: int
    category: int
    parameter: int
    level_type: int
    level_value: int
    scale_factor: float = 1.0
    pdt_num: int = 0  # 0 = PDT 4.0 instantaneous, 8 = PDT 4.8 accumulation/max interval
    bits_per_value: int = 16
    second_level_type: int = 255
    second_level_value: int = 0
    stat_proc: int = 2  # WMO Code Table 4.10 for PDT 4.8: 1 = Accumulation, 2 = Maximum
    units: str = ""


HRRR_UPP_SPECS: tuple[GRIB2VarSpec, ...] = (
    # --- 2 m & 10 m Surface-Layer State & Derived Bolton (1980) Diagnostics ---
    GRIB2VarSpec(
        ("t2m_mean", "t2m"),
        "TMP", "2 m above ground", 0, 0, 0, 103, 2, units="K",
    ),
    GRIB2VarSpec(
        ("q2m_mean", "q2m"),
        "SPFH", "2 m above ground", 0, 1, 0, 103, 2, units="kg/kg",
    ),
    GRIB2VarSpec(
        ("td2m_mean", "td2m", "dpt2m_mean"),
        "DPT", "2 m above ground", 0, 0, 6, 103, 2, units="K",
    ),
    GRIB2VarSpec(
        ("rh2m_mean", "rh2m", "rh_2m_mean"),
        "RH", "2 m above ground", 0, 1, 1, 103, 2, units="%",
    ),
    GRIB2VarSpec(
        ("u10m_mean", "u10m"),
        "UGRD", "10 m above ground", 0, 2, 2, 103, 10, units="m/s",
    ),
    GRIB2VarSpec(
        ("v10m_mean", "v10m"),
        "VGRD", "10 m above ground", 0, 2, 3, 103, 10, units="m/s",
    ),
    # --- Surface Wind Gust, Pressure, Skin Temp, Snow SWE & Land Mask ---
    GRIB2VarSpec(
        ("gust_10m_mean", "swath_gust_10m_max", "swath_wind_max", "gust_10m_max_swath", "gust_10m"),
        "GUST", "surface", 0, 2, 22, 1, 0, units="m/s",
    ),
    GRIB2VarSpec(
        ("mslp_mean", "prmsl_mean", "mslp"),
        "PRMSL", "mean sea level", 0, 3, 1, 101, 0, units="Pa",
    ),
    GRIB2VarSpec(
        ("p_sfc_mean", "psfc_mean", "p_sfc", "psfc"),
        "PRES", "surface", 0, 3, 0, 1, 0, units="Pa",
    ),
    GRIB2VarSpec(
        ("t_skin_mean", "t_skin", "tskin_mean"),
        "TMP", "surface", 0, 0, 0, 1, 0, units="K",
    ),
    GRIB2VarSpec(
        ("snow_swe_mean", "snow_swe", "weasd_mean"),
        "WEASD", "surface", 0, 1, 13, 1, 0, units="kg/m^2",
    ),
    GRIB2VarSpec(
        ("land_mask", "landmask"),
        "LAND", "surface", 2, 0, 0, 1, 0, units="proportion",
    ),
    # --- Surface Energy Balance (SEB), Radiation & Planetary Boundary Layer ---
    GRIB2VarSpec(
        ("sw_down_mean", "sw_dn_mean", "sw_down", "dswrf_mean"),
        "DSWRF", "surface", 0, 4, 192, 1, 0, units="W/m^2",
    ),
    GRIB2VarSpec(
        ("lw_down_mean", "lw_dn_mean", "lw_down", "dlwrf_mean"),
        "DLWRF", "surface", 0, 5, 192, 1, 0, units="W/m^2",
    ),
    GRIB2VarSpec(
        ("olr_mean", "lw_up_toa_mean", "ulwrf_toa_mean", "olr"),
        "ULWRF", "top of atmosphere", 0, 5, 193, 8, 0, units="W/m^2",
    ),
    GRIB2VarSpec(
        ("hfx_mean", "shtfl_mean", "hfx"),
        "SHTFL", "surface", 0, 0, 11, 1, 0, units="W/m^2",
    ),
    GRIB2VarSpec(
        ("lhfx_mean", "lhtfl_mean", "lhfx"),
        "LHTFL", "surface", 0, 0, 10, 1, 0, units="W/m^2",
    ),
    GRIB2VarSpec(
        ("pblh_mean", "hpbl_mean", "pblh"),
        "HPBL", "surface", 0, 3, 196, 1, 0, units="m",
    ),
    # --- Radar, Updraft Helicity, QPF & Simulated GOES Band 13 Clean IR ---
    GRIB2VarSpec(
        ("dbz_comp_pmm", "dbz_comp_mean", "dbz_comp"),
        "REFC", "entire atmosphere", 0, 16, 196, 10, 0, units="dB",
    ),
    GRIB2VarSpec(
        ("dbz_1km_mean", "dbz_1km"),
        "REFD", "1000 m above ground", 0, 16, 195, 103, 1000, units="dB",
    ),
    GRIB2VarSpec(
        ("swath_uh_2_5_max", "uh_2_5_max_swath", "uh_2_5_mean", "uh_2_5"),
        "MXUPHL", "5000-2000 m above ground", 0, 7, 199, 103, 5000,
        pdt_num=8, second_level_type=103, second_level_value=2000, stat_proc=2, units="m^2/s^2",
    ),
    GRIB2VarSpec(
        ("precip_pmm", "rain_accum_mean", "precip_total_mean", "precip_total"),
        "APCP", "surface", 0, 1, 8, 1, 0,
        pdt_num=8, stat_proc=1, units="kg/m^2",
    ),
    GRIB2VarSpec(
        ("bt_ir103_mean", "bt_ir13_mean", "brtmp_toa_mean", "bt_ir103"),
        "BRTMP", "top of atmosphere", 3, 1, 14, 8, 0, units="K",
    ),
    # --- Convective Instability, Moisture & Winter / Hail Hazards ---
    GRIB2VarSpec(
        ("cape_mean", "cape"),
        "CAPE", "surface", 0, 7, 6, 1, 0, units="J/kg",
    ),
    GRIB2VarSpec(
        ("sbcin_mean", "cin_mean", "sbcin", "cin"),
        "CIN", "surface", 0, 7, 7, 1, 0, units="J/kg",
    ),
    GRIB2VarSpec(
        ("pwat_mm_mean", "pwat_mean", "pwat"),
        "PWAT", "entire atmosphere", 0, 1, 3, 10, 0, units="kg/m^2",
    ),
    GRIB2VarSpec(
        ("swath_hail_mm_max", "hail_diam_mm_max", "hail_diam_max_swath", "hail_diam_mean", "hail_diam_mm"),
        "HAIL", "surface", 0, 1, 31, 1, 0,
        scale_factor=0.001, pdt_num=8, stat_proc=2, units="m",
    ),
    GRIB2VarSpec(
        ("snow_depth_m_mean", "snow_depth_mean", "snow_depth", "snod_mean"),
        "SNOD", "surface", 0, 1, 11, 1, 0, scale_factor=1.0, units="m",
    ),
    GRIB2VarSpec(
        ("snow_accum_cm_mean", "snow_accum_mean", "snow_accum_cm", "asnow_cm_mean"),
        "ASNOW", "surface", 0, 1, 29, 1, 0,
        scale_factor=0.01, pdt_num=8, stat_proc=1, units="m",
    ),
    GRIB2VarSpec(
        ("fzra_accum_mm_mean", "fzra_accum_mean", "fzra_accum_mm"),
        "FRZR", "surface", 0, 1, 225, 1, 0,
        pdt_num=8, stat_proc=1, units="kg/m^2",
    ),
)

# Reverse WMO (discipline, category, parameter) -> NCEP/NOMADS short_name lookup
# Includes both NCEP local codes (192+) and standard WMO Master Table codes.
_WMO_PARAM_TO_SHORT_NAME: dict[tuple[int, int, int], str] = {
    **{(s.discipline, s.category, s.parameter): s.short_name for s in HRRR_UPP_SPECS},
    (0, 4, 7): "DSWRF",
    (0, 5, 3): "DLWRF",
    (0, 5, 4): "ULWRF",
    (0, 19, 3): "HPBL",
    (0, 4, 4): "BRTMP",
    (0, 5, 7): "BRTMP",
}


# ============================================================================
# Thermodynamic Derivations (Exact Bolton 1980 Vapor-Pressure Inversion & RH)
# ============================================================================
def estimate_psfc_pa_from_topo(
    h_topo_m: np.ndarray | None,
    shape: tuple[int, int],
    p0_pa: float = 101325.0,
) -> np.ndarray:
    """Standard-atmosphere hypsometric surface pressure [Pa] from terrain elevation h_topo [m]."""
    if h_topo_m is None:
        return np.full(shape, float(p0_pa), dtype=np.float64)
    h = np.asarray(h_topo_m, dtype=np.float64)
    h = np.where(np.isfinite(h), np.clip(h, -500.0, 9000.0), 0.0)
    return float(p0_pa) * np.power(np.maximum(0.1, 1.0 - 2.25577e-5 * h), 5.25588)


def normalize_pressure_pa(p_raw: np.ndarray) -> np.ndarray:
    """Ensure pressure array is in Pascals [Pa] (auto-converts hPa/mb if median < 2000)."""
    p = np.asarray(p_raw, dtype=np.float64)
    fp = p[np.isfinite(p) & (p > 0.0)]
    if fp.size > 0 and float(np.median(fp)) < 2000.0:
        return p * 100.0
    return p


def normalize_q2m_kgkg(q2m: np.ndarray, q_units: str | None = None) -> np.ndarray:
    """Ensure specific humidity is in SI [kg/kg] (auto-converts g/kg if needed)."""
    q = np.asarray(q2m, dtype=np.float64)
    is_g_per_kg = False
    if q_units:
        ul = q_units.lower().replace(" ", "")
        if ("g/kg" in ul or "gkg-1" in ul) and ("kg/kg" not in ul and "kgkg-1" not in ul):
            is_g_per_kg = True
    if not is_g_per_kg:
        fq = q[np.isfinite(q) & (q > 0.0)]
        if fq.size > 0 and float(np.percentile(fq, 95)) > 0.25:
            is_g_per_kg = True
    return q * 1.0e-3 if is_g_per_kg else q


def mixing_ratio_to_spfh_kgkg(r_kgkg: np.ndarray, q_units: str | None = None) -> np.ndarray:
    """Convert ECHO internal water-vapor mixing ratio r [kg/kg] (or [g/kg]) to WMO specific humidity q = r / (1 + r)."""
    r = normalize_q2m_kgkg(r_kgkg, q_units=q_units)
    out = np.full(r.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(r)
    if np.any(valid):
        rv = np.maximum(r[valid], 0.0)
        out[valid] = rv / (1.0 + rv)
    return out


def compute_td2m_bolton_k(
    q2m: np.ndarray,
    psfc_pa: np.ndarray,
    t2m_k: np.ndarray | None = None,
    q_units: str | None = None,
    *,
    is_mixing_ratio: bool = False,
) -> np.ndarray:
    """Derive 2 m dewpoint temperature [K] via exact Bolton (1980) Eq. (10) inversion.

    Given specific humidity `q2m` [kg/kg] (or [g/kg]) and surface pressure `psfc_pa` [Pa] (or [hPa]):
      w     = q / (1 - q)   (or w = q directly when `is_mixing_ratio=True`, e.g. ECHO internal q2m)
      e_hPa = (w * p_hPa) / (0.62198 + w)
      ln_r  = ln(e_hPa / 6.112)
      Td_C  = (243.5 * ln_r) / (17.67 - ln_r)
      Td_K  = Td_C + 273.15
    When `t2m_k` is provided, clamps supersaturation so `Td_K <= T2m_K`.
    """
    q_kg = normalize_q2m_kgkg(q2m, q_units=q_units)
    p_hpa = normalize_pressure_pa(psfc_pa) * 0.01
    if t2m_k is not None:
        q_kg, p_hpa, t2 = np.broadcast_arrays(q_kg, p_hpa, np.asarray(t2m_k, dtype=np.float64))
    else:
        q_kg, p_hpa = np.broadcast_arrays(q_kg, p_hpa)
        t2 = None

    valid = np.isfinite(q_kg) & np.isfinite(p_hpa) & (p_hpa > 50.0)
    td_k = np.full(q_kg.shape, np.nan, dtype=np.float64)
    if np.any(valid):
        qv = np.clip(q_kg[valid], 1.0e-7, 0.25)
        pv = p_hpa[valid]
        w = qv if is_mixing_ratio else (qv / np.maximum(1.0 - qv, 1.0e-9))
        e_hpa = np.maximum(1.0e-4, (w * pv) / (0.62198 + w))
        ln_r = np.log(e_hpa / 6.112)
        td_c = (243.5 * ln_r) / np.maximum(1.0e-6, 17.67 - ln_r)
        td_k[valid] = np.clip(td_c + 273.15, 150.0, 340.0)

    if t2 is not None:
        both = np.isfinite(td_k) & np.isfinite(t2)
        td_k[both] = np.minimum(td_k[both], t2[both])
    return td_k


def compute_rh2m_bolton_pct(
    t2m_k: np.ndarray,
    q2m: np.ndarray,
    psfc_pa: np.ndarray,
    q_units: str | None = None,
    *,
    is_mixing_ratio: bool = False,
) -> np.ndarray:
    """Derive 2 m relative humidity [%] (0..100) consistent with Bolton (1980) saturation vapor pressure.

    Pass `is_mixing_ratio=True` when `q2m` is ECHO's internal water-vapor mixing ratio r so `w = r`
    is used directly without double-converting via `r / (1 - r)` (#339).
    """
    t_k, q_kg, p_hpa = np.broadcast_arrays(
        np.asarray(t2m_k, dtype=np.float64),
        normalize_q2m_kgkg(q2m, q_units=q_units),
        normalize_pressure_pa(psfc_pa) * 0.01,
    )

    valid = np.isfinite(t_k) & np.isfinite(q_kg) & np.isfinite(p_hpa) & (t_k > 100.0) & (p_hpa > 50.0)
    rh = np.full(t_k.shape, np.nan, dtype=np.float64)
    if np.any(valid):
        tv_c = t_k[valid] - 273.15
        qv = np.clip(q_kg[valid], 0.0, 0.25)
        pv = p_hpa[valid]
        w = qv if is_mixing_ratio else (qv / np.maximum(1.0 - qv, 1.0e-9))
        e_hpa = (w * pv) / (0.62198 + w)
        es_hpa = 6.112 * np.exp((17.67 * tv_c) / np.maximum(1.0, tv_c + 243.5))
        rh[valid] = np.clip(100.0 * (e_hpa / np.maximum(1.0e-6, es_hpa)), 0.0, 100.0)
    return rh


def _resolve_surface_pressure_pa(
    get_field: Callable[[Sequence[str]], np.ndarray | None],
    shape: tuple[int, int],
    *,
    h_topo_m: np.ndarray | None = None,
    p_sfc_ref_pa: float = 101325.0,
) -> np.ndarray:
    """Resolve 2D surface pressure [Pa] from explicit p_sfc, mslp (+ topo), or hypsometric h_topo."""
    psfc = get_field(("p_sfc_mean", "psfc_mean", "p_sfc", "psfc"))
    if psfc is not None:
        return normalize_pressure_pa(psfc)
    topo = h_topo_m if h_topo_m is not None else get_field(("h_topo", "topo", "terrain", "orog"))
    mslp = get_field(("mslp_mean", "prmsl_mean", "mslp"))
    if mslp is not None:
        mslp_pa = normalize_pressure_pa(mslp)
        if topo is not None:
            h = np.where(np.isfinite(topo), np.clip(np.asarray(topo, dtype=np.float64), -500.0, 9000.0), 0.0)
            return mslp_pa * np.power(np.maximum(0.1, 1.0 - 2.25577e-5 * h), 5.25588)
        return mslp_pa
    return estimate_psfc_pa_from_topo(topo, shape, p0_pa=p_sfc_ref_pa)


# ============================================================================
# Pure-Python WMO FM 92 GRIB Edition 2 Binary Encoder, Decoder & Validator
# ============================================================================
def _encode_signed_u32(val: int) -> int:
    """WMO GRIB2 sign-magnitude 32-bit integer encoding (MSB = sign bit)."""
    if val < 0:
        return (1 << 31) | (abs(int(val)) & 0x7FFFFFFF)
    return int(val) & 0x7FFFFFFF


def _decode_signed_u32(u: int) -> int:
    """WMO GRIB2 sign-magnitude 32-bit integer decoding."""
    return -(int(u) & 0x7FFFFFFF) if (int(u) & 0x80000000) else int(u)


def _encode_signed_u16(val: int) -> int:
    """WMO GRIB2 sign-magnitude 16-bit integer encoding (MSB = sign bit)."""
    if val < 0:
        return (1 << 15) | (abs(int(val)) & 0x7FFF)
    return int(val) & 0x7FFF


def _decode_signed_u16(u: int) -> int:
    """WMO GRIB2 sign-magnitude 16-bit integer decoding."""
    return -(int(u) & 0x7FFF) if (int(u) & 0x8000) else int(u)


def _decode_signed_u8(u: int) -> int:
    """WMO GRIB2 sign-magnitude 8-bit integer decoding."""
    return -(int(u) & 0x7F) if (int(u) & 0x80) else int(u)


def _build_grib2_section1(cycle_utc: datetime) -> bytes:
    """Section 1: Identification Section (21 bytes, NCEP/ECHO center metadata)."""
    c = cycle_utc.astimezone(timezone.utc)
    body = struct.pack(
        ">HHBBBHBBBBBBB",
        7,    # Originating center (7 = US NCEP / HRRR-compatible)
        0,    # Sub-center
        2,    # Master tables version
        1,    # Local tables version
        1,    # Significance of reference time (1 = Start of forecast)
        c.year, c.month, c.day, c.hour, c.minute, c.second,
        0,    # Production status (0 = Operational)
        1,    # Type of processed data (1 = Forecast products)
    )
    return struct.pack(">IB", 5 + len(body), 1) + body


def _build_grib2_section3_lcc(
    ny: int,
    nx: int,
    *,
    lat1_deg: float = 30.0,
    lon1_deg: float = -100.0,
    lad_deg: float = 38.5,
    lov_deg: float = -97.5,
    latin1_deg: float = 38.5,
    latin2_deg: float = 38.5,
    dx_m: float = 2000.0,
    dy_m: float = 2000.0,
) -> bytes:
    """Section 3: Grid Definition Section — Template 3.30 (Lambert Conformal Conic, 81 bytes)."""
    lon1_pos = (lon1_deg % 360.0)
    lov_pos = (lov_deg % 360.0)
    # Exact WMO 81-byte GDT 3.30 layout (5 section hdr + 9 grid hdr + 67 template bytes)
    tmpl30 = struct.pack(
        ">BBIBIBIIIIIBIIIIBBIIII",
        6,                                          # Shape of Earth (6 = spherical 6,371,229 m)
        0, 0, 0, 0, 0, 0,                           # Radius / axes (unused for code 6)
        int(nx),                                    # Nx
        int(ny),                                    # Ny
        _encode_signed_u32(int(round(lat1_deg * 1e6))),
        int(round(lon1_pos * 1e6)) & 0xFFFFFFFF,
        48,                                         # Resolution & component flags (0x30: Di/DjGiven=1, Earth-relative u/v=0; P3-OUT1)
        _encode_signed_u32(int(round(lad_deg * 1e6))),
        int(round(lov_pos * 1e6)) & 0xFFFFFFFF,
        int(round(dx_m * 1e3)) & 0xFFFFFFFF,        # Dx [mm]
        int(round(dy_m * 1e3)) & 0xFFFFFFFF,        # Dy [mm]
        0,                                          # Projection center flag (North Pole)
        64,                                         # Scanning mode (+i, +j)
        _encode_signed_u32(int(round(latin1_deg * 1e6))),
        _encode_signed_u32(int(round(latin2_deg * 1e6))),
        _encode_signed_u32(int(round(-90.0 * 1e6))),
        0,
    )
    hdr = struct.pack(">BIBBH", 0, int(ny * nx), 0, 0, 30)
    body = hdr + tmpl30
    return struct.pack(">IB", 5 + len(body), 3) + body


def _infer_stat_proc(spec: GRIB2VarSpec) -> int:
    """Resolve WMO Code Table 4.10 statistical process (1 = Accumulation, 2 = Maximum)."""
    if spec.short_name in ("APCP", "FRZR", "ASNOW", "WEASD"):
        return 1
    return int(spec.stat_proc)


def _build_grib2_section4(
    spec: GRIB2VarSpec,
    lead_hr: int,
    cycle_utc: datetime | None = None,
    interval_start_hr: int = 0,
) -> bytes:
    """Section 4: Product Definition Section — Template 4.0 (34 B) or Template 4.8 (58 B)."""
    lead_i = int(max(0, lead_hr))
    h0 = int(max(0, min(interval_start_hr, lead_i)))
    use_pdt8 = (int(spec.pdt_num) == 8) and (lead_i > h0)
    pdt = 8 if use_pdt8 else 0
    fcst_time = h0 if use_pdt8 else lead_i

    hdr = struct.pack(">HH", 0, pdt)  # NV=0, PDT=4.0 or 4.8
    tmpl_core = struct.pack(
        ">BBBBBHBBIBBIBBI",
        int(spec.category),
        int(spec.parameter),
        2,   # Type of generating process (2 = Forecast)
        0,   # Background generating process
        83,  # Analysis/forecast generating process (83 = NOAA HRRR)
        0, 0,  # Hours/minutes cutoff
        1,   # Unit of time range (1 = Hour)
        fcst_time,
        int(spec.level_type),
        0,   # Scale factor of first fixed surface
        _encode_signed_u32(int(spec.level_value)),
        int(spec.second_level_type),
        0,   # Scale factor of second fixed surface
        _encode_signed_u32(int(spec.second_level_value)),
    )
    if not use_pdt8:
        body = hdr + tmpl_core
        return struct.pack(">IB", 5 + len(body), 4) + body

    cyc = (cycle_utc or datetime(2026, 1, 1, tzinfo=timezone.utc)).astimezone(timezone.utc)
    end_utc = cyc + timedelta(hours=lead_i)
    stat_code = _infer_stat_proc(spec)
    tmpl_pdt8_tail = struct.pack(
        ">HBBBBBBIBBBIBI",
        end_utc.year,
        end_utc.month,
        end_utc.day,
        end_utc.hour,
        end_utc.minute,
        end_utc.second,
        1,                     # n = 1 statistical time range specification
        0,                     # Number of missing values in statistical process
        stat_code,             # Table 4.10: 1 = Accumulation, 2 = Maximum
        2,                     # Table 4.11: Same start time of forecast, forecast time incremented
        1,                     # Unit of time for statistical range (1 = Hour)
        int(lead_i - h0),      # Length of statistical time range [hours]
        255,                   # Unit of time for increment between successive fields (continuous)
        0,                     # Time increment (0 = continuous integration)
    )
    body = hdr + tmpl_core + tmpl_pdt8_tail
    return struct.pack(">IB", 5 + len(body), 4) + body


def _pack_simple_drt50(values_2d: np.ndarray, bits_per_value: int = 16) -> tuple[bytes, bytes, bytes]:
    """Pack 2D float array using WMO DRT 5.0 simple packing (Sections 5, 6, 7).

    Emits a compact 6-byte Section 6 (`indicator=255`) when all grid points are finite,
    and an exact WMO 1-bit-per-gridpoint Section 6 bitmap (`indicator=0`) whenever any
    `NaN` / non-finite values are present.
    """
    flat = np.asarray(values_2d, dtype=np.float64).ravel()
    finite_mask = np.isfinite(flat)
    has_missing = not bool(np.all(finite_mask))
    valid_vals = flat[finite_mask] if has_missing else flat
    n_packed = int(valid_vals.size)
    bpv = 16 if bits_per_value not in (8, 16) else int(bits_per_value)

    if n_packed == 0:
        r_f32 = 0.0
        e_bin = 0
        packed = b""
        bpv_eff = 0
    else:
        vmin = float(np.min(valid_vals))
        vmax = float(np.max(valid_vals))
        # Align reference value R to exact IEEE-754 float32 <= vmin so q >= 0 everywhere
        r_f32 = float(struct.unpack(">f", struct.pack(">f", vmin))[0])
        if r_f32 > vmin and r_f32 != 0.0:
            r_f32 = float(np.nextafter(np.float32(r_f32), np.float32(-np.inf)))
        elif r_f32 > vmin:
            r_f32 = float(-np.finfo(np.float32).tiny)

        span = max(0.0, vmax - r_f32)
        max_q = (1 << bpv) - 1
        if span <= 1.0e-30:
            e_bin = 0
            packed = b""
            bpv_eff = 0
        else:
            e_bin = int(math.ceil(math.log2(span / float(max_q))))
            e_bin = int(np.clip(e_bin, -60, 60))
            scale = math.ldexp(1.0, -e_bin)  # 2^(-E)
            q = np.clip(np.rint((valid_vals - r_f32) * scale), 0, max_q)
            if bpv == 16:
                packed = q.astype(">u2").tobytes()
            else:
                packed = q.astype(">u1").tobytes()
            bpv_eff = bpv

    # Section 5 (21 bytes): Data Representation Template 5.0
    sec5_body = struct.pack(
        ">IHfHHBB",
        n_packed,
        0,  # DRT 5.0 = Simple Packing
        float(r_f32),
        _encode_signed_u16(e_bin),
        _encode_signed_u16(0),  # Decimal scale D = 0
        bpv_eff,
        0,  # Original field values = floating point
    )
    sec5 = struct.pack(">IB", 5 + len(sec5_body), 5) + sec5_body

    # Section 6: Bit-Map Section
    if has_missing:
        bmap_bytes = np.packbits(finite_mask.astype(np.uint8)).tobytes()
        sec6 = struct.pack(">IBB", 6 + len(bmap_bytes), 6, 0) + bmap_bytes
    else:
        sec6 = struct.pack(">IBB", 6, 6, 255)

    # Section 7: Data Section
    sec7 = struct.pack(">IB", 5 + len(packed), 7) + packed
    return sec5, sec6, sec7


def _normalize_grid_meta(grid_meta: dict[str, Any] | None) -> dict[str, float]:
    """Normalize LCC grid metadata dict accepting both `lat1_deg`/`lat1` and `dx_m`/`dx` keys."""
    gm = grid_meta or {}

    def _pick(keys: Sequence[str], default: float) -> float:
        for k in keys:
            if k in gm and gm[k] is not None:
                val = float(gm[k])
                if math.isfinite(val):
                    return val
        return float(default)

    lad = _pick(("lad_deg", "lad", "ref_lat"), 38.5)
    return {
        "lat1_deg": _pick(("lat1_deg", "lat1", "la1"), 30.0),
        "lon1_deg": _pick(("lon1_deg", "lon1", "lo1"), -100.0),
        "lad_deg": lad,
        "lov_deg": _pick(("lov_deg", "lov", "ref_lon"), -97.5),
        "latin1_deg": _pick(("latin1_deg", "latin1", "truelat1"), lad),
        "latin2_deg": _pick(("latin2_deg", "latin2", "truelat2"), lad),
        "dx_m": _pick(("dx_m", "dx"), 2000.0),
        "dy_m": _pick(("dy_m", "dy"), 2000.0),
    }


def encode_grib2_message_pure_python(
    values_2d: np.ndarray,
    spec: GRIB2VarSpec,
    cycle_utc: datetime,
    lead_hr: int,
    grid_meta: dict[str, float] | None = None,
    *,
    interval_start_hr: int = 0,
) -> bytes:
    """Encode one 2D field into a complete, self-contained WMO FM 92 GRIB2 message."""
    arr = np.asarray(values_2d, dtype=np.float64) * float(spec.scale_factor)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for GRIB2 encoding, got shape {arr.shape}")
    ny, nx = arr.shape
    gm = _normalize_grid_meta(grid_meta)
    sec1 = _build_grib2_section1(cycle_utc)
    sec3 = _build_grib2_section3_lcc(
        ny, nx,
        lat1_deg=gm["lat1_deg"],
        lon1_deg=gm["lon1_deg"],
        lad_deg=gm["lad_deg"],
        lov_deg=gm["lov_deg"],
        latin1_deg=gm["latin1_deg"],
        latin2_deg=gm["latin2_deg"],
        dx_m=gm["dx_m"],
        dy_m=gm["dy_m"],
    )
    sec4 = _build_grib2_section4(spec, lead_hr, cycle_utc=cycle_utc, interval_start_hr=interval_start_hr)
    sec5, sec6, sec7 = _pack_simple_drt50(arr, bits_per_value=spec.bits_per_value)
    sec8 = b"7777"
    total_len = 16 + len(sec1) + len(sec3) + len(sec4) + len(sec5) + len(sec6) + len(sec7) + len(sec8)
    sec0 = struct.pack(">4sHBBQ", b"GRIB", 0, int(spec.discipline), 2, total_len)
    return sec0 + sec1 + sec3 + sec4 + sec5 + sec6 + sec7 + sec8


def _format_level_desc_from_wmo(
    level_type: int,
    level_value: int | float,
    second_level_type: int = 255,
    second_level_value: int | float = 0,
) -> str:
    """Format WMO Code Table 4.5 fixed surface(s) into exact NCEP `wgrib2 -s` level string."""
    lt = int(level_type)
    lv = int(round(float(level_value)))
    slt = int(second_level_type)
    slv = int(round(float(second_level_value)))
    if lt == 1:
        return "surface"
    if lt == 8:
        return "top of atmosphere"
    if lt in (10, 200):
        return "entire atmosphere"
    if lt == 101:
        return "mean sea level"
    if lt == 103:
        if slt == 103:
            return f"{lv}-{slv} m above ground"
        return f"{lv} m above ground"
    if lt == 100:
        mb = int(round(float(level_value) / 100.0)) if float(level_value) >= 100.0 else lv
        return f"{mb} mb"
    return f"level_{lt}_{lv}"


def decode_grib2_message(raw_msg: bytes) -> dict[str, Any]:
    """Decode a single WMO FM 92 GRIB2 message into its 2D array + full WMO/HRRR metadata."""
    buf = memoryview(raw_msg)
    pos = bytes(buf[:64]).find(b"GRIB") if len(buf) > 64 else bytes(buf).find(b"GRIB")
    if pos < 0:
        pos = raw_msg.find(b"GRIB")
    if pos < 0 or len(raw_msg) - pos < 20:
        raise ValueError("No valid GRIB2 Section 0 header ('GRIB') found in buffer")

    magic, _res, discipline, edition, msg_len = struct.unpack_from(">4sHBBQ", raw_msg, pos)
    if magic != b"GRIB" or edition != 2:
        raise ValueError(f"Unsupported GRIB header magic={magic!r} edition={edition}")
    end = pos + int(msg_len)
    if end > len(raw_msg):
        raise ValueError(f"Truncated GRIB2 message: declared {msg_len} bytes, buffer has {len(raw_msg) - pos}")
    if raw_msg[end - 4 : end] != b"7777":
        raise ValueError("Missing WMO GRIB2 Section 8 '7777' trailer")

    cur = pos + 16
    sec8_start = end - 4
    cycle_utc = datetime(1970, 1, 1, tzinfo=timezone.utc)
    center = subcenter = master_ver = local_ver = 0
    grid_meta: dict[str, Any] = {}
    ny = nx = 0
    pdt_num = category = parameter = level_type = 0
    level_value = 0
    second_level_type = 255
    second_level_value = 0
    lead_hr = interval_start_hr = 0
    stat_proc: int | None = None
    n_packed_pts = drt_num = bpv = e_bin = d_dec = 0
    ref_val = 0.0
    bitmap_bytes: bytes | None = None
    sec7_payload = b""

    while cur < sec8_start:
        if cur + 5 > sec8_start:
            raise ValueError(f"Truncated GRIB2 section header at offset {cur}")
        slen = struct.unpack_from(">I", raw_msg, cur)[0]
        snum = raw_msg[cur + 4]
        if slen < 5 or cur + slen > sec8_start:
            raise ValueError(f"Invalid GRIB2 Section {snum} length {slen} at offset {cur}")
        sec = raw_msg[cur : cur + slen]
        cur += slen

        if snum == 1 and slen >= 21:
            (
                center, subcenter, master_ver, local_ver, _sig_ref,
                yr, mo, dy, hr, mn, sc, _prod_status, _data_type,
            ) = struct.unpack_from(">HHBBBHBBBBBBB", sec, 5)
            cycle_utc = datetime(yr, mo, dy, hr, mn, sc, tzinfo=timezone.utc)

        elif snum == 3 and slen >= 14:
            gdt_num = struct.unpack_from(">H", sec, 12)[0]
            if gdt_num == 30 and slen >= 73:
                nx_u, ny_u = struct.unpack_from(">II", sec, 30)
                nx, ny = int(nx_u), int(ny_u)
                lat1 = _decode_signed_u32(struct.unpack_from(">I", sec, 38)[0]) * 1.0e-6
                lon1 = _decode_signed_u32(struct.unpack_from(">I", sec, 42)[0]) * 1.0e-6
                lad = _decode_signed_u32(struct.unpack_from(">I", sec, 47)[0]) * 1.0e-6
                lov = _decode_signed_u32(struct.unpack_from(">I", sec, 51)[0]) * 1.0e-6
                dx_m = struct.unpack_from(">I", sec, 55)[0] * 1.0e-3
                dy_m = struct.unpack_from(">I", sec, 59)[0] * 1.0e-3
                scan_mode = int(sec[64])
                latin1 = _decode_signed_u32(struct.unpack_from(">I", sec, 65)[0]) * 1.0e-6
                latin2 = _decode_signed_u32(struct.unpack_from(">I", sec, 69)[0]) * 1.0e-6
                if lon1 > 180.0:
                    lon1 -= 360.0
                if lov > 180.0:
                    lov -= 360.0
                grid_meta = {
                    "gdt_num": 30,
                    "nx": nx,
                    "ny": ny,
                    "lat1_deg": lat1,
                    "lon1_deg": lon1,
                    "lad_deg": lad,
                    "lov_deg": lov,
                    "dx_m": dx_m,
                    "dy_m": dy_m,
                    "latin1_deg": latin1,
                    "latin2_deg": latin2,
                    "scan_mode": scan_mode,
                }
            elif gdt_num == 0 and slen >= 72:
                nx_u, ny_u = struct.unpack_from(">II", sec, 30)
                nx, ny = int(nx_u), int(ny_u)
                lat1 = _decode_signed_u32(struct.unpack_from(">I", sec, 46)[0]) * 1.0e-6
                lon1 = _decode_signed_u32(struct.unpack_from(">I", sec, 50)[0]) * 1.0e-6
                if lon1 > 180.0:
                    lon1 -= 360.0
                grid_meta = {"gdt_num": 0, "nx": nx, "ny": ny, "lat1_deg": lat1, "lon1_deg": lon1}

        elif snum == 4 and slen >= 34:
            _nv, pdt_num = struct.unpack_from(">HH", sec, 5)
            category = int(sec[9])
            parameter = int(sec[10])
            fcst_time = _decode_signed_u32(struct.unpack_from(">I", sec, 18)[0])
            level_type = int(sec[22])
            l_scale = _decode_signed_u8(sec[23])
            l_val = _decode_signed_u32(struct.unpack_from(">I", sec, 24)[0])
            level_value = int(round(l_val / (10.0 ** l_scale)))
            second_level_type = int(sec[28])
            sl_scale = _decode_signed_u8(sec[29])
            sl_val = _decode_signed_u32(struct.unpack_from(">I", sec, 30)[0])
            second_level_value = int(round(sl_val / (10.0 ** sl_scale)))
            if pdt_num == 8 and slen >= 58:
                stat_proc = int(sec[46])
                stat_len = int(struct.unpack_from(">I", sec, 49)[0])
                interval_start_hr = int(fcst_time)
                lead_hr = int(fcst_time + stat_len)
            else:
                interval_start_hr = int(fcst_time)
                lead_hr = int(fcst_time)

        elif snum == 5 and slen >= 20:
            n_packed_pts = int(struct.unpack_from(">I", sec, 5)[0])
            drt_num = int(struct.unpack_from(">H", sec, 9)[0])
            ref_val = float(struct.unpack_from(">f", sec, 11)[0])
            e_bin = _decode_signed_u16(struct.unpack_from(">H", sec, 15)[0])
            d_dec = _decode_signed_u16(struct.unpack_from(">H", sec, 17)[0])
            bpv = int(sec[19])

        elif snum == 6 and slen >= 6:
            bmap_ind = int(sec[5])
            if bmap_ind == 0:
                bitmap_bytes = sec[6:]

        elif snum == 7 and slen >= 5:
            sec7_payload = sec[5:]

    if ny <= 0 or nx <= 0:
        raise ValueError("GRIB2 message missing supported Section 3 grid dimensions (GDT 3.30 / 3.0)")
    if drt_num != 0:
        raise ValueError(f"Unsupported GRIB2 Section 5 Data Representation Template 5.{drt_num} (expected 5.0)")

    dec_factor = 10.0 ** (-d_dec)
    bin_scale = math.ldexp(1.0, e_bin) * dec_factor
    offset = ref_val * dec_factor

    if n_packed_pts == 0:
        unpacked = np.empty(0, dtype=np.float64)
    elif bpv == 0:
        unpacked = np.full(n_packed_pts, offset, dtype=np.float64)
    else:
        nbytes_need = (n_packed_pts * bpv + 7) // 8
        if len(sec7_payload) < nbytes_need:
            raise ValueError(
                f"Truncated GRIB2 Section 7 payload: need {nbytes_need} bytes, got {len(sec7_payload)}"
            )
        if bpv == 16:
            q_int = np.frombuffer(sec7_payload[: n_packed_pts * 2], dtype=">u2").astype(np.float64)
        elif bpv == 8:
            q_int = np.frombuffer(sec7_payload[:n_packed_pts], dtype=np.uint8).astype(np.float64)
        else:
            raw_u8 = np.frombuffer(sec7_payload[:nbytes_need], dtype=np.uint8)
            bits = np.unpackbits(raw_u8)[: n_packed_pts * bpv].reshape(n_packed_pts, bpv)
            weights = (1 << np.arange(bpv - 1, -1, -1, dtype=np.uint64)).astype(np.float64)
            q_int = (bits.astype(np.float64) * weights).sum(axis=1)
        unpacked = offset + q_int * bin_scale

    n_grid = ny * nx
    if bitmap_bytes is not None:
        bmask = np.unpackbits(np.frombuffer(bitmap_bytes, dtype=np.uint8))[:n_grid].astype(bool)
        n_true = int(np.sum(bmask))
        if len(unpacked) < n_true:
            raise ValueError(f"Bitmap specifies {n_true} valid points but Section 7 unpacked {len(unpacked)}")
        full = np.full(n_grid, np.nan, dtype=np.float64)
        full[bmask] = unpacked[:n_true]
        values_2d = full.reshape(ny, nx)
    else:
        if len(unpacked) != n_grid:
            raise ValueError(f"Grid size {n_grid} != unpacked value count {len(unpacked)}")
        values_2d = unpacked.reshape(ny, nx)

    short_name = _WMO_PARAM_TO_SHORT_NAME.get(
        (int(discipline), category, parameter),
        f"VAR_{discipline}_{category}_{parameter}",
    )
    level_desc = _format_level_desc_from_wmo(
        level_type, level_value, second_level_type, second_level_value,
    )
    if pdt_num == 8 and lead_hr > interval_start_hr:
        stat_word = {0: "ave", 1: "acc", 2: "max", 3: "min"}.get(stat_proc or 2, "max")
        fcst_str = f"{interval_start_hr}-{lead_hr} hour {stat_word} fcst"
    elif lead_hr == 0:
        fcst_str = "anl"
    else:
        fcst_str = f"{lead_hr} hour fcst"

    return {
        "values": values_2d,
        "ny": ny,
        "nx": nx,
        "discipline": int(discipline),
        "category": category,
        "parameter": parameter,
        "short_name": short_name,
        "level_type": level_type,
        "level_value": level_value,
        "second_level_type": second_level_type,
        "second_level_value": second_level_value,
        "level_desc": level_desc,
        "pdt_num": pdt_num,
        "stat_proc": stat_proc,
        "interval_start_hr": interval_start_hr,
        "lead_hr": lead_hr,
        "fcst_str": fcst_str,
        "cycle_utc": cycle_utc,
        "center": center,
        "subcenter": subcenter,
        "master_table_version": master_ver,
        "local_table_version": local_ver,
        "grid_meta": grid_meta,
        "packing": {
            "drt_num": drt_num,
            "bits_per_value": bpv,
            "ref_value": ref_val,
            "binary_scale_e": e_bin,
            "decimal_scale_d": d_dec,
            "has_bitmap": bitmap_bytes is not None,
            "msg_bytes": int(msg_len),
        },
    }


# ============================================================================
# Exact NOAA / NOMADS / Herbie .grib2.idx Formatter, Parser & Byte-Range Reader
# ============================================================================
def format_idx_line(
    msg_num: int,
    byte_offset: int,
    cycle_utc: datetime,
    spec: GRIB2VarSpec,
    lead_hr: int,
    *,
    interval_start_hr: int = 0,
) -> str:
    """Format one NOAA/HRRR NOMADS-compatible `wgrib2 -s` .grib2.idx inventory line."""
    d_stamp = cycle_utc.astimezone(timezone.utc).strftime("%Y%m%d%H")
    lead_i = int(lead_hr)
    h0 = int(max(0, min(interval_start_hr, lead_i)))
    if spec.pdt_num == 8 and lead_i > h0:
        stat_code = _infer_stat_proc(spec)
        stat_word = {0: "ave", 1: "acc", 2: "max", 3: "min"}.get(stat_code, "max")
        fcst_str = f"{h0}-{lead_i} hour {stat_word} fcst"
    elif lead_i == 0:
        fcst_str = "anl"
    else:
        fcst_str = f"{lead_i} hour fcst"
    return f"{int(msg_num)}:{int(byte_offset)}:d={d_stamp}:{spec.short_name}:{spec.level_desc}:{fcst_str}:"


class GRIB2IdxRecord(dict):
    """Parsed NOAA/NOMADS `.grib2.idx` inventory record supporting both dict and attribute access."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _resolve_grib_and_idx_paths(path_or_grib: str | Path, idx_path: str | Path | None = None) -> tuple[Path | None, Path]:
    p = Path(path_or_grib)
    if idx_path is not None:
        ip = Path(idx_path)
        gp = p if not str(p).endswith(".idx") else Path(str(p)[:-4])
        return (gp if gp.exists() else None), ip
    if str(p).endswith(".idx"):
        gp = Path(str(p)[:-4])
        return (gp if gp.exists() else None), p
    return (p if p.exists() else None), Path(str(p) + ".idx")


def parse_grib2_idx(
    idx_source: str | Path,
    *,
    total_bytes: int | None = None,
) -> list[GRIB2IdxRecord]:
    """Parse a NOAA/NOMADS/Herbie `.grib2.idx` file (or raw `.idx` text) into byte-range records.

    Accepts a `.grib2.idx` path, a `.grib2` path (auto-resolving `<path>.idx`), or raw multiline
    `.idx` text. Automatically populates `end_offset`, `length`, and `http_range` for every entry
    (including the final message whenever `total_bytes` is provided or the companion `.grib2` exists).
    """
    raw_text: str
    if isinstance(idx_source, Path) or (
        isinstance(idx_source, str) and "\n" not in idx_source and not idx_source.lstrip().startswith("1:")
    ):
        grib_p, idx_p = _resolve_grib_and_idx_paths(idx_source)
        raw_text = idx_p.read_text(encoding="utf-8")
        if total_bytes is None and grib_p is not None and grib_p.exists():
            total_bytes = int(grib_p.stat().st_size)
    else:
        raw_text = str(idx_source)

    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    parsed: list[GRIB2IdxRecord] = []
    for line_idx, ln in enumerate(lines):
        parts = ln.split(":")
        if len(parts) < 6:
            raise ValueError(f"Malformed GRIB2 .idx line {line_idx + 1}: {ln!r}")
        msg_num = int(float(parts[0]))
        byte_off = int(parts[1])
        d_tok = parts[2].strip()
        cycle_str = d_tok[2:] if d_tok.startswith("d=") else d_tok
        cyc_dt: datetime | None = None
        if len(cycle_str) == 10 and cycle_str.isdigit():
            cyc_dt = datetime.strptime(cycle_str, "%Y%m%d%H").replace(tzinfo=timezone.utc)
        short_name = parts[3].strip()
        level_desc = parts[4].strip()
        fcst_str = parts[5].strip()
        rec = GRIB2IdxRecord(
            msg_num=msg_num,
            byte_offset=byte_off,
            end_offset=None,
            length=None,
            http_range=f"bytes={byte_off}-",
            cycle_str=cycle_str,
            cycle_utc=cyc_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if cyc_dt else None,
            short_name=short_name,
            level_desc=level_desc,
            fcst_str=fcst_str,
            search_this=f":{short_name}:{level_desc}:{fcst_str}:",
            raw_line=ln,
        )
        parsed.append(rec)

    for i in range(len(parsed)):
        start_b = int(parsed[i]["byte_offset"])
        end_b: int | None
        if i + 1 < len(parsed):
            end_b = int(parsed[i + 1]["byte_offset"])
        elif total_bytes is not None:
            end_b = int(total_bytes)
        else:
            end_b = None

        if end_b is not None:
            if end_b < start_b:
                raise ValueError(f"Non-monotonic .idx byte offsets at entry {i + 1}: {start_b} -> {end_b}")
            parsed[i]["end_offset"] = end_b
            parsed[i]["length"] = end_b - start_b
            parsed[i]["http_range"] = f"bytes={start_b}-{max(start_b, end_b - 1)}"
    return parsed


def query_grib2_idx(
    idx_source: str | Path | Sequence[dict[str, Any]],
    pattern: str,
) -> list[GRIB2IdxRecord]:
    """Filter `.grib2.idx` entries using Herbie / `wgrib2` regex or substring matching.

    Examples of supported patterns:
      - `":TMP:2 m above ground:"` or `"TMP:2 m"`
      - `"DSWRF:surface"` or `":(DSWRF|DLWRF|ULWRF):"`
      - `"BRTMP"` or `"MXUPHL:5000-2000 m above ground"`
    """
    if isinstance(idx_source, (str, Path)):
        entries = parse_grib2_idx(idx_source)
    else:
        entries = [r if isinstance(r, GRIB2IdxRecord) else GRIB2IdxRecord(r) for r in idx_source]

    pat = str(pattern).strip()
    if not pat:
        return list(entries)

    try:
        rx = re.compile(pat, flags=re.IGNORECASE)
    except re.error:
        rx = None

    matches: list[GRIB2IdxRecord] = []
    pat_low = pat.lower()
    for rec in entries:
        hay = str(rec.get("raw_line") or rec.get("search_this") or "")
        if rx is not None:
            if rx.search(hay) or rx.search(str(rec.get("search_this", ""))):
                matches.append(rec)
        elif pat_low in hay.lower():
            matches.append(rec)
    return matches


def read_grib2_field_by_idx(
    grib_path: str | Path,
    pattern: str,
    *,
    idx_path: str | Path | None = None,
    as_array: bool = False,
) -> dict[str, Any] | np.ndarray:
    """Seek directly to `byte_offset` via `.grib2.idx` and read ONLY `next_offset - byte_offset` bytes.

    Decodes any single 2D field from a multi-hundred-MB `.grib2` file in O(1) I/O without scanning
    preceding or succeeding messages.
    """
    gpath = Path(grib_path)
    if not gpath.exists():
        raise FileNotFoundError(f"GRIB2 file not found: {gpath}")
    file_size = int(gpath.stat().st_size)
    _, ipath = _resolve_grib_and_idx_paths(gpath, idx_path=idx_path)
    if not ipath.exists():
        raise FileNotFoundError(f"Companion GRIB2 .idx file not found: {ipath}")

    entries = parse_grib2_idx(ipath, total_bytes=file_size)
    matches = query_grib2_idx(entries, pattern)
    if not matches:
        avail = ", ".join(f"{e['short_name']}:{e['level_desc']}" for e in entries)
        raise KeyError(f"No .grib2.idx entry matched pattern {pattern!r} in {ipath.name} (available: {avail})")

    target = matches[0]
    byte_offset = int(target["byte_offset"])
    read_len = target.get("length")

    with open(gpath, "rb") as fh:
        fh.seek(byte_offset)
        if read_len is not None:
            n_to_read = int(read_len)
            raw_msg = fh.read(n_to_read)
            bytes_read = len(raw_msg)
        else:
            sec0 = fh.read(16)
            if len(sec0) < 16:
                raise ValueError(f"Truncated GRIB2 Section 0 at offset {byte_offset}")
            msg_len = int(struct.unpack_from(">Q", sec0, 8)[0])
            rest = fh.read(msg_len - 16)
            raw_msg = sec0 + rest
            bytes_read = len(raw_msg)

    decoded = decode_grib2_message(raw_msg)
    if as_array:
        return decoded["values"]

    decoded["byte_offset"] = byte_offset
    decoded["bytes_read"] = bytes_read
    decoded["raw_bytes"] = raw_msg
    decoded["idx_entry"] = target
    return decoded


def validate_grib2_file(grib_path: str | Path, idx_path: str | Path | None = None) -> dict[str, Any]:
    """Structurally validate every WMO GRIB2 message in `grib_path` and verify `.idx` byte offsets."""
    data = Path(grib_path).read_bytes()
    n_bytes = len(data)
    pos = 0
    offsets: list[int] = []
    lengths: list[int] = []
    disciplines: list[int] = []

    while pos < n_bytes:
        if pos + 16 > n_bytes:
            raise ValueError(f"Truncated GRIB2 Section 0 at offset {pos}")
        magic, _res, disc, edition, msg_len = struct.unpack(">4sHBBQ", data[pos : pos + 16])
        if magic != b"GRIB":
            raise ValueError(f"Invalid GRIB2 magic {magic!r} at offset {pos}")
        if edition != 2:
            raise ValueError(f"Expected GRIB edition 2, got {edition} at offset {pos}")
        if msg_len < 20 or pos + msg_len > n_bytes:
            raise ValueError(f"Invalid GRIB2 message length {msg_len} at offset {pos} (file size {n_bytes})")
        trailer = data[pos + msg_len - 4 : pos + msg_len]
        if trailer != b"7777":
            raise ValueError(f"Missing '7777' GRIB2 terminator at end of message offset {pos}")
        offsets.append(pos)
        lengths.append(int(msg_len))
        disciplines.append(int(disc))
        pos += int(msg_len)

    idx_verified = False
    idx_entries = 0
    if idx_path is not None:
        parsed = parse_grib2_idx(Path(idx_path), total_bytes=n_bytes)
        idx_entries = len(parsed)
        if idx_entries != len(offsets):
            raise ValueError(f".idx line count ({idx_entries}) != GRIB2 message count ({len(offsets)})")
        for i, rec in enumerate(parsed):
            if int(rec["msg_num"]) != i + 1:
                raise ValueError(f".idx msg_num mismatch at line {i + 1}: got {rec['msg_num']}, expected {i + 1}")
            if int(rec["byte_offset"]) != offsets[i]:
                raise ValueError(
                    f".idx offset mismatch at msg {i + 1}: idx={rec['byte_offset']} vs actual={offsets[i]}"
                )
            if int(rec["length"]) != lengths[i]:
                raise ValueError(
                    f".idx length mismatch at msg {i + 1}: idx={rec['length']} vs actual={lengths[i]}"
                )
        if sum(int(r["length"]) for r in parsed) != n_bytes:
            raise ValueError(".idx message byte lengths do not sum to exact GRIB2 file size")
        idx_verified = True

    return {
        "valid": True,
        "n_messages": len(offsets),
        "total_bytes": n_bytes,
        "offsets": offsets,
        "lengths": lengths,
        "disciplines": disciplines,
        "idx_verified": idx_verified,
        "idx_entries": idx_entries,
    }


# ============================================================================
# Streaming NetCDF-4 / HDF5 (`h5py locking=False`) + NC3 Reader & LCC Extractor
# ============================================================================
def _unwrap_attr(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        if val.size == 1:
            val = val.flat[0]
        else:
            return val
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="ignore").strip("\x00 ").strip()
    if isinstance(val, np.generic):
        return val.item()
    return val


def _parse_utc_timestamp(raw: str) -> datetime:
    s = str(raw).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _great_circle_dist_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(0.5 * dp) ** 2 + math.cos(p1) * math.cos(p2) * (math.sin(0.5 * dl) ** 2)
    return 2.0 * _R_EARTH_ECHO_M * math.asin(min(1.0, math.sqrt(max(0.0, a))))


class _StreamingPureNC3Reader:
    """Seek-based pure-Python NetCDF-3 Classic / 64-bit Offset reader (1 2D slice at a time)."""

    _TYPES = {1: ("b", 1), 2: ("c", 1), 3: (">i2", 2), 4: (">i4", 4), 5: (">f4", 4), 6: (">f8", 8)}

    def __init__(self, path: Path) -> None:
        self._fh = open(path, "rb")
        magic = self._fh.read(4)
        if len(magic) < 4 or magic[:3] != b"CDF" or magic[3] not in (1, 2):
            self._fh.close()
            raise ValueError(f"{path} is not a NetCDF-3 Classic/64-bit file")
        self._v64 = magic[3] == 2
        self._numrecs = self._u32()
        self.dims: dict[str, int] = {}
        self._dim_list: list[tuple[str, int]] = []
        self.attrs: dict[str, Any] = {}
        self.vars: dict[str, dict[str, Any]] = {}
        self._rec_stride = 0
        self._parse_header()

    def close(self) -> None:
        if getattr(self, "_fh", None) is not None:
            self._fh.close()

    def _u32(self) -> int:
        return int(struct.unpack(">I", self._fh.read(4))[0])

    def _u64(self) -> int:
        return int(struct.unpack(">Q", self._fh.read(8))[0])

    def _pad(self, n: int) -> None:
        r = n % 4
        if r:
            self._fh.seek(4 - r, os.SEEK_CUR)

    def _read_str(self) -> str:
        n = self._u32()
        s = self._fh.read(n).decode("utf-8", errors="ignore")
        self._pad(n)
        return s

    def _read_attrs(self) -> dict[str, Any]:
        tag = self._u32()
        n = self._u32()
        out: dict[str, Any] = {}
        if tag == 0 or n == 0:
            return out
        for _ in range(n):
            name = self._read_str()
            nc_type = self._u32()
            nelems = self._u32()
            dt_str, esz = self._TYPES[nc_type]
            raw = self._fh.read(nelems * esz)
            self._pad(nelems * esz)
            if nc_type == 2:
                out[name] = raw.decode("utf-8", errors="ignore").rstrip("\x00")
            else:
                arr = np.frombuffer(raw, dtype=dt_str)
                out[name] = arr[0].item() if arr.size == 1 else arr.copy()
        return out

    def _parse_header(self) -> None:
        tag = self._u32()
        n = self._u32()
        if tag == 10:
            for _ in range(n):
                dname = self._read_str()
                dlen = self._u32()
                self.dims[dname] = dlen
                self._dim_list.append((dname, dlen))
        self.attrs = self._read_attrs()
        tag = self._u32()
        n = self._u32()
        rec_stride = 0
        if tag == 11:
            for _ in range(n):
                vname = self._read_str()
                nd = self._u32()
                dim_ids = [self._u32() for _ in range(nd)]
                vattrs = self._read_attrs()
                nc_type = self._u32()
                vsize = self._u32()
                begin = self._u64() if self._v64 else self._u32()
                is_rec = bool(dim_ids and self._dim_list[dim_ids[0]][1] == 0)
                shape = tuple(
                    self._numrecs if self._dim_list[i][1] == 0 else self._dim_list[i][1]
                    for i in dim_ids
                )
                dim_names = tuple(self._dim_list[i][0] for i in dim_ids)
                if is_rec:
                    rec_stride += vsize
                self.vars[vname] = {
                    "shape": shape,
                    "dims": dim_names,
                    "nc_type": nc_type,
                    "vsize": vsize,
                    "begin": begin,
                    "is_rec": is_rec,
                    "attrs": vattrs,
                }
        self._rec_stride = rec_stride

    def read_slice(self, name: str, t_idx: int | None = None) -> np.ndarray:
        meta = self.vars[name]
        dt_str, esz = self._TYPES[meta["nc_type"]]
        shape = meta["shape"]
        if not meta["is_rec"]:
            if t_idx is not None and len(shape) >= 2:
                sub_shape = shape[1:]
                sub_count = int(np.prod(sub_shape))
                self._fh.seek(meta["begin"] + int(t_idx) * sub_count * esz)
                raw = self._fh.read(sub_count * esz)
                return np.frombuffer(raw, dtype=dt_str).reshape(sub_shape).copy()
            count = int(np.prod(shape)) if shape else 1
            self._fh.seek(meta["begin"])
            raw = self._fh.read(count * esz)
            return np.frombuffer(raw, dtype=dt_str).reshape(shape).copy()
        sub_shape = shape[1:]
        sub_count = int(np.prod(sub_shape)) if sub_shape else 1
        if t_idx is not None:
            self._fh.seek(meta["begin"] + int(t_idx) * self._rec_stride)
            raw = self._fh.read(sub_count * esz)
            return np.frombuffer(raw, dtype=dt_str).reshape(sub_shape).copy()
        out = np.empty(shape, dtype=dt_str)
        for ti in range(shape[0]):
            self._fh.seek(meta["begin"] + ti * self._rec_stride)
            raw = self._fh.read(sub_count * esz)
            out[ti] = np.frombuffer(raw, dtype=dt_str).reshape(sub_shape)
        return out


class _ForecastNetCDFStream:
    """Low-RAM streaming NetCDF reader prioritizing `h5py(locking=False)` for live mid-run files."""

    def __init__(
        self,
        path: str | Path,
        *,
        dataset_cls: Any = None,
        h5py_module: Any = None,
    ) -> None:
        self.path = Path(path)
        self.backend: str = ""
        self._handle: Any = None
        self.global_attrs: dict[str, Any] = {}
        self.var_names: list[str] = []
        self._open(dataset_cls=dataset_cls, h5py_module=h5py_module)

    def _open(self, *, dataset_cls: Any = None, h5py_module: Any = None) -> None:
        # 1. Explicit dataset_cls override (e.g. _FakeNCDataset in unit tests or custom netCDF4 wrapper)
        if dataset_cls is not None:
            ds = dataset_cls(str(self.path), "r")
            self.backend = "dataset_cls"
            self._handle = ds
            self.global_attrs = self._collect_nc4_like_attrs(ds)
            self.var_names = list(ds.variables.keys())
            return

        with open(self.path, "rb") as mf:
            magic = mf.read(8)
        is_nc3 = magic[:3] == b"CDF"

        # 2. Live mid-run NetCDF-4 / HDF5 via h5py(..., locking=False)
        h5_mod = h5py_module if h5py_module is not None else _h5py
        if not is_nc3 and h5_mod is not None:
            try:
                try:
                    h5 = h5_mod.File(str(self.path), "r", locking=False)
                except TypeError:
                    h5 = h5_mod.File(str(self.path), "r")
                self.backend = "h5py"
                self._handle = h5
                self.global_attrs = {str(k): _unwrap_attr(v) for k, v in h5.attrs.items()}
                self.var_names = [
                    str(k) for k in h5.keys()
                    if hasattr(h5[k], "shape") and not str(k).startswith("_NCProperties")
                ]
                return
            except Exception:
                if h5py_module is not None:
                    raise

        # 3. netCDF4 C-extension fallback
        if _NC4Dataset is not None:
            try:
                ds = _NC4Dataset(str(self.path), "r")
                self.backend = "netCDF4"
                self._handle = ds
                self.global_attrs = self._collect_nc4_like_attrs(ds)
                self.var_names = list(ds.variables.keys())
                return
            except Exception:
                pass

        # 4. NetCDF-3 fallbacks: scipy.io.netcdf_file -> streaming pure-Python NC3 reader
        if is_nc3:
            try:
                from scipy.io import netcdf_file  # type: ignore
                sf = netcdf_file(str(self.path), "r", mmap=False)
                self.backend = "scipy"
                self._handle = sf
                self.global_attrs = {str(k): _unwrap_attr(v) for k, v in sf._attributes.items()}
                self.var_names = list(sf.variables.keys())
                return
            except Exception:
                pass
            nc3 = _StreamingPureNC3Reader(self.path)
            self.backend = "pure_nc3"
            self._handle = nc3
            self.global_attrs = {str(k): _unwrap_attr(v) for k, v in nc3.attrs.items()}
            self.var_names = list(nc3.vars.keys())
            return

        raise RuntimeError(
            f"Cannot open {self.path}: install h5py (recommended, with hdf5plugin) or netCDF4."
        )

    @staticmethod
    def _collect_nc4_like_attrs(ds: Any) -> dict[str, Any]:
        attrs: dict[str, Any] = {}
        if hasattr(ds, "ncattrs"):
            for k in ds.ncattrs():
                attrs[str(k)] = _unwrap_attr(getattr(ds, k))
        else:
            for k, v in getattr(ds, "__dict__", {}).items():
                if not k.startswith("_") and k not in ("dimensions", "variables"):
                    attrs[str(k)] = _unwrap_attr(v)
        return attrs

    def close(self) -> None:
        if self._handle is not None and hasattr(self._handle, "close"):
            try:
                self._handle.close()
            except Exception:
                pass
        self._handle = None

    def __enter__(self) -> "_ForecastNetCDFStream":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def find_var(self, candidates: Sequence[str]) -> str | None:
        vset = set(self.var_names)
        for c in candidates:
            if c in vset:
                return c
        return None

    def var_shape(self, name: str) -> tuple[int, ...]:
        if self.backend == "h5py":
            return tuple(int(x) for x in self._handle[name].shape)
        if self.backend in ("netCDF4", "dataset_cls"):
            v = self._handle.variables[name]
            if hasattr(v, "shape"):
                return tuple(int(x) for x in v.shape)
            if hasattr(v, "_data") and v._data is not None:
                return tuple(int(x) for x in v._data.shape)
            return tuple(int(x) for x in np.asarray(v[:]).shape)
        if self.backend == "scipy":
            return tuple(int(x) for x in self._handle.variables[name].data.shape)
        return tuple(int(x) for x in self._handle.vars[name]["shape"])

    def var_ndim(self, name: str) -> int:
        return len(self.var_shape(name))

    def var_attr(self, name: str, attr_key: str, default: Any = None) -> Any:
        try:
            if self.backend == "h5py":
                val = self._handle[name].attrs.get(attr_key, default)
            elif self.backend in ("netCDF4", "dataset_cls"):
                val = getattr(self._handle.variables[name], attr_key, default)
            elif self.backend == "scipy":
                val = self._handle.variables[name]._attributes.get(attr_key, default)
            else:
                val = self._handle.vars[name]["attrs"].get(attr_key, default)
            return _unwrap_attr(val)
        except Exception:
            return default

    def read_var_slice(
        self,
        name: str,
        t_idx: int | None = None,
        *,
        mask_fill: bool = True,
        stride: int = 1,
    ) -> np.ndarray:
        """Read ONLY a single 1D/2D slice (`var[t_idx]` for 3D time-varying fields) into memory."""
        s = int(stride)
        if s < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        ndim = self.var_ndim(name)
        use_t = t_idx is not None and ndim == 3
        if self.backend == "h5py":
            raw = self._handle[name][int(t_idx)] if use_t else self._handle[name][:]
            if s > 1 and getattr(raw, "ndim", 0) == 2:
                raw = raw[::s, ::s]
            arr = np.asarray(raw, dtype=np.float64)
        elif self.backend in ("netCDF4", "dataset_cls"):
            v = self._handle.variables[name]
            raw = v[int(t_idx)] if use_t else v[:]
            if s > 1 and getattr(raw, "ndim", 0) == 2:
                raw = raw[::s, ::s]
            if np.ma.isMaskedArray(raw):
                arr = np.asarray(raw.filled(np.nan), dtype=np.float64)
            else:
                arr = np.asarray(raw, dtype=np.float64)
        elif self.backend == "scipy":
            data = self._handle.variables[name].data
            raw = data[int(t_idx)] if use_t else data
            if s > 1 and getattr(raw, "ndim", 0) == 2:
                raw = raw[::s, ::s]
            arr = np.asarray(raw, dtype=np.float64)
        else:
            raw = self._handle.read_slice(name, t_idx=int(t_idx) if use_t else None)
            if s > 1 and getattr(raw, "ndim", 0) == 2:
                raw = raw[::s, ::s]
            arr = np.asarray(raw, dtype=np.float64)

        if mask_fill and arr.ndim >= 2:
            fv = self.var_attr(name, "_FillValue", None)
            if fv is not None:
                try:
                    fv_f = float(fv)
                    if math.isfinite(fv_f):
                        arr = np.where(np.isclose(arr, fv_f, atol=1.0e-4), np.nan, arr)
                except Exception:
                    pass
            arr = np.where(np.isclose(arr, -999.0, atol=1.0e-4) | (arr <= -9990.0), np.nan, arr)
        return arr

    def read_point(self, name: str, j: int, i: int) -> float:
        """Read a single scalar `(j, i)` or `(j,)` coordinate element without loading a full 2D grid."""
        sh = self.var_shape(name)
        if self.backend == "h5py":
            val = self._handle[name][j, i] if len(sh) == 2 else self._handle[name][j]
            return float(np.asarray(val).item())
        arr = self.read_var_slice(name, mask_fill=False)
        return float(arr[j, i]) if arr.ndim == 2 else float(arr[j])

    def infer_cycle_utc(self) -> datetime:
        for key in (
            "valid_time_init_utc",
            "valid_time_utc",
            "init_time_utc",
            "init_utc",
            "start_utc",
            "simulation_start_date",
        ):
            raw = self.global_attrs.get(key)
            if raw:
                try:
                    return _parse_utc_timestamp(str(raw))
                except Exception:
                    pass
        return datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    def read_times_s(self) -> np.ndarray:
        tvar = self.find_var(("time_s", "time", "forecast_time"))
        if tvar is not None:
            raw = self.read_var_slice(tvar, mask_fill=False).astype(np.float64).ravel()
            if raw.size > 0 and np.all(np.isfinite(raw)):
                return raw
        for v in self.var_names:
            sh = self.var_shape(v)
            if len(sh) == 3:
                return np.arange(sh[0], dtype=np.float64) * 3600.0
        return np.array([0.0], dtype=np.float64)

    def extract_lcc_grid_meta(self) -> dict[str, float]:
        """Auto-extract LCC projection metadata from global attributes and/or `lat, lon` arrays."""
        ga = self.global_attrs
        has_lat = "lat" in self.var_names
        has_lon = "lon" in self.var_names

        lat1_deg = float(ga.get("lat1_deg", ga.get("lat1", 30.0)))
        lon1_deg = float(ga.get("lon1_deg", ga.get("lon1", -100.0)))
        center_lat: float | None = None
        center_lon: float | None = None
        est_dx_m: float | None = None
        est_dy_m: float | None = None

        if has_lat and has_lon:
            lat_sh = self.var_shape("lat")
            lon_sh = self.var_shape("lon")
            if len(lat_sh) == 2 and len(lon_sh) == 2 and lat_sh[0] >= 1 and lat_sh[1] >= 1:
                ny, nx = lat_sh
                lat1_deg = self.read_point("lat", 0, 0)
                lon1_deg = self.read_point("lon", 0, 0)
                jc, ic = ny // 2, nx // 2
                center_lat = self.read_point("lat", jc, ic)
                center_lon = self.read_point("lon", jc, ic)
                if nx >= 2 and ("dx_m" not in ga and "dx" not in ga):
                    ic1 = min(nx - 1, ic + 1)
                    ic0 = max(0, ic1 - 1)
                    if ic1 > ic0:
                        est_dx_m = _great_circle_dist_m(
                            self.read_point("lat", jc, ic0), self.read_point("lon", jc, ic0),
                            self.read_point("lat", jc, ic1), self.read_point("lon", jc, ic1),
                        )
                if ny >= 2 and ("dy_m" not in ga and "dy" not in ga):
                    jc1 = min(ny - 1, jc + 1)
                    jc0 = max(0, jc1 - 1)
                    if jc1 > jc0:
                        est_dy_m = _great_circle_dist_m(
                            self.read_point("lat", jc0, ic), self.read_point("lon", jc0, ic),
                            self.read_point("lat", jc1, ic), self.read_point("lon", jc1, ic),
                        )
            elif len(lat_sh) == 1 and len(lon_sh) == 1 and lat_sh[0] >= 1 and lon_sh[0] >= 1:
                ny, nx = lat_sh[0], lon_sh[0]
                lat1_deg = self.read_point("lat", 0, 0)
                lon1_deg = self.read_point("lon", 0, 0)
                center_lat = self.read_point("lat", ny // 2, 0)
                center_lon = self.read_point("lon", nx // 2, 0)
                if nx >= 2 and ("dx_m" not in ga and "dx" not in ga):
                    est_dx_m = _great_circle_dist_m(
                        center_lat, self.read_point("lon", max(0, nx // 2 - 1), 0),
                        center_lat, self.read_point("lon", min(nx - 1, max(0, nx // 2 - 1) + 1), 0),
                    )
                if ny >= 2 and ("dy_m" not in ga and "dy" not in ga):
                    est_dy_m = _great_circle_dist_m(
                        self.read_point("lat", max(0, ny // 2 - 1), 0), center_lon,
                        self.read_point("lat", min(ny - 1, max(0, ny // 2 - 1) + 1), 0), center_lon,
                    )

        lad_default = center_lat if center_lat is not None else 38.5
        lov_default = center_lon if center_lon is not None else -97.5
        lov_deg = float(ga.get("lov_deg", ga.get("ref_lon", ga.get("stand_lon", ga.get("cen_lon", lov_default)))))
        latin1_deg = float(ga.get("latin1_deg", ga.get("truelat1", ga.get("ref_lat", ga.get("cen_lat", lad_default)))))
        latin2_deg = float(ga.get("latin2_deg", ga.get("truelat2", latin1_deg)))
        # P3-OUT1: WMO GDT 3.30 requires m(LaD) == 1.0 where Dx/Dy are defined, so LaD = Latin1
        # (unless explicitly provided via lad_deg), never ref_lat between secant parallels!
        lad_deg = float(ga.get("lad_deg", latin1_deg))
        dx_m = float(ga.get("dx_m", ga.get("dx", est_dx_m if est_dx_m is not None else 2000.0)))
        dy_m = float(ga.get("dy_m", ga.get("dy", est_dy_m if est_dy_m is not None else dx_m)))

        if lon1_deg > 180.0:
            lon1_deg -= 360.0
        if lov_deg > 180.0:
            lov_deg -= 360.0

        return {
            "lat1_deg": lat1_deg,
            "lon1_deg": lon1_deg,
            "lad_deg": lad_deg,
            "lov_deg": lov_deg,
            "latin1_deg": latin1_deg,
            "latin2_deg": latin2_deg,
            "dx_m": dx_m,
            "dy_m": dy_m,
        }


# ============================================================================
# Google Drive Atomic Auto-Save & `--leads` Parsing
# ============================================================================
def parse_leads_arg(leads_arg: str | Sequence[int] | None) -> set[int] | None:
    """Parse `--leads` (e.g. `'0,3,6,9,12,15,18'`, `'f00,f06'`, `'0-18:3'`, or `'all'`) -> set of hours."""
    if leads_arg is None:
        return None
    if not isinstance(leads_arg, str):
        return {int(x) for x in leads_arg}
    s = leads_arg.strip()
    if not s or s.lower() == "all":
        return None
    out: set[int] = set()
    for tok in s.split(","):
        t = tok.strip().lower()
        if not t:
            continue
        if t.startswith("f"):
            t = t[1:]
        if "-" in t and not t.startswith("-"):
            rng_part, *step_part = t.split(":")
            a_str, b_str = rng_part.split("-", 1)
            step = int(step_part[0]) if step_part else 1
            for h in range(int(a_str), int(b_str) + 1, max(1, step)):
                out.add(h)
        else:
            out.add(int(t))
    return out


def resolve_drive_dir(drive_arg: str | Path | None, cycle_utc: datetime | None = None) -> Path | None:
    """Resolve `--drive-dir` (`'auto'` detects mounted `/content/drive/MyDrive`; `'none'` disables)."""
    if drive_arg is None:
        return None
    s = str(drive_arg).strip()
    if not s or s.lower() in ("none", "off", "false", "0"):
        return None
    if s.lower() == "auto":
        mydrive = Path("/content/drive/MyDrive")
        if mydrive.exists() and mydrive.is_dir():
            cyc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else datetime.now(timezone.utc)
            dst = mydrive / "ECHO" / "grib2" / cyc.strftime("%Y%m%d_%Hz")
            dst.mkdir(parents=True, exist_ok=True)
            return dst
        return None
    dst = Path(s).expanduser()
    dst.mkdir(parents=True, exist_ok=True)
    return dst


def copy_to_drive_immediately(src: str | Path, drive_dir: str | Path | None) -> Path | None:
    """Atomically sync a finished `.grib2` / `.grib2.idx` / `status.json` to Google Drive via `.part`."""
    if drive_dir is None:
        return None
    src_p = Path(src)
    if not src_p.exists():
        return None
    dst_dir = Path(drive_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src_p.name
    try:
        if dst.exists() and src_p.resolve() == dst.resolve():
            return dst
    except Exception:
        pass
    tmp = dst_dir / (src_p.name + ".part")
    shutil.copy2(src_p, tmp)
    os.replace(tmp, dst)
    return dst


# ============================================================================
# Core Field & NetCDF -> GRIB2 + .grib2.idx Exporters
# ============================================================================
def _stream_specs_to_grib2(
    resolve_spec_array: Callable[[GRIB2VarSpec], np.ndarray | None],
    out_grib2: str | Path,
    cycle_utc: datetime,
    lead_hr: int,
    *,
    grid_meta: dict[str, float] | None = None,
    specs: Sequence[GRIB2VarSpec] = HRRR_UPP_SPECS,
    write_idx: bool = True,
    drive_target: Path | None = None,
) -> dict[str, Any]:
    """Stream 2D arrays one spec at a time into atomic `.grib2` + `.grib2.idx` files (+ Drive sync)."""
    gpath = Path(out_grib2)
    gpath.parent.mkdir(parents=True, exist_ok=True)
    idx_path = Path(str(gpath) + ".idx")
    tmp_grib = gpath.parent / (gpath.name + ".part")

    idx_lines: list[str] = []
    exported_vars: list[str] = []
    exported_keys: list[str] = []
    byte_offset = 0
    msg_num = 0
    hasher = hashlib.sha256()

    with open(tmp_grib, "wb") as fout:
        for spec in specs:
            arr = resolve_spec_array(spec)
            if arr is None or arr.ndim != 2:
                continue
            msg_bytes = encode_grib2_message_pure_python(
                arr, spec, cycle_utc, lead_hr, grid_meta=grid_meta,
            )
            msg_num += 1
            idx_lines.append(format_idx_line(msg_num, byte_offset, cycle_utc, spec, lead_hr))
            fout.write(msg_bytes)
            hasher.update(msg_bytes)
            byte_offset += len(msg_bytes)
            exported_vars.append(spec.short_name)
            exported_keys.append(f"{spec.short_name}:{spec.level_desc}")

    os.replace(tmp_grib, gpath)

    if write_idx:
        tmp_idx = idx_path.parent / (idx_path.name + ".part")
        tmp_idx.write_text("\n".join(idx_lines) + ("\n" if idx_lines else ""), encoding="utf-8")
        os.replace(tmp_idx, idx_path)

    drive_grib = copy_to_drive_immediately(gpath, drive_target)
    drive_idx = copy_to_drive_immediately(idx_path, drive_target) if write_idx else None

    return {
        "grib2_path": str(gpath),
        "idx_path": str(idx_path) if write_idx else None,
        "drive_grib2_path": str(drive_grib) if drive_grib else None,
        "drive_idx_path": str(drive_idx) if drive_idx else None,
        "backend": "pure_python_wmo_grib2",
        "eccodes_available": HAS_ECCODES,
        "pygrib_available": HAS_PYGRIB,
        "n_messages": msg_num,
        "total_bytes": byte_offset,
        "sha256": hasher.hexdigest(),
        "variables": exported_vars,
        "idx_fields": exported_keys,
        "lead_hr": int(lead_hr),
    }


def export_fields_to_grib2(
    fields_2d: dict[str, np.ndarray],
    out_grib2: str | Path,
    cycle_utc: datetime,
    lead_hr: int,
    *,
    grid_meta: dict[str, float] | None = None,
    specs: Sequence[GRIB2VarSpec] = HRRR_UPP_SPECS,
    write_idx: bool = True,
    derive_diagnostics: bool = True,
    drive_dir: str | Path | None = None,
    stride: int = 1,
) -> dict[str, Any]:
    """Export a dict of 2D ECHO fields into NOAA HRRR/NOMADS-compatible GRIB2 + `.grib2.idx`."""
    s = int(stride)
    if s < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    drive_target = resolve_drive_dir(drive_dir, cycle_utc=cycle_utc)
    if s > 1:
        eff_grid_meta: dict[str, float] | None = _normalize_grid_meta(grid_meta)
        eff_grid_meta["dx_m"] = float(eff_grid_meta["dx_m"]) * float(s)
        eff_grid_meta["dy_m"] = float(eff_grid_meta["dy_m"]) * float(s)
    else:
        eff_grid_meta = grid_meta

    def _get_2d(cands: Sequence[str]) -> np.ndarray | None:
        for c in cands:
            if c in fields_2d:
                raw = np.asarray(fields_2d[c])
                if raw.ndim == 2:
                    if s > 1:
                        raw = raw[::s, ::s]
                    return np.asarray(raw, dtype=np.float64)
        return None

    psfc_cache: list[np.ndarray | None] = [None]

    def _get_psfc(shape: tuple[int, int]) -> np.ndarray:
        if psfc_cache[0] is None:
            psfc_cache[0] = _resolve_surface_pressure_pa(_get_2d, shape)
        return psfc_cache[0]

    def _resolve_spec(spec: GRIB2VarSpec) -> np.ndarray | None:
        direct = _get_2d(spec.nc_candidates)
        if direct is not None:
            if spec.short_name == "SPFH":
                # v5.4.2 (#339): ECHO internal q2m is mixing ratio r -> export WMO SPFH q = r / (1 + r)
                return mixing_ratio_to_spfh_kgkg(direct)
            if spec.short_name in ("PRES", "PRMSL"):
                return normalize_pressure_pa(direct)
            return direct
        if not derive_diagnostics:
            return None
        if spec.short_name == "DPT" and spec.level_desc == "2 m above ground":
            q2m = _get_2d(("q2m_mean", "q2m"))
            if q2m is None:
                return None
            t2m = _get_2d(("t2m_mean", "t2m"))
            return compute_td2m_bolton_k(q2m, _get_psfc(q2m.shape), t2m_k=t2m, is_mixing_ratio=True)
        if spec.short_name == "RH" and spec.level_desc == "2 m above ground":
            q2m = _get_2d(("q2m_mean", "q2m"))
            t2m = _get_2d(("t2m_mean", "t2m"))
            if q2m is None or t2m is None or q2m.shape != t2m.shape:
                return None
            return compute_rh2m_bolton_pct(t2m, q2m, _get_psfc(q2m.shape), is_mixing_ratio=True)
        if spec.short_name == "SNOD" and spec.level_desc == "surface":
            swe = _get_2d(("snow_swe_mean", "snow_swe", "weasd_mean"))
            if swe is not None:
                return np.maximum(0.0, swe) * 0.004
        return None

    res = _stream_specs_to_grib2(
        _resolve_spec,
        out_grib2,
        cycle_utc,
        lead_hr,
        grid_meta=eff_grid_meta,
        specs=specs,
        write_idx=write_idx,
        drive_target=drive_target,
    )
    res["stride"] = s
    return res


def export_netcdf_to_grib2(
    forecast_nc: str | Path,
    out_dir: str | Path,
    *,
    cycle_utc: datetime | None = None,
    time_indices: Sequence[int] | None = None,
    lead_hours: Sequence[int] | str | None = None,
    dataset_cls: Any = None,
    h5py_module: Any = None,
    specs: Sequence[GRIB2VarSpec] = HRRR_UPP_SPECS,
    derive_diagnostics: bool = True,
    drive_dir: str | Path | None = None,
    skip_existing: bool = False,
    stride: int = 1,
) -> list[dict[str, Any]]:
    """Stream forecast lead hours from ECHO NetCDF-4 (`h5py locking=False`) into GRIB2 + `.grib2.idx`."""
    s = int(stride)
    if s < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    wanted_leads = parse_leads_arg(lead_hours)
    results: list[dict[str, Any]] = []

    with _ForecastNetCDFStream(forecast_nc, dataset_cls=dataset_cls, h5py_module=h5py_module) as reader:
        cyc = cycle_utc.astimezone(timezone.utc) if cycle_utc is not None else reader.infer_cycle_utc()
        drive_target = resolve_drive_dir(drive_dir, cycle_utc=cyc)
        grid_meta = reader.extract_lcc_grid_meta()
        if s > 1:
            grid_meta["dx_m"] = float(grid_meta["dx_m"]) * float(s)
            grid_meta["dy_m"] = float(grid_meta["dy_m"]) * float(s)
        p_sfc_ref = float(reader.global_attrs.get("p_sfc_ref", 101325.0))

        # Cache static 2D terrain height once (if present) for hypsometric Bolton DPT/RH derivation
        topo_var = reader.find_var(("h_topo", "topo", "terrain", "orog"))
        static_topo: np.ndarray | None = None
        if topo_var is not None and reader.var_ndim(topo_var) == 2:
            static_topo = reader.read_var_slice(topo_var, t_idx=None, stride=s)

        times_s = reader.read_times_s()
        raw_t0 = float(times_s[0]) if times_s.size > 0 else 0.0
        base_s = raw_t0 if (times_s.size > 1 and raw_t0 > 86400.0 * 30.0) else 0.0
        cand_indices = (
            list(range(len(times_s)))
            if time_indices is None
            else [int(i) for i in time_indices if 0 <= int(i) < len(times_s)]
        )

        hh = f"{cyc.hour:02d}"
        # P17-OUT1: Map each integer lead_hr to the single t_idx minimizing
        # |times_s[t_idx] - base_s - lead_hr * 3600| within <= 30 s tolerance so sub-hourly
        # NetCDFs (900 s / 1800 s) never overwrite exact-hour GRIB2s with lagged frames.
        best_by_lead: dict[int, tuple[float, int]] = {}
        for t_idx in cand_indices:
            rel_s = float(times_s[t_idx]) - base_s
            lead_hr = int(round(rel_s / 3600.0))
            err_s = abs(rel_s - float(lead_hr) * 3600.0)
            if err_s > 30.0:
                continue
            if wanted_leads is not None and lead_hr not in wanted_leads:
                continue
            prev = best_by_lead.get(lead_hr)
            if prev is None or err_s < prev[0]:
                best_by_lead[lead_hr] = (err_s, t_idx)

        for lead_hr in sorted(best_by_lead):
            t_idx = best_by_lead[lead_hr][1]

            # Small per-step cache ONLY for thermodynamic derivation inputs (t2m, q2m, psfc)
            # so all other 3200x2560 2D fields stream strictly 1 slice in RAM at a time!
            thermo_cache: dict[str, tuple[np.ndarray, str]] = {}
            psfc_step: list[np.ndarray | None] = [None]

            def _read_cand_2d(cands: Sequence[str], *, cache_thermo: bool = False) -> tuple[np.ndarray | None, str]:
                vname = reader.find_var(cands)
                if vname is None:
                    return None, ""
                if vname in thermo_cache:
                    return thermo_cache[vname]
                ndim = reader.var_ndim(vname)
                if ndim not in (2, 3) or vname in ("lat", "lon"):
                    return None, ""
                arr = reader.read_var_slice(vname, t_idx=t_idx if ndim == 3 else None, stride=s)
                if arr.ndim != 2:
                    return None, ""
                units = str(reader.var_attr(vname, "units", "") or "")
                if cache_thermo:
                    thermo_cache[vname] = (arr, units)
                return arr, units

            def _get_psfc_step(shape: tuple[int, int]) -> np.ndarray:
                if psfc_step[0] is None:
                    psfc_step[0] = _resolve_surface_pressure_pa(
                        lambda cs: _read_cand_2d(cs, cache_thermo=True)[0],
                        shape,
                        h_topo_m=static_topo,
                        p_sfc_ref_pa=p_sfc_ref,
                    )
                return psfc_step[0]

            def _resolve_spec_streaming(spec: GRIB2VarSpec) -> np.ndarray | None:
                is_thermo_base = (
                    (spec.short_name in ("TMP", "SPFH") and spec.level_desc == "2 m above ground")
                    or (spec.short_name == "PRES" and spec.level_desc == "surface")
                )
                arr, units = _read_cand_2d(spec.nc_candidates, cache_thermo=is_thermo_base)
                if arr is not None:
                    if spec.short_name == "SPFH":
                        # v5.4.2 (#339): ECHO internal q2m is mixing ratio r -> export WMO SPFH q = r / (1 + r)
                        return mixing_ratio_to_spfh_kgkg(arr, q_units=units)
                    if spec.short_name in ("PRES", "PRMSL"):
                        return normalize_pressure_pa(arr)
                    return arr
                if not derive_diagnostics:
                    return None
                if spec.short_name == "DPT" and spec.level_desc == "2 m above ground":
                    q2m, q_units = _read_cand_2d(("q2m_mean", "q2m"), cache_thermo=True)
                    if q2m is None:
                        return None
                    t2m, _ = _read_cand_2d(("t2m_mean", "t2m"), cache_thermo=True)
                    return compute_td2m_bolton_k(q2m, _get_psfc_step(q2m.shape), t2m_k=t2m, q_units=q_units, is_mixing_ratio=True)
                if spec.short_name == "RH" and spec.level_desc == "2 m above ground":
                    q2m, q_units = _read_cand_2d(("q2m_mean", "q2m"), cache_thermo=True)
                    t2m, _ = _read_cand_2d(("t2m_mean", "t2m"), cache_thermo=True)
                    if q2m is None or t2m is None or q2m.shape != t2m.shape:
                        return None
                    return compute_rh2m_bolton_pct(t2m, q2m, _get_psfc_step(q2m.shape), q_units=q_units, is_mixing_ratio=True)
                if spec.short_name == "SNOD" and spec.level_desc == "surface":
                    swe, _ = _read_cand_2d(("snow_swe_mean", "snow_swe", "weasd_mean"), cache_thermo=False)
                    if swe is not None:
                        return np.maximum(0.0, swe) * 0.004
                return None

            out_grib = out_root / f"echo.t{hh}z.wrfsfcf{lead_hr:02d}.grib2"
            out_idx = Path(str(out_grib) + ".idx")
            if skip_existing and out_grib.exists() and out_idx.exists() and out_grib.stat().st_size > 0:
                parsed_existing = parse_grib2_idx(out_idx, total_bytes=int(out_grib.stat().st_size))
                drive_g = copy_to_drive_immediately(out_grib, drive_target)
                drive_i = copy_to_drive_immediately(out_idx, drive_target)
                results.append({
                    "grib2_path": str(out_grib),
                    "idx_path": str(out_idx),
                    "drive_grib2_path": str(drive_g) if drive_g else None,
                    "drive_idx_path": str(drive_i) if drive_i else None,
                    "backend": "pure_python_wmo_grib2",
                    "eccodes_available": HAS_ECCODES,
                    "pygrib_available": HAS_PYGRIB,
                    "n_messages": len(parsed_existing),
                    "total_bytes": int(out_grib.stat().st_size),
                    "sha256": hashlib.sha256(out_grib.read_bytes()).hexdigest(),
                    "variables": [r["short_name"] for r in parsed_existing],
                    "idx_fields": [f"{r['short_name']}:{r['level_desc']}" for r in parsed_existing],
                    "lead_hr": int(lead_hr),
                    "stride": s,
                    "skipped_existing": True,
                    "nc_backend": reader.backend,
                    "cycle_utc": cyc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "grid_meta": dict(grid_meta),
                })
                continue
            res = _stream_specs_to_grib2(
                _resolve_spec_streaming,
                out_grib,
                cyc,
                lead_hr,
                grid_meta=grid_meta,
                specs=specs,
                write_idx=True,
                drive_target=drive_target,
            )
            res["stride"] = s
            res["nc_backend"] = reader.backend
            res["cycle_utc"] = cyc.strftime("%Y-%m-%dT%H:%M:%SZ")
            res["grid_meta"] = dict(grid_meta)
            results.append(res)
            thermo_cache.clear()
            psfc_step[0] = None

    return results


# ============================================================================
# Hourly status.json & Cloudflare R2 / AWS S3 Uploader
# ============================================================================
def write_status_json(
    status_path: str | Path,
    *,
    cycle_utc: datetime,
    exported_items: Sequence[dict[str, Any]],
    model: str = "ECHO-GALE-2km",
    domain: str = "conus_na_2km",
    bucket_url: str | None = None,
    status: str = "complete",
) -> Path:
    """Write atomic SFE-2027/R2 hourly delivery status.json manifest with SHA-256 checksums."""
    cyc = cycle_utc.astimezone(timezone.utc)
    fhrs = sorted({int(item["lead_hr"]) for item in exported_items})
    files_manifest = []
    for item in exported_items:
        gp = Path(item["grib2_path"])
        entry: dict[str, Any] = {
            "lead_hr": int(item["lead_hr"]),
            "filename": gp.name,
            "bytes": int(item["total_bytes"]),
            "n_messages": int(item["n_messages"]),
            "sha256": item["sha256"],
            "variables": list(item.get("variables", [])),
        }
        if item.get("idx_fields"):
            entry["idx_fields"] = list(item["idx_fields"])
        if item.get("idx_path"):
            entry["idx_filename"] = Path(item["idx_path"]).name
        if bucket_url:
            prefix = bucket_url.rstrip("/")
            entry["url"] = f"{prefix}/{gp.name}"
            if item.get("idx_path"):
                entry["idx_url"] = f"{prefix}/{Path(item['idx_path']).name}"
        files_manifest.append(entry)

    payload = {
        "schema_version": "echo.grib2_status.v1",
        "model": model,
        "domain": domain,
        "cycle_utc": cyc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": status,
        "completed_fhrs": fhrs,
        "latest_fhr": fhrs[-1] if fhrs else None,
        "files": files_manifest,
    }
    sp = Path(status_path)
    sp.parent.mkdir(parents=True, exist_ok=True)
    tmp = sp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(sp)
    return sp


def upload_to_r2_s3(
    local_files: Sequence[str | Path],
    *,
    bucket: str,
    key_prefix: str = "",
    endpoint_url: str | None = None,
    dry_run: bool = False,
    s3_client: Any = None,
) -> list[dict[str, Any]]:
    """Upload GRIB2, `.idx`, and `status.json` artifacts to Cloudflare R2 or AWS S3.

    Supports an injectable `s3_client` (with `.upload_file(Filename, Bucket, Key, ExtraArgs=...)`)
    or `dry_run=True` for deterministic offline verification without network or boto3.
    """
    prefix = key_prefix.strip("/")
    uploaded: list[dict[str, Any]] = []
    client = s3_client

    if not dry_run and client is None:
        if not HAS_BOTO3:
            raise RuntimeError("boto3 is required for live R2/S3 upload (or pass --dry-run / custom s3_client)")
        client = _boto3.client("s3", endpoint_url=endpoint_url)

    for fp in local_files:
        p = Path(fp)
        if not p.exists():
            raise FileNotFoundError(f"Missing artifact for upload: {p}")
        key = f"{prefix}/{p.name}" if prefix else p.name
        if p.name.endswith(".json"):
            ctype = "application/json"
            cache_ctl = "public, max-age=30"
        elif p.name.endswith(".idx"):
            ctype = "text/plain; charset=utf-8"
            cache_ctl = "public, max-age=3600"
        else:
            ctype = "application/octet-stream"
            cache_ctl = "public, max-age=86400"

        if not dry_run and client is not None:
            client.upload_file(
                str(p),
                bucket,
                key,
                ExtraArgs={"ContentType": ctype, "CacheControl": cache_ctl},
            )
        uploaded.append({
            "local_path": str(p),
            "bucket": bucket,
            "key": key,
            "bytes": int(p.stat().st_size),
            "content_type": ctype,
            "dry_run": bool(dry_run),
        })
    return uploaded


# ============================================================================
# Command-Line Interface (Export, `--inspect-idx`, & Byte-Range `--extract`)
# ============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="ECHO NOAA HRRR/NOMADS GRIB2 + .grib2.idx exporter, byte-range reader & R2/S3/Drive sync",
    )
    ap.add_argument(
        "--in-nc", "--forecast-nc", dest="in_nc", default=None,
        help="Input ECHO CF-1.10 forecast NetCDF (e.g. echo_v536_forecast.nc)",
    )
    ap.add_argument(
        "--out-dir", default=None,
        help="Output directory for echo.t{HH}z.wrfsfcf{FF}.grib2, .grib2.idx, and status.json",
    )
    ap.add_argument(
        "--cycle", "--init-utc", dest="cycle", default=None,
        help="Cycle UTC ISO-8601 timestamp override (auto-inferred from NetCDF attrs if omitted)",
    )
    ap.add_argument(
        "--leads", default="all",
        help="Forecast lead hours to export, e.g. '0,3,6,9,12,15,18', '0-18:3', or 'all'",
    )
    ap.add_argument(
        "--stride", type=int, default=1,
        help="Spatial subsampling stride (1 = full 2 km grid; e.g. --stride 4 -> 8 km 800x640 compact diagnostic bundle)",
    )
    ap.add_argument(
        "--drive-dir", default=None,
        help="Google Drive atomic .part auto-save target ('auto', explicit directory path, or 'none')",
    )
    ap.add_argument(
        "--skip-existing", action="store_true",
        help="Skip re-encoding lead hours whose .grib2 and .grib2.idx already exist (ideal for live mid-run polling)",
    )
    ap.add_argument("--domain", default="conus_na_2km", help="Domain identifier for status.json")
    ap.add_argument("--bucket", default=None, help="Optional Cloudflare R2 / AWS S3 bucket name")
    ap.add_argument("--prefix", default="", help="Object key prefix inside bucket")
    ap.add_argument("--endpoint-url", default=None, help="Cloudflare R2 S3-compatible endpoint URL")
    ap.add_argument("--dry-run-upload", action="store_true", help="Plan R2/S3 uploads without network calls")

    # Fast .idx inventory & O(1) byte-range extraction mode
    ap.add_argument(
        "--inspect-idx", default=None,
        help="Inspect a .grib2.idx (or companion .grib2) byte-range inventory and exit",
    )
    ap.add_argument(
        "--grib2", default=None,
        help="Target .grib2 path for --extract byte-range field decoding",
    )
    ap.add_argument(
        "--extract", default=None,
        help="Regex/substring pattern (e.g. ':TMP:2 m above ground:' or 'BRTMP') to byte-range decode",
    )
    ap.add_argument(
        "--out-npy", default=None,
        help="Optional output .npy path to save the decoded 2D float array from --extract",
    )
    ap.add_argument(
        "--out-grib2", default=None,
        help="Optional output .grib2 path to write the raw byte-range-extracted GRIB2 message",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    # Mode 1: Byte-range extract single field via .grib2.idx
    if args.extract is not None:
        grib_src = args.grib2 or args.inspect_idx
        if not grib_src:
            ap.error("--extract requires --grib2 <path.grib2> (or --inspect-idx <path.grib2>)")
        gp, ip = _resolve_grib_and_idx_paths(grib_src)
        if gp is None:
            ap.error(f"GRIB2 file not found for --extract: {grib_src}")
        field = read_grib2_field_by_idx(gp, args.extract, idx_path=ip)
        assert isinstance(field, dict)
        vals = field["values"]
        finite = vals[np.isfinite(vals)]
        vmin = float(np.min(finite)) if finite.size else float("nan")
        vmax = float(np.max(finite)) if finite.size else float("nan")
        vmean = float(np.mean(finite)) if finite.size else float("nan")
        print(
            f"[export_grib2] Extracted {field['short_name']}:{field['level_desc']}:{field['fcst_str']} "
            f"(offset={field['byte_offset']}, bytes_read={field['bytes_read']}, shape={vals.shape}, "
            f"min={vmin:.4g}, max={vmax:.4g}, mean={vmean:.4g})"
        )
        if args.out_npy:
            out_npy = Path(args.out_npy)
            out_npy.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_npy, vals.astype(np.float32))
        if args.out_grib2:
            out_gb = Path(args.out_grib2)
            out_gb.parent.mkdir(parents=True, exist_ok=True)
            out_gb.write_bytes(field["raw_bytes"])
        return 0

    # Mode 2: Inspect .grib2.idx byte-range inventory
    if args.inspect_idx is not None:
        records = parse_grib2_idx(args.inspect_idx)
        for rec in records:
            len_str = f"{rec['length']} B" if rec["length"] is not None else "open-end"
            print(
                f"{rec['msg_num']:3d} | offset={rec['byte_offset']:10d} ({len_str:>10s}) | "
                f"d={rec['cycle_str']} | {rec['short_name']}:{rec['level_desc']}:{rec['fcst_str']}"
            )
        print(f"[export_grib2] Inspected {len(records)} .grib2.idx entries from {args.inspect_idx}")
        return 0

    # Mode 3: NetCDF -> NOAA HRRR-format .grib2 + .grib2.idx export
    if not args.in_nc or not args.out_dir:
        ap.error("--in-nc (or --forecast-nc) and --out-dir are required unless using --inspect-idx or --extract")

    cyc = _parse_utc_timestamp(args.cycle) if args.cycle else None
    exported = export_netcdf_to_grib2(
        args.in_nc,
        args.out_dir,
        cycle_utc=cyc,
        lead_hours=args.leads,
        drive_dir=args.drive_dir,
        skip_existing=args.skip_existing,
        stride=args.stride,
    )
    if exported and exported[0].get("cycle_utc"):
        cyc_eff = _parse_utc_timestamp(str(exported[0]["cycle_utc"]))
    else:
        cyc_eff = cyc or datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    status_p = write_status_json(
        Path(args.out_dir) / "status.json",
        cycle_utc=cyc_eff,
        exported_items=exported,
        domain=args.domain,
    )
    drive_target = resolve_drive_dir(args.drive_dir, cycle_utc=cyc_eff)
    copy_to_drive_immediately(status_p, drive_target)
    print(f"[export_grib2] Exported {len(exported)} forecast hour(s) -> {args.out_dir} (status={status_p.name})")

    if args.bucket:
        files: list[str | Path] = []
        for item in exported:
            files.append(item["grib2_path"])
            if item.get("idx_path"):
                files.append(item["idx_path"])
        files.append(status_p)
        up = upload_to_r2_s3(
            files,
            bucket=args.bucket,
            key_prefix=args.prefix,
            endpoint_url=args.endpoint_url,
            dry_run=args.dry_run_upload,
        )
        print(
            f"[export_grib2] Uploaded {len(up)} object(s) to s3://{args.bucket}/{args.prefix} "
            f"(dry_run={args.dry_run_upload})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
