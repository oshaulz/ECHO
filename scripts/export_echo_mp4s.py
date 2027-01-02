#!/usr/bin/env python3
"""Export publication-grade side-by-side comparison MP4s for ECHO forecasts vs NOAA RTMA, MRMS & GOES-19.

Generates up to 6 separate H.264 MP4 videos (side-by-side ECHO vs live operational NOAA
observations + standalone sim-only GOES Band 13, optionally across multiple zoom regions
in a single pass sharing all cached downloads):

  1. t2m_vs_rtma_<zoom>.mp4       — 2 m Temperature: ECHO vs NOAA RTMA 2.5 km (+ optional Diff panel)
  2. td2m_vs_rtma_<zoom>.mp4      — 2 m Dewpoint (Bolton 1980 from q2m+psfc/topo if needed): ECHO vs RTMA
  3. refl_vs_mrms_<zoom>.mp4      — Composite Reflectivity: ECHO vs NOAA MRMS (+ live FSS20/FSS40 badge)
  4. uh_tracks_vs_mrms_<zoom>.mp4 — 2-5 km UH Running Swath vs NOAA MRMS Mid-Level Rotation Track
                                    over subtle grayscale reflectivity + cumulative SPC Storm Reports
  5. ir13_vs_goes_<zoom>.mp4      — Simulated GOES Band 13 (10.3 µm Clean IR, bt_ir103_mean) vs
                                    real NOAA GOES-19 ABI L1b Band 13 (M6C13) (+ optional Diff panel)
  6. ir13_sim_<zoom>.mp4          — Standalone sim-only ECHO GOES Band 13 (10.3 µm Clean IR, single
                                    full-width panel, NO GOES obs download, NO SPC outlines)

Meteorological colormaps and physical value domains are adapted directly from the user's
Mesonet styling (`mesonet-core/src/colormaps/presets.rs` & `catalog/profiles.rs`):
  - T2m:          Mesonet "temp" (-45..+45 C / -49..+113 F, crisp 0 C / 32 F transition)
  - Td2m:         Mesonet "dewpoint" (-40..+90 F, classic dryline + 60 F severe moisture jump)
  - Reflectivity: Mesonet "reflectivity" (5..75 dBZ, transparent <5 dBZ)
  - UH / Rot:     Mesonet "cape" (UH 0..250 m^2/s^2; MRMS ML Rotation 0..16 x 10^-3 s^-1)
  - IR Band 13:   Mesonet "ir" (180..320 K / -93.15..+46.85 C, exact 18-stop IR enhancement, NO SPC outlines)
  - Diff panels:  Mesonet "rdbu" (reversed for warm=red/cold=blue) & "puor"

Zero mandatory cartopy/scipy/eccodes dependency:
  - Uses `h5py` (with `hdf5plugin` for Zstd) or `netCDF4` or `scipy` or built-in NetCDF-3 reader.
  - Decodes RTMA GRIB2 (.idx byte-range subset) via fast pure-NumPy GDT=30/DRT=0 decoder with
    `eccodes`/`cfgrib` fallback, and MRMS GRIB2 via PIL-accelerated Template 5.41 PNG decoder
    with pure-Python zlib & `eccodes`/`cfgrib` fallback.
  - Draws crisp Natural Earth 50m coastlines, lakes, state/province and national borders from
    `prep/.ne50m_cache` or `--cache-dir/ne50m` (auto-downloaded, cartopy/land_mask offline fallback).
  - Streams frames directly into FFmpeg (`libx264`, `yuv420p`, `crf=18`, `+faststart`) and
    optionally copies each completed MP4 + preview PNG immediately to Google Drive (`--drive-dir`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import gzip
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import ssl
import struct
import subprocess
import sys
import tempfile
from typing import Any, Callable, Iterable
import urllib.request
import xml.etree.ElementTree as ET
import zlib

import numpy as np

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

try:
    import hdf5plugin as _hdf5plugin  # noqa: F401  # Registers HDF5 Zstd (32015) filter if available
except Exception:
    _hdf5plugin = None

try:
    import certifi as _certifi
except Exception:
    _certifi = None

try:
    from PIL import Image as _PILImage
except Exception:
    _PILImage = None

# =============================================================================
# Constants & Exact Mesonet Colormaps
# Adapted from:
#   /Users/oshaulz/mesonet/core/crates/mesonet-core/src/colormaps/presets.rs
#   /Users/oshaulz/mesonet/core/crates/mesonet-core/src/catalog/profiles.rs
# =============================================================================

DEFAULT_VERSION_LABEL = "v5.4.4"
_USER_AGENT = "ECHO-v544-VizMP4/1.0 (+https://github.com/oshaulz/ECHO)"


def _format_echo_version_label(version_label: str | None = DEFAULT_VERSION_LABEL) -> str:
    """Format a version banner prefix like 'ECHO v5.4.4' without duplicating 'ECHO '."""
    raw = (version_label or "").strip()
    if not raw:
        return f"ECHO {DEFAULT_VERSION_LABEL}"
    if raw.upper().startswith("ECHO "):
        rest = raw[5:].strip()
        return f"ECHO {rest}" if rest else f"ECHO {DEFAULT_VERSION_LABEL}"
    if raw.upper() == "ECHO":
        return "ECHO"
    return f"ECHO {raw}"
_R_EARTH_ECHO = 6371229.0
_R_EARTH_RTMA = 6371200.0

RTMA_AWS_BASE = "https://noaa-rtma-pds.s3.amazonaws.com"
URMA_AWS_BASE = "https://noaa-urma-pds.s3.amazonaws.com"
MRMS_AWS_BASE = "https://noaa-mrms-pds.s3.amazonaws.com"
GOES19_AWS_BASE = "https://noaa-goes19.s3.amazonaws.com"
GOES16_AWS_BASE = "https://noaa-goes16.s3.amazonaws.com"
GOES18_AWS_BASE = "https://noaa-goes18.s3.amazonaws.com"
SPC_OUTLOOK_ARCH_BASE = "https://www.spc.noaa.gov/products/outlook/archive"
SPC_OUTLOOK_LIVE_URL = "https://www.spc.noaa.gov/products/outlook/day1otlk_cat.nolyr.geojson"
SPC_REPORTS_BASE = "https://www.spc.noaa.gov/climo/reports"
IEM_SPC_OUTLOOK_URL = "https://mesonet.agron.iastate.edu/geojson/spc_outlook.py"

_NE50M_MIRRORS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson",
    "https://cdn.jsdelivr.net/gh/nvkelso/natural-earth-vector@master/geojson",
)
_NE50M_LAYERS: tuple[tuple[str, str, float, int], ...] = (
    ("ne_50m_admin_1_states_provinces_lines.geojson", "#475569", 0.55, 6),
    ("ne_50m_admin_0_boundary_lines_land.geojson",    "#1e293b", 0.85, 7),
    ("ne_50m_lakes.geojson",                          "#334155", 0.65, 7),
    ("ne_50m_coastline.geojson",                      "#1e293b", 0.85, 7),
)

# Exact Mesonet "temp" stops on TEMPERATURE_DOMAIN_K (-45 C .. +45 C)
MESONET_TEMP_DOMAIN_C: tuple[float, float] = (-45.0, 45.0)
MESONET_TEMP_DOMAIN_F: tuple[float, float] = (-49.0, 113.0)
MESONET_TEMP_STOPS_C: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (-45.0, (214, 160, 226)),
    (-40.0, (190, 120, 210)),
    (-35.0, (160, 84, 192)),
    (-30.0, (126, 56, 172)),
    (-25.0, (92, 44, 156)),
    (-20.0, (58, 48, 146)),
    (-15.0, (36, 70, 166)),
    (-10.0, (28, 106, 194)),
    (-5.0,  (36, 148, 216)),
    (-1.0,  (72, 186, 226)),
    (1.0,   (64, 178, 120)),
    (5.0,   (48, 156, 70)),
    (10.0,  (112, 176, 46)),
    (15.0,  (196, 204, 46)),
    (20.0,  (246, 204, 48)),
    (25.0,  (244, 148, 36)),
    (30.0,  (226, 82, 36)),
    (35.0,  (186, 28, 38)),
    (40.0,  (124, 12, 46)),
    (45.0,  (176, 40, 140)),
)

# Exact Mesonet "dewpoint" stops (MOISTURE_STOPS_F) on DEWPOINT_DOMAIN_K (-40 F .. +90 F)
MESONET_DEWPOINT_DOMAIN_F: tuple[float, float] = (-40.0, 90.0)
MESONET_DEWPOINT_DOMAIN_C: tuple[float, float] = ((-40.0 - 32.0) * 5.0 / 9.0, (90.0 - 32.0) * 5.0 / 9.0)
MESONET_DEWPOINT_STOPS_F: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (-40.0, (214, 162, 130)),
    (-30.0, (196, 138, 104)),
    (-20.0, (168, 112, 82)),
    (-10.0, (128, 88, 64)),
    (0.0,   (88, 64, 48)),
    (10.0,  (118, 100, 86)),
    (20.0,  (158, 144, 130)),
    (30.0,  (205, 196, 185)),
    (36.0,  (234, 228, 218)),
    (40.0,  (220, 235, 214)),
    (45.0,  (168, 214, 162)),
    (50.0,  (104, 182, 104)),
    (55.0,  (48, 150, 64)),
    (59.9,  (20, 112, 50)),
    (60.0,  (44, 118, 142)),
    (63.0,  (52, 102, 156)),
    (66.0,  (46, 80, 142)),
    (70.0,  (50, 60, 122)),
    (75.0,  (72, 56, 116)),
    (80.0,  (110, 76, 126)),
    (85.0,  (146, 100, 142)),
    (90.0,  (178, 130, 160)),
)

# Exact Mesonet "reflectivity" stops (profiles.rs: refc min=5.0, max=75.0, hide_low=7%)
MESONET_REFL_DOMAIN_DBZ: tuple[float, float] = (5.0, 75.0)
MESONET_REFL_STOPS_REL: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (0.0,   (4, 233, 231)),
    (0.071, (1, 159, 244)),
    (0.143, (3, 0, 244)),
    (0.214, (2, 253, 2)),
    (0.286, (1, 197, 1)),
    (0.357, (0, 142, 0)),
    (0.429, (253, 248, 2)),
    (0.5,   (229, 188, 0)),
    (0.571, (253, 149, 0)),
    (0.643, (253, 0, 0)),
    (0.714, (212, 0, 0)),
    (0.786, (188, 0, 0)),
    (0.857, (248, 0, 253)),
    (0.929, (152, 84, 198)),
    (1.0,   (253, 253, 253)),
)

# Exact Mesonet "cape" stops (profiles.rs assigns cape(0, 250) to mxuphl_2_5km / uphl_2_5km)
MESONET_UH_DOMAIN: tuple[float, float] = (0.0, 250.0)
MESONET_ROT_DOMAIN: tuple[float, float] = (0.0, 16.0)  # MRMS RotationTrackML60min (10^-3 s^-1)
MESONET_CAPE_STOPS_REL: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (0.0,  (250, 244, 206)),
    (0.05, (246, 230, 156)),
    (0.15, (240, 200, 92)),
    (0.25, (238, 152, 62)),
    (0.4,  (220, 82, 52)),
    (0.55, (180, 30, 62)),
    (0.7,  (148, 30, 118)),
    (0.85, (108, 42, 150)),
    (1.0,  (200, 162, 230)),
)

# Exact Mesonet "ir" stops on SATELLITE_BT_DOMAIN_K (180..320 K / -93.15..+46.85 C)
# From /Users/oshaulz/mesonet/core/crates/mesonet-core/src/colormaps/presets.rs & catalog/profiles.rs ("satir_band13")
MESONET_IR_DOMAIN_K: tuple[float, float] = (180.0, 320.0)
MESONET_IR_DOMAIN_C: tuple[float, float] = (180.0 - 273.15, 320.0 - 273.15)
MESONET_IR_STOPS_K: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (180.0,          (255, 255, 255)),
    (-88.0 + 273.15, (215, 215, 215)),
    (-84.0 + 273.15, (110, 110, 110)),
    (-80.0 + 273.15, (10,  10,  10)),
    (-76.0 + 273.15, (95,  0,   0)),
    (-70.0 + 273.15, (180, 10,  10)),
    (-64.0 + 273.15, (235, 40,  20)),
    (-58.0 + 273.15, (255, 140, 0)),
    (-52.0 + 273.15, (255, 235, 0)),
    (-47.0 + 273.15, (150, 240, 20)),
    (-43.0 + 273.15, (20,  215, 40)),
    (-39.0 + 273.15, (30,  60,  235)),
    (-35.0 + 273.15, (150, 30,  230)),
    (-32.0 + 273.15, (235, 60,  235)),
    (-30.0 + 273.15, (240, 240, 240)),
    (0.0   + 273.15, (150, 150, 150)),
    (20.0  + 273.15, (70,  70,  70)),
    (320.0,          (10,  10,  10)),
)

# Exact Mesonet "rdbu" (reversed so negative=blue, positive=red for ECHO - RTMA bias)
MESONET_RDBU_REV_STOPS_REL: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (0.0,  (5, 48, 97)),
    (0.25, (67, 147, 195)),
    (0.5,  (247, 247, 247)),
    (0.75, (214, 96, 77)),
    (1.0,  (103, 0, 31)),
)

# Exact Mesonet "puor" (reversed so dry bias=brown/orange, moist bias=purple/teal)
MESONET_PUOR_STOPS_REL: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (0.0,  (127, 59, 8)),
    (0.2,  (224, 130, 20)),
    (0.35, (253, 184, 99)),
    (0.5,  (247, 247, 247)),
    (0.65, (178, 171, 210)),
    (0.8,  (128, 115, 172)),
    (1.0,  (45, 0, 75)),
)

# SPC Day 1 Categorical Outlook rank & official stroke colors
SPC_RISK_RANK: dict[str, int] = {
    "TSTM": 2, "GENERAL": 2, "2": 2,
    "MRGL": 3, "MARGINAL": 3, "3": 3,
    "SLGT": 4, "SLIGHT": 4, "4": 4,
    "ENH": 5,  "ENHANCED": 5, "5": 5,
    "MDT": 6,  "MODERATE": 6, "6": 6,
    "HIGH": 7, "8": 7,
}
# Official NWS/SPC Day 1 Categorical Outlook colors (outlines only, with dark casing)
SPC_RISK_STYLE: dict[str, tuple[str, float, str]] = {
    "TSTM": ("#76C776", 1.3, "--"),
    "MRGL": ("#009944", 1.7, "-"),
    "SLGT": ("#FFE600", 2.0, "-"),
    "ENH":  ("#FF9900", 2.3, "-"),
    "MDT":  ("#FF0000", 2.6, "-"),
    "HIGH": ("#FF00FF", 2.9, "-"),
}


def _build_cmap_from_value_stops(
    name: str,
    domain: tuple[float, float],
    stops: Iterable[tuple[float, tuple[int, int, int]]],
) -> LinearSegmentedColormap:
    lo, hi = float(domain[0]), float(domain[1])
    span = max(1.0e-9, hi - lo)
    pts = [
        (float(np.clip((v - lo) / span, 0.0, 1.0)), (r / 255.0, g / 255.0, b / 255.0))
        for v, (r, g, b) in stops
    ]
    return LinearSegmentedColormap.from_list(name, pts, N=256)


def _build_cmap_from_rel_stops(
    name: str,
    stops: Iterable[tuple[float, tuple[int, int, int]]],
) -> LinearSegmentedColormap:
    pts = [
        (float(np.clip(t, 0.0, 1.0)), (r / 255.0, g / 255.0, b / 255.0))
        for t, (r, g, b) in stops
    ]
    return LinearSegmentedColormap.from_list(name, pts, N=256)


CMAP_MESONET_TEMP = _build_cmap_from_value_stops("mesonet_temp", MESONET_TEMP_DOMAIN_C, MESONET_TEMP_STOPS_C)
CMAP_MESONET_DEWPOINT = _build_cmap_from_value_stops("mesonet_dewpoint", MESONET_DEWPOINT_DOMAIN_F, MESONET_DEWPOINT_STOPS_F)
CMAP_MESONET_REFL = _build_cmap_from_rel_stops("mesonet_reflectivity", MESONET_REFL_STOPS_REL)
CMAP_MESONET_UH = _build_cmap_from_rel_stops("mesonet_cape_uh", MESONET_CAPE_STOPS_REL)
CMAP_MESONET_IR = _build_cmap_from_value_stops("mesonet_ir", MESONET_IR_DOMAIN_K, MESONET_IR_STOPS_K)
CMAP_MESONET_DIFF_T = _build_cmap_from_rel_stops("mesonet_rdbu_rev", MESONET_RDBU_REV_STOPS_REL)
CMAP_MESONET_DIFF_TD = _build_cmap_from_rel_stops("mesonet_puor", MESONET_PUOR_STOPS_REL)

# Meteorological PWAT (0..60 mm) & Instantaneous 10 m Surface Wind Gust (0..75 mph / 0..35 m/s) colormaps
MESONET_PWAT_DOMAIN_MM: tuple[float, float] = (0.0, 60.0)
MESONET_PWAT_STOPS_MM: list[tuple[float, tuple[int, int, int]]] = [
    (0.0,  (242, 238, 228)),
    (8.0,  (212, 224, 198)),
    (16.0, (148, 206, 184)),
    (24.0, (64,  176, 196)),
    (34.0, (32,  118, 196)),
    (44.0, (62,  64,  178)),
    (52.0, (132, 46,  166)),
    (60.0, (214, 52,  148)),
]
CMAP_MESONET_PWAT = _build_cmap_from_value_stops("mesonet_pwat", MESONET_PWAT_DOMAIN_MM, MESONET_PWAT_STOPS_MM)

MESONET_GUST_DOMAIN_MPH: tuple[float, float] = (0.0, 75.0)
MESONET_GUST_STOPS_MPH: list[tuple[float, tuple[int, int, int]]] = [
    (0.0,  (241, 245, 249)),
    (12.0, (186, 214, 238)),
    (22.0, (96,  178, 204)),
    (30.0, (74,  196, 126)),
    (38.0, (238, 216, 62)),
    (46.0, (246, 146, 36)),
    (58.0, (220, 38,  38)),
    (68.0, (172, 24,  122)),
    (75.0, (236, 72,  214)),
]
CMAP_MESONET_GUST = _build_cmap_from_value_stops("mesonet_gust", MESONET_GUST_DOMAIN_MPH, MESONET_GUST_STOPS_MPH)


# =============================================================================
# Thermodynamic Physics & Verification Metrics (Zero SciPy Dependency)
# =============================================================================

def k_to_unit(val_k: np.ndarray, units: str = "F") -> np.ndarray:
    """Convert Kelvin to degrees Fahrenheit ('F') or Celsius ('C')."""
    c = np.asarray(val_k, dtype=np.float32) - np.float32(273.15)
    if units.upper() == "F":
        return c * np.float32(9.0 / 5.0) + np.float32(32.0)
    return c


def c_to_unit(val_c: np.ndarray, units: str = "F") -> np.ndarray:
    """Convert Celsius to degrees Fahrenheit ('F') or Celsius ('C')."""
    c = np.asarray(val_c, dtype=np.float32)
    if units.upper() == "F":
        return c * np.float32(9.0 / 5.0) + np.float32(32.0)
    return c


def estimate_psfc_pa_from_topo(h_topo_m: np.ndarray | None, shape: tuple[int, int], p0_pa: float = 101325.0) -> np.ndarray:
    """Standard-atmosphere hypsometric surface pressure [Pa] from terrain elevation h_topo [m]."""
    if h_topo_m is None:
        return np.full(shape, p0_pa, dtype=np.float32)
    h = np.clip(np.asarray(h_topo_m, dtype=np.float64), -500.0, 9000.0)
    h = np.where(np.isfinite(h), h, 0.0)
    p = float(p0_pa) * np.power(np.maximum(0.1, 1.0 - 2.25577e-5 * h), 5.25588)
    return p.astype(np.float32)


def compute_td2m_bolton_k(
    q2m: np.ndarray,
    psfc_pa: np.ndarray,
    t2m_k: np.ndarray | None = None,
    q_units: str | None = None,
) -> np.ndarray:
    """Compute 2 m dewpoint temperature [K] via Bolton (1980) from q2m + surface pressure.

    Automatically detects kg/kg vs g/kg (from `q_units` or finite-data p95 > 0.25) and clamps
    physical supersaturation to `Td <= T2m` when `t2m_k` is provided.
    """
    q = np.asarray(q2m, dtype=np.float64)
    p_pa = np.asarray(psfc_pa, dtype=np.float64)
    # Normalize pressure if accidentally given in hPa (< 2000)
    finite_p = p_pa[np.isfinite(p_pa) & (p_pa > 0.0)]
    if finite_p.size > 0 and float(np.median(finite_p)) < 2000.0:
        p_hpa = p_pa
    else:
        p_hpa = p_pa * 0.01

    # Detect kg/kg vs g/kg cleanly
    is_g_per_kg = False
    if q_units:
        ul = q_units.lower().replace(" ", "")
        if ("g/kg" in ul or "gkg-1" in ul) and ("kg/kg" not in ul and "kgkg-1" not in ul):
            is_g_per_kg = True
    if not is_g_per_kg:
        fq = q[np.isfinite(q) & (q > 0.0)]
        if fq.size > 0 and float(np.percentile(fq, 95)) > 0.25:
            is_g_per_kg = True
    q_kg = q * 1.0e-3 if is_g_per_kg else q

    valid = np.isfinite(q_kg) & np.isfinite(p_hpa) & (q_kg > 1.0e-7) & (q_kg < 0.1) & (p_hpa > 100.0)
    td_k = np.full(q.shape, np.nan, dtype=np.float64)
    if np.any(valid):
        qv = q_kg[valid]
        pv = p_hpa[valid]
        w = qv / np.maximum(1.0 - qv, 1.0e-9)
        e_hpa = np.maximum(1.0e-4, (w * pv) / (0.62198 + w))
        ln_r = np.log(e_hpa / 6.112)
        td_c = (243.5 * ln_r) / np.maximum(1.0e-6, 17.67 - ln_r)
        td_k[valid] = td_c + 273.15

    if t2m_k is not None:
        t2 = np.asarray(t2m_k, dtype=np.float64)
        both = np.isfinite(td_k) & np.isfinite(t2)
        td_k[both] = np.minimum(td_k[both], t2[both])
    return td_k.astype(np.float32)


def compute_masked_rmse_bias(fcst: np.ndarray, obs: np.ndarray) -> tuple[float, float, int]:
    """Return (rmse, bias=mean(fcst-obs), n_valid) over finite common pixels."""
    f = np.asarray(fcst, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    m = np.isfinite(f) & np.isfinite(o)
    n = int(np.sum(m))
    if n < 10:
        return float("nan"), float("nan"), n
    diff = f[m] - o[m]
    return float(np.sqrt(np.mean(diff * diff))), float(np.mean(diff)), n


def _box_mean_2d(field: np.ndarray, radius_cells: int) -> np.ndarray:
    """Exact O(ny*nx) 2D box-average via summed-area table (zero scipy dependency)."""
    r = max(0, int(radius_cells))
    if r == 0:
        return field.astype(np.float64, copy=False)
    p = np.pad(field.astype(np.float64), ((r, r), (r, r)), mode="constant", constant_values=0.0)
    cs = np.pad(p, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    win = 2 * r + 1
    return (cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]) / float(win * win)


def compute_fss(fcst: np.ndarray, obs: np.ndarray, threshold: float, radius_km: float, grid_dx_km: float) -> float:
    """Fractions Skill Score (Roberts & Lean 2008) over finite valid overlap pixels."""
    f = np.asarray(fcst, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    valid = np.isfinite(f) & np.isfinite(o)
    if int(np.sum(valid)) < 50:
        return float("nan")
    r_cells = max(1, int(round(float(radius_km) / max(0.5, float(grid_dx_km)))))
    fb = np.where(valid & (f >= threshold), 1.0, 0.0)
    ob = np.where(valid & (o >= threshold), 1.0, 0.0)
    ff = _box_mean_2d(fb, r_cells)
    of = _box_mean_2d(ob, r_cells)
    num = float(np.mean((ff[valid] - of[valid]) ** 2))
    den = float(np.mean(ff[valid] ** 2 + of[valid] ** 2))
    return float(1.0 - num / den) if den > 1.0e-12 else float("nan")


if __package__:
    from .mp4_data_sources import (  # noqa: E402, F401
        ForecastDataset,
        LambertConformal,
        _PureNetCDF3Reader,
        _decode_png_pure_python,
        _extract_geojson_rings,
        _http_download_file,
        _http_get_bytes,
        _load_libnetcdf_ctypes,
        _normalize_spc_label,
        _parse_goes_scan_start_utc,
        _s16,
        _s32,
        _s3_list_keys,
        _ssl_context,
        _unwrap_attr,
        compute_spc_aoi_bbox,
        decode_goes_abi_l1b_ir13,
        decode_mrms_grib2,
        decode_rtma_grib2_simple_lcc,
        fetch_goes_ir13,
        fetch_mrms_product,
        fetch_rtma_t2m_td2m,
        fetch_spc_day1_outlook,
        fetch_spc_storm_reports,
        goes_latlon_to_abi_xy,
        infer_spc_convective_date,
        parse_spc_outlook_features,
        parse_spc_reports_csv,
        parse_utc,
        planck_radiance_to_bt_k,
        sample_goes_abi_to_latlon,
        sample_regular_latlon,
        sample_rtma_to_latlon,
    )
else:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mp4_data_sources import (  # noqa: E402, F401
        ForecastDataset,
        LambertConformal,
        _PureNetCDF3Reader,
        _decode_png_pure_python,
        _extract_geojson_rings,
        _http_download_file,
        _http_get_bytes,
        _load_libnetcdf_ctypes,
        _normalize_spc_label,
        _parse_goes_scan_start_utc,
        _s16,
        _s32,
        _s3_list_keys,
        _ssl_context,
        _unwrap_attr,
        compute_spc_aoi_bbox,
        decode_goes_abi_l1b_ir13,
        decode_mrms_grib2,
        decode_rtma_grib2_simple_lcc,
        fetch_goes_ir13,
        fetch_mrms_product,
        fetch_rtma_t2m_td2m,
        fetch_spc_day1_outlook,
        fetch_spc_storm_reports,
        goes_latlon_to_abi_xy,
        infer_spc_convective_date,
        parse_spc_outlook_features,
        parse_spc_reports_csv,
        parse_utc,
        planck_radiance_to_bt_k,
        sample_goes_abi_to_latlon,
        sample_regular_latlon,
        sample_rtma_to_latlon,
    )

# =============================================================================
# Map Borders & Coastlines (Natural Earth 50m GeoJSON -> Cartopy -> Land Mask)
# =============================================================================

def _find_or_download_ne50m(fname: str, cache_dir: Path, repo_root: Path) -> Path | None:
    # 1. Check repo's offline Natural Earth 50m cache first (already bundled in ECHO & Colab)
    for cand in (
        repo_root / "prep" / ".ne50m_cache" / fname,
        cache_dir / "ne50m" / fname,
    ):
        if cand.exists() and cand.stat().st_size > 4096:
            return cand
    # 2. Download from public CDN mirrors into cache_dir/ne50m
    dst = cache_dir / "ne50m" / fname
    for base in _NE50M_MIRRORS:
        if _http_download_file(f"{base}/{fname}", dst, min_bytes=4096, timeout=20):
            return dst
    return None


def load_map_layers_for_bbox(
    bbox: tuple[float, float, float, float],
    cache_dir: Path,
    repo_root: Path,
    allow_network: bool = True,
) -> list[tuple[list[np.ndarray], str, float, int]]:
    """Load clipped (lon, lat) border/coastline line segments for `bbox` without requiring cartopy."""
    lon0, lon1, lat0, lat1 = bbox
    pad_lo = max(1.0, 0.08 * (lon1 - lon0))
    pad_la = max(1.0, 0.08 * (lat1 - lat0))
    layers_out: list[tuple[list[np.ndarray], str, float, int]] = []

    for fname, color, lw, zord in _NE50M_LAYERS:
        p: Path | None = None
        for cand in (repo_root / "prep" / ".ne50m_cache" / fname, cache_dir / "ne50m" / fname):
            if cand.exists() and cand.stat().st_size > 4096:
                p = cand
                break
        if p is None and allow_network:
            p = _find_or_download_ne50m(fname, cache_dir, repo_root)
        if p is None:
            continue
        try:
            gj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        segs: list[np.ndarray] = []
        for feat in gj.get("features", []):
            geom = feat.get("geometry")
            if not geom:
                continue
            for pts in _extract_geojson_rings(geom):
                lo = pts[:, 0]
                la = pts[:, 1]
                if (
                    float(np.max(lo)) < lon0 - pad_lo
                    or float(np.min(lo)) > lon1 + pad_lo
                    or float(np.max(la)) < lat0 - pad_la
                    or float(np.min(la)) > lat1 + pad_la
                ):
                    continue
                # Split across antimeridian jumps
                breaks = np.where(np.abs(np.diff(lo)) > 20.0)[0] + 1
                if breaks.size == 0:
                    segs.append(pts[:, :2])
                else:
                    for ch in np.split(pts[:, :2], breaks):
                        if ch.shape[0] >= 2:
                            segs.append(ch)
        layers_out.append((segs, color, lw, zord))

    if layers_out or not allow_network:
        return layers_out

    # Optional cartopy fallback if Natural Earth GeoJSON unavailable offline
    try:
        import cartopy.feature as cfeature  # type: ignore[import-not-found]
        for feat_obj, color, lw, zord in (
            (cfeature.STATES.with_scale("50m"), "#475569", 0.55, 6),
            (cfeature.BORDERS.with_scale("50m"), "#1e293b", 0.85, 7),
            (cfeature.COASTLINE.with_scale("50m"), "#1e293b", 0.85, 7),
        ):
            segs = []
            for geom in feat_obj.geometries():
                gtype = getattr(geom, "geom_type", "")
                geoms = list(geom.geoms) if "Multi" in gtype else [geom]
                for g in geoms:
                    coords = np.asarray(g.coords if hasattr(g, "coords") else g.exterior.coords, dtype=np.float64)
                    if coords.ndim == 2 and coords.shape[0] >= 2:
                        if (
                            float(np.max(coords[:, 0])) >= lon0 - pad_lo
                            and float(np.min(coords[:, 0])) <= lon1 + pad_lo
                            and float(np.max(coords[:, 1])) >= lat0 - pad_la
                            and float(np.min(coords[:, 1])) <= lat1 + pad_la
                        ):
                            segs.append(coords[:, :2])
            layers_out.append((segs, color, lw, zord))
    except Exception:
        pass
    return layers_out


# =============================================================================
# Fast View Grid & ECHO -> View Index Mapper
# =============================================================================

class ViewGrid:
    """Regular geographic (lon, lat) target canvas for a single zoom region with O(1) ECHO mapping."""

    def __init__(
        self,
        tag: str,
        label: str,
        bbox: tuple[float, float, float, float],
        echo_lat: np.ndarray,
        echo_lon: np.ndarray,
        echo_attrs: dict[str, Any],
        max_px: int = 860,
    ) -> None:
        self.tag = tag
        self.label = label
        self.lon0, self.lon1, self.lat0, self.lat1 = [float(x) for x in bbox]
        self.mean_lat = 0.5 * (self.lat0 + self.lat1)
        self.cos_lat = max(0.30, math.cos(math.radians(self.mean_lat)))
        self.aspect = 1.0 / self.cos_lat

        # Choose sharp output pixel dimensions matched to ECHO resolution (capped at max_px)
        est_dlat = max(0.005, float(np.nanmedian(np.abs(np.diff(echo_lat, axis=0))))) if echo_lat.shape[0] > 1 else 0.02
        est_dlon = max(0.005, float(np.nanmedian(np.abs(np.diff(echo_lon, axis=1))))) if echo_lon.shape[1] > 1 else 0.02
        raw_ny = max(64, int(round((self.lat1 - self.lat0) / est_dlat)))
        raw_nx = max(64, int(round((self.lon1 - self.lon0) / est_dlon)))
        scale = min(1.0, float(max_px) / max(raw_nx, raw_ny))
        self.nx = max(64, int(round(raw_nx * scale)))
        self.ny = max(64, int(round(raw_ny * scale)))

        self.lon_1d = np.linspace(self.lon0, self.lon1, self.nx, dtype=np.float64)
        self.lat_1d = np.linspace(self.lat0, self.lat1, self.ny, dtype=np.float64)
        self.lon_2d, self.lat_2d = np.meshgrid(self.lon_1d, self.lat_1d)
        self.dx_km = float((self.lon1 - self.lon0) * 111.195 * self.cos_lat / max(1, self.nx - 1))
        self.dy_km = float((self.lat1 - self.lat0) * 111.195 / max(1, self.ny - 1))
        self.grid_km = 0.5 * (self.dx_km + self.dy_km)

        self._build_echo_index_map(echo_lat, echo_lon, echo_attrs)

    def _build_echo_index_map(self, echo_lat: np.ndarray, echo_lon: np.ndarray, attrs: dict[str, Any]) -> None:
        ny_e, nx_e = echo_lat.shape

        # Fast path 1: exact analytic ECHO Lambert Conformal projection (verified against file lat/lon!)
        if all(k in attrs for k in ("ref_lat", "ref_lon", "truelat1", "truelat2", "dx", "dy")):
            try:
                proj = LambertConformal(
                    float(attrs["ref_lat"]),
                    float(attrs["ref_lon"]),
                    float(attrs["truelat1"]),
                    float(attrs["truelat2"]),
                    r_earth=_R_EARTH_ECHO,
                )
                dx = float(attrs["dx"])
                dy = float(attrs["dy"])
                half_lx = 0.5 * nx_e * dx
                half_ly = 0.5 * ny_e * dy
                # Verify analytic formula matches actual grid center & corners within 0.08 deg
                chk_j = [0, ny_e // 2, ny_e - 1]
                chk_i = [0, nx_e // 2, nx_e - 1]
                max_err = 0.0
                for cj in chk_j:
                    for ci in chk_i:
                        xm, ym = proj.latlon_to_xy(np.array([echo_lat[cj, ci]]), np.array([echo_lon[cj, ci]]))
                        px = (float(xm[0]) + half_lx) / dx - 0.5
                        py = (float(ym[0]) + half_ly) / dy - 0.5
                        max_err = max(max_err, abs(px - ci), abs(py - cj))
                if max_err < 1.5:
                    xm, ym = proj.latlon_to_xy(self.lat_2d, self.lon_2d)
                    fx = (xm + half_lx) / dx - 0.5
                    fy = (ym + half_ly) / dy - 0.5
                    inb = (fx >= -1.0e-4) & (fx <= nx_e - 1.0 + 1.0e-4) & (fy >= -1.0e-4) & (fy <= ny_e - 1.0 + 1.0e-4)
                    self._mode = "bilinear"
                    self._inb = inb
                    self._ix0 = np.clip(np.floor(fx).astype(np.int32), 0, max(0, nx_e - 2))
                    self._iy0 = np.clip(np.floor(fy).astype(np.int32), 0, max(0, ny_e - 2))
                    self._wx = np.clip(fx - self._ix0, 0.0, 1.0).astype(np.float32)
                    self._wy = np.clip(fy - self._iy0, 0.0, 1.0).astype(np.float32)
                    return
            except Exception:
                pass

        # Fast path 2: regular lat/lon grid (rows constant lat, cols constant lon)
        row_std = float(np.nanmax(np.std(echo_lat, axis=1)))
        col_std = float(np.nanmax(np.std(echo_lon, axis=0)))
        if row_std < 1.0e-3 and col_std < 1.0e-3 and ny_e >= 2 and nx_e >= 2:
            elats = echo_lat[:, 0].astype(np.float64)
            elons = echo_lon[0, :].astype(np.float64)
            fy = (self.lat_2d - elats[0]) / ((elats[-1] - elats[0]) / (ny_e - 1))
            fx = (self.lon_2d - elons[0]) / ((elons[-1] - elons[0]) / (nx_e - 1))
            inb = (fx >= -1.0e-4) & (fx <= nx_e - 1.0 + 1.0e-4) & (fy >= -1.0e-4) & (fy <= ny_e - 1.0 + 1.0e-4)
            self._mode = "bilinear"
            self._inb = inb
            self._ix0 = np.clip(np.floor(fx).astype(np.int32), 0, max(0, nx_e - 2))
            self._iy0 = np.clip(np.floor(fy).astype(np.int32), 0, max(0, ny_e - 2))
            self._wx = np.clip(fx - self._ix0, 0.0, 1.0).astype(np.float32)
            self._wy = np.clip(fy - self._iy0, 0.0, 1.0).astype(np.float32)
            return

        # General path 3: curvilinear 2D (lat, lon) via scipy cKDTree (or coarse pure-NumPy fallback)
        try:
            from scipy.spatial import cKDTree  # type: ignore[import-not-found]
            def _xyz(la: np.ndarray, lo: np.ndarray) -> np.ndarray:
                rla, rlo = np.deg2rad(la.ravel()), np.deg2rad(lo.ravel())
                c = np.cos(rla)
                return np.column_stack([c * np.cos(rlo), c * np.sin(rlo), np.sin(rla)])
            tree = cKDTree(_xyz(echo_lat, echo_lon))
            d, idx = tree.query(_xyz(self.lat_2d, self.lon_2d))
            max_chord = max(0.002, 2.5 * self.grid_km / 6371.0)
            self._mode = "nearest"
            self._inb = d.reshape(self.ny, self.nx) <= max_chord
            self._idx = idx.reshape(self.ny, self.nx)
            return
        except Exception:
            pass

        # Pure-NumPy nearest fallback for small/arbitrary curvilinear grids
        flat_la = echo_lat.ravel().astype(np.float64)
        flat_lo = echo_lon.ravel().astype(np.float64)
        idx_out = np.zeros((self.ny, self.nx), dtype=np.int32)
        inb_out = np.zeros((self.ny, self.nx), dtype=bool)
        tol2 = (max(0.05, 2.5 * self.grid_km / 111.0)) ** 2
        for j in range(self.ny):
            d2 = (flat_la[None, :] - self.lat_2d[j, :, None]) ** 2 + (
                (flat_lo[None, :] - self.lon_2d[j, :, None]) * self.cos_lat
            ) ** 2
            bi = np.argmin(d2, axis=1)
            idx_out[j] = bi
            inb_out[j] = d2[np.arange(self.nx), bi] <= tol2
        self._mode = "nearest"
        self._inb = inb_out
        self._idx = idx_out

    def map_echo(self, field2d: np.ndarray, method: str = "bilinear") -> np.ndarray:
        """Project a 2D ECHO field onto this ViewGrid."""
        out = np.full((self.ny, self.nx), np.nan, dtype=np.float32)
        if self._mode == "nearest":
            out[self._inb] = field2d.ravel()[self._idx[self._inb]]
            return out
        inb = self._inb
        if not np.any(inb):
            return out
        ix0 = self._ix0[inb]
        iy0 = self._iy0[inb]
        v00 = field2d[iy0, ix0]
        v10 = field2d[iy0, ix0 + 1]
        v01 = field2d[iy0 + 1, ix0]
        v11 = field2d[iy0 + 1, ix0 + 1]
        if method == "max":
            out[inb] = np.fmax(np.fmax(v00, v10), np.fmax(v01, v11))
            return out
        wx = self._wx[inb]
        wy = self._wy[inb]
        out[inb] = (
            v00 * (1.0 - wx) * (1.0 - wy)
            + v10 * wx * (1.0 - wy)
            + v01 * (1.0 - wx) * wy
            + v11 * wx * wy
        )
        return out


# =============================================================================
# Zoom Resolution (spc, full, conus, auto, bbox:lon0,lon1,lat0,lat1)
# =============================================================================

def compute_auto_activity_bbox(
    lat: np.ndarray,
    lon: np.ndarray,
    activity_2d: np.ndarray | None,
    domain_bbox: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Zoom to peak convective reflectivity/UH activity bbox (fallback when no SPC risk)."""
    d_lon0, d_lon1, d_lat0, d_lat1 = domain_bbox
    if activity_2d is not None and np.any(np.isfinite(activity_2d)):
        a = np.where(np.isfinite(activity_2d), activity_2d, -1.0e9)
        vmax = float(np.max(a))
        if vmax > 0.0:
            thresh = max(vmax * 0.55, 35.0 if vmax > 35.0 else vmax * 0.5)
            ys, xs = np.where(a >= thresh)
            if ys.size >= 5:
                cy = float(np.median(lat[ys, xs]))
                cx = float(np.median(lon[ys, xs]))
                lo0 = max(d_lon0, min(float(np.percentile(lon[ys, xs], 5)), cx - 5.0) - 2.5)
                lo1 = min(d_lon1, max(float(np.percentile(lon[ys, xs], 95)), cx + 5.0) + 2.5)
                la0 = max(d_lat0, min(float(np.percentile(lat[ys, xs], 5)), cy - 3.5) - 2.0)
                la1 = min(d_lat1, max(float(np.percentile(lat[ys, xs], 95)), cy + 3.5) + 2.0)
                if (lo1 - lo0) >= 2.0 and (la1 - la0) >= 2.0:
                    return (lo0, lo1, la0, la1)
    # Center 60% of domain fallback
    cx = 0.5 * (d_lon0 + d_lon1)
    cy = 0.5 * (d_lat0 + d_lat1)
    hw = 0.35 * (d_lon1 - d_lon0)
    hh = 0.35 * (d_lat1 - d_lat0)
    return (cx - hw, cx + hw, cy - hh, cy + hh)


def resolve_zoom_spec(
    spec: str,
    lat: np.ndarray,
    lon: np.ndarray,
    spc_features: list[dict[str, Any]],
    activity_2d: np.ndarray | None,
) -> tuple[str, str, tuple[float, float, float, float]]:
    """Resolve a zoom specifier into (file_tag, human_label, (lon0, lon1, lat0, lat1))."""
    s = spec.strip()
    sl = s.lower()
    d_bbox = (
        float(np.nanmin(lon)),
        float(np.nanmax(lon)),
        float(np.nanmin(lat)),
        float(np.nanmax(lat)),
    )
    if sl == "full":
        return "full", "Full ECHO Domain", d_bbox
    if sl == "conus":
        c_bbox = (
            max(d_bbox[0], -126.0),
            min(d_bbox[1], -66.0),
            max(d_bbox[2], 23.0),
            min(d_bbox[3], 50.0),
        )
        if (c_bbox[1] - c_bbox[0]) < 2.0 or (c_bbox[3] - c_bbox[2]) < 2.0:
            c_bbox = d_bbox
        return "conus", "CONUS", c_bbox
    if sl == "auto":
        return "auto", "Peak Activity Zoom", compute_auto_activity_bbox(lat, lon, activity_2d, d_bbox)
    if sl == "spc":
        res = compute_spc_aoi_bbox(spc_features, d_bbox)
        if res is not None:
            return "spc", res[1], res[0]
        return "spc", "Peak Activity (No SPC Risk)", compute_auto_activity_bbox(lat, lon, activity_2d, d_bbox)
    if sl.startswith("bbox:"):
        parts = [float(x.strip()) for x in s[5:].split(",")]
        if len(parts) != 4:
            raise ValueError(f"Expected bbox:lon0,lon1,lat0,lat1, got {spec!r}")
        lo0, lo1, la0, la1 = parts
        if lo0 > lo1:
            lo0, lo1 = lo1, lo0
        if la0 > la1:
            la0, la1 = la1, la0
        return "bbox", f"BBox [{lo0:.1f}..{lo1:.1f}, {la0:.1f}..{la1:.1f}]", (lo0, lo1, la0, la1)
    raise ValueError(f"Unknown zoom specifier {spec!r}. Use spc, full, conus, auto, or bbox:lon0,lon1,lat0,lat1.")


# =============================================================================
# FFmpeg H.264 Pipe Writer & Google Drive Auto-Save
# =============================================================================

def _safe_path_exists(p: str | Path | None) -> bool:
    if not p:
        return False
    try:
        return Path(p).is_file()
    except OSError:
        return False


def find_ffmpeg_exe(explicit: str | None = None) -> str | None:
    """Locate ffmpeg via explicit flag, env, PATH, imageio-ffmpeg, or common local macOS/Linux paths."""
    for cand in (explicit, os.environ.get("FFMPEG_BIN"), shutil.which("ffmpeg")):
        if _safe_path_exists(cand):
            return str(cand)
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if _safe_path_exists(exe):
            return str(exe)
    except Exception:
        pass
    for fallback in (
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
        os.path.expanduser("~/Library/Application Support/AdvantageScope/ffmpeg"),
    ):
        if _safe_path_exists(fallback):
            return fallback
    return None


class H264PipeWriter:
    """Streaming H.264 MP4 writer via ffmpeg rawvideo stdin pipe (libx264, yuv420p, +faststart)."""

    def __init__(
        self,
        out_path: str | Path,
        fps: float = 2.0,
        crf: int = 18,
        preset: str = "medium",
        ffmpeg_exe: str | None = None,
    ) -> None:
        self.out_path = Path(out_path)
        self.fps = max(0.25, float(fps))
        self.crf = int(crf)
        self.preset = str(preset)
        self._ffmpeg = find_ffmpeg_exe(ffmpeg_exe)
        self._proc: subprocess.Popen[bytes] | None = None
        self.width = 0
        self.height = 0
        self.frame_count = 0

    def _start(self, h: int, w: int) -> None:
        if not self._ffmpeg:
            raise RuntimeError(
                "MP4 export requires ffmpeg (not found on PATH or via imageio-ffmpeg). "
                "Install via 'apt-get install -y ffmpeg' (Colab/Linux), 'brew install ffmpeg' (macOS), "
                "or 'pip install imageio-ffmpeg', or pass --ffmpeg /path/to/ffmpeg."
            )
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = w + (w & 1)
        self.height = h + (h & 1)
        cmd = [
            self._ffmpeg,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}",
            "-r", f"{self.fps:g}",
            "-i", "pipe:0",
            "-an",
            "-c:v", "libx264",
            "-preset", self.preset,
            "-crf", str(self.crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(self.out_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write_rgb(self, rgb: np.ndarray) -> None:
        arr = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
        h, w, _ = arr.shape
        if self._proc is None:
            self._start(h, w)
        if h != self.height or w != self.width:
            padded = np.full((self.height, self.width, 3), 255, dtype=np.uint8)
            padded[: min(h, self.height), : min(w, self.width), :] = arr[: min(h, self.height), : min(w, self.width), :]
            arr = padded
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write(arr.tobytes())
        except BrokenPipeError as exc:
            err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
            raise RuntimeError(f"ffmpeg pipe broken writing {self.out_path}:\n{err}") from exc
        self.frame_count += 1

    def close(self) -> Path | None:
        if self._proc is None:
            return None
        proc = self._proc
        self._proc = None
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr is not None:
            proc.stderr.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc} writing {self.out_path}:\n{stderr}")
        return self.out_path

    def __enter__(self) -> "H264PipeWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            if self._proc is not None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.close()
                except Exception:
                    pass
                self._proc.kill()
                self._proc.wait()
                self._proc = None
        else:
            self.close()


def resolve_drive_dir(drive_arg: str | None, init_utc: datetime | None) -> Path | None:
    """Resolve --drive-dir ('auto' detects mounted /content/drive/MyDrive; 'none' disables)."""
    if not drive_arg or drive_arg.strip().lower() in ("none", "off", "false", "0"):
        return None
    if drive_arg.strip().lower() == "auto":
        mydrive = Path("/content/drive/MyDrive")
        if mydrive.exists() and mydrive.is_dir():
            tag = init_utc.strftime("%Y%m%d_%Hz") if init_utc is not None else datetime.now(timezone.utc).strftime("%Y%m%d_%Hz")
            dst = mydrive / "ECHO" / "mp4s" / tag
            dst.mkdir(parents=True, exist_ok=True)
            return dst
        return None
    dst = Path(drive_arg).expanduser()
    dst.mkdir(parents=True, exist_ok=True)
    return dst


def copy_to_drive_immediately(src: Path, drive_dir: Path | None) -> Path | None:
    """Immediately copy a finished MP4/PNG to Google Drive via atomic temp-then-replace."""
    if drive_dir is None or not src.exists():
        return None
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
        dst = drive_dir / src.name
        tmp = drive_dir / (src.name + ".part")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        sz_mb = dst.stat().st_size / 1.0e6
        print(f"  [drive] Auto-saved -> {dst} ({sz_mb:.2f} MB)", flush=True)
        return dst
    except Exception as exc:
        print(f"  [drive] Warning: failed to copy {src.name} to {drive_dir}: {exc}", flush=True)
        return None


# =============================================================================
# Publication-Grade Frame Rendering (Mesonet Palettes + Crisp Overlays)
# =============================================================================

def _to_rgba_ramp(
    arr: np.ndarray,
    cmap: Any,
    vmin: float,
    vmax: float,
    alpha_lo: float,
    alpha_hi: float,
    min_alpha: float = 0.0,
    max_alpha: float = 1.0,
) -> np.ndarray:
    norm = np.clip((arr - vmin) / max(1.0e-9, vmax - vmin), 0.0, 1.0)
    rgba = cmap(norm)
    ramp = np.clip((arr - alpha_lo) / max(1.0e-9, alpha_hi - alpha_lo), 0.0, 1.0)
    alpha = min_alpha + (max_alpha - min_alpha) * ramp
    alpha = np.where(np.isfinite(arr) & (arr >= alpha_lo), alpha, 0.0)
    rgba[..., 3] = alpha
    return rgba


def _draw_base_map(
    ax: plt.Axes,
    vg: ViewGrid,
    map_layers: list[tuple[list[np.ndarray], str, float, int]],
    spc_features: list[dict[str, Any]],
    land_mask_view: np.ndarray | None = None,
    bg_color: str = "#e9eef5",
    show_spc: bool = True,
    dark_bg: bool = False,
) -> None:
    ax.set_facecolor(bg_color)
    # Subtle offline land-mask coastline fallback if no Natural Earth vectors loaded
    if not map_layers and land_mask_view is not None and np.any(np.isfinite(land_mask_view)):
        try:
            ax.contour(
                vg.lon_1d, vg.lat_1d, land_mask_view, levels=[0.5],
                colors="#cbd5e1" if dark_bg else "#334155", linewidths=0.8, zorder=6,
            )
        except Exception:
            pass
    for segs, color, lw, zord in map_layers:
        if segs:
            draw_col = ("#cbd5e1" if zord >= 7 else "#94a3b8") if dark_bg else color
            ax.add_collection(LineCollection(segs, colors=draw_col, linewidths=lw, zorder=zord, antialiased=True))
    if show_spc and spc_features:
        for feat in spc_features:
            if feat["label"] == "TSTM" and vg.tag == "spc" and any(f["rank"] >= 4 for f in spc_features):
                # Keep TSTM subtle when higher severe risks exist (outline only, dark casing)
                lc = LineCollection(
                    feat["rings"], colors=feat["color"], linewidths=1.1,
                    linestyles="--", alpha=0.80, zorder=8, antialiased=True,
                )
                lc.set_path_effects([pe.Stroke(linewidth=2.2, foreground="#1e293b", alpha=0.55), pe.Normal()])
                ax.add_collection(lc)
            else:
                lc = LineCollection(
                    feat["rings"], colors=feat["color"], linewidths=feat["lw"],
                    linestyles=feat["ls"], alpha=0.98, zorder=8 + feat["rank"] * 0.1, antialiased=True,
                )
                lc.set_path_effects([
                    pe.Stroke(linewidth=feat["lw"] + 1.4, foreground="#0f172a", alpha=0.78),
                    pe.Normal(),
                ])
                ax.add_collection(lc)
    ax.set_xlim(vg.lon0, vg.lon1)
    ax.set_ylim(vg.lat0, vg.lat1)
    ax.set_aspect(vg.aspect, adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.45, color="#64748b", alpha=0.35, zorder=5)
    ax.tick_params(labelsize=7.5, colors="#334155", length=2.5, width=0.6)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{abs(x):.0f}°{'W' if x < 0 else 'E'}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{abs(y):.0f}°{'N' if y >= 0 else 'S'}"))
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")
        sp.set_linewidth(0.8)


def _draw_badge(ax: plt.Axes, text: str, loc: str = "upper right") -> None:
    x, ha = (0.985, "right") if "right" in loc else (0.015, "left")
    y, va = (0.980, "top") if "upper" in loc else (0.020, "bottom")
    ax.text(
        x, y, text,
        transform=ax.transAxes, ha=ha, va=va,
        fontsize=8.2, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ffffff", edgecolor="#94a3b8", alpha=0.90, lw=0.8),
        zorder=20,
    )


def _order_spc_legend_handles_row_major(spc_features: list[dict[str, Any]]) -> tuple[list[Line2D], int]:
    """Build SPC legend handles sorted strictly by risk rank (TSTM -> MRGL -> SLGT -> ENH -> MDT -> HIGH)
    and permuted so Matplotlib's column-major legend layout reads left-to-right in exact rank order."""
    unique_by_lbl: dict[str, tuple[int, int, dict[str, Any]]] = {}
    for idx, f in enumerate(spc_features):
        lbl = str(f["label"])
        rank = int(f.get("rank", SPC_RISK_RANK.get(lbl.upper(), 99)))
        if lbl not in unique_by_lbl or rank < unique_by_lbl[lbl][0]:
            unique_by_lbl[lbl] = (rank, idx, f)
    ordered = [item[2] for item in sorted(unique_by_lbl.values(), key=lambda t: (t[0], t[1]))]
    row_handles = [
        Line2D([0], [0], color=f["color"], lw=f["lw"], ls=f["ls"], label=f"SPC {f['label']}")
        for f in ordered
    ]
    n = len(row_handles)
    if n <= 4:
        return row_handles, max(1, n)
    ncol = 3
    nrows = (n + ncol - 1) // ncol
    # Permute row-major list into Matplotlib's column-major slot order so row 0 reads [0, 1, 2] and row 1 reads [3, 4, ...]
    grid: list[list[Line2D]] = [[] for _ in range(ncol)]
    for r_idx, h in enumerate(row_handles):
        c = r_idx % ncol
        if (r_idx // ncol) < nrows:
            grid[c].append(h)
    col_major = [h for col_items in grid for h in col_items]
    return col_major, ncol


def _draw_spc_legend(ax: plt.Axes, spc_features: list[dict[str, Any]]) -> None:
    if not spc_features:
        return
    handles, ncol = _order_spc_legend_handles_row_major(spc_features)
    if handles:
        leg = ax.legend(
            handles=handles, loc="lower left", fontsize=6.9, framealpha=0.88,
            facecolor="#ffffff", edgecolor="#94a3b8", ncol=ncol,
            handlelength=1.5, columnspacing=0.7, borderpad=0.3,
        )
        leg.set_zorder(20)


def _fig_to_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return np.ascontiguousarray(rgba[..., :3])


def render_comparison_frame(
    *,
    var_key: str,
    vg: ViewGrid,
    map_layers: list[tuple[list[np.ndarray], str, float, int]],
    spc_features: list[dict[str, Any]],
    land_mask_view: np.ndarray | None,
    echo_field: np.ndarray,
    obs_field: np.ndarray | None,
    obs_source_label: str,
    lead_sec: float,
    valid_utc: datetime | None,
    units: str = "F",
    show_diff: bool = False,
    dpi: int = 150,
    version_label: str = DEFAULT_VERSION_LABEL,
    # Extra overlays for UH tracks
    echo_bg_dbz: np.ndarray | None = None,
    obs_bg_dbz: np.ndarray | None = None,
    uh_mode_label: str = "2-5 km UH Swath (m²/s²)",
    uh_vmax: float = 250.0,
    uh_alpha_lo: float = 15.0,
    uh_alpha_hi: float = 35.0,
    spc_reports_cum: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Render one publication-grade frame (1 panel for ir13_sim/pwat/gust, 2 panels default, or 3 with --show-diff) -> uint8 RGB."""
    if var_key in ("ir13_sim", "pwat", "gust"):
        n_panels = 1
    elif show_diff and var_key in ("t2m", "td2m", "ir13"):
        n_panels = 3
    else:
        n_panels = 2
    # Compute crisp ~1080p figure geometry
    panel_ratio = (vg.lon1 - vg.lon0) * vg.cos_lat / max(1.0e-3, vg.lat1 - vg.lat0)
    panel_ratio = float(np.clip(panel_ratio, 0.85, 1.95))
    if n_panels == 1:
        fig_h = 7.2
        fig_w = min(13.6, max(8.2, (fig_h - 1.55) * panel_ratio + 1.1))
    else:
        fig_h = 6.9 if n_panels == 2 else 6.4
        fig_w = min(16.8, max(10.8, (fig_h - 1.55) * panel_ratio * n_panels + (1.4 if n_panels == 2 else 2.2)))

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="#ffffff")
    extent = [vg.lon0, vg.lon1, vg.lat0, vg.lat1]

    # Header text
    lead_min = int(round(lead_sec / 60.0))
    lh, lm = divmod(abs(lead_min), 60)
    lead_str = f"F{lh:03d}" if lm == 0 else f"F{lh:03d}m{lm:02d}"
    time_str = f"Valid {valid_utc.strftime('%Y-%m-%d %H:%MZ')}  ({lead_str})" if valid_utc is not None else lead_str

    u_sym = "°F" if units.upper() == "F" else "°C"
    gust_u = "mph" if units.upper() == "F" else "m/s"
    var_titles = {
        "t2m":      f"2 m Temperature ({u_sym}) — ECHO vs NOAA {obs_source_label}",
        "td2m":     f"2 m Dewpoint ({u_sym}) — ECHO vs NOAA {obs_source_label}",
        "refl":     "Composite Reflectivity (dBZ) — ECHO vs NOAA MRMS",
        "pwat":     "Precipitable Water (mm)",
        "gust":     f"Instantaneous 10 m Surface Wind Gusts ({gust_u})",
        "uh":       "Updraft Helicity Swath vs NOAA MRMS Mid-Level Rotation Track + SPC Reports",
        "ir13":     f"Simulated GOES Band 13 (10.3 µm Clean IR, °C) — ECHO vs {obs_source_label}",
        "ir13_sim": "Simulated GOES Band 13 (10.3 µm Clean IR, °C)",
    }
    ver_prefix = _format_echo_version_label(version_label)
    title_left = f"{ver_prefix} · {var_titles[var_key]}"
    title_right = f"{vg.label}  |  {time_str}"

    # Compute horizontal panel bounds first so header text aligns cleanly and never collides
    bot_y = 0.145
    if n_panels == 1:
        ax_left = 0.055
        w_each = 0.890
        gap = 0.0
        ax_right = ax_left + w_each
    elif n_panels == 2:
        ax_left = 0.032
        gap = 0.042
        w_each = (0.950 - gap) / 2.0
        ax_right = ax_left + 2.0 * w_each + gap
    else:
        ax_left = 0.030
        gap = 0.034
        w_each = (0.946 - 2.0 * gap) / 3.0
        ax_right = ax_left + 3.0 * w_each + 2.0 * gap

    # Always use crisp two-line stacked header on single-panel ir13_sim, and automatically fall
    # back to two-line stacked header on narrow multi-panel aspect ratios if single-line gap < 24 px.
    use_stacked_header = (n_panels == 1)
    t_hdr_l = None
    t_hdr_r = None
    if not use_stacked_header:
        t_hdr_l = fig.text(ax_left, 0.964, title_left, fontsize=12.0, fontweight="bold", color="#0f172a", ha="left", va="top")
        t_hdr_r = fig.text(ax_right, 0.964, title_right, fontsize=10.0, fontweight="bold", color="#334155", ha="right", va="top")
        try:
            renderer = fig.canvas.get_renderer()
            b_l = t_hdr_l.get_window_extent(renderer)
            b_r = t_hdr_r.get_window_extent(renderer)
            if (b_r.x0 - b_l.x1) < 24.0:
                t_hdr_l.remove()
                t_hdr_r.remove()
                use_stacked_header = True
        except Exception:
            pass

    if use_stacked_header:
        fig.text(
            ax_left, 0.978, title_left,
            fontsize=(11.6 if n_panels == 1 else 11.8),
            fontweight="bold", color="#0f172a", ha="left", va="top",
        )
        fig.text(
            ax_left, 0.940, title_right,
            fontsize=9.8, fontweight="bold", color="#334155", ha="left", va="top",
        )
        top_y = 0.865
    else:
        top_y = 0.885

    ax_h = top_y - bot_y
    if n_panels == 1:
        axes = [fig.add_axes([ax_left, bot_y, w_each, ax_h])]
    elif n_panels == 2:
        axes = [
            fig.add_axes([ax_left, bot_y, w_each, ax_h]),
            fig.add_axes([ax_left + w_each + gap, bot_y, w_each, ax_h]),
        ]
    else:
        axes = [
            fig.add_axes([ax_left, bot_y, w_each, ax_h]),
            fig.add_axes([ax_left + w_each + gap, bot_y, w_each, ax_h]),
            fig.add_axes([ax_left + 2.0 * (w_each + gap), bot_y, w_each, ax_h]),
        ]

    # Subtle background tint for missing/outside-CONUS obs
    obs_bg = "#e2e8f0"
    cmap_main: Any
    vmin = vmax = 0.0
    ticks: list[float] = []
    cb_label = ""

    if var_key in ("t2m", "td2m"):
        if var_key == "t2m":
            cmap_main = CMAP_MESONET_TEMP.with_extremes(bad=obs_bg)
            vmin, vmax = MESONET_TEMP_DOMAIN_F if units.upper() == "F" else MESONET_TEMP_DOMAIN_C
            ticks = [-40, -20, 0, 20, 32, 50, 70, 90, 110] if units.upper() == "F" else [-40, -30, -20, -10, 0, 10, 20, 30, 40]
            cb_label = f"2 m Temperature ({u_sym})  [Mesonet temp]"
        else:
            cmap_main = CMAP_MESONET_DEWPOINT.with_extremes(bad=obs_bg)
            vmin, vmax = MESONET_DEWPOINT_DOMAIN_F if units.upper() == "F" else MESONET_DEWPOINT_DOMAIN_C
            ticks = [-40, -20, 0, 20, 36, 45, 55, 60, 66, 75, 85] if units.upper() == "F" else [-40, -30, -20, -10, 0, 5, 10, 15, 20, 25, 30]
            cb_label = f"2 m Dewpoint ({u_sym})  [Mesonet dewpoint]"

        # Panel 1: ECHO (no SPC outlines on T2m/Td2m — keep surface thermodynamic maps clean!)
        _draw_base_map(axes[0], vg, map_layers, spc_features, land_mask_view, bg_color=obs_bg, show_spc=False)
        axes[0].imshow(echo_field, origin="lower", extent=extent, cmap=cmap_main, vmin=vmin, vmax=vmax, interpolation="bilinear", zorder=2)
        axes[0].set_title("ECHO Forecast", fontsize=10.5, fontweight="bold", color="#0f172a", pad=5)

        # Panel 2: RTMA / URMA (no SPC outlines on T2m/Td2m)
        _draw_base_map(axes[1], vg, map_layers, spc_features, land_mask_view, bg_color=obs_bg, show_spc=False)
        if obs_field is not None and np.any(np.isfinite(obs_field)):
            axes[1].imshow(obs_field, origin="lower", extent=extent, cmap=cmap_main, vmin=vmin, vmax=vmax, interpolation="bilinear", zorder=2)
            rmse, bias, n_ok = compute_masked_rmse_bias(echo_field, obs_field)
            if np.isfinite(rmse):
                _draw_badge(axes[1], f"RMSE: {rmse:.2f}{u_sym}   Bias: {bias:+.2f}{u_sym}\n(n={n_ok:,} valid)", loc="upper right")
        else:
            _draw_badge(axes[1], f"{obs_source_label} unavailable", loc="upper right")
        axes[1].set_title(f"NOAA {obs_source_label} (2.5 km)", fontsize=10.5, fontweight="bold", color="#0f172a", pad=5)

        # Main shared horizontal colorbar
        if n_panels == 2:
            cax = fig.add_axes([0.14, 0.068, 0.72, 0.024])
        else:
            cax = fig.add_axes([0.045, 0.068, 0.56, 0.024])
        sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap_main)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=ticks)
        cb.set_label(cb_label, fontsize=8.8, color="#1e293b", labelpad=3)
        cb.ax.tick_params(labelsize=8.0, colors="#334155")

        # Optional 3rd panel: ECHO - RTMA Difference (no SPC outlines)
        if n_panels == 3:
            _draw_base_map(axes[2], vg, map_layers, spc_features, land_mask_view, bg_color=obs_bg, show_spc=False)
            d_lim = 15.0 if units.upper() == "F" else 8.0
            d_cmap = (CMAP_MESONET_DIFF_T if var_key == "t2m" else CMAP_MESONET_DIFF_TD).with_extremes(bad=obs_bg)
            if obs_field is not None and np.any(np.isfinite(obs_field)):
                diff_f = echo_field - obs_field
                axes[2].imshow(diff_f, origin="lower", extent=extent, cmap=d_cmap, vmin=-d_lim, vmax=d_lim, interpolation="bilinear", zorder=2)
                rmse, bias, _ = compute_masked_rmse_bias(echo_field, obs_field)
                if np.isfinite(bias):
                    _draw_badge(axes[2], f"Mean Δ: {bias:+.2f}{u_sym}", loc="upper right")
            axes[2].set_title(f"ECHO − {obs_source_label} ({u_sym})", fontsize=10.5, fontweight="bold", color="#0f172a", pad=5)
            dcax = fig.add_axes([0.68, 0.068, 0.28, 0.024])
            dsm = plt.cm.ScalarMappable(norm=Normalize(vmin=-d_lim, vmax=d_lim), cmap=d_cmap)
            dsm.set_array([])
            dticks = [-15, -10, -5, 0, 5, 10, 15] if units.upper() == "F" else [-8, -4, 0, 4, 8]
            dcb = fig.colorbar(dsm, cax=dcax, orientation="horizontal", ticks=dticks)
            dcb.set_label(f"ECHO − {obs_source_label} ({u_sym})", fontsize=8.4, color="#1e293b", labelpad=3)
            dcb.ax.tick_params(labelsize=7.8, colors="#334155")

    elif var_key == "refl":
        vmin, vmax = MESONET_REFL_DOMAIN_DBZ
        bg_map = "#f1f5f9"
        # Panel 1: ECHO
        _draw_base_map(axes[0], vg, map_layers, spc_features, land_mask_view, bg_color=bg_map)
        rgba_e = _to_rgba_ramp(echo_field, CMAP_MESONET_REFL, vmin, vmax, alpha_lo=5.0, alpha_hi=12.0, min_alpha=0.0)
        axes[0].imshow(rgba_e, origin="lower", extent=extent, interpolation="nearest", zorder=3)
        emax = float(np.nanmax(echo_field)) if np.any(np.isfinite(echo_field)) else float("nan")
        axes[0].set_title("ECHO Composite Reflectivity", fontsize=10.5, fontweight="bold", color="#0f172a", pad=5)
        if np.isfinite(emax):
            _draw_badge(axes[0], f"Max: {emax:.1f} dBZ", loc="upper right")
        _draw_spc_legend(axes[0], spc_features)

        # Panel 2: MRMS
        _draw_base_map(axes[1], vg, map_layers, spc_features, land_mask_view, bg_color=bg_map)
        if obs_field is not None and np.any(np.isfinite(obs_field)):
            # Subtle tint where MRMS has no coverage (outside CONUS/radar)
            no_cov = np.where(np.isfinite(obs_field), np.nan, 1.0)
            axes[1].imshow(no_cov, origin="lower", extent=extent, cmap="Greys", vmin=0.0, vmax=6.0, alpha=0.35, zorder=1)
            rgba_o = _to_rgba_ramp(obs_field, CMAP_MESONET_REFL, vmin, vmax, alpha_lo=5.0, alpha_hi=12.0, min_alpha=0.0)
            axes[1].imshow(rgba_o, origin="lower", extent=extent, interpolation="nearest", zorder=3)
            fss20_15 = compute_fss(echo_field, obs_field, 15.0, 20.0, vg.grid_km)
            fss40_35 = compute_fss(echo_field, obs_field, 35.0, 40.0, vg.grid_km)
            omax = float(np.nanmax(obs_field)) if np.any(np.isfinite(obs_field)) else float("nan")
            f15_s = f"{fss20_15:.3f}" if np.isfinite(fss20_15) else "N/A"
            f35_s = f"{fss40_35:.3f}" if np.isfinite(fss40_35) else "N/A"
            _draw_badge(axes[1], f"FSS20(15 dBZ): {f15_s}  |  FSS40(35 dBZ): {f35_s}\nMRMS Max: {omax:.1f} dBZ", loc="upper right")
        else:
            _draw_badge(axes[1], "MRMS REFC unavailable", loc="upper right")
        axes[1].set_title("NOAA MRMS Composite Reflectivity", fontsize=10.5, fontweight="bold", color="#0f172a", pad=5)

        cax = fig.add_axes([0.14, 0.068, 0.72, 0.024])
        sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=CMAP_MESONET_REFL)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[5, 15, 25, 35, 45, 55, 65, 75])
        cb.set_label("Composite Reflectivity (dBZ)  [Mesonet reflectivity, <5 dBZ transparent]", fontsize=8.8, color="#1e293b", labelpad=3)
        cb.ax.tick_params(labelsize=8.0, colors="#334155")

    elif var_key == "uh":
        bg_map = "#f8fafc"
        gray_cmap = LinearSegmentedColormap.from_list("subtle_refl", ["#cbd5e1", "#94a3b8", "#475569"], N=128)

        # Panel 1: ECHO UH Swath over subtle grayscale reflectivity
        _draw_base_map(axes[0], vg, map_layers, spc_features, land_mask_view, bg_color=bg_map)
        if echo_bg_dbz is not None and np.any(np.isfinite(echo_bg_dbz)):
            bg_rgba = _to_rgba_ramp(echo_bg_dbz, gray_cmap, 15.0, 65.0, alpha_lo=15.0, alpha_hi=30.0, min_alpha=0.0, max_alpha=0.45)
            axes[0].imshow(bg_rgba, origin="lower", extent=extent, interpolation="nearest", zorder=2)
        rgba_uh = _to_rgba_ramp(echo_field, CMAP_MESONET_UH, 0.0, uh_vmax, alpha_lo=uh_alpha_lo, alpha_hi=uh_alpha_hi, min_alpha=0.0, max_alpha=0.92)
        axes[0].imshow(rgba_uh, origin="lower", extent=extent, interpolation="nearest", zorder=4)
        uh_max = float(np.nanmax(echo_field)) if np.any(np.isfinite(echo_field)) else 0.0
        axes[0].set_title(f"ECHO {uh_mode_label} (Running Max)", fontsize=10.3, fontweight="bold", color="#0f172a", pad=5)
        _draw_badge(axes[0], f"Peak Swath: {uh_max:.1f}", loc="upper right")
        _draw_spc_legend(axes[0], spc_features)

        # Panel 2: MRMS Mid-Level Rotation Track over subtle grayscale MRMS reflectivity + SPC Reports
        _draw_base_map(axes[1], vg, map_layers, spc_features, land_mask_view, bg_color=bg_map)
        if obs_bg_dbz is not None and np.any(np.isfinite(obs_bg_dbz)):
            no_cov = np.where(np.isfinite(obs_bg_dbz), np.nan, 1.0)
            axes[1].imshow(no_cov, origin="lower", extent=extent, cmap="Greys", vmin=0.0, vmax=6.0, alpha=0.30, zorder=1)
            bg_rgba_o = _to_rgba_ramp(obs_bg_dbz, gray_cmap, 15.0, 65.0, alpha_lo=15.0, alpha_hi=30.0, min_alpha=0.0, max_alpha=0.45)
            axes[1].imshow(bg_rgba_o, origin="lower", extent=extent, interpolation="nearest", zorder=2)
        rot_lo, rot_hi = MESONET_ROT_DOMAIN
        rot_max = float("nan")
        if obs_field is not None and np.any(np.isfinite(obs_field)):
            rgba_rot = _to_rgba_ramp(obs_field, CMAP_MESONET_UH, rot_lo, rot_hi, alpha_lo=2.0, alpha_hi=4.5, min_alpha=0.0, max_alpha=0.92)
            axes[1].imshow(rgba_rot, origin="lower", extent=extent, interpolation="nearest", zorder=4)
            rot_max = float(np.nanmax(obs_field))

        # Plot cumulative SPC Storm Reports up to valid_utc inside bbox
        n_tor = n_hail = n_wind = 0
        if spc_reports_cum:
            in_r = [
                r for r in spc_reports_cum
                if vg.lon0 <= r["lon"] <= vg.lon1 and vg.lat0 <= r["lat"] <= vg.lat1
            ]
            wind_r = [r for r in in_r if r["kind"] == "wind"]
            hail_r = [r for r in in_r if r["kind"] == "hail"]
            torn_r = [r for r in in_r if r["kind"] == "torn"]
            n_tor, n_hail, n_wind = len(torn_r), len(hail_r), len(wind_r)
            if wind_r:
                axes[1].scatter(
                    [r["lon"] for r in wind_r], [r["lat"] for r in wind_r],
                    s=18, marker="s", c="#2563eb", edgecolors="#ffffff", linewidths=0.45, alpha=0.88, zorder=12, label="Wind",
                )
            if hail_r:
                axes[1].scatter(
                    [r["lon"] for r in hail_r], [r["lat"] for r in hail_r],
                    s=20, marker="o", c="#16a34a", edgecolors="#ffffff", linewidths=0.45, alpha=0.90, zorder=13, label="Hail",
                )
            if torn_r:
                axes[1].scatter(
                    [r["lon"] for r in torn_r], [r["lat"] for r in torn_r],
                    s=38, marker="^", c="#dc2626", edgecolors="#ffffff", linewidths=0.65, alpha=0.96, zorder=14, label="Tornado",
                )
            rep_handles = [
                Line2D([0], [0], marker="^", color="w", markerfacecolor="#dc2626", markeredgecolor="#ffffff", markersize=7, label=f"Tor ({n_tor})"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#16a34a", markeredgecolor="#ffffff", markersize=6, label=f"Hail ({n_hail})"),
                Line2D([0], [0], marker="s", color="w", markerfacecolor="#2563eb", markeredgecolor="#ffffff", markersize=6, label=f"Wind ({n_wind})"),
            ]
            rleg = axes[1].legend(
                handles=rep_handles, loc="lower left", fontsize=7.2, framealpha=0.88,
                facecolor="#ffffff", edgecolor="#94a3b8", ncol=3, handletextpad=0.3, columnspacing=0.7, borderpad=0.3,
            )
            rleg.set_zorder(20)

        rot_s = f"{rot_max:.1f}" if np.isfinite(rot_max) else "N/A"
        _draw_badge(axes[1], f"MRMS Peak Rot: {rot_s}×10⁻³ s⁻¹\nSPC Rpts: {n_tor}T / {n_hail}H / {n_wind}W", loc="upper right")
        axes[1].set_title(f"NOAA MRMS {obs_source_label} + SPC Reports", fontsize=10.3, fontweight="bold", color="#0f172a", pad=5)

        # Dual colorbars under left (ECHO UH) & right (MRMS Rotation) panels
        cax_l = fig.add_axes([0.045, 0.068, 0.42, 0.022])
        sm_l = plt.cm.ScalarMappable(norm=Normalize(vmin=0.0, vmax=uh_vmax), cmap=CMAP_MESONET_UH)
        sm_l.set_array([])
        cb_l = fig.colorbar(sm_l, cax=cax_l, orientation="horizontal")
        cb_l.set_label(f"ECHO {uh_mode_label}  [Mesonet cape]", fontsize=8.3, color="#1e293b", labelpad=3)
        cb_l.ax.tick_params(labelsize=7.8, colors="#334155")

        cax_r = fig.add_axes([0.535, 0.068, 0.42, 0.022])
        sm_r = plt.cm.ScalarMappable(norm=Normalize(vmin=rot_lo, vmax=rot_hi), cmap=CMAP_MESONET_UH)
        sm_r.set_array([])
        cb_r = fig.colorbar(sm_r, cax=cax_r, orientation="horizontal", ticks=[0, 2, 4, 6, 8, 10, 12, 14, 16])
        cb_r.set_label("MRMS Mid-Level Rotation Track (×10⁻³ s⁻¹)  [Mesonet cape]", fontsize=8.3, color="#1e293b", labelpad=3)
        cb_r.ax.tick_params(labelsize=7.8, colors="#334155")

    elif var_key == "ir13":
        # Exact Mesonet IR Band 13 palette (180..320 K = -93.15..+46.85 C); STRICTLY NO SPC OUTLINES!
        ir_bg = "#1e293b"
        cmap_main = CMAP_MESONET_IR.with_extremes(bad=ir_bg)
        vmin, vmax = MESONET_IR_DOMAIN_C
        ticks = [-90, -80, -70, -60, -50, -40, -30, -20, 0, 20, 40]
        cb_label = "10.3 µm Clean IR Brightness Temperature (°C)  [Mesonet ir, 180–320 K]"

        # Panel 1: ECHO Simulated GOES Band 13 (NO SPC outlines!)
        _draw_base_map(axes[0], vg, map_layers, spc_features, land_mask_view, bg_color=ir_bg, show_spc=False, dark_bg=True)
        axes[0].imshow(echo_field, origin="lower", extent=extent, cmap=cmap_main, vmin=vmin, vmax=vmax, interpolation="bilinear", zorder=2)
        emin = float(np.nanmin(echo_field)) if np.any(np.isfinite(echo_field)) else float("nan")
        axes[0].set_title("ECHO Simulated GOES Band 13 (10.3 µm)", fontsize=10.3, fontweight="bold", color="#0f172a", pad=5)
        if np.isfinite(emin):
            _draw_badge(axes[0], f"Min Cloud Top: {emin:.1f}°C", loc="upper right")

        # Panel 2: Real NOAA GOES-19 ABI L1b Band 13 (NO SPC outlines!)
        _draw_base_map(axes[1], vg, map_layers, spc_features, land_mask_view, bg_color=ir_bg, show_spc=False, dark_bg=True)
        if obs_field is not None and np.any(np.isfinite(obs_field)):
            axes[1].imshow(obs_field, origin="lower", extent=extent, cmap=cmap_main, vmin=vmin, vmax=vmax, interpolation="bilinear", zorder=2)
            omin = float(np.nanmin(obs_field))
            rmse, bias, n_ok = compute_masked_rmse_bias(echo_field, obs_field)
            if np.isfinite(rmse):
                _draw_badge(
                    axes[1],
                    f"RMSE: {rmse:.2f}°C   Bias: {bias:+.2f}°C\nGOES Min: {omin:.1f}°C  (n={n_ok:,})",
                    loc="upper right",
                )
            elif np.isfinite(omin):
                _draw_badge(axes[1], f"GOES Min: {omin:.1f}°C", loc="upper right")
        else:
            _draw_badge(axes[1], f"{obs_source_label} unavailable", loc="upper right")
        axes[1].set_title(f"NOAA {obs_source_label} Band 13 (10.3 µm)", fontsize=10.3, fontweight="bold", color="#0f172a", pad=5)

        if n_panels == 2:
            cax = fig.add_axes([0.14, 0.068, 0.72, 0.024])
        else:
            cax = fig.add_axes([0.045, 0.068, 0.56, 0.024])
        sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap_main)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=ticks)
        cb.set_label(cb_label, fontsize=8.8, color="#1e293b", labelpad=3)
        cb.ax.tick_params(labelsize=8.0, colors="#334155")

        # Optional 3rd panel: ECHO - GOES-19 Difference (NO SPC outlines!)
        if n_panels == 3:
            _draw_base_map(axes[2], vg, map_layers, spc_features, land_mask_view, bg_color=obs_bg, show_spc=False)
            d_lim = 30.0
            d_cmap = CMAP_MESONET_DIFF_T.with_extremes(bad=obs_bg)
            if obs_field is not None and np.any(np.isfinite(obs_field)):
                diff_f = echo_field - obs_field
                axes[2].imshow(diff_f, origin="lower", extent=extent, cmap=d_cmap, vmin=-d_lim, vmax=d_lim, interpolation="bilinear", zorder=2)
                _, bias, _ = compute_masked_rmse_bias(echo_field, obs_field)
                if np.isfinite(bias):
                    _draw_badge(axes[2], f"Mean Δ: {bias:+.2f}°C", loc="upper right")
            axes[2].set_title(f"ECHO − {obs_source_label} (°C)", fontsize=10.3, fontweight="bold", color="#0f172a", pad=5)
            dcax = fig.add_axes([0.68, 0.068, 0.28, 0.024])
            dsm = plt.cm.ScalarMappable(norm=Normalize(vmin=-d_lim, vmax=d_lim), cmap=d_cmap)
            dsm.set_array([])
            dcb = fig.colorbar(dsm, cax=dcax, orientation="horizontal", ticks=[-30, -20, -10, 0, 10, 20, 30])
            dcb.set_label(f"ECHO − {obs_source_label} (°C)", fontsize=8.4, color="#1e293b", labelpad=3)
            dcb.ax.tick_params(labelsize=7.8, colors="#334155")

    elif var_key == "ir13_sim":
        # Standalone sim-only ECHO GOES Band 13 (single crisp full-width panel, NO GOES obs, STRICTLY NO SPC OUTLINES!)
        ir_bg = "#1e293b"
        cmap_main = CMAP_MESONET_IR.with_extremes(bad=ir_bg)
        vmin, vmax = MESONET_IR_DOMAIN_C
        ticks = [-90, -80, -70, -60, -50, -40, -30, -20, 0, 20, 40]
        cb_label = "10.3 µm Clean IR Brightness Temperature (°C)  [Mesonet ir, 180–320 K]"

        _draw_base_map(axes[0], vg, map_layers, spc_features, land_mask_view, bg_color=ir_bg, show_spc=False, dark_bg=True)
        axes[0].imshow(echo_field, origin="lower", extent=extent, cmap=cmap_main, vmin=vmin, vmax=vmax, interpolation="bilinear", zorder=2)
        emin = float(np.nanmin(echo_field)) if np.any(np.isfinite(echo_field)) else float("nan")
        axes[0].set_title("ECHO Forecast — 10.3 µm Clean IR Window", fontsize=10.5, fontweight="bold", color="#0f172a", pad=5)
        if np.isfinite(emin):
            _draw_badge(axes[0], f"Min Cloud Top: {emin:.1f}°C", loc="upper right")

        cax = fig.add_axes([0.12, 0.068, 0.76, 0.024])
        sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap_main)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=ticks)
        cb.set_label(cb_label, fontsize=8.8, color="#1e293b", labelpad=3)
        cb.ax.tick_params(labelsize=8.0, colors="#334155")

    elif var_key == "pwat":
        pw_bg = "#eef2f6"
        cmap_main = CMAP_MESONET_PWAT.with_extremes(bad=pw_bg)
        vmin, vmax = MESONET_PWAT_DOMAIN_MM
        ticks = [0, 5, 10, 15, 20, 25, 30, 40, 50, 60]
        cb_label = "Total Column Precipitable Water (mm)"

        _draw_base_map(axes[0], vg, map_layers, spc_features, land_mask_view, bg_color=pw_bg, show_spc=False)
        axes[0].imshow(echo_field, origin="lower", extent=extent, cmap=cmap_main, vmin=vmin, vmax=vmax, interpolation="bilinear", zorder=2)
        emax = float(np.nanmax(echo_field)) if np.any(np.isfinite(echo_field)) else float("nan")
        axes[0].set_title("ECHO Forecast — Precipitable Water (PWAT)", fontsize=10.5, fontweight="bold", color="#0f172a", pad=5)
        if np.isfinite(emax):
            _draw_badge(axes[0], f"Max PWAT: {emax:.1f} mm", loc="upper right")

        cax = fig.add_axes([0.12, 0.068, 0.76, 0.024])
        sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap_main)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=ticks)
        cb.set_label(cb_label, fontsize=8.8, color="#1e293b", labelpad=3)
        cb.ax.tick_params(labelsize=8.0, colors="#334155")

    elif var_key == "gust":
        g_bg = "#eef2f6"
        cmap_main = CMAP_MESONET_GUST.with_extremes(bad=g_bg)
        if units.upper() == "F":
            vmin, vmax = MESONET_GUST_DOMAIN_MPH
            ticks = [0, 10, 20, 30, 40, 50, 58, 70]
            cb_label = "Instantaneous 10 m Surface Wind Gust (mph; 58 mph = NWS Severe)"
            g_sym = "mph"
        else:
            vmin, vmax = (0.0, 35.0)
            ticks = [0, 5, 10, 15, 20, 26, 30, 35]
            cb_label = "Instantaneous 10 m Surface Wind Gust (m/s; 26 m/s = Severe)"
            g_sym = "m/s"

        _draw_base_map(axes[0], vg, map_layers, spc_features, land_mask_view, bg_color=g_bg, show_spc=False)
        axes[0].imshow(echo_field, origin="lower", extent=extent, cmap=cmap_main, vmin=vmin, vmax=vmax, interpolation="bilinear", zorder=2)
        emax = float(np.nanmax(echo_field)) if np.any(np.isfinite(echo_field)) else float("nan")
        axes[0].set_title(f"ECHO Forecast — Instantaneous 10 m Surface Wind Gusts ({g_sym})", fontsize=10.5, fontweight="bold", color="#0f172a", pad=5)
        if np.isfinite(emax):
            _draw_badge(axes[0], f"Peak Gust: {emax:.1f} {g_sym}", loc="upper right")

        cax = fig.add_axes([0.12, 0.068, 0.76, 0.024])
        sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap_main)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=ticks)
        cb.set_label(cb_label, fontsize=8.8, color="#1e293b", labelpad=3)
        cb.ax.tick_params(labelsize=8.0, colors="#334155")

    rgb = _fig_to_rgb(fig)
    plt.close(fig)
    return rgb


# =============================================================================
# Main Export Pipeline
# =============================================================================

def export_echo_mp4s(
    *,
    forecast_nc: str | Path,
    out_dir: str | Path,
    cache_dir: str | Path,
    subhourly_nc: str | Path | None = None,
    init_utc: str | datetime | None = None,
    vars_list: list[str] | None = None,
    zooms_list: list[str] | None = None,
    units: str = "F",
    show_diff: bool = False,
    fps: float = 2.0,
    subhourly_fps: float | None = None,
    dpi: int = 150,
    crf: int = 18,
    max_workers: int = 6,
    spc_date_override: str | None = None,
    drive_dir: str | None = "auto",
    ffmpeg_exe: str | None = None,
    offline: bool = False,
    step_stride: int = 1,
    save_previews: bool = True,
    version_label: str = DEFAULT_VERSION_LABEL,
) -> dict[str, Any]:
    """Run full ECHO -> RTMA/MRMS/SPC comparison MP4 export pipeline (with optional 15-min subhourly stream)."""
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    cache_path = Path(cache_dir).resolve()
    cache_path.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parent.parent

    req_vars = [v.strip().lower() for v in (vars_list or ["t2m", "td2m", "refl", "pwat", "gust", "uh", "ir13", "ir13_sim"]) if v.strip()]
    req_zooms = [z.strip() for z in (zooms_list or ["spc", "full"]) if z.strip()]
    units = "C" if units.strip().upper().startswith("C") else "F"
    ver_prefix = _format_echo_version_label(version_label)

    # Resolve optional 15-min subhourly NetCDF ('auto' checks sibling *_subhourly.nc next to forecast_nc)
    sh_path: Path | None = None
    if subhourly_nc is not None and str(subhourly_nc).strip().lower() not in ("", "none", "off"):
        if str(subhourly_nc).strip().lower() == "auto":
            fc_p = Path(forecast_nc)
            cand = fc_p.with_name(fc_p.name.replace("_forecast.nc", "_subhourly.nc"))
            if cand != fc_p and cand.exists():
                sh_path = cand
            elif (fc_p.parent / "echo_v544_subhourly.nc").exists():
                sh_path = fc_p.parent / "echo_v544_subhourly.nc"
        else:
            cand = Path(subhourly_nc)
            if cand.exists():
                sh_path = cand

    print("=" * 72, flush=True)
    print(f"  {ver_prefix} -> H.264 MP4 Comparison Exporter (RTMA + MRMS + GOES-19 + SPC)", flush=True)
    print("=" * 72, flush=True)

    SUBHOURLY_ELIGIBLE = {"t2m", "td2m", "refl", "pwat", "gust"}
    sh_ds_ctx = ForecastDataset(sh_path) if sh_path is not None else None
    with ForecastDataset(forecast_nc) as ds:
        sh_ds = sh_ds_ctx.__enter__() if sh_ds_ctx is not None else None
        try:
            lat = ds.read_array("lat")
            lon = ds.read_array("lon")
            lon = np.where(lon > 180.0, lon - 360.0, lon).astype(np.float32)
            h_topo = ds.read_array("h_topo") if ds.has_var("h_topo") else None
            land_mask = ds.read_array("land_mask") if ds.has_var("land_mask") else None
            times_s = ds.read_times_s()
            ny, nx = lat.shape

            if isinstance(init_utc, datetime):
                init_dt: datetime | None = init_utc.astimezone(timezone.utc)
            elif isinstance(init_utc, str) and init_utc.strip():
                init_dt = parse_utc(init_utc)
            else:
                init_dt = ds.infer_init_utc()

            t_indices = list(range(0, len(times_s), max(1, int(step_stride))))
            valid_times = [init_dt + timedelta(seconds=float(times_s[ti])) for ti in t_indices] if init_dt is not None else []
            drive_target = resolve_drive_dir(drive_dir, init_dt)

            sh_times_s = sh_ds.read_times_s() if sh_ds is not None else np.array([], dtype=np.float64)
            sh_t_indices = list(range(0, len(sh_times_s), max(1, int(step_stride)))) if sh_ds is not None else []
            sh_valid_times = (
                [init_dt + timedelta(seconds=float(sh_times_s[ti])) for ti in sh_t_indices]
                if (sh_ds is not None and init_dt is not None)
                else []
            )
            # Auto-scale subhourly playback FPS to keep the same forecast-hours/sec pace as hourly videos
            if subhourly_fps is not None:
                eff_sh_fps = float(subhourly_fps)
            elif len(times_s) >= 2 and len(sh_times_s) >= 2:
                hr_dt = max(1.0, float(times_s[1] - times_s[0]))
                sh_dt = max(1.0, float(sh_times_s[1] - sh_times_s[0]))
                ratio = max(1.0, round(hr_dt / sh_dt))
                eff_sh_fps = min(10.0, float(fps) * ratio)
            else:
                eff_sh_fps = float(fps)

            # Resolve ECHO forecast variable names (hourly + optional subhourly)
            def _resolve_vars(dso: ForecastDataset) -> dict[str, str | None]:
                return {
                    "t2m":  dso.find_var(("t2m_mean", "t2m", "T2M", "tmp2m")),
                    "td2m": dso.find_var(("td2m_mean", "td2m", "dpt2m_mean", "dpt2m")),
                    "q2m":  dso.find_var(("q2m_mean", "q2m", "Q2M", "spfh2m")),
                    "psfc": dso.find_var(("psfc_mean", "p_sfc_mean", "p_sfc", "psfc", "PSFC")),
                    "refl": dso.find_var(("dbz_comp_mean", "dbz_comp_pmm", "dbz_comp_max", "dbz_comp", "refl_comp", "refc")),
                    "pwat": dso.find_var(("pwat_mm_mean", "pwat_mean", "pwat", "PWAT")),
                    "gust": dso.find_var(("gust_10m_mean", "gust_mean", "gust_10m", "GUST")),
                    "uh":   dso.find_var(("swath_uh_2_5_max", "uh_2_5_mean", "uh_max", "uh_2_5km", "uh_2_5", "uh", "mxuphl_2_5km")),
                    "wmax": dso.find_var(("swath_w_up_max", "w_max", "w_up_max")),
                    "ir13": dso.find_var(("bt_ir103_mean", "bt_ir103", "bt_ir13_mean", "bt_ir13", "ir13_bt_mean", "abi_c13_bt")),
                }

            hr_vars = _resolve_vars(ds)
            sh_vars = _resolve_vars(sh_ds) if sh_ds is not None else {}

            def _has_vkey(vmap: dict[str, str | None], vkey: str) -> bool:
                if vkey == "t2m":
                    return vmap.get("t2m") is not None
                if vkey == "td2m":
                    return (vmap.get("td2m") is not None) or (vmap.get("q2m") is not None)
                if vkey == "refl":
                    return vmap.get("refl") is not None
                if vkey == "pwat":
                    return vmap.get("pwat") is not None
                if vkey == "gust":
                    return vmap.get("gust") is not None
                if vkey == "uh":
                    return (vmap.get("uh") is not None) or (vmap.get("wmax") is not None) or (vmap.get("refl") is not None)
                if vkey in ("ir13", "ir13_sim"):
                    return vmap.get("ir13") is not None
                return False

            def _use_subhourly(vkey: str) -> bool:
                return (
                    sh_ds is not None
                    and len(sh_t_indices) > 0
                    and (vkey in SUBHOURLY_ELIGIBLE)
                    and _has_vkey(sh_vars, vkey)
                )

            v_t2m = hr_vars["t2m"]
            v_td2m = hr_vars["td2m"]
            v_q2m = hr_vars["q2m"]
            v_refl = hr_vars["refl"]
            v_uh = hr_vars["uh"]
            v_wmax = hr_vars["wmax"]
            v_ir13 = hr_vars["ir13"]

            p0_ref = float(ds.global_attrs.get("p_sfc_ref", 101325.0))
            psfc_topo = estimate_psfc_pa_from_topo(h_topo, (ny, nx), p0_pa=p0_ref)
            q2m_units_hr = ds.var_units(v_q2m) if v_q2m else ""
            q2m_units_sh = sh_ds.var_units(sh_vars["q2m"]) if (sh_ds is not None and sh_vars.get("q2m")) else ""

            print(f"  Forecast NC : {forecast_nc} ({ds._backend}, {ny}x{nx}, {len(t_indices)} frames @ {fps:g} fps)", flush=True)
            if sh_ds is not None:
                print(f"  Subhourly NC: {sh_path} ({sh_ds._backend}, {len(sh_t_indices)} frames @ {eff_sh_fps:g} fps)", flush=True)
            print(f"  Init UTC    : {init_dt.strftime('%Y-%m-%dT%H:%M:%SZ') if init_dt else 'Unknown (relative lead only)'}", flush=True)
            print(
                f"  Variables   : t2m={v_t2m}, td2m={v_td2m or f'Bolton({v_q2m})'}, refl={v_refl}, "
                f"pwat={sh_vars.get('pwat') or hr_vars['pwat']}, gust={sh_vars.get('gust') or hr_vars['gust']}, "
                f"uh={v_uh or v_wmax or 'refl>=40dBZ'}, ir13={v_ir13 or 'missing (skip)'}",
                flush=True,
            )
            print(f"  Requested   : vars={req_vars}  zooms={req_zooms}  units={units}  fps={fps}  dpi={dpi}", flush=True)
            print(f"  Drive Sync  : {drive_target if drive_target else 'disabled'}", flush=True)

            # 1. Fetch SPC Day 1 Outlook & Storm Reports (once, shared across all zooms/videos)
            spc_features: list[dict[str, Any]] = []
            spc_reports: list[dict[str, Any]] = []
            spc_date: datetime | None = None
            if spc_date_override:
                spc_date = datetime.strptime(spc_date_override.strip(), "%Y%m%d").replace(hour=12, tzinfo=timezone.utc)
            elif valid_times:
                spc_date = infer_spc_convective_date(valid_times)

            if spc_date is not None:
                if not offline:
                    print(f"\n[1/4] Fetching SPC Day 1 Outlook & Storm Reports for {spc_date.strftime('%Y-%m-%d')}...", flush=True)
                    gj = fetch_spc_day1_outlook(spc_date, cache_path)
                    spc_features = parse_spc_outlook_features(gj)
                    spc_reports = fetch_spc_storm_reports(spc_date, cache_path)
                else:
                    # Offline mode still reads any pre-cached SPC files cleanly
                    cached_gj = cache_path / "spc" / f"day1otlk_{spc_date.strftime('%Y%m%d')}_cat.geojson"
                    if cached_gj.exists():
                        try:
                            spc_features = parse_spc_outlook_features(json.loads(cached_gj.read_text(encoding="utf-8")))
                        except Exception:
                            pass
                    cached_rpts = cache_path / "spc" / f"{spc_date.strftime('%y%m%d')}_rpts_filtered.csv"
                    if cached_rpts.exists():
                        try:
                            spc_reports = parse_spc_reports_csv(cached_rpts.read_text(encoding="utf-8", errors="ignore"), spc_date)
                        except Exception:
                            pass
                if spc_features or spc_reports:
                    print(
                        f"  SPC Outlook: {len(spc_features)} risk polygons ({[f['label'] for f in spc_features]}) | "
                        f"Reports: {len(spc_reports)} total",
                        flush=True,
                    )

            # 2. Compute peak convective activity 2D field (for --zooms auto or SPC fallback)
            activity_2d: np.ndarray | None = None
            if any(z.lower() in ("auto", "spc") for z in req_zooms) and (v_refl is not None or v_uh is not None):
                act_var = v_refl if v_refl is not None else v_uh
                assert act_var is not None
                act = np.full((ny, nx), -1.0e9, dtype=np.float32)
                for ti in t_indices:
                    sl = ds.read_array(act_var, t_idx=ti)
                    act = np.fmax(act, np.where(np.isfinite(sl), sl, -1.0e9))
                activity_2d = np.where(act > -1.0e8, act, np.nan)

            # 3. Build ViewGrids + Clipped Map Layers for every requested zoom (shared across all vars)
            views: list[tuple[ViewGrid, list[tuple[list[np.ndarray], str, float, int]], np.ndarray | None]] = []
            for zspec in req_zooms:
                ztag, zlbl, zbbox = resolve_zoom_spec(zspec, lat, lon, spc_features, activity_2d)
                vg = ViewGrid(ztag, zlbl, zbbox, lat, lon, ds.global_attrs)
                mlayers = load_map_layers_for_bbox(zbbox, cache_path, repo_root, allow_network=(not offline))
                lm_view = vg.map_echo(land_mask) if land_mask is not None else None
                views.append((vg, mlayers, lm_view))
                print(
                    f"  Zoom [{ztag:5s}]: {zlbl} -> lon[{zbbox[0]:.2f}, {zbbox[1]:.2f}] lat[{zbbox[2]:.2f}, {zbbox[3]:.2f}] "
                    f"({vg.nx}x{vg.ny} px, ~{vg.grid_km:.1f} km/px, {sum(len(l[0]) for l in mlayers)} map segs)",
                    flush=True,
                )

            # 4. Pre-fetch live RTMA (top-of-hour), MRMS (supports 15-min subhourly!) & GOES-19 Band 13 in parallel
            need_rtma_t = "t2m" in req_vars
            need_rtma_td = "td2m" in req_vars
            need_mrms_refl = ("refl" in req_vars) or ("uh" in req_vars)
            need_mrms_rot = "uh" in req_vars
            need_goes_ir13 = ("ir13" in req_vars) and (v_ir13 is not None)
            prefer_goes_radf = any((vg.lat1 > 50.5 or vg.lon0 < -128.0) for vg, _, _ in views)

            rtma_by_dt: dict[datetime, dict[str, Any] | None] = {}
            mrms_refl_by_dt: dict[datetime, tuple[np.ndarray, np.ndarray, np.ndarray, str] | None] = {}
            mrms_rot_by_dt: dict[datetime, tuple[np.ndarray, np.ndarray, np.ndarray, str] | None] = {}
            goes_ir13_by_dt: dict[datetime, dict[str, Any] | None] = {}

            rtma_dts: set[datetime] = set()
            mrms_refl_dts: set[datetime] = set()
            mrms_rot_dts: set[datetime] = set()
            goes_dts: set[datetime] = set()
            if valid_times:
                if need_rtma_t or need_rtma_td:
                    if need_rtma_t:
                        for vdt in (sh_valid_times if _use_subhourly("t2m") else valid_times):
                            rtma_dts.add(vdt.replace(minute=0, second=0, microsecond=0))
                    if need_rtma_td:
                        for vdt in (sh_valid_times if _use_subhourly("td2m") else valid_times):
                            rtma_dts.add(vdt.replace(minute=0, second=0, microsecond=0))
                if need_mrms_refl:
                    if "refl" in req_vars:
                        for vdt in (sh_valid_times if _use_subhourly("refl") else valid_times):
                            mrms_refl_dts.add(vdt)
                    if "uh" in req_vars:
                        for vdt in valid_times:
                            mrms_refl_dts.add(vdt)
                if need_mrms_rot:
                    for vdt in valid_times:
                        mrms_rot_dts.add(vdt)
                if need_goes_ir13:
                    for vdt in valid_times:
                        goes_dts.add(vdt)

            all_obs_dts = sorted(rtma_dts | mrms_refl_dts | mrms_rot_dts | goes_dts)
            if not offline and all_obs_dts:
                print(
                    f"\n[2/4] Downloading & caching NOAA obs in parallel "
                    f"(RTMA={len(rtma_dts)}, MRMS_REFC={len(mrms_refl_dts)}, MRMS_ROT={len(mrms_rot_dts)}, "
                    f"GOES={len(goes_dts)}, workers={max_workers})...",
                    flush=True,
                )

                def _fetch_dt(vdt: datetime) -> tuple[datetime, Any, Any, Any, Any]:
                    r_res = fetch_rtma_t2m_td2m(vdt, cache_path, need_t2m=need_rtma_t, need_td2m=need_rtma_td) if (vdt in rtma_dts) else None
                    m_ref = fetch_mrms_product(vdt, ("MergedReflectivityQCComposite_00.50",), cache_path) if (vdt in mrms_refl_dts) else None
                    m_rot = fetch_mrms_product(
                        vdt,
                        ("RotationTrackML60min_00.50", "RotationTrack60min_00.50", "MergedAzShear_3-6kmAGL_00.50"),
                        cache_path,
                    ) if (vdt in mrms_rot_dts) else None
                    g_ir = fetch_goes_ir13(vdt, cache_path, prefer_full_disk=prefer_goes_radf) if (vdt in goes_dts) else None
                    return vdt, r_res, m_ref, m_rot, g_ir

                with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
                    for vdt, r_res, m_ref, m_rot, g_ir in pool.map(_fetch_dt, all_obs_dts):
                        if vdt in rtma_dts:
                            rtma_by_dt[vdt] = r_res
                        if vdt in mrms_refl_dts:
                            mrms_refl_by_dt[vdt] = m_ref
                        if vdt in mrms_rot_dts:
                            mrms_rot_by_dt[vdt] = m_rot
                        if vdt in goes_dts:
                            goes_ir13_by_dt[vdt] = g_ir

                print(
                    f"  Fetched: RTMA={sum(1 for v in rtma_by_dt.values() if v)}/{len(rtma_dts)}, "
                    f"MRMS_REFC={sum(1 for v in mrms_refl_by_dt.values() if v)}/{len(mrms_refl_dts)}, "
                    f"MRMS_ROT={sum(1 for v in mrms_rot_by_dt.values() if v)}/{len(mrms_rot_dts)}, "
                    f"GOES_IR13={sum(1 for v in goes_ir13_by_dt.values() if v)}/{len(goes_dts)}",
                    flush=True,
                )

            # 5. Pre-read ECHO 2D fields into view space & render each video
            print(f"\n[3/4] Rendering & encoding H.264 MP4s (crf={crf}, fps={fps}, subhourly_fps={eff_sh_fps:g}, dpi={dpi})...", flush=True)
            outputs: list[dict[str, Any]] = []

            var_obs_tag = {
                "t2m": "rtma",
                "td2m": "rtma",
                "refl": "mrms",
                "pwat": "sim",
                "gust": "sim",
                "uh": "mrms",
                "ir13": "goes-19",
                "ir13_sim": "sim",
            }
            var_file_stem = {
                "t2m": "t2m_vs_rtma",
                "td2m": "td2m_vs_rtma",
                "refl": "refl_vs_mrms",
                "pwat": "pwat_sim",
                "gust": "gust_sim",
                "uh": "uh_tracks_vs_mrms",
                "ir13": "ir13_vs_goes",
                "ir13_sim": "ir13_sim",
            }

            for vkey in req_vars:
                if vkey not in var_file_stem:
                    print(f"  [skip] Unknown variable key: {vkey!r}", flush=True)
                    continue
                use_sh = _use_subhourly(vkey)
                cur_ds = sh_ds if use_sh else ds
                assert cur_ds is not None
                cur_vars = sh_vars if use_sh else hr_vars
                cur_times_s = sh_times_s if use_sh else times_s
                cur_t_indices = sh_t_indices if use_sh else t_indices
                cur_valid_times = sh_valid_times if use_sh else valid_times
                cur_fps = eff_sh_fps if use_sh else float(fps)
                cur_q2m_units = q2m_units_sh if use_sh else q2m_units_hr

                if not _has_vkey(cur_vars, vkey):
                    print(f"  [skip] Required variable for {vkey!r} not found in NetCDF.", flush=True)
                    continue

                cv_t2m = cur_vars["t2m"]
                cv_td2m = cur_vars["td2m"]
                cv_q2m = cur_vars["q2m"]
                cv_psfc = cur_vars["psfc"]
                cv_refl = cur_vars["refl"]
                cv_pwat = cur_vars["pwat"]
                cv_gust = cur_vars["gust"]
                cv_uh = cur_vars["uh"]
                cv_wmax = cur_vars["wmax"]
                cv_ir13 = cur_vars["ir13"]

                for vg, mlayers, lm_view in views:
                    mp4_name = f"{var_file_stem[vkey]}_{vg.tag}.mp4"
                    mp4_path = out_path / mp4_name
                    cadence_tag = "15m subhourly" if use_sh else "hourly"
                    print(f"  -> Generating {mp4_name} ({len(cur_t_indices)} frames @ {cur_fps:g} fps, {cadence_tag})...", flush=True)

                    running_echo_uh: np.ndarray | None = None
                    running_mrms_rot: np.ndarray | None = None
                    preview_rgb: np.ndarray | None = None
                    peak_metric = -1.0e9

                    # Configure UH display mode & graceful degradation
                    if cv_uh is not None:
                        uh_mode_lbl = "2-5 km UH Swath (m²/s²)"
                        uh_vmax, uh_alo, uh_ahi = 250.0, 15.0, 35.0
                    elif cv_wmax is not None:
                        uh_mode_lbl = "Max Updraft w Swath (m/s)"
                        uh_vmax, uh_alo, uh_ahi = 35.0, 5.0, 12.0
                    else:
                        uh_mode_lbl = "≥40 dBZ Core Swath (dBZ)"
                        uh_vmax, uh_alo, uh_ahi = 75.0, 40.0, 48.0

                    with H264PipeWriter(mp4_path, fps=cur_fps, crf=crf, ffmpeg_exe=ffmpeg_exe) as writer:
                        for frame_i, ti in enumerate(cur_t_indices):
                            vdt = cur_valid_times[frame_i] if cur_valid_times else None
                            lead_s = float(cur_times_s[ti])
                            echo_bg_dbz_v: np.ndarray | None = None
                            obs_bg_dbz_v: np.ndarray | None = None
                            obs_v: np.ndarray | None = None
                            obs_src_lbl = var_obs_tag[vkey].upper()

                            if vkey == "t2m":
                                assert cv_t2m is not None
                                t_raw = cur_ds.read_array(cv_t2m, t_idx=ti)
                                med_t = float(np.nanmedian(t_raw)) if np.any(np.isfinite(t_raw)) else 280.0
                                t_disp = k_to_unit(t_raw, units) if med_t > 150.0 else c_to_unit(t_raw, units)
                                echo_v = vg.map_echo(t_disp)
                                rt_dt = vdt.replace(minute=0, second=0, microsecond=0) if vdt is not None else None
                                rt = rtma_by_dt.get(rt_dt) if rt_dt is not None else None
                                if rt and "t2m_k" in rt and "grid" in rt:
                                    base_src = rt.get("source", "RTMA")
                                    obs_src_lbl = (
                                        f"{base_src} {rt_dt.strftime('%HZ')}"
                                        if (vdt is not None and vdt.minute != 0)
                                        else base_src
                                    )
                                    obs_k = sample_rtma_to_latlon(rt["grid"], rt["t2m_k"], vg.lat_2d, vg.lon_2d)
                                    obs_v = k_to_unit(obs_k, units)

                            elif vkey == "td2m":
                                if cv_td2m is not None:
                                    td_raw = cur_ds.read_array(cv_td2m, t_idx=ti)
                                    med_td = float(np.nanmedian(td_raw)) if np.any(np.isfinite(td_raw)) else 275.0
                                    td_disp = k_to_unit(td_raw, units) if med_td > 150.0 else c_to_unit(td_raw, units)
                                else:
                                    assert cv_q2m is not None
                                    q_raw = cur_ds.read_array(cv_q2m, t_idx=ti)
                                    p_raw = cur_ds.read_array(cv_psfc, t_idx=ti) if cv_psfc is not None else psfc_topo
                                    t_raw = cur_ds.read_array(cv_t2m, t_idx=ti) if cv_t2m is not None else None
                                    td_k = compute_td2m_bolton_k(q_raw, p_raw, t2m_k=t_raw, q_units=cur_q2m_units)
                                    td_disp = k_to_unit(td_k, units)
                                echo_v = vg.map_echo(td_disp)
                                rt_dt = vdt.replace(minute=0, second=0, microsecond=0) if vdt is not None else None
                                rt = rtma_by_dt.get(rt_dt) if rt_dt is not None else None
                                if rt and "td2m_k" in rt and "grid" in rt:
                                    base_src = rt.get("source", "RTMA")
                                    obs_src_lbl = (
                                        f"{base_src} {rt_dt.strftime('%HZ')}"
                                        if (vdt is not None and vdt.minute != 0)
                                        else base_src
                                    )
                                    obs_k = sample_rtma_to_latlon(rt["grid"], rt["td2m_k"], vg.lat_2d, vg.lon_2d)
                                    obs_v = k_to_unit(obs_k, units)

                            elif vkey == "refl":
                                assert cv_refl is not None
                                r_raw = cur_ds.read_array(cv_refl, t_idx=ti)
                                echo_v = vg.map_echo(r_raw, method="max")
                                mr = mrms_refl_by_dt.get(vdt) if vdt is not None else None
                                if mr is not None:
                                    obs_v = sample_regular_latlon(mr[0], mr[1], mr[2], vg.lat_2d, vg.lon_2d, pool_max_radius=1)

                            elif vkey == "pwat":
                                assert cv_pwat is not None
                                pw_raw = np.maximum(0.0, cur_ds.read_array(cv_pwat, t_idx=ti))
                                echo_v = vg.map_echo(pw_raw)

                            elif vkey == "gust":
                                assert cv_gust is not None
                                g_raw = np.maximum(0.0, cur_ds.read_array(cv_gust, t_idx=ti))
                                g_disp = (g_raw * np.float32(2.2369363)) if units.upper() == "F" else g_raw
                                echo_v = vg.map_echo(g_disp, method="max")

                            elif vkey in ("ir13", "ir13_sim"):
                                assert cv_ir13 is not None
                                ir_raw = cur_ds.read_array(cv_ir13, t_idx=ti)
                                med_ir = float(np.nanmedian(ir_raw)) if np.any(np.isfinite(ir_raw)) else 260.0
                                ir_c = (ir_raw - np.float32(273.15)) if med_ir > 150.0 else ir_raw.astype(np.float32)
                                echo_v = vg.map_echo(ir_c)
                                if vkey == "ir13":
                                    gd = goes_ir13_by_dt.get(vdt) if vdt is not None else None
                                    if gd is not None:
                                        obs_src_lbl = f"{gd.get('source', 'GOES-19')} ({gd.get('product', 'RadC')})"
                                        obs_k = sample_goes_abi_to_latlon(gd, vg.lat_2d, vg.lon_2d)
                                        obs_v = (obs_k - np.float32(273.15)).astype(np.float32)

                            else:  # vkey == "uh"
                                if cv_refl is not None:
                                    echo_bg_dbz_v = vg.map_echo(cur_ds.read_array(cv_refl, t_idx=ti), method="max")
                                if cv_uh is not None:
                                    uh_raw = np.maximum(0.0, cur_ds.read_array(cv_uh, t_idx=ti))
                                    uh_v = vg.map_echo(uh_raw, method="max")
                                elif cv_wmax is not None:
                                    w_raw = np.maximum(0.0, cur_ds.read_array(cv_wmax, t_idx=ti))
                                    uh_v = vg.map_echo(w_raw, method="max")
                                else:
                                    assert echo_bg_dbz_v is not None
                                    uh_v = np.where(echo_bg_dbz_v >= 40.0, echo_bg_dbz_v, 0.0).astype(np.float32)

                                running_echo_uh = uh_v.copy() if running_echo_uh is None else np.fmax(running_echo_uh, uh_v)
                                echo_v = running_echo_uh

                                mr_bg = mrms_refl_by_dt.get(vdt) if vdt is not None else None
                                if mr_bg is not None:
                                    obs_bg_dbz_v = sample_regular_latlon(mr_bg[0], mr_bg[1], mr_bg[2], vg.lat_2d, vg.lon_2d, pool_max_radius=1)
                                mr_rot = mrms_rot_by_dt.get(vdt) if vdt is not None else None
                                if mr_rot is not None:
                                    rot_raw = sample_regular_latlon(mr_rot[0], mr_rot[1], mr_rot[2], vg.lat_2d, vg.lon_2d, pool_max_radius=2)
                                    fpos = rot_raw[np.isfinite(rot_raw) & (rot_raw > 0.0)]
                                    if fpos.size > 0 and float(np.percentile(fpos, 99)) < 0.2:
                                        rot_raw = rot_raw * np.float32(1000.0)
                                    running_mrms_rot = rot_raw.copy() if running_mrms_rot is None else np.fmax(running_mrms_rot, rot_raw)
                                    obs_src_lbl = "Mid-Level Rotation Track" if "ML" in mr_rot[3] else "Rotation Track"
                                obs_v = running_mrms_rot

                            cum_reports = (
                                [r for r in spc_reports if r["utc"] <= vdt]
                                if (vkey == "uh" and vdt is not None and spc_reports)
                                else None
                            )

                            rgb = render_comparison_frame(
                                var_key=vkey,
                                vg=vg,
                                map_layers=mlayers,
                                spc_features=spc_features,
                                land_mask_view=lm_view,
                                echo_field=echo_v,
                                obs_field=obs_v,
                                obs_source_label=obs_src_lbl,
                                lead_sec=lead_s,
                                valid_utc=vdt,
                                units=units,
                                show_diff=show_diff,
                                dpi=dpi,
                                version_label=version_label,
                                echo_bg_dbz=echo_bg_dbz_v,
                                obs_bg_dbz=obs_bg_dbz_v,
                                uh_mode_label=uh_mode_lbl,
                                uh_vmax=uh_vmax,
                                uh_alpha_lo=uh_alo,
                                uh_alpha_hi=uh_ahi,
                                spc_reports_cum=cum_reports,
                            )
                            writer.write_rgb(rgb)

                            score = float(np.nanmax(echo_v)) if (vkey in ("refl", "uh", "gust", "pwat") and np.any(np.isfinite(echo_v))) else float(frame_i)
                            if preview_rgb is None or score >= peak_metric:
                                peak_metric = score
                                preview_rgb = rgb

                    sz_mb = mp4_path.stat().st_size / 1.0e6 if mp4_path.exists() else 0.0
                    print(f"     [OK] {mp4_path} ({sz_mb:.2f} MB, {len(cur_t_indices)} frames)", flush=True)
                    drive_mp4 = copy_to_drive_immediately(mp4_path, drive_target)

                    preview_path: Path | None = None
                    if save_previews and preview_rgb is not None:
                        preview_path = mp4_path.with_suffix(".png")
                        if _PILImage is not None:
                            _PILImage.fromarray(preview_rgb).save(preview_path)
                        else:
                            plt.imsave(str(preview_path), preview_rgb)
                        copy_to_drive_immediately(preview_path, drive_target)

                    outputs.append({
                        "var": vkey,
                        "zoom": vg.tag,
                        "mp4": str(mp4_path),
                        "size_mb": round(sz_mb, 3),
                        "frames": len(cur_t_indices),
                        "fps": cur_fps,
                        "subhourly": use_sh,
                        "preview_png": str(preview_path) if preview_path else None,
                        "drive_mp4": str(drive_mp4) if drive_mp4 else None,
                    })
        finally:
            if sh_ds_ctx is not None:
                sh_ds_ctx.__exit__(None, None, None)

    print(f"\n[4/4] Finished! Exported {len(outputs)} MP4 video(s) -> {out_path}", flush=True)
    return {"out_dir": str(out_path), "drive_dir": str(drive_target) if drive_target else None, "videos": outputs}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Export ECHO forecast comparison MP4s vs NOAA RTMA (T2m, Td2m), MRMS (Refl, Rotation Tracks) & GOES-19 (IR Band 13) + SPC.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--forecast-nc", required=True, help="Path to ECHO hourly forecast NetCDF (e.g. echo_v544_forecast.nc)")
    ap.add_argument("--subhourly-nc", default="auto", help="Optional 15-min subhourly NetCDF ('auto' checks sibling *_subhourly.nc, explicit path, or 'none')")
    ap.add_argument("--out-dir", required=True, help="Output directory for MP4s & preview PNGs")
    ap.add_argument("--cache-dir", default="./.echo_mp4_cache", help="Persistent cache dir for RTMA, MRMS, GOES-19, SPC, and map vectors")
    ap.add_argument("--init-utc", default=None, help="Forecast init UTC ISO8601 (auto-inferred from NetCDF attrs if omitted)")
    ap.add_argument("--vars", default="t2m,td2m,refl,pwat,gust,uh,ir13,ir13_sim", help="Comma-separated subset of videos: t2m,td2m,refl,pwat,gust,uh,ir13,ir13_sim")
    ap.add_argument(
        "--zooms", "--zoom", dest="zooms", default="spc,full",
        help="Comma-separated zoom regions sharing cached obs: spc, full, conus, auto, or bbox:lon0,lon1,lat0,lat1",
    )
    ap.add_argument("--units", default="F", choices=["F", "C", "f", "c"], help="Temperature/Dewpoint/Gust display units (F=°F/mph, C=°C/m/s)")
    ap.add_argument("--show-diff", action="store_true", help="Add 3rd panel (ECHO - Obs difference) to T2m, Td2m & IR13 videos")
    ap.add_argument("--fps", type=float, default=2.0, help="Hourly MP4 playback frames per second")
    ap.add_argument("--subhourly-fps", type=float, default=None, help="Optional explicit FPS for 15-min subhourly MP4s (default: auto-scaled from --fps)")
    ap.add_argument("--dpi", type=int, default=150, help="Frame rasterization DPI (150 ~= 1080p)")
    ap.add_argument("--crf", type=int, default=18, help="FFmpeg H.264 CRF quality (lower = higher quality)")
    ap.add_argument("--step-stride", type=int, default=1, help="Frame stride across NetCDF time axis (1 = all steps)")
    ap.add_argument("--workers", type=int, default=6, help="Concurrent download threads for RTMA/MRMS")
    ap.add_argument("--spc-date", default=None, help="Override SPC convective day YYYYMMDD (auto-inferred from forecast window)")
    ap.add_argument(
        "--drive-dir", default="auto",
        help="Google Drive auto-save dir: 'auto' (saves to /content/drive/MyDrive/ECHO/mp4s/<run> if mounted), explicit path, or 'none'",
    )
    ap.add_argument("--ffmpeg", default=None, help="Explicit path to ffmpeg executable")
    ap.add_argument("--offline", action="store_true", help="Skip live network fetches (use only local cache)")
    ap.add_argument("--no-previews", action="store_true", help="Skip writing key-frame PNG previews alongside MP4s")
    ap.add_argument(
        "--version-label",
        default=DEFAULT_VERSION_LABEL,
        help="ECHO version label for CLI banner and frame headers (e.g. 'v5.4.4' or 'ECHO v5.4.4')",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    export_echo_mp4s(
        forecast_nc=args.forecast_nc,
        subhourly_nc=args.subhourly_nc,
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        init_utc=args.init_utc,
        vars_list=[x.strip() for x in args.vars.split(",") if x.strip()],
        zooms_list=[x.strip() for x in args.zooms.split(",") if x.strip()],
        units=args.units,
        show_diff=args.show_diff,
        fps=args.fps,
        subhourly_fps=args.subhourly_fps,
        dpi=args.dpi,
        crf=args.crf,
        max_workers=args.workers,
        spc_date_override=args.spc_date,
        drive_dir=args.drive_dir,
        ffmpeg_exe=args.ffmpeg,
        offline=args.offline,
        step_stride=args.step_stride,
        save_previews=not args.no_previews,
        version_label=args.version_label,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
