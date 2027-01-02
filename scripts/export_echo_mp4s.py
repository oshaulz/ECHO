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


# =============================================================================
# SSL / HTTP Utilities
# =============================================================================

def _ssl_context() -> ssl.SSLContext:
    if _certifi is not None:
        return ssl.create_default_context(cafile=_certifi.where())
    return ssl.create_default_context()


def _http_get_bytes(url: str, headers: dict[str, str] | None = None, timeout: int = 20, retries: int = 2) -> bytes | None:
    hdrs = {"User-Agent": _USER_AGENT}
    if headers:
        hdrs.update(headers)
    ctx = _ssl_context()
    for _ in range(max(1, retries)):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                if int(getattr(resp, "status", 200)) in (200, 206):
                    data = resp.read()
                    if data:
                        return data
        except Exception:
            pass
    return None


def _http_download_file(url: str, dst: Path, min_bytes: int = 512, timeout: int = 25) -> bool:
    if dst.exists() and dst.stat().st_size >= min_bytes:
        return True
    data = _http_get_bytes(url, timeout=timeout, retries=3)
    if data is None or len(data) < min_bytes:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dst)
    return True


def _s3_list_keys(bucket_url: str, prefix: str, max_keys: int = 200, timeout: int = 15) -> list[str]:
    url = f"{bucket_url.rstrip('/')}/?list-type=2&prefix={prefix}&max-keys={max_keys}"
    raw = _http_get_bytes(url, timeout=timeout, retries=2)
    if not raw:
        return []
    try:
        root = ET.fromstring(raw)
        ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
        return [e.text for e in root.findall(".//s:Contents/s:Key", ns) if e.text]
    except Exception:
        return []


# =============================================================================
# Lambert Conformal Projection (ECHO & RTMA Analytic Geolocation)
# =============================================================================

class LambertConformal:
    """Analytical spherical Lambert Conformal Conic projection (matches ECHO & WMO GDT 30)."""

    def __init__(
        self,
        ref_lat: float,
        ref_lon: float,
        truelat1: float,
        truelat2: float,
        r_earth: float = _R_EARTH_ECHO,
    ) -> None:
        self.r_earth = float(r_earth)
        self.lat0 = math.radians(ref_lat)
        self.lon0 = math.radians(ref_lon)
        self.phi1 = math.radians(truelat1)
        self.phi2 = math.radians(truelat2)
        if abs(self.phi1 - self.phi2) < 1.0e-6:
            self.n = math.sin(self.phi1)
        else:
            num = math.log(math.cos(self.phi1) / math.cos(self.phi2))
            den = math.log(
                math.tan(0.25 * math.pi + 0.5 * self.phi2)
                / math.tan(0.25 * math.pi + 0.5 * self.phi1)
            )
            self.n = num / den
        self.F = (math.cos(self.phi1) * (math.tan(0.25 * math.pi + 0.5 * self.phi1) ** self.n)) / self.n
        self.rho0 = self.r_earth * self.F / (math.tan(0.25 * math.pi + 0.5 * self.lat0) ** self.n)

    def latlon_to_xy(self, lat_deg: np.ndarray, lon_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
        lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
        rho = self.r_earth * self.F / np.power(np.tan(0.25 * math.pi + 0.5 * lat), self.n)
        dlon = ((lon - self.lon0 + math.pi) % (2.0 * math.pi)) - math.pi
        theta = self.n * dlon
        x = rho * np.sin(theta)
        y = self.rho0 - rho * np.cos(theta)
        return x, y


# =============================================================================
# NetCDF Reader (h5py -> netCDF4 -> scipy -> pure-Python NetCDF-3 Classic)
# =============================================================================

def _unwrap_attr(val: Any) -> Any:
    """Safely unwrap 1-element numpy arrays and bytes attributes from h5py / netCDF4."""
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


def parse_utc(s: str) -> datetime:
    s = str(s).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


class _PureNetCDF3Reader:
    """Minimal read-only pure-Python NetCDF-3 Classic ('CDF\\x01' / 'CDF\\x02') reader."""

    _TYPES = {1: ("b", 1), 2: ("c", 1), 3: (">i2", 2), 4: (">i4", 4), 5: (">f4", 4), 6: (">f8", 8)}

    def __init__(self, path: Path) -> None:
        self._buf = path.read_bytes()
        if len(self._buf) < 8 or self._buf[:3] != b"CDF" or self._buf[3] not in (1, 2):
            raise ValueError(f"{path} is not a NetCDF-3 Classic/64-bit file")
        self._v64 = self._buf[3] == 2
        self._pos = 4
        self._numrecs = self._u32()
        self.dims: dict[str, int] = {}
        self._dim_list: list[tuple[str, int]] = []
        self.attrs: dict[str, Any] = {}
        self.vars: dict[str, dict[str, Any]] = {}
        self._parse_header()

    def _u32(self) -> int:
        v = struct.unpack_from(">I", self._buf, self._pos)[0]
        self._pos += 4
        return v

    def _u64(self) -> int:
        v = struct.unpack_from(">Q", self._buf, self._pos)[0]
        self._pos += 8
        return v

    def _pad(self, n: int) -> None:
        r = n % 4
        if r:
            self._pos += 4 - r

    def _read_str(self) -> str:
        n = self._u32()
        s = self._buf[self._pos : self._pos + n].decode("utf-8", errors="ignore")
        self._pos += n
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
            raw = self._buf[self._pos : self._pos + nelems * esz]
            self._pos += nelems * esz
            self._pad(nelems * esz)
            if nc_type == 2:
                out[name] = raw.decode("utf-8", errors="ignore").rstrip("\x00")
            else:
                arr = np.frombuffer(raw, dtype=dt_str)
                out[name] = arr[0].item() if arr.size == 1 else arr.copy()
        return out

    def _parse_header(self) -> None:
        # Dimensions
        tag = self._u32()
        n = self._u32()
        if tag == 10:
            for _ in range(n):
                dname = self._read_str()
                dlen = self._u32()
                self.dims[dname] = dlen
                self._dim_list.append((dname, dlen))
        # Global attributes
        self.attrs = self._read_attrs()
        # Variables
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
                if is_rec:
                    rec_stride += vsize
                self.vars[vname] = {
                    "shape": shape,
                    "nc_type": nc_type,
                    "vsize": vsize,
                    "begin": begin,
                    "is_rec": is_rec,
                    "attrs": vattrs,
                }
        self._rec_stride = rec_stride

    def keys(self) -> list[str]:
        return list(self.vars.keys())

    def var_attrs(self, name: str) -> dict[str, Any]:
        return self.vars[name]["attrs"]

    def read_var(self, name: str, t_idx: int | None = None) -> np.ndarray:
        meta = self.vars[name]
        dt_str, esz = self._TYPES[meta["nc_type"]]
        shape = meta["shape"]
        if not meta["is_rec"]:
            count = int(np.prod(shape)) if shape else 1
            raw = self._buf[meta["begin"] : meta["begin"] + count * esz]
            arr = np.frombuffer(raw, dtype=dt_str).reshape(shape).copy()
            return arr[t_idx] if t_idx is not None else arr
        # Record variable
        sub_shape = shape[1:]
        sub_count = int(np.prod(sub_shape)) if sub_shape else 1
        if t_idx is not None:
            off = meta["begin"] + t_idx * self._rec_stride
            raw = self._buf[off : off + sub_count * esz]
            return np.frombuffer(raw, dtype=dt_str).reshape(sub_shape).copy()
        out = np.empty(shape, dtype=dt_str)
        for ti in range(shape[0]):
            off = meta["begin"] + ti * self._rec_stride
            raw = self._buf[off : off + sub_count * esz]
            out[ti] = np.frombuffer(raw, dtype=dt_str).reshape(sub_shape)
        return out


class ForecastDataset:
    """Unified ECHO forecast NetCDF reader supporting h5py, netCDF4, scipy, and pure NC3."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._backend: str = ""
        self._handle: Any = None
        self.global_attrs: dict[str, Any] = {}
        self.var_names: list[str] = []
        self._open()

    def _open(self) -> None:
        magic = self.path.read_bytes()[:4]
        is_nc3 = magic[:3] == b"CDF"
        # Try h5py first for NetCDF-4/HDF5 (fast, matches colab_v53_score_vs_hrrr.py)
        if not is_nc3:
            try:
                import h5py  # type: ignore[import-not-found]
                h = h5py.File(str(self.path), "r", locking=False)
                self._backend = "h5py"
                self._handle = h
                self.global_attrs = {k: _unwrap_attr(v) for k, v in h.attrs.items()}
                self.var_names = [k for k in h.keys() if hasattr(h[k], "shape")]
                return
            except Exception:
                pass
        # Next try netCDF4
        try:
            from netCDF4 import Dataset  # type: ignore[import-not-found]
            ds = Dataset(str(self.path), "r")
            self._backend = "netCDF4"
            self._handle = ds
            self.global_attrs = {k: _unwrap_attr(getattr(ds, k)) for k in ds.ncattrs()}
            self.var_names = list(ds.variables.keys())
            return
        except Exception:
            pass
        # Next try scipy.io.netcdf_file (NC3)
        if is_nc3:
            try:
                from scipy.io import netcdf_file  # type: ignore[import-not-found]
                sf = netcdf_file(str(self.path), "r", mmap=False)
                self._backend = "scipy"
                self._handle = sf
                self.global_attrs = {k: _unwrap_attr(v) for k, v in sf._attributes.items()}
                self.var_names = list(sf.variables.keys())
                return
            except Exception:
                pass
            # Built-in pure-Python NC3 reader
            nc3 = _PureNetCDF3Reader(self.path)
            self._backend = "pure_nc3"
            self._handle = nc3
            self.global_attrs = {k: _unwrap_attr(v) for k, v in nc3.attrs.items()}
            self.var_names = nc3.keys()
            return
        raise RuntimeError(
            f"Cannot open {self.path}: install h5py (recommended, with hdf5plugin) or netCDF4."
        )

    def close(self) -> None:
        if self._handle is not None and hasattr(self._handle, "close"):
            try:
                self._handle.close()
            except Exception:
                pass
        self._handle = None

    def __enter__(self) -> "ForecastDataset":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def has_var(self, name: str) -> bool:
        return name in self.var_names

    def find_var(self, candidates: Iterable[str]) -> str | None:
        for c in candidates:
            if c in self.var_names:
                return c
        lower_map = {v.lower(): v for v in self.var_names}
        for c in candidates:
            if c.lower() in lower_map:
                return lower_map[c.lower()]
        return None

    def var_units(self, name: str) -> str:
        if self._backend == "h5py":
            return str(_unwrap_attr(self._handle[name].attrs.get("units", "")))
        if self._backend == "netCDF4":
            v = self._handle.variables[name]
            return str(_unwrap_attr(getattr(v, "units", "")))
        if self._backend == "scipy":
            return str(_unwrap_attr(self._handle.variables[name]._attributes.get("units", "")))
        return str(_unwrap_attr(self._handle.var_attrs(name).get("units", "")))

    def read_array(self, name: str, t_idx: int | None = None) -> np.ndarray:
        if self._backend == "h5py":
            arr = self._handle[name][t_idx] if t_idx is not None else self._handle[name][:]
        elif self._backend == "netCDF4":
            raw = self._handle.variables[name][t_idx] if t_idx is not None else self._handle.variables[name][:]
            arr = raw.filled(np.nan) if np.ma.isMaskedArray(raw) else raw
        elif self._backend == "scipy":
            raw = self._handle.variables[name].data
            arr = raw[t_idx] if t_idx is not None else raw
        else:
            arr = self._handle.read_var(name, t_idx=t_idx)
        out = np.asarray(arr, dtype=np.float32)
        # Mask ECHO fill values (-999.0 / -9999.0) cleanly
        if out.ndim >= 2:
            out = np.where((out <= -900.0) | ~np.isfinite(out), np.nan, out)
        return out

    def infer_init_utc(self) -> datetime | None:
        for key in ("valid_time_init_utc", "init_utc", "start_utc", "simulation_start_date"):
            val = self.global_attrs.get(key)
            if val:
                try:
                    return parse_utc(str(val))
                except Exception:
                    pass
        return None

    def read_times_s(self) -> np.ndarray:
        tvar = self.find_var(("time_s", "time", "forecast_time"))
        if tvar is not None:
            raw = self.read_array(tvar).astype(np.float64)
            if raw.size > 0 and np.any(np.isfinite(raw)):
                if raw.size > 1 and float(np.nanmax(np.abs(raw))) > 0.0:
                    return raw - raw[0]
                return raw
        # Fallback: infer length from any 3D forecast variable assuming hourly steps
        for v in self.var_names:
            if self._backend == "h5py":
                sh = self._handle[v].shape
            elif self._backend == "netCDF4":
                sh = self._handle.variables[v].shape
            elif self._backend == "scipy":
                sh = self._handle.variables[v].data.shape
            else:
                sh = self._handle.vars[v]["shape"]
            if len(sh) == 3:
                return np.arange(sh[0], dtype=np.float64) * 3600.0
        return np.array([0.0], dtype=np.float64)


# =============================================================================
# Pure-NumPy / PIL GRIB2 Decoders + eccodes/cfgrib Fallbacks (RTMA & MRMS)
# =============================================================================

def _s32(u: int) -> int:
    return -(u & 0x7FFFFFFF) if (u & 0x80000000) else u


def _s16(u: int) -> int:
    return -(u & 0x7FFF) if (u & 0x8000) else u


def decode_rtma_grib2_simple_lcc(raw: bytes) -> tuple[dict[str, Any], np.ndarray] | None:
    """Fast pure-NumPy WMO GRIB2 GDT=30 (LCC) + DRT=0 (Simple Packing) decoder for NOAA RTMA/URMA."""
    pos = raw.find(b"GRIB")
    if pos < 0 or len(raw) - pos < 16:
        return None
    tot_len = struct.unpack_from(">Q", raw, pos + 8)[0]
    p = pos + 16
    end = min(len(raw), pos + tot_len)

    gdt_info: dict[str, Any] = {}
    npts = drt = nbits = e_s = d_s = 0
    ref_val = 0.0
    bitmap: bytes | None = None
    sec7 = b""

    while p + 5 <= end:
        if raw[p : p + 4] == b"7777":
            break
        slen = struct.unpack_from(">I", raw, p)[0]
        snum = raw[p + 4]
        if slen < 5 or p + slen > end:
            break
        sec = raw[p : p + slen]
        p += slen
        if snum == 3 and slen >= 73:
            gdt = struct.unpack_from(">H", sec, 12)[0]
            if gdt != 30:
                return None
            shape_earth = sec[14]
            sf_r = sec[15]
            sv_r = struct.unpack_from(">I", sec, 16)[0]
            r_earth = (sv_r / (10.0 ** sf_r)) if (shape_earth == 1 and sv_r > 0) else _R_EARTH_RTMA
            nx, ny = struct.unpack_from(">II", sec, 30)
            la1 = _s32(struct.unpack_from(">I", sec, 38)[0]) * 1.0e-6
            lo1 = _s32(struct.unpack_from(">I", sec, 42)[0]) * 1.0e-6
            lad = _s32(struct.unpack_from(">I", sec, 47)[0]) * 1.0e-6
            lov = _s32(struct.unpack_from(">I", sec, 51)[0]) * 1.0e-6
            dx = struct.unpack_from(">I", sec, 55)[0] * 1.0e-3
            dy = struct.unpack_from(">I", sec, 59)[0] * 1.0e-3
            scan = sec[64]
            latin1 = _s32(struct.unpack_from(">I", sec, 65)[0]) * 1.0e-6
            latin2 = _s32(struct.unpack_from(">I", sec, 69)[0]) * 1.0e-6
            if lo1 > 180.0:
                lo1 -= 360.0
            if lov > 180.0:
                lov -= 360.0
            gdt_info = {
                "r_earth": r_earth, "nx": nx, "ny": ny, "la1": la1, "lo1": lo1,
                "lad": lad, "lov": lov, "dx": dx, "dy": dy, "scan": scan,
                "latin1": latin1, "latin2": latin2,
            }
        elif snum == 5 and slen >= 20:
            npts = struct.unpack_from(">I", sec, 5)[0]
            drt = struct.unpack_from(">H", sec, 9)[0]
            ref_val = struct.unpack_from(">f", sec, 11)[0]
            e_s = _s16(struct.unpack_from(">H", sec, 15)[0])
            d_s = _s16(struct.unpack_from(">H", sec, 17)[0])
            nbits = sec[19]
        elif snum == 6 and slen >= 6:
            if sec[5] == 0:
                bitmap = sec[6:]
        elif snum == 7 and slen > 5:
            sec7 = sec[5:]

    if not gdt_info or drt != 0:
        return None
    nx, ny = gdt_info["nx"], gdt_info["ny"]
    scale = (2.0 ** e_s) / (10.0 ** d_s)
    offset = ref_val / (10.0 ** d_s)
    if nbits == 0:
        unpacked = np.full(npts, offset, dtype=np.float32)
    else:
        nbytes_need = (npts * nbits + 7) // 8
        if len(sec7) < nbytes_need:
            return None
        b_arr = np.frombuffer(sec7[:nbytes_need], dtype=np.uint8)
        if nbits == 8:
            raw_int = b_arr[:npts].astype(np.uint32)
        elif nbits == 16:
            raw_int = np.frombuffer(sec7[: npts * 2], dtype=">u2").astype(np.uint32)
        else:
            bits = np.unpackbits(b_arr)[: npts * nbits].reshape(npts, nbits)
            weights = 1 << np.arange(nbits - 1, -1, -1, dtype=np.uint32)
            raw_int = (bits.astype(np.uint32) * weights).sum(axis=1)
        unpacked = (offset + raw_int.astype(np.float64) * scale).astype(np.float32)

    if bitmap is not None:
        bmask = np.unpackbits(np.frombuffer(bitmap, dtype=np.uint8))[: nx * ny].astype(bool)
        full = np.full(nx * ny, np.nan, dtype=np.float32)
        full[bmask] = unpacked[: int(np.sum(bmask))]
        vals = full.reshape(ny, nx)
    else:
        vals = unpacked.reshape(ny, nx)
    return gdt_info, vals


def _decode_png_pure_python(png_bytes: bytes) -> np.ndarray:
    """Pure-Python fallback grayscale PNG decoder (8-bit or 16-bit) when Pillow is absent."""
    if png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG header")
    pos = 8
    w = h = bit_depth = color_type = 0
    idat = bytearray()
    while pos + 8 <= len(png_bytes):
        clen = struct.unpack_from(">I", png_bytes, pos)[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        cdata = png_bytes[pos + 8 : pos + 8 + clen]
        pos += 12 + clen
        if ctype == b"IHDR":
            w, h, bit_depth, color_type = struct.unpack_from(">IIBB", cdata, 0)
        elif ctype == b"IDAT":
            idat.extend(cdata)
        elif ctype == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    bpp = 2 if bit_depth == 16 else 1
    stride = w * bpp
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(h, stride + 1)
    out = np.empty((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint16)
    for y in range(h):
        ft = int(rows[y, 0])
        cur = rows[y, 1:].astype(np.uint16)
        if ft == 0:
            rec = cur
        elif ft == 1:
            rec = cur.copy()
            for x in range(bpp, stride):
                rec[x] = (rec[x] + rec[x - bpp]) & 0xFF
        elif ft == 2:
            rec = (cur + prev) & 0xFF
        elif ft == 3:
            rec = cur.copy()
            for x in range(stride):
                left = int(rec[x - bpp]) if x >= bpp else 0
                rec[x] = (int(rec[x]) + ((left + int(prev[x])) >> 1)) & 0xFF
        elif ft == 4:
            rec = cur.copy()
            for x in range(stride):
                a = int(rec[x - bpp]) if x >= bpp else 0
                b = int(prev[x])
                c = int(prev[x - bpp]) if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                rec[x] = (int(rec[x]) + pr) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter {ft}")
        out[y] = rec.astype(np.uint8)
        prev = rec
    if bit_depth == 16:
        return np.frombuffer(out.tobytes(), dtype=">u2").reshape(h, w)
    return out.reshape(h, w)


def decode_mrms_grib2(raw: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fast decoder for NOAA MRMS GRIB2 (Template 3.0 Lat/Lon + Template 5.41 PNG) with eccodes fallback."""
    if len(raw) >= 16 and raw[:4] == b"GRIB":
        pos = 16
        nx = ny = 0
        lat1 = lat2 = lon1 = lon2 = 0.0
        ref_val = 0.0
        e_s = d_s = nbits = 0
        drt = -1
        png_bytes = b""
        bitmap: bytes | None = None
        while pos + 5 <= len(raw):
            if raw[pos : pos + 4] == b"7777":
                break
            slen = struct.unpack_from(">I", raw, pos)[0]
            snum = raw[pos + 4]
            if slen < 5 or pos + slen > len(raw):
                break
            sec = raw[pos : pos + slen]
            pos += slen
            if snum == 3 and slen >= 72:
                if struct.unpack_from(">H", sec, 12)[0] != 0:
                    break
                nx, ny = struct.unpack_from(">II", sec, 30)
                lat1 = _s32(struct.unpack_from(">I", sec, 46)[0]) * 1.0e-6
                lon1 = _s32(struct.unpack_from(">I", sec, 50)[0]) * 1.0e-6
                lat2 = _s32(struct.unpack_from(">I", sec, 55)[0]) * 1.0e-6
                lon2 = _s32(struct.unpack_from(">I", sec, 59)[0]) * 1.0e-6
            elif snum == 5 and slen >= 20:
                drt = struct.unpack_from(">H", sec, 9)[0]
                ref_val = struct.unpack_from(">f", sec, 11)[0]
                e_s = _s16(struct.unpack_from(">H", sec, 15)[0])
                d_s = _s16(struct.unpack_from(">H", sec, 17)[0])
                nbits = sec[19]
            elif snum == 6 and slen >= 6 and sec[5] == 0:
                bitmap = sec[6:]
            elif snum == 7 and slen > 5:
                png_bytes = sec[5:]

        if nx > 0 and ny > 0 and drt == 41:
            slat = np.linspace(lat1, lat2, ny, dtype=np.float64)
            slon = ((np.linspace(lon1, lon2, nx, dtype=np.float64) + 180.0) % 360.0) - 180.0
            scale = (2.0 ** e_s) / (10.0 ** d_s)
            offset = ref_val / (10.0 ** d_s)
            if nbits == 0:
                vals = np.full((ny, nx), offset, dtype=np.float32)
                return slat, slon, vals
            if png_bytes:
                if _PILImage is not None:
                    _PILImage.MAX_IMAGE_PIXELS = None
                    im = _PILImage.open(io.BytesIO(png_bytes))
                    raw_int = np.asarray(im, dtype=np.int32)
                else:
                    raw_int = _decode_png_pure_python(png_bytes).astype(np.int32)
                unpacked = (offset + raw_int.astype(np.float64) * scale).astype(np.float32)
                if bitmap is not None:
                    bmask = np.unpackbits(np.frombuffer(bitmap, dtype=np.uint8))[: nx * ny].astype(bool)
                    full = np.full(nx * ny, np.nan, dtype=np.float32)
                    full[bmask] = unpacked.ravel()[: int(np.sum(bmask))]
                    vals = full.reshape(ny, nx)
                else:
                    vals = unpacked.reshape(ny, nx)
                return slat, slon, vals

    # Fallback: eccodes / cfgrib
    try:
        import eccodes  # type: ignore[import-not-found]
        with tempfile.NamedTemporaryFile(suffix=".grib2", delete=True) as tf:
            tf.write(raw)
            tf.flush()
            with open(tf.name, "rb") as f:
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
        slat = np.linspace(la1, la2, nj, dtype=np.float64)
        slon = np.linspace(lo1, lo2, ni, dtype=np.float64)
        return slat, slon, vals
    except Exception:
        return None


# =============================================================================
# Live Fetchers: RTMA (with URMA fallback), MRMS, SPC Outlook & Storm Reports
# =============================================================================

def fetch_rtma_t2m_td2m(
    valid_utc: datetime,
    cache_dir: Path,
    need_t2m: bool = True,
    need_td2m: bool = True,
    timeout: int = 25,
) -> dict[str, Any] | None:
    """Fetch RTMA 2.5 km TMP & DPT (2 m) via AWS S3 .idx byte-range requests (with URMA fallback).

    Returns dict with keys: 'grid' (LCC metadata dict), 't2m_k' (2D float32), 'td2m_k' (2D float32),
    'source' ('RTMA' or 'URMA'). Returns None cleanly if offline/unavailable.
    """
    v = valid_utc.astimezone(timezone.utc)
    # RTMA/URMA are hourly at :00; snap if within 20 min
    if v.minute >= 30:
        v = (v + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
    else:
        v = v.replace(minute=0, second=0, microsecond=0)
    ymd = v.strftime("%Y%m%d")
    hh = v.strftime("%H")

    rtma_cache = cache_dir / "rtma"
    rtma_cache.mkdir(parents=True, exist_ok=True)

    sources = (
        ("RTMA", f"{RTMA_AWS_BASE}/rtma2p5.{ymd}/rtma2p5.t{hh}z.2dvaranl_ndfd.grb2_wexp"),
        ("URMA", f"{URMA_AWS_BASE}/urma2p5.{ymd}/urma2p5.t{hh}z.2dvaranl_ndfd.grb2_wexp"),
    )

    want: list[tuple[str, str]] = []
    if need_t2m:
        want.append(("t2m_k", ":TMP:2 m above ground:"))
    if need_td2m:
        want.append(("td2m_k", ":DPT:2 m above ground:"))
    if not want:
        return None

    for src_name, base_url in sources:
        # Check cache first for all needed variables
        cached_paths = {k: rtma_cache / f"{src_name.lower()}_{ymd}_{hh}z_{k}.grb2" for k, _ in want}
        missing = [(k, pat) for k, pat in want if not (cached_paths[k].exists() and cached_paths[k].stat().st_size > 10_000)]

        if missing:
            idx_bytes = _http_get_bytes(base_url + ".idx", timeout=min(15, timeout), retries=2)
            if not idx_bytes:
                continue
            lines = [ln for ln in idx_bytes.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
            entries: list[tuple[int, str]] = []
            for ln in lines:
                parts = ln.split(":")
                if len(parts) >= 5 and parts[1].isdigit():
                    entries.append((int(parts[1]), ln))
            if not entries:
                continue
            for k, pat in missing:
                for i, (start_b, ln) in enumerate(entries):
                    if pat in ln:
                        end_b = entries[i + 1][0] - 1 if (i + 1) < len(entries) else ""
                        chunk = _http_get_bytes(base_url, headers={"Range": f"bytes={start_b}-{end_b}"}, timeout=timeout, retries=2)
                        if chunk and len(chunk) > 10_000:
                            tmp = cached_paths[k].with_suffix(".grb2.part")
                            tmp.write_bytes(chunk)
                            tmp.replace(cached_paths[k])
                        break

        out: dict[str, Any] = {"source": src_name, "valid_utc": v}
        for k, _ in want:
            p = cached_paths[k]
            if not (p.exists() and p.stat().st_size > 10_000):
                continue
            raw = p.read_bytes()
            dec = decode_rtma_grib2_simple_lcc(raw)
            if dec is not None:
                gdt, vals = dec
                out["grid"] = gdt
                # Mask unphysical temperatures
                vals = np.where((vals > 150.0) & (vals < 360.0), vals, np.nan).astype(np.float32)
                out[k] = vals
            else:
                # Fallback via eccodes if non-DRT0 packing ever occurs
                try:
                    import eccodes  # type: ignore[import-not-found]
                    with open(p, "rb") as f:
                        gid = eccodes.codes_grib_new_from_file(f)
                        if gid is not None:
                            try:
                                ni = int(eccodes.codes_get(gid, "Ni"))
                                nj = int(eccodes.codes_get(gid, "Nj"))
                                vals = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                                if "lat" not in out:
                                    out["lat"] = eccodes.codes_get_array(gid, "latitudes").reshape(nj, ni).astype(np.float32)
                                    lo = eccodes.codes_get_array(gid, "longitudes").reshape(nj, ni).astype(np.float32)
                                    out["lon"] = np.where(lo > 180.0, lo - 360.0, lo)
                                out[k] = np.where((vals > 150.0) & (vals < 360.0), vals, np.nan).astype(np.float32)
                            finally:
                                eccodes.codes_release(gid)
                except Exception:
                    pass

        if any(k in out for k, _ in want):
            return out
    return None


def sample_rtma_to_latlon(
    rtma_grid: dict[str, Any],
    vals: np.ndarray,
    q_lat: np.ndarray,
    q_lon: np.ndarray,
) -> np.ndarray:
    """Fast O(1)/pixel analytic LCC bilinear regridding of NOAA RTMA 2.5 km onto target (q_lat, q_lon)."""
    proj = LambertConformal(
        ref_lat=rtma_grid["lad"],
        ref_lon=rtma_grid["lov"],
        truelat1=rtma_grid["latin1"],
        truelat2=rtma_grid["latin2"],
        r_earth=rtma_grid.get("r_earth", _R_EARTH_RTMA),
    )
    x0, y0 = proj.latlon_to_xy(np.array([rtma_grid["la1"]]), np.array([rtma_grid["lo1"]]))
    qx, qy = proj.latlon_to_xy(q_lat, q_lon)
    fx = (qx - float(x0[0])) / float(rtma_grid["dx"])
    fy = (qy - float(y0[0])) / float(rtma_grid["dy"])

    ny, nx = vals.shape
    inb = (fx >= -1.0e-4) & (fx <= nx - 1.0 + 1.0e-4) & (fy >= -1.0e-4) & (fy <= ny - 1.0 + 1.0e-4)
    out = np.full(q_lat.shape, np.nan, dtype=np.float32)
    if not np.any(inb):
        return out

    fxi = np.clip(fx[inb], 0.0, nx - 1.0)
    fyi = np.clip(fy[inb], 0.0, ny - 1.0)
    ix0 = np.clip(np.floor(fxi).astype(np.int32), 0, max(0, nx - 2))
    iy0 = np.clip(np.floor(fyi).astype(np.int32), 0, max(0, ny - 2))
    wx = np.clip(fxi - ix0, 0.0, 1.0).astype(np.float32)
    wy = np.clip(fyi - iy0, 0.0, 1.0).astype(np.float32)

    v00 = vals[iy0, ix0]
    v10 = vals[iy0, ix0 + 1]
    v01 = vals[iy0 + 1, ix0]
    v11 = vals[iy0 + 1, ix0 + 1]
    interp = (
        v00 * (1.0 - wx) * (1.0 - wy)
        + v10 * wx * (1.0 - wy)
        + v01 * (1.0 - wx) * wy
        + v11 * wx * wy
    )
    out[inb] = interp
    return out


def fetch_mrms_product(
    valid_utc: datetime,
    products: tuple[str, ...],
    cache_dir: Path,
    max_dt_sec: float = 600.0,
    timeout: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str] | None:
    """Fetch nearest NOAA MRMS product from AWS S3 `noaa-mrms-pds` within `max_dt_sec`."""
    v = valid_utc.astimezone(timezone.utc)
    ymd = v.strftime("%Y%m%d")
    hms = v.strftime("%H%M%S")
    hh = v.strftime("%H")
    mrms_cache = cache_dir / "mrms"
    mrms_cache.mkdir(parents=True, exist_ok=True)
    ts_re = re.compile(r"_(\d{8})-(\d{6})\.grib2\.gz$")

    for prod in products:
        gz_path: Path | None = None
        exact_fn = f"MRMS_{prod}_{ymd}-{hms}.grib2.gz"
        exact_dst = mrms_cache / exact_fn
        exact_url = f"{MRMS_AWS_BASE}/CONUS/{prod}/{ymd}/{exact_fn}"
        if exact_dst.exists() and exact_dst.stat().st_size > 1024:
            gz_path = exact_dst
        elif _http_download_file(exact_url, exact_dst, min_bytes=1024, timeout=timeout):
            gz_path = exact_dst
        else:
            # List hour prefix (and previous/next hour if close to boundary)
            cand_keys: list[str] = []
            search_hours = {(ymd, hh)}
            if v.minute < 10:
                vp = v - timedelta(hours=1)
                search_hours.add((vp.strftime("%Y%m%d"), vp.strftime("%H")))
            elif v.minute > 50:
                vn = v + timedelta(hours=1)
                search_hours.add((vn.strftime("%Y%m%d"), vn.strftime("%H")))
            for sy, sh in sorted(search_hours):
                pref = f"CONUS/{prod}/{sy}/MRMS_{prod}_{sy}-{sh}"
                cand_keys.extend(_s3_list_keys(MRMS_AWS_BASE, pref, max_keys=40, timeout=min(15, timeout)))
            best_key: str | None = None
            best_diff = 1.0e9
            for k in cand_keys:
                m = ts_re.search(k)
                if not m:
                    continue
                dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                diff = abs((dt - v).total_seconds())
                if diff < best_diff and diff <= max_dt_sec:
                    best_diff = diff
                    best_key = k
            if best_key is not None:
                dst = mrms_cache / Path(best_key).name
                url = f"{MRMS_AWS_BASE}/{best_key.lstrip('/')}"
                if _http_download_file(url, dst, min_bytes=1024, timeout=timeout):
                    gz_path = dst

        if gz_path is None:
            continue
        try:
            raw = gzip.decompress(gz_path.read_bytes())
            dec = decode_mrms_grib2(raw)
            if dec is not None:
                slat, slon, vals = dec
                # P9-VER1: Keep MRMS -99.0 dBZ radar-confirmed clear air valid; mask only < -900 (no coverage).
                vals = np.where((vals < -900.0) | ~np.isfinite(vals), np.nan, vals)
                return slat, slon, vals, prod
        except Exception:
            continue
    return None


def sample_regular_latlon(
    slat: np.ndarray,
    slon: np.ndarray,
    vals: np.ndarray,
    q_lat: np.ndarray,
    q_lon: np.ndarray,
    pool_max_radius: int = 0,
) -> np.ndarray:
    """Fast O(1)/pixel sampling of regular lat/lon grid (e.g. MRMS) onto 2D (q_lat, q_lon).

    When `pool_max_radius > 0` (e.g. 2 for 0.5 km MRMS RotationTrack -> 2 km view), takes the
    local maximum across `(2*r+1)x(2*r+1)` source pixels so narrow supercell tracks never alias away.
    """
    slat = np.asarray(slat, dtype=np.float64)
    slon = ((np.asarray(slon, dtype=np.float64) + 180.0) % 360.0) - 180.0
    if slat[0] > slat[-1]:
        slat = slat[::-1]
        vals = vals[::-1, :]
    if slon[0] > slon[-1]:
        slon = slon[::-1]
        vals = vals[:, ::-1]
    ny, nx = vals.shape
    dlat = (slat[-1] - slat[0]) / max(1, ny - 1)
    dlon = (slon[-1] - slon[0]) / max(1, nx - 1)
    inb = (q_lat >= slat[0]) & (q_lat <= slat[-1]) & (q_lon >= slon[0]) & (q_lon <= slon[-1])
    out = np.full(q_lat.shape, np.nan, dtype=np.float32)
    if not np.any(inb):
        return out
    iy = np.clip(np.rint((q_lat[inb] - slat[0]) / dlat).astype(np.int32), 0, ny - 1)
    ix = np.clip(np.rint((q_lon[inb] - slon[0]) / dlon).astype(np.int32), 0, nx - 1)
    if pool_max_radius <= 0:
        out[inb] = vals[iy, ix]
        return out
    acc = np.full(iy.shape, np.nan, dtype=np.float32)
    r = int(pool_max_radius)
    for dy in range(-r, r + 1):
        yy = np.clip(iy + dy, 0, ny - 1)
        for dx in range(-r, r + 1):
            xx = np.clip(ix + dx, 0, nx - 1)
            acc = np.fmax(acc, vals[yy, xx])
    out[inb] = acc
    return out


# =============================================================================
# NOAA GOES-19 / GOES-16 ABI L1b Band 13 (10.3 µm Clean IR Window) Fetcher
# =============================================================================

def _parse_goes_scan_start_utc(key: str) -> datetime | None:
    """Parse GOES ABI L1b filename scan start timestamp `_sYYYYJJJHHMMSS[t]` -> UTC datetime."""
    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key)
    if not m:
        return None
    year, doy, hh, mm, ss = (int(m.group(i)) for i in range(1, 6))
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1, hours=hh, minutes=mm, seconds=ss)


def _load_libnetcdf_ctypes():
    """Load system libnetcdf via ctypes as zero-wheel fallback for reading NetCDF-4 GOES files."""
    import ctypes
    import ctypes.util

    for path in (
        "/opt/homebrew/opt/netcdf/lib/libnetcdf.dylib",
        "/opt/homebrew/lib/libnetcdf.dylib",
        "/usr/local/opt/netcdf/lib/libnetcdf.dylib",
        "/usr/lib/x86_64-linux-gnu/libnetcdf.so",
        "/usr/lib/aarch64-linux-gnu/libnetcdf.so",
        ctypes.util.find_library("netcdf"),
    ):
        if not path:
            continue
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    return None


def planck_radiance_to_bt_k(
    rad: np.ndarray,
    fk1: float,
    fk2: float,
    bc1: float,
    bc2: float,
) -> np.ndarray:
    """Convert GOES-R ABI L1b Band 13 spectral radiance [mW/(m^2 sr cm^-1)] -> brightness temp [K]."""
    r = np.asarray(rad, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        bt = (float(fk2) / np.log(float(fk1) / r + 1.0) - float(bc1)) / float(bc2)
    bt = np.where(np.isfinite(bt) & np.isfinite(r) & (r > 0.0) & (bt >= 150.0) & (bt <= 360.0), bt, np.nan)
    return bt.astype(np.float32)


def decode_goes_abi_l1b_ir13(nc_path: Path) -> dict[str, Any] | None:
    """Decode a GOES-16/18/19 ABI L1b M6C13 NetCDF-4 file into fixed-grid (x_rad, y_rad, bt_k, proj)."""
    if not nc_path.exists() or nc_path.stat().st_size < 4096:
        return None

    # 1) Try h5py
    try:
        import h5py  # type: ignore[import-not-found]
        with h5py.File(str(nc_path), "r", locking=False) as f:
            rad_ds = f["Rad"]
            rad_raw = np.asarray(rad_ds[:], dtype=np.float64)
            sf_r = float(_unwrap_attr(rad_ds.attrs.get("scale_factor", 1.0)))
            ao_r = float(_unwrap_attr(rad_ds.attrs.get("add_offset", 0.0)))
            fv_r = _unwrap_attr(rad_ds.attrs.get("_FillValue", None))
            rad = rad_raw * sf_r + ao_r
            if fv_r is not None:
                rad = np.where(rad_raw == float(fv_r), np.nan, rad)

            x_ds, y_ds = f["x"], f["y"]
            x_rad = np.asarray(x_ds[:], dtype=np.float64) * float(_unwrap_attr(x_ds.attrs.get("scale_factor", 1.0))) + float(_unwrap_attr(x_ds.attrs.get("add_offset", 0.0)))
            y_rad = np.asarray(y_ds[:], dtype=np.float64) * float(_unwrap_attr(y_ds.attrs.get("scale_factor", 1.0))) + float(_unwrap_attr(y_ds.attrs.get("add_offset", 0.0)))
            fk1 = float(np.asarray(f["planck_fk1"][()]).flat[0])
            fk2 = float(np.asarray(f["planck_fk2"][()]).flat[0])
            bc1 = float(np.asarray(f["planck_bc1"][()]).flat[0])
            bc2 = float(np.asarray(f["planck_bc2"][()]).flat[0])
            gp = f["goes_imager_projection"].attrs
            proj = {
                "perspective_point_height": float(_unwrap_attr(gp.get("perspective_point_height", 35786023.0))),
                "semi_major_axis": float(_unwrap_attr(gp.get("semi_major_axis", 6378137.0))),
                "semi_minor_axis": float(_unwrap_attr(gp.get("semi_minor_axis", 6356752.31414))),
                "longitude_of_projection_origin": float(_unwrap_attr(gp.get("longitude_of_projection_origin", -75.0))),
                "sweep_angle_axis": str(_unwrap_attr(gp.get("sweep_angle_axis", "x"))).strip() or "x",
            }
            bt_k = planck_radiance_to_bt_k(rad, fk1, fk2, bc1, bc2)
            return {"x_rad": x_rad, "y_rad": y_rad, "bt_k": bt_k, "proj": proj}
    except Exception:
        pass

    # 2) Try netCDF4
    try:
        from netCDF4 import Dataset  # type: ignore[import-not-found]
        with Dataset(str(nc_path), "r") as ds:
            rad = np.ma.filled(ds.variables["Rad"][:], np.nan).astype(np.float64)
            x_rad = np.ma.filled(ds.variables["x"][:], np.nan).astype(np.float64)
            y_rad = np.ma.filled(ds.variables["y"][:], np.nan).astype(np.float64)
            fk1 = float(ds.variables["planck_fk1"][:])
            fk2 = float(ds.variables["planck_fk2"][:])
            bc1 = float(ds.variables["planck_bc1"][:])
            bc2 = float(ds.variables["planck_bc2"][:])
            gp = ds.variables["goes_imager_projection"]
            proj = {
                "perspective_point_height": float(getattr(gp, "perspective_point_height", 35786023.0)),
                "semi_major_axis": float(getattr(gp, "semi_major_axis", 6378137.0)),
                "semi_minor_axis": float(getattr(gp, "semi_minor_axis", 6356752.31414)),
                "longitude_of_projection_origin": float(getattr(gp, "longitude_of_projection_origin", -75.0)),
                "sweep_angle_axis": str(getattr(gp, "sweep_angle_axis", "x")).strip() or "x",
            }
            bt_k = planck_radiance_to_bt_k(rad, fk1, fk2, bc1, bc2)
            return {"x_rad": x_rad, "y_rad": y_rad, "bt_k": bt_k, "proj": proj}
    except Exception:
        pass

    # 3) Zero-wheel ctypes libnetcdf fallback (macOS Homebrew / Ubuntu libnetcdf-dev)
    try:
        import ctypes
        lib = _load_libnetcdf_ctypes()
        if lib is None:
            return None
        ncid = ctypes.c_int(-1)
        if lib.nc_open(str(nc_path).encode("utf-8"), ctypes.c_int(0), ctypes.byref(ncid)) != 0:
            return None
        try:
            def _vid(name: str) -> int | None:
                v = ctypes.c_int(-1)
                return v.value if lib.nc_inq_varid(ncid, name.encode("utf-8"), ctypes.byref(v)) == 0 else None

            def _att_f64(vid: int, aname: str, default: float | None = None) -> float | None:
                val = ctypes.c_double(0.0)
                rc = lib.nc_get_att_double(ncid, ctypes.c_int(vid), aname.encode("utf-8"), ctypes.byref(val))
                return float(val.value) if rc == 0 else default

            def _att_str(vid: int, aname: str, default: str = "") -> str:
                alen = ctypes.c_size_t(0)
                if lib.nc_inq_attlen(ncid, ctypes.c_int(vid), aname.encode("utf-8"), ctypes.byref(alen)) != 0:
                    return default
                buf = ctypes.create_string_buffer(alen.value + 1)
                if lib.nc_get_att_text(ncid, ctypes.c_int(vid), aname.encode("utf-8"), buf) != 0:
                    return default
                return buf.value.decode("utf-8", errors="ignore").strip() or default

            def _var_f64(name: str) -> tuple[int, Any]:
                vid = _vid(name)
                if vid is None:
                    raise KeyError(name)
                nd = ctypes.c_int(0)
                if lib.nc_inq_varndims(ncid, ctypes.c_int(vid), ctypes.byref(nd)) != 0:
                    raise RuntimeError(name)
                dids = (ctypes.c_int * nd.value)()
                if nd.value > 0 and lib.nc_inq_vardimid(ncid, ctypes.c_int(vid), dids) != 0:
                    raise RuntimeError(name)
                shape: list[int] = []
                for d in dids:
                    dl = ctypes.c_size_t(0)
                    lib.nc_inq_dimlen(ncid, ctypes.c_int(d), ctypes.byref(dl))
                    shape.append(int(dl.value))
                arr = np.empty(shape if shape else (1,), dtype=np.float64)
                if lib.nc_get_var_double(ncid, ctypes.c_int(vid), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))) != 0:
                    raise RuntimeError(name)
                return vid, (arr if shape else float(arr[0]))

            vid_r, rad_raw = _var_f64("Rad")
            sf_r = _att_f64(vid_r, "scale_factor", 1.0) or 1.0
            ao_r = _att_f64(vid_r, "add_offset", 0.0) or 0.0
            fv_r = _att_f64(vid_r, "_FillValue", None)
            rad = rad_raw * sf_r + ao_r
            if fv_r is not None:
                rad = np.where(rad_raw == fv_r, np.nan, rad)

            vid_x, x_raw = _var_f64("x")
            x_rad = x_raw * (_att_f64(vid_x, "scale_factor", 1.0) or 1.0) + (_att_f64(vid_x, "add_offset", 0.0) or 0.0)
            vid_y, y_raw = _var_f64("y")
            y_rad = y_raw * (_att_f64(vid_y, "scale_factor", 1.0) or 1.0) + (_att_f64(vid_y, "add_offset", 0.0) or 0.0)
            _, fk1 = _var_f64("planck_fk1")
            _, fk2 = _var_f64("planck_fk2")
            _, bc1 = _var_f64("planck_bc1")
            _, bc2 = _var_f64("planck_bc2")
            vp = _vid("goes_imager_projection")
            proj = {
                "perspective_point_height": (_att_f64(vp, "perspective_point_height", 35786023.0) if vp is not None else 35786023.0),
                "semi_major_axis": (_att_f64(vp, "semi_major_axis", 6378137.0) if vp is not None else 6378137.0),
                "semi_minor_axis": (_att_f64(vp, "semi_minor_axis", 6356752.31414) if vp is not None else 6356752.31414),
                "longitude_of_projection_origin": (_att_f64(vp, "longitude_of_projection_origin", -75.0) if vp is not None else -75.0),
                "sweep_angle_axis": (_att_str(vp, "sweep_angle_axis", "x") if vp is not None else "x"),
            }
            bt_k = planck_radiance_to_bt_k(rad, fk1, fk2, bc1, bc2)
            return {"x_rad": x_rad, "y_rad": y_rad, "bt_k": bt_k, "proj": proj}
        finally:
            lib.nc_close(ncid)
    except Exception:
        return None


def goes_latlon_to_abi_xy(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    proj: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact GOES-R PUG Vol. 3 forward projection: geodetic (lat, lon) -> ABI fixed-grid (x_rad, y_rad, visible)."""
    req = float(proj.get("semi_major_axis", 6378137.0))
    rpol = float(proj.get("semi_minor_axis", 6356752.31414))
    h_sat = float(proj.get("perspective_point_height", 35786023.0)) + req
    lon0 = math.radians(float(proj.get("longitude_of_projection_origin", -75.0)))
    sweep = str(proj.get("sweep_angle_axis", "x")).lower()

    e2 = (req * req - rpol * rpol) / (req * req)
    rpol2_over_req2 = (rpol * rpol) / (req * req)
    req2_over_rpol2 = (req * req) / (rpol * rpol)

    phi = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lam = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    dlam = ((lam - lon0 + math.pi) % (2.0 * math.pi)) - math.pi

    phi_c = np.arctan(rpol2_over_req2 * np.tan(phi))
    cos_pc = np.cos(phi_c)
    sin_pc = np.sin(phi_c)
    rc = rpol / np.sqrt(np.maximum(1.0e-12, 1.0 - e2 * cos_pc * cos_pc))

    sx = h_sat - rc * cos_pc * np.cos(dlam)
    sy = -rc * cos_pc * np.sin(dlam)
    sz = rc * sin_pc

    # Visibility criterion (Earth limb test)
    visible = (h_sat * (h_sat - sx)) >= (sy * sy + req2_over_rpol2 * sz * sz)
    norm_s = np.sqrt(np.maximum(1.0e-12, sx * sx + sy * sy + sz * sz))
    if sweep == "y":
        y_rad = np.arcsin(np.clip(sz / norm_s, -1.0, 1.0))
        x_rad = np.arctan2(-sy, sx)
    else:
        x_rad = np.arcsin(np.clip(-sy / norm_s, -1.0, 1.0))
        y_rad = np.arctan2(sz, sx)
    return x_rad, y_rad, visible


def sample_goes_abi_to_latlon(
    goes_data: dict[str, Any],
    target_lat: np.ndarray,
    target_lon: np.ndarray,
) -> np.ndarray:
    """Bilinearly sample GOES ABI fixed-grid brightness temperature [K] onto target (lat, lon)."""
    x_1d = np.asarray(goes_data["x_rad"], dtype=np.float64)
    y_1d = np.asarray(goes_data["y_rad"], dtype=np.float64)
    bt_2d = np.asarray(goes_data["bt_k"], dtype=np.float32)
    ny, nx = bt_2d.shape
    if nx < 2 or ny < 2:
        return np.full(target_lat.shape, np.nan, dtype=np.float32)

    qx, qy, vis = goes_latlon_to_abi_xy(target_lat, target_lon, goes_data["proj"])
    dx = (x_1d[-1] - x_1d[0]) / float(nx - 1)
    dy = (y_1d[-1] - y_1d[0]) / float(ny - 1)
    fx = (qx - x_1d[0]) / dx
    fy = (qy - y_1d[0]) / dy

    inb = vis & np.isfinite(fx) & np.isfinite(fy) & (fx >= 0.0) & (fx <= nx - 1.0001) & (fy >= 0.0) & (fy <= ny - 1.0001)
    out = np.full(target_lat.shape, np.nan, dtype=np.float32)
    if not np.any(inb):
        return out

    fx_v = fx[inb]
    fy_v = fy[inb]
    i0 = np.floor(fx_v).astype(np.int32)
    j0 = np.floor(fy_v).astype(np.int32)
    wx = (fx_v - i0).astype(np.float32)
    wy = (fy_v - j0).astype(np.float32)

    v00 = bt_2d[j0, i0]
    v01 = bt_2d[j0, i0 + 1]
    v10 = bt_2d[j0 + 1, i0]
    v11 = bt_2d[j0 + 1, i0 + 1]
    val = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11)
    out[inb] = val.astype(np.float32)
    return out


def fetch_goes_ir13(
    valid_utc: datetime,
    cache_dir: Path,
    *,
    prefer_full_disk: bool = False,
    timeout: int = 25,
) -> dict[str, Any] | None:
    """Fetch & decode closest NOAA GOES-19 (fallback GOES-16) ABI L1b Band 13 (M6C13) from AWS S3."""
    gdir = cache_dir / "goes_ir13"
    gdir.mkdir(parents=True, exist_ok=True)

    prods = ("ABI-L1b-RadF", "ABI-L1b-RadC") if prefer_full_disk else ("ABI-L1b-RadC", "ABI-L1b-RadF")
    # GOES-19 became operational GOES-East in April 2025; fallback to GOES-16 for earlier historical cases
    buckets = (
        (("GOES-19", GOES19_AWS_BASE), ("GOES-16", GOES16_AWS_BASE))
        if valid_utc >= datetime(2025, 4, 1, tzinfo=timezone.utc)
        else (("GOES-16", GOES16_AWS_BASE), ("GOES-19", GOES19_AWS_BASE))
    )

    for sat_lbl, b_url in buckets:
        for prod in prods:
            best_key: str | None = None
            best_dt_s = 1.0e18
            best_scan: datetime | None = None
            hour_candidates = [valid_utc]
            if valid_utc.minute < 15:
                hour_candidates.append(valid_utc - timedelta(hours=1))
            elif valid_utc.minute > 45:
                hour_candidates.append(valid_utc + timedelta(hours=1))
            for hdt in hour_candidates:
                doy = hdt.timetuple().tm_yday
                prefix = f"{prod}/{hdt.year:04d}/{doy:03d}/{hdt.hour:02d}/OR_{prod}-M6C13_"
                keys = _s3_list_keys(b_url, prefix, max_keys=60, timeout=12)
                for k in keys:
                    if not k.endswith(".nc"):
                        continue
                    sdt = _parse_goes_scan_start_utc(k)
                    if sdt is None:
                        continue
                    diff_s = abs((sdt - valid_utc).total_seconds())
                    if diff_s < best_dt_s:
                        best_dt_s = diff_s
                        best_key = k
                        best_scan = sdt
            if best_key is None or best_dt_s > 1500.0:
                continue
            dst = gdir / Path(best_key).name
            if not (dst.exists() and dst.stat().st_size > 4096):
                if not _http_download_file(f"{b_url}/{best_key}", dst, min_bytes=4096, timeout=timeout):
                    continue
            decoded = decode_goes_abi_l1b_ir13(dst)
            if decoded is not None:
                decoded["source"] = sat_lbl
                decoded["product"] = prod.split("-")[-1]  # "RadC" or "RadF"
                decoded["scan_utc"] = best_scan
                decoded["key"] = best_key
                return decoded
    return None


# =============================================================================
# SPC Day 1 Convective Outlook GeoJSON & Storm Reports CSV
# =============================================================================

def infer_spc_convective_date(valid_times: list[datetime]) -> datetime:
    """Pick the SPC convective day (12Z-to-12Z) matching peak afternoon/evening coverage."""
    if not valid_times:
        return datetime.now(timezone.utc)
    # Pick the valid time closest to 21:00Z (peak diurnal severe window), else midpoint/end
    best = min(
        valid_times,
        key=lambda dt: min(abs(dt.hour + dt.minute / 60.0 - 21.0), abs(dt.hour + dt.minute / 60.0 + 3.0)),
    )
    # SPC Day 1 convective day starts at 12:00Z; times 00:00Z..11:59Z belong to previous calendar day
    shifted = best - timedelta(hours=12)
    return shifted.replace(hour=12, minute=0, second=0, microsecond=0)


def _extract_geojson_rings(geom: dict[str, Any]) -> list[np.ndarray]:
    gtype = geom.get("type", "")
    coords = geom.get("coordinates") or []
    rings: list[np.ndarray] = []
    if gtype == "LineString":
        rings.append(np.asarray(coords, dtype=np.float64))
    elif gtype == "MultiLineString":
        for line in coords:
            rings.append(np.asarray(line, dtype=np.float64))
    elif gtype == "Polygon":
        for ring in coords:
            rings.append(np.asarray(ring, dtype=np.float64))
    elif gtype == "MultiPolygon":
        for poly in coords:
            for ring in poly:
                rings.append(np.asarray(ring, dtype=np.float64))
    return [r for r in rings if r.ndim == 2 and r.shape[0] >= 2 and r.shape[1] >= 2]


def _normalize_spc_label(props: dict[str, Any]) -> str:
    raw = str(props.get("LABEL") or props.get("LABEL2") or props.get("threshold") or props.get("DN") or "").strip().upper()
    for key in ("HIGH", "MDT", "ENH", "SLGT", "MRGL", "TSTM"):
        if key in raw:
            return key
    dn = props.get("DN")
    if dn is not None:
        return {2: "TSTM", 3: "MRGL", 4: "SLGT", 5: "ENH", 6: "MDT", 8: "HIGH"}.get(int(dn), raw)
    return raw


def fetch_spc_day1_outlook(spc_date: datetime, cache_dir: Path, timeout: int = 12) -> dict[str, Any] | None:
    """Fetch SPC Day 1 Categorical Convective Outlook GeoJSON (SPC archive primary, IEM/live fallback)."""
    ymd = spc_date.strftime("%Y%m%d")
    y = spc_date.strftime("%Y")
    m = spc_date.strftime("%m")
    d = spc_date.strftime("%d")
    spc_cache = cache_dir / "spc"
    spc_cache.mkdir(parents=True, exist_ok=True)
    cached = spc_cache / f"day1otlk_{ymd}_cat.geojson"

    if cached.exists() and cached.stat().st_size > 100:
        try:
            gj = json.loads(cached.read_text(encoding="utf-8"))
            if isinstance(gj, dict) and "features" in gj:
                return gj
        except Exception:
            pass

    urls: list[str] = [
        f"{SPC_OUTLOOK_ARCH_BASE}/{y}/day1otlk_{ymd}_{tm}_cat.lyr.geojson"
        for tm in ("1630", "1300", "2000", "1200", "0100")
    ]
    urls.append(f"{IEM_SPC_OUTLOOK_URL}?day=1&cat=categorical&valid={y}-{m}-{d}T16:30:00Z")
    # If date is today (UTC), also check live SPC GeoJSON
    if abs((datetime.now(timezone.utc).date() - spc_date.date()).days) <= 1:
        urls.append(SPC_OUTLOOK_LIVE_URL)

    for url in urls:
        raw = _http_get_bytes(url, timeout=timeout, retries=1)
        if not raw:
            continue
        try:
            gj = json.loads(raw.decode("utf-8", errors="ignore"))
            if isinstance(gj, dict) and isinstance(gj.get("features"), list):
                cached.write_text(json.dumps(gj), encoding="utf-8")
                return gj
        except Exception:
            continue
    return None


def parse_spc_outlook_features(gj: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Parse SPC Day 1 Outlook GeoJSON into sorted risk records (lowest -> highest risk)."""
    if not gj or not isinstance(gj.get("features"), list):
        return []
    out: list[dict[str, Any]] = []
    for feat in gj["features"]:
        geom = feat.get("geometry")
        props = feat.get("properties") or {}
        if not geom:
            continue
        rings = _extract_geojson_rings(geom)
        if not rings:
            continue
        label = _normalize_spc_label(props)
        rank = SPC_RISK_RANK.get(label, 0)
        if rank <= 0:
            continue
        official_col, lw, ls = SPC_RISK_STYLE.get(label, ("#334155", 1.5, "-"))
        out.append({"label": label, "rank": rank, "rings": rings, "color": official_col, "lw": lw, "ls": ls})
    out.sort(key=lambda r: r["rank"])
    return out


def compute_spc_aoi_bbox(
    spc_features: list[dict[str, Any]],
    domain_bbox: tuple[float, float, float, float],
    pad_deg: float = 2.8,
    min_span_lat: float = 7.0,
    min_span_lon: float = 10.0,
    max_span_lat: float = 18.0,
    max_span_lon: float = 26.0,
) -> tuple[tuple[float, float, float, float], str] | None:
    """Compute zoomed geographic bbox (lon0, lon1, lat0, lat1) around the highest SPC risk area.

    Returns (bbox, risk_label) or None if no SPC risk intersects `domain_bbox`.
    """
    if not spc_features:
        return None
    d_lon0, d_lon1, d_lat0, d_lat1 = domain_bbox

    # Filter features that actually intersect the ECHO domain
    in_dom: list[dict[str, Any]] = []
    for f in spc_features:
        pts = np.vstack(f["rings"])
        lo0, lo1 = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
        la0, la1 = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
        if lo1 >= d_lon0 and lo0 <= d_lon1 and la1 >= d_lat0 and la0 <= d_lat1:
            in_dom.append(f)
    if not in_dom:
        return None

    max_rank = max(f["rank"] for f in in_dom)
    # Focus on highest risk tier (prefer SLGT+ if available; if highest is ENH/MDT/HIGH, include its polygon)
    target_feats = [f for f in in_dom if f["rank"] == max_rank]
    top_label = target_feats[0]["label"]
    pts = np.vstack([r for f in target_feats for r in f["rings"]])

    # Clip coordinates to domain before computing bbox (prevents distant multi-part polygons off-domain)
    in_pts = pts[
        (pts[:, 0] >= d_lon0) & (pts[:, 0] <= d_lon1) & (pts[:, 1] >= d_lat0) & (pts[:, 1] <= d_lat1)
    ]
    if in_pts.shape[0] < 3:
        in_pts = pts

    # If highest risk polygon has disjoint lobes far apart, pick the largest contiguous polygon
    if len(target_feats[0]["rings"]) > 1:
        spans_lo = float(np.max(in_pts[:, 0]) - np.min(in_pts[:, 0]))
        spans_la = float(np.max(in_pts[:, 1]) - np.min(in_pts[:, 1]))
        if spans_lo > max_span_lon or spans_la > max_span_lat:
            best_ring = max(
                (r for f in target_feats for r in f["rings"]),
                key=lambda r: float((np.max(r[:, 0]) - np.min(r[:, 0])) * (np.max(r[:, 1]) - np.min(r[:, 1]))),
            )
            in_pts = best_ring

    lo0, lo1 = float(np.min(in_pts[:, 0])), float(np.max(in_pts[:, 0]))
    la0, la1 = float(np.min(in_pts[:, 1])), float(np.max(in_pts[:, 1]))

    # Add comfortable synoptic padding
    lo0 -= pad_deg
    lo1 += pad_deg
    la0 -= pad_deg * 0.85
    la1 += pad_deg * 0.85

    # Enforce min/max spans around center
    cx, cy = 0.5 * (lo0 + lo1), 0.5 * (la0 + la1)
    w = float(np.clip(lo1 - lo0, min_span_lon, max_span_lon))
    h = float(np.clip(la1 - la0, min_span_lat, max_span_lat))
    # Match clean ~1.35:1 physical aspect ratio (lon_span * cos(lat) / lat_span ~= 1.35)
    cos_c = max(0.35, math.cos(math.radians(cy)))
    target_w = h * 1.35 / cos_c
    if target_w > w:
        w = min(max_span_lon, target_w)
    else:
        h = min(max_span_lat, w * cos_c / 1.35)

    lo0, lo1 = cx - 0.5 * w, cx + 0.5 * w
    la0, la1 = cy - 0.5 * h, cy + 0.5 * h

    # Clamp inside ECHO domain
    lo0 = max(d_lon0, lo0)
    lo1 = min(d_lon1, lo1)
    la0 = max(d_lat0, la0)
    la1 = min(d_lat1, la1)
    if (lo1 - lo0) < 1.5 or (la1 - la0) < 1.5:
        return None
    return (lo0, lo1, la0, la1), f"SPC Day 1 {top_label}"


def parse_spc_reports_csv(csv_text: str, spc_date: datetime) -> list[dict[str, Any]]:
    """Parse stacked SPC storm reports CSV (Tornado / Hail / Wind) with exact UTC timestamps."""
    base_day = spc_date.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    reports: list[dict[str, Any]] = []
    cur_kind: str | None = None
    reader = csv.reader(io.StringIO(csv_text))
    for row in reader:
        if not row or len(row) < 7:
            continue
        c0 = row[0].strip()
        c1 = row[1].strip()
        if c0.lower() == "time":
            h1 = c1.lower()
            if "f_scale" in h1:
                cur_kind = "torn"
            elif "size" in h1:
                cur_kind = "hail"
            elif "speed" in h1:
                cur_kind = "wind"
            else:
                cur_kind = None
            continue
        if cur_kind is None or len(c0) != 4 or not c0.isdigit():
            continue
        try:
            hh = int(c0[:2])
            mm = int(c0[2:])
            lat = float(row[5])
            lon = float(row[6])
        except Exception:
            continue
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0) or (lat == 0.0 and lon == 0.0):
            continue
        # SPC convective day runs 12:00Z on base_day through 11:59Z on base_day + 1
        dt = base_day + timedelta(days=(1 if hh < 12 else 0), hours=hh, minutes=mm)
        reports.append({
            "kind": cur_kind,
            "utc": dt,
            "lat": lat,
            "lon": lon,
            "mag": c1,
            "loc": row[2].strip() if len(row) > 2 else "",
        })
    return reports


def fetch_spc_storm_reports(spc_date: datetime, cache_dir: Path, timeout: int = 12) -> list[dict[str, Any]]:
    """Fetch SPC Filtered Storm Reports CSV (fallback to unfiltered rpts.csv)."""
    yymmdd = spc_date.strftime("%y%m%d")
    spc_cache = cache_dir / "spc"
    spc_cache.mkdir(parents=True, exist_ok=True)
    cached = spc_cache / f"{yymmdd}_rpts_filtered.csv"
    if cached.exists() and cached.stat().st_size > 20:
        try:
            return parse_spc_reports_csv(cached.read_text(encoding="utf-8", errors="ignore"), spc_date)
        except Exception:
            pass
    for suffix in ("rpts_filtered.csv", "rpts.csv"):
        url = f"{SPC_REPORTS_BASE}/{yymmdd}_{suffix}"
        raw = _http_get_bytes(url, timeout=timeout, retries=2)
        if raw and len(raw) > 20:
            txt = raw.decode("utf-8", errors="ignore")
            cached.write_text(txt, encoding="utf-8")
            return parse_spc_reports_csv(txt, spc_date)
    return []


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
