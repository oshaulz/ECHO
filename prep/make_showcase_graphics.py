#!/usr/bin/env python3
"""Memory-safe, parallel, frame-streaming 72-hour ECHO 2 km operational showcase generator.

Streams one timestep at a time from CF-1.10 NetCDF-4 forecasts (handles 289+ frames at 15-min
cadence cleanly without RAM blowup), exports crisp H.264 `.mp4` animations by default (or legacy
`.gif` via `--format gif`), stamps the official ECHO logo cleanly top-left on every figure via
`plot_branding.py`, overlays Natural Earth 50m coastlines, lakes, and political borders, and
renders EVERY native NetCDF variable written by `ForecastWriter` (`src/io/real_case_io.cpp`)
plus high-value derived meteorological fields:

  1. Continental 72 h MP4s + key-lead PNGs (`continental/`):
     - Synced 2x2 synoptic overview (`4panel`)
     - Composite & 1 km AGL Reflectivity + 0 C (`dbz`, `dbz_1km`)
     - Precipitation Type Radar (`ptype`: Rain/FZRA/Sleet/Snow modulated by dBZ)
     - 2 m Temp + 0 C (`t2m`), 2 m Dewpoint (`td2m`), 2 m Relative Humidity (`rh2m`)
     - 2 m Equivalent Potential Temperature (`theta_e`, Bolton 1980) & Wind Chill (`windchill`)
     - 10 m Wind + Vectors (+ MSLP isobars if present, `wind10m`), 10 m Gust (`gust10m`)
     - 10 m Wind Convergence (`conv10m`, -div v) & Moisture Convergence (`mconv10m`, -div qv)
     - 500 hPa Jet Stream + Vectors (`jet500`), 0-6 km Bulk Shear + CAPE (`shear06`)
     - SB-CAPE / ML-CAPE + CIN (`cape_cin`), 0-3 km SRH + STP (`srh_stp`), LCL (`lcl`)
     - PBL Height (`pblh`), Surface Sensible & Latent Heat Flux 2-panel (`sfc_flux`)
     - Total Precipitable Water (`pwat`), Accum Precip (`precip`), Snowfall + FZRA (`snow`)
     - Snow-to-Liquid Ratio (`slr`), Snowpack SWE (`snow_swe`), 2-5 km UH + Lightning (`uh_ltng`)
     - 3-Hour MSLP Tendency (`dmslp3h`, auto-enabled when `mslp_mean` present)
     - Static 2-panel 2 km Topography & SST/Lake Surface Temp (`na_terrain_sst_static.png`)
  2. Continental 72 h Peak Swath & Hazard Summary Maps (`swaths/`):
     - Peak 10 m Gust/Wind, Max dBZ, Min/Max T2m, Min Wind Chill, Total Precip & Snowfall,
       FZRA & Snow SWE, Peak Updraft & Downdraft, Peak 2-5 km & 0-3 km UH, Peak Hail &
       Lightning, Peak CAPE & SRH/STP, Peak PBLH & Sensible Heat Flux, plus Ensemble
       Spread & Exceedance Probabilities (when `n_ens > 1` / non-zero).
  3. 4 Full Multi-Variable High-Res 2 km Regional Zoom Galleries (`zooms/<region>/`):
     - `pnw_rockies` (Pacific NW, BC, Mount Logan & Rockies)
     - `great_lakes` (Great Lakes, S. Ontario & Quebec — NATIVE 2 km!)
     - `east_coast`  (US East Coast, Atlantic & Maritimes)
     - `prairies`    (Canadian Prairies & Northern Plains)
     Each region includes a synced 2x2 Regional 4-Panel 72 h GIF, 16 dedicated variable
     72 h GIFs + key-lead PNGs, and 4 Regional 72 h Max-Swath summary panels!
  4. 6 Major City 72 h Meteograms (`meteograms/`) with optional `--obs-dir` station overlay.
  5. Publication-Grade Verification Skill Dashboard (`verification/skill_dashboard.png`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timedelta
import io
import json
import math
import os
from pathlib import Path
import sys
from typing import Any
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_hrrr_fields import _JET_CMAP, _T2M_CMAP, _TD_CMAP, q2m_to_dewpoint_c
from grid import LambertConformalProjection
from make_gifs import (
    MP4PipeWriter,
    _DBZ_CMAP,
    _FRAME_GRAY,
    _QPF_CMAP,
    _TEXT_DARK,
    _TEXT_MUTED,
    _WIND_CMAP,
    _fig_to_pil,
    _parse_init_utc,
    _pool2d,
    _to_rgba_with_alpha_ramp,
    build_projected_map_layers,
    format_lead_label,
    format_lead_tag,
    format_valid_lead,
    has_subhourly_cadence,
    infer_default_fps,
    is_key_lead_hour,
)
from plot_branding import draw_branded_header

try:
    from netCDF4 import Dataset
except ImportError:
    Dataset = None


# ── Publication Colormaps (100% SI Metric) ───────────────────────────────────
_SNOW_CMAP = LinearSegmentedColormap.from_list(
    "echo_snow",
    [(0.00, "#e0f2fe"), (0.18, "#7dd3fc"), (0.38, "#38bdf8"), (0.58, "#3b82f6"), (0.78, "#7c3aed"), (1.00, "#d946ef")],
)
_FZRA_CMAP = LinearSegmentedColormap.from_list(
    "echo_fzra",
    [(0.00, "#fce7f3"), (0.28, "#f472b6"), (0.60, "#db2777"), (0.85, "#9d174d"), (1.00, "#500724")],
)
_PWAT_CMAP = LinearSegmentedColormap.from_list(
    "echo_pwat",
    [(0.00, "#f5efe6"), (0.20, "#d6ccb8"), (0.42, "#7ecba1"), (0.65, "#2b9e8f"), (0.85, "#1d5fa7"), (1.00, "#4c1d95")],
)
_RH_CMAP = LinearSegmentedColormap.from_list(
    "echo_rh",
    [(0.00, "#92400e"), (0.25, "#d97706"), (0.45, "#fde68a"), (0.62, "#bbf7d0"), (0.78, "#22c55e"), (0.90, "#0284c7"), (1.00, "#1e3a8a")],
)
_THETAE_CMAP = LinearSegmentedColormap.from_list(
    "echo_thetae",
    [(0.00, "#1e1b4b"), (0.16, "#3730a3"), (0.32, "#0284c7"), (0.48, "#10b981"), (0.64, "#facc15"), (0.80, "#f97316"), (0.92, "#dc2626"), (1.00, "#701a75")],
)
_CONV_CMAP = LinearSegmentedColormap.from_list(
    "echo_conv",
    [(0.00, "#1d4ed8"), (0.25, "#60a5fa"), (0.46, "#f8fafc"), (0.54, "#f8fafc"), (0.75, "#f87171"), (1.00, "#991b1b")],
)
_CAPE_CMAP = LinearSegmentedColormap.from_list(
    "echo_cape",
    [(0.00, "#fefce8"), (0.20, "#fde047"), (0.45, "#fb923c"), (0.70, "#ef4444"), (0.88, "#9333ea"), (1.00, "#3b0764")],
)
_SRH_CMAP = LinearSegmentedColormap.from_list(
    "echo_srh",
    [(0.00, "#f0fdf4"), (0.25, "#4ade80"), (0.50, "#facc15"), (0.75, "#f97316"), (0.90, "#dc2626"), (1.00, "#701a75")],
)
_PBLH_CMAP = LinearSegmentedColormap.from_list(
    "echo_pblh",
    [(0.00, "#1e293b"), (0.22, "#0284c7"), (0.48, "#22c55e"), (0.75, "#facc15"), (1.00, "#dc2626")],
)
_HFX_CMAP = LinearSegmentedColormap.from_list(
    "echo_hfx",
    [(0.00, "#1d4ed8"), (0.24, "#93c5fd"), (0.35, "#f8fafc"), (0.55, "#fde047"), (0.78, "#f97316"), (1.00, "#991b1b")],
)
_LHFX_CMAP = LinearSegmentedColormap.from_list(
    "echo_lhfx",
    [(0.00, "#f8fafc"), (0.22, "#bae6fd"), (0.48, "#38bdf8"), (0.74, "#0284c7"), (1.00, "#1e1b4b")],
)
_WUP_CMAP = LinearSegmentedColormap.from_list(
    "echo_wup",
    [(0.00, "#fef9c3"), (0.28, "#fde047"), (0.55, "#fb923c"), (0.80, "#dc2626"), (1.00, "#7f1d1d")],
)
_WDN_CMAP = LinearSegmentedColormap.from_list(
    "echo_wdn",
    [(0.00, "#eff6ff"), (0.30, "#93c5fd"), (0.60, "#2563eb"), (0.85, "#1e3a8a"), (1.00, "#312e81")],
)
_SLR_CMAP = LinearSegmentedColormap.from_list(
    "echo_slr",
    [(0.00, "#f1f5f9"), (0.25, "#7dd3fc"), (0.55, "#3b82f6"), (0.80, "#6366f1"), (1.00, "#c026d3")],
)
_TOPO_CMAP = LinearSegmentedColormap.from_list(
    "echo_topo",
    [(0.00, "#e2f0e4"), (0.15, "#a7d49b"), (0.35, "#e6d899"), (0.60, "#c89d66"), (0.82, "#8f6547"), (1.00, "#f8fafc")],
)
_DMSLP_CMAP = plt.get_cmap("RdBu_r")

_CMAP_REGISTRY: dict[str, Any] = {
    "dbz": _DBZ_CMAP, "t2m": _T2M_CMAP, "td2m": _TD_CMAP, "wind": _WIND_CMAP,
    "jet": _JET_CMAP, "qpf": _QPF_CMAP, "snow": _SNOW_CMAP, "fzra": _FZRA_CMAP,
    "pwat": _PWAT_CMAP, "rh": _RH_CMAP, "thetae": _THETAE_CMAP, "conv": _CONV_CMAP,
    "cape": _CAPE_CMAP, "srh": _SRH_CMAP, "pblh": _PBLH_CMAP, "hfx": _HFX_CMAP,
    "lhfx": _LHFX_CMAP, "wup": _WUP_CMAP, "wdn": _WDN_CMAP, "slr": _SLR_CMAP,
    "topo": _TOPO_CMAP, "dmslp": _DMSLP_CMAP,
}

# 4 High-Res 2 km Regional Zooms: (Title, (lat_min, lon_min, lat_max, lon_max), stride)
_REGIONS: dict[str, tuple[str, tuple[float, float, float, float], int]] = {
    "pnw_rockies": ("Pacific NW, BC, Mt Logan & Rockies", (42.0, -142.0, 62.0, -110.0), 2),
    "great_lakes": ("Great Lakes, S. Ontario & Quebec",   (40.0,  -93.0, 50.5,  -70.0), 1),
    "east_coast":  ("US East Coast, Atlantic & Maritimes",(31.0,  -82.5, 49.0,  -58.0), 2),
    "prairies":    ("Canadian Prairies & N. Plains",      (45.0, -116.0, 58.5,  -92.0), 2),
}

_CITIES: tuple[tuple[str, float, float], ...] = (
    ("Toronto",   43.653, -79.383),
    ("Montreal",  45.502, -73.567),
    ("Vancouver", 49.283, -123.121),
    ("Calgary",   51.045, -114.072),
    ("New York",  40.713, -74.006),
    ("Chicago",   41.878, -87.630),
)


# ── Meteorological Physics Derivations (100% SI Metric) ──────────────────────
def _clean(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    return np.where(np.isfinite(a) & (a > -900.0), a, np.nan).astype(np.float32)


def _smooth_contour(arr: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Light NaN-safe Gaussian smoothing for clean 0 C freezing contours (leaves underlying raster raw!)."""
    valid = np.isfinite(arr)
    if not np.any(valid):
        return arr
    try:
        from scipy.ndimage import gaussian_filter
        v = np.where(valid, arr.astype(np.float32), 0.0)
        w = valid.astype(np.float32)
        sm = gaussian_filter(v, sigma=sigma, mode="nearest") / np.maximum(1e-6, gaussian_filter(w, sigma=sigma, mode="nearest"))
        return np.where(valid, sm, np.nan).astype(np.float32)
    except ImportError:
        # Pure-NumPy separable 1-2-1 binomial fallback (~sigma=2.0 in 8 passes)
        out = np.where(valid, arr.astype(np.float32), 0.0)
        w = valid.astype(np.float32)
        for _ in range(max(1, int(round(2.0 * sigma * sigma)))):
            p = np.pad(out, ((1, 1), (1, 1)), mode="edge")
            pw = np.pad(w, ((1, 1), (1, 1)), mode="edge")
            out = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 0.5 + 0.5 * out
            w = 0.25 * (pw[:-2, 1:-1] + pw[2:, 1:-1] + pw[1:-1, :-2] + pw[1:-1, 2:]) * 0.5 + 0.5 * w
        return np.where(valid, out / np.maximum(1e-6, w), np.nan).astype(np.float32)


def _wind_chill_c(t_c: np.ndarray, spd_ms: np.ndarray) -> np.ndarray:
    """Environment Canada / NWS SI wind chill [deg C] (active where T <= 10 C & V >= 4.8 km/h)."""
    v_kmh = np.maximum(0.0, spd_ms.astype(np.float64) * 3.6)
    v016 = np.power(np.maximum(4.8, v_kmh), 0.16)
    wc = 13.12 + 0.6215 * t_c - 11.37 * v016 + 0.3965 * t_c * v016
    use_wc = (t_c <= 10.0) & (v_kmh >= 4.8)
    return np.where(use_wc, np.minimum(t_c, wc), t_c).astype(np.float32)


def _rh_percent(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    """2 m Relative Humidity [%] via August-Roche-Magnus over liquid water."""
    es_t = np.exp((17.625 * t_c.astype(np.float64)) / np.maximum(1.0, 243.04 + t_c.astype(np.float64)))
    es_d = np.exp((17.625 * td_c.astype(np.float64)) / np.maximum(1.0, 243.04 + td_c.astype(np.float64)))
    return np.clip(100.0 * es_d / np.maximum(1e-9, es_t), 0.0, 100.0).astype(np.float32)


def _theta_e_k(t_k: np.ndarray, q_kgkg: np.ndarray, h_topo_m: np.ndarray) -> np.ndarray:
    """2 m Equivalent Potential Temperature theta_e [K] (Bolton 1980 Eqs. 15 & 43)."""
    tk = np.clip(t_k.astype(np.float64), 180.0, 340.0)
    p_hpa = np.clip(1013.25 * np.power(np.clip(1.0 - 0.0065 * np.maximum(0.0, h_topo_m.astype(np.float64)) / 288.15, 0.2, 1.0), 5.25588), 400.0, 1050.0)
    q = np.clip(np.nan_to_num(q_kgkg.astype(np.float64), nan=1e-5), 1e-6, 0.045)
    r = q / np.maximum(0.95, 1.0 - q)
    e_hpa = np.maximum(1e-3, (p_hpa * r) / (0.622 + r))
    tl = 2840.0 / np.maximum(1.0, 3.5 * np.log(tk) - np.log(e_hpa) - 4.805) + 55.0
    theta = tk * np.power(1000.0 / p_hpa, 0.2854 * (1.0 - 0.28 * r))
    te = theta * np.exp(((3.376 / np.maximum(150.0, tl)) - 0.00254) * (1000.0 * r) * (1.0 + 0.81 * r))
    return np.where(np.isfinite(t_k) & np.isfinite(q_kgkg), np.clip(te, 210.0, 400.0), np.nan).astype(np.float32)


def _earth_to_grid_wind(
    u_e: np.ndarray,
    v_n: np.ndarray,
    lon_deg: np.ndarray,
    proj: LambertConformalProjection,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate Earth-relative (u_E, v_N) to LCC grid-relative (u_g, v_g), exact mirror of map_projection.hpp."""
    dlon = ((np.deg2rad(np.asarray(lon_deg, dtype=np.float64)) - proj.lon0 + math.pi) % (2.0 * math.pi)) - math.pi
    alpha = proj.cone_n * dlon
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    ue = np.asarray(u_e, dtype=np.float64)
    vn = np.asarray(v_n, dtype=np.float64)
    return (ue * ca - vn * sa).astype(np.float32), (ue * sa + vn * ca).astype(np.float32)


def _wind_convergence_1e4(u: np.ndarray, v: np.ndarray, dx_m: float, dy_m: float) -> np.ndarray:
    """Horizontal 10 m wind convergence (-div v) in [10^-4 s^-1] (positive = convergence/lift)."""
    u0 = np.nan_to_num(u.astype(np.float64), nan=0.0)
    v0 = np.nan_to_num(v.astype(np.float64), nan=0.0)
    dudx = np.gradient(u0, dx_m, axis=1)
    dvdy = np.gradient(v0, dy_m, axis=0)
    conv = -(dudx + dvdy) * 1.0e4
    return np.where(np.isfinite(u) & np.isfinite(v), conv, np.nan).astype(np.float32)


def _moisture_convergence_gkg_hr(q_kgkg: np.ndarray, u: np.ndarray, v: np.ndarray, dx_m: float, dy_m: float) -> np.ndarray:
    """10 m moisture flux convergence (-div(q v)) in [g kg^-1 h^-1] (positive = moistening/frontal forcing)."""
    q_g = np.nan_to_num(q_kgkg.astype(np.float64), nan=0.0) * 1000.0
    u0 = np.nan_to_num(u.astype(np.float64), nan=0.0)
    v0 = np.nan_to_num(v.astype(np.float64), nan=0.0)
    dqx = np.gradient(q_g * u0, dx_m, axis=1)
    dqy = np.gradient(q_g * v0, dy_m, axis=0)
    mc = -(dqx + dqy) * 3600.0
    return np.where(np.isfinite(q_kgkg) & np.isfinite(u) & np.isfinite(v), mc, np.nan).astype(np.float32)


def _ptype_rgba(ptype: np.ndarray, dbz: np.ndarray) -> np.ndarray:
    """Composite Bourgouin (2000) precipitation type (1=Rain, 2=FZRA, 3=Sleet, 4=Snow) shaded by dBZ."""
    ny, nx = dbz.shape
    rgba = np.zeros((ny, nx, 4), dtype=np.float32)
    pt = np.rint(np.nan_to_num(ptype, nan=0.0)).astype(np.int32)
    z = np.nan_to_num(dbz, nan=-20.0)
    t = np.clip((z - 5.0) / 45.0, 0.0, 1.0)
    alpha = np.clip((z - 5.0) / 10.0, 0.0, 1.0)

    cmaps = {
        1: LinearSegmentedColormap.from_list("pt_rain", [(0.0, "#bbf7d0"), (0.35, "#22c55e"), (0.65, "#15803d"), (0.85, "#eab308"), (1.0, "#dc2626")]),
        2: LinearSegmentedColormap.from_list("pt_fzra", [(0.0, "#fbcfe8"), (0.45, "#f472b6"), (0.80, "#db2777"), (1.0, "#831843")]),
        3: LinearSegmentedColormap.from_list("pt_sleet",[(0.0, "#e9d5ff"), (0.45, "#c084fc"), (0.80, "#9333ea"), (1.0, "#581c87")]),
        4: LinearSegmentedColormap.from_list("pt_snow", [(0.0, "#bae6fd"), (0.40, "#38bdf8"), (0.75, "#2563eb"), (1.0, "#1e3a8a")]),
    }
    for code, cm in cmaps.items():
        m = (pt == code) & (z >= 5.0)
        if np.any(m):
            cols = cm(t[m])
            cols[:, 3] = alpha[m]
            rgba[m] = cols
    return rgba


def _crop_layers(layers: list[tuple[list[np.ndarray], str, float, int]], i0: int, j0: int) -> list[tuple[list[np.ndarray], str, float, int]]:
    off = np.array([float(i0), float(j0)], dtype=np.float64)
    return [([seg - off for seg in segs], col, lw, zo) for segs, col, lw, zo in layers]


def _pil_to_compact_png_bytes(im: Image.Image) -> bytes:
    """Quantize once to 8-bit adaptive palette PNG bytes (~45 KB/frame) for compact GIF buffering."""
    buf = io.BytesIO()
    pal = getattr(getattr(Image, "Palette", Image), "ADAPTIVE", 1)
    im.convert("RGB").convert("P", palette=pal, colors=256).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _pil_to_frame_blob(im: Image.Image, fmt: str = "mp4") -> bytes:
    """Encode rendered frame compactly: crisp 24-bit 4:4:4 JPEG for MP4 (~55 KB), 8-bit PNG for GIF."""
    if fmt == "gif":
        return _pil_to_compact_png_bytes(im)
    buf = io.BytesIO()
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        rgb = bg
    else:
        rgb = im.convert("RGB")
    rgb.save(buf, format="JPEG", quality=92, subsampling=0)
    return buf.getvalue()


def _save_mp4_from_blobs(blobs: list[bytes], out_path: Path, fps: float = 10.0, crf: int = 20) -> None:
    if len(blobs) < 2:
        return
    with MP4PipeWriter(out_path, fps=fps, crf=crf) as writer:
        for b in blobs:
            with Image.open(io.BytesIO(b)) as im:
                writer.write_frame(im)


def _save_gif_from_blobs(blobs: list[bytes], out_path: Path, duration_ms: int = 300) -> None:
    if len(blobs) < 2:
        return
    frames = []
    for b in blobs:
        im = Image.open(io.BytesIO(b))
        im.load()
        frames.append(im)
    frames[0].save(
        str(out_path),
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    for im in frames:
        im.close()


# ── Worker-Cached Map Layer Rendering Engine ─────────────────────────────────
_WORKER_LAYERS: dict[str, list[tuple[list[np.ndarray], str, float, int]]] = {}


def _init_worker(layer_map: dict[str, list[tuple[list[np.ndarray], str, float, int]]]) -> None:
    global _WORKER_LAYERS
    _WORKER_LAYERS = layer_map
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"]})


def _draw_mslp_overlay(ax: Any, mslp_hpa: np.ndarray) -> None:
    cd = np.ma.masked_invalid(mslp_hpa)
    if not np.any(~cd.mask):
        return
    levels = np.arange(940.0, 1060.0, 4.0)
    cs = ax.contour(cd, levels=levels, colors="#1E293B", linewidths=0.72, origin="lower", zorder=7)
    ax.clabel(cs, inline=True, fontsize=6.5, fmt="%d", inline_spacing=3)
    # Mark domain H and L centers cleanly
    valid = np.isfinite(mslp_hpa)
    if np.any(valid):
        j_hi, i_hi = np.unravel_index(int(np.nanargmax(mslp_hpa)), mslp_hpa.shape)
        j_lo, i_lo = np.unravel_index(int(np.nanargmin(mslp_hpa)), mslp_hpa.shape)
        if float(mslp_hpa[j_hi, i_hi]) - float(mslp_hpa[j_lo, i_lo]) >= 6.0:
            ax.text(i_hi, j_hi, f"H\n{mslp_hpa[j_hi, i_hi]:.0f}", color="#1D4ED8", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=9)
            ax.text(i_lo, j_lo, f"L\n{mslp_hpa[j_lo, i_lo]:.0f}", color="#DC2626", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=9)


def _single_panel_pil(
    data: np.ndarray,
    layers: list[tuple[list[np.ndarray], str, float, int]],
    title: str,
    right_txt: str,
    cmap_key: str,
    vmin: float,
    vmax: float,
    units: str,
    ticks: list[float],
    alpha_ramp: tuple[float, float, float] | None = None,
    contour_data: np.ndarray | None = None,
    contour_levels: list[float] | None = None,
    contour_color: str = "#1F2937",
    contour_ls: str = "--",
    contour2_data: np.ndarray | None = None,
    contour2_levels: list[float] | None = None,
    contour2_color: str = "#64748B",
    quiver_uv: tuple[np.ndarray, np.ndarray] | None = None,
    mslp_hpa: np.ndarray | None = None,
    ptype_dbz: np.ndarray | None = None,
    dpi: int = 105,
) -> Image.Image:
    ny_p, nx_p = data.shape
    aspect = nx_p / max(1.0, float(ny_p))
    map_w = 8.2
    map_h = max(4.3, min(7.2, map_w / aspect))
    fig = plt.figure(figsize=(map_w + 1.15, map_h + 0.70), facecolor="#FFFFFF")
    draw_branded_header(fig, title, right_txt, y_center=0.953, logo_height=0.052, title_fontsize=10.6, right_fontsize=9.2)

    cmap = _CMAP_REGISTRY.get(cmap_key, _DBZ_CMAP)
    ax_left = 0.045 if ptype_dbz is not None else 0.115
    ax_w = 0.932 if ptype_dbz is not None else 0.862

    if ptype_dbz is None:
        cax = fig.add_axes([0.068, 0.045, 0.020, 0.855])
        sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="vertical", ticks=ticks)
        cax.yaxis.set_ticks_position("left")
        cax.yaxis.set_label_position("left")
        cb.set_label(units, fontsize=8.6, color=_TEXT_MUTED, labelpad=5)
        cb.ax.tick_params(labelsize=7.6, length=2.5, width=0.6, color=_FRAME_GRAY, labelcolor=_TEXT_MUTED)
        cb.outline.set_edgecolor(_FRAME_GRAY)
        cb.outline.set_linewidth(0.6)

    ax = fig.add_axes([ax_left, 0.045, ax_w, 0.855], facecolor="#FFFFFF")
    if ptype_dbz is not None:
        ax.imshow(_ptype_rgba(data, ptype_dbz), origin="lower", interpolation="nearest", zorder=2)
        handles = [
            Patch(facecolor="#22c55e", edgecolor="#15803d", label="Rain"),
            Patch(facecolor="#ec4899", edgecolor="#9d174d", label="Freezing Rain"),
            Patch(facecolor="#a855f7", edgecolor="#6b21a8", label="Ice Pellets"),
            Patch(facecolor="#38bdf8", edgecolor="#1e3a8a", label="Snow"),
        ]
        ax.legend(handles=handles, loc="lower right", ncol=4, fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.92)
    elif alpha_ramp is not None:
        rgba = _to_rgba_with_alpha_ramp(np.nan_to_num(data, nan=vmin - 10.0), cmap, vmin, vmax, alpha_lo=alpha_ramp[0], alpha_hi=alpha_ramp[1], min_alpha=alpha_ramp[2])
        ax.imshow(rgba, origin="lower", interpolation="bilinear", zorder=2)
    else:
        ax.imshow(np.ma.masked_invalid(data), origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear", zorder=2)

    if contour2_data is not None and contour2_levels:
        cd2 = np.ma.masked_invalid(contour2_data)
        if np.any(~cd2.mask):
            ax.contour(cd2, levels=contour2_levels, colors=contour2_color, linewidths=0.45, alpha=0.55, origin="lower", zorder=6)
    if contour_data is not None and contour_levels:
        cd = np.ma.masked_invalid(contour_data)
        if np.any(~cd.mask):
            ax.contour(cd, levels=contour_levels, colors=contour_color, linewidths=0.80, linestyles=contour_ls, origin="lower", zorder=7)
    if mslp_hpa is not None:
        _draw_mslp_overlay(ax, mslp_hpa)
    if quiver_uv is not None:
        u_q, v_q = quiver_uv
        step = max(8, min(nx_p, ny_p) // 22)
        yy, xx = np.mgrid[step // 2 : ny_p : step, step // 2 : nx_p : step]
        spd95 = float(np.nanpercentile(np.hypot(u_q[yy, xx], v_q[yy, xx]), 95)) if yy.size else 15.0
        qscale = max(360.0, 20.0 * spd95)
        ax.quiver(xx, yy, u_q[yy, xx], v_q[yy, xx], color="#1E293B", alpha=0.56, scale=qscale, width=0.0022, headwidth=3.5, zorder=8)

    for segs, col, lw, zo in layers:
        if segs:
            ax.add_collection(LineCollection(segs, colors=col, linewidths=lw * 0.85, zorder=zo, antialiased=True))
    ax.set_xlim(-0.5, nx_p - 0.5)
    ax.set_ylim(-0.5, ny_p - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(_FRAME_GRAY)
        sp.set_linewidth(0.6)

    im = _fig_to_pil(fig, dpi=dpi)
    plt.close(fig)
    return im


def _two_panel_pil(
    left_spec: tuple[str, np.ndarray, str, float, float, str, list[float], tuple[float, float, float] | None],
    right_spec: tuple[str, np.ndarray, str, float, float, str, list[float], tuple[float, float, float] | None],
    layers: list[tuple[list[np.ndarray], str, float, int]],
    header_title: str,
    right_txt: str,
    dpi: int = 115,
) -> Image.Image:
    ny_p, nx_p = left_spec[1].shape
    aspect = float(ny_p) / max(1.0, float(nx_p))
    fig_w, pw = 13.8, 0.415
    fig_h = max(4.3, min(6.8, (fig_w * pw * aspect) / 0.78))
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#FFFFFF")
    draw_branded_header(fig, header_title, right_txt, y_center=0.950, logo_height=0.056, title_fontsize=11.0, right_fontsize=9.4)

    for (ptitle, data, ckey, vmin, vmax, units, ticks, aramp), (x_cb, x_ax) in zip((left_spec, right_spec), ((0.044, 0.070), (0.530, 0.556))):
        cmap = _CMAP_REGISTRY.get(ckey, _DBZ_CMAP)
        cax = fig.add_axes([x_cb, 0.06, 0.013, 0.78])
        sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="vertical", ticks=ticks)
        cax.yaxis.set_ticks_position("left")
        cax.yaxis.set_label_position("left")
        cb.set_label(units, fontsize=8.3, color=_TEXT_MUTED, labelpad=3)
        cb.ax.tick_params(labelsize=7.4, length=2.2, width=0.6, color=_FRAME_GRAY, labelcolor=_TEXT_MUTED)
        cb.outline.set_edgecolor(_FRAME_GRAY)
        cb.outline.set_linewidth(0.6)

        ax = fig.add_axes([x_ax, 0.06, pw, 0.78], facecolor="#FFFFFF")
        if aramp is not None:
            rgba = _to_rgba_with_alpha_ramp(np.nan_to_num(data, nan=vmin - 10.0), cmap, vmin, vmax, alpha_lo=aramp[0], alpha_hi=aramp[1], min_alpha=aramp[2])
            ax.imshow(rgba, origin="lower", interpolation="bilinear", zorder=2)
        else:
            ax.imshow(np.ma.masked_invalid(data), origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear", zorder=2)
        for segs, col, lw, zo in layers:
            if segs:
                ax.add_collection(LineCollection(segs, colors=col, linewidths=lw * 0.75, zorder=zo, antialiased=True))
        ax.set_title(ptitle, fontsize=9.5, fontweight="bold", color=_TEXT_DARK, pad=4)
        ax.set_xlim(-0.5, nx_p - 0.5)
        ax.set_ylim(-0.5, ny_p - 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(_FRAME_GRAY)
            sp.set_linewidth(0.6)

    im = _fig_to_pil(fig, dpi=dpi)
    plt.close(fig)
    return im


def _four_panel_pil(
    panel_specs: tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]],
    layers: list[tuple[list[np.ndarray], str, float, int]],
    header_title: str,
    right_txt: str,
    dpi: int = 95,
) -> Image.Image:
    ny_p, nx_p = panel_specs[0]["data"].shape
    aspect = float(ny_p) / max(1.0, float(nx_p))
    fig_w, pw = 13.2, 0.415
    fig_h = max(7.2, min(10.2, (2.0 * fig_w * pw * aspect) / 0.80))
    ph = min(0.39, (fig_w * pw * aspect) / fig_h)
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#FFFFFF")
    draw_branded_header(fig, header_title, right_txt, y_center=0.966, logo_height=0.042, title_fontsize=10.8, right_fontsize=9.4)

    y_bot = 0.045
    y_top = min(0.915 - ph, y_bot + ph + 0.055)
    coords = ((0.042, 0.068, y_top), (0.530, 0.556, y_top), (0.042, 0.068, y_bot), (0.530, 0.556, y_bot))

    for spc, (x_cb, x_ax, y0) in zip(panel_specs, coords):
        cmap = _CMAP_REGISTRY.get(spc["cmap"], _DBZ_CMAP)
        vmin, vmax = float(spc["vmin"]), float(spc["vmax"])
        cax = fig.add_axes([x_cb, y0, 0.012, ph])
        sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="vertical", ticks=spc["ticks"])
        cax.yaxis.set_ticks_position("left")
        cax.yaxis.set_label_position("left")
        cb.set_label(spc["units"], fontsize=7.6, color=_TEXT_MUTED, labelpad=2)
        cb.ax.tick_params(labelsize=6.9, length=2.0, width=0.5, color=_FRAME_GRAY, labelcolor=_TEXT_MUTED)
        cb.outline.set_edgecolor(_FRAME_GRAY)
        cb.outline.set_linewidth(0.5)

        ax = fig.add_axes([x_ax, y0, pw, ph], facecolor="#FFFFFF")
        data = spc["data"]
        aramp = spc.get("alpha_ramp")
        if aramp is not None:
            rgba = _to_rgba_with_alpha_ramp(np.nan_to_num(data, nan=vmin - 10.0), cmap, vmin, vmax, alpha_lo=aramp[0], alpha_hi=aramp[1], min_alpha=aramp[2])
            ax.imshow(rgba, origin="lower", interpolation="bilinear", zorder=2)
        else:
            ax.imshow(np.ma.masked_invalid(data), origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear", zorder=2)

        if spc.get("contour2") is not None and spc.get("contour2_levels"):
            cd2 = np.ma.masked_invalid(spc["contour2"])
            if np.any(~cd2.mask):
                ax.contour(cd2, levels=spc["contour2_levels"], colors="#64748B", linewidths=0.40, alpha=0.50, origin="lower", zorder=6)
        if spc.get("contour") is not None and spc.get("contour_levels"):
            cd = np.ma.masked_invalid(spc["contour"])
            if np.any(~cd.mask):
                ax.contour(cd, levels=spc["contour_levels"], colors=spc.get("contour_color", "#1E293B"), linewidths=0.68, linestyles="--", origin="lower", zorder=7)
        if spc.get("mslp") is not None:
            _draw_mslp_overlay(ax, spc["mslp"])
        if spc.get("quiver_uv") is not None:
            u_q, v_q = spc["quiver_uv"]
            step = max(8, min(nx_p, ny_p) // 18)
            yy, xx = np.mgrid[step // 2 : ny_p : step, step // 2 : nx_p : step]
            spd95 = float(np.nanpercentile(np.hypot(u_q[yy, xx], v_q[yy, xx]), 95)) if yy.size else 15.0
            qscale = max(380.0, 21.0 * spd95)
            ax.quiver(xx, yy, u_q[yy, xx], v_q[yy, xx], color="#1E293B", alpha=0.52, scale=qscale, width=0.0024, headwidth=3.5, zorder=8)

        for segs, col, lw, zo in layers:
            if segs:
                ax.add_collection(LineCollection(segs, colors=col, linewidths=lw * 0.70, zorder=zo, antialiased=True))
        ax.set_title(spc["title"], fontsize=9.0, fontweight="bold", color=_TEXT_DARK, pad=3)
        ax.set_xlim(-0.5, nx_p - 0.5)
        ax.set_ylim(-0.5, ny_p - 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(_FRAME_GRAY)
            sp.set_linewidth(0.5)

    im = _fig_to_pil(fig, dpi=dpi)
    plt.close(fig)
    return im


def _render_task(task: dict[str, Any]) -> tuple[str, str, bytes]:
    """Worker entrypoint: render 1 figure, optionally save key PNG, return compact 8-bit PNG bytes."""
    layers = _WORKER_LAYERS[task["layer_key"]]
    kind = task["kind"]
    if kind == "single":
        im = _single_panel_pil(
            task["data"], layers, task["title"], task["right_txt"],
            task["cmap"], task["vmin"], task["vmax"], task["units"], task["ticks"],
            alpha_ramp=task.get("alpha_ramp"),
            contour_data=task.get("contour_data"), contour_levels=task.get("contour_levels"),
            contour_color=task.get("contour_color", "#1F2937"), contour_ls=task.get("contour_ls", "--"),
            contour2_data=task.get("contour2_data"), contour2_levels=task.get("contour2_levels"),
            quiver_uv=task.get("quiver_uv"), mslp_hpa=task.get("mslp_hpa"),
            ptype_dbz=task.get("ptype_dbz"), dpi=task["dpi"],
        )
    elif kind == "two":
        im = _two_panel_pil(task["left"], task["right"], layers, task["title"], task["right_txt"], dpi=task["dpi"])
    else:
        im = _four_panel_pil(task["panels"], layers, task["title"], task["right_txt"], dpi=task["dpi"])

    png_out = task.get("png_out")
    if png_out:
        Path(png_out).parent.mkdir(parents=True, exist_ok=True)
        im.save(str(png_out))
    blob = _pil_to_frame_blob(im, fmt=task.get("fmt", "mp4"))
    im.close()
    return task["group"], task["var_key"], blob


# ── City Meteograms (with optional station obs overlay) ──────────────────────
def _load_city_obs(obs_dir: Path | None, cities: tuple[tuple[str, float, float], ...], init_dt: datetime | None) -> dict[str, dict[str, list[tuple[float, float]]]]:
    """Optionally load nearby SWOB-ML/METAR station observations from obs_*.csv files."""
    out: dict[str, dict[str, list[tuple[float, float]]]] = {c[0]: {"t2m_c": [], "td2m_c": [], "wind10m": []} for c in cities}
    if obs_dir is None or not obs_dir.is_dir():
        return out
    import re
    for fp in sorted(obs_dir.glob("*.csv")):
        m = re.search(r"f(\d{2,3})(?:m(\d{2}))?", fp.stem)
        if m:
            lead_h = float(int(m.group(1))) + (float(int(m.group(2))) / 60.0 if m.group(2) else 0.0)
        elif "echo_obs" in fp.stem or "f000" in fp.stem:
            lead_h = 0.0
        else:
            lead_h = None
        if lead_h is None:
            continue
        per_city: dict[str, dict[str, list[float]]] = {c[0]: {"t2m_c": [], "td2m_c": [], "wind10m": []} for c in cities}
        try:
            with fp.open("r", newline="") as f:
                rdr = csv.DictReader(f)
                for row in rdr:
                    try:
                        la, lo = float(row.get("lat", "nan")), float(row.get("lon", "nan"))
                    except ValueError:
                        continue
                    for cname, cla, clo in cities:
                        if abs(la - cla) <= 0.22 and abs(lo - clo) <= 0.30:
                            var = (row.get("var") or row.get("variable") or "").strip().lower()
                            try:
                                val = float(row.get("val", row.get("value", "nan")))
                            except ValueError:
                                continue
                            if var in ("t2m", "t2m_k"):
                                per_city[cname]["t2m_c"].append(val - 273.15 if val > 150.0 else val)
                            elif var in ("td2m", "td2m_c"):
                                per_city[cname]["td2m_c"].append(val - 273.15 if val > 150.0 else val)
                            elif var in ("wind10m", "wspd10m"):
                                per_city[cname]["wind10m"].append(val)
        except Exception:
            continue
        for cname, bucket in per_city.items():
            for vk, vals in bucket.items():
                if vals:
                    out[cname][vk].append((lead_h, float(np.median(vals))))
    return out


def _plot_city_meteogram(
    city_name: str,
    hours: np.ndarray,
    series: dict[str, np.ndarray],
    obs_pts: dict[str, list[tuple[float, float]]] | None,
    init_dt: datetime | None,
    out_png: Path,
    dpi: int = 130,
) -> None:
    fig = plt.figure(figsize=(10.8, 8.6), facecolor="#FFFFFF")
    span_txt = f"Init {init_dt.strftime('%Y-%m-%d %H:%MZ')}  |  0\u2013{int(round(hours[-1]))} h" if init_dt else f"0\u2013{int(round(hours[-1]))} h"
    draw_branded_header(fig, f"2 km Meteogram \u00b7 {city_name}", span_txt, y_center=0.964, logo_height=0.043, title_fontsize=11.4, right_fontsize=9.5)

    gs = fig.add_gridspec(4, 1, left=0.085, right=0.915, top=0.916, bottom=0.065, hspace=0.22)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(4)]

    # Row 1: T2m, Td2m, Wind Chill + optional Obs + RH2m on twin axis
    ax0 = axes[0]
    ax0.axhline(0.0, color="#94A3B8", lw=0.8, ls=":")
    ax0.plot(hours, series["t2m_c"], color="#0C3554", lw=2.0, label="2 m Temp (\u00b0C)")
    if np.any(np.isfinite(series["td2m_c"])):
        ax0.plot(hours, series["td2m_c"], color="#0D9488", lw=1.6, ls="--", label="2 m Dewpoint (\u00b0C)")
    if np.any(np.isfinite(series["wc_c"])):
        ax0.plot(hours, series["wc_c"], color="#6366F1", lw=1.2, ls=":", label="Wind Chill (\u00b0C)")
    if obs_pts and obs_pts.get("t2m_c"):
        oh, ov = zip(*obs_pts["t2m_c"])
        ax0.scatter(oh, ov, s=26, color="#DC2626", edgecolor="#FFFFFF", linewidth=0.6, zorder=6, label="Obs T2m")
    ax0.set_ylabel("Temp (\u00b0C)", fontsize=8.8, color=_TEXT_DARK)
    ax0.legend(loc="upper right", ncol=4, frameon=False, fontsize=7.6)

    # Row 2: 10 m Wind & Gust + optional Obs Wind
    ax1 = axes[1]
    ax1.plot(hours, series["wind10m"], color="#1D4ED8", lw=1.8, label="10 m Wind (m/s)")
    if np.any(np.isfinite(series["gust10m"])):
        ax1.fill_between(hours, series["wind10m"], np.maximum(series["wind10m"], series["gust10m"]), color="#FB923C", alpha=0.22)
        ax1.plot(hours, series["gust10m"], color="#EA580C", lw=1.3, ls="--", label="10 m Gust (m/s)")
    if obs_pts and obs_pts.get("wind10m"):
        oh, ov = zip(*obs_pts["wind10m"])
        ax1.scatter(oh, ov, s=26, color="#DC2626", edgecolor="#FFFFFF", linewidth=0.6, zorder=6, label="Obs Wind")
    ax1.set_ylim(bottom=0.0)
    ax1.set_ylabel("Wind (m/s)", fontsize=8.8, color=_TEXT_DARK)
    ax1.legend(loc="upper right", ncol=3, frameon=False, fontsize=7.8)

    # Row 3: Reflectivity + Cumulative Precip & Snowfall
    ax2 = axes[2]
    dt_hr = float(np.median(np.diff(hours))) if len(hours) >= 2 else 1.0
    bar_w = max(0.08, min(0.65, 0.72 * dt_hr))
    ax2.bar(hours, np.maximum(0.0, np.nan_to_num(series["dbz"], nan=0.0)), width=bar_w, color="#16A34A", alpha=0.45, label="Comp dBZ")
    dbz_max = float(np.nanmax(series["dbz"])) if np.any(np.isfinite(series["dbz"])) else 0.0
    ax2.set_ylim(0.0, max(50.0, dbz_max + 5.0))
    ax2.set_ylabel("dBZ", fontsize=8.8, color="#15803D")
    ax2r = ax2.twinx()
    if np.any(np.isfinite(series["precip"])):
        ax2r.plot(hours, series["precip"], color="#2563EB", lw=1.8, label="Accum Precip (mm)")
    if np.any(np.isfinite(series["snow_cm"])):
        ax2r.plot(hours, series["snow_cm"], color="#7C3AED", lw=1.5, ls="--", label="Snowfall (cm)")
    ax2r.set_ylim(bottom=0.0)
    ax2r.set_ylabel("mm / cm", fontsize=8.5, color="#2563EB")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3, frameon=False, fontsize=7.6)

    # Row 4: 500 hPa Jet, 0-6 km Shear & PBL Height
    ax3 = axes[3]
    if np.any(np.isfinite(series["jet500"])):
        ax3.plot(hours, series["jet500"], color="#B91C1C", lw=1.9, label="500 hPa Jet (m/s)")
    if np.any(np.isfinite(series["shear06"])):
        ax3.plot(hours, series["shear06"], color="#475569", lw=1.4, ls="--", label="0\u20136 km Shear (m/s)")
    ax3.set_ylim(bottom=0.0)
    ax3.set_ylabel("Aloft (m/s)", fontsize=8.8, color=_TEXT_DARK)
    ax3.set_xlabel("Forecast Lead Time (hours)", fontsize=9.2, color=_TEXT_DARK)
    if np.any(np.isfinite(series["pblh"])):
        ax3r = ax3.twinx()
        ax3r.plot(hours, series["pblh"], color="#0284C7", lw=1.2, ls=":", alpha=0.85, label="PBLH (m)")
        ax3r.set_ylim(bottom=0.0)
        ax3r.set_ylabel("PBLH (m)", fontsize=8.4, color="#0284C7")
        h3, l3 = ax3.get_legend_handles_labels()
        h4, l4 = ax3r.get_legend_handles_labels()
        ax3.legend(h3 + h4, l3 + l4, loc="upper right", ncol=3, frameon=False, fontsize=7.6)
    else:
        ax3.legend(loc="upper right", ncol=2, frameon=False, fontsize=7.8)

    tick_step = 6 if hours[-1] >= 36 else (3 if hours[-1] > 8 else 1)
    x_ticks = np.arange(0, int(math.ceil(hours[-1])) + 1, tick_step)
    for k, ax in enumerate(axes):
        ax.set_xlim(hours[0], hours[-1])
        ax.set_xticks(x_ticks)
        ax.grid(True, linestyle=":", linewidth=0.5, color="#CBD5E1")
        ax.tick_params(labelsize=8.0, colors=_TEXT_MUTED)
        if k < 3:
            ax.set_xticklabels([])
        ax.spines["top"].set_visible(False)
        if k not in (2, 3):
            ax.spines["right"].set_visible(False)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)


# ── Publication Verification Skill Dashboard ─────────────────────────────────
def plot_skill_dashboard(skill_json: str | Path, out_png: str | Path, dpi: int = 140) -> None:
    """Render publication-ready 2x2 verification skill dashboard (ECHO vs HRRR / HRDPS / GDPS)."""
    data = json.loads(Path(skill_json).read_text())
    fig = plt.figure(figsize=(12.4, 8.2), facecolor="#FFFFFF")
    subtitle = str(data.get("subtitle", "Continental North America \u00b7 Head-to-Head Verification"))
    draw_branded_header(fig, "Verification Skill Dashboard", subtitle, y_center=0.962, logo_height=0.044, title_fontsize=11.8, right_fontsize=9.6)

    gs = fig.add_gridspec(2, 2, left=0.075, right=0.970, top=0.905, bottom=0.085, wspace=0.22, hspace=0.28)
    colors = {"ECHO 2 km": "#0066CC", "HRRR 3 km": "#DC2626", "HRDPS 2.5 km": "#059669", "GDPS 15 km": "#6B7280"}
    markers = {"ECHO 2 km": "o", "HRRR 3 km": "s", "HRDPS 2.5 km": "^", "GDPS 15 km": "d"}

    panels = (
        (gs[0, 0], "t2m_rmse",    "2 m Temperature RMSE (lower is better)",      "RMSE (K)"),
        (gs[0, 1], "wind10m_rmse","10 m Wind Speed RMSE (lower is better)",     "RMSE (m/s)"),
        (gs[1, 0], "mrms_fss20",  "MRMS Radar Reflectivity FSS 20 km (>=15 dBZ)","FSS (higher is better)"),
        (gs[1, 1], "jet500_rmse", "500 hPa Jet Vector RMSE vs Analysis / RAOB", "Vector RMSE (m/s)"),
    )
    for slot, key, ptitle, ylabel in panels:
        ax = fig.add_subplot(slot)
        sec = data.get(key) or {}
        leads = sec.get("leads", [])
        for mname, vals in (sec.get("models") or {}).items():
            ax.plot(
                leads, vals,
                color=colors.get(mname, "#334155"),
                marker=markers.get(mname, "o"),
                lw=2.3 if "ECHO" in mname else 1.6,
                ms=5.5 if "ECHO" in mname else 4.5,
                ls="-" if "ECHO" in mname else "--",
                label=mname,
            )
        ax.set_title(ptitle, fontsize=9.8, fontweight="bold", color=_TEXT_DARK, pad=6)
        ax.set_xlabel("Forecast Lead Time (h)", fontsize=8.8, color=_TEXT_MUTED)
        ax.set_ylabel(ylabel, fontsize=8.8, color=_TEXT_MUTED)
        ax.grid(True, linestyle=":", linewidth=0.6, color="#CBD5E1")
        ax.tick_params(labelsize=8.2, colors=_TEXT_MUTED)
        if leads:
            ax.set_xticks(leads)
        ax.legend(loc="best", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_p), dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"[showcase] Wrote skill dashboard -> {out_p}", flush=True)


def _find_land_cell(proj: LambertConformalProjection, lat_c: float, lon_c: float, land_mask: np.ndarray, nx: int, ny: int, dx: float, dy: float) -> tuple[int, int] | None:
    xc, yc = proj.latlon_to_xy(np.array([lat_c]), np.array([lon_c]))
    fi = float((xc[0] + 0.5 * nx * dx) / dx - 0.5)
    fj = float((yc[0] + 0.5 * ny * dy) / dy - 0.5)
    if not (0.0 <= fi <= nx - 1 and 0.0 <= fj <= ny - 1):
        return None
    ic, jc = int(round(fi)), int(round(fj))
    if land_mask[jc, ic] >= 0.5:
        return jc, ic
    best_d2, best = 1e18, (jc, ic)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            jj, ii = jc + dj, ic + di
            if 0 <= jj < ny and 0 <= ii < nx and land_mask[jj, ii] >= 0.5:
                d2 = (ii - fi) ** 2 + (jj - fj) ** 2
                if d2 < best_d2:
                    best_d2, best = d2, (jj, ii)
    return best


def _ds_slice(arr: np.ndarray | None, stride: int, mode: str, j0: int, j1: int, i0: int, i1: int) -> np.ndarray | None:
    if arr is None:
        return None
    base = arr if stride == 1 else _pool2d(arr, stride, mode)
    return base[j0:j1, i0:i1]


# ── Main Streaming Orchestrator ──────────────────────────────────────────────
def generate_showcase(
    forecast_nc: str | Path,
    out_dir: str | Path,
    stride: int = 4,
    dpi: int = 100,
    duration_ms: int | None = None,
    ne_cache_dir: str | Path | None = None,
    key_hours: tuple[int, ...] = (0, 12, 24, 36, 48, 60, 72),
    skip_regions: bool = False,
    workers: int | None = None,
    gif_step: int = 1,
    obs_dir: str | Path | None = None,
    fmt: str = "mp4",
    fps: float | None = None,
    crf: int = 20,
) -> dict[str, int]:
    """Stream 0..72 h NetCDF once and build full continental, swath, regional zoom, and city showcase gallery."""
    if Dataset is None:
        raise RuntimeError("netCDF4 required for make_showcase_graphics.py")
    if fmt not in ("mp4", "gif"):
        raise ValueError(f"Unsupported format {fmt!r}; expected 'mp4' or 'gif'")

    out_p = Path(out_dir)
    d_cont = out_p / "continental"
    d_swath = out_p / "swaths"
    d_zoom = out_p / "zooms"
    d_met = out_p / "meteograms"
    for d in (d_cont, d_swath, d_zoom, d_met):
        d.mkdir(parents=True, exist_ok=True)
    ne_dir = Path(ne_cache_dir) if ne_cache_dir is not None else (Path(__file__).resolve().parent / ".ne50m_cache")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"]})

    n_workers = max(1, workers if workers is not None else min(8, os.cpu_count() or 1))
    counts = {"mp4s": 0, "gifs": 0, "pngs": 0}

    with Dataset(str(forecast_nc), "r") as nc:
        times_s = np.asarray(nc.variables["time_s"][:], dtype=np.float64)
        hours = times_s / 3600.0
        nt = len(times_s)
        subhourly = has_subhourly_cadence(times_s)
        span_h = int(round(hours[-1]))
        init_dt = _parse_init_utc(nc)

        frame_step = max(1, int(gif_step))
        eff_times = times_s[::frame_step]
        if fps is not None:
            eff_fps = max(0.5, float(fps))
        elif duration_ms is not None:
            eff_fps = 1000.0 / max(1.0, float(duration_ms))
        else:
            eff_fps = infer_default_fps(eff_times, hourly_fps=3.5, half_hourly_fps=6.0, quarter_hourly_fps=10.0)
        eff_dur_ms = int(duration_ms) if (duration_ms is not None and fps is None) else max(20, int(round(1000.0 / eff_fps)))

        lat_full = np.asarray(nc.variables["lat"][:], dtype=np.float32)
        lon_full = np.asarray(nc.variables["lon"][:], dtype=np.float32)
        ht_full  = np.asarray(nc.variables["h_topo"][:], dtype=np.float32) if "h_topo" in nc.variables else np.zeros_like(lat_full)
        lm_full  = np.asarray(nc.variables["land_mask"][:], dtype=np.float32) if "land_mask" in nc.variables else np.ones_like(lat_full)
        sst_full = _clean(nc.variables["sst"][:]) if "sst" in nc.variables else None

        ny, nx = lat_full.shape
        dx, dy = float(getattr(nc, "dx", 2000.0)), float(getattr(nc, "dy", 2000.0))
        proj = LambertConformalProjection(
            float(getattr(nc, "ref_lat", 46.0)), float(getattr(nc, "ref_lon", -97.0)),
            float(getattr(nc, "truelat1", 35.0)), float(getattr(nc, "truelat2", 57.0)),
        )
        # Precompute Earth -> LCC grid wind rotation cosines/sines (mirror of map_projection.hpp)
        _dlon_full = ((np.deg2rad(lon_full.astype(np.float64)) - proj.lon0 + math.pi) % (2.0 * math.pi)) - math.pi
        _alpha_full = proj.cone_n * _dlon_full
        cos_a_full = np.cos(_alpha_full).astype(np.float32)
        sin_a_full = np.sin(_alpha_full).astype(np.float32)
        del _dlon_full, _alpha_full

        ht_c = _pool2d(ht_full, stride, "mean")
        ny_c, nx_c = ht_c.shape
        layers_c = build_projected_map_layers(proj, nx, ny, dx, dy, stride, ne_dir)
        layer_map: dict[str, Any] = {"continental": layers_c}

        v = nc.variables
        def _has(name: str) -> bool:
            return name in v

        # Static Domain Showcase (2 km Topography + SST/Lake Surface Temperature)
        if sst_full is not None:
            sst_c = _pool2d(np.where(lm_full < 0.5, sst_full - 273.15, np.nan), stride, "mean")
            _two_panel_pil(
                ("2 km Topography (h_topo)", ht_c, "topo", 0.0, 3500.0, "m", [0, 500, 1000, 1500, 2000, 2500, 3000, 3500], None),
                ("Sea & Lake Surface Temp (SST)", sst_c, "t2m", -2.0, 28.0, "\u00b0C", [0, 5, 10, 15, 20, 25], None),
                layers_c, "2 km \u00b7 Static Geography: Terrain & Sea/Lake Surface Temp", f"{nx}\u00d7{ny} Grid", dpi=dpi + 15,
            ).save(str(d_cont / "na_terrain_sst_static.png"))
            counts["pngs"] += 1

        # Precompute 4 High-Res Regional Zooms + shifted Natural Earth 50m layers
        reg_meta: dict[str, dict[str, Any]] = {}
        if not skip_regions:
            layers_by_s: dict[int, Any] = {}
            for rkey, (rtitle, (la0, lo0, la1, lo1), rstr) in _REGIONS.items():
                la_s = lat_full[::rstr, ::rstr]
                lo_s = lon_full[::rstr, ::rstr]
                box = (la_s >= la0) & (la_s <= la1) & (lo_s >= lo0) & (lo_s <= lo1)
                if not np.any(box):
                    continue
                jj, ii = np.where(box)
                j0, j1, i0, i1 = int(jj.min()), int(jj.max()) + 1, int(ii.min()), int(ii.max()) + 1
                if (j1 - j0) < 20 or (i1 - i0) < 20:
                    continue
                if rstr not in layers_by_s:
                    layers_by_s[rstr] = build_projected_map_layers(proj, nx, ny, dx, dy, rstr, ne_dir)
                r_layers = _crop_layers(layers_by_s[rstr], i0, j0)
                layer_map[rkey] = r_layers
                r_ht = _ds_slice(ht_full, rstr, "mean", j0, j1, i0, i1)
                r_ny, r_nx = r_ht.shape
                r_dir = d_zoom / rkey
                (r_dir / "swaths").mkdir(parents=True, exist_ok=True)
                reg_meta[rkey] = {
                    "title": rtitle, "stride": rstr, "j0": j0, "j1": j1, "i0": i0, "i1": i1,
                    "ht": r_ht, "dir": r_dir,
                    "sw_dbz": np.full((r_ny, r_nx), -10.0, dtype=np.float32),
                    "sw_w10": np.zeros((r_ny, r_nx), dtype=np.float32),
                    "sw_t2_min": np.full((r_ny, r_nx), 999.0, dtype=np.float32),
                    "sw_t2_max": np.full((r_ny, r_nx), -999.0, dtype=np.float32),
                }

        # Precompute land-aware city cells for 72 h meteograms
        city_cells: dict[str, tuple[int, int]] = {}
        city_data: dict[str, dict[str, np.ndarray]] = {}
        for cname, clat, clon in _CITIES:
            pos = _find_land_cell(proj, clat, clon, lm_full, nx, ny, dx, dy)
            if pos is not None:
                city_cells[cname] = pos
                city_data[cname] = {
                    k: np.full(nt, np.nan, dtype=np.float32)
                    for k in ("t2m_c", "td2m_c", "wc_c", "wind10m", "gust10m", "dbz", "precip", "snow_cm", "jet500", "shear06", "pblh")
                }

        # Streaming continental swath accumulators (tiny 800x640 float32 arrays)
        sw_c = {
            "dbz": np.full((ny_c, nx_c), -10.0, dtype=np.float32),
            "w10": np.zeros((ny_c, nx_c), dtype=np.float32),
            "t2_min": np.full((ny_c, nx_c), 999.0, dtype=np.float32),
            "t2_max": np.full((ny_c, nx_c), -999.0, dtype=np.float32),
            "wc_min": np.full((ny_c, nx_c), 999.0, dtype=np.float32),
            "cape": np.zeros((ny_c, nx_c), dtype=np.float32),
            "srh3": np.zeros((ny_c, nx_c), dtype=np.float32),
            "stp": np.zeros((ny_c, nx_c), dtype=np.float32),
            "pblh": np.zeros((ny_c, nx_c), dtype=np.float32),
            "hfx": np.full((ny_c, nx_c), -999.0, dtype=np.float32),
        }
        mslp_hist: dict[int, np.ndarray] = {}
        frame_blobs: dict[tuple[str, str], list[bytes]] = {}

        def _tlabel(ti: int) -> str:
            return format_valid_lead(float(times_s[ti]), init_dt, subhourly=subhourly)

        _init_worker(layer_map)
        main_mod = sys.modules.get("__main__")
        can_spawn = bool(main_mod is not None and getattr(main_mod, "__file__", None) and Path(str(main_mod.__file__)).exists())
        pool = ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(layer_map,)) if (n_workers > 1 and can_spawn) else None
        log_every = max(6, nt // 16)
        try:
            for ti in range(nt):
                ts = float(times_s[ti])
                t_min = int(round(ts / 60.0))
                key_h = is_key_lead_hour(ts, key_hours)
                is_key = (key_h is not None) or (ti == nt - 1)
                ftag = f"f{key_h:03d}" if key_h is not None else format_lead_tag(ts)
                do_render = is_key or (ti % frame_step == 0)
                tlbl = _tlabel(ti)

                # Stream exactly 1 timestep from NetCDF
                dbz_f   = _clean(v["dbz_comp_mean"][ti])
                dbz1k_f = _clean(v["dbz_1km_mean"][ti]) if _has("dbz_1km_mean") else None
                ptype_f = _clean(v["ptype_mode"][ti]) if _has("ptype_mode") else None
                t2k_f   = _clean(v["t2m_mean"][ti])
                q2_f    = _clean(v["q2m_mean"][ti]) if _has("q2m_mean") else None
                w10_f   = _clean(v["wind10m_mean"][ti])
                u10_e   = _clean(v["u10m_mean"][ti]) if _has("u10m_mean") else None
                v10_e   = _clean(v["v10m_mean"][ti]) if _has("v10m_mean") else None
                if u10_e is not None and v10_e is not None:
                    u10_f = (u10_e * cos_a_full - v10_e * sin_a_full).astype(np.float32)
                    v10_f = (u10_e * sin_a_full + v10_e * cos_a_full).astype(np.float32)
                else:
                    u10_f, v10_f = u10_e, v10_e
                g10_f   = _clean(v["gust_10m_mean"][ti]) if _has("gust_10m_mean") else None
                u5_e    = _clean(v["u500_mean"][ti]) if _has("u500_mean") else None
                v5_e    = _clean(v["v500_mean"][ti]) if _has("v500_mean") else None
                if u5_e is not None and v5_e is not None:
                    u5_f = (u5_e * cos_a_full - v5_e * sin_a_full).astype(np.float32)
                    v5_f = (u5_e * sin_a_full + v5_e * cos_a_full).astype(np.float32)
                else:
                    u5_f, v5_f = u5_e, v5_e
                shr_f   = _clean(v["shear_0_6_mean"][ti]) if _has("shear_0_6_mean") else None
                cap_f   = _clean(v["cape_mean"][ti]) if _has("cape_mean") else None
                cin_f   = _clean(v["sbcin_mean"][ti]) if _has("sbcin_mean") else None
                srh3_f  = _clean(v["srh_0_3_mean"][ti]) if _has("srh_0_3_mean") else None
                stp_f   = _clean(v["stp_mean"][ti]) if _has("stp_mean") else None
                lcl_f   = _clean(v["lcl_m_mean"][ti]) if _has("lcl_m_mean") else None
                pblh_f  = _clean(v["pblh_mean"][ti]) if _has("pblh_mean") else None
                hfx_f   = _clean(v["hfx_mean"][ti]) if _has("hfx_mean") else None
                lhfx_f  = _clean(v["lhfx_mean"][ti]) if _has("lhfx_mean") else None
                pw_f    = _clean(v["pwat_mm_mean"][ti]) if _has("pwat_mm_mean") else None
                pr_f    = _clean(v["precip_total_mean"][ti]) if _has("precip_total_mean") else None
                sn_f    = _clean(v["snow_accum_cm_mean"][ti]) if _has("snow_accum_cm_mean") else None
                fz_f    = _clean(v["fzra_accum_mm_mean"][ti]) if _has("fzra_accum_mm_mean") else None
                slr_f   = _clean(v["slr_mean"][ti]) if _has("slr_mean") else None
                swe_f   = _clean(v["snow_swe_mean"][ti]) if _has("snow_swe_mean") else None
                uh25_f  = _clean(v["uh_2_5_mean"][ti]) if _has("uh_2_5_mean") else None
                ltng_f  = _clean(v["lightning_rate_mean"][ti]) if _has("lightning_rate_mean") else None
                ms_f    = _clean(v["mslp_mean"][ti]) if _has("mslp_mean") else None

                # Record native-2 km city meteogram points on EVERY hour
                for cname, (jc, ic) in city_cells.items():
                    cd = city_data[cname]
                    tc = float(t2k_f[jc, ic]) - 273.15
                    wc_v = float(w10_f[jc, ic])
                    cd["t2m_c"][ti] = tc
                    cd["wind10m"][ti] = wc_v
                    cd["wc_c"][ti] = float(_wind_chill_c(np.array([tc]), np.array([wc_v]))[0])
                    cd["dbz"][ti] = float(dbz_f[jc, ic])
                    if q2_f is not None:
                        cd["td2m_c"][ti] = float(q2m_to_dewpoint_c(np.array([q2_f[jc, ic]]), np.array([t2k_f[jc, ic]]), np.array([ht_full[jc, ic]]))[0])
                    if g10_f is not None:
                        cd["gust10m"][ti] = float(g10_f[jc, ic])
                    if pr_f is not None:
                        cd["precip"][ti] = float(pr_f[jc, ic])
                    if sn_f is not None:
                        cd["snow_cm"][ti] = float(sn_f[jc, ic])
                    if u5_f is not None and v5_f is not None:
                        cd["jet500"][ti] = float(np.hypot(u5_f[jc, ic], v5_f[jc, ic]))
                    if shr_f is not None:
                        cd["shear06"][ti] = float(shr_f[jc, ic])
                    if pblh_f is not None:
                        cd["pblh"][ti] = float(pblh_f[jc, ic])

                # Downsample continental grid & update streaming swaths
                dbz_c  = _pool2d(dbz_f, stride, "max")
                t2k_c  = _pool2d(t2k_f, stride, "mean")
                t2c_c  = t2k_c - 273.15
                w10_c  = _pool2d(w10_f, stride, "mean")
                g10_c  = _pool2d(g10_f, stride, "max") if g10_f is not None else None
                wc_c   = _wind_chill_c(t2c_c, w10_c)
                q2_c   = _pool2d(q2_f, stride, "mean") if q2_f is not None else None
                tdc_c  = q2m_to_dewpoint_c(q2_c, t2k_c, ht_c) if q2_c is not None else None
                rh_c   = _rh_percent(t2c_c, tdc_c) if tdc_c is not None else None
                te_c   = _theta_e_k(t2k_c, q2_c, ht_c) if q2_c is not None else None
                u10_c  = _pool2d(u10_f, stride, "mean") if u10_f is not None else None
                v10_c  = _pool2d(v10_f, stride, "mean") if v10_f is not None else None
                uv10_c = (u10_c, v10_c) if (u10_c is not None and v10_c is not None) else None
                conv_c = _wind_convergence_1e4(u10_c, v10_c, dx * stride, dy * stride) if uv10_c is not None else None
                mcv_c  = _moisture_convergence_gkg_hr(q2_c, u10_c, v10_c, dx * stride, dy * stride) if (q2_c is not None and uv10_c is not None) else None
                u5_c   = _pool2d(u5_f, stride, "mean") if u5_f is not None else None
                v5_c   = _pool2d(v5_f, stride, "mean") if v5_f is not None else None
                uv5_c  = (u5_c, v5_c) if (u5_c is not None and v5_c is not None) else None
                j5_c   = np.hypot(u5_c, v5_c) if uv5_c is not None else None
                cap_c  = _pool2d(cap_f, stride, "max") if cap_f is not None else None
                srh3_c = _pool2d(srh3_f, stride, "max") if srh3_f is not None else None
                stp_c  = _pool2d(stp_f, stride, "max") if stp_f is not None else None
                pblh_c = _pool2d(pblh_f, stride, "mean") if pblh_f is not None else None
                hfx_c  = _pool2d(hfx_f, stride, "mean") if hfx_f is not None else None
                ms_c   = None
                if ms_f is not None:
                    ms_c = _pool2d(ms_f, stride, "mean")
                    if float(np.nanmedian(ms_c)) > 2000.0:
                        ms_c = ms_c * 0.01
                    mslp_hist[t_min] = ms_c
                    for old_m in [k for k in mslp_hist if k < t_min - 240]:
                        del mslp_hist[old_m]

                sw_c["dbz"]    = np.fmax(sw_c["dbz"], dbz_c)
                sw_c["w10"]    = np.fmax(sw_c["w10"], g10_c if g10_c is not None else w10_c)
                sw_c["t2_min"] = np.fmin(sw_c["t2_min"], t2c_c)
                sw_c["t2_max"] = np.fmax(sw_c["t2_max"], t2c_c)
                sw_c["wc_min"] = np.fmin(sw_c["wc_min"], wc_c)
                if cap_c is not None:
                    sw_c["cape"] = np.fmax(sw_c["cape"], cap_c)
                if srh3_c is not None:
                    sw_c["srh3"] = np.fmax(sw_c["srh3"], srh3_c)
                if stp_c is not None:
                    sw_c["stp"] = np.fmax(sw_c["stp"], stp_c)
                if pblh_c is not None:
                    sw_c["pblh"] = np.fmax(sw_c["pblh"], pblh_c)
                if hfx_c is not None:
                    sw_c["hfx"] = np.fmax(sw_c["hfx"], hfx_c)

                # Always update regional swaths (even if gif_step > 1)
                for rkey, rm in reg_meta.items():
                    rs, j0, j1, i0, i1 = rm["stride"], rm["j0"], rm["j1"], rm["i0"], rm["i1"]
                    r_dbz = _ds_slice(dbz_f, rs, "max", j0, j1, i0, i1)
                    r_t2c = _ds_slice(t2k_f, rs, "mean", j0, j1, i0, i1) - 273.15
                    r_w10 = _ds_slice(g10_f if g10_f is not None else w10_f, rs, "max" if g10_f is not None else "mean", j0, j1, i0, i1)
                    rm["sw_dbz"] = np.fmax(rm["sw_dbz"], r_dbz)
                    rm["sw_w10"] = np.fmax(rm["sw_w10"], r_w10)
                    rm["sw_t2_min"] = np.fmin(rm["sw_t2_min"], r_t2c)
                    rm["sw_t2_max"] = np.fmax(rm["sw_t2_max"], r_t2c)

                if not do_render:
                    continue

                tasks: list[dict[str, Any]] = []
                def _q_single(group: str, vkey: str, lkey: str, png_dir: Path, prefix: str, data: np.ndarray, title: str, cmap: str, vmin: float, vmax: float, units: str, ticks: list[float], **kw: Any) -> None:
                    t = {
                        "kind": "single", "group": group, "var_key": vkey, "layer_key": lkey,
                        "data": data, "title": title, "right_txt": tlbl,
                        "cmap": cmap, "vmin": vmin, "vmax": vmax, "units": units, "ticks": ticks,
                        "dpi": dpi, "fmt": fmt,
                        "png_out": str(png_dir / f"{prefix}_{vkey}_{ftag}.png") if is_key else None,
                    }
                    t.update(kw)
                    tasks.append(t)

                # ── Continental Suite ──
                t2c_c_sm = _smooth_contour(t2c_c, sigma=2.0)
                _q_single("continental", "dbz", "continental", d_cont, "na", dbz_c, "2 km \u00b7 Composite Reflectivity & 0\u00b0C", "dbz", 0.0, 75.0, "dBZ", [0, 10, 20, 30, 40, 50, 60, 70], alpha_ramp=(6.0, 16.0, 0.0), contour_data=t2c_c_sm, contour_levels=[0.0])
                if dbz1k_f is not None:
                    _q_single("continental", "dbz_1km", "continental", d_cont, "na", _pool2d(dbz1k_f, stride, "max"), "2 km \u00b7 1 km AGL Reflectivity & 0\u00b0C", "dbz", 0.0, 75.0, "dBZ", [0, 10, 20, 30, 40, 50, 60, 70], alpha_ramp=(6.0, 16.0, 0.0), contour_data=t2c_c_sm, contour_levels=[0.0])
                if ptype_f is not None:
                    pt_c = ptype_f[::stride, ::stride][:ny_c, :nx_c]
                    _q_single("continental", "ptype", "continental", d_cont, "na", pt_c, "2 km \u00b7 Precipitation Type Radar & 0\u00b0C", "dbz", 0.0, 4.0, "", [0, 4], ptype_dbz=dbz_c, contour_data=t2c_c_sm, contour_levels=[0.0])
                _q_single("continental", "t2m", "continental", d_cont, "na", t2c_c, "2 km \u00b7 2 m Temperature & 0\u00b0C", "t2m", -35.0, 30.0, "\u00b0C", [-30, -20, -10, 0, 10, 20, 30], contour_data=t2c_c_sm, contour_levels=[0.0])
                if tdc_c is not None:
                    _q_single("continental", "td2m", "continental", d_cont, "na", tdc_c, "2 km \u00b7 2 m Dewpoint Temperature", "td2m", -35.0, 25.0, "\u00b0C", [-30, -20, -10, 0, 10, 20])
                if rh_c is not None:
                    _q_single("continental", "rh2m", "continental", d_cont, "na", rh_c, "2 km \u00b7 2 m Relative Humidity", "rh", 0.0, 100.0, "%", [0, 20, 40, 60, 80, 100])
                if te_c is not None:
                    _q_single("continental", "theta_e", "continental", d_cont, "na", te_c, "2 km \u00b7 2 m Equivalent Potential Temp (\u03b8e)", "thetae", 245.0, 345.0, "K", [250, 270, 290, 310, 330])
                _q_single("continental", "windchill", "continental", d_cont, "na", wc_c, "2 km \u00b7 2 m Wind Chill / Apparent Temp", "t2m", -45.0, 25.0, "\u00b0C", [-40, -30, -20, -10, 0, 10, 20], contour_data=wc_c, contour_levels=[-25.0, 0.0])
                _q_single("continental", "wind10m", "continental", d_cont, "na", w10_c, "2 km \u00b7 10 m Wind Speed & Vectors" + (" + MSLP" if ms_c is not None else ""), "wind", 0.0, 30.0, "m/s", [0, 5, 10, 15, 20, 25, 30], alpha_ramp=(2.0, 8.0, 0.12), quiver_uv=uv10_c, mslp_hpa=ms_c)
                if g10_c is not None:
                    _q_single("continental", "gust10m", "continental", d_cont, "na", g10_c, "2 km \u00b7 10 m Surface Wind Gust", "wind", 0.0, 36.0, "m/s", [0, 6, 12, 18, 24, 30, 36], alpha_ramp=(4.0, 10.0, 0.10))
                if conv_c is not None:
                    _q_single("continental", "conv10m", "continental", d_cont, "na", conv_c, "2 km \u00b7 10 m Wind Convergence (-\u2207\u00b7v)", "conv", -5.0, 5.0, "10\u207b\u2074 s\u207b\u00b9", [-5, -2.5, 0, 2.5, 5])
                if mcv_c is not None:
                    _q_single("continental", "mconv10m", "continental", d_cont, "na", mcv_c, "2 km \u00b7 10 m Moisture Convergence (-\u2207\u00b7qv)", "conv", -6.0, 6.0, "g kg\u207b\u00b9 h\u207b\u00b9", [-6, -3, 0, 3, 6])
                if j5_c is not None:
                    _q_single("continental", "jet500", "continental", d_cont, "na", j5_c, "2 km \u00b7 500 hPa Jet Stream & Vectors", "jet", 10.0, 70.0, "m/s", [10, 20, 30, 40, 50, 60, 70], quiver_uv=uv5_c)
                if shr_f is not None:
                    shr_c = _pool2d(shr_f, stride, "mean")
                    _q_single("continental", "shear06", "continental", d_cont, "na", shr_c, "2 km \u00b7 0\u20136 km Bulk Shear & CAPE", "jet", 0.0, 45.0, "m/s", [0, 10, 20, 30, 40], contour_data=cap_c, contour_levels=[250.0, 1000.0] if cap_c is not None else None, contour_color="#B91C1C", contour_ls="-")
                if cap_c is not None:
                    cin_c = _pool2d(cin_f, stride, "min") if cin_f is not None else None
                    _q_single("continental", "cape_cin", "continental", d_cont, "na", cap_c, "2 km \u00b7 Surface-Based CAPE & CIN", "cape", 0.0, 3000.0, "J/kg", [0, 500, 1000, 1500, 2000, 2500, 3000], alpha_ramp=(50.0, 250.0, 0.0), contour_data=cin_c, contour_levels=[-150.0, -50.0] if cin_c is not None else None, contour_color="#334155")
                if srh3_c is not None:
                    _q_single("continental", "srh_stp", "continental", d_cont, "na", srh3_c, "2 km \u00b7 0\u20133 km Storm-Relative Helicity & STP", "srh", 0.0, 500.0, "m\u00b2/s\u00b2", [0, 100, 200, 300, 400, 500], alpha_ramp=(40.0, 120.0, 0.0), contour_data=stp_c, contour_levels=[1.0, 3.0] if stp_c is not None else None, contour_color="#701A75", contour_ls="-")
                if lcl_f is not None:
                    _q_single("continental", "lcl", "continental", d_cont, "na", _pool2d(lcl_f, stride, "mean"), "2 km \u00b7 Lifting Condensation Level (LCL)", "pblh", 0.0, 3000.0, "m AGL", [0, 500, 1000, 1500, 2000, 2500, 3000])
                if pblh_c is not None:
                    _q_single("continental", "pblh", "continental", d_cont, "na", pblh_c, "2 km \u00b7 Planetary Boundary Layer Height", "pblh", 0.0, 2500.0, "m", [0, 500, 1000, 1500, 2000, 2500])
                if hfx_c is not None and lhfx_f is not None:
                    lhfx_c = _pool2d(lhfx_f, stride, "mean")
                    tasks.append({
                        "kind": "two", "group": "continental", "var_key": "sfc_flux", "layer_key": "continental",
                        "left":  ("Sensible Heat Flux (HFX)", hfx_c, "hfx", -150.0, 350.0, "W/m\u00b2", [-150, -50, 0, 100, 200, 350], None),
                        "right": ("Latent Heat Flux (LHFX)", lhfx_c, "lhfx", 0.0, 400.0, "W/m\u00b2", [0, 80, 160, 240, 320, 400], None),
                        "title": "2 km \u00b7 Surface Sensible & Latent Heat Flux", "right_txt": tlbl, "dpi": dpi, "fmt": fmt,
                        "png_out": str(d_cont / f"na_sfc_flux_{ftag}.png") if is_key else None,
                    })
                if pw_f is not None:
                    _q_single("continental", "pwat", "continental", d_cont, "na", _pool2d(pw_f, stride, "mean"), "2 km \u00b7 Total Precipitable Water (PWAT)", "pwat", 0.0, 55.0, "mm", [0, 10, 20, 30, 40, 50])
                if pr_f is not None:
                    _q_single("continental", "precip", "continental", d_cont, "na", _pool2d(pr_f, stride, "max"), "2 km \u00b7 Accumulated Total Precipitation", "qpf", 0.0, 100.0, "mm", [0, 5, 15, 30, 50, 75, 100], alpha_ramp=(0.25, 1.5, 0.0))
                if sn_f is not None:
                    fz_c = _pool2d(fz_f, stride, "max") if fz_f is not None else None
                    _q_single("continental", "snow", "continental", d_cont, "na", _pool2d(sn_f, stride, "max"), "2 km \u00b7 Accumulated Snowfall & Freezing Rain", "snow", 0.0, 60.0, "cm", [0, 5, 10, 20, 35, 50], alpha_ramp=(0.5, 2.5, 0.0), contour_data=fz_c, contour_levels=[2.0, 6.0] if fz_c is not None else None, contour_color="#9333EA", contour_ls="-")
                if slr_f is not None:
                    slr_c = np.where(t2c_c <= 2.5, _pool2d(slr_f, stride, "mean"), np.nan)
                    _q_single("continental", "slr", "continental", d_cont, "na", slr_c, "2 km \u00b7 Snow-to-Liquid Ratio (T2m \u2264 2.5\u00b0C)", "slr", 4.0, 26.0, ":1", [5, 10, 15, 20, 25])
                if swe_f is not None:
                    _q_single("continental", "snow_swe", "continental", d_cont, "na", _pool2d(swe_f, stride, "mean"), "2 km \u00b7 Snowpack Water Equivalent (SWE)", "snow", 0.0, 200.0, "mm", [0, 25, 50, 100, 150, 200], alpha_ramp=(1.0, 5.0, 0.0))
                if uh25_f is not None:
                    uh_c = _pool2d(uh25_f, stride, "max")
                    lt_c = _pool2d(ltng_f, stride, "max") if ltng_f is not None else None
                    _q_single("continental", "uh_ltng", "continental", d_cont, "na", uh_c, "2 km \u00b7 2\u20135 km Updraft Helicity & Lightning", "wup", 0.0, 150.0, "m\u00b2/s\u00b2", [0, 25, 50, 75, 100, 150], alpha_ramp=(10.0, 25.0, 0.0), contour_data=lt_c, contour_levels=[0.1, 1.0] if lt_c is not None else None, contour_color="#2563EB", contour_ls="-")
                if ms_c is not None and (t_min - 180) in mslp_hist:
                    _q_single("continental", "dmslp3h", "continental", d_cont, "na", ms_c - mslp_hist[t_min - 180], "2 km \u00b7 3-Hour MSLP Tendency (\u0394MSLP)", "dmslp", -10.0, 10.0, "hPa/3h", [-10, -6, -3, 0, 3, 6, 10])

                # Continental Synced 2x2 4-Panel
                p2_cont = {"title": "500 hPa Jet Stream", "data": j5_c, "cmap": "jet", "vmin": 10.0, "vmax": 70.0, "units": "m/s", "ticks": [10, 25, 40, 55, 70], "quiver_uv": uv5_c} if j5_c is not None else {
                    "title": "2 m Equiv. Potential Temp (\u03b8e)", "data": te_c if te_c is not None else t2c_c, "cmap": "thetae", "vmin": 245.0, "vmax": 345.0, "units": "K", "ticks": [250, 280, 310, 340],
                }
                tasks.append({
                    "kind": "four", "group": "continental", "var_key": "4panel", "layer_key": "continental",
                    "title": "2 km \u00b7 Continental Synoptic Overview (4-Panel)", "right_txt": tlbl, "dpi": max(85, dpi - 8), "fmt": fmt,
                    "png_out": str(d_cont / f"na_4panel_{ftag}.png") if is_key else None,
                    "panels": (
                        {"title": "Composite Reflectivity + 0\u00b0C", "data": dbz_c, "cmap": "dbz", "vmin": 0.0, "vmax": 75.0, "units": "dBZ", "ticks": [0, 20, 40, 60], "alpha_ramp": (6.0, 16.0, 0.0), "contour": t2c_c_sm, "contour_levels": [0.0]},
                        p2_cont,
                        {"title": "2 m Temperature + 0\u00b0C", "data": t2c_c, "cmap": "t2m", "vmin": -35.0, "vmax": 30.0, "units": "\u00b0C", "ticks": [-30, -15, 0, 15, 30], "contour": t2c_c_sm, "contour_levels": [0.0]},
                        {"title": "10 m Wind Speed & Vectors", "data": w10_c, "cmap": "wind", "vmin": 0.0, "vmax": 30.0, "units": "m/s", "ticks": [0, 10, 20, 30], "alpha_ramp": (2.0, 8.0, 0.12), "quiver_uv": uv10_c, "mslp": ms_c},
                    ),
                })

                # ── 4 Full Multi-Variable High-Res 2 km Regional Zoom Galleries ──
                for rkey, rm in reg_meta.items():
                    rs, j0, j1, i0, i1 = rm["stride"], rm["j0"], rm["j1"], rm["i0"], rm["i1"]
                    rt, rdir, rht = rm["title"], rm["dir"], rm["ht"]
                    r_dbz  = _ds_slice(dbz_f, rs, "max", j0, j1, i0, i1)
                    r_t2k  = _ds_slice(t2k_f, rs, "mean", j0, j1, i0, i1)
                    r_t2c  = r_t2k - 273.15
                    r_w10  = _ds_slice(w10_f, rs, "mean", j0, j1, i0, i1)
                    r_u10  = _ds_slice(u10_f, rs, "mean", j0, j1, i0, i1)
                    r_v10  = _ds_slice(v10_f, rs, "mean", j0, j1, i0, i1)
                    r_uv10 = (r_u10, r_v10) if (r_u10 is not None and r_v10 is not None) else None
                    r_g10  = _ds_slice(g10_f, rs, "max", j0, j1, i0, i1)
                    r_q2   = _ds_slice(q2_f, rs, "mean", j0, j1, i0, i1)
                    r_tdc  = q2m_to_dewpoint_c(r_q2, r_t2k, rht) if r_q2 is not None else None
                    r_rh   = _rh_percent(r_t2c, r_tdc) if r_tdc is not None else None
                    r_te   = _theta_e_k(r_t2k, r_q2, rht) if r_q2 is not None else None
                    r_wc   = _wind_chill_c(r_t2c, r_w10)
                    r_conv = _wind_convergence_1e4(r_u10, r_v10, dx * rs, dy * rs) if r_uv10 is not None else None
                    r_ms   = _ds_slice(ms_f, rs, "mean", j0, j1, i0, i1)
                    if r_ms is not None and float(np.nanmedian(r_ms)) > 2000.0:
                        r_ms = r_ms * 0.01
                    r_shr  = _ds_slice(shr_f, rs, "mean", j0, j1, i0, i1)
                    r_cap  = _ds_slice(cap_f, rs, "max", j0, j1, i0, i1)
                    r_pw   = _ds_slice(pw_f, rs, "mean", j0, j1, i0, i1)
                    r_pr   = _ds_slice(pr_f, rs, "max", j0, j1, i0, i1)
                    r_sn   = _ds_slice(sn_f, rs, "max", j0, j1, i0, i1)
                    r_fz   = _ds_slice(fz_f, rs, "max", j0, j1, i0, i1)
                    r_hfx  = _ds_slice(hfx_f, rs, "mean", j0, j1, i0, i1)
                    r_pblh = _ds_slice(pblh_f, rs, "mean", j0, j1, i0, i1)
                    r_pt   = ptype_f[::rs, ::rs][j0:j1, i0:i1] if ptype_f is not None else None
                    r_t2c_sm = _smooth_contour(r_t2c, sigma=2.0)
                    topo_lvls = [500.0, 1500.0, 2500.0] if float(np.nanmax(rht)) >= 600.0 else None

                    # Synced 2x2 Regional 4-Panel
                    p4_reg = {"title": "2 m Equiv. Potential Temp (\u03b8e)", "data": r_te, "cmap": "thetae", "vmin": 245.0, "vmax": 340.0, "units": "K", "ticks": [250, 275, 300, 325]} if r_te is not None else {
                        "title": "0\u20136 km Bulk Shear", "data": r_shr if r_shr is not None else r_w10, "cmap": "jet", "vmin": 0.0, "vmax": 45.0, "units": "m/s", "ticks": [0, 15, 30, 45],
                    }
                    tasks.append({
                        "kind": "four", "group": rkey, "var_key": "4panel", "layer_key": rkey,
                        "title": f"2 km Zoom \u00b7 {rt} (4-Panel)", "right_txt": tlbl, "dpi": max(85, dpi - 8), "fmt": fmt,
                        "png_out": str(rdir / f"{rkey}_4panel_{ftag}.png") if is_key else None,
                        "panels": (
                            {"title": "Reflectivity + 0\u00b0C", "data": r_dbz, "cmap": "dbz", "vmin": 0.0, "vmax": 75.0, "units": "dBZ", "ticks": [0, 20, 40, 60], "alpha_ramp": (6.0, 16.0, 0.0), "contour": r_t2c_sm, "contour_levels": [0.0]},
                            {"title": "10 m Wind & Vectors", "data": r_w10, "cmap": "wind", "vmin": 0.0, "vmax": 30.0, "units": "m/s", "ticks": [0, 10, 20, 30], "alpha_ramp": (2.0, 8.0, 0.12), "quiver_uv": r_uv10, "mslp": r_ms},
                            {"title": "2 m Temp + 0\u00b0C & Terrain", "data": r_t2c, "cmap": "t2m", "vmin": -35.0, "vmax": 30.0, "units": "\u00b0C", "ticks": [-30, -15, 0, 15, 30], "contour": r_t2c_sm, "contour_levels": [0.0], "contour2": rht, "contour2_levels": topo_lvls},
                            p4_reg,
                        ),
                    })

                    # Dedicated Multi-Variable Regional Zooms
                    _q_single(rkey, "dbz", rkey, rdir, rkey, r_dbz, f"2 km \u00b7 {rt} \u00b7 Reflectivity & 0\u00b0C", "dbz", 0.0, 75.0, "dBZ", [0, 10, 20, 30, 40, 50, 60, 70], alpha_ramp=(6.0, 16.0, 0.0), contour_data=r_t2c_sm, contour_levels=[0.0])
                    if r_pt is not None:
                        _q_single(rkey, "ptype", rkey, rdir, rkey, r_pt, f"2 km \u00b7 {rt} \u00b7 Precip Type Radar & 0\u00b0C", "dbz", 0.0, 4.0, "", [0, 4], ptype_dbz=r_dbz, contour_data=r_t2c_sm, contour_levels=[0.0])
                    _q_single(rkey, "wind10m", rkey, rdir, rkey, r_w10, f"2 km \u00b7 {rt} \u00b7 10 m Wind & Vectors", "wind", 0.0, 30.0, "m/s", [0, 5, 10, 15, 20, 25, 30], alpha_ramp=(2.0, 8.0, 0.12), quiver_uv=r_uv10, mslp_hpa=r_ms)
                    if r_g10 is not None:
                        _q_single(rkey, "gust10m", rkey, rdir, rkey, r_g10, f"2 km \u00b7 {rt} \u00b7 10 m Wind Gust", "wind", 0.0, 36.0, "m/s", [0, 6, 12, 18, 24, 30, 36], alpha_ramp=(4.0, 10.0, 0.10))
                    _q_single(rkey, "t2m", rkey, rdir, rkey, r_t2c, f"2 km \u00b7 {rt} \u00b7 2 m Temp & Terrain", "t2m", -35.0, 30.0, "\u00b0C", [-30, -20, -10, 0, 10, 20, 30], contour_data=r_t2c_sm, contour_levels=[0.0], contour2_data=rht, contour2_levels=topo_lvls)
                    if r_tdc is not None:
                        _q_single(rkey, "td2m", rkey, rdir, rkey, r_tdc, f"2 km \u00b7 {rt} \u00b7 2 m Dewpoint", "td2m", -35.0, 25.0, "\u00b0C", [-30, -20, -10, 0, 10, 20])
                    if r_rh is not None:
                        _q_single(rkey, "rh2m", rkey, rdir, rkey, r_rh, f"2 km \u00b7 {rt} \u00b7 2 m Relative Humidity", "rh", 0.0, 100.0, "%", [0, 20, 40, 60, 80, 100])
                    if r_te is not None:
                        _q_single(rkey, "theta_e", rkey, rdir, rkey, r_te, f"2 km \u00b7 {rt} \u00b7 2 m Equiv. Potential Temp (\u03b8e)", "thetae", 245.0, 345.0, "K", [250, 270, 290, 310, 330])
                    if r_conv is not None:
                        cmax = 10.0 if rs == 1 else 6.0
                        _q_single(rkey, "conv10m", rkey, rdir, rkey, r_conv, f"2 km \u00b7 {rt} \u00b7 10 m Wind Convergence (-\u2207\u00b7v)", "conv", -cmax, cmax, "10\u207b\u2074 s\u207b\u00b9", [-cmax, -cmax / 2, 0, cmax / 2, cmax])
                    _q_single(rkey, "windchill", rkey, rdir, rkey, r_wc, f"2 km \u00b7 {rt} \u00b7 2 m Wind Chill", "t2m", -45.0, 25.0, "\u00b0C", [-40, -30, -20, -10, 0, 10, 20], contour_data=r_wc, contour_levels=[-25.0, 0.0])
                    if r_shr is not None:
                        _q_single(rkey, "shear06", rkey, rdir, rkey, r_shr, f"2 km \u00b7 {rt} \u00b7 0\u20136 km Bulk Shear & CAPE", "jet", 0.0, 45.0, "m/s", [0, 10, 20, 30, 40], contour_data=r_cap, contour_levels=[250.0, 1000.0] if r_cap is not None else None, contour_color="#B91C1C", contour_ls="-")
                    if r_pw is not None:
                        _q_single(rkey, "pwat", rkey, rdir, rkey, r_pw, f"2 km \u00b7 {rt} \u00b7 Total Precipitable Water", "pwat", 0.0, 55.0, "mm", [0, 10, 20, 30, 40, 50])
                    if r_pr is not None:
                        _q_single(rkey, "precip", rkey, rdir, rkey, r_pr, f"2 km \u00b7 {rt} \u00b7 Accumulated Precipitation", "qpf", 0.0, 100.0, "mm", [0, 5, 15, 30, 50, 75, 100], alpha_ramp=(0.25, 1.5, 0.0))
                    if r_sn is not None:
                        _q_single(rkey, "snow", rkey, rdir, rkey, r_sn, f"2 km \u00b7 {rt} \u00b7 Accumulated Snowfall & FZRA", "snow", 0.0, 60.0, "cm", [0, 5, 10, 20, 35, 50], alpha_ramp=(0.5, 2.5, 0.0), contour_data=r_fz, contour_levels=[2.0, 6.0] if r_fz is not None else None, contour_color="#9333EA", contour_ls="-")
                    if r_hfx is not None:
                        _q_single(rkey, "hfx", rkey, rdir, rkey, r_hfx, f"2 km \u00b7 {rt} \u00b7 Surface Sensible Heat Flux", "hfx", -150.0, 350.0, "W/m\u00b2", [-150, -50, 0, 100, 200, 350])
                    if r_pblh is not None:
                        _q_single(rkey, "pblh", rkey, rdir, rkey, r_pblh, f"2 km \u00b7 {rt} \u00b7 Planetary Boundary Layer Height", "pblh", 0.0, 2500.0, "m", [0, 500, 1000, 1500, 2000, 2500])

                # Execute batch for this timestep (parallel across cores, bounded memory!)
                results = list(pool.map(_render_task, tasks)) if pool is not None else [_render_task(t) for t in tasks]
                for grp, vkey, blob in results:
                    frame_blobs.setdefault((grp, vkey), []).append(blob)
                if is_key:
                    counts["pngs"] += sum(1 for t in tasks if t.get("png_out"))
                if ti % log_every == 0 or ti == nt - 1:
                    lead_txt = format_lead_label(ts, include_minutes_always=subhourly)
                    print(f"[showcase] Rendered step {ti + 1}/{nt} ({lead_txt}, {len(tasks)} panels)", flush=True)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        # Encode all continental + regional MP4s (or legacy GIFs) and immediately free frame blobs
        for (grp, vkey), blobs in list(frame_blobs.items()):
            if len(blobs) >= 2:
                out_anim = (d_cont / f"na_{vkey}_{span_h}h.{fmt}") if grp == "continental" else (reg_meta[grp]["dir"] / f"{grp}_{vkey}_{span_h}h.{fmt}")
                if fmt == "mp4":
                    _save_mp4_from_blobs(blobs, out_anim, fps=eff_fps, crf=crf)
                    counts["mp4s"] += 1
                else:
                    _save_gif_from_blobs(blobs, out_anim, duration_ms=eff_dur_ms)
                    counts["gifs"] += 1
            del frame_blobs[(grp, vkey)]

        # ── Continental 72 h Peak Swath & Hazard Summary Gallery ──
        sw_lbl = f"0\u2013{span_h} h Peak Summary"
        sw_gust = _pool2d(_clean(v["swath_gust_10m_max"][-1]), stride, "max") if _has("swath_gust_10m_max") else sw_c["w10"]
        sw_dbz_end = _pool2d(_clean(v["dbz_comp_max"][-1]), stride, "max") if _has("dbz_comp_max") else sw_c["dbz"]
        sw_dbz_all = np.fmax(sw_c["dbz"], sw_dbz_end)

        _single_panel_pil(sw_gust, layers_c, f"2 km \u00b7 {span_h}-Hour Peak 10 m Wind / Gust Swath", sw_lbl, "wind", 0.0, 36.0, "m/s", [0, 6, 12, 18, 24, 30, 36], alpha_ramp=(4.0, 10.0, 0.10), dpi=dpi + 15).save(str(d_swath / f"swath_{span_h}h_max_gust10m.png"))
        _single_panel_pil(sw_dbz_all, layers_c, f"2 km \u00b7 {span_h}-Hour Max Composite Reflectivity Swath", sw_lbl, "dbz", 0.0, 75.0, "dBZ", [0, 10, 20, 30, 40, 50, 60, 70], alpha_ramp=(8.0, 18.0, 0.0), dpi=dpi + 15).save(str(d_swath / f"swath_{span_h}h_max_dbz.png"))
        _two_panel_pil(
            (f"{span_h} h Minimum 2 m Temp", sw_c["t2_min"], "t2m", -40.0, 25.0, "\u00b0C", [-40, -30, -20, -10, 0, 10, 20], None),
            (f"{span_h} h Maximum 2 m Temp", sw_c["t2_max"], "t2m", -35.0, 35.0, "\u00b0C", [-30, -20, -10, 0, 10, 20, 30], None),
            layers_c, f"2 km \u00b7 {span_h}-Hour Extreme 2 m Temperature", sw_lbl, dpi=dpi + 10,
        ).save(str(d_swath / f"swath_{span_h}h_t2m_minmax.png"))
        _single_panel_pil(sw_c["wc_min"], layers_c, f"2 km \u00b7 {span_h}-Hour Minimum Wind Chill", sw_lbl, "t2m", -50.0, 20.0, "\u00b0C", [-50, -40, -30, -20, -10, 0, 10, 20], contour_data=sw_c["wc_min"], contour_levels=[-30.0, -20.0], dpi=dpi + 15).save(str(d_swath / f"swath_{span_h}h_windchill_min.png"))
        counts["pngs"] += 4

        if _has("precip_total_mean") and _has("snow_accum_cm_mean"):
            pr_end = _pool2d(_clean(v["precip_total_mean"][-1]), stride, "max")
            sn_end = _pool2d(_clean(v["snow_accum_cm_mean"][-1]), stride, "max")
            _two_panel_pil(
                (f"{span_h} h Total Precipitation", pr_end, "qpf", 0.0, 100.0, "mm", [0, 5, 15, 30, 50, 75, 100], (0.25, 1.5, 0.0)),
                (f"{span_h} h Total Snowfall", sn_end, "snow", 0.0, 60.0, "cm", [0, 5, 10, 20, 35, 50], (0.5, 2.5, 0.0)),
                layers_c, f"2 km \u00b7 {span_h}-Hour Total Precipitation & Snowfall", sw_lbl, dpi=dpi + 10,
            ).save(str(d_swath / f"swath_{span_h}h_total_precip_snow.png"))
            counts["pngs"] += 1

        if _has("fzra_accum_mm_mean") and _has("snow_swe_mean"):
            fz_end = _pool2d(_clean(v["fzra_accum_mm_mean"][-1]), stride, "max")
            swe_end = _pool2d(_clean(v["snow_swe_mean"][-1]), stride, "mean")
            _two_panel_pil(
                (f"{span_h} h Freezing Rain Accum", fz_end, "fzra", 0.0, 25.0, "mm", [0, 2, 5, 10, 15, 25], (0.25, 1.0, 0.0)),
                ("End-of-Period Snowpack SWE", swe_end, "snow", 0.0, 200.0, "mm", [0, 25, 50, 100, 150, 200], (1.0, 5.0, 0.0)),
                layers_c, f"2 km \u00b7 {span_h}-Hour Freezing Rain & Snowpack SWE", sw_lbl, dpi=dpi + 10,
            ).save(str(d_swath / f"swath_{span_h}h_fzra_swe.png"))
            counts["pngs"] += 1

        if _has("swath_w_up_max") and _has("swath_w_dn_max"):
            wup = _pool2d(_clean(v["swath_w_up_max"][-1]), stride, "max")
            wdn = _pool2d(np.abs(_clean(v["swath_w_dn_max"][-1])), stride, "max")
            _two_panel_pil(
                (f"{span_h} h Peak Updraft Speed", wup, "wup", 0.0, 25.0, "m/s", [0, 5, 10, 15, 20, 25], (1.5, 4.0, 0.0)),
                (f"{span_h} h Peak Downdraft Magnitude", wdn, "wdn", 0.0, 20.0, "m/s", [0, 4, 8, 12, 16, 20], (1.0, 3.0, 0.0)),
                layers_c, f"2 km \u00b7 {span_h}-Hour Peak Convective Updraft & Downdraft", sw_lbl, dpi=dpi + 10,
            ).save(str(d_swath / f"swath_{span_h}h_updraft_downdraft.png"))
            counts["pngs"] += 1

        if _has("swath_uh_2_5_max") and _has("swath_uh_0_3_max"):
            uh25 = _pool2d(_clean(v["swath_uh_2_5_max"][-1]), stride, "max")
            uh03 = _pool2d(_clean(v["swath_uh_0_3_max"][-1]), stride, "max")
            _two_panel_pil(
                (f"{span_h} h Peak 2\u20135 km UH", uh25, "wup", 0.0, 150.0, "m\u00b2/s\u00b2", [0, 25, 50, 75, 100, 150], (10.0, 25.0, 0.0)),
                (f"{span_h} h Peak 0\u20133 km UH", uh03, "srh", 0.0, 100.0, "m\u00b2/s\u00b2", [0, 20, 40, 60, 80, 100], (8.0, 20.0, 0.0)),
                layers_c, f"2 km \u00b7 {span_h}-Hour Updraft Helicity Swaths (2\u20135 & 0\u20133 km)", sw_lbl, dpi=dpi + 10,
            ).save(str(d_swath / f"swath_{span_h}h_uh_helicity.png"))
            counts["pngs"] += 1

        if _has("swath_hail_mm_max") and _has("swath_lightning_max"):
            hl = _pool2d(_clean(v["swath_hail_mm_max"][-1]), stride, "max")
            lt = _pool2d(_clean(v["swath_lightning_max"][-1]), stride, "max")
            _two_panel_pil(
                (f"{span_h} h Peak Hail Diameter (max {float(np.nanmax(hl)):.1f} mm)", hl, "fzra", 0.0, 50.0, "mm", [0, 10, 20, 30, 40, 50], (2.0, 6.0, 0.0)),
                (f"{span_h} h Peak Lightning Rate (max {float(np.nanmax(lt)):.2f})", lt, "cape", 0.0, 5.0, "fl/km\u00b2/5m", [0, 1, 2, 3, 4, 5], (0.05, 0.25, 0.0)),
                layers_c, f"2 km \u00b7 {span_h}-Hour Peak Hail & Lightning Swaths", sw_lbl, dpi=dpi + 10,
            ).save(str(d_swath / f"swath_{span_h}h_hail_lightning.png"))
            counts["pngs"] += 1

        if _has("cape_mean") and _has("srh_0_3_mean"):
            _two_panel_pil(
                (f"{span_h} h Peak SB-CAPE", sw_c["cape"], "cape", 0.0, 3000.0, "J/kg", [0, 500, 1000, 1500, 2000, 3000], (50.0, 250.0, 0.0)),
                (f"{span_h} h Peak 0\u20133 km SRH", sw_c["srh3"], "srh", 0.0, 500.0, "m\u00b2/s\u00b2", [0, 100, 200, 300, 400, 500], (40.0, 120.0, 0.0)),
                layers_c, f"2 km \u00b7 {span_h}-Hour Severe Environment Envelope", sw_lbl, dpi=dpi + 10,
            ).save(str(d_swath / f"swath_{span_h}h_severe_env.png"))
            counts["pngs"] += 1

        if _has("pblh_mean") and _has("hfx_mean"):
            _two_panel_pil(
                (f"{span_h} h Peak PBL Height", sw_c["pblh"], "pblh", 0.0, 3000.0, "m", [0, 500, 1000, 1500, 2000, 2500, 3000], None),
                (f"{span_h} h Peak Sensible Heat Flux", sw_c["hfx"], "hfx", -50.0, 400.0, "W/m\u00b2", [-50, 0, 100, 200, 300, 400], None),
                layers_c, f"2 km \u00b7 {span_h}-Hour Boundary Layer & Surface Heat Flux Envelope", sw_lbl, dpi=dpi + 10,
            ).save(str(d_swath / f"swath_{span_h}h_pblh_flux.png"))
            counts["pngs"] += 1

        # Ensemble spread & probability summary (auto-enabled when n_ens > 1 / non-zero)
        if _has("t2m_spread") and _has("prob_dbz_40"):
            t2_spr = _pool2d(_clean(v["t2m_spread"][-1]), stride, "mean")
            p_spr  = _pool2d(_clean(v["precip_total_spread"][-1]), stride, "mean") if _has("precip_total_spread") else np.zeros_like(t2_spr)
            if float(np.nanmax(t2_spr)) > 1e-3 or float(np.nanmax(p_spr)) > 1e-3:
                _four_panel_pil(
                    (
                        {"title": "2 m Temp Ensemble Spread", "data": t2_spr, "cmap": "cape", "vmin": 0.0, "vmax": 4.0, "units": "K", "ticks": [0, 1, 2, 3, 4]},
                        {"title": "Precip Ensemble Spread", "data": p_spr, "cmap": "qpf", "vmin": 0.0, "vmax": 20.0, "units": "mm", "ticks": [0, 5, 10, 15, 20]},
                        {"title": "P(dBZ \u2265 40)", "data": 100.0 * _pool2d(_clean(v["prob_dbz_40"][-1]), stride, "max"), "cmap": "wup", "vmin": 0.0, "vmax": 100.0, "units": "%", "ticks": [0, 25, 50, 75, 100]},
                        {"title": "P(Precip \u2265 10 mm)", "data": 100.0 * _pool2d(_clean(v["prob_precip_10mm"][-1]), stride, "max") if _has("prob_precip_10mm") else np.zeros_like(t2_spr), "cmap": "pwat", "vmin": 0.0, "vmax": 100.0, "units": "%", "ticks": [0, 25, 50, 75, 100]},
                    ),
                    layers_c, f"2 km \u00b7 {span_h}-Hour Ensemble Spread & Exceedance Probabilities", sw_lbl, dpi=dpi + 5,
                ).save(str(d_swath / f"swath_{span_h}h_ens_prob.png"))
                counts["pngs"] += 1

        # ── 72 h Regional Max-Swath Summary Panels (per zoom region!) ──
        pr_last = _clean(v["precip_total_mean"][-1]) if _has("precip_total_mean") else None
        sn_last = _clean(v["snow_accum_cm_mean"][-1]) if _has("snow_accum_cm_mean") else None
        wup_last = _clean(v["swath_w_up_max"][-1]) if _has("swath_w_up_max") else None
        uh_last  = _clean(v["swath_uh_2_5_max"][-1]) if _has("swath_uh_2_5_max") else None
        g_last   = _clean(v["swath_gust_10m_max"][-1]) if _has("swath_gust_10m_max") else None

        for rkey, rm in reg_meta.items():
            rs, j0, j1, i0, i1 = rm["stride"], rm["j0"], rm["j1"], rm["i0"], rm["i1"]
            rlay, rt, rsw = layer_map[rkey], rm["title"], rm["dir"] / "swaths"
            rw_max = _ds_slice(g_last, rs, "max", j0, j1, i0, i1) if g_last is not None else rm["sw_w10"]
            _two_panel_pil(
                (f"{span_h} h Peak 10 m Wind / Gust", rw_max, "wind", 0.0, 36.0, "m/s", [0, 6, 12, 18, 24, 30, 36], (4.0, 10.0, 0.10)),
                (f"{span_h} h Max Reflectivity", rm["sw_dbz"], "dbz", 0.0, 75.0, "dBZ", [0, 10, 20, 30, 40, 50, 60, 70], (8.0, 18.0, 0.0)),
                rlay, f"2 km Zoom \u00b7 {rt} \u00b7 {span_h} h Peak Wind & Reflectivity", sw_lbl, dpi=dpi + 10,
            ).save(str(rsw / f"{rkey}_swath_{span_h}h_wind_dbz.png"))
            _two_panel_pil(
                (f"{span_h} h Min 2 m Temp", rm["sw_t2_min"], "t2m", -40.0, 25.0, "\u00b0C", [-40, -30, -20, -10, 0, 10, 20], None),
                (f"{span_h} h Max 2 m Temp", rm["sw_t2_max"], "t2m", -35.0, 35.0, "\u00b0C", [-30, -20, -10, 0, 10, 20, 30], None),
                rlay, f"2 km Zoom \u00b7 {rt} \u00b7 {span_h} h Extreme 2 m Temp", sw_lbl, dpi=dpi + 10,
            ).save(str(rsw / f"{rkey}_swath_{span_h}h_t2m_minmax.png"))
            counts["pngs"] += 2
            if pr_last is not None and sn_last is not None:
                _two_panel_pil(
                    (f"{span_h} h Total Precip", _ds_slice(pr_last, rs, "max", j0, j1, i0, i1), "qpf", 0.0, 100.0, "mm", [0, 5, 15, 30, 50, 75, 100], (0.25, 1.5, 0.0)),
                    (f"{span_h} h Total Snowfall", _ds_slice(sn_last, rs, "max", j0, j1, i0, i1), "snow", 0.0, 60.0, "cm", [0, 5, 10, 20, 35, 50], (0.5, 2.5, 0.0)),
                    rlay, f"2 km Zoom \u00b7 {rt} \u00b7 {span_h} h Total Precip & Snowfall", sw_lbl, dpi=dpi + 10,
                ).save(str(rsw / f"{rkey}_swath_{span_h}h_precip_snow.png"))
                counts["pngs"] += 1
            if wup_last is not None and uh_last is not None:
                _two_panel_pil(
                    (f"{span_h} h Peak Updraft", _ds_slice(wup_last, rs, "max", j0, j1, i0, i1), "wup", 0.0, 25.0, "m/s", [0, 5, 10, 15, 20, 25], (1.5, 4.0, 0.0)),
                    (f"{span_h} h Peak 2\u20135 km UH", _ds_slice(uh_last, rs, "max", j0, j1, i0, i1), "srh", 0.0, 150.0, "m\u00b2/s\u00b2", [0, 25, 50, 75, 100, 150], (10.0, 25.0, 0.0)),
                    rlay, f"2 km Zoom \u00b7 {rt} \u00b7 {span_h} h Peak Updraft & Helicity", sw_lbl, dpi=dpi + 10,
                ).save(str(rsw / f"{rkey}_swath_{span_h}h_wup_uh.png"))
                counts["pngs"] += 1

        # ── 6 Major City 72 h Meteograms ──
        obs_by_city = _load_city_obs(Path(obs_dir) if obs_dir else None, _CITIES, init_dt)
        for cname, cdict in city_data.items():
            slug = cname.lower().replace(" ", "_")
            _plot_city_meteogram(cname, hours, cdict, obs_by_city.get(cname), init_dt, d_met / f"meteogram_{slug}_{span_h}h.png", dpi=130)
            counts["pngs"] += 1

    anim_lbl = f"{counts['mp4s']} MP4s" if fmt == "mp4" else f"{counts['gifs']} GIFs"
    print(f"[showcase] Complete -> {out_p} ({anim_lbl} @ {eff_fps:g} fps, {counts['pngs']} PNGs)", flush=True)
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description="ECHO 2 km 72-hour showcase graphics (MP4/GIF) & verification skill dashboard")
    ap.add_argument("--forecast", default=None, help="ECHO forecast NetCDF-4 file (e.g. out_na_gdps_v4_72h.nc)")
    ap.add_argument("--out-dir", default="./viz_na/showcase_72h", help="Output showcase directory")
    ap.add_argument("--stride", type=int, default=4, help="Continental downsample stride (default 4 = 8 km)")
    ap.add_argument("--dpi", type=int, default=100, help="Frame DPI (default 100)")
    ap.add_argument("--format", choices=("mp4", "gif"), default="mp4", help="Animation format (default: mp4)")
    ap.add_argument("--gif", action="store_true", help="Shorthand for --format gif (legacy GIF export)")
    ap.add_argument("--fps", type=float, default=None, help="Playback FPS (default: auto 10 fps @ 15-min, 6 fps @ 30-min, 3.5 fps @ 1-h)")
    ap.add_argument("--crf", type=int, default=20, help="H.264 CRF quality for MP4 (default: 20)")
    ap.add_argument("--duration-ms", type=int, default=None, help="Legacy frame duration [ms] (overrides auto FPS if --fps unset)")
    ap.add_argument("--ne-cache", default=None, help="Natural Earth 50m GeoJSON cache dir")
    ap.add_argument("--key-hours", default="0,12,24,36,48,60,72", help="Comma-separated key lead hours for PNG stills")
    ap.add_argument("--skip-regions", action="store_true", help="Skip 4 regional zoom galleries")
    ap.add_argument("--workers", type=int, default=None, help="Parallel render workers (default min(8, cpu_count))")
    ap.add_argument("--frame-step", "--gif-step", dest="frame_step", type=int, default=1, help="Render every Nth timestep into animations (default 1 = every output step, e.g. 15 min)")
    ap.add_argument("--obs-dir", default=None, help="Optional dir with obs_*.csv files to overlay on city meteograms")
    ap.add_argument("--skill-json", default=None, help="Optional verification summary JSON to plot skill_dashboard.png")
    args = ap.parse_args()

    if args.forecast:
        khrs = tuple(int(x) for x in args.key_hours.split(",") if x.strip())
        fmt = "gif" if args.gif else args.format
        generate_showcase(
            args.forecast, args.out_dir, stride=args.stride, dpi=args.dpi,
            duration_ms=args.duration_ms, ne_cache_dir=args.ne_cache,
            key_hours=khrs, skip_regions=args.skip_regions,
            workers=args.workers, gif_step=args.frame_step, obs_dir=args.obs_dir,
            fmt=fmt, fps=args.fps, crf=args.crf,
        )
    if args.skill_json:
        plot_skill_dashboard(args.skill_json, Path(args.out_dir) / "verification" / "skill_dashboard.png")
    if not args.forecast and not args.skill_json:
        ap.error("Provide at least one of --forecast or --skill-json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
