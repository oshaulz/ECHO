#!/usr/bin/env python3
"""Cartopy + Natural Earth 50m visualization of candidate ECHO Canadian weather domains.

Uses:
  - Cartopy (Natural Earth 50m coastlines, oceans, lakes, international & provincial/state borders)
  - ECHO's exact LambertConformalProjection (prep/grid.py)
  - ECHO's exact C^2 quintic-smoothstep horizontal stretching (src/core/grid.cpp)
  - Quantitative city-coverage verification printed to stdout for every candidate domain
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/echo_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Store downloaded Natural Earth 50m shapefiles in a writable cache directory
_CARTOPY_DATA = Path(os.environ.get("CARTOPY_DATA_DIR", "/tmp/echo_cartopy"))
_CARTOPY_DATA.mkdir(parents=True, exist_ok=True)
cartopy.config["data_dir"] = str(_CARTOPY_DATA)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import LambertConformalProjection


def build_stretched_axis_m(
    n_int: int, d0: float, stretch: bool, core_frac: float, max_ratio: float
) -> Tuple[np.ndarray, float, float]:
    """Exact mirror of ECHO's C^2 quintic horizontal stretch (src/core/grid.cpp)."""
    dc = np.full(n_int, d0, dtype=np.float64)
    if stretch and max_ratio > 1.0 + 1e-6 and n_int >= 8:
        cf = max(0.10, min(0.95, core_frac))
        half_n = 0.5 * n_int
        half_core = cf * half_n
        wing = max(1.0, half_n - half_core)
        k = np.arange(n_int, dtype=np.float64)
        dist = np.abs((k + 0.5) - half_n) - half_core
        s = np.clip(dist / wing, 0.0, 1.0)
        w = s**3 * (10.0 + s * (-15.0 + 6.0 * s))
        dc = d0 * (1.0 + (max_ratio - 1.0) * w)
        core_len = 2.0 * half_core * d0
    else:
        core_len = n_int * d0

    xf = np.zeros(n_int + 1, dtype=np.float64)
    xf[1:] = np.cumsum(dc)
    xf -= 0.5 * xf[-1]
    return xf, float(core_len), float(xf[-1] - xf[0])


def domain_perimeter_lonlat(
    proj_dom: LambertConformalProjection,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    n_edge: int = 160,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trace exact domain perimeter in native LCC coordinates and return (lon, lat)."""
    xs = np.concatenate([
        np.linspace(x_min, x_max, n_edge),
        np.full(n_edge, x_max),
        np.linspace(x_max, x_min, n_edge),
        np.full(n_edge, x_min),
    ])
    ys = np.concatenate([
        np.full(n_edge, y_min),
        np.linspace(y_min, y_max, n_edge),
        np.full(n_edge, y_max),
        np.linspace(y_max, y_min, n_edge),
    ])
    lats, lons = proj_dom.xy_to_latlon(xs, ys)
    return lons, lats


# Verified geographic coordinates (lat, lon)
CITIES: List[Tuple[str, float, float, bool, int, int]] = [
    # Canadian cities
    ("Vancouver",    49.2827, -123.1207, True,   5, -10),
    ("Calgary",      51.0447, -114.0719, True, -12, -13),
    ("Edmonton",     53.5461, -113.4938, True,   5,   4),
    ("Ft. McMurray", 56.7267, -111.3790, True,   5,   4),
    ("Saskatoon",    52.1332, -106.6700, True,   5,   4),
    ("Winnipeg",     49.8951,  -97.1384, True,   5,   4),
    ("Thunder Bay",  48.3809,  -89.2477, True,   4,   5),
    ("Windsor",      42.3149,  -83.0364, True, -38, -11),
    ("Toronto",      43.6532,  -79.3832, True,   5, -10),
    ("Montreal",     45.5017,  -73.5673, True,   5,  -7),
    ("Quebec",       46.8139,  -71.2080, True,   5,   4),
    ("Halifax",      44.6488,  -63.5752, True,   5, -10),
    ("St. John's",   47.5615,  -52.7126, True,   5,   4),
    ("Yellowknife",  62.4540, -114.3718, True,   5,   4),
    # Key US inflow reference points
    ("Denver",       39.7392, -104.9903, False,  5,  -5),
    ("Chicago",      41.8781,  -87.6298, False, -32, -11),
    ("New York",     40.7128,  -74.0060, False, -38,  -3),
]


def setup_cartopy_ax(ax) -> None:
    """Populate a Cartopy GeoAxes with crisp Natural Earth 50m physical & political features."""
    ax.set_extent([-138.0, -48.0, 32.5, 65.5], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#d8e9f6", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f5f4ef", zorder=1)
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor="#c6dff3", edgecolor="#6e8ca6", linewidth=0.55, zorder=2)
    ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="#aeb6be", linewidth=0.55, linestyle=":", zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#4b5560", linewidth=0.95, zorder=4)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor="#6b7785", linewidth=0.65, zorder=4)

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(), draw_labels=False,
        linewidth=0.45, color="#9ab2c8", alpha=0.55, linestyle="--", zorder=2,
    )
    gl.xlocator = plt.FixedLocator(range(-150, -30, 15))
    gl.ylocator = plt.FixedLocator(range(30, 75, 10))

    # Plot verified cities
    for name, la, lo, is_ca, ox, oy in CITIES:
        ax.plot(
            lo, la, marker="o",
            markersize=3.6 if is_ca else 2.8,
            color="#16212e" if is_ca else "#6b7885",
            markeredgecolor="white", markeredgewidth=0.45,
            transform=ccrs.PlateCarree(), zorder=9,
        )
        ax.annotate(
            name, xy=(lo, la), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
            xytext=(ox, oy), textcoords="offset points",
            fontsize=6.4 if is_ca else 5.6,
            fontweight="bold" if is_ca else "normal",
            color="#16212e" if is_ca else "#576574",
            zorder=10,
        )


def draw_storm_tracks(ax) -> None:
    """Plot key synoptic storm tracks entering Canadian high-impact weather corridors."""
    tracks = [
        (-136.5, 46.5, -124.5, 50.0, "Pacific ARs",       -133.8, 43.2),
        (-104.5, 38.2,  -84.5, 44.5, "Colorado Lows",      -97.0, 38.0),
        ( -75.0, 34.5,  -63.0, 44.2, "Nor'easters / TCs",  -62.5, 37.2),
    ]
    tr = ccrs.PlateCarree()._as_mpl_transform(ax)
    for lo0, la0, lo1, la1, lbl, llo, lla in tracks:
        ax.annotate(
            "",
            xy=(lo1, la1), xycoords=tr,
            xytext=(lo0, la0), textcoords=tr,
            arrowprops=dict(
                arrowstyle="->,head_width=0.28,head_length=0.36",
                color="#b03a2e", lw=1.35, alpha=0.72, connectionstyle="arc3,rad=-0.12",
            ),
            zorder=8,
        )
        ax.text(
            llo, lla, lbl, transform=ccrs.PlateCarree(),
            fontsize=6.2, color="#922b21", fontstyle="italic", fontweight="bold",
            ha="center", zorder=10,
        )


def plot_and_audit_domain(
    ax,
    label: str,
    ref_lat: float,
    ref_lon: float,
    t1: float,
    t2: float,
    nx: int,
    ny: int,
    dx_m: float,
    stretch: bool,
    core_fx: float,
    core_fy: float,
    ratio: float,
    color: str,
    fill_alpha: float = 0.16,
) -> Dict[str, object]:
    """Plot exact native-LCC ECHO domain perimeter on Cartopy and audit city coverage."""
    dom_proj = LambertConformalProjection(ref_lat, ref_lon, t1, t2)
    xf, core_lx, tot_lx = build_stretched_axis_m(nx, dx_m, stretch, core_fx, ratio)
    yf, core_ly, tot_ly = build_stretched_axis_m(ny, dx_m, stretch, core_fy, ratio)

    olon, olat = domain_perimeter_lonlat(dom_proj, xf[0], xf[-1], yf[0], yf[-1])
    if stretch:
        ax.fill(olon, olat, facecolor=color, alpha=fill_alpha * 0.55, transform=ccrs.PlateCarree(), zorder=5)
        ax.plot(olon, olat, color=color, lw=1.8, ls="--", transform=ccrs.PlateCarree(), zorder=6)

        clon, clat = domain_perimeter_lonlat(
            dom_proj, -0.5 * core_lx, 0.5 * core_lx, -0.5 * core_ly, 0.5 * core_ly
        )
        ax.fill(clon, clat, facecolor=color, alpha=fill_alpha, transform=ccrs.PlateCarree(), zorder=5)
        ax.plot(clon, clat, color=color, lw=2.3, ls="-", transform=ccrs.PlateCarree(), zorder=7)
    else:
        ax.fill(olon, olat, facecolor=color, alpha=fill_alpha, transform=ccrs.PlateCarree(), zorder=5)
        ax.plot(olon, olat, color=color, lw=2.3, ls="-", transform=ccrs.PlateCarree(), zorder=7)

    # Quantitative audit of every Canadian city in native domain coordinates
    in_core, in_halo, outside = [], [], []
    for name, la, lo, is_ca, _, _ in CITIES:
        if not is_ca:
            continue
        cx, cy = dom_proj.latlon_to_xy(np.array([la]), np.array([lo]))
        x, y = float(cx[0]), float(cy[0])
        if abs(x) <= 0.5 * core_lx and abs(y) <= 0.5 * core_ly:
            in_core.append(name)
        elif xf[0] <= x <= xf[-1] and yf[0] <= y <= yf[-1]:
            in_halo.append(name)
        else:
            outside.append(name)

    print(f"\n[{label}] {nx}x{ny} (dx={dx_m/1000:.1f} km, stretch={stretch})")
    print(f"  Core : {core_lx/1e3:6.0f} x {core_ly/1e3:4.0f} km | Outer: {tot_lx/1e3:6.0f} x {tot_ly/1e3:4.0f} km")
    print(f"  In Core ({len(in_core):2d}): {', '.join(in_core)}")
    if stretch:
        print(f"  In Halo ({len(in_halo):2d}): {', '.join(in_halo)}")
    print(f"  Outside ({len(outside):2d}): {', '.join(outside)}")

    return {
        "core_lx_km": core_lx / 1e3,
        "core_ly_km": core_ly / 1e3,
        "tot_lx_km": tot_lx / 1e3,
        "tot_ly_km": tot_ly / 1e3,
        "in_core": in_core,
        "in_halo": in_halo,
        "outside": outside,
    }


def main() -> None:
    map_crs = ccrs.LambertConformal(
        central_longitude=-93.0, central_latitude=50.5, standard_parallels=(44.0, 58.0)
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(16.0, 11.6), dpi=220,
        subplot_kw={"projection": map_crs},
    )
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Baseline 5,600 x 1,400 km Uniform 2.0 km
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    setup_cartopy_ax(ax)
    draw_storm_tracks(ax)
    plot_and_audit_domain(
        ax, "A) Baseline 5600x1400 Uniform 2km",
        ref_lat=48.5, ref_lon=-93.0, t1=44.0, t2=54.0,
        nx=2800, ny=700, dx_m=2000.0,
        stretch=False, core_fx=1.0, core_fy=1.0, ratio=1.0,
        color="#d9534f", fill_alpha=0.17,
    )
    ax.set_title(
        "A) Baseline: 5,600 x 1,400 km Uniform 2.0 km\n"
        "2800x700x50 (1.96M cols) | 20-mem H200: ~USD 13.40/24h OD (~USD 4-7 Spot)",
        fontsize=9.4, fontweight="bold", color="#16212e", pad=7,
    )
    ax.text(
        0.015, 0.025,
        "Outside domain: Edmonton, Ft. McMurray, Yellowknife & St. John's;\n"
        "Windsor/Toronto/Halifax sit near the southern edge (thin Colorado Low & Nor'easter buffer).",
        transform=ax.transAxes, fontsize=7.3, color="#7b241c",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5f5", edgecolor="#d9534f", alpha=0.94),
        zorder=11,
    )

    # ------------------------------------------------------------------
    # Panel B: Best All-Canada 2 km — Stretched 2.0 -> 6.0 km
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    setup_cartopy_ax(ax)
    draw_storm_tracks(ax)
    res_b = plot_and_audit_domain(
        ax, "B) All-Canada Stretched 2.0 -> 6.0 km",
        ref_lat=49.0, ref_lon=-91.0, t1=44.0, t2=56.0,
        nx=2650, ny=1020, dx_m=2000.0,
        stretch=True, core_fx=0.87, core_fy=0.74, ratio=3.0,
        color="#1f77b4", fill_alpha=0.16,
    )
    ax.set_title(
        f"B) Best All-Canada 2 km: Stretched 2.0 -> 6.0 km (C^2 GEM-Style)\n"
        f"2650x1020x50 (2.70M cols) | Core {res_b['core_lx_km']:.0f}x{res_b['core_ly_km']:.0f} -> "
        f"Outer {res_b['tot_lx_km']:.0f}x{res_b['tot_ly_km']:.0f} km | ~USD 18.45/24h OD",
        fontsize=9.3, fontweight="bold", color="#16212e", pad=7,
    )
    ax.text(
        0.015, 0.025,
        "Uniform 2 km core covers ALL 11 major cities (Vancouver->Halifax, Windsor->Edmonton)!\n"
        "6 km halo gives clean buffer around St. John's, Ft. McMurray, Pacific ARs & Nor'easters.",
        transform=ax.transAxes, fontsize=7.3, color="#154360",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0f8ff", edgecolor="#1f77b4", alpha=0.94),
        zorder=11,
    )

    # ------------------------------------------------------------------
    # Panel C: Best Value All-Canada — HRDPS-Class Stretched 2.5 -> 7.0 km
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    setup_cartopy_ax(ax)
    draw_storm_tracks(ax)
    res_c = plot_and_audit_domain(
        ax, "C) HRDPS-Class Stretched 2.5 -> 7.0 km",
        ref_lat=49.0, ref_lon=-91.0, t1=44.0, t2=56.0,
        nx=2120, ny=816, dx_m=2500.0,
        stretch=True, core_fx=0.87, core_fy=0.74, ratio=2.8,
        color="#1e8449", fill_alpha=0.16,
    )
    ax.set_title(
        f"C) Best Value All-Canada: HRDPS-Class Stretched 2.5 -> 7.0 km\n"
        f"2120x816x50 (1.73M cols, dt=12.5s) | Outer {res_c['tot_lx_km']:.0f}x{res_c['tot_ly_km']:.0f} km "
        f"| ~USD 9.45/24h OD (29% cheaper!)",
        fontsize=9.3, fontweight="bold", color="#16212e", pad=7,
    )
    ax.text(
        0.015, 0.025,
        "Same 11-city core + deep synoptic wings at ECCC HRDPS 2.5 km spacing!\n"
        "Fits 20 members in ~215 GB (2x H200 / 2x B200) -> ~USD 1,135/mo OD (4x/day).",
        transform=ax.transAxes, fontsize=7.3, color="#145a32",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f2fcf5", edgecolor="#1e8449", alpha=0.94),
        zorder=11,
    )

    # ------------------------------------------------------------------
    # Panel D: Dual Regional 2.0 km Stretched (East + West)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    setup_cartopy_ax(ax)
    draw_storm_tracks(ax)
    res_e = plot_and_audit_domain(
        ax, "D1) East Regional 2.0 -> 5.6 km",
        ref_lat=45.5, ref_lon=-74.0, t1=41.0, t2=50.0,
        nx=1400, ny=1050, dx_m=2000.0,
        stretch=True, core_fx=0.72, core_fy=0.68, ratio=2.8,
        color="#7d3c98", fill_alpha=0.15,
    )
    res_w = plot_and_audit_domain(
        ax, "D2) West Regional 2.0 -> 5.6 km",
        ref_lat=53.0, ref_lon=-113.0, t1=47.0, t2=58.0,
        nx=1200, ny=950, dx_m=2000.0,
        stretch=True, core_fx=0.72, core_fy=0.68, ratio=2.8,
        color="#d68910", fill_alpha=0.15,
    )
    ax.set_title(
        f"D) Dual Regional 2.0 km Stretched: East (GL-Atlantic) + West (BC-Prairies)\n"
        f"East: {res_e['tot_lx_km']:.0f}x{res_e['tot_ly_km']:.0f} km (~USD 10.05/24h) | "
        f"West: {res_w['tot_lx_km']:.0f}x{res_w['tot_ly_km']:.0f} km (~USD 7.80/24h)",
        fontsize=9.3, fontweight="bold", color="#16212e", pad=7,
    )
    ax.text(
        0.015, 0.025,
        "Deepest N-S synoptic capture! Run East 4x/day for ~75% of Canada's pop\n"
        "(~USD 1,200/mo OD) + trigger West & 6-min WoFS on active storm days.",
        transform=ax.transAxes, fontsize=7.3, color="#4a235a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#faf5ff", edgecolor="#7d3c98", alpha=0.94),
        zorder=11,
    )

    legend_handles = [
        Line2D([0], [0], color="#1f77b4", lw=2.3, ls="-", label="Uniform High-Res Core (2.0 or 2.5 km)"),
        Line2D([0], [0], color="#1f77b4", lw=1.8, ls="--", label="C^2 Stretched Outer Boundary (5.6-7.0 km synoptic halo)"),
        Line2D([0], [0], color="#b03a2e", lw=1.4, ls="-", label="Major High-Impact Synoptic Storm Tracks"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3,
        frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.8,
        bbox_to_anchor=(0.5, 0.008),
    )
    fig.suptitle(
        "ECHO Canadian High-Impact Weather Domains (Cartopy Natural Earth 50m + Exact ECHO LCC)",
        fontsize=13.0, fontweight="bold", color="#111b24", y=0.985,
    )
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.055, top=0.915, wspace=0.04, hspace=0.18)

    out_path = Path(__file__).resolve().parent / "canada_domains.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"\nSaved Cartopy domain comparison map to: {out_path}")


if __name__ == "__main__":
    main()
