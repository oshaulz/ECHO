#!/usr/bin/env python3
"""Cartopy + Natural Earth 50m visualization of the ECHO Super-NAM 3-in-1 Nested Architecture.

Layout:
  - Parent (Domain 0): Super-NAM C^2 Stretched 6 -> 12 km LCC (1320 x 1140 x 60, ~9,820 x 8,550 km)
      * Uniform 6.0 km core covering CONUS + Southern/Central Canada (~4,120 x 3,420 km)
      * Smooth C^2 stretch to 12.0 km out to High Arctic (~82N), Deep Tropics (~0-8N), Aleutians & Iceland
      * Driven at the outer rim by ECCC GDPS 10.0.0 (with GEML AI large-scale spectral nudging)
  - Nest 1 (Domain 1): Canadian Prairies 2.0 km (720 x 480 x 60, exact 3:1 integer child inside 6 km core)
  - Nest 2 (Domain 2): Greater Great Lakes 2.0 km (720 x 480 x 60, exact 3:1 integer child inside 6 km core)
  - Reference overlay: Operational NOAA NAM 12 km (Grid 218) extent for direct N-S comparison
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/echo_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature

_CARTOPY_DATA = Path(os.environ.get("CARTOPY_DATA_DIR", "/tmp/echo_cartopy"))
_CARTOPY_DATA.mkdir(parents=True, exist_ok=True)
cartopy.config["data_dir"] = str(_CARTOPY_DATA)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import LambertConformalProjection


def build_stretched_axis_m(
    n_int: int, d0: float, core_frac: float, max_ratio: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Exact mirror of ECHO's C^2 quintic-smoothstep horizontal stretch (src/core/grid.cpp)."""
    half_n = 0.5 * n_int
    half_core = core_frac * half_n
    wing = max(1.0, half_n - half_core)
    k = np.arange(n_int, dtype=np.float64)
    dist = np.abs((k + 0.5) - half_n) - half_core
    s = np.clip(dist / wing, 0.0, 1.0)
    w = s**3 * (10.0 + s * (-15.0 + 6.0 * s))
    dc = d0 * (1.0 + (max_ratio - 1.0) * w)

    xf = np.zeros(n_int + 1, dtype=np.float64)
    xf[1:] = np.cumsum(dc)
    xf -= 0.5 * xf[-1]
    xc = 0.5 * (xf[:-1] + xf[1:])

    # Indices strictly inside uniform d0 core
    core_idx = np.where(np.abs(dc - d0) < 1e-6)[0]
    return xf, xc, dc, int(core_idx[0]), int(core_idx[-1]) + 1


def box_perimeter_lonlat(
    proj: LambertConformalProjection,
    x0: float, x1: float, y0: float, y1: float,
    n_edge: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.concatenate([
        np.linspace(x0, x1, n_edge),
        np.full(n_edge, x1),
        np.linspace(x1, x0, n_edge),
        np.full(n_edge, x0),
    ])
    ys = np.concatenate([
        np.full(n_edge, y0),
        np.linspace(y0, y1, n_edge),
        np.full(n_edge, y1),
        np.linspace(y1, y0, n_edge),
    ])
    lats, lons = proj.xy_to_latlon(xs, ys)
    return lons, lats


def place_integer_nest(
    proj: LambertConformalProjection,
    xf: np.ndarray, yf: np.ndarray,
    center_lat: float, center_lon: float,
    parent_nx_cells: int, parent_ny_cells: int,
    core_i0: int, core_i1: int, core_j0: int, core_j1: int,
) -> Tuple[int, int, int, int, float, float, float, float]:
    """Snap a 3:1 child nest onto exact integer parent indices inside the uniform 6 km core."""
    cx, cy = proj.latlon_to_xy(np.array([center_lat]), np.array([center_lon]))
    cx, cy = float(cx[0]), float(cy[0])
    xc = 0.5 * (xf[:-1] + xf[1:])
    yc = 0.5 * (yf[:-1] + yf[1:])
    ic = int(np.argmin(np.abs(xc - cx)))
    jc = int(np.argmin(np.abs(yc - cy)))

    i0 = max(core_i0 + 4, min(core_i1 - 4 - parent_nx_cells, ic - parent_nx_cells // 2))
    j0 = max(core_j0 + 4, min(core_j1 - 4 - parent_ny_cells, jc - parent_ny_cells // 2))
    i1 = i0 + parent_nx_cells
    j1 = j0 + parent_ny_cells
    return i0, i1, j0, j1, float(xf[i0]), float(xf[i1]), float(yf[j0]), float(yf[j1])


def plot_base_features(ax, ocean_color="#d9eaf7", land_color="#f5f4ee") -> None:
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor=ocean_color, zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=land_color, zorder=1)
    ax.add_feature(
        cfeature.LAKES.with_scale("50m"),
        facecolor="#c2ddf2", edgecolor="#6e8ca6", linewidth=0.5, zorder=2,
    )
    ax.add_feature(
        cfeature.STATES.with_scale("50m"),
        edgecolor="#b7bfc7", linewidth=0.45, linestyle=":", zorder=3,
    )
    ax.add_feature(
        cfeature.BORDERS.with_scale("50m"),
        edgecolor="#4d5762", linewidth=0.85, zorder=4,
    )
    ax.add_feature(
        cfeature.COASTLINE.with_scale("50m"),
        edgecolor="#6a7785", linewidth=0.6, zorder=4,
    )


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Super-NAM Parent Grid (6 km uniform core -> 12 km outer wings)
    # ------------------------------------------------------------------
    nx, ny, nz = 1320, 1140, 60
    dx = 6000.0
    cf_x, cf_y, stretch_ratio = 0.56, 0.54, 2.0  # Slightly wider uniform 6 km core!
    ref_lat, ref_lon, t1, t2 = 46.0, -96.0, 25.0, 62.0

    proj = LambertConformalProjection(ref_lat, ref_lon, t1, t2)
    xf, xc, dxc, core_i0, core_i1 = build_stretched_axis_m(nx, dx, cf_x, stretch_ratio)
    yf, yc, dyc, core_j0, core_j1 = build_stretched_axis_m(ny, dx, cf_y, stretch_ratio)

    lx_km = (xf[-1] - xf[0]) / 1e3
    ly_km = (yf[-1] - yf[0]) / 1e3
    core_lx_km = (xf[core_i1] - xf[core_i0]) / 1e3
    core_ly_km = (yf[core_j1] - yf[core_j0]) / 1e3

    # Check map-scale factors & physical effective dx across entire parent
    xx, yy = np.meshgrid(xc, yc)
    dxx, dyy = np.meshgrid(dxc, dyc)
    lats, lons = proj.xy_to_latlon(xx, yy)
    phi1 = np.deg2rad(t1)
    phi = np.deg2rad(lats)
    m = (np.cos(phi1) / np.cos(phi)) * (
        np.tan(np.pi / 4.0 + phi1 / 2.0) / np.tan(np.pi / 4.0 + phi / 2.0)
    ) ** proj.cone_n
    eff_dx_km = (dxx / m) / 1e3

    # ------------------------------------------------------------------
    # 2. Two 2.0 km Nests (exact 3:1 integer children inside 6 km core)
    # ------------------------------------------------------------------
    # Nest 1: Canadian Prairies (720 x 480 x 60 at 2 km = 240 x 160 parent cells)
    p_i0, p_i1, p_j0, p_j1, px0, px1, py0, py1 = place_integer_nest(
        proj, xf, yf,
        center_lat=51.8, center_lon=-107.0,
        parent_nx_cells=240, parent_ny_cells=160,
        core_i0=core_i0, core_i1=core_i1, core_j0=core_j0, core_j1=core_j1,
    )

    # Nest 2: Greater Great Lakes (720 x 480 x 60 at 2 km = 240 x 160 parent cells)
    g_i0, g_i1, g_j0, g_j1, gx0, gx1, gy0, gy1 = place_integer_nest(
        proj, xf, yf,
        center_lat=44.5, center_lon=-79.5,
        parent_nx_cells=240, parent_ny_cells=160,
        core_i0=core_i0, core_i1=core_i1, core_j0=core_j0, core_j1=core_j1,
    )

    # ------------------------------------------------------------------
    # 3. Reference Operational NOAA NAM 12 km (Grid 218) perimeter
    #    614 x 428 at 12.191 km, LCC truelat=25/25, lon0=-95, SW=(12.19N, -133.46E)
    # ------------------------------------------------------------------
    nam_proj = LambertConformalProjection(40.0, -95.0, 25.0, 25.0)
    nam_sw_x, nam_sw_y = nam_proj.latlon_to_xy(np.array([12.19]), np.array([-133.459]))
    nam_x0 = float(nam_sw_x[0])
    nam_y0 = float(nam_sw_y[0])
    nam_x1 = nam_x0 + 613 * 12190.58
    nam_y1 = nam_y0 + 427 * 12190.58
    nam_lons, nam_lats = box_perimeter_lonlat(nam_proj, nam_x0, nam_x1, nam_y0, nam_y1)

    # Audit printouts
    print(f"Super-NAM Parent: {nx}x{ny}x{nz} ({nx*ny*nz/1e6:.1f}M cells) | "
          f"Total {lx_km:.0f}x{ly_km:.0f} km | Uniform 6km Core {core_lx_km:.0f}x{core_ly_km:.0f} km")
    print(f"  Lat reach: {lats.min():.1f}N .. {lats.max():.1f}N | "
          f"S-mid={lats[0, nx//2]:.1f}N, N-mid={lats[-1, nx//2]:.1f}N")
    print(f"  Min eff_dx: {eff_dx_km.min():.2f} km, Max eff_dx: {eff_dx_km.max():.2f} km")
    print(f"Nest 1 (Prairies 2 km): parent i=[{p_i0}, {p_i1}), j=[{p_j0}, {p_j1}) "
          f"(core i=[{core_i0}, {core_i1}), j=[{core_j0}, {core_j1}))")
    print(f"Nest 2 (Great Lakes 2 km): parent i=[{g_i0}, {g_i1}), j=[{g_j0}, {g_j1})")
    overlap = not (p_i1 <= g_i0 or g_i1 <= p_i0 or p_j1 <= g_j0 or g_j1 <= p_j0)
    print(f"Nests overlap? {overlap} (x-gap = {(g_i0 - p_i1)*6} km)")

    # Perimeters
    out_lons, out_lats = box_perimeter_lonlat(proj, float(xf[0]), float(xf[-1]), float(yf[0]), float(yf[-1]))
    core_lons, core_lats = box_perimeter_lonlat(
        proj, float(xf[core_i0]), float(xf[core_i1]), float(yf[core_j0]), float(yf[core_j1])
    )
    pr_lons, pr_lats = box_perimeter_lonlat(proj, px0, px1, py0, py1)
    gl_lons, gl_lats = box_perimeter_lonlat(proj, gx0, gx1, gy0, gy1)

    # ------------------------------------------------------------------
    # 4. Build 2-Panel Publication Map
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(18.5, 9.2), dpi=220)
    fig.patch.set_facecolor("white")

    # Left Panel: Orthographic Hemispheric View (shows full Tropics -> High Arctic reach!)
    ortho_crs = ccrs.Orthographic(central_longitude=-96.0, central_latitude=44.0)
    ax1 = fig.add_subplot(1, 2, 1, projection=ortho_crs)
    ax1.set_global()
    plot_base_features(ax1)
    gl1 = ax1.gridlines(
        crs=ccrs.PlateCarree(), draw_labels=False,
        linewidth=0.45, color="#8fa8be", alpha=0.55, linestyle="--", zorder=2,
    )
    gl1.xlocator = plt.FixedLocator(range(-180, 181, 20))
    gl1.ylocator = plt.FixedLocator(range(0, 85, 15))

    # Plot Super-NAM outer, NAM-218 reference, 6 km core, and both 2 km nests
    ax1.fill(out_lons, out_lats, transform=ccrs.PlateCarree(), facecolor="#1f77b4", alpha=0.11, zorder=5)
    ax1.plot(out_lons, out_lats, transform=ccrs.PlateCarree(), color="#1f77b4", lw=2.2, ls="--", zorder=6)

    ax1.plot(nam_lons, nam_lats, transform=ccrs.PlateCarree(), color="#555555", lw=1.6, ls=":", zorder=6)

    ax1.fill(core_lons, core_lats, transform=ccrs.PlateCarree(), facecolor="#1f77b4", alpha=0.10, zorder=6)
    ax1.plot(core_lons, core_lats, transform=ccrs.PlateCarree(), color="#154360", lw=2.0, ls="-", zorder=7)

    ax1.fill(pr_lons, pr_lats, transform=ccrs.PlateCarree(), facecolor="#e67e22", alpha=0.28, zorder=7)
    ax1.plot(pr_lons, pr_lats, transform=ccrs.PlateCarree(), color="#ba4a00", lw=2.2, ls="-", zorder=8)

    ax1.fill(gl_lons, gl_lats, transform=ccrs.PlateCarree(), facecolor="#1e8449", alpha=0.28, zorder=7)
    ax1.plot(gl_lons, gl_lats, transform=ccrs.PlateCarree(), color="#145a32", lw=2.2, ls="-", zorder=8)

    # Key hemispheric landmarks on Left Panel
    hemi_marks = [
        ("High Arctic\n(~82°N)", 81.5, -96.0, 0, -14, "#154360"),
        ("Aleutian Lows /\nPacific ARs", 47.0, -152.0, 0, 0, "#1b4f72"),
        ("Greenland\nBlocking", 69.0, -42.0, 0, 0, "#1b4f72"),
        ("Caribbean / Tropics\n(~8°N)", 11.5, -88.0, 0, 0, "#1b4f72"),
    ]
    for txt, la, lo, ox, oy, col in hemi_marks:
        ax1.text(
            lo, la, txt, transform=ccrs.PlateCarree(),
            fontsize=7.6, fontweight="bold", color=col, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=col, alpha=0.82, lw=0.7),
            zorder=10,
        )

    ax1.set_title(
        f"A) Full Hemispheric Footprint: Super-NAM 6 → 12 km vs. NOAA NAM-218\n"
        f"Outer {lx_km:.0f} × {ly_km:.0f} km (1320×1140×60 = 90.3M cells) | "
        f"Lat {lats.min():.0f}°N → {lats.max():.0f}°N | Driven by GDPS 10.0.0",
        fontsize=10.2, fontweight="bold", color="#111b24", pad=10,
    )

    # Right Panel: Close-Up North America LCC showing Uniform 6 km Core + Both 2 km Nests
    na_crs = ccrs.LambertConformal(
        central_longitude=-94.0, central_latitude=47.0, standard_parallels=(35.0, 58.0)
    )
    ax2 = fig.add_subplot(1, 2, 2, projection=na_crs)
    ax2.set_extent([-135.0, -52.0, 24.0, 66.0], crs=ccrs.PlateCarree())
    plot_base_features(ax2)
    gl2 = ax2.gridlines(
        crs=ccrs.PlateCarree(), draw_labels=False,
        linewidth=0.45, color="#8fa8be", alpha=0.55, linestyle="--", zorder=2,
    )
    gl2.xlocator = plt.FixedLocator(range(-150, -30, 10))
    gl2.ylocator = plt.FixedLocator(range(20, 75, 10))

    # Plot domains on zoom panel
    ax2.fill(out_lons, out_lats, transform=ccrs.PlateCarree(), facecolor="#1f77b4", alpha=0.07, zorder=5)
    ax2.plot(out_lons, out_lats, transform=ccrs.PlateCarree(), color="#1f77b4", lw=1.8, ls="--", zorder=6)
    ax2.plot(nam_lons, nam_lats, transform=ccrs.PlateCarree(), color="#555555", lw=1.5, ls=":", zorder=6)

    ax2.fill(core_lons, core_lats, transform=ccrs.PlateCarree(), facecolor="#1f77b4", alpha=0.10, zorder=6)
    ax2.plot(core_lons, core_lats, transform=ccrs.PlateCarree(), color="#154360", lw=2.1, ls="-", zorder=7)

    ax2.fill(pr_lons, pr_lats, transform=ccrs.PlateCarree(), facecolor="#e67e22", alpha=0.25, zorder=7)
    ax2.plot(pr_lons, pr_lats, transform=ccrs.PlateCarree(), color="#ba4a00", lw=2.4, ls="-", zorder=8)

    ax2.fill(gl_lons, gl_lats, transform=ccrs.PlateCarree(), facecolor="#1e8449", alpha=0.25, zorder=7)
    ax2.plot(gl_lons, gl_lats, transform=ccrs.PlateCarree(), color="#145a32", lw=2.4, ls="-", zorder=8)

    # Cities on zoom panel (carefully offset for zero overlap)
    cities: List[Tuple[str, float, float, bool, int, int]] = [
        ("Vancouver",    49.28, -123.12, True,  -46,  -9),
        ("Calgary",      51.04, -114.07, True,    5, -10),
        ("Edmonton",     53.55, -113.49, True,    5,   3),
        ("Ft. McMurray", 56.73, -111.38, True,    5,   2),
        ("Saskatoon",    52.13, -106.67, True,    5,   3),
        ("Regina",       50.45, -104.62, True,    5,  -9),
        ("Winnipeg",     49.90,  -97.14, True,    5,   4),
        ("Thunder Bay",  48.38,  -89.25, True,    4,   4),
        ("Toronto",      43.65,  -79.38, True,    5, -10),
        ("Montreal",     45.50,  -73.57, True,    5,  -7),
        ("Quebec",       46.81,  -71.21, True,    6,   4),
        ("Halifax",      44.65,  -63.58, True,    5,  -9),
        ("St. John's",   47.56,  -52.71, True,  -45,   5),
        ("Yellowknife",  62.45, -114.37, True,    5,   4),
        ("Chicago",      41.88,  -87.63, False, -38,  -8),
        ("Denver",       39.74, -104.99, False,   5,  -4),
        ("Miami",        25.76,  -80.19, False,   5,  -4),
        ("New York",     40.71,  -74.01, False,   6,  -7),
    ]
    for name, la, lo, is_ca, ox, oy in cities:
        ax2.plot(
            lo, la, marker="o",
            markersize=3.8 if is_ca else 2.8,
            color="#111b24" if is_ca else "#5d6d7e",
            markeredgecolor="white", markeredgewidth=0.5,
            transform=ccrs.PlateCarree(), zorder=9,
        )
        ax2.annotate(
            name, xy=(lo, la), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax2),
            xytext=(ox, oy), textcoords="offset points",
            fontsize=6.9 if is_ca else 6.1,
            fontweight="bold" if is_ca else "normal",
            color="#111b24" if is_ca else "#4a5568",
            zorder=10,
        )

    # Nest callout labels
    ax2.text(
        -107.0, 45.7, "NEST 1: PRAIRIES 2 km\n720×480×60 (dt=12s, 3:1)",
        transform=ccrs.PlateCarree(), fontsize=7.8, fontweight="bold", color="#7e2f00",
        ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef5e7", edgecolor="#ba4a00", alpha=0.94, lw=1.0),
        zorder=11,
    )
    ax2.text(
        -79.5, 37.8, "NEST 2: GREAT LAKES 2 km\n720×480×60 (dt=12s, 3:1)",
        transform=ccrs.PlateCarree(), fontsize=7.8, fontweight="bold", color="#0e4225",
        ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#eafaf1", edgecolor="#145a32", alpha=0.94, lw=1.0),
        zorder=11,
    )

    # Summary spec box
    ax2.text(
        0.015, 0.02,
        "3-in-1 Shared GPU Context Summary:\n"
        f"• Parent (NA 6→12 km): 1320×1140×60 = 90.3M cells (dt = 36 s)\n"
        "• Nest 1 (Prairies 2 km): 720×480×60 = 20.7M cells (dt = 12 s, 3:1)\n"
        "• Nest 2 (Great Lakes 2 km): 720×480×60 = 20.7M cells (dt = 12 s, 3:1)\n"
        "• Total: 131.7M cells (~9–10 GB BF16 VRAM) | GDPS 10.0.0 LBC + Spectral Nudging",
        transform=ax2.transAxes, fontsize=7.4, color="#154360",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f4f9fd", edgecolor="#1f77b4", alpha=0.95),
        zorder=12,
    )

    ax2.set_title(
        f"B) North America Uniform 6.0 km Core ({core_lx_km:.0f} × {core_ly_km:.0f} km)\n"
        f"Exact 3:1 Two-Way 2.0 km Child Nests (Prairies & Great Lakes — Zero Overlap, {((g_i0 - p_i1)*6):.0f} km Bridge)",
        fontsize=10.2, fontweight="bold", color="#111b24", pad=10,
    )

    # Shared Legend
    legend_handles = [
        Line2D([0], [0], color="#1f77b4", lw=2.2, ls="--", label="Super-NAM Outer Rim (6→12 km C² stretch, GDPS 10.0.0 LBCs)"),
        Line2D([0], [0], color="#154360", lw=2.1, ls="-", label="Uniform 6.0 km Core (CONUS + Canada)"),
        Patch(facecolor="#e67e22", edgecolor="#ba4a00", alpha=0.45, lw=1.8, label="Nest 1: Canadian Prairies (2.0 km, 2-way 3:1)"),
        Patch(facecolor="#1e8449", edgecolor="#145a32", alpha=0.45, lw=1.8, label="Nest 2: Greater Great Lakes (2.0 km, 2-way 3:1)"),
        Line2D([0], [0], color="#555555", lw=1.6, ls=":", label="Reference: Operational NOAA NAM 12 km (Grid 218)"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3,
        frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.8,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(
        "ECHO 3-in-1 Nested North America Architecture — Super-NAM Parent (6→12 km) + Two 2 km Focus Nests",
        fontsize=13.4, fontweight="bold", color="#0f172a", y=0.98,
    )
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.10, top=0.89, wspace=0.05)

    out_path = Path(__file__).resolve().parent / "super_nam_nested.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved map to: {out_path}")


if __name__ == "__main__":
    main()
