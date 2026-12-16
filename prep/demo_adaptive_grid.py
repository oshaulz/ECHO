#!/usr/bin/env python3
"""ECHO-AMR Interactive Visual Demo: Proactive Quality-Driven Dynamic 2 km Block-AMR.

Simulates the real 46 x 38 tile array (1,748 candidate 96 x 96 km tiles of 48 x 48 2 km cells)
embedded inside ECHO's exact North America (6 -> 12 km, 1320 x 1140 x 60) LCC projection.

Demonstrates:
  1. Pre-convective Q_CI activation BEFORE radar echoes exist (T = 0 h Prairies dryline)
  2. Bunkers storm-motion downwind lead + 1-tile safety collar + asymmetric hysteresis cooldown
  3. Multi-region dynamic tracking across 30 h (Prairies supercell/derecho -> Great Lakes LES -> East Coast)
  4. Microscopic 3:1 mesh anatomy (actual 6 km parent cells vs. 2 km fine cells, direct 2 km <-> 2 km
     internal halos, and 6 km <-> 2 km Berger-Colella conservative refluxing boundary)

Outputs:
  - prep/adaptive_grid_demo.png  (4-panel continental evolution storyboard)
  - prep/adaptive_grid_zoom.png  (exact 3:1 cell-level mesh anatomy close-up)
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/echo_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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


# ---------------------------------------------------------------------------
# 1. Exact North America Domain (6 -> 12 km) Geometry & 3:1 Tile Lattice
# ---------------------------------------------------------------------------
@dataclass
class TileGrid:
    proj: LambertConformalProjection
    xf_parent: np.ndarray        # (nx+1) parent face x [m]
    yf_parent: np.ndarray        # (ny+1) parent face y [m]
    core_i0: int
    core_i1: int
    core_j0: int
    core_j1: int
    tile_pcells: int             # 16 parent cells (6 km) = 48 fine cells (2 km) = 96 km
    ntx: int                     # 46 candidate tiles in x
    nty: int                     # 38 candidate tiles in y
    tx_edges: np.ndarray         # (ntx+1) tile edge x [m]
    ty_edges: np.ndarray         # (nty+1) tile edge y [m]
    tx_c: np.ndarray             # (ntx) tile center x [m]
    ty_c: np.ndarray             # (nty) tile center y [m]
    tile_lat: np.ndarray         # (nty, ntx)
    tile_lon: np.ndarray         # (nty, ntx)


def build_stretched_axis(n_int: int, d0: float, cf: float, ratio: float):
    half_n = 0.5 * n_int
    half_core = cf * half_n
    wing = max(1.0, half_n - half_core)
    k = np.arange(n_int, dtype=np.float64)
    dist = np.abs((k + 0.5) - half_n) - half_core
    s = np.clip(dist / wing, 0.0, 1.0)
    w = s**3 * (10.0 + s * (-15.0 + 6.0 * s))
    dc = d0 * (1.0 + (ratio - 1.0) * w)
    xf = np.zeros(n_int + 1, dtype=np.float64)
    xf[1:] = np.cumsum(dc)
    xf -= 0.5 * xf[-1]
    core_idx = np.where(np.abs(dc - d0) < 1e-6)[0]
    return xf, int(core_idx[0]), int(core_idx[-1]) + 1


def build_north_america_tiles() -> TileGrid:
    proj = LambertConformalProjection(46.0, -96.0, 25.0, 62.0)
    xf, ci0, ci1 = build_stretched_axis(1320, 6000.0, 0.56, 2.0)
    yf, cj0, cj1 = build_stretched_axis(1140, 6000.0, 0.54, 2.0)

    tile_pcells = 16  # 16 * 6 km = 96 km = 48 * 2 km cells
    ntx = (ci1 - ci0) // tile_pcells
    nty = (cj1 - cj0) // tile_pcells
    # Center the exact integer tile array inside the uniform 6 km core
    off_i = ci0 + ((ci1 - ci0) - ntx * tile_pcells) // 2
    off_j = cj0 + ((cj1 - cj0) - nty * tile_pcells) // 2

    tx_edges = xf[off_i : off_i + ntx * tile_pcells + 1 : tile_pcells]
    ty_edges = yf[off_j : off_j + nty * tile_pcells + 1 : tile_pcells]
    tx_c = 0.5 * (tx_edges[:-1] + tx_edges[1:])
    ty_c = 0.5 * (ty_edges[:-1] + ty_edges[1:])
    xx, yy = np.meshgrid(tx_c, ty_c)
    tlat, tlon = proj.xy_to_latlon(xx, yy)

    return TileGrid(
        proj=proj,
        xf_parent=xf,
        yf_parent=yf,
        core_i0=ci0,
        core_i1=ci1,
        core_j0=cj0,
        core_j1=cj1,
        tile_pcells=tile_pcells,
        ntx=ntx,
        nty=nty,
        tx_edges=tx_edges,
        ty_edges=ty_edges,
        tx_c=tx_c,
        ty_c=ty_c,
        tile_lat=tlat,
        tile_lon=tlon,
    )


# ---------------------------------------------------------------------------
# 2. Synthetic Synoptic / Pre-Convective Weather & Q(x, t) Monitor Engine
# ---------------------------------------------------------------------------
def rot_gauss(x, y, x0, y0, sx, sy, ang_deg=0.0):
    th = np.deg2rad(ang_deg)
    dx = x - x0
    dy = y - y0
    xr = dx * np.cos(th) + dy * np.sin(th)
    yr = -dx * np.sin(th) + dy * np.cos(th)
    return np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))


def evaluate_weather_fields(proj: LambertConformalProjection, xx: np.ndarray, yy: np.ndarray, t_hr: float) -> Dict[str, np.ndarray]:
    """Evaluate physically realistic pre-CI ingredients, radar dBZ, and lake-effect forcing."""
    def xy_of(la, lo):
        px, py = proj.latlon_to_xy(np.array([la]), np.array([lo]))
        return float(px[0]), float(py[0])

    # ---- System 1: Prairies Dryline (T=0h) -> Supercell/Derecho (T=4..22h) -> Ontario/GL ----
    # Storm trajectory smoothly moves from ~Calgary/Red Deer (51.5N, -112W) at T=0h
    # across SK/MB -> Thunder Bay -> Lake Huron by T=22h
    s1_lat = 51.6 - 0.24 * t_hr - 0.004 * (t_hr ** 2)
    s1_lon = -112.2 + 1.48 * t_hr
    s1x, s1y = xy_of(s1_lat, s1_lon)

    # Pre-convective CI readiness peaks BEFORE initiation (T = 0..4 h) along dryline ahead of front
    ci_amp = np.exp(-0.5 * ((t_hr - 1.5) / 4.5) ** 2) + 0.55 * np.exp(-0.5 * ((t_hr - 10.0) / 8.0) ** 2)
    q_ci_1 = 0.88 * ci_amp * rot_gauss(xx, yy, s1x + 90e3, s1y - 30e3, 180e3, 290e3, ang_deg=18.0)

    # Active radar dBZ spins up AFTER T=1.5h (0 dBZ at T=0h so we see proactive pre-CI refinement!)
    storm1_life = (1.0 / (1.0 + np.exp(-(t_hr - 2.4) / 0.6))) * np.exp(-0.5 * (max(0.0, t_hr - 16.0) / 7.5) ** 2)
    dbz_1 = (
        62.0 * storm1_life * rot_gauss(xx, yy, s1x, s1y, 105e3, 210e3, ang_deg=22.0)
        + 46.0 * storm1_life * rot_gauss(xx, yy, s1x + 115e3, s1y - 125e3, 75e3, 90e3, ang_deg=10.0)
    )

    # ---- System 2: Post-Frontal Great Lakes Lake-Effect Snow (T = 16..32 h) ----
    les_amp = 1.0 / (1.0 + np.exp(-(t_hr - 16.5) / 1.8))
    # Open Lakes Superior/Huron/Michigan + 150 km SE downwind snowbelts (Georgian Bay, Tug Hill, W MI)
    lhx, lhy = xy_of(44.6, -81.2)
    lmx, lmy = xy_of(43.5, -86.2)
    lox, loy = xy_of(43.6, -76.4)
    q_lake = les_amp * np.clip(
        0.85 * rot_gauss(xx, yy, lhx + 55e3, lhy - 45e3, 190e3, 120e3, ang_deg=-30.0)
        + 0.72 * rot_gauss(xx, yy, lmx + 45e3, lmy - 35e3, 120e3, 165e3, ang_deg=-20.0)
        + 0.76 * rot_gauss(xx, yy, lox + 45e3, loy - 20e3, 145e3, 75e3, ang_deg=-12.0),
        0.0, 1.0,
    )
    dbz_les = 38.0 * q_lake

    # ---- System 3: Southern Plains / East Coast Frontal Wave (T = 14..32 h) ----
    s3_lat = 35.5 + 0.34 * max(0.0, t_hr - 12.0)
    s3_lon = -91.0 + 1.25 * max(0.0, t_hr - 12.0)
    s3x, s3y = xy_of(s3_lat, s3_lon)
    s3_amp = (1.0 / (1.0 + np.exp(-(t_hr - 13.5) / 2.0))) * (1.0 if t_hr < 32 else 0.7)
    q_front_3 = 0.80 * s3_amp * rot_gauss(xx, yy, s3x, s3y, 130e3, 270e3, ang_deg=32.0)
    dbz_3 = 54.0 * s3_amp * rot_gauss(xx, yy, s3x - 20e3, s3y + 15e3, 95e3, 210e3, ang_deg=32.0)

    # Combined dBZ & proactive Q(x, t)
    dbz = np.maximum.reduce([dbz_1, dbz_les, dbz_3])
    q_active = np.clip((dbz - 15.0) / 35.0, 0.0, 1.0)
    # Bunkers downwind lead (advected +120 km ESE ahead of active convection)
    q_lead = 0.78 * storm1_life * rot_gauss(xx, yy, s1x + 155e3, s1y - 45e3, 150e3, 220e3, ang_deg=20.0)

    q_total = np.clip(np.maximum.reduce([q_ci_1, q_lake, q_front_3, q_active, q_lead]), 0.0, 1.0)
    return {
        "q_total": q_total,
        "q_ci": q_ci_1,
        "q_lake": q_lake,
        "dbz": dbz,
        "s1_xy": np.array([s1x, s1y]),
    }


def dilate_1ring(mask: np.ndarray) -> np.ndarray:
    """Moore 1-tile safety collar around core active tiles (8-connected)."""
    out = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.zeros_like(mask)
            sy_src = slice(max(0, -dy), mask.shape[0] - max(0, dy))
            sx_src = slice(max(0, -dx), mask.shape[1] - max(0, dx))
            sy_dst = slice(max(0, dy), mask.shape[0] - max(0, -dy))
            sx_dst = slice(max(0, dx), mask.shape[1] - max(0, -dx))
            shifted[sy_dst, sx_dst] = mask[sy_src, sx_src]
            out |= shifted
    return out


def run_tile_hysteresis_simulation(tg: TileGrid, snapshot_hours: List[float]) -> Dict[float, dict]:
    """Run 15-min stepped tile manager with asymmetric hysteresis (fast refine, 60-min cooldown)."""
    xx_t, yy_t = np.meshgrid(tg.tx_c, tg.ty_c)
    active = np.zeros((tg.nty, tg.ntx), dtype=bool)
    cooldown = np.zeros((tg.nty, tg.ntx), dtype=int)  # 15-min ticks remaining before coarsening

    dt_hr = 0.25  # 15-min update cadence
    max_hr = max(snapshot_hours)
    n_steps = int(round(max_hr / dt_hr))
    snap_set = {int(round(h / dt_hr)): h for h in snapshot_hours}
    snapshots: Dict[float, dict] = {}

    for step in range(n_steps + 1):
        t_hr = step * dt_hr
        wf = evaluate_weather_fields(tg.proj, xx_t, yy_t, t_hr)
        q_tile = wf["q_total"]

        core_trigger = q_tile >= 0.45
        buffer_mask = dilate_1ring(core_trigger) & (~core_trigger)
        wanted = core_trigger | buffer_mask

        # Asymmetric hysteresis: immediate refine, 4 ticks (60 min) cooldown before coarsen
        newly_on = wanted
        active |= newly_on
        cooldown[newly_on] = 4  # 4 * 15 min = 60 min retention

        quiet = (~wanted) & (q_tile < 0.20) & active
        cooldown[quiet] = np.maximum(0, cooldown[quiet] - 1)
        deact = quiet & (cooldown == 0)
        active[deact] = False

        # Tile status code for clear visual legend:
        # 0 = quiet 6 km, 1 = hysteresis cooldown, 2 = 1-tile safety/lead buffer, 3 = core Q-active 2 km
        tile_state = np.zeros((tg.nty, tg.ntx), dtype=np.int32)
        tile_state[active] = 1
        tile_state[buffer_mask] = 2
        tile_state[core_trigger] = 3

        if step in snap_set:
            h_key = snap_set[step]
            n_act = int(np.sum(active))
            n_tot = tg.ntx * tg.nty
            pct = 100.0 * n_act / n_tot
            # 48x48x60 = 138,240 active 2 km cells/tile
            cells_2km_m = n_act * 48 * 48 * 60 / 1e6
            # BF16 VRAM: 6.5 GB parent + ~72 B/cell active tiles
            vram_gb = 6.50 + (cells_2km_m * 1e6 * 72.0) / (1024.0 ** 3)
            # Effective speedup vs uniform 2 km across full North America domain (1210M cells at dt=12s)
            # Parent cost = 90.3M @ dt=36s (weight 1/3); 2 km tiles = cells_2km_m @ dt=12s (weight 1)
            eff_work = (90.3 / 3.0) + cells_2km_m
            speedup = 1210.0 / eff_work
            snapshots[h_key] = {
                "t_hr": h_key,
                "tile_state": tile_state.copy(),
                "n_active": n_act,
                "n_total": n_tot,
                "pct": pct,
                "cells_2km_m": cells_2km_m,
                "vram_gb": vram_gb,
                "speedup": speedup,
                "s1_xy": wf["s1_xy"].copy(),
            }
            print(f"T={h_key:4.1f}h | Active 2km tiles: {n_act:3d}/{n_tot} ({pct:4.1f}%) | "
                  f"2km cells: {cells_2km_m:4.1f}M | VRAM: {vram_gb:.2f} GB | "
                  f"Speedup vs uniform 2km: {speedup:.1f}x")

    return snapshots


# ---------------------------------------------------------------------------
# 3. Rendering Helpers
# ---------------------------------------------------------------------------
def setup_map(ax, extent) -> None:
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#dcebf7", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f6f5f0", zorder=1)
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor="#c0dcf2", edgecolor="#6786a1", lw=0.5, zorder=2)
    ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="#bfc6ce", lw=0.4, ls=":", zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#4b5563", lw=0.8, zorder=4)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor="#64748b", lw=0.55, zorder=4)


def draw_tile_polygon(ax, proj: LambertConformalProjection, x0, x1, y0, y1, fc, ec, lw=0.85, alpha=0.35, z=6):
    xs = np.array([x0, x1, x1, x0, x0])
    ys = np.array([y0, y0, y1, y1, y0])
    lats, lons = proj.xy_to_latlon(xs, ys)
    ax.fill(lons, lats, transform=ccrs.PlateCarree(), facecolor=fc, alpha=alpha, zorder=z)
    ax.plot(lons, lats, transform=ccrs.PlateCarree(), color=ec, lw=lw, zorder=z + 0.5)


def box_perimeter_lonlat(proj: LambertConformalProjection, x0, x1, y0, y1, n=160):
    xs = np.concatenate([np.linspace(x0, x1, n), np.full(n, x1), np.linspace(x1, x0, n), np.full(n, x0)])
    ys = np.concatenate([np.full(n, y0), np.linspace(y0, y1, n), np.full(n, y1), np.linspace(y1, y0, n)])
    lats, lons = proj.xy_to_latlon(xs, ys)
    return lons, lats


def render_4panel_storyboard(tg: TileGrid, snaps: Dict[float, dict], out_path: Path) -> None:
    na_crs = ccrs.LambertConformal(central_longitude=-94.0, central_latitude=46.5, standard_parallels=(32.0, 58.0))
    fig, axes = plt.subplots(2, 2, figsize=(18.5, 11.4), dpi=220, subplot_kw={"projection": na_crs})
    fig.patch.set_facecolor("white")

    # Fine plotting grid inside the uniform 6 km core for smooth weather/dBZ/Q_CI contours
    px = np.linspace(tg.tx_edges[0], tg.tx_edges[-1], 240)
    py = np.linspace(tg.ty_edges[0], tg.ty_edges[-1], 200)
    pxx, pyy = np.meshgrid(px, py)
    plats, plons = tg.proj.xy_to_latlon(pxx, pyy)

    core_lons, core_lats = box_perimeter_lonlat(
        tg.proj, tg.tx_edges[0], tg.tx_edges[-1], tg.ty_edges[0], tg.ty_edges[-1]
    )

    dbz_cmap = LinearSegmentedColormap.from_list(
        "echo_dbz",
        [(0.0, (0.0, 0.0, 0.0, 0.0)), (0.25, (0.13, 0.72, 0.45, 0.65)),
         (0.55, (0.98, 0.82, 0.12, 0.80)), (0.80, (0.93, 0.28, 0.15, 0.88)),
         (1.0, (0.65, 0.05, 0.65, 0.92))],
    )
    ci_cmap = LinearSegmentedColormap.from_list(
        "echo_ci",
        [(0.0, (0.0, 0.0, 0.0, 0.0)), (0.4, (0.96, 0.65, 0.15, 0.35)), (1.0, (0.86, 0.25, 0.08, 0.72))],
    )

    titles = {
        0.0:  "T = 0 h — Pre-Convective CI Readiness (0 dBZ Yet!)\nQ_CI pre-activates 2 km tiles along AB/SK dryline 2 h BEFORE storms fire",
        6.0:  "T = +6 h — Prairies Supercell / Derecho Outbreak\nStorms erupt 100% inside active 2 km cluster; Bunkers lead opens ahead",
        18.0: "T = +18 h — Ontario Transit & Lake-Effect Snow Onset\n2 km tiles track east & light up Lakes + 150 km downwind; AB coarsens to 6 km",
        30.0: "T = +30 h — Great Lakes LES + Atlantic Frontal Band\nActive 2 km tiles follow winter/coastal weather; entire West rests at 6 km",
    }

    cities = [
        ("Vancouver", 49.28, -123.12), ("Calgary", 51.04, -114.07),
        ("Saskatoon", 52.13, -106.67), ("Winnipeg", 49.90, -97.14),
        ("Thunder Bay", 48.38, -89.25), ("Toronto", 43.65, -79.38),
        ("Montreal", 45.50, -73.57), ("Halifax", 44.65, -63.58),
        ("Chicago", 41.88, -87.63), ("New York", 40.71, -74.01),
    ]

    hours_order = [0.0, 6.0, 18.0, 30.0]
    for ax, h in zip(axes.flat, hours_order):
        setup_map(ax, [-132.0, -56.0, 26.5, 64.0])
        snap = snaps[h]
        ts = snap["tile_state"]
        wf = evaluate_weather_fields(tg.proj, pxx, pyy, h)

        # Draw faint 6 km candidate tile lattice (every 2nd line to keep clean)
        for ix in range(0, tg.ntx + 1, 2):
            ys_l = np.linspace(tg.ty_edges[0], tg.ty_edges[-1], 40)
            xs_l = np.full_like(ys_l, tg.tx_edges[ix])
            la, lo = tg.proj.xy_to_latlon(xs_l, ys_l)
            ax.plot(lo, la, transform=ccrs.PlateCarree(), color="#94a3b8", lw=0.25, alpha=0.45, zorder=4.5)
        for iy in range(0, tg.nty + 1, 2):
            xs_l = np.linspace(tg.tx_edges[0], tg.tx_edges[-1], 40)
            ys_l = np.full_like(xs_l, tg.ty_edges[iy])
            la, lo = tg.proj.xy_to_latlon(xs_l, ys_l)
            ax.plot(lo, la, transform=ccrs.PlateCarree(), color="#94a3b8", lw=0.25, alpha=0.45, zorder=4.5)

        # Uniform 6 km core outline
        ax.plot(core_lons, core_lats, transform=ccrs.PlateCarree(), color="#1e3a5f", lw=1.7, ls="-", zorder=5)

        # Plot weather field (Pre-CI ingredients at T=0h, Radar dBZ / LES at T>0)
        if h == 0.0:
            ax.contourf(
                plons, plats, wf["q_ci"], levels=np.linspace(0.25, 0.90, 9),
                cmap=ci_cmap, transform=ccrs.PlateCarree(), zorder=5.5,
            )
        else:
            ax.contourf(
                plons, plats, wf["dbz"], levels=[15, 22, 30, 38, 46, 54, 65],
                cmap=dbz_cmap, transform=ccrs.PlateCarree(), zorder=5.5,
            )

        # Draw active 2 km AMR tiles by state!
        styles = {
            1: ("#7c3aed", "#5b21b6", 0.20, 0.70),  # Hysteresis cooldown (60 min retention)
            2: ("#f59e0b", "#b45309", 0.22, 0.85),  # 1-tile safety collar / Bunkers lead
            3: ("#dc2626", "#991b1b", 0.28, 1.05),  # Core Q-active 2 km tile
        }
        for j in range(tg.nty):
            for i in range(tg.ntx):
                st = int(ts[j, i])
                if st > 0:
                    fc, ec, al, lw = styles[st]
                    draw_tile_polygon(
                        ax, tg.proj,
                        tg.tx_edges[i], tg.tx_edges[i + 1],
                        tg.ty_edges[j], tg.ty_edges[j + 1],
                        fc=fc, ec=ec, lw=lw, alpha=al, z=6 + 0.1 * st,
                    )

        # Cities
        for cname, cla, clo in cities:
            ax.plot(clo, cla, marker="o", ms=2.8, color="#0f172a", mec="white", mew=0.4,
                    transform=ccrs.PlateCarree(), zorder=10)
            ax.annotate(
                cname, xy=(clo, cla), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                xytext=(4, 3), textcoords="offset points", fontsize=6.3, fontweight="bold",
                color="#0f172a", zorder=10.5,
            )

        # Telemetry badge
        ax.text(
            0.015, 0.025,
            f"Active 2 km Tiles : {snap['n_active']} / {snap['n_total']} ({snap['pct']:.1f}% of NA core)\n"
            f"Active 2 km Cells : {snap['cells_2km_m']:.1f} M  |  Est. BF16 VRAM : {snap['vram_gb']:.1f} GB\n"
            f"Compute Speedup   : ~{snap['speedup']:.0f}x faster than uniform 2 km North America",
            transform=ax.transAxes, fontsize=7.6, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#1e3a5f", alpha=0.93, lw=1.0),
            zorder=12,
        )
        ax.set_title(titles[h], fontsize=9.6, fontweight="bold", color="#0f172a", pad=7)

    handles = [
        Patch(facecolor="#dc2626", edgecolor="#991b1b", alpha=0.45, lw=1.3,
              label="Core Active 2 km Tile (Q >= 0.45: 48×48×60 @ 2 km, dt=12 s)"),
        Patch(facecolor="#f59e0b", edgecolor="#b45309", alpha=0.40, lw=1.2,
              label="1-Tile Safety Collar / Bunkers Lead (~96 km 2 km buffer)"),
        Patch(facecolor="#7c3aed", edgecolor="#5b21b6", alpha=0.35, lw=1.1,
              label="Hysteresis Cooldown Tile (60-min anti-chatter hold before coarsening)"),
        Line2D([0], [0], color="#1e3a5f", lw=1.8, label="North America Uniform 6 km Core (stretches to 12 km outer GDPS rim)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=2, frameon=True,
        facecolor="white", edgecolor="#cbd5e1", fontsize=8.8, bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "ECHO-AMR Visual Gridding Demo — Proactive Quality-Driven Dynamic 2 km Tiles on North America 6 → 12 km Domain",
        fontsize=13.5, fontweight="bold", color="#0f172a", y=0.985,
    )
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.075, top=0.915, wspace=0.04, hspace=0.16)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved 4-panel demo to: {out_path}")


def render_3to1_mesh_zoom(tg: TileGrid, snap_6h: dict, out_path: Path) -> None:
    """Microscopic close-up showing actual 6 km parent cells vs. 2 km fine cells & halo seams."""
    ts = snap_6h["tile_state"]
    s1x, s1y = snap_6h["s1_xy"]

    # Choose a 10 x 9 tile window centered on the T=+6h Prairies supercell cluster so the ENTIRE
    # active 2 km cluster + surrounding quiet 6 km parent grid are visible on all 4 sides!
    ic = int(np.argmin(np.abs(tg.tx_c - s1x)))
    jc = int(np.argmin(np.abs(tg.ty_c - s1y)))
    i_lo, i_hi = max(0, ic - 5), min(tg.ntx, ic + 6)
    j_lo, j_hi = max(0, jc - 5), min(tg.nty, jc + 5)

    x_min, x_max = tg.tx_edges[i_lo], tg.tx_edges[i_hi]
    y_min, y_max = tg.ty_edges[j_lo], tg.ty_edges[j_hi]

    # Work directly in projected LCC kilometers so cell geometry is razor-sharp!
    fig, ax = plt.subplots(figsize=(14.0, 10.0), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")

    # Smooth background radar dBZ inside zoomed window
    gx = np.linspace(x_min, x_max, 300)
    gy = np.linspace(y_min, y_max, 260)
    gxx, gyy = np.meshgrid(gx, gy)
    wf = evaluate_weather_fields(tg.proj, gxx, gyy, 6.0)
    dbz_cmap = LinearSegmentedColormap.from_list(
        "echo_dbz_z",
        [(0.0, (0.0, 0.0, 0.0, 0.0)), (0.25, (0.13, 0.72, 0.45, 0.55)),
         (0.55, (0.98, 0.82, 0.12, 0.72)), (0.80, (0.93, 0.28, 0.15, 0.82)),
         (1.0, (0.65, 0.05, 0.65, 0.90))],
    )
    cf = ax.contourf(
        (gxx - x_min) / 1e3, (gyy - y_min) / 1e3, wf["dbz"],
        levels=[15, 22, 30, 38, 46, 54, 62, 72], cmap=dbz_cmap, extend="max", zorder=3,
    )
    cbar = fig.colorbar(cf, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("Simulated Composite Reflectivity [dBZ]", fontsize=9.5, fontweight="bold")

    # 1. Draw actual 6 km parent grid cells everywhere in the window!
    lx_km = (x_max - x_min) / 1e3
    ly_km = (y_max - y_min) / 1e3
    for xk in np.arange(0.0, lx_km + 0.1, 6.0):
        ax.plot([xk, xk], [0.0, ly_km], color="#94a3b8", lw=0.45, alpha=0.75, zorder=1)
    for yk in np.arange(0.0, ly_km + 0.1, 6.0):
        ax.plot([0.0, lx_km], [yk, yk], color="#94a3b8", lw=0.45, alpha=0.75, zorder=1)

    # 2. Inside every ACTIVE tile, draw actual 2 km fine cells (3:1 integer subdivision!)
    #    (draw every 2 km line cleanly so the 3:1 density jump is unmistakable!)
    for j in range(j_lo, j_hi):
        for i in range(i_lo, i_hi):
            st = int(ts[j, i])
            x0 = (tg.tx_edges[i] - x_min) / 1e3
            x1 = (tg.tx_edges[i + 1] - x_min) / 1e3
            y0 = (tg.ty_edges[j] - y_min) / 1e3
            y1 = (tg.ty_edges[j + 1] - y_min) / 1e3
            if st > 0:
                bg = "#fee2e2" if st == 3 else ("#fef3c7" if st == 2 else "#ede9fe")
                ax.fill([x0, x1, x1, x0], [y0, y0, y1, y1], facecolor=bg, alpha=0.38, zorder=1.5)
                # Actual 2 km cell lines (48 per 96 km tile!)
                for x2 in np.arange(x0 + 2.0, x1 - 0.1, 2.0):
                    ax.plot([x2, x2], [y0, y1], color="#475569", lw=0.22, alpha=0.45, zorder=2)
                for y2 in np.arange(y0 + 2.0, y1 - 0.1, 2.0):
                    ax.plot([x0, x1], [y2, y2], color="#475569", lw=0.22, alpha=0.45, zorder=2)

    # 3. Highlight tile boundaries by coupling type:
    #    - Green dashed: Direct 2 km <-> 2 km fine neighbor halo (ZERO coarse interpolation!)
    #    - Deep orange solid: 6 km <-> 2 km Berger-Colella conservative refluxing rim
    for j in range(j_lo, j_hi):
        for i in range(i_lo, i_hi):
            st = int(ts[j, i])
            if st == 0:
                continue
            x0 = (tg.tx_edges[i] - x_min) / 1e3
            x1 = (tg.tx_edges[i + 1] - x_min) / 1e3
            y0 = (tg.ty_edges[j] - y_min) / 1e3
            y1 = (tg.ty_edges[j + 1] - y_min) / 1e3

            # Check 4 edges (left, right, bottom, top)
            edges = [
                (i - 1, j, [x0, x0], [y0, y1]),
                (i + 1, j, [x1, x1], [y0, y1]),
                (i, j - 1, [x0, x1], [y0, y0]),
                (i, j + 1, [x0, x1], [y1, y1]),
            ]
            for ni, nj, ex, ey in edges:
                nbr_active = (0 <= ni < tg.ntx) and (0 <= nj < tg.nty) and (ts[nj, ni] > 0)
                if nbr_active:
                    ax.plot(ex, ey, color="#15803d", lw=1.4, ls="--", zorder=5)
                else:
                    ax.plot(ex, ey, color="#c2410c", lw=2.6, ls="-", zorder=6)

    # Bunkers storm-motion vector & clear callouts
    sx_km = (s1x - x_min) / 1e3
    sy_km = (s1y - y_min) / 1e3
    ax.annotate(
        "", xy=(sx_km + 120.0, sy_km - 30.0), xytext=(sx_km, sy_km),
        arrowprops=dict(arrowstyle="-|>", color="#0f172a", lw=2.6, mutation_scale=16),
        zorder=8,
    )
    ax.text(
        sx_km + 65.0, sy_km - 42.0, "Bunkers Storm Motion\n(Pre-activates downwind 2 km tiles)",
        fontsize=8.2, fontweight="bold", color="#0f172a", ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#0f172a", alpha=0.92),
        zorder=9,
    )

    ax.text(
        18.0, ly_km - 18.0,
        "Quiet 6 km Parent Grid\n(dt = 36 s, exact 3:1 alignment)",
        fontsize=8.4, fontweight="bold", color="#334155", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f1f5f9", edgecolor="#64748b", alpha=0.95),
        zorder=9,
    )

    ax.set_xlim(0, lx_km)
    ax.set_ylim(0, ly_km)
    ax.set_aspect("equal")
    ax.set_xlabel("Projected LCC West → East Distance [km]  (1 parent cell = 6 km | 1 active tile = 96 km = 48×48 @ 2 km)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Projected LCC South → North Distance [km]", fontsize=9.5, fontweight="bold")
    ax.set_title(
        "ECHO-AMR 3:1 Mesh Anatomy Close-Up (T = +6 h Prairies Supercell Cluster)\n"
        "Actual 6 km Parent Cells vs. 2 km Active Tile Cells — Seamless 2 km↔2 km Interior + ~96 km Safety Collar",
        fontsize=11.5, fontweight="bold", color="#0f172a", pad=10,
    )

    legend_handles = [
        Line2D([0], [0], color="#c2410c", lw=2.6, ls="-",
               label="6 km ↔ 2 km Berger–Colella Refluxing Rim (time-interp prolongation + exact flux conservation)"),
        Line2D([0], [0], color="#15803d", lw=1.6, ls="--",
               label="Direct 2 km ↔ 2 km Tile Halo (zero coarse interpolation inside active storm clusters)"),
        Patch(facecolor="#fee2e2", edgecolor="#475569", lw=0.6, label="Core Q-Active 2 km Tile (48×48 @ 2 km, dt = 12 s)"),
        Patch(facecolor="#fef3c7", edgecolor="#475569", lw=0.6, label="1-Tile Safety Collar / Downwind Lead (~96 km 2 km buffer)"),
        Patch(facecolor="#ede9fe", edgecolor="#475569", lw=0.6, label="Hysteresis Cooldown 2 km Tile (60-min anti-chatter hold)"),
        Patch(facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.8, label="Quiet 6 km Parent Cells (dt = 36 s, 0 extra 2 km cost)"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved 3:1 mesh anatomy zoom to: {out_path}")


def main() -> None:
    tg = build_north_america_tiles()
    print(f"North America 3:1 Tile Array: {tg.ntx} x {tg.nty} = {tg.ntx * tg.nty} candidate 96x96 km tiles "
          f"(each tile = 48x48x60 @ 2 km)")
    snaps = run_tile_hysteresis_simulation(tg, [0.0, 6.0, 18.0, 30.0])

    out_dir = Path(__file__).resolve().parent
    render_4panel_storyboard(tg, snaps, out_dir / "adaptive_grid_demo.png")
    render_3to1_mesh_zoom(tg, snaps[6.0], out_dir / "adaptive_grid_zoom.png")


if __name__ == "__main__":
    main()
