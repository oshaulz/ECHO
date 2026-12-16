#!/usr/bin/env python3
"""Render a crisp 3D Orthographic Globe map of ECHO's continental 2 km coverage area."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import urllib.request
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import LambertConformalProjection, PRESETS  # noqa: E402
from plot_branding import draw_branded_header  # noqa: E402

_NE50M_BASES = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson",
    "https://cdn.jsdelivr.net/gh/nvkelso/natural-earth-vector@master/geojson",
)


def _ensure_ne_geojson(fname: str, cache_dir: Path, timeout: int = 25) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / fname
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    last_err: Exception | None = None
    for base in _NE50M_BASES:
        url = f"{base}/{fname}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ECHO-Globe/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) > 1000:
                tmp = dst.with_suffix(".geojson.part")
                tmp.write_bytes(data)
                tmp.replace(dst)
                return dst
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {fname}: {last_err}")


def _iter_rings(geom: dict[str, Any]) -> list[np.ndarray]:
    gtype = geom.get("type", "")
    coords = geom.get("coordinates", [])
    out: list[np.ndarray] = []
    if gtype == "LineString":
        if len(coords) >= 2:
            out.append(np.asarray(coords, dtype=np.float64))
    elif gtype == "MultiLineString":
        for line in coords:
            if len(line) >= 2:
                out.append(np.asarray(line, dtype=np.float64))
    elif gtype == "Polygon":
        for ring in coords:
            if len(ring) >= 3:
                out.append(np.asarray(ring, dtype=np.float64))
    elif gtype == "MultiPolygon":
        for poly in coords:
            for ring in poly:
                if len(ring) >= 3:
                    out.append(np.asarray(ring, dtype=np.float64))
    return out


def _ortho_forward(lat_deg: np.ndarray, lon_deg: np.ndarray, lat0_deg: float, lon0_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    lat0 = math.radians(lat0_deg)
    lon0 = math.radians(lon0_deg)
    dlon = lon - lon0
    clat = np.cos(lat)
    slat = np.sin(lat)
    clat0 = math.cos(lat0)
    slat0 = math.sin(lat0)
    x = clat * np.sin(dlon)
    y = clat0 * slat - slat0 * clat * np.cos(dlon)
    z = slat0 * slat + clat0 * clat * np.cos(dlon)
    return x, y, z


def _clip_polyline_ortho(lat_deg: np.ndarray, lon_deg: np.ndarray, lat0_deg: float, lon0_deg: float) -> list[np.ndarray]:
    """Project (lat, lon) polyline onto front hemisphere (z >= 0) with exact horizon crossings."""
    x, y, z = _ortho_forward(lat_deg, lon_deg, lat0_deg, lon0_deg)
    if np.all(z < 0.0):
        return []
    if np.all(z >= 0.0):
        return [np.column_stack((x, y))]

    segs: list[np.ndarray] = []
    cur: list[tuple[float, float]] = []
    n = len(z)
    for k in range(n):
        zk = float(z[k])
        if zk >= 0.0:
            if k > 0 and float(z[k - 1]) < 0.0:
                t = -float(z[k - 1]) / (zk - float(z[k - 1]))
                xh = float(x[k - 1]) + t * (float(x[k]) - float(x[k - 1]))
                yh = float(y[k - 1]) + t * (float(y[k]) - float(y[k - 1]))
                rn = math.hypot(xh, yh)
                if rn > 1e-9:
                    cur.append((xh / rn, yh / rn))
            cur.append((float(x[k]), float(y[k])))
        else:
            if k > 0 and float(z[k - 1]) >= 0.0:
                t = float(z[k - 1]) / (float(z[k - 1]) - zk)
                xh = float(x[k - 1]) + t * (float(x[k]) - float(x[k - 1]))
                yh = float(y[k - 1]) + t * (float(y[k]) - float(y[k - 1]))
                rn = math.hypot(xh, yh)
                if rn > 1e-9:
                    cur.append((xh / rn, yh / rn))
                if len(cur) >= 2:
                    segs.append(np.asarray(cur, dtype=np.float64))
                cur = []
    if len(cur) >= 2:
        segs.append(np.asarray(cur, dtype=np.float64))
    return segs


def _rasterize_land_lakes(land_gj: Path, lakes_gj: Path, w: int = 3600, h: int = 1800) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize Natural Earth land & lakes into crisp equirectangular masks for artifact-free globe shading."""
    def _draw_mask(path: Path) -> np.ndarray:
        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        data = json.loads(path.read_text())
        for feat in data.get("features", []):
            geom = feat.get("geometry") or {}
            gtype = geom.get("type", "")
            polys = [geom.get("coordinates", [])] if gtype == "Polygon" else (
                geom.get("coordinates", []) if gtype == "MultiPolygon" else []
            )
            for poly in polys:
                for idx_r, ring in enumerate(poly):
                    if len(ring) < 3:
                        continue
                    pts = [((pt[0] + 180.0) * (w / 360.0), (90.0 - pt[1]) * (h / 180.0)) for pt in ring]
                    draw.polygon(pts, fill=1 if idx_r == 0 else 0)
        return np.asarray(img, dtype=np.uint8)

    return _draw_mask(land_gj), _draw_mask(lakes_gj)


def _render_shaded_globe_rgba(
    land_mask: np.ndarray,
    lake_mask: np.ndarray,
    lat0_deg: float,
    lon0_deg: float,
    res: int = 1600,
) -> np.ndarray:
    """Inverse-orthographic 3D lit RGBA sphere (ocean, landmass, lakes, subtle limb darkening)."""
    lin = np.linspace(-1.0, 1.0, res, dtype=np.float64)
    xg, yg = np.meshgrid(lin, lin)
    r2 = xg * xg + yg * yg
    inside = r2 <= 1.0
    zg = np.zeros_like(xg)
    zg[inside] = np.sqrt(np.maximum(0.0, 1.0 - r2[inside]))

    lat0 = math.radians(lat0_deg)
    lon0 = math.radians(lon0_deg)
    clat0, slat0 = math.cos(lat0), math.sin(lat0)

    rgba = np.zeros((res, res, 4), dtype=np.float32)

    xi = xg[inside]
    yi = yg[inside]
    zi = zg[inside]
    rho = np.hypot(xi, yi)
    c = np.arcsin(np.clip(rho, 0.0, 1.0))
    sinc = np.sin(c)
    cosc = np.cos(c)

    lat = np.where(rho > 1e-12, np.arcsin(np.clip(cosc * slat0 + (yi * sinc * clat0) / np.maximum(rho, 1e-12), -1.0, 1.0)), lat0)
    lon = lon0 + np.arctan2(xi * sinc, np.maximum(rho, 1e-12) * clat0 * cosc - yi * slat0 * sinc)
    lon_deg = ((np.rad2deg(lon) + 180.0) % 360.0) - 180.0
    lat_deg = np.rad2deg(lat)

    h_m, w_m = land_mask.shape
    ix = np.clip(((lon_deg + 180.0) * (w_m / 360.0)).astype(np.int32), 0, w_m - 1)
    iy = np.clip(((90.0 - lat_deg) * (h_m / 180.0)).astype(np.int32), 0, h_m - 1)
    is_land = (land_mask[iy, ix] > 0) & (lake_mask[iy, ix] == 0)

    # Gentle upper-left directional key light + soft spherical limb shading
    lx, ly, lz = -0.28, 0.35, 0.893
    ndotl = np.clip(xi * lx + yi * ly + zi * lz, 0.0, 1.0)
    limb = np.power(np.clip(zi, 0.0, 1.0), 0.32)
    shade = 0.84 + 0.16 * (0.55 * ndotl + 0.45 * limb)

    # Soft ocean blue (#EBF2F8 center -> #CFE0EE limb) & warm-gray land (#F5F6F8 -> #E3E7EC limb)
    ocean_hi = np.array([0.922, 0.949, 0.973], dtype=np.float64)
    ocean_lo = np.array([0.812, 0.878, 0.933], dtype=np.float64)
    land_hi  = np.array([0.961, 0.965, 0.973], dtype=np.float64)
    land_lo  = np.array([0.890, 0.902, 0.918], dtype=np.float64)

    t_limb = np.clip(1.0 - limb, 0.0, 1.0)[:, None]
    col_ocean = ocean_hi * (1.0 - t_limb) + ocean_lo * t_limb
    col_land  = land_hi * (1.0 - t_limb) + land_lo * t_limb
    col = np.where(is_land[:, None], col_land, col_ocean) * shade[:, None]

    # Subtle anti-aliased atmospheric halo right near limb
    rgba[inside, :3] = np.clip(col, 0.0, 1.0).astype(np.float32)
    rgba[inside, 3] = 1.0
    return rgba


def _lcc_perimeter(
    nx: int, ny: int, dx: float, dy: float,
    ref_lat: float, ref_lon: float, truelat1: float, truelat2: float,
    n_per_edge: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    proj = LambertConformalProjection(ref_lat, ref_lon, truelat1, truelat2)
    hx = 0.5 * nx * dx
    hy = 0.5 * ny * dy
    xs = np.concatenate([
        np.linspace(-hx, hx, n_per_edge, endpoint=False),
        np.full(n_per_edge, hx),
        np.linspace(hx, -hx, n_per_edge, endpoint=False),
        np.full(n_per_edge, -hx),
        np.array([-hx]),
    ])
    ys = np.concatenate([
        np.full(n_per_edge, -hy),
        np.linspace(-hy, hy, n_per_edge, endpoint=False),
        np.full(n_per_edge, hy),
        np.linspace(hy, -hy, n_per_edge, endpoint=False),
        np.array([-hy]),
    ])
    return proj.xy_to_latlon(xs, ys)


def _echo_domain_perimeter(preset_name: str, n_per_edge: int = 200) -> tuple[np.ndarray, np.ndarray]:
    p = PRESETS[preset_name]
    return _lcc_perimeter(p.nx, p.ny, p.dx, p.dy, p.ref_lat, p.ref_lon, p.truelat1, p.truelat2, n_per_edge)


def _hrrr_conus_perimeter(n_per_edge: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Exact NOAA operational HRRR 3 km CONUS LCC perimeter (1799x1059, SW 21.138123N, -122.719528E)."""
    proj = LambertConformalProjection(38.5, -97.5, 38.5, 38.5)
    x0, y0 = proj.latlon_to_xy(np.array([21.138123]), np.array([-122.719528]))
    x_sw, y_sw = float(x0[0]), float(y0[0])
    x_ne = x_sw + 1798.0 * 3000.0
    y_ne = y_sw + 1058.0 * 3000.0
    xs = np.concatenate([
        np.linspace(x_sw, x_ne, n_per_edge, endpoint=False),
        np.full(n_per_edge, x_ne),
        np.linspace(x_ne, x_sw, n_per_edge, endpoint=False),
        np.full(n_per_edge, x_sw),
        np.array([x_sw]),
    ])
    ys = np.concatenate([
        np.full(n_per_edge, y_sw),
        np.linspace(y_sw, y_ne, n_per_edge, endpoint=False),
        np.full(n_per_edge, y_ne),
        np.linspace(y_ne, y_sw, n_per_edge, endpoint=False),
        np.array([y_sw]),
    ])
    return proj.xy_to_latlon(xs, ys)


def _load_clipped_lines(path: Path, lat0: float, lon0: float) -> list[np.ndarray]:
    data = json.loads(path.read_text())
    segs: list[np.ndarray] = []
    for feat in data.get("features", []):
        geom = feat.get("geometry") or {}
        for ring in _iter_rings(geom):
            segs.extend(_clip_polyline_ortho(ring[:, 1], ring[:, 0], lat0, lon0))
    return segs


def main() -> None:
    prep_dir = Path(__file__).resolve().parent
    repo_root = prep_dir.parent
    ap = argparse.ArgumentParser(description="Render 3D Orthographic Globe of ECHO 2 km coverage")
    ap.add_argument("--region", choices=("na", "europe"), default="na")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ne-cache", default=str(prep_dir / ".ne50m_cache"))
    ap.add_argument("--lat0", type=float, default=None)
    ap.add_argument("--lon0", type=float, default=None)
    args = ap.parse_args()

    is_eu = (args.region == "europe")
    lat0 = args.lat0 if args.lat0 is not None else (51.0 if is_eu else 43.0)
    lon0 = args.lon0 if args.lon0 is not None else (14.0 if is_eu else -92.0)
    out_default = str(
        repo_root / "viz_na" / (
            "echo_coverage_globe_europe.png" if is_eu else "echo_coverage_globe.png"
        )
    )
    out_str = args.out if args.out else out_default

    cache_dir = Path(args.ne_cache)
    land_p  = _ensure_ne_geojson("ne_50m_land.geojson", cache_dir)
    lakes_p = _ensure_ne_geojson("ne_50m_lakes.geojson", cache_dir)
    coast_p = _ensure_ne_geojson("ne_50m_coastline.geojson", cache_dir)
    admin0_p = _ensure_ne_geojson("ne_50m_admin_0_boundary_lines_land.geojson", cache_dir)
    admin1_p = _ensure_ne_geojson("ne_50m_admin_1_states_provinces_lines.geojson", cache_dir)

    land_mask, lake_mask = _rasterize_land_lakes(land_p, lakes_p)
    globe_rgba = _render_shaded_globe_rgba(land_mask, lake_mask, lat0, lon0, res=1600)

    # 2000x2000 pure white canvas (10x10 in @ 200 DPI)
    fig = plt.figure(figsize=(10.0, 10.0), dpi=200, facecolor="#FFFFFF")
    ax = fig.add_axes([0.05, 0.04, 0.90, 0.87], facecolor="#FFFFFF")
    ax.set_aspect("equal")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.axis("off")

    # Subtle outer drop shadow / atmospheric limb ring + shaded globe sphere
    ax.add_patch(Circle((0.0, 0.0), 1.008, facecolor="none", edgecolor="#D8E3EE", linewidth=3.5, zorder=1))
    ax.imshow(globe_rgba, extent=(-1.0, 1.0, -1.0, 1.0), origin="lower", interpolation="bilinear", zorder=2)

    # Subtle 15-degree graticule clipped cleanly to front hemisphere
    grat_segs: list[np.ndarray] = []
    for lat_g in range(-75, 90, 15):
        lons = np.linspace(-180.0, 180.0, 361)
        grat_segs.extend(_clip_polyline_ortho(np.full_like(lons, float(lat_g)), lons, lat0, lon0))
    for lon_g in range(-180, 180, 15):
        lats = np.linspace(-89.5, 89.5, 181)
        grat_segs.extend(_clip_polyline_ortho(lats, np.full_like(lats, float(lon_g)), lat0, lon0))
    ax.add_collection(LineCollection(grat_segs, colors="#C6D4E1", linewidths=0.45, alpha=0.55, zorder=3))

    # Crisp Natural Earth vector borders & coastlines
    for gj_p, col, lw, zo in (
        (admin1_p, "#BAC2CC", 0.45, 4),
        (admin0_p, "#99A3AE", 0.70, 5),
        (lakes_p,  "#6E7781", 0.55, 6),
        (coast_p,  "#6E7781", 0.75, 6),
    ):
        segs = _load_clipped_lines(gj_p, lat0, lon0)
        if segs:
            ax.add_collection(LineCollection(segs, colors=col, linewidths=lw, zorder=zo))

    # Crisp globe rim
    ax.add_patch(Circle((0.0, 0.0), 1.0, facecolor="none", edgecolor="#8A99A8", linewidth=1.1, zorder=7))

    if is_eu:
        # Exact 6,400 x 5,120 km (3200x2560x60, 2 km) ECHO domain centered on Europe
        dom_lat, dom_lon = _lcc_perimeter(3200, 2560, 2000.0, 2000.0, 51.0, 14.0, 42.0, 60.0, n_per_edge=200)
        dom_x, dom_y, dom_z = _ortho_forward(dom_lat, dom_lon, lat0, lon0)
        assert np.all(dom_z > 0.0), f"ECHO Europe domain clipped back hemisphere: min z={dom_z.min():.3f}"
        ax.add_patch(Polygon(np.column_stack((dom_x, dom_y)), closed=True, facecolor=(0.0, 0.48, 1.0, 0.16), edgecolor="none", zorder=8))
        ax.plot(dom_x, dom_y, color="#0066CC", linewidth=2.5, solid_joinstyle="round", zorder=11)

        # Reference: DWD ICON-D2 (~1,200 x 1,100 km, 2.2 km) centered over Germany (51.0N, 10.5E)
        d2_lat, d2_lon = _lcc_perimeter(545, 500, 2200.0, 2200.0, 51.0, 10.5, 48.0, 54.0, n_per_edge=200)
        d2_x, d2_y, d2_z = _ortho_forward(d2_lat, d2_lon, lat0, lon0)
        assert np.all(d2_z > 0.0), f"ICON-D2 clipped back hemisphere: min z={d2_z.min():.3f}"
        ax.plot(d2_x, d2_y, color="#D9534F", linewidth=1.6, linestyle="--", dashes=(5.0, 3.0), zorder=10)

        title_txt = "ECHO 2 km · European Equivalent Coverage"
        lon_hem = "E" if lon0 >= 0 else "W"
        sub_txt = f"3D Orthographic  ({lat0:.0f}°N, {abs(lon0):.0f}°{lon_hem})"
        handles = [
            Patch(facecolor=(0.0, 0.48, 1.0, 0.16), edgecolor="#0066CC", linewidth=2.2,
                  label="ECHO 2 km Single-H100 Domain\n3200×2560×60  (6,400×5,120 km)"),
            Line2D([0], [0], color="#D9534F", linewidth=1.6, linestyle="--",
                   label="DWD ICON-D2 2.2 km\n~1,200×1,100 km  (reference)"),
        ]
    else:
        # 1. Exact ECHO Continental Domain (hrrr_hrdps_2km: 3200x2560, 2 km, 6400x5120 km)
        dom_lat, dom_lon = _echo_domain_perimeter("hrrr_hrdps_2km", n_per_edge=200)
        dom_x, dom_y, dom_z = _ortho_forward(dom_lat, dom_lon, lat0, lon0)
        assert np.all(dom_z > 0.0), f"ECHO domain clipped back hemisphere: min z={dom_z.min():.3f}"
        ax.add_patch(Polygon(np.column_stack((dom_x, dom_y)), closed=True, facecolor=(0.0, 0.48, 1.0, 0.16), edgecolor="none", zorder=8))
        ax.plot(dom_x, dom_y, color="#0066CC", linewidth=2.5, solid_joinstyle="round", zorder=11)

        # 2. Scale Reference: NOAA HRRR 3 km CONUS (1799x1059)
        hr_lat, hr_lon = _hrrr_conus_perimeter(n_per_edge=200)
        hr_x, hr_y, hr_z = _ortho_forward(hr_lat, hr_lon, lat0, lon0)
        assert np.all(hr_z > 0.0), f"HRRR domain clipped back hemisphere: min z={hr_z.min():.3f}"
        ax.plot(hr_x, hr_y, color="#D9534F", linewidth=1.6, linestyle="--", dashes=(5.0, 3.0), zorder=10)

        # 3. Scale Reference: ECHO great_lakes_2km (720x480, 2 km)
        gl_lat, gl_lon = _echo_domain_perimeter("great_lakes_2km", n_per_edge=200)
        gl_x, gl_y, gl_z = _ortho_forward(gl_lat, gl_lon, lat0, lon0)
        assert np.all(gl_z > 0.0), f"Great Lakes domain clipped back hemisphere: min z={gl_z.min():.3f}"
        ax.plot(gl_x, gl_y, color="#10B981", linewidth=1.6, linestyle=":", zorder=10)

        title_txt = "ECHO 2 km · Continental Model Coverage"
        sub_txt = f"3D Orthographic  ({lat0:.0f}°N, {abs(lon0):.0f}°W)"
        handles = [
            Patch(facecolor=(0.0, 0.48, 1.0, 0.16), edgecolor="#0066CC", linewidth=2.2,
                  label="ECHO Continental 2 km\n3200×2560×60  (6,400×5,120 km)"),
            Line2D([0], [0], color="#D9534F", linewidth=1.6, linestyle="--",
                   label="NOAA HRRR 3 km CONUS\n1799×1059  (reference)"),
            Line2D([0], [0], color="#10B981", linewidth=1.6, linestyle=":",
                   label="ECHO Great Lakes 2 km\n720×480×60  (1,440×960 km)"),
        ]

    # Minimal clean top header bar with ECHO logo top-left
    draw_branded_header(
        fig,
        title_txt.replace("ECHO ", ""),
        sub_txt,
        y_center=0.950,
        logo_x=0.032,
        logo_height=0.048,
        title_fontsize=15.0,
        right_fontsize=10.5,
        text_dark="#111827",
        text_muted="#6B7280",
    )

    # Compact minimal left-side legend (thin 0.6 pt neutral frame, pure white fill)
    leg = ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.95,
        edgecolor="#9EA5AE",
        fontsize=9.2,
        labelspacing=0.85,
        handlelength=2.2,
        borderpad=0.75,
    )
    leg.get_frame().set_linewidth(0.6)
    leg.set_zorder(15)

    out_path = Path(out_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)

    print(
        f"GLOBE_OK: {out_path} ({out_path.stat().st_size // 1024} KB) | "
        f"region={args.region} lat=[{dom_lat.min():.2f}, {dom_lat.max():.2f}] "
        f"lon=[{dom_lon.min():.2f}, {dom_lon.max():.2f}] min_z={dom_z.min():.3f}"
    )


if __name__ == "__main__":
    main()
