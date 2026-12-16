#!/usr/bin/env python3
"""Minimal CMRA-style animated GIF generator & hotspot diagnostics for ECHO forecasts.

Single-pane, pure-white (#FFFFFF) layout with slim left-hand colorbar, real Natural Earth
50m vector coastlines/lakes/states/provinces/country borders projected into ECHO's exact
Lambert Conformal grid (zero cartopy dependency, zero cartoon fallback), minimal top header,
and smooth low-end alpha ramps:
  1. na_dbz.gif       — Composite Reflectivity (0..75 dBZ, <6 transparent, 6..16 alpha ramp)
  2. na_t2m.gif       — 2 m Temperature (-35..+30 C) with thin dashed 0 C isotherm
  3. na_wind_mslp.gif — 10 m Wind Speed (0..30 m/s, smooth low-wind ramp) + 4 hPa MSLP isobars
  4. na_precip.gif    — Total Accumulated Precipitation (mm, <0.25 transparent, 0.25..1.5 ramp)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
from typing import Any
from urllib.request import urlopen
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import LambertConformalProjection
from plot_branding import draw_branded_header

try:
    from netCDF4 import Dataset
except ImportError:
    Dataset = None

try:
    from PIL import Image
except ImportError:
    Image = None

# Continuous CMRA/NWS-style radar palette (0..75 dBZ)
_DBZ_CMAP = LinearSegmentedColormap.from_list(
    "echo_dbz",
    [
        (0.00, "#7ee8fa"),
        (0.16, "#2eb8ff"),
        (0.28, "#1864eb"),
        (0.40, "#12c93c"),
        (0.50, "#008f24"),
        (0.60, "#f5e61b"),
        (0.70, "#ff9100"),
        (0.80, "#e61919"),
        (0.90, "#b8009e"),
        (1.00, "#ff8ae2"),
    ],
    N=256,
)

# Clean minimal QPF precipitation palette (0..75 mm)
_QPF_CMAP = LinearSegmentedColormap.from_list(
    "echo_qpf",
    [
        (0.00, "#c8f2c2"),
        (0.06, "#58c460"),
        (0.16, "#1f9d55"),
        (0.30, "#3b9eff"),
        (0.48, "#1d4ed8"),
        (0.68, "#9333ea"),
        (0.85, "#e11d48"),
        (1.00, "#7f1d1d"),
    ],
    N=256,
)

# Clean minimal wind-speed palette (0..30 m/s) on white
_WIND_CMAP = LinearSegmentedColormap.from_list(
    "echo_wind",
    [
        (0.00, "#e0f2fe"),
        (0.20, "#7dd3fc"),
        (0.40, "#34d399"),
        (0.58, "#facc15"),
        (0.76, "#f97316"),
        (0.90, "#dc2626"),
        (1.00, "#7e22ce"),
    ],
    N=256,
)

_COAST_GRAY = "#7A828C"
_STATE_GRAY = "#B8BFC8"
_FRAME_GRAY = "#9EA5AE"
_TEXT_DARK = "#111827"
_TEXT_MUTED = "#4B5563"

_NE50M_LAYERS: tuple[tuple[str, str, float, int], ...] = (
    ("ne_50m_admin_1_states_provinces_lines.geojson", _STATE_GRAY, 0.45, 5),
    ("ne_50m_admin_0_boundary_lines_land.geojson",    _COAST_GRAY, 0.65, 6),
    ("ne_50m_lakes.geojson",                          _COAST_GRAY, 0.60, 6),
    ("ne_50m_coastline.geojson",                      _COAST_GRAY, 0.70, 6),
)
_NE50M_MIRRORS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson",
    "https://cdn.jsdelivr.net/gh/nvkelso/natural-earth-vector@master/geojson",
)


def _pool2d(arr: np.ndarray, stride: int, mode: str = "mean") -> np.ndarray:
    if stride <= 1:
        return arr
    ny, nx = arr.shape
    ny_c = (ny // stride) * stride
    nx_c = (nx // stride) * stride
    blk = arr[:ny_c, :nx_c].reshape(ny_c // stride, stride, nx_c // stride, stride)
    return np.nanmax(blk, axis=(1, 3)) if mode == "max" else np.nanmean(blk, axis=(1, 3))


def _parse_init_utc(nc: Any) -> datetime | None:
    s = str(getattr(nc, "valid_time_init_utc", "")).strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def _ensure_ne50m_geojson(fname: str, cache_dir: Path, timeout: int = 25) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / fname
    if dst.exists() and dst.stat().st_size > 4096:
        return dst
    last_err: Exception | None = None
    for base in _NE50M_MIRRORS:
        url = f"{base}/{fname}"
        try:
            with urlopen(url, timeout=timeout) as r:
                data = r.read()
            if len(data) > 4096:
                tmp = dst.with_suffix(".geojson.part")
                tmp.write_bytes(data)
                tmp.replace(dst)
                return dst
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not download Natural Earth 50m layer {fname}: {last_err}")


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


def build_projected_map_layers(
    proj: LambertConformalProjection,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    stride: int,
    cache_dir: Path,
) -> list[tuple[list[np.ndarray], str, float, int]]:
    """Project real Natural Earth 50m coastlines, lakes, states/provinces & borders into ECHO pixel coords."""
    nx_d = nx // stride if stride > 1 else nx
    ny_d = ny // stride if stride > 1 else ny
    half_lx = 0.5 * nx * dx
    half_ly = 0.5 * ny * dy
    inv_dx = 1.0 / (dx * max(1, stride))
    inv_dy = 1.0 / (dy * max(1, stride))
    pad = max(nx_d, ny_d) * 0.15
    jump_lim = max(nx_d, ny_d) * 0.12

    layers_out: list[tuple[list[np.ndarray], str, float, int]] = []
    for fname, color, lw, zord in _NE50M_LAYERS:
        p = _ensure_ne50m_geojson(fname, cache_dir)
        gj = json.loads(p.read_text(encoding="utf-8"))
        segs: list[np.ndarray] = []
        for feat in gj.get("features", []):
            geom = feat.get("geometry")
            if not geom:
                continue
            for pts in _extract_geojson_rings(geom):
                lons = pts[:, 0]
                lats = pts[:, 1]
                # Fast northern-hemisphere prefilter
                if float(np.max(lats)) < 5.0 or float(np.min(lats)) > 86.0:
                    continue
                xm, ym = proj.latlon_to_xy(lats, lons)
                px = (xm + half_lx) * inv_dx - 0.5
                py = (ym + half_ly) * inv_dy - 0.5
                if (
                    float(np.max(px)) < -pad or float(np.min(px)) > nx_d + pad
                    or float(np.max(py)) < -pad or float(np.min(py)) > ny_d + pad
                ):
                    continue
                # Split on projection wrap jumps
                dpx = np.diff(px)
                dpy = np.diff(py)
                breaks = np.where((dpx * dpx + dpy * dpy) > (jump_lim * jump_lim))[0] + 1
                if len(breaks) == 0:
                    segs.append(np.column_stack([px, py]))
                else:
                    for chunk in np.split(np.column_stack([px, py]), breaks):
                        if len(chunk) >= 2:
                            segs.append(chunk)
        layers_out.append((segs, color, lw, zord))
    return layers_out


def _to_rgba_with_alpha_ramp(
    arr: np.ndarray,
    cmap: Any,
    vmin: float,
    vmax: float,
    alpha_lo: float,
    alpha_hi: float,
    min_alpha: float = 0.0,
) -> np.ndarray:
    norm = np.clip((arr - vmin) / max(1.0e-9, vmax - vmin), 0.0, 1.0)
    rgba = cmap(norm)
    ramp = np.clip((arr - alpha_lo) / max(1.0e-9, alpha_hi - alpha_lo), 0.0, 1.0)
    alpha = min_alpha + (1.0 - min_alpha) * ramp
    alpha = np.where(np.isfinite(arr), alpha, 0.0)
    rgba[..., 3] = alpha
    return rgba


def _fig_to_pil(fig: plt.Figure, dpi: int) -> Any:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#FFFFFF")
    buf.seek(0)
    im = Image.open(buf).convert("RGBA")
    im.load()
    return im


def _save_gif(frames: list[Any], out_path: Path, duration_ms: int = 750) -> None:
    if not frames:
        return
    if Image is not None:
        pal_frames = [f.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=256) for f in frames]
        pal_frames[0].save(
            str(out_path),
            save_all=True,
            append_images=pal_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
    else:
        import imageio.v2 as imageio
        imageio.mimsave(str(out_path), [np.asarray(f) for f in frames], duration=duration_ms / 1000.0, loop=0)


def print_hotspot_diagnostics(nc: Any) -> None:
    """Print full-resolution (t, j, i, lat, lon, h_topo) hotspot locations for precip/dBZ/w/wind/T2m."""
    times_s = np.asarray(nc.variables["time_s"][:], dtype=np.float64)
    lat = np.asarray(nc.variables["lat"][:], dtype=np.float32) if "lat" in nc.variables else None
    lon = np.asarray(nc.variables["lon"][:], dtype=np.float32) if "lon" in nc.variables else None
    topo = np.asarray(nc.variables["h_topo"][:], dtype=np.float32) if "h_topo" in nc.variables else None
    lm = np.asarray(nc.variables["land_mask"][:], dtype=np.float32) if "land_mask" in nc.variables else None

    def _loc(j: int, i: int) -> str:
        parts = [f"j={j},i={i}"]
        if lat is not None and lon is not None:
            parts.append(f"({float(lat[j, i]):.2f}N,{float(lon[j, i]):.2f}E)")
        if topo is not None:
            parts.append(f"h={float(topo[j, i]):.0f}m")
        if lm is not None:
            parts.append("land" if float(lm[j, i]) >= 0.5 else "water")
        return " ".join(parts)

    print("=== Full-Resolution Forecast Hotspot Diagnostics ===", flush=True)
    prev_p: np.ndarray | None = None
    for ti, ts in enumerate(times_s):
        lh = ts / 3600.0
        segs = [f"t={ti} (+{lh:.1f}h):"]
        if "precip_total_mean" in nc.variables:
            p = np.asarray(nc.variables["precip_total_mean"][ti], dtype=np.float32)
            j, i = divmod(int(np.nanargmax(p)), p.shape[1])
            segs.append(f"max_precip={float(p[j, i]):.1f}mm @{_loc(j, i)}")
            if prev_p is not None:
                dp = p - prev_p
                dj, di = divmod(int(np.nanargmax(dp)), dp.shape[1])
                segs.append(f"max_dPrecip={float(dp[dj, di]):.1f}mm @{_loc(dj, di)}")
            prev_p = p
        if "dbz_comp_mean" in nc.variables:
            dbz = np.asarray(nc.variables["dbz_comp_mean"][ti], dtype=np.float32)
            j, i = divmod(int(np.nanargmax(dbz)), dbz.shape[1])
            segs.append(f"max_dBZ={float(dbz[j, i]):.1f} @{_loc(j, i)}")
        if "swath_w_up_max" in nc.variables:
            wup = np.asarray(nc.variables["swath_w_up_max"][ti], dtype=np.float32)
            j, i = divmod(int(np.nanargmax(wup)), wup.shape[1])
            segs.append(f"max_w_up={float(wup[j, i]):.1f}m/s @{_loc(j, i)}")
        if "wind10m_mean" in nc.variables:
            w10 = np.asarray(nc.variables["wind10m_mean"][ti], dtype=np.float32)
            segs.append(f"max_w10={float(np.nanmax(w10)):.1f}m/s")
        if "t2m_mean" in nc.variables:
            t2 = np.asarray(nc.variables["t2m_mean"][ti], dtype=np.float32) - 273.15
            segs.append(f"T2m=[{float(np.nanmin(t2)):.1f},{float(np.nanmax(t2)):.1f}]C")
        print("  " + " | ".join(segs), flush=True)


def generate_gifs(
    forecast_nc: str | Path,
    out_dir: str | Path,
    stride: int | None = None,
    dpi: int = 120,
    duration_ms: int = 750,
    prefix: str = "na",
    save_last_png: bool = True,
    ne_cache_dir: str | Path | None = None,
) -> list[Path]:
    if Dataset is None:
        raise RuntimeError("netCDF4 package is required for make_gifs.py")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(ne_cache_dir) if ne_cache_dir is not None else (Path(__file__).resolve().parent / ".ne50m_cache")
    written: list[Path] = []

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "axes.edgecolor": _FRAME_GRAY,
        "axes.linewidth": 0.6,
    })

    with Dataset(str(forecast_nc), "r") as nc:
        print_hotspot_diagnostics(nc)
        times_s = np.asarray(nc.variables["time_s"][:], dtype=np.float64)
        nt = len(times_s)
        init_dt = _parse_init_utc(nc)
        ref_var = next(v for v in ("t2m_mean", "dbz_comp_mean", "wind10m_mean", "precip_total_mean") if v in nc.variables)
        ny, nx = nc.variables[ref_var].shape[1:]
        if stride is None:
            stride = 4 if max(ny, nx) >= 2000 else (2 if max(ny, nx) >= 600 else 1)
        ny_d = ny // stride if stride > 1 else ny
        nx_d = nx // stride if stride > 1 else nx

        proj = LambertConformalProjection(
            float(getattr(nc, "ref_lat", 46.0)),
            float(getattr(nc, "ref_lon", -97.0)),
            float(getattr(nc, "truelat1", 35.0)),
            float(getattr(nc, "truelat2", 57.0)),
        )
        dx = float(getattr(nc, "dx", 2000.0))
        dy = float(getattr(nc, "dy", 2000.0))
        map_layers = build_projected_map_layers(proj, nx, ny, dx, dy, stride, cache_dir)

        aspect = nx / max(1.0, float(ny))
        map_w = 8.4
        map_h = max(4.6, min(7.8, map_w / aspect))
        fig_w = map_w + 1.15
        fig_h = map_h + 0.65

        def _time_str(ti: int) -> str:
            lh = int(round(times_s[ti] / 3600.0))
            if init_dt is not None:
                vdt = init_dt + timedelta(seconds=float(times_s[ti]))
                return f"{vdt.strftime('%Y-%m-%d %H:%MZ')}  (+{lh:02d}h)"
            return f"+{times_s[ti] / 3600.0:04.1f}h"

        def _setup_canvas(title_txt: str, ti: int, cmap: Any, vmin: float, vmax: float, unit_lbl: str, ticks: list[float]):
            fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#FFFFFF")
            draw_branded_header(fig, f"2 km \u00b7 {title_txt}", _time_str(ti), y_center=0.955, logo_height=0.052, title_fontsize=11.2, right_fontsize=9.8, text_dark=_TEXT_DARK, text_muted=_TEXT_MUTED)

            cax = fig.add_axes([0.068, 0.045, 0.020, 0.865])
            sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
            sm.set_array([])
            cb = fig.colorbar(sm, cax=cax, orientation="vertical", ticks=ticks)
            cax.yaxis.set_ticks_position("left")
            cax.yaxis.set_label_position("left")
            cb.set_label(unit_lbl, fontsize=9.0, color=_TEXT_MUTED, labelpad=6)
            cb.ax.tick_params(labelsize=8.0, length=2.5, width=0.6, color=_FRAME_GRAY, labelcolor=_TEXT_MUTED)
            cb.outline.set_edgecolor(_FRAME_GRAY)
            cb.outline.set_linewidth(0.6)

            ax = fig.add_axes([0.115, 0.045, 0.860, 0.865], facecolor="#FFFFFF")
            for segs, color, lw, zord in map_layers:
                if segs:
                    ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, zorder=zord, antialiased=True))
            ax.set_xlim(-0.5, nx_d - 0.5)
            ax.set_ylim(-0.5, ny_d - 0.5)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(_FRAME_GRAY)
                sp.set_linewidth(0.6)
            return fig, ax

        def _finish_series(name: str, frames: list[Any]) -> None:
            gif_p = out_path / f"{prefix}_{name}.gif"
            _save_gif(frames, gif_p, duration_ms=duration_ms)
            written.append(gif_p)
            if save_last_png and frames:
                frames[-1].save(str(out_path / f"{prefix}_{name}_final.png"))
            print(f"[make-gifs] Wrote {gif_p} ({len(frames)} frames, stride={stride}, {gif_p.stat().st_size / 1e6:.2f} MB)", flush=True)

        # 1. Composite Reflectivity (0..75 dBZ, <6 transparent, 6..16 alpha ramp on pure white)
        if "dbz_comp_mean" in nc.variables:
            frames = []
            for ti in range(nt):
                fig, ax = _setup_canvas("Composite Reflectivity", ti, _DBZ_CMAP, 0.0, 75.0, "dBZ", [0, 10, 20, 30, 40, 50, 60, 70])
                d = _pool2d(np.asarray(nc.variables["dbz_comp_mean"][ti], dtype=np.float32), stride, "max")
                rgba = _to_rgba_with_alpha_ramp(d, _DBZ_CMAP, 0.0, 75.0, alpha_lo=6.0, alpha_hi=16.0, min_alpha=0.0)
                ax.imshow(rgba, origin="lower", interpolation="bilinear", zorder=2)
                frames.append(_fig_to_pil(fig, dpi))
                plt.close(fig)
            _finish_series("dbz", frames)

        # 2. 2 m Temperature (-35..+30 C) + thin dashed 0 C isotherm
        if "t2m_mean" in nc.variables:
            frames = []
            for ti in range(nt):
                fig, ax = _setup_canvas("2 m Temperature", ti, plt.get_cmap("RdYlBu_r"), -35.0, 30.0, "\u00b0C", [-30, -20, -10, 0, 10, 20, 30])
                t = _pool2d(np.asarray(nc.variables["t2m_mean"][ti], dtype=np.float32) - 273.15, stride, "mean")
                ax.imshow(t, origin="lower", cmap="RdYlBu_r", vmin=-35.0, vmax=30.0, interpolation="bilinear", zorder=1)
                ax.contour(t, levels=[0.0], colors="#1F2937", linewidths=0.85, linestyles="--", origin="lower", zorder=7)
                frames.append(_fig_to_pil(fig, dpi))
                plt.close(fig)
            _finish_series("t2m", frames)

        # 3. 10 m Wind Speed (0..30 m/s, smooth low-wind ramp) + thin 4 hPa MSLP isobars if present
        if "wind10m_mean" in nc.variables:
            has_mslp = "mslp_mean" in nc.variables
            frames = []
            for ti in range(nt):
                ttl = "10 m Wind & MSLP" if has_mslp else "10 m Wind Speed"
                fig, ax = _setup_canvas(ttl, ti, _WIND_CMAP, 0.0, 30.0, "m/s", [0, 5, 10, 15, 20, 25, 30])
                w = _pool2d(np.asarray(nc.variables["wind10m_mean"][ti], dtype=np.float32), stride, "mean")
                rgba = _to_rgba_with_alpha_ramp(w, _WIND_CMAP, 0.0, 30.0, alpha_lo=2.0, alpha_hi=8.0, min_alpha=0.12)
                ax.imshow(rgba, origin="lower", interpolation="bilinear", zorder=2)
                if has_mslp:
                    p = _pool2d(np.asarray(nc.variables["mslp_mean"][ti], dtype=np.float32), stride, "mean")
                    if float(np.nanmedian(p)) > 2000.0:
                        p = p * 0.01
                    cs = ax.contour(p, levels=np.arange(940.0, 1060.0, 4.0), colors=_TEXT_MUTED, linewidths=0.6, origin="lower", zorder=7)
                    ax.clabel(cs, fmt="%d", fontsize=6, inline=True, colors=_TEXT_MUTED)
                frames.append(_fig_to_pil(fig, dpi))
                plt.close(fig)
            _finish_series("wind_mslp", frames)

        # 4. Total Accumulated Precipitation (0..75 mm, <0.25 transparent, 0.25..1.5 alpha ramp)
        if "precip_total_mean" in nc.variables:
            frames = []
            for ti in range(nt):
                fig, ax = _setup_canvas("Accumulated Precipitation", ti, _QPF_CMAP, 0.0, 75.0, "mm", [0, 5, 15, 25, 40, 55, 75])
                p = _pool2d(np.asarray(nc.variables["precip_total_mean"][ti], dtype=np.float32), stride, "max")
                rgba = _to_rgba_with_alpha_ramp(p, _QPF_CMAP, 0.0, 75.0, alpha_lo=0.25, alpha_hi=1.5, min_alpha=0.0)
                ax.imshow(rgba, origin="lower", interpolation="bilinear", zorder=2)
                frames.append(_fig_to_pil(fig, dpi))
                plt.close(fig)
            _finish_series("precip", frames)

    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="Minimal CMRA-style GIF generator & hotspot diagnostics for ECHO")
    ap.add_argument("--forecast", required=True, help="ECHO forecast NetCDF-4 file")
    ap.add_argument("--out-dir", default="./viz_na", help="Output directory for GIFs")
    ap.add_argument("--stride", type=int, default=None, help="Downsample stride (default: auto 4 for continental, 2 for regional)")
    ap.add_argument("--dpi", type=int, default=120, help="Frame DPI (default: 120)")
    ap.add_argument("--duration-ms", type=int, default=750, help="Frame duration in milliseconds")
    ap.add_argument("--prefix", default="na", help="Output filename prefix (default: na)")
    ap.add_argument("--ne-cache", default=None, help="Cache directory for Natural Earth 50m GeoJSON vector layers")
    ap.add_argument("--no-png", action="store_true", help="Skip saving final-frame PNG previews")
    args = ap.parse_args()
    generate_gifs(
        args.forecast,
        args.out_dir,
        stride=args.stride,
        dpi=args.dpi,
        duration_ms=args.duration_ms,
        prefix=args.prefix,
        save_last_png=not args.no_png,
        ne_cache_dir=args.ne_cache,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
