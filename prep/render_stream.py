#!/usr/bin/env python3
"""Fast live binary stream renderer for ECHO 2 km forecasts (<3 s/update, zero HDF5 lock risk).

Reads atomic `$ECHO_STREAM_DIR/f{HHH}.bin` snapshots written by ECHO's async ForecastWriter:
  Header (<6if, 28 B): magic=0x45434853, version=1, ny_s, nx_s, n_fields=8, hour_idx, lead_sec
  Slabs (8 x ny_s x nx_s float32): dbz_comp, precip_total, t2m, q2m, wind10m, u500, v500, h_topo

Renders crisp minimal CMRA-style real-map PNGs + rolling animated GIFs using Natural Earth 50m outlines.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import struct
import sys
from typing import Any
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import LambertConformalProjection, PRESETS
from plot_branding import draw_branded_header
from make_gifs import (
    _DBZ_CMAP,
    _FRAME_GRAY,
    _QPF_CMAP,
    _TEXT_DARK,
    _TEXT_MUTED,
    _WIND_CMAP,
    _fig_to_pil,
    _save_gif,
    _to_rgba_with_alpha_ramp,
    build_projected_map_layers,
)

STREAM_MAGIC = 0x45434853
FIELD_NAMES = ("dbz_comp", "precip_total", "t2m", "q2m", "wind10m", "u500", "v500", "h_topo")

_T2M_CMAP = LinearSegmentedColormap.from_list(
    "echo_t2m_s",
    [(0.00, "#3b1c6d"), (0.18, "#2b59c3"), (0.35, "#56b4e9"), (0.50, "#f2f6fa"), (0.64, "#fee08b"), (0.82, "#f46d43"), (1.00, "#a50026")],
)
_JET_CMAP = LinearSegmentedColormap.from_list(
    "echo_jet500_s",
    [(0.00, "#f7f7fb"), (0.25, "#9ecae1"), (0.50, "#3182bd"), (0.72, "#f03b20"), (0.88, "#bd0026"), (1.00, "#67001f")],
)


def read_stream_bin(path: str | Path) -> dict[str, Any]:
    """Read an atomic ECHO binary stream snapshot (.bin) into named float32 2D arrays."""
    raw = Path(path).read_bytes()
    if len(raw) < 28:
        raise ValueError(f"Truncated stream file: {path}")
    magic, ver, ny_s, nx_s, n_fields, hour_idx, lead_sec = struct.unpack("<6if", raw[:28])
    if magic != STREAM_MAGIC or ver != 1 or n_fields < 7:
        raise ValueError(f"Invalid stream header in {path}: magic={hex(magic)} ver={ver} nf={n_fields}")
    arr = np.frombuffer(raw, dtype="<f4", offset=28, count=n_fields * ny_s * nx_s).reshape(n_fields, ny_s, nx_s)
    out: dict[str, Any] = {"ny_s": ny_s, "nx_s": nx_s, "hour_idx": hour_idx, "lead_sec": float(lead_sec)}
    for k in range(min(n_fields, len(FIELD_NAMES))):
        v = arr[k].copy()
        v = np.where(np.isfinite(v) & (v > -900.0), v, np.nan).astype(np.float32)
        out[FIELD_NAMES[k]] = v
    return out


def _render_single(
    data: np.ndarray,
    layers: list[tuple[list[np.ndarray], str, float, int]],
    title: str,
    units: str,
    vdt: datetime,
    lead_h: float,
    cmap: Any,
    vmin: float,
    vmax: float,
    ticks: list[float],
    alpha_ramp: tuple[float, float, float] | None,
    dpi: int = 110,
) -> Image.Image:
    ny_s, nx_s = data.shape
    fig_w = 8.4
    fig_h = max(4.6, min(7.6, (fig_w * 0.87) * (ny_s / max(1.0, float(nx_s))) / 0.84))
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#FFFFFF")
    t_str = f"{vdt.strftime('%Y-%m-%d %H:%MZ')}  (+{lead_h:04.1f}h)" if (lead_h % 1) else f"{vdt.strftime('%Y-%m-%d %H:%MZ')}  (+{int(round(lead_h)):02d}h)"
    draw_branded_header(fig, f"2 km \u00b7 {title}", t_str, y_center=0.948, logo_height=0.052, title_fontsize=10.8, right_fontsize=9.6, text_dark=_TEXT_DARK, text_muted=_TEXT_MUTED)

    cax = fig.add_axes([0.070, 0.055, 0.018, 0.835])
    sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical", ticks=ticks)
    cax.yaxis.set_ticks_position("left")
    cax.yaxis.set_label_position("left")
    cb.set_label(units, fontsize=8.8, color=_TEXT_MUTED, labelpad=4)
    cb.ax.tick_params(labelsize=7.8, length=2.5, width=0.6, color=_FRAME_GRAY, labelcolor=_TEXT_MUTED)
    cb.outline.set_edgecolor(_FRAME_GRAY)
    cb.outline.set_linewidth(0.6)

    ax = fig.add_axes([0.115, 0.055, 0.860, 0.835], facecolor="#FFFFFF")
    if alpha_ramp is not None:
        rgba = _to_rgba_with_alpha_ramp(np.nan_to_num(data, nan=vmin - 10.0), cmap, vmin, vmax, alpha_lo=alpha_ramp[0], alpha_hi=alpha_ramp[1], min_alpha=alpha_ramp[2])
        ax.imshow(rgba, origin="lower", interpolation="bilinear", zorder=2)
    else:
        ax.imshow(np.ma.masked_invalid(data), origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear", zorder=2)
    for segs, col, lw, zo in layers:
        if segs:
            ax.add_collection(LineCollection(segs, colors=col, linewidths=lw * 0.85, zorder=zo, antialiased=True))
    ax.set_xlim(-0.5, nx_s - 0.5)
    ax.set_ylim(-0.5, ny_s - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(_FRAME_GRAY)
        sp.set_linewidth(0.6)
    im = _fig_to_pil(fig, dpi=dpi)
    plt.close(fig)
    return im


def render_stream_dir(
    stream_dir: str | Path,
    out_dir: str | Path,
    preset_name: str = "hrrr_hrdps_2km",
    init_utc: str = "2026-12-15T12:00:00Z",
    ne_cache_dir: str | Path | None = None,
    dpi: int = 110,
    force: bool = False,
) -> list[int]:
    s_p, o_p = Path(stream_dir), Path(out_dir)
    o_p.mkdir(parents=True, exist_ok=True)
    bins = sorted(s_p.glob("f*.bin"))
    if not bins:
        print(f"[stream] No f*.bin snapshots found in {s_p}", flush=True)
        return []

    preset = PRESETS[preset_name]
    init_dt = datetime.fromisoformat(init_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
    ne_dir = Path(ne_cache_dir) if ne_cache_dir is not None else (Path(__file__).resolve().parent / ".ne50m_cache")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"]})

    first = read_stream_bin(bins[0])
    stride = max(1, int(round(preset.nx / float(first["nx_s"]))))
    proj = LambertConformalProjection(preset.ref_lat, preset.ref_lon, preset.truelat1, preset.truelat2)
    layers = build_projected_map_layers(proj, preset.nx, preset.ny, preset.dx, preset.dy, stride, ne_dir)

    field_specs = (
        ("dbz", "Composite Reflectivity", "dBZ", _DBZ_CMAP, 0.0, 75.0, [0, 10, 20, 30, 40, 50, 60, 70], (6.0, 16.0, 0.0)),
        ("t2m", "2 m Temperature", "\u00b0C", _T2M_CMAP, -35.0, 35.0, [-30, -20, -10, 0, 10, 20, 30], None),
        ("wind", "10 m Wind Speed", "m/s", _WIND_CMAP, 0.0, 28.0, [0, 5, 10, 15, 20, 25], (2.0, 8.0, 0.12)),
        ("500mb", "500 hPa Jet Speed", "m/s", _JET_CMAP, 10.0, 70.0, [10, 20, 30, 40, 50, 60, 70], None),
        ("precip", "Accumulated Precipitation", "mm", _QPF_CMAP, 0.0, 75.0, [0, 5, 15, 25, 40, 55, 75], (0.25, 1.5, 0.0)),
    )
    gif_frames: dict[str, list[Image.Image]] = {s[0]: [] for s in field_specs}
    hours_seen: list[int] = []

    for bp in bins:
        d = read_stream_bin(bp)
        hr = int(d["hour_idx"])
        hours_seen.append(hr)
        lead_h = d["lead_sec"] / 3600.0
        vdt = init_dt + timedelta(seconds=d["lead_sec"])
        jet500 = np.hypot(d["u500"], d["v500"]).astype(np.float32)
        arrays = {
            "dbz": d["dbz_comp"],
            "t2m": d["t2m"] - 273.15,
            "wind": d["wind10m"],
            "500mb": jet500,
            "precip": d["precip_total"],
        }
        print(
            f"[stream] +{hr:02d}h ({vdt.strftime('%H:%MZ')}): "
            f"T2m=[{float(np.nanmin(arrays['t2m'])):.1f},{float(np.nanmax(arrays['t2m'])):.1f}]C | "
            f"dBZ_max={float(np.nanmax(arrays['dbz'])):.1f} | "
            f"W10_p99={float(np.nanpercentile(arrays['wind'], 99)):.1f} max={float(np.nanmax(arrays['wind'])):.1f} m/s | "
            f"J500_max={float(np.nanmax(jet500)):.1f} m/s",
            flush=True,
        )
        for key, title, units, cmap, vmin, vmax, ticks, aramp in field_specs:
            png_p = o_p / f"live_{key}_f{hr:03d}.png"
            if png_p.exists() and not force and png_p.stat().st_mtime >= bp.stat().st_mtime:
                im = Image.open(png_p).convert("RGB")
            else:
                im = _render_single(arrays[key], layers, title, units, vdt, lead_h, cmap, vmin, vmax, ticks, aramp, dpi=dpi)
                im.save(str(png_p))
            gif_frames[key].append(im)

    if len(hours_seen) >= 2:
        for key, frames in gif_frames.items():
            _save_gif(frames, o_p / f"live_{key}.gif", duration_ms=650)
    return hours_seen


def main() -> int:
    ap = argparse.ArgumentParser(description="Render live ECHO binary stream snapshots into CMRA-style PNGs & GIFs")
    ap.add_argument("--stream-dir", required=True, help="Directory containing atomic f{HHH}.bin snapshots")
    ap.add_argument("--out-dir", required=True, help="Output directory for live_*.png and live_*.gif")
    ap.add_argument("--preset", default="hrrr_hrdps_2km", help="ECHO domain preset (default hrrr_hrdps_2km)")
    ap.add_argument("--init-utc", default="2026-12-15T12:00:00Z", help="Forecast init UTC ISO timestamp")
    ap.add_argument("--ne-cache", default=None, help="Cache directory for Natural Earth 50m GeoJSON")
    ap.add_argument("--dpi", type=int, default=110, help="Output DPI")
    ap.add_argument("--force", action="store_true", help="Re-render existing PNGs")
    args = ap.parse_args()
    render_stream_dir(
        args.stream_dir, args.out_dir, preset_name=args.preset, init_utc=args.init_utc,
        ne_cache_dir=args.ne_cache, dpi=args.dpi, force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
