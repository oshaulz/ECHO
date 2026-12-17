#!/usr/bin/env python3
"""Fast live binary stream renderer for ECHO 2 km forecasts (<3 s/update, zero HDF5 lock risk).

Reads atomic `$ECHO_STREAM_DIR/f{HHH}.bin` and sub-hourly `f{HHH}m{MM}.bin` snapshots written by
ECHO's async ForecastWriter:
  Header (<6if, 28 B): magic=0x45434853, version=1, ny_s, nx_s, n_fields=8, hour_idx, lead_sec
  Slabs (8 x ny_s x nx_s float32): dbz_comp, precip_total, t2m, q2m, wind10m, u500, v500, h_topo

Renders crisp minimal CMRA-style real-map PNGs + rolling animated H.264 MP4s (or legacy GIFs)
at 15-minute or hourly cadence using Natural Earth 50m outlines.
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
    MP4PipeWriter,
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
    format_lead_label,
    format_lead_tag,
    format_valid_lead,
    has_subhourly_cadence,
    infer_default_fps,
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


def _read_stream_lead_sec(path: str | Path) -> float:
    """Fast 28-byte header peek to sort snapshots strictly by lead_sec."""
    with Path(path).open("rb") as f:
        hdr = f.read(28)
    if len(hdr) < 28:
        return float("inf")
    magic, ver, _ny, _nx, _nf, _hr, lead_sec = struct.unpack("<6if", hdr)
    if magic != STREAM_MAGIC or ver != 1:
        return float("inf")
    return float(lead_sec)


def _render_single(
    data: np.ndarray,
    layers: list[tuple[list[np.ndarray], str, float, int]],
    title: str,
    units: str,
    init_dt: datetime,
    lead_sec: float,
    subhourly: bool,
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
    t_str = format_valid_lead(lead_sec, init_dt, subhourly=subhourly)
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
    fmt: str = "mp4",
    fps: float | None = None,
    crf: int = 20,
    duration_ms: int | None = None,
) -> list[float]:
    if fmt not in ("mp4", "gif"):
        raise ValueError(f"Unsupported format {fmt!r}; expected 'mp4' or 'gif'")
    s_p, o_p = Path(stream_dir), Path(out_dir)
    o_p.mkdir(parents=True, exist_ok=True)
    raw_bins = list(s_p.glob("f*.bin"))
    if not raw_bins:
        print(f"[stream] No f*.bin snapshots found in {s_p}", flush=True)
        return []
    bins = sorted(raw_bins, key=lambda p: (_read_stream_lead_sec(p), p.name))
    lead_secs_all = [_read_stream_lead_sec(p) for p in bins]
    subhourly = has_subhourly_cadence(lead_secs_all)
    if fps is not None:
        eff_fps = max(0.5, float(fps))
    elif duration_ms is not None:
        eff_fps = 1000.0 / max(1.0, float(duration_ms))
    else:
        eff_fps = infer_default_fps(lead_secs_all, hourly_fps=2.0, half_hourly_fps=5.0, quarter_hourly_fps=10.0)
    eff_dur_ms = int(duration_ms) if (duration_ms is not None and fps is None) else max(20, int(round(1000.0 / eff_fps)))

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
    png_series: dict[str, list[Path]] = {s[0]: [] for s in field_specs}
    leads_seen_h: list[float] = []

    for bp in bins:
        d = read_stream_bin(bp)
        lead_sec = float(d["lead_sec"])
        lead_h = lead_sec / 3600.0
        leads_seen_h.append(lead_h)
        ftag = format_lead_tag(lead_sec)
        lead_lbl = format_lead_label(lead_sec, include_minutes_always=subhourly)
        vdt = init_dt + timedelta(seconds=lead_sec)
        jet500 = np.hypot(d["u500"], d["v500"]).astype(np.float32)
        arrays = {
            "dbz": d["dbz_comp"],
            "t2m": d["t2m"] - 273.15,
            "wind": d["wind10m"],
            "500mb": jet500,
            "precip": d["precip_total"],
        }
        print(
            f"[stream] {lead_lbl} ({vdt.strftime('%H:%MZ')}): "
            f"T2m=[{float(np.nanmin(arrays['t2m'])):.1f},{float(np.nanmax(arrays['t2m'])):.1f}]C | "
            f"dBZ_max={float(np.nanmax(arrays['dbz'])):.1f} | "
            f"W10_p99={float(np.nanpercentile(arrays['wind'], 99)):.1f} max={float(np.nanmax(arrays['wind'])):.1f} m/s | "
            f"J500_max={float(np.nanmax(jet500)):.1f} m/s",
            flush=True,
        )
        for key, title, units, cmap, vmin, vmax, ticks, aramp in field_specs:
            png_p = o_p / f"live_{key}_{ftag}.png"
            if not (png_p.exists() and not force and png_p.stat().st_mtime >= bp.stat().st_mtime):
                im = _render_single(arrays[key], layers, title, units, init_dt, lead_sec, subhourly, cmap, vmin, vmax, ticks, aramp, dpi=dpi)
                im.save(str(png_p))
                im.close()
            png_series[key].append(png_p)

    if len(leads_seen_h) >= 2:
        for key, paths in png_series.items():
            anim_p = o_p / f"live_{key}.{fmt}"
            if fmt == "mp4":
                with MP4PipeWriter(anim_p, fps=eff_fps, crf=crf) as writer:
                    for pp in paths:
                        with Image.open(pp) as im:
                            writer.write_frame(im)
            else:
                frames = []
                for pp in paths:
                    with Image.open(pp) as im:
                        frames.append(im.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=256))
                _save_gif(frames, anim_p, duration_ms=eff_dur_ms)
                for fr in frames:
                    fr.close()
    return leads_seen_h


def main() -> int:
    ap = argparse.ArgumentParser(description="Render live ECHO binary stream snapshots into CMRA-style PNGs & MP4/GIFs")
    ap.add_argument("--stream-dir", required=True, help="Directory containing atomic f{HHH}.bin / f{HHH}m{MM}.bin snapshots")
    ap.add_argument("--out-dir", required=True, help="Output directory for live_*.png and live_*.mp4 (or live_*.gif)")
    ap.add_argument("--preset", default="hrrr_hrdps_2km", help="ECHO domain preset (default hrrr_hrdps_2km)")
    ap.add_argument("--init-utc", default="2026-12-15T12:00:00Z", help="Forecast init UTC ISO timestamp")
    ap.add_argument("--ne-cache", default=None, help="Cache directory for Natural Earth 50m GeoJSON")
    ap.add_argument("--dpi", type=int, default=110, help="Output DPI")
    ap.add_argument("--format", choices=("mp4", "gif"), default="mp4", help="Animation format (default: mp4)")
    ap.add_argument("--gif", action="store_true", help="Shorthand for --format gif (legacy GIF export)")
    ap.add_argument("--fps", type=float, default=None, help="Playback FPS (default: auto 10 fps @ 15-min, 5 fps @ 30-min, 2 fps @ 1-h)")
    ap.add_argument("--crf", type=int, default=20, help="H.264 CRF quality for MP4 (default: 20)")
    ap.add_argument("--duration-ms", type=int, default=None, help="Legacy frame duration [ms] (overrides auto FPS if --fps unset)")
    ap.add_argument("--force", action="store_true", help="Re-render existing PNGs")
    args = ap.parse_args()
    fmt = "gif" if args.gif else args.format
    render_stream_dir(
        args.stream_dir, args.out_dir, preset_name=args.preset, init_utc=args.init_utc,
        ne_cache_dir=args.ne_cache, dpi=args.dpi, force=args.force,
        fmt=fmt, fps=args.fps, crf=args.crf, duration_ms=args.duration_ms,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
