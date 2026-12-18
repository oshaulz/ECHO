#!/usr/bin/env python3
"""Minimal NWS-style animated MP4 (or legacy GIF) generator & hotspot diagnostics for ECHO forecasts.

Single-pane, pure-white (#FFFFFF) layout with slim left-hand colorbar, real Natural Earth
50m vector coastlines/lakes/states/provinces/country borders projected into ECHO's exact
Lambert Conformal grid (zero cartopy dependency, zero cartoon fallback), minimal top header,
smooth low-end alpha ramps, and native 15-minute (or hourly) cadence support:
  1. na_dbz.mp4       — Composite Reflectivity (0..75 dBZ, <6 transparent, 6..16 alpha ramp)
  2. na_t2m.mp4       — 2 m Temperature (-35..+30 C)
  3. na_wind_mslp.mp4 — 10 m Wind Speed (0..30 m/s, smooth low-wind ramp) + 4 hPa MSLP isobars
  4. na_precip.mp4    — Total Accumulated Precipitation (mm, <0.25 transparent, 0.25..1.5 ramp)
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Iterable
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
    import hdf5plugin as _hdf5plugin  # noqa: F401  # Registers HDF5 Zstd (32015) plugin if installed
except ImportError:
    _hdf5plugin = None

try:
    from netCDF4 import Dataset
except ImportError:
    Dataset = None

try:
    from PIL import Image
except ImportError:
    Image = None

# Continuous NWS-style radar palette (0..75 dBZ)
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


def _fig_to_rgb(fig: plt.Figure, dpi: int) -> np.ndarray:
    """Direct Agg canvas rasterization to contiguous uint8 RGB (avoids per-frame PNG encode/decode)."""
    if int(round(fig.get_dpi())) != int(dpi):
        fig.set_dpi(dpi)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return np.ascontiguousarray(rgba[..., :3])


_WORKER_CTX: dict[str, Any] = {}


def _init_render_worker(ctx: dict[str, Any]) -> None:
    """One-time per-worker setup caching projected Natural Earth map layers and matplotlib style."""
    global _WORKER_CTX
    _WORKER_CTX = ctx
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "axes.edgecolor": _FRAME_GRAY,
        "axes.linewidth": 0.6,
    })


def _setup_canvas_ctx(
    c: dict[str, Any],
    title_txt: str,
    time_str: str,
    cmap: Any,
    vmin: float,
    vmax: float,
    unit_lbl: str,
    ticks: list[float],
) -> tuple[plt.Figure, Any]:
    fig = plt.figure(figsize=(c["fig_w"], c["fig_h"]), dpi=c["dpi"], facecolor="#FFFFFF")
    draw_branded_header(
        fig,
        f"{c['dx_lbl']} \u00b7 {title_txt}",
        time_str,
        y_center=0.955,
        logo_height=0.052,
        title_fontsize=11.2,
        right_fontsize=9.8,
        text_dark=_TEXT_DARK,
        text_muted=_TEXT_MUTED,
    )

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
    for segs, color, lw, zord in c["map_layers"]:
        if segs:
            ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, zorder=zord, antialiased=True))
    ax.set_xlim(-0.5, c["nx_d"] - 0.5)
    ax.set_ylim(-0.5, c["ny_d"] - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(_FRAME_GRAY)
        sp.set_linewidth(0.6)
    return fig, ax


def _render_frame_rgb(task: dict[str, Any], ctx: dict[str, Any] | None = None) -> np.ndarray:
    """Top-level picklable frame renderer executed in-process or in ProcessPoolExecutor workers."""
    c = _WORKER_CTX if ctx is None else ctx
    kind = task["kind"]
    time_str = task["time_str"]
    field = task["field"]

    if kind == "dbz":
        fig, ax = _setup_canvas_ctx(
            c, "Composite Reflectivity", time_str, _DBZ_CMAP, 0.0, 75.0, "dBZ",
            [0, 10, 20, 30, 40, 50, 60, 70],
        )
        rgba = _to_rgba_with_alpha_ramp(field, _DBZ_CMAP, 0.0, 75.0, alpha_lo=6.0, alpha_hi=16.0, min_alpha=0.0)
        ax.imshow(rgba, origin="lower", interpolation="bilinear", zorder=2)
    elif kind == "t2m":
        fig, ax = _setup_canvas_ctx(
            c, "2 m Temperature", time_str, plt.get_cmap("RdYlBu_r"), -35.0, 30.0, "\u00b0C",
            [-30, -20, -10, 0, 10, 20, 30],
        )
        ax.imshow(field, origin="lower", cmap="RdYlBu_r", vmin=-35.0, vmax=30.0, interpolation="bilinear", zorder=1)
    elif kind == "wind":
        mslp = task.get("mslp")
        ttl = "10 m Wind & MSLP" if mslp is not None else "10 m Wind Speed"
        fig, ax = _setup_canvas_ctx(
            c, ttl, time_str, _WIND_CMAP, 0.0, 30.0, "m/s",
            [0, 5, 10, 15, 20, 25, 30],
        )
        rgba = _to_rgba_with_alpha_ramp(field, _WIND_CMAP, 0.0, 30.0, alpha_lo=2.0, alpha_hi=8.0, min_alpha=0.12)
        ax.imshow(rgba, origin="lower", interpolation="bilinear", zorder=2)
        if mslp is not None:
            p = mslp * 0.01 if float(np.nanmedian(mslp)) > 2000.0 else mslp
            cs = ax.contour(p, levels=np.arange(940.0, 1060.0, 4.0), colors=_TEXT_MUTED, linewidths=0.6, origin="lower", zorder=7)
            ax.clabel(cs, fmt="%d", fontsize=6, inline=True, colors=_TEXT_MUTED)
    elif kind == "precip":
        fig, ax = _setup_canvas_ctx(
            c, "Accumulated Precipitation", time_str, _QPF_CMAP, 0.0, 75.0, "mm",
            [0, 5, 15, 25, 40, 55, 75],
        )
        rgba = _to_rgba_with_alpha_ramp(field, _QPF_CMAP, 0.0, 75.0, alpha_lo=0.25, alpha_hi=1.5, min_alpha=0.0)
        ax.imshow(rgba, origin="lower", interpolation="bilinear", zorder=2)
    else:
        raise ValueError(f"Unknown render kind: {kind!r}")

    rgb = _fig_to_rgb(fig, c["dpi"])
    plt.close(fig)
    return rgb


def has_subhourly_cadence(times_s: Any) -> bool:
    """Return True if any timestamp is sub-hourly or median step interval < 3500 s."""
    arr = np.asarray(times_s, dtype=np.float64)
    if arr.size == 0:
        return False
    if np.any(np.abs(np.round(arr / 60.0) % 60.0) > 1.0e-6):
        return True
    if arr.size >= 2:
        diffs = np.diff(arr)
        pos = diffs[diffs > 0.0]
        if pos.size > 0 and float(np.median(pos)) < 3500.0:
            return True
    return False


def format_lead_label(lead_sec: float, include_minutes_always: bool = False) -> str:
    """Format forecast lead time without hourly collisions: '+01h15m' (or '+01h' if hourly-only)."""
    total_min = int(round(float(lead_sec) / 60.0))
    sign = "-" if total_min < 0 else "+"
    h, m = divmod(abs(total_min), 60)
    if include_minutes_always or m != 0:
        return f"{sign}{h:02d}h{m:02d}m"
    return f"{sign}{h:02d}h"


def format_valid_lead(lead_sec: float, init_dt: datetime | None, subhourly: bool = False) -> str:
    """Format top-right valid-time + lead-time header string."""
    lbl = format_lead_label(lead_sec, include_minutes_always=subhourly)
    if init_dt is not None:
        vdt = init_dt + timedelta(seconds=float(lead_sec))
        return f"{vdt.strftime('%Y-%m-%d %H:%MZ')}  ({lbl})"
    return lbl


def format_lead_tag(lead_sec: float) -> str:
    """Collision-free filename tag: 'f000'/'f012' on exact hours, 'f000m15'/'f012m30' sub-hourly."""
    total_min = max(0, int(round(float(lead_sec) / 60.0)))
    h, m = divmod(total_min, 60)
    return f"f{h:03d}" if m == 0 else f"f{h:03d}m{m:02d}"


def is_key_lead_hour(
    lead_sec: float,
    key_hours: Iterable[int],
    tol_s: float = 30.0,
) -> int | None:
    """Return matching integer hour if lead_sec is within tol_s of a key hour, else None."""
    ls = float(lead_sec)
    for kh in key_hours:
        if abs(ls - float(kh) * 3600.0) <= tol_s:
            return int(kh)
    return None


def infer_default_fps(
    times_s: Any | None,
    hourly_fps: float = 3.0,
    half_hourly_fps: float = 6.0,
    quarter_hourly_fps: float = 10.0,
) -> float:
    """Auto-scale playback FPS from frame cadence (10 fps @ 15-min, 6 fps @ 30-min, 3 fps @ 1-h)."""
    if times_s is None:
        return float(quarter_hourly_fps)
    arr = np.asarray(times_s, dtype=np.float64)
    if arr.size < 2:
        return float(hourly_fps)
    diffs = np.diff(arr)
    pos = diffs[diffs > 0.0]
    if pos.size == 0:
        return float(hourly_fps)
    dt_s = float(np.median(pos))
    if dt_s <= 950.0:
        return float(quarter_hourly_fps)
    if dt_s <= 1900.0:
        return float(half_hourly_fps)
    return float(hourly_fps)


def find_ffmpeg_exe() -> str | None:
    """Locate ffmpeg on PATH or via bundled imageio-ffmpeg fallback."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]
        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None


def _frame_to_rgb_array(frame: Any) -> np.ndarray:
    """Convert PIL Image or HxWx{3,4} array into contiguous uint8 RGB array composited on pure white."""
    if Image is not None and isinstance(frame, Image.Image):
        if frame.mode == "RGBA":
            bg = Image.new("RGB", frame.size, (255, 255, 255))
            bg.paste(frame, mask=frame.split()[3])
            return np.ascontiguousarray(np.asarray(bg, dtype=np.uint8))
        return np.ascontiguousarray(np.asarray(frame.convert("RGB"), dtype=np.uint8))
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[2] == 4:
        a = arr[..., 3:4].astype(np.float32) / 255.0
        rgb = arr[..., :3].astype(np.float32) * a + 255.0 * (1.0 - a)
        return np.ascontiguousarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))
    return np.ascontiguousarray(arr[..., :3].astype(np.uint8, copy=False))


def _pad_rgb_to_shape(rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Ensure RGB frame has exact even (out_h, out_w) dimensions, white-padding if odd/smaller."""
    h, w, _ = rgb.shape
    if h == out_h and w == out_w:
        return np.ascontiguousarray(rgb)
    canvas = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    ch = min(h, out_h)
    cw = min(w, out_w)
    canvas[:ch, :cw, :] = rgb[:ch, :cw, :]
    return canvas


class MP4PipeWriter:
    """Zero-temp-file streaming H.264 MP4 writer via ffmpeg rawvideo stdin pipe.

    Auto-pads odd width/height by 1 px (pure white) so yuv420p never fails, and encodes
    crisp universally playable H.264 (-c:v libx264 -pix_fmt yuv420p -crf 20 -movflags +faststart).
    """

    def __init__(
        self,
        out_path: str | Path,
        fps: float = 10.0,
        crf: int = 20,
        preset: str = "medium",
        ffmpeg_exe: str | None = None,
    ) -> None:
        self.out_path = Path(out_path)
        self.fps = max(0.5, float(fps))
        self.crf = int(crf)
        self.preset = str(preset)
        self._ffmpeg = ffmpeg_exe or find_ffmpeg_exe()
        self._proc: subprocess.Popen[bytes] | None = None
        self.width: int = 0
        self.height: int = 0
        self.frame_count: int = 0

    def _start(self, h: int, w: int) -> None:
        if not self._ffmpeg:
            raise RuntimeError(
                "MP4 export requires ffmpeg (not found on PATH and imageio-ffmpeg is not installed). "
                "Install via 'apt-get install -y ffmpeg' (Colab/Linux), 'brew install ffmpeg' (macOS), "
                "or 'pip install imageio-ffmpeg', or pass --format gif."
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

    def write_frame(self, frame: Any) -> None:
        rgb = _frame_to_rgb_array(frame)
        if self._proc is None:
            self._start(rgb.shape[0], rgb.shape[1])
        padded = _pad_rgb_to_shape(rgb, self.height, self.width)
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write(padded.tobytes())
        except BrokenPipeError as exc:
            err_txt = ""
            if self._proc.stderr is not None:
                err_txt = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg pipe closed while writing {self.out_path}: {err_txt}") from exc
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
        stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        if proc.stderr is not None:
            proc.stderr.close()
        rc = proc.wait()
        if rc != 0:
            err_txt = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed (rc={rc}) writing {self.out_path}:\n{err_txt}")
        return self.out_path

    def __enter__(self) -> "MP4PipeWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            if self._proc is not None:
                try:
                    if self._proc.stdin is not None:
                        self._proc.stdin.close()
                except Exception:
                    pass
                self._proc.kill()
                self._proc.wait()
                self._proc = None
        else:
            self.close()


def save_mp4(
    frames: Iterable[Any],
    out_path: str | Path,
    fps: float = 10.0,
    crf: int = 20,
    preset: str = "medium",
    ffmpeg_exe: str | None = None,
) -> int:
    """Encode an iterable of PIL Images / RGB arrays into a crisp H.264 yuv420p MP4."""
    with MP4PipeWriter(out_path, fps=fps, crf=crf, preset=preset, ffmpeg_exe=ffmpeg_exe) as writer:
        for fr in frames:
            writer.write_frame(fr)
        return writer.frame_count


def _save_gif(frames: list[Any], out_path: Path, duration_ms: int = 750) -> None:
    if not frames:
        return
    if Image is not None:
        pal_frames = [
            f if f.mode == "P" else f.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
            for f in frames
        ]
        pal_frames[0].save(
            str(out_path),
            save_all=True,
            append_images=pal_frames[1:],
            duration=max(20, int(duration_ms)),
            loop=0,
            optimize=True,
        )
    else:
        import imageio.v2 as imageio
        imageio.mimsave(str(out_path), [np.asarray(f) for f in frames], duration=duration_ms / 1000.0, loop=0)


def save_animation(
    frames: Iterable[Any],
    out_path: str | Path,
    fmt: str = "mp4",
    fps: float = 10.0,
    duration_ms: int | None = None,
    crf: int = 20,
    ffmpeg_exe: str | None = None,
) -> Path:
    """Write animation in requested format ('mp4' default, or legacy 'gif')."""
    p = Path(out_path)
    if fmt == "gif":
        flist = list(frames)
        dur = int(duration_ms) if duration_ms is not None else max(20, int(round(1000.0 / max(0.5, fps))))
        _save_gif(flist, p, duration_ms=dur)
    else:
        eff_fps = float(fps) if duration_ms is None else (1000.0 / max(1.0, float(duration_ms)))
        save_mp4(frames, p, fps=eff_fps, crf=crf, ffmpeg_exe=ffmpeg_exe)
    return p


def print_hotspot_diagnostics(nc: Any) -> None:
    """Print full-resolution (t, j, i, lat, lon, h_topo) hotspot locations for precip/dBZ/w/wind/T2m."""
    times_s = np.asarray(nc.variables["time_s"][:], dtype=np.float64)
    subhourly = has_subhourly_cadence(times_s)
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
    prev_ts: float | None = None
    for ti, ts in enumerate(times_s):
        tlbl = format_lead_label(float(ts), include_minutes_always=subhourly)
        segs = [f"t={ti} ({tlbl}):"]
        if "precip_total_mean" in nc.variables:
            p = np.asarray(nc.variables["precip_total_mean"][ti], dtype=np.float32)
            j, i = divmod(int(np.nanargmax(p)), p.shape[1])
            segs.append(f"max_precip={float(p[j, i]):.1f}mm @{_loc(j, i)}")
            if prev_p is not None and prev_ts is not None:
                dp = p - prev_p
                dj, di = divmod(int(np.nanargmax(dp)), dp.shape[1])
                dt_hr = max(1.0 / 3600.0, (float(ts) - prev_ts) / 3600.0)
                dt_min = int(round((float(ts) - prev_ts) / 60.0))
                rate_hr = float(dp[dj, di]) / dt_hr
                if dt_min != 60:
                    segs.append(f"max_dPrecip={float(dp[dj, di]):.1f}mm/{dt_min}m ({rate_hr:.1f}mm/h) @{_loc(dj, di)}")
                else:
                    segs.append(f"max_dPrecip={float(dp[dj, di]):.1f}mm @{_loc(dj, di)}")
            prev_p = p
            prev_ts = float(ts)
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
    duration_ms: int | None = None,
    prefix: str = "na",
    save_last_png: bool = True,
    ne_cache_dir: str | Path | None = None,
    fmt: str = "mp4",
    fps: float | None = None,
    crf: int = 20,
    workers: int = 0,
    only: set[str] | None = None,
    skip_diagnostics: bool = False,
) -> list[Path]:
    """Render minimal NWS-style forecast animations (.mp4 default, or legacy .gif) with 15-min cadence support."""
    if Dataset is None:
        raise RuntimeError("netCDF4 package is required for make_gifs.py")
    if fmt not in ("mp4", "gif"):
        raise ValueError(f"Unsupported format {fmt!r}; expected 'mp4' or 'gif'")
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
        if not skip_diagnostics:
            print_hotspot_diagnostics(nc)
        times_s = np.asarray(nc.variables["time_s"][:], dtype=np.float64)
        nt = len(times_s)
        subhourly = has_subhourly_cadence(times_s)
        if fps is not None:
            eff_fps = max(0.5, float(fps))
        elif duration_ms is not None:
            eff_fps = 1000.0 / max(1.0, float(duration_ms))
        else:
            eff_fps = infer_default_fps(times_s, hourly_fps=2.0, half_hourly_fps=5.0, quarter_hourly_fps=10.0)
        eff_dur_ms = int(duration_ms) if (duration_ms is not None and fps is None) else max(20, int(round(1000.0 / eff_fps)))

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
        dx_lbl = f"{dx / 1000.0:g} km"
        map_layers = build_projected_map_layers(proj, nx, ny, dx, dy, stride, cache_dir)

        aspect = nx / max(1.0, float(ny))
        map_w = 8.4
        map_h = max(4.6, min(7.8, map_w / aspect))
        fig_w = map_w + 1.15
        fig_h = map_h + 0.65

        def _time_str(ti: int) -> str:
            return format_valid_lead(float(times_s[ti]), init_dt, subhourly=subhourly)

        worker_ctx: dict[str, Any] = {
            "fig_w": fig_w,
            "fig_h": fig_h,
            "dpi": dpi,
            "nx_d": nx_d,
            "ny_d": ny_d,
            "dx_lbl": dx_lbl,
            "map_layers": map_layers,
        }

        if workers <= 0:
            eff_workers = min(os.cpu_count() or 1, 8) if nt >= 8 else 1
        else:
            eff_workers = max(1, min(int(workers), max(1, nt)))

        pool: ProcessPoolExecutor | None = None
        if eff_workers > 1 and nt >= 2:
            try:
                pool = ProcessPoolExecutor(
                    max_workers=eff_workers,
                    mp_context=mp.get_context("spawn"),
                    initializer=_init_render_worker,
                    initargs=(worker_ctx,),
                )
            except Exception as exc:
                print(f"[make-viz] Parallel worker pool unavailable ({exc}); falling back to serial rendering.", flush=True)
                pool = None
                eff_workers = 1

        def _iter_rendered_frames(task_fn: Any) -> Iterable[tuple[int, np.ndarray]]:
            if pool is None:
                for ti in range(nt):
                    yield ti, _render_frame_rgb(task_fn(ti), ctx=worker_ctx)
                return
            max_inflight = max(2, 2 * eff_workers)
            inflight: deque[tuple[int, Any]] = deque()
            for ti in range(nt):
                fut = pool.submit(_render_frame_rgb, task_fn(ti))
                inflight.append((ti, fut))
                if len(inflight) >= max_inflight:
                    done_ti, done_fut = inflight.popleft()
                    yield done_ti, done_fut.result()
            while inflight:
                done_ti, done_fut = inflight.popleft()
                yield done_ti, done_fut.result()

        def _stream_series(name: str, task_fn: Any) -> None:
            anim_p = out_path / f"{prefix}_{name}.{fmt}"
            last_rgb: np.ndarray | None = None
            n_written = 0
            if fmt == "mp4":
                with MP4PipeWriter(anim_p, fps=eff_fps, crf=crf) as writer:
                    for ti, rgb in _iter_rendered_frames(task_fn):
                        writer.write_frame(rgb)
                        n_written += 1
                        if save_last_png and ti == nt - 1:
                            last_rgb = rgb
            else:
                gif_frames: list[Any] = []
                for ti, rgb in _iter_rendered_frames(task_fn):
                    if save_last_png and ti == nt - 1:
                        last_rgb = rgb
                    if Image is not None:
                        gif_frames.append(
                            Image.fromarray(rgb, mode="RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
                        )
                    else:
                        gif_frames.append(rgb)
                    n_written += 1
                _save_gif(gif_frames, anim_p, duration_ms=eff_dur_ms)
                for gf in gif_frames:
                    if hasattr(gf, "close"):
                        gf.close()

            if n_written > 0 and anim_p.exists():
                written.append(anim_p)
                if save_last_png and last_rgb is not None:
                    png_p = out_path / f"{prefix}_{name}_final.png"
                    if Image is not None:
                        Image.fromarray(last_rgb, mode="RGB").save(str(png_p))
                    else:
                        plt.imsave(str(png_p), last_rgb)
                print(
                    f"[make-viz] Wrote {anim_p} ({n_written} frames @ {eff_fps:g} fps, stride={stride}, "
                    f"workers={eff_workers}, {anim_p.stat().st_size / 1e6:.2f} MB)",
                    flush=True,
                )

        try:
            def _want(key: str) -> bool:
                return only is None or key in only

            # 1. Composite Reflectivity (0..75 dBZ, <6 transparent, 6..16 alpha ramp on pure white)
            if _want("dbz") and "dbz_comp_mean" in nc.variables:
                def _task_dbz(ti: int) -> dict[str, Any]:
                    d = _pool2d(np.asarray(nc.variables["dbz_comp_mean"][ti], dtype=np.float32), stride, "max")
                    return {"kind": "dbz", "time_str": _time_str(ti), "field": d}
                _stream_series("dbz", _task_dbz)

            # 2. 2 m Temperature (-35..+30 C)
            if _want("t2m") and "t2m_mean" in nc.variables:
                def _task_t2m(ti: int) -> dict[str, Any]:
                    t = _pool2d(np.asarray(nc.variables["t2m_mean"][ti], dtype=np.float32) - 273.15, stride, "mean")
                    return {"kind": "t2m", "time_str": _time_str(ti), "field": t}
                _stream_series("t2m", _task_t2m)

            # 3. 10 m Wind Speed (0..30 m/s, smooth low-wind ramp) + thin 4 hPa MSLP isobars if present
            if _want("wind_mslp") and "wind10m_mean" in nc.variables:
                has_mslp = "mslp_mean" in nc.variables
                def _task_wind(ti: int) -> dict[str, Any]:
                    w = _pool2d(np.asarray(nc.variables["wind10m_mean"][ti], dtype=np.float32), stride, "mean")
                    p = (
                        _pool2d(np.asarray(nc.variables["mslp_mean"][ti], dtype=np.float32), stride, "mean")
                        if has_mslp else None
                    )
                    return {"kind": "wind", "time_str": _time_str(ti), "field": w, "mslp": p}
                _stream_series("wind_mslp", _task_wind)

            # 4. Total Accumulated Precipitation (0..75 mm, <0.25 transparent, 0.25..1.5 alpha ramp)
            if _want("precip") and "precip_total_mean" in nc.variables:
                def _task_precip(ti: int) -> dict[str, Any]:
                    p = _pool2d(np.asarray(nc.variables["precip_total_mean"][ti], dtype=np.float32), stride, "max")
                    return {"kind": "precip", "time_str": _time_str(ti), "field": p}
                _stream_series("precip", _task_precip)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="Minimal NWS-style MP4/GIF generator & hotspot diagnostics for ECHO")
    ap.add_argument("--forecast", required=True, help="ECHO forecast NetCDF-4 file")
    ap.add_argument("--out-dir", default="./viz_na", help="Output directory for animations & PNGs")
    ap.add_argument("--stride", type=int, default=None, help="Downsample stride (default: auto 4 for continental, 2 for regional)")
    ap.add_argument("--dpi", type=int, default=120, help="Frame DPI (default: 120)")
    ap.add_argument("--format", choices=("mp4", "gif"), default="mp4", help="Animation format (default: mp4)")
    ap.add_argument("--gif", action="store_true", help="Shorthand for --format gif (legacy GIF export)")
    ap.add_argument("--fps", type=float, default=None, help="Frames per second (default: auto 10 fps @ 15-min, 5 fps @ 30-min, 2 fps @ 1-h)")
    ap.add_argument("--crf", type=int, default=20, help="H.264 CRF quality for MP4 (default: 20)")
    ap.add_argument("--duration-ms", type=int, default=None, help="Legacy frame duration [ms] (overrides auto FPS if --fps unset)")
    ap.add_argument("--prefix", default="na", help="Output filename prefix (default: na)")
    ap.add_argument("--ne-cache", default=None, help="Cache directory for Natural Earth 50m GeoJSON vector layers")
    ap.add_argument("--no-png", action="store_true", help="Skip saving final-frame PNG previews")
    ap.add_argument("--workers", type=int, default=0, help="Parallel render worker processes (0=auto up to 8 for >=8 frames, 1=serial)")
    ap.add_argument("--only", default=None, help="Comma-separated subset of fields to render (dbz,t2m,wind_mslp,precip)")
    ap.add_argument("--skip-diagnostics", action="store_true", help="Skip printing per-step hotspot diagnostics before rendering")
    args = ap.parse_args()
    fmt = "gif" if args.gif else args.format
    only_set = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    generate_gifs(
        args.forecast,
        args.out_dir,
        stride=args.stride,
        dpi=args.dpi,
        duration_ms=args.duration_ms,
        prefix=args.prefix,
        save_last_png=not args.no_png,
        ne_cache_dir=args.ne_cache,
        fmt=fmt,
        fps=args.fps,
        crf=args.crf,
        workers=args.workers,
        only=only_set,
        skip_diagnostics=args.skip_diagnostics,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
