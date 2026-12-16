#!/usr/bin/env python3
"""Shared ECHO top-left logo branding & header helper for all ECHO graphics.

Composites `assets/echo-logo.png` cleanly in the top-left corner of any Matplotlib figure
with exact aspect-ratio preservation, Pillow LANCZOS downsampling (immune to Matplotlib Agg
uint8 Lanczos alpha-wraparound hollowing!), non-negative bilinear display, and guaranteed
zero overlap with titles, colorbars, or map frames.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image

_LOGO_PIL_CACHE: dict[str, tuple[Image.Image, float] | None] = {}
_RESAMPLE_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 1)


def find_echo_logo() -> Path | None:
    """Locate `assets/echo-logo.png` via env var or repo-relative search."""
    env_p = os.environ.get("ECHO_LOGO_PATH")
    if env_p:
        p = Path(env_p)
        if p.exists():
            return p
    here = Path(__file__).resolve().parent
    for cand in (
        here.parent / "assets" / "echo-logo.png",
        here / "assets" / "echo-logo.png",
        Path.cwd() / "assets" / "echo-logo.png",
    ):
        if cand.exists():
            return cand
    return None


def _load_logo_pil() -> tuple[Image.Image, float] | None:
    """Load and tightly crop the transparent ECHO logo PIL Image + width/height aspect."""
    if "default" in _LOGO_PIL_CACHE:
        return _LOGO_PIL_CACHE["default"]
    p = find_echo_logo()
    if p is None:
        _LOGO_PIL_CACHE["default"] = None
        return None
    try:
        im = Image.open(str(p)).convert("RGBA")
        bbox = im.getbbox()
        if bbox is not None:
            im = im.crop(bbox)
        aspect = float(im.width) / max(1.0, float(im.height))
        _LOGO_PIL_CACHE["default"] = (im, aspect)
        return im, aspect
    except Exception:
        _LOGO_PIL_CACHE["default"] = None
        return None


def _render_logo_rgb_float(
    im_rgba: Image.Image,
    target_w_px: int,
    target_h_px: int,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Alpha-composite logo onto solid background and LANCZOS-resize in Pillow -> float32 [0, 1] RGB.

    Pre-compositing onto bg_rgb in Pillow + resizing with clamped PIL LANCZOS completely avoids
    Matplotlib Agg's uint8 Lanczos alpha-overshoot (255 -> 256 -> 0) hollow-interior bug.
    """
    tw = max(16, int(round(target_w_px)))
    th = max(8, int(round(target_h_px)))
    # Composite at native resolution first, then downsample with Pillow LANCZOS (clamped uint8, zero halo/hollowing)
    bg = Image.new("RGBA", im_rgba.size, (*bg_rgb, 255))
    flat = Image.alpha_composite(bg, im_rgba).convert("RGB")
    resized = flat.resize((tw, th), _RESAMPLE_LANCZOS)
    return (np.asarray(resized, dtype=np.float32) * np.float32(1.0 / 255.0)).clip(0.0, 1.0)


def add_echo_logo(
    fig: Any,
    x: float = 0.014,
    y_top: float = 0.986,
    height: float = 0.054,
    max_width: float = 0.24,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> float:
    """Place the solid, crisp ECHO logo in the top-left corner of `fig`.

    Returns `title_x`: the recommended horizontal start position (figure fraction) for the
    title text immediately to the right of the logo with clean spacing and zero overlap.
    """
    loaded = _load_logo_pil()
    if loaded is None:
        return x
    im_rgba, logo_aspect = loaded
    fig_w, fig_h = fig.get_size_inches()
    w_frac = height * logo_aspect * (float(fig_h) / max(0.1, float(fig_w)))
    if w_frac > max_width:
        scale = max_width / w_frac
        w_frac = max_width
        height = height * scale

    # Render at 2x target pixel resolution (capped at native size) via clamped PIL LANCZOS,
    # then display with strictly non-negative bilinear interpolation (zero overshoot possible!)
    dpi_est = max(120.0, float(fig.get_dpi()))
    tw = min(im_rgba.width, max(64, int(round(w_frac * float(fig_w) * dpi_est * 2.0))))
    th = min(im_rgba.height, max(20, int(round(height * float(fig_h) * dpi_est * 2.0))))
    rgb_f = _render_logo_rgb_float(im_rgba, tw, th, bg_rgb=bg_rgb)

    ax_logo = fig.add_axes([x, y_top - height, w_frac, height], zorder=50)
    ax_logo.imshow(rgb_f, interpolation="bilinear")
    ax_logo.axis("off")
    return x + w_frac + 0.016


def draw_branded_header(
    fig: Any,
    title: str,
    right_text: str = "",
    y_center: float = 0.954,
    logo_x: float = 0.014,
    logo_height: float = 0.052,
    title_fontsize: float = 11.2,
    right_fontsize: float = 9.8,
    text_dark: str = "#111827",
    text_muted: str = "#4B5563",
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> None:
    """Render standardized top-left ECHO logo + subtle divider + title + right-aligned valid time."""
    y_top = min(0.992, y_center + 0.5 * logo_height)
    tx = add_echo_logo(fig, x=logo_x, y_top=y_top, height=logo_height, bg_rgb=bg_rgb)
    if tx > logo_x + 0.02:
        fig.text(tx - 0.008, y_center, "|", ha="center", va="center", fontsize=title_fontsize, color="#CBD5E1")
    fig.text(tx, y_center, title, ha="left", va="center", fontsize=title_fontsize, fontweight="bold", color=text_dark)
    if right_text:
        fig.text(0.982, y_center, right_text, ha="right", va="center", fontsize=right_fontsize, color=text_muted)


def _detect_header_logo_bbox(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Detect exact pixel bbox (x0, y0, x1, y1) of the top-left ECHO logo left of the '|' divider."""
    h, w = rgb.shape[:2]
    hdr_h = max(36, int(round(0.088 * h))) if h < 600 else min(int(round(0.072 * h)), 72)
    hdr_w = max(120, int(round(0.24 * w)))
    hdr = rgb[:hdr_h, :hdr_w]
    nonwhite = np.any(hdr < 240, axis=2)
    cols = np.any(nonwhite, axis=0)
    runs: list[tuple[int, int]] = []
    in_run, rs = False, 0
    for x in range(len(cols)):
        if cols[x] and not in_run:
            rs, in_run = x, True
        elif not cols[x] and in_run:
            runs.append((rs, x - 1))
            in_run = False
    if in_run:
        runs.append((rs, len(cols) - 1))
    if len(runs) < 3:
        return None
    x0 = runs[0][0]
    if x0 > int(0.035 * w):
        return None
    # Locate the '|' vertical divider (width <= 4 px, isolated by >= 4 px gap on both sides)
    x1 = None
    for k in range(2, len(runs) - 1):
        rw = runs[k][1] - runs[k][0] + 1
        gap_l = runs[k][0] - runs[k - 1][1] - 1
        gap_r = runs[k + 1][0] - runs[k][1] - 1
        if rw <= 4 and gap_l >= 4 and gap_r >= 4:
            x1 = runs[k - 1][1] + 1
            break
    # Fallback when '|' quantized to white in an 8-bit GIF palette: first wide gap (>= 11 px) after logo
    if x1 is None:
        for k in range(1, len(runs) - 1):
            gap_r = runs[k + 1][0] - runs[k][1] - 1
            if runs[k][1] - x0 >= 55 and gap_r >= 11:
                x1 = runs[k][1] + 1
                break
    if x1 is None:
        return None
    ys = np.where(np.any(nonwhite[:, x0:x1], axis=1))[0]
    if ys.size < 8:
        return None
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    aspect = float(x1 - x0) / max(1.0, float(y1 - y0))
    if not (2.2 <= aspect <= 5.6):
        return None
    # If faint subtitle quantized out on 8-bit GIFs, restore exact full 3.16:1 logo height
    y1 = max(y1, min(h - 1, y0 + int(round((x1 - x0) / 3.16))))
    return x0, y0, x1, y1


def _make_logo_patch_pil(w_px: int, h_px: int, bg_rgb: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    loaded = _load_logo_pil()
    if loaded is None:
        raise RuntimeError("assets/echo-logo.png not found")
    im_rgba, aspect = loaded
    # Fit exact 3.16:1 logo centered inside (w_px, h_px) without stretching
    if float(w_px) / max(1.0, float(h_px)) >= aspect:
        th = max(8, h_px)
        tw = max(16, int(round(th * aspect)))
    else:
        tw = max(16, w_px)
        th = max(8, int(round(tw / aspect)))
    bg = Image.new("RGBA", im_rgba.size, (*bg_rgb, 255))
    flat = Image.alpha_composite(bg, im_rgba).convert("RGB")
    resized = flat.resize((tw, th), _RESAMPLE_LANCZOS)
    canvas = Image.new("RGB", (w_px, h_px), bg_rgb)
    canvas.paste(resized, ((w_px - tw) // 2, (h_px - th) // 2))
    return canvas


def restamp_png(path: Path) -> bool:
    """In-place replace top-left hollow ECHO logo on an existing PNG with solid Pillow LANCZOS logo."""
    with Image.open(str(path)) as im0:
        im = im0.convert("RGB")
    rgb = np.asarray(im)
    bbox = _detect_header_logo_bbox(rgb)
    if bbox is None:
        return False
    x0, y0, x1, y1 = bbox
    patch = _make_logo_patch_pil(x1 - x0, y1 - y0)
    # Clear 1px fringe around old hollow logo safely (staying clear of '|' divider)
    im.paste((255, 255, 255), (max(0, x0 - 1), max(0, y0 - 1), x1 + 1, y1 + 1))
    im.paste(patch, (x0, y0))
    tmp = path.with_suffix(".restamp.png")
    im.save(str(tmp), format="PNG")
    tmp.replace(path)
    return True


def restamp_gif(path: Path) -> bool:
    """In-place replace top-left hollow ECHO logo across all frames of an existing GIF."""
    pal_mode = getattr(getattr(Image, "Palette", Image), "ADAPTIVE", 1)
    frames_out: list[Image.Image] = []
    durations: list[int] = []
    bbox = None
    patch = None
    with Image.open(str(path)) as im:
        n_frames = getattr(im, "n_frames", 1)
        loop = im.info.get("loop", 0)
        for idx in range(n_frames):
            im.seek(idx)
            durations.append(int(im.info.get("duration", 300)))
            fr = im.convert("RGB")
            if bbox is None:
                bbox = _detect_header_logo_bbox(np.asarray(fr))
                if bbox is None:
                    return False
                x0, y0, x1, y1 = bbox
                patch = _make_logo_patch_pil(x1 - x0, y1 - y0)
            x0, y0, x1, y1 = bbox
            fr.paste((255, 255, 255), (max(0, x0 - 1), max(0, y0 - 1), x1 + 1, y1 + 1))
            assert patch is not None
            fr.paste(patch, (x0, y0))
            frames_out.append(fr.convert("P", palette=pal_mode, colors=256))
    if not frames_out:
        return False
    tmp = path.with_suffix(".restamp.gif")
    frames_out[0].save(
        str(tmp),
        save_all=True,
        append_images=frames_out[1:],
        duration=durations,
        loop=loop,
        optimize=True,
    )
    tmp.replace(path)
    return True


def restamp_directory(
    root_dir: str | Path,
    include_gifs: bool = False,
    gifs_only: bool = False,
    workers: int = 8,
) -> dict[str, int]:
    """Parallel in-place ECHO logo restamper across all PNGs (and optionally GIFs) under `root_dir`."""
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

    root = Path(root_dir)
    pngs = [] if gifs_only else sorted(p for p in root.rglob("*.png") if not p.name.endswith(".restamp.png"))
    gifs = sorted(p for p in root.rglob("*.gif") if not p.name.endswith(".restamp.gif")) if (include_gifs or gifs_only) else []

    n_png = 0
    if pngs:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for ok in ex.map(restamp_png, pngs):
                if ok:
                    n_png += 1
    n_gif = 0
    if gifs:
        with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
            for ok in ex.map(restamp_gif, gifs):
                if ok:
                    n_gif += 1
    parts = []
    if not gifs_only:
        parts.append(f"{n_png}/{len(pngs)} PNGs")
    if include_gifs or gifs_only:
        parts.append(f"{n_gif}/{len(gifs)} GIFs")
    print(f"[branding] Restamped {' and '.join(parts)} in {root}", flush=True)
    return {"pngs": n_png, "pngs_total": len(pngs), "gifs": n_gif, "gifs_total": len(gifs)}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="ECHO top-left logo restamper")
    ap.add_argument("--restamp-dir", required=True, help="Directory of PNGs/GIFs to restamp in-place")
    ap.add_argument("--include-gifs", action="store_true", help="Also restamp all frames of GIFs")
    ap.add_argument("--gifs-only", action="store_true", help="Restamp only GIFs (skip already-done PNGs)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel workers")
    args = ap.parse_args()
    restamp_directory(args.restamp_dir, include_gifs=args.include_gifs, gifs_only=args.gifs_only, workers=args.workers)
