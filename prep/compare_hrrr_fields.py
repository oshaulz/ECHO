#!/usr/bin/env python3
"""Head-to-head ECHO 2 km vs. NOAA HRRR 3 km field comparison (T2m, Td2m, Wind10m, optional 500 hPa jet).

Fetches only the required GRIB2 byte ranges (~1-2 MB/field) from NOAA AWS HRRR `.idx` files,
computes spatial RMSE / Bias / Pearson r over HRRR CONUS coverage at +3h & +6h, and renders
minimal CMRA-style 2-pane real-map PNGs with Natural Earth 50m vector outlines.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_drivers import rotate_grid_winds_to_earth
from grid import LambertConformalProjection
from plot_branding import draw_branded_header
from make_gifs import (
    _FRAME_GRAY,
    _TEXT_DARK,
    _TEXT_MUTED,
    _WIND_CMAP,
    _fig_to_pil,
    _parse_init_utc,
    build_projected_map_layers,
)

try:
    from netCDF4 import Dataset
except ImportError:
    Dataset = None

try:
    import requests
except ImportError:
    requests = None

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None

HRRR_AWS_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"

_T2M_CMAP = LinearSegmentedColormap.from_list(
    "echo_t2m",
    [(0.00, "#3b1c6d"), (0.18, "#2b59c3"), (0.35, "#56b4e9"), (0.50, "#f2f6fa"), (0.64, "#fee08b"), (0.82, "#f46d43"), (1.00, "#a50026")],
)
_TD_CMAP = LinearSegmentedColormap.from_list(
    "echo_td2m",
    [(0.00, "#7a5230"), (0.25, "#c9a679"), (0.45, "#d8d4c5"), (0.62, "#8fd1b8"), (0.80, "#2da06e"), (1.00, "#0b5d3b")],
)
_JET_CMAP = LinearSegmentedColormap.from_list(
    "echo_jet500",
    [(0.00, "#f7f7fb"), (0.25, "#9ecae1"), (0.50, "#3182bd"), (0.72, "#f03b20"), (0.88, "#bd0026"), (1.00, "#67001f")],
)

_RAOB_500_STATIONS: tuple[tuple[str, float, float], ...] = (
    ("KUIL", 47.95, -124.55), ("KSLE", 44.91, -123.00), ("KMFR", 42.37, -122.87), ("KOAK", 37.73, -122.22),
    ("KVBG", 34.75, -120.57), ("KNKX", 32.85, -117.12), ("KOTX", 47.68, -117.63), ("KBOI", 43.56, -116.21),
    ("KLKN", 40.87, -115.73), ("KSLC", 40.77, -111.97), ("KFGZ", 35.23, -111.82), ("KTUS", 32.12, -110.93),
    ("KTFX", 47.46, -111.38), ("KRIW", 43.06, -108.47), ("KDNR", 39.75, -104.87), ("KABQ", 35.04, -106.62),
    ("KEPZ", 31.87, -106.70), ("KBIS", 46.77, -100.75), ("KUNR", 44.07, -103.21), ("KLBF", 41.13, -100.68),
    ("KDDC", 37.76, -99.97),  ("KAMA", 35.23, -101.70), ("KMAF", 31.94, -102.19), ("KDRT", 29.37, -100.92),
    ("KMPX", 44.85, -93.56),  ("KOAX", 41.32, -96.37),  ("KTOP", 39.07, -95.62),  ("KOUN", 35.18, -97.44),
    ("KFWD", 32.83, -97.30),  ("KCRP", 27.77, -97.50),  ("KINL", 48.57, -93.38),  ("KGRB", 44.49, -88.13),
    ("KDVN", 41.61, -90.58),  ("KSGF", 37.23, -93.40),  ("KLZK", 34.84, -92.26),  ("KSHV", 32.45, -93.84),
    ("KLCH", 30.12, -93.22),  ("KAPX", 44.91, -84.72),  ("KDTX", 42.70, -83.47),  ("KILX", 40.15, -89.34),
    ("KBNA", 36.25, -86.56),  ("KBMX", 33.17, -86.77),  ("KJAN", 32.32, -90.08),  ("KLIX", 30.34, -89.83),
    ("KBUF", 42.94, -78.74),  ("KPIT", 40.53, -80.22),  ("KILN", 39.42, -83.82),  ("KGSO", 36.09, -79.95),
    ("KFFC", 33.36, -84.57),  ("KTLH", 30.40, -84.35),  ("KJAX", 30.49, -81.69),  ("KMFL", 25.75, -80.38),
    ("KALY", 42.69, -73.83),  ("KGYX", 43.89, -70.26),  ("KCAR", 46.87, -68.01),  ("KOKX", 40.87, -72.86),
    ("KIAD", 38.98, -77.47),  ("KMHX", 34.78, -76.88),  ("KCHH", 41.67, -69.97),  ("WMW",  46.38, -75.97),
    ("WMO",  51.27, -80.65),  ("WPL",  51.45, -90.20),  ("CWSE", 53.55, -114.11), ("CWVK", 50.22, -119.28),
    ("CWZU", 50.68, -127.37), ("CYQD", 53.97, -101.10), ("CYYE", 58.84, -122.60), ("CWQI", 43.87, -66.10),
)


def fetch_raob_500mb_obs(
    valid_dt: datetime,
    cache_dir: Path,
    obs_csv_fallback: str | Path | None = None,
    timeout: int = 8,
) -> list[dict[str, float | str]]:
    """Fetch exact 500 hPa (490-510 hPa) wind obs from real 00Z/12Z North America RAOB weather balloons."""
    v = valid_dt.astimezone(timezone.utc)
    if v.hour not in (0, 12):
        return []
    ts_str = v.strftime("%Y%m%d%H00")
    cache_p = cache_dir / f"raob_500mb_{ts_str}.json"
    if cache_p.exists() and cache_p.stat().st_size > 100:
        try:
            data = json.loads(cache_p.read_text())
            if data:
                return data
        except Exception:
            pass

    out: list[dict[str, float | str]] = []
    if requests is not None:
        def _one(item: tuple[str, float, float]) -> dict[str, float | str] | None:
            sid, slat, slon = item
            try:
                r = requests.get("https://mesonet.agron.iastate.edu/json/raob.py", params={"ts": ts_str, "station": sid}, timeout=timeout)
                if r.status_code != 200:
                    return None
                profs = (r.json() or {}).get("profiles") or []
                if not profs:
                    return None
                best, best_dp = None, 999.0
                for lv in profs[0].get("profile", []):
                    p, drct, sknt = lv.get("pres"), lv.get("drct"), lv.get("sknt")
                    if p is None or drct is None or sknt is None:
                        continue
                    dp = abs(float(p) - 500.0)
                    if dp <= 10.0 and dp < best_dp:
                        best_dp, best = dp, (float(drct), float(sknt) * 0.514444)
                if best is None or not (0.0 <= best[1] <= 120.0):
                    return None
                rad = math.radians(best[0])
                return {"sid": sid, "lat": slat, "lon": slon, "u": -best[1] * math.sin(rad), "v": -best[1] * math.cos(rad), "spd": best[1]}
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=8) as ex:
            for rec in ex.map(_one, _RAOB_500_STATIONS):
                if rec is not None:
                    out.append(rec)

    if not out and obs_csv_fallback is not None and Path(obs_csv_fallback).exists():
        by_stn: dict[str, dict[str, Any]] = {}
        with open(obs_csv_fallback, newline="") as f:
            for row in csv.DictReader(f):
                sid = row.get("station_id", "")
                tp = row.get("type", "")
                if not sid.startswith("RAOB_") or tp not in ("U3D", "V3D"):
                    continue
                zm = float(row["z_m"])
                if not (4800.0 <= zm <= 6000.0):
                    continue
                dz = abs(zm - 5450.0)
                cur = by_stn.setdefault(sid, {"lat": float(row["lat"]), "lon": float(row["lon"])})
                if tp not in cur or dz < cur[f"{tp}_dz"]:
                    cur[tp], cur[f"{tp}_dz"] = float(row["value"]), dz
        for sid, d in by_stn.items():
            if "U3D" in d and "V3D" in d:
                u, v_c = d["U3D"], d["V3D"]
                out.append({"sid": sid, "lat": d["lat"], "lon": d["lon"], "u": u, "v": v_c, "spd": math.hypot(u, v_c)})

    if out:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(out))
    return out


def verify_500mb_against_raob(
    raob_obs: list[dict[str, float | str]],
    lat_c: np.ndarray,
    lon_c: np.ndarray,
    models: dict[str, tuple[np.ndarray, np.ndarray]],
    max_dist_deg: float = 0.25,
) -> dict[str, dict[str, float]]:
    """Verify Earth-relative 500 hPa (u, v) grids against real RAOB weather balloons."""
    if not raob_obs or cKDTree is None:
        return {}
    tree = cKDTree(np.column_stack([lat_c.ravel(), lon_c.ravel()]))
    qlat = np.array([float(r["lat"]) for r in raob_obs])
    qlon = np.array([float(r["lon"]) for r in raob_obs])
    uo = np.array([float(r["u"]) for r in raob_obs])
    vo = np.array([float(r["v"]) for r in raob_obs])
    so = np.array([float(r["spd"]) for r in raob_obs])
    dists, nn = tree.query(np.column_stack([qlat, qlon]), k=1)
    in_dom = dists <= max_dist_deg

    # Match exact common valid balloon subset across all models
    valid = in_dom.copy()
    for um, vm in models.values():
        u_s, v_s = um.ravel()[nn], vm.ravel()[nn]
        valid &= np.isfinite(u_s) & np.isfinite(v_s)
    if not np.any(valid):
        return {}

    res: dict[str, dict[str, float]] = {}
    for name, (um, vm) in models.items():
        u_m = um.ravel()[nn][valid].astype(np.float64)
        v_m = vm.ravel()[nn][valid].astype(np.float64)
        s_m = np.hypot(u_m, v_m)
        du, dv, ds = u_m - uo[valid], v_m - vo[valid], s_m - so[valid]
        res[name] = {
            "n": int(np.sum(valid)),
            "vec_rmse": float(np.sqrt(np.mean(du * du + dv * dv))),
            "spd_rmse": float(np.sqrt(np.mean(ds * ds))),
            "spd_mae": float(np.mean(np.abs(ds))),
            "spd_bias": float(np.mean(ds)),
            "u_rmse": float(np.sqrt(np.mean(du * du))),
            "v_rmse": float(np.sqrt(np.mean(dv * dv))),
        }
    return res


def _sample_reg_bilinear(slat: np.ndarray, slon: np.ndarray, vals: np.ndarray, q_lat: np.ndarray, q_lon: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy bilinear sampling of global 0.25 deg regular lat-lon (ECMWF/GFS) onto (q_lat, q_lon)."""
    slat = np.asarray(slat, dtype=np.float64)
    slon = ((np.asarray(slon, dtype=np.float64) + 180.0) % 360.0) - 180.0
    if slat[0] > slat[-1]:
        slat, vals = slat[::-1], vals[::-1, :]
    order_x = np.argsort(slon)
    slon, vals = slon[order_x], vals[:, order_x]
    dlat = (slat[-1] - slat[0]) / max(1, len(slat) - 1)
    dlon = (slon[-1] - slon[0]) / max(1, len(slon) - 1)
    fy = np.clip((q_lat - slat[0]) / dlat, 0.0, len(slat) - 1.000001)
    fx = np.clip((q_lon - slon[0]) / dlon, 0.0, len(slon) - 1.000001)
    j0, i0 = fy.astype(np.int32), fx.astype(np.int32)
    wy, wx = (fy - j0).astype(np.float32), (fx - i0).astype(np.float32)
    return (
        (1.0 - wy) * ((1.0 - wx) * vals[j0, i0] + wx * vals[j0, i0 + 1])
        + wy * ((1.0 - wx) * vals[j0 + 1, i0] + wx * vals[j0 + 1, i0 + 1])
    ).astype(np.float32)


def _fetch_ecmwf_gfs_500mb_analysis(
    valid_dt: datetime, cache_dir: Path, timeout: int = 20
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str] | None:
    """Fetch independent 500 hPa (u, v) f000 analysis: ECMWF IFS 4D-Var (00/06/12/18Z) -> GFS 0.25 deg fallback."""
    if requests is None:
        return None
    v = valid_dt.astimezone(timezone.utc)
    if v.hour not in (0, 6, 12, 18):
        return None
    ymd, hh = v.strftime("%Y%m%d"), f"{v.hour:02d}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _read_grib_uv(p_u: Path, p_v: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        try:
            import cfgrib as _cfgrib
            res = []
            lat1, lon1 = None, None
            for p in (p_u, p_v):
                ds_l = _cfgrib.open_datasets(str(p), backend_kwargs={"indexpath": "", "errors": "ignore"})
                if not ds_l:
                    return None
                ds = ds_l[0]
                da = ds[next(iter(ds.data_vars))]
                if lat1 is None:
                    lat1 = np.asarray(da["latitude"].values, dtype=np.float64)
                    lon1 = np.asarray(da["longitude"].values, dtype=np.float64)
                arr = np.asarray(da.values, dtype=np.float32)
                while arr.ndim > 2:
                    arr = arr[0]
                res.append(arr)
                ds.close()
            assert lat1 is not None and lon1 is not None
            return lat1, lon1, res[0], res[1]
        except Exception:
            return None

    # 1. Primary: ECMWF Open Data IFS 0.25 deg 4D-Var Analysis (oper at 00/12Z, scda at 06/18Z)
    stream = "oper" if v.hour in (0, 12) else "scda"
    ec_base = f"https://data.ecmwf.int/forecasts/{ymd}/{hh}z/ifs/0p25/{stream}/{ymd}{hh}0000-0h-{stream}-fc"
    pu_ec, pv_ec = cache_dir / f"ecmwf_u500_{ymd}{hh}.grib2", cache_dir / f"ecmwf_v500_{ymd}{hh}.grib2"
    try:
        if not (pu_ec.exists() and pv_ec.exists() and pu_ec.stat().st_size > 2048 and pv_ec.stat().st_size > 2048):
            ri = requests.get(ec_base + ".index", timeout=timeout)
            if ri.status_code == 200:
                ranges: dict[str, tuple[int, int]] = {}
                for ln in ri.text.splitlines():
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    if rec.get("levtype") == "pl" and str(rec.get("levelist")) == "500" and rec.get("param") in ("u", "v"):
                        off, length = int(rec["_offset"]), int(rec["_length"])
                        ranges[str(rec["param"])] = (off, off + length - 1)
                if "u" in ranges and "v" in ranges:
                    for key, dst_p in (("u", pu_ec), ("v", pv_ec)):
                        a, b = ranges[key]
                        rr = requests.get(ec_base + ".grib2", headers={"Range": f"bytes={a}-{b}"}, timeout=timeout)
                        if rr.status_code in (200, 206) and len(rr.content) > 1024:
                            dst_p.write_bytes(rr.content)
        if pu_ec.exists() and pv_ec.exists() and pu_ec.stat().st_size > 2048 and pv_ec.stat().st_size > 2048:
            got = _read_grib_uv(pu_ec, pv_ec)
            if got is not None:
                return got[0], got[1], got[2], got[3], f"ECMWF IFS 4D-Var ({hh}Z f000)"
    except Exception:
        pass

    # 2. Fallback: NOAA GFS 0.25 deg f000 Analysis
    gfs_base = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f000"
    pu_g, pv_g = cache_dir / f"gfs_u500_{ymd}{hh}.grib2", cache_dir / f"gfs_v500_{ymd}{hh}.grib2"
    try:
        if not (pu_g.exists() and pv_g.exists() and pu_g.stat().st_size > 2048 and pv_g.stat().st_size > 2048):
            ri = requests.get(gfs_base + ".idx", timeout=timeout)
            if ri.status_code == 200:
                offs = [(int(ln.split(":")[1]), ln) for ln in ri.text.splitlines() if len(ln.split(":")) >= 5]
                for tok, dst_p in ((":UGRD:500 mb:", pu_g), (":VGRD:500 mb:", pv_g)):
                    for i, (s_off, ln) in enumerate(offs):
                        if tok in ln:
                            e_off = (offs[i + 1][0] - 1) if (i + 1 < len(offs)) else None
                            hdr = {"Range": f"bytes={s_off}-{e_off}" if e_off is not None else f"bytes={s_off}-"}
                            rr = requests.get(gfs_base, headers=hdr, timeout=timeout)
                            if rr.status_code in (200, 206) and len(rr.content) > 1024:
                                dst_p.write_bytes(rr.content)
                            break
        if pu_g.exists() and pv_g.exists() and pu_g.stat().st_size > 2048 and pv_g.stat().st_size > 2048:
            got = _read_grib_uv(pu_g, pv_g)
            if got is not None:
                return got[0], got[1], got[2], got[3], f"GFS 0.25\u00b0 Analysis ({hh}Z f000)"
    except Exception:
        pass
    return None


def _render_3pane_jet(
    truth_2d: np.ndarray,
    echo_2d: np.ndarray,
    hrrr_2d: np.ndarray,
    crop_layers: list[tuple[list[np.ndarray], str, float, int]],
    vdt: datetime,
    lh: int,
    out_png: Path,
    truth_label: str = "Valid-Time Analysis (f000)",
    dpi: int = 120,
) -> None:
    ny_c, nx_c = echo_2d.shape
    fig_w, pw = 15.2, 0.296
    aspect = float(ny_c) / float(max(1, nx_c))
    fig_h = max(3.6, min(6.2, (fig_w * pw * aspect) / 0.78))
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#FFFFFF")
    draw_branded_header(fig, f"500 hPa Jet Speed \u00b7 {truth_label} vs. ECHO 2 km vs. HRRR 3 km", f"{vdt.strftime('%Y-%m-%d %H:%MZ')}  (+{lh:02d}h)", y_center=0.946, logo_height=0.058, title_fontsize=10.8, right_fontsize=9.8, text_dark=_TEXT_DARK, text_muted=_TEXT_MUTED)

    cax = fig.add_axes([0.042, 0.06, 0.012, 0.78])
    sm = plt.cm.ScalarMappable(norm=Normalize(vmin=10.0, vmax=70.0), cmap=_JET_CMAP)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical", ticks=[10, 20, 30, 40, 50, 60, 70])
    cax.yaxis.set_ticks_position("left")
    cax.yaxis.set_label_position("left")
    cb.set_label("m/s", fontsize=9.0, color=_TEXT_MUTED, labelpad=4)
    cb.ax.tick_params(labelsize=8.0, length=2.5, width=0.6, color=_FRAME_GRAY, labelcolor=_TEXT_MUTED)
    cb.outline.set_edgecolor(_FRAME_GRAY)
    cb.outline.set_linewidth(0.6)

    for ptitle, pdata, x0 in ((truth_label, truth_2d, 0.068), ("ECHO 2 km", echo_2d, 0.378), ("HRRR 3 km", hrrr_2d, 0.688)):
        ax = fig.add_axes([x0, 0.06, pw, 0.78], facecolor="#FFFFFF")
        ax.imshow(np.ma.masked_invalid(pdata), origin="lower", cmap=_JET_CMAP, vmin=10.0, vmax=70.0, interpolation="bilinear", zorder=2)
        for segs, col, lw, zo in crop_layers:
            if segs:
                ax.add_collection(LineCollection(segs, colors=col, linewidths=lw * 0.8, zorder=zo, antialiased=True))
        ax.set_title(ptitle, fontsize=9.8, fontweight="bold", color=_TEXT_DARK, pad=5)
        ax.set_xlim(-0.5, nx_c - 0.5)
        ax.set_ylim(-0.5, ny_c - 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(_FRAME_GRAY)
            sp.set_linewidth(0.6)

    im = _fig_to_pil(fig, dpi=dpi)
    plt.close(fig)
    im.save(str(out_png))
    print(f"[compare-hrrr] Wrote {out_png}", flush=True)


def q2m_to_dewpoint_c(q2m: np.ndarray, t2m_k: np.ndarray, h_topo: np.ndarray) -> np.ndarray:
    """Compute 2 m dewpoint [deg C] from specific humidity [kg/kg], T2m [K], and terrain height [m]."""
    p_sfc = 101325.0 * np.power(1.0 - 2.25577e-5 * np.clip(h_topo.astype(np.float64), 0.0, 6500.0), 5.25588)
    q = np.clip(q2m.astype(np.float64), 1.0e-6, 0.05)
    e_hpa = (q * p_sfc / (0.62198 + 0.37802 * q)) * 0.01
    ln_e = np.log(np.maximum(e_hpa, 1.0e-4) / 6.112)
    td_c = (243.5 * ln_e) / (17.67 - ln_e)
    return np.minimum(t2m_k.astype(np.float64) - 273.15, td_c).astype(np.float32)


def _fetch_hrrr_vars(
    init_dt: datetime,
    lead_h: int,
    product: str,
    tokens: dict[str, str],
    cache_dir: Path,
    timeout: int = 20,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]] | None:
    """Fetch selected HRRR fields via `.idx` byte-range requests (~1-2 MB each)."""
    if requests is None:
        return None
    cyc = init_dt.astimezone(timezone.utc)
    ymd, hh, ff = cyc.strftime("%Y%m%d"), f"{cyc.hour:02d}", f"{lead_h:02d}"
    base_url = f"{HRRR_AWS_BASE}/hrrr.{ymd}/conus/hrrr.t{hh}z.{product}f{ff}.grib2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_lines: list[tuple[int, str]] | None = None
    out_vars: dict[str, np.ndarray] = {}
    lat2: np.ndarray | None = None
    lon2: np.ndarray | None = None

    for key, tok in tokens.items():
        gb_p = cache_dir / f"hrrr_{product}_{key}_{ymd}{hh}_f{ff}.grib2"
        if not (gb_p.exists() and gb_p.stat().st_size > 2048):
            if idx_lines is None:
                r_idx = requests.get(base_url + ".idx", timeout=timeout)
                if r_idx.status_code != 200:
                    return None
                idx_lines = [(int(ln.split(":")[1]), ln) for ln in r_idx.text.splitlines() if len(ln.split(":")) >= 5]
            rg = None
            for i, (start, ln) in enumerate(idx_lines):
                if tok in ln:
                    end = (idx_lines[i + 1][0] - 1) if (i + 1 < len(idx_lines)) else None
                    rg = (start, end)
                    break
            if rg is None:
                continue
            hdr = {"Range": f"bytes={rg[0]}-{rg[1]}" if rg[1] is not None else f"bytes={rg[0]}-"}
            rr = requests.get(base_url, headers=hdr, timeout=timeout)
            if rr.status_code not in (200, 206) or len(rr.content) < 1024:
                continue
            gb_p.write_bytes(rr.content)
        try:
            import cfgrib as _cfgrib
            ds_list = _cfgrib.open_datasets(str(gb_p), backend_kwargs={"indexpath": "", "errors": "ignore"})
            if not ds_list:
                continue
            ds = ds_list[0]
            da = ds[next(iter(ds.data_vars))]
            if lat2 is None:
                lat2 = np.asarray(da["latitude"].values, dtype=np.float64)
                lon2 = ((np.asarray(da["longitude"].values, dtype=np.float64) + 180.0) % 360.0) - 180.0
            arr = np.asarray(da.values, dtype=np.float32)
            while arr.ndim > 2:
                arr = arr[0]
            out_vars[key] = arr
            if key in ("u500", "v500") and "GRIB_uvRelativeToGrid" in da.attrs:
                out_vars["_uv_grid_rel"] = np.asarray(int(da.attrs["GRIB_uvRelativeToGrid"]) == 1)
            ds.close()
        except Exception:
            continue
    return (lat2, lon2, out_vars) if (lat2 is not None and lon2 is not None and out_vars) else None


def compute_field_stats(echo_v: np.ndarray, hrrr_v: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Compute spatial RMSE, MAE, Bias (ECHO - HRRR), and Pearson r over valid HRRR coverage."""
    vm = mask & np.isfinite(echo_v) & np.isfinite(hrrr_v)
    if not np.any(vm):
        return {"n": 0, "rmse": float("nan"), "mae": float("nan"), "bias": float("nan"), "r": float("nan")}
    e = echo_v[vm].astype(np.float64)
    h = hrrr_v[vm].astype(np.float64)
    diff = e - h
    r = float(np.corrcoef(e, h)[0, 1]) if (np.std(e) > 1e-9 and np.std(h) > 1e-9) else float("nan")
    return {
        "n": int(len(e)),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "mae": float(np.mean(np.abs(diff))),
        "bias": float(np.mean(diff)),
        "r": r,
    }


def _render_2pane(
    echo_2d: np.ndarray,
    hrrr_2d: np.ndarray,
    crop_layers: list[tuple[list[np.ndarray], str, float, int]],
    title: str,
    units: str,
    vdt: datetime,
    lh: int,
    cmap: Any,
    vmin: float,
    vmax: float,
    ticks: list[float],
    out_png: Path,
    dpi: int = 120,
) -> None:
    ny_c, nx_c = echo_2d.shape
    fig_w, pw = 12.6, 0.445
    aspect = float(ny_c) / float(max(1, nx_c))
    fig_h = max(3.9, min(6.2, (fig_w * pw * aspect) / 0.78))
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#FFFFFF")
    draw_branded_header(fig, f"{title} \u00b7 ECHO 2 km vs. HRRR 3 km", f"{vdt.strftime('%Y-%m-%d %H:%MZ')}  (+{lh:02d}h)", y_center=0.946, logo_height=0.056, title_fontsize=11.0, right_fontsize=9.6, text_dark=_TEXT_DARK, text_muted=_TEXT_MUTED)

    cax = fig.add_axes([0.044, 0.06, 0.014, 0.78])
    sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical", ticks=ticks)
    cax.yaxis.set_ticks_position("left")
    cax.yaxis.set_label_position("left")
    cb.set_label(units, fontsize=9.0, color=_TEXT_MUTED, labelpad=4)
    cb.ax.tick_params(labelsize=8.0, length=2.5, width=0.6, color=_FRAME_GRAY, labelcolor=_TEXT_MUTED)
    cb.outline.set_edgecolor(_FRAME_GRAY)
    cb.outline.set_linewidth(0.6)

    for ptitle, pdata, x0 in (("ECHO 2 km", echo_2d, 0.072), ("HRRR 3 km", hrrr_2d, 0.535)):
        ax = fig.add_axes([x0, 0.06, pw, 0.78], facecolor="#FFFFFF")
        ma = np.ma.masked_invalid(pdata)
        ax.imshow(ma, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear", zorder=2)
        for segs, col, lw, zo in crop_layers:
            if segs:
                ax.add_collection(LineCollection(segs, colors=col, linewidths=lw * 0.85, zorder=zo, antialiased=True))
        ax.set_title(ptitle, fontsize=9.8, fontweight="bold", color=_TEXT_DARK, pad=5)
        ax.set_xlim(-0.5, nx_c - 0.5)
        ax.set_ylim(-0.5, ny_c - 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(_FRAME_GRAY)
            sp.set_linewidth(0.6)

    im = _fig_to_pil(fig, dpi=dpi)
    plt.close(fig)
    im.save(str(out_png))
    print(f"[compare-hrrr] Wrote {out_png}", flush=True)


def run_field_comparison(
    forecast_nc: str | Path,
    out_dir: str | Path,
    cache_dir: str | Path = "/tmp/echo_hrrr_fields_cache",
    lead_hours: tuple[int, ...] = (3, 6),
    stride: int = 2,
    dpi: int = 120,
    ne_cache_dir: str | Path | None = None,
    obs_raob_00z: str | Path | None = None,
) -> dict[int, dict[str, Any]]:
    if Dataset is None:
        raise RuntimeError("netCDF4 required for compare_hrrr_fields.py")
    out_p, c_p = Path(out_dir), Path(cache_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    c_p.mkdir(parents=True, exist_ok=True)
    ne_dir = Path(ne_cache_dir) if ne_cache_dir is not None else (Path(__file__).resolve().parent / ".ne50m_cache")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"]})

    all_stats: dict[int, dict[str, dict[str, float]]] = {}
    with Dataset(str(forecast_nc), "r") as nc:
        times_s = np.asarray(nc.variables["time_s"][:], dtype=np.float64)
        init_dt = _parse_init_utc(nc)
        if init_dt is None:
            raise ValueError("Forecast NetCDF missing valid_time_init_utc attribute")
        lat_full = np.asarray(nc.variables["lat"][:], dtype=np.float32)
        lon_full = np.asarray(nc.variables["lon"][:], dtype=np.float32)
        ht_full = np.asarray(nc.variables["h_topo"][:], dtype=np.float32) if "h_topo" in nc.variables else np.zeros_like(lat_full)
        ny, nx = lat_full.shape
        dx, dy = float(getattr(nc, "dx", 2000.0)), float(getattr(nc, "dy", 2000.0))
        proj = LambertConformalProjection(
            float(getattr(nc, "ref_lat", 46.0)), float(getattr(nc, "ref_lon", -97.0)),
            float(getattr(nc, "truelat1", 35.0)), float(getattr(nc, "truelat2", 57.0)),
        )
        lat_ds, lon_ds = lat_full[::stride, ::stride], lon_full[::stride, ::stride]
        conus = (lat_ds >= 21.5) & (lat_ds <= 53.5) & (lon_ds >= -128.5) & (lon_ds <= -64.5)
        jj, ii = np.where(conus)
        j0, j1, i0, i1 = int(jj.min()), int(jj.max()) + 1, int(ii.min()), int(ii.max()) + 1
        lat_c, lon_c = lat_ds[j0:j1, i0:i1].astype(np.float64), lon_ds[j0:j1, i0:i1].astype(np.float64)
        ht_c = ht_full[::stride, ::stride][j0:j1, i0:i1]
        ny_c, nx_c = lat_c.shape

        raw_layers = build_projected_map_layers(proj, nx, ny, dx, dy, stride, ne_dir)
        crop_layers = [([seg - np.array([i0, j0], dtype=np.float64) for seg in segs], col, lw, zo) for segs, col, lw, zo in raw_layers]
        has_500 = ("u500_mean" in nc.variables) and ("v500_mean" in nc.variables)
        if not has_500:
            print("[compare-hrrr] Note: 500 hPa wind (u500_mean/v500_mean) is not in forecast NetCDF; comparing T2m, Td2m, and Wind10m.", flush=True)

        hrrr_nn, hrrr_in = None, None
        sfc_tokens = {
            "t2m": ":TMP:2 m above ground:",
            "dpt": ":DPT:2 m above ground:",
            "u10": ":UGRD:10 m above ground:",
            "v10": ":VGRD:10 m above ground:",
            "ushr": ":VUCSH:0-6000 m above ground:",
            "vshr": ":VVCSH:0-6000 m above ground:",
        }

        for lh in lead_hours:
            ti = int(np.argmin(np.abs(times_s - lh * 3600.0)))
            if abs(times_s[ti] - lh * 3600.0) > 1200.0:
                continue
            vdt = init_dt + timedelta(hours=lh)
            h_sfc = _fetch_hrrr_vars(init_dt, lh, "wrfsfc", sfc_tokens, c_p)
            if h_sfc is None or cKDTree is None:
                print(f"[compare-hrrr] Warning: HRRR unavailable at +{lh:02d}h", flush=True)
                continue
            if hrrr_nn is None:
                tree = cKDTree(np.column_stack([h_sfc[0].ravel(), h_sfc[1].ravel()]))
                dists, hrrr_nn = tree.query(np.column_stack([lat_c.ravel(), lon_c.ravel()]), k=1)
                hrrr_in = (dists <= 0.12).reshape(ny_c, nx_c)

            def _mask_void(arr: np.ndarray) -> np.ndarray:
                return np.where(np.isfinite(arr) & (arr > -900.0), arr, np.nan).astype(np.float32)

            def _map_hrrr(arr: np.ndarray) -> np.ndarray:
                mapped = np.where(hrrr_in, arr.ravel()[hrrr_nn].reshape(ny_c, nx_c), np.nan)
                return _mask_void(mapped)

            e_t2k = _mask_void(np.asarray(nc.variables["t2m_mean"][ti, ::stride, ::stride], dtype=np.float32)[j0:j1, i0:i1])
            e_q2 = _mask_void(np.asarray(nc.variables["q2m_mean"][ti, ::stride, ::stride], dtype=np.float32)[j0:j1, i0:i1])
            e_w10 = _mask_void(np.asarray(nc.variables["wind10m_mean"][ti, ::stride, ::stride], dtype=np.float32)[j0:j1, i0:i1])

            specs: list[tuple[str, str, str, np.ndarray, np.ndarray, Any, float, float, list[float]]] = []
            if "t2m" in h_sfc[2]:
                specs.append(("t2m", "2 m Temperature", "\u00b0C", e_t2k - 273.15, _map_hrrr(h_sfc[2]["t2m"] - 273.15), _T2M_CMAP, -35.0, 35.0, [-30, -20, -10, 0, 10, 20, 30]))
            if "dpt" in h_sfc[2]:
                specs.append(("dpt", "2 m Dewpoint", "\u00b0C", q2m_to_dewpoint_c(e_q2, e_t2k, ht_c), _map_hrrr(h_sfc[2]["dpt"] - 273.15), _TD_CMAP, -35.0, 25.0, [-30, -20, -10, 0, 10, 20]))
            if "u10" in h_sfc[2] and "v10" in h_sfc[2]:
                h_w10 = np.hypot(h_sfc[2]["u10"], h_sfc[2]["v10"])
                specs.append(("wind10m", "10 m Wind Speed", "m/s", e_w10, _map_hrrr(h_w10), _WIND_CMAP, 0.0, 24.0, [0, 4, 8, 12, 16, 20, 24]))
            if "shear_0_6_mean" in nc.variables and "ushr" in h_sfc[2] and "vshr" in h_sfc[2]:
                e_shr = _mask_void(np.asarray(nc.variables["shear_0_6_mean"][ti, ::stride, ::stride], dtype=np.float32)[j0:j1, i0:i1])
                h_shr = np.hypot(h_sfc[2]["ushr"], h_sfc[2]["vshr"])
                specs.append(("shear06", "0\u20136 km Bulk Shear", "m/s", e_shr, _map_hrrr(h_shr), _JET_CMAP, 0.0, 45.0, [0, 10, 20, 30, 40]))
            if has_500:
                h_prs = _fetch_hrrr_vars(init_dt, lh, "wrfprs", {"u500": ":UGRD:500 mb:", "v500": ":VGRD:500 mb:"}, c_p)
                if h_prs is not None and "u500" in h_prs[2] and "v500" in h_prs[2]:
                    e_u5 = _mask_void(np.asarray(nc.variables["u500_mean"][ti, ::stride, ::stride], dtype=np.float32)[j0:j1, i0:i1])
                    e_v5 = _mask_void(np.asarray(nc.variables["v500_mean"][ti, ::stride, ::stride], dtype=np.float32)[j0:j1, i0:i1])
                    e_s5 = np.hypot(e_u5, e_v5)
                    # Rotate HRRR LCC grid-relative 500 hPa winds to Earth-relative (East/North) for exact vector verification
                    if bool(h_prs[2].get("_uv_grid_rel", True)):
                        hu_e, hv_e = rotate_grid_winds_to_earth(h_prs[2]["u500"], h_prs[2]["v500"], h_prs[0], h_prs[1])
                    else:
                        hu_e, hv_e = h_prs[2]["u500"], h_prs[2]["v500"]
                    h_u5, h_v5 = _map_hrrr(hu_e), _map_hrrr(hv_e)
                    h_s5 = np.hypot(h_u5, h_v5)

                    # Independent Gridded Analysis Truth: ECMWF IFS 4D-Var (00/06/12/18Z) -> GFS 0.25 deg -> HRRR f000
                    a_u5, a_v5, truth_label = None, None, ""
                    ind_ana = _fetch_ecmwf_gfs_500mb_analysis(vdt, c_p)
                    if ind_ana is not None:
                        a_u5 = np.where(hrrr_in, _sample_reg_bilinear(ind_ana[0], ind_ana[1], ind_ana[2], lat_c, lon_c), np.nan).astype(np.float32)
                        a_v5 = np.where(hrrr_in, _sample_reg_bilinear(ind_ana[0], ind_ana[1], ind_ana[3], lat_c, lon_c), np.nan).astype(np.float32)
                        truth_label = ind_ana[4]
                    else:
                        a_prs = _fetch_hrrr_vars(vdt, 0, "wrfprs", {"u500": ":UGRD:500 mb:", "v500": ":VGRD:500 mb:"}, c_p)
                        if a_prs is not None and "u500" in a_prs[2] and "v500" in a_prs[2]:
                            if bool(a_prs[2].get("_uv_grid_rel", True)):
                                au_e, av_e = rotate_grid_winds_to_earth(a_prs[2]["u500"], a_prs[2]["v500"], a_prs[0], a_prs[1])
                            else:
                                au_e, av_e = a_prs[2]["u500"], a_prs[2]["v500"]
                            a_u5, a_v5 = _map_hrrr(au_e), _map_hrrr(av_e)
                            truth_label = f"HRRR Ana ({vdt.strftime('%HZ')} f000)"

                    if a_u5 is not None and a_v5 is not None:
                        a_s5 = np.hypot(a_u5, a_v5)
                        vm5 = hrrr_in & np.isfinite(a_s5) & np.isfinite(e_s5) & np.isfinite(h_s5)
                        st_e5 = compute_field_stats(e_s5, a_s5, vm5)
                        st_h5 = compute_field_stats(h_s5, a_s5, vm5)
                        ev_e5 = float(np.sqrt(np.mean((e_u5[vm5] - a_u5[vm5]) ** 2 + (e_v5[vm5] - a_v5[vm5]) ** 2))) if np.any(vm5) else float("nan")
                        ev_h5 = float(np.sqrt(np.mean((h_u5[vm5] - a_u5[vm5]) ** 2 + (h_v5[vm5] - a_v5[vm5]) ** 2))) if np.any(vm5) else float("nan")
                        print(f"\n=== Independent 500 hPa Jet Verification vs. {truth_label} | +{lh:02d}h ({vdt.strftime('%Y-%m-%d %H:%MZ')}) ===", flush=True)
                        print(f"{'Model':<12} | {'VecRMSE':>8} {'SpdRMSE':>8} {'SpdMAE':>7} {'SpdBias':>8} {'r':>7} | {'N_cells':>9}")
                        print("-" * 68)
                        print(f"{'ECHO 2 km':<12} | {ev_e5:8.2f} {st_e5['rmse']:8.2f} {st_e5['mae']:7.2f} {st_e5['bias']:+8.2f} {st_e5['r']:7.3f} | {st_e5['n']:9,}")
                        print(f"{'HRRR 3 km':<12} | {ev_h5:8.2f} {st_h5['rmse']:8.2f} {st_h5['mae']:7.2f} {st_h5['bias']:+8.2f} {st_h5['r']:7.3f} | {st_h5['n']:9,}")
                        _render_3pane_jet(a_s5, e_s5, h_s5, crop_layers, vdt, lh, out_p / f"compare_hrrr_500mb_f{lh:03d}.png", truth_label=truth_label, dpi=dpi)
                        all_stats.setdefault(lh, {})["500mb_vs_ana"] = {"truth": truth_label, "echo": {**st_e5, "vec_rmse": ev_e5}, "hrrr": {**st_h5, "vec_rmse": ev_h5}}
                        raob_models: dict[str, tuple[np.ndarray, np.ndarray]] = {"ECHO 2 km": (e_u5, e_v5), "HRRR 3 km": (h_u5, h_v5), truth_label[:12]: (a_u5, a_v5)}
                    else:
                        specs.append(("500mb", "500 hPa Jet Speed", "m/s", e_s5, h_s5, _JET_CMAP, 10.0, 70.0, [10, 20, 30, 40, 50, 60, 70]))
                        raob_models = {"ECHO 2 km": (e_u5, e_v5), "HRRR 3 km": (h_u5, h_v5)}

                    raob_obs = fetch_raob_500mb_obs(vdt, c_p, obs_csv_fallback=obs_raob_00z)
                    if raob_obs:
                        r_sc = verify_500mb_against_raob(raob_obs, lat_c, lon_c, raob_models)
                        if r_sc:
                            print(f"\n=== Independent 500 hPa Jet Verification vs. Real {vdt.strftime('%HZ')} RAOB Weather Balloons | +{lh:02d}h ===", flush=True)
                            print(f"{'Model':<12} | {'VecRMSE':>8} {'SpdRMSE':>8} {'SpdMAE':>7} {'SpdBias':>8} {'U_RMSE':>7} {'V_RMSE':>7} | {'N_raob':>6}")
                            print("-" * 74)
                            for mname, ms in r_sc.items():
                                print(f"{mname:<12} | {ms['vec_rmse']:8.2f} {ms['spd_rmse']:8.2f} {ms['spd_mae']:7.2f} {ms['spd_bias']:+8.2f} {ms['u_rmse']:7.2f} {ms['v_rmse']:7.2f} | {ms['n']:6d}")
                            all_stats.setdefault(lh, {})["500mb_vs_raob"] = r_sc

            print(f"\n=== ECHO 2 km vs. HRRR 3 km Spatial Comparison | +{lh:02d}h ({vdt.strftime('%Y-%m-%d %H:%MZ')}) ===", flush=True)
            print(f"{'Field':<18} {'Units':<6} | {'RMSE':>7} {'MAE':>7} {'Bias':>8} {'r':>7} | {'N_cells':>9}")
            print("-" * 68)
            all_stats.setdefault(lh, {})
            for key, title, units, e_arr, h_arr, cmap, vmin, vmax, ticks in specs:
                st = compute_field_stats(e_arr, h_arr, hrrr_in)
                all_stats[lh][key] = st
                print(f"{title:<18} {units:<6} | {st['rmse']:7.2f} {st['mae']:7.2f} {st['bias']:+8.2f} {st['r']:7.3f} | {st['n']:9,}")
                _render_2pane(e_arr, h_arr, crop_layers, title, units, vdt, lh, cmap, vmin, vmax, ticks, out_p / f"compare_hrrr_{key}_f{lh:03d}.png", dpi=dpi)

    return all_stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Head-to-head ECHO 2 km vs. HRRR 3 km spatial field comparison")
    ap.add_argument("--forecast", required=True, help="ECHO forecast NetCDF-4 file")
    ap.add_argument("--out-dir", default="./viz_na", help="Output directory for PNGs")
    ap.add_argument("--cache-dir", default="/tmp/echo_hrrr_fields_cache", help="HRRR byte-range cache directory")
    ap.add_argument("--leads", default="3,6", help="Comma-separated lead hours to evaluate (e.g. 3,6,9,12)")
    ap.add_argument("--obs-raob-00z", default=None, help="Optional fallback RAOB CSV (e.g. obs_na_f012.csv) for 00Z 500 hPa verification")
    ap.add_argument("--stride", type=int, default=2, help="Grid stride (2 = 4 km)")
    ap.add_argument("--dpi", type=int, default=120, help="Output DPI")
    ap.add_argument("--ne-cache", default=None, help="Cache directory for Natural Earth 50m GeoJSON")
    args = ap.parse_args()
    leads = tuple(int(x) for x in args.leads.split(",") if x.strip())
    run_field_comparison(
        args.forecast, args.out_dir, cache_dir=args.cache_dir, lead_hours=leads,
        stride=args.stride, dpi=args.dpi, ne_cache_dir=args.ne_cache, obs_raob_00z=args.obs_raob_00z,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
