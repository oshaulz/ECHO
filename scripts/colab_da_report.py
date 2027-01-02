#!/usr/bin/env python3
"""ECHO v5.4.x Boost DA & Post-Boost Analysis Diagnostic Report (Terminal + PNG).

Safe to run in a Colab terminal right after `[Boost Period] Complete` (even while
the free forecast is still running) OR after the full run finishes.

Reads:
  - echo_v5*_run.log    : per-leg DualRes-EnVar obs counts, J reduction, RadarSpin, CloudDA
  - varbc_final.json    : online GOES ABI VarBC channel bias predictors
  - obs/obs_hr_*.csv    : spatial obs coverage & post-boost holdout / assimilated station verification
  - echo_v5*_forecast.nc (optional, locking=False): f000 post-boost analysis vs obs
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np


def _find_first(run_dir: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        hits = sorted(run_dir.glob(pat))
        if hits:
            return hits[-1]
    return None


def parse_run_log(log_path: Path) -> list[dict]:
    if not log_path or not log_path.exists():
        return []
    txt = log_path.read_text(errors="replace")
    legs: list[dict] = []
    cur: dict | None = None
    re_leg = re.compile(r"\[Boost Leg (\d+)/(\d+)\]\s+duration=([\d.]+)\s+min.*fgat=(ON|OFF)")
    re_csv = re.compile(r"Obs CSV\s*:\s*Loaded\s+(\d+)\s+obs\s+\((\d+)\s+holdout skipped\)")
    re_da = re.compile(
        r"\[(?:4D-DualRes-EnVar-GPU|DualRes-EnVar-GPU|EnVar-GPU|3DVar-GPU|3DVar|EnVar)[^\]]*\]\s+Assimilated\s+(\d+)\s+obs\s+"
        r"\(Psfc=(\d+),\s*UA=(\d+),\s*Sfc=(\d+),\s*IPW=(\d+),\s*ABI=(\d+),\s*GPSRO=(\d+),\s*MW=(\d+),\s*"
        r"QC_rej=(\d+),\s*Huber_dw=(\d+)\)\s+in\s+([\d.]+)\s*s.*?"
        r"RPCG iters=(\d+)\s+\(rel_res=([0-9eE.+-]+)\)\s*\|\s*J:\s*([\d.]+)\s*->\s*([\d.]+)"
    )
    re_rad = re.compile(
        r"\[ECHO RadarSpin\]\s+Wet echo cells=(\d+),\s*damped cells=(\d+),\s*MRMS-covered cols=(\d+),\s*"
        r"clear-air dried cols=(\d+),\s*sub-anvil precip cleared cols=(\d+)"
    )
    re_cld = re.compile(
        r"CloudDA\s*:.*?\(GOES_clr=(\d+),\s*METAR_clr=(\d+),\s*stratus_built=(\d+)\)"
    )
    re_vbc = re.compile(
        r"VarBC\s*:\s*Saved ABI bias state.*?(?:c0|beta0)=\[\s*([0-9eE.+-]+)\s*,\s*([0-9eE.+-]+)\s*,\s*([0-9eE.+-]+)\s*,\s*([0-9eE.+-]+)\s*\]"
    )
    re_lh = re.compile(
        r"LH-IAU\s*:\s*Active\s*\(\s*([\d.]+)\s*min,\s*echo_cells=(\d+),\s*moving_end=(ON|OFF)(?:,\s*dth_cap=[^,)]+)?(?:,\s*waypoints=(\d+))?\s*\)"
    )
    for line in txt.splitlines():
        if "[Boost Period] Complete" in line:
            cur = None
            continue
        m = re_leg.search(line)
        if m:
            cur = {
                "leg": int(m.group(1)),
                "total_legs": int(m.group(2)),
                "dur_min": float(m.group(3)),
                "fgat": m.group(4),
            }
            legs.append(cur)
            continue
        if cur is None:
            continue
        m = re_csv.search(line)
        if m:
            cur["csv_loaded"] = int(m.group(1))
            cur["csv_holdout"] = int(m.group(2))
            continue
        m = re_da.search(line)
        if m:
            cur.update({
                "assimilated": int(m.group(1)),
                "Psfc": int(m.group(2)),
                "UA": int(m.group(3)),
                "Sfc": int(m.group(4)),
                "IPW": int(m.group(5)),
                "ABI": int(m.group(6)),
                "GPSRO": int(m.group(7)),
                "MW": int(m.group(8)),
                "QC_rej": int(m.group(9)),
                "Huber_dw": int(m.group(10)),
                "da_s": float(m.group(11)),
                "rpcg_iters": int(m.group(12)),
                "rel_res": float(m.group(13)),
                "J0": float(m.group(14)),
                "J1": float(m.group(15)),
            })
            continue
        m = re_rad.search(line)
        if m:
            cur.update({
                "wet_echo": int(m.group(1)),
                "damped": int(m.group(2)),
                "mrms_cols": int(m.group(3)),
                "dried_cols": int(m.group(4)),
                "subanvil_cols": int(m.group(5)),
            })
            continue
        m = re_cld.search(line)
        if m:
            cur.update({
                "goes_clr": int(m.group(1)),
                "metar_clr": int(m.group(2)),
                "stratus_built": int(m.group(3)),
            })
            continue
        m = re_vbc.search(line)
        if m:
            cur["varbc_beta0"] = [
                float(m.group(1)),
                float(m.group(2)),
                float(m.group(3)),
                float(m.group(4)),
            ]
            continue
        m = re_lh.search(line)
        if m:
            cur["lh_iau_min"] = float(m.group(1))
            cur["lh_iau_cells"] = int(m.group(2))
            cur["lh_iau_moving"] = m.group(3)
            if m.group(4) is not None:
                cur["lh_iau_waypoints"] = int(m.group(4))
    return legs


def _load_f000_nc_fields(nc_path: Path) -> dict[str, np.ndarray] | None:
    """Load f000 2D fields via h5py, netCDF4, or scipy.io.netcdf_file."""
    try:
        import h5py

        with h5py.File(nc_path, "r", locking=False) as f:
            if "t2m_mean" not in f or f["t2m_mean"].shape[0] < 1:
                return None
            return {
                "lat": f["lat"][:].astype(np.float32),
                "lon": f["lon"][:].astype(np.float32),
                "t2m": f["t2m_mean"][0].astype(np.float32),
                "q2m": f["q2m_mean"][0].astype(np.float32) * np.float32(1000.0) if "q2m_mean" in f else None,
                "u10": f["u10m_mean"][0].astype(np.float32) if "u10m_mean" in f else None,
                "v10": f["v10m_mean"][0].astype(np.float32) if "v10m_mean" in f else None,
                "land": f["land_mask"][:].astype(np.float32) if "land_mask" in f else None,
                "swe": f["snow_swe_mean"][0].astype(np.float32) if "snow_swe_mean" in f else None,
                "dbz": f["dbz_comp_mean"][0].astype(np.float32) if "dbz_comp_mean" in f else None,
            }
    except Exception:
        pass

    for loader in ("netCDF4", "scipy"):
        try:
            if loader == "netCDF4":
                import netCDF4 as nc4

                ds_ctx = nc4.Dataset(str(nc_path), "r")
            else:
                from scipy.io import netcdf_file

                ds_ctx = netcdf_file(str(nc_path), "r", mmap=False)
            with ds_ctx as ds:
                vs = ds.variables
                if "t2m_mean" not in vs or vs["t2m_mean"].shape[0] < 1:
                    return None
                return {
                    "lat": np.asarray(vs["lat"][:], dtype=np.float32),
                    "lon": np.asarray(vs["lon"][:], dtype=np.float32),
                    "t2m": np.asarray(vs["t2m_mean"][0], dtype=np.float32),
                    "q2m": np.asarray(vs["q2m_mean"][0], dtype=np.float32) * np.float32(1000.0) if "q2m_mean" in vs else None,
                    "u10": np.asarray(vs["u10m_mean"][0], dtype=np.float32) if "u10m_mean" in vs else None,
                    "v10": np.asarray(vs["v10m_mean"][0], dtype=np.float32) if "v10m_mean" in vs else None,
                    "land": np.asarray(vs["land_mask"][:], dtype=np.float32) if "land_mask" in vs else None,
                    "swe": np.asarray(vs["snow_swe_mean"][0], dtype=np.float32) if "snow_swe_mean" in vs else None,
                    "dbz": np.asarray(vs["dbz_comp_mean"][0], dtype=np.float32) if "dbz_comp_mean" in vs else None,
                }
        except Exception:
            continue

    try:
        from export_echo_mp4s import _PureNetCDF3Reader

        pnc = _PureNetCDF3Reader(nc_path)
        pvars = set(pnc.keys())
        if "t2m_mean" not in pvars:
            return None
        t2_all = np.asarray(pnc.read_var("t2m_mean"), dtype=np.float32)
        if t2_all.ndim < 3 or t2_all.shape[0] < 1:
            return None
        return {
            "lat": np.asarray(pnc.read_var("lat"), dtype=np.float32),
            "lon": np.asarray(pnc.read_var("lon"), dtype=np.float32),
            "t2m": t2_all[0],
            "q2m": np.asarray(pnc.read_var("q2m_mean", 0), dtype=np.float32) * np.float32(1000.0) if "q2m_mean" in pvars else None,
            "u10": np.asarray(pnc.read_var("u10m_mean", 0), dtype=np.float32) if "u10m_mean" in pvars else None,
            "v10": np.asarray(pnc.read_var("v10m_mean", 0), dtype=np.float32) if "v10m_mean" in pvars else None,
            "land": np.asarray(pnc.read_var("land_mask"), dtype=np.float32) if "land_mask" in pvars else None,
            "swe": np.asarray(pnc.read_var("snow_swe_mean", 0), dtype=np.float32) if "snow_swe_mean" in pvars else None,
            "dbz": np.asarray(pnc.read_var("dbz_comp_mean", 0), dtype=np.float32) if "dbz_comp_mean" in pvars else None,
        }
    except Exception:
        pass
    return None


def eval_f000_station_fit(nc_path: Path, obs_csv: Path) -> dict | None:
    if not nc_path or not nc_path.exists() or not obs_csv or not obs_csv.exists():
        return None
    loaded = _load_f000_nc_fields(nc_path)
    if loaded is None:
        return None
    lat = loaded["lat"]
    lon = loaded["lon"]
    t2m = loaded["t2m"]
    q2m = loaded["q2m"]
    u10 = loaded["u10"]
    v10 = loaded["v10"]
    land = loaded["land"]
    swe = loaded["swe"]
    dbz = loaded["dbz"]

    if not np.isfinite(t2m).any() or float(np.nanmean(t2m)) < 150.0:
        return None

    ny, nx = lat.shape
    step = 4 if ny * nx > 1_000_000 else 1
    lat_c = lat[::step, ::step]
    lon_c = lon[::step, ::step]

    def _xyz(la, lo):
        rl = np.radians(np.asarray(la, dtype=np.float64))
        ro = np.radians(np.asarray(lo, dtype=np.float64))
        return np.column_stack([np.cos(rl) * np.cos(ro), np.cos(rl) * np.sin(ro), np.sin(rl)])

    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(_xyz(lat_c.ravel(), lon_c.ravel()))
    except ImportError:
        tree = None
        xyz_c = _xyz(lat_c.ravel(), lon_c.ravel())

    rows_by_var: dict[str, list[tuple[float, float, float, int]]] = {
        "T2m": [], "Q2m": [], "U10m": [], "V10m": []
    }
    with obs_csv.open("r", newline="") as fp:
        rdr = csv.DictReader(fp)
        for r in rdr:
            tp = r.get("type", "")
            if tp not in rows_by_var:
                continue
            try:
                t_s = float(r.get("time_s", "0"))
                if abs(t_s) > 900.0:  # focus on obs within 15 min of analysis time
                    continue
                la = float(r["lat"])
                lo = float(r["lon"])
                val = float(r["value"])
                ho = int(float(r.get("holdout", "0")))
            except Exception:
                continue
            if tp == "Q2m" and val < 0.05:
                val *= 1000.0  # kg/kg -> g/kg
            rows_by_var[tp].append((la, lo, val, ho))

    def _sample(field2d, lats, lons):
        q_xyz = _xyz(lats, lons)
        if tree is not None:
            _, idx_c = tree.query(q_xyz)
        else:
            d2_xyz = np.sum((q_xyz[:, None, :] - xyz_c[None, :, :]) ** 2, axis=2)
            idx_c = np.argmin(d2_xyz, axis=1)
        iy0, ix0 = np.unravel_index(idx_c, lat_c.shape)
        iy0, ix0 = iy0 * step, ix0 * step
        out = np.full(len(lats), np.nan, dtype=np.float32)
        ok = np.zeros(len(lats), dtype=bool)
        for m in range(len(lats)):
            y0, y1 = max(0, int(iy0[m]) - step), min(ny, int(iy0[m]) + step + 1)
            x0, x1 = max(0, int(ix0[m]) - step), min(nx, int(ix0[m]) + step + 1)
            d2 = (lat[y0:y1, x0:x1] - lats[m]) ** 2 + ((lon[y0:y1, x0:x1] - lons[m]) * math.cos(math.radians(lats[m]))) ** 2
            fl = int(np.argmin(d2))
            if d2.ravel()[fl] <= 0.06 ** 2:
                dy, dx_ = divmod(fl, x1 - x0)
                out[m] = field2d[y0 + dy, x0 + dx_]
                ok[m] = True
        return out, ok

    fields = {"T2m": t2m, "Q2m": q2m, "U10m": u10, "V10m": v10}
    stats: dict[str, dict] = {}
    for vname, pts in rows_by_var.items():
        fld = fields[vname]
        if fld is None or not pts:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        la, lo, ov, ho = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3].astype(int)
        mv, ok = _sample(fld, la, lo)
        ok &= np.isfinite(mv) & np.isfinite(ov)
        if vname == "T2m":
            ok &= np.abs(mv - ov) < 15.0
        elif vname == "Q2m":
            ok &= np.abs(mv - ov) < 10.0
        else:
            ok &= np.abs(mv - ov) < 20.0
        vstat = {}
        for tag, msk in (("assim", ok & (ho == 0)), ("holdout", ok & (ho == 1)), ("all", ok)):
            if msk.sum() >= 5:
                d = mv[msk] - ov[msk]
                vstat[tag] = {
                    "n": int(msk.sum()),
                    "rmse": float(np.sqrt(np.mean(d ** 2))),
                    "bias": float(np.mean(d)),
                }
        if vname == "T2m" and land is not None:
            lm_v, _ = _sample(land, la, lo)
            sw_v = _sample(swe, la, lo)[0] if swe is not None else np.zeros_like(lm_v)
            for tag, msk in (
                ("assim_water", ok & (ho == 0) & (lm_v < 0.5)),
                ("holdout_west", ok & (ho == 1) & (lm_v >= 0.5) & (lo < -105.0)),
                ("holdout_cent", ok & (ho == 1) & (lm_v >= 0.5) & (lo >= -105.0) & (lo < -90.0)),
                ("holdout_east", ok & (ho == 1) & (lm_v >= 0.5) & (lo >= -90.0)),
                ("holdout_snow", ok & (ho == 1) & (lm_v >= 0.5) & (sw_v >= 1.0)),
                ("holdout_water", ok & (ho == 1) & (lm_v < 0.5)),
            ):
                if msk.sum() >= 5:
                    d = mv[msk] - ov[msk]
                    vstat[tag] = {
                        "n": int(msk.sum()),
                        "rmse": float(np.sqrt(np.mean(d ** 2))),
                        "bias": float(np.mean(d)),
                    }
        stats[vname] = vstat

    return {
        "stats": stats,
        "preview": {
            "t2c": (t2m[::4, ::4] - 273.15),
            "dbz": (dbz[::4, ::4] if dbz is not None else None),
            "land": (land[::4, ::4] if land is not None else None),
        },
    }


def load_obs_sample(obs_csv: Path, max_pts: int = 25000) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if not obs_csv or not obs_csv.exists():
        return {}
    buckets: dict[str, list[tuple[float, float]]] = {
        "Sfc/Psfc": [], "UA (ACARS/VAD/RAOB)": [], "GOES ABI": [], "GPS-RO": []
    }
    with obs_csv.open("r", newline="") as fp:
        rdr = csv.DictReader(fp)
        for r in rdr:
            tp = r.get("type", "")
            try:
                la, lo = float(r["lat"]), float(r["lon"])
            except Exception:
                continue
            if tp in ("T2m", "Q2m", "U10m", "V10m", "Psfc"):
                buckets["Sfc/Psfc"].append((la, lo))
            elif tp in ("T3D", "Q3D", "U3D", "V3D"):
                buckets["UA (ACARS/VAD/RAOB)"].append((la, lo))
            elif tp.startswith("ABI_"):
                buckets["GOES ABI"].append((la, lo))
            elif tp.startswith("GPSRO") or tp == "RO":
                buckets["GPS-RO"].append((la, lo))
    out = {}
    for k, pts in buckets.items():
        if not pts:
            continue
        arr = np.asarray(pts, dtype=np.float32)
        if len(arr) > max_pts:
            stride = max(1, len(arr) // max_pts)
            arr = arr[::stride]
        out[k] = (arr[:, 1], arr[:, 0])
    return out


def plot_da_dashboard(
    legs: list[dict],
    varbc: dict | None,
    obs_pts: dict,
    f000: dict | None,
    out_png: Path,
    *,
    version_label: str = "v5.4.4",
    cycle_label: str = "03Z",
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.5), dpi=150)
    fig.suptitle(f"ECHO {version_label} Wave 5 Boost DA & {cycle_label} Analysis Diagnostic Dashboard", fontsize=15, fontweight="bold")

    # (a) Per-leg assimilated obs stacked bars
    ax = axes[0, 0]
    done_legs = [g for g in legs if "assimilated" in g]
    if done_legs:
        xs = np.arange(len(done_legs))
        labels = [f"Leg {g['leg']}\n({g['fgat']})" for g in done_legs]
        comps = [
            ("ABI", "#0ea5e9"),
            ("Sfc", "#10b981"),
            ("UA", "#f59e0b"),
            ("Psfc", "#6366f1"),
            ("GPSRO", "#ec4899"),
            ("MW", "#8b5cf6"),
            ("IPW", "#14b8a6"),
        ]
        bottom = np.zeros(len(done_legs))
        for k, col in comps:
            vals = np.array([g.get(k, 0) for g in done_legs], dtype=float) / 1e3
            ax.bar(xs, vals, bottom=bottom, label=k, color=col, width=0.58)
            bottom += vals
        top_a = float(np.max(bottom)) if len(bottom) else 10.0
        ax.set_ylim(0.0, max(1.0, top_a * 1.15))
        for i, g in enumerate(done_legs):
            ax.text(i, bottom[i] + 0.015 * top_a, f"{g['assimilated']/1e3:.1f}k", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax2 = ax.twinx()
        rej = [g.get("QC_rej", 0) / 1e3 for g in done_legs]
        ax2.plot(xs, rej, "r--o", lw=1.8, label="QC_rej (k)")
        ax2.set_ylabel("QC Rejected (thousands)", color="r")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Assimilated Obs (thousands)")
        ax.set_title("(a) DualRes-EnVar Assimilated Obs per Boost Leg", fontweight="bold")
        ax.legend(loc="upper left", fontsize=8, ncol=2)
        ax.grid(axis="y", alpha=0.3)

    # (b) Variational Cost J0 -> J1
    ax = axes[0, 1]
    if done_legs:
        xs = np.arange(len(done_legs))
        w = 0.34
        j0 = [g["J0"] / 1e3 for g in done_legs]
        j1 = [g["J1"] / 1e3 for g in done_legs]
        ax.bar(xs - w / 2, j0, width=w, color="#94a3b8", label="J_init (×10³)")
        ax.bar(xs + w / 2, j1, width=w, color="#2563eb", label="J_final (×10³)")
        top_j = max(max(j0, default=1.0), max(j1, default=1.0))
        ax.set_ylim(0.0, max(1.0, top_j * 1.16))
        for i in range(len(done_legs)):
            pct = 100.0 * (1.0 - j1[i] / max(1e-6, j0[i]))
            ax.text(i, max(j0[i], j1[i]) + 0.025 * top_j, f"-{pct:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1d4ed8")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"Leg {g['leg']}" for g in done_legs])
        ax.set_ylabel("Cost Function J (×10³)")
        ax.set_title("(b) 2-Outer-Loop Variational Cost Reduction", fontweight="bold")
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)

    # (c) Online VarBC constant bias comparison (v5.3.2 vs current)
    ax = axes[0, 2]
    if varbc and "beta" in varbc:
        chs = ["B08\n6.2µm", "B09\n6.9µm", "B10\n7.3µm", "B13\n10.3µm"]
        cur_b0 = [float(b[0]) for b in varbc["beta"][:4]]
        v532_b0 = [-11.13, -11.84, -12.41, -0.94]
        xs = np.arange(len(cur_b0))
        w = 0.34
        ax.bar(xs - w / 2, v532_b0[:len(cur_b0)], width=w, color="#cbd5e1", label="v5.3.2 (pre-WV RT fix)")
        ax.bar(xs + w / 2, cur_b0, width=w, color="#0ea5e9", label="Current Run (VarBC β₀)")
        ax.axhline(0.0, color="#0f172a", lw=0.8)
        lo_v = min([0.0, *v532_b0[:len(cur_b0)], *cur_b0])
        hi_v = max([0.0, *v532_b0[:len(cur_b0)], *cur_b0])
        span_v = max(2.0, hi_v - lo_v)
        ax.set_ylim(lo_v - 0.12 * span_v, hi_v + 0.14 * span_v)
        for i, v in enumerate(cur_b0):
            ax.text(i + w / 2, v + (0.03 * span_v if v >= 0 else -0.065 * span_v), f"{v:+.2f}K", ha="center", fontsize=8.5, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(chs[:len(cur_b0)])
        ax.set_ylabel("VarBC Constant Bias β₀ (K)")
        ax.set_title(f"(c) GOES ABI VarBC Channel Bias ({version_label} vs v5.3.2)", fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "varbc_final.json not found yet", ha="center", va="center")
        ax.set_title("(c) Online VarBC State", fontweight="bold")

    # (d) Spatial Obs Coverage Map
    ax = axes[1, 0]
    if obs_pts:
        style = {
            "GOES ABI": ("#cbd5e1", 1.2, 0.35),
            "Sfc/Psfc": ("#10b981", 2.0, 0.60),
            "UA (ACARS/VAD/RAOB)": ("#f59e0b", 3.5, 0.70),
            "GPS-RO": ("#ec4899", 18.0, 0.95),
        }
        for k in ("GOES ABI", "Sfc/Psfc", "UA (ACARS/VAD/RAOB)", "GPS-RO"):
            if k in obs_pts:
                lo, la = obs_pts[k]
                c, s, a = style[k]
                ax.scatter(lo, la, c=c, s=s, alpha=a, label=k, rasterized=True)
        all_lo = [lo for lo, _ in obs_pts.values() if len(lo)]
        all_la = [la for _, la in obs_pts.values() if len(la)]
        if all_lo and all_la:
            lo_min = float(min(np.min(a) for a in all_lo))
            lo_max = float(max(np.max(a) for a in all_lo))
            la_min = float(min(np.min(a) for a in all_la))
            la_max = float(max(np.max(a) for a in all_la))
            ax.set_xlim(lo_min - 2.0, lo_max + 2.0)
            ax.set_ylim(la_min - 1.5, la_max + 1.5)
        else:
            ax.set_xlim(-132, -45)
            ax.set_ylim(17, 60)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_title(f"(d) Live {cycle_label} Multi-Sensor Observation Coverage", fontweight="bold")
        ax.legend(loc="lower left", fontsize=8, markerscale=1.8)
        ax.grid(alpha=0.25)
    else:
        ax.text(0.5, 0.5, "obs_hr_*.csv not found", ha="center", va="center")
        ax.set_title("(d) Observation Coverage", fontweight="bold")

    # (e) f000 Post-Boost Reflectivity OR RadarSpin/CloudDA summary
    ax = axes[1, 1]
    if f000 and f000["preview"]["dbz"] is not None:
        nws_colors = [
            "#00ecec", "#01a0f6", "#0000f6", "#00ff00", "#00c800",
            "#009000", "#ffff00", "#e7c000", "#ff9000", "#ff0000",
            "#d60000", "#c00000", "#ff00ff", "#9955c9",
        ]
        cmap = ListedColormap(nws_colors)
        cmap.set_under("#f1f5f9")
        norm = BoundaryNorm([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75], cmap.N)
        im = ax.imshow(f000["preview"]["dbz"], origin="lower", cmap=cmap, norm=norm, aspect="auto")
        if f000["preview"]["land"] is not None:
            ax.contour(f000["preview"]["land"], levels=[0.5], colors="#1e293b", linewidths=0.5, origin="lower")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="dBZ")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"(e) f000 ({cycle_label}) Post-Boost Composite Reflectivity", fontweight="bold")
    else:
        ax.text(0.5, 0.5, "f000 not flushed to NetCDF yet\n(re-run once f000 writes)", ha="center", va="center")
        ax.set_title(f"(e) f000 ({cycle_label}) Post-Boost Reflectivity", fontweight="bold")

    # (f) Post-Boost Analysis Holdout vs Assimilated Station Fit (bar chart) OR T2m map
    ax = axes[1, 2]
    if f000 and f000["stats"]:
        vlist = [v for v in ("T2m", "Q2m", "U10m", "V10m") if v in f000["stats"] and "holdout" in f000["stats"][v]]
        xs = np.arange(len(vlist))
        w = 0.34
        a_rmse = [f000["stats"][v].get("assim", {}).get("rmse", np.nan) for v in vlist]
        h_rmse = [f000["stats"][v].get("holdout", {}).get("rmse", np.nan) for v in vlist]
        ax.bar(xs - w / 2, a_rmse, width=w, color="#10b981", label="Assimilated (80%)")
        ax.bar(xs + w / 2, h_rmse, width=w, color="#2563eb", label="Blind Holdout (20%)")
        finite_bars = [float(val) for val in (*a_rmse, *h_rmse) if np.isfinite(val)]
        ymax_f = max(finite_bars) if finite_bars else 1.0
        ax.set_ylim(0.0, max(0.5, ymax_f * 1.22))
        for i, v in enumerate(vlist):
            hb = f000["stats"][v]["holdout"]["bias"]
            ax.text(i + w / 2, h_rmse[i] + 0.025 * ymax_f, f"{h_rmse[i]:.2f}\n({hb:+.2f})", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(["T2m (K)", "Q2m (g/kg)", "U10m (m/s)", "V10m (m/s)"][:len(vlist)])
        ax.set_ylabel(f"{cycle_label} Analysis RMSE")
        ax.set_title(f"(f) {cycle_label} Post-Boost Station Fit (Assim vs Blind Holdout)", fontweight="bold")
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "f000 station fit pending\n(re-run once f000 flushes)", ha="center", va="center")
        ax.set_title(f"(f) {cycle_label} Post-Boost Station Fit", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _infer_version_label(run_dir: Path, explicit: str = "") -> str:
    if explicit.strip():
        return explicit.strip()
    m = re.match(r"v(\d)(\d)(\d+)_", run_dir.name)
    if m:
        return f"v{m.group(1)}.{m.group(2)}.{m.group(3)}"
    return "v5.4.4"


def _format_cycle_label(hour: int, minute: int = 0) -> str:
    h = int(hour) % 24
    m = int(minute) % 60
    return f"{h:02d}Z" if m == 0 else f"{h:02d}{m:02d}Z"


def _parse_utc_dt(raw: str) -> datetime | None:
    s = str(raw).strip()
    if not s:
        return None
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except Exception:
        pass
    for fmt in ("%Y-%m-%d_%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y%m%d%H%M", "%Y%m%d%H"):
        try:
            return datetime.strptime(str(raw).strip().rstrip("Zz"), fmt).replace(tzinfo=timezone.utc)
        except Exception:
            continue
    return None


def _parse_cycle_label(raw: str) -> str | None:
    s = str(raw).strip()
    if not s:
        return None
    dt = _parse_utc_dt(s)
    if dt is not None:
        return _format_cycle_label(dt.hour, dt.minute)
    m = re.fullmatch(r"(\d{1,2})(?::?(\d{2}))?\s*[Zz]?", s)
    if m:
        hh = int(m.group(1))
        mm = int(m.group(2)) if m.group(2) is not None else 0
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return _format_cycle_label(hh, mm)
    return None


def _read_nc_init_utc(nc_path: Path | None) -> str | None:
    if not nc_path or not nc_path.exists():
        return None
    attr_keys = ("valid_time_init_utc", "init_utc", "start_utc", "simulation_start_date")

    def _decode_attr(val) -> str:
        if isinstance(val, bytes):
            return val.decode("utf-8", errors="ignore").strip()
        if hasattr(val, "item"):
            try:
                val = val.item()
                if isinstance(val, bytes):
                    return val.decode("utf-8", errors="ignore").strip()
            except Exception:
                pass
        return str(val).strip()

    try:
        import h5py

        with h5py.File(nc_path, "r", locking=False) as f:
            for k in attr_keys:
                if k in f.attrs:
                    s = _decode_attr(f.attrs[k])
                    if s:
                        return s
    except Exception:
        pass

    for loader in ("netCDF4", "scipy"):
        try:
            if loader == "netCDF4":
                import netCDF4 as nc4

                ds_ctx = nc4.Dataset(str(nc_path), "r")
            else:
                from scipy.io import netcdf_file

                ds_ctx = netcdf_file(str(nc_path), "r", mmap=False)
            with ds_ctx as ds:
                attr_map = getattr(ds, "_attributes", None)
                for k in attr_keys:
                    val = None
                    if isinstance(attr_map, dict) and k in attr_map:
                        val = attr_map[k]
                    elif hasattr(ds, k):
                        val = getattr(ds, k, None)
                    if val is not None:
                        s = _decode_attr(val)
                        if s:
                            return s
        except Exception:
            continue

    try:
        from export_echo_mp4s import _PureNetCDF3Reader

        pnc = _PureNetCDF3Reader(nc_path)
        pnc_attrs = getattr(pnc, "attrs", getattr(pnc, "global_attrs", {}))
        for k in attr_keys:
            if k in pnc_attrs:
                s = _decode_attr(pnc_attrs[k])
                if s:
                    return s
    except Exception:
        pass
    return None


def _infer_cycle_label(
    run_dir: Path,
    *,
    manifest: dict | None = None,
    nc_path: Path | None = None,
    obs_csv: Path | None = None,
    explicit_init_utc: str = "",
) -> str:
    """Derive post-boost analysis cycle hour (e.g. '03Z', '06Z') dynamically, falling back to '03Z'."""
    if explicit_init_utc.strip():
        lbl = _parse_cycle_label(explicit_init_utc)
        if lbl:
            return lbl

    mf = manifest
    if mf is None:
        manifest_p = run_dir / "boost_manifest.json"
        if manifest_p.exists():
            try:
                mf = json.loads(manifest_p.read_text(encoding="utf-8"))
            except Exception:
                mf = None

    if isinstance(mf, dict):
        for key in ("free_forecast_start_utc", "analysis_utc", "init_utc"):
            val = mf.get(key)
            if val:
                lbl = _parse_cycle_label(str(val))
                if lbl:
                    return lbl
        start_raw = mf.get("boost_start_utc")
        legs_mf = mf.get("legs") or []
        if start_raw and isinstance(legs_mf, list) and legs_mf:
            start_dt = _parse_utc_dt(str(start_raw))
            if start_dt is not None:
                tot_min = sum(float(lg.get("duration_min", 0.0) or 0.0) for lg in legs_mf if isinstance(lg, dict))
                end_dt = start_dt + timedelta(minutes=tot_min)
                return _format_cycle_label(end_dt.hour, end_dt.minute)
        if isinstance(legs_mf, list) and legs_mf:
            last_obs = str(legs_mf[-1].get("obs_csv", "")) if isinstance(legs_mf[-1], dict) else ""
            m_obs = re.search(r"(\d{2})(\d{2})z", Path(last_obs).name, re.IGNORECASE)
            if m_obs:
                return _format_cycle_label(int(m_obs.group(1)), int(m_obs.group(2)))

    nc_init = _read_nc_init_utc(nc_path)
    if nc_init:
        lbl = _parse_cycle_label(nc_init)
        if lbl:
            return lbl

    if obs_csv is not None:
        m_obs = re.search(r"(\d{2})(\d{2})z", obs_csv.name, re.IGNORECASE)
        if m_obs:
            return _format_cycle_label(int(m_obs.group(1)), int(m_obs.group(2)))

    return "03Z"


def main() -> int:
    ap = argparse.ArgumentParser(description="ECHO Boost DA & Post-Boost Analysis Report")
    ap.add_argument("--run-dir", required=True, help="Run directory containing echo_v5*_run.log, varbc_final.json, obs/, etc.")
    ap.add_argument("--out-png", default="", help="Optional output PNG path (default: <run-dir>/v<ver>_da_boost_dashboard.png)")
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/ECHO/runs_v544", help="Optional Drive dir to copy PNG to if mounted")
    ap.add_argument("--version-label", default="", help="Optional ECHO version label override (auto-inferred from run-dir, default v5.4.4)")
    ap.add_argument("--init-utc", default="", help="Optional post-boost free-forecast init UTC (e.g. 2026-12-05T06:00:00Z or 06Z)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    ver_lbl = _infer_version_label(run_dir, args.version_label)
    log_path = _find_first(run_dir, ["echo_v544_run.log", "echo_v5*_run.log", "echo_v540_run.log", "echo_v537_run.log", "echo_v536_run.log", "echo_v535_run.log", "echo_v534_run.log", "echo_v533_run.log", "echo_v532_run.log", "echo_v53*_run.log", "*run*.log"])
    varbc_path = run_dir / "varbc_final.json"
    nc_path = _find_first(run_dir, ["echo_v544_forecast.nc", "echo_v5*_forecast.nc", "echo_v540_forecast.nc", "echo_v537_forecast.nc", "echo_v536_forecast.nc", "echo_v535_forecast.nc", "echo_v534_forecast.nc", "echo_v533_forecast.nc", "echo_v532_forecast.nc", "echo_v53*_forecast.nc", "*_forecast.nc"])
    obs_csv = None
    manifest_data: dict | None = None
    manifest_p = run_dir / "boost_manifest.json"
    if manifest_p.exists():
        try:
            manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
            _mf_legs = manifest_data.get("legs") or []
            if _mf_legs:
                _last_obs = Path(str(_mf_legs[-1].get("obs_csv", "")))
                if _last_obs.is_file():
                    obs_csv = _last_obs
                elif (run_dir / "obs" / _last_obs.name).is_file():
                    obs_csv = run_dir / "obs" / _last_obs.name
        except Exception:
            obs_csv = None
    if obs_csv is None and (run_dir / "obs").is_dir():
        _obs_all = sorted((run_dir / "obs").glob("obs_hr_*.csv"))
        obs_csv = _obs_all[-1] if _obs_all else None
    cycle_lbl = _infer_cycle_label(
        run_dir,
        manifest=manifest_data,
        nc_path=nc_path,
        obs_csv=obs_csv,
        explicit_init_utc=args.init_utc,
    )

    legs = parse_run_log(log_path) if log_path else []
    varbc = json.loads(varbc_path.read_text()) if varbc_path.exists() else None

    print("=" * 102)
    print(f"  ECHO BOOST DATA ASSIMILATION REPORT  |  {run_dir.name}")
    print("=" * 102)
    if not legs:
        print(f"  [WARN] No Boost Leg lines found yet in {log_path}")
    else:
        print("  Leg | FGAT |   Total |    Sfc |   Psfc |     UA |     ABI | GPSRO |  QC_rej | Huber |    J_init ->  J_final ( dJ%) |  Time")
        print("  " + "-" * 116)
        tot = Counter()
        for g in legs:
            if "assimilated" not in g:
                print(f"  {g['leg']}/{g['total_legs']} | {g['fgat']:4s} |  (running...)")
                continue
            dj = 100.0 * (1.0 - g["J1"] / max(1e-6, g["J0"]))
            print(
                f"  {g['leg']}/{g['total_legs']} | {g['fgat']:4s} | {g['assimilated']:7,d} | {g['Sfc']:6,d} | "
                f"{g['Psfc']:6,d} | {g['UA']:6,d} | {g['ABI']:7,d} | {g['GPSRO']:5,d} | {g['QC_rej']:7,d} | "
                f"{g['Huber_dw']:5,d} | {g['J0']:9.1f} -> {g['J1']:8.1f} (-{dj:4.1f}%) | {g['da_s']:5.1f}s"
            )
            for k in ("assimilated", "Sfc", "Psfc", "UA", "ABI", "GPSRO", "QC_rej", "Huber_dw"):
                tot[k] += g[k]
            tot["da_s"] += g["da_s"]
        if tot["assimilated"]:
            print("  " + "-" * 116)
            print(
                f"  SUM |  ALL | {tot['assimilated']:7,d} | {tot['Sfc']:6,d} | {tot['Psfc']:6,d} | "
                f"{tot['UA']:6,d} | {tot['ABI']:7,d} | {tot['GPSRO']:5,d} | {tot['QC_rej']:7,d} | "
                f"{tot['Huber_dw']:5,d} | {'':28s} | {tot['da_s']:5.1f}s"
            )

        print("\n  [RadarSpin & GSD Cloud Analysis]")
        for g in legs:
            if "wet_echo" in g:
                if "lh_iau_min" in g:
                    wp_sfx = f",wp={g['lh_iau_waypoints']}" if "lh_iau_waypoints" in g else ""
                    lh_sfx = f" | LH-IAU={g['lh_iau_min']:.0f}m({g['lh_iau_cells']:,d},{g['lh_iau_moving']}{wp_sfx})"
                else:
                    lh_sfx = ""
                print(
                    f"  Leg {g['leg']}: wet_echo={g['wet_echo']:,d} | damped={g['damped']:,d} | "
                    f"clear_dried={g['dried_cols']:,d} | GOES_clr={g.get('goes_clr', 0):,d} | "
                    f"METAR_clr={g.get('metar_clr', 0):,d} | stratus={g.get('stratus_built', 0):,d}{lh_sfx}"
                )

        if any("varbc_beta0" in g for g in legs):
            print("\n  [Per-Leg Online VarBC Constant Bias Trajectory (B08, B09, B10, B13)]")
            for g in legs:
                if "varbc_beta0" in g:
                    b0 = g["varbc_beta0"]
                    print(
                        f"  Leg {g['leg']}: B08={b0[0]:+6.2f} K | B09={b0[1]:+6.2f} K | "
                        f"B10={b0[2]:+6.2f} K | B13={b0[3]:+6.2f} K"
                    )

    if varbc and "beta" in varbc:
        names = ["B08 (6.2 um WV)", "B09 (6.9 um WV)", "B10 (7.3 um WV)", "B13 (10.3 um IR)"]
        v532_ref = [-11.13, -11.84, -12.41, -0.94]
        print("\n  [Online VarBC Bias State (varbc_final.json)]")
        for i, b in enumerate(varbc["beta"][:4]):
            print(
                f"  {names[i]:16s}: beta0 = {b[0]:+7.2f} K (was {v532_ref[i]:+6.2f} K in v5.3.2) | "
                f"airmass/scan = [{b[1]:+.3f}, {b[2]:+.3f}, {b[3]:+.3f}]"
            )

    f000 = eval_f000_station_fit(nc_path, obs_csv) if (nc_path and obs_csv) else None
    if f000 and f000["stats"]:
        print(f"\n  [{cycle_lbl} Post-Boost Analysis (f000) vs Live Obs (Assimilated 80% vs Blind Holdout 20%)]")
        for vname, unit in (("T2m", "K"), ("Q2m", "g/kg"), ("U10m", "m/s"), ("V10m", "m/s")):
            st = f000["stats"].get(vname, {})
            if not st:
                continue
            parts = []
            for tag in ("assim", "holdout"):
                if tag in st:
                    parts.append(f"{tag}(n={st[tag]['n']}): RMSE {st[tag]['rmse']:.3f} / bias {st[tag]['bias']:+.3f} {unit}")
            print(f"  {vname:4s} | " + "  |  ".join(parts))
            if vname == "T2m":
                reg = [
                    f"{k.replace('holdout_', 'ho_')}(n={st[k]['n']}): {st[k]['rmse']:.2f}/{st[k]['bias']:+.2f}"
                    for k in ("assim_water", "holdout_water", "holdout_west", "holdout_cent", "holdout_east", "holdout_snow")
                    if k in st
                ]
                if reg:
                    print(f"       {cycle_lbl} T2m split: " + " | ".join(reg))
    else:
        print(f"\n  [INFO] f000 ({cycle_lbl}) NetCDF not flushed yet — re-run once step 1+ writes to include {cycle_lbl} station fit & maps.")

    obs_pts = load_obs_sample(obs_csv) if obs_csv else {}
    ver_tag = ver_lbl.lstrip("v").replace(".", "")
    out_png = Path(args.out_png) if args.out_png else (run_dir / f"v{ver_tag}_da_boost_dashboard.png")
    try:
        plot_da_dashboard(legs, varbc, obs_pts, f000, out_png, version_label=ver_lbl, cycle_label=cycle_lbl)
        print(f"\n[OK] Saved DA dashboard PNG -> {out_png}")
        ddir = Path(args.drive_dir)
        if ddir.parent.is_dir():
            dest = ddir / run_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_png, dest / out_png.name)
            print(f"[OK] Backed up DA dashboard PNG -> {dest / out_png.name}")
    except Exception as exc:
        print(f"\n[WARN] Dashboard PNG skipped ({exc})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
