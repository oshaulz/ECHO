#!/usr/bin/env python3
"""Export high-resolution PNG previews of ECHO's post-Boost DA analysis (f000).

Safe to run mid-forecast right after `[Boost Period] Complete` (reads NetCDF-4
with HDF5 file locking disabled) OR after a run finishes (from NetCDF-4 or from
an exported `wrfsfcf00.grib2`).

Outputs crisp PNGs in `--out-dir`:
  1. da_analysis_01_t2m_q2m.png     : 2 km T2m & Q2m analysis + station O-A error dots
  2. da_analysis_02_wind_mslp.png   : 10 m wind + PRMSL isobars & 500 hPa jet (when present)
  3. da_analysis_03_radar_ir13.png  : f000 composite reflectivity (dBZ) & simulated GOES IR13
  4. da_analysis_04_deltas_pbl.png  : Post-Boost minus raw init (dT2m, dQ2m, dW10m) & PBLH
"""
from __future__ import annotations

import argparse
import csv
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
import numpy as np


def _find_first(run_dir: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        hits = sorted(run_dir.glob(pat))
        if hits:
            return hits[-1]
    return None


def _downsample(arr: np.ndarray | None, stride: int) -> np.ndarray | None:
    if arr is None or stride <= 1:
        return arr
    return arr[::stride, ::stride]


def _load_f000_netcdf(nc_path: Path) -> dict[str, np.ndarray | None]:
    import os
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    def _clean(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32)
        a[(a < -900.0) | ~np.isfinite(a)] = np.nan
        return a

    def _extract(vs) -> dict[str, np.ndarray | None]:
        if "t2m_mean" not in vs or vs["t2m_mean"].shape[0] < 1:
            raise RuntimeError(f"f000 not written yet in {nc_path}")
        get2 = lambda k: _clean(vs[k][:]) if k in vs else None
        get3 = lambda k: _clean(vs[k][0]) if k in vs else None
        q2 = get3("q2m_mean")
        if q2 is not None and float(np.nanmedian(q2)) < 0.1:
            q2 = q2 * np.float32(1000.0)
        mslp = get3("mslp_mean")
        if mslp is not None and float(np.nanmedian(mslp)) > 2000.0:
            mslp = mslp * np.float32(0.01)  # Pa -> hPa
        return {
            "lat": get2("lat"),
            "lon": get2("lon"),
            "land": get2("land_mask"),
            "h_topo": get2("h_topo"),
            "t2m_c": (get3("t2m_mean") - np.float32(273.15)) if "t2m_mean" in vs else None,
            "q2m": q2,
            "u10": get3("u10m_mean"),
            "v10": get3("v10m_mean"),
            "u500": get3("u500_mean"),
            "v500": get3("v500_mean"),
            "mslp_hpa": mslp,
            "dbz": get3("dbz_comp_mean"),
            "ir13_c": (get3("bt_ir103_mean") - np.float32(273.15)) if "bt_ir103_mean" in vs else None,
            "pblh": get3("pblh_mean"),
            "swe": get3("snow_swe_mean"),
        }

    last_err: Exception | None = None
    for backend in ("h5py", "netCDF4"):
        try:
            if backend == "h5py":
                import h5py
                with h5py.File(str(nc_path), "r", locking=False) as fp:
                    return _extract(fp)
            else:
                import netCDF4 as nc
                with nc.Dataset(str(nc_path), "r") as ds:
                    ds.set_auto_mask(False)
                    return _extract(ds.variables)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not read f000 from {nc_path}: {last_err}")


def _load_f000_grib2(grib_path: Path) -> dict[str, np.ndarray | None]:
    import eccodes as ec

    out: dict[str, np.ndarray | None] = {
        "lat": None, "lon": None, "land": None, "h_topo": None,
        "t2m_c": None, "q2m": None, "u10": None, "v10": None,
        "u500": None, "v500": None, "mslp_hpa": None,
        "dbz": None, "ir13_c": None, "pblh": None, "swe": None,
    }
    with grib_path.open("rb") as fp:
        while True:
            gid = ec.codes_grib_new_from_file(fp)
            if gid is None:
                break
            try:
                sn = ec.codes_get(gid, "shortName")
                tol = ec.codes_get(gid, "typeOfLevel")
                lvl = int(ec.codes_get(gid, "level"))
                nj = int(ec.codes_get(gid, "Nj"))
                ni = int(ec.codes_get(gid, "Ni"))
                vals = ec.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                if out["lat"] is None:
                    out["lat"] = ec.codes_get_array(gid, "latitudes").reshape(nj, ni).astype(np.float32)
                    lon = ec.codes_get_array(gid, "longitudes").reshape(nj, ni).astype(np.float32)
                    lon = np.where(lon > 180.0, lon - 360.0, lon)
                    out["lon"] = lon
                if sn in ("2t", "t") and tol == "heightAboveGround" and lvl == 2:
                    out["t2m_c"] = vals - np.float32(273.15)
                elif sn in ("2sh", "q") and tol == "heightAboveGround" and lvl == 2:
                    out["q2m"] = vals * np.float32(1000.0) if float(np.nanmedian(vals)) < 0.1 else vals
                elif sn in ("10u", "u") and tol == "heightAboveGround" and lvl == 10:
                    out["u10"] = vals
                elif sn in ("10v", "v") and tol == "heightAboveGround" and lvl == 10:
                    out["v10"] = vals
                elif sn in ("prmsl", "msl"):
                    out["mslp_hpa"] = vals * np.float32(0.01) if float(np.nanmedian(vals)) > 2000.0 else vals
                elif sn in ("lsm", "land"):
                    out["land"] = vals
                elif sn in ("refc", "REFC") or (tol == "atmosphere" and sn == "unknown"):
                    if out["dbz"] is None and float(np.nanmax(vals)) <= 100.0 and float(np.nanmin(vals)) >= -40.0:
                        out["dbz"] = vals
                elif sn in ("sbt124", "brtmp", "btmp") or (tol == "nominalTop" and float(np.nanmedian(vals)) > 170.0 and float(np.nanmedian(vals)) < 330.0):
                    out["ir13_c"] = vals - np.float32(273.15)
                elif sn in ("blh", "hpbl"):
                    out["pblh"] = vals
                elif sn in ("sdwe", "weasd"):
                    out["swe"] = vals
            finally:
                ec.codes_release(gid)
    return out


def _load_init_bg(init_nc: Path) -> dict[str, np.ndarray | None] | None:
    if not init_nc or not init_nc.exists():
        return None
    import os
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    def _extract_bg(vs) -> dict[str, np.ndarray | None] | None:
        out: dict[str, np.ndarray | None] = {}
        if "t2m" in vs:
            out["t2m_c"] = np.asarray(vs["t2m"][:], dtype=np.float32) - np.float32(273.15)
        if "q2m" in vs:
            q = np.asarray(vs["q2m"][:], dtype=np.float32)
            out["q2m"] = q * np.float32(1000.0) if float(np.nanmedian(q)) < 0.1 else q
        if "u10m" in vs and "v10m" in vs:
            out["u10"] = np.asarray(vs["u10m"][:], dtype=np.float32)
            out["v10"] = np.asarray(vs["v10m"][:], dtype=np.float32)
        return out if out else None

    for backend in ("h5py", "netCDF4"):
        try:
            if backend == "h5py":
                import h5py
                with h5py.File(str(init_nc), "r", locking=False) as fp:
                    return _extract_bg(fp)
            else:
                import netCDF4 as nc
                with nc.Dataset(str(init_nc), "r") as ds:
                    ds.set_auto_mask(False)
                    return _extract_bg(ds.variables)
        except Exception:
            continue
    return None


def _sample_obs_errors(
    lat: np.ndarray, lon: np.ndarray, f_t2m_c: np.ndarray | None, f_q2m: np.ndarray | None, obs_csv: Path | None
) -> dict[str, dict]:
    if not obs_csv or not obs_csv.exists() or lat is None or lon is None:
        return {}
    ny, nx = lat.shape
    step = 4 if ny * nx > 1_000_000 else 1
    lat_c = lat[::step, ::step]
    lon_c = lon[::step, ::step]

    def _xyz(la: np.ndarray, lo: np.ndarray) -> np.ndarray:
        rl = np.radians(la.astype(np.float64))
        ro = np.radians(lo.astype(np.float64))
        return np.column_stack([np.cos(rl) * np.cos(ro), np.cos(rl) * np.sin(ro), np.sin(rl)])

    xyz_c = _xyz(lat_c.ravel(), lon_c.ravel())
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(xyz_c)
    except ImportError:
        tree = None
    rows: dict[str, list[tuple[float, float, float, int]]] = {"T2m": [], "Q2m": []}
    with obs_csv.open("r", newline="") as fp:
        for r in csv.DictReader(fp):
            tp = r.get("type", "")
            if tp not in rows:
                continue
            try:
                if abs(float(r.get("time_s", "0"))) > 900.0:
                    continue
                la, lo, val = float(r["lat"]), float(r["lon"]), float(r["value"])
                ho = int(float(r.get("holdout", "0")))
            except Exception:
                continue
            if tp == "T2m" and val > 150.0:
                val -= 273.15
            elif tp == "Q2m" and val < 0.05:
                val *= 1000.0
            rows[tp].append((la, lo, val, ho))

    res: dict[str, dict] = {}
    for vname, fld in (("T2m", f_t2m_c), ("Q2m", f_q2m)):
        pts = rows[vname]
        if fld is None or not pts:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        la, lo, ov, ho = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3].astype(int)
        q_xyz = _xyz(la, lo)
        if tree is not None:
            _, idx_c = tree.query(q_xyz)
        else:
            idx_c = np.argmin(np.sum((q_xyz[:, None, :] - xyz_c[None, :, :]) ** 2, axis=2), axis=1)
        iy0, ix0 = np.unravel_index(idx_c, lat_c.shape)
        iy0, ix0 = iy0 * step, ix0 * step
        iy_hit, ix_hit, err_hit, ho_hit = [], [], [], []
        max_abs = 15.0 if vname == "T2m" else 8.0
        for m in range(len(la)):
            y0, y1 = max(0, int(iy0[m]) - step), min(ny, int(iy0[m]) + step + 1)
            x0, x1 = max(0, int(ix0[m]) - step), min(nx, int(ix0[m]) + step + 1)
            d2 = (lat[y0:y1, x0:x1] - la[m]) ** 2 + ((lon[y0:y1, x0:x1] - lo[m]) * math.cos(math.radians(la[m]))) ** 2
            fl = int(np.argmin(d2))
            if d2.ravel()[fl] <= 0.06 ** 2:
                dy, dx_ = divmod(fl, x1 - x0)
                mv = float(fld[y0 + dy, x0 + dx_])
                if np.isfinite(mv) and abs(ov[m] - mv) < max_abs:
                    iy_hit.append(y0 + dy)
                    ix_hit.append(x0 + dx_)
                    err_hit.append(ov[m] - mv)  # O - A
                    ho_hit.append(ho[m])
        if err_hit:
            e_arr = np.asarray(err_hit, dtype=np.float64)
            h_arr = np.asarray(ho_hit, dtype=int)
            a_m = h_arr == 0
            h_m = h_arr == 1
            res[vname] = {
                "iy": np.asarray(iy_hit, dtype=np.float32),
                "ix": np.asarray(ix_hit, dtype=np.float32),
                "oma": e_arr,
                "ho": h_arr,
                "a_rmse": float(np.sqrt(np.mean(e_arr[a_m] ** 2))) if a_m.any() else np.nan,
                "a_bias": float(-np.mean(e_arr[a_m])) if a_m.any() else np.nan,
                "h_rmse": float(np.sqrt(np.mean(e_arr[h_m] ** 2))) if h_m.any() else np.nan,
                "h_bias": float(-np.mean(e_arr[h_m])) if h_m.any() else np.nan,
                "n_a": int(a_m.sum()),
                "n_h": int(h_m.sum()),
            }
    return res


def _draw_coast(ax, land: np.ndarray | None, color: str = "#0f172a", lw: float = 0.55) -> None:
    if land is not None:
        ax.contour(land, levels=[0.5], colors=color, linewidths=lw, origin="lower")


def _draw_isobars(ax, mslp: np.ndarray | None, color: str = "#1e293b", lw: float = 0.65) -> None:
    if mslp is None or not np.isfinite(mslp).any():
        return
    base = np.where(np.isfinite(mslp), mslp, np.nanmedian(mslp)).astype(np.float32)
    try:
        from scipy.ndimage import gaussian_filter
        sm = gaussian_filter(base, sigma=6.0)
    except ImportError:
        sm = base.copy()
        for _ in range(4):
            sm[1:-1, 1:-1] = 0.25 * (sm[:-2, 1:-1] + sm[2:, 1:-1] + sm[1:-1, :-2] + sm[1:-1, 2:])
    lo = int(math.floor(float(np.nanpercentile(sm, 1)) / 4.0) * 4)
    hi = int(math.ceil(float(np.nanpercentile(sm, 99)) / 4.0) * 4)
    levels = np.arange(max(920, lo), min(1060, hi) + 4, 4)
    if len(levels) >= 2:
        cs = ax.contour(sm, levels=levels, colors=color, linewidths=lw, origin="lower", alpha=0.8)
        ax.clabel(cs, fmt="%d", fontsize=7, inline=True)


def _ir13_cmap() -> LinearSegmentedColormap:
    # Meteorological enhanced IR (-80 C to +30 C)
    pts = [
        (0.00, "#ffffff"),
        (0.08, "#2b003d"),
        (0.16, "#b30000"),
        (0.24, "#ff6600"),
        (0.32, "#ffee00"),
        (0.42, "#00b800"),
        (0.52, "#0078ff"),
        (0.60, "#e6f2ff"),
        (0.76, "#7a7a7a"),
        (1.00, "#121212"),
    ]
    return LinearSegmentedColormap.from_list("echo_ir13", pts, N=256)


def _nws_dbz_cmap():
    cols = [
        "#00ecec", "#01a0f6", "#0000f6", "#00ff00", "#00c800",
        "#009000", "#ffff00", "#e7c000", "#ff9000", "#ff0000",
        "#d60000", "#c00000", "#ff00ff", "#9955c9",
    ]
    cm = ListedColormap(cols)
    cm.set_under("#eef2f6")
    norm = BoundaryNorm([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75], cm.N)
    return cm, norm


def export_pngs(
    fields: dict[str, np.ndarray | None],
    obs_err: dict[str, dict],
    bg: dict[str, np.ndarray | None] | None,
    out_dir: Path,
    title_tag: str,
    stride: int,
    dpi: int,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    land = _downsample(fields["land"], stride)
    t2 = _downsample(fields["t2m_c"], stride)
    q2 = _downsample(fields["q2m"], stride)
    u10 = _downsample(fields["u10"], stride)
    v10 = _downsample(fields["v10"], stride)
    u500 = _downsample(fields["u500"], stride)
    v500 = _downsample(fields["v500"], stride)
    mslp = _downsample(fields["mslp_hpa"], stride)
    dbz = _downsample(fields["dbz"], stride)
    ir13 = _downsample(fields["ir13_c"], stride)
    pblh = _downsample(fields["pblh"], stride)

    # 1. T2m & Q2m analysis + station O-A dots
    fig, axes = plt.subplots(2, 2, figsize=(16, 11.5), dpi=dpi)
    fig.suptitle(f"ECHO Post-Boost DA Analysis (f000) — Surface Temperature & Moisture | {title_tag}",
                 fontsize=13, fontweight="bold")
    ax = axes[0, 0]
    if t2 is not None:
        im = ax.imshow(t2, origin="lower", cmap="turbo", vmin=-25, vmax=30, aspect="auto")
        _draw_coast(ax, land)
        _draw_isobars(ax, mslp, color="#0f172a", lw=0.55)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="°C")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(a) 2 m Temperature Analysis (°C) + PRMSL (4 hPa)", fontweight="bold")

    ax = axes[0, 1]
    if land is not None:
        ax.imshow(np.where(land >= 0.5, 1.0, 0.0), origin="lower", cmap=ListedColormap(["#e2ecf5", "#f8fafc"]), aspect="auto")
        _draw_coast(ax, land, color="#475569", lw=0.6)
    if "T2m" in obs_err:
        oe = obs_err["T2m"]
        sc = ax.scatter(oe["ix"] / stride, oe["iy"] / stride, c=oe["oma"], cmap="RdBu_r",
                        vmin=-4.0, vmax=4.0, s=9, edgecolors="#1e293b", linewidths=0.15, alpha=0.9)
        fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, label="Obs − Analysis (K)")
        ax.set_title(
            f"(b) T2m Station O−A | Assim RMSE {oe['a_rmse']:.2f} K ({oe['a_bias']:+.2f}) | "
            f"Holdout {oe['h_rmse']:.2f} K ({oe['h_bias']:+.2f})",
            fontweight="bold", fontsize=10,
        )
    else:
        ax.text(0.5, 0.5, "No 03Z obs CSV found\n(showing grid only)", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(b) T2m Station O−A", fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[1, 0]
    if q2 is not None:
        im = ax.imshow(q2, origin="lower", cmap="YlGnBu", vmin=0.0, vmax=18.0, aspect="auto")
        _draw_coast(ax, land)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="g/kg")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(c) 2 m Specific Humidity Analysis (g/kg)", fontweight="bold")

    ax = axes[1, 1]
    if land is not None:
        ax.imshow(np.where(land >= 0.5, 1.0, 0.0), origin="lower", cmap=ListedColormap(["#e2ecf5", "#f8fafc"]), aspect="auto")
        _draw_coast(ax, land, color="#475569", lw=0.6)
    if "Q2m" in obs_err:
        oe = obs_err["Q2m"]
        sc = ax.scatter(oe["ix"] / stride, oe["iy"] / stride, c=oe["oma"], cmap="BrBG",
                        vmin=-1.5, vmax=1.5, s=9, edgecolors="#1e293b", linewidths=0.15, alpha=0.9)
        fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, label="Obs − Analysis (g/kg)")
        ax.set_title(
            f"(d) Q2m Station O−A | Assim RMSE {oe['a_rmse']:.2f} ({oe['a_bias']:+.2f}) | "
            f"Holdout {oe['h_rmse']:.2f} ({oe['h_bias']:+.2f}) g/kg",
            fontweight="bold", fontsize=10,
        )
    else:
        ax.text(0.5, 0.5, "No 03Z obs CSV found\n(showing grid only)", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(d) Q2m Station O−A", fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = out_dir / "da_analysis_01_t2m_q2m.png"
    fig.savefig(p1, dpi=dpi)
    plt.close(fig)
    written.append(p1)

    # 2. 10m wind + PRMSL & 500 hPa jet (or PBLH fallback if 500 hPa absent)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), dpi=dpi)
    fig.suptitle(f"ECHO Post-Boost DA Analysis (f000) — Kinematics & Mass Balance | {title_tag}",
                 fontsize=13, fontweight="bold")
    ax = axes[0]
    if u10 is not None and v10 is not None:
        w10_kt = np.hypot(u10, v10) * np.float32(1.94384)
        im = ax.imshow(w10_kt, origin="lower", cmap="viridis", vmin=0, vmax=45, aspect="auto")
        _draw_coast(ax, land, color="#ffffff", lw=0.6)
        _draw_isobars(ax, mslp, color="#ffffff", lw=0.7)
        ny_d, nx_d = w10_kt.shape
        qstep = max(1, min(ny_d, nx_d) // 24)
        yy, xx = np.mgrid[0:ny_d:qstep, 0:nx_d:qstep]
        ax.quiver(xx, yy, u10[::qstep, ::qstep], v10[::qstep, ::qstep],
                  color="#ffffff", alpha=0.65, scale=420, width=0.0022)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="kt")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(a) 10 m Wind Speed (kt), Vectors & PRMSL (4 hPa)", fontweight="bold")

    ax = axes[1]
    if u500 is not None and v500 is not None:
        w500_kt = np.hypot(u500, v500) * np.float32(1.94384)
        im = ax.imshow(w500_kt, origin="lower", cmap="magma", vmin=0, vmax=120, aspect="auto")
        _draw_coast(ax, land, color="#e2e8f0", lw=0.55)
        ny_d, nx_d = w500_kt.shape
        yy = np.arange(ny_d, dtype=np.float32)
        xx = np.arange(nx_d, dtype=np.float32)
        ax.streamplot(xx, yy, u500, v500, color="#ffffff", linewidth=0.65, density=1.25, arrowsize=0.7)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="kt")
        ax.set_title("(b) 500 hPa Jet Speed (kt) & Streamlines", fontweight="bold")
    elif pblh is not None:
        im = ax.imshow(pblh, origin="lower", cmap="cividis", vmin=0, vmax=2000, aspect="auto")
        _draw_coast(ax, land, color="#ffffff", lw=0.55)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="m")
        ax.set_title("(b) Post-Boost Planetary Boundary Layer Height (m)", fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = out_dir / "da_analysis_02_wind_mslp.png"
    fig.savefig(p2, dpi=dpi)
    plt.close(fig)
    written.append(p2)

    # 3. RadarSpin REFC & CloudDA Simulated GOES IR13
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), dpi=dpi)
    fig.suptitle(f"ECHO Post-Boost DA Analysis (f000) — RadarSpin & CloudDA | {title_tag}",
                 fontsize=13, fontweight="bold")
    ax = axes[0]
    if dbz is not None:
        cm, norm = _nws_dbz_cmap()
        im = ax.imshow(dbz, origin="lower", cmap=cm, norm=norm, aspect="auto")
        _draw_coast(ax, land, color="#1e293b", lw=0.6)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="dBZ")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(a) Post-Boost Composite Reflectivity (dBZ)", fontweight="bold")

    ax = axes[1]
    if ir13 is not None:
        im = ax.imshow(ir13, origin="lower", cmap=_ir13_cmap(), vmin=-80, vmax=30, aspect="auto")
        _draw_coast(ax, land, color="#facc15", lw=0.65)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="°C")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(b) Simulated GOES ABI Band 13 IR (10.3 µm, °C)", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = out_dir / "da_analysis_03_radar_ir13.png"
    fig.savefig(p3, dpi=dpi)
    plt.close(fig)
    written.append(p3)

    # 4. Analysis increments (f000 post-Boost minus 00Z raw driver init) & PBLH
    if bg is not None and t2 is not None:
        fig, axes = plt.subplots(2, 2, figsize=(16, 11.5), dpi=dpi)
        fig.suptitle(f"ECHO 3h Boost DA Change (f000 Post-Boost − Raw Init) & PBLH | {title_tag}",
                     fontsize=13, fontweight="bold")
        bt2 = _downsample(bg.get("t2m_c"), stride)
        bq2 = _downsample(bg.get("q2m"), stride)
        bu10 = _downsample(bg.get("u10"), stride)
        bv10 = _downsample(bg.get("v10"), stride)

        ax = axes[0, 0]
        if bt2 is not None and bt2.shape == t2.shape:
            dt2 = t2 - bt2
            im = ax.imshow(dt2, origin="lower", cmap="RdBu_r", vmin=-8, vmax=8, aspect="auto")
            _draw_coast(ax, land)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="K")
            ax.set_title(f"(a) ΔT2m (Post-Boost − Init) | mean {float(np.nanmean(dt2)):+.2f} K, rms {float(np.sqrt(np.nanmean(dt2**2))):.2f} K",
                         fontweight="bold", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[0, 1]
        if bq2 is not None and q2 is not None and bq2.shape == q2.shape:
            dq2 = q2 - bq2
            im = ax.imshow(dq2, origin="lower", cmap="BrBG", vmin=-3.0, vmax=3.0, aspect="auto")
            _draw_coast(ax, land)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="g/kg")
            ax.set_title(f"(b) ΔQ2m (Post-Boost − Init) | mean {float(np.nanmean(dq2)):+.2f}, rms {float(np.sqrt(np.nanmean(dq2**2))):.2f} g/kg",
                         fontweight="bold", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[1, 0]
        if bu10 is not None and bv10 is not None and u10 is not None and v10 is not None and bu10.shape == u10.shape:
            dw = np.hypot(u10, v10) - np.hypot(bu10, bv10)
            im = ax.imshow(dw, origin="lower", cmap="PuOr_r", vmin=-8, vmax=8, aspect="auto")
            _draw_coast(ax, land)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="m/s")
            ax.set_title(f"(c) Δ10 m Wind Speed | mean {float(np.nanmean(dw)):+.2f}, rms {float(np.sqrt(np.nanmean(dw**2))):.2f} m/s",
                         fontweight="bold", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[1, 1]
        if pblh is not None:
            im = ax.imshow(pblh, origin="lower", cmap="cividis", vmin=0, vmax=2000, aspect="auto")
            _draw_coast(ax, land, color="#ffffff", lw=0.55)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="m")
            ax.set_title("(d) Post-Boost PBLH (m)", fontweight="bold", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        p4 = out_dir / "da_analysis_04_deltas_pbl.png"
        fig.savefig(p4, dpi=dpi)
        plt.close(fig)
        written.append(p4)

    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Export crisp PNG previews of ECHO post-Boost DA analysis (f000).")
    ap.add_argument("--run-dir", type=Path, help="ECHO run directory (reads echo_v5*_forecast.nc, case/echo_init.nc, obs/obs_hr_*.csv)")
    ap.add_argument("--grib2-f00", type=Path, help="Alternative: directly read an exported f000 GRIB2 file")
    ap.add_argument("--obs-csv", type=Path, help="Optional explicit analysis-time obs CSV (e.g. obs_hr_0300z.csv)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for exported PNG files")
    ap.add_argument("--drive-dir", type=Path, default=None, help="Optional Google Drive directory to copy PNGs into")
    ap.add_argument("--stride", type=int, default=2, help="Grid downsample stride for fast high-res plotting (default: 2)")
    ap.add_argument("--dpi", type=int, default=160, help="PNG DPI (default: 160)")
    args = ap.parse_args()

    bg = None
    obs_csv = args.obs_csv
    if args.grib2_f00:
        fields = _load_f000_grib2(args.grib2_f00)
        title_tag = args.grib2_f00.name
    elif args.run_dir:
        nc_path = _find_first(args.run_dir, ["echo_v5*_forecast.nc", "echo_*forecast.nc", "*.nc"])
        if nc_path is None:
            raise FileNotFoundError(f"No forecast NetCDF found in {args.run_dir}")
        fields = _load_f000_netcdf(nc_path)
        bg = _load_init_bg(args.run_dir / "case" / "echo_init.nc")
        if obs_csv is None:
            obs_csv = _find_first(args.run_dir / "obs", ["obs_hr_*.csv"])
        title_tag = args.run_dir.name
    else:
        raise SystemExit("Provide either --run-dir or --grib2-f00")

    obs_err = _sample_obs_errors(fields["lat"], fields["lon"], fields["t2m_c"], fields["q2m"], obs_csv)
    written = export_pngs(fields, obs_err, bg, args.out_dir, title_tag, max(1, args.stride), args.dpi)
    for p in written:
        print(f"[OK] Exported {p}")
        if args.drive_dir:
            args.drive_dir.mkdir(parents=True, exist_ok=True)
            dst = args.drive_dir / p.name
            shutil.copy2(p, dst)
            print(f"[OK] Copied -> {dst}")


if __name__ == "__main__":
    main()
