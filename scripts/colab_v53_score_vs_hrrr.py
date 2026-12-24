#!/usr/bin/env python3
"""Head-to-head blind verification & dashboard plotter for ECHO v5.3 vs Operational NOAA HRRR.

Downloads operational NOAA HRRR (AWS noaa-hrrr-bdp-pds), NOAA MRMS REFC & QPE (AWS noaa-mrms-pds),
and blind surface stations (METAR/ASOS/SWOB/buoys) on the fly, computes domain-wide head-to-head
scorecards (Radar FSS/FBI, QPF 1/5/10 mm, Blind Surface T2m with land_snow/land_nosnow/water split,
Q2m, U10m/V10m/WSPD10m, and storm hazards), writes JSON, and saves a 6-panel PNG dashboard.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import gzip
import json
import math
import os
from pathlib import Path
import sys
import urllib.request

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"


def parse_utc(s: str) -> datetime:
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def download_file(url: str, dst: Path, timeout: int = 30) -> bool:
    if dst.exists() and dst.stat().st_size > 1024:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ECHO-v53-Verify/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
                f.write(resp.read())
            if tmp.stat().st_size > 1024:
                tmp.replace(dst)
                return True
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    return False


def fetch_mrms_field(dt_utc: datetime, product: str, cache_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    import eccodes
    import xml.etree.ElementTree as ET

    ymd = dt_utc.strftime("%Y%m%d")
    hms = dt_utc.strftime("%H%M%S")
    hh = dt_utc.strftime("%H")
    # Try exact :00:00 first (QPE is always exact :00:00), then list S3 hour prefix for nearest REFC (:00:34..:01:59)
    gz_path = None
    exact_fn = f"MRMS_{product}_{ymd}-{hms}.grib2.gz"
    exact_url = f"https://noaa-mrms-pds.s3.amazonaws.com/CONUS/{product}/{ymd}/{exact_fn}"
    exact_dst = cache_dir / "mrms" / exact_fn
    if download_file(exact_url, exact_dst, timeout=25):
        gz_path = exact_dst
    else:
        try:
            pref = f"CONUS/{product}/{ymd}/MRMS_{product}_{ymd}-{hh}"
            list_url = f"https://noaa-mrms-pds.s3.amazonaws.com/?list-type=2&prefix={pref}&max-keys=12"
            req = urllib.request.Request(list_url, headers={"User-Agent": "ECHO-v53-Verify/1.0"})
            xml_bytes = urllib.request.urlopen(req, timeout=15).read()
            root = ET.fromstring(xml_bytes)
            ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
            keys = [e.text for e in root.findall(".//s:Contents/s:Key", ns) if e.text and e.text.endswith(".grib2.gz")]
            if keys:
                key = keys[0]
                fn = Path(key).name
                url = f"https://noaa-mrms-pds.s3.amazonaws.com/{key.lstrip('/')}"
                dst = cache_dir / "mrms" / fn
                if download_file(url, dst, timeout=25):
                    gz_path = dst
        except Exception:
            pass
    if gz_path is None:
        return None
    grib_path = gz_path.with_suffix("")
    if not grib_path.exists():
        with gzip.open(gz_path, "rb") as fin, open(grib_path, "wb") as fout:
            fout.write(fin.read())
    with open(grib_path, "rb") as f:
        gid = eccodes.codes_grib_new_from_file(f)
        if gid is None:
            return None
        try:
            ni = int(eccodes.codes_get(gid, "Ni"))
            nj = int(eccodes.codes_get(gid, "Nj"))
            la1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lo1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            la2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
            lo2 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
            vals = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
        finally:
            eccodes.codes_release(gid)
    if lo1 > 180.0:
        lo1 -= 360.0
    if lo2 > 180.0:
        lo2 -= 360.0
    lats = np.linspace(la1, la2, nj, dtype=np.float32)
    lons = np.linspace(lo1, lo2, ni, dtype=np.float32)
    vals = np.where((vals < -90.0) | ~np.isfinite(vals), np.nan, vals)
    return lats, lons, vals


def download_hrrr_subset(init_utc: datetime, lead_h: int, cache_dir: Path, timeout: int = 30) -> Path | None:
    """Download only the 8 needed HRRR surface fields via .idx HTTP Range requests (~8 MB vs 157 MB!)."""
    ymd = init_utc.strftime("%Y%m%d")
    hh = init_utc.strftime("%H")
    fn = f"hrrr.t{hh}z.wrfsfcf{lead_h:02d}.grib2"
    base_url = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{ymd}/conus/{fn}"
    dst = cache_dir / "hrrr" / f"{ymd}_{fn}.sub"
    if dst.exists() and dst.stat().st_size > 10_000:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(base_url + ".idx", headers={"User-Agent": "ECHO-v53-Verify/1.0"})
        idx_txt = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="ignore")
        entries: list[tuple[int, str]] = []
        for ln in idx_txt.splitlines():
            parts = ln.split(":")
            if len(parts) >= 6 and parts[1].isdigit():
                entries.append((int(parts[1]), ln))
        if not entries:
            raise RuntimeError("Empty .idx")
        want_patterns = (
            ":REFC:entire atmosphere:",
            ":TMP:2 m above ground:",
            ":SPFH:2 m above ground:",
            ":UGRD:10 m above ground:",
            ":VGRD:10 m above ground:",
            f":APCP:surface:0-{lead_h} hour acc",
            ":CAPE:surface:",
            ":GUST:surface:",
        )
        chunks = bytearray()
        for i, (start_b, ln) in enumerate(entries):
            if any(pat in ln for pat in want_patterns):
                end_b = entries[i + 1][0] - 1 if (i + 1) < len(entries) else ""
                r_req = urllib.request.Request(
                    base_url,
                    headers={
                        "User-Agent": "ECHO-v53-Verify/1.0",
                        "Range": f"bytes={start_b}-{end_b}",
                    },
                )
                with urllib.request.urlopen(r_req, timeout=timeout) as resp:
                    chunks.extend(resp.read())
        if len(chunks) > 10_000:
            tmp = dst.with_suffix(".sub.part")
            tmp.write_bytes(bytes(chunks))
            tmp.replace(dst)
            return dst
    except Exception as exc:
        print(f"[v53-score] Note: HRRR .idx range fetch fallback for {fn} ({exc})", flush=True)

    full_dst = cache_dir / "hrrr" / f"{ymd}_{fn}"
    if download_file(base_url, full_dst, timeout=90):
        return full_dst
    return None


def read_hrrr_vars(init_utc: datetime, lead_h: int, cache_dir: Path) -> dict[str, np.ndarray] | None:
    import eccodes

    dst = download_hrrr_subset(init_utc, lead_h, cache_dir)
    if dst is None:
        return None
    out: dict[str, np.ndarray] = {}
    with open(dst, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                sn = eccodes.codes_get(gid, "shortName")
                tol = eccodes.codes_get(gid, "typeOfLevel")
                lvl = int(eccodes.codes_get(gid, "level"))
                step_type = eccodes.codes_get(gid, "stepType")
                ni = int(eccodes.codes_get(gid, "Ni"))
                nj = int(eccodes.codes_get(gid, "Nj"))
                if "lat" not in out:
                    out["lat"] = eccodes.codes_get_array(gid, "latitudes").reshape(nj, ni).astype(np.float32)
                    lo = eccodes.codes_get_array(gid, "longitudes").reshape(nj, ni).astype(np.float32)
                    out["lon"] = np.where(lo > 180.0, lo - 360.0, lo)
                if sn == "refc" or (sn == "unknown" and "atmosphere" in str(tol).lower()):
                    out["refc"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                elif sn == "2t" and tol == "heightAboveGround" and lvl == 2:
                    out["t2m"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                elif sn == "2sh" and tol == "heightAboveGround" and lvl == 2:
                    out["q2m"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32) * 1000.0
                elif sn == "10u" and tol == "heightAboveGround" and lvl == 10:
                    out["u10m"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                elif sn == "10v" and tol == "heightAboveGround" and lvl == 10:
                    out["v10m"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                elif sn == "tp" and step_type == "accum":
                    sr = str(eccodes.codes_get(gid, "stepRange"))
                    if sr.startswith("0-") or "tp" not in out:
                        out["tp"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                elif sn == "cape" and tol == "surface":
                    out["cape"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                elif sn == "gust" and tol == "surface":
                    out["gust"] = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
            except Exception:
                pass
            finally:
                eccodes.codes_release(gid)
    return out if "lat" in out else None


def fss_and_fbi(fcst: np.ndarray, obs: np.ndarray, thresh: float, radius_cells: int, mask: np.ndarray) -> tuple[float, float, float]:
    valid = mask & np.isfinite(fcst) & np.isfinite(obs)
    if valid.sum() < 100:
        return float("nan"), float("nan"), float("nan")
    fb = np.where(valid & (fcst >= thresh), 1.0, 0.0)
    ob = np.where(valid & (obs >= thresh), 1.0, 0.0)
    size = 2 * radius_cells + 1
    ff = uniform_filter(fb, size=size, mode="constant")
    of = uniform_filter(ob, size=size, mode="constant")
    num = float(np.mean((ff[valid] - of[valid]) ** 2))
    den = float(np.mean(ff[valid] ** 2 + of[valid] ** 2))
    fss = 1.0 - num / den if den > 1e-12 else float("nan")
    n_f = float(fb[valid].sum())
    n_o = float(ob[valid].sum())
    fbi = n_f / n_o if n_o > 0 else float("nan")
    hits = float((fb[valid] * ob[valid]).sum())
    n_tot = float(valid.sum())
    rand = (n_f * n_o) / max(1.0, n_tot)
    denom_ets = n_f + n_o - hits - rand
    ets = (hits - rand) / denom_ets if denom_ets > 1e-9 else float("nan")
    return fss, fbi, ets


def ll_to_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la = np.deg2rad(lat)
    lo = np.deg2rad(lon)
    cl = np.cos(la)
    return np.column_stack([cl * np.cos(lo), cl * np.sin(lo), np.sin(la)])


def sample_mrms_to_grid(m_lats: np.ndarray, m_lons: np.ndarray, m_vals: np.ndarray, glat: np.ndarray, glon: np.ndarray) -> np.ndarray:
    ascending_lat = m_lats[-1] > m_lats[0]
    la_min, la_max = (m_lats[0], m_lats[-1]) if ascending_lat else (m_lats[-1], m_lats[0])
    lo_min, lo_max = m_lons[0], m_lons[-1]
    dlat = (m_lats[-1] - m_lats[0]) / max(1, len(m_lats) - 1)
    dlon = (m_lons[-1] - m_lons[0]) / max(1, len(m_lons) - 1)
    iy = np.rint((glat - m_lats[0]) / dlat).astype(np.int32)
    ix = np.rint((glon - m_lons[0]) / dlon).astype(np.int32)
    inb = (glat >= la_min) & (glat <= la_max) & (glon >= lo_min) & (glon <= lo_max) & (iy >= 0) & (iy < len(m_lats)) & (ix >= 0) & (ix < len(m_lons))
    out = np.full(glat.shape, np.nan, dtype=np.float32)
    out[inb] = m_vals[iy[inb], ix[inb]]
    return out


def plot_dashboard(scorecard: dict, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
    })
    leads = sorted(scorecard["surface"].keys(), key=lambda s: int(s[1:]))
    if not leads:
        return
    x = np.arange(len(leads))
    w = 0.34
    lbls = [f"{l}\n({scorecard['surface'][l]['valid_utc']})" for l in leads]

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.4), dpi=160)
    fig.suptitle(
        f"ECHO v5.3 ({scorecard['meta']['domain']}, {scorecard['meta']['init_utc']}) vs. Operational NOAA HRRR",
        fontsize=13.5, fontweight="bold", y=0.985, color="#0f172a",
    )

    # (a) Radar FSS40 (>=35 dBZ)
    ax = axes[0, 0]
    rleads = [l for l in leads if l in scorecard["radar"]]
    if rleads:
        xr = np.arange(len(rleads))
        ev = [scorecard["radar"][l]["echo"]["fss40_35"] for l in rleads]
        hv = [scorecard["radar"][l]["hrrr"]["fss40_35"] for l in rleads]
        ax.bar(xr - w / 2, ev, w, color="#2563eb", label="ECHO v5.3 (2 km)")
        ax.bar(xr + w / 2, hv, w, color="#94a3b8", label="NOAA HRRR (3 km)")
        ax.set_xticks(xr); ax.set_xticklabels([f"{l}\n({scorecard['radar'][l]['valid_utc']})" for l in rleads])
        ax.legend(fontsize=8.5)
    ax.set_ylabel("FSS40 (≥35 dBZ)")
    ax.set_title("(a) Heavy Radar (≥35 dBZ) FSS40 vs MRMS")
    ax.grid(axis="y", alpha=0.25)

    # (b) Radar FSS20 (>=15 dBZ)
    ax = axes[0, 1]
    if rleads:
        xr = np.arange(len(rleads))
        ax.plot(xr, [scorecard["radar"][l]["echo"]["fss20_15"] for l in rleads], "o-", color="#2563eb", lw=2.3, label="ECHO FSS20(15)")
        ax.plot(xr, [scorecard["radar"][l]["hrrr"]["fss20_15"] for l in rleads], "s--", color="#64748b", lw=2.0, label="HRRR FSS20(15)")
        ax.set_xticks(xr); ax.set_xticklabels([f"{l}\n({scorecard['radar'][l]['valid_utc']})" for l in rleads])
        ax.legend(fontsize=8.5)
    ax.set_ylabel("FSS20 (≥15 dBZ)")
    ax.set_title("(b) Radar Shield FSS20 (≥15 dBZ) vs MRMS")
    ax.grid(alpha=0.25)

    # (c) QPF FSS20 (1 mm & 5 mm)
    ax = axes[0, 2]
    qkeys = list(scorecard["qpf"].keys())
    if qkeys:
        xq = np.arange(len(qkeys))
        wq = 0.19
        ax.bar(xq - 1.5 * wq, [scorecard["qpf"][k]["echo"]["fss20_1mm"] for k in qkeys], wq, color="#2563eb", label="ECHO ≥1 mm")
        ax.bar(xq - 0.5 * wq, [scorecard["qpf"][k]["hrrr"]["fss20_1mm"] for k in qkeys], wq, color="#93c5fd", label="HRRR ≥1 mm")
        ax.bar(xq + 0.5 * wq, [scorecard["qpf"][k]["echo"]["fss20_5mm"] for k in qkeys], wq, color="#0d9488", label="ECHO ≥5 mm")
        ax.bar(xq + 1.5 * wq, [scorecard["qpf"][k]["hrrr"]["fss20_5mm"] for k in qkeys], wq, color="#99f6e4", label="HRRR ≥5 mm")
        ax.set_xticks(xq); ax.set_xticklabels(qkeys)
        ax.legend(fontsize=8.0, ncol=2)
    ax.set_ylabel("QPF FSS20")
    ax.set_title("(c) Precipitation QPF vs MRMS QPE")
    ax.grid(axis="y", alpha=0.25)

    # (d) T2m RMSE & Bias
    ax = axes[1, 0]
    ax.plot(x, [scorecard["surface"][l]["T2m"]["echo"]["rmse"] for l in leads], "o-", color="#2563eb", lw=2.3, label="ECHO v5.3 T2m RMSE")
    ax.plot(x, [scorecard["surface"][l]["T2m"]["hrrr"]["rmse"] for l in leads], "s--", color="#0f172a", lw=2.0, label="HRRR T2m RMSE")
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylabel("Blind T2m RMSE (K)")
    ax.set_title("(d) Blind Surface T2m RMSE (Daytime Fix Check!)")
    ax.legend(fontsize=8.5); ax.grid(alpha=0.25)

    # (e) Q2m RMSE
    ax = axes[1, 1]
    ax.plot(x, [scorecard["surface"][l]["Q2m"]["echo"]["rmse"] for l in leads], "o-", color="#059669", lw=2.3, label="ECHO v5.3 Q2m RMSE")
    ax.plot(x, [scorecard["surface"][l]["Q2m"]["hrrr"]["rmse"] for l in leads], "s--", color="#0f172a", lw=2.0, label="HRRR Q2m RMSE")
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylabel("Blind Q2m RMSE (g/kg)")
    ax.set_title("(e) Blind Surface Q2m RMSE")
    ax.legend(fontsize=8.5); ax.grid(alpha=0.25)

    # (f) 10 m Winds RMSE
    ax = axes[1, 2]
    ax.plot(x, [scorecard["surface"][l]["U10m"]["echo"]["rmse"] for l in leads], "o-", color="#2563eb", lw=2.2, label="ECHO U10m")
    ax.plot(x, [scorecard["surface"][l]["U10m"]["hrrr"]["rmse"] for l in leads], "o--", color="#93c5fd", lw=1.9, label="HRRR U10m")
    ax.plot(x, [scorecard["surface"][l]["V10m"]["echo"]["rmse"] for l in leads], "s-", color="#7c3aed", lw=2.2, label="ECHO V10m")
    ax.plot(x, [scorecard["surface"][l]["V10m"]["hrrr"]["rmse"] for l in leads], "s--", color="#c4b5fd", lw=1.9, label="HRRR V10m")
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylabel("10 m Wind RMSE (m/s)")
    ax.set_title("(f) Blind 10 m Wind RMSE (U10m & V10m)")
    ax.legend(fontsize=8.0, ncol=2); ax.grid(alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"[v53-score] Saved dashboard -> {out_png}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Score ECHO v5.3 forecast head-to-head vs Operational NOAA HRRR")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--forecast-nc", required=True)
    ap.add_argument("--init-utc", required=True, help="Free forecast start UTC (e.g. 2026-12-05T03:00:00Z)")
    ap.add_argument("--domain", default="hrrr_hrdps_2km")
    ap.add_argument("--leads", default="3,6,9,12,15,18")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    import h5py

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root / "prep"))
    from fetch_obs import fetch_eccc_swob, fetch_madis_obs

    init_utc = parse_utc(args.init_utc)
    cache_dir = Path(args.cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    leads = [int(x.strip()) for x in args.leads.split(",") if x.strip()]

    f = h5py.File(args.forecast_nc, "r", locking=False)
    lat = f["lat"][:].astype(np.float32)
    lon = f["lon"][:].astype(np.float32)
    land = f["land_mask"][:].astype(np.float32)
    snow_swe = f["snow_swe_mean"][:] if "snow_swe_mean" in f else None
    if "time_s" in f:
        times_s = np.asarray(f["time_s"][:], dtype=np.float64)
    elif "time" in f and float(np.nanmax(np.abs(f["time"][:]))) > 0.0:
        times_s = np.asarray(f["time"][:], dtype=np.float64)
    else:
        times_s = np.arange(f["t2m_mean"].shape[0], dtype=np.float64) * 3600.0
    times_s = times_s - times_s[0]
    lead_to_idx = {int(round(float(t) / 3600.0)): i for i, t in enumerate(times_s)}
    print(f"[v53-score] Forecast time leads (h): {sorted(lead_to_idx.keys())}", flush=True)
    leads = [l for l in leads if l in lead_to_idx]
    ny, nx = lat.shape

    # Build coarse KDTree for fast station lookup on ECHO native grid
    step = 4 if ny * nx > 1_000_000 else 2
    echo_tree = cKDTree(ll_to_xyz(lat[::step, ::step].ravel(), lon[::step, ::step].ravel()))
    nx_c = lat[::step, ::step].shape[1]

    def sample_echo_pts(field2d: np.ndarray, lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, idx = echo_tree.query(ll_to_xyz(lats, lons))
        iy0 = (idx // nx_c) * step
        ix0 = (idx % nx_c) * step
        vals = np.full(len(lats), np.nan, dtype=np.float32)
        ok = np.zeros(len(lats), dtype=bool)
        for m in range(len(lats)):
            y0, y1 = max(0, int(iy0[m]) - step), min(ny, int(iy0[m]) + step + 1)
            x0, x1 = max(0, int(ix0[m]) - step), min(nx, int(ix0[m]) + step + 1)
            d2 = (lat[y0:y1, x0:x1] - lats[m]) ** 2 + ((lon[y0:y1, x0:x1] - lons[m]) * math.cos(math.radians(lats[m]))) ** 2
            fl = int(np.argmin(d2))
            if d2.ravel()[fl] <= 0.06 ** 2:
                dy, dx_ = divmod(fl, x1 - x0)
                vals[m] = field2d[y0 + dy, x0 + dx_]
                ok[m] = True
        return vals, ok

    # Fetch HRRR for requested leads and build CONUS overlap mask + HRRR->ECHO index map
    hrrr_data: dict[int, dict[str, np.ndarray]] = {}
    for l in leads:
        hd = read_hrrr_vars(init_utc, l, cache_dir)
        if hd is not None:
            hrrr_data[l] = hd
            print(f"[v53-score] Loaded HRRR {init_utc.strftime('t%Hz')} f{l:02d}", flush=True)

    if not hrrr_data:
        raise RuntimeError("No HRRR forecast files could be downloaded for comparison.")

    ref_h = next(iter(hrrr_data.values()))
    h_lat, h_lon = ref_h["lat"], ref_h["lon"]
    h_tree = cKDTree(ll_to_xyz(h_lat.ravel(), h_lon.ravel()))

    # Sub-box of ECHO inside CONUS HRRR bounds for fast radar/QPF regridding
    in_hrrr_box = (lat >= 23.0) & (lat <= 50.0) & (lon >= -126.0) & (lon <= -66.0)
    ys, xs = np.where(in_hrrr_box)
    y0b, y1b = int(ys.min()), int(ys.max()) + 1
    x0b, x1b = int(xs.min()), int(xs.max()) + 1
    lat_b = lat[y0b:y1b, x0b:x1b]
    lon_b = lon[y0b:y1b, x0b:x1b]
    d_h, idx_h = h_tree.query(ll_to_xyz(lat_b.ravel(), lon_b.ravel()))
    idx_h = idx_h.reshape(lat_b.shape)
    common_mask = (d_h.reshape(lat_b.shape) < 0.0012)  # ~7.5 km max nearest-neighbor distance
    print(f"[v53-score] Common CONUS verification box: {lat_b.shape[0]}x{lat_b.shape[1]} ({int(common_mask.sum()):,} cells)", flush=True)

    scorecard = {
        "meta": {"domain": args.domain, "init_utc": init_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "common_cells": int(common_mask.sum())},
        "radar": {},
        "qpf": {},
        "surface": {},
    }

    # 1) Composite Reflectivity vs MRMS
    print("\n=== 1. COMPOSITE REFLECTIVITY vs NOAA MRMS ===", flush=True)
    for l in leads:
        if l not in hrrr_data or "refc" not in hrrr_data[l]:
            continue
        vutc = init_utc + timedelta(hours=l)
        mrms = fetch_mrms_field(vutc, "MergedReflectivityQCComposite_00.50", cache_dir)
        if mrms is None:
            continue
        obs_b = sample_mrms_to_grid(mrms[0], mrms[1], mrms[2], lat_b, lon_b)
        echo_b = f["dbz_comp_mean"][lead_to_idx[l], y0b:y1b, x0b:x1b].astype(np.float32)
        hrrr_b = hrrr_data[l]["refc"].ravel()[idx_h]
        e15, ef15, _ = fss_and_fbi(echo_b, obs_b, 15.0, 5, common_mask)
        e35_20, ef35, _ = fss_and_fbi(echo_b, obs_b, 35.0, 5, common_mask)
        e35_40, _, _ = fss_and_fbi(echo_b, obs_b, 35.0, 10, common_mask)
        h15, hf15, _ = fss_and_fbi(hrrr_b, obs_b, 15.0, 5, common_mask)
        h35_20, hf35, _ = fss_and_fbi(hrrr_b, obs_b, 35.0, 5, common_mask)
        h35_40, _, _ = fss_and_fbi(hrrr_b, obs_b, 35.0, 10, common_mask)
        k = f"f{l:03d}"
        scorecard["radar"][k] = {
            "valid_utc": vutc.strftime("%HZ"),
            "echo": {"fss20_15": round(e15, 4), "fbi15": round(ef15, 2), "fss20_35": round(e35_20, 4), "fss40_35": round(e35_40, 4), "fbi35": round(ef35, 2)},
            "hrrr": {"fss20_15": round(h15, 4), "fbi15": round(hf15, 2), "fss20_35": round(h35_20, 4), "fss40_35": round(h35_40, 4), "fbi35": round(hf35, 2)},
        }
        print(
            f"  {k} ({vutc.strftime('%HZ')}) | FSS20(15): ECHO {e15:.4f} vs HRRR {h15:.4f} | "
            f"FSS40(35): ECHO {e35_40:.4f} (FBI {ef35:.2f}) vs HRRR {h35_40:.4f} (FBI {hf35:.2f})",
            flush=True,
        )

    # 2) QPF vs MRMS MultiSensor QPE (00-06h, 06-12h, 12-18h, 00-18h)
    print("\n=== 2. CONUS QPF vs NOAA MRMS QPE ===", flush=True)
    mrms_qpe_1h: dict[int, np.ndarray] = {}
    for hh in range(1, max(leads) + 1):
        vutc = init_utc + timedelta(hours=hh)
        q = fetch_mrms_field(vutc, "MultiSensor_QPE_01H_Pass2_00.00", cache_dir)
        if q is None:
            q = fetch_mrms_field(vutc, "RadarOnly_QPE_01H_00.00", cache_dir)
        if q is not None:
            arr = sample_mrms_to_grid(q[0], q[1], q[2], lat_b, lon_b)
            mrms_qpe_1h[hh] = np.where(np.isfinite(arr) & (arr >= 0.0), arr, np.nan)

    qpf_var = next(
        (v for v in ("precip_total_mean", "precip_mm_mean", "rain_accum_mean") if v in f),
        None,
    )
    for w0, w1 in ((0, 6), (6, 12), (12, 18), (0, 18)):
        if qpf_var is None or w1 not in lead_to_idx or w1 not in hrrr_data or "tp" not in hrrr_data[w1]:
            continue
        if w0 > 0 and (w0 not in lead_to_idx or w0 not in hrrr_data or "tp" not in hrrr_data[w0]):
            continue
        if not all(h in mrms_qpe_1h for h in range(w0 + 1, w1 + 1)):
            continue
        obs_acc = np.zeros(lat_b.shape, dtype=np.float32)
        valid_q = common_mask.copy()
        for h in range(w0 + 1, w1 + 1):
            valid_q &= np.isfinite(mrms_qpe_1h[h])
            obs_acc += np.nan_to_num(mrms_qpe_1h[h], nan=0.0)
        e_acc = f[qpf_var][lead_to_idx[w1], y0b:y1b, x0b:x1b].astype(np.float32) - (
            f[qpf_var][lead_to_idx[w0], y0b:y1b, x0b:x1b].astype(np.float32) if w0 > 0 else 0.0
        )
        h_acc = hrrr_data[w1]["tp"].ravel()[idx_h] - (hrrr_data[w0]["tp"].ravel()[idx_h] if w0 > 0 else 0.0)
        e1, ef1, ee1 = fss_and_fbi(e_acc, obs_acc, 1.0, 5, valid_q)
        e5, ef5, ee5 = fss_and_fbi(e_acc, obs_acc, 5.0, 5, valid_q)
        e10, _, _ = fss_and_fbi(e_acc, obs_acc, 10.0, 5, valid_q)
        h1, hf1, he1 = fss_and_fbi(h_acc, obs_acc, 1.0, 5, valid_q)
        h5, hf5, he5 = fss_and_fbi(h_acc, obs_acc, 5.0, 5, valid_q)
        h10, _, _ = fss_and_fbi(h_acc, obs_acc, 10.0, 5, valid_q)
        wk = f"{w0:02d}-{w1:02d}h"
        scorecard["qpf"][wk] = {
            "echo": {"fss20_1mm": round(e1, 4), "ets1": round(ee1, 3), "fbi1": round(ef1, 2), "fss20_5mm": round(e5, 4), "ets5": round(ee5, 3), "fbi5": round(ef5, 2), "fss20_10mm": round(e10, 4)},
            "hrrr": {"fss20_1mm": round(h1, 4), "ets1": round(he1, 3), "fbi1": round(hf1, 2), "fss20_5mm": round(h5, 4), "ets5": round(he5, 3), "fbi5": round(hf5, 2), "fss20_10mm": round(h10, 4)},
        }
        print(
            f"  {wk} | 1mm FSS20: ECHO {e1:.4f} vs HRRR {h1:.4f} | "
            f"5mm FSS20: ECHO {e5:.4f} (FBI {ef5:.2f}) vs HRRR {h5:.4f} (FBI {hf5:.2f})",
            flush=True,
        )

    # 3) Blind Surface METAR/SWOB/Buoy Verification
    print("\n=== 3. BLIND SURFACE VERIFICATION (ECHO v5.3 vs HRRR) ===", flush=True)
    bbox_conus = (float(lat_b.min()), float(lon_b.min()), float(lat_b.max()), float(lon_b.max()))
    for l in leads:
        if l not in hrrr_data:
            continue
        vutc = init_utc + timedelta(hours=l)
        rows = []
        try:
            rows.extend(fetch_madis_obs(bbox_conus, vutc, datasets=("metar", "maritime"), window_min=20, cache_dir=cache_dir / "madis"))
        except Exception:
            pass
        try:
            rows.extend(fetch_eccc_swob(bbox_conus, cycle_utc=vutc, window_min=20))
        except Exception:
            pass
        if not rows:
            continue
        k = f"f{l:03d}"
        scorecard["surface"][k] = {"valid_utc": vutc.strftime("%HZ")}
        idx_e = lead_to_idx[l]
        e_fields = {
            "T2m": f["t2m_mean"][idx_e].astype(np.float32),
            "Q2m": f["q2m_mean"][idx_e].astype(np.float32) * 1000.0,
            "U10m": f["u10m_mean"][idx_e].astype(np.float32),
            "V10m": f["v10m_mean"][idx_e].astype(np.float32),
        }
        h_fields = {
            "T2m": hrrr_data[l].get("t2m"),
            "Q2m": hrrr_data[l].get("q2m"),
            "U10m": hrrr_data[l].get("u10m"),
            "V10m": hrrr_data[l].get("v10m"),
        }
        print(f"--- {k} (valid {vutc.strftime('%HZ')}) ---", flush=True)
        for vname in ("T2m", "Q2m", "U10m", "V10m"):
            if h_fields[vname] is None:
                continue
            vr = [r for r in rows if r["type"] == vname and np.isfinite(r["value"])]
            if len(vr) < 20:
                continue
            la = np.array([r["lat"] for r in vr], dtype=np.float32)
            lo = np.array([r["lon"] for r in vr], dtype=np.float32)
            ov = np.array([r["value"] for r in vr], dtype=np.float32)
            if vname == "Q2m":
                ov = ov * 1000.0
            ev, ok_e = sample_echo_pts(e_fields[vname], la, lo)
            dh, ih = h_tree.query(ll_to_xyz(la, lo))
            hv = h_fields[vname].ravel()[ih]
            ok = ok_e & (dh < 0.0012) & np.isfinite(ev) & np.isfinite(hv)
            # Gross obs sanity check (>15 K / >12 g/kg / >25 m/s sensor glitch)
            lim = 15.0 if vname == "T2m" else (10.0 if vname == "Q2m" else 25.0)
            ok &= (np.abs(ev - ov) < lim) & (np.abs(hv - ov) < lim)
            if ok.sum() < 20:
                continue
            de, dh_err = ev[ok] - ov[ok], hv[ok] - ov[ok]
            e_rmse, e_bias = float(np.sqrt(np.mean(de ** 2))), float(np.mean(de))
            h_rmse, h_bias = float(np.sqrt(np.mean(dh_err ** 2))), float(np.mean(dh_err))
            scorecard["surface"][k][vname] = {
                "n": int(ok.sum()),
                "echo": {"rmse": round(e_rmse, 3), "bias": round(e_bias, 3)},
                "hrrr": {"rmse": round(h_rmse, 3), "bias": round(h_bias, 3)},
                "delta_rmse": round(e_rmse - h_rmse, 3),
            }
            tag = "ECHO WIN!" if e_rmse < h_rmse else "HRRR"
            print(
                f"  {vname:4s} (n={int(ok.sum()):4d}) | ECHO {e_rmse:.3f} ({e_bias:+.3f}) vs HRRR {h_rmse:.3f} ({h_bias:+.3f}) | {e_rmse - h_rmse:+.3f} ({tag})",
                flush=True,
            )
            if vname == "T2m":
                lm_v, _ = sample_echo_pts(land, la, lo)
                sw_v = sample_echo_pts(snow_swe[idx_e].astype(np.float32), la, lo)[0] if snow_swe is not None else np.zeros_like(lm_v)
                splits = {}
                for sname, smask in [
                    ("land_snow", ok & (lm_v >= 0.5) & (sw_v >= 1.0)),
                    ("land_nosnow", ok & (lm_v >= 0.5) & (sw_v < 1.0)),
                    ("water", ok & (lm_v < 0.5)),
                ]:
                    if smask.sum() >= 10:
                        sde, sdh = ev[smask] - ov[smask], hv[smask] - ov[smask]
                        splits[sname] = {
                            "n": int(smask.sum()),
                            "echo_rmse": round(float(np.sqrt(np.mean(sde ** 2))), 2),
                            "echo_bias": round(float(np.mean(sde)), 2),
                            "hrrr_rmse": round(float(np.sqrt(np.mean(sdh ** 2))), 2),
                            "hrrr_bias": round(float(np.mean(sdh)), 2),
                        }
                scorecard["surface"][k]["T2m_split"] = splits
                if splits:
                    sp_str = " | ".join(
                        f"{sn}(n={v['n']}): ECHO {v['echo_rmse']:.2f}/{v['echo_bias']:+.2f} vs HRRR {v['hrrr_rmse']:.2f}/{v['hrrr_bias']:+.2f}"
                        for sn, v in splits.items()
                    )
                    print(f"       split: {sp_str}", flush=True)

    # 4) CONUS Diurnal Surface Energy Balance & PBL Diagnostic Table (v5.3.1 Daytime Verification)
    if "hfx_mean" in f and "lhfx_mean" in f and "pblh_mean" in f:
        print("\n=== 4. CONUS DIURNAL FLUX & PBLH DIAGNOSTICS ===", flush=True)
        lat_s = lat[::4, ::4]
        lon_s = lon[::4, ::4]
        lm_s = land[::4, ::4]
        c_land = (lat_s >= 25.0) & (lat_s <= 49.0) & (lon_s >= -124.0) & (lon_s <= -68.0) & (lm_s >= 0.5)
        c_wat = (lat_s >= 25.0) & (lat_s <= 49.0) & (lon_s >= -124.0) & (lon_s <= -68.0) & (lm_s < 0.5)
        c_e = c_land & (lon_s >= -90.0)
        c_c = c_land & (lon_s >= -105.0) & (lon_s < -90.0)
        c_w = c_land & (lon_s < -105.0)
        scorecard["diurnal_diag"] = {}
        print("  lead(UTC) | HFX_land LHFX_land PBLH_land | HFX_E HFX_C HFX_W |  T2m_E  T2m_C  T2m_W | Q2m_land | HFX_wat PBLH_wat", flush=True)
        def _safe_mean(arr, mask, nd):
            return round(float(np.nanmean(arr[mask])), nd) if np.any(mask) else None
        def _fmt(val, spec, width):
            return format(val, spec) if val is not None else "N/A".rjust(width)
        for l in leads:
            idx_e = lead_to_idx[l]
            vutc = init_utc + timedelta(hours=l)
            hfx = f["hfx_mean"][idx_e, ::4, ::4].astype(np.float32)
            lhfx = f["lhfx_mean"][idx_e, ::4, ::4].astype(np.float32)
            pblh = f["pblh_mean"][idx_e, ::4, ::4].astype(np.float32)
            t2c = f["t2m_mean"][idx_e, ::4, ::4].astype(np.float32) - 273.15
            q2g = f["q2m_mean"][idx_e, ::4, ::4].astype(np.float32) * 1000.0
            rec = {
                "valid_utc": vutc.strftime("%HZ"),
                "hfx_land": _safe_mean(hfx, c_land, 1),
                "lhfx_land": _safe_mean(lhfx, c_land, 1),
                "pblh_land": _safe_mean(pblh, c_land, 1),
                "hfx_east": _safe_mean(hfx, c_e, 1),
                "hfx_cent": _safe_mean(hfx, c_c, 1),
                "hfx_west": _safe_mean(hfx, c_w, 1),
                "t2m_east_c": _safe_mean(t2c, c_e, 2),
                "t2m_cent_c": _safe_mean(t2c, c_c, 2),
                "t2m_west_c": _safe_mean(t2c, c_w, 2),
                "q2m_land_gkg": _safe_mean(q2g, c_land, 3),
                "hfx_wat": _safe_mean(hfx, c_wat, 1),
                "pblh_wat": _safe_mean(pblh, c_wat, 1),
            }
            scorecard["diurnal_diag"][f"f{l:03d}"] = rec
            print(
                f"  f{l:03d} ({rec['valid_utc']}) | {_fmt(rec['hfx_land'], '+8.1f', 8)} {_fmt(rec['lhfx_land'], '+9.1f', 9)} {_fmt(rec['pblh_land'], '9.1f', 9)} | "
                f"{_fmt(rec['hfx_east'], '+5.1f', 5)} {_fmt(rec['hfx_cent'], '+5.1f', 5)} {_fmt(rec['hfx_west'], '+5.1f', 5)} | "
                f"{_fmt(rec['t2m_east_c'], '+6.2f', 6)} {_fmt(rec['t2m_cent_c'], '+6.2f', 6)} {_fmt(rec['t2m_west_c'], '+6.2f', 6)} | "
                f"{_fmt(rec['q2m_land_gkg'], '8.3f', 8)} | {_fmt(rec['hfx_wat'], '+7.1f', 7)} {_fmt(rec['pblh_wat'], '8.1f', 8)}",
                flush=True,
            )

    f.close()
    Path(args.out_json).write_text(json.dumps(scorecard, indent=2) + "\n")
    print(f"\n[v53-score] Saved JSON scorecard -> {args.out_json}", flush=True)
    plot_dashboard(scorecard, Path(args.out_png))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
