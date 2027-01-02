"""ECMWF ENS (0.25 deg / 0.1 deg) dual-resolution coarse ensemble fetch, regrid, and NetCDF-4 writer."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import ctypes.util
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence
import numpy as np

_PREP_DIR = str(Path(__file__).resolve().parent.parent)
if _PREP_DIR not in sys.path:
    sys.path.insert(0, _PREP_DIR)
from grid import GridPreset, build_sleve_z_s

_FACADE: Any = None


def _facade() -> Any:
    global _FACADE
    if _FACADE is None:
        import importlib
        if __package__ and __package__.startswith("prep."):
            _FACADE = importlib.import_module("prep.fetch_drivers")
        else:
            _FACADE = importlib.import_module("fetch_drivers")
    return _FACADE

ECMWF_GCS_BASE = "https://storage.googleapis.com/ecmwf-open-data"
ECMWF_AWS_BASE = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
ECMWF_CDN_BASE = "https://data.ecmwf.int/forecasts"
ECMWF_PRESSURE_LEVELS_HPA = [
    1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50, 10,
]
ECMWF_ENS_PL_VARS: tuple[str, ...] = ("t", "q", "u", "v", "gh")
ECMWF_ENS_SFC_VARS: tuple[str, ...] = ("sp", "2t", "2d", "10u", "10v")


def ecmwf_stream_for_cycle(cycle_utc: datetime) -> str:
    return _facade().ecmwf_stream_for_cycle(cycle_utc)


def _parse_ecmwf_index(idx_text: str) -> list[dict[str, Any]]:
    return _facade()._parse_ecmwf_index(idx_text)


def _compute_ref_pi_bar(*args: Any, **kwargs: Any) -> Any:
    return _facade()._compute_ref_pi_bar(*args, **kwargs)


def _get_http_session() -> Any:
    return _facade()._get_http_session()


def _get_rect_bilinear_plan(*args: Any, **kwargs: Any) -> Any:
    return _facade()._get_rect_bilinear_plan(*args, **kwargs)


def build_north_america_static_geography(*args: Any, **kwargs: Any) -> Any:
    return _facade().build_north_america_static_geography(*args, **kwargs)


def extrapolate_isothermal_top(*args: Any, **kwargs: Any) -> Any:
    return _facade().extrapolate_isothermal_top(*args, **kwargs)


def build_ecmwf_ens_grib_url(
    cycle_utc: datetime,
    lead_hr: int,
    *,
    base_url: str = ECMWF_AWS_BASE,
    ext: str = "grib2",
    resolution: str = "0p25",
    subset: str | None = None,
) -> str:
    """Construct ECMWF IFS ENS (0p25 or 0p1) Open Data (enfo) GRIB2 or .index URL.

    All four 6-hourly cycles (00/06/12/18Z) use stream 'enfo' and product tag '-enfo-ef'
    (with '-pl'/'-sfc' subset suffix for 0p1 split files).
    """
    res = str(resolution).strip().lower()
    if res not in ("0p25", "0p1"):
        raise ValueError(f"Unsupported ECMWF ENS resolution: {resolution!r} (expected '0p25' or '0p1')")
    cyc = cycle_utc.astimezone(timezone.utc)
    ymd = cyc.strftime("%Y%m%d")
    hh = f"{cyc.hour:02d}"
    sub_tag = f"-{subset.strip().lower()}" if subset else ""
    return (
        f"{base_url.rstrip('/')}/{ymd}/{hh}z/ifs/{res}/enfo/"
        f"{ymd}{hh}0000-{int(lead_hr)}h-enfo-ef{sub_tag}.{ext}"
    )


def _ecmwf_ens_candidate_grib_urls(
    cycle_utc: datetime,
    lead_hr: int,
    *,
    resolution: str = "0p25",
    subset: str | None = None,
) -> list[str]:
    """Return ordered ECMWF IFS ENS GRIB2 URL candidates: GCS primary, AWS S3 & data.ecmwf.int mirrors."""
    return [
        build_ecmwf_ens_grib_url(
            cycle_utc, lead_hr, base_url=base, ext="grib2",
            resolution=resolution, subset=subset,
        )
        for base in (ECMWF_GCS_BASE, ECMWF_AWS_BASE, ECMWF_CDN_BASE)
    ]


def _fetch_ecmwf_ens_index_with_failover(
    cycle_utc: datetime,
    lead_hr: int,
    *,
    resolution: str = "0p25",
    subset: str | None = None,
    timeout: int = 30,
    retries: int = 4,
    backoff_base: float = 0.75,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Fetch ECMWF IFS ENS .index from GCS primary with automatic AWS S3 & data.ecmwf.int failover."""
    candidates = _ecmwf_ens_candidate_grib_urls(
        cycle_utc, lead_hr, resolution=resolution, subset=subset
    )
    errors: list[str] = []
    for idx_c, grib_url in enumerate(candidates):
        idx_url = grib_url[:-6] + ".index" if grib_url.endswith(".grib2") else (grib_url + ".index")
        try:
            raw = _facade()._http_fetch_bytes(
                idx_url, timeout=timeout, retries=retries, backoff_base=backoff_base
            )
            entries = _parse_ecmwf_index(raw.decode("utf-8", errors="replace"))
            if entries:
                return grib_url, candidates[idx_c + 1 :], entries
            errors.append(f"{idx_url}: empty index")
        except Exception as exc:
            errors.append(f"{idx_url}: {exc}")
    res_label = f"{resolution}" + (f"/{subset}" if subset else "")
    raise RuntimeError(
        f"Failed to fetch ECMWF IFS ENS ({res_label}) .index for {cycle_utc.isoformat()} f{lead_hr:03d}: "
        + "; ".join(errors)
    )


def select_ecmwf_ens_index_records(
    entries: Sequence[dict[str, Any]],
    *,
    n_members: int = 24,
    pressure_levels_hpa: Sequence[int] = ECMWF_PRESSURE_LEVELS_HPA,
    levtypes: Sequence[str] = ("pl", "sfc"),
) -> list[dict[str, Any]]:
    """Select perturbed ECMWF IFS ENS (type=='pf', member 1..n_members) pl & sfc index records.

    Selects 14 isobaric levels of (t, q, u, v, gh) — with per-(member, level) fallbacks z->gh
    and r->q if absent — plus 5 surface/near-surface fields (sp, 2t, 2d, 10u, 10v), yielding
    75 messages/member (1,800 messages/lead for n_members=24). Set `levtypes` to `("pl",)` or
    `("sfc",)` when selecting from split 0p1 `-pl`/`-sfc` index files.
    """
    n_mem = int(n_members)
    if n_mem < 1:
        raise ValueError(f"n_members must be >= 1, got {n_members}")
    allowed_lt = {str(lt).strip().lower() for lt in levtypes}
    wanted_lvls = {str(int(hpa)) for hpa in pressure_levels_hpa}
    wanted_pl = set(ECMWF_ENS_PL_VARS)
    wanted_sfc = set(ECMWF_ENS_SFC_VARS)

    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, str, str, str]] = set()
    q_seen: set[tuple[int, str]] = set()
    gh_seen: set[tuple[int, str]] = set()
    r_fallbacks: dict[tuple[int, str], dict[str, Any]] = {}
    z_fallbacks: dict[tuple[int, str], dict[str, Any]] = {}

    for rec in entries:
        if rec.get("type", "") != "pf":
            continue
        num_str = str(rec.get("number", "")).strip()
        if not num_str:
            continue
        try:
            mbr = int(num_str)
        except ValueError:
            continue
        if mbr < 1 or mbr > n_mem:
            continue

        lt = rec.get("levtype", "")
        if lt not in allowed_lt:
            continue
        param = rec.get("param", "")
        lvl = rec.get("levelist", "")

        if lt == "pl" and lvl in wanted_lvls:
            if param in wanted_pl:
                key = (mbr, lt, param, lvl)
                if key not in seen_keys:
                    selected.append(rec)
                    seen_keys.add(key)
                    if param == "q":
                        q_seen.add((mbr, lvl))
                    elif param == "gh":
                        gh_seen.add((mbr, lvl))
            elif param == "r":
                r_fallbacks.setdefault((mbr, lvl), rec)
            elif param == "z":
                z_fallbacks.setdefault((mbr, lvl), rec)
        elif lt == "sfc" and param in wanted_sfc:
            key = (mbr, lt, param, "")
            if key not in seen_keys:
                selected.append(rec)
                seen_keys.add(key)

    for (mbr, lvl), rec in r_fallbacks.items():
        if (mbr, lvl) not in q_seen:
            selected.append(rec)
    for (mbr, lvl), rec in z_fallbacks.items():
        if (mbr, lvl) not in gh_seen:
            selected.append(rec)

    selected.sort(key=lambda r: int(r["offset"]))
    return selected


def _group_ecmwf_records_into_spans(
    records: Sequence[dict[str, Any]],
    *,
    max_gap_bytes: int = 65536,
    max_span_bytes: int | None = 32 * 1024 * 1024,
) -> list[tuple[tuple[int, int], list[dict[str, Any]]]]:
    """Group sorted GRIB2 index records into gap-tolerant byte spans preserving exact member slices."""
    if not records:
        return []
    gap_lim = max(0, int(max_gap_bytes))
    ordered = sorted(records, key=lambda r: int(r["offset"]))
    groups: list[tuple[tuple[int, int], list[dict[str, Any]]]] = []
    cur_start = int(ordered[0]["offset"])
    cur_end = int(ordered[0]["end"])
    cur_recs = [ordered[0]]
    for rec in ordered[1:]:
        s = int(rec["offset"])
        e = int(rec["end"])
        cand_end = max(cur_end, e)
        can_merge = s <= cur_end + 1 + gap_lim
        if can_merge and max_span_bytes is not None and (cand_end - cur_start + 1) > int(max_span_bytes):
            can_merge = False
        if can_merge:
            cur_end = cand_end
            cur_recs.append(rec)
        else:
            groups.append(((cur_start, cur_end), cur_recs))
            cur_start = s
            cur_end = e
            cur_recs = [rec]
    groups.append(((cur_start, cur_end), cur_recs))
    return groups


def _crop_latlon_grid_to_bbox(
    lat_1d: np.ndarray,
    lon_1d: np.ndarray,
    vals_2d: np.ndarray,
    bbox: tuple[float, float, float, float] | None,
    bbox_pad_deg: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize longitudes to [-180, 180), sort ascending, and optionally crop to padded bbox."""
    lat_a = np.asarray(lat_1d, dtype=np.float64)
    lon_a = ((np.asarray(lon_1d, dtype=np.float64) + 180.0) % 360.0) - 180.0
    v2 = np.asarray(vals_2d, dtype=np.float64)

    lat_ord = np.argsort(lat_a)
    lon_ord = np.argsort(lon_a)
    lat_s = lat_a[lat_ord]
    lon_s = lon_a[lon_ord]

    if bbox is not None:
        lat_min, lon_min, lat_max, lon_max = [float(x) for x in bbox]
        pad = float(bbox_pad_deg)
        j_mask = (lat_s >= lat_min - pad) & (lat_s <= lat_max + pad)
        if not np.any(j_mask):
            j_mask = np.ones(lat_s.size, dtype=bool)
        if lon_min - pad < -180.0 or lon_max + pad > 180.0:
            i_mask = np.ones(lon_s.size, dtype=bool)
        else:
            i_mask = (lon_s >= lon_min - pad) & (lon_s <= lon_max + pad)
            if not np.any(i_mask):
                i_mask = np.ones(lon_s.size, dtype=bool)
        lat_ord = lat_ord[j_mask]
        lon_ord = lon_ord[i_mask]
        lat_s = lat_s[j_mask]
        lon_s = lon_s[i_mask]

    return lat_s, lon_s, v2[np.ix_(lat_ord, lon_ord)]


def _decode_ecmwf_ens_grib_message(
    msg_bytes: bytes,
    *,
    bbox: tuple[float, float, float, float] | None = None,
    bbox_pad_deg: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode a single GRIB2 message in memory via eccodes.codes_new_from_message and crop to bbox."""
    try:
        import eccodes as _eccodes  # type: ignore
    except ImportError:
        _eccodes = None

    if _eccodes is not None:
        gid = _eccodes.codes_new_from_message(msg_bytes)
        try:
            ni = int(_eccodes.codes_get(gid, "Ni"))
            nj = int(_eccodes.codes_get(gid, "Nj"))
            try:
                lat_1d = np.asarray(_eccodes.codes_get_array(gid, "distinctLatitudes"), dtype=np.float64)
                lon_1d = np.asarray(_eccodes.codes_get_array(gid, "distinctLongitudes"), dtype=np.float64)
                # Ensure distinctLatitudes/Longitudes match row/column scan order of codes_get_values
                lat_first = float(_eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                lat_last = float(_eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
                if lat_1d.size == nj and ((lat_first > lat_last) != (lat_1d[0] > lat_1d[-1])):
                    lat_1d = lat_1d[::-1]
                lon_first = float(_eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                di = float(_eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))
                i_neg = int(_eccodes.codes_get(gid, "iScansNegatively"))
                lon_1d = lon_first + (-di if i_neg else di) * np.arange(ni, dtype=np.float64)
            except Exception:
                lat_first = float(_eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                lat_last = float(_eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
                lon_first = float(_eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                di = float(_eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))
                i_neg = int(_eccodes.codes_get(gid, "iScansNegatively"))
                lat_1d = np.linspace(lat_first, lat_last, nj, dtype=np.float64)
                lon_1d = lon_first + (-di if i_neg else di) * np.arange(ni, dtype=np.float64)

            vals = np.asarray(_eccodes.codes_get_values(gid), dtype=np.float64).reshape(nj, ni)
            miss_v: float | None = None
            try:
                if int(_eccodes.codes_get(gid, "bitmapPresent")) != 0:
                    miss_v = float(_eccodes.codes_get(gid, "missingValue"))
            except Exception:
                pass
        finally:
            _eccodes.codes_release(gid)
        lat_sub, lon_sub, vals_sub = _crop_latlon_grid_to_bbox(
            lat_1d, lon_1d, vals, bbox, bbox_pad_deg=bbox_pad_deg
        )
        if miss_v is not None:
            vals_sub = np.where(vals_sub == miss_v, np.nan, vals_sub)
        return lat_sub, lon_sub, vals_sub

    try:
        import pygrib as _pygrib  # type: ignore
    except ImportError:
        _pygrib = None

    if _pygrib is not None:
        grb = _pygrib.fromstring(msg_bytes)
        vals = np.asarray(grb.values, dtype=np.float64)
        lats, lons = grb.latlons()
        lat_1d = np.asarray(lats[:, 0], dtype=np.float64)
        lon_1d = np.asarray(lons[0, :], dtype=np.float64)
        if np.ma.isMaskedArray(grb.values):
            vals = np.ma.filled(grb.values, np.nan).astype(np.float64)
        return _crop_latlon_grid_to_bbox(lat_1d, lon_1d, vals, bbox, bbox_pad_deg=bbox_pad_deg)

    raise RuntimeError(
        "eccodes (recommended: pip install eccodes eccodeslib) or pygrib is required to decode "
        "ECMWF IFS ENS GRIB2 messages in memory."
    )


def _regrid_rect_2d_pure_numpy(
    src_lat_1d: np.ndarray,
    src_lon_1d: np.ndarray,
    vals_2d: np.ndarray,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
) -> np.ndarray:
    """Fast pure-NumPy rectilinear bilinear regrid with NaN-safe normalized corner weights."""
    lat_ord, lon_ord, j0, j1, wy, i0, i1, wx = _get_rect_bilinear_plan(
        src_lat_1d, src_lon_1d, dst_lat, dst_lon
    )
    v2 = np.asarray(vals_2d, dtype=np.float64)[lat_ord, :][:, lon_ord]
    c00 = v2[j0, i0]
    c01 = v2[j0, i1]
    c10 = v2[j1, i0]
    c11 = v2[j1, i1]
    if np.all(np.isfinite(c00)) and np.all(np.isfinite(c01)) and np.all(np.isfinite(c10)) and np.all(np.isfinite(c11)):
        return (
            (1.0 - wy) * ((1.0 - wx) * c00 + wx * c01)
            + wy * ((1.0 - wx) * c10 + wx * c11)
        )
    w00 = np.where(np.isfinite(c00), (1.0 - wy) * (1.0 - wx), 0.0)
    w01 = np.where(np.isfinite(c01), (1.0 - wy) * wx, 0.0)
    w10 = np.where(np.isfinite(c10), wy * (1.0 - wx), 0.0)
    w11 = np.where(np.isfinite(c11), wy * wx, 0.0)
    wsum = w00 + w01 + w10 + w11
    num = (
        w00 * np.where(np.isfinite(c00), c00, 0.0)
        + w01 * np.where(np.isfinite(c01), c01, 0.0)
        + w10 * np.where(np.isfinite(c10), c10, 0.0)
        + w11 * np.where(np.isfinite(c11), c11, 0.0)
    )
    fin = np.isfinite(v2)
    fallback = float(np.nanmedian(v2)) if np.any(fin) else 0.0
    return np.where(wsum > 1.0e-12, num / np.maximum(wsum, 1.0e-12), fallback)


def compute_coarse_dual_res_grid(
    preset: GridPreset,
    dual_res_stride: int = 10,
    *,
    h_topo_fine: np.ndarray | None = None,
    h_topo_c: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute coarse DualRes-EnVar LCC grid and SLEVE z_s_c(k, jc, ic) matching C++ DualResEnVarOp."""
    from grid import LambertConformalProjection

    stride_syn = 4 if (int(preset.ny) * int(preset.nx) > 1_000_000) else 1
    ny_s = (int(preset.ny) + stride_syn - 1) // stride_syn
    nx_s = (int(preset.nx) + stride_syn - 1) // stride_syn
    c_stride = max(2, int(dual_res_stride))
    nx_c = min(nx_s, max(2, (int(preset.nx) + c_stride - 1) // c_stride))
    ny_c = min(ny_s, max(2, (int(preset.ny) + c_stride - 1) // c_stride))
    nz = int(preset.nz)

    proj = LambertConformalProjection(
        preset.ref_lat, preset.ref_lon, preset.truelat1, preset.truelat2
    )
    dx_c = (float(preset.nx) * float(preset.dx)) / float(nx_c)
    dy_c = (float(preset.ny) * float(preset.dy)) / float(ny_c)
    xc = (np.arange(nx_c, dtype=np.float64) + 0.5 - 0.5 * nx_c) * dx_c
    yc = (np.arange(ny_c, dtype=np.float64) + 0.5 - 0.5 * ny_c) * dy_c
    xx, yy = np.meshgrid(xc, yc)
    lat_c, lon_c = proj.xy_to_latlon(xx, yy)

    # Vertical stretched zeta_w / zeta_s from GridPreset (identical to build_grid_coords without fine 2D alloc)
    eta_w = np.arange(nz + 1, dtype=np.float64) / float(nz)
    stretch = max(1.0, float(preset.dz_stretch))
    if stretch > 1.01 and nz > 1:
        eta1 = 1.0 / float(nz)
        dz_unif = float(preset.z_top) * eta1
        dz_pow = float(preset.z_top) * (eta1 ** stretch)
        dz_floor = (
            max(18.0, min(25.0, 0.0375 * dz_unif))
            if preset.z_top >= 12000.0
            else min(25.0, 0.0375 * dz_unif)
        )
        dz_floor = min(dz_floor, dz_unif)
        blend_a = 1.0
        if dz_pow < dz_floor and dz_unif > dz_pow + 1.0e-12:
            blend_a = max(0.0, min(1.0, (dz_unif - dz_floor) / (dz_unif - dz_pow)))
        zeta_w = float(preset.z_top) * ((1.0 - blend_a) * eta_w + blend_a * (eta_w ** stretch))
    else:
        zeta_w = float(preset.z_top) * (eta_w ** stretch)
    zeta_s = 0.5 * (zeta_w[:-1] + zeta_w[1:])

    if h_topo_c is not None:
        ht_c = np.asarray(h_topo_c, dtype=np.float64)
        if ht_c.shape != (ny_c, nx_c):
            raise ValueError(f"h_topo_c shape {ht_c.shape} != expected {(ny_c, nx_c)}")
    elif h_topo_fine is not None:
        ht_f = np.asarray(h_topo_fine, dtype=np.float64)
        ny_f, nx_f = ht_f.shape
        if ny_f % ny_c == 0 and nx_f % nx_c == 0:
            ht_c = ht_f.reshape(ny_c, ny_f // ny_c, nx_c, nx_f // nx_c).mean(axis=(1, 3))
        else:
            jf = np.clip(np.floor((np.arange(ny_c) + 0.5) * (ny_f / float(ny_c))).astype(int), 0, ny_f - 1)
            if_ = np.clip(np.floor((np.arange(nx_c) + 0.5) * (nx_f / float(nx_c))).astype(int), 0, nx_f - 1)
            ht_c = ht_f[np.ix_(jf, if_)]
    else:
        ht_c = build_north_america_static_geography(lat_c, lon_c)["h_topo"].astype(np.float64)

    z_s_c = build_sleve_z_s(zeta_w, ht_c, float(preset.z_top))
    return {
        "nx_c": int(nx_c),
        "ny_c": int(ny_c),
        "nz": int(nz),
        "dual_res_stride": int(c_stride),
        "lat_c": lat_c,
        "lon_c": lon_c,
        "h_topo_c": ht_c,
        "zeta_w": zeta_w,
        "zeta_s": zeta_s,
        "z_s_c": z_s_c,
        "bbox": (
            float(np.min(lat_c)),
            float(np.min(lon_c)),
            float(np.max(lat_c)),
            float(np.max(lon_c)),
        ),
    }


def regrid_ecmwf_ens_member_vertical(
    *,
    p_hpa: Sequence[float] | np.ndarray,
    t_pl: np.ndarray,
    u_pl: np.ndarray,
    v_pl: np.ndarray,
    gh_pl: np.ndarray,
    q_pl: np.ndarray | None = None,
    r_pl: np.ndarray | None = None,
    sp: np.ndarray,
    t2m: np.ndarray,
    d2m: np.ndarray,
    u10m: np.ndarray,
    v10m: np.ndarray,
    h_topo_c: np.ndarray,
    z_s_c: np.ndarray,
) -> dict[str, np.ndarray]:
    """Vertically interpolate one ECMWF IFS ENS member onto coarse SLEVE z_s_c(k, jc, ic).

    Implements terrain-following PBL anchoring and subterranean masking:
      1. Computes 2 m mixing ratio q_2m from (d2m, sp) via Bolton e_s(2d) and
         theta_2m = 2t * (p0 / sp)^(Rd/cp).
      2. Masks subterranean pressure levels where p_lvl > sp - 1500 Pa OR
         gh(p_lvl) <= h_topo_c + 30 m.
      3. Prepends terrain-following anchors at z_0 = h_topo_c + 2 m (theta_2m, q_2m, ln(sp))
         and z_0u = h_topo_c + 10 m (10u, 10v), linearly interpolates in z onto z_s_c(k, jc, ic),
         reuses extrapolate_isothermal_top above the top pressure level, and converts
         theta * pi -> sensible temperature T [K].
    """
    p_arr = np.asarray(p_hpa, dtype=np.float64) * 100.0
    order = np.argsort(-p_arr)  # Descending pressure: 1000 hPa -> 10 hPa
    p_pa = p_arr[order]
    nlev = int(p_pa.size)
    if nlev < 2:
        raise ValueError(f"Expected >= 2 pressure levels, got {nlev}")

    t_in = np.asarray(t_pl, dtype=np.float64)[order]
    u_in = np.asarray(u_pl, dtype=np.float64)[order]
    v_in = np.asarray(v_pl, dtype=np.float64)[order]
    gh_in = np.asarray(gh_pl, dtype=np.float64)[order]
    nz, ny_c, nx_c = np.asarray(z_s_c).shape
    if t_in.shape != (nlev, ny_c, nx_c):
        raise ValueError(f"t_pl shape {t_in.shape} != expected {(nlev, ny_c, nx_c)}")

    if q_pl is not None:
        q_sp = np.clip(np.asarray(q_pl, dtype=np.float64)[order], 0.0, 0.04)
        qv_in = q_sp / np.maximum(1.0 - q_sp, 1.0e-6)
    elif r_pl is not None:
        rh = np.clip(np.asarray(r_pl, dtype=np.float64)[order], 0.0, 100.0) * 0.01
        tc = t_in - 273.15
        es = 611.2 * np.exp(17.67 * tc / np.maximum(30.0, tc + 243.5))
        e_v = np.minimum(0.5 * p_pa[:, None, None], rh * es)
        qv_in = np.clip(0.62197 * e_v / np.maximum(100.0, p_pa[:, None, None] - e_v), 0.0, 0.04)
    else:
        raise ValueError("Either q_pl or r_pl must be provided")

    sp_2d = np.clip(np.asarray(sp, dtype=np.float64), 30000.0, 110000.0)
    t2_2d = np.clip(np.asarray(t2m, dtype=np.float64), 160.0, 350.0)
    d2_2d = np.clip(np.asarray(d2m, dtype=np.float64), 150.0, 340.0)
    u10_2d = np.asarray(u10m, dtype=np.float64)
    v10_2d = np.asarray(v10m, dtype=np.float64)
    ht_2d = np.asarray(h_topo_c, dtype=np.float64)
    z_tgt = np.asarray(z_s_c, dtype=np.float64)

    rd_cp = 287.05 / 1004.5
    # 1) 2m surface mixing ratio via Bolton e_s(2d) and surface potential temperature theta_2m
    td_c = np.clip(d2_2d - 273.15, -80.0, 45.0)
    e_2m = 611.2 * np.exp(17.67 * td_c / np.maximum(30.0, td_c + 243.5))
    e_2m = np.minimum(0.5 * sp_2d, e_2m)
    q_2m = np.clip(0.62197 * e_2m / np.maximum(100.0, sp_2d - e_2m), 0.0, 0.04)
    theta_2m = t2_2d * ((100000.0 / sp_2d) ** rd_cp)
    ln_sp = np.log(sp_2d)

    pi_iso = (p_pa[:, None, None] / 100000.0) ** rd_cp
    theta_pl = t_in / pi_iso
    ln_p_pl = np.broadcast_to(np.log(p_pa)[:, None, None], (nlev, ny_c, nx_c))

    # 2) Mask subterranean isobaric levels: p_lvl > sp - 1500 Pa OR gh <= h_topo_c + 30 m
    subterranean = (p_pa[:, None, None] > (sp_2d[None, :, :] - 1500.0)) | (
        gh_in <= (ht_2d[None, :, :] + 30.0)
    )
    # Always retain the highest level (e.g. 10 hPa) as valid so top extrapolation is well-defined
    subterranean[-1] = False

    # 3) Build (nlev + 1) anchored columns: slot 0 = terrain-following anchor;
    #    any subterranean isobaric slot below the first valid level adopts the anchor so
    #    linear bracket search seamlessly interpolates between the anchor and first valid level.
    z_0 = ht_2d + 2.0
    z_0u = ht_2d + 10.0
    nc_tot = ny_c * nx_c
    n_nodes = nlev + 1

    sub_f = subterranean.reshape(nlev, nc_tot)
    z0_f = z_0.reshape(nc_tot)
    z0u_f = z_0u.reshape(nc_tot)
    th0_f = theta_2m.reshape(nc_tot)
    q0_f = q_2m.reshape(nc_tot)
    lnp0_f = ln_sp.reshape(nc_tot)
    u0_f = u10_2d.reshape(nc_tot)
    v0_f = v10_2d.reshape(nc_tot)

    gh_f = gh_in.reshape(nlev, nc_tot)
    th_f = theta_pl.reshape(nlev, nc_tot)
    qv_f = qv_in.reshape(nlev, nc_tot)
    lnp_f = ln_p_pl.reshape(nlev, nc_tot)
    u_f = u_in.reshape(nlev, nc_tot)
    v_f = v_in.reshape(nlev, nc_tot)

    z_th_nodes = np.empty((n_nodes, nc_tot), dtype=np.float64)
    th_nodes = np.empty((n_nodes, nc_tot), dtype=np.float64)
    qv_nodes = np.empty((n_nodes, nc_tot), dtype=np.float64)
    lnp_nodes = np.empty((n_nodes, nc_tot), dtype=np.float64)

    z_uv_nodes = np.empty((n_nodes, nc_tot), dtype=np.float64)
    u_nodes = np.empty((n_nodes, nc_tot), dtype=np.float64)
    v_nodes = np.empty((n_nodes, nc_tot), dtype=np.float64)

    z_th_nodes[0] = z0_f
    th_nodes[0] = th0_f
    qv_nodes[0] = q0_f
    lnp_nodes[0] = lnp0_f

    z_uv_nodes[0] = z0u_f
    u_nodes[0] = u0_f
    v_nodes[0] = v0_f

    # If a level is subterranean before any valid level has appeared, fill with anchor;
    # if a sporadic inversion occurs above a valid level, carry forward the last valid node.
    seen_valid = np.zeros(nc_tot, dtype=bool)
    for l in range(nlev):
        is_sub = sub_f[l]
        use_prev = is_sub & seen_valid
        use_anc = is_sub & (~seen_valid)
        z_th_nodes[l + 1] = np.where(use_anc, z0_f, np.where(use_prev, z_th_nodes[l], gh_f[l]))
        th_nodes[l + 1] = np.where(use_anc, th0_f, np.where(use_prev, th_nodes[l], th_f[l]))
        qv_nodes[l + 1] = np.where(use_anc, q0_f, np.where(use_prev, qv_nodes[l], qv_f[l]))
        lnp_nodes[l + 1] = np.where(use_anc, lnp0_f, np.where(use_prev, lnp_nodes[l], lnp_f[l]))

        z_uv_nodes[l + 1] = np.where(use_anc, z0u_f, np.where(use_prev, z_uv_nodes[l], gh_f[l]))
        u_nodes[l + 1] = np.where(use_anc, u0_f, np.where(use_prev, u_nodes[l], u_f[l]))
        v_nodes[l + 1] = np.where(use_anc, v0_f, np.where(use_prev, v_nodes[l], v_f[l]))
        seen_valid |= ~is_sub

    z_th_mono = np.maximum.accumulate(z_th_nodes, axis=0)
    z_uv_mono = np.maximum.accumulate(z_uv_nodes, axis=0)
    col_idx = np.arange(nc_tot)
    ln_p_top = float(np.log(p_pa[-1]))

    T_out = np.empty((nz, ny_c, nx_c), dtype=np.float32)
    qv_out = np.empty((nz, ny_c, nx_c), dtype=np.float32)
    u_out = np.empty((nz, ny_c, nx_c), dtype=np.float32)
    v_out = np.empty((nz, ny_c, nx_c), dtype=np.float32)

    z_t_f = z_tgt.reshape(nz, nc_tot)
    for k in range(nz):
        zk = z_t_f[k]

        # Thermo / moisture / pressure bracket (anchored at z_0 = h_topo_c + 2 m)
        hi_t = np.clip(np.sum(z_th_mono <= zk[None, :], axis=0), 1, n_nodes - 1)
        lo_t = hi_t - 1
        zlo_t = z_th_mono[lo_t, col_idx]
        zhi_t = z_th_mono[hi_t, col_idx]
        wt = np.clip((zk - zlo_t) / np.maximum(1.0e-6, zhi_t - zlo_t), 0.0, 1.0)
        wt1 = 1.0 - wt

        th_k = wt1 * th_nodes[lo_t, col_idx] + wt * th_nodes[hi_t, col_idx]
        qv_k = np.maximum(0.0, wt1 * qv_nodes[lo_t, col_idx] + wt * qv_nodes[hi_t, col_idx])
        lnp_k = wt1 * lnp_nodes[lo_t, col_idx] + wt * lnp_nodes[hi_t, col_idx]

        # Exact hydrostatic isothermal extrapolation above highest pressure level (10 hPa)
        th_k, lnp_k = extrapolate_isothermal_top(
            zk, z_th_mono[-1], ln_p_top, th_nodes[-1], qv_nodes[-1], th_k, lnp_k
        )
        pi_k = (np.exp(lnp_k) / 100000.0) ** rd_cp
        T_k = th_k * pi_k

        T_out[k] = T_k.reshape(ny_c, nx_c).astype(np.float32)
        qv_out[k] = qv_k.reshape(ny_c, nx_c).astype(np.float32)

        # Wind bracket (anchored at z_0u = h_topo_c + 10 m)
        hi_u = np.clip(np.sum(z_uv_mono <= zk[None, :], axis=0), 1, n_nodes - 1)
        lo_u = hi_u - 1
        zlo_u = z_uv_mono[lo_u, col_idx]
        zhi_u = z_uv_mono[hi_u, col_idx]
        wu = np.clip((zk - zlo_u) / np.maximum(1.0e-6, zhi_u - zlo_u), 0.0, 1.0)
        wu1 = 1.0 - wu

        u_out[k] = (wu1 * u_nodes[lo_u, col_idx] + wu * u_nodes[hi_u, col_idx]).reshape(ny_c, nx_c).astype(np.float32)
        v_out[k] = (wu1 * v_nodes[lo_u, col_idx] + wu * v_nodes[hi_u, col_idx]).reshape(ny_c, nx_c).astype(np.float32)

    return {
        "T": T_out,
        "qv": qv_out,
        "u": u_out,
        "v": v_out,
        "psfc": sp_2d.astype(np.float32),
    }


def _load_system_libnetcdf() -> Any:
    """Load system libnetcdf shared library via ctypes for zero-dependency NetCDF-4 I/O."""
    import ctypes
    import ctypes.util

    candidates = [
        "/opt/homebrew/opt/netcdf/lib/libnetcdf.dylib",
        "/usr/local/opt/netcdf/lib/libnetcdf.dylib",
        "/usr/lib/x86_64-linux-gnu/libnetcdf.so",
        "/usr/lib/aarch64-linux-gnu/libnetcdf.so",
        ctypes.util.find_library("netcdf"),
    ]
    for path in candidates:
        if not path:
            continue
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    return None


def _write_coarse_ens_nc4_ctypes(
    tmp_path: Path,
    *,
    T_arr: np.ndarray,
    qv_arr: np.ndarray,
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    psfc_arr: np.ndarray,
    time_s_arr: np.ndarray,
    attrs: dict[str, Any],
    squeeze_single_time: bool = False,
) -> None:
    """Write NetCDF-4 coarse ensemble file via system libnetcdf when netCDF4 wheel is absent."""
    import ctypes

    libnc = _load_system_libnetcdf()
    if libnc is None:
        raise RuntimeError(
            "Neither netCDF4 Python package nor system libnetcdf shared library is available "
            "to write NetCDF-4 files."
        )

    NC_INT = 4
    NC_FLOAT = 5
    NC_DOUBLE = 6
    NC_CLOBBER = 0x0000
    NC_NETCDF4 = 0x1000
    NC_GLOBAL = -1

    nt, ne, nz, ny_c, nx_c = T_arr.shape
    ncid = ctypes.c_int(-1)
    rc = libnc.nc_create(
        str(tmp_path).encode("utf-8"),
        ctypes.c_int(NC_NETCDF4 | NC_CLOBBER),
        ctypes.byref(ncid),
    )
    if rc != 0:
        raise RuntimeError(f"libnetcdf nc_create failed for {tmp_path} (rc={rc})")

    try:
        dim_ids: dict[str, int] = {}

        def _def_dim(name: str, size: int) -> int:
            did = ctypes.c_int(-1)
            r = libnc.nc_def_dim(ncid, name.encode("utf-8"), ctypes.c_size_t(int(size)), ctypes.byref(did))
            if r != 0:
                raise RuntimeError(f"nc_def_dim({name}) failed (rc={r})")
            dim_ids[name] = did.value
            return did.value

        _def_dim("time", nt)
        _def_dim("ens", ne)
        _def_dim("z", nz)
        _def_dim("y", ny_c)
        _def_dim("x", nx_c)

        def _def_var(name: str, dtype_code: int, dnames: tuple[str, ...], deflate: bool = True) -> int:
            darr = (ctypes.c_int * len(dnames))(*[dim_ids[d] for d in dnames])
            vid = ctypes.c_int(-1)
            r = libnc.nc_def_var(
                ncid, name.encode("utf-8"), ctypes.c_int(dtype_code), ctypes.c_int(len(dnames)), darr, ctypes.byref(vid)
            )
            if r != 0:
                raise RuntimeError(f"nc_def_var({name}) failed (rc={r})")
            if deflate:
                libnc.nc_def_var_deflate(ncid, vid, ctypes.c_int(1), ctypes.c_int(1), ctypes.c_int(1))
            return vid.value

        def _put_att(varid: int, name: str, val: Any) -> None:
            nb = name.encode("utf-8")
            if isinstance(val, str):
                eb = val.encode("utf-8")
                r = libnc.nc_put_att_text(ncid, ctypes.c_int(varid), nb, ctypes.c_size_t(len(eb)), eb)
            elif isinstance(val, (int, np.integer)):
                iv = ctypes.c_int(int(val))
                r = libnc.nc_put_att_int(
                    ncid, ctypes.c_int(varid), nb, ctypes.c_int(NC_INT), ctypes.c_size_t(1), ctypes.byref(iv)
                )
            else:
                dv = ctypes.c_double(float(val))
                r = libnc.nc_put_att_double(
                    ncid, ctypes.c_int(varid), nb, ctypes.c_int(NC_DOUBLE), ctypes.c_size_t(1), ctypes.byref(dv)
                )
            if r != 0:
                raise RuntimeError(f"nc_put_att({name}) failed (rc={r})")

        dims_3d = ("ens", "z", "y", "x") if (squeeze_single_time and nt == 1) else ("time", "ens", "z", "y", "x")
        dims_2d = ("ens", "y", "x") if (squeeze_single_time and nt == 1) else ("time", "ens", "y", "x")

        v_T = _def_var("T", NC_FLOAT, dims_3d, deflate=True)
        v_qv = _def_var("qv", NC_FLOAT, dims_3d, deflate=True)
        v_u = _def_var("u", NC_FLOAT, dims_3d, deflate=True)
        v_v = _def_var("v", NC_FLOAT, dims_3d, deflate=True)
        v_ps = _def_var("psfc", NC_FLOAT, dims_2d, deflate=True)
        v_ts = _def_var("time_s", NC_DOUBLE, ("time",), deflate=False)

        _put_att(v_T, "units", "K")
        _put_att(v_qv, "units", "kg kg-1")
        _put_att(v_u, "units", "m s-1")
        _put_att(v_v, "units", "m s-1")
        _put_att(v_ps, "units", "Pa")
        _put_att(v_ts, "units", "s")
        for ak, av in attrs.items():
            _put_att(NC_GLOBAL, ak, av)

        r = libnc.nc_enddef(ncid)
        if r != 0:
            raise RuntimeError(f"nc_enddef failed (rc={r})")

        def _put_f32(vid: int, arr: np.ndarray) -> None:
            buf = np.ascontiguousarray(arr, dtype=np.float32)
            r2 = libnc.nc_put_var_float(ncid, ctypes.c_int(vid), buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            if r2 != 0:
                raise RuntimeError(f"nc_put_var_float(vid={vid}) failed (rc={r2})")

        def _put_f64(vid: int, arr: np.ndarray) -> None:
            buf = np.ascontiguousarray(arr, dtype=np.float64)
            r2 = libnc.nc_put_var_double(ncid, ctypes.c_int(vid), buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            if r2 != 0:
                raise RuntimeError(f"nc_put_var_double(vid={vid}) failed (rc={r2})")

        if squeeze_single_time and nt == 1:
            _put_f32(v_T, T_arr[0])
            _put_f32(v_qv, qv_arr[0])
            _put_f32(v_u, u_arr[0])
            _put_f32(v_v, v_arr[0])
            _put_f32(v_ps, psfc_arr[0])
        else:
            _put_f32(v_T, T_arr)
            _put_f32(v_qv, qv_arr)
            _put_f32(v_u, u_arr)
            _put_f32(v_v, v_arr)
            _put_f32(v_ps, psfc_arr)
        _put_f64(v_ts, time_s_arr)
    finally:
        libnc.nc_close(ncid)


def write_coarse_ensemble_netcdf(
    dst_path: str | Path,
    *,
    T: np.ndarray,
    qv: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    psfc: np.ndarray,
    time_s: Sequence[float] | np.ndarray,
    dual_res_stride: int = 10,
    cycle_utc: datetime | str | None = None,
    domain: str = "",
    source: str = "ECMWF_IFS_ENS_0p25",
    squeeze_single_time: bool = False,
    dataset_cls: Any = None,
) -> Path:
    """Validate and atomically write a DualRes-EnVar coarse ensemble NetCDF-4 file.

    Schema:
      dims = (time, ens, z, y, x)  [optional 4D (ens, z, y, x) when squeeze_single_time and time==1]
      vars = T [K], qv [kg/kg], u [m/s], v [m/s], psfc [Pa], time_s [s]
      global attrs = dual_res_stride, temp_var="T", wind_frame="earth", source, n_ens, ...
    Writes to `<name>.tmp.<pid>` and atomically replaces `dst_path`.
    """
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    T_arr = np.asarray(T, dtype=np.float32)
    qv_arr = np.asarray(qv, dtype=np.float32)
    u_arr = np.asarray(u, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32)
    ps_arr = np.asarray(psfc, dtype=np.float32)
    ts_arr = np.atleast_1d(np.asarray(time_s, dtype=np.float64))

    if T_arr.ndim == 4:
        T_arr = T_arr[None, ...]
        qv_arr = qv_arr[None, ...]
        u_arr = u_arr[None, ...]
        v_arr = v_arr[None, ...]
    if ps_arr.ndim == 3:
        ps_arr = ps_arr[None, ...]

    if T_arr.ndim != 5:
        raise ValueError(f"Expected 5D (time, ens, z, y, x) arrays, got T.shape={T_arr.shape}")
    nt, ne, nz, ny_c, nx_c = T_arr.shape
    for name, arr in (("qv", qv_arr), ("u", u_arr), ("v", v_arr)):
        if arr.shape != (nt, ne, nz, ny_c, nx_c):
            raise ValueError(f"{name}.shape={arr.shape} != T.shape={T_arr.shape}")
    if ps_arr.shape != (nt, ne, ny_c, nx_c):
        raise ValueError(f"psfc.shape={ps_arr.shape} != expected {(nt, ne, ny_c, nx_c)}")
    if ts_arr.shape != (nt,):
        raise ValueError(f"time_s.shape={ts_arr.shape} != expected {(nt,)}")

    # Strict finite & physical validation before touching disk
    for name, arr in (("T", T_arr), ("qv", qv_arr), ("u", u_arr), ("v", v_arr), ("psfc", ps_arr), ("time_s", ts_arr)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values detected in coarse ensemble variable '{name}'")
    if float(np.min(T_arr)) < 100.0 or float(np.max(T_arr)) > 400.0:
        raise ValueError(f"Unphysical T range [{float(np.min(T_arr)):.2f}, {float(np.max(T_arr)):.2f}] K")
    if float(np.min(qv_arr)) < 0.0:
        raise ValueError(f"Negative mixing ratio detected in qv: min={float(np.min(qv_arr)):.3e}")
    if float(np.min(ps_arr)) < 10000.0 or float(np.max(ps_arr)) > 120000.0:
        raise ValueError(f"Unphysical psfc range [{float(np.min(ps_arr)):.1f}, {float(np.max(ps_arr)):.1f}] Pa")

    cycle_str = ""
    if isinstance(cycle_utc, datetime):
        cycle_str = cycle_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elif cycle_utc is not None:
        cycle_str = str(cycle_utc)

    global_attrs: dict[str, Any] = {
        "dual_res_stride": int(dual_res_stride),
        "temp_var": "T",
        "wind_frame": "earth",
        "source": str(source),
        "n_ens": int(ne),
    }
    if cycle_str:
        global_attrs["cycle_utc"] = cycle_str
    if domain:
        global_attrs["domain"] = str(domain)

    tmp_path = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        ds_opener = dataset_cls
        if ds_opener is None:
            try:
                from netCDF4 import Dataset as _NC4Dataset  # type: ignore
                ds_opener = _NC4Dataset
            except ImportError:
                ds_opener = None

        if ds_opener is not None:
            with ds_opener(str(tmp_path), "w", format="NETCDF4") as ds:
                ds.createDimension("time", nt)
                ds.createDimension("ens", ne)
                ds.createDimension("z", nz)
                ds.createDimension("y", ny_c)
                ds.createDimension("x", nx_c)

                dims_3d = ("ens", "z", "y", "x") if (squeeze_single_time and nt == 1) else ("time", "ens", "z", "y", "x")
                dims_2d = ("ens", "y", "x") if (squeeze_single_time and nt == 1) else ("time", "ens", "y", "x")

                def _create_var(vname: str, vdtype: str, vdims: tuple[str, ...], lsd: int | None) -> Any:
                    kw: dict[str, Any] = {"zlib": True, "complevel": 1}
                    if lsd is not None:
                        kw["least_significant_digit"] = int(lsd)
                    try:
                        return ds.createVariable(vname, vdtype, vdims, **kw)
                    except TypeError:
                        kw.pop("least_significant_digit", None)
                        try:
                            return ds.createVariable(vname, vdtype, vdims, **kw)
                        except TypeError:
                            return ds.createVariable(vname, vdtype, vdims)

                vT = _create_var("T", "f4", dims_3d, lsd=3)
                vQ = _create_var("qv", "f4", dims_3d, lsd=6)
                vU = _create_var("u", "f4", dims_3d, lsd=3)
                vV = _create_var("v", "f4", dims_3d, lsd=3)
                vP = _create_var("psfc", "f4", dims_2d, lsd=3)
                vTs = ds.createVariable("time_s", "f8", ("time",))

                vT.units = "K"
                vQ.units = "kg kg-1"
                vU.units = "m s-1"
                vV.units = "m s-1"
                vP.units = "Pa"
                vTs.units = "s"

                if squeeze_single_time and nt == 1:
                    vT[:] = T_arr[0]
                    vQ[:] = qv_arr[0]
                    vU[:] = u_arr[0]
                    vV[:] = v_arr[0]
                    vP[:] = ps_arr[0]
                else:
                    vT[:] = T_arr
                    vQ[:] = qv_arr
                    vU[:] = u_arr
                    vV[:] = v_arr
                    vP[:] = ps_arr
                vTs[:] = ts_arr

                for ak, av in global_attrs.items():
                    setattr(ds, ak, av)
        else:
            _write_coarse_ens_nc4_ctypes(
                tmp_path,
                T_arr=T_arr,
                qv_arr=qv_arr,
                u_arr=u_arr,
                v_arr=v_arr,
                psfc_arr=ps_arr,
                time_s_arr=ts_arr,
                attrs=global_attrs,
                squeeze_single_time=squeeze_single_time,
            )

        tmp_path.replace(dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dst


def fetch_and_build_ecmwf_ens_coarse_nc(
    cycle_utc: datetime,
    lead_hours: Sequence[int],
    dst_path: str | Path,
    *,
    preset: GridPreset | None = None,
    domain: str = "hrrr_hrdps_2km",
    dual_res_stride: int = 10,
    n_members: int = 24,
    ens_res: str = "0p25",
    h_topo_fine: np.ndarray | None = None,
    h_topo_c: np.ndarray | None = None,
    lat_c: np.ndarray | None = None,
    lon_c: np.ndarray | None = None,
    z_s_c: np.ndarray | None = None,
    time_s: Sequence[float] | None = None,
    base_lead_hr: int = 0,
    max_workers: int = 12,
    max_gap_bytes: int = 65536,
    max_span_bytes: int | None = 32 * 1024 * 1024,
    timeout: int = 60,
    retries: int = 4,
    backoff_base: float = 0.75,
    squeeze_single_time: bool = False,
    decode_msg_fn: Any = None,
    dataset_cls: Any = None,
) -> dict[str, Any]:
    """Fetch ECMWF IFS ENS (enfo/pf) via parallel HTTP Range requests and write coarse DualRes NetCDF-4.

    Supports `ens_res="0p25"` (default, fast ~0.83 GB/lead combined file) and `ens_res="0p1"`
    (0.1 deg split `-pl` + `-sfc` files with automatic fallback to `0p25` if 0p1 is unavailable).
    Downloads selected perturbed members (14 pressure levels of t, q, u, v, gh + 5 sfc vars
    sp, 2t, 2d, 10u, 10v) with AWS S3 primary and data.ecmwf.int failover, decodes in memory
    via eccodes.codes_new_from_message (no cfgrib hypercube collisions), crops immediately to
    domain bbox, regrids horizontally onto coarse DualRes LCC grid, vertically interpolates with
    subterranean masking + 2m/10m PBL anchoring onto coarse SLEVE z_s_c, and atomically writes NetCDF-4.
    """
    from grid import PRESETS

    res_req = str(ens_res).strip().lower()
    if res_req not in ("0p25", "0p1"):
        raise ValueError(f"Unsupported ens_res: {ens_res!r} (expected '0p25' or '0p1')")

    leads = [int(h) for h in lead_hours]
    if not leads:
        raise ValueError("lead_hours must contain at least one lead hour")
    n_mem = int(n_members)
    if n_mem < 1:
        raise ValueError(f"n_members must be >= 1, got {n_members}")

    cyc = cycle_utc.astimezone(timezone.utc)
    if lat_c is not None and lon_c is not None and h_topo_c is not None and z_s_c is not None:
        lat_grid = np.asarray(lat_c, dtype=np.float64)
        lon_grid = np.asarray(lon_c, dtype=np.float64)
        ht_grid = np.asarray(h_topo_c, dtype=np.float64)
        zs_grid = np.asarray(z_s_c, dtype=np.float64)
        nz, ny_c, nx_c = zs_grid.shape
        c_stride = int(dual_res_stride)
        bbox = (
            float(np.min(lat_grid)),
            float(np.min(lon_grid)),
            float(np.max(lat_grid)),
            float(np.max(lon_grid)),
        )
    else:
        grid_preset = preset if preset is not None else PRESETS[domain]
        cgrid = compute_coarse_dual_res_grid(
            grid_preset,
            dual_res_stride=dual_res_stride,
            h_topo_fine=h_topo_fine,
            h_topo_c=h_topo_c,
        )
        lat_grid = cgrid["lat_c"]
        lon_grid = cgrid["lon_c"]
        ht_grid = cgrid["h_topo_c"]
        zs_grid = cgrid["z_s_c"]
        nz, ny_c, nx_c = cgrid["nz"], cgrid["ny_c"], cgrid["nx_c"]
        c_stride = cgrid["dual_res_stride"]
        bbox = cgrid["bbox"]

    nt = len(leads)
    if time_s is not None:
        time_s_list = [float(x) for x in time_s]
        if len(time_s_list) != nt:
            raise ValueError(f"time_s length {len(time_s_list)} != lead_hours length {nt}")
    else:
        time_s_list = [float((lh - int(base_lead_hr)) * 3600.0) for lh in leads]

    p_levels = list(ECMWF_PRESSURE_LEVELS_HPA)
    lvl_to_idx = {str(hpa): idx for idx, hpa in enumerate(p_levels)}
    nlev = len(p_levels)
    decoder = decode_msg_fn if decode_msg_fn is not None else _decode_ecmwf_ens_grib_message

    T_all = np.empty((nt, n_mem, nz, ny_c, nx_c), dtype=np.float32)
    qv_all = np.empty((nt, n_mem, nz, ny_c, nx_c), dtype=np.float32)
    u_all = np.empty((nt, n_mem, nz, ny_c, nx_c), dtype=np.float32)
    v_all = np.empty((nt, n_mem, nz, ny_c, nx_c), dtype=np.float32)
    ps_all = np.empty((nt, n_mem, ny_c, nx_c), dtype=np.float32)

    sess = _get_http_session()
    used_res_per_lead: list[str] = []

    for t_idx, lh in enumerate(leads):
        # Each task item pairs ordered failover URLs for that file with one coalesced byte-range span
        span_tasks: list[tuple[list[str], tuple[int, int], list[dict[str, Any]]]] = []
        lead_res = res_req

        if res_req == "0p1":
            try:
                pl_url, pl_fb, pl_entries = _fetch_ecmwf_ens_index_with_failover(
                    cyc, lh, resolution="0p1", subset="pl",
                    timeout=min(30, timeout), retries=retries, backoff_base=backoff_base,
                )
                sfc_url, sfc_fb, sfc_entries = _fetch_ecmwf_ens_index_with_failover(
                    cyc, lh, resolution="0p1", subset="sfc",
                    timeout=min(30, timeout), retries=retries, backoff_base=backoff_base,
                )
                pl_sel = select_ecmwf_ens_index_records(
                    pl_entries, n_members=n_mem, pressure_levels_hpa=p_levels, levtypes=("pl",),
                )
                sfc_sel = select_ecmwf_ens_index_records(
                    sfc_entries, n_members=n_mem, pressure_levels_hpa=p_levels, levtypes=("sfc",),
                )
                if not pl_sel or not sfc_sel:
                    raise RuntimeError(
                        f"Incomplete ECMWF IFS ENS 0p1 .index records for {cyc.isoformat()} f{lh:03d} "
                        f"(pl={len(pl_sel)}, sfc={len(sfc_sel)})"
                    )
                pl_urls = [pl_url, *pl_fb]
                sfc_urls = [sfc_url, *sfc_fb]
                for sp, recs in _group_ecmwf_records_into_spans(
                    pl_sel, max_gap_bytes=max_gap_bytes, max_span_bytes=max_span_bytes
                ):
                    span_tasks.append((pl_urls, sp, recs))
                for sp, recs in _group_ecmwf_records_into_spans(
                    sfc_sel, max_gap_bytes=max_gap_bytes, max_span_bytes=max_span_bytes
                ):
                    span_tasks.append((sfc_urls, sp, recs))
                lead_res = "0p1"
            except Exception as exc:
                print(
                    f"[echo-prep] Note: ECMWF IFS ENS 0p1 unavailable for {cyc.strftime('%Y-%m-%dT%HZ')} "
                    f"f{lh:03d} ({exc}); falling back to 0p25",
                    flush=True,
                )
                lead_res = "0p25"

        if lead_res == "0p25":
            grib_url, fallback_urls, entries = _fetch_ecmwf_ens_index_with_failover(
                cyc, lh, resolution="0p25", subset=None,
                timeout=min(30, timeout), retries=retries, backoff_base=backoff_base,
            )
            selected = select_ecmwf_ens_index_records(
                entries, n_members=n_mem, pressure_levels_hpa=p_levels
            )
            if not selected:
                raise RuntimeError(
                    f"No matching ECMWF IFS ENS pf records found in .index for {cyc.isoformat()} f{lh:03d}"
                )
            urls_0p25 = [grib_url, *fallback_urls]
            for sp, recs in _group_ecmwf_records_into_spans(
                selected, max_gap_bytes=max_gap_bytes, max_span_bytes=max_span_bytes
            ):
                span_tasks.append((urls_0p25, sp, recs))

        used_res_per_lead.append(lead_res)

        # Per-lead coarse-grid staging buffers across all members (compact: ~50-550 MB)
        pl_t = np.full((n_mem, nlev, ny_c, nx_c), np.nan, dtype=np.float32)
        pl_u = np.full((n_mem, nlev, ny_c, nx_c), np.nan, dtype=np.float32)
        pl_v = np.full((n_mem, nlev, ny_c, nx_c), np.nan, dtype=np.float32)
        pl_gh = np.full((n_mem, nlev, ny_c, nx_c), np.nan, dtype=np.float32)
        pl_q = np.full((n_mem, nlev, ny_c, nx_c), np.nan, dtype=np.float32)
        pl_r = np.full((n_mem, nlev, ny_c, nx_c), np.nan, dtype=np.float32)
        has_q_any = np.zeros(n_mem, dtype=bool)

        sfc_sp = np.full((n_mem, ny_c, nx_c), np.nan, dtype=np.float32)
        sfc_2t = np.full((n_mem, ny_c, nx_c), np.nan, dtype=np.float32)
        sfc_2d = np.full((n_mem, ny_c, nx_c), np.nan, dtype=np.float32)
        sfc_10u = np.full((n_mem, ny_c, nx_c), np.nan, dtype=np.float32)
        sfc_10v = np.full((n_mem, ny_c, nx_c), np.nan, dtype=np.float32)

        def _fetch_and_decode_span(
            item: tuple[list[str], tuple[int, int], list[dict[str, Any]]]
        ) -> list[tuple[int, str, str, str, np.ndarray]]:
            urls_ordered, (b0, b1), recs_in_span = item
            expected_len = b1 - b0 + 1
            blob: bytes | None = None
            last_err: Exception | None = None
            for u_cand in urls_ordered:
                try:
                    got = _facade()._http_fetch_bytes(
                        u_cand,
                        byte_range=(b0, b1),
                        timeout=timeout,
                        retries=retries,
                        session=sess,
                        backoff_base=backoff_base,
                    )
                    if len(got) != expected_len:
                        raise RuntimeError(
                            f"Range length mismatch for {u_cand} bytes={b0}-{b1}: got {len(got)}, expected {expected_len}"
                        )
                    blob = got
                    break
                except Exception as exc:
                    last_err = exc
            if blob is None:
                assert last_err is not None
                raise last_err

            decoded_items: list[tuple[int, str, str, str, np.ndarray]] = []
            for rec in recs_in_span:
                rel0 = int(rec["offset"]) - b0
                msg_bytes = blob[rel0 : rel0 + int(rec["length"])]
                lat_sub, lon_sub, vals_sub = decoder(msg_bytes, bbox=bbox, bbox_pad_deg=1.0)
                regridded = _regrid_rect_2d_pure_numpy(
                    lat_sub, lon_sub, vals_sub, lat_grid, lon_grid
                ).astype(np.float32)
                decoded_items.append((
                    int(rec["number"]) - 1,
                    rec["levtype"],
                    rec["param"],
                    rec["levelist"],
                    regridded,
                ))
            return decoded_items

        workers = max(1, min(int(max_workers), len(span_tasks)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for batch in ex.map(_fetch_and_decode_span, span_tasks):
                for m_idx, lt, param, lvl, arr2d in batch:
                    if lt == "pl":
                        l_idx = lvl_to_idx.get(lvl)
                        if l_idx is None:
                            continue
                        if param == "t":
                            pl_t[m_idx, l_idx] = arr2d
                        elif param == "u":
                            pl_u[m_idx, l_idx] = arr2d
                        elif param == "v":
                            pl_v[m_idx, l_idx] = arr2d
                        elif param == "gh":
                            pl_gh[m_idx, l_idx] = arr2d
                        elif param == "z":
                            if not np.all(np.isfinite(pl_gh[m_idx, l_idx])):
                                pl_gh[m_idx, l_idx] = (arr2d / np.float32(9.80665)).astype(np.float32)
                        elif param == "q":
                            pl_q[m_idx, l_idx] = arr2d
                            has_q_any[m_idx] = True
                        elif param == "r":
                            pl_r[m_idx, l_idx] = arr2d
                    elif lt == "sfc":
                        if param == "sp":
                            sfc_sp[m_idx] = arr2d
                        elif param == "2t":
                            sfc_2t[m_idx] = arr2d
                        elif param == "2d":
                            sfc_2d[m_idx] = arr2d
                        elif param == "10u":
                            sfc_10u[m_idx] = arr2d
                        elif param == "10v":
                            sfc_10v[m_idx] = arr2d

        # Vertically interpolate each member onto coarse SLEVE z_s_c(k, jc, ic)
        for m_idx in range(n_mem):
            valid_lvls = [
                l_idx
                for l_idx in range(nlev)
                if (
                    np.all(np.isfinite(pl_t[m_idx, l_idx]))
                    and np.all(np.isfinite(pl_u[m_idx, l_idx]))
                    and np.all(np.isfinite(pl_v[m_idx, l_idx]))
                    and np.all(np.isfinite(pl_gh[m_idx, l_idx]))
                    and (
                        np.all(np.isfinite(pl_q[m_idx, l_idx]))
                        or np.all(np.isfinite(pl_r[m_idx, l_idx]))
                    )
                )
            ]
            if len(valid_lvls) < 2:
                raise RuntimeError(
                    f"ECMWF IFS ENS member {m_idx + 1} f{lh:03d} has only {len(valid_lvls)} complete pressure levels"
                )
            for sname, sarr in (
                ("sp", sfc_sp[m_idx]),
                ("2t", sfc_2t[m_idx]),
                ("2d", sfc_2d[m_idx]),
                ("10u", sfc_10u[m_idx]),
                ("10v", sfc_10v[m_idx]),
            ):
                if not np.all(np.isfinite(sarr)):
                    raise RuntimeError(
                        f"ECMWF IFS ENS member {m_idx + 1} f{lh:03d} missing surface field '{sname}'"
                    )

            use_q = all(np.all(np.isfinite(pl_q[m_idx, l_idx])) for l_idx in valid_lvls)
            if not use_q and has_q_any[m_idx]:
                # Convert any missing q level from r so all valid_lvls share q_pl cleanly
                q_comb = pl_q[m_idx, valid_lvls].astype(np.float64).copy()
                for pos, l_idx in enumerate(valid_lvls):
                    if not np.all(np.isfinite(q_comb[pos])):
                        rh_l = np.clip(pl_r[m_idx, l_idx].astype(np.float64), 0.0, 100.0) * 0.01
                        tc_l = pl_t[m_idx, l_idx].astype(np.float64) - 273.15
                        es_l = 611.2 * np.exp(17.67 * tc_l / np.maximum(30.0, tc_l + 243.5))
                        p_l = float(p_levels[l_idx]) * 100.0
                        ev_l = np.minimum(0.5 * p_l, rh_l * es_l)
                        q_comb[pos] = np.clip(0.62197 * ev_l / np.maximum(100.0, p_l - 0.37803 * ev_l), 0.0, 0.04)
                q_arg = q_comb
                r_arg = None
            elif use_q:
                q_arg = pl_q[m_idx, valid_lvls]
                r_arg = None
            else:
                q_arg = None
                r_arg = pl_r[m_idx, valid_lvls]

            m_out = regrid_ecmwf_ens_member_vertical(
                p_hpa=[p_levels[l_idx] for l_idx in valid_lvls],
                t_pl=pl_t[m_idx, valid_lvls],
                u_pl=pl_u[m_idx, valid_lvls],
                v_pl=pl_v[m_idx, valid_lvls],
                gh_pl=pl_gh[m_idx, valid_lvls],
                q_pl=q_arg,
                r_pl=r_arg,
                sp=sfc_sp[m_idx],
                t2m=sfc_2t[m_idx],
                d2m=sfc_2d[m_idx],
                u10m=sfc_10u[m_idx],
                v10m=sfc_10v[m_idx],
                h_topo_c=ht_grid,
                z_s_c=zs_grid,
            )
            T_all[t_idx, m_idx] = m_out["T"]
            qv_all[t_idx, m_idx] = m_out["qv"]
            u_all[t_idx, m_idx] = m_out["u"]
            v_all[t_idx, m_idx] = m_out["v"]
            ps_all[t_idx, m_idx] = m_out["psfc"]

    used_res = "0p1" if (used_res_per_lead and all(r == "0p1" for r in used_res_per_lead)) else "0p25"
    out_path = write_coarse_ensemble_netcdf(
        dst_path,
        T=T_all,
        qv=qv_all,
        u=u_all,
        v=v_all,
        psfc=ps_all,
        time_s=time_s_list,
        dual_res_stride=c_stride,
        cycle_utc=cyc,
        domain=domain,
        source=f"ECMWF_IFS_ENS_{used_res}",
        squeeze_single_time=squeeze_single_time,
        dataset_cls=dataset_cls,
    )
    return {
        "path": str(out_path),
        "shape": [int(nt), int(n_mem), int(nz), int(ny_c), int(nx_c)],
        "n_members": int(n_mem),
        "dual_res_stride": int(c_stride),
        "ecmwf_ens_res": used_res,
        "lead_hours": leads,
        "time_s": time_s_list,
        "cycle_utc": cyc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "size_bytes": int(out_path.stat().st_size) if out_path.exists() else 0,
    }
