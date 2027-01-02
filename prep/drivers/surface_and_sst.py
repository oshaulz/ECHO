"""Surface GRIB2 regridding, USDA/ISBA/HTESSEL soil calibration, and SST/sea-ice cascade."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import re
import ssl
import sys
import tempfile
from typing import Any, Sequence
import urllib.error
import urllib.request
import numpy as np

_PREP_DIR = str(Path(__file__).resolve().parent.parent)
if _PREP_DIR not in sys.path:
    sys.path.insert(0, _PREP_DIR)
from grid import GridPreset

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

GLSEA_ERDDAP_BASE = "https://apps.glerl.noaa.gov/erddap/griddap/GLSEA_ACSPO_GCS.nc"
_GLSEA_LAT_MIN = 38.90
_GLSEA_LAT_MAX = 50.55
_GLSEA_LON_MIN = -92.40
_GLSEA_LON_MAX = -75.90
RIOPS_DATAMART_BASE = "https://dd.weather.gc.ca/model_riops/netcdf/forecast/polar_stereographic/2d"


def _kdtree_query(*args: Any, **kwargs: Any) -> Any:
    return _facade()._kdtree_query(*args, **kwargs)


def _get_rect_bilinear_plan(*args: Any, **kwargs: Any) -> Any:
    return _facade()._get_rect_bilinear_plan(*args, **kwargs)


def _get_kdtree_idw_plan(*args: Any, **kwargs: Any) -> Any:
    return _facade()._get_kdtree_idw_plan(*args, **kwargs)


def coastline_preserving_lake_interp(*args: Any, **kwargs: Any) -> Any:
    return _facade().coastline_preserving_lake_interp(*args, **kwargs)


def download_file(*args: Any, **kwargs: Any) -> Any:
    return _facade().download_file(*args, **kwargs)


def build_riops_sst_url(*args: Any, **kwargs: Any) -> Any:
    return _facade().build_riops_sst_url(*args, **kwargs)


def _list_datamart_grib_links(*args: Any, **kwargs: Any) -> Any:
    return _facade()._list_datamart_grib_links(*args, **kwargs)


def _http_fetch_bytes(*args: Any, **kwargs: Any) -> Any:
    return _facade()._http_fetch_bytes(*args, **kwargs)


def rotate_grid_winds_to_earth(*args: Any, **kwargs: Any) -> Any:
    return _facade().rotate_grid_winds_to_earth(*args, **kwargs)


# Cosby (1984) / Noah-MP USDA 12-class soil hydraulic parameters (theta_wilt, theta_fc, theta_sat),
# matching src/physics/surface/surface_column.hpp::usda_soil_props.
_USDA_SOIL_HYDRAULICS: dict[int, tuple[float, float, float]] = {
    1:  (0.04, 0.16, 0.395),  # Sand
    2:  (0.06, 0.20, 0.410),  # Loamy sand
    3:  (0.08, 0.25, 0.435),  # Sandy loam
    4:  (0.10, 0.36, 0.485),  # Silt loam (default)
    5:  (0.09, 0.35, 0.480),  # Silt
    6:  (0.10, 0.32, 0.451),  # Loam
    7:  (0.14, 0.31, 0.420),  # Sandy clay loam
    8:  (0.16, 0.38, 0.477),  # Silty clay loam
    9:  (0.15, 0.36, 0.476),  # Clay loam
    10: (0.18, 0.35, 0.426),  # Sandy clay
    11: (0.20, 0.40, 0.492),  # Silty clay
    12: (0.21, 0.41, 0.482),  # Clay
}

# Noah / GFS STATSGO 16-class soil type -> ECHO Cosby/USDA 12-class soil texture ID.
# Classes 1..12 match USDA 1..12 directly; special STATSGO classes map explicitly:
#   13 (Organic Material) -> 4 (Silt loam)
#   14 (Water)            -> 0 (water / invalid; coastal land falls back to biome in echo_prep)
#   15 (Bedrock)          -> 3 (Sandy loam)
#   16 (Other / Glacier)  -> 4 (Silt loam)
_STATSGO_TO_USDA_LUT: dict[int, int] = {
    1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6,
    7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12,
    13: 4,
    14: 0,
    15: 3,
    16: 4,
}


def map_statsgo_soil_type_to_usda(arr: np.ndarray, water: np.ndarray | None = None) -> np.ndarray:
    """Map raw STATSGO soil type (including non-integer FV3 post values) to USDA 0..12 float32."""
    raw = np.asarray(arr, dtype=np.float64)
    in_range = np.isfinite(raw) & (raw >= 0.5) & (raw <= 16.5)
    rounded = np.rint(np.where(in_range, raw, 0.0)).astype(np.int32)
    mapped = np.zeros(raw.shape, dtype=np.float32)
    for src_id, dst_id in _STATSGO_TO_USDA_LUT.items():
        if dst_id != 0:
            mapped[rounded == src_id] = np.float32(dst_id)
    if water is not None:
        mapped = np.where(water, np.float32(0.0), mapped).astype(np.float32)
    return mapped


def condition_cold_soil_moisture(
    q_soil: np.ndarray,
    land_mask: np.ndarray,
    *,
    t_soil: np.ndarray | None = None,
    snow_swe: np.ndarray | None = None,
    soil_type: np.ndarray | None = None,
    soil_avail: np.ndarray | None = None,
    t2m: np.ndarray | None = None,
) -> np.ndarray:
    """Prevent GDPS liquid-only frozen soil moisture (0.02..0.09) from crushing cold-start q_soil.

    In winter, ECCC GDPS SOILW reports unfrozen liquid water only (omitting frozen soil ice),
    which drops >50% of continental land below USDA wilting point (theta_wilt) and collapses
    both bare-soil evaporation and thermal conductivity k_soil. Over cold/snow-covered land
    (t_soil < 277.15 K or snow_swe > 0.5 mm), smoothly floors q_soil to a soil-texture-consistent
    physical moisture level [theta_wilt + 0.35 * f_moist * (theta_fc - theta_wilt), theta_sat]
    while leaving warm arid desert soils (t_soil >= 277.15 K, snow_swe == 0) completely untouched.
    """
    q_arr = np.asarray(q_soil, dtype=np.float32)
    is_3d = (q_arr.ndim == 3)
    q_out = q_arr.copy()
    q2 = q_out[0] if is_3d else q_out

    lm = np.asarray(land_mask, dtype=np.float32)
    land = lm >= 0.5
    if not np.any(land):
        return q_out

    # Per-cell USDA (theta_wilt, theta_fc, theta_sat)
    theta_wilt = np.full(q2.shape, 0.10, dtype=np.float32)
    theta_fc = np.full(q2.shape, 0.36, dtype=np.float32)
    theta_sat = np.full(q2.shape, 0.485, dtype=np.float32)
    if soil_type is not None:
        st_int = np.rint(np.asarray(soil_type, dtype=np.float32)).astype(np.int32)
        for cid, (tw, tfc, tsat) in _USDA_SOIL_HYDRAULICS.items():
            m = (st_int == cid)
            if np.any(m):
                theta_wilt[m] = np.float32(tw)
                theta_fc[m] = np.float32(tfc)
                theta_sat[m] = np.float32(tsat)

    # Cold/frozen soil weighting f_freeze in [0, 1] (0 on warm snow-free land -> deserts untouched!)
    f_cold = np.zeros(q2.shape, dtype=np.float32)
    t_ref = None
    if t_soil is not None:
        ts_arr = np.asarray(t_soil, dtype=np.float32)
        t_ref = ts_arr[0] if ts_arr.ndim == 3 else ts_arr
    elif t2m is not None:
        t_ref = np.asarray(t2m, dtype=np.float32)
    if t_ref is not None:
        # Smooth ramp from 0 at +4 C (277.15 K) to 1 at <= 0 C (273.15 K)
        f_cold = np.clip((np.float32(277.15) - t_ref) / np.float32(4.0), np.float32(0.0), np.float32(1.0))

    f_snow = np.zeros(q2.shape, dtype=np.float32)
    if snow_swe is not None:
        swe_arr = np.asarray(snow_swe, dtype=np.float32)
        f_snow = np.clip((swe_arr - np.float32(0.5)) / np.float32(4.5), np.float32(0.0), np.float32(1.0))

    f_freeze = np.maximum(f_cold, f_snow)
    if not np.any(land & (f_freeze > np.float32(0.0))):
        return q_out

    # Aridity moderation so cold high-elevation arid basins/deserts are never over-moistened
    if soil_avail is not None:
        sa = np.asarray(soil_avail, dtype=np.float32)
        f_moist = np.clip((sa - np.float32(0.12)) / np.float32(0.28), np.float32(0.0), np.float32(1.0))
    elif soil_type is not None:
        st_int = np.rint(np.asarray(soil_type, dtype=np.float32)).astype(np.int32)
        f_moist = np.where((st_int >= 1) & (st_int <= 2), np.float32(0.05), np.float32(1.0))
    else:
        f_moist = np.ones(q2.shape, dtype=np.float32)

    q_floor = np.minimum(theta_sat, theta_wilt + np.float32(0.35) * f_moist * (theta_fc - theta_wilt))

    def _apply_layer(layer: np.ndarray) -> np.ndarray:
        lifted = np.maximum(layer, q_floor)
        blended = (np.float32(1.0) - f_freeze) * layer + f_freeze * lifted
        bounded = np.clip(blended, np.float32(0.02), theta_sat)
        return np.where(land, bounded, layer).astype(np.float32)

    if is_3d:
        for k in range(q_out.shape[0]):
            q_out[k] = _apply_layer(q_out[k])
    else:
        q_out = _apply_layer(q_out)
    return q_out


def calibrate_driver_isba_to_usda_soil_moisture(
    q_soil: np.ndarray,
    land_mask: np.ndarray,
    *,
    soil_type: np.ndarray | None = None,
    soil_avail: np.ndarray | None = None,
    soil_sum: np.ndarray | None = None,
    smap_valid_mask: np.ndarray | None = None,
    w_blend_max: float = 0.70,
) -> np.ndarray:
    """Translate moist ECCC GDPS ISBA soil moisture onto USDA porosity.

    ECCC GDPS ISBA uses a low effective field capacity (`wilt ~ 0.06, fc ~ 0.22`), leaving
    USDA silt-loam & clay-loam columns (`theta_fc = 0.35..0.41`) artificially moisture-stressed
    when NASA SMAP L4 is absent. Single-count formulation (no in-model rescaling in
    `surface_column.hpp`):
      - `w_blend_max = 0.70`
      - Climatological aridity gate `w_arid = clip((so_sum - 0.30) / 0.16, 0, 1)` (using `soil_sum`
        when provided, falling back to `soil_avail`) combined with ISBA wetness gate
        `w_wet = clip((q_raw - 0.12) / 0.08, 0, 1)` (`w_sub = w_arid * w_wet`), leaving arid/semi-arid
        deserts & shrublands (`so_sum <= 0.30` or `q_raw <= 0.12`) 0-ULP untouched
      - 0-ULP bit-identical on water (`land_mask < 0.5`) and SMAP-valid cells (`smap_valid_mask == True`)
      - Monotone `max(q_raw, ...)` so rain-wet soils (`q_raw >= q_usda`) are never dried out and the
        mapping remains strictly invertible via bisection.
    """
    q_arr = np.asarray(q_soil, dtype=np.float32)
    q_out = q_arr.copy()

    is_3d = q_arr.ndim == 3
    q2 = q_out[0] if is_3d else q_out
    land = np.asarray(land_mask, dtype=np.float32) >= np.float32(0.5)
    active = land.copy()
    if smap_valid_mask is not None:
        active = active & (~np.asarray(smap_valid_mask, dtype=bool))
    if not np.any(active):
        return q_out

    aridity_ref = soil_sum if soil_sum is not None else soil_avail
    if aridity_ref is not None:
        sa = np.asarray(aridity_ref, dtype=np.float32)
        w_arid = np.clip((sa - np.float32(0.30)) / np.float32(0.16), np.float32(0.0), np.float32(1.0)).astype(np.float32)
    else:
        w_arid = np.ones(q2.shape, dtype=np.float32)

    theta_wilt = np.full(q2.shape, 0.10, dtype=np.float32)
    theta_fc = np.full(q2.shape, 0.36, dtype=np.float32)
    theta_sat = np.full(q2.shape, 0.485, dtype=np.float32)
    if soil_type is not None:
        st_int = np.rint(np.asarray(soil_type, dtype=np.float32)).astype(np.int32)
        for cid, (tw, tfc, tsat) in _USDA_SOIL_HYDRAULICS.items():
            m = st_int == cid
            if np.any(m):
                theta_wilt[m] = np.float32(tw)
                theta_fc[m] = np.float32(tfc)
                theta_sat[m] = np.float32(tsat)

    w_max = np.float32(np.clip(float(w_blend_max), 0.0, 1.0))
    span_fc = (theta_fc - theta_wilt).astype(np.float32)

    def _cal_layer(layer: np.ndarray) -> np.ndarray:
        w_wet = np.clip((layer - np.float32(0.12)) / np.float32(0.08), np.float32(0.0), np.float32(1.0)).astype(np.float32)
        w_sub = (w_wet * w_arid).astype(np.float32)
        w_blend = (w_max * w_sub).astype(np.float32)
        one_m_w = (np.float32(1.0) - w_blend).astype(np.float32)
        s_isba = np.clip((layer - np.float32(0.06)) / np.float32(0.16), np.float32(0.0), np.float32(1.0)).astype(np.float32)
        q_usda = theta_wilt + s_isba * span_fc
        q_cal = np.minimum(theta_sat, np.maximum(layer, one_m_w * layer + w_blend * q_usda)).astype(np.float32)
        return np.where(active & (w_sub > np.float32(0.0)), q_cal, layer).astype(np.float32)

    if is_3d:
        for k in range(q_out.shape[0]):
            q_out[k] = _cal_layer(q_out[k])
    else:
        q_out = _cal_layer(q_out)
    return q_out


def calibrate_driver_htessel_to_usda_soil_moisture(
    q_soil: np.ndarray,
    land_mask: np.ndarray,
    *,
    soil_type: np.ndarray | None = None,
    smap_valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Translate ECMWF H-TESSEL volumetric soil moisture to USDA soil-texture porosity via relative wetness.

    ECMWF H-TESSEL medium soil uses (theta_pwp=0.151, theta_cap=0.347, theta_sat=0.439), so dry
    desert moisture near H-TESSEL wilting point (0.16..0.19) saturates coarse USDA sand/sandy-loam
    field capacity (0.16..0.25) if mapped raw. Piecewise-linearly maps relative wetness from
    H-TESSEL hydraulics onto each cell's USDA (theta_wilt, theta_fc, theta_sat) while leaving
    water cells and valid SMAP L4 retrievals strictly untouched.
    """
    q_arr = np.asarray(q_soil, dtype=np.float32)
    q_out = q_arr.copy()

    is_3d = q_arr.ndim == 3
    q2 = q_out[0] if is_3d else q_out
    land = np.asarray(land_mask, dtype=np.float32) > np.float32(0.01)
    active = land.copy()
    if smap_valid_mask is not None:
        active = active & (~np.asarray(smap_valid_mask, dtype=bool))
    if not np.any(active):
        return q_out

    theta_wilt = np.full(q2.shape, 0.10, dtype=np.float32)
    theta_fc = np.full(q2.shape, 0.36, dtype=np.float32)
    theta_sat = np.full(q2.shape, 0.485, dtype=np.float32)
    if soil_type is not None:
        st_int = np.rint(np.asarray(soil_type, dtype=np.float32)).astype(np.int32)
        for cid, (tw, tfc, tsat) in _USDA_SOIL_HYDRAULICS.items():
            m = st_int == cid
            if np.any(m):
                theta_wilt[m] = np.float32(tw)
                theta_fc[m] = np.float32(tfc)
                theta_sat[m] = np.float32(tsat)

    ht_wilt = np.float32(0.151)
    ht_fc = np.float32(0.347)
    ht_sat = np.float32(0.439)
    ht_span = np.float32(ht_fc - ht_wilt)
    ht_sup = np.float32(ht_sat - ht_fc)
    span_fc = (theta_fc - theta_wilt).astype(np.float32)
    span_sup = (theta_sat - theta_fc).astype(np.float32)

    def _map_layer(layer: np.ndarray) -> np.ndarray:
        q_pos = np.maximum(np.float32(0.0), layer)
        q_sub = theta_wilt * (q_pos / ht_wilt)
        s_mid = np.clip((q_pos - ht_wilt) / ht_span, np.float32(0.0), np.float32(1.0))
        q_mid = theta_wilt + s_mid * span_fc
        s_hi = np.clip((q_pos - ht_fc) / ht_sup, np.float32(0.0), np.float32(1.0))
        q_hi = theta_fc + s_hi * span_sup
        q_usda = np.where(q_pos <= ht_wilt, q_sub, np.where(q_pos <= ht_fc, q_mid, q_hi))
        q_usda = np.clip(q_usda, np.float32(0.02), theta_sat).astype(np.float32)
        return np.where(active & np.isfinite(layer) & (layer > np.float32(0.0)), q_usda, layer).astype(np.float32)

    if is_3d:
        for k in range(q_out.shape[0]):
            q_out[k] = _map_layer(q_out[k])
    else:
        q_out = _map_layer(q_out)
    return q_out


def regrid_surface_grib_to_echo(
    grib_path: str | Path,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    dst_land_mask: np.ndarray,
    p_sfc: np.ndarray | None = None,
    preserve_land_mask: bool = False,
    soil_type: np.ndarray | None = None,
    soil_avail: np.ndarray | None = None,
    apply_cold_soil_floor: bool = True,
) -> dict[str, np.ndarray]:
    """Regrid ECCC GDPS/RDPS surface GRIB2 fields (snow_swe, t_skin, sst, ice_frac, t_soil,
    q_soil, t2m, q2m, u10m, v10m) onto ECHO's 2D (ny, nx) grid with coastline-preserving SST/ice.
    """
    if _facade().xr is None or _facade().cKDTree is None:
        return {}
    try:
        import cfgrib as _cfgrib
        ds_list = _cfgrib.open_datasets(
            str(grib_path),
            backend_kwargs={"indexpath": "", "errors": "ignore"},
        )
    except Exception:
        return {}
    if not ds_list:
        return {}

    ny, nx = dst_lat.shape
    water = dst_land_mask < 0.5
    q_lat = dst_lat.astype(np.float64)
    q_lon = dst_lon.astype(np.float64)

    def _regrid_2d(da: Any) -> np.ndarray | None:
        """Valid-only masked bilinear/IDW regrid with immediate bbox crop for 0.1-deg grids."""
        raw_v = np.asarray(da.values)
        while raw_v.ndim > 2:
            raw_v = raw_v[0]
        if raw_v.ndim != 2:
            return None
        slat = np.asarray(da["latitude"].values, dtype=np.float64)
        slon = ((np.asarray(da["longitude"].values, dtype=np.float64) + 180.0) % 360.0) - 180.0
        if slat.ndim == 1 and slon.ndim == 1:
            lat_ord, lon_ord, j0, j1, wy, i0, i1, wx = _get_rect_bilinear_plan(slat, slon, q_lat, q_lon)
            # Crop to destination bbox BEFORE casting to float64 (saves >12x RAM on global 0p1 1801x3600 grids)
            v2 = np.asarray(raw_v[lat_ord, :][:, lon_ord], dtype=np.float64)
            if np.all(np.isfinite(v2)):
                return (
                    (1.0 - wy) * ((1.0 - wx) * v2[j0, i0] + wx * v2[j0, i1])
                    + wy * ((1.0 - wx) * v2[j1, i0] + wx * v2[j1, i1])
                )
            # Normalized valid-only bilinear interpolation (zeroes NaN corner weights)
            c00 = v2[j0, i0]
            c01 = v2[j0, i1]
            c10 = v2[j1, i0]
            c11 = v2[j1, i1]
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
            out = np.where(wsum > 1.0e-12, num / np.maximum(wsum, 1.0e-12), np.nan)
            missing = ~np.isfinite(out)
            if np.any(missing):
                fin = np.isfinite(v2)
                if np.any(fin) and _facade().cKDTree is not None:
                    slat_s = slat[lat_ord]
                    slon_s = slon[lon_ord]
                    s2_la, s2_lo = np.meshgrid(slat_s, slon_s, indexing="ij")
                    lat_ref = float(np.median(q_lat))
                    cos_l = max(0.15, float(np.cos(np.deg2rad(lat_ref))))
                    tree = _facade().cKDTree(np.column_stack([s2_la[fin].ravel(), s2_lo[fin].ravel() * cos_l]))
                    _, nn_f = _kdtree_query(
                        tree,
                        np.column_stack([q_lat[missing].ravel(), q_lon[missing].ravel() * cos_l]),
                        k=1,
                    )
                    out[missing] = v2[fin].ravel()[nn_f]
                else:
                    med = float(np.nanmedian(v2)) if np.any(fin) else 0.0
                    out[missing] = med
            return out
        vals = np.asarray(raw_v, dtype=np.float64)
        s2_lat, s2_lon = (np.meshgrid(slon, slat)[::-1]) if slat.ndim == 1 else (slat, slon)
        nn, w, _ = _get_kdtree_idw_plan(s2_lat, s2_lon, q_lat, q_lon)
        flat = vals.ravel()
        if np.all(np.isfinite(flat)):
            out = flat[nn] if w is None else np.sum(flat[nn] * w, axis=-1)
            return out.reshape(ny, nx)
        if w is None:
            out_1d = flat[nn].astype(np.float64, copy=True)
        else:
            nbr = flat[nn]
            w_eff = np.where(np.isfinite(nbr), w, 0.0)
            wsum = np.sum(w_eff, axis=-1)
            num = np.sum(w_eff * np.where(np.isfinite(nbr), nbr, 0.0), axis=-1)
            out_1d = np.where(wsum > 1.0e-12, num / np.maximum(wsum, 1.0e-12), np.nan)
        out = out_1d.reshape(ny, nx)
        missing = ~np.isfinite(out)
        if np.any(missing):
            fin = np.isfinite(flat)
            if np.any(fin) and _facade().cKDTree is not None:
                lat_ref = float(np.median(q_lat))
                cos_l = max(0.15, float(np.cos(np.deg2rad(lat_ref))))
                tree = _facade().cKDTree(np.column_stack([s2_lat.ravel()[fin], s2_lon.ravel()[fin] * cos_l]))
                _, nn_f = _kdtree_query(
                    tree,
                    np.column_stack([q_lat[missing].ravel(), q_lon[missing].ravel() * cos_l]),
                    k=1,
                )
                out[missing] = flat[fin][nn_f]
            else:
                med = float(np.nanmedian(flat)) if np.any(fin) else 0.0
                out[missing] = med
        return out

    def _regrid_nearest_2d(da: Any) -> np.ndarray | None:
        """Exact nearest-neighbor 2D regrid for categorical fields (e.g. GFS SOTYP)."""
        vals = np.asarray(da.values, dtype=np.float64)
        while vals.ndim > 2:
            vals = vals[0]
        if vals.ndim != 2:
            return None
        slat = np.asarray(da["latitude"].values, dtype=np.float64)
        slon = ((np.asarray(da["longitude"].values, dtype=np.float64) + 180.0) % 360.0) - 180.0
        if slat.ndim == 1 and slon.ndim == 1:
            lat_ord, lon_ord, j0, j1, wy, i0, i1, wx = _get_rect_bilinear_plan(slat, slon, q_lat, q_lon)
            v2 = vals[lat_ord, :][:, lon_ord]
            jn = np.where(wy >= 0.5, j1, j0)
            in_ = np.where(wx >= 0.5, i1, i0)
            return v2[jn, in_]
        s2_lat, s2_lon = (np.meshgrid(slon, slat)[::-1]) if slat.ndim == 1 else (slat, slon)
        if s2_lat.shape != vals.shape:
            return None
        lat_ref = float(np.median(q_lat))
        cos_l = max(0.15, float(np.cos(np.deg2rad(lat_ref))))
        tree = _facade().cKDTree(np.column_stack([s2_lat.ravel(), s2_lon.ravel() * cos_l]))
        _, nn = _kdtree_query(
            tree,
            np.column_stack([q_lat.ravel(), q_lon.ravel() * cos_l]),
            k=1,
        )
        return vals.ravel()[nn].reshape(ny, nx)

    out: dict[str, np.ndarray] = {}
    raw_land_da = None
    # Pass 0: Extract real driver land-sea mask FIRST (always keep raw_land_da for water-masked SST!)
    for ds in ds_list:
        for vname, da in ds.data_vars.items():
            vn = vname.lower()
            sname = str(da.attrs.get("GRIB_shortName", vn)).lower()
            gname = str(da.attrs.get("GRIB_name", da.attrs.get("long_name", ""))).lower()
            lvl_type = str(da.attrs.get("GRIB_typeOfLevel", "")).lower()
            if sname in ("lsm", "land", "sftlf") or ("land" in gname and ("mask" in gname or "cover" in gname or "proportion" in gname)):
                if lvl_type in ("surface", ""):
                    raw_land_da = da
                    if not preserve_land_mask:
                        arr = _regrid_2d(da)
                        if arr is not None:
                            if float(np.nanmax(arr)) > 1.5:
                                arr = arr * 0.01
                            out["land_mask"] = (arr >= 0.5).astype(np.float32)
                            dst_land_mask = out["land_mask"]
                            water = dst_land_mask < 0.5

    raw_sst_da = None
    raw_tskin_da = None
    raw_ice_da = None
    raw_sithick_da = None
    raw_rsn_arr = None
    raw_u10_da = None
    raw_v10_da = None
    raw_ws10_da = None
    raw_wd10_da = None
    q_soil_ice_arr = None
    t_soil_layers: list[tuple[float, np.ndarray]] = []
    q_soil_layers: list[tuple[float, np.ndarray]] = []
    is_ecmwf_vsw = False
    dpt2_arr = None
    rh2_arr = None

    class _ArrProxy:
        def __init__(self, a, ref_da):
            self.values = a
            self._ref = ref_da
        def __getitem__(self, k):
            return self._ref[k]

    raw_land_2d: np.ndarray | None = None
    if raw_land_da is not None:
        lr = np.asarray(raw_land_da.values, dtype=np.float32)
        while lr.ndim > 2:
            lr = lr[0]
        if lr.ndim == 2:
            if np.any(np.isfinite(lr)) and float(np.nanmax(lr)) > 1.5:
                lr = (lr * np.float32(0.01)).astype(np.float32)
            raw_land_2d = lr

    def _regrid_land_masked_2d(da_2d: Any) -> np.ndarray | None:
        """Mask ocean pixels (lsm < 0.5) to NaN on cropped bbox before bilinear regrid."""
        if raw_land_2d is None:
            return _regrid_2d(da_2d)
        raw_v = np.asarray(da_2d.values)
        while raw_v.ndim > 2:
            raw_v = raw_v[0]
        if raw_v.ndim != 2 or raw_v.shape != raw_land_2d.shape:
            return _regrid_2d(da_2d)
        slat = np.asarray(da_2d["latitude"].values, dtype=np.float64)
        slon = ((np.asarray(da_2d["longitude"].values, dtype=np.float64) + 180.0) % 360.0) - 180.0
        if slat.ndim == 1 and slon.ndim == 1:
            lat_ord, lon_ord, _, _, _, _, _, _ = _get_rect_bilinear_plan(slat, slon, q_lat, q_lon)
            sub_land = raw_land_2d[lat_ord, :][:, lon_ord]
            land_px = np.isfinite(sub_land) & (sub_land >= 0.5)
            if not np.any(land_px):
                return _regrid_2d(da_2d)
            sub_v = np.asarray(raw_v[lat_ord, :][:, lon_ord], dtype=np.float64)
            sub_masked = np.where(land_px, sub_v, np.nan)
            sub_coords = {
                "latitude": type("_C", (), {"values": slat[lat_ord]})(),
                "longitude": type("_C", (), {"values": slon[lon_ord]})(),
            }
            return _regrid_2d(_ArrProxy(sub_masked, sub_coords))
        vals = np.asarray(raw_v, dtype=np.float64)
        land_px = np.isfinite(raw_land_2d) & (raw_land_2d >= 0.5)
        if not np.any(land_px):
            return _regrid_2d(da_2d)
        return _regrid_2d(_ArrProxy(np.where(land_px, vals, np.nan), da_2d))

    def _norm_soil_depth_m(val: float, is_idx: bool = False) -> float:
        if not np.isfinite(val) or val < 0.0:
            return 0.0
        if is_idx:
            return val
        # GRIB2 depthBelowLandLayer may be encoded in cm (10, 40, 100) or m (0.1, 0.4, 1.0)
        return val * 0.01 if val > 5.0 else val

    for ds in ds_list:
        for vname, da in ds.data_vars.items():
            vn = vname.lower()
            lvl_type_raw = str(da.attrs.get("GRIB_typeOfLevel", ""))
            lvl_type = lvl_type_raw.lower()
            lvl_val = float(da.coords[lvl_type_raw].values) if (lvl_type_raw in da.coords and np.ndim(da.coords[lvl_type_raw].values) == 0) else -1.0
            sname = str(da.attrs.get("GRIB_shortName", vn)).lower()
            gname = str(da.attrs.get("GRIB_name", da.attrs.get("long_name", ""))).lower()
            units = str(da.attrs.get("units", "")).lower()

            if sname in ("lsm", "land", "sftlf") or ("land" in gname and ("mask" in gname or "cover" in gname or "proportion" in gname)):
                continue
            elif sname == "rsn" or vn == "rsn" or "snow density" in gname:
                arr = _regrid_2d(da)
                if arr is not None:
                    raw_rsn_arr = np.clip(arr, 50.0, 600.0).astype(np.float32)
            elif sname in ("sdwe", "weasd", "sd", "sde", "snod") or vn in ("sdwe", "weasd", "sd", "sde", "snod") or "snow depth" in gname or "snow water" in gname:
                arr = _regrid_2d(da)
                if arr is not None:
                    # Convert snow depth [m] -> SWE [mm = kg/m^2] (~200 kg/m^3 snow density)
                    # or m of water equivalent -> kg/m^2 (*1000, e.g. ECMWF IFS sd)
                    if "water equivalent" in units and units.startswith("m"):
                        swe = np.clip(arr * 1000.0, 0.0, 2000.0)
                        out["snow_swe"] = np.where(water, 0.0, swe).astype(np.float32)
                    elif sname in ("sde", "snod") or units == "m":
                        # Preserve native GDPS/GFS snow depth [m] in out["snow_depth"]!
                        snod_m = np.where(water, 0.0, np.clip(arr, 0.0, 10.0)).astype(np.float32)
                        out["snow_depth"] = snod_m
                        swe = np.clip(arr * 200.0, 0.0, 2000.0)
                        out.setdefault("snow_swe", np.where(water, 0.0, swe).astype(np.float32))
                    else:
                        out["snow_swe"] = np.where(water, 0.0, np.clip(arr, 0.0, 2000.0)).astype(np.float32)
            elif sname in ("sithick",) or vn == "sithick" or "sea ice thickness" in gname:
                raw_sithick_da = da
            elif sname in ("ci", "siconc", "icec", "sice") or vn in ("ci", "siconc", "icec", "sice") or ("ice" in gname and ("cover" in gname or "fraction" in gname or "conc" in gname)):
                raw_ice_da = da
            elif sname in ("sst", "wtmp", "swt") or vn in ("sst", "wtmp", "swt") or ("water temp" in gname or "sea surface temp" in gname):
                raw_sst_da = da
            elif sname in ("al", "albdo", "fal") or ("albedo" in gname and "snow" not in gname and sname != "asn"):
                arr = _regrid_2d(da)
                if arr is not None:
                    if float(np.nanmax(arr)) > 1.5:
                        arr = arr * 0.01
                    out["albedo_land"] = np.where(water, 0.08, np.clip(arr, 0.06, 0.85)).astype(np.float32)
            elif (sname in ("skt", "ts", "tg", "radt") or (sname == "t" and lvl_type == "surface") or ("skin temp" in gname or "radiative temp" in gname or "surface temp" in gname)):
                raw_tskin_da = da
                arr = _regrid_2d(da)
                if arr is not None:
                    if float(np.nanmedian(arr)) < 150.0:
                        arr = arr + 273.15
                    out["t_skin"] = np.clip(arr, 200.0, 340.0).astype(np.float32)
            elif (sname in ("sotyp", "slt") or vn in ("sotyp", "slt") or "soil type" in gname) and lvl_type in ("surface", ""):
                arr = _regrid_nearest_2d(da)
                if arr is not None:
                    out["soil_type"] = map_statsgo_soil_type_to_usda(arr, water=water)
            elif sname in ("st", "tsoil", "sot") or (("depthbelowland" in lvl_type or "soillayer" in lvl_type) and (sname in ("t", "st", "tsoil", "sot") or "temp" in gname)):
                # Preserve multi-level GDPS/GFS (depthBelowLandLayer) and ECMWF HTESSEL 4-layer (soilLayer 1..4) soil temperatures
                is_soil_layer_idx = ("soillayer" in lvl_type) or (sname == "sot")
                soil_dim = next(
                    (dm for dm in getattr(da, "dims", ()) if ("depthbelowland" in str(dm).lower() or "soillayer" in str(dm).lower())),
                    None,
                )
                regrid_fn = _regrid_land_masked_2d if is_soil_layer_idx else _regrid_2d
                if soil_dim is not None and da.sizes.get(soil_dim, 0) > 1:
                    d_coords = np.asarray(da.coords[soil_dim].values, dtype=np.float64)
                    for idx_d in range(int(da.sizes[soil_dim])):
                        sub_da = da.isel({soil_dim: idx_d})
                        arr_d = regrid_fn(sub_da)
                        if arr_d is not None:
                            if float(np.nanmedian(arr_d)) < 150.0:
                                arr_d = arr_d + 273.15
                            t_d = np.clip(arr_d, 200.0, 340.0).astype(np.float32)
                            d_m = _norm_soil_depth_m(float(d_coords[idx_d]), is_idx=is_soil_layer_idx) if idx_d < len(d_coords) else float(idx_d) * 0.3
                            t_soil_layers.append((d_m, t_d))
                else:
                    arr = regrid_fn(da)
                    if arr is not None:
                        if float(np.nanmedian(arr)) < 150.0:
                            arr = arr + 273.15
                        t0 = np.clip(arr, 200.0, 340.0).astype(np.float32)
                        raw_d = lvl_val
                        if raw_d < 0.0 and soil_dim is not None and soil_dim in da.coords and np.asarray(da.coords[soil_dim].values).size >= 1:
                            raw_d = float(np.asarray(da.coords[soil_dim].values, dtype=np.float64).ravel()[0])
                        if raw_d < 0.0:
                            raw_d = float(da.attrs.get("GRIB_level", 0.0))
                        t_soil_layers.append((_norm_soil_depth_m(raw_d, is_idx=is_soil_layer_idx), t0))
            elif sname in ("soili", "isoil") or ("depthbelowland" in lvl_type and "ice" in gname and "soil" in gname):
                arr = _regrid_2d(da)
                if arr is not None:
                    q_soil_ice_arr = np.clip(arr / 100.0 if float(np.nanmax(arr)) > 1.5 else arr, 0.0, 0.60).astype(np.float32)
            elif sname in ("swvl1", "soilw", "vsw", "sm") or (("depthbelowland" in lvl_type or "soillayer" in lvl_type) and ("soil" in vn or "water" in gname or "moist" in gname)):
                # ECMWF HTESSEL vsw spans 4 soil layers (0-7, 7-28, 28-100, 100-289 cm) and includes both
                # liquid and frozen soil water with organic/peat porosity up to 0.766 m^3/m^3. Keep vsw in
                # ECHO's physical USDA range [0.02, 0.48] without GDPS ISBA rescaling.
                ecmwf_soil = (sname == "vsw") or ("soillayer" in lvl_type)
                q_hi = 0.48 if ecmwf_soil else 0.60
                if ecmwf_soil:
                    is_ecmwf_vsw = True
                soil_dim = next(
                    (dm for dm in getattr(da, "dims", ()) if ("depthbelowland" in str(dm).lower() or "soillayer" in str(dm).lower())),
                    None,
                )
                regrid_fn = _regrid_land_masked_2d if ecmwf_soil else _regrid_2d
                if soil_dim is not None and da.sizes.get(soil_dim, 0) > 1:
                    d_coords = np.asarray(da.coords[soil_dim].values, dtype=np.float64)
                    for idx_d in range(int(da.sizes[soil_dim])):
                        sub_da = da.isel({soil_dim: idx_d})
                        arr_d = regrid_fn(sub_da)
                        if arr_d is not None:
                            q_d = np.clip(arr_d / 100.0 if float(np.nanmax(arr_d)) > 1.5 else arr_d, 0.02, q_hi).astype(np.float32)
                            d_raw = float(d_coords[idx_d]) if idx_d < len(d_coords) else (float(idx_d + 1) if ecmwf_soil else float(idx_d) * 0.3)
                            d_key = _norm_soil_depth_m(d_raw, is_idx=ecmwf_soil)
                            q_soil_layers.append((d_key, q_d))
                else:
                    arr = regrid_fn(da)
                    if arr is not None:
                        q0 = np.clip(arr / 100.0 if float(np.nanmax(arr)) > 1.5 else arr, 0.02, q_hi).astype(np.float32)
                        raw_d = lvl_val
                        if raw_d < 0.0 and soil_dim is not None and soil_dim in da.coords and np.asarray(da.coords[soil_dim].values).size >= 1:
                            raw_d = float(np.asarray(da.coords[soil_dim].values, dtype=np.float64).ravel()[0])
                        if raw_d < 0.0:
                            raw_d = float(da.attrs.get("GRIB_level", 0.0))
                        q_soil_layers.append((_norm_soil_depth_m(raw_d, is_idx=ecmwf_soil), q0))
            elif sname in ("2t", "t2m") or (sname == "t" and lvl_type == "heightaboveground" and abs(lvl_val - 2.0) < 0.5):
                arr = _regrid_2d(da)
                if arr is not None:
                    if float(np.nanmedian(arr)) < 150.0:
                        arr = arr + 273.15
                    out["t2m"] = np.clip(arr, 200.0, 340.0).astype(np.float32)
            elif sname in ("2sh", "sh2") or (sname == "q" and lvl_type == "heightaboveground" and abs(lvl_val - 2.0) < 0.5):
                arr = _regrid_2d(da)
                if arr is not None:
                    # ECHO core uses water-vapor mixing ratio r = q / (1 - q); driver SPFH is specific humidity q.
                    q_sp = np.clip(arr.astype(np.float64), 0.0, 0.035)
                    out["q2m"] = np.clip(q_sp / np.maximum(1.0 - q_sp, 1.0e-6), 0.0, 0.036).astype(np.float32)
            elif sname in ("2d", "d2m", "dpt") and (lvl_type != "isobaricinhpa"):
                arr = _regrid_2d(da)
                if arr is not None:
                    dpt2_arr = arr + 273.15 if float(np.nanmedian(arr)) < 150.0 else arr
            elif sname in ("2r", "r2") or (sname == "r" and lvl_type == "heightaboveground" and abs(lvl_val - 2.0) < 0.5):
                rh2_arr = _regrid_2d(da)
            elif sname in ("10u", "u10") or (sname == "u" and lvl_type == "heightaboveground" and abs(lvl_val - 10.0) < 0.5):
                raw_u10_da = da
            elif sname in ("10v", "v10") or (sname == "v" and lvl_type == "heightaboveground" and abs(lvl_val - 10.0) < 0.5):
                raw_v10_da = da
            elif sname in ("10si", "si10", "ws") and lvl_type == "heightaboveground":
                raw_ws10_da = da
            elif sname in ("10wdir", "wdir10", "wdir") and lvl_type == "heightaboveground":
                raw_wd10_da = da
            elif (sname in ("orog", "gh", "hgt", "z") or "geopotential" in gname or "orography" in gname) and lvl_type == "surface":
                arr = _regrid_2d(da)
                if arr is not None:
                    u_norm = units.replace(" ", "")
                    if "s**-2" in u_norm or "s-2" in u_norm or "/s2" in u_norm or "/s^2" in u_norm or float(np.nanmax(arr)) > 9500.0:
                        arr = arr / 9.80665
                    out["h_topo"] = np.where(water, 0.0, np.clip(arr, 0.0, 6500.0)).astype(np.float32)

    # Derive physical snow depth [m] = SWE [kg/m^2] / snow_density [kg/m^3] when driver supplies rsn + SWE (ECMWF IFS)
    if "snow_swe" in out and "snow_depth" not in out and raw_rsn_arr is not None:
        snod_from_rsn = np.where(
            water | (out["snow_swe"] <= np.float32(0.0)),
            np.float32(0.0),
            np.clip(out["snow_swe"] / np.clip(raw_rsn_arr, 50.0, 600.0), 0.0, 10.0),
        ).astype(np.float32)
        out["snow_depth"] = snod_from_rsn

    # Assemble 4-layer ECHO t_soil from collected shallow + deep soil temperature layers
    if t_soil_layers:
        t_soil_layers.sort(key=lambda item: item[0])
        # Deduplicate identical depths (keep first occurrence at each distinct depth within 2 cm)
        uniq_ts: list[tuple[float, np.ndarray]] = []
        for dm, t_arr in t_soil_layers:
            if not uniq_ts or abs(dm - uniq_ts[-1][0]) >= 0.02:
                uniq_ts.append((dm, t_arr))
        if len(uniq_ts) == 1:
            # Single-level fallback: broadcast equal across s=0..3 so real_case_io.cpp's single_lvl_soil buffer fires
            out["t_soil"] = np.broadcast_to(uniq_ts[0][1][None, :, :], (4, ny, nx)).copy()
        elif len(uniq_ts) == 2:
            # 2-layer driver (e.g. GDPS 0-10 cm + 10-200 cm or 10-40 cm): smooth monotonic transition across
            # ECHO's 4 soil midpoints (0.05, 0.25, 0.70, 1.50 m) so s=1..3 reflect real deep soil temperature
            # and are distinct (preventing real_case_io.cpp from double-applying single_lvl_soil).
            t_sh, t_dp = uniq_ts[0][1], uniq_ts[1][1]
            t_4 = np.empty((4, ny, nx), dtype=np.float32)
            t_4[0] = t_sh
            t_4[1] = (np.float32(0.35) * t_sh + np.float32(0.65) * t_dp).astype(np.float32)
            t_4[2] = (np.float32(0.10) * t_sh + np.float32(0.90) * t_dp).astype(np.float32)
            t_4[3] = t_dp
            out["t_soil"] = t_4
        elif len(uniq_ts) >= 4:
            # Full 4-layer driver (e.g. GFS 0-0.1, 0.1-0.4, 0.4-1.0, 1.0-2.0 m or ECMWF HTESSEL 1..4): direct 1-to-1 map
            t_4 = np.empty((4, ny, nx), dtype=np.float32)
            for s_idx in range(4):
                t_4[s_idx] = uniq_ts[s_idx][1]
            out["t_soil"] = t_4
        else:
            # 3-layer driver: map [0, 1, 2] -> s=0, 1, 3 and interpolate s=2
            t_4 = np.empty((4, ny, nx), dtype=np.float32)
            t_4[0] = uniq_ts[0][1]
            t_4[1] = uniq_ts[1][1]
            t_4[2] = (np.float32(0.45) * uniq_ts[1][1] + np.float32(0.55) * uniq_ts[2][1]).astype(np.float32)
            t_4[3] = uniq_ts[2][1]
            out["t_soil"] = t_4

    # Assemble 4-layer ECHO q_soil when multi-layer soil moisture (e.g. ECMWF HTESSEL vsw 1..4) is present
    if q_soil_layers:
        q_soil_layers.sort(key=lambda item: item[0])
        uniq_qs: list[tuple[float, np.ndarray]] = []
        for dm, q_arr in q_soil_layers:
            if not uniq_qs or abs(dm - uniq_qs[-1][0]) >= 0.02:
                uniq_qs.append((dm, q_arr))
        if len(uniq_qs) == 1:
            out["q_soil"] = np.broadcast_to(uniq_qs[0][1][None, :, :], (4, ny, nx)).copy()
        elif len(uniq_qs) == 2:
            q_sh, q_dp = uniq_qs[0][1], uniq_qs[1][1]
            q_4 = np.empty((4, ny, nx), dtype=np.float32)
            q_4[0] = q_sh
            q_4[1] = (np.float32(0.35) * q_sh + np.float32(0.65) * q_dp).astype(np.float32)
            q_4[2] = (np.float32(0.10) * q_sh + np.float32(0.90) * q_dp).astype(np.float32)
            q_4[3] = q_dp
            out["q_soil"] = q_4
        elif len(uniq_qs) >= 4:
            q_4 = np.empty((4, ny, nx), dtype=np.float32)
            for s_idx in range(4):
                q_4[s_idx] = uniq_qs[s_idx][1]
            out["q_soil"] = q_4
        else:
            q_4 = np.empty((4, ny, nx), dtype=np.float32)
            q_4[0] = uniq_qs[0][1]
            q_4[1] = uniq_qs[1][1]
            q_4[2] = (np.float32(0.45) * uniq_qs[1][1] + np.float32(0.55) * uniq_qs[2][1]).astype(np.float32)
            q_4[3] = uniq_qs[2][1]
            out["q_soil"] = q_4

    # Combine liquid + frozen soil water if ISOIL was present, then guard against GDPS liquid-only frozen soil collapse
    if "q_soil" in out:
        if q_soil_ice_arr is not None:
            out["q_soil"] = np.clip(out["q_soil"] + q_soil_ice_arr[None, :, :], 0.02, 0.60).astype(np.float32)
        if apply_cold_soil_floor and not is_ecmwf_vsw:
            out["q_soil"] = condition_cold_soil_moisture(
                out["q_soil"],
                out.get("land_mask", dst_land_mask),
                t_soil=out.get("t_soil"),
                snow_swe=out.get("snow_swe"),
                soil_type=soil_type if soil_type is not None else out.get("soil_type"),
                soil_avail=soil_avail,
                t2m=out.get("t2m"),
            )

    # Derive q2m from 2m dewpoint or RH if specific humidity wasn't present
    p_pa = np.full((ny, nx), 101325.0, dtype=np.float64) if p_sfc is None else np.clip(p_sfc.astype(np.float64), 30000.0, 110000.0)
    if "q2m" not in out and dpt2_arr is not None:
        td_c = np.clip(dpt2_arr - 273.15, -70.0, 45.0)
        es = 611.2 * np.exp(17.67 * td_c / np.maximum(30.0, td_c + 243.5))
        out["q2m"] = np.clip(0.62199 * es / np.maximum(1000.0, p_pa - es), 0.0, 0.035).astype(np.float32)
    elif "q2m" not in out and rh2_arr is not None and "t2m" in out:
        t_c = out["t2m"].astype(np.float64) - 273.15
        rh = np.clip(rh2_arr, 0.0, 100.0) * 0.01
        es = 611.2 * np.exp(17.67 * t_c / np.maximum(30.0, t_c + 243.5))
        ev = np.minimum(0.5 * p_pa, rh * es)
        out["q2m"] = np.clip(0.62199 * ev / np.maximum(1000.0, p_pa - ev), 0.0, 0.035).astype(np.float32)

    # 10m Earth-relative winds — prefer Cartesian 10u/10v (rotated to Earth-relative if
    # uvRelativeToGrid==1), or convert native (ws, wd) to Cartesian (u, v) BEFORE regridding so
    # scalar interpolation never averages WDIR across the 360/0 North seam!

    if raw_u10_da is not None and raw_v10_da is not None:
        u_vals = np.asarray(raw_u10_da.values, dtype=np.float64)
        v_vals = np.asarray(raw_v10_da.values, dtype=np.float64)
        while u_vals.ndim > 2:
            u_vals = u_vals[0]
        while v_vals.ndim > 2:
            v_vals = v_vals[0]
        slat_w = np.asarray(raw_u10_da["latitude"].values, dtype=np.float64)
        slon_w = ((np.asarray(raw_u10_da["longitude"].values, dtype=np.float64) + 180.0) % 360.0) - 180.0
        uv_grid_rel = int(raw_u10_da.attrs.get("GRIB_uvRelativeToGrid", 0)) == 1
        if uv_grid_rel and slat_w.ndim == 2 and u_vals.shape == v_vals.shape == slat_w.shape:
            u_vals, v_vals = rotate_grid_winds_to_earth(u_vals, v_vals, slat_w, slon_w)
        u_rg = _regrid_2d(_ArrProxy(u_vals, raw_u10_da))
        v_rg = _regrid_2d(_ArrProxy(v_vals, raw_v10_da))
        if u_rg is not None and v_rg is not None:
            out["u10m"] = u_rg.astype(np.float32)
            out["v10m"] = v_rg.astype(np.float32)
    elif raw_ws10_da is not None and raw_wd10_da is not None:
        ws_vals = np.asarray(raw_ws10_da.values, dtype=np.float64)
        wd_vals = np.asarray(raw_wd10_da.values, dtype=np.float64)
        while ws_vals.ndim > 2:
            ws_vals = ws_vals[0]
        while wd_vals.ndim > 2:
            wd_vals = wd_vals[0]
        if ws_vals.shape == wd_vals.shape:
            rad_nat = np.deg2rad(wd_vals)
            u_nat = -ws_vals * np.sin(rad_nat)
            v_nat = -ws_vals * np.cos(rad_nat)
            u_rg = _regrid_2d(_ArrProxy(u_nat, raw_ws10_da))
            v_rg = _regrid_2d(_ArrProxy(v_nat, raw_ws10_da))
            if u_rg is not None and v_rg is not None:
                out["u10m"] = u_rg.astype(np.float32)
                out["v10m"] = v_rg.astype(np.float32)

    # Coastline-preserving water-only interpolation for SST & sea/lake ice cover.
    # For drivers without a separate WTMP field (e.g. GFS 0.25-deg, ECMWF IFS), derive ocean/lake SST
    # cleanly from native TMP/SKT:surface masked strictly to water pixels (LAND < 0.5) so land never
    # contaminates coastlines. When sea-ice concentration (ci/icec) is absent but sea-ice thickness
    # (sithick, e.g. ECMWF IFS 0p25) is present, derive ice fraction via linear ramp over 0..0.15 m.
    if raw_ice_da is None and raw_sithick_da is not None:
        sith_vals = np.asarray(raw_sithick_da.values, dtype=np.float64)
        while sith_vals.ndim > 2:
            sith_vals = sith_vals[0]
        if sith_vals.ndim == 2:
            ice_from_thick = np.where(
                np.isfinite(sith_vals) & (sith_vals > 0.0),
                np.clip(sith_vals / 0.15, 0.0, 1.0),
                0.0,
            )
            raw_ice_da = _ArrProxy(ice_from_thick, raw_sithick_da)

    use_tskin_as_sst = (raw_sst_da is None and raw_tskin_da is not None and raw_land_da is not None)
    if raw_sst_da is not None or use_tskin_as_sst or raw_ice_da is not None:
        sst_src_da = raw_sst_da if raw_sst_da is not None else (raw_tskin_da if use_tskin_as_sst else None)
        ref_da = sst_src_da if sst_src_da is not None else raw_ice_da
        slat = np.asarray(ref_da["latitude"].values, dtype=np.float64)
        slon = ((np.asarray(ref_da["longitude"].values, dtype=np.float64) + 180.0) % 360.0) - 180.0
        # For rectilinear global grids (e.g. 0.1-deg 1801x3600), crop 1D lat/lon to dst bbox + 2 deg margin
        # BEFORE materializing 2D meshgrids and float64 SST/land/ice arrays!
        crop_j: np.ndarray | None = None
        crop_i: np.ndarray | None = None
        if slat.ndim == 1 and slon.ndim == 1:
            j_in = np.where((slat >= float(np.min(q_lat)) - 2.0) & (slat <= float(np.max(q_lat)) + 2.0))[0]
            i_in = np.where((slon >= float(np.min(q_lon)) - 2.0) & (slon <= float(np.max(q_lon)) + 2.0))[0]
            if j_in.size > 0 and i_in.size > 0:
                crop_j = j_in
                crop_i = i_in
                slat_c = slat[crop_j]
                slon_c = slon[crop_i]
                s2_lat, s2_lon = np.meshgrid(slon_c, slat_c)[::-1]
            else:
                s2_lat, s2_lon = np.meshgrid(slon, slat)[::-1]
        else:
            s2_lat, s2_lon = slat, slon

        def _extract_cropped_2d(da_obj: Any) -> np.ndarray:
            arr_raw = np.asarray(da_obj.values)
            while arr_raw.ndim > 2:
                arr_raw = arr_raw[0]
            if crop_j is not None and crop_i is not None and arr_raw.shape == (slat.size, slon.size):
                return np.asarray(arr_raw[crop_j, :][:, crop_i], dtype=np.float64)
            return np.asarray(arr_raw, dtype=np.float64)

        has_sst = False
        if sst_src_da is not None:
            sst_raw = _extract_cropped_2d(sst_src_da)
            if np.any(np.isfinite(sst_raw)) and float(np.nanmedian(sst_raw)) < 150.0:
                sst_raw = sst_raw + 273.15
            if raw_land_da is not None:
                land_raw = _extract_cropped_2d(raw_land_da)
                if land_raw.shape == sst_raw.shape:
                    if np.any(np.isfinite(land_raw)) and float(np.nanmax(land_raw)) > 1.5:
                        land_raw = land_raw * 0.01
                    masked_water = np.where(np.isfinite(land_raw) & (land_raw < 0.5), sst_raw, np.nan)
                    if np.any(np.isfinite(masked_water)):
                        sst_raw = masked_water
                        has_sst = True
                    elif not use_tskin_as_sst:
                        has_sst = bool(np.any(np.isfinite(sst_raw)))
            elif not use_tskin_as_sst:
                has_sst = bool(np.any(np.isfinite(sst_raw)))
        else:
            sst_raw = np.full(s2_lat.shape, 277.0, dtype=np.float64)
        if raw_ice_da is not None:
            ice_raw = _extract_cropped_2d(raw_ice_da)
            if np.any(np.isfinite(ice_raw)) and float(np.nanmax(ice_raw)) > 1.5:
                ice_raw = ice_raw * 0.01
            ice_raw = np.clip(ice_raw, 0.0, 1.0)
        else:
            ice_raw = np.zeros(s2_lat.shape, dtype=np.float64)

        if has_sst:
            # Clamp water SST under sea-ice (ice_raw > 0.1) to seawater freezing (271.35 K)
            # whenever NaN or sub-freezing pack-ice skin temp (< 271.35 K) so coastline_preserving_lake_interp
            # never drops pack-ice pixels or pulls warm southern SST into frozen Arctic/Hudson Bay!
            if raw_ice_da is not None and ice_raw.shape == s2_lat.shape:
                sst_raw = np.where((ice_raw > 0.1) & ((~np.isfinite(sst_raw)) | (sst_raw < 271.35)), 271.35, sst_raw)
            # Crop curvilinear grids (or uncropped rectilinear) to destination bbox + 2 deg margin before KDTree
            if crop_j is None:
                in_box = (
                    (s2_lat >= float(np.min(q_lat)) - 2.0) & (s2_lat <= float(np.max(q_lat)) + 2.0) &
                    (s2_lon >= float(np.min(q_lon)) - 2.0) & (s2_lon <= float(np.max(q_lon)) + 2.0)
                )
                sst_sub = np.where(in_box, sst_raw, np.nan) if np.any(in_box) else sst_raw
            else:
                sst_sub = sst_raw
            ice_sub = ice_raw if ice_raw.shape == s2_lat.shape else np.zeros_like(s2_lat)
            sst_i, ice_i = coastline_preserving_lake_interp(
                s2_lat, s2_lon, sst_sub, ice_sub, dst_lat, dst_lon, dst_land_mask,
                fallback_sst_k=277.5, local_tskin_k=out.get("t_skin"), max_water_dist_deg=0.50,
            )
            out["sst"] = sst_i
            if raw_ice_da is not None and ice_raw.shape == s2_lat.shape:
                out["ice_frac"] = ice_i
            elif raw_ice_da is not None:
                ice_arr = _regrid_2d(raw_ice_da)
                if ice_arr is not None:
                    if float(np.nanmax(ice_arr)) > 1.5:
                        ice_arr = ice_arr * 0.01
                    out["ice_frac"] = np.where(water, np.clip(ice_arr, 0.0, 1.0), 0.0).astype(np.float32)
        elif raw_ice_da is not None:
            ice_arr = _regrid_2d(raw_ice_da)
            if ice_arr is not None:
                if float(np.nanmax(ice_arr)) > 1.5:
                    ice_arr = ice_arr * 0.01
                out["ice_frac"] = np.where(water, np.clip(ice_arr, 0.0, 1.0), 0.0).astype(np.float32)

    for d in ds_list:
        try:
            d.close()
        except Exception:
            pass
    return out


def fetch_glsea_sst(
    cycle_utc: datetime,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    dst_land_mask: np.ndarray,
    raw_dir: Path,
    timeout: int = 20,
    fallback_sst_arr: np.ndarray | None = None,
    max_water_dist_deg: float = 0.06,
    return_valid_mask: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray] | None:
    """Fetch 1.3 km NOAA GLERL ACSPO GLSEA Great Lakes SST via ERDDAP (coastline-preserving).

    Clamps the ERDDAP lat/lon query strictly inside GLSEA_ACSPO_GCS's valid axis bounds
    ([38.90, 50.55] N, [-92.40, -75.90] E) so continental queries never trigger HTTP 404.
    When ``fallback_sst_arr`` is supplied, only water cells within ``max_water_dist_deg``
    (~6.7 km, covering 100% of Great Lakes + Lake St. Clair shorelines/bays) are patched,
    leaving inland lakes (Nipigon, Simcoe, Nipissing, Abitibi, Finger Lakes) untouched.
    """
    if _facade().requests is None or _facade().cKDTree is None:
        return None
    lat_min = max(_GLSEA_LAT_MIN, float(np.min(dst_lat)) - 0.25)
    lat_max = min(_GLSEA_LAT_MAX, float(np.max(dst_lat)) + 0.25)
    lon_min = max(_GLSEA_LON_MIN, float(np.min(dst_lon)) - 0.25)
    lon_max = min(_GLSEA_LON_MAX, float(np.max(dst_lon)) + 0.25)
    if lat_min >= lat_max or lon_min >= lon_max:
        return None

    now_utc = datetime.now(timezone.utc)
    cycle_aware = cycle_utc if cycle_utc.tzinfo is not None else cycle_utc.replace(tzinfo=timezone.utc)
    age_days = (now_utc - cycle_aware).total_seconds() / 86400.0
    if age_days > 7.0:
        time_sel = f"({cycle_aware.strftime('%Y-%m-%d')}T12:00:00Z)"
    else:
        time_sel = "(last)"

    dst_nc = raw_dir / f"glsea_acspo_sst_{cycle_aware.strftime('%Y%m%d')}.nc"
    bbox_q = f"[({lat_min:.2f}):({lat_max:.2f})][({lon_min:.2f}):({lon_max:.2f})]"
    url = f"{GLSEA_ERDDAP_BASE}?sst[{time_sel}]{bbox_q}"
    try:
        try:
            download_file(url, dst_nc, timeout=timeout, retries=2)
        except Exception:
            if time_sel != "(last)":
                url = f"{GLSEA_ERDDAP_BASE}?sst[(last)]{bbox_q}"
                download_file(url, dst_nc, timeout=timeout, retries=2)
            else:
                raise

        glsea_time_s: float | None = None
        if _facade().xr is not None:
            ds = _facade().xr.open_dataset(str(dst_nc))
            try:
                lat_1d = np.asarray(ds["latitude"].values if "latitude" in ds else ds["lat"].values, dtype=np.float64)
                lon_1d = np.asarray(ds["longitude"].values if "longitude" in ds else ds["lon"].values, dtype=np.float64)
                sst_raw = np.asarray(ds["sst"].values, dtype=np.float64)
                if "time" in ds:
                    t_vals = np.asarray(ds["time"].values).ravel()
                    if t_vals.size > 0:
                        if np.issubdtype(t_vals.dtype, np.datetime64):
                            glsea_time_s = float(t_vals[0].astype("datetime64[s]").astype(np.int64))
                        elif np.isfinite(float(t_vals[0])):
                            glsea_time_s = float(t_vals[0])
            finally:
                ds.close()
        else:
            from netCDF4 import Dataset as _NC4Dataset
            with _NC4Dataset(str(dst_nc), "r") as ds:
                lat_1d = np.asarray(ds.variables["latitude" if "latitude" in ds.variables else "lat"][:], dtype=np.float64)
                lon_1d = np.asarray(ds.variables["longitude" if "longitude" in ds.variables else "lon"][:], dtype=np.float64)
                sst_raw = np.asarray(ds.variables["sst"][:], dtype=np.float64)
                if "time" in ds.variables:
                    t_vals = np.asarray(ds.variables["time"][:], dtype=np.float64).ravel()
                    if t_vals.size > 0 and np.isfinite(t_vals[0]):
                        glsea_time_s = float(t_vals[0])

        if glsea_time_s is not None and glsea_time_s > 1.0e8:
            glsea_dt = datetime.fromtimestamp(glsea_time_s, tz=timezone.utc)
            lag_days = abs((cycle_aware - glsea_dt).total_seconds()) / 86400.0
            if lag_days > 30.0:
                print(
                    f"[echo-prep] Warning: GLSEA_ACSPO_GCS timestamp {glsea_dt.strftime('%Y-%m-%d')} "
                    f"is {lag_days:.0f} d from cycle {cycle_aware.strftime('%Y-%m-%d')}; skipping stale GLSEA patch",
                    flush=True,
                )
                return None

        while sst_raw.ndim > 2:
            sst_raw = sst_raw[0]
        if sst_raw.shape == (lon_1d.size, lat_1d.size) and sst_raw.shape != (lat_1d.size, lon_1d.size):
            sst_raw = sst_raw.T
        if sst_raw.shape != (lat_1d.size, lon_1d.size):
            print(
                f"[echo-prep] Warning: unexpected GLSEA SST shape {sst_raw.shape} vs "
                f"(lat={lat_1d.size}, lon={lon_1d.size}); skipping GLSEA patch",
                flush=True,
            )
            return None

        sst_raw = np.where((sst_raw > -5.0) & (sst_raw < 350.0), sst_raw, np.nan)
        if not np.any(np.isfinite(sst_raw)):
            print("[echo-prep] Warning: GLSEA_ACSPO_GCS returned no finite water pixels; using driver SST", flush=True)
            return None
        if float(np.nanmedian(sst_raw)) < 150.0:
            sst_raw = np.where((sst_raw > -5.0) & (sst_raw < 45.0), sst_raw + 273.15, np.nan)
        else:
            sst_raw = np.where((sst_raw > 268.0) & (sst_raw < 318.0), sst_raw, np.nan)
        if not np.any(np.isfinite(sst_raw)):
            return None

        s2_lon, s2_lat = np.meshgrid(lon_1d, lat_1d)
        res = coastline_preserving_lake_interp(
            s2_lat, s2_lon, sst_raw, np.zeros_like(sst_raw),
            dst_lat, dst_lon, dst_land_mask,
            fallback_sst_k=277.5,
            max_water_dist_deg=max_water_dist_deg,
            fallback_sst_arr=fallback_sst_arr,
            return_valid_mask=return_valid_mask,
        )
        if return_valid_mask:
            sst_out, _, patched_mask = res
            return sst_out, patched_mask
        sst_out, _ = res
        return sst_out
    except Exception as exc:
        print(f"[echo-prep] Warning: NOAA GLERL GLSEA_ACSPO_GCS fetch failed ({exc}); using driver SST", flush=True)
        return None


# High-resolution ocean SST & sea-ice mirrors (ordered by resolution & North American coverage)
RIOPS_SST_ICE_MIRRORS: tuple[str, ...] = (
    "https://dd.weather.gc.ca/model_riops/netcdf/forecast/polar_stereographic/2d",
    "https://hpfx.collab.science.gc.ca/{ymd}/WXO-DD/model_riops/netcdf/forecast/polar_stereographic/2d",
)
OSTIA_ERDDAP_MIRRORS: tuple[str, ...] = (
    "https://coastwatch.pfeg.noaa.gov/erddap/griddap/jplMURSST41.nc",
    "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.nc",
)


def _read_sst_ice_netcdf(
    nc_path: Path,
    sst_names: tuple[str, ...] = ("votemper", "analysed_sst", "sst", "TMP_SFC"),
    ice_names: tuple[str, ...] = ("iiceconc", "sea_ice_fraction", "ice", "ICEC_SFC"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Read (lat_2d, lon_2d, sst_k_2d, ice_frac_2d_or_None) from a downloaded SST/ice NetCDF file."""
    lat_arr = lon_arr = sst_raw = ice_raw = None
    if _facade().xr is not None:
        ds = _facade().xr.open_dataset(str(nc_path))
        try:
            for k in ("latitude", "lat", "nav_lat"):
                if k in ds:
                    lat_arr = np.asarray(ds[k].values, dtype=np.float64)
                    break
            for k in ("longitude", "lon", "nav_lon"):
                if k in ds:
                    lon_arr = np.asarray(ds[k].values, dtype=np.float64)
                    break
            for k in sst_names:
                if k in ds:
                    sst_raw = np.asarray(ds[k].values, dtype=np.float64)
                    break
            for k in ice_names:
                if k in ds:
                    ice_raw = np.asarray(ds[k].values, dtype=np.float64)
                    break
        finally:
            ds.close()
    else:
        from netCDF4 import Dataset as _NC4Dataset
        with _NC4Dataset(str(nc_path), "r") as ds:
            vs = ds.variables
            for k in ("latitude", "lat", "nav_lat"):
                if k in vs:
                    lat_arr = np.asarray(vs[k][:], dtype=np.float64)
                    break
            for k in ("longitude", "lon", "nav_lon"):
                if k in vs:
                    lon_arr = np.asarray(vs[k][:], dtype=np.float64)
                    break
            for k in sst_names:
                if k in vs:
                    sst_raw = np.asarray(vs[k][:], dtype=np.float64)
                    break
            for k in ice_names:
                if k in vs:
                    ice_raw = np.asarray(vs[k][:], dtype=np.float64)
                    break

    if lat_arr is None or lon_arr is None or sst_raw is None:
        return None
    while sst_raw.ndim > 2:
        sst_raw = sst_raw[0]
    if ice_raw is not None:
        while ice_raw.ndim > 2:
            ice_raw = ice_raw[0]
    if lat_arr.ndim == 1 and lon_arr.ndim == 1:
        if sst_raw.shape == (lon_arr.size, lat_arr.size) and sst_raw.shape != (lat_arr.size, lon_arr.size):
            sst_raw = sst_raw.T
            if ice_raw is not None:
                ice_raw = ice_raw.T
        lon_2d, lat_2d = np.meshgrid(lon_arr, lat_arr)
    else:
        lat_2d, lon_2d = lat_arr, lon_arr
    lon_2d = ((lon_2d + 180.0) % 360.0) - 180.0

    sst_clean = np.where((sst_raw > -5.0) & (sst_raw < 350.0), sst_raw, np.nan)
    if not np.any(np.isfinite(sst_clean)):
        return None
    if float(np.nanmedian(sst_clean)) < 150.0:
        sst_clean = np.where((sst_clean > -5.0) & (sst_clean < 45.0), sst_clean + 273.15, np.nan)
    else:
        sst_clean = np.where((sst_clean > 268.0) & (sst_clean < 318.0), sst_clean, np.nan)
    if not np.any(np.isfinite(sst_clean)):
        return None

    ice_clean: np.ndarray | None = None
    if ice_raw is not None and ice_raw.shape == sst_clean.shape:
        ice_v = np.where(np.isfinite(ice_raw) & (ice_raw >= 0.0) & (ice_raw <= 105.0), ice_raw, np.nan)
        if np.any(np.isfinite(ice_v)):
            if float(np.nanmax(ice_v)) > 1.5:
                ice_v = ice_v * 0.01
            ice_clean = np.clip(ice_v, 0.0, 1.0)
    return lat_2d, lon_2d, sst_clean, ice_clean


def fetch_riops_sst_ice(
    cycle_utc: datetime,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    dst_land_mask: np.ndarray,
    raw_dir: Path,
    *,
    fallback_sst_arr: np.ndarray | None = None,
    fallback_ice_arr: np.ndarray | None = None,
    timeout: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fetch ECCC RIOPS 1/12-deg (~6-9 km) ocean SST & sea-ice concentration (coastline-preserving)."""
    if _facade().cKDTree is None:
        return None
    cyc = cycle_utc.astimezone(timezone.utc) if cycle_utc.tzinfo is not None else cycle_utc.replace(tzinfo=timezone.utc)
    riops_hr = (cyc.hour // 6) * 6
    riops_dt = cyc.replace(hour=riops_hr, minute=0, second=0, microsecond=0)
    ymd = riops_dt.strftime("%Y%m%d")
    hh = f"{riops_hr:02d}"
    dst_nc = raw_dir / f"riops_sst_ice_{ymd}{hh}.nc"

    if not (dst_nc.exists() and dst_nc.stat().st_size > 1024):
        fname = f"{ymd}T{hh}Z_MSC_RIOPS_VOTEMPER_DBS-0.5m_PS5km_P000.nc"
        downloaded = False
        for mirror in RIOPS_SST_ICE_MIRRORS:
            url = f"{mirror.format(ymd=ymd)}/{hh}/000/{fname}"
            try:
                download_file(url, dst_nc, timeout=timeout, retries=1)
                downloaded = True
                break
            except Exception:
                continue
        if not downloaded:
            return None

    parsed = _read_sst_ice_netcdf(dst_nc)
    if parsed is None:
        return None
    s_lat, s_lon, s_sst, s_ice = parsed
    ice_in = s_ice if s_ice is not None else np.zeros_like(s_sst)
    sst_out, ice_out, patched = coastline_preserving_lake_interp(
        s_lat, s_lon, s_sst, ice_in,
        dst_lat, dst_lon, dst_land_mask,
        fallback_sst_k=278.0,
        max_water_dist_deg=0.20,
        fallback_sst_arr=fallback_sst_arr,
        return_valid_mask=True,
    )
    if s_ice is None and fallback_ice_arr is not None:
        ice_out = fallback_ice_arr.astype(np.float32, copy=True)
    elif fallback_ice_arr is not None:
        ice_out = np.where(patched, ice_out, fallback_ice_arr).astype(np.float32)
    return sst_out.astype(np.float32), np.clip(ice_out, 0.0, 1.0).astype(np.float32), patched


def fetch_rtg_ostia_sst_ice(
    cycle_utc: datetime,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    dst_land_mask: np.ndarray,
    raw_dir: Path,
    *,
    fallback_sst_arr: np.ndarray | None = None,
    fallback_ice_arr: np.ndarray | None = None,
    timeout: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fetch NOAA RTG / MUR / OISST high-res global ocean SST & sea-ice via ERDDAP mirrors."""
    if _facade().cKDTree is None:
        return None
    cyc = cycle_utc.astimezone(timezone.utc) if cycle_utc.tzinfo is not None else cycle_utc.replace(tzinfo=timezone.utc)
    lat_min = max(-89.5, float(np.min(dst_lat)) - 0.5)
    lat_max = min(89.5, float(np.max(dst_lat)) + 0.5)
    lon_min = max(-179.5, float(np.min(dst_lon)) - 0.5)
    lon_max = min(179.5, float(np.max(dst_lon)) + 0.5)
    ymd = cyc.strftime("%Y%m%d")
    dst_nc = raw_dir / f"rtg_ostia_sst_ice_{ymd}.nc"

    if not (dst_nc.exists() and dst_nc.stat().st_size > 1024):
        now_utc = datetime.now(timezone.utc)
        tsel = f"({cyc.strftime('%Y-%m-%d')}T09:00:00Z)" if (now_utc - cyc).total_seconds() > 7 * 86400 else "(last)"
        downloaded = False
        for mirror in OSTIA_ERDDAP_MIRRORS:
            if "jplMURSST41" in mirror:
                q = f"?analysed_sst[{tsel}][({lat_min:.2f}):5:({lat_max:.2f})][({lon_min:.2f}):5:({lon_max:.2f})],sea_ice_fraction[{tsel}][({lat_min:.2f}):5:({lat_max:.2f})][({lon_min:.2f}):5:({lon_max:.2f})]"
            else:
                q = f"?sst[{tsel}][(0.0)][({lat_min:.2f}):({lat_max:.2f})][({lon_min:.2f}):({lon_max:.2f})],ice[{tsel}][(0.0)][({lat_min:.2f}):({lat_max:.2f})][({lon_min:.2f}):({lon_max:.2f})]"
            try:
                download_file(mirror + q, dst_nc, timeout=timeout, retries=1)
                downloaded = True
                break
            except Exception:
                continue
        if not downloaded:
            return None

    parsed = _read_sst_ice_netcdf(dst_nc)
    if parsed is None:
        return None
    s_lat, s_lon, s_sst, s_ice = parsed
    ice_in = s_ice if s_ice is not None else np.zeros_like(s_sst)
    sst_out, ice_out, patched = coastline_preserving_lake_interp(
        s_lat, s_lon, s_sst, ice_in,
        dst_lat, dst_lon, dst_land_mask,
        fallback_sst_k=278.0,
        max_water_dist_deg=0.135,
        fallback_sst_arr=fallback_sst_arr,
        return_valid_mask=True,
    )
    if s_ice is None and fallback_ice_arr is not None:
        ice_out = fallback_ice_arr.astype(np.float32, copy=True)
    elif fallback_ice_arr is not None:
        ice_out = np.where(patched, ice_out, fallback_ice_arr).astype(np.float32)
    return sst_out.astype(np.float32), np.clip(ice_out, 0.0, 1.0).astype(np.float32), patched


def fetch_highres_sst_ice_cascade(
    cycle_utc: datetime,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    dst_land_mask: np.ndarray,
    raw_dir: Path,
    base_sst: np.ndarray,
    base_ice: np.ndarray,
    *,
    h_topo: np.ndarray | None = None,
    dx_km: float | None = None,
    is_continental: bool = False,
    timeout: int = 20,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Multi-source high-res SST & sea-ice cascade: ECCC RIOPS -> NOAA RTG/OSTIA -> GLSEA 1.3 km -> driver.

    Global marine products (`RIOPS`, `NOAA RTG/OSTIA/jplMURSST41`) are strictly gated to ocean &
    bridged sea-level tidal estuaries (`build_marine_water_mask`, `<= 15 km`) so `jplMURSST41`'s
    ocean-OI-prior inland lake values (`mask==5`) never contaminate non-GLSEA continental lakes!
    Returns `(sst_k, ice_frac, provenance)` with exact per-source cell counts and zero land bleed.
    """
    from static_geo import build_marine_water_mask

    # onto ALL cells with open-water tile (land_mask < 0.99) so fractional
    # coastal cells (0.50 <= lm < 0.99) receive real ocean/lake SST instead of the 277.5 K moat sentinel,
    # while keeping marine/lake/ice classification strictly on dominant water (land_mask < 0.5).
    lm_f = np.asarray(dst_land_mask, dtype=np.float32)
    water_dom = lm_f < 0.5
    water = lm_f < 0.99
    sst_cur = np.asarray(base_sst, dtype=np.float32).copy()
    ice_cur = np.clip(np.asarray(base_ice, dtype=np.float32).copy(), 0.0, 1.0)
    provenance: dict[str, Any] = {
        "sources": [],
        "riops_cells": 0,
        "rtg_ostia_cells": 0,
        "glsea_cells": 0,
        "driver_fallback_cells": int(np.sum(water)),
    }
    if not np.any(water):
        return sst_cur, ice_cur, provenance

    marine_water_dom = build_marine_water_mask(
        dst_land_mask, h_topo, lat=dst_lat, lon=dst_lon, dx_km=dx_km, max_coastal_dist_km=15.0
    )
    # Include fractional coastal land cells (0.50 <= lm < 0.99) adjacent to marine water for SST patching
    p_m = np.pad(marine_water_dom, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    marine_dil = (
        p_m[1:-1, 1:-1]
        | p_m[:-2, 1:-1] | p_m[2:, 1:-1] | p_m[1:-1, :-2] | p_m[1:-1, 2:]
        | p_m[:-2, :-2] | p_m[:-2, 2:] | p_m[2:, :-2] | p_m[2:, 2:]
    )
    marine_water = marine_water_dom | (water & (~water_dom) & marine_dil)
    marine_land_mask = np.where(marine_water, np.float32(0.0), np.float32(1.0))
    patched_any = np.zeros_like(water, dtype=bool)

    # ECCC RIOPS 1/12-deg ocean SST + sea-ice (marine water & coastal fringe)
    riops_res = None
    if np.any(marine_water):
        try:
            riops_res = _facade().fetch_riops_sst_ice(
                cycle_utc, dst_lat, dst_lon, marine_land_mask, raw_dir,
                fallback_sst_arr=sst_cur, fallback_ice_arr=ice_cur, timeout=timeout,
            )
        except Exception as exc:
            print(f"[echo-prep] Warning: RIOPS SST/ice skipped ({exc})", flush=True)
    if riops_res is not None:
        r_sst, r_ice, r_mask = riops_res
        use_r = marine_water & r_mask
        n_r = int(np.sum(use_r))
        if n_r > 0:
            sst_cur = np.where(use_r, r_sst, sst_cur).astype(np.float32)
            ice_cur = np.where(use_r & water_dom, r_ice, ice_cur).astype(np.float32)
            patched_any |= use_r
            provenance["riops_cells"] = n_r
            provenance["sources"].append("RIOPS_1_12deg")

    # NOAA RTG / OSTIA / MUR global ocean fallback for remaining unpatched MARINE water cells
    rem_marine = marine_water & (~patched_any)
    if np.any(rem_marine):
        rtg_res = None
        try:
            rtg_res = _facade().fetch_rtg_ostia_sst_ice(
                cycle_utc, dst_lat, dst_lon, marine_land_mask, raw_dir,
                fallback_sst_arr=sst_cur, fallback_ice_arr=ice_cur, timeout=timeout,
            )
        except Exception as exc:
            print(f"[echo-prep] Warning: NOAA RTG/OSTIA SST/ice skipped ({exc})", flush=True)
        if rtg_res is not None:
            o_sst, o_ice, o_mask = rtg_res
            use_o = rem_marine & o_mask
            n_o = int(np.sum(use_o))
            if n_o > 0:
                sst_cur = np.where(use_o, o_sst, sst_cur).astype(np.float32)
                ice_cur = np.where(use_o & water_dom, o_ice, ice_cur).astype(np.float32)
                patched_any |= use_o
                provenance["rtg_ostia_cells"] = n_o
                provenance["sources"].append("NOAA_RTG_OSTIA")

    # 1.3 km NOAA GLERL ACSPO GLSEA override over Great Lakes
    gl_box = (dst_lat >= 41.0) & (dst_lat <= 49.5) & (dst_lon >= -93.0) & (dst_lon <= -75.5)
    gl_water = water & gl_box
    if np.any(gl_water):
        try:
            if not is_continental:
                glsea_res = _facade().fetch_glsea_sst(
                    cycle_utc, dst_lat, dst_lon, dst_land_mask, raw_dir,
                    timeout=timeout, fallback_sst_arr=sst_cur, return_valid_mask=True,
                )
                if glsea_res is not None:
                    gl_sst, gl_mask = glsea_res
                    use_g = gl_water & gl_mask
                    n_g = int(np.sum(use_g))
                    if n_g > 0:
                        sst_cur = np.where(use_g, gl_sst, sst_cur).astype(np.float32)
                        patched_any |= use_g
                        provenance["glsea_cells"] = n_g
                        provenance["sources"].append("GLSEA_1p3km")
            else:
                jj_gl, ii_gl = np.where(gl_water)
                j0g, j1g = int(jj_gl.min()), int(jj_gl.max()) + 1
                i0g, i1g = int(ii_gl.min()), int(ii_gl.max()) + 1
                glsea_res = _facade().fetch_glsea_sst(
                    cycle_utc,
                    dst_lat[j0g:j1g, i0g:i1g],
                    dst_lon[j0g:j1g, i0g:i1g],
                    dst_land_mask[j0g:j1g, i0g:i1g],
                    raw_dir,
                    timeout=timeout,
                    fallback_sst_arr=sst_cur[j0g:j1g, i0g:i1g],
                    return_valid_mask=True,
                )
                if glsea_res is not None:
                    gl_sub, gl_m_sub = glsea_res
                    use_sub = gl_water[j0g:j1g, i0g:i1g] & gl_m_sub
                    n_g = int(np.sum(use_sub))
                    if n_g > 0:
                        sst_cur[j0g:j1g, i0g:i1g] = np.where(use_sub, gl_sub, sst_cur[j0g:j1g, i0g:i1g]).astype(np.float32)
                        patched_any[j0g:j1g, i0g:i1g] |= use_sub
                        provenance["glsea_cells"] = n_g
                        provenance["sources"].append("GLSEA_1p3km")
        except Exception as exc:
            print(f"[echo-prep] Warning: GLSEA SST patch skipped ({exc})", flush=True)

    provenance["driver_fallback_cells"] = int(np.sum(water & (~patched_any)))
    if not provenance["sources"]:
        provenance["sources"].append("DRIVER_BASELINE")
    return sst_cur, np.where(water_dom, np.clip(ice_cur, 0.0, 1.0), 0.0).astype(np.float32), provenance
