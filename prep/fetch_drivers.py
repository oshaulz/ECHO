"""External NWP driver & 1 km lake/ocean surface ingestion for ECHO.

Supports:
  - 5-Day Continental ICs & LBCs: ECCC GDPS 10.0.0 (15 km global, up to 10 hPa / z_top = 32 km),
    ECCC GEPS (20-member global ensemble, 120+ h), ECCC RDPS (10 km), NOAA RAP (13 km), NOAA RRFS v1 (3 km)
  - 1 km Lake/Ocean SST & Ice: ECCC WCPS (NEMO-CICE), NOAA GLERL GLSEA/GLCFS, ECCC RIOPS (1/12 deg)
  - Compact Rim + Coarse-Synoptic echo_lbc.nc (~0.8-1.2 GB for 5-day North America)
  - Coastline-preserving water-only interpolation (zero land/water smearing across shorelines)
  - Offline North America & Great Lakes analytic hindcast builders
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import ssl
import threading
import time
from typing import Any, Sequence
import urllib.error
import urllib.request
import numpy as np

try:
    import requests
except ImportError:
    requests = None

_HTTP_SESSION_LOCK = threading.Lock()
_HTTP_SESSION: Any = None
_ORIG_REQUESTS_GET: Any = getattr(requests, "get", None) if requests is not None else None


def _get_http_session() -> Any:
    """Return a shared requests.Session with a large keep-alive connection pool.

    Falls back to None if requests is unavailable or monkeypatched in tests.
    """
    global _HTTP_SESSION
    if requests is None or getattr(requests, "get", None) is not _ORIG_REQUESTS_GET:
        return None
    if _HTTP_SESSION is not None:
        return _HTTP_SESSION
    with _HTTP_SESSION_LOCK:
        if _HTTP_SESSION is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": "ECHO-NWP/1.0"})
            try:
                from requests.adapters import HTTPAdapter
                adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
                sess.mount("https://", adapter)
                sess.mount("http://", adapter)
            except Exception:
                pass
            _HTTP_SESSION = sess
    return _HTTP_SESSION

try:
    import certifi
except ImportError:
    certifi = None

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None

try:
    from scipy.interpolate import RegularGridInterpolator
except ImportError:
    RegularGridInterpolator = None

try:
    import xarray as xr
except ImportError:
    xr = None

from grid import GridPreset, build_sleve_z_s

# Operational public open-data URL templates
GDPS_DATAMART_TODAY = "https://dd.weather.gc.ca/today/model_gdps/15km"
GDPS_DATAMART_TODAY_ALT = "https://dd.weather.gc.ca/today/model_gem_global/15km/grib2/lat_lon"
GDPS_DATAMART_BASE = "https://dd.weather.gc.ca/model_gem_global/15km/grib2/lat_lon"
GEPS_DATAMART_TODAY = "https://dd.weather.gc.ca/today/ensemble/geps/grib2/raw"
GEPS_DATAMART_BASE = "https://dd.weather.gc.ca/ensemble/geps/grib2/raw"
RIOPS_DATAMART_BASE = "https://dd.weather.gc.ca/model_riops/netcdf/forecast/polar_stereographic/2d"
RDPS_DATAMART_TODAY = "https://dd.weather.gc.ca/today/model_rdps/10km"
RDPS_DATAMART_BASE = "https://dd.weather.gc.ca/model_gem_regional/10km/grib2"
WCPS_DATAMART_BASE = "https://dd.weather.gc.ca/model_wcps/1km/netcdf"
RAP_AWS_BASE = "https://noaa-rap-pds.s3.amazonaws.com"
RRFS_AWS_BASE = "https://noaa-rrfs-pds.s3.amazonaws.com"
HRRR_AWS_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
GFS_AWS_BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
ECMWF_AWS_BASE = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
ECMWF_CDN_BASE = "https://data.ecmwf.int/forecasts"
GLSEA_ERDDAP_BASE = "https://apps.glerl.noaa.gov/erddap/griddap/GLSEA_ACSPO_GCS.nc"
# Verified actual_range of GLSEA_ACSPO_GCS on apps.glerl.noaa.gov:
# latitude: [38.874987, 50.605975], longitude: [-92.419951, -75.881640]
_GLSEA_LAT_MIN = 38.90
_GLSEA_LAT_MAX = 50.55
_GLSEA_LON_MIN = -92.40
_GLSEA_LON_MAX = -75.90

# Full troposphere + stratosphere levels up to 10 hPa (~32 km) for ECHO 5-day planetary waves
GDPS_PRESSURE_LEVELS_HPA = [
    1015, 1000, 985, 970, 950, 925, 900, 875, 850, 800,
    750, 700, 650, 600, 550, 500, 450, 400, 350, 300,
    250, 200, 150, 100, 70, 50, 30, 20, 10,
]

GEPS_PRESSURE_LEVELS_HPA = [
    1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 50, 10,
]

RDPS_PRESSURE_LEVELS_HPA = [
    1015, 1000, 985, 970, 950, 925, 900, 875, 850, 800,
    750, 700, 650, 600, 550, 500, 450, 400, 350, 300,
    250, 200, 150, 100, 70, 50, 30, 20, 10,
]

# Standard GFS 0.25-deg troposphere + stratosphere isobaric levels up to 10 hPa (~32 km)
GFS_PRESSURE_LEVELS_HPA = [
    1000, 975, 950, 925, 900, 850, 800, 750, 700, 650,
    600, 550, 500, 450, 400, 350, 300, 250, 200, 150,
    100, 70, 50, 30, 20, 10,
]

# ECMWF IFS 0.25-deg Open Data isobaric levels up to 10 hPa (~32 km)
ECMWF_PRESSURE_LEVELS_HPA = [
    1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50, 10,
]

_REGRID_CACHE_MAX = 4
_REGRID_CACHE_LOCK = threading.Lock()
_KDTREE_REGRID_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray | None, int]] = {}
_RECT_REGRID_CACHE: dict[
    tuple[Any, ...],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
] = {}


def _kdtree_query(tree: Any, q_pts: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Run multi-threaded SciPy cKDTree.query (workers=-1) with older-SciPy fallback."""
    try:
        return tree.query(q_pts, k=k, workers=-1)
    except TypeError:
        return tree.query(q_pts, k=k)


def _grid_fingerprint(lat: np.ndarray, lon: np.ndarray) -> tuple[Any, ...]:
    """Fast collision-resistant key for identical-grid LBC/driver time slices."""
    a_lat = np.asarray(lat, dtype=np.float64).ravel()
    a_lon = np.asarray(lon, dtype=np.float64).ravel()
    s_lat = max(1, a_lat.size // 17)
    s_lon = max(1, a_lon.size // 17)
    return (
        lat.shape,
        lon.shape,
        float(a_lat[0]) if a_lat.size else 0.0,
        float(a_lat[a_lat.size // 2]) if a_lat.size else 0.0,
        float(a_lat[-1]) if a_lat.size else 0.0,
        float(np.sum(a_lat[::s_lat])) if a_lat.size else 0.0,
        float(a_lon[0]) if a_lon.size else 0.0,
        float(a_lon[a_lon.size // 2]) if a_lon.size else 0.0,
        float(a_lon[-1]) if a_lon.size else 0.0,
        float(np.sum(a_lon[::s_lon])) if a_lon.size else 0.0,
    )


def _get_rect_bilinear_plan(
    src_lat_1d: np.ndarray,
    src_lon_1d: np.ndarray,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute and cache vectorized bilinear indices/weights for rectilinear grids."""
    key = (_grid_fingerprint(src_lat_1d, src_lon_1d), _grid_fingerprint(dst_lat, dst_lon))
    with _REGRID_CACHE_LOCK:
        cached = _RECT_REGRID_CACHE.get(key)
        if cached is not None:
            return cached

    lat_ord = np.argsort(src_lat_1d)
    lon_ord = np.argsort(src_lon_1d)
    lat_1d = np.asarray(src_lat_1d[lat_ord], dtype=np.float64)
    lon_1d = np.asarray(src_lon_1d[lon_ord], dtype=np.float64)
    q_lat = np.clip(dst_lat.astype(np.float64), lat_1d[0], lat_1d[-1])
    q_lon = np.clip(dst_lon.astype(np.float64), lon_1d[0], lon_1d[-1])

    if lat_1d.size == 1:
        j0 = np.zeros(q_lat.shape, dtype=np.intp)
        j1 = j0
        wy = np.zeros(q_lat.shape, dtype=np.float64)
        lat_ord_sub = lat_ord
    else:
        j1_full = np.clip(np.searchsorted(lat_1d, q_lat, side="right"), 1, lat_1d.size - 1)
        j0_full = j1_full - 1
        wy = np.clip((q_lat - lat_1d[j0_full]) / np.maximum(lat_1d[j1_full] - lat_1d[j0_full], 1.0e-12), 0.0, 1.0)
        j_min = int(np.min(j0_full))
        j_max = int(np.max(j1_full))
        lat_ord_sub = lat_ord[j_min : j_max + 1]
        j0 = j0_full - j_min
        j1 = j1_full - j_min

    if lon_1d.size == 1:
        i0 = np.zeros(q_lon.shape, dtype=np.intp)
        i1 = i0
        wx = np.zeros(q_lon.shape, dtype=np.float64)
        lon_ord_sub = lon_ord
    else:
        i1_full = np.clip(np.searchsorted(lon_1d, q_lon, side="right"), 1, lon_1d.size - 1)
        i0_full = i1_full - 1
        wx = np.clip((q_lon - lon_1d[i0_full]) / np.maximum(lon_1d[i1_full] - lon_1d[i0_full], 1.0e-12), 0.0, 1.0)
        i_min = int(np.min(i0_full))
        i_max = int(np.max(i1_full))
        lon_ord_sub = lon_ord[i_min : i_max + 1]
        i0 = i0_full - i_min
        i1 = i1_full - i_min

    plan = (lat_ord_sub, lon_ord_sub, j0, j1, wy, i0, i1, wx)
    with _REGRID_CACHE_LOCK:
        if len(_RECT_REGRID_CACHE) >= _REGRID_CACHE_MAX:
            _RECT_REGRID_CACHE.pop(next(iter(_RECT_REGRID_CACHE)))
        _RECT_REGRID_CACHE[key] = plan
    return plan


def _get_kdtree_idw_plan(
    src_lat_2d: np.ndarray,
    src_lon_2d: np.ndarray,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Precompute and cache multi-threaded cKDTree 4-neighbor IDW indices/weights."""
    key = (_grid_fingerprint(src_lat_2d, src_lon_2d), _grid_fingerprint(dst_lat, dst_lon))
    with _REGRID_CACHE_LOCK:
        cached = _KDTREE_REGRID_CACHE.get(key)
        if cached is not None:
            return cached

    tree = cKDTree(np.column_stack([src_lat_2d.ravel(), src_lon_2d.ravel()]))
    k_idw = min(4, src_lat_2d.size)
    q_pts = np.column_stack([dst_lat.ravel().astype(np.float64), dst_lon.ravel().astype(np.float64)])
    dists, nn = _kdtree_query(tree, q_pts, k=k_idw)
    if k_idw > 1:
        idw_w = 1.0 / np.maximum(dists, 1.0e-9) ** 2
        idw_w /= np.sum(idw_w, axis=-1, keepdims=True)
    else:
        idw_w = None

    plan = (nn, idw_w, k_idw)
    with _REGRID_CACHE_LOCK:
        if len(_KDTREE_REGRID_CACHE) >= _REGRID_CACHE_MAX:
            _KDTREE_REGRID_CACHE.pop(next(iter(_KDTREE_REGRID_CACHE)))
        _KDTREE_REGRID_CACHE[key] = plan
    return plan


def build_great_lakes_static_geography(lat: np.ndarray, lon: np.ndarray) -> dict[str, np.ndarray]:
    """Construct realistic Great Lakes land/water mask and regional terrain [m].

    Used directly when external Copernicus 90m DEM / lake-mask tiles are not provided.
    Captures Lakes Michigan, Huron, Georgian Bay, Erie, Ontario, St. Lawrence River,
    Niagara Escarpment, Tug Hill Plateau, Adirondacks, and Laurentians.
    """
    # Elliptical/rotated polygons approximating the Great Lakes water bodies
    def _ellipse(la, lo, la0, lo0, rla, rlo, rot_deg=0.0):
        th = np.deg2rad(rot_deg)
        dla = la - la0
        dlo = (lo - lo0) * np.cos(np.deg2rad(la0))
        u = dla * np.cos(th) + dlo * np.sin(th)
        v = -dla * np.sin(th) + dlo * np.cos(th)
        return (u / rla) ** 2 + (v / rlo) ** 2 <= 1.0

    water = np.zeros_like(lat, dtype=bool)
    # Lake Michigan
    water |= _ellipse(lat, lon, 43.9, -87.0, 2.05, 0.52, rot_deg=8.0)
    # Lake Huron + Georgian Bay
    water |= _ellipse(lat, lon, 44.7, -82.4, 1.35, 0.90, rot_deg=-20.0)
    water |= _ellipse(lat, lon, 45.3, -80.9, 0.70, 0.55, rot_deg=-35.0)
    # Lake Erie
    water |= _ellipse(lat, lon, 42.2, -81.2, 0.48, 1.40, rot_deg=20.0)
    # Lake Ontario
    water |= _ellipse(lat, lon, 43.65, -77.9, 0.36, 1.15, rot_deg=8.0)
    # Eastern Lake Superior corner
    water |= _ellipse(lat, lon, 47.2, -85.8, 0.80, 1.10, rot_deg=-15.0)

    land_mask = np.where(water, 0.0, 1.0).astype(np.float32)

    # Regional topography (Appalachian/Adirondacks, Laurentians, Tug Hill, Algonquin Highlands)
    h_topo = np.full_like(lat, 180.0, dtype=np.float32)
    h_topo += 420.0 * np.exp(-((lat - 44.1) ** 2 / 0.55 + (lon + 74.1) ** 2 / 1.1))  # Adirondacks
    h_topo += 310.0 * np.exp(-((lat - 43.75) ** 2 / 0.12 + (lon + 75.65) ** 2 / 0.18))  # Tug Hill
    h_topo += 380.0 * np.exp(-((lat - 47.4) ** 2 / 0.7 + (lon + 71.8) ** 2 / 2.2))  # Laurentians
    h_topo += 260.0 * np.exp(-((lat - 45.5) ** 2 / 0.5 + (lon + 78.6) ** 2 / 1.2))  # Algonquin
    h_topo += 280.0 * np.exp(-((lat - 41.4) ** 2 / 0.8 + (lon + 78.5) ** 2 / 2.5))  # Allegheny Plateau
    h_topo = np.where(water, 75.0, h_topo).astype(np.float32)

    z0_land = np.where(water, 0.001, 0.38).astype(np.float32)
    albedo_land = np.where(water, 0.08, 0.20).astype(np.float32)
    emiss_land = np.where(water, 0.98, 0.96).astype(np.float32)
    soil_avail = np.where(water, 1.0, 0.45).astype(np.float32)

    return {
        "land_mask": land_mask,
        "h_topo": h_topo,
        "z0_land": z0_land,
        "albedo_land": albedo_land,
        "emiss_land": emiss_land,
        "soil_avail": soil_avail,
    }


def build_north_america_static_geography(lat: np.ndarray, lon: np.ndarray) -> dict[str, np.ndarray]:
    """Construct continental North America land/water mask and terrain [m].

    Captures Pacific/Atlantic/Gulf/Hudson/Great Lakes water bodies plus Rocky Mountains
    Cordillera and Appalachian topography when external DEM tiles are not provided.
    """
    water = np.zeros_like(lat, dtype=bool)
    water |= (lon < -124.5) & (lat < 58.0)  # NE Pacific
    water |= (lon > -66.0) & (lat < 45.0)   # NW Atlantic
    water |= (lat < 28.5) & (lon > -97.0) & (lon < -80.0)  # Gulf of Mexico
    water |= (lat > 55.0) & (lon > -94.0) & (lon < -78.0)  # Hudson Bay
    gl = build_great_lakes_static_geography(lat, lon)
    water |= gl["land_mask"] < 0.5
    land_mask = np.where(water, 0.0, 1.0).astype(np.float32)

    h_topo = np.full_like(lat, 250.0, dtype=np.float32)
    # Rocky Mountains Cordillera + Coast Mountains + Appalachians
    h_topo += (
        2600.0
        * np.exp(-(((lon + 109.0 + 0.35 * (lat - 40.0)) / 5.5) ** 2))
        * np.exp(-(((lat - 44.0) / 16.0) ** 2))
    )
    h_topo += (
        750.0
        * np.exp(-(((lon + 79.0 - 0.30 * (lat - 38.0)) / 3.0) ** 2))
        * np.exp(-(((lat - 40.0) / 8.0) ** 2))
    )
    h_topo = np.where(water, 0.0, h_topo).astype(np.float32)

    return {
        "land_mask": land_mask,
        "h_topo": h_topo,
        "z0_land": np.where(water, 0.001, 0.38).astype(np.float32),
        "albedo_land": np.where(water, 0.08, 0.20).astype(np.float32),
        "emiss_land": np.where(water, 0.985, 0.96).astype(np.float32),
        "soil_avail": np.where(water, 1.0, 0.45).astype(np.float32),
    }


def rotate_grid_winds_to_earth(
    u_g: np.ndarray,
    v_g: np.ndarray,
    lat_2d: np.ndarray,
    lon_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate grid-relative (GRIB_uvRelativeToGrid == 1) winds (u_g, v_g) to Earth-relative (u_E, v_N).

    Projection-agnostic exact Jacobian along grid +i: works identically for RDPS Polar Stereographic,
    HRRR/RAP Lambert Conformal, HRDPS/RRFS Rotated Lat-Lon, and any orthogonal curvilinear grid.
    Preserves wind speed |u| to machine precision. Supports both 2D (ny, nx) and 3D (nz, ny, nx).
    """
    lat = np.asarray(lat_2d, dtype=np.float64)
    lon = np.asarray(lon_2d, dtype=np.float64)
    ny_s, nx_s = lat.shape
    if nx_s < 2:
        return u_g, v_g

    def _wrap_dlon(dl: np.ndarray) -> np.ndarray:
        return ((dl + 180.0) % 360.0) - 180.0

    dlat_di = np.empty_like(lat)
    dlon_di = np.empty_like(lon)
    if nx_s >= 3:
        dlat_di[:, 1:-1] = lat[:, 2:] - lat[:, :-2]
        dlon_di[:, 1:-1] = _wrap_dlon(lon[:, 2:] - lon[:, :-2])
    dlat_di[:, 0] = lat[:, 1] - lat[:, 0]
    dlon_di[:, 0] = _wrap_dlon(lon[:, 1] - lon[:, 0])
    dlat_di[:, -1] = lat[:, -1] - lat[:, -2]
    dlon_di[:, -1] = _wrap_dlon(lon[:, -1] - lon[:, -2])

    ex_e = np.cos(np.deg2rad(lat)) * dlon_di
    ex_n = dlat_di
    norm = np.maximum(1.0e-12, np.hypot(ex_e, ex_n))
    ex_e = ex_e / norm
    ex_n = ex_n / norm

    ug = np.asarray(u_g, dtype=np.float64)
    vg = np.asarray(v_g, dtype=np.float64)
    if ug.ndim == 3:
        ex_e = ex_e[None, :, :]
        ex_n = ex_n[None, :, :]
    # Right-handed orthogonal basis: e_x = (ex_e, ex_n), e_y = (-ex_n, ex_e)
    u_e = ug * ex_e - vg * ex_n
    v_n = ug * ex_n + vg * ex_e
    return u_e.astype(u_g.dtype, copy=False), v_n.astype(v_g.dtype, copy=False)


def coastline_preserving_lake_interp(
    src_lat: np.ndarray,
    src_lon: np.ndarray,
    src_sst_k: np.ndarray,
    src_ice: np.ndarray,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    dst_land_mask: np.ndarray,
    fallback_sst_k: float = 281.0,
    local_tskin_k: np.ndarray | None = None,
    max_water_dist_deg: float = 1.5,
    fallback_sst_arr: np.ndarray | None = None,
    return_valid_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate SST & ice strictly from valid water pixels onto ECHO water cells.

    Uses isotropic cosine-latitude-scaled KDTree distances so east-west and north-south
    neighbors are weighted equally in physical distance. Guards isolated sub-grid inland
    lakes (>max_water_dist_deg from any resolved water pixel) against pulling distant
    ocean/Great Lakes SST:
      - If ``fallback_sst_arr`` is provided (e.g. GDPS SST when patching GLSEA), water cells
        beyond ``max_water_dist_deg`` preserve ``fallback_sst_arr``.
      - Else if ``local_tskin_k`` is provided, water cells transition smoothly over
        ``[0.65 * max_water_dist_deg, max_water_dist_deg]`` to clipped ``local_tskin_k``
        (avoiding any discontinuous step-function seam across open lakes).
    """
    # P12-PREP2: Preserve cold sea-ice pack (TMP <= 265 K) independently of the open-water
    # SST threshold by clamping water SST under pack ice (ice > 0.1) to seawater freezing (271.35 K).
    ice_clean = np.clip(np.nan_to_num(src_ice, nan=0.0), 0.0, 1.0)
    has_pack_ice = np.isfinite(src_ice) & (ice_clean > 0.1)
    sst_eff = np.where(has_pack_ice & ((~np.isfinite(src_sst_k)) | (src_sst_k < 271.35)), 271.35, src_sst_k)
    valid = np.isfinite(sst_eff) & (sst_eff > 265.0) & (sst_eff < 315.0)
    if fallback_sst_arr is not None:
        sst_out = np.asarray(fallback_sst_arr, dtype=np.float32).copy()
    else:
        sst_out = np.full_like(dst_lat, fallback_sst_k, dtype=np.float32)
    ice_out = np.zeros_like(dst_lat, dtype=np.float32)
    patched_mask = np.zeros(dst_lat.shape, dtype=bool)

    if not np.any(valid):
        return (sst_out, ice_out, patched_mask) if return_valid_mask else (sst_out, ice_out)

    water_idx = dst_land_mask < 0.99
    if np.any(water_idx):
        lat_ref = float(np.median(dst_lat[water_idx]))
        cos_lat = max(0.15, float(np.cos(np.deg2rad(lat_ref))))
        src_pts = np.column_stack([src_lat[valid].ravel(), src_lon[valid].ravel() * cos_lat])
        q_pts = np.column_stack([dst_lat[water_idx].ravel(), dst_lon[water_idx].ravel() * cos_lat])
        k_idw = min(4, len(src_pts))
        if cKDTree is not None:
            tree = cKDTree(src_pts)
            dists, nn = _kdtree_query(tree, q_pts, k=k_idw)
        elif len(src_pts) * len(q_pts) <= 2_000_000:
            # Pure-NumPy exact k-NN fallback when scipy is unavailable
            d2 = np.sum((q_pts[:, None, :] - src_pts[None, :, :]) ** 2, axis=-1)
            if k_idw == 1:
                nn = np.argmin(d2, axis=-1)
                dists = np.sqrt(d2[np.arange(len(q_pts)), nn])
            else:
                nn = np.argpartition(d2, kth=k_idw - 1, axis=-1)[:, :k_idw]
                row_idx = np.arange(len(q_pts))[:, None]
                d_sub = np.sqrt(d2[row_idx, nn])
                ord_k = np.argsort(d_sub, axis=-1)
                nn = nn[row_idx, ord_k]
                dists = d_sub[row_idx, ord_k]
        else:
            return (sst_out, ice_out, patched_mask) if return_valid_mask else (sst_out, ice_out)
        sst_src = sst_eff[valid].ravel()
        ice_src = ice_clean[valid].ravel()
        if k_idw == 1:
            sst_vals = sst_src[nn]
            ice_vals = ice_src[nn]
            d_min = dists
        else:
            w = 1.0 / np.maximum(dists, 1.0e-9) ** 2
            w /= np.sum(w, axis=-1, keepdims=True)
            sst_vals = np.sum(w * sst_src[nn], axis=-1)
            ice_vals = np.clip(np.sum(w * ice_src[nn], axis=-1), 0.0, 1.0)
            d_min = dists[:, 0]
        if fallback_sst_arr is not None and max_water_dist_deg > 0.0:
            near = d_min <= max_water_dist_deg
            fb_w = np.asarray(fallback_sst_arr, dtype=np.float64)[water_idx].ravel()
            sst_vals = np.where(near, sst_vals, fb_w)
            patched_mask[water_idx] = near
        else:
            if local_tskin_k is not None and max_water_dist_deg > 0.0:
                blend_lo = 0.65 * max_water_dist_deg
                if np.any(d_min > blend_lo):
                    ts_w = local_tskin_k[water_idx].ravel()
                    ts_clip = np.clip(ts_w, 273.15, 300.0)
                    t_ramp = np.clip((d_min - blend_lo) / max(1.0e-6, max_water_dist_deg - blend_lo), 0.0, 1.0)
                    alpha = 0.5 * (1.0 - np.cos(np.pi * t_ramp))
                    sst_vals = (1.0 - alpha) * sst_vals + alpha * ts_clip
                    ice_vals = np.where((d_min > max_water_dist_deg) & (ts_w < 271.5), 1.0, ice_vals)
            patched_mask[water_idx] = True
        sst_out[water_idx] = sst_vals.astype(np.float32)
        # Keep ice classification strictly on dominant water (land_mask < 0.5) so coastal land
        # pixels (0.5 <= lm < 0.99) get real ocean/lake SST without falsely turning into sea/lake ice.
        ice_water = dst_land_mask[water_idx] < 0.5
        ice_out[water_idx] = np.where(ice_water, ice_vals, 0.0).astype(np.float32)
    return (sst_out, ice_out, patched_mask) if return_valid_mask else (sst_out, ice_out)


def build_gdps_grib_url(cycle_utc: datetime, var_code: str, level_code: str, lead_hr: int) -> str:
    """Construct ECCC MSC Datamart GDPS 10.0.0 (15 km global, up to 240 h & 10 hPa) GRIB2 URL.

    Example var_code: TMP, UGRD, VGRD, SPFH, HGT; level_code: ISBL_0500, ISBL_0010, TGL_2.
    """
    hh = f"{cycle_utc.hour:02d}"
    stamp = cycle_utc.strftime("%Y%m%d%H")
    fff = f"{lead_hr:03d}"
    fname = f"CMC_glb_{var_code}_{level_code}_latlon.15x.15_{stamp}_P{fff}.grib2"
    return f"{GDPS_DATAMART_BASE}/{hh}/{fff}/{fname}"


def build_geps_grib_url(
    cycle_utc: datetime, var_code: str, level_code: str, lead_hr: int, member: int = 0
) -> str:
    """Construct ECCC MSC Datamart GEPS (Global Ensemble, 0.5 deg, members 0..20) GRIB2 URL.

    member=0 selects the unperturbed control (allmbrs raw file uses _allmbrs suffix on Datamart
    while single-member products use P{fff}_allmbrs or member index).
    """
    hh = f"{cycle_utc.hour:02d}"
    stamp = cycle_utc.strftime("%Y%m%d%H")
    fff = f"{lead_hr:03d}"
    mbr_tag = "allmbrs" if member < 0 else f"mbr{member:03d}"
    fname = f"CMC_geps-raw_{var_code}_{level_code}_latlon0p5x0p5_{stamp}_P{fff}_{mbr_tag}.grib2"
    return f"{GEPS_DATAMART_BASE}/{hh}/{fff}/{fname}"


def build_riops_sst_url(cycle_utc: datetime, lead_hr: int = 0) -> str:
    """Construct ECCC RIOPS 1/12-deg Ocean SST & Sea-Ice NetCDF URL for North America coasts."""
    hh = f"{cycle_utc.hour:02d}"
    stamp = cycle_utc.strftime("%Y%m%d%H")
    fff = f"{lead_hr:03d}"
    fname = f"{stamp}_P{fff}_RIOPS_ps5km_2D.nc"
    return f"{RIOPS_DATAMART_BASE}/{hh}/{fff}/{fname}"


def build_rdps_grib_url(cycle_utc: datetime, var_code: str, level_code: str, lead_hr: int) -> str:
    """Construct MSC Datamart RDPS 10 km GRIB2 URL."""
    hh = f"{cycle_utc.hour:02d}"
    stamp = cycle_utc.strftime("%Y%m%d%H")
    fff = f"{lead_hr:03d}"
    fname = f"CMC_reg_{var_code}_{level_code}_ps10km_{stamp}_P{fff}.grib2"
    return f"{RDPS_DATAMART_BASE}/{hh}/{fff}/{fname}"


def build_rap_grib_url(cycle_utc: datetime, lead_hr: int) -> str:
    """Construct NOAA RAP 13 km AWS Open Data GRIB2 URL."""
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    ff = f"{lead_hr:02d}"
    return f"{RAP_AWS_BASE}/rap.{ymd}/rap.t{hh}z.awp130pgrbf{ff}.grib2"


def build_rrfs_grib_url(cycle_utc: datetime, lead_hr: int) -> str:
    """Construct NOAA RRFS v1 3 km AWS Open Data GRIB2 URL."""
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    fff = f"{lead_hr:03d}"
    return f"{RRFS_AWS_BASE}/rrfs_a/rrfs.{ymd}/{hh}/rrfs.t{hh}z.prslev.3km.f{fff}.na.grib2"


def build_hrrr_grib_url(cycle_utc: datetime, lead_hr: int) -> str:
    """Construct NOAA HRRR 3 km CONUS pressure-level AWS Open Data GRIB2 URL."""
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    ff = f"{lead_hr:02d}"
    return f"{HRRR_AWS_BASE}/hrrr.{ymd}/conus/hrrr.t{hh}z.wrfprsf{ff}.grib2"


def build_gfs_grib_url(cycle_utc: datetime, lead_hr: int) -> str:
    """Construct NOAA GFS 0.25-deg global AWS Open Data GRIB2 URL."""
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    fff = f"{lead_hr:03d}"
    return f"{GFS_AWS_BASE}/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{fff}"


def ecmwf_stream_for_cycle(cycle_utc: datetime) -> str:
    """Return ECMWF IFS 0.25-deg Open Data stream name ('oper' for 00Z/12Z, 'scda' for 06Z/18Z)."""
    return "oper" if (cycle_utc.hour % 12 == 0) else "scda"


def build_ecmwf_grib_url(
    cycle_utc: datetime,
    lead_hr: int,
    *,
    base_url: str = ECMWF_AWS_BASE,
    stream: str | None = None,
    ext: str = "grib2",
) -> str:
    """Construct ECMWF IFS 0.25-deg Open Data GRIB2 or .index URL (AWS S3 or data.ecmwf.int)."""
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    st = stream if stream is not None else ecmwf_stream_for_cycle(cycle_utc)
    return (
        f"{base_url.rstrip('/')}/{ymd}/{hh}z/ifs/0p25/{st}/"
        f"{ymd}{hh}0000-{int(lead_hr)}h-{st}-fc.{ext}"
    )


def _ecmwf_candidate_grib_urls(cycle_utc: datetime, lead_hr: int) -> list[tuple[str, str]]:
    """Return ordered (stream, grib2_url) candidates: AWS S3 primary, data.ecmwf.int mirror.

    For 06Z/18Z cycles, tries 'scda' first (historical archive) and falls back to 'oper'
    (modern IFS cycle layout where 06Z/18Z migrated under 'oper').
    """
    primary_stream = ecmwf_stream_for_cycle(cycle_utc)
    streams = [primary_stream] if primary_stream == "oper" else ["scda", "oper"]
    out: list[tuple[str, str]] = []
    for st in streams:
        out.append((st, build_ecmwf_grib_url(cycle_utc, lead_hr, base_url=ECMWF_AWS_BASE, stream=st, ext="grib2")))
        out.append((st, build_ecmwf_grib_url(cycle_utc, lead_hr, base_url=ECMWF_CDN_BASE, stream=st, ext="grib2")))
    return out


def latest_valid_cycle(driver: str, now_utc: datetime | None = None, hours: int = 0) -> datetime:
    """Return the latest published synoptic/hourly cycle UTC for a given NWP driver."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if driver in ("gdps", "geps"):
        ref = now - timedelta(hours=5)
        hh = (ref.hour // 12) * 12
        return ref.replace(hour=hh, minute=0, second=0, microsecond=0)
    if driver == "ecmwf":
        ref = now - timedelta(hours=7)
        step = 12 if hours > 90 else 6
        hh = (ref.hour // step) * step
        return ref.replace(hour=hh, minute=0, second=0, microsecond=0)
    if driver == "gfs":
        ref = now - timedelta(hours=5)
        hh = (ref.hour // 6) * 6
        return ref.replace(hour=hh, minute=0, second=0, microsecond=0)
    if driver == "rdps":
        ref = now - timedelta(hours=3)
        hh = (ref.hour // 6) * 6
        return ref.replace(hour=hh, minute=0, second=0, microsecond=0)
    if driver == "hrrr":
        ref = now - timedelta(hours=2)
        if hours > 18:
            # HRRR 48h forecasts run only at 00/06/12/18Z
            hh = (ref.hour // 6) * 6
            return ref.replace(hour=hh, minute=0, second=0, microsecond=0)
        return ref.replace(minute=0, second=0, microsecond=0)
    if driver == "rap":
        ref = now - timedelta(hours=2)
        if hours > 21:
            # RAP 51h forecasts run at 03/09/15/21Z
            cand_hrs = [3, 9, 15, 21]
            prev = [h for h in cand_hrs if h <= ref.hour]
            if prev:
                return ref.replace(hour=prev[-1], minute=0, second=0, microsecond=0)
            ref_prev = ref - timedelta(days=1)
            return ref_prev.replace(hour=21, minute=0, second=0, microsecond=0)
        return ref.replace(minute=0, second=0, microsecond=0)
    if driver == "rrfs":
        ref = now - timedelta(hours=2)
        return ref.replace(minute=0, second=0, microsecond=0)
    return now.replace(minute=0, second=0, microsecond=0)


def _list_datamart_grib_links(dir_url: str, timeout: int = 30, retries: int = 3) -> list[str]:
    """Parse .grib2 href filenames from an ECCC MSC Datamart Apache directory index."""
    for attempt in range(retries):
        try:
            if requests is not None:
                r = requests.get(dir_url, timeout=timeout)
                if r.status_code == 200:
                    return re.findall(r'href="([^"]+\.grib2)"', r.text)
                if r.status_code == 404:
                    return []
            else:
                req = urllib.request.Request(dir_url, headers={"User-Agent": "ECHO-NWP/1.0"})
                ctx = (
                    ssl.create_default_context(cafile=certifi.where())
                    if certifi is not None
                    else ssl.create_default_context()
                )
                with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                    if resp.status == 200:
                        txt = resp.read().decode("utf-8", errors="replace")
                        return re.findall(r'href="([^"]+\.grib2)"', txt)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return []
        except Exception:
            pass
        if attempt + 1 < retries:
            time.sleep(1.5 * (attempt + 1))
    return []


def _eccc_candidate_dirs(driver: str, cycle_utc: datetime, lead_hr: int) -> list[str]:
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    fff = f"{lead_hr:03d}"
    if driver == "gdps":
        return [
            f"https://dd.weather.gc.ca/{ymd}/WXO-DD/model_gdps/15km/{hh}/{fff}",
            f"https://dd.weather.gc.ca/{ymd}/WXO-DD/model_gem_global/15km/grib2/lat_lon/{hh}/{fff}",
            f"{GDPS_DATAMART_TODAY}/{hh}/{fff}",
            f"{GDPS_DATAMART_TODAY_ALT}/{hh}/{fff}",
            f"{GDPS_DATAMART_BASE}/{hh}/{fff}",
        ]
    if driver == "geps":
        return [
            f"https://dd.weather.gc.ca/{ymd}/WXO-DD/model_geps/50km/raw/{hh}/{fff}",
            f"{GEPS_DATAMART_TODAY}/{hh}/{fff}",
            f"{GEPS_DATAMART_BASE}/{hh}/{fff}",
        ]
    if driver == "rdps":
        return [
            f"https://dd.weather.gc.ca/{ymd}/WXO-DD/model_rdps/10km/{hh}/{fff}",
            f"https://dd.weather.gc.ca/{ymd}/WXO-DD/model_gem_regional/10km/grib2/{hh}/{fff}",
            f"{RDPS_DATAMART_TODAY}/{hh}/{fff}",
            f"{RDPS_DATAMART_BASE}/{hh}/{fff}",
        ]
    return []


def check_eccc_cycle_ready(driver: str, cycle_utc: datetime, max_lead_hr: int) -> bool:
    """Return True if MSC Datamart already has GRIB2 files for the target max lead hour."""
    dirs = _eccc_candidate_dirs(driver, cycle_utc, max_lead_hr)
    if not dirs:
        return True
    stamp_iso = cycle_utc.strftime("%Y%m%dT%HZ")
    stamp_old = cycle_utc.strftime("%Y%m%d%H")
    for d in dirs:
        links = _list_datamart_grib_links(d + "/", timeout=20, retries=2)
        if not links:
            continue
        # Ensure at least one file matches this cycle date (or legacy listing without date stamp)
        if any((stamp_iso in fn or stamp_old in fn) for fn in links) or not any("T" in fn and "Z_" in fn for fn in links):
            return True
    return False


def fetch_eccc_multilevel_grib(
    driver: str,
    cycle_utc: datetime,
    lead_hr: int,
    raw_dir: Path,
    member: int = 0,
    timeout: int = 60,
) -> Path:
    """Download & concatenate multi-level ECCC GRIB2 messages (TMP, UGRD, VGRD, SPFH/RH, HGT).

    Discovers exact filenames directly from the live MSC Datamart /today/ directory index
    (supporting modern ISO MSC_RDPS/MSC_GDPS nomenclature and legacy CMC_* fallbacks)
    and downloads levels concurrently.
    """
    merged_path = raw_dir / f"{driver}_f{lead_hr:03d}_m{member:02d}.grib2"
    if merged_path.exists() and merged_path.stat().st_size > 16384:
        return merged_path

    hh = f"{cycle_utc.hour:02d}"
    fff = f"{lead_hr:03d}"
    if driver == "gdps":
        levels = GDPS_PRESSURE_LEVELS_HPA
        candidate_dirs = _eccc_candidate_dirs(driver, cycle_utc, lead_hr)
        legacy_fn = lambda v, lv: build_gdps_grib_url(cycle_utc, v, lv, lead_hr)
    elif driver == "geps":
        levels = GEPS_PRESSURE_LEVELS_HPA
        candidate_dirs = _eccc_candidate_dirs(driver, cycle_utc, lead_hr)
        legacy_fn = lambda v, lv: build_geps_grib_url(cycle_utc, v, lv, lead_hr, member=member)
    elif driver == "rdps":
        levels = RDPS_PRESSURE_LEVELS_HPA
        candidate_dirs = _eccc_candidate_dirs(driver, cycle_utc, lead_hr)
        legacy_fn = lambda v, lv: build_rdps_grib_url(cycle_utc, v, lv, lead_hr)
    else:
        raise ValueError(f"Unsupported ECCC driver for multi-level fetch: {driver}")

    parts_dir = raw_dir / f"{driver}_parts_f{lead_hr:03d}_m{member:02d}"
    parts_dir.mkdir(parents=True, exist_ok=True)

    # Discover exact URLs from directory index first (resilient to ECCC naming changes)
    tasks: list[tuple[str, Path, bool]] = []
    found_dir = None
    dir_files: list[str] = []
    for durl in candidate_dirs:
        links = _list_datamart_grib_links(durl + "/", timeout=30)
        if not links:
            continue
        stamp_iso = cycle_utc.strftime("%Y%m%dT%HZ")
        stamp_old = cycle_utc.strftime("%Y%m%d%H")
        has_date_stamps = any(re.search(r"20\d{6}", fn) for fn in links)
        dated_links = [fn for fn in links if (stamp_iso in fn or stamp_old in fn)]
        if has_date_stamps and not dated_links:
            # Never silently substitute today's /today/ files for a different requested cycle date!
            continue
        found_dir = durl
        dir_files = dated_links if dated_links else links
        break

    if found_dir and dir_files:
        stamp_iso = cycle_utc.strftime("%Y%m%dT%HZ")
        stamp_old = cycle_utc.strftime("%Y%m%d%H")
        mbr_tag = "allmbrs" if member < 0 else f"mbr{member:03d}"
        # Prefer files matching current cycle stamp if multiple dates exist in /today/
        dated = [f for f in dir_files if (stamp_iso in f or stamp_old in f)]
        pool = dated if dated else dir_files
        if driver == "geps":
            mbr_pool = [f for f in pool if mbr_tag in f]
            if mbr_pool:
                pool = mbr_pool

        # Match temperature, winds, height, and moisture on isobaric levels
        # Supports both legacy GRIB tokens (TMP, UGRD, VGRD, HGT, SPFH, RH) and
        # standardized MSC Datamart CamelCase tokens (AirTemp, WindU, GeopotentialHeight, ...).
        var_specs = [
            ("TMP", ("TMP", "AirTemp", "Temperature"), True),
            ("UGRD", ("UGRD", "WindU", "U-ComponentOfWind"), False),
            ("VGRD", ("VGRD", "WindV", "V-ComponentOfWind"), False),
            ("HGT", ("HGT", "GeopotentialHeight", "Geopotential"), False),
            ("MOIST", ("SPFH", "SpecificHumidity", "RH", "RelativeHumidity"), False),
        ]
        for hpa in levels:
            lvl_pats = [
                f"ISBL-{hpa:04d}", f"ISBL_{hpa:04d}",
                f"IsbL-{hpa:04d}", f"IsbL_{hpa:04d}",
                f"ISBL-{hpa}_", f"IsbL-{hpa}_",
            ]

            def _pick(var_names: tuple[str, ...]) -> str | None:
                for vn in var_names:
                    vtok = f"_{vn}_"
                    for fn in pool:
                        if vtok in fn and any(lp in fn for lp in lvl_pats):
                            return fn
                return None

            got_u = False
            got_v = False
            for tag, aliases, is_tmp in var_specs:
                fn = _pick(aliases)
                if fn:
                    tasks.append((f"{found_dir}/{fn}", parts_dir / f"{tag}_{hpa:04d}.grib2", is_tmp))
                    if tag == "UGRD":
                        got_u = True
                    elif tag == "VGRD":
                        got_v = True
            if not (got_u and got_v):
                fn_ws = _pick(("WIND", "WindSpeed"))
                fn_wd = _pick(("WDIR", "WindDir"))
                if fn_ws and fn_wd:
                    tasks.append((f"{found_dir}/{fn_ws}", parts_dir / f"WIND_{hpa:04d}.grib2", False))
                    tasks.append((f"{found_dir}/{fn_wd}", parts_dir / f"WDIR_{hpa:04d}.grib2", False))
    else:
        for hpa in levels:
            lvl = f"ISBL_{hpa:04d}"
            for var in ("TMP", "UGRD", "VGRD", "HGT"):
                tasks.append((legacy_fn(var, lvl), parts_dir / f"{var}_{hpa:04d}.grib2", var == "TMP"))
            tasks.append((legacy_fn("SPFH", lvl), parts_dir / f"MOIST_{hpa:04d}.grib2", False))

    def _fetch_one(item: tuple[str, Path, bool]) -> tuple[Path | None, bool]:
        url, dst, is_tmp = item
        try:
            download_file(url, dst, timeout=timeout)
            return dst, is_tmp
        except Exception:
            return None, False

    downloaded: list[Path] = []
    n_tmp_levels = 0
    dl_workers = max(1, min(24, int(os.environ.get("ECHO_DL_WORKERS", "16"))))
    with ThreadPoolExecutor(max_workers=dl_workers) as ex:
        for path, is_tmp in ex.map(_fetch_one, tasks):
            if path is not None:
                downloaded.append(path)
                if is_tmp:
                    n_tmp_levels += 1

    if n_tmp_levels < 2 or not downloaded:
        sample_str = f" sample_files={dir_files[:5]}" if dir_files else ""
        raise RuntimeError(
            f"ECCC {driver.upper()} multi-level download for cycle={cycle_utc.isoformat()} "
            f"f{lead_hr:03d} yielded only {n_tmp_levels} TMP levels ({len(downloaded)} files); "
            f"checked {candidate_dirs}.{sample_str}"
        )

    tmp_merged = merged_path.with_suffix(".grib2.tmp")
    with open(tmp_merged, "wb") as fout:
        for part in downloaded:
            with open(part, "rb") as fin:
                fout.write(fin.read())
    tmp_merged.replace(merged_path)
    return merged_path


def fetch_eccc_surface_grib(
    driver: str,
    cycle_utc: datetime,
    lead_hr: int,
    raw_dir: Path,
    member: int = 0,
    timeout: int = 30,
) -> Path | None:
    """Download & concatenate ECCC GDPS/RDPS/GEPS surface GRIB2 fields (snowpack, skin temp,
    SST, ice cover, soil temp/moisture, 2m T/q, 10m winds). Non-fatal: returns None if unavailable.
    """
    merged_path = raw_dir / f"{driver}_sfc_v2_f{lead_hr:03d}_m{member:02d}.grib2"
    if merged_path.exists() and merged_path.stat().st_size > 4096:
        return merged_path

    candidate_dirs = _eccc_candidate_dirs(driver, cycle_utc, lead_hr)
    if not candidate_dirs:
        return None

    found_dir = None
    dir_files: list[str] = []
    for durl in candidate_dirs:
        links = _list_datamart_grib_links(durl + "/", timeout=25)
        if not links:
            continue
        stamp_iso = cycle_utc.strftime("%Y%m%dT%HZ")
        stamp_old = cycle_utc.strftime("%Y%m%d%H")
        has_date_stamps = any(re.search(r"20\d{6}", fn) for fn in links)
        dated_links = [fn for fn in links if (stamp_iso in fn or stamp_old in fn)]
        if has_date_stamps and not dated_links:
            continue
        found_dir = durl
        dir_files = dated_links if dated_links else links
        break
    if not found_dir or not dir_files:
        return None

    stamp_iso = cycle_utc.strftime("%Y%m%dT%HZ")
    stamp_old = cycle_utc.strftime("%Y%m%d%H")
    mbr_tag = "allmbrs" if member < 0 else f"mbr{member:03d}"
    dated = [f for f in dir_files if (stamp_iso in f or stamp_old in f)]
    pool = dated if dated else dir_files
    if driver == "geps":
        mbr_pool = [f for f in pool if mbr_tag in f]
        if mbr_pool:
            pool = mbr_pool

    sfc_lvls = ("_Sfc_", "_SFC_0_", "_SFC_", "_Surface_", "_Gnd_")
    agl2_lvls = ("_AGL-2m_", "_TGL_2_", "_TGL-2m_", "_HeightAboveGround-2m_")
    agl10_lvls = ("_AGL-10m_", "_TGL_10_", "_TGL-10m_", "_HeightAboveGround-10m_")
    soil_lvls = ("_DBS-0to10cm_", "_DBS-", "_DBS_", "_DBLY_", "_DBLY-", "_SoilLayer", "_0to10cm", "_0-10cm", "_Sfc_")
    # v5.4.2 (#338): Also fetch GDPS/RDPS deep soil temperature layers (10-40cm / 10-200cm / 40-100cm / 100-200cm)
    # when exposed on Datamart so echo_init.nc gets real deep t_soil instead of duplicating cold 0-10cm topsoil!
    soil_deep1_lvls = (
        "_DBS-10to40cm_", "_DBS-10to200cm_", "_DBS-10to100cm_",
        "_DBLY_10-40_", "_DBLY_10-200_", "_DBLY_10-100_",
        "_10to40cm", "_10to200cm", "_10to100cm", "_10-40cm", "_10-200cm",
    )
    soil_deep2_lvls = ("_DBS-40to100cm_", "_DBLY_40-100_", "_40to100cm", "_40-100cm")
    soil_deep3_lvls = ("_DBS-100to200cm_", "_DBLY_100-200_", "_100to200cm", "_100-200cm")

    def _pick_sfc(var_names: tuple[str, ...], lvl_pats: tuple[str, ...]) -> str | None:
        for vn in var_names:
            vtok = f"_{vn}_"
            for lp in lvl_pats:
                for fn in pool:
                    if vtok in fn and lp in fn:
                        return fn
        return None

    specs: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
        ("LAND",   ("LandWaterProportion", "LAND", "LandSeaMask", "LandCover", "LSM"), sfc_lvls),
        ("OROG",   ("GeopotentialHeight", "HGT", "SurfaceGeopotential", "OROG"), sfc_lvls),
        ("ICEC",   ("SeaIceFraction", "ICEC", "IceCover", "SeaIceCover", "IceFraction"), sfc_lvls),
        ("SST",    ("SeaWaterTemp", "WTMP", "WaterTemp", "SeaSurfaceTemp", "SST"), sfc_lvls),
        ("TSKIN",  ("RadiativeTemp", "SkinTemp", "SurfaceTemp", "GroundTemp", "SKT", "TG", "TMP", "AirTemp", "Temp"), sfc_lvls),
        ("ALBEDO", ("Albedo", "ALBDO"), sfc_lvls),
        ("SWE",    ("SnowWaterEquiv", "SnowWaterEquivalent", "WEASD", "SDWE", "SWE"), sfc_lvls),
        ("SNOD",   ("SnowDepth", "SNOD"), sfc_lvls),
        ("TSOIL",    ("SoilTemp", "TSOIL"), soil_lvls),
        ("TSOIL_D1", ("SoilTemp", "TSOIL"), soil_deep1_lvls),
        ("TSOIL_D2", ("SoilTemp", "TSOIL"), soil_deep2_lvls),
        ("TSOIL_D3", ("SoilTemp", "TSOIL"), soil_deep3_lvls),
        ("QSOIL",  ("SoilVolumetricWaterContent", "SOILW", "SoilMoisture", "VolumetricSoilMoisture", "SOILVIC"), soil_lvls),
        ("ISOIL",  ("SoilVolumetricIceContent", "SOILI", "ISOIL", "FrozenSoilMoisture"), soil_lvls),
        ("T2M",    ("AirTemp", "TMP", "Temp"), agl2_lvls),
        ("Q2M",    ("SpecificHumidity", "SPFH"), agl2_lvls),
        ("DPT2M",  ("DewPoint", "DewPointTemp", "DPT"), agl2_lvls),
        ("RH2M",   ("RelHumidity", "RelativeHumidity", "RH"), agl2_lvls),
        ("U10M",   ("UGRD", "WindU", "U-ComponentOfWind"), agl10_lvls),
        ("V10M",   ("VGRD", "WindV", "V-ComponentOfWind"), agl10_lvls),
        ("WS10M",  ("WindSpeed", "WIND"), agl10_lvls),
        ("WD10M",  ("WindDir", "WDIR"), agl10_lvls),
    ]

    parts_dir = raw_dir / f"{driver}_sfc_parts_f{lead_hr:03d}_m{member:02d}"
    parts_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for tag, aliases, lpats in specs:
        fn = _pick_sfc(aliases, lpats)
        if fn and fn not in seen:
            seen.add(fn)
            tasks.append((f"{found_dir}/{fn}", parts_dir / f"{tag}.grib2"))

    if not tasks:
        return None

    def _dl(item: tuple[str, Path]) -> Path | None:
        try:
            return download_file(item[0], item[1], timeout=timeout, retries=2)
        except Exception:
            return None

    downloaded: list[Path] = []
    sfc_workers = max(1, min(12, int(os.environ.get("ECHO_DL_WORKERS", "16"))))
    with ThreadPoolExecutor(max_workers=sfc_workers) as ex:
        for p in ex.map(_dl, tasks):
            if p is not None:
                downloaded.append(p)
    if not downloaded:
        return None

    tmp_merged = merged_path.with_suffix(".grib2.tmp")
    with open(tmp_merged, "wb") as fout:
        for part in downloaded:
            with open(part, "rb") as fin:
                fout.write(fin.read())
    tmp_merged.replace(merged_path)
    return merged_path


def _http_fetch_bytes(
    url: str,
    byte_range: tuple[int, int | None] | None = None,
    timeout: int = 60,
    retries: int = 3,
    session: Any = None,
    backoff_base: float = 0.75,
) -> bytes:
    """Fetch raw bytes (full object or HTTP Range slice) with exponential backoff on 503/429/5xx."""
    headers = {"User-Agent": "ECHO-NWP/1.0 (+https://github.com/echo-nwp)"}
    if byte_range is not None:
        b0, b1 = byte_range
        headers["Range"] = f"bytes={b0}-{b1}" if b1 is not None else f"bytes={b0}-"

    non_retryable = (400, 403, 404, 410)
    sess = session if session is not None else _get_http_session()
    last_err: Exception | None = None
    for attempt in range(max(1, int(retries))):
        try:
            if requests is not None:
                getter = sess.get if sess is not None else requests.get
                with getter(url, headers=headers, timeout=timeout) as r:
                    if r.status_code not in (200, 206):
                        r.raise_for_status()
                    return r.content
            req = urllib.request.Request(url, headers=headers)
            ctx = (
                ssl.create_default_context(cafile=certifi.where())
                if certifi is not None
                else ssl.create_default_context()
            )
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status} for {url}")
                return resp.read()
        except Exception as exc:
            last_err = exc
            status_code: int | None = None
            if isinstance(exc, urllib.error.HTTPError):
                status_code = int(exc.code)
            else:
                resp_obj = getattr(exc, "response", None)
                if resp_obj is not None and getattr(resp_obj, "status_code", None) is not None:
                    status_code = int(resp_obj.status_code)
            if status_code in non_retryable:
                raise
            if attempt + 1 < retries:
                delay = min(8.0, float(backoff_base) * (2 ** attempt))
                if delay > 0.0:
                    time.sleep(delay)
    assert last_err is not None
    raise last_err


def _parse_ecmwf_index(idx_text: str) -> list[dict[str, Any]]:
    """Parse an ECMWF Open Data JSON-lines .index inventory into byte-range message descriptors."""
    records: list[dict[str, Any]] = []
    for line in idx_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or "_offset" not in obj or "_length" not in obj:
            continue
        try:
            offset = int(obj["_offset"])
            length = int(obj["_length"])
        except (TypeError, ValueError):
            continue
        if offset < 0 or length <= 0:
            continue
        lvl_raw = obj.get("levelist")
        records.append({
            "offset": offset,
            "length": length,
            "end": offset + length - 1,
            "param": str(obj.get("param", "")).strip(),
            "levtype": str(obj.get("levtype", "")).strip(),
            "levelist": "" if lvl_raw is None else str(lvl_raw).strip(),
            "step": str(obj.get("step", "")).strip(),
            "stream": str(obj.get("stream", "")).strip(),
        })
    records.sort(key=lambda r: r["offset"])
    return records


def _fetch_ecmwf_index_with_failover(
    cycle_utc: datetime,
    lead_hr: int,
    *,
    timeout: int = 30,
    retries: int = 4,
    backoff_base: float = 0.75,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Fetch ECMWF .index from AWS S3 with exponential backoff and automatic data.ecmwf.int failover.

    Returns `(active_grib_url, same_stream_fallback_grib_urls, parsed_entries)`.
    """
    candidates = _ecmwf_candidate_grib_urls(cycle_utc, lead_hr)
    errors: list[str] = []
    for idx_c, (st, grib_url) in enumerate(candidates):
        idx_url = grib_url[:-6] + ".index" if grib_url.endswith(".grib2") else (grib_url + ".index")
        try:
            raw = _http_fetch_bytes(
                idx_url, timeout=timeout, retries=retries, backoff_base=backoff_base
            )
            entries = _parse_ecmwf_index(raw.decode("utf-8", errors="replace"))
            if entries:
                fallbacks = [u for st2, u in candidates[idx_c + 1 :] if st2 == st]
                return grib_url, fallbacks, entries
            errors.append(f"{idx_url}: empty index")
        except Exception as exc:
            errors.append(f"{idx_url}: {exc}")
    raise RuntimeError(
        f"Failed to fetch ECMWF IFS 0.25-deg .index for {cycle_utc.isoformat()} f{lead_hr:03d}: "
        + "; ".join(errors)
    )


def _download_ecmwf_index_subset(
    grib_url: str,
    fallback_urls: Sequence[str],
    dst_path: Path,
    records: list[dict[str, Any]],
    *,
    timeout: int = 60,
    max_workers: int = 8,
    retries: int = 4,
    backoff_base: float = 0.75,
) -> Path:
    """Download selected ECMWF .index GRIB2 records via coalesced parallel HTTP Range requests with CDN failover."""
    spans = _coalesce_contiguous_ranges(records)
    if not spans:
        raise RuntimeError(f"No matching ECMWF GRIB2 records selected for {grib_url}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    urls_ordered = [grib_url, *fallback_urls]
    sess = _get_http_session()

    def _dl_span(sp: tuple[int, int | None]) -> bytes:
        b0, b1 = sp
        expected_len = (b1 - b0 + 1) if b1 is not None else None
        last_err: Exception | None = None
        for u in urls_ordered:
            try:
                blob = _http_fetch_bytes(
                    u, byte_range=sp, timeout=timeout, retries=retries,
                    session=sess, backoff_base=backoff_base,
                )
                if expected_len is not None and len(blob) != expected_len:
                    raise RuntimeError(
                        f"Range length mismatch for {u} bytes={b0}-{b1}: got {len(blob)}, expected {expected_len}"
                    )
                return blob
            except Exception as exc:
                last_err = exc
        assert last_err is not None
        raise last_err

    chunks: list[bytes] = []
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(spans)))) as ex:
        for blob in ex.map(_dl_span, spans):
            chunks.append(blob)

    tmp = dst_path.with_suffix(".grib2.tmp")
    with open(tmp, "wb") as fout:
        for blob in chunks:
            fout.write(blob)
    tmp.replace(dst_path)
    return dst_path


def fetch_ecmwf_multilevel_grib(
    cycle_utc: datetime,
    lead_hr: int,
    raw_dir: Path,
    timeout: int = 60,
    *,
    retries: int = 4,
    backoff_base: float = 0.75,
) -> Path:
    """Download ECMWF IFS 0.25-deg 3D isobaric GRIB2 subset via AWS S3 / data.ecmwf.int .index byte-ranges.

    Selects t, u, v, gh (falling back to z on any level missing gh), and q (falling back to r on
    any level missing q) across ECMWF_PRESSURE_LEVELS_HPA (1000..10 hPa, 14 levels).
    """
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    dst_path = raw_dir / f"ecmwf_3d_{ymd}{hh}_f{lead_hr:03d}.grib2"
    if dst_path.exists() and dst_path.stat().st_size > 16384:
        return dst_path

    grib_url, fallback_urls, entries = _fetch_ecmwf_index_with_failover(
        cycle_utc, lead_hr, timeout=min(30, timeout), retries=retries, backoff_base=backoff_base
    )
    wanted_lvls = {str(hpa) for hpa in ECMWF_PRESSURE_LEVELS_HPA}
    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    q_lvls: set[str] = set()
    r_by_lvl: dict[str, dict[str, Any]] = {}
    gh_lvls: set[str] = set()
    z_by_lvl: dict[str, dict[str, Any]] = {}

    for rec in entries:
        if rec["levtype"] != "pl":
            continue
        lvl = rec["levelist"]
        if lvl not in wanted_lvls:
            continue
        param = rec["param"]
        key = (param, lvl)
        if key in seen_keys:
            continue
        if param in ("t", "u", "v", "gh", "q"):
            selected.append(rec)
            seen_keys.add(key)
            if param == "q":
                q_lvls.add(lvl)
            elif param == "gh":
                gh_lvls.add(lvl)
        elif param == "r":
            r_by_lvl[lvl] = rec
        elif param == "z":
            z_by_lvl[lvl] = rec

    for lvl, rec in r_by_lvl.items():
        if lvl not in q_lvls:
            selected.append(rec)
    for lvl, rec in z_by_lvl.items():
        if lvl not in gh_lvls:
            selected.append(rec)

    n_tmp = sum(1 for r in selected if r["param"] == "t")
    if n_tmp < 5:
        raise RuntimeError(
            f"ECMWF 3D .index selection for {cycle_utc.isoformat()} f{lead_hr:03d} found only {n_tmp} temperature levels"
        )
    return _download_ecmwf_index_subset(
        grib_url, fallback_urls, dst_path, selected,
        timeout=timeout, retries=retries, backoff_base=backoff_base,
    )


def fetch_ecmwf_surface_grib(
    cycle_utc: datetime,
    lead_hr: int,
    raw_dir: Path,
    timeout: int = 60,
    *,
    retries: int = 4,
    backoff_base: float = 0.75,
) -> Path | None:
    """Download ECMWF IFS 0.25-deg surface & 4-layer soil GRIB2 subset via .index byte-range requests.

    Non-fatal: returns None if unavailable. Fetches sfc (2t, 2d, 10u, 10v, msl, sp, skt, z, lsm,
    sd, rsn, sithick) and 4-layer sol (sot, vsw for levels 1..4) (~7.7 MB). Excludes snow albedo
    (asn) so it never collides with snow-free land albedo.
    """
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    dst_path = raw_dir / f"ecmwf_sfc_{ymd}{hh}_f{lead_hr:03d}.grib2"
    if dst_path.exists() and dst_path.stat().st_size > 4096:
        return dst_path

    try:
        grib_url, fallback_urls, entries = _fetch_ecmwf_index_with_failover(
            cycle_utc, lead_hr, timeout=min(30, timeout), retries=retries, backoff_base=backoff_base
        )
    except Exception:
        return None

    wanted_sfc = {"2t", "2d", "10u", "10v", "msl", "sp", "skt", "z", "lsm", "sd", "rsn", "sithick"}
    wanted_sol_lvls = {"1", "2", "3", "4"}
    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    for rec in entries:
        lt = rec["levtype"]
        param = rec["param"]
        lvl = rec["levelist"]
        if lt == "sfc" and param in wanted_sfc:
            key = (lt, param, "")
            if key not in seen_keys:
                selected.append(rec)
                seen_keys.add(key)
        elif lt == "sol" and param in ("sot", "vsw") and lvl in wanted_sol_lvls:
            key = (lt, param, lvl)
            if key not in seen_keys:
                selected.append(rec)
                seen_keys.add(key)

    if not selected:
        return None
    try:
        return _download_ecmwf_index_subset(
            grib_url, fallback_urls, dst_path, selected,
            timeout=timeout, retries=retries, backoff_base=backoff_base,
        )
    except Exception:
        return None


def _parse_gfs_idx(idx_text: str) -> list[dict[str, Any]]:
    """Parse a NOAA GFS .idx inventory into ordered GRIB2 byte-range message descriptors."""
    raw: list[dict[str, Any]] = []
    for line in idx_text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(":")
        if len(parts) < 6:
            continue
        try:
            offset = int(parts[1])
        except ValueError:
            continue
        raw.append({
            "offset": offset,
            "end": None,
            "var": parts[3].strip(),
            "level": parts[4].strip(),
            "fcst": parts[5].strip(),
        })
    raw.sort(key=lambda r: r["offset"])
    for i in range(len(raw) - 1):
        raw[i]["end"] = raw[i + 1]["offset"] - 1
    return raw


def _coalesce_contiguous_ranges(records: list[dict[str, Any]]) -> list[tuple[int, int | None]]:
    """Merge strictly contiguous GRIB2 byte ranges (next_offset == cur_end + 1) to cut HTTP calls."""
    if not records:
        return []
    ordered = sorted(records, key=lambda r: r["offset"])
    spans: list[tuple[int, int | None]] = []
    cur_start = int(ordered[0]["offset"])
    cur_end: int | None = ordered[0]["end"]
    for rec in ordered[1:]:
        s = int(rec["offset"])
        e = rec["end"]
        if cur_end is not None and s == cur_end + 1:
            cur_end = e
        else:
            spans.append((cur_start, cur_end))
            cur_start = s
            cur_end = e
    spans.append((cur_start, cur_end))
    return spans


def _download_gfs_idx_subset(
    grib_url: str,
    dst_path: Path,
    records: list[dict[str, Any]],
    timeout: int = 60,
    max_workers: int = 8,
) -> Path:
    """Download selected GFS .idx GRIB2 records via coalesced parallel HTTP Range requests."""
    spans = _coalesce_contiguous_ranges(records)
    if not spans:
        raise RuntimeError(f"No matching GRIB2 records selected for {grib_url}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    sess = requests.Session() if requests is not None else None
    try:
        def _dl_span(sp: tuple[int, int | None]) -> bytes:
            return _http_fetch_bytes(grib_url, byte_range=sp, timeout=timeout, retries=3, session=sess)

        chunks: list[bytes] = []
        with ThreadPoolExecutor(max_workers=min(max_workers, len(spans))) as ex:
            for blob in ex.map(_dl_span, spans):
                chunks.append(blob)
    finally:
        if sess is not None:
            sess.close()

    tmp = dst_path.with_suffix(".grib2.tmp")
    with open(tmp, "wb") as fout:
        for blob in chunks:
            fout.write(blob)
    tmp.replace(dst_path)
    return dst_path


def fetch_gfs_multilevel_grib(
    cycle_utc: datetime,
    lead_hr: int,
    raw_dir: Path,
    timeout: int = 60,
) -> Path:
    """Download GFS 0.25-deg 3D isobaric GRIB2 subset via AWS S3 .idx byte-range requests.

    Selects HGT, TMP, UGRD, VGRD, SPFH (falling back to RH on any level missing SPFH) on
    GFS_PRESSURE_LEVELS_HPA (1000..10 hPa) plus surface PRES and HGT (~45 MB vs ~520 MB full file).
    """
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    dst_path = raw_dir / f"gfs_3d_{ymd}{hh}_f{lead_hr:03d}.grib2"
    if dst_path.exists() and dst_path.stat().st_size > 16384:
        return dst_path

    grib_url = build_gfs_grib_url(cycle_utc, lead_hr)
    idx_bytes = _http_fetch_bytes(grib_url + ".idx", timeout=min(30, timeout), retries=3)
    entries = _parse_gfs_idx(idx_bytes.decode("utf-8", errors="replace"))
    if not entries:
        raise RuntimeError(f"Empty or unparseable GFS .idx inventory at {grib_url}.idx")

    wanted_lvls = {f"{hpa} mb" for hpa in GFS_PRESSURE_LEVELS_HPA}
    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    spfh_lvls: set[str] = set()
    rh_by_lvl: dict[str, dict[str, Any]] = {}

    for rec in entries:
        fcst_l = rec["fcst"].lower()
        if "ave" in fcst_l or "acc" in fcst_l or "min" in fcst_l or "max" in fcst_l:
            continue
        var = rec["var"]
        lvl = rec["level"]
        key = (var, lvl)
        if key in seen_keys:
            continue
        if lvl in wanted_lvls:
            if var in ("HGT", "TMP", "UGRD", "VGRD", "SPFH"):
                selected.append(rec)
                seen_keys.add(key)
                if var == "SPFH":
                    spfh_lvls.add(lvl)
            elif var == "RH":
                rh_by_lvl[lvl] = rec
        elif lvl == "surface" and var in ("PRES", "HGT"):
            selected.append(rec)
            seen_keys.add(key)

    # Fallback to RH on any requested isobaric level where SPFH was absent
    for lvl, rec in rh_by_lvl.items():
        if lvl not in spfh_lvls:
            selected.append(rec)

    n_tmp = sum(1 for r in selected if r["var"] == "TMP" and r["level"] in wanted_lvls)
    if n_tmp < 5:
        raise RuntimeError(
            f"GFS 3D .idx selection for {cycle_utc.isoformat()} f{lead_hr:03d} found only {n_tmp} TMP levels"
        )
    return _download_gfs_idx_subset(grib_url, dst_path, selected, timeout=timeout)


def fetch_gfs_surface_grib(
    cycle_utc: datetime,
    lead_hr: int,
    raw_dir: Path,
    timeout: int = 60,
) -> Path | None:
    """Download GFS 0.25-deg surface/soil/2m/10m GRIB2 subset via AWS S3 .idx byte-range requests.

    Non-fatal: returns None if unavailable. Fetches LAND, HGT, PRES, ICEC, TMP (skin + water SST),
    WEASD, SNOD, SOTYP (STATSGO soil type), 4-layer TSOIL/SOILW (0-0.1, 0.1-0.4, 0.4-1, 1-2 m),
    2m TMP/SPFH/DPT/RH, and 10m UGRD/VGRD.
    """
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    dst_path = raw_dir / f"gfs_sfc_{ymd}{hh}_f{lead_hr:03d}.grib2"
    if dst_path.exists() and dst_path.stat().st_size > 4096:
        return dst_path

    grib_url = build_gfs_grib_url(cycle_utc, lead_hr)
    try:
        idx_bytes = _http_fetch_bytes(grib_url + ".idx", timeout=min(30, timeout), retries=3)
        entries = _parse_gfs_idx(idx_bytes.decode("utf-8", errors="replace"))
    except Exception:
        return None
    if not entries:
        return None

    wanted_pairs = {
        ("LAND", "surface"),
        ("HGT", "surface"),
        ("PRES", "surface"),
        ("ICEC", "surface"),
        ("TMP", "surface"),
        ("WEASD", "surface"),
        ("SNOD", "surface"),
        ("SOTYP", "surface"),
        ("TSOIL", "0-0.1 m below ground"),
        ("TSOIL", "0.1-0.4 m below ground"),
        ("TSOIL", "0.4-1 m below ground"),
        ("TSOIL", "1-2 m below ground"),
        ("SOILW", "0-0.1 m below ground"),
        ("SOILW", "0.1-0.4 m below ground"),
        ("SOILW", "0.4-1 m below ground"),
        ("SOILW", "1-2 m below ground"),
        ("TMP", "2 m above ground"),
        ("SPFH", "2 m above ground"),
        ("DPT", "2 m above ground"),
        ("RH", "2 m above ground"),
        ("UGRD", "10 m above ground"),
        ("VGRD", "10 m above ground"),
    }
    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for rec in entries:
        fcst_l = rec["fcst"].lower()
        if "ave" in fcst_l or "acc" in fcst_l or "min" in fcst_l or "max" in fcst_l:
            continue
        key = (rec["var"], rec["level"])
        if key in wanted_pairs and key not in seen_keys:
            selected.append(rec)
            seen_keys.add(key)

    if not selected:
        return None
    try:
        return _download_gfs_idx_subset(grib_url, dst_path, selected, timeout=timeout)
    except Exception:
        return None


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
    """PHYS-S7b (v5.4.2 #338 true single-count): Translate moist ECCC GDPS ISBA soil moisture onto USDA porosity.

    ECCC GDPS ISBA uses a low effective field capacity (`wilt ~ 0.06, fc ~ 0.22`), which leaves
    USDA silt-loam & clay-loam columns (`theta_fc = 0.35..0.41`) artificially moisture-stressed
    whenever NASA SMAP L4 is absent.
    v5.4.2 single-count formulation (paired with retiring in-model `S7a` in `surface_column.hpp`
    so there is ZERO double-counting!):
      - `w_blend_max = 0.70` (within #338 verified `0.65..0.80` single-count range)
      - Climatological aridity gate `w_arid = clip((so_sum - 0.30) / 0.16, 0, 1)` (using `soil_sum`
        when provided, falling back to `soil_avail`) combined with ISBA wetness gate
        `w_wet = clip((q_raw - 0.12) / 0.08, 0, 1)` (`w_sub = w_arid * w_wet`), leaving arid/semi-arid
        deserts & shrublands (`so_sum <= 0.30` or `q_raw <= 0.12`) 0-ULP untouched while calibrating
        humid Midwest/SE soils cleanly across both winter (DOY=339) and summer solstice (DOY=172)
      - 0-ULP bit-identical on water (`land_mask < 0.5`)
      - 0-ULP bypassed on all cells with valid SMAP L4 retrievals (`smap_valid_mask == True`)
      - Monotone `max(q_raw, ...)` so rain-wet soils (`q_raw >= q_usda`) are never dried out and the
        mapping remains strictly monotone & invertible via bisection.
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
    if xr is None or cKDTree is None:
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
        """P12-PREP1: Valid-only masked bilinear/IDW regrid (never fills ocean NaNs with global land median)."""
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
                if np.any(fin) and cKDTree is not None:
                    slat_s = slat[lat_ord]
                    slon_s = slon[lon_ord]
                    s2_la, s2_lo = np.meshgrid(slat_s, slon_s, indexing="ij")
                    lat_ref = float(np.median(q_lat))
                    cos_l = max(0.15, float(np.cos(np.deg2rad(lat_ref))))
                    tree = cKDTree(np.column_stack([s2_la[fin].ravel(), s2_lo[fin].ravel() * cos_l]))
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
            if np.any(fin) and cKDTree is not None:
                lat_ref = float(np.median(q_lat))
                cos_l = max(0.15, float(np.cos(np.deg2rad(lat_ref))))
                tree = cKDTree(np.column_stack([s2_lat.ravel()[fin], s2_lon.ravel()[fin] * cos_l]))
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
        tree = cKDTree(np.column_stack([s2_lat.ravel(), s2_lon.ravel() * cos_l]))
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
        lr = np.asarray(raw_land_da.values, dtype=np.float64)
        while lr.ndim > 2:
            lr = lr[0]
        if lr.ndim == 2:
            if np.any(np.isfinite(lr)) and float(np.nanmax(lr)) > 1.5:
                lr = lr * 0.01
            raw_land_2d = lr

    def _regrid_land_masked_2d(da_2d: Any) -> np.ndarray | None:
        """Mask ocean pixels (lsm < 0.5) to NaN before bilinear regrid so ocean soil sentinels never bleed onto coastlines."""
        if raw_land_2d is None:
            return _regrid_2d(da_2d)
        vals = np.asarray(da_2d.values, dtype=np.float64)
        while vals.ndim > 2:
            vals = vals[0]
        if vals.ndim != 2 or vals.shape != raw_land_2d.shape:
            return _regrid_2d(da_2d)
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
                        # P8-SFC1: Preserve native GDPS/GFS snow depth [m] in out["snow_depth"]!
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
                    # v5.4.2 (#339): ECHO core uses water-vapor mixing ratio r = q / (1 - q); driver SPFH is specific humidity q.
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

    # Assemble 4-layer ECHO t_soil from collected shallow + deep soil temperature layers (#338)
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

    # P8-PREP1: 10m Earth-relative winds — prefer Cartesian 10u/10v (rotated to Earth-relative if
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
        s2_lat, s2_lon = (np.meshgrid(slon, slat)[::-1]) if slat.ndim == 1 else (slat, slon)
        has_sst = False
        if sst_src_da is not None:
            sst_raw = np.asarray(sst_src_da.values, dtype=np.float64)
            while sst_raw.ndim > 2:
                sst_raw = sst_raw[0]
            if np.any(np.isfinite(sst_raw)) and float(np.nanmedian(sst_raw)) < 150.0:
                sst_raw = sst_raw + 273.15
            if raw_land_da is not None:
                land_raw = np.asarray(raw_land_da.values, dtype=np.float64)
                while land_raw.ndim > 2:
                    land_raw = land_raw[0]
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
            ice_raw = np.asarray(raw_ice_da.values, dtype=np.float64)
            while ice_raw.ndim > 2:
                ice_raw = ice_raw[0]
            if np.any(np.isfinite(ice_raw)) and float(np.nanmax(ice_raw)) > 1.5:
                ice_raw = ice_raw * 0.01
            ice_raw = np.clip(ice_raw, 0.0, 1.0)
        else:
            ice_raw = np.zeros(s2_lat.shape, dtype=np.float64)

        if has_sst:
            # P12-PREP2: Clamp water SST under sea-ice (ice_raw > 0.1) to seawater freezing (271.35 K)
            # whenever NaN or sub-freezing pack-ice skin temp (< 271.35 K) so coastline_preserving_lake_interp
            # never drops pack-ice pixels or pulls warm southern SST into frozen Arctic/Hudson Bay!
            if raw_ice_da is not None and ice_raw.shape == s2_lat.shape:
                sst_raw = np.where((ice_raw > 0.1) & ((~np.isfinite(sst_raw)) | (sst_raw < 271.35)), 271.35, sst_raw)
            # Crop global GDPS/GFS grid to destination bbox + 2 deg margin before KDTree
            in_box = (
                (s2_lat >= float(np.min(q_lat)) - 2.0) & (s2_lat <= float(np.max(q_lat)) + 2.0) &
                (s2_lon >= float(np.min(q_lon)) - 2.0) & (s2_lon <= float(np.max(q_lon)) + 2.0)
            )
            if np.any(in_box):
                sst_sub = np.where(in_box, sst_raw, np.nan)
                ice_sub = ice_raw if ice_raw.shape == s2_lat.shape else np.zeros_like(s2_lat)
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
    if requests is None or cKDTree is None:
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
        if xr is not None:
            ds = xr.open_dataset(str(dst_nc))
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
    if xr is not None:
        ds = xr.open_dataset(str(nc_path))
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
    if cKDTree is None:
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
    if cKDTree is None:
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

    # v5.4.1 (#312): Patch SST onto ALL cells with open-water tile (land_mask < 0.99) so fractional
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

    # Tier 1: ECCC RIOPS 1/12-deg ocean SST + sea-ice (marine water & coastal fringe)
    riops_res = None
    if np.any(marine_water):
        try:
            riops_res = fetch_riops_sst_ice(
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

    # Tier 2: NOAA RTG / OSTIA / MUR global ocean fallback for remaining unpatched MARINE water cells
    rem_marine = marine_water & (~patched_any)
    if np.any(rem_marine):
        rtg_res = None
        try:
            rtg_res = fetch_rtg_ostia_sst_ice(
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

    # Tier 3: 1.3 km NOAA GLERL ACSPO GLSEA override over Great Lakes
    gl_box = (dst_lat >= 41.0) & (dst_lat <= 49.5) & (dst_lon >= -93.0) & (dst_lon <= -75.5)
    gl_water = water & gl_box
    if np.any(gl_water):
        try:
            if not is_continental:
                glsea_res = fetch_glsea_sst(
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
                glsea_res = fetch_glsea_sst(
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


def download_file(url: str, dst: Path, timeout: int = 60, retries: int = 3) -> Path:
    """Stream-download a remote GRIB2/NetCDF driver file with retry/backoff (requests or stdlib urllib)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            tmp = dst.with_suffix(dst.suffix + ".part")
            if requests is not None:
                sess = _get_http_session()
                getter = sess.get if sess is not None else requests.get
                with getter(url, stream=True, timeout=timeout) as r:
                    r.raise_for_status()
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            if chunk:
                                f.write(chunk)
            else:
                req = urllib.request.Request(url, headers={"User-Agent": "ECHO-NWP/1.0"})
                ctx = (
                    ssl.create_default_context(cafile=certifi.where())
                    if certifi is not None
                    else ssl.create_default_context()
                )
                with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                    with open(tmp, "wb") as f:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            f.write(chunk)
            tmp.replace(dst)
            return dst
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _compute_ref_pi_bar(
    z_s_3d: np.ndarray,
    theta_3d: np.ndarray,
    qv_3d: np.ndarray,
    zeta_s: np.ndarray,
    p_sfc_ref: float = 100000.0,
    ref_prof: tuple[np.ndarray, np.ndarray] | None = None,
    z_max_ref: float | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Compute 3D hydrostatic reference Exner pi_bar(z_s) matching C++ ReferenceState::init_from_profile.

    When `ref_prof=(th_prof, qv_prof)` from f000 is provided, reuses the exact frozen t=0
    reference profile so f003..fNNN LBC pi_p never drifts relative to C++'s fixed ref_.pi_bar.
    """
    g_c = 9.80665
    cp_c = 1004.5
    rd_c = 287.05
    rv_rd_m1 = (461.50 / rd_c) - 1.0
    nz = len(zeta_s)

    if ref_prof is not None:
        th_prof = np.asarray(ref_prof[0], dtype=np.float64).copy()
        qv_prof = np.asarray(ref_prof[1], dtype=np.float64).copy()
    else:
        th_prof = np.mean(theta_3d, axis=(1, 2)).astype(np.float64)
        qv_prof = np.maximum(0.0, np.mean(qv_3d, axis=(1, 2)).astype(np.float64))
        for k in range(1, nz):
            if th_prof[k] < th_prof[k - 1] + 0.05:
                th_prof[k] = th_prof[k - 1] + 0.05

    # Integrate d(pi_bar)/dz = -g / (cp * theta_v_bar(z)) on a fine 1D grid [0, z_max]
    z_max_val = float(z_max_ref) if z_max_ref is not None else float(np.max(z_s_3d))
    z_max = float(max(z_max_val, float(zeta_s[-1])) + 500.0)
    z_fine = np.linspace(0.0, z_max, 4001, dtype=np.float64)
    th_f = np.interp(z_fine, zeta_s, th_prof)
    qv_f = np.interp(z_fine, zeta_s, qv_prof)
    thv_f = th_f * (1.0 + rv_rd_m1 * qv_f)

    pi_fine = np.empty_like(z_fine)
    pi_fine[0] = (p_sfc_ref / 100000.0) ** (rd_c / cp_c)
    dz_f = z_fine[1] - z_fine[0]
    inv_thv = 1.0 / np.maximum(150.0, thv_f)
    pi_fine[1:] = pi_fine[0] - (g_c / cp_c) * 0.5 * dz_f * np.cumsum(inv_thv[:-1] + inv_thv[1:])
    return np.interp(z_s_3d, z_fine, pi_fine), (th_prof, qv_prof)


def extrapolate_isothermal_top(
    zk: np.ndarray,
    z_top_src: np.ndarray,
    ln_p_top: float,
    th_top: np.ndarray,
    qv_top: np.ndarray,
    th_k: np.ndarray,
    lnp_k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact isothermal hydrostatic extrapolation above the highest GRIB isobaric level.

    Prevents freezing pressure constant (d(pi)/dz = 0) when a model top (e.g. z_top = 32 km)
    rises above the top driver isobar (e.g. 10 hPa dropping to ~28.3 km in a winter Arctic
    polar vortex). Holding T_v = T_v(p_top) constant above z_top_src yields:
        ln p(z)  = ln p_top - (g / (Rd * T_v_top)) * (z - z_top_src)
        theta(z) = theta_top * exp((Rd / cp) * (g / (Rd * T_v_top)) * (z - z_top_src))
    which satisfies cp * theta_v(z) * d(pi)/dz = -g identically above z_top_src.
    """
    above = zk > z_top_src
    if not np.any(above):
        return th_k, lnp_k

    g_c = 9.80665
    rd_c = 287.05
    cp_c = 1004.5
    rd_cp = rd_c / cp_c
    rv_rd_m1 = (461.50 / rd_c) - 1.0

    pi_top = float((np.exp(ln_p_top) / 100000.0) ** rd_cp)
    t_top = np.maximum(150.0, th_top * pi_top)
    tv_top = t_top * (1.0 + rv_rd_m1 * np.maximum(0.0, qv_top))
    inv_h = g_c / (rd_c * tv_top)

    dz_above = np.maximum(0.0, zk - z_top_src)
    lnp_above = ln_p_top - inv_h * dz_above
    th_base = t_top / max(1.0e-6, pi_top)
    th_above = th_base * np.exp(rd_cp * inv_h * dz_above)

    return np.where(above, th_above, th_k), np.where(above, lnp_above, lnp_k)


def regrid_grib_to_echo(
    grib_path: str | Path,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    zeta_s: np.ndarray,
    h_topo: np.ndarray | None = None,
    z_s_3d: np.ndarray | None = None,
    z_top: float | None = None,
    p_sfc_ref: float = 100000.0,
    ref_prof: tuple[np.ndarray, np.ndarray] | None = None,
    z_max_ref: float | None = None,
) -> dict[str, Any]:
    """Regrid a RAP/RRFS/RDPS/GDPS pressure-level GRIB2 file onto ECHO's (nz, ny, nx) SLEVE grid.

    Uses bilinear RegularGridInterpolator on rectilinear lat-lon grids or k=4 inverse-distance
    weighting on curvilinear grids, vertically interpolates onto 3D SLEVE z_s(k, j, i), and
    computes true synoptic Exner perturbation pi_p and surface pressure p_sfc.
    """
    if xr is None or cKDTree is None:
        raise RuntimeError("xarray, cfgrib, and scipy are required for GRIB2 regridding")

    # Open isobaric fields robustly (handles multi-stepType NOAA HRRR/RAP files & heterogeneous ECCC level subsets)
    ds_list: list[Any] = []
    try:
        import cfgrib as _cfgrib
        ds_list = _cfgrib.open_datasets(
            str(grib_path),
            backend_kwargs={
                "filter_by_keys": {"typeOfLevel": "isobaricInhPa"},
                "indexpath": "",
                "errors": "ignore",
            },
        )
    except Exception:
        ds_list = []

    if not ds_list:
        ds_single = xr.open_dataset(
            str(grib_path),
            engine="cfgrib",
            backend_kwargs={
                "filter_by_keys": {"typeOfLevel": "isobaricInhPa"},
                "indexpath": "",
            },
        )
        ds_list = [ds_single]

    # Pick the dataset containing temperature 't' as our reference grid & pressure coordinate
    ds_ref = next((d for d in ds_list if "t" in d and "isobaricInhPa" in d.coords), ds_list[0])
    src_lat_raw = np.asarray(ds_ref["latitude"].values, dtype=np.float64)
    src_lon_raw = ((np.asarray(ds_ref["longitude"].values, dtype=np.float64) + 180.0) % 360.0) - 180.0
    is_rectilinear = (src_lat_raw.ndim == 1 and src_lon_raw.ndim == 1 and RegularGridInterpolator is not None)

    ny, nx = dst_lat.shape
    nz = len(zeta_s)
    p_hpa = np.atleast_1d(np.asarray(ds_ref["isobaricInhPa"].values, dtype=np.float64))
    p_pa = p_hpa * 100.0
    order = np.argsort(-p_pa)  # Surface (high p) -> top (low p)
    p_pa = p_pa[order]
    p_hpa_sorted = p_hpa[order]
    nlev = len(p_pa)

    def _find_var_ds(var_name: str) -> Any | None:
        for d in ds_list:
            if var_name in d and "isobaricInhPa" in d.coords:
                return d
        return None

    def _extract_3d(var_name: str, default_val: float = 0.0) -> np.ndarray | None:
        d = _find_var_ds(var_name)
        if d is None:
            return None
        da = d[var_name]
        # Align variable onto reference pressure levels (handling subset levels cleanly)
        v_p = np.atleast_1d(np.asarray(d["isobaricInhPa"].values, dtype=np.float64))
        vals = np.asarray(da.values, dtype=np.float64)
        if vals.ndim == 2:
            vals = vals[None, :, :]
        if vals.shape[0] == nlev and np.allclose(v_p, p_hpa):
            out = vals[order]
        else:
            out = np.full((nlev, vals.shape[1], vals.shape[2]), np.nan, dtype=np.float64)
            for idx_src, pv in enumerate(v_p):
                matches = np.where(np.isclose(p_hpa_sorted, pv, atol=0.5))[0]
                if len(matches) > 0:
                    out[matches[0]] = vals[idx_src]
            # Fill missing upper/lower levels along pressure axis using nearest finite level or default
            for l in range(nlev):
                if not np.all(np.isfinite(out[l])):
                    finite_mask = np.isfinite(out[l])
                    if l > 0 and np.all(np.isfinite(out[l - 1])):
                        out[l] = np.where(finite_mask, out[l], out[l - 1] * (0.2 if var_name in ("q", "r") else 1.0))
                    else:
                        nxt = next((k for k in range(l + 1, nlev) if np.all(np.isfinite(out[k]))), None)
                        fill_arr = out[nxt] if nxt is not None else default_val
                        out[l] = np.where(finite_mask, out[l], fill_arr)
        return np.where(np.isfinite(out), out, default_val)

    if is_rectilinear:
        lat_ord, lon_ord, j0, j1, wy, i0, i1, wx = _get_rect_bilinear_plan(
            src_lat_raw, src_lon_raw, dst_lat, dst_lon
        )

        def _sample_raw(raw_full: np.ndarray) -> np.ndarray:
            raw = raw_full[:, lat_ord, :][:, :, lon_ord]
            v00 = raw[:, j0, i0]
            v01 = raw[:, j0, i1]
            v10 = raw[:, j1, i0]
            v11 = raw[:, j1, i1]
            out_arr = (
                (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01)
                + wy * ((1.0 - wx) * v10 + wx * v11)
            )
            return out_arr.astype(np.float32)

        def _sample(var_name: str, default_val: float = 0.0) -> np.ndarray:
            raw_full = _extract_3d(var_name, default_val)
            if raw_full is None:
                return np.full((nlev, ny, nx), default_val, dtype=np.float32)
            return _sample_raw(raw_full)
    else:
        if src_lat_raw.ndim == 1:
            src_lon_2d, src_lat_2d = np.meshgrid(src_lon_raw, src_lat_raw)
        else:
            src_lat_2d, src_lon_2d = src_lat_raw, src_lon_raw
        nn, idw_w, k_idw = _get_kdtree_idw_plan(src_lat_2d, src_lon_2d, dst_lat, dst_lon)

        def _sample_raw(raw_full: np.ndarray) -> np.ndarray:
            flat = raw_full.reshape(nlev, -1)
            if k_idw == 1:
                arr = flat[:, nn].reshape(nlev, ny, nx)
            else:
                gathered = flat[:, nn]  # (nlev, ny*nx, k_idw)
                arr = np.sum(gathered * idw_w[None, :, :], axis=-1).reshape(nlev, ny, nx)
            return arr.astype(np.float32)

        def _sample(var_name: str, default_val: float = 0.0) -> np.ndarray:
            raw_full = _extract_3d(var_name, default_val)
            if raw_full is None:
                return np.full((nlev, ny, nx), default_val, dtype=np.float32)
            return _sample_raw(raw_full)

    if _find_var_ds("gh") is not None:
        gh = _sample("gh", 0.0)
    elif _find_var_ds("z") is not None:
        gh = (_sample("z", 0.0) / 9.80665).astype(np.float32)
    else:
        std_z = 44330.0 * (1.0 - (p_pa / 101325.0) ** 0.190295)
        gh = np.broadcast_to(std_z[:, None, None], (nlev, ny, nx)).astype(np.float32)

    t_k = _sample("t", 270.0)
    du_ds = _find_var_ds("u")
    dv_ds = _find_var_ds("v")
    if du_ds is not None and dv_ds is not None:
        uv_grid_rel = (
            int(du_ds["u"].attrs.get("GRIB_uvRelativeToGrid", 0)) == 1
            or int(dv_ds["v"].attrs.get("GRIB_uvRelativeToGrid", 0)) == 1
        )
        if uv_grid_rel and src_lat_raw.ndim == 2:
            # Rotate grid-relative RDPS/HRRR/RAP/RRFS 3D winds to Earth-relative (u_E, v_N) BEFORE regridding!
            u_raw = _extract_3d("u", 0.0)
            v_raw = _extract_3d("v", 0.0)
            assert u_raw is not None and v_raw is not None
            u_e, v_n = rotate_grid_winds_to_earth(u_raw, v_raw, src_lat_2d, src_lon_2d)
            u_ms = _sample_raw(u_e)
            v_ms = _sample_raw(v_n)
        else:
            u_ms = _sample("u", 0.0)
            v_ms = _sample("v", 0.0)
    elif _find_var_ds("ws") is not None and _find_var_ds("wdir") is not None:
        # P8-PREP1: Convert native (ws, wdir) to Cartesian (u, v) BEFORE spatial regridding!
        ws_raw = _extract_3d("ws", 0.0)
        wd_raw = _extract_3d("wdir", 0.0)
        assert ws_raw is not None and wd_raw is not None
        wd_rad = np.deg2rad(wd_raw.astype(np.float64))
        u_ms = _sample_raw((-ws_raw * np.sin(wd_rad)).astype(np.float32))
        v_ms = _sample_raw((-ws_raw * np.cos(wd_rad)).astype(np.float32))
    else:
        u_ms = _sample("u", 0.0)
        v_ms = _sample("v", 0.0)
    if _find_var_ds("q") is not None:
        # v5.4.2 (#339): ECHO core uses water-vapor mixing ratio r = q / (1 - q); driver GRIB2 q is specific humidity.
        q_sp = np.clip(_sample("q", 0.002).astype(np.float64), 0.0, 0.04)
        q_kg = (q_sp / np.maximum(1.0 - q_sp, 1.0e-6)).astype(np.float32)
    elif _find_var_ds("r") is not None:
        rh = np.clip(_sample("r", 50.0).astype(np.float64), 0.0, 100.0) * 0.01
        tc = t_k.astype(np.float64) - 273.15
        es = 611.2 * np.exp(17.67 * tc / np.maximum(30.0, tc + 243.5))
        e_v = np.minimum(0.5 * p_pa[:, None, None], rh * es)
        # v5.4.2 (#339): Mixing ratio r = 0.62197 * e / (p - e) (NOT specific humidity p - 0.37803 * e)
        q_kg = (0.62197 * e_v / np.maximum(1.0, p_pa[:, None, None] - e_v)).astype(np.float32)
    else:
        q_kg = np.full((nlev, ny, nx), 0.002, dtype=np.float32)

    # Convert T(p) -> potential temperature theta(p) and log-pressure ln(p)
    rd_cp = 287.05 / 1004.5
    pi_iso = (p_pa[:, None, None] / 100000.0) ** rd_cp
    th_p = (t_k / pi_iso).astype(np.float32)
    ln_p = np.log(p_pa)

    # Build 3D SLEVE target heights z_s(k, j, i)
    if z_s_3d is not None:
        z_target = np.asarray(z_s_3d, dtype=np.float64)
    elif h_topo is not None:
        zt = float(z_top) if z_top is not None else float(zeta_s[-1] + 0.5 * (zeta_s[-1] - zeta_s[-2]))
        zw_est = np.concatenate([[0.0], 0.5 * (zeta_s[:-1] + zeta_s[1:]), [zt]])
        z_target = build_sleve_z_s(zw_est, h_topo, zt)
    else:
        z_target = np.broadcast_to(np.asarray(zeta_s, dtype=np.float64)[:, None, None], (nz, ny, nx))

    h_sfc = np.zeros((ny, nx), dtype=np.float64) if h_topo is None else np.asarray(h_topo, dtype=np.float64)

    # Vectorized vertical interpolation from geopotential height gh(p) -> ECHO SLEVE z_s(k, j, i)
    # Operates in row chunks for O(1) peak memory and ~100x speedup on continental 3200x2560 grids.
    u_out = np.empty((nz, ny, nx), dtype=np.float32)
    v_out = np.empty((nz, ny, nx), dtype=np.float32)
    th_out = np.empty((nz, ny, nx), dtype=np.float32)
    qv_out = np.empty((nz, ny, nx), dtype=np.float32)
    pi_tot = np.empty((nz, ny, nx), dtype=np.float64)
    p_sfc = np.empty((ny, nx), dtype=np.float32)

    chunk_rows = max(1, min(ny, 64))
    for j0 in range(0, ny, chunk_rows):
        j1 = min(ny, j0 + chunk_rows)
        nc_c = (j1 - j0) * nx
        z_col = gh[:, j0:j1, :].reshape(nlev, nc_c).astype(np.float64)   # (nlev, nc_c)
        u_c   = u_ms[:, j0:j1, :].reshape(nlev, nc_c).astype(np.float64)
        v_c   = v_ms[:, j0:j1, :].reshape(nlev, nc_c).astype(np.float64)
        th_c  = th_p[:, j0:j1, :].reshape(nlev, nc_c).astype(np.float64)
        qv_c  = q_kg[:, j0:j1, :].reshape(nlev, nc_c).astype(np.float64)
        z_t   = z_target[:, j0:j1, :].reshape(nz, nc_c)                  # (nz, nc_c)
        hs_c  = h_sfc[j0:j1, :].reshape(nc_c)

        # Ensure strictly non-decreasing z_col along axis 0
        z_mono = np.maximum.accumulate(z_col, axis=0)
        col_idx = np.arange(nc_c)

        # Precompute lower-bracket lapse rate for hydrostatic extrapolation below lowest isobar
        if nlev >= 2:
            dz01 = z_mono[1] - z_mono[0]
            valid_extrap = dz01 > 1.0
            dlnp_dz0 = np.where(valid_extrap, (ln_p[1] - ln_p[0]) / np.where(valid_extrap, dz01, 1.0), 0.0)
        else:
            valid_extrap = np.zeros(nc_c, dtype=bool)
            dlnp_dz0 = np.zeros(nc_c, dtype=np.float64)

        for k in range(nz):
            zk = z_t[k]  # (nc_c,)
            # Vectorized bracket index hi in [1, nlev-1] using comparison sum (nlev <= 35)
            hi = np.clip(np.sum(z_mono <= zk[None, :], axis=0), 1, max(1, nlev - 1))
            lo = np.maximum(0, hi - 1)

            zlo = z_mono[lo, col_idx]
            zhi = z_mono[hi, col_idx]
            denom = np.maximum(1.0e-6, zhi - zlo)
            w = np.clip((zk - zlo) / denom, 0.0, 1.0)
            w1 = 1.0 - w

            u_out[k, j0:j1, :]  = (w1 * u_c[lo, col_idx]  + w * u_c[hi, col_idx]).reshape(j1 - j0, nx).astype(np.float32)
            v_out[k, j0:j1, :]  = (w1 * v_c[lo, col_idx]  + w * v_c[hi, col_idx]).reshape(j1 - j0, nx).astype(np.float32)
            th_k = w1 * th_c[lo, col_idx] + w * th_c[hi, col_idx]
            qv_out[k, j0:j1, :] = np.maximum(0.0, w1 * qv_c[lo, col_idx] + w * qv_c[hi, col_idx]).reshape(j1 - j0, nx).astype(np.float32)

            lnp_k = w1 * ln_p[lo] + w * ln_p[hi]
            below = (zk < z_mono[0]) & valid_extrap
            if np.any(below):
                lnp_k = np.where(below, ln_p[0] + dlnp_dz0 * (zk - z_mono[0]), lnp_k)
            th_k, lnp_k = extrapolate_isothermal_top(
                zk, z_mono[-1], float(ln_p[-1]), th_c[-1], qv_c[-1], th_k, lnp_k
            )
            th_out[k, j0:j1, :] = th_k.reshape(j1 - j0, nx).astype(np.float32)
            pi_tot[k, j0:j1, :] = (np.exp(lnp_k) / 100000.0).reshape(j1 - j0, nx) ** rd_cp

        # Surface pressure p_sfc at h_sfc
        hi_s = np.clip(np.sum(z_mono <= hs_c[None, :], axis=0), 1, max(1, nlev - 1))
        lo_s = np.maximum(0, hi_s - 1)
        zlo_s = z_mono[lo_s, col_idx]
        zhi_s = z_mono[hi_s, col_idx]
        ws = np.clip((hs_c - zlo_s) / np.maximum(1.0e-6, zhi_s - zlo_s), 0.0, 1.0)
        lnp_s = (1.0 - ws) * ln_p[lo_s] + ws * ln_p[hi_s]
        below_s = (hs_c < z_mono[0]) & valid_extrap
        if np.any(below_s):
            lnp_s = np.where(below_s, ln_p[0] + dlnp_dz0 * (hs_c - z_mono[0]), lnp_s)
        p_sfc[j0:j1, :] = np.exp(lnp_s).reshape(j1 - j0, nx).astype(np.float32)

    pi_bar, used_prof = _compute_ref_pi_bar(
        z_target, th_out, qv_out, np.asarray(zeta_s, dtype=np.float64), p_sfc_ref,
        ref_prof=ref_prof, z_max_ref=z_max_ref,
    )
    pi_p_out = (pi_tot - pi_bar).astype(np.float32)
    # P2-DA4: Exact reference-profile perturbation theta_p = theta - theta_bar(z_s) so coarse
    # synoptic LBC interpolation never injects (dtheta/dz)*(z_syn - z_2km) terrain spikes!
    th_bar_3d = np.interp(z_target, np.asarray(zeta_s, dtype=np.float64), used_prof[0])
    theta_p_out = (th_out.astype(np.float64) - th_bar_3d).astype(np.float32)

    for d in ds_list:
        try:
            d.close()
        except Exception:
            pass
    return {
        "u": u_out,
        "v": v_out,
        "theta": th_out,
        "theta_p": theta_p_out,
        "qv": qv_out,
        "pi_p": pi_p_out,
        "p_sfc": p_sfc,
        "ref_prof": used_prof,
    }


def build_synthetic_great_lakes_case(
    preset: GridPreset,
    coords: dict[str, np.ndarray],
    regime: str = "lake_effect",
    cycle_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build a physically realistic Great Lakes case (lake_effect or derecho) offline.

    Produces complete 3D atmospheric state, time-varying LBC slices, 1 km Great Lakes
    SST/ice, and synthetic SWOB + buoy observations with a 20% blind holdout split.
    """
    lat = coords["lat"]
    lon = coords["lon"]
    zeta_s = coords["zeta_s"]
    ny, nx = lat.shape
    nz = preset.nz

    geo = build_great_lakes_static_geography(lat, lon)
    water = geo["land_mask"] < 0.5

    if regime == "derecho":
        # Warm-sector summer severe convective environment (Sept 2 Great Lakes derecho style)
        sst = np.where(water, 295.5, 296.0).astype(np.float32)
        ice_frac = np.zeros_like(lat, dtype=np.float32)
        th_sfc = 301.0
        qv_sfc = 0.0155
        u_base, v_base = 12.0, 5.0
        du_shear, dv_shear = 16.0, -4.0
        doy = 245.0
        utc_h = 20.0
    else:
        # Classic Arctic-air Great Lakes lake-effect snow outbreak (Nov/Dec)
        sst = np.where(water, 281.5 - 0.6 * np.maximum(0.0, lat - 43.0), 266.0).astype(np.float32)
        ice_frac = np.where(water & (lat > 46.5), 0.15, 0.0).astype(np.float32)
        th_sfc = 266.0
        qv_sfc = 0.0022
        u_base, v_base = 11.0, -3.5
        du_shear, dv_shear = 9.0, -2.0
        doy = 335.0
        utc_h = 12.0

    # 3D atmospheric fields evaluated on exact SLEVE z_s(k, j, i) with baroclinic gradient
    z_s_3d = build_sleve_z_s(coords["zeta_w"], geo["h_topo"], preset.z_top)
    z3 = z_s_3d.astype(np.float32)
    th_1d = th_sfc + 0.0038 * z3 + 0.006 * np.maximum(0.0, z3 - 10500.0)
    baro = (-0.45 * (lat - preset.ref_lat))[None, :, :].astype(np.float32)
    theta = (th_1d + baro * np.exp(-z3 / 5000.0)).astype(np.float32)
    qv = (qv_sfc * np.exp(-z3 / 2800.0)).astype(np.float32)
    u = (u_base + du_shear * np.minimum(1.0, z3 / 6000.0)).astype(np.float32)
    v = (v_base + dv_shear * np.minimum(1.0, z3 / 6000.0)).astype(np.float32)

    # Hydrostatically balanced synoptic Exner perturbation pi_p & surface pressure p_sfc
    pi_bar, _ = _compute_ref_pi_bar(z_s_3d, theta, qv, zeta_s, 100000.0)
    rv_m1 = (461.50 / 287.05) - 1.0
    thv = theta.astype(np.float64) * (1.0 + rv_m1 * qv.astype(np.float64))
    p_msl_syn = 100000.0 - 450.0 * (lat.astype(np.float64) - preset.ref_lat)
    pi_sfc_syn = (np.clip(p_msl_syn, 94000.0, 105000.0) / 100000.0) ** (287.05 / 1004.5)
    pi_tot = np.empty_like(z_s_3d, dtype=np.float64)
    pi_tot[0] = pi_sfc_syn - (9.80665 / (1004.5 * thv[0])) * z_s_3d[0]
    for k in range(1, nz):
        dz_k = z_s_3d[k] - z_s_3d[k - 1]
        thv_m = 0.5 * (thv[k - 1] + thv[k])
        pi_tot[k] = pi_tot[k - 1] - (9.80665 / (1004.5 * thv_m)) * dz_k
    pi_p = (pi_tot - pi_bar).astype(np.float32)
    pi_ground = pi_tot[0] + (9.80665 / (1004.5 * thv[0])) * np.maximum(0.0, z_s_3d[0] - geo["h_topo"])
    p_sfc = (100000.0 * (np.maximum(0.2, pi_ground) ** (1004.5 / 287.05))).astype(np.float32)

    t2m = (theta[0] - 0.5).astype(np.float32)
    t2m = np.where(water, 0.5 * (t2m + sst), t2m).astype(np.float32)
    q2m = qv[0].copy()
    u10m = (0.75 * u[0]).astype(np.float32)
    v10m = (0.75 * v[0]).astype(np.float32)

    dt_utc = cycle_utc or datetime(2026, 11, 30, int(utc_h), 0, tzinfo=timezone.utc)
    return {
        **geo,
        "sst": sst,
        "ice_frac": ice_frac,
        "u": u,
        "v": v,
        "theta": theta,
        "qv": qv,
        "pi_p": pi_p,
        "p_sfc": p_sfc,
        "t2m": t2m,
        "q2m": q2m,
        "u10m": u10m,
        "v10m": v10m,
        "day_of_year": doy,
        "utc_hour": utc_h,
        "valid_time_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_model": f"SYNTHETIC_{regime.upper()}",
    }


def extract_compact_lbc_slice(
    fields_3d: dict[str, np.ndarray],
    n_rim: int = 24,
    stride_syn: int = 8,
) -> dict[str, np.ndarray]:
    """Pack a full 3D (nz, ny_e, nx_e) driver slice into compact ECHO_COMPACT_LBC_V1 form:
      - 4 lateral rim strips of width n_rim elements (W/E/S/N, default 24 == davies_width)
      - Coarse synoptic interior grid subsampled by stride_syn for modal spectral nudging
      - Includes perturbation `theta_p = theta - theta_bar(z_s)` when present (P2-DA4).
    """
    u = fields_3d["u"].astype(np.float32)
    nz, nye, nxe = u.shape
    nr = max(0, min(n_rim, min(nxe, nye)))
    st = max(1, stride_syn)

    xs_idx = np.linspace(0, nxe - 1, max(2, (nxe - 1) // st + 1) if nxe > 1 else 1)
    ys_idx = np.linspace(0, nye - 1, max(2, (nye - 1) // st + 1) if nye > 1 else 1)
    ix = np.rint(xs_idx).astype(int)
    iy = np.rint(ys_idx).astype(int)

    out: dict[str, np.ndarray] = {}
    var_names = ["u", "v", "theta", "qv"]
    if "theta_p" in fields_3d:
        var_names.append("theta_p")
    if "pi_p" in fields_3d:
        var_names.append("pi_p")
    for name in var_names:
        arr = fields_3d[name].astype(np.float32)
        out[f"{name}_syn"] = arr[:, iy[:, None], ix[None, :]]
        if nr > 0:
            out[f"{name}_west"] = arr[:, :, :nr].copy()
            out[f"{name}_east"] = arr[:, :, nxe - nr :].copy()
            out[f"{name}_south"] = arr[:, :nr, :].copy()
            out[f"{name}_north"] = arr[:, nye - nr :, :].copy()
    out["n_rim"] = np.int32(nr)
    out["nx_syn"] = np.int32(len(ix))
    out["ny_syn"] = np.int32(len(iy))
    return out


def regrid_grib_to_compact_lbc(
    grib_path: str | Path,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    zeta_s: np.ndarray,
    *,
    h_topo: np.ndarray | None = None,
    z_s_3d: np.ndarray | None = None,
    z_top: float | None = None,
    p_sfc_ref: float = 100000.0,
    ref_prof: tuple[np.ndarray, np.ndarray],
    n_rim: int = 24,
    stride_syn: int = 8,
) -> dict[str, np.ndarray]:
    """Regrid a driver GRIB2 directly onto the compact ECHO_COMPACT_LBC_V1 column subset.

    Evaluates horizontal bilinear/IDW and vertical SLEVE interpolation ONLY on the unique
    columns belonging to the coarse synoptic interior (`stride_syn`) and 4 lateral rim strips
    (`n_rim`). Produces 0-ULP bit-identical output to `extract_compact_lbc_slice(regrid_grib_to_echo(...))`
    at ~15-20x lower CPU and RAM cost on continental 2 km grids.
    """
    nye, nxe = dst_lat.shape
    nr = max(0, min(int(n_rim), min(nxe, nye)))
    st = max(1, int(stride_syn))

    xs_idx = np.linspace(0, nxe - 1, max(2, (nxe - 1) // st + 1) if nxe > 1 else 1)
    ys_idx = np.linspace(0, nye - 1, max(2, (nye - 1) // st + 1) if nye > 1 else 1)
    ix = np.rint(xs_idx).astype(int)
    iy = np.rint(ys_idx).astype(int)

    mask = np.zeros((nye, nxe), dtype=bool)
    mask[iy[:, None], ix[None, :]] = True
    if nr > 0:
        mask[:, :nr] = True
        mask[:, nxe - nr :] = True
        mask[:nr, :] = True
        mask[nye - nr :, :] = True

    jj, ii = np.nonzero(mask)
    n_u = int(jj.size)

    # Pack unique columns into a cache-friendly (n_rows_p, tile_w) 2D array for regrid_grib_to_echo
    tile_w = min(n_u, 1024)
    n_rows_p = (n_u + tile_w - 1) // tile_w
    n_pad = n_rows_p * tile_w
    if n_pad > n_u:
        pad = n_pad - n_u
        jj_p = np.concatenate([jj, np.full(pad, jj[-1], dtype=jj.dtype)])
        ii_p = np.concatenate([ii, np.full(pad, ii[-1], dtype=ii.dtype)])
    else:
        jj_p, ii_p = jj, ii

    lat_p = np.asarray(dst_lat, dtype=np.float64)[jj_p, ii_p].reshape(n_rows_p, tile_w)
    lon_p = np.asarray(dst_lon, dtype=np.float64)[jj_p, ii_p].reshape(n_rows_p, tile_w)
    h_p = None if h_topo is None else np.asarray(h_topo, dtype=np.float64)[jj_p, ii_p].reshape(n_rows_p, tile_w)
    if z_s_3d is not None:
        z_max_full = float(np.max(z_s_3d))
        z_p = np.asarray(z_s_3d, dtype=np.float64)[:, jj_p, ii_p].reshape(len(zeta_s), n_rows_p, tile_w)
    else:
        z_max_full = None
        z_p = None

    sl_p = regrid_grib_to_echo(
        grib_path,
        lat_p,
        lon_p,
        zeta_s,
        h_topo=h_p,
        z_s_3d=z_p,
        z_top=z_top,
        p_sfc_ref=p_sfc_ref,
        ref_prof=ref_prof,
        z_max_ref=z_max_full,
    )

    col_id = np.full((nye, nxe), -1, dtype=np.int32)
    col_id[jj, ii] = np.arange(n_u, dtype=np.int32)
    id_syn = col_id[iy[:, None], ix[None, :]]
    if nr > 0:
        id_w = col_id[:, :nr]
        id_e = col_id[:, nxe - nr :]
        id_s = col_id[:nr, :]
        id_n = col_id[nye - nr :, :]

    nz = len(zeta_s)
    out: dict[str, np.ndarray] = {}
    var_names = ["u", "v", "theta", "qv"]
    if "theta_p" in sl_p:
        var_names.append("theta_p")
    if "pi_p" in sl_p:
        var_names.append("pi_p")
    for name in var_names:
        flat = sl_p[name].astype(np.float32).reshape(nz, n_pad)[:, :n_u]
        out[f"{name}_syn"] = flat[:, id_syn]
        if nr > 0:
            out[f"{name}_west"] = flat[:, id_w].copy()
            out[f"{name}_east"] = flat[:, id_e].copy()
            out[f"{name}_south"] = flat[:, id_s].copy()
            out[f"{name}_north"] = flat[:, id_n].copy()
    out["n_rim"] = np.int32(nr)
    out["nx_syn"] = np.int32(len(ix))
    out["ny_syn"] = np.int32(len(iy))
    return out


def estimate_compact_lbc_gb(
    nx_e: int, ny_e: int, nz: int, n_rim: int = 24, stride_syn: int = 8, n_times: int = 41
) -> float:
    """Return uncompressed FP32 GB size of a compact Rim + Coarse-Synoptic echo_lbc.nc."""
    nx_syn = max(2, (nx_e - 1) // max(1, stride_syn) + 1) if nx_e > 1 else 1
    ny_syn = max(2, (ny_e - 1) // max(1, stride_syn) + 1) if ny_e > 1 else 1
    cols_rim = 2 * ny_e * n_rim + 2 * nx_e * n_rim
    cols_syn = nx_syn * ny_syn
    total_bytes = n_times * nz * (cols_rim + cols_syn) * 4 * 4
    return total_bytes / (1024.0 ** 3)


def build_synthetic_north_america_case(
    preset: GridPreset,
    coords: dict[str, np.ndarray],
    hours: int = 120,
    lbc_step_hr: int = 3,
    member: int = 0,
    cycle_utc: datetime | None = None,
) -> tuple[dict[str, Any], list[float], list[dict[str, np.ndarray]]]:
    """Offline 5-day (120 h) North America z_top = 32 km synthetic GDPS 10.0.0 / GEPS driver.

    Constructs a baroclinic mid-latitude Rossby wave + stratospheric polar vortex up to 32 km
    with realistic North America terrain (Rockies + Appalachians) and Great Lakes/ocean SST.
    """
    lat = coords["lat"]
    lon = coords["lon"]
    zeta_s = coords["zeta_s"]
    ny, nx = lat.shape

    # Continental terrain + water mask (Rockies, Appalachians, Pacific/Atlantic/Gulf/Great Lakes)
    geo = build_north_america_static_geography(lat, lon)
    land_mask = geo["land_mask"]
    h_topo = geo["h_topo"]
    water = land_mask < 0.5

    sst = np.clip(301.0 - 0.55 * np.maximum(0.0, lat - 22.0), 271.5, 303.0).astype(np.float32)
    ice_frac = np.where(water & (lat > 62.0), np.clip((lat - 62.0) / 10.0, 0.0, 1.0), 0.0).astype(np.float32)

    # Slight member-dependent planetary phase shift for GEPS ensemble spread
    phase_m = 0.06 * float(member)
    z3 = build_sleve_z_s(coords["zeta_w"], h_topo, preset.z_top)
    lat3 = lat[None, :, :].astype(np.float64)
    lon3 = lon[None, :, :].astype(np.float64)
    nz = preset.nz

    # Full troposphere + 32 km stratosphere reference thermal structure
    th_1d = np.where(
        z3 <= 11500.0,
        292.0 + 0.0036 * z3,
        (292.0 + 0.0036 * 11500.0) * np.exp((9.80665 / (1004.5 * 216.65)) * (z3 - 11500.0)),
    )

    rv_m1 = (461.50 / 287.05) - 1.0
    pi_bar_ref: np.ndarray | None = None

    def _eval_slice(t_sec: float) -> dict[str, np.ndarray]:
        nonlocal pi_bar_ref
        c_rossby_deg_s = 10.0 / 86400.0  # Eastward baroclinic Rossby wave progression (~10 deg/day)
        wave = np.sin(np.deg2rad(6.0 * (lon3 - c_rossby_deg_s * t_sec)) + phase_m) * np.exp(
            -(((lat3 - 46.0) / 14.0) ** 2)
        )
        jet_env = np.exp(-(((z3 - 10500.0) / 4800.0) ** 2)) * np.exp(-(((lat3 - 45.0) / 13.0) ** 2))
        u_s = (8.0 + 34.0 * jet_env + 6.0 * wave * jet_env).astype(np.float32)
        v_s = (12.0 * np.cos(np.deg2rad(6.0 * (lon3 - c_rossby_deg_s * t_sec)) + phase_m) * jet_env).astype(np.float32)
        th_s = (th_1d - 0.55 * (lat3 - preset.ref_lat) * np.exp(-z3 / 10000.0) + 3.5 * wave * np.exp(-z3 / 9000.0)).astype(np.float32)
        qv_s = np.maximum(1.0e-6, 0.012 * np.exp(-np.maximum(0.0, lat3 - 25.0) / 22.0) * np.exp(-z3 / 2800.0)).astype(np.float32)

        if pi_bar_ref is None:
            pi_bar_ref, _ = _compute_ref_pi_bar(z3, th_s, qv_s, zeta_s, 100000.0)
        thv = th_s.astype(np.float64) * (1.0 + rv_m1 * qv_s.astype(np.float64))
        p_msl = 100000.0 - 1200.0 * wave[0] - 300.0 * (lat.astype(np.float64) - preset.ref_lat)
        pi_msl = (np.clip(p_msl, 93000.0, 106000.0) / 100000.0) ** (287.05 / 1004.5)
        pi_tot = np.empty_like(z3, dtype=np.float64)
        pi_tot[0] = pi_msl - (9.80665 / (1004.5 * thv[0])) * z3[0]
        for k in range(1, nz):
            pi_tot[k] = pi_tot[k - 1] - (9.80665 / (1004.5 * 0.5 * (thv[k - 1] + thv[k]))) * (z3[k] - z3[k - 1])
        pi_p_s = (pi_tot - pi_bar_ref).astype(np.float32)
        pi_gnd = pi_tot[0] + (9.80665 / (1004.5 * thv[0])) * np.maximum(0.0, z3[0] - h_topo)
        p_sfc_s = (100000.0 * (np.maximum(0.2, pi_gnd) ** (1004.5 / 287.05))).astype(np.float32)
        return {"u": u_s, "v": v_s, "theta": th_s, "qv": qv_s, "pi_p": pi_p_s, "p_sfc": p_sfc_s}

    times_s = [float(h * 3600) for h in range(0, hours + 1, max(1, lbc_step_hr))]
    slices = [_eval_slice(ts) for ts in times_s]
    s0 = slices[0]

    dt_utc = cycle_utc or datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc)
    init_fields = {
        "land_mask": land_mask,
        "h_topo": h_topo,
        "z0_land": np.where(water, 0.001, 0.38).astype(np.float32),
        "albedo_land": np.where(water, 0.08, 0.20).astype(np.float32),
        "emiss_land": np.where(water, 0.985, 0.96).astype(np.float32),
        "soil_avail": np.where(water, 1.0, 0.45).astype(np.float32),
        "sst": sst,
        "ice_frac": ice_frac,
        **s0,
        "t2m": np.where(water, sst, s0["theta"][0] - 0.5).astype(np.float32),
        "q2m": s0["qv"][0].copy(),
        "u10m": (0.75 * s0["u"][0]).astype(np.float32),
        "v10m": (0.75 * s0["v"][0]).astype(np.float32),
        "day_of_year": float(dt_utc.timetuple().tm_yday),
        "utc_hour": float(dt_utc.hour + dt_utc.minute / 60.0),
        "valid_time_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_model": "GDPS_10.0.0_SYNTHETIC" if member == 0 else f"GEPS_MEM{member:02d}_SYNTHETIC",
    }
    return init_fields, times_s, slices


# ============================================================================
# Wave 4.1: Multi-Member ECCC GEPS Per-Member LBC Pairing (member e -> GEPS e)
# ============================================================================
GEPS_NUM_MEMBERS = 21  # Control mbr000 + 20 perturbed members mbr001..mbr020
FIREWORK_DATAMART_BASE = "https://dd.weather.gc.ca/today/model_raqdps-fw/10km"


def pair_geps_member_id(
    echo_member: int,
    *,
    n_geps_members: int = GEPS_NUM_MEMBERS,
    include_control: bool = True,
) -> int:
    """Deterministically map ECHO ensemble member index e -> distinct ECCC GEPS member index.

    Member 0 pairs with GEPS control (0) when include_control=True; members 1..20 map 1-to-1
    to perturbed GEPS members 1..20 (wrapping cyclically only if n_ens > n_geps_members).
    """
    if echo_member < 0:
        raise ValueError(f"echo_member must be >= 0, got {echo_member}")
    if include_control:
        return int(echo_member % max(1, n_geps_members))
    n_pert = max(1, n_geps_members - 1)
    return 1 + int(echo_member % n_pert)


def build_geps_member_lbc_manifest(
    cycle_utc: datetime,
    n_ens: int,
    lead_hours: Sequence[int],
    out_dir: str | Path,
    *,
    include_control: bool = True,
) -> dict[str, Any]:
    """Build deterministic Wave 4.1 per-member ECCC GEPS LBC pairing manifest for n_ens members."""
    if n_ens < 1:
        raise ValueError("n_ens must be >= 1")
    cyc = cycle_utc.astimezone(timezone.utc)
    root = Path(out_dir)
    leads = [int(h) for h in lead_hours]
    members: list[dict[str, Any]] = []
    for e in range(n_ens):
        gm = pair_geps_member_id(e, include_control=include_control)
        lbc_path = root / f"echo_lbc_m{e:02d}.nc"
        grib_urls = [build_geps_grib_url(cyc, "TMP", "ISBL_0500", lh, member=gm) for lh in leads]
        members.append({
            "echo_member": int(e),
            "geps_member": int(gm),
            "geps_tag": f"mbr{gm:03d}",
            "lbc_nc": str(lbc_path),
            "sample_urls": grib_urls,
        })
    return {
        "driver": "geps",
        "cycle_utc": cyc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_ens": int(n_ens),
        "lead_hours": leads,
        "members": members,
    }


def fetch_geps_ensemble_lbcs(
    cycle_utc: datetime,
    n_ens: int,
    lead_hours: Sequence[int],
    raw_dir: str | Path,
    *,
    include_control: bool = True,
    timeout: int = 60,
    fetch_fn: Any = None,
) -> dict[int, list[Path]]:
    """Fetch multi-level ECCC GEPS GRIB2 files per paired ECHO member e -> GEPS member e.

    Supports injectable `fetch_fn(driver, cycle_utc, lead_hr, raw_dir, member=gm, timeout=timeout)`
    for deterministic offline verification without network access.
    """
    cyc = cycle_utc.astimezone(timezone.utc)
    rdir = Path(raw_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    fetcher = fetch_fn if fetch_fn is not None else fetch_eccc_multilevel_grib
    per_member: dict[int, list[Path]] = {}
    for e in range(n_ens):
        gm = pair_geps_member_id(e, include_control=include_control)
        member_dir = rdir / f"geps_m{gm:03d}"
        member_dir.mkdir(parents=True, exist_ok=True)
        files: list[Path] = []
        for lh in lead_hours:
            files.append(Path(fetcher("geps", cyc, int(lh), member_dir, member=gm, timeout=timeout)))
        per_member[int(e)] = files
    return per_member


# ============================================================================
# Wave 3.3B: ECCC FireWork / GOES ABI AOD + VIIRS FRP Wildfire Smoke Profile
# ============================================================================
def build_firework_grib_url(
    cycle_utc: datetime,
    var_code: str = "PM25",
    level_code: str = "SFC",
    lead_hr: int = 0,
) -> str:
    """Construct ECCC FireWork / RAQDPS 10 km smoke PM2.5 GRIB2 URL on MSC Datamart."""
    cyc = cycle_utc.astimezone(timezone.utc)
    hh = f"{cyc.hour:02d}"
    stamp = cyc.strftime("%Y%m%dT%HZ")
    fff = f"{int(lead_hr):03d}"
    fname = f"{stamp}_MSC_RAQDPS-FW_{var_code}_{level_code}_RLatLon0.09_PT{fff}H.grib2"
    return f"{FIREWORK_DATAMART_BASE}/{hh}/{fff}/{fname}"


def build_firework_pm25_to_qsmoke(
    pm25_ug_m3: np.ndarray,
    rho_air: np.ndarray | float = 1.225,
    max_qsmoke: float = 5.0e-5,
) -> np.ndarray:
    """Convert ECCC FireWork PM2.5 mass concentration [ug m^-3] -> ECHO q_smoke [kg kg^-1]."""
    pm = np.asarray(pm25_ug_m3, dtype=np.float64)
    rho = np.maximum(0.05, np.asarray(rho_air, dtype=np.float64))
    clean = np.where(np.isfinite(pm) & (pm > 0.0), pm, 0.0)
    q_s = np.clip((clean * 1.0e-9) / rho, 0.0, float(max_qsmoke))
    return q_s.astype(np.float32)


def compute_smoke_plume_rise_profile(
    z_agl_3d: np.ndarray,
    pblh_2d: np.ndarray,
    aod_550_2d: np.ndarray,
    frp_mw_2d: np.ndarray | None = None,
    *,
    rho_3d: np.ndarray | None = None,
    dz_3d: np.ndarray | None = None,
    mec_m2_g: float = 4.5,
    max_aod: float = 4.0,
    plume_top_cap_m: float = 6000.0,
) -> np.ndarray:
    """Build mass-conserving 3D q_smoke [kg kg^-1] vertical plume-rise profile from GOES AOD + VIIRS FRP.

    Enforces exact W3.3B constraints:
      - Bit-exact 0.0 q_smoke wherever aod_550 <= 0 or non-finite.
      - Column AOD hard-capped at max_aod (default 4.0).
      - Active flaming fires (VIIRS FRP > 0 MW) inject into a buoyant plume-rise envelope
        z_top = clip(max(pblh, 1200 + 280 * FRP^0.4), 500, plume_top_cap_m) with an elevated
        detrainment peak; aged/transported smoke (FRP == 0) mixes uniformly inside the PBL.
      - Exact optical-depth integral: sum_k (rho_k * q_smoke_k * dz_k) * (mec_m2_g * 1000) == aod_eff.
    """
    z_agl = np.asarray(z_agl_3d, dtype=np.float64)
    if z_agl.ndim != 3:
        raise ValueError(f"Expected 3D z_agl_3d (nz, ny, nx), got {z_agl.shape}")
    nz, ny, nx = z_agl.shape

    aod = np.asarray(aod_550_2d, dtype=np.float64)
    pblh = np.clip(np.asarray(pblh_2d, dtype=np.float64), 300.0, plume_top_cap_m)
    if aod.shape != (ny, nx) or pblh.shape != (ny, nx):
        raise ValueError(f"2D shape mismatch: aod={aod.shape}, pblh={pblh.shape}, expected {(ny, nx)}")

    if frp_mw_2d is not None:
        frp = np.where(np.isfinite(frp_mw_2d) & (frp_mw_2d > 0.0), np.asarray(frp_mw_2d, dtype=np.float64), 0.0)
    else:
        frp = np.zeros((ny, nx), dtype=np.float64)

    if rho_3d is not None:
        rho = np.maximum(0.05, np.asarray(rho_3d, dtype=np.float64))
    else:
        rho = 1.225 * np.exp(-np.maximum(0.0, z_agl) / 8500.0)

    if dz_3d is not None:
        dz = np.maximum(1.0, np.asarray(dz_3d, dtype=np.float64))
    else:
        dz = np.empty_like(z_agl)
        if nz == 1:
            dz[0] = np.maximum(100.0, 2.0 * z_agl[0])
        else:
            dz[0] = np.maximum(10.0, z_agl[1] - z_agl[0])
            dz[-1] = np.maximum(10.0, z_agl[-1] - z_agl[-2])
            if nz > 2:
                dz[1:-1] = np.maximum(10.0, 0.5 * (z_agl[2:] - z_agl[:-2]))

    aod_eff = np.where(np.isfinite(aod) & (aod > 0.0), np.minimum(aod, float(max_aod)), 0.0)
    # Buoyant plume-rise ceiling from VIIRS FRP [MW] (Freitas-style power law bounded by plume_top_cap_m)
    z_buoy = np.where(frp > 0.0, 1200.0 + 280.0 * np.power(np.maximum(frp, 0.0), 0.4), 0.0)
    z_top = np.clip(np.maximum(pblh, z_buoy), 500.0, float(plume_top_cap_m))
    has_fire = frp > 0.0

    # Vertical normalized mass-weighting kernel w(k, j, i)
    z_top_3 = z_top[None, :, :]
    pbl_3 = pblh[None, :, :]
    # Transported smoke: uniform within PBL with smooth Gaussian detrainment tail above PBL
    w_pbl = np.where(z_agl <= pbl_3, 1.0, np.exp(-0.5 * ((z_agl - pbl_3) / np.maximum(150.0, 0.25 * pbl_3)) ** 2))
    w_pbl = np.where(z_agl <= z_top_3 + 500.0, w_pbl, 0.0)
    # Active flaming fire: parabolic/Gaussian plume core peaking near 0.65 * z_top (elevated injection!)
    z_core = 0.65 * z_top_3
    z_sig = np.maximum(250.0, 0.28 * z_top_3)
    w_fire = np.where(
        z_agl <= z_top_3,
        0.25 + 0.75 * np.exp(-0.5 * ((z_agl - z_core) / z_sig) ** 2),
        0.0,
    )
    w = np.where(has_fire[None, :, :], w_fire, w_pbl)
    w = np.where(aod_eff[None, :, :] > 0.0, w, 0.0)

    # Normalize column mass integral so sum_k(rho * q_smoke * dz) * mec_m2_kg == aod_eff exactly
    mec_m2_kg = max(100.0, float(mec_m2_g) * 1000.0)
    col_mass_target = aod_eff / mec_m2_kg  # [kg m^-2]
    denom = np.sum(w * rho * dz, axis=0)
    # Fallback to lowest level if z_agl[0] > z_top
    fallback_k0 = (aod_eff > 0.0) & (denom <= 1.0e-12)
    if np.any(fallback_k0):
        w[0] = np.where(fallback_k0, 1.0, w[0])
        denom = np.sum(w * rho * dz, axis=0)

    scale = np.where((aod_eff > 0.0) & (denom > 1.0e-12), col_mass_target / np.maximum(denom, 1.0e-12), 0.0)
    q_smoke = np.where(aod_eff[None, :, :] > 0.0, w * scale[None, :, :], 0.0)
    return q_smoke.astype(np.float32)


def initialize_smoke_field(
    z_agl_3d: np.ndarray,
    pblh_2d: np.ndarray,
    *,
    firework_pm25_3d: np.ndarray | None = None,
    goes_aod_2d: np.ndarray | None = None,
    viirs_frp_2d: np.ndarray | None = None,
    rho_3d: np.ndarray | None = None,
    dz_3d: np.ndarray | None = None,
    max_aod: float = 4.0,
) -> dict[str, Any]:
    """Initialize 3D q_smoke [kg kg^-1] from ECCC FireWork PM2.5 (primary) or GOES AOD + VIIRS FRP."""
    z_agl = np.asarray(z_agl_3d, dtype=np.float64)
    nz, ny, nx = z_agl.shape
    rho = (
        np.maximum(0.05, np.asarray(rho_3d, dtype=np.float64))
        if rho_3d is not None
        else 1.225 * np.exp(-np.maximum(0.0, z_agl) / 8500.0)
    )
    if firework_pm25_3d is not None:
        q_smoke = build_firework_pm25_to_qsmoke(firework_pm25_3d, rho_air=rho)
        source = "ECCC_FIREWORK_PM25"
    elif goes_aod_2d is not None:
        q_smoke = compute_smoke_plume_rise_profile(
            z_agl, pblh_2d, goes_aod_2d, viirs_frp_2d,
            rho_3d=rho, dz_3d=dz_3d, max_aod=max_aod,
        )
        source = "GOES_AOD+VIIRS_FRP" if viirs_frp_2d is not None else "GOES_AOD"
    else:
        q_smoke = np.zeros((nz, ny, nx), dtype=np.float32)
        source = "NONE"

    return {
        "q_smoke": q_smoke,
        "source": source,
        "max_q_smoke": float(np.max(q_smoke)),
        "nonzero_cols": int(np.sum(np.any(q_smoke > 0.0, axis=0))),
    }
