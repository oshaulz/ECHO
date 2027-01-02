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
import sys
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
# Global concurrency cap for ECMWF AWS S3 open-data bucket to avoid 503 SlowDown throttling
_ECMWF_S3_SEMAPHORE = threading.Semaphore(4)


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

_PREP_DIR = str(Path(__file__).resolve().parent)
if _PREP_DIR not in sys.path:
    sys.path.insert(0, _PREP_DIR)
if __package__:
    from .grid import GridPreset, build_sleve_z_s  # noqa: E402
else:
    from grid import GridPreset, build_sleve_z_s  # noqa: E402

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
ECMWF_GCS_BASE = "https://storage.googleapis.com/ecmwf-open-data"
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
    # Preserve cold sea-ice pack (TMP <= 265 K) independently of the open-water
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
    resolution: str = "0p25",
    subset: str | None = None,
) -> str:
    """Construct ECMWF IFS (0p25 or 0p1) Open Data GRIB2 or .index URL (AWS S3 or data.ecmwf.int)."""
    res = str(resolution).strip().lower()
    if res not in ("0p25", "0p1"):
        raise ValueError(f"Unsupported ECMWF resolution: {resolution!r} (expected '0p25' or '0p1')")
    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    if stream is not None:
        st = stream
    elif res == "0p1":
        # Both 00Z/12Z and 06Z/18Z publish under stream 'oper' at 0p1
        st = "oper"
    else:
        st = ecmwf_stream_for_cycle(cycle_utc)
    sub_tag = f"-{subset.strip().lower()}" if subset else ""
    return (
        f"{base_url.rstrip('/')}/{ymd}/{hh}z/ifs/{res}/{st}/"
        f"{ymd}{hh}0000-{int(lead_hr)}h-{st}-fc{sub_tag}.{ext}"
    )


def _ecmwf_candidate_grib_urls(
    cycle_utc: datetime,
    lead_hr: int,
    *,
    resolution: str = "0p25",
    subset: str | None = None,
) -> list[tuple[str, str]]:
    """Return ordered (stream, grib2_url) candidates: GCS primary, AWS S3 & data.ecmwf.int mirrors.

    At 0p1, tries 'oper' first for all cycles (00/06/12/18Z) with 'scda' fallback on 06/18Z.
    At 0p25, tries 'oper' for 00/12Z; for 06/18Z tries 'scda' first (historical archive) and
    falls back to 'oper' (modern IFS cycle layout).
    """
    res = str(resolution).strip().lower()
    primary_stream = ecmwf_stream_for_cycle(cycle_utc)
    if res == "0p1":
        streams = ["oper"] if primary_stream == "oper" else ["oper", "scda"]
    else:
        streams = [primary_stream] if primary_stream == "oper" else ["scda", "oper"]
    out: list[tuple[str, str]] = []
    for st in streams:
        for base in (ECMWF_GCS_BASE, ECMWF_AWS_BASE, ECMWF_CDN_BASE):
            out.append((st, build_ecmwf_grib_url(
                cycle_utc, lead_hr, base_url=base, stream=st, ext="grib2",
                resolution=res, subset=subset,
            )))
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
    # Also fetch GDPS/RDPS deep soil temperature layers (10-40cm / 10-200cm / 40-100cm / 100-200cm)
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
    is_ecmwf_s3 = "ecmwf-forecasts.s3." in url
    max_attempts = max(1, int(retries))
    sess = session if session is not None else _get_http_session()
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            if is_ecmwf_s3:
                _ECMWF_S3_SEMAPHORE.acquire()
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
            finally:
                if is_ecmwf_s3:
                    _ECMWF_S3_SEMAPHORE.release()
        except Exception as exc:
            last_err = exc
            status_code: int | None = None
            retry_after: float | None = None
            if isinstance(exc, urllib.error.HTTPError):
                status_code = int(exc.code)
            else:
                resp_obj = getattr(exc, "response", None)
                if resp_obj is not None and getattr(resp_obj, "status_code", None) is not None:
                    status_code = int(resp_obj.status_code)
                    ra_hdr = getattr(resp_obj, "headers", {}).get("Retry-After")
                    if ra_hdr is not None:
                        try:
                            retry_after = float(ra_hdr)
                        except ValueError:
                            retry_after = None
            if status_code in non_retryable:
                raise
            if attempt + 1 < max_attempts:
                delay = min(15.0, float(backoff_base) * (2 ** attempt))
                if retry_after is not None and retry_after > 0.0:
                    delay = max(delay, min(20.0, retry_after))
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
        num_raw = obj.get("number")
        records.append({
            "offset": offset,
            "length": length,
            "end": offset + length - 1,
            "param": str(obj.get("param", "")).strip(),
            "levtype": str(obj.get("levtype", "")).strip(),
            "levelist": "" if lvl_raw is None else str(lvl_raw).strip(),
            "step": str(obj.get("step", "")).strip(),
            "stream": str(obj.get("stream", "")).strip(),
            "type": str(obj.get("type", "")).strip(),
            "number": "" if num_raw is None else str(num_raw).strip(),
        })
    records.sort(key=lambda r: r["offset"])
    return records


def _fetch_ecmwf_index_with_failover(
    cycle_utc: datetime,
    lead_hr: int,
    *,
    resolution: str = "0p25",
    subset: str | None = None,
    timeout: int = 30,
    retries: int = 6,
    backoff_base: float = 0.75,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Fetch ECMWF .index from AWS S3 with exponential backoff and automatic data.ecmwf.int failover.

    Returns `(active_grib_url, same_stream_fallback_grib_urls, parsed_entries)`.
    """
    candidates = _ecmwf_candidate_grib_urls(
        cycle_utc, lead_hr, resolution=resolution, subset=subset
    )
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
    res_label = f"{resolution}" + (f"/{subset}" if subset else "")
    raise RuntimeError(
        f"Failed to fetch ECMWF IFS {res_label} .index for {cycle_utc.isoformat()} f{lead_hr:03d}: "
        + "; ".join(errors)
    )


def _fetch_ecmwf_index_subset_bytes(
    grib_url: str,
    fallback_urls: Sequence[str],
    records: list[dict[str, Any]],
    *,
    timeout: int = 60,
    max_workers: int = 4,
    retries: int = 6,
    backoff_base: float = 0.75,
) -> bytes:
    """Download selected ECMWF .index GRIB2 records via coalesced parallel HTTP Range requests with CDN failover."""
    spans = _coalesce_contiguous_ranges(records)
    if not spans:
        raise RuntimeError(f"No matching ECMWF GRIB2 records selected for {grib_url}")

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
    return b"".join(chunks)


def _download_ecmwf_index_subset(
    grib_url: str,
    fallback_urls: Sequence[str],
    dst_path: Path,
    records: list[dict[str, Any]],
    *,
    timeout: int = 60,
    max_workers: int = 4,
    retries: int = 6,
    backoff_base: float = 0.75,
) -> Path:
    """Download selected ECMWF .index GRIB2 records atomically (.tmp.<pid> + replace) with CDN failover."""
    data = _fetch_ecmwf_index_subset_bytes(
        grib_url, fallback_urls, records,
        timeout=timeout, max_workers=max_workers, retries=retries, backoff_base=backoff_base,
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(f"{dst_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as fout:
            fout.write(data)
        tmp.replace(dst_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dst_path


def _select_ecmwf_pl_records(
    entries: Sequence[dict[str, Any]],
    *,
    cycle_utc: datetime | None = None,
    lead_hr: int = 0,
) -> list[dict[str, Any]]:
    """Select 3D isobaric records (t, u, v, gh/z, q/r) across ECMWF_PRESSURE_LEVELS_HPA."""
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
        cyc_s = cycle_utc.isoformat() if cycle_utc is not None else "unknown"
        raise RuntimeError(
            f"ECMWF 3D .index selection for {cyc_s} f{lead_hr:03d} found only {n_tmp} temperature levels"
        )
    return selected


def _select_ecmwf_sfc_records(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select surface & 4-layer soil records (excluding asn/tp) from an ECMWF .index inventory."""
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
    return selected


def fetch_ecmwf_multilevel_grib(
    cycle_utc: datetime,
    lead_hr: int,
    raw_dir: Path,
    timeout: int = 60,
    *,
    ecmwf_res: str = "auto",
    retries: int = 4,
    backoff_base: float = 0.75,
) -> Path:
    """Download ECMWF IFS (0p1 preferred with automatic 0p25 fallback) 3D isobaric GRIB2 subset.

    Selects t, u, v, gh (falling back to z on any level missing gh), and q (falling back to r on
    any level missing q) across ECMWF_PRESSURE_LEVELS_HPA (1000..10 hPa, 14 levels).
    When `ecmwf_res="auto"` (default), tries the 0.1 deg split `-pl` file first (GCS primary with
    AWS S3 + data.ecmwf.int failover) and seamlessly falls back to the 0.25 deg combined file if 0p1 is unavailable.
    """
    res_mode = str(ecmwf_res).strip().lower()
    if res_mode not in ("auto", "0p1", "0p25"):
        raise ValueError(f"Unsupported ecmwf_res: {ecmwf_res!r} (expected 'auto', '0p1', or '0p25')")

    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    path_0p1 = raw_dir / f"ecmwf_0p1_3d_{ymd}{hh}_f{lead_hr:03d}.grib2"
    path_0p25 = raw_dir / f"ecmwf_3d_{ymd}{hh}_f{lead_hr:03d}.grib2"

    if res_mode in ("auto", "0p1") and path_0p1.exists() and path_0p1.stat().st_size > 16384:
        return path_0p1
    if res_mode == "0p25" and path_0p25.exists() and path_0p25.stat().st_size > 16384:
        return path_0p25

    plan: list[tuple[str, str | None, Path]] = []
    if res_mode in ("auto", "0p1"):
        plan.append(("0p1", "pl", path_0p1))
    if res_mode in ("auto", "0p25"):
        plan.append(("0p25", None, path_0p25))

    last_err: Exception | None = None
    for res, subset, dst_path in plan:
        if dst_path.exists() and dst_path.stat().st_size > 16384:
            return dst_path
        try:
            grib_url, fallback_urls, entries = _fetch_ecmwf_index_with_failover(
                cycle_utc, lead_hr, resolution=res, subset=subset,
                timeout=min(30, timeout), retries=retries, backoff_base=backoff_base,
            )
            selected = _select_ecmwf_pl_records(entries, cycle_utc=cycle_utc, lead_hr=lead_hr)
            return _download_ecmwf_index_subset(
                grib_url, fallback_urls, dst_path, selected,
                timeout=timeout, retries=retries, backoff_base=backoff_base,
            )
        except Exception as exc:
            last_err = exc
            if res == "0p1" and res_mode == "auto":
                print(
                    f"[echo-prep] Note: ECMWF 0p1 pl unavailable for {cycle_utc.strftime('%Y-%m-%dT%HZ')} "
                    f"f{lead_hr:03d} ({exc}); falling back to 0p25",
                    flush=True,
                )
                continue
            raise
    assert last_err is not None
    raise last_err


def fetch_ecmwf_surface_grib(
    cycle_utc: datetime,
    lead_hr: int,
    raw_dir: Path,
    timeout: int = 60,
    *,
    ecmwf_res: str = "auto",
    retries: int = 4,
    backoff_base: float = 0.75,
) -> Path | None:
    """Download ECMWF IFS (0p1 preferred with automatic 0p25 fallback) surface & 4-layer soil GRIB2 subset.

    Non-fatal: returns None if unavailable. Fetches sfc (2t, 2d, 10u, 10v, msl, sp, skt, z, lsm,
    sd, rsn, sithick) and 4-layer sol (sot, vsw for levels 1..4). Excludes snow albedo (asn) so it
    never collides with snow-free land albedo.
    """
    res_mode = str(ecmwf_res).strip().lower()
    if res_mode not in ("auto", "0p1", "0p25"):
        raise ValueError(f"Unsupported ecmwf_res: {ecmwf_res!r} (expected 'auto', '0p1', or '0p25')")

    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    path_0p1 = raw_dir / f"ecmwf_0p1_sfc_{ymd}{hh}_f{lead_hr:03d}.grib2"
    path_0p25 = raw_dir / f"ecmwf_sfc_{ymd}{hh}_f{lead_hr:03d}.grib2"

    if res_mode in ("auto", "0p1") and path_0p1.exists() and path_0p1.stat().st_size > 4096:
        return path_0p1
    if res_mode == "0p25" and path_0p25.exists() and path_0p25.stat().st_size > 4096:
        return path_0p25

    plan: list[tuple[str, str | None, Path]] = []
    if res_mode in ("auto", "0p1"):
        plan.append(("0p1", "sfc", path_0p1))
    if res_mode in ("auto", "0p25"):
        plan.append(("0p25", None, path_0p25))

    for res, subset, dst_path in plan:
        if dst_path.exists() and dst_path.stat().st_size > 4096:
            return dst_path
        try:
            grib_url, fallback_urls, entries = _fetch_ecmwf_index_with_failover(
                cycle_utc, lead_hr, resolution=res, subset=subset,
                timeout=min(30, timeout), retries=retries, backoff_base=backoff_base,
            )
            selected = _select_ecmwf_sfc_records(entries)
            if not selected:
                continue
            return _download_ecmwf_index_subset(
                grib_url, fallback_urls, dst_path, selected,
                timeout=timeout, retries=retries, backoff_base=backoff_base,
            )
        except Exception:
            continue
    return None


def fetch_ecmwf_grib(
    cycle_utc: datetime,
    lead_hr: int,
    raw_dir: Path,
    timeout: int = 60,
    *,
    ecmwf_res: str = "auto",
    include_surface: bool = True,
    retries: int = 4,
    backoff_base: float = 0.75,
) -> Path:
    """Download & merge ECMWF IFS 3D pressure-level + surface/soil GRIB2 subset into one cached file.

    When `ecmwf_res="auto"` (default), prefers 0.1 deg split `-pl` + `-sfc` files (AWS S3 primary +
    data.ecmwf.int failover), byte-range fetching ONLY the required records from each file and
    merging them atomically (`.tmp.<pid>` + `replace()`) into a single local `.grib2` file.
    Seamlessly falls back to the 0.25 deg combined file when 0p1 is unavailable (e.g. HTTP 404).
    """
    res_mode = str(ecmwf_res).strip().lower()
    if res_mode not in ("auto", "0p1", "0p25"):
        raise ValueError(f"Unsupported ecmwf_res: {ecmwf_res!r} (expected 'auto', '0p1', or '0p25')")

    ymd = cycle_utc.strftime("%Y%m%d")
    hh = f"{cycle_utc.hour:02d}"
    tag_sfc = "" if include_surface else "_pl"
    path_0p1 = raw_dir / f"ecmwf_0p1{tag_sfc}_{ymd}{hh}_f{lead_hr:03d}.grib2"
    path_0p25 = raw_dir / f"ecmwf_0p25{tag_sfc}_{ymd}{hh}_f{lead_hr:03d}.grib2"

    if res_mode in ("auto", "0p1") and path_0p1.exists() and path_0p1.stat().st_size > 16384:
        return path_0p1
    if res_mode == "0p25" and path_0p25.exists() and path_0p25.stat().st_size > 16384:
        return path_0p25

    def _write_atomic(dst: Path, blob: bytes) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
        try:
            with open(tmp, "wb") as fout:
                fout.write(blob)
            tmp.replace(dst)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return dst

    last_err: Exception | None = None
    if res_mode in ("auto", "0p1"):
        try:
            pl_url, pl_fb, pl_entries = _fetch_ecmwf_index_with_failover(
                cycle_utc, lead_hr, resolution="0p1", subset="pl",
                timeout=min(30, timeout), retries=retries, backoff_base=backoff_base,
            )
            pl_sel = _select_ecmwf_pl_records(pl_entries, cycle_utc=cycle_utc, lead_hr=lead_hr)
            sfc_blob = b""
            if include_surface:
                sfc_url, sfc_fb, sfc_entries = _fetch_ecmwf_index_with_failover(
                    cycle_utc, lead_hr, resolution="0p1", subset="sfc",
                    timeout=min(30, timeout), retries=retries, backoff_base=backoff_base,
                )
                sfc_sel = _select_ecmwf_sfc_records(sfc_entries)
                if not sfc_sel:
                    raise RuntimeError(f"No matching 0p1 surface/soil records found in {sfc_url}")
                sfc_blob = _fetch_ecmwf_index_subset_bytes(
                    sfc_url, sfc_fb, sfc_sel,
                    timeout=timeout, retries=retries, backoff_base=backoff_base,
                )
            pl_blob = _fetch_ecmwf_index_subset_bytes(
                pl_url, pl_fb, pl_sel,
                timeout=timeout, retries=retries, backoff_base=backoff_base,
            )
            return _write_atomic(path_0p1, pl_blob + sfc_blob)
        except Exception as exc:
            last_err = exc
            if res_mode == "0p1":
                raise
            print(
                f"[echo-prep] Note: ECMWF 0p1 unavailable for {cycle_utc.strftime('%Y-%m-%dT%HZ')} "
                f"f{lead_hr:03d} ({exc}); falling back to 0p25",
                flush=True,
            )

    if path_0p25.exists() and path_0p25.stat().st_size > 16384:
        return path_0p25
    try:
        grib_url, fallback_urls, entries = _fetch_ecmwf_index_with_failover(
            cycle_utc, lead_hr, resolution="0p25", subset=None,
            timeout=min(30, timeout), retries=retries, backoff_base=backoff_base,
        )
        selected = _select_ecmwf_pl_records(entries, cycle_utc=cycle_utc, lead_hr=lead_hr)
        if include_surface:
            selected = selected + _select_ecmwf_sfc_records(entries)
        return _download_ecmwf_index_subset(
            grib_url, fallback_urls, path_0p25, selected,
            timeout=timeout, retries=retries, backoff_base=backoff_base,
        )
    except Exception as exc:
        if last_err is not None:
            raise RuntimeError(f"ECMWF 0p1 and 0p25 fetch failed: 0p1=({last_err}); 0p25=({exc})") from exc
        raise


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


def _coalesce_contiguous_ranges(
    records: list[dict[str, Any]],
    *,
    max_gap_bytes: int = 0,
    max_span_bytes: int | None = None,
) -> list[tuple[int, int | None]]:
    """Merge contiguous (or gap-tolerant up to max_gap_bytes) GRIB2 byte ranges to cut HTTP calls."""
    if not records:
        return []
    gap_lim = max(0, int(max_gap_bytes))
    ordered = sorted(records, key=lambda r: r["offset"])
    spans: list[tuple[int, int | None]] = []
    cur_start = int(ordered[0]["offset"])
    cur_end: int | None = ordered[0]["end"]
    for rec in ordered[1:]:
        s = int(rec["offset"])
        e = rec["end"]
        can_merge = cur_end is not None and s <= cur_end + 1 + gap_lim
        if can_merge and max_span_bytes is not None:
            cand_end = cur_end if e is None else max(cur_end, int(e))
            if (cand_end - cur_start + 1) > int(max_span_bytes):
                can_merge = False
        if can_merge:
            cur_end = None if e is None else max(cur_end, int(e))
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

    rect_plan = (
        _get_rect_bilinear_plan(src_lat_raw, src_lon_raw, dst_lat, dst_lon)
        if is_rectilinear
        else None
    )

    def _extract_3d(var_name: str, default_val: float = 0.0) -> np.ndarray | None:
        d = _find_var_ds(var_name)
        if d is None:
            return None
        da = d[var_name]
        # Align variable onto reference pressure levels; for rectilinear grids (e.g. 0.1-deg 1801x3600),
        # crop EVERY pressure level to destination bbox (lat_ord, lon_ord) immediately so peak RAM stays tiny!
        v_p = np.atleast_1d(np.asarray(d["isobaricInhPa"].values, dtype=np.float64))
        da_dims = getattr(da, "dims", ())
        p_dim = "isobaricInhPa" if ("isobaricInhPa" in da_dims) else None

        if rect_plan is not None:
            lat_ord_s, lon_ord_s = rect_plan[0], rect_plan[1]
            nlat_s, nlon_s = int(lat_ord_s.size), int(lon_ord_s.size)

            def _read_cropped_level(idx_src: int, fallback_arr: np.ndarray | None) -> np.ndarray:
                if p_dim is not None:
                    sl2d = np.asarray(da.isel({p_dim: idx_src}).values)
                else:
                    assert fallback_arr is not None
                    sl2d = fallback_arr[idx_src]
                while sl2d.ndim > 2:
                    sl2d = sl2d[0]
                return np.asarray(sl2d[lat_ord_s, :][:, lon_ord_s], dtype=np.float64)

            fb_arr: np.ndarray | None = None
            if p_dim is None:
                fb_arr = np.asarray(da.values)
                if fb_arr.ndim == 2:
                    fb_arr = fb_arr[None, :, :]
                n_src_lev = int(fb_arr.shape[0])
            else:
                n_src_lev = int(da.sizes["isobaricInhPa"]) if hasattr(da, "sizes") else int(v_p.size)

            if n_src_lev == nlev and np.allclose(v_p, p_hpa):
                out = np.empty((nlev, nlat_s, nlon_s), dtype=np.float64)
                for l_dst, idx_src in enumerate(order):
                    out[l_dst] = _read_cropped_level(int(idx_src), fb_arr)
            else:
                out = np.full((nlev, nlat_s, nlon_s), np.nan, dtype=np.float64)
                for idx_src, pv in enumerate(v_p):
                    if idx_src >= n_src_lev:
                        break
                    matches = np.where(np.isclose(p_hpa_sorted, pv, atol=0.5))[0]
                    if len(matches) > 0:
                        out[matches[0]] = _read_cropped_level(idx_src, fb_arr)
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
        assert rect_plan is not None
        lat_ord, lon_ord, j0, j1, wy, i0, i1, wx = rect_plan

        def _sample_raw(raw_cropped: np.ndarray) -> np.ndarray:
            v00 = raw_cropped[:, j0, i0]
            v01 = raw_cropped[:, j0, i1]
            v10 = raw_cropped[:, j1, i0]
            v11 = raw_cropped[:, j1, i1]
            out_arr = (
                (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01)
                + wy * ((1.0 - wx) * v10 + wx * v11)
            )
            return out_arr.astype(np.float32)

        def _sample(var_name: str, default_val: float = 0.0) -> np.ndarray:
            raw_cropped = _extract_3d(var_name, default_val)
            if raw_cropped is None:
                return np.full((nlev, ny, nx), default_val, dtype=np.float32)
            return _sample_raw(raw_cropped)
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
        # Convert native (ws, wdir) to Cartesian (u, v) BEFORE spatial regridding!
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
        # ECHO core uses water-vapor mixing ratio r = q / (1 - q); driver GRIB2 q is specific humidity.
        q_sp = np.clip(_sample("q", 0.002).astype(np.float64), 0.0, 0.04)
        q_kg = (q_sp / np.maximum(1.0 - q_sp, 1.0e-6)).astype(np.float32)
    elif _find_var_ds("r") is not None:
        rh = np.clip(_sample("r", 50.0).astype(np.float64), 0.0, 100.0) * 0.01
        tc = t_k.astype(np.float64) - 273.15
        es = 611.2 * np.exp(17.67 * tc / np.maximum(30.0, tc + 243.5))
        e_v = np.minimum(0.5 * p_pa[:, None, None], rh * es)
        # Mixing ratio r = 0.62197 * e / (p - e) (NOT specific humidity p - 0.37803 * e)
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
    # Exact reference-profile perturbation theta_p = theta - theta_bar(z_s) so coarse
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
      - Includes perturbation `theta_p = theta - theta_bar(z_s)` when present.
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
# Multi-Member ECCC GEPS Per-Member LBC Pairing (member e -> GEPS e)
# ============================================================================
GEPS_NUM_MEMBERS = 21  # Control mbr000 + 20 perturbed members mbr001..mbr020
FIREWORK_DATAMART_BASE = "https://dd.weather.gc.ca/today/model_raqdps-fw/10km"

if __package__:
    from .drivers import surface_and_sst as _drv_surface_and_sst  # noqa: E402
    from .drivers import smoke_and_geps as _drv_smoke_and_geps  # noqa: E402
    from .drivers import ecmwf_ens as _drv_ecmwf_ens  # noqa: E402
else:
    from drivers import surface_and_sst as _drv_surface_and_sst  # noqa: E402
    from drivers import smoke_and_geps as _drv_smoke_and_geps  # noqa: E402
    from drivers import ecmwf_ens as _drv_ecmwf_ens  # noqa: E402
_drv_surface_and_sst._FACADE = sys.modules[__name__]
_USDA_SOIL_HYDRAULICS = _drv_surface_and_sst._USDA_SOIL_HYDRAULICS
_STATSGO_TO_USDA_LUT = _drv_surface_and_sst._STATSGO_TO_USDA_LUT
map_statsgo_soil_type_to_usda = _drv_surface_and_sst.map_statsgo_soil_type_to_usda
condition_cold_soil_moisture = _drv_surface_and_sst.condition_cold_soil_moisture
calibrate_driver_isba_to_usda_soil_moisture = _drv_surface_and_sst.calibrate_driver_isba_to_usda_soil_moisture
calibrate_driver_htessel_to_usda_soil_moisture = _drv_surface_and_sst.calibrate_driver_htessel_to_usda_soil_moisture
regrid_surface_grib_to_echo = _drv_surface_and_sst.regrid_surface_grib_to_echo
fetch_glsea_sst = _drv_surface_and_sst.fetch_glsea_sst
RIOPS_SST_ICE_MIRRORS = _drv_surface_and_sst.RIOPS_SST_ICE_MIRRORS
OSTIA_ERDDAP_MIRRORS = _drv_surface_and_sst.OSTIA_ERDDAP_MIRRORS
_read_sst_ice_netcdf = _drv_surface_and_sst._read_sst_ice_netcdf
fetch_riops_sst_ice = _drv_surface_and_sst.fetch_riops_sst_ice
fetch_rtg_ostia_sst_ice = _drv_surface_and_sst.fetch_rtg_ostia_sst_ice
fetch_highres_sst_ice_cascade = _drv_surface_and_sst.fetch_highres_sst_ice_cascade

_drv_smoke_and_geps._FACADE = sys.modules[__name__]
pair_geps_member_id = _drv_smoke_and_geps.pair_geps_member_id
build_geps_member_lbc_manifest = _drv_smoke_and_geps.build_geps_member_lbc_manifest
fetch_geps_ensemble_lbcs = _drv_smoke_and_geps.fetch_geps_ensemble_lbcs
build_firework_grib_url = _drv_smoke_and_geps.build_firework_grib_url
build_firework_pm25_to_qsmoke = _drv_smoke_and_geps.build_firework_pm25_to_qsmoke
compute_smoke_plume_rise_profile = _drv_smoke_and_geps.compute_smoke_plume_rise_profile
initialize_smoke_field = _drv_smoke_and_geps.initialize_smoke_field
ECMWF_ENS_PL_VARS = _drv_smoke_and_geps.ECMWF_ENS_PL_VARS
ECMWF_ENS_SFC_VARS = _drv_smoke_and_geps.ECMWF_ENS_SFC_VARS

_drv_ecmwf_ens._FACADE = sys.modules[__name__]
build_ecmwf_ens_grib_url = _drv_ecmwf_ens.build_ecmwf_ens_grib_url
_ecmwf_ens_candidate_grib_urls = _drv_ecmwf_ens._ecmwf_ens_candidate_grib_urls
_fetch_ecmwf_ens_index_with_failover = _drv_ecmwf_ens._fetch_ecmwf_ens_index_with_failover
select_ecmwf_ens_index_records = _drv_ecmwf_ens.select_ecmwf_ens_index_records
_group_ecmwf_records_into_spans = _drv_ecmwf_ens._group_ecmwf_records_into_spans
_crop_latlon_grid_to_bbox = _drv_ecmwf_ens._crop_latlon_grid_to_bbox
_decode_ecmwf_ens_grib_message = _drv_ecmwf_ens._decode_ecmwf_ens_grib_message
_regrid_rect_2d_pure_numpy = _drv_ecmwf_ens._regrid_rect_2d_pure_numpy
compute_coarse_dual_res_grid = _drv_ecmwf_ens.compute_coarse_dual_res_grid
regrid_ecmwf_ens_member_vertical = _drv_ecmwf_ens.regrid_ecmwf_ens_member_vertical
_load_system_libnetcdf = _drv_ecmwf_ens._load_system_libnetcdf
_write_coarse_ens_nc4_ctypes = _drv_ecmwf_ens._write_coarse_ens_nc4_ctypes
write_coarse_ensemble_netcdf = _drv_ecmwf_ens.write_coarse_ensemble_netcdf
fetch_and_build_ecmwf_ens_coarse_nc = _drv_ecmwf_ens.fetch_and_build_ecmwf_ens_coarse_nc

