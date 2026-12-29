"""Direct high-resolution surface analysis (W5.3) for ECHO 2 km real-case preparation.

Implements resilient real-data fetchers, pure-NumPy native-grid regridding (optional SciPy/
netCDF4/h5py/requests acceleration), and physically consistent stamping onto ECHO's 2 km grid:

  1. IMS 1 km Snow Cover (NOAA NSIDC/USNIC public HTTPS NetCDF/ASCII/GeoTIFF)
     + NOHRSC SNODAS 1 km SWE & Snow Depth (public NSIDC/NOHRSC tar/bil/NetCDF)
     -> stamps `snow_depth` [m], `snow_swe` [kg/m^2], `snow_cover` [0..1], and physically
        consistent `t_snow0`, `t_snow1`, `t_skin` (<= 273.15 K on deep snowpack),
        eliminating coarse 15 km GDPS snow-edge smearing.

  2. NASA SMAP L4 Soil Moisture (`SPL4SMGP`, surface + root-zone volumetric water content
     [m^3/m^3]) -> stamps 4-layer `q_soil` (layers 0..3) with USDA soil-type porosity
     clipping while preserving cold/warm arid deserts (never applying spurious wet floors).

  3. NOAA GLSEA 1.3 km Great Lakes SST + Ice Cover & OSTIA/MUR Global High-Res SST/Sea-Ice
     -> stamps `sst`, `t_skin`, `t_lake_ml`, `h_ice`, and `ice_frac` strictly on water /
        inland-lake pixels (`land_mask < 0.5`) with zero modification of land pixels.

All remote downloads degrade gracefully to the existing GDPS/driver prior when offline or
when a historical/missing date is unavailable (zero hard crashes). Deterministic offline
hindcast runs are supported via local-file override paths (`ims_file`, `snodas_file`,
`smap_file`, `glsea_file`, `ostia_file`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
import io
import math
from pathlib import Path
import ssl
import tarfile
import tempfile
from typing import Any
import urllib.error
import urllib.request

import numpy as np

try:
    import requests
except ImportError:
    requests = None

try:
    import certifi
except ImportError:
    certifi = None

try:
    from scipy.spatial import cKDTree as _cKDTree
except ImportError:
    _cKDTree = None

try:
    from netCDF4 import Dataset as _NC4Dataset
except ImportError:
    _NC4Dataset = None

try:
    import h5py as _h5py
except ImportError:
    _h5py = None

try:
    import rasterio as _rasterio
except ImportError:
    _rasterio = None

try:
    from PIL import Image as _PILImage
except ImportError:
    _PILImage = None


_HTTP_HEADERS = {"User-Agent": "ECHO-NWP/5.3 (+https://github.com/echo-nwp)"}
_T0_MELT = 273.15
_DEFAULT_SNOW_DENSITY = 250.0  # kg/m^3 bulk snowpack density fallback

# Public remote endpoints (zero-crash fallback when offline or date absent)
IMS_1KM_NC_URL = (
    "https://noaadata.apps.nsidc.org/NOAA/G02156/netcdf/1km/{year}/"
    "ims{year}{doy:03d}_1km_v1.3.nc.gz"
)
IMS_1KM_NC_GIS_URL = (
    "https://noaadata.apps.nsidc.org/NOAA/G02156/netcdf/1km/{year}/"
    "ims{year}{doy:03d}_1km_GIS_v1.3.nc.gz"
)
IMS_1KM_ASC_URL = (
    "https://noaadata.apps.nsidc.org/NOAA/G02156/GIS/1km/{year}/"
    "ims{year}{doy:03d}_1km_GIS_v1.3.asc.gz"
)
IMS_USNIC_ASC_URL = (
    "https://usicecenter.gov/File/DownloadProduct?"
    "productName=ims{year}{doy:03d}_1km_v1.3.asc.gz"
)
SNODAS_MASKED_URL = (
    "https://noaadata.apps.nsidc.org/NOAA/G02158/masked/{year}/{month:02d}_{mon_abbr}/"
    "SNODAS_{ymd}.tar"
)
SNODAS_UNMASKED_URL = (
    "https://noaadata.apps.nsidc.org/NOAA/G02158/unmasked/{year}/{month:02d}_{mon_abbr}/"
    "SNODAS_unmasked_{ymd}.tar"
)
# P13-PREP1: Updated SMAP L4 Version 8 (SPL4SMGP.008) URLs (retired Vv7031/SPL4SMGP.007 removed)
SMAP_L4_URLS: tuple[str, ...] = (
    "https://data.nsidc.earthdatacloud.nasa.gov/nsidc-cumulus-prod-protected/SMAP/SPL4SMGP/008/"
    "{year}.{month:02d}.{day:02d}/SMAP_L4_SM_gph_{ymd}T{hh:02d}3000_Vv8010_001.h5",
    "https://opendap.earthdata.nasa.gov/collections/C3090273580-NSIDC_CPRD/granules/"
    "SMAP_L4_SM_gph_{ymd}T{hh:02d}3000_Vv8010_001.h5.nc4",
)
GLSEA_ERDDAP_URL = "https://apps.glerl.noaa.gov/erddap/griddap/GLSEA_ACSPO_GCS.nc"
OSTIA_ERDDAP_URLS: tuple[str, ...] = (
    "https://coastwatch.pfeg.noaa.gov/erddap/griddap/jplMURSST41.nc",
    "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.nc",
)

_MONTH_ABBR = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)

# Official Cosby (1984) / Noah-MP USDA 12-class soil hydraulics:
# soil_type -> (theta_wilt, theta_fc, theta_sat [porosity])
USDA_SOIL_HYDRAULICS: dict[int, tuple[float, float, float]] = {
    1:  (0.03, 0.17, 0.395),  # Sand
    2:  (0.04, 0.21, 0.410),  # Loamy sand
    3:  (0.06, 0.27, 0.435),  # Sandy loam
    4:  (0.10, 0.36, 0.485),  # Silt loam
    5:  (0.08, 0.34, 0.485),  # Silt
    6:  (0.09, 0.33, 0.451),  # Loam
    7:  (0.12, 0.32, 0.420),  # Sandy clay loam
    8:  (0.16, 0.39, 0.477),  # Silty clay loam
    9:  (0.15, 0.37, 0.476),  # Clay loam
    10: (0.14, 0.34, 0.426),  # Sandy clay
    11: (0.20, 0.40, 0.492),  # Silty clay
    12: (0.21, 0.41, 0.482),  # Clay
}

# Standard SNODAS grid bounds (lat_min, lat_max, lon_min, lon_max, nrows, ncols)
_SNODAS_MASKED_SPEC = (24.9504166666666, 52.8754166666666, -124.73375, -66.9420833333333, 3351, 6935)
_SNODAS_UNMASKED_SPEC = (24.1000, 58.2333333333333, -130.5166666666667, -62.2500, 4096, 8192)


# =============================================================================
# Resilient HTTP Download & Container Readers
# =============================================================================

def _download_bytes(url: str, timeout: int = 20) -> bytes | None:
    """Download URL to bytes using requests or stdlib urllib; returns None on any error."""
    try:
        if requests is not None:
            resp = requests.get(url, headers=_HTTP_HEADERS, timeout=timeout)
            if resp.status_code == 200 and resp.content:
                return resp.content
            return None
        req = urllib.request.Request(url, headers=_HTTP_HEADERS)
        ctx = (
            ssl.create_default_context(cafile=certifi.where())
            if certifi is not None
            else ssl.create_default_context()
        )
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            if int(getattr(resp, "status", 200)) != 200:
                return None
            data = resp.read()
            return data if data else None
    except Exception:
        return None


_HDF5_NETCDF_MAGIC: tuple[bytes, ...] = (
    b"\x89HDF\r\n\x1a\n",  # HDF5 / NetCDF-4
    b"CDF\x01",            # NetCDF-3 classic
    b"CDF\x02",            # NetCDF-3 64-bit offset
    b"CDF\x05",            # NetCDF-5 64-bit data
)


def _has_valid_hdf5_netcdf_magic(data: bytes) -> bool:
    """P13-PREP1: Reject HTTP 200 HTML/XML auth redirects masquerading as .h5/.nc4 files."""
    if len(data) < 8:
        return False
    return any(data.startswith(sig) for sig in _HDF5_NETCDF_MAGIC)


def _download_to_cache(url: str, dst_path: Path, timeout: int = 20) -> Path | None:
    """Download URL to dst_path if not already cached; validates HDF5/NetCDF magic bytes before caching."""
    needs_hdf5_nc = dst_path.suffix.lower() in (".h5", ".hdf5", ".nc", ".nc4")
    if dst_path.exists() and dst_path.stat().st_size > 128:
        if not needs_hdf5_nc:
            return dst_path
        try:
            with open(dst_path, "rb") as fh:
                head = fh.read(8)
            if _has_valid_hdf5_netcdf_magic(head):
                return dst_path
            dst_path.unlink(missing_ok=True)
        except Exception:
            dst_path.unlink(missing_ok=True)
    raw = _download_bytes(url, timeout=timeout)
    if not raw or len(raw) <= 128:
        return None
    if needs_hdf5_nc and not _has_valid_hdf5_netcdf_magic(raw[:8]):
        return None
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_suffix(dst_path.suffix + ".part")
    tmp.write_bytes(raw)
    tmp.replace(dst_path)
    return dst_path


def _norm_lon(lon: np.ndarray) -> np.ndarray:
    """Normalize longitudes into [-180, 180)."""
    return ((np.asarray(lon, dtype=np.float64) + 180.0) % 360.0) - 180.0


def _collect_h5_datasets(group: Any, prefix: str = "") -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k in group.keys():
        obj = group[k]
        full = f"{prefix}/{k}" if prefix else k
        if hasattr(obj, "keys"):
            out.update(_collect_h5_datasets(obj, full))
        else:
            try:
                arr = np.asarray(obj[()])
                out[full] = arr
                out.setdefault(k, arr)
            except Exception:
                continue
    return out


def _read_structured_arrays(path: str | Path, dataset_cls: Any = None) -> dict[str, np.ndarray]:
    """Load arrays from .npz, .nc/.nc.gz, or .h5/.he5 into a flat dict[name -> ndarray]."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Surface analysis file not found: {p}")

    suffixes = [s.lower() for s in p.suffixes]
    if suffixes and suffixes[-1] == ".npz":
        with np.load(str(p), allow_pickle=False) as z:
            return {k: np.asarray(z[k]) for k in z.files}

    # Transparently decompress .gz to a temporary file for NetCDF/HDF5 readers
    tmp_path: Path | None = None
    read_path = p
    if suffixes and suffixes[-1] == ".gz":
        raw = gzip.decompress(p.read_bytes())
        inner_suf = suffixes[-2] if len(suffixes) >= 2 else ".nc"
        tf = tempfile.NamedTemporaryFile(suffix=inner_suf, delete=False)
        tf.write(raw)
        tf.close()
        tmp_path = Path(tf.name)
        read_path = tmp_path

    try:
        if dataset_cls is not None:
            with dataset_cls(str(read_path), "r") as ds:
                return _extract_nc_vars(ds)

        if _NC4Dataset is not None:
            try:
                with _NC4Dataset(str(read_path), "r") as ds:
                    return _extract_nc_vars(ds)
            except Exception:
                pass

        if _h5py is not None:
            try:
                with _h5py.File(str(read_path), "r") as hf:
                    return _collect_h5_datasets(hf)
            except Exception:
                pass

        try:
            from scipy.io import netcdf_file
            with netcdf_file(str(read_path), "r", mmap=False) as ds:
                return _extract_nc_vars(ds)
        except Exception:
            pass

        raise RuntimeError(
            f"Unable to read {p.name}: install netCDF4/h5py/scipy or supply .npz/.asc/.bil/.tar format"
        )
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _extract_nc_vars(ds: Any) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, v in ds.variables.items():
        raw = v[:]
        if np.ma.isMaskedArray(raw):
            # Keep huge integer flag grids (e.g. 24576x24576 IMS 1 km byte arrays) compact
            if raw.size > 20_000_000 and raw.dtype.kind in ("i", "u"):
                arr = np.asarray(raw.filled(0), dtype=np.int16)
            else:
                arr = np.asarray(raw.filled(np.nan), dtype=np.float64)
        else:
            arr = np.asarray(raw)
        out[k] = arr
    if hasattr(ds, "groups") and ds.groups:
        for gname, grp in ds.groups.items():
            sub = _extract_nc_vars(grp)
            for sk, sv in sub.items():
                out[f"{gname}/{sk}"] = sv
                out.setdefault(sk, sv)
    return out


# =============================================================================
# Pure-NumPy Native-Grid Regridding (Bilinear / Nearest + Polar Stereographic)
# =============================================================================

def latlon_to_ims_polar_stereo(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    *,
    lon_0: float = -80.0,
    lat_ts: float = 60.0,
    semi_major_m: float = 6378137.0,
    semi_minor_m: float = 6356257.0,
    radius_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (lat, lon) [deg] to official ellipsoidal NSIDC/IMS North Polar Stereographic (x, y) [m].

    P9-SFC1: Exact Snyder (1987) ellipsoidal Polar Stereographic (WGS-84 / NSIDC G02156 1 km IMS
    a=6378137.0 m, b=6356257.0 m, lat_ts=60 N, lon_0=-80 W), eliminating the 10.2-12.9 km southward
    bias caused by spherical projection. Passing explicit `radius_m` selects spherical mode.
    """
    lat_r = np.deg2rad(np.clip(np.asarray(lat_deg, dtype=np.float64), -89.9, 89.999))
    dlon_r = np.deg2rad(np.asarray(lon_deg, dtype=np.float64) - lon_0)
    if radius_m is not None:
        a = float(radius_m)
        b = float(radius_m)
    else:
        a = float(semi_major_m)
        b = float(semi_minor_m)

    e2 = max(0.0, 1.0 - (b / a) ** 2)
    e = math.sqrt(e2)
    phi_c = math.radians(lat_ts)
    if e < 1.0e-12:
        k0 = 0.5 * (1.0 + math.sin(phi_c))
        rho = 2.0 * a * k0 * np.tan(0.25 * math.pi - 0.5 * lat_r)
    else:
        sin_phi = np.sin(lat_r)
        sin_c = math.sin(phi_c)
        t_phi = np.tan(0.25 * math.pi - 0.5 * lat_r) / np.power(
            (1.0 - e * sin_phi) / (1.0 + e * sin_phi), 0.5 * e
        )
        t_c = math.tan(0.25 * math.pi - 0.5 * phi_c) / math.pow(
            (1.0 - e * sin_c) / (1.0 + e * sin_c), 0.5 * e
        )
        m_c = math.cos(phi_c) / math.sqrt(1.0 - e2 * sin_c * sin_c)
        rho = a * m_c * (t_phi / t_c)
    x = rho * np.sin(dlon_r)
    y = -rho * np.cos(dlon_r)
    return x, y


def regrid_regular_2d(
    src_y_1d: np.ndarray,
    src_x_1d: np.ndarray,
    src_field: np.ndarray,
    dst_y: np.ndarray,
    dst_x: np.ndarray,
    *,
    method: str = "linear",
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy vectorized 2D regular-grid regridder (bilinear or nearest).

    Handles ascending or descending source axes cleanly and never bleeds NaN/invalid
    source pixels across coastlines or snow boundaries.

    Returns `(out_f32, valid_bool)` matching `dst_y.shape`.
    """
    sy = np.asarray(src_y_1d, dtype=np.float64).ravel()
    sx = np.asarray(src_x_1d, dtype=np.float64).ravel()
    sf_in = np.asarray(src_field)
    if sf_in.shape == (sx.size, sy.size) and sf_in.shape != (sy.size, sx.size):
        sf_in = sf_in.T
    if sf_in.shape != (sy.size, sx.size):
        raise ValueError(f"Source field shape {sf_in.shape} does not match axes ({sy.size}, {sx.size})")

    dy = np.asarray(dst_y, dtype=np.float64)
    dx = np.asarray(dst_x, dtype=np.float64)
    out = np.full(dy.shape, np.nan, dtype=np.float64)
    out_valid = np.zeros(dy.shape, dtype=bool)
    if sy.size == 0 or sx.size == 0:
        return out.astype(np.float32), out_valid

    # Ensure strictly ascending axes before any cropping
    y_flip = sy.size >= 2 and sy[0] > sy[-1]
    x_flip = sx.size >= 2 and sx[0] > sx[-1]
    if y_flip:
        sy = sy[::-1]
        sf_in = sf_in[::-1, :]
        if valid_mask is not None:
            valid_mask = np.asarray(valid_mask, dtype=bool)[::-1, :]
    if x_flip:
        sx = sx[::-1]
        sf_in = sf_in[:, ::-1]
        if valid_mask is not None:
            valid_mask = np.asarray(valid_mask, dtype=bool)[:, ::-1]

    # Crop huge source grids (e.g. 24576x24576 IMS 1 km) to destination bbox before float64 cast
    if sf_in.size > 16_000_000 and np.any(np.isfinite(dy)) and np.any(np.isfinite(dx)):
        pad_y = 2.0 * abs(float(sy[1] - sy[0])) if sy.size >= 2 else 1.0
        pad_x = 2.0 * abs(float(sx[1] - sx[0])) if sx.size >= 2 else 1.0
        j0 = max(0, int(np.searchsorted(sy, float(np.nanmin(dy)) - pad_y, side="left")) - 1)
        j1 = min(sy.size, int(np.searchsorted(sy, float(np.nanmax(dy)) + pad_y, side="right")) + 1)
        i0 = max(0, int(np.searchsorted(sx, float(np.nanmin(dx)) - pad_x, side="left")) - 1)
        i1 = min(sx.size, int(np.searchsorted(sx, float(np.nanmax(dx)) + pad_x, side="right")) + 1)
        if j1 <= j0 or i1 <= i0:
            return out.astype(np.float32), out_valid
        sy = sy[j0:j1]
        sx = sx[i0:i1]
        sf_in = sf_in[j0:j1, i0:i1]
        if valid_mask is not None:
            valid_mask = np.asarray(valid_mask, dtype=bool)[j0:j1, i0:i1]

    sf = np.asarray(sf_in, dtype=np.float64)
    vm = np.isfinite(sf) if valid_mask is None else (np.asarray(valid_mask, dtype=bool) & np.isfinite(sf))
    if not np.any(vm):
        return out.astype(np.float32), out_valid

    # Half-cell tolerance at edges so boundary target pixels sample cleanly
    tol_y = 0.5 * abs(float(sy[1] - sy[0])) if sy.size >= 2 else 1.0e-3
    tol_x = 0.5 * abs(float(sx[1] - sx[0])) if sx.size >= 2 else 1.0e-3
    in_bounds = (
        np.isfinite(dy) & np.isfinite(dx)
        & (dy >= sy[0] - tol_y) & (dy <= sy[-1] + tol_y)
        & (dx >= sx[0] - tol_x) & (dx <= sx[-1] + tol_x)
    )
    if not np.any(in_bounds):
        return out.astype(np.float32), out_valid

    yq = np.clip(dy[in_bounds], sy[0], sy[-1])
    xq = np.clip(dx[in_bounds], sx[0], sx[-1])

    if sy.size == 1:
        iy0 = np.zeros_like(yq, dtype=np.intp)
        iy1 = iy0
        wy = np.zeros_like(yq, dtype=np.float64)
    else:
        iy1 = np.clip(np.searchsorted(sy, yq, side="right"), 1, sy.size - 1)
        iy0 = iy1 - 1
        denom_y = np.maximum(1.0e-12, sy[iy1] - sy[iy0])
        wy = np.clip((yq - sy[iy0]) / denom_y, 0.0, 1.0)

    if sx.size == 1:
        ix0 = np.zeros_like(xq, dtype=np.intp)
        ix1 = ix0
        wx = np.zeros_like(xq, dtype=np.float64)
    else:
        ix1 = np.clip(np.searchsorted(sx, xq, side="right"), 1, sx.size - 1)
        ix0 = ix1 - 1
        denom_x = np.maximum(1.0e-12, sx[ix1] - sx[ix0])
        wx = np.clip((xq - sx[ix0]) / denom_x, 0.0, 1.0)

    if method == "nearest":
        iy_n = np.where(wy >= 0.5, iy1, iy0)
        ix_n = np.where(wx >= 0.5, ix1, ix0)
        v_n = vm[iy_n, ix_n]
        vals = np.where(v_n, sf[iy_n, ix_n], np.nan)
        out[in_bounds] = vals
        out_valid[in_bounds] = v_n
        return out.astype(np.float32), out_valid

    # Masked bilinear interpolation (weighted over valid corners only -> zero coastline bleed)
    w00 = (1.0 - wy) * (1.0 - wx) * vm[iy0, ix0]
    w01 = (1.0 - wy) * wx * vm[iy0, ix1]
    w10 = wy * (1.0 - wx) * vm[iy1, ix0]
    w11 = wy * wx * vm[iy1, ix1]
    wsum = w00 + w01 + w10 + w11
    good = wsum > 1.0e-12
    sf_safe = np.where(vm, sf, 0.0)
    num = (
        w00 * sf_safe[iy0, ix0]
        + w01 * sf_safe[iy0, ix1]
        + w10 * sf_safe[iy1, ix0]
        + w11 * sf_safe[iy1, ix1]
    )
    vals = np.where(good, num / np.where(good, wsum, 1.0), np.nan)
    out[in_bounds] = vals
    out_valid[in_bounds] = good
    return out.astype(np.float32), out_valid


def regrid_latlon_to_echo(
    src_lat: np.ndarray,
    src_lon: np.ndarray,
    src_field: np.ndarray,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    *,
    method: str = "linear",
    valid_mask: np.ndarray | None = None,
    max_dist_deg: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Regrid 1D-rectilinear or 2D-curvilinear (lat, lon) field onto ECHO (ny, nx) grid."""
    slat = np.asarray(src_lat, dtype=np.float64)
    slon = _norm_lon(src_lon)
    sf = np.asarray(src_field, dtype=np.float64)
    dlat = np.asarray(dst_lat, dtype=np.float64)
    dlon = _norm_lon(dst_lon)

    if slat.ndim == 1 and slon.ndim == 1:
        return regrid_regular_2d(slat, slon, sf, dlat, dlon, method=method, valid_mask=valid_mask)

    # Check if 2D lat/lon is actually rectilinear (fast exact regular-grid path)
    if (
        slat.ndim == 2
        and slon.ndim == 2
        and slat.shape == slon.shape
        and slat.shape == sf.shape
        and slat.shape[0] >= 2
        and slat.shape[1] >= 2
    ):
        if (
            float(np.nanmax(np.abs(slat - slat[:, :1]))) < 1.0e-4
            and float(np.nanmax(np.abs(slon - slon[:1, :]))) < 1.0e-4
        ):
            return regrid_regular_2d(
                slat[:, 0], slon[0, :], sf, dlat, dlon, method=method, valid_mask=valid_mask
            )

    # General curvilinear/scattered nearest-neighbor interpolation with distance cap
    vm = (
        np.isfinite(slat) & np.isfinite(slon) & np.isfinite(sf)
        if valid_mask is None
        else (np.asarray(valid_mask, dtype=bool) & np.isfinite(slat) & np.isfinite(slon) & np.isfinite(sf))
    )
    out = np.full(dlat.shape, np.nan, dtype=np.float32)
    out_valid = np.zeros(dlat.shape, dtype=bool)
    if not np.any(vm):
        return out, out_valid

    # Crop source points to destination bbox + margin
    margin = max(0.5, float(max_dist_deg) * 2.0)
    lat_lo, lat_hi = float(np.nanmin(dlat)) - margin, float(np.nanmax(dlat)) + margin
    lon_lo, lon_hi = float(np.nanmin(dlon)) - margin, float(np.nanmax(dlon)) + margin
    vm &= (slat >= lat_lo) & (slat <= lat_hi) & (slon >= lon_lo) & (slon <= lon_hi)
    if not np.any(vm):
        return out, out_valid

    s_la = slat[vm]
    s_lo = slon[vm]
    s_v = sf[vm]
    cos_ref = max(0.2, math.cos(math.radians(0.5 * (lat_lo + lat_hi))))
    src_pts = np.column_stack([s_la, s_lo * cos_ref])

    d_flat_la = dlat.ravel()
    d_flat_lo = dlon.ravel()
    dst_pts = np.column_stack([d_flat_la, d_flat_lo * cos_ref])

    if _cKDTree is not None:
        tree = _cKDTree(src_pts)
        dists, idxs = tree.query(dst_pts, k=1, distance_upper_bound=float(max_dist_deg))
        good = np.isfinite(dists) & (idxs < len(s_v))
        vals = np.full(dst_pts.shape[0], np.nan, dtype=np.float32)
        vals[good] = s_v[idxs[good]].astype(np.float32)
        return vals.reshape(dlat.shape), good.reshape(dlat.shape)

    # Pure-NumPy chunked nearest-neighbor fallback (zero SciPy dependency)
    r2_max = float(max_dist_deg) ** 2
    vals = np.full(dst_pts.shape[0], np.nan, dtype=np.float32)
    good = np.zeros(dst_pts.shape[0], dtype=bool)
    chunk = 512
    for i0 in range(0, dst_pts.shape[0], chunk):
        i1 = min(dst_pts.shape[0], i0 + chunk)
        d_sub = dst_pts[i0:i1]  # (C, 2)
        diff = d_sub[:, None, :] - src_pts[None, :, :]
        d2 = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
        best_j = np.argmin(d2, axis=1)
        best_d2 = d2[np.arange(i1 - i0), best_j]
        ok = best_d2 <= r2_max
        vals[i0:i1] = np.where(ok, s_v[best_j], np.nan).astype(np.float32)
        good[i0:i1] = ok
    return vals.reshape(dlat.shape), good.reshape(dlat.shape)


# =============================================================================
# 1. IMS 1 km Snow Cover & NOHRSC SNODAS 1 km SWE / Snow Depth Loaders
# =============================================================================

def load_ims_file(path: str | Path, *, dataset_cls: Any = None) -> dict[str, Any]:
    """Load IMS 1 km snow cover from NetCDF (.nc/.nc.gz), ESRI/USNIC ASCII (.asc/.asc.gz),
    GeoTIFF (.tif/.tiff), or NumPy archive (.npz).

    Returns a normalized dict containing:
      - `ims_code`: 2D uint8/float32 array (IMS codes: 0=nodata, 1=water, 2=snow-free land,
        3=sea/lake ice, 4=snow-covered land), OR `snow_cover` [0..1]
      - Coordinates: either (`lat`, `lon`) or (`x_ps`, `y_ps`) for polar stereographic grids.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"IMS file not found: {p}")

    sufs = [s.lower() for s in p.suffixes]
    # ESRI / USNIC ASCII grid (.asc or .asc.gz)
    if ".asc" in sufs or ".txt" in sufs:
        raw_text = (
            gzip.decompress(p.read_bytes()).decode("ascii", errors="ignore")
            if sufs[-1] == ".gz"
            else p.read_text(encoding="ascii", errors="ignore")
        )
        return _parse_ims_ascii_text(raw_text)

    # GeoTIFF (.tif/.tiff)
    if sufs and sufs[-1] in (".tif", ".tiff"):
        if _rasterio is not None:
            with _rasterio.open(str(p)) as src:
                arr = src.read(1).astype(np.float32)
                t = src.transform
                nx, ny = src.width, src.height
                xs = t.c + (np.arange(nx, dtype=np.float64) + 0.5) * t.a
                ys = t.f + (np.arange(ny, dtype=np.float64) + 0.5) * t.e
                if abs(float(xs[0])) <= 360.0 and abs(float(ys[0])) <= 90.0:
                    return {"lat": ys, "lon": xs, "ims_code": arr, "source": f"IMS_TIF:{p.name}"}
                return {"x_ps": xs, "y_ps": ys, "ims_code": arr, "source": f"IMS_TIF:{p.name}"}
        if _PILImage is not None:
            arr = np.asarray(_PILImage.open(str(p)), dtype=np.float32)
            # Standard IMS 1 km full NH 24576x24576 polar stereo fallback extent
            ny, nx = arr.shape[:2]
            xs = np.linspace(-12288000.0, 12288000.0, nx, dtype=np.float64)
            ys = np.linspace(12288000.0, -12288000.0, ny, dtype=np.float64)
            return {"x_ps": xs, "y_ps": ys, "ims_code": arr, "source": f"IMS_TIF:{p.name}"}
        raise RuntimeError("GeoTIFF IMS input requires rasterio or Pillow")

    # NetCDF / HDF5 / NPZ
    data = _read_structured_arrays(p, dataset_cls=dataset_cls)
    code = None
    for k in ("IMS_Surface_Values", "ims_code", "ims", "surface_values"):
        if k in data:
            code = np.asarray(data[k], dtype=np.float32)
            break
    scov = None
    if code is None:
        for k in ("snow_cover", "snow_frac", "FSC"):
            if k in data:
                scov = np.asarray(data[k], dtype=np.float32)
                break
    if code is None and scov is None:
        raise ValueError(f"No IMS snow variable found in {p.name} (keys={sorted(data.keys())})")
    if code is not None:
        while code.ndim > 2:
            code = code[0]
    if scov is not None:
        while scov.ndim > 2:
            scov = scov[0]

    out: dict[str, Any] = {"source": f"IMS:{p.name}"}
    if code is not None:
        out["ims_code"] = code
    if scov is not None:
        out["snow_cover"] = scov

    for lk in ("lat", "latitude", "nav_lat"):
        if lk in data:
            out["lat"] = np.asarray(data[lk], dtype=np.float64)
            break
    for lk in ("lon", "longitude", "nav_lon"):
        if lk in data:
            out["lon"] = np.asarray(data[lk], dtype=np.float64)
            break
    if "lat" not in out and ("x" in data and "y" in data):
        out["x_ps"] = np.asarray(data["x"], dtype=np.float64)
        out["y_ps"] = np.asarray(data["y"], dtype=np.float64)
    elif "lat" not in out and ("x_ps" in data and "y_ps" in data):
        out["x_ps"] = np.asarray(data["x_ps"], dtype=np.float64)
        out["y_ps"] = np.asarray(data["y_ps"], dtype=np.float64)
    return out


def _parse_ims_ascii_text(text: str) -> dict[str, Any]:
    """Parse ESRI ASCII (.asc) or USNIC IMS ASCII grid into normalized IMS dict."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    hdr: dict[str, float] = {}
    data_start = 0
    for idx, ln in enumerate(lines[:30]):
        parts = ln.split()
        if len(parts) == 2 and parts[0].lower() in (
            "ncols", "nrows", "xllcorner", "yllcorner", "xllcenter", "yllcenter",
            "cellsize", "nodata_value",
        ):
            hdr[parts[0].lower()] = float(parts[1])
            data_start = idx + 1
        elif data_start > 0:
            break

    if "ncols" in hdr and "nrows" in hdr and "cellsize" in hdr:
        ncols = int(hdr["ncols"])
        nrows = int(hdr["nrows"])
        cs = float(hdr["cellsize"])
        x0 = hdr.get("xllcenter", hdr.get("xllcorner", 0.0) + 0.5 * cs)
        y0 = hdr.get("yllcenter", hdr.get("yllcorner", 0.0) + 0.5 * cs)
        rows_data: list[list[float]] = []
        for ln in lines[data_start:]:
            toks = ln.split()
            if len(toks) == 1 and len(toks[0]) == ncols and toks[0].isdigit():
                rows_data.append([float(ch) for ch in toks[0]])
            else:
                rows_data.append([float(t) for t in toks])
        arr = np.asarray(rows_data, dtype=np.float32).reshape(nrows, ncols)
        xs = x0 + np.arange(ncols, dtype=np.float64) * cs
        # ESRI ASCII stores top row (max y) first
        ys = (y0 + (nrows - 1) * cs) - np.arange(nrows, dtype=np.float64) * cs
        if abs(float(xs[0])) <= 360.0 and abs(float(ys[0])) <= 90.0:
            return {"lat": ys, "lon": xs, "ims_code": arr, "source": "IMS_ASC"}
        return {"x_ps": xs, "y_ps": ys, "ims_code": arr, "source": "IMS_ASC"}

    raise ValueError("Unsupported IMS ASCII format (expected ESRI ASCII header)")


def _parse_snodas_hdr(hdr_text: str) -> dict[str, float]:
    """Parse NOHRSC SNODAS .Hdr / .txt key-value header."""
    meta: dict[str, float] = {}
    for ln in hdr_text.splitlines():
        if ":" not in ln:
            continue
        k, v = ln.split(":", 1)
        kl = k.strip().lower()
        vs = v.strip().split()[0] if v.strip() else ""
        try:
            fv = float(vs)
        except ValueError:
            continue
        if "number of columns" in kl:
            meta["ncols"] = fv
        elif "number of rows" in kl:
            meta["nrows"] = fv
        elif "minimum x-axis" in kl:
            meta["lon_min"] = fv
        elif "maximum x-axis" in kl:
            meta["lon_max"] = fv
        elif "minimum y-axis" in kl:
            meta["lat_min"] = fv
        elif "maximum y-axis" in kl:
            meta["lat_max"] = fv
        elif "no data value" in kl:
            meta["nodata"] = fv
        elif "data slope" in kl or "scale factor" in kl:
            meta["scale"] = fv
    return meta


def _decode_snodas_bil_bytes(
    raw_bytes: bytes,
    *,
    nrows: int,
    ncols: int,
    nodata: float = -9999.0,
    scale_div: float = 1.0,
) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=">i2").reshape(nrows, ncols).astype(np.float32)
    out = np.where((arr <= nodata + 1.0) | (arr < 0.0), np.nan, arr / np.float32(scale_div))
    return out.astype(np.float32)


def load_snodas_file(path: str | Path, *, dataset_cls: Any = None) -> dict[str, Any]:
    """Load NOHRSC SNODAS 1 km SWE [kg/m^2] & Snow Depth [m] from:
      - Official NSIDC `.tar` archive (containing gzipped product 1034 SWE & 1036 depth `.dat.gz`)
      - Standalone `.bil` / `.dat` / `.dat.gz` (with matching `.Hdr`/`.txt` or default masked spec)
      - NetCDF (`.nc`/`.nc.gz`) or NumPy `.npz`.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"SNODAS file not found: {p}")

    sufs = [s.lower() for s in p.suffixes]

    # Official NSIDC SNODAS daily .tar archive
    if sufs and sufs[-1] == ".tar":
        swe_arr = depth_arr = None
        hdr_meta: dict[str, float] = {}
        with tarfile.open(str(p), "r") as tf:
            members = tf.getmembers()
            # First pass: locate any .Hdr/.txt header for 1034 or 1036
            for m in members:
                nm = m.name.lower()
                if ("1034" in nm or "1036" in nm) and (nm.endswith(".hdr") or nm.endswith(".txt") or nm.endswith(".txt.gz")):
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    if nm.endswith(".gz"):
                        raw = gzip.decompress(raw)
                    hdr_meta = _parse_snodas_hdr(raw.decode("ascii", errors="ignore"))
                    if "nrows" in hdr_meta and "ncols" in hdr_meta:
                        break

            # Determine grid geometry
            is_unmasked = "unmasked" in p.name.lower() or any("zz_ssmv" in m.name.lower() for m in members)
            spec = _SNODAS_UNMASKED_SPEC if is_unmasked else _SNODAS_MASKED_SPEC
            lat_min = hdr_meta.get("lat_min", spec[0])
            lat_max = hdr_meta.get("lat_max", spec[1])
            lon_min = hdr_meta.get("lon_min", spec[2])
            lon_max = hdr_meta.get("lon_max", spec[3])
            nrows = int(hdr_meta.get("nrows", spec[4]))
            ncols = int(hdr_meta.get("ncols", spec[5]))
            nodata = float(hdr_meta.get("nodata", -9999.0))

            for m in members:
                nm = m.name.lower()
                if not (nm.endswith(".dat") or nm.endswith(".dat.gz") or nm.endswith(".bil") or nm.endswith(".bil.gz")):
                    continue
                if "1034" in nm:
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        raw = fobj.read()
                        if nm.endswith(".gz"):
                            raw = gzip.decompress(raw)
                        # SNODAS 1034 SWE: integer mm (= kg/m^2), scale_div = 1.0
                        swe_arr = _decode_snodas_bil_bytes(raw, nrows=nrows, ncols=ncols, nodata=nodata, scale_div=1.0)
                elif "1036" in nm:
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        raw = fobj.read()
                        if nm.endswith(".gz"):
                            raw = gzip.decompress(raw)
                        # SNODAS 1036 Snow Depth: integer mm -> divide by 1000 for meters
                        depth_arr = _decode_snodas_bil_bytes(raw, nrows=nrows, ncols=ncols, nodata=nodata, scale_div=1000.0)

        if swe_arr is None and depth_arr is None:
            raise ValueError(f"No SNODAS 1034 (SWE) or 1036 (Snow Depth) payload found in {p.name}")
        # SNODAS rows run north -> south
        lat_1d = np.linspace(lat_max, lat_min, nrows, dtype=np.float64)
        lon_1d = np.linspace(lon_min, lon_max, ncols, dtype=np.float64)
        return {
            "lat": lat_1d,
            "lon": lon_1d,
            "snow_swe": swe_arr,
            "snow_depth": depth_arr,
            "source": f"SNODAS_TAR:{p.name}",
        }

    # Standalone binary .bil / .dat (optionally .gz)
    if any(s in (".bil", ".dat") for s in sufs):
        raw = gzip.decompress(p.read_bytes()) if sufs[-1] == ".gz" else p.read_bytes()
        hdr_meta = {}
        for ext in (".Hdr", ".hdr", ".txt"):
            cand = p.with_suffix(ext) if sufs[-1] != ".gz" else p.with_name(p.stem).with_suffix(ext)
            if cand.exists():
                hdr_meta = _parse_snodas_hdr(cand.read_text(encoding="ascii", errors="ignore"))
                break
        spec = _SNODAS_MASKED_SPEC
        nrows = int(hdr_meta.get("nrows", spec[4]))
        ncols = int(hdr_meta.get("ncols", spec[5]))
        lat_min = hdr_meta.get("lat_min", spec[0])
        lat_max = hdr_meta.get("lat_max", spec[1])
        lon_min = hdr_meta.get("lon_min", spec[2])
        lon_max = hdr_meta.get("lon_max", spec[3])
        nodata = float(hdr_meta.get("nodata", -9999.0))
        is_depth = "1036" in p.name.lower() or "depth" in p.name.lower() or "snwd" in p.name.lower()
        arr = _decode_snodas_bil_bytes(
            raw, nrows=nrows, ncols=ncols, nodata=nodata, scale_div=1000.0 if is_depth else 1.0
        )
        lat_1d = np.linspace(lat_max, lat_min, nrows, dtype=np.float64)
        lon_1d = np.linspace(lon_min, lon_max, ncols, dtype=np.float64)
        return {
            "lat": lat_1d,
            "lon": lon_1d,
            "snow_swe": None if is_depth else arr,
            "snow_depth": arr if is_depth else None,
            "source": f"SNODAS_BIL:{p.name}",
        }

    # NetCDF / HDF5 / NPZ
    data = _read_structured_arrays(p, dataset_cls=dataset_cls)
    lat = lon = None
    for k in ("lat", "latitude", "y"):
        if k in data:
            lat = np.asarray(data[k], dtype=np.float64)
            break
    for k in ("lon", "longitude", "x"):
        if k in data:
            lon = np.asarray(data[k], dtype=np.float64)
            break
    swe = depth = None
    for k in ("snow_swe", "SWE", "swe", "WEASD", "Band1"):
        if k in data:
            swe = np.asarray(data[k], dtype=np.float32)
            break
    for k in ("snow_depth", "SNWD", "snow_depth_m", "depth"):
        if k in data:
            depth = np.asarray(data[k], dtype=np.float32)
            break
    if swe is not None:
        while swe.ndim > 2:
            swe = swe[0]
        swe = np.where((swe < 0.0) | (swe > 1.0e5), np.nan, swe).astype(np.float32)
    if depth is not None:
        while depth.ndim > 2:
            depth = depth[0]
        # Auto-convert mm to m if values look like SNODAS raw millimeters (> 25)
        if np.any(np.isfinite(depth)) and float(np.nanmax(depth)) > 25.0:
            depth = depth / np.float32(1000.0)
        depth = np.where((depth < 0.0) | (depth > 50.0), np.nan, depth).astype(np.float32)
    if lat is None or lon is None or (swe is None and depth is None):
        raise ValueError(f"Incomplete SNODAS file {p.name} (keys={sorted(data.keys())})")
    return {
        "lat": lat,
        "lon": lon,
        "snow_swe": swe,
        "snow_depth": depth,
        "source": f"SNODAS:{p.name}",
    }


def fetch_ims_snow(
    cycle_utc: datetime,
    raw_dir: Path | None = None,
    *,
    local_file: str | Path | None = None,
    allow_remote: bool = True,
    timeout: int = 20,
    dataset_cls: Any = None,
) -> dict[str, Any] | None:
    """Load IMS 1 km snow cover from local_file override or public NSIDC/USNIC HTTPS."""
    if local_file is not None:
        return load_ims_file(local_file, dataset_cls=dataset_cls)
    if not allow_remote:
        return None
    cyc = cycle_utc.astimezone(timezone.utc) if cycle_utc.tzinfo is not None else cycle_utc.replace(tzinfo=timezone.utc)
    year = cyc.year
    doy = cyc.timetuple().tm_yday
    cdir = Path(raw_dir) if raw_dir is not None else Path(tempfile.gettempdir())
    candidates = [
        (IMS_1KM_NC_URL.format(year=year, doy=doy), cdir / f"ims{year}{doy:03d}_1km.nc.gz"),
        (IMS_1KM_NC_GIS_URL.format(year=year, doy=doy), cdir / f"ims{year}{doy:03d}_1km_gis.nc.gz"),
        (IMS_1KM_ASC_URL.format(year=year, doy=doy), cdir / f"ims{year}{doy:03d}_1km.asc.gz"),
        (IMS_USNIC_ASC_URL.format(year=year, doy=doy), cdir / f"ims{year}{doy:03d}_1km_usnic.asc.gz"),
    ]
    for url, dst in candidates:
        got = _download_to_cache(url, dst, timeout=timeout)
        if got is not None:
            try:
                return load_ims_file(got, dataset_cls=dataset_cls)
            except Exception:
                continue
    return None


def fetch_snodas_snow(
    cycle_utc: datetime,
    raw_dir: Path | None = None,
    *,
    local_file: str | Path | None = None,
    allow_remote: bool = True,
    timeout: int = 25,
    dataset_cls: Any = None,
) -> dict[str, Any] | None:
    """Load NOHRSC SNODAS 1 km SWE & snow depth from local_file or NSIDC public HTTPS."""
    if local_file is not None:
        return load_snodas_file(local_file, dataset_cls=dataset_cls)
    if not allow_remote:
        return None
    cyc = cycle_utc.astimezone(timezone.utc) if cycle_utc.tzinfo is not None else cycle_utc.replace(tzinfo=timezone.utc)
    ymd = cyc.strftime("%Y%m%d")
    mon_abbr = _MONTH_ABBR[cyc.month - 1]
    cdir = Path(raw_dir) if raw_dir is not None else Path(tempfile.gettempdir())
    candidates = [
        (
            SNODAS_MASKED_URL.format(year=cyc.year, month=cyc.month, mon_abbr=mon_abbr, ymd=ymd),
            cdir / f"SNODAS_{ymd}.tar",
        ),
        (
            SNODAS_UNMASKED_URL.format(year=cyc.year, month=cyc.month, mon_abbr=mon_abbr, ymd=ymd),
            cdir / f"SNODAS_unmasked_{ymd}.tar",
        ),
    ]
    for url, dst in candidates:
        got = _download_to_cache(url, dst, timeout=timeout)
        if got is not None:
            try:
                return load_snodas_file(got, dataset_cls=dataset_cls)
            except Exception:
                continue
    return None


def stamp_ims_snodas_snow(
    fields: dict[str, Any],
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    land_mask: np.ndarray,
    *,
    ims_data: dict[str, Any] | None = None,
    snodas_data: dict[str, Any] | None = None,
    deep_snow_depth_m: float = 0.05,
    deep_snow_swe_kgm2: float = 15.0,
    ims_fallback_swe_kgm2: float | None = None,
    ims_max_temp_k: float = 273.15,
) -> dict[str, Any]:
    """Stamp high-res IMS 1 km snow cover + SNODAS 1 km SWE & depth onto ECHO's 2 km fields.

    Updates `fields` in-place with:
      - `snow_swe`   [kg/m^2] (float32, 0 on water)
      - `snow_depth` [m]      (float32, 0 on water)
      - `snow_cover` [0..1]   (float32, 0 on water)
      - `t_snow0`    [K]      (float32, <= 273.15 K on snowpack, 0 on snow-free/water)
      - `t_snow1`    [K]      (float32, <= 273.15 K on snowpack, 0 on snow-free/water)
      - `t_skin`     [K]      (float32, <= 273.15 K on deep snowpack; water untouched)
    """
    lm = np.asarray(land_mask, dtype=np.float32)
    land = lm >= 0.5
    water = ~land
    shape = lm.shape

    swe_cur = np.where(
        land,
        np.clip(np.asarray(fields.get("snow_swe", np.zeros(shape, dtype=np.float32)), dtype=np.float32), 0.0, 3000.0),
        np.float32(0.0),
    ).astype(np.float32)
    if "snow_depth" in fields:
        depth_cur = np.where(
            land,
            np.clip(np.asarray(fields["snow_depth"], dtype=np.float32), 0.0, 12.0),
            np.float32(0.0),
        ).astype(np.float32)
    else:
        depth_cur = np.where(land, swe_cur / np.float32(_DEFAULT_SNOW_DENSITY), np.float32(0.0)).astype(np.float32)

    cover_cur = np.where(
        land,
        np.clip(np.maximum(swe_cur / np.float32(40.0), depth_cur / np.float32(0.16)), 0.0, 1.0),
        np.float32(0.0),
    ).astype(np.float32)

    snodas_valid = np.zeros(shape, dtype=bool)
    n_snodas = 0
    n_ims_cleared = 0
    n_ims_added = 0
    n_ims_warm_skipped = 0
    sources: list[str] = []

    # Step 1: Stamp 1 km NOHRSC SNODAS SWE & Snow Depth directly onto land pixels
    if snodas_data is not None:
        s_lat = snodas_data["lat"]
        s_lon = snodas_data["lon"]
        s_swe = snodas_data.get("snow_swe")
        s_dep = snodas_data.get("snow_depth")
        swe_r = dep_r = None
        swe_v = np.zeros(shape, dtype=bool)
        dep_v = np.zeros(shape, dtype=bool)
        if s_swe is not None:
            swe_r, swe_v = regrid_latlon_to_echo(s_lat, s_lon, s_swe, dst_lat, dst_lon, method="linear")
            swe_v &= land & np.isfinite(swe_r)
        if s_dep is not None:
            dep_r, dep_v = regrid_latlon_to_echo(s_lat, s_lon, s_dep, dst_lat, dst_lon, method="linear")
            dep_v &= land & np.isfinite(dep_r)

        snodas_valid = swe_v | dep_v
        if np.any(snodas_valid):
            if swe_r is not None:
                swe_cur = np.where(swe_v, np.clip(swe_r, 0.0, 3000.0), swe_cur).astype(np.float32)
            if dep_r is not None:
                depth_cur = np.where(dep_v, np.clip(dep_r, 0.0, 12.0), depth_cur).astype(np.float32)
            # Keep SWE & snow_depth physically paired when only one was present
            only_swe = swe_v & (~dep_v)
            only_dep = dep_v & (~swe_v)
            if np.any(only_swe):
                depth_cur = np.where(only_swe, np.clip(swe_cur / np.float32(_DEFAULT_SNOW_DENSITY), 0.0, 12.0), depth_cur).astype(np.float32)
            if np.any(only_dep):
                swe_cur = np.where(only_dep, np.clip(depth_cur * np.float32(_DEFAULT_SNOW_DENSITY), 0.0, 3000.0), swe_cur).astype(np.float32)
            # Enforce consistent nonzero pair when one is positive
            both_v = swe_v & dep_v
            if np.any(both_v):
                depth_cur = np.where(both_v & (swe_cur > 0.5) & (depth_cur < 0.002), swe_cur / np.float32(_DEFAULT_SNOW_DENSITY), depth_cur).astype(np.float32)
                swe_cur = np.where(both_v & (depth_cur > 0.005) & (swe_cur < 0.5), depth_cur * np.float32(_DEFAULT_SNOW_DENSITY), swe_cur).astype(np.float32)

            cover_cur = np.where(
                snodas_valid,
                np.clip(np.maximum(swe_cur / np.float32(40.0), depth_cur / np.float32(0.16)), 0.0, 1.0),
                cover_cur,
            ).astype(np.float32)
            n_snodas = int(np.sum(snodas_valid))
            sources.append(str(snodas_data.get("source", "SNODAS_1km")))

    # Step 2: Stamp 1 km IMS snow cover mask (sharpens coarse 15 km GDPS snow edges!)
    if ims_data is not None:
        if "ims_code" in ims_data and ims_data["ims_code"] is not None:
            raw_code = np.asarray(ims_data["ims_code"], dtype=np.float32)
            # IMS land classes: 2 = snow-free land, 4 = snow-covered land
            ims_land_valid = (np.rint(raw_code) == 2) | (np.rint(raw_code) == 4)
            ims_snow_bin = np.where(np.rint(raw_code) == 4, np.float32(1.0), np.float32(0.0))
        else:
            raw_sc = np.asarray(ims_data["snow_cover"], dtype=np.float32)
            ims_land_valid = np.isfinite(raw_sc) & (raw_sc >= 0.0) & (raw_sc <= 1.0)
            ims_snow_bin = np.clip(raw_sc, 0.0, 1.0).astype(np.float32)

        if "x_ps" in ims_data and "y_ps" in ims_data:
            ps_kw: dict[str, float] = {}
            proj_meta = ims_data.get("proj_attrs") or {}
            if "straight_vertical_longitude_from_pole" in proj_meta:
                ps_kw["lon_0"] = float(proj_meta["straight_vertical_longitude_from_pole"])
            if "standard_parallel" in proj_meta:
                ps_kw["lat_ts"] = float(proj_meta["standard_parallel"])
            if "semi_major_axis" in proj_meta:
                ps_kw["semi_major_m"] = float(proj_meta["semi_major_axis"])
            if "semi_minor_axis" in proj_meta:
                ps_kw["semi_minor_m"] = float(proj_meta["semi_minor_axis"])
            dx_ps, dy_ps = latlon_to_ims_polar_stereo(dst_lat, dst_lon, **ps_kw)
            ims_r, ims_v = regrid_regular_2d(
                ims_data["y_ps"], ims_data["x_ps"], ims_snow_bin, dy_ps, dx_ps,
                method="nearest", valid_mask=ims_land_valid,
            )
        else:
            ims_r, ims_v = regrid_latlon_to_echo(
                ims_data["lat"], ims_data["lon"], ims_snow_bin, dst_lat, dst_lon,
                method="nearest", valid_mask=ims_land_valid,
            )

        ims_land = land & ims_v & np.isfinite(ims_r)
        if np.any(ims_land):
            # IMS snow-free land: eliminate coarse GDPS smeared snow (preserve deep SNODAS >= 15 mm only if both present)
            ims_clear = ims_land & (ims_r < 0.5) & ((~snodas_valid) | (swe_cur < np.float32(5.0)))
            n_ims_cleared = int(np.sum(ims_clear & (swe_cur > 0.1)))
            swe_cur = np.where(ims_clear, np.float32(0.0), swe_cur).astype(np.float32)
            depth_cur = np.where(ims_clear, np.float32(0.0), depth_cur).astype(np.float32)
            cover_cur = np.where(ims_clear, np.float32(0.0), cover_cur).astype(np.float32)

            # IMS snow-covered land: sharpen snow edge ONLY where SNODAS is unavailable (~snodas_valid)
            # and never overwrite valid 0..9.9 kg/m^2 SNODAS pixels or warm (> 0 C) marginal cells.
            # v5.4.3 (#367): Tighten non-SNODAS IMS fallback 3.5 -> 1.5 mm with stricter warm-margin check
            # (ims_max_temp_k=273.15 K, warm topsoil > +1 C, unfrozen root-zone > +2 C) so Canadian/border
            # thin false-snow init is trimmed without touching real SNODAS or cold deep snowpack!
            has_thermo_state = ("t2m" in fields) or ("t_soil" in fields) or (ims_fallback_swe_kgm2 is not None)
            if has_thermo_state:
                t_skin_chk = np.asarray(fields.get("t_skin", fields.get("t2m", np.full(shape, _T0_MELT, dtype=np.float32))), dtype=np.float32)
                t_air_chk = np.asarray(fields.get("t2m", t_skin_chk), dtype=np.float32)
                warm_margin = (t_air_chk > np.float32(ims_max_temp_k)) | (t_skin_chk > np.float32(ims_max_temp_k))
                if "t_soil" in fields:
                    t_soil_arr = np.asarray(fields["t_soil"], dtype=np.float32)
                    t_soil_top = t_soil_arr[0] if t_soil_arr.ndim == 3 else t_soil_arr
                    warm_margin = warm_margin | ((t_soil_top > np.float32(274.15)) & (t_air_chk > np.float32(_T0_MELT - 0.5)))
                    if t_soil_arr.ndim == 3 and t_soil_arr.shape[0] > 1:
                        # SNOW-1 / v5.4.3 (#367): Unfrozen 10-40 cm root-zone soil (> +2 C) guards against
                        # nocturnal valley drainage t2m < 273.15 K stamping fake SNOW_EXTRA onto warm valley floors.
                        warm_margin = warm_margin | ((swe_cur < np.float32(0.5)) & (t_soil_arr[1] > np.float32(275.15)))
                fb_swe = np.float32(1.5 if ims_fallback_swe_kgm2 is None else ims_fallback_swe_kgm2)
                fb_depth = np.float32(float(fb_swe) / _DEFAULT_SNOW_DENSITY)
                fb_cover = np.float32(min(1.0, max(float(fb_swe) / 40.0, float(fb_depth) / 0.16)))
                ims_cand = ims_land & (ims_r >= 0.5) & (~snodas_valid)
                n_ims_warm_skipped = int(np.sum(ims_cand & warm_margin & (swe_cur < fb_swe)))
                ims_snow = ims_cand & (~warm_margin)
                n_ims_added = int(np.sum(ims_snow & (swe_cur < 1.0)))
                swe_cur = np.where(ims_snow & (swe_cur < fb_swe), fb_swe, swe_cur).astype(np.float32)
                depth_cur = np.where(ims_snow & (depth_cur < fb_depth), fb_depth, depth_cur).astype(np.float32)
                cover_cur = np.where(
                    ims_snow,
                    np.clip(np.maximum(cover_cur, np.maximum(swe_cur / np.float32(40.0), depth_cur / np.float32(0.16))), fb_cover, 1.0),
                    cover_cur,
                ).astype(np.float32)
            else:
                # Bare-dict projection test fallback (when caller supplies neither t2m nor t_soil)
                ims_snow = ims_land & (ims_r >= 0.5) & (~snodas_valid)
                n_ims_added = int(np.sum(ims_snow & (swe_cur < 1.0)))
                cover_cur = np.where(ims_snow, np.float32(1.0), cover_cur).astype(np.float32)
                swe_cur = np.where(ims_snow & (swe_cur < np.float32(10.0)), np.float32(10.0), swe_cur).astype(np.float32)
                depth_cur = np.where(ims_snow & (depth_cur < np.float32(0.04)), np.float32(0.04), depth_cur).astype(np.float32)
            sources.append(str(ims_data.get("source", "IMS_1km")))

    # Strictly zero snow on water pixels
    swe_cur = np.where(water, np.float32(0.0), swe_cur).astype(np.float32)
    depth_cur = np.where(water, np.float32(0.0), depth_cur).astype(np.float32)
    cover_cur = np.where(water, np.float32(0.0), np.clip(cover_cur, 0.0, 1.0)).astype(np.float32)

    fields["snow_swe"] = swe_cur
    fields["snow_depth"] = depth_cur
    fields["snow_cover"] = cover_cur

    # Step 3: Physically consistent snowpack thermal state (t_snow0, t_snow1, t_skin <= 273.15 K on deep snowpack)
    t_skin_prior = np.asarray(
        fields.get("t_skin", fields.get("t2m", np.full(shape, _T0_MELT, dtype=np.float32))),
        dtype=np.float32,
    )
    t_air = np.asarray(fields.get("t2m", t_skin_prior), dtype=np.float32)
    if "t_soil" in fields:
        ts_arr = np.asarray(fields["t_soil"], dtype=np.float32)
        t_soil0 = ts_arr[0] if ts_arr.ndim == 3 else ts_arr
    else:
        t_soil0 = t_skin_prior

    has_snow = land & ((cover_cur > np.float32(0.0)) | (depth_cur > np.float32(1.0e-4)) | (swe_cur > np.float32(0.1)))
    deep_snow = land & ((depth_cur >= np.float32(deep_snow_depth_m)) | (swe_cur >= np.float32(deep_snow_swe_kgm2)))

    # Guard t_sn0 symmetrically with t_skin_prior (halfway blend when t_skin_prior < min(273.15, t_air) - 1.5 K;
    # avoids one-sided min(t_skin_prior, t_air) cold bias while keeping deep snowpack <= 273.15 K).
    t_sn_ref = np.minimum(np.float32(_T0_MELT), t_air)
    t_skin_guard = np.where(
        land & (t_skin_prior < (t_sn_ref - np.float32(1.5))),
        np.float32(0.5) * (t_skin_prior + t_sn_ref),
        t_skin_prior,
    ).astype(np.float32)
    t_sn0_cand = np.clip(
        np.minimum(np.float32(_T0_MELT), t_skin_guard),
        np.float32(200.0),
        np.float32(_T0_MELT),
    ).astype(np.float32)
    t_sn1_cand = np.clip(
        np.minimum(
            np.float32(_T0_MELT),
            np.float32(0.5) * (t_sn0_cand + np.minimum(np.float32(_T0_MELT), t_soil0)),
        ),
        np.float32(200.0),
        np.float32(_T0_MELT),
    ).astype(np.float32)

    t_snow0 = np.where(has_snow, t_sn0_cand, np.float32(0.0)).astype(np.float32)
    t_snow1 = np.where(has_snow, t_sn1_cand, np.float32(0.0)).astype(np.float32)
    fields["t_snow0"] = t_snow0
    fields["t_snow1"] = t_snow1

    # Blend land t_skin with snowpack temperature; deep snowpack strictly capped <= 273.15 K
    f_eff = np.where(deep_snow, np.float32(1.0), cover_cur)
    t_skin_land = (np.float32(1.0) - f_eff) * t_skin_prior + f_eff * t_sn0_cand
    t_skin_land = np.where(deep_snow, np.minimum(t_skin_land, np.float32(_T0_MELT)), t_skin_land)
    fields["t_skin"] = np.where(water, t_skin_prior, t_skin_land).astype(np.float32)

    # Preserve the sub-snow ~0 C geothermal soil buffer: only cap warm soil > 0 C down to 273.15 K
    # under deep snowpack (never pre-freeze thawed sub-snow soil down to cold air/crust t_sn1_cand!).
    if "t_soil" in fields and np.asarray(fields["t_soil"]).ndim == 3:
        t_soil_new = np.asarray(fields["t_soil"], dtype=np.float32).copy()
        t_soil_new[0] = np.where(
            has_snow & (t_soil_new[0] > np.float32(_T0_MELT)),
            (np.float32(1.0) - f_eff) * t_soil_new[0] + f_eff * np.float32(_T0_MELT),
            t_soil_new[0],
        ).astype(np.float32)
        fields["t_soil"] = t_soil_new

    return {
        "sources": sources,
        "snodas_cells": n_snodas,
        "ims_cleared_cells": n_ims_cleared,
        "ims_added_cells": n_ims_added,
        "ims_warm_skipped_cells": n_ims_warm_skipped,
        "snow_cells": int(np.sum(has_snow)),
        "deep_snow_cells": int(np.sum(deep_snow)),
    }


# =============================================================================
# 2. NASA SMAP L4 Soil Moisture (Surface + Root-Zone -> 4-Layer q_soil)
# =============================================================================

def load_smap_file(path: str | Path, *, dataset_cls: Any = None) -> dict[str, Any]:
    """Load NASA SMAP L4 soil moisture (`sm_surface`, `sm_rootzone`) from HDF5, NetCDF, or NPZ."""
    p = Path(path)
    data = _read_structured_arrays(p, dataset_cls=dataset_cls)

    lat = lon = sm_sfc = sm_rz = None
    for k in ("cell_lat", "lat", "latitude", "y"):
        if k in data:
            lat = np.asarray(data[k], dtype=np.float64)
            break
    for k in ("cell_lon", "lon", "longitude", "x"):
        if k in data:
            lon = np.asarray(data[k], dtype=np.float64)
            break
    for k in ("Geophysical_Data/sm_surface", "sm_surface", "soil_moisture", "sm_sfc"):
        if k in data:
            sm_sfc = np.asarray(data[k], dtype=np.float32)
            break
    for k in ("Geophysical_Data/sm_rootzone", "sm_rootzone", "sm_rz", "rootzone_sm"):
        if k in data:
            sm_rz = np.asarray(data[k], dtype=np.float32)
            break

    if sm_sfc is not None:
        while sm_sfc.ndim > 2:
            sm_sfc = sm_sfc[0]
        sm_sfc = np.where((sm_sfc < 0.0) | (sm_sfc > 1.0), np.nan, sm_sfc).astype(np.float32)
    if sm_rz is not None:
        while sm_rz.ndim > 2:
            sm_rz = sm_rz[0]
        sm_rz = np.where((sm_rz < 0.0) | (sm_rz > 1.0), np.nan, sm_rz).astype(np.float32)

    if lat is None or lon is None or (sm_sfc is None and sm_rz is None):
        raise ValueError(f"Incomplete SMAP L4 file {p.name} (keys={sorted(data.keys())})")

    return {
        "lat": lat,
        "lon": lon,
        "sm_surface": sm_sfc if sm_sfc is not None else sm_rz,
        "sm_rootzone": sm_rz if sm_rz is not None else sm_sfc,
        "source": f"SMAP_L4:{p.name}",
    }


def fetch_smap_soil_moisture(
    cycle_utc: datetime,
    raw_dir: Path | None = None,
    *,
    local_file: str | Path | None = None,
    allow_remote: bool = True,
    timeout: int = 25,
    dataset_cls: Any = None,
) -> dict[str, Any] | None:
    """Load NASA SMAP L4 surface + root-zone soil moisture from local_file or public HTTPS."""
    if local_file is not None:
        return load_smap_file(local_file, dataset_cls=dataset_cls)
    if not allow_remote:
        return None
    cyc = cycle_utc.astimezone(timezone.utc) if cycle_utc.tzinfo is not None else cycle_utc.replace(tzinfo=timezone.utc)
    # SMAP L4 3-hourly granules center at 01:30, 04:30, ..., 22:30 UTC
    hh = int((cyc.hour // 3) * 3 + 1)
    ymd = cyc.strftime("%Y%m%d")
    cdir = Path(raw_dir) if raw_dir is not None else Path(tempfile.gettempdir())
    for idx, tmpl in enumerate(SMAP_L4_URLS):
        url = tmpl.format(year=cyc.year, month=cyc.month, day=cyc.day, ymd=ymd, hh=hh)
        ext = ".nc4" if url.endswith(".nc4") else ".h5"
        dst = cdir / f"smap_l4_{ymd}_{hh:02d}30_{idx}{ext}"
        got = _download_to_cache(url, dst, timeout=timeout)
        if got is not None:
            try:
                return load_smap_file(got, dataset_cls=dataset_cls)
            except Exception:
                continue
    return None


def _usda_porosity_arrays(
    shape: tuple[int, int],
    soil_type: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-pixel (theta_wilt, theta_fc, theta_sat) arrays from USDA 12-class soil_type."""
    theta_wilt = np.full(shape, 0.10, dtype=np.float32)
    theta_fc = np.full(shape, 0.36, dtype=np.float32)
    theta_sat = np.full(shape, 0.485, dtype=np.float32)
    if soil_type is not None:
        st_int = np.rint(np.asarray(soil_type, dtype=np.float32)).astype(np.int32)
        for cid, (tw, tfc, tsat) in USDA_SOIL_HYDRAULICS.items():
            m = st_int == cid
            if np.any(m):
                theta_wilt[m] = np.float32(tw)
                theta_fc[m] = np.float32(tfc)
                theta_sat[m] = np.float32(tsat)
    return theta_wilt, theta_fc, theta_sat


def stamp_smap_soil_moisture(
    fields: dict[str, Any],
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    land_mask: np.ndarray,
    *,
    smap_data: dict[str, Any] | None = None,
    min_q_soil: float = 0.02,
) -> dict[str, Any]:
    """Stamp NASA SMAP L4 surface + root-zone volumetric water content onto ECHO's 4-layer `q_soil`.

    Guarantees:
      - Water pixels (`land_mask < 0.5`) are NEVER modified.
      - All stamped land pixels are strictly clipped to `[min_q_soil, theta_sat(soil_type)]`
        (USDA 12-class soil porosity).
      - Cold/warm arid deserts (`soil_type in {1, 2}` or `soil_avail <= 0.14`, snow-free)
        are strictly protected: never overwritten with spurious wet floors! Missing SMAP
        pixels keep their dry prior, and valid arid retrievals stay dry/bounded.
    """
    lm = np.asarray(land_mask, dtype=np.float32)
    land = lm >= 0.5
    shape = lm.shape

    if "q_soil" in fields:
        q_cur = np.asarray(fields["q_soil"], dtype=np.float32).copy()
        if q_cur.ndim == 2:
            q_cur = np.broadcast_to(q_cur[None, :, :], (4, shape[0], shape[1])).copy()
    else:
        sa = np.asarray(fields.get("soil_avail", np.full(shape, 0.45, dtype=np.float32)), dtype=np.float32)
        q_base = np.where(land, np.clip(0.05 + 0.35 * sa, 0.03, 0.42), 0.30).astype(np.float32)
        q_cur = np.broadcast_to(q_base[None, :, :], (4, shape[0], shape[1])).copy()

    if smap_data is None:
        fields["q_soil"] = q_cur
        return {"sources": [], "smap_cells": 0, "desert_preserved_cells": 0}

    s_lat = smap_data["lat"]
    s_lon = smap_data["lon"]
    sm_sfc_r, v_sfc = regrid_latlon_to_echo(
        s_lat, s_lon, smap_data["sm_surface"], dst_lat, dst_lon, method="linear", max_dist_deg=0.25
    )
    sm_rz_r, v_rz = regrid_latlon_to_echo(
        s_lat, s_lon, smap_data["sm_rootzone"], dst_lat, dst_lon, method="linear", max_dist_deg=0.25
    )

    valid_sfc = land & v_sfc & np.isfinite(sm_sfc_r)
    valid_rz = land & v_rz & np.isfinite(sm_rz_r)
    valid_any = valid_sfc | valid_rz
    if not np.any(valid_any):
        fields["q_soil"] = q_cur
        return {"sources": [], "smap_cells": 0, "desert_preserved_cells": 0}

    _, theta_fc, theta_sat = _usda_porosity_arrays(shape, fields.get("soil_type"))

    # Identify arid desert pixels so spurious wet artifacts or wet floors can never overwrite them
    soil_type = fields.get("soil_type")
    soil_avail = fields.get("soil_avail")
    snow_swe = np.asarray(fields.get("snow_swe", np.zeros(shape, dtype=np.float32)), dtype=np.float32)
    is_arid = np.zeros(shape, dtype=bool)
    if soil_avail is not None:
        is_arid |= np.asarray(soil_avail, dtype=np.float32) <= np.float32(0.14)
    if soil_type is not None:
        st_int = np.rint(np.asarray(soil_type, dtype=np.float32)).astype(np.int32)
        is_arid |= (st_int == 1) | (st_int == 2)
    is_arid &= land & (snow_swe <= np.float32(0.5))

    sfc_use = np.where(valid_sfc, sm_sfc_r, np.where(valid_rz, sm_rz_r, q_cur[0])).astype(np.float32)
    rz_use = np.where(valid_rz, sm_rz_r, np.where(valid_sfc, sm_sfc_r, q_cur[2])).astype(np.float32)

    # Map SMAP surface (0-5 cm) + root-zone (0-100 cm) onto ECHO 4 soil layers:
    # Layer 0 (0-10 cm): sm_surface
    # Layer 1 (10-40 cm): 0.35 * sm_surface + 0.65 * sm_rootzone
    # Layer 2 (40-100 cm): sm_rootzone
    # Layer 3 (100-200 cm): 0.75 * sm_rootzone + 0.25 * prior[3]
    q_layers = [
        sfc_use,
        (np.float32(0.35) * sfc_use + np.float32(0.65) * rz_use).astype(np.float32),
        rz_use,
        (np.float32(0.75) * rz_use + np.float32(0.25) * q_cur[3]).astype(np.float32),
    ]

    # Over cold/warm arid deserts, protect against coarse-footprint wet bias (e.g. coastal/oasis bleed):
    # cap any stamped desert pixel by max(prior, min(theta_fc, 0.12)) only when soil_avail <= 0.12
    # while allowing genuine dry SMAP values (<= 0.12) directly through without any wet floor!
    strict_desert = is_arid & (
        (np.asarray(soil_avail, dtype=np.float32) <= np.float32(0.12))
        if soil_avail is not None
        else np.ones(shape, dtype=bool)
    )
    for k in range(4):
        cand = np.clip(q_layers[k], np.float32(min_q_soil), theta_sat).astype(np.float32)
        # On strict arid deserts, never push above theta_fc or lift dry desert with a spurious wet floor
        desert_cap = np.minimum(theta_sat, np.maximum(q_cur[k], np.minimum(theta_fc, np.float32(0.14))))
        cand = np.where(strict_desert, np.minimum(cand, desert_cap), cand).astype(np.float32)
        q_cur[k] = np.where(valid_any, cand, q_cur[k]).astype(np.float32)

    fields["q_soil"] = q_cur
    fields["_smap_valid_mask"] = valid_any
    return {
        "sources": [str(smap_data.get("source", "SMAP_L4"))],
        "smap_cells": int(np.sum(valid_any)),
        "desert_preserved_cells": int(np.sum(is_arid)),
    }


# =============================================================================
# 3. NOAA GLSEA Great Lakes SST/Ice & OSTIA Global High-Res SST/Sea-Ice
# =============================================================================

def load_glsea_ostia_file(
    path: str | Path,
    *,
    dataset_cls: Any = None,
    source_tag: str | None = None,
) -> dict[str, Any]:
    """Load GLSEA or OSTIA SST [K], ice_frac [0..1], and optional h_ice [m] from NetCDF/HDF5/NPZ."""
    p = Path(path)
    data = _read_structured_arrays(p, dataset_cls=dataset_cls)

    lat = lon = sst = ice_frac = h_ice = None
    for k in ("lat", "latitude", "nav_lat"):
        if k in data:
            lat = np.asarray(data[k], dtype=np.float64)
            break
    for k in ("lon", "longitude", "nav_lon"):
        if k in data:
            lon = np.asarray(data[k], dtype=np.float64)
            break
    for k in ("sst", "analysed_sst", "votemper", "TMP_SFC", "water_temp"):
        if k in data:
            sst = np.asarray(data[k], dtype=np.float64)
            break
    for k in ("ice_frac", "sea_ice_fraction", "iiceconc", "ice_conc", "ice", "ICEC_SFC"):
        if k in data:
            ice_frac = np.asarray(data[k], dtype=np.float64)
            break
    for k in ("h_ice", "ice_thickness", "lake_h_ice", "sithick"):
        if k in data:
            h_ice = np.asarray(data[k], dtype=np.float64)
            break

    if lat is None or lon is None or (sst is None and ice_frac is None):
        raise ValueError(f"Incomplete GLSEA/OSTIA file {p.name} (keys={sorted(data.keys())})")

    if sst is not None:
        while sst.ndim > 2:
            sst = sst[0]
        sst = np.where((sst > -5.0) & (sst < 350.0), sst, np.nan)
        if np.any(np.isfinite(sst)):
            if float(np.nanmedian(sst)) < 150.0:
                sst = np.where((sst > -5.0) & (sst < 45.0), sst + _T0_MELT, np.nan)
            else:
                sst = np.where((sst > 268.0) & (sst < 318.0), sst, np.nan)
        sst = sst.astype(np.float32)

    if ice_frac is not None:
        while ice_frac.ndim > 2:
            ice_frac = ice_frac[0]
        ice_frac = np.where(np.isfinite(ice_frac) & (ice_frac >= 0.0) & (ice_frac <= 105.0), ice_frac, np.nan)
        if np.any(np.isfinite(ice_frac)) and float(np.nanmax(ice_frac)) > 1.5:
            ice_frac = ice_frac * 0.01
        ice_frac = np.clip(ice_frac, 0.0, 1.0).astype(np.float32)

    if h_ice is not None:
        while h_ice.ndim > 2:
            h_ice = h_ice[0]
        h_ice = np.where(np.isfinite(h_ice) & (h_ice >= 0.0) & (h_ice <= 10.0), h_ice, np.nan).astype(np.float32)

    return {
        "lat": lat,
        "lon": lon,
        "sst": sst,
        "ice_frac": ice_frac,
        "h_ice": h_ice,
        "source": f"{source_tag or 'WATER'}:{p.name}",
    }


def fetch_glsea_ostia_sst_ice(
    cycle_utc: datetime,
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    raw_dir: Path | None = None,
    *,
    glsea_file: str | Path | None = None,
    ostia_file: str | Path | None = None,
    allow_remote: bool = True,
    timeout: int = 20,
    dataset_cls: Any = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Load GLSEA Great Lakes SST/ice and OSTIA global SST/sea-ice (local overrides or public ERDDAP)."""
    cyc = cycle_utc.astimezone(timezone.utc) if cycle_utc.tzinfo is not None else cycle_utc.replace(tzinfo=timezone.utc)
    ymd = cyc.strftime("%Y%m%d")
    cdir = Path(raw_dir) if raw_dir is not None else Path(tempfile.gettempdir())
    now_utc = datetime.now(timezone.utc)
    age_days = abs((now_utc - cyc).total_seconds()) / 86400.0

    glsea_data: dict[str, Any] | None = None
    if glsea_file is not None:
        glsea_data = load_glsea_ostia_file(glsea_file, dataset_cls=dataset_cls, source_tag="GLSEA")
    elif allow_remote:
        lat_lo = max(38.90, float(np.nanmin(dst_lat)) - 0.25)
        lat_hi = min(50.55, float(np.nanmax(dst_lat)) + 0.25)
        lon_lo = max(-92.40, float(np.nanmin(dst_lon)) - 0.25)
        lon_hi = min(-75.90, float(np.nanmax(dst_lon)) + 0.25)
        if lat_lo < lat_hi and lon_lo < lon_hi:
            tsel = f"({cyc.strftime('%Y-%m-%d')}T12:00:00Z)" if age_days > 7.0 else "(last)"
            url = f"{GLSEA_ERDDAP_URL}?sst[{tsel}][({lat_lo:.2f}):({lat_hi:.2f})][({lon_lo:.2f}):({lon_hi:.2f})]"
            got = _download_to_cache(url, cdir / f"glsea_{ymd}.nc", timeout=timeout)
            if got is not None:
                try:
                    glsea_data = load_glsea_ostia_file(got, dataset_cls=dataset_cls, source_tag="GLSEA")
                except Exception:
                    glsea_data = None

    ostia_data: dict[str, Any] | None = None
    if ostia_file is not None:
        ostia_data = load_glsea_ostia_file(ostia_file, dataset_cls=dataset_cls, source_tag="OSTIA")
    elif allow_remote:
        lat_lo = max(-89.5, float(np.nanmin(dst_lat)) - 0.5)
        lat_hi = min(89.5, float(np.nanmax(dst_lat)) + 0.5)
        lon_lo = max(-179.5, float(np.nanmin(dst_lon)) - 0.5)
        lon_hi = min(179.5, float(np.nanmax(dst_lon)) + 0.5)
        tsel = f"({cyc.strftime('%Y-%m-%d')}T09:00:00Z)" if age_days > 7.0 else "(last)"
        for idx, base in enumerate(OSTIA_ERDDAP_URLS):
            if "jplMURSST41" in base:
                q = (
                    f"?analysed_sst[{tsel}][({lat_lo:.2f}):5:({lat_hi:.2f})][({lon_lo:.2f}):5:({lon_hi:.2f})],"
                    f"sea_ice_fraction[{tsel}][({lat_lo:.2f}):5:({lat_hi:.2f})][({lon_lo:.2f}):5:({lon_hi:.2f})]"
                )
            else:
                q = (
                    f"?sst[{tsel}][(0.0)][({lat_lo:.2f}):({lat_hi:.2f})][({lon_lo:.2f}):({lon_hi:.2f})],"
                    f"ice[{tsel}][(0.0)][({lat_lo:.2f}):({lat_hi:.2f})][({lon_lo:.2f}):({lon_hi:.2f})]"
                )
            got = _download_to_cache(base + q, cdir / f"ostia_{ymd}_{idx}.nc", timeout=timeout)
            if got is not None:
                try:
                    ostia_data = load_glsea_ostia_file(got, dataset_cls=dataset_cls, source_tag="OSTIA")
                    break
                except Exception:
                    continue

    return glsea_data, ostia_data


def stamp_glsea_ostia_water(
    fields: dict[str, Any],
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    land_mask: np.ndarray,
    *,
    glsea_data: dict[str, Any] | None = None,
    ostia_data: dict[str, Any] | None = None,
    h_topo: np.ndarray | None = None,
    dx_km: float | None = None,
    marine_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Stamp GLSEA Great Lakes SST/Ice & OSTIA global ocean SST/Sea-Ice STRICTLY on eligible water.

    - Land pixels (`land_mask >= 0.5`) are NEVER modified (0-ULP bit-for-bit preserved).
    - Global marine SST (`OSTIA / jplMURSST41`) is strictly restricted to ocean & bridged sea-level
      tidal estuaries (`marine_water` within <= 15 km of boundary-connected ocean, `max_dist=0.135` deg)
      so `jplMURSST41`'s ocean-OI-prior inland lake values (`mask==5`) and coastal nearest-neighbor
      extrapolation NEVER contaminate non-GLSEA continental inland lakes!
    - High-resolution 1.3 km NOAA GLSEA overrides the 5 Laurentian Great Lakes + Lake St. Clair.
    """
    from static_geo import build_marine_water_mask

    lm = np.asarray(land_mask, dtype=np.float32)
    water = lm < 0.5
    land = ~water
    shape = lm.shape
    topo_arr = h_topo if h_topo is not None else fields.get("h_topo")
    marine_water = (
        (water & np.asarray(marine_mask, dtype=bool))
        if marine_mask is not None
        else build_marine_water_mask(lm, topo_arr, lat=dst_lat, lon=dst_lon, dx_km=dx_km, max_coastal_dist_km=15.0)
    )

    sst_cur = np.asarray(
        fields.get("sst", np.full(shape, 278.0, dtype=np.float32)), dtype=np.float32
    ).copy()
    ice_cur = np.asarray(
        fields.get("ice_frac", np.zeros(shape, dtype=np.float32)), dtype=np.float32
    ).copy()
    t_skin_cur = np.asarray(
        fields.get("t_skin", np.where(water, sst_cur, np.float32(280.0))), dtype=np.float32
    ).copy()
    t_lake_ml_cur = np.asarray(
        fields.get("t_lake_ml", np.where(water, np.maximum(np.float32(_T0_MELT), sst_cur), np.float32(0.0))),
        dtype=np.float32,
    ).copy()
    h_ice_cur = np.asarray(
        fields.get("h_ice", np.zeros(shape, dtype=np.float32)), dtype=np.float32
    ).copy()

    lake_depth = fields.get("lake_depth")
    is_lake = (
        water & (np.asarray(lake_depth, dtype=np.float32) > np.float32(0.0))
        if lake_depth is not None
        else np.zeros(shape, dtype=bool)
    )
    t_air = np.asarray(fields.get("t2m", np.full(shape, 271.35, dtype=np.float32)), dtype=np.float32)

    sources: list[str] = []
    n_ostia = 0
    n_glsea = 0
    stamped_water = np.zeros(shape, dtype=bool)
    explicit_h_ice = np.zeros(shape, dtype=bool)

    def _apply_water_source(src: dict[str, Any], max_dist: float, eligible_water: np.ndarray) -> int:
        nonlocal sst_cur, ice_cur, h_ice_cur, stamped_water, explicit_h_ice
        if not np.any(eligible_water):
            return 0
        s_lat = src["lat"]
        s_lon = src["lon"]
        s_sst = src.get("sst")
        s_ice = src.get("ice_frac")
        s_hice = src.get("h_ice")
        v_any = np.zeros(shape, dtype=bool)

        if s_sst is not None:
            r_sst, v_sst = regrid_latlon_to_echo(
                s_lat, s_lon, s_sst, dst_lat, dst_lon, method="linear", max_dist_deg=max_dist
            )
            use_sst = eligible_water & v_sst & np.isfinite(r_sst)
            if np.any(use_sst):
                lo_t = np.where(is_lake, np.float32(_T0_MELT), np.float32(271.35))
                sst_clamped = np.clip(r_sst, lo_t, np.float32(310.0)).astype(np.float32)
                sst_cur = np.where(use_sst, sst_clamped, sst_cur).astype(np.float32)
                v_any |= use_sst

        if s_ice is not None:
            r_ice, v_ice = regrid_latlon_to_echo(
                s_lat, s_lon, s_ice, dst_lat, dst_lon, method="linear", max_dist_deg=max_dist
            )
            use_ice = eligible_water & v_ice & np.isfinite(r_ice)
            if np.any(use_ice):
                ice_cur = np.where(use_ice, np.clip(r_ice, 0.0, 1.0), ice_cur).astype(np.float32)
                v_any |= use_ice

        if s_hice is not None:
            r_hi, v_hi = regrid_latlon_to_echo(
                s_lat, s_lon, s_hice, dst_lat, dst_lon, method="linear", max_dist_deg=max_dist
            )
            use_hi = eligible_water & v_hi & np.isfinite(r_hi)
            if np.any(use_hi):
                hi_cap = (
                    np.where(is_lake, np.minimum(np.float32(2.5), np.float32(0.5) * np.asarray(lake_depth, dtype=np.float32)), np.float32(4.0))
                    if lake_depth is not None
                    else np.float32(4.0)
                )
                h_ice_cur = np.where(use_hi, np.clip(r_hi, 0.0, hi_cap), h_ice_cur).astype(np.float32)
                explicit_h_ice |= use_hi
                v_any |= use_hi

        stamped_water |= v_any
        return int(np.sum(v_any))

    # Tier 1: Global OSTIA / MUR ocean SST & sea-ice (STRICTLY marine_water & <= ~15 km = 0.135 deg!)
    if ostia_data is not None:
        n_ostia = _apply_water_source(ostia_data, max_dist=0.135, eligible_water=marine_water)
        if n_ostia > 0:
            sources.append(str(ostia_data.get("source", "OSTIA")))

    # Tier 2: High-res 1.3 km NOAA GLSEA Great Lakes SST & Ice override
    if glsea_data is not None:
        n_glsea = _apply_water_source(glsea_data, max_dist=0.08, eligible_water=water)
        if n_glsea > 0:
            sources.append(str(glsea_data.get("source", "GLSEA")))

    # P7-SFC1: Diagnose h_ice from ice_frac across ALL water & (~explicit_h_ice) — NOT only
    # stamped_water — so frozen non-GLSEA Arctic/Canadian inland lakes preserve their ice_frac -> h_ice
    # instead of being wiped to 0.0 m open water!
    if np.any(water):
        diag_hi_mask = water & (~explicit_h_ice)
        hi_diag = np.where(
            ice_cur > np.float32(0.02),
            np.float32(0.10) * ice_cur + np.float32(0.35) * (ice_cur ** 2),
            np.float32(0.0),
        ).astype(np.float32)
        if lake_depth is not None:
            hi_max = np.where(
                is_lake,
                np.minimum(np.float32(2.5), np.float32(0.5) * np.asarray(lake_depth, dtype=np.float32)),
                np.float32(4.0),
            )
            hi_diag = np.minimum(hi_diag, hi_max).astype(np.float32)
        h_ice_cur = np.where(diag_hi_mask, hi_diag, h_ice_cur).astype(np.float32)

    # Derive consistent water-only t_lake_ml and t_skin ONLY on stamped water pixels
    if np.any(stamped_water):
        # Mixed-layer lake/water temperature (freshwater lakes >= 273.15 K)
        t_ml_new = np.where(is_lake, np.maximum(np.float32(_T0_MELT), sst_cur), sst_cur).astype(np.float32)
        t_lake_ml_cur = np.where(stamped_water, t_ml_new, t_lake_ml_cur).astype(np.float32)

        # Ice-weighted water skin temperature (land t_skin NEVER modified!)
        t_ice_sfc = np.minimum(np.float32(271.35), np.minimum(np.float32(_T0_MELT), t_air)).astype(np.float32)
        t_skin_water = (np.float32(1.0) - ice_cur) * sst_cur + ice_cur * t_ice_sfc
        t_skin_cur = np.where(stamped_water, t_skin_water, t_skin_cur).astype(np.float32)

    # Double-lock land isolation: land pixels never touched
    if "sst" in fields:
        sst_cur = np.where(land, np.asarray(fields["sst"], dtype=np.float32), sst_cur).astype(np.float32)
    if "ice_frac" in fields:
        ice_cur = np.where(land, np.asarray(fields["ice_frac"], dtype=np.float32), ice_cur).astype(np.float32)
    if "t_skin" in fields:
        t_skin_cur = np.where(land, np.asarray(fields["t_skin"], dtype=np.float32), t_skin_cur).astype(np.float32)
    if "t_lake_ml" in fields:
        t_lake_ml_cur = np.where(land, np.asarray(fields["t_lake_ml"], dtype=np.float32), t_lake_ml_cur).astype(np.float32)
    if "h_ice" in fields:
        h_ice_cur = np.where(land, np.asarray(fields["h_ice"], dtype=np.float32), h_ice_cur).astype(np.float32)

    fields["sst"] = sst_cur
    fields["ice_frac"] = ice_cur
    fields["t_skin"] = t_skin_cur
    fields["t_lake_ml"] = t_lake_ml_cur
    fields["h_ice"] = h_ice_cur

    return {
        "sources": sources,
        "ostia_cells": n_ostia,
        "glsea_cells": n_glsea,
        "water_stamped_cells": int(np.sum(stamped_water)),
    }


# =============================================================================
# Unified W5.3 Surface Analysis Orchestrator
# =============================================================================

def apply_highres_surface_analysis(
    fields: dict[str, Any],
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    cycle_utc: datetime,
    *,
    raw_dir: str | Path | None = None,
    ims_file: str | Path | None = None,
    snodas_file: str | Path | None = None,
    smap_file: str | Path | None = None,
    glsea_file: str | Path | None = None,
    ostia_file: str | Path | None = None,
    allow_remote: bool = True,
    timeout: int = 20,
    dataset_cls: Any = None,
) -> dict[str, Any]:
    """Run all W5.3 high-resolution surface analyses (IMS/SNODAS, SMAP, GLSEA/OSTIA) safely.

    Every remote/local source is individually guarded: if offline or unavailable, the
    corresponding GDPS/driver prior field is preserved cleanly with zero hard crashes.
    """
    rdir = Path(raw_dir) if raw_dir is not None else None
    land_mask = np.asarray(fields["land_mask"], dtype=np.float32)
    summary: dict[str, Any] = {"warnings": []}

    # (a) IMS 1 km Snow Cover + NOHRSC SNODAS 1 km SWE & Snow Depth
    ims_data = snodas_data = None
    try:
        ims_data = fetch_ims_snow(
            cycle_utc, rdir, local_file=ims_file, allow_remote=allow_remote,
            timeout=timeout, dataset_cls=dataset_cls,
        )
    except Exception as exc:
        summary["warnings"].append(f"IMS skipped: {exc}")
    try:
        snodas_data = fetch_snodas_snow(
            cycle_utc, rdir, local_file=snodas_file, allow_remote=allow_remote,
            timeout=timeout, dataset_cls=dataset_cls,
        )
    except Exception as exc:
        summary["warnings"].append(f"SNODAS skipped: {exc}")

    if ims_data is not None or snodas_data is not None or "snow_swe" in fields:
        summary["snow"] = stamp_ims_snodas_snow(
            fields, dst_lat, dst_lon, land_mask, ims_data=ims_data, snodas_data=snodas_data
        )
    else:
        summary["snow"] = {"sources": [], "snodas_cells": 0, "ims_cleared_cells": 0, "ims_added_cells": 0}

    # (b) NASA SMAP L4 Soil Moisture (surface + root-zone -> q_soil layers 0..3)
    smap_data = None
    try:
        smap_data = fetch_smap_soil_moisture(
            cycle_utc, rdir, local_file=smap_file, allow_remote=allow_remote,
            timeout=timeout, dataset_cls=dataset_cls,
        )
    except Exception as exc:
        summary["warnings"].append(f"SMAP skipped: {exc}")
    if smap_data is not None:
        summary["soil"] = stamp_smap_soil_moisture(fields, dst_lat, dst_lon, land_mask, smap_data=smap_data)
    else:
        summary["soil"] = {"sources": [], "smap_cells": 0, "desert_preserved_cells": 0}

    # (c) NOAA GLSEA Great Lakes SST/Ice & OSTIA Global High-Res SST/Sea-Ice
    glsea_data = ostia_data = None
    try:
        glsea_data, ostia_data = fetch_glsea_ostia_sst_ice(
            cycle_utc, dst_lat, dst_lon, rdir,
            glsea_file=glsea_file, ostia_file=ostia_file,
            allow_remote=allow_remote, timeout=timeout, dataset_cls=dataset_cls,
        )
    except Exception as exc:
        summary["warnings"].append(f"GLSEA/OSTIA skipped: {exc}")
    if glsea_data is not None or ostia_data is not None:
        summary["water"] = stamp_glsea_ostia_water(
            fields, dst_lat, dst_lon, land_mask, glsea_data=glsea_data, ostia_data=ostia_data
        )
    else:
        summary["water"] = {"sources": [], "ostia_cells": 0, "glsea_cells": 0, "water_stamped_cells": 0}

    return summary
