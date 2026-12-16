"""Backend-agnostic fused 3D/4D multi-radar CF-1.10 normalizer for ECHO.

Accepts NetCDF-4 multi-radar analyses from any retrieval engine (CMRA V3, PyDDA,
SAMURAI, FRACTL, or MRMS-like 3D mosaics) and normalizes variable names and null
masks into ECHO's standard CF-1.10 fused-radar schema.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import io
from pathlib import Path
import re
import struct
from typing import Any
import zlib
import numpy as np

try:
    from netCDF4 import Dataset
except ImportError:
    Dataset = None

try:
    import requests
except ImportError:
    requests = None

MRMS_AWS_BASE = "https://noaa-mrms-pds.s3.amazonaws.com"


VAR_ALIASES: dict[str, tuple[str, ...]] = {
    "u": ("u", "U", "eastward_wind", "u_wind"),
    "v": ("v", "V", "northward_wind", "v_wind"),
    "w": ("w", "W", "upward_air_velocity", "w_wind"),
    "reflectivity": ("reflectivity", "DBZH", "dbz", "REFL", "reflectivity_3d"),
    "zdr": ("zdr", "ZDR"),
    "rhohv": ("rhohv", "RHOHV", "cc"),
    "kdp": ("kdp", "KDP"),
    "support_class": ("support_class", "radar_support", "n_radars"),
}


def _find_var(ds, aliases: tuple[str, ...]):
    for name in aliases:
        if name in ds.variables:
            return ds.variables[name]
    return None


def normalize_fused_radar(src_path: str | Path, dst_path: str | Path) -> dict[str, list[int]]:
    """Normalize any multi-radar NetCDF-4 analysis into ECHO's CF-1.10 fused-radar schema."""
    if Dataset is None:
        raise RuntimeError("netCDF4 package is required for normalize_fused_radar")

    summary: dict[str, list[int]] = {}
    with Dataset(str(src_path), "r") as src, Dataset(str(dst_path), "w", format="NETCDF4") as dst:
        dst.Conventions = "CF-1.10"
        dst.source_radar_analysis = str(Path(src_path).name)

        z_var = _find_var(src, ("z", "altitude", "height", "level"))
        lat_var = _find_var(src, ("lat", "latitude", "point_latitude"))
        lon_var = _find_var(src, ("lon", "longitude", "point_longitude"))
        if z_var is None or lat_var is None or lon_var is None:
            raise ValueError(f"Missing z/lat/lon coordinates in {src_path}")

        z_arr = np.asarray(z_var[:], dtype=np.float32)
        lat_arr = np.asarray(lat_var[:], dtype=np.float32)
        lon_arr = np.asarray(lon_var[:], dtype=np.float32)

        nz = int(z_arr.shape[0])
        if lat_arr.ndim == 2:
            ny, nx = lat_arr.shape
        else:
            ny, nx = int(lat_arr.shape[0]), int(lon_arr.shape[0])

        dst.createDimension("z", nz)
        dst.createDimension("y", ny)
        dst.createDimension("x", nx)

        vz = dst.createVariable("z", "f4", ("z",))
        vz[:] = z_arr
        vz.units = "m"

        if lat_arr.ndim == 2:
            vlat = dst.createVariable("lat", "f4", ("y", "x"))
            vlon = dst.createVariable("lon", "f4", ("y", "x"))
            vlat[:] = lat_arr
            vlon[:] = lon_arr
        else:
            vlat = dst.createVariable("lat", "f4", ("y",))
            vlon = dst.createVariable("lon", "f4", ("x",))
            vlat[:] = lat_arr
            vlon[:] = lon_arr

        for std_name, aliases in VAR_ALIASES.items():
            sv = _find_var(src, aliases)
            if sv is None:
                continue
            arr = np.asarray(sv[:], dtype=np.float32)
            if arr.ndim == 4:
                arr = arr[-1]  # Latest analysis time slice
            if arr.shape != (nz, ny, nx):
                continue
            # Standardize invalid / NaN voxels to -9999.0
            arr = np.where(np.isfinite(arr) & (np.abs(arr) < 9000.0), arr, -9999.0).astype(np.float32)
            dv = dst.createVariable(std_name, "f4", ("z", "y", "x"), fill_value=-9999.0)
            dv[:] = arr
            summary[std_name] = list(arr.shape)

    return summary


def _s3_list_keys(bucket_url: str, prefix: str, timeout: int = 12) -> list[str]:
    """List all object keys from a public AWS S3 bucket (handles >1000-key pagination)."""
    if requests is None:
        return []
    keys: list[str] = []
    token: str | None = None
    try:
        for _ in range(10):
            params: dict[str, str] = {"list-type": "2", "prefix": prefix}
            if token:
                params["continuation-token"] = token
            r = requests.get(bucket_url, params=params, timeout=timeout)
            if r.status_code != 200:
                break
            keys.extend(re.findall(r"<Key>([^<]+)</Key>", r.text))
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", r.text)
            if not m:
                break
            token = m.group(1)
        return keys
    except Exception:
        return keys


def _goes_xy_to_latlon(x_rad: np.ndarray, y_rad: np.ndarray, proj_attrs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Convert GOES-R ABI fixed-grid scan angles (x, y) [rad] -> (lat, lon) [deg] via NOAA PUG GRS80 math."""
    r_eq = float(proj_attrs.get("semi_major_axis", 6378137.0))
    r_pol = float(proj_attrs.get("semi_minor_axis", 6356752.31414))
    h_sat = float(proj_attrs.get("perspective_point_height", 35786023.0)) + r_eq
    lon0 = np.deg2rad(float(proj_attrs.get("longitude_of_projection_origin", -75.0)))
    x2, y2 = np.meshgrid(x_rad.astype(np.float64), y_rad.astype(np.float64))
    sin_x, cos_x = np.sin(x2), np.cos(x2)
    sin_y, cos_y = np.sin(y2), np.cos(y2)
    r_ratio = (r_eq / r_pol) ** 2
    a = sin_x ** 2 + (cos_x ** 2) * (cos_y ** 2 + r_ratio * (sin_y ** 2))
    b = -2.0 * h_sat * cos_x * cos_y
    c = h_sat ** 2 - r_eq ** 2
    disc = b ** 2 - 4.0 * a * c
    valid = disc >= 0.0
    rs = np.where(valid, (-b - np.sqrt(np.maximum(0.0, disc))) / (2.0 * a), np.nan)
    sx = rs * cos_x * cos_y
    sy = -rs * sin_x
    sz = rs * cos_x * sin_y
    lat = np.rad2deg(np.arctan(r_ratio * sz / np.sqrt(np.maximum(1.0e-12, (h_sat - sx) ** 2 + sy ** 2))))
    lon = np.rad2deg(lon0 - np.arctan2(sy, h_sat - sx))
    return np.where(valid, lat, np.nan), np.where(valid, lon, np.nan)


def _fetch_goes_ir_bt(
    cycle_utc: datetime,
    bbox: tuple[float, float, float, float],
    dst_lat: np.ndarray,
    dst_lon: np.ndarray,
    raw_dir: Path,
    timeout: int = 15,
) -> tuple[np.ndarray | None, str]:
    """Fetch nearest NOAA GOES-19/16/18 ABI Band-13 (10.3 um IR) brightness temp [K] onto (dst_lat, dst_lon)."""
    if requests is None or Dataset is None:
        return None, ""
    cyc = cycle_utc.astimezone(timezone.utc)
    lat_min, lon_min, lat_max, lon_max = bbox
    lon_center = 0.5 * (lon_min + lon_max)
    buckets = ("noaa-goes18", "noaa-goes19", "noaa-goes16") if lon_center < -105.0 else ("noaa-goes19", "noaa-goes16", "noaa-goes18")
    prefix = f"ABI-L2-CMIPC/{cyc.strftime('%Y')}/{cyc.timetuple().tm_yday:03d}/{cyc.strftime('%H')}/OR_ABI-L2-CMIPC-"
    ts_re = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")

    best_url, best_sat, best_dt = None, "", 1.0e9
    for sat in buckets:
        keys = [k for k in _s3_list_keys(f"https://{sat}.s3.amazonaws.com", prefix, timeout=timeout) if "C13_" in k and k.endswith(".nc")]
        for k in keys:
            m = ts_re.search(k)
            if not m:
                continue
            yr, doy, hh, mm, ss = (int(g) for g in m.groups())
            scan_dt = datetime.strptime(f"{yr}{doy:03d}{hh:02d}{mm:02d}{ss:02d}", "%Y%j%H%M%S").replace(tzinfo=timezone.utc)
            diff = abs((scan_dt - cyc).total_seconds())
            if diff < best_dt and diff <= 1200.0:
                best_dt = diff
                best_url = f"https://{sat}.s3.amazonaws.com/{k}"
                best_sat = sat
        if best_url is not None:
            break
    if best_url is None:
        return None, ""

    nc_path = raw_dir / f"{best_sat}_C13_{cyc.strftime('%Y%m%d%H%M')}.nc"
    nc_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not (nc_path.exists() and nc_path.stat().st_size > 16384):
            with requests.get(best_url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                tmp = nc_path.with_suffix(".nc.part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 19):
                        if chunk:
                            f.write(chunk)
                tmp.replace(nc_path)
        with Dataset(str(nc_path), "r") as ds:
            x_rad = np.asarray(ds.variables["x"][:], dtype=np.float64)
            y_rad = np.asarray(ds.variables["y"][:], dtype=np.float64)
            cmi = np.asarray(ds.variables["CMI"][:], dtype=np.float64)
            proj_v = ds.variables.get("goes_imager_projection")
            proj_attrs = {a: getattr(proj_v, a) for a in proj_v.ncattrs()} if proj_v is not None else {}
        glat, glon = _goes_xy_to_latlon(x_rad, y_rad, proj_attrs)
        mask = (
            np.isfinite(glat) & np.isfinite(glon) & np.isfinite(cmi) & (cmi > 160.0) & (cmi < 340.0) &
            (glat >= lat_min - 0.5) & (glat <= lat_max + 0.5) &
            (glon >= lon_min - 0.5) & (glon <= lon_max + 0.5)
        )
        if not np.any(mask):
            return None, ""
        from scipy.spatial import cKDTree
        tree = cKDTree(np.column_stack([glat[mask].ravel(), glon[mask].ravel()]))
        q_lon2, q_lat2 = np.meshgrid(dst_lon, dst_lat)
        q_pts = np.column_stack([q_lat2.ravel(), q_lon2.ravel()])
        try:
            dists, nn = tree.query(q_pts, k=1, workers=4)
        except TypeError:
            dists, nn = tree.query(q_pts, k=1)
        vals = cmi[mask].ravel()[nn]
        bt = np.where(dists <= 0.15, vals, -9999.0).reshape(len(dst_lat), len(dst_lon)).astype(np.float32)
        return bt, best_sat
    except Exception:
        return None, ""


def _decode_png_bytes(png_bytes: bytes) -> np.ndarray:
    """Decode an 8-bit or 16-bit grayscale PNG stream (fast PIL path + pure-stdlib zlib fallback)."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(png_bytes)) as im:
            return np.asarray(im)
    except Exception:
        pass
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG signature in GRIB2 Section 7")
    pos = 8
    w = h = bit_depth = color_type = 0
    idat_chunks: list[bytes] = []
    while pos + 8 <= len(png_bytes):
        clen, ctype = struct.unpack(">I4s", png_bytes[pos : pos + 8])
        cdata = png_bytes[pos + 8 : pos + 8 + clen]
        pos += 12 + clen
        if ctype == b"IHDR":
            w, h, bit_depth, color_type = struct.unpack(">IIBB", cdata[:10])
        elif ctype == b"IDAT":
            idat_chunks.append(cdata)
        elif ctype == b"IEND":
            break
    if color_type != 0 or bit_depth not in (8, 16):
        raise ValueError(f"Unsupported PNG color_type={color_type}, bit_depth={bit_depth}")
    bpp = bit_depth // 8
    stride = w * bpp
    raw = zlib.decompress(b"".join(idat_chunks))
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(h, 1 + stride)
    out = np.empty((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint16)
    for y in range(h):
        ft = int(rows[y, 0])
        cur = rows[y, 1:].astype(np.uint16)
        if ft == 0:
            rec = cur
        elif ft == 1:
            rec = cur.copy()
            for x in range(bpp, stride):
                rec[x] = (rec[x] + rec[x - bpp]) & 0xFF
        elif ft == 2:
            rec = (cur + prev) & 0xFF
        elif ft == 3:
            rec = cur.copy()
            for x in range(stride):
                left = int(rec[x - bpp]) if x >= bpp else 0
                rec[x] = (int(rec[x]) + ((left + int(prev[x])) >> 1)) & 0xFF
        elif ft == 4:
            rec = cur.copy()
            for x in range(stride):
                a = int(rec[x - bpp]) if x >= bpp else 0
                b = int(prev[x])
                c = int(prev[x - bpp]) if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                rec[x] = (int(rec[x]) + pr) & 0xFF
        else:
            raise ValueError(f"Unknown PNG filter {ft}")
        out[y] = rec.astype(np.uint8)
        prev = rec
    if bit_depth == 16:
        return np.frombuffer(out.tobytes(), dtype=">u2").reshape(h, w)
    return out.reshape(h, w)


def _decode_grib2_png_template41(gb_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Pure-Python WMO GRIB2 Template 3.0 (Lat/Lon) + Template 5.41 (PNG) reader for NOAA MRMS."""
    buf = gb_path.read_bytes()
    if len(buf) < 16 or buf[:4] != b"GRIB":
        return None
    pos = 16
    nx = ny = 0
    lat1 = lat2 = lon1 = lon2 = 0.0
    ref_val = 0.0
    e_scale = d_scale = nbits = 0
    tmpl5 = -1
    png_bytes = b""
    bitmap: bytes | None = None

    def _s32(u: int) -> int:
        return -(u & 0x7FFFFFFF) if (u & 0x80000000) else u

    def _s16(u: int) -> int:
        return -(u & 0x7FFF) if (u & 0x8000) else u

    while pos + 5 <= len(buf):
        if buf[pos : pos + 4] == b"7777":
            break
        slen = struct.unpack(">I", buf[pos : pos + 4])[0]
        snum = buf[pos + 4]
        if slen < 5 or pos + slen > len(buf):
            break
        sec = buf[pos : pos + slen]
        pos += slen
        if snum == 3 and slen >= 72:
            tmpl3 = struct.unpack(">H", sec[12:14])[0]
            if tmpl3 != 0:
                return None
            nx, ny = struct.unpack(">II", sec[30:38])
            lat1_u, lon1_u = struct.unpack(">II", sec[46:54])
            lat2_u, lon2_u = struct.unpack(">II", sec[55:63])
            lat1, lon1 = _s32(lat1_u) * 1.0e-6, _s32(lon1_u) * 1.0e-6
            lat2, lon2 = _s32(lat2_u) * 1.0e-6, _s32(lon2_u) * 1.0e-6
        elif snum == 5 and slen >= 20:
            tmpl5 = struct.unpack(">H", sec[9:11])[0]
            ref_val = struct.unpack(">f", sec[11:15])[0]
            e_u, d_u = struct.unpack(">HH", sec[15:19])
            e_scale, d_scale = _s16(e_u), _s16(d_u)
            nbits = sec[19]
        elif snum == 6 and slen >= 6 and sec[5] == 0:
            bitmap = sec[6:]
        elif snum == 7 and slen > 5:
            png_bytes = sec[5:]

    if nx <= 0 or ny <= 0 or tmpl5 != 41:
        return None
    slat = np.linspace(lat1, lat2, ny, dtype=np.float64)
    slon = ((np.linspace(lon1, lon2, nx, dtype=np.float64) + 180.0) % 360.0) - 180.0
    if nbits == 0:
        vals = np.full((ny, nx), ref_val / (10.0 ** d_scale), dtype=np.float32)
        return slat, slon, vals
    if not png_bytes:
        return None
    raw_int = _decode_png_bytes(png_bytes)
    scale = (2.0 ** e_scale) / (10.0 ** d_scale)
    offset = ref_val / (10.0 ** d_scale)
    unpacked = (offset + raw_int.astype(np.float64) * scale).astype(np.float32)
    if bitmap is not None:
        bits = np.unpackbits(np.frombuffer(bitmap, dtype=np.uint8))[: nx * ny].astype(bool)
        full = np.full(nx * ny, -9999.0, dtype=np.float32)
        full[bits] = unpacked.ravel()[: int(np.sum(bits))]
        vals = full.reshape(ny, nx)
    else:
        vals = unpacked.reshape(ny, nx)
    return slat, slon, vals


def _read_mrms_grib2_grid(gb_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Read MRMS GRIB2 via pure-Python Template 5.41 PNG unpacker first, falling back to cfgrib."""
    try:
        dec = _decode_grib2_png_template41(gb_path)
        if dec is not None:
            return dec
    except Exception:
        pass
    try:
        import cfgrib as _cfgrib
        ds_list = _cfgrib.open_datasets(str(gb_path), backend_kwargs={"indexpath": "", "errors": "ignore"})
        if not ds_list:
            return None
        ds = ds_list[0]
        da = ds[next(iter(ds.data_vars))]
        slat = np.asarray(da["latitude"].values, dtype=np.float64)
        slon = ((np.asarray(da["longitude"].values, dtype=np.float64) + 180.0) % 360.0) - 180.0
        vals = np.asarray(da.values, dtype=np.float32)
        while vals.ndim > 2:
            vals = vals[0]
        ds.close()
        return slat, slon, vals
    except Exception:
        return None


def fetch_mrms_goes_fused_radar(
    cycle_utc: datetime,
    bbox: tuple[float, float, float, float],
    dst_path: str | Path,
    raw_dir: Path,
    levels_km: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0),
    stride: int = 2,
    timeout: int = 15,
) -> dict[str, Any] | None:
    """Fetch public NOAA MRMS 3D reflectivity + NOAA GOES-19/16/18 Band-13 IR and write ECHO CF-1.10 fused_radar.nc.

    Strictly uses NOAA MRMS (AWS S3 noaa-mrms-pds + mrms.ncep.noaa.gov fallback) and NOAA GOES ABI C13.
    Completely non-fatal: returns None if unreachable or missing dependencies.
    """
    if requests is None or Dataset is None:
        return None

    cyc = cycle_utc.astimezone(timezone.utc)
    ymd = cyc.strftime("%Y%m%d")
    lat_min, lon_min, lat_max, lon_max = bbox
    ts_re = re.compile(r"_(\d{8})-(\d{6})\.grib2\.gz$")
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    def _find_mrms_level(prod_prefix: str) -> tuple[str | None, float]:
        # Primary: NOAA MRMS AWS S3
        keys = _s3_list_keys(MRMS_AWS_BASE, f"CONUS/{prod_prefix}/{ymd}/", timeout=timeout)
        best_url, best_dt = None, 1.0e9
        for k in keys:
            m = ts_re.search(k)
            if not m:
                continue
            dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            diff = abs((dt - cyc).total_seconds())
            if diff < best_dt and diff <= 900.0:
                best_dt = diff
                best_url = f"{MRMS_AWS_BASE}/{k}"
        if best_url is not None:
            return best_url, best_dt
        # Fallback: live NCEP MRMS HTTP directory (latest ~2 h)
        try:
            ncep_dir = f"https://mrms.ncep.noaa.gov/data/3DRefl/{prod_prefix}/"
            r = requests.get(ncep_dir, timeout=timeout)
            if r.status_code == 200:
                for fn in re.findall(r'href="([^"]+\.grib2\.gz)"', r.text):
                    m = ts_re.search(fn)
                    if not m:
                        continue
                    dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                    diff = abs((dt - cyc).total_seconds())
                    if diff < best_dt and diff <= 900.0:
                        best_dt = diff
                        best_url = f"{ncep_dir}{fn}"
        except Exception:
            pass
        return best_url, best_dt

    def _fetch_one_level(lev_km: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray] | None:
        prod = f"MergedReflectivityQC_{lev_km:05.2f}"
        url, _ = _find_mrms_level(prod)
        if url is None:
            return None
        gz_path = raw_dir / f"mrms_{lev_km:05.2f}_{cyc.strftime('%Y%m%d%H%M')}.grib2.gz"
        gb_path = gz_path.with_suffix("")
        try:
            if not (gb_path.exists() and gb_path.stat().st_size > 4096):
                with requests.get(url, stream=True, timeout=timeout) as r:
                    r.raise_for_status()
                    tmp = gz_path.with_suffix(".gz.part")
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1 << 19):
                            if chunk:
                                f.write(chunk)
                    tmp.replace(gz_path)
                with gzip.open(gz_path, "rb") as fin, open(gb_path, "wb") as fout:
                    fout.write(fin.read())
            grid_data = _read_mrms_grib2_grid(gb_path)
            if grid_data is None:
                return None
            slat, slon, vals = grid_data
            # Ensure ascending lat/lon and crop to bbox with stride decimation (~2 km)
            if slat[0] > slat[-1]:
                slat = slat[::-1]
                vals = vals[::-1, :]
            if slon[0] > slon[-1]:
                slon = slon[::-1]
                vals = vals[:, ::-1]
            j_idx = np.where((slat >= lat_min) & (slat <= lat_max))[0][:: max(1, stride)]
            i_idx = np.where((slon >= lon_min) & (slon <= lon_max))[0][:: max(1, stride)]
            if len(j_idx) < 2 or len(i_idx) < 2:
                return None
            sub = vals[np.ix_(j_idx, i_idx)]
            # Preserve exact MRMS coverage states:
            #   >= -10 dBZ  : precipitation echo
            #   -200..-10   : valid MRMS clear-air coverage (-99.0 dBZ, enables clear-air drying!)
            #   <= -900/NaN : outside MRMS coverage (-9999.0, never touched!)
            is_echo = np.isfinite(sub) & (sub >= -10.0) & (sub <= 85.0)
            is_clear = np.isfinite(sub) & (sub > -200.0) & (sub < -10.0)
            sub = np.where(is_echo, sub, np.where(is_clear, np.float32(-99.0), np.float32(-9999.0))).astype(np.float32)
            return lev_km * 1000.0, slat[j_idx].astype(np.float32), slon[i_idx].astype(np.float32), sub
        except Exception:
            return None

    fetched: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
    with ThreadPoolExecutor(max_workers=min(4, len(levels_km))) as ex:
        for res in ex.map(_fetch_one_level, levels_km):
            if res is not None:
                fetched.append(res)

    if not fetched:
        return None

    fetched.sort(key=lambda t: t[0])
    z_arr = np.asarray([t[0] for t in fetched], dtype=np.float32)
    lat_arr = fetched[0][1]
    lon_arr = fetched[0][2]
    ny, nx = len(lat_arr), len(lon_arr)
    refl_3d = np.full((len(z_arr), ny, nx), -9999.0, dtype=np.float32)
    for k, (_, la, lo, sub) in enumerate(fetched):
        if sub.shape == (ny, nx):
            refl_3d[k] = sub

    # Optional NOAA GOES-19/16/18 Band-13 IR cloud-top brightness temperature [K]
    goes_bt, goes_sat = _fetch_goes_ir_bt(cyc, bbox, lat_arr, lon_arr, raw_dir, timeout=timeout)
    # Where MRMS has no coverage (-9999) and GOES C13 detects deep cold convective cloud top (< 235 K),
    # gently seed upper-level anvil/cloud echo (12 dBZ) at highest level without polluting clear/warm sky.
    if goes_bt is not None and len(z_arr) > 0:
        deep_cloud = (goes_bt > 160.0) & (goes_bt < 235.0)
        no_mrms = np.all(refl_3d < -900.0, axis=0)
        refl_3d[-1] = np.where(deep_cloud & no_mrms, np.float32(12.0), refl_3d[-1])

    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(str(dst_path), "w", format="NETCDF4") as dst:
        dst.Conventions = "CF-1.10"
        dst.source_radar_analysis = f"NOAA_MRMS_3D+{goes_sat.upper()}" if goes_sat else "NOAA_MRMS_3D"
        dst.valid_time_utc = cyc.strftime("%Y-%m-%dT%H:%M:%SZ")
        dst.createDimension("z", len(z_arr))
        dst.createDimension("y", ny)
        dst.createDimension("x", nx)
        vz = dst.createVariable("z", "f4", ("z",))
        vz[:] = z_arr
        vz.units = "m"
        vlat = dst.createVariable("lat", "f4", ("y",))
        vlon = dst.createVariable("lon", "f4", ("x",))
        vlat[:] = lat_arr
        vlon[:] = lon_arr
        vr = dst.createVariable("reflectivity", "f4", ("z", "y", "x"), fill_value=-9999.0, zlib=True, complevel=2)
        vr[:] = refl_3d
        if goes_bt is not None:
            vg = dst.createVariable("goes_ir_bt", "f4", ("y", "x"), fill_value=-9999.0, zlib=True, complevel=2)
            vg[:] = goes_bt
            vg.units = "K"

    n_echo = int(np.sum(refl_3d >= 10.0))
    n_clear = int(np.sum((refl_3d > -150.0) & (refl_3d <= -50.0)))
    return {
        "path": str(dst_path),
        "shape": [int(len(z_arr)), int(ny), int(nx)],
        "echo_voxels_10dbz": n_echo,
        "clear_air_voxels": n_clear,
        "goes_satellite": goes_sat or "none",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch live NOAA MRMS 3D + GOES-19/16/18 IR into ECHO CF-1.10 fused_radar.nc")
    ap.add_argument("--cycle", required=True, help="UTC cycle timestamp, e.g. 2026-12-15T12:00:00Z")
    ap.add_argument("--bbox", default="20.0,-130.0,55.0,-60.0", help="lat_min,lon_min,lat_max,lon_max")
    ap.add_argument("--out", required=True, help="Output CF-1.10 fused_radar.nc path")
    ap.add_argument("--raw-dir", default="/tmp/echo_mrms_raw", help="Raw MRMS/GOES download cache dir")
    ap.add_argument("--levels", default="0.75,1.25,1.75,2.25,2.75,3.5,4.5,6.0", help="Comma-separated MRMS heights [km]")
    ap.add_argument("--stride", type=int, default=2, help="MRMS 0.01 deg decimation stride (2 = ~2.2 km)")
    args = ap.parse_args()

    cyc = datetime.fromisoformat(args.cycle.replace("Z", "+00:00")).astimezone(timezone.utc)
    bbox = tuple(float(x) for x in args.bbox.split(","))
    if len(bbox) != 4:
        raise ValueError("--bbox must have 4 comma-separated floats: lat_min,lon_min,lat_max,lon_max")
    levels = tuple(float(x) for x in args.levels.split(",") if x.strip())

    res = fetch_mrms_goes_fused_radar(
        cycle_utc=cyc, bbox=bbox, dst_path=args.out, raw_dir=Path(args.raw_dir),
        levels_km=levels, stride=args.stride,
    )
    if res is None:
        print("[ingest_fused_radar] Failed to fetch MRMS/GOES fused radar volume.", flush=True)
        return 1
    print(
        f"[ingest_fused_radar] Wrote {res['path']} shape={res['shape']} "
        f"echo>=10dBZ={res['echo_voxels_10dbz']:,} clear_air={res['clear_air_voxels']:,} "
        f"goes={res['goes_satellite']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
