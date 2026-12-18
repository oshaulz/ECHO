"""Unit tests for ECHO Gridded DA Python normalizer and CLI wiring.

Verifies:
  1. Mixed 1.5 km (y, x) wind + 750 m (y_hr, x_hr) high-resolution radar pooling
     (exact 2x2 linear-Z reflectivity pooling bounded [0, 75] dBZ, clear-air -99.0 dBZ
     preservation, -9999.0/NaN null exclusion, valid-mean zdr/rhohv/kdp pooling, and
     non-integer HR coordinate binning).
  2. Projected (y, x) meters + origin_lat/origin_lon tangent-plane CRS fallback and
     projected (y, x) km + CF lambert_conformal_conic grid_mapping fallback when
     explicit 2D lat/lon arrays are absent.
  3. 4D time latest-slice selection, MaskedArray _FillValue materialization,
     support_class sanitization to {0, 1, 2}, and -9999.0 null handling.
  4. Optional 2D analysis fields (zdr_col_depth, echo_top_msl, echo_top_agl,
     convective_gust, goes_ir_bt) passthrough & HR pooling (including >=10 km echo tops).
  5. prep/echo_prep.py --gridded-da CLI alias parsing.
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PREP_DIR = REPO_ROOT / "prep"
sys.path.insert(0, str(PREP_DIR))

from grid import LambertConformalProjection
import ingest_fused_radar
from ingest_fused_radar import (
    FILL_VALUE,
    normalize_fused_radar,
    pool_hr_reflectivity_linear_z,
    pool_hr_valid_stat,
)

try:
    from netCDF4 import Dataset as RealNetCDFDataset
except ImportError:
    RealNetCDFDataset = None


class _FakeNCVar:
    """Minimal netCDF4.Variable stand-in supporting MaskedArray _FillValue semantics."""

    def __init__(self, dtype: str, dims: tuple[str, ...], fill_value: float | None = None) -> None:
        self.dtype = np.dtype(dtype)
        self.dimensions = dims
        self._fill_value = fill_value
        self._data: np.ndarray | None = None

    @property
    def ndim(self) -> int:
        return len(self.dimensions)

    def __setitem__(self, key: Any, val: Any) -> None:
        arr = np.asarray(val, dtype=self.dtype)
        if key == slice(None) or self._data is None:
            self._data = arr.copy()
        else:
            self._data[key] = arr

    def __getitem__(self, key: Any) -> Any:
        assert self._data is not None
        out = self._data[key]
        if self._fill_value is not None and np.issubdtype(self.dtype, np.floating):
            mask = np.isclose(out, self._fill_value, atol=1e-3, equal_nan=False)
            if np.any(mask):
                return np.ma.masked_array(out, mask=mask, fill_value=self._fill_value)
        return out


class _FakeNCDataset:
    """In-memory netCDF4.Dataset stand-in used only when netCDF4 C-ext is absent."""

    _STORE: dict[str, _FakeNCDataset] = {}

    def __init__(self, path: str, mode: str = "r", format: str = "NETCDF4") -> None:
        self._path = str(path)
        self._mode = mode
        if mode == "w":
            self.dimensions: dict[str, int] = {}
            self.variables: dict[str, _FakeNCVar] = {}
            _FakeNCDataset._STORE[self._path] = self
        else:
            existing = _FakeNCDataset._STORE[self._path]
            self.__dict__.update(existing.__dict__)

    def createDimension(self, name: str, size: int) -> None:
        self.dimensions[name] = int(size)

    def createVariable(
        self,
        name: str,
        dtype: str,
        dims: tuple[str, ...] = (),
        fill_value: float | None = None,
        **kwargs: Any,
    ) -> _FakeNCVar:
        v = _FakeNCVar(dtype, dims, fill_value=fill_value)
        self.variables[name] = v
        return v

    def __enter__(self) -> _FakeNCDataset:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._mode == "w":
            _FakeNCDataset._STORE[self._path] = self


def _dataset_backend() -> Any:
    return RealNetCDFDataset if RealNetCDFDataset is not None else _FakeNCDataset


class TestGriddedDAIngest(unittest.TestCase):
    def test_hr_reflectivity_linear_z_2x2_pooling_and_bounds(self) -> None:
        # 2x2 blocks inside a (nz=1, ny_hr=4, nx_hr=4) -> (1, 2, 2) coarse grid:
        #   block (0,0): [20, 40, -9999, NaN] -> mean linear Z of (10^2, 10^4) = 5050 -> 37.032914 dBZ
        #   block (0,1): [82, 85, 80, 80]     -> capped at 75.0 dBZ
        #   block (1,0): [-99, -99, -9999, NaN] -> clear-air preserved as -99.0 dBZ
        #   block (1,1): [-9999, NaN, -9999, -9999] -> all-null -> -9999.0
        hr = np.array(
            [
                [
                    [20.0, 40.0, 82.0, 85.0],
                    [FILL_VALUE, np.nan, 80.0, 80.0],
                    [-99.0, -99.0, FILL_VALUE, np.nan],
                    [FILL_VALUE, np.nan, FILL_VALUE, FILL_VALUE],
                ]
            ],
            dtype=np.float32,
        )
        out = pool_hr_reflectivity_linear_z(hr, ny=2, nx=2)
        self.assertEqual(out.shape, (1, 2, 2))
        expected_00 = 10.0 * math.log10(0.5 * (10.0 ** 2.0 + 10.0 ** 4.0))
        self.assertAlmostEqual(float(out[0, 0, 0]), expected_00, places=3)
        self.assertAlmostEqual(float(out[0, 0, 1]), 75.0, places=4)
        self.assertAlmostEqual(float(out[0, 1, 0]), -99.0, places=4)
        self.assertAlmostEqual(float(out[0, 1, 1]), FILL_VALUE, places=4)

        # Low-echo clamping to 0.0 dBZ (e.g., -10 dBZ echo -> >= 0.0 dBZ bound)
        hr_low = np.full((1, 2, 2), -10.0, dtype=np.float32)
        out_low = pool_hr_reflectivity_linear_z(hr_low, ny=1, nx=1)
        self.assertAlmostEqual(float(out_low[0, 0, 0]), 0.0, places=4)

    def test_hr_non_integer_binning_and_dualpol_valid_mean(self) -> None:
        # 5x5 HR grid -> 3x3 coarse grid using coordinate binning
        y_hr = np.linspace(-3000.0, 3000.0, 5)
        x_hr = np.linspace(-3000.0, 3000.0, 5)
        y_dst = np.array([-3000.0, 0.0, 3000.0])
        x_dst = np.array([-3000.0, 0.0, 3000.0])

        zdr_hr = np.full((1, 5, 5), 1.5, dtype=np.float32)
        zdr_hr[0, 0, 0] = FILL_VALUE
        zdr_hr[0, 2, 2] = 3.5
        zdr_hr[0, 2, 3] = np.nan
        pooled = pool_hr_valid_stat(
            zdr_hr, ny=3, nx=3, mode="mean", y_hr=y_hr, x_hr=x_hr, y_dst=y_dst, x_dst=x_dst
        )
        self.assertEqual(pooled.shape, (1, 3, 3))
        self.assertTrue(np.all(np.isfinite(pooled)))
        self.assertGreater(float(pooled[0, 1, 1]), 1.5)

        # Max pooling for 2D HR deep-convective echo_top_msl (11.2 km & 12.8 km MUST NOT be masked!)
        etop_hr = np.full((4, 4), FILL_VALUE, dtype=np.float32)
        etop_hr[0, 1] = 11200.0
        etop_hr[1, 0] = 12800.0
        etop_out = pool_hr_valid_stat(etop_hr, ny=2, nx=2, mode="max")
        self.assertAlmostEqual(float(etop_out[0, 0]), 12800.0, places=2)
        self.assertAlmostEqual(float(etop_out[1, 1]), FILL_VALUE, places=2)

    def test_normalize_mixed_res_origin_fallback_4d_and_optional_2d(self) -> None:
        ds_cls = _dataset_backend()
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(ingest_fused_radar, "Dataset", ds_cls):
            src_nc = Path(tmpdir) / "raw_mixed_origin.nc"
            dst_nc = Path(tmpdir) / "norm_mixed_origin.nc"

            nt, nz, ny, nx = 2, 3, 4, 4
            ny_hr, nx_hr = 8, 8
            origin_lat, origin_lon = 43.5, -80.5
            x_m = np.linspace(-2250.0, 2250.0, nx, dtype=np.float32)  # 1.5 km spacing
            y_m = np.linspace(-2250.0, 2250.0, ny, dtype=np.float32)
            x_hr = np.linspace(-2625.0, 2625.0, nx_hr, dtype=np.float32)  # 750 m spacing
            y_hr = np.linspace(-2625.0, 2625.0, ny_hr, dtype=np.float32)

            with ds_cls(str(src_nc), "w", format="NETCDF4") as ds:
                ds.origin_lat = origin_lat
                ds.origin_lon = origin_lon
                ds.valid_time_utc = "2026-07-04T18:00:00Z"

                ds.createDimension("time", nt)
                ds.createDimension("z", nz)
                ds.createDimension("y", ny)
                ds.createDimension("x", nx)
                ds.createDimension("y_hr", ny_hr)
                ds.createDimension("x_hr", nx_hr)

                vz = ds.createVariable("z", "f4", ("z",))
                vz.units = "m"
                vz[:] = np.array([1000.0, 3000.0, 6000.0], dtype=np.float32)

                vy = ds.createVariable("y", "f4", ("y",))
                vy.units = "m"
                vy[:] = y_m
                vx = ds.createVariable("x", "f4", ("x",))
                vx.units = "m"
                vx[:] = x_m

                vyh = ds.createVariable("y_hr", "f4", ("y_hr",))
                vyh.units = "m"
                vyh[:] = y_hr
                vxh = ds.createVariable("x_hr", "f4", ("x_hr",))
                vxh.units = "m"
                vxh[:] = x_hr

                # 4D winds (t=0 poisoned, t=1 valid with masked cell)
                vu = ds.createVariable("u", "f4", ("time", "z", "y", "x"), fill_value=FILL_VALUE)
                vv = ds.createVariable("v", "f4", ("time", "z", "y", "x"), fill_value=FILL_VALUE)
                vw = ds.createVariable("w", "f4", ("time", "z", "y", "x"), fill_value=FILL_VALUE)
                vsup = ds.createVariable("support_class", "f4", ("time", "z", "y", "x"), fill_value=FILL_VALUE)

                u_arr = np.full((nt, nz, ny, nx), 12.0, dtype=np.float32)
                u_arr[0] = -88.0
                u_arr[1, 0, 0, 0] = FILL_VALUE
                v_arr = np.full((nt, nz, ny, nx), -4.0, dtype=np.float32)
                w_arr = np.full((nt, nz, ny, nx), 3.0, dtype=np.float32)
                sup_arr = np.full((nt, nz, ny, nx), 2.0, dtype=np.float32)
                sup_arr[1, 0, 0, 0] = FILL_VALUE  # Masked fill -> must sanitize to 0.0
                sup_arr[1, 0, 0, 1] = 5.0         # Out-of-range -> must clamp to 2.0
                vu[:] = u_arr
                vv[:] = v_arr
                vw[:] = w_arr
                vsup[:] = sup_arr

                # HR 750 m reflectivity + dual-pol (4D)
                vdbz = ds.createVariable("reflectivity", "f4", ("time", "z", "y_hr", "x_hr"), fill_value=FILL_VALUE)
                vzdr = ds.createVariable("zdr", "f4", ("time", "z", "y_hr", "x_hr"), fill_value=FILL_VALUE)
                vrho = ds.createVariable("rhohv", "f4", ("time", "z", "y_hr", "x_hr"), fill_value=FILL_VALUE)
                vkdp = ds.createVariable("kdp", "f4", ("time", "z", "y_hr", "x_hr"), fill_value=FILL_VALUE)

                dbz_hr = np.full((nt, nz, ny_hr, nx_hr), 30.0, dtype=np.float32)
                dbz_hr[0] = 65.0  # Older time slice -> ignored
                dbz_hr[1, 1, 0:2, 0:2] = np.array([[20.0, 40.0], [FILL_VALUE, np.nan]], dtype=np.float32)
                dbz_hr[1, 1, 0:2, 2:4] = 84.0  # Must cap at 75.0 dBZ
                vdbz[:] = dbz_hr

                zdr_hr = np.full((nt, nz, ny_hr, nx_hr), 1.0, dtype=np.float32)
                zdr_hr[1, 1, 0:2, 0:2] = np.array([[2.0, 4.0], [FILL_VALUE, np.nan]], dtype=np.float32)
                vzdr[:] = zdr_hr
                vrho[:] = np.full((nt, nz, ny_hr, nx_hr), 0.98, dtype=np.float32)
                vkdp[:] = np.full((nt, nz, ny_hr, nx_hr), 1.25, dtype=np.float32)

                # Optional 2D fields (mix of native (y,x), HR (y_hr,x_hr), and 3D time-series)
                vzcol = ds.createVariable("zdr_col_depth", "f4", ("time", "y_hr", "x_hr"), fill_value=FILL_VALUE)
                zcol_arr = np.full((nt, ny_hr, nx_hr), 400.0, dtype=np.float32)
                zcol_arr[0] = 999.0
                zcol_arr[1, 0, 1] = 1650.0
                vzcol[:] = zcol_arr

                vetm = ds.createVariable("echo_top_msl", "f4", ("y", "x"), fill_value=FILL_VALUE)
                vetm[:] = np.full((ny, nx), 13500.0, dtype=np.float32)
                veta = ds.createVariable("echo_top_agl", "f4", ("y", "x"), fill_value=FILL_VALUE)
                veta[:] = np.full((ny, nx), 13100.0, dtype=np.float32)
                vgst = ds.createVariable("convective_gust", "f4", ("y", "x"), fill_value=FILL_VALUE)
                vgst[:] = np.full((ny, nx), 27.5, dtype=np.float32)
                vir = ds.createVariable("goes_ir_bt", "f4", ("y_hr", "x_hr"), fill_value=FILL_VALUE)
                ir_arr = np.full((ny_hr, nx_hr), 220.0, dtype=np.float32)
                ir_arr[0:2, 0:2] = np.array([[210.0, 230.0], [FILL_VALUE, 220.0]], dtype=np.float32)
                vir[:] = ir_arr

            summary = normalize_fused_radar(src_nc, dst_nc)
            for key in (
                "u", "v", "w", "support_class", "reflectivity", "zdr", "rhohv", "kdp",
                "zdr_col_depth", "echo_top_msl", "echo_top_agl", "convective_gust", "goes_ir_bt",
            ):
                self.assertIn(key, summary)

            def _materialize(var: Any) -> np.ndarray:
                raw = var[:]
                return np.asarray(raw.filled(FILL_VALUE) if np.ma.isMaskedArray(raw) else raw, dtype=np.float32)

            with ds_cls(str(dst_nc), "r") as out:
                # Derived 2D lat/lon from projected (y, x) + origin_lat/origin_lon
                lat = _materialize(out.variables["lat"])
                lon = _materialize(out.variables["lon"])
                self.assertEqual(lat.shape, (ny, nx))
                self.assertEqual(lon.shape, (ny, nx))
                self.assertAlmostEqual(float(lat.mean()), origin_lat, places=3)
                self.assertAlmostEqual(float(lon.mean()), origin_lon, places=3)

                # Latest 4D slice used + masked fill values materialized cleanly
                u_out = _materialize(out.variables["u"])
                sup_out = _materialize(out.variables["support_class"])
                self.assertAlmostEqual(float(u_out[1, 1, 1]), 12.0, places=3)
                self.assertAlmostEqual(float(u_out[0, 0, 0]), FILL_VALUE, places=3)
                self.assertAlmostEqual(float(sup_out[0, 0, 0]), 0.0, places=3)
                self.assertAlmostEqual(float(sup_out[0, 0, 1]), 2.0, places=3)

                # Exact linear-Z reflectivity & valid-mean dual-pol pooling
                dbz_out = _materialize(out.variables["reflectivity"])
                zdr_out = _materialize(out.variables["zdr"])
                exp_dbz = 10.0 * math.log10(0.5 * (10.0 ** 2.0 + 10.0 ** 4.0))
                self.assertAlmostEqual(float(dbz_out[1, 0, 0]), exp_dbz, places=3)
                self.assertAlmostEqual(float(dbz_out[1, 0, 1]), 75.0, places=3)
                self.assertAlmostEqual(float(zdr_out[1, 0, 0]), 3.0, places=3)

                # Optional 2D fields (including >9000 m echo tops!)
                zcol_out = _materialize(out.variables["zdr_col_depth"])
                etm_out = _materialize(out.variables["echo_top_msl"])
                eta_out = _materialize(out.variables["echo_top_agl"])
                ir_out = _materialize(out.variables["goes_ir_bt"])
                gust_out = _materialize(out.variables["convective_gust"])
                self.assertAlmostEqual(float(zcol_out[0, 0]), 1650.0, places=2)
                self.assertAlmostEqual(float(zcol_out[1, 1]), 400.0, places=2)
                self.assertAlmostEqual(float(etm_out[0, 0]), 13500.0, places=2)
                self.assertAlmostEqual(float(eta_out[0, 0]), 13100.0, places=2)
                self.assertAlmostEqual(float(ir_out[0, 0]), 220.0, places=2)
                self.assertAlmostEqual(float(gust_out[0, 0]), 27.5, places=2)

    def test_normalize_cf_lcc_grid_mapping_km_fallback(self) -> None:
        ds_cls = _dataset_backend()
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(ingest_fused_radar, "Dataset", ds_cls):
            src_nc = Path(tmpdir) / "raw_cf_lcc.nc"
            dst_nc = Path(tmpdir) / "norm_cf_lcc.nc"

            nz, ny, nx = 2, 4, 4
            ref_lat, ref_lon, tl1, tl2 = 44.0, -82.0, 38.0, 48.0
            x_km = np.array([-30.0, -10.0, 10.0, 30.0], dtype=np.float32)
            y_km = np.array([-30.0, -10.0, 10.0, 30.0], dtype=np.float32)

            with ds_cls(str(src_nc), "w", format="NETCDF4") as ds:
                ds.createDimension("z", nz)
                ds.createDimension("y", ny)
                ds.createDimension("x", nx)

                vz = ds.createVariable("z", "f4", ("z",))
                vz.units = "km"
                vz[:] = np.array([1.0, 3.0], dtype=np.float32)
                vy = ds.createVariable("y", "f4", ("y",))
                vy.units = "km"
                vy[:] = y_km
                vx = ds.createVariable("x", "f4", ("x",))
                vx.units = "km"
                vx[:] = x_km

                gm = ds.createVariable("crs", "i4")
                gm.grid_mapping_name = "lambert_conformal_conic"
                gm.latitude_of_projection_origin = ref_lat
                gm.longitude_of_central_meridian = ref_lon
                gm.standard_parallel = np.array([tl1, tl2], dtype=np.float64)
                gm.false_easting = 0.0
                gm.false_northing = 0.0

                vu = ds.createVariable("u", "f4", ("z", "y", "x"), fill_value=FILL_VALUE)
                vu[:] = np.full((nz, ny, nx), 8.0, dtype=np.float32)

            normalize_fused_radar(src_nc, dst_nc)
            proj = LambertConformalProjection(ref_lat, ref_lon, tl1, tl2)
            xx, yy = np.meshgrid(x_km.astype(np.float64) * 1000.0, y_km.astype(np.float64) * 1000.0)
            exp_lat, exp_lon = proj.xy_to_latlon(xx, yy)

            with ds_cls(str(dst_nc), "r") as out:
                z_out = np.asarray(out.variables["z"][:])
                lat_out = np.asarray(out.variables["lat"][:])
                lon_out = np.asarray(out.variables["lon"][:])
                self.assertAlmostEqual(float(z_out[0]), 1000.0, places=2)
                self.assertAlmostEqual(float(z_out[1]), 3000.0, places=2)
                self.assertLess(float(np.max(np.abs(lat_out - exp_lat))), 1.0e-4)
                self.assertLess(float(np.max(np.abs(lon_out - exp_lon))), 1.0e-4)

    def test_echo_prep_gridded_da_cli_flag(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(PREP_DIR / "echo_prep.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--gridded-da", proc.stdout)
        self.assertIn("--fused-radar", proc.stdout)
        self.assertIn("southern_plains_2km", proc.stdout)

    def test_southern_plains_2km_preset_and_off_synoptic_gdps_offset(self) -> None:
        from datetime import datetime, timezone
        from echo_prep import resolve_driver_cycle_offset
        from grid import PRESETS, build_grid_coords

        self.assertIn("southern_plains_2km", PRESETS)
        p = PRESETS["southern_plains_2km"]
        self.assertEqual((p.nx, p.ny, p.nz), (640, 512, 60))
        self.assertAlmostEqual(p.dx, 2000.0, places=3)
        self.assertAlmostEqual(p.dy, 2000.0, places=3)
        self.assertAlmostEqual(p.z_top, 32000.0, places=3)
        self.assertAlmostEqual(p.dz_stretch, 1.8, places=3)
        self.assertAlmostEqual(p.ref_lat, 35.5, places=3)
        self.assertAlmostEqual(p.ref_lon, -95.0, places=3)
        self.assertAlmostEqual(p.truelat1, 30.0, places=3)
        self.assertAlmostEqual(p.truelat2, 42.0, places=3)

        coords = build_grid_coords(p)
        lat_min, lon_min, lat_max, lon_max = coords["bbox"].tolist()
        self.assertTrue(29.0 < lat_min < 32.0 and 39.0 < lat_max < 42.0)
        self.assertTrue(-104.0 < lon_min < -101.0 and -89.0 < lon_max < -86.0)

        # Off-synoptic 21Z GDPS -> parent 12Z + 9h
        c21 = datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc)
        drv_c, off_h = resolve_driver_cycle_offset("gdps", c21)
        self.assertEqual(drv_c, datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc))
        self.assertEqual(off_h, 9)

        # Off-synoptic 03Z GEPS -> parent 00Z + 3h
        c03 = datetime(2026, 12, 5, 3, 0, tzinfo=timezone.utc)
        drv_c3, off_h3 = resolve_driver_cycle_offset("geps", c03)
        self.assertEqual(drv_c3, datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(off_h3, 3)

        # Synoptic 12Z GDPS -> offset 0
        c12 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
        self.assertEqual(resolve_driver_cycle_offset("gdps", c12), (c12, 0))

        # Non-3h GDPS hour (14Z) -> raises ValueError
        c14 = datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc)
        with self.assertRaises(ValueError):
            resolve_driver_cycle_offset("gdps", c14)

        # Other drivers (gfs, rdps) remain untouched (offset 0)
        c18 = datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc)
        self.assertEqual(resolve_driver_cycle_offset("gfs", c18), (c18, 0))
        self.assertEqual(resolve_driver_cycle_offset("rdps", c18), (c18, 0))

    def test_subhourly_gdps_bracket_verify_spread_and_nmep_scorer(self) -> None:
        from datetime import datetime, timezone
        from compare_mrms_hrrr import compute_nmep_metrics
        from echo_prep import resolve_driver_subhourly_bracket
        from verify import SPREAD_VAR_MAP

        # Sub-hourly GDPS rapid-refresh cycles (20:30Z -> 12Z f006..f009 alpha=2.5/3, 20:45Z -> alpha=2.75/3)
        b30 = resolve_driver_subhourly_bracket("gdps", datetime(2026, 12, 5, 20, 30, tzinfo=timezone.utc))
        self.assertIsNotNone(b30)
        assert b30 is not None
        self.assertEqual(b30[0], datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc))
        self.assertEqual((b30[1], b30[2]), (6, 9))
        self.assertAlmostEqual(b30[3], 2.5 / 3.0, places=5)

        b45 = resolve_driver_subhourly_bracket("gdps", datetime(2026, 12, 5, 20, 45, tzinfo=timezone.utc))
        self.assertIsNotNone(b45)
        assert b45 is not None
        self.assertEqual((b45[1], b45[2]), (6, 9))
        self.assertAlmostEqual(b45[3], 2.75 / 3.0, places=5)

        # Whole-hour 21:00Z returns None (handled by resolve_driver_cycle_offset)
        self.assertIsNone(resolve_driver_subhourly_bracket("gdps", datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc)))

        # verify.py SPREAD_VAR_MAP fallback mapping
        for key, expected in (
            ("t2m", "t2m_spread"),
            ("q2m", "q2m_spread"),
            ("u10m", "u10m_spread"),
            ("v10m", "v10m_spread"),
        ):
            self.assertEqual(SPREAD_VAR_MAP.get(key), expected)

        # compare_mrms_hrrr.py 40 km circular-disk NMEP ROC-AUC & BSS scorer
        ny, nx = 40, 40
        obs = np.full((ny, nx), -30.0, dtype=np.float32)
        obs[18:22, 18:22] = 48.0
        yy, xx = np.mgrid[0:ny, 0:nx]
        dist = np.hypot(yy - 20.0, xx - 20.0)
        prob_good = np.clip(np.exp(-(dist / 10.0) ** 2), 0.0, 1.0).astype(np.float32)
        vm = np.ones((ny, nx), dtype=bool)
        m_good = compute_nmep_metrics(prob_good, obs, vm, dx_km=4.0, threshold=40.0, radius_km=40.0)
        self.assertGreater(m_good["roc_auc"], 0.95)
        self.assertGreater(m_good["bss"], 0.50)

    def test_echo_prep_snow_free_tskin_preservation(self) -> None:
        # Verify prep/echo_prep.py blends t_skin toward snow-top ONLY via snow fraction f_sn,
        # never clobbering radiative t_skin with t_soil[0] on snow-free land.
        src = (PREP_DIR / "echo_prep.py").read_text(encoding="utf-8")
        self.assertIn("(1.0 - f_sn) * t_skin_init + f_sn * t_sn_top", src)
        self.assertNotIn('fields["t_skin"] = np.where(water, sst_use, t_soil_adj[0])', src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
