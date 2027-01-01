#!/usr/bin/env python3
"""Offline unit tests for 15-minute MRMS-only LH-IAU waypoints across ingest, boost prep, and DA report."""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "prep"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import colab_da_report as da_report  # noqa: E402
import colab_v53_prep_boost as prep_boost  # noqa: E402
import ingest_fused_radar  # noqa: E402


class _FakeNCVar:
    def __init__(self, shape: tuple[int, ...], dtype: str):
        self.shape = shape
        self.dtype = dtype
        self.data: np.ndarray | None = None
        self.units: str = ""

    def __setitem__(self, key, value) -> None:
        self.data = np.asarray(value).copy()

    def __getitem__(self, key):
        return self.data[key] if self.data is not None else None


class _FakeNC4Dataset:
    """Minimal in-memory NetCDF-4 writer recording written dimensions, attrs, and arrays."""

    written: dict[str, "_FakeNC4Dataset"] = {}

    def __init__(self, path: str, mode: str = "w", format: str = "NETCDF4"):
        self.path = str(path)
        self.mode = mode
        self.format = format
        self.dims: dict[str, int] = {}
        self.variables: dict[str, _FakeNCVar] = {}
        self.Conventions = ""
        self.source_radar_analysis = ""
        self.valid_time_utc = ""

    def createDimension(self, name: str, size: int) -> None:
        self.dims[name] = int(size)

    def createVariable(self, name: str, dtype: str, dims: tuple[str, ...], **kwargs) -> _FakeNCVar:
        shape = tuple(self.dims[d] for d in dims)
        v = _FakeNCVar(shape, dtype)
        self.variables[name] = v
        return v

    def __enter__(self) -> "_FakeNC4Dataset":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        Path(self.path).write_bytes(b"FAKE_NC4_CONTENT")
        self.written[self.path] = self
        return None


class _FakeStreamResp:
    def __init__(self, payload: bytes, status_code: int = 200, text: str = ""):
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 65536):
        yield self._payload

    def __enter__(self) -> "_FakeStreamResp":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class TestMrms15LhIau(unittest.TestCase):
    def test_make_boost_leg_entry_waypoints_and_fallbacks(self) -> None:
        """Verify 5-waypoint, missing-:30, all-subhourly-missing, and missing-endpoint manifest entries."""
        p0 = "/run/radar/mrms_0200z.nc"
        p15 = "/run/radar/mrms_0215z.nc"
        p30 = "/run/radar/mrms_0230z.nc"
        p45 = "/run/radar/mrms_0245z.nc"
        p60 = "/run/radar/mrms_0300z.nc"

        # 1) Full 5-waypoint moving-storm leg (0, 15, 30, 45, 60 min)
        wps_5 = [
            {"time_min": 0, "path": p0},
            {"time_min": 15, "path": p15},
            {"time_min": 30, "path": p30},
            {"time_min": 45, "path": p45},
            {"time_min": 60, "path": p60},
        ]
        leg5 = prep_boost.make_boost_leg_entry(3, "/run/obs/obs_hr_0300z.csv", p60, p0, 60.0, wps_5)
        self.assertEqual(leg5["lh_iau_radar"], p0)
        self.assertEqual(leg5["lh_iau_radar_end"], p60)
        self.assertEqual(leg5["lh_iau_minutes"], 60.0)
        self.assertEqual(leg5["fused_radar"], "")
        self.assertIn("lh_iau_radar_waypoints", leg5)
        self.assertEqual([w["time_min"] for w in leg5["lh_iau_radar_waypoints"]], [0.0, 15.0, 30.0, 45.0, 60.0])
        self.assertEqual([w["path"] for w in leg5["lh_iau_radar_waypoints"]], [p0, p15, p30, p45, p60])

        # 2) Missing :30 slot preserves exact time_min offsets [0, 15, 45, 60]
        wps_no30 = [
            {"time_min": 0, "path": p0},
            {"time_min": 15, "path": p15},
            {"time_min": 45, "path": p45},
            {"time_min": 60, "path": p60},
        ]
        leg4 = prep_boost.make_boost_leg_entry(3, "/run/obs/obs_hr_0300z.csv", p60, p0, 60.0, wps_no30)
        self.assertEqual([w["time_min"] for w in leg4["lh_iau_radar_waypoints"]], [0.0, 15.0, 45.0, 60.0])
        self.assertEqual(leg4["lh_iau_radar"], p0)
        self.assertEqual(leg4["lh_iau_radar_end"], p60)

        # 3) All sub-hourly slots missing (only [0, 60] or None) omits lh_iau_radar_waypoints, keeps 2-file fallback
        for fallback_wps in (None, [], [{"time_min": 0, "path": p0}, {"time_min": 60, "path": p60}]):
            leg2 = prep_boost.make_boost_leg_entry(3, "/run/obs/obs_hr_0300z.csv", p60, p0, 60.0, fallback_wps)
            self.assertNotIn("lh_iau_radar_waypoints", leg2)
            self.assertEqual(leg2["lh_iau_radar"], p0)
            self.assertEqual(leg2["lh_iau_radar_end"], p60)
            self.assertEqual(leg2["lh_iau_minutes"], 60.0)

        # 4) Missing hourly endpoint disables LH-IAU completely (lh_iau_minutes == 0.0, no waypoints)
        for bad_prev, bad_end in (("", p60), (p0, "")):
            leg_miss = prep_boost.make_boost_leg_entry(3, "/run/obs/obs_hr_0300z.csv", bad_end, bad_prev, 60.0, wps_5)
            self.assertEqual(leg_miss["lh_iau_minutes"], 0.0)
            self.assertEqual(leg_miss["lh_iau_radar"], "")
            self.assertEqual(leg_miss["lh_iau_radar_end"], "")
            self.assertNotIn("lh_iau_radar_waypoints", leg_miss)

        # 5) Leg 0 static init anchor never emits waypoints
        leg0 = prep_boost.make_boost_leg_entry(0, "/run/obs/obs_hr_0000z.csv", p0, "", 60.0, wps_5)
        self.assertEqual(leg0["duration_min"], 0.0)
        self.assertEqual(leg0["lh_iau_minutes"], 0.0)
        self.assertNotIn("lh_iau_radar_waypoints", leg0)

    def test_cli_flags_leg_selection_and_subhourly_waypoint_fetcher(self) -> None:
        """Verify CLI defaults, final/all/off leg selection, 50 KB cache gate, and non-fatal slot omission."""
        ap = prep_boost.build_arg_parser()
        args_def = ap.parse_args(["--cycle", "2026-12-28T00:00:00Z", "--out-dir", "/tmp/out"])
        self.assertEqual(args_def.lh_iau_subhourly_mode, "final")
        self.assertEqual(args_def.lh_iau_subhourly_step_min, 15)

        args_all = ap.parse_args([
            "--cycle", "2026-12-28T00:00:00Z", "--out-dir", "/tmp/out",
            "--lh-iau-subhourly-mode", "all", "--lh-iau-subhourly-step-min", "20",
        ])
        self.assertEqual(args_all.lh_iau_subhourly_mode, "all")
        self.assertEqual(args_all.lh_iau_subhourly_step_min, 20)

        args_off = ap.parse_args([
            "--cycle", "2026-12-28T00:00:00Z", "--out-dir", "/tmp/out",
            "--lh-iau-subhourly-mode", "off",
        ])
        self.assertEqual(args_off.lh_iau_subhourly_mode, "off")

        # Leg selection matrix for 3-hour boost (legs h = 0, 1, 2, 3)
        self.assertEqual(
            [prep_boost.is_subhourly_lh_iau_leg(h, 3, "final", 15) for h in range(4)],
            [False, False, False, True],
        )
        self.assertEqual(
            [prep_boost.is_subhourly_lh_iau_leg(h, 3, "all", 15) for h in range(4)],
            [False, True, True, True],
        )
        self.assertEqual(
            [prep_boost.is_subhourly_lh_iau_leg(h, 3, "off", 15) for h in range(4)],
            [False, False, False, False],
        )
        self.assertFalse(prep_boost.is_subhourly_lh_iau_leg(3, 3, "final", 60))
        self.assertFalse(prep_boost.is_subhourly_lh_iau_leg(3, 3, "final", 0))

        # Mocked fetch_subhourly_lh_iau_waypoints:
        #   - :15 is pre-cached at 65,000 B (> 50_000 B, < 200_000 B) -> reused without calling fetch_fn
        #   - :30 raises RuntimeError -> cleanly omitted without crashing
        #   - :45 fetched via fetch_fn(include_goes=False, max_time_diff_s=360.0) -> written > 50_000 B
        with tempfile.TemporaryDirectory() as td:
            rad_dir = Path(td) / "radar"
            raw_dir = Path(td) / "raw"
            rad_dir.mkdir()
            raw_dir.mkdir()
            prev_nc = rad_dir / "mrms_0200z.nc"
            end_nc = rad_dir / "mrms_0300z.nc"
            cached_15 = rad_dir / "mrms_0215z.nc"
            prev_nc.write_bytes(b"0" * 250_000)
            end_nc.write_bytes(b"0" * 250_000)
            cached_15.write_bytes(b"C" * 65_000)

            calls: list[dict] = []

            def _fake_fetch(
                cyc_utc, bbox, dst_path, raw_rad, *,
                levels_km, stride, timeout, include_goes, max_time_diff_s,
            ):
                calls.append({
                    "cyc_utc": cyc_utc,
                    "dst_path": Path(dst_path),
                    "include_goes": include_goes,
                    "max_time_diff_s": max_time_diff_s,
                })
                if cyc_utc.minute == 30:
                    raise RuntimeError("Simulated S3 timeout at :30")
                Path(dst_path).write_bytes(b"F" * 72_000)
                return {"path": str(dst_path), "goes_satellite": "none"}

            t_start = datetime(2026, 12, 28, 2, 0, tzinfo=timezone.utc)
            wps = prep_boost.fetch_subhourly_lh_iau_waypoints(
                "leg3_0300z",
                t_start,
                str(prev_nc),
                str(end_nc),
                (24.0, -130.0, 54.0, -65.0),
                rad_dir,
                raw_dir,
                levels_km=(1.0, 3.0),
                stride=2,
                step_min=15,
                fetch_fn=_fake_fetch,
            )
            self.assertIsNotNone(wps)
            assert wps is not None
            self.assertEqual([w["time_min"] for w in wps], [0.0, 15.0, 45.0, 60.0])
            self.assertEqual(wps[1]["path"], str(cached_15))
            self.assertEqual(wps[2]["path"], str(rad_dir / "mrms_0245z.nc"))
            # :15 was reused from cache, so fetch_fn was only called for :30 and :45
            self.assertEqual([c["cyc_utc"].minute for c in calls], [30, 45])
            self.assertTrue(all(c["include_goes"] is False for c in calls))
            self.assertTrue(all(c["max_time_diff_s"] == 360.0 for c in calls))

            # If all sub-hourly fetches fail (no cached slots), return None for clean 2-file fallback
            cached_15.unlink()
            (rad_dir / "mrms_0245z.nc").unlink()
            wps_none = prep_boost.fetch_subhourly_lh_iau_waypoints(
                "leg3_0300z",
                t_start,
                str(prev_nc),
                str(end_nc),
                (24.0, -130.0, 54.0, -65.0),
                rad_dir,
                raw_dir,
                levels_km=(1.0, 3.0),
                stride=2,
                step_min=15,
                fetch_fn=lambda *a, **kw: None,
            )
            self.assertIsNone(wps_none)

    def test_fetch_mrms_goes_fused_radar_no_goes_native_crop_and_stale_key_rejection(self) -> None:
        """Verify include_goes=False skips GOES & bbox padding, and max_time_diff_s=360.0 rejects stale keys."""
        cyc_15 = datetime(2026, 12, 28, 2, 15, tzinfo=timezone.utc)
        # Wide model bbox exceeding native MRMS grid so padding vs no-padding is clearly distinguishable
        wide_bbox = (20.0, -140.0, 58.0, -60.0)
        mrms_lat = np.linspace(30.0, 40.0, 11, dtype=np.float64)
        mrms_lon = np.linspace(-105.0, -95.0, 11, dtype=np.float64)
        mrms_vals = np.full((11, 11), -99.0, dtype=np.float32)
        mrms_vals[4:7, 4:7] = 42.5
        fake_gz = gzip.compress(b"G" * 8192)

        fake_requests = mock.MagicMock()
        fake_requests.get.side_effect = lambda url, **kw: _FakeStreamResp(
            fake_gz, status_code=200, text=""
        )

        # (1) include_goes=False with fresh :14:35 key (dt=25 s <= 360 s):
        #     zero GOES call, native MRMS shape (no bbox padding), no goes_ir_bt variable
        fresh_keys = [
            "CONUS/MergedReflectivityQC_01.00/20261228/MRMS_MergedReflectivityQC_01.00_20261228-021435.grib2.gz",
        ]
        _FakeNC4Dataset.written.clear()
        with tempfile.TemporaryDirectory() as td:
            dst_no_goes = Path(td) / "mrms_0215z.nc"
            raw_dir = Path(td) / "raw"
            with mock.patch.object(ingest_fused_radar, "requests", fake_requests), \
                 mock.patch.object(ingest_fused_radar, "Dataset", _FakeNC4Dataset), \
                 mock.patch.object(ingest_fused_radar, "_s3_list_keys", return_value=fresh_keys), \
                 mock.patch.object(ingest_fused_radar, "_read_mrms_grib2_grid", return_value=(mrms_lat, mrms_lon, mrms_vals)), \
                 mock.patch.object(ingest_fused_radar, "_fetch_goes_ir_bt") as m_goes:
                res = ingest_fused_radar.fetch_mrms_goes_fused_radar(
                    cyc_15,
                    wide_bbox,
                    dst_no_goes,
                    raw_dir,
                    levels_km=(1.0,),
                    stride=1,
                    include_goes=False,
                    max_time_diff_s=360.0,
                )
            m_goes.assert_not_called()
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res["goes_satellite"], "none")
            self.assertEqual(res["shape"], [1, 11, 11])
            ds_out = _FakeNC4Dataset.written[str(dst_no_goes)]
            self.assertEqual(ds_out.source_radar_analysis, "NOAA_MRMS_3D")
            self.assertNotIn("goes_ir_bt", ds_out.variables)
            np.testing.assert_allclose(ds_out.variables["lat"].data, mrms_lat.astype(np.float32))
            np.testing.assert_allclose(ds_out.variables["lon"].data, mrms_lon.astype(np.float32))
            self.assertEqual(res["echo_voxels_10dbz"], 9)

        # (2) include_goes=True calls GOES and pads grid to full model bbox
        _FakeNC4Dataset.written.clear()
        with tempfile.TemporaryDirectory() as td:
            dst_with_goes = Path(td) / "mrms_0215z_goes.nc"
            raw_dir = Path(td) / "raw"
            with mock.patch.object(ingest_fused_radar, "requests", fake_requests), \
                 mock.patch.object(ingest_fused_radar, "Dataset", _FakeNC4Dataset), \
                 mock.patch.object(ingest_fused_radar, "_s3_list_keys", return_value=fresh_keys), \
                 mock.patch.object(ingest_fused_radar, "_read_mrms_grib2_grid", return_value=(mrms_lat, mrms_lon, mrms_vals)), \
                 mock.patch.object(
                     ingest_fused_radar,
                     "_fetch_goes_ir_bt",
                     side_effect=lambda cyc, bbox, la, lo, rd, timeout=15: (
                         np.full((len(la), len(lo)), 220.0, dtype=np.float32),
                         "goes19",
                     ),
                 ) as m_goes_on:
                res_on = ingest_fused_radar.fetch_mrms_goes_fused_radar(
                    cyc_15,
                    wide_bbox,
                    dst_with_goes,
                    raw_dir,
                    levels_km=(1.0,),
                    stride=1,
                    include_goes=True,
                    max_time_diff_s=360.0,
                )
            m_goes_on.assert_called_once()
            self.assertIsNotNone(res_on)
            assert res_on is not None
            self.assertEqual(res_on["goes_satellite"], "goes19")
            # Padded grid is strictly larger than native 11x11 MRMS crop
            self.assertGreater(res_on["shape"][1], 11)
            self.assertGreater(res_on["shape"][2], 11)
            ds_on = _FakeNC4Dataset.written[str(dst_with_goes)]
            self.assertIn("goes_ir_bt", ds_on.variables)
            self.assertEqual(ds_on.source_radar_analysis, "NOAA_MRMS_3D+GOES19")
            # Outside MRMS coverage (padded corners where goes_bt=220 K < 235 K), reflectivity must
            # stay -9999.0 (no synthetic 12 dBZ GOES ice sheet creating circular NEXRAD range rings)
            refl_on = np.asarray(ds_on.variables["reflectivity"].data)
            self.assertEqual(float(refl_on[-1, 0, 0]), -9999.0)
            self.assertEqual(res_on["echo_voxels_10dbz"], 9)

        # (3) Stale S3 keys (> 360 s from :15, e.g. only :00 and :30 exist, dt=900 s) rejected when max_time_diff_s=360.0,
        #     and NCEP fallback with dt=720 s is also rejected at 360 s, whereas default 900 s accepts :00
        stale_keys = [
            "CONUS/MergedReflectivityQC_01.00/20261228/MRMS_MergedReflectivityQC_01.00_20261228-020000.grib2.gz",
            "CONUS/MergedReflectivityQC_01.00/20261228/MRMS_MergedReflectivityQC_01.00_20261228-023000.grib2.gz",
        ]
        ncep_stale_html = '<a href="MRMS_MergedReflectivityQC_01.00_20261228-020300.grib2.gz">stale</a>'
        fake_req_stale = mock.MagicMock()
        fake_req_stale.get.side_effect = lambda url, **kw: (
            _FakeStreamResp(b"", status_code=200, text=ncep_stale_html)
            if "mrms.ncep.noaa.gov" in url
            else _FakeStreamResp(fake_gz, status_code=200, text="")
        )

        with tempfile.TemporaryDirectory() as td:
            dst_stale = Path(td) / "mrms_stale.nc"
            raw_dir = Path(td) / "raw"
            with mock.patch.object(ingest_fused_radar, "requests", fake_req_stale), \
                 mock.patch.object(ingest_fused_radar, "Dataset", _FakeNC4Dataset), \
                 mock.patch.object(ingest_fused_radar, "_s3_list_keys", return_value=stale_keys), \
                 mock.patch.object(ingest_fused_radar, "_read_mrms_grib2_grid", return_value=(mrms_lat, mrms_lon, mrms_vals)), \
                 mock.patch.object(ingest_fused_radar, "_fetch_goes_ir_bt") as m_goes_stale:
                res_rej = ingest_fused_radar.fetch_mrms_goes_fused_radar(
                    cyc_15,
                    wide_bbox,
                    dst_stale,
                    raw_dir,
                    levels_km=(1.0,),
                    stride=1,
                    include_goes=False,
                    max_time_diff_s=360.0,
                )
            self.assertIsNone(res_rej)
            self.assertFalse(dst_stale.exists())
            m_goes_stale.assert_not_called()

            # Same stale keys ARE accepted under legacy default max_time_diff_s=900.0
            with mock.patch.object(ingest_fused_radar, "requests", fake_req_stale), \
                 mock.patch.object(ingest_fused_radar, "Dataset", _FakeNC4Dataset), \
                 mock.patch.object(ingest_fused_radar, "_s3_list_keys", return_value=stale_keys), \
                 mock.patch.object(ingest_fused_radar, "_read_mrms_grib2_grid", return_value=(mrms_lat, mrms_lon, mrms_vals)):
                res_ok = ingest_fused_radar.fetch_mrms_goes_fused_radar(
                    cyc_15,
                    wide_bbox,
                    dst_stale,
                    raw_dir,
                    levels_km=(1.0,),
                    stride=1,
                    include_goes=False,
                )
            self.assertIsNotNone(res_ok)

    def test_colab_da_report_parse_run_log_with_and_without_waypoints(self) -> None:
        """Verify colab_da_report.parse_run_log parses both legacy LH-IAU lines and new waypoints=N lines."""
        log_text = (
            "  [Boost Leg 1/3] duration=60.0 min (360 steps), fgat=ON\n"
            "    LH-IAU  : Active (60.0 min, echo_cells=41200, moving_end=ON)\n"
            "  [Boost Leg 2/3] duration=60.0 min (360 steps), fgat=ON\n"
            "    LH-IAU  : Active (60.0 min, echo_cells=39850, moving_end=OFF)\n"
            "  [Boost Leg 3/3] duration=60.0 min (360 steps), fgat=ON\n"
            "    LH-IAU  : Active (60.0 min, echo_cells=48500, moving_end=ON, waypoints=5)\n"
            "[Boost Period] Complete (180.0 min spun up)\n"
        )
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "echo_v544_run.log"
            log_path.write_text(log_text, encoding="utf-8")
            legs = da_report.parse_run_log(log_path)

        self.assertEqual(len(legs), 3)

        self.assertEqual(legs[0]["lh_iau_min"], 60.0)
        self.assertEqual(legs[0]["lh_iau_cells"], 41200)
        self.assertEqual(legs[0]["lh_iau_moving"], "ON")
        self.assertNotIn("lh_iau_waypoints", legs[0])

        self.assertEqual(legs[1]["lh_iau_min"], 60.0)
        self.assertEqual(legs[1]["lh_iau_cells"], 39850)
        self.assertEqual(legs[1]["lh_iau_moving"], "OFF")
        self.assertNotIn("lh_iau_waypoints", legs[1])

        self.assertEqual(legs[2]["lh_iau_min"], 60.0)
        self.assertEqual(legs[2]["lh_iau_cells"], 48500)
        self.assertEqual(legs[2]["lh_iau_moving"], "ON")
        self.assertEqual(legs[2]["lh_iau_waypoints"], 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
