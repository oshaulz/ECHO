#!/usr/bin/env python3
"""Unit tests for decoupled GPS-RO/ATMS flags, GOES-19/18 ABI-L2-TPWF IPW ingest,
WMO-grade research mesonet Q2m/wind allowlist, and multi-leg sub-hourly MRMS LH-IAU.
"""

from __future__ import annotations

import contextlib
import csv
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "prep"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import colab_v53_prep_boost as prep_boost  # noqa: E402
import fetch_obs  # noqa: E402


class _FakeVar:
    """Minimal NetCDF4-like variable supporting slicing and attributes."""

    def __init__(self, data: np.ndarray, **attrs: object) -> None:
        self._data = data
        self._attrs = dict(attrs)
        for k, v in attrs.items():
            setattr(self, k, v)

    def __getitem__(self, item):
        return self._data[item]

    def ncattrs(self) -> tuple[str, ...]:
        return tuple(self._attrs.keys())


class _FakeDataset:
    def __init__(self, variables: dict[str, _FakeVar]) -> None:
        self.variables = variables

    def __enter__(self) -> "_FakeDataset":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def close(self) -> None:
        return None


def _make_goes_tpw_dataset(
    lon0: float = -75.0,
    *,
    packed_uint16: bool = True,
    ny: int = 24,
    nx: int = 24,
) -> _FakeDataset:
    """Build a synthetic GOES-R ABI-L2-TPWF NetCDF-4 dataset covering mid-latitude North America."""
    # Fixed-grid scan angles around mid-latitude CONUS for lon0=-75 (East) or -137 (West)
    x_sf = 0.00028
    y_sf = -0.00028
    if lon0 > -100.0:
        x_rad = np.linspace(-0.075, -0.005, nx, dtype=np.float64)
    else:
        x_rad = np.linspace(0.015, 0.075, nx, dtype=np.float64)
    y_rad = np.linspace(0.115, 0.065, ny, dtype=np.float64)

    tpw_mm = np.linspace(12.0, 38.0, ny * nx, dtype=np.float64).reshape(ny, nx)
    dqf_overall = np.zeros((ny, nx), dtype=np.uint8)
    dqf_retrieval = np.zeros((ny, nx), dtype=np.uint8)
    # Mark half the scene cloudy (DQF_Overall == 4) and 2 rows degraded retrieval (DQF_Retrieval == 2)
    dqf_overall[: ny // 2, :] = 4
    dqf_retrieval[ny // 2 : ny // 2 + 2, :] = 2

    if packed_uint16:
        tpw_sf = 0.00152602
        tpw_u16 = np.round(tpw_mm / tpw_sf).astype(np.uint16)
        tpw_u16[-1, -1] = 65535  # _FillValue
        x_i16 = np.arange(nx, dtype=np.int16)
        y_i16 = np.arange(ny, dtype=np.int16)
        x_var = _FakeVar(x_i16, scale_factor=(x_rad[-1] - x_rad[0]) / max(1, nx - 1), add_offset=float(x_rad[0]), units="rad")
        y_var = _FakeVar(y_i16, scale_factor=(y_rad[-1] - y_rad[0]) / max(1, ny - 1), add_offset=float(y_rad[0]), units="rad")
        tpw_var = _FakeVar(tpw_u16, scale_factor=tpw_sf, add_offset=0.0, _FillValue=65535, units="mm")
    else:
        tpw_masked = np.ma.array(tpw_mm, mask=np.zeros_like(tpw_mm, dtype=bool))
        tpw_masked.mask[-1, -1] = True
        dqf_overall_var = _FakeVar(
            np.ma.array(dqf_overall, mask=np.zeros_like(dqf_overall, dtype=bool)),
            _FillValue=255,
        )
        dqf_ret_var = _FakeVar(
            np.ma.array(dqf_retrieval, mask=np.zeros_like(dqf_retrieval, dtype=bool)),
            _FillValue=255,
        )
        x_var = _FakeVar(x_rad, units="rad")
        y_var = _FakeVar(y_rad, units="rad")
        tpw_var = _FakeVar(tpw_masked, units="mm")

    proj_var = _FakeVar(
        np.int32(0),
        perspective_point_height=35786023.0,
        semi_major_axis=6378137.0,
        semi_minor_axis=6356752.31414,
        longitude_of_projection_origin=float(lon0),
    )
    if packed_uint16:
        dqf_overall_var = _FakeVar(dqf_overall, _FillValue=255)
        dqf_ret_var = _FakeVar(dqf_retrieval, _FillValue=255)
    return _FakeDataset({
        "x": x_var,
        "y": y_var,
        "TPW": tpw_var,
        "DQF_Overall": dqf_overall_var,
        "DQF_Retrieval": dqf_ret_var,
        "goes_imager_projection": proj_var,
    })


class TestObsUnlock(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Decouple fast AWS S3 ATMS from slow/dead GPS-RO
    # ------------------------------------------------------------------
    def test_cli_granular_no_gpsro_and_no_atms_preserve_no_w51(self) -> None:
        ap = prep_boost.build_arg_parser()
        a_def = ap.parse_args(["--cycle", "2026-12-28T00:00:00Z", "--out-dir", "/tmp/o"])
        self.assertFalse(a_def.no_w51)
        self.assertFalse(a_def.no_gpsro)
        self.assertFalse(a_def.no_atms)

        a_ro = ap.parse_args(["--cycle", "2026-12-28T00:00:00Z", "--out-dir", "/tmp/o", "--no-gpsro"])
        self.assertFalse(a_ro.no_w51)
        self.assertTrue(a_ro.no_gpsro)
        self.assertFalse(a_ro.no_atms)

        a_atms = ap.parse_args(["--cycle", "2026-12-28T00:00:00Z", "--out-dir", "/tmp/o", "--no-atms"])
        self.assertFalse(a_atms.no_w51)
        self.assertFalse(a_atms.no_gpsro)
        self.assertTrue(a_atms.no_atms)

        a_w51 = ap.parse_args(["--cycle", "2026-12-28T00:00:00Z", "--out-dir", "/tmp/o", "--no-w51"])
        self.assertTrue(a_w51.no_w51)

    def test_build_leg_obs_independent_gpsro_and_atms_toggles(self) -> None:
        t0 = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
        bbox = (25.0, -125.0, 50.0, -70.0)
        fake_atms = [{
            "station_id": "ATMS_N20_0001", "lat": 36.0, "lon": -115.0, "z_m": 2.0,
            "type": "MW_TB", "value": 245.0, "error_std": 1.2, "land_mask": 0.0,
            "time_s": 0.0, "quality": 100.0, "aux_param": 12.0,
        }]
        fake_ro = [{
            "station_id": "GPSRO_C2E1_0001", "lat": 37.0, "lon": -100.0, "z_m": 8000.0,
            "type": "GPSRO", "value": 0.008, "error_std": 0.0001, "land_mask": 1.0,
            "time_s": 0.0, "quality": 100.0, "aux_param": 6379000.0,
        }]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cache_dir = td_p / "cache"
            cache_dir.mkdir()

            def _run_case(csv_name: str, **kw):
                out_csv = td_p / csv_name
                with contextlib.redirect_stdout(io.StringIO()), \
                     mock.patch.object(fetch_obs, "fetch_eccc_swob", return_value=[]), \
                     mock.patch.object(fetch_obs, "fetch_madis_obs", return_value=[]), \
                     mock.patch.object(fetch_obs, "fetch_gps_ipw_obs", return_value=[]), \
                     mock.patch.object(fetch_obs, "fetch_goes_tpw_obs", return_value=[]), \
                     mock.patch.object(fetch_obs, "fetch_nexrad_vad_obs", return_value=[]), \
                     mock.patch.object(fetch_obs, "fetch_goes_abi_radiance_obs", return_value=[]), \
                     mock.patch.object(fetch_obs, "fetch_goes_amv_obs", return_value=[]), \
                     mock.patch.object(fetch_obs, "fetch_gpsro_obs", return_value=fake_ro) as m_ro, \
                     mock.patch.object(fetch_obs, "fetch_microwave_obs", return_value=fake_atms) as m_mw:
                    prep_boost.build_leg_obs("leg0", bbox, t0, t0, out_csv, cache_dir, is_init_leg=True, **kw)
                    return m_ro.call_count, m_mw.call_count, out_csv.read_text(encoding="utf-8")

            # (a) --no-gpsro equivalent: ATMS runs, GPS-RO skipped
            c_ro, c_mw, txt = _run_case("no_gpsro.csv", enable_w51=True, enable_gpsro=False, enable_atms=True)
            self.assertEqual((c_ro, c_mw), (0, 1))
            self.assertIn("MW_TB", txt)
            self.assertNotIn("GPSRO", txt)

            # (b) --no-atms equivalent: GPS-RO runs, ATMS skipped
            c_ro, c_mw, txt = _run_case("no_atms.csv", enable_w51=True, enable_gpsro=True, enable_atms=False)
            self.assertEqual((c_ro, c_mw), (1, 0))
            self.assertIn("GPSRO", txt)
            self.assertNotIn("MW_TB", txt)

            # (c) --no-w51 backward-compatible umbrella: disables both
            c_ro, c_mw, txt = _run_case("no_w51.csv", enable_w51=False)
            self.assertEqual((c_ro, c_mw), (0, 0))
            self.assertNotIn("GPSRO", txt)
            self.assertNotIn("MW_TB", txt)

    def test_gpsro_fast_fails_dead_bucket_and_skips_uncached_ucar_tarball_by_default(self) -> None:
        cyc = datetime(2026, 12, 28, 3, 0, tzinfo=timezone.utc)
        bbox = (25.0, -125.0, 50.0, -70.0)

        # (a) Dead bucket skips S3 with 0 HTTP calls
        with mock.patch.object(fetch_obs, "_http_get") as m_http:
            self.assertEqual(fetch_obs.list_goes_s3_keys("noaa-nesdis-ro-pds", "COSMIC2/nrt/"), [])
            self.assertEqual(m_http.call_count, 0)

        # (b) fetch_gpsro_obs with dead bucket & no cache makes 0 HTTP / 0 UCAR urlopen calls
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "gpsro"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), \
                 mock.patch.object(fetch_obs, "GPSRO_S3_BUCKET", "noaa-nesdis-ro-pds"), \
                 mock.patch.object(fetch_obs, "_http_get") as m_http, \
                 mock.patch("urllib.request.urlopen") as m_url:
                rows = fetch_obs.fetch_gpsro_obs(
                    bbox, cycle_utc=cyc, cache_dir=cdir, dataset_cls=_FakeDataset
                )
            self.assertEqual(rows, [])
            self.assertEqual(m_http.call_count, 0)
            self.assertEqual(m_url.call_count, 0)
            self.assertIn("skipping monolithic UCAR tarball download", buf.getvalue())

        # (c) allow_ucar_tarball=True enforces max_ucar_tarball_mb cap via Content-Length
        class _OversizedResp:
            status = 200
            headers = {"Content-Length": str(1800 * 1024 * 1024)}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return None

            def read(self, n=-1):
                raise AssertionError("Must not download body after Content-Length exceeds cap")

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "gpsro_cap"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), \
                 mock.patch.object(fetch_obs, "list_goes_s3_keys", return_value=[]), \
                 mock.patch("urllib.request.urlopen", return_value=_OversizedResp()):
                rows = fetch_obs.fetch_gpsro_obs(
                    bbox,
                    cycle_utc=cyc,
                    cache_dir=cdir,
                    dataset_cls=_FakeDataset,
                    allow_ucar_tarball=True,
                    max_ucar_tarball_mb=250.0,
                )
            self.assertEqual(rows, [])
            self.assertIn("oversized UCAR tarball", buf.getvalue())

        # (d) Pre-staged local cached tarball (>1 MB) is STILL reused even when allow_ucar_tarball=False
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "gpsro_cached"
            cdir.mkdir()
            yr, doy = cyc.year, cyc.timetuple().tm_yday
            tar_p = cdir / f"atmPrf_nrt_{yr}_{doy:03d}.tar.gz"
            prof_json = json.dumps({
                "lat": 38.0, "lon": -98.0, "valid_utc": cyc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "impact_height_m": [4000.0, 8000.0, 12000.0],
                "bending_angle_rad": [0.015, 0.008, 0.004],
                "quality": [100.0, 100.0, 100.0],
            }).encode("utf-8")
            # Pad with a non-matching dummy member so tarball exceeds 1 MB gate cleanly
            with tarfile.open(tar_p, "w:gz") as tf:
                ti = tarfile.TarInfo(name=f"atmPrf_C2E1.{yr}.{doy:03d}.03.00.G01.json")
                ti.size = len(prof_json)
                tf.addfile(ti, io.BytesIO(prof_json))
                pad = np.random.default_rng(7).bytes(1_100_000)
                ti_pad = tarfile.TarInfo(name="padding.bin")
                ti_pad.size = len(pad)
                tf.addfile(ti_pad, io.BytesIO(pad))
            self.assertGreater(tar_p.stat().st_size, 1_000_000)

            with mock.patch.object(fetch_obs, "list_goes_s3_keys", return_value=[]), \
                 mock.patch("urllib.request.urlopen") as m_url:
                rows = fetch_obs.fetch_gpsro_obs(
                    bbox,
                    cycle_utc=cyc,
                    cache_dir=cdir,
                    dataset_cls=_FakeDataset,
                    allow_ucar_tarball=False,
                )
            self.assertEqual(m_url.call_count, 0)
            self.assertEqual(len(rows), 3)
            self.assertEqual({r["type"] for r in rows}, {"GPSRO"})

    # ------------------------------------------------------------------
    # 2. Live AWS S3 GOES-19/18 ABI-L2-TPWF -> ObsType::IPW
    # ------------------------------------------------------------------
    def test_parse_and_fetch_goes_tpw_clear_sky_ipw_and_csv(self) -> None:
        cyc = datetime(2026, 12, 28, 3, 0, tzinfo=timezone.utc)
        scan = cyc - timedelta(minutes=5)
        bbox = (20.0, -135.0, 58.0, -60.0)

        ds_packed = _make_goes_tpw_dataset(lon0=-75.0, packed_uint16=True)
        ds_float = _make_goes_tpw_dataset(lon0=-75.0, packed_uint16=False)

        rows_packed = fetch_obs.parse_goes_tpw_dataset(
            ds_packed, bbox, satellite="G19", cycle_utc=cyc, scan_utc=scan, thin_deg=0.45
        )
        rows_float = fetch_obs.parse_goes_tpw_dataset(
            ds_float, bbox, satellite="G19", cycle_utc=cyc, scan_utc=scan, thin_deg=0.45
        )
        self.assertGreater(len(rows_packed), 10)
        self.assertEqual(len(rows_packed), len(rows_float))
        for r in rows_packed:
            self.assertEqual(r["type"], "IPW")
            self.assertEqual(r["z_m"], 0.0)
            self.assertGreaterEqual(r["value"], 12.0)
            self.assertLessEqual(r["value"], 38.0)
            self.assertGreaterEqual(r["error_std"], 2.0)
            self.assertLessEqual(r["error_std"], 2.5)
            self.assertEqual(r["quality"], 100.0)
            self.assertAlmostEqual(r["time_s"], -300.0, places=2)
            self.assertTrue(r["station_id"].startswith("G19_TPW_"))
            # Verify cloudy rows (j < 12) and degraded retrieval rows (j in 12..13) were excluded
            row_idx = int(r["station_id"].split("_")[2])
            self.assertGreaterEqual(row_idx, 14)

        # Packed uint16 scaling matches float masked array within 0.01 mm
        by_sid = {r["station_id"]: r["value"] for r in rows_float}
        for r in rows_packed:
            self.assertAlmostEqual(r["value"], by_sid[r["station_id"]], delta=0.01)

        # Verify 12-col CSV compatibility with C++ ObsType::IPW and zero surface holdout
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "tpw_obs.csv"
            n_assim, n_hold = fetch_obs.write_obs_csv(csv_p, rows_packed, holdout_frac=0.20)
            self.assertEqual(n_assim, len(rows_packed))
            self.assertEqual(n_hold, 0)
            with open(csv_p, newline="", encoding="utf-8") as f:
                rdr = list(csv.reader(f))
            self.assertEqual(len(rdr[0]), 12)
            self.assertEqual(rdr[1][4], "IPW")

        # Verify GOES-East (G19) + GOES-West (G18) fusion, disk cache, and zero-crash offline fallback
        store = {
            "OR_ABI-L2-TPWF-M6_G19_s20263620255000.nc": _make_goes_tpw_dataset(lon0=-75.0, packed_uint16=True),
            "OR_ABI-L2-TPWF-M6_G18_s20263620255000.nc": _make_goes_tpw_dataset(lon0=-137.0, packed_uint16=True),
        }

        class _MockOpener:
            def __init__(self, path: str, mode: str = "r") -> None:
                self._ds = store[Path(path).name]

            def __enter__(self):
                return self._ds

            def __exit__(self, *a):
                return None

        def _fake_find(prod, bb, t_utc, *, window_min=30, timeout=15, buckets=None):
            if prod != "ABI-L2-TPWF":
                return None
            if buckets and "noaa-goes19" in buckets:
                k = "ABI-L2-TPWF/2026/362/02/OR_ABI-L2-TPWF-M6_G19_s20263620255000.nc"
                return ("noaa-goes19", k, f"https://noaa-goes19.s3.amazonaws.com/{k}", scan)
            if buckets and "noaa-goes18" in buckets:
                k = "ABI-L2-TPWF/2026/362/02/OR_ABI-L2-TPWF-M6_G18_s20263620255000.nc"
                return ("noaa-goes18", k, f"https://noaa-goes18.s3.amazonaws.com/{k}", scan)
            return None

        class _Resp:
            status_code = 200
            content = b"X" * 1024

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "goes_cache"
            with mock.patch.object(fetch_obs, "find_closest_goes_s3_object", side_effect=_fake_find), \
                 mock.patch.object(fetch_obs, "_http_get", return_value=_Resp()) as m_get:
                fused = fetch_obs.fetch_goes_tpw_obs(
                    bbox, cycle_utc=cyc, thin_deg=0.45, cache_dir=cdir, dataset_cls=_MockOpener
                )
                self.assertEqual(m_get.call_count, 2)
                sats = {r["station_id"].split("_")[0] for r in fused}
                self.assertEqual(sats, {"G19", "G18"})
                self.assertTrue(all(r["type"] == "IPW" for r in fused))

                # Second call reuses cached files with 0 additional HTTP GETs
                fused2 = fetch_obs.fetch_goes_tpw_obs(
                    bbox, cycle_utc=cyc, thin_deg=0.45, cache_dir=cdir, dataset_cls=_MockOpener
                )
                self.assertEqual(m_get.call_count, 2)
                self.assertEqual(len(fused2), len(fused))

            # Network error -> zero crash, returns []
            with mock.patch.object(fetch_obs, "find_closest_goes_s3_object", side_effect=OSError("offline")):
                self.assertEqual(
                    fetch_obs.fetch_goes_tpw_obs(bbox, cycle_utc=cyc, dataset_cls=_MockOpener),
                    [],
                )

    def test_build_leg_obs_falls_back_to_goes_tpw_when_madis_gpsmet_empty(self) -> None:
        t0 = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
        t1 = datetime(2026, 12, 28, 1, 0, tzinfo=timezone.utc)
        bbox = (25.0, -125.0, 50.0, -70.0)
        fake_tpw = [{
            "station_id": "G19_TPW_0310_0420", "lat": 35.5, "lon": -97.5, "z_m": 0.0,
            "type": "IPW", "value": 21.4, "error_std": 2.1, "land_mask": 1.0,
            "time_s": -120.0, "quality": 100.0, "aux_param": 42.0,
        }]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Default (enable_goes_tpw=False): skips un-VarBC'd GOES TPW fallback when GPS-IPW is empty
            out_csv_def = td_p / "obs_leg1_def.csv"
            with contextlib.redirect_stdout(io.StringIO()), \
                 mock.patch.object(fetch_obs, "fetch_eccc_swob", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_madis_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_gps_ipw_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_goes_tpw_obs", return_value=fake_tpw) as m_tpw_def, \
                 mock.patch.object(fetch_obs, "fetch_nexrad_vad_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_goes_abi_radiance_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_goes_amv_obs", return_value=[]):
                prep_boost.build_leg_obs(
                    "leg1_0100z", bbox, t0, t1, out_csv_def, td_p / "cache", is_init_leg=False, enable_w51=False
                )
            self.assertEqual(m_tpw_def.call_count, 0)

            # Opt-in (enable_goes_tpw=True): falls back to GOES TPW when MADIS GPS-IPW is empty
            out_csv = td_p / "obs_leg1.csv"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), \
                 mock.patch.object(fetch_obs, "fetch_eccc_swob", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_madis_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_gps_ipw_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_goes_tpw_obs", return_value=fake_tpw) as m_tpw, \
                 mock.patch.object(fetch_obs, "fetch_nexrad_vad_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_goes_abi_radiance_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_goes_amv_obs", return_value=[]):
                prep_boost.build_leg_obs(
                    "leg1_0100z", bbox, t0, t1, out_csv, td_p / "cache",
                    is_init_leg=False, enable_w51=False, enable_goes_tpw=True,
                )
            self.assertEqual(m_tpw.call_count, 1)
            self.assertIn("GPS-IPW: 0 rows", buf.getvalue())
            self.assertIn("GOES E+W Full-Disk TPW (IPW): 1 rows", buf.getvalue())
            self.assertIn(",IPW,21.4,", out_csv.read_text(encoding="utf-8"))

            # When MADIS GPS-IPW succeeds, GOES TPW fallback is skipped even with enable_goes_tpw=True
            fake_gps = [{
                "station_id": "GPS_LMNO", "lat": 36.6, "lon": -97.5, "z_m": 310.0,
                "type": "PWAT", "value": 24.5, "error_std": 1.5, "land_mask": 1.0,
                "time_s": 0.0, "quality": 100.0, "aux_param": 0.0,
            }]
            out_csv2 = td_p / "obs_leg1_gps.csv"
            with contextlib.redirect_stdout(io.StringIO()), \
                 mock.patch.object(fetch_obs, "fetch_eccc_swob", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_madis_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_gps_ipw_obs", return_value=fake_gps), \
                 mock.patch.object(fetch_obs, "fetch_goes_tpw_obs", return_value=fake_tpw) as m_tpw2, \
                 mock.patch.object(fetch_obs, "fetch_nexrad_vad_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_goes_abi_radiance_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_goes_amv_obs", return_value=[]):
                prep_boost.build_leg_obs(
                    "leg1_0100z", bbox, t0, t1, out_csv2, td_p / "cache",
                    is_init_leg=False, enable_w51=False, enable_goes_tpw=True,
                )
            self.assertEqual(m_tpw2.call_count, 0)

    # ------------------------------------------------------------------
    # 3. WMO-grade research mesonet allowlist for Q2m & 10m winds
    # ------------------------------------------------------------------
    def test_wmo_mesonet_provider_allowlist_and_finer_thinning(self) -> None:
        # Provider classifier checks
        for good in (
            "OK-Meso", "OKMESO", "NYSM", "NYS-MESO", "WT-Meso", "WTXM",
            "USCRN", "CRN2-al", "KYMN", "KYMESO", "DEOS", "KSMESO",
            "NJWxNet", "NC-ECONet", "CoAgMet", "MOComAgNet", "NonFedAWOS", "FL-Meso",
        ):
            self.assertTrue(fetch_obs.is_wmo_research_mesonet_provider(good), f"Expected WMO allowlist match: {good}")
        self.assertTrue(fetch_obs.is_wmo_research_mesonet_provider("MesoWest", "FAWN"))
        for bad in ("APRSWXNET", "CWOP", "MesoWest", "SYNOPTIC", "RAWS", "OHDOT", "HADS", "PWS", ""):
            self.assertFalse(fetch_obs.is_wmo_research_mesonet_provider(bad), f"Must NOT allowlist: {bad}")
        # Backyard stationType poisons even a spoofed provider
        self.assertFalse(fetch_obs.is_wmo_research_mesonet_provider("OK-Meso", "APRSWXNET"))

        cyc = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
        ts = cyc.timestamp() - 60.0
        # 5 stations:
        #  0, 1: Two OK-Meso stations 0.09 deg apart -> BOTH kept at 0.08 deg thinning with Q2m+U10m+V10m!
        #  2: NYSM station -> kept with Q2m+U10m+V10m!
        #  3, 4: Two generic MesoWest stations 0.09 deg apart -> thinned to 1 at 0.15 deg, T2m+Psfc ONLY!
        #  5: CWOP / APRSWXNET -> completely excluded!
        ds = _FakeDataset({
            "latitude": _FakeVar(np.array([35.02, 35.11, 42.65, 39.02, 39.11, 36.00], dtype=np.float32)),
            "longitude": _FakeVar(np.array([-97.42, -97.42, -73.75, -105.02, -105.02, -96.00], dtype=np.float32)),
            "elevation": _FakeVar(np.array([360.0, 355.0, 95.0, 1600.0, 1605.0, 280.0], dtype=np.float32)),
            "observationTime": _FakeVar(np.array([ts, ts, ts, ts, ts - 120.0, ts], dtype=np.float64)),
            "temperature": _FakeVar(np.array([282.0, 282.5, 275.0, 276.0, 276.5, 281.0], dtype=np.float32)),
            "temperatureDD": _FakeVar(np.array([b"V"] * 6)),
            "dewpoint": _FakeVar(np.array([278.0, 278.2, 272.0, 270.0, 270.5, 277.0], dtype=np.float32)),
            "dewpointDD": _FakeVar(np.array([b"V"] * 6)),
            "windDir": _FakeVar(np.array([180.0, 185.0, 270.0, 250.0, 255.0, 190.0], dtype=np.float32)),
            "windDirDD": _FakeVar(np.array([b"V"] * 6)),
            "windSpeed": _FakeVar(np.array([6.5, 7.0, 5.0, 4.0, 4.5, 3.0], dtype=np.float32)),
            "windSpeedDD": _FakeVar(np.array([b"V"] * 6)),
            "stationPressure": _FakeVar(np.array([97200.0, 97250.0, 100400.0, 83500.0, 83450.0, 98100.0], dtype=np.float32)),
            "stationPressureDD": _FakeVar(np.array([b"V"] * 6)),
            "stationId": _FakeVar(np.array(["OKM1", "OKM2", "ALBA", "MW1", "MW2", "CW999"])),
            "dataProvider": _FakeVar(np.array(["OK-Meso", "OK-Meso", "NYSM", "MesoWest", "MesoWest", "APRSWXNET"])),
            "stationType": _FakeVar(np.array(["OK-Meso", "OK-Meso", "NYSM", "utmesnet", "utmesnet", "APRSWXNET"])),
        })
        rows = fetch_obs.parse_madis_netcdf_dataset(
            ds, "mesonet", (30.0, -110.0, 46.0, -70.0), cyc,
            mesonet_thin_deg=0.15, mesonet_wmo_thin_deg=0.08, mesonet_allow_wmo_q2m_wind=True,
        )
        by_sid: dict[str, set[str]] = {}
        tiers: dict[str, str] = {}
        for r in rows:
            by_sid.setdefault(r["station_id"], set()).add(r["type"])
            tiers[r["station_id"]] = r.get("mesonet_tier", "")

        # Both OK-Meso stations (0.09 deg apart) and NYSM survive with full T2m/Psfc/Q2m/U10m/V10m
        for wmo_sid in ("MESO_OKM1", "MESO_OKM2", "MESO_ALBA"):
            self.assertEqual(by_sid.get(wmo_sid), {"T2m", "Psfc", "Q2m", "U10m", "V10m"})
            self.assertEqual(tiers[wmo_sid], "wmo")

        # Generic MesoWest: collapsed to 1 station (MW1, closer in time) and restricted to T2m + Psfc ONLY
        self.assertEqual(by_sid.get("MESO_MW1"), {"T2m", "Psfc"})
        self.assertNotIn("MESO_MW2", by_sid)
        self.assertEqual(tiers["MESO_MW1"], "standard")

        # CWOP/APRSWXNET completely excluded
        self.assertNotIn("MESO_CW999", by_sid)

        # Verify build_leg_obs keeps WMO Q2m/U10m/V10m and drops any stray non-WMO Q2m/wind
        stray_std_wind = {
            "station_id": "MESO_STRAY", "lat": 40.0, "lon": -90.0, "z_m": 10.0,
            "type": "U10m", "value": 4.0, "error_std": 2.5, "land_mask": 1.0,
            "time_s": 0.0, "quality": 90.0, "aux_param": 0.0, "mesonet_tier": "standard",
        }
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_csv = td_p / "obs_meso.csv"
            with contextlib.redirect_stdout(io.StringIO()), \
                 mock.patch.object(fetch_obs, "fetch_eccc_swob", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_madis_obs", return_value=rows + [stray_std_wind]), \
                 mock.patch.object(fetch_obs, "fetch_gps_ipw_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_goes_tpw_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_nexrad_vad_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_goes_abi_radiance_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_goes_amv_obs", return_value=[]):
                prep_boost.build_leg_obs(
                    "leg0", (30.0, -110.0, 46.0, -70.0), cyc, cyc, out_csv, td_p / "cache",
                    is_init_leg=True, enable_w51=False,
                )
            with open(out_csv, newline="", encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            csv_types_by_sid: dict[str, set[str]] = {}
            for r in csv_rows:
                csv_types_by_sid.setdefault(r["station_id"], set()).add(r["type"])
            self.assertEqual(csv_types_by_sid.get("MESO_OKM1"), {"T2m", "Psfc", "Q2m", "U10m", "V10m"})
            self.assertEqual(csv_types_by_sid.get("MESO_ALBA"), {"T2m", "Psfc", "Q2m", "U10m", "V10m"})
            self.assertEqual(csv_types_by_sid.get("MESO_MW1"), {"T2m", "Psfc"})
            self.assertNotIn("MESO_STRAY", csv_types_by_sid)

    # ------------------------------------------------------------------
    # 4. Sub-hourly 15-min MRMS LH-IAU across all Boost hours
    # ------------------------------------------------------------------
    def test_subhourly_15min_mrms_all_boost_legs_manifest(self) -> None:
        t0 = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
        bbox = (25.0, -125.0, 50.0, -70.0)
        with tempfile.TemporaryDirectory() as td:
            rad_dir = Path(td) / "radar"
            raw_dir = Path(td) / "raw"
            rad_dir.mkdir()
            raw_dir.mkdir()

            def _fake_mrms(cyc_utc, bb, dst_path, raw_rad, *, levels_km, stride, timeout, include_goes=True, max_time_diff_s=360.0):
                Path(dst_path).write_bytes(b"R" * 80_000)
                return {"path": str(dst_path)}

            legs = []
            rad_paths: list[str] = []
            for h in range(4):
                t_end = t0 + timedelta(hours=h)
                t_start = t0 if h == 0 else t_end - timedelta(hours=1)
                rad_nc = rad_dir / f"mrms_{t_end.strftime('%H%Mz')}.nc"
                rad_nc.write_bytes(b"H" * 250_000)
                rad_paths.append(str(rad_nc))
                prev_rad = rad_paths[h - 1] if h > 0 else ""
                wps = None
                if prev_rad and prep_boost.is_subhourly_lh_iau_leg(h, 3, "all", 15):
                    wps = prep_boost.fetch_subhourly_lh_iau_waypoints(
                        f"leg{h}", t_start, prev_rad, str(rad_nc), bbox, rad_dir, raw_dir,
                        levels_km=(1.0, 3.0), stride=2, step_min=15, fetch_fn=_fake_mrms,
                    )
                legs.append(prep_boost.make_boost_leg_entry(h, f"/obs/leg{h}.csv", str(rad_nc), prev_rad, 60.0, wps))

            # Leg 0 has no waypoints; Legs 1, 2, 3 ALL have 5-waypoint 15-min MRMS tracks
            self.assertNotIn("lh_iau_radar_waypoints", legs[0])
            for h in (1, 2, 3):
                wps = legs[h]["lh_iau_radar_waypoints"]
                self.assertEqual([w["time_min"] for w in wps], [0.0, 15.0, 30.0, 45.0, 60.0])
                hh_prev = f"{h - 1:02d}"
                self.assertTrue(wps[1]["path"].endswith(f"mrms_{hh_prev}15z.nc"))
                self.assertTrue(wps[2]["path"].endswith(f"mrms_{hh_prev}30z.nc"))
                self.assertTrue(wps[3]["path"].endswith(f"mrms_{hh_prev}45z.nc"))


if __name__ == "__main__":
    unittest.main()
