#!/usr/bin/env python3
"""Offline unit tests for live ATMS SDR ingestion, surface screening, orbit-continuity scan, and dedup."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import inspect
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "prep"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fetch_obs  # noqa: E402


def _make_atms_swath(
    lat_val: float,
    lon_vals: np.ndarray,
    bt_by_atms_ch: dict[int, float] | None = None,
    *,
    zen_val: float = 15.0,
    lmask: np.ndarray | None = None,
    n_scan: int = 2,
) -> dict[str, np.ndarray]:
    """Build a synthetic 2D/3D ATMS SDR granule dict matching NOAA GATMO+SATMS arrays."""
    n_beam = int(lon_vals.size)
    lat = np.full((n_scan, n_beam), lat_val, dtype=np.float64)
    lon = np.broadcast_to(np.asarray(lon_vals, dtype=np.float64)[None, :], (n_scan, n_beam)).copy()
    zen = np.full((n_scan, n_beam), zen_val, dtype=np.float64)
    # Realistic clear-ocean baseline brightness temperatures across all 22 ATMS channels
    bt = np.full((n_scan, n_beam, 22), 240.0, dtype=np.float64)
    defaults = {1: 195.0, 2: 170.0, 5: 248.0, 6: 242.0, 16: 215.0, 20: 246.0}
    if bt_by_atms_ch:
        defaults.update(bt_by_atms_ch)
    for atms_ch, tbv in defaults.items():
        bt[:, :, atms_ch - 1] = tbv
    out: dict[str, np.ndarray] = {
        "Latitude": lat,
        "Longitude": lon,
        "SatelliteZenithAngle": zen,
        "BrightnessTemperature": bt,
    }
    if lmask is not None:
        out["LandSeaMask"] = np.asarray(lmask, dtype=np.float64)
    return out


class _FakeH5Group:
    def __init__(self, groups: dict[str, "_FakeH5Group"] | None = None, variables: dict[str, np.ndarray] | None = None):
        self.groups = groups or {}
        self.variables = variables or {}


class _FakeH5Dataset:
    """Minimal netCDF4-compatible hierarchical HDF5 reader for offline ATMS tests."""

    store: dict[str, dict[str, np.ndarray]] = {}

    def __init__(self, path: str, mode: str = "r"):
        raw_name = Path(path).name
        if raw_name not in self.store:
            # Handle NamedTemporaryFile payloads encoded as key string
            raw_name = Path(path).read_text(encoding="utf-8").strip()
        fields = self.store[raw_name]
        root_groups: dict[str, _FakeH5Group] = {}
        for full_path, arr in fields.items():
            parts = full_path.strip("/").split("/")
            grp_map = root_groups
            for gname in parts[:-1]:
                if gname not in grp_map:
                    grp_map[gname] = _FakeH5Group()
                cur_grp = grp_map[gname]
                grp_map = cur_grp.groups
            cur_grp.variables[parts[-1]] = arr
        self.groups = root_groups
        self.variables: dict[str, np.ndarray] = {}

    def __enter__(self) -> "_FakeH5Dataset":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class _FakeResp:
    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code


class TestAtmsIngest(unittest.TestCase):
    def test_missing_land_sea_mask_defaults_to_ocean_all_six_channels(self) -> None:
        """Live NOAA GATMO granules omit LandSeaMask; default to ocean (lm_norm=0.0) and keep ch 0,1,2,4."""
        cyc = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
        bbox = (24.0, -163.0, 59.0, -97.0)
        lons = np.linspace(-152.0, -142.0, 20)

        for test_lat in (35.0, 52.0):
            swath = _make_atms_swath(test_lat, lons, lmask=None)
            self.assertNotIn("LandSeaMask", swath)
            rows = fetch_obs.parse_atms_sdr_dataset(
                swath, bbox, satellite="N20", cycle_utc=cyc, scan_utc=cyc, thin_km=50.0, edge_skip=6,
            )
            cids = sorted({int(r["z_m"]) for r in rows})
            self.assertEqual(cids, [0, 1, 2, 3, 4, 5], f"All 6 channels must be kept at lat={test_lat}")
            self.assertTrue(all(r["land_mask"] == 0.0 for r in rows))

        # Explicit LandSeaMask still enforces ocean {0,6,7} vs land/coast {1,2,3,4,5} and NaN
        lmask = np.ones((2, 20), dtype=np.float64)
        lmask[:, 7] = 0.0   # Shallow Ocean
        lmask[:, 8] = 6.0   # Moderate Ocean
        lmask[:, 9] = 7.0   # Deep Ocean
        lmask[:, 10] = 1.0  # Land
        lmask[:, 11] = 2.0  # Coast
        lmask[:, 12] = np.nan
        swath_explicit = _make_atms_swath(35.0, np.linspace(-155.0, -136.0, 20), lmask=lmask)
        rows_exp = fetch_obs.parse_atms_sdr_dataset(
            swath_explicit, bbox, satellite="N20", cycle_utc=cyc, scan_utc=cyc, thin_km=5.0, edge_skip=6,
        )
        ocean_rows = [r for r in rows_exp if r["land_mask"] == 0.0]
        land_rows = [r for r in rows_exp if r["land_mask"] == 1.0]
        self.assertEqual(sorted({int(r["z_m"]) for r in ocean_rows}), [0, 1, 2, 3, 4, 5])
        self.assertEqual(sorted({int(r["z_m"]) for r in land_rows}), [3, 5])

    def test_high_lat_grody_weng_preserves_wet_ar_and_flags_sea_ice_or_dry_land(self) -> None:
        """At |lat| >= 45 deg, Grody/Weng gradient screen keeps warm wet ARs and flags dry land / sea ice."""
        cyc = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
        bbox = (-65.0, -165.0, 65.0, -95.0)
        lons = np.linspace(-150.0, -144.0, 16)

        # (a) Warm wet Atmospheric River at 52N: Tb23=252, Tb31=230, Tb89=262 (both gradients strong)
        ar_both = _make_atms_swath(52.0, lons, {1: 252.0, 2: 230.0, 16: 262.0}, lmask=None)
        rows_ar = fetch_obs.parse_atms_sdr_dataset(
            ar_both, bbox, satellite="N20", cycle_utc=cyc, scan_utc=cyc, thin_km=50.0, edge_skip=6,
        )
        self.assertEqual(sorted({int(r["z_m"]) for r in rows_ar}), [0, 1, 2, 3, 4, 5])
        self.assertTrue(all(r["land_mask"] == 0.0 for r in rows_ar))

        # (b) Warm wet AR with (Tb89 - Tb31) = +22 > 10 even when (Tb23 - Tb31) = +12 <= 15
        ar_89 = _make_atms_swath(50.0, lons, {1: 240.0, 2: 228.0, 16: 250.0}, lmask=np.full((2, 16), 7.0))
        rows_ar89 = fetch_obs.parse_atms_sdr_dataset(
            ar_89, bbox, satellite="N20", cycle_utc=cyc, scan_utc=cyc, thin_km=50.0, edge_skip=6,
        )
        self.assertEqual(sorted({int(r["z_m"]) for r in rows_ar89}), [0, 1, 2, 3, 4, 5])
        self.assertTrue(all(r["land_mask"] == 0.0 for r in rows_ar89))

        # (c) Moist ocean with ice scattering aloft: (Tb89 - Tb31) = +5 <= 10, but (Tb23 - Tb31) = +21 > 15
        ar_23 = _make_atms_swath(48.0, lons, {1: 246.0, 2: 225.0, 16: 230.0}, lmask=None)
        rows_ar23 = fetch_obs.parse_atms_sdr_dataset(
            ar_23, bbox, satellite="N20", cycle_utc=cyc, scan_utc=cyc, thin_km=50.0, edge_skip=6,
        )
        self.assertEqual(sorted({int(r["z_m"]) for r in rows_ar23}), [0, 1, 2, 3, 4, 5])
        self.assertTrue(all(r["land_mask"] == 0.0 for r in rows_ar23))

        # (d) Dry land / sea ice at 52N and -52S: Tb23=248, Tb31=244, Tb89=232 (Tb89-Tb31=-12 <= 10, Tb23-Tb31=4 <= 15)
        for ice_lat in (52.0, -52.0):
            ice_swath = _make_atms_swath(ice_lat, lons, {1: 248.0, 2: 244.0, 16: 232.0}, lmask=None)
            rows_ice = fetch_obs.parse_atms_sdr_dataset(
                ice_swath, bbox, satellite="N20", cycle_utc=cyc, scan_utc=cyc, thin_km=50.0, edge_skip=6,
            )
            self.assertEqual(sorted({int(r["z_m"]) for r in rows_ice}), [3, 5])
            self.assertTrue(all(r["land_mask"] == 1.0 for r in rows_ice))

        # (e) Exact Grody/Weng threshold boundary: Tb23=230, Tb31=220, Tb89=230 -> flagged; Tb89=230.5 -> kept
        bnd_flag = _make_atms_swath(45.0, lons, {1: 230.0, 2: 220.0, 16: 230.0}, lmask=None)
        rows_flag = fetch_obs.parse_atms_sdr_dataset(
            bnd_flag, bbox, satellite="N20", cycle_utc=cyc, scan_utc=cyc, thin_km=50.0, edge_skip=6,
        )
        self.assertEqual(sorted({int(r["z_m"]) for r in rows_flag}), [3, 5])

        bnd_keep = _make_atms_swath(45.0, lons, {1: 230.0, 2: 220.0, 16: 230.5}, lmask=None)
        rows_keep = fetch_obs.parse_atms_sdr_dataset(
            bnd_keep, bbox, satellite="N20", cycle_utc=cyc, scan_utc=cyc, thin_km=50.0, edge_skip=6,
        )
        self.assertEqual(sorted({int(r["z_m"]) for r in rows_keep}), [0, 1, 2, 3, 4, 5])

    def test_orbit_continuity_coarse_to_fine_scan_and_max_files_64(self) -> None:
        """Coarse-to-fine scan probes 1-in-5 GATMO granules, expands +/-8 min around hits, and supports >12 granules."""
        sig = inspect.signature(fetch_obs.fetch_microwave_obs)
        self.assertEqual(sig.parameters["max_files"].default, 64)

        prep_src = (REPO_ROOT / "scripts" / "colab_v53_prep_boost.py").read_text(encoding="utf-8")
        self.assertIn("max_files=64", prep_src)

        cyc = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
        bbox = (24.0, -163.0, 59.0, -97.0)
        # Build 160 consecutive 32-s granules per satellite across 23:15Z..00:40Z (320 total > old 240 stride threshold!)
        #   - NOAA20 (j01) crosses NE Pacific bbox on granules 30..50 (21 consecutive granules > old max_files=12!)
        #   - NOAA21 (j02) crosses NE Pacific bbox on granules 120..131 (12 consecutive granules near edge of window)
        # Total pass granules = 33; out-of-bbox granules = 287.
        t_start = cyc - timedelta(minutes=45)
        n_per_sat = 160
        n20_pass = set(range(30, 51))
        n21_pass = set(range(120, 132))

        keys_by_prefix: dict[tuple[str, str], list[str]] = {}
        store: dict[str, dict[str, np.ndarray]] = {}
        expected_satms_hits: set[str] = set()

        for sat_tag, bucket, sat_code, pass_set, lon_base in (
            ("NOAA20", "noaa-nesdis-n20-pds", "j01", n20_pass, -155.0),
            ("NOAA21", "noaa-nesdis-n21-pds", "j02", n21_pass, -140.0),
        ):
            for idx in range(n_per_sat):
                kdt = t_start + timedelta(seconds=32 * idx)
                ymd = kdt.strftime("%Y%m%d")
                hms = kdt.strftime("%H%M%S")
                dpath = f"{kdt.year}/{kdt.month:02d}/{kdt.day:02d}"
                hh = kdt.hour
                g_pref = f"ATMS-SDR-GEO/{dpath}/GATMO_{sat_code}_d{ymd}_t{hh:02d}"
                s_pref = f"ATMS-SDR/{dpath}/SATMS_{sat_code}_d{ymd}_t{hh:02d}"
                gk = f"{g_pref}{kdt.minute:02d}{kdt.second:02d}0_e0000000_b00001_c20261228010000_noaa_ops.h5"
                sk = f"{s_pref}{kdt.minute:02d}{kdt.second:02d}0_e0000000_b00001_c20261228010000_noaa_ops.h5"
                keys_by_prefix.setdefault((bucket, g_pref), []).append(gk)
                keys_by_prefix.setdefault((bucket, s_pref), []).append(sk)

                in_pass = idx in pass_set
                if in_pass:
                    pass_pos = idx - min(pass_set)
                    # Space each pass granule by 1.2 deg latitude so every granule occupies a distinct 50 km bin
                    lat_g = 26.0 + 1.2 * pass_pos
                    lons = np.linspace(lon_base, lon_base + 4.0, 20)
                    expected_satms_hits.add(Path(sk).name)
                else:
                    # Far outside NE Pacific bbox (Southern Hemisphere Indian Ocean)
                    lat_g = -35.0
                    lons = np.linspace(60.0, 65.0, 20)

                lat_arr = np.full((2, 20), lat_g, dtype=np.float64)
                lon_arr = np.broadcast_to(lons[None, :], (2, 20)).copy()
                zen_arr = np.full((2, 20), 14.0, dtype=np.float64)
                # GATMO omits LandSeaMask just like live NOAA files
                store[f"{bucket}_{Path(gk).name}"] = {
                    "All_Data/ATMS-SDR-GEO_All/Latitude": lat_arr,
                    "All_Data/ATMS-SDR-GEO_All/Longitude": lon_arr,
                    "All_Data/ATMS-SDR-GEO_All/SatelliteZenithAngle": zen_arr,
                }
                # SATMS uses scaled uint16 brightness temperatures with BrightnessTemperatureFactors
                bt_phys = np.full((2, 20, 22), 240.0, dtype=np.float64)
                bt_phys[:, :, 0] = 195.0
                bt_phys[:, :, 1] = 170.0
                bt_phys[:, :, 4] = 248.0
                bt_phys[:, :, 5] = 242.0
                bt_phys[:, :, 15] = 215.0
                bt_phys[:, :, 19] = 246.0
                scale, offset = 0.01, 100.0
                bt_u16 = np.round((bt_phys - offset) / scale).astype(np.uint16)
                store[f"{bucket}_{Path(sk).name}"] = {
                    "All_Data/ATMS-SDR_All/BrightnessTemperature": bt_u16,
                    "All_Data/ATMS-SDR_All/BrightnessTemperatureFactors": np.array([scale, offset], dtype=np.float64),
                }

        fetched_gatmo: list[str] = []
        fetched_satms: list[str] = []

        def _fake_list_keys(bucket: str, prefix: str, timeout: int = 20) -> list[str]:
            return list(keys_by_prefix.get((bucket, prefix), []))

        def _fake_http_get(url: str, timeout: int = 20) -> _FakeResp:
            # Parse https://{bucket}.s3.amazonaws.com/{key}
            host, key = url.split("://", 1)[1].split("/", 1)
            bucket = host.split(".s3.amazonaws.com", 1)[0]
            fname = Path(key).name
            if fname.startswith("GATMO_"):
                fetched_gatmo.append(fname)
            elif fname.startswith("SATMS_"):
                fetched_satms.append(fname)
            payload = (f"{bucket}_{fname}" + " " * 300).encode("utf-8")
            return _FakeResp(payload, status_code=200)

        with tempfile.TemporaryDirectory() as td:
            _FakeH5Dataset.store = store
            with mock.patch.object(fetch_obs, "list_goes_s3_keys", side_effect=_fake_list_keys), \
                 mock.patch.object(fetch_obs, "_http_get", side_effect=_fake_http_get):
                rows = fetch_obs.fetch_microwave_obs(
                    bbox,
                    cycle_utc=cyc,
                    satellites=("NOAA20", "NOAA21"),
                    window_min=45,
                    thin_km=50.0,
                    cache_dir=Path(td),
                    dataset_cls=_FakeH5Dataset,
                )

        # 1) All 33 pass granules (21 N20 + 12 N21) fetched, zero missed and zero out-of-bbox SATMS fetches
        self.assertEqual(set(fetched_satms), expected_satms_hits)
        # 2) Coarse 1-in-5 probe + +/-8 min expansion fetches far fewer GATMO files than all 320 granules
        self.assertLess(len(set(fetched_gatmo)), 180)
        # 3) Both N20 and N21 present, all 6 channels retained with lm_norm=0.0
        n20_rows = [r for r in rows if r["station_id"].startswith("ATMS_N20_")]
        n21_rows = [r for r in rows if r["station_id"].startswith("ATMS_N21_")]
        self.assertGreaterEqual(len(n20_rows), 21 * 6)
        self.assertGreaterEqual(len(n21_rows), 12 * 6)
        self.assertEqual(sorted({int(r["z_m"]) for r in rows}), [0, 1, 2, 3, 4, 5])
        self.assertTrue(all(r["land_mask"] == 0.0 for r in rows))

        # 4) Explicit max_files cap is honored when caller sets a small cap
        with tempfile.TemporaryDirectory() as td:
            _FakeH5Dataset.store = store
            with mock.patch.object(fetch_obs, "list_goes_s3_keys", side_effect=_fake_list_keys), \
                 mock.patch.object(fetch_obs, "_http_get", side_effect=_fake_http_get):
                rows_capped = fetch_obs.fetch_microwave_obs(
                    bbox,
                    cycle_utc=cyc,
                    satellites=("NOAA20",),
                    window_min=45,
                    thin_km=50.0,
                    cache_dir=Path(td),
                    dataset_cls=_FakeH5Dataset,
                    max_files=3,
                )
        # Each granule had a distinct latitude band; max_files=3 keeps at most 3 distinct latitude bands
        distinct_lats = {round(r["lat"], 2) for r in rows_capped}
        self.assertEqual(len(distinct_lats), 3)

    def test_cross_granule_50km_dedup_keeps_best_nadir_and_time(self) -> None:
        """Final cross-granule 50 km dedup collapses swath-overlap duplicates across granules and local files."""
        cyc = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
        bbox = (24.0, -163.0, 59.0, -97.0)

        # Two overlapping granules covering the exact same 50 km bin at (40.1, -145.1):
        #   - Granule A (N20, dt=0s, zen=10 deg) -> better score, MUST win!
        #   - Granule B (N21, dt=+180s, zen=38 deg) -> worse score, MUST be deduplicated away!
        t_a = cyc
        t_b = cyc + timedelta(seconds=180)
        lons = np.linspace(-145.12, -145.08, 16)
        lat_a = np.full((2, 16), 40.10, dtype=np.float64)
        lon_a = np.broadcast_to(lons[None, :], (2, 16)).copy()
        bt_a = np.full((2, 16, 22), 240.0, dtype=np.float64)
        bt_a[:, :, 0] = 192.0
        bt_a[:, :, 1] = 168.0
        bt_a[:, :, 4] = 247.0
        bt_a[:, :, 5] = 241.0
        bt_a[:, :, 15] = 212.0
        bt_a[:, :, 19] = 245.0

        bt_b = bt_a + 3.0  # Distinct Tb values so we can verify Granule A won

        gk_a = "ATMS-SDR-GEO/2026/12/28/GATMO_j01_d20261228_t0000000_e0000320_b00001_c20261228010000_noaa_ops.h5"
        sk_a = "ATMS-SDR/2026/12/28/SATMS_j01_d20261228_t0000000_e0000320_b00001_c20261228010000_noaa_ops.h5"
        gk_b = "ATMS-SDR-GEO/2026/12/28/GATMO_j02_d20261228_t0003000_e0003320_b00001_c20261228010000_noaa_ops.h5"
        sk_b = "ATMS-SDR/2026/12/28/SATMS_j02_d20261228_t0003000_e0003320_b00001_c20261228010000_noaa_ops.h5"

        keys_by_prefix = {
            ("noaa-nesdis-n20-pds", "ATMS-SDR-GEO/2026/12/28/GATMO_j01_d20261228_t00"): [gk_a],
            ("noaa-nesdis-n20-pds", "ATMS-SDR/2026/12/28/SATMS_j01_d20261228_t00"): [sk_a],
            ("noaa-nesdis-n21-pds", "ATMS-SDR-GEO/2026/12/28/GATMO_j02_d20261228_t00"): [gk_b],
            ("noaa-nesdis-n21-pds", "ATMS-SDR/2026/12/28/SATMS_j02_d20261228_t00"): [sk_b],
        }
        store = {
            f"noaa-nesdis-n20-pds_{Path(gk_a).name}": {
                "All_Data/ATMS-SDR-GEO_All/Latitude": lat_a,
                "All_Data/ATMS-SDR-GEO_All/Longitude": lon_a,
                "All_Data/ATMS-SDR-GEO_All/SatelliteZenithAngle": np.full((2, 16), 10.0),
            },
            f"noaa-nesdis-n20-pds_{Path(sk_a).name}": {
                "All_Data/ATMS-SDR_All/BrightnessTemperature": bt_a,
            },
            f"noaa-nesdis-n21-pds_{Path(gk_b).name}": {
                "All_Data/ATMS-SDR-GEO_All/Latitude": lat_a,
                "All_Data/ATMS-SDR-GEO_All/Longitude": lon_a,
                "All_Data/ATMS-SDR-GEO_All/SatelliteZenithAngle": np.full((2, 16), 38.0),
            },
            f"noaa-nesdis-n21-pds_{Path(sk_b).name}": {
                "All_Data/ATMS-SDR_All/BrightnessTemperature": bt_b,
            },
        }

        def _fake_list_keys(bucket: str, prefix: str, timeout: int = 20) -> list[str]:
            return list(keys_by_prefix.get((bucket, prefix), []))

        def _fake_http_get(url: str, timeout: int = 20) -> _FakeResp:
            host, key = url.split("://", 1)[1].split("/", 1)
            bucket = host.split(".s3.amazonaws.com", 1)[0]
            fname = Path(key).name
            return _FakeResp((f"{bucket}_{fname}" + " " * 300).encode("utf-8"), status_code=200)

        with tempfile.TemporaryDirectory() as td:
            _FakeH5Dataset.store = store
            with mock.patch.object(fetch_obs, "list_goes_s3_keys", side_effect=_fake_list_keys), \
                 mock.patch.object(fetch_obs, "_http_get", side_effect=_fake_http_get):
                rows = fetch_obs.fetch_microwave_obs(
                    bbox,
                    cycle_utc=cyc,
                    satellites=("NOAA20", "NOAA21"),
                    window_min=30,
                    thin_km=50.0,
                    cache_dir=Path(td),
                    dataset_cls=_FakeH5Dataset,
                )

        # Collapsed from 12 overlapping rows (6 N20 + 6 N21) down to exactly 6 rows (1 per channel)
        self.assertEqual(len(rows), 6)
        self.assertEqual(sorted(int(r["z_m"]) for r in rows), [0, 1, 2, 3, 4, 5])
        # Granule A (N20, zen=10 deg, time_s=0) won every channel
        self.assertTrue(all(r["station_id"].startswith("ATMS_N20_") for r in rows))
        self.assertTrue(all(abs(r["aux_param"] - 10.0) < 1e-6 for r in rows))
        self.assertTrue(all(abs(r["time_s"]) < 1e-6 for r in rows))
        by_cid = {int(r["z_m"]): r for r in rows}
        self.assertAlmostEqual(by_cid[0]["value"], 192.0, places=3)
        self.assertAlmostEqual(by_cid[4]["value"], 212.0, places=3)

        # Also verify multi-file local_files cross-granule 50 km dedup
        with tempfile.TemporaryDirectory() as td:
            f1 = Path(td) / "atms_g1.npz"
            f2 = Path(td) / "atms_g2.npz"
            np.savez(
                f1,
                Latitude=lat_a,
                Longitude=lon_a,
                SatelliteZenithAngle=np.full((2, 16), 12.0),
                BrightnessTemperature=bt_a,
            )
            np.savez(
                f2,
                Latitude=lat_a,
                Longitude=lon_a,
                SatelliteZenithAngle=np.full((2, 16), 36.0),
                BrightnessTemperature=bt_b,
            )
            local_rows = fetch_obs.fetch_microwave_obs(
                bbox, cycle_utc=cyc, local_files=[f1, f2], thin_km=50.0,
            )
        self.assertEqual(len(local_rows), 6)
        self.assertTrue(all(abs(r["aux_param"] - 12.0) < 1e-6 for r in local_rows))

        # Verify no unauthenticated live GMI/MHS downloader is invoked when ATMS is excluded
        with mock.patch.object(fetch_obs, "list_goes_s3_keys") as m_list:
            self.assertEqual(fetch_obs.fetch_microwave_obs(bbox, cycle_utc=cyc, sensors=("GMI",)), [])
            m_list.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
