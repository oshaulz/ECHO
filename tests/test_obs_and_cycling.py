"""Offline unit tests for Phase A2: 24/7 free-troposphere obs, SST/ice cascade, 6h drivers & rapid cycling."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PREP_DIR = REPO_ROOT / "prep"
TESTS_DIR = REPO_ROOT / "tests"
sys.path.insert(0, str(PREP_DIR))
sys.path.insert(0, str(TESTS_DIR))

import echo_prep
import fetch_drivers
import fetch_obs
import run_rapid_cycle
from test_gridded_da_ingest import _FakeNCDataset


class TestObsAndCycling(unittest.TestCase):
    def test_nexrad_vad_parsing_and_rms_qc(self) -> None:
        cyc = datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc)
        levels = [
            # Valid clear-air level at 1500 m, -10 min offset, 270 deg (westerly -> U=+15, V=0)
            {"alt_m": 1500.0, "wdir_deg": 270.0, "wspd_ms": 15.0, "rms_ms": 2.0, "valid_utc": "2026-12-05T20:50:00Z"},
            # Valid high level at 9000 m, +5 min offset, 180 deg (southerly -> U=0, V=+20)
            {"alt_kft": 29.52756, "wdir_deg": 180.0, "wspd_ms": 20.0, "rms_ms": 3.0, "valid_utc": "2026-12-05T21:05:00Z"},
            # Rejected: excessive VAD RMS (>6.0 m/s)
            {"alt_m": 3000.0, "wdir_deg": 250.0, "wspd_ms": 18.0, "rms_ms": 8.5, "valid_utc": "2026-12-05T21:00:00Z"},
            # Rejected: below 500 m MSL minimum
            {"alt_m": 250.0, "wdir_deg": 180.0, "wspd_ms": 8.0, "rms_ms": 1.5, "valid_utc": "2026-12-05T21:00:00Z"},
            # Rejected: stale timestamp (>45 min)
            {"alt_m": 4000.0, "wdir_deg": 270.0, "wspd_ms": 22.0, "rms_ms": 2.0, "valid_utc": "2026-12-05T19:30:00Z"},
        ]
        rows = fetch_obs.parse_nexrad_vad_profile("KTLX", 35.333, -97.278, levels, cycle_utc=cyc)
        self.assertEqual(len(rows), 4)  # 2 valid levels x (U3D, V3D)
        u_low = [r for r in rows if r["type"] == "U3D" and abs(r["z_m"] - 1500.0) < 1.0][0]
        v_low = [r for r in rows if r["type"] == "V3D" and abs(r["z_m"] - 1500.0) < 1.0][0]
        self.assertEqual(u_low["station_id"], "VAD_KTLX")
        self.assertAlmostEqual(u_low["value"], 15.0, places=3)
        self.assertAlmostEqual(v_low["value"], 0.0, places=3)
        self.assertAlmostEqual(u_low["time_s"], -600.0, places=1)
        v_hi = [r for r in rows if r["type"] == "V3D" and r["z_m"] > 8000.0][0]
        self.assertAlmostEqual(v_hi["value"], 20.0, places=3)
        self.assertAlmostEqual(v_hi["time_s"], 300.0, places=1)

        # BUG-A2-2 regression: missing/unparseable timestamp bucket must NEVER beat a valid VAD profile
        mixed_payload = [
            {"valid": "", "alt_m": 1500.0, "wdir_deg": 90.0, "wspd_ms": 99.0, "rms_ms": 1.0},
            {"valid": "bad-ts", "alt_m": 1500.0, "wdir_deg": 90.0, "wspd_ms": 88.0, "rms_ms": 1.0},
            {"valid": "2026-12-05T20:54:00Z", "alt_m": 1500.0, "wdir_deg": 270.0, "wspd_ms": 14.0, "rms_ms": 2.0},
            {"valid": "2026-12-05T20:30:00Z", "alt_m": 1500.0, "wdir_deg": 180.0, "wspd_ms": 10.0, "rms_ms": 2.0},
        ]
        chosen = fetch_obs._select_closest_vad_levels(mixed_payload, cyc)
        self.assertEqual(len(chosen), 1)
        self.assertEqual(chosen[0]["valid"], "2026-12-05T20:54:00Z")

    def test_mask_vad_inside_gridded_radar_no_double_counting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            radar_nc = Path(td) / "fused_radar.nc"
            lat_1d = np.linspace(34.5, 36.0, 16, dtype=np.float32)
            lon_1d = np.linspace(-98.0, -96.5, 16, dtype=np.float32)
            lon2, lat2 = np.meshgrid(lon_1d, lat_1d)
            z_1d = np.array([1000.0, 3000.0, 6000.0], dtype=np.float32)

            with _FakeNCDataset(str(radar_nc), "w") as ds:
                ds.createDimension("z", 3)
                ds.createDimension("y", 16)
                ds.createDimension("x", 16)
                ds.createVariable("z", "f4", ("z",))[:] = z_1d
                ds.createVariable("lat", "f4", ("y", "x"))[:] = lat2
                ds.createVariable("lon", "f4", ("y", "x"))[:] = lon2
                sup = np.zeros((3, 16, 16), dtype=np.float32)
                sup[0:2, 4:12, 4:12] = 2.0  # Valid multi-Doppler core over central tile @ 1-3 km
                ds.createVariable("support_class", "f4", ("z", "y", "x"))[:] = sup

            obs = [
                # Inside valid 4D radar core (35.25, -97.25, 1500 m) -> MUST be excluded!
                {"station_id": "VAD_KTLX", "lat": 35.25, "lon": -97.25, "z_m": 1500.0, "type": "U3D", "value": 10.0, "error_std": 2.0, "land_mask": 1.0, "time_s": 0.0, "source": "VAD"},
                {"station_id": "VAD_KTLX", "lat": 35.25, "lon": -97.25, "z_m": 1500.0, "type": "V3D", "value": 5.0, "error_std": 2.0, "land_mask": 1.0, "time_s": 0.0, "source": "VAD"},
                # Same site aloft at 6000 m where support_class == 0 -> MUST be kept!
                {"station_id": "VAD_KTLX", "lat": 35.25, "lon": -97.25, "z_m": 6000.0, "type": "U3D", "value": 25.0, "error_std": 2.0, "land_mask": 1.0, "time_s": 0.0, "source": "VAD"},
                # Clear-air VAD site outside radar box -> MUST be kept!
                {"station_id": "VAD_KAMA", "lat": 35.23, "lon": -101.71, "z_m": 1500.0, "type": "U3D", "value": 12.0, "error_std": 2.0, "land_mask": 1.0, "time_s": 0.0, "source": "VAD"},
                # Non-VAD METAR & AMDAR inside radar box -> MUST NEVER be excluded!
                {"station_id": "METAR_KOKC", "lat": 35.25, "lon": -97.25, "z_m": 2.0, "type": "T2m", "value": 290.0, "error_std": 0.9, "land_mask": 1.0, "time_s": 0.0},
                {"station_id": "AMDAR_0001", "lat": 35.25, "lon": -97.25, "z_m": 1500.0, "type": "U3D", "value": 11.0, "error_std": 1.8, "land_mask": 1.0, "time_s": 0.0},
            ]
            filtered, n_excl = fetch_obs.mask_vad_inside_gridded_radar(obs, radar_nc, dataset_cls=_FakeNCDataset)
            self.assertEqual(n_excl, 2)
            self.assertEqual(len(filtered), 4)
            kept_ids = {(r["station_id"], r["z_m"]) for r in filtered}
            self.assertNotIn(("VAD_KTLX", 1500.0), kept_ids)
            self.assertIn(("VAD_KTLX", 6000.0), kept_ids)
            self.assertIn(("VAD_KAMA", 1500.0), kept_ids)
            self.assertIn(("METAR_KOKC", 2.0), kept_ids)
            self.assertIn(("AMDAR_0001", 1500.0), kept_ids)

    def test_acars_soundings_and_goes_amv_parsing(self) -> None:
        cyc = datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc)
        bbox = (30.0, -104.0, 42.0, -88.0)
        acars_recs = [
            {"flight_id": "DAL101", "lat": 35.4, "lon": -97.6, "alt_m": 1200.0, "p_hpa": 880.0, "temp_c": 12.0, "dewp_c": 8.0, "wdir_deg": 180.0, "wspd_ms": 14.0, "valid_utc": "2026-12-05T20:45:00Z"},
            # Within 150 m vertical thinning of 1200 m -> skipped
            {"flight_id": "DAL101", "lat": 35.4, "lon": -97.6, "alt_m": 1280.0, "temp_c": 11.5, "valid_utc": "2026-12-05T20:46:00Z"},
            # Distinct level at 3000 m with RH%
            {"flight_id": "DAL101", "lat": 35.5, "lon": -97.5, "alt_m": 3000.0, "p_hpa": 700.0, "temp_c": 2.0, "rh_pct": 60.0, "wdir_deg": 240.0, "wspd_kt": 40.0, "valid_utc": "2026-12-05T20:50:00Z"},
        ]
        ac_rows = fetch_obs.parse_acars_soundings(acars_recs, bbox, cycle_utc=cyc)
        self.assertEqual(len(ac_rows), 8)  # 2 kept levels x (T3D, Qv3D, U3D, V3D)
        self.assertEqual({r["type"] for r in ac_rows}, {"T3D", "Qv3D", "U3D", "V3D"})
        t_first = [r for r in ac_rows if r["type"] == "T3D" and abs(r["z_m"] - 1200.0) < 1.0][0]
        self.assertAlmostEqual(t_first["time_s"], -900.0, places=1)
        self.assertAlmostEqual(t_first["value"], 285.15, places=2)

        # BUG-A2-3 regression: stratospheric ICAO inverse p(z) above 11 km must match _pressure_hpa_to_msl_m
        for p_ref in (850.0, 500.0, 226.3206, 150.0, 100.0):
            z_ref = fetch_obs._pressure_hpa_to_msl_m(p_ref)
            self.assertAlmostEqual(fetch_obs._msl_m_to_pressure_hpa(z_ref), p_ref, places=3)
        # ACARS stratospheric level at 14.5 km without p_hpa must use stratospheric ~130 hPa (not clamped 226 hPa!)
        strat_ac = fetch_obs.parse_acars_soundings(
            [{"flight_id": "STRAT1", "lat": 35.0, "lon": -97.0, "alt_m": 14500.0, "temp_c": -56.5, "dewp_c": -70.0}],
            bbox,
            cycle_utc=cyc,
        )
        qv_strat = [r for r in strat_ac if r["type"] == "Qv3D"][0]["value"]
        p_exp_pa = fetch_obs._msl_m_to_pressure_hpa(14500.0) * 100.0
        self.assertLess(p_exp_pa, 14000.0)
        self.assertAlmostEqual(qv_strat, fetch_obs.dewpoint_to_qv(-70.0, p_exp_pa), places=7)

        # GOES AMV: 2 vectors in same 0.75 deg bin ([-95.25, -94.5)) -> keeps highest QI (92 > 84), drops low QI (60)
        amv_recs = [
            {"satellite": "G16", "lat": 36.1, "lon": -95.2, "p_hpa": 300.0, "wdir_deg": 270.0, "wspd_ms": 42.0, "qi": 84.0, "valid_utc": "2026-12-05T20:50:00Z"},
            {"satellite": "G16", "lat": 36.2, "lon": -95.1, "p_hpa": 300.0, "wdir_deg": 270.0, "wspd_ms": 48.0, "qi": 92.0, "valid_utc": "2026-12-05T20:55:00Z"},
            {"satellite": "G16", "lat": 38.0, "lon": -92.0, "p_hpa": 500.0, "wdir_deg": 250.0, "wspd_ms": 25.0, "qi": 60.0, "valid_utc": "2026-12-05T21:00:00Z"},
        ]
        amv_rows = fetch_obs.parse_goes_amv_records(amv_recs, bbox, cycle_utc=cyc, min_qi=80.0, thin_deg=0.75)
        self.assertEqual(len(amv_rows), 2)  # 1 winning superob x (U3D, V3D)
        u_amv = [r for r in amv_rows if r["type"] == "U3D"][0]
        self.assertAlmostEqual(u_amv["value"], 48.0, places=2)
        self.assertTrue(8500.0 < u_amv["z_m"] < 9600.0)  # 300 hPa ~ 9164 m MSL
        self.assertAlmostEqual(u_amv["time_s"], -300.0, places=1)

    def test_metar_ceilometer_sky_cover_and_gps_ipw(self) -> None:
        bbox = (30.0, -104.0, 46.0, -75.0)
        cyc = datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc)
        raw_metars = [
            # Overcast ceiling at 2000 ft (~609.6 m) after FEW at 1000 ft
            {"icaoId": "KOKC", "lat": 35.39, "lon": -97.60, "clouds": [{"cover": "FEW", "base": 1000}, {"cover": "OVC", "base": 2000}], "obsTime": cyc.timestamp()},
            # Confirmed clear sky (IEM format)
            {"icaoId": "KAMA", "lat": 35.22, "lon": -101.70, "skyc1": "CLR", "skyl1": "M", "obsTime": cyc.timestamp()},
            # ECCC SWOB-ML format broken ceiling
            {"station_id": "CYYZ", "lat": 43.68, "lon": -79.63, "cld_amt_code": "BKN", "cld_base_hgt": 1400.0, "time_s": -120.0},
        ]
        ceil_obs = fetch_obs.extract_clear_sky_ceilometer_obs(raw_metars, bbox, cycle_utc=cyc)
        self.assertEqual(len(ceil_obs), 3)
        by_id = {c["station_id"]: c for c in ceil_obs}
        self.assertAlmostEqual(by_id["CEIL_KOKC"]["ceil_m"], 2000.0 * 0.3048, places=2)
        self.assertFalse(by_id["CEIL_KOKC"]["is_clear_sky"])
        self.assertEqual(by_id["CEIL_KOKC"]["sky_cover"], "OVC")
        self.assertTrue(by_id["CEIL_KAMA"]["is_clear_sky"])
        self.assertIsNone(by_id["CEIL_KAMA"]["ceil_m"])
        self.assertAlmostEqual(by_id["CEIL_CYYZ"]["ceil_m"], 1400.0, places=2)

        ipw = fetch_obs.parse_gps_ipw_records(
            [
                {"station_id": "OKLM", "lat": 35.2, "lon": -97.4, "ipw_mm": 28.4, "valid_utc": "2026-12-05T20:55:00Z"},
                {"station_id": "BAD1", "lat": 35.2, "lon": -97.4, "ipw_mm": 150.0, "valid_utc": "2026-12-05T21:00:00Z"},
            ],
            bbox,
            cycle_utc=cyc,
        )
        self.assertEqual(len(ipw), 1)
        self.assertEqual(ipw[0]["type"], "PWAT")
        self.assertAlmostEqual(ipw[0]["value"], 28.4, places=2)

        # Ceil / ClrSky standard 10-col echo_obs.csv row builder
        cloud_rows = fetch_obs.build_cloud_obs_rows(raw_metars, bbox, cycle_utc=cyc)
        self.assertEqual(len(cloud_rows), 3)
        by_cid = {r["station_id"]: r for r in cloud_rows}
        self.assertEqual(by_cid["CEIL_KOKC"]["type"], "Ceil")
        self.assertAlmostEqual(by_cid["CEIL_KOKC"]["value"], 2000.0 * 0.3048, places=2)
        self.assertEqual(by_cid["CEIL_KAMA"]["type"], "ClrSky")
        self.assertAlmostEqual(by_cid["CEIL_KAMA"]["value"], 1.0, places=3)
        self.assertEqual(by_cid["CEIL_CYYZ"]["type"], "Ceil")
        self.assertAlmostEqual(by_cid["CEIL_CYYZ"]["value"], 1400.0, places=2)

    def test_goes_glm_fed_proxy_dbz_and_radar_gap_merge(self) -> None:
        z_lvls = np.array([1000.0, 2000.0, 5000.0, 7000.0, 10000.0, 13000.0], dtype=np.float32)
        fed = np.zeros((4, 4), dtype=np.float32)
        fed[1, 1] = 10.0   # 28 + 10*log10(10) = 38.0 dBZ (radar gap cell)
        fed[2, 2] = 500.0  # clamped to 52.0 dBZ (radar-covered cell)
        fed[0, 0] = 0.5    # below min_fed=1.0 -> ignored

        z2d, z3d = fetch_obs.parse_glm_fed_grid(fed, z_lvls, lcl_m=1500.0, cloud_top_m=11500.0, min_fed=1.0)
        self.assertAlmostEqual(float(z2d[1, 1]), 38.0, places=3)
        self.assertAlmostEqual(float(z2d[2, 2]), 52.0, places=3)
        self.assertLess(float(z2d[0, 0]), -9000.0)
        # Below z_base=1500 m (k=0) and above z_top=11500 m (k=5) must remain -9999
        self.assertLess(float(z3d[0, 1, 1]), -9000.0)
        self.assertLess(float(z3d[5, 1, 1]), -9000.0)
        # Peak near mid-profile (z=6500 m -> k=3 at 7000 m is ~0.99 * 38 dBZ)
        self.assertGreater(float(z3d[3, 1, 1]), 37.0)

        # Merge into radar 3D: (1,1) is radar-gap (-9999), (2,2) has valid radar 20 dBZ
        radar = np.full((6, 4, 4), -9999.0, dtype=np.float32)
        radar[:, 2, 2] = 20.0
        temp_k = np.full((6, 4, 4), 280.0, dtype=np.float32)
        temp_k[3, :, :] = 255.0  # -18 C charging zone at k=3 only
        lat2, lon2 = np.meshgrid(np.linspace(34.0, 37.0, 4), np.linspace(-98.0, -95.0, 4), indexing="ij")

        merged, pseudo = fetch_obs.merge_glm_proxy_into_radar_3d(
            radar, z3d, z_levels_m=z_lvls, temp_k_3d=temp_k, lat_2d=lat2, lon_2d=lon2, stride=1, time_s=-120.0,
        )
        # Radar gap (1,1) filled cleanly at k=1..4
        self.assertAlmostEqual(float(merged[3, 1, 1]), float(z3d[3, 1, 1]), places=3)
        # Radar-covered (2,2) untouched outside charging zone (k=1,2,4 remain 20.0 dBZ), primed ONLY in -10..-25 C (k=3)
        self.assertAlmostEqual(float(merged[2, 2, 2]), 20.0, places=3)
        self.assertGreater(float(merged[3, 2, 2]), 50.0)
        # Pseudo-obs emitted strictly for radar-gap cell (1,1) with sigma=7.5 dBZ, NEVER for covered (2,2)
        self.assertTrue(len(pseudo) >= 2)
        self.assertTrue(all(r["type"] == "RadarDBZ" and r["error_std"] == 7.5 and r["station_id"] == "GLM_001_001" for r in pseudo))
        self.assertTrue(all(r["time_s"] == -120.0 for r in pseudo))

    def test_sst_ice_cascade_and_fresh_6h_driver_selection(self) -> None:
        cyc = datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc)
        # 4x4 mixed domain: row 0 ocean (RIOPS), row 1 ocean (RTG fallback), row 2 Great Lakes (GLSEA), row 3 land
        lat = np.array([[30.0]*4, [35.0]*4, [44.0]*4, [40.0]*4], dtype=np.float32)
        lon = np.array([[-85.0]*4, [-70.0]*4, [-82.5]*4, [-95.0]*4], dtype=np.float32)
        land_mask = np.array([[0.0]*4, [0.0]*4, [0.0]*4, [1.0]*4], dtype=np.float32)
        base_sst = np.full((4, 4), 280.0, dtype=np.float32)
        base_ice = np.zeros((4, 4), dtype=np.float32)

        riops_mask = np.zeros((4, 4), dtype=bool); riops_mask[0, :] = True
        riops_sst = np.where(riops_mask, 295.0, base_sst).astype(np.float32)
        riops_ice = np.where(riops_mask, 0.25, 0.0).astype(np.float32)

        rtg_mask = np.zeros((4, 4), dtype=bool); rtg_mask[1, :] = True
        rtg_sst = np.where(rtg_mask, 290.0, base_sst).astype(np.float32)
        rtg_ice = np.where(rtg_mask, 0.05, 0.0).astype(np.float32)

        glsea_mask = np.zeros((4, 4), dtype=bool); glsea_mask[2, :] = True
        glsea_sst = np.where(glsea_mask, 279.2, base_sst).astype(np.float32)

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(fetch_drivers, "fetch_riops_sst_ice", return_value=(riops_sst, riops_ice, riops_mask)), \
             mock.patch.object(fetch_drivers, "fetch_rtg_ostia_sst_ice", return_value=(rtg_sst, rtg_ice, rtg_mask)), \
             mock.patch.object(fetch_drivers, "fetch_glsea_sst", return_value=(glsea_sst, glsea_mask)):
            sst_out, ice_out, prov = fetch_drivers.fetch_highres_sst_ice_cascade(
                cyc, lat, lon, land_mask, Path(td), base_sst, base_ice, is_continental=False,
            )
        self.assertEqual(prov["riops_cells"], 4)
        self.assertEqual(prov["rtg_ostia_cells"], 4)
        self.assertEqual(prov["glsea_cells"], 4)
        self.assertEqual(prov["driver_fallback_cells"], 0)
        self.assertEqual(prov["sources"], ["RIOPS_1_12deg", "NOAA_RTG_OSTIA", "GLSEA_1p3km"])
        self.assertAlmostEqual(float(sst_out[0, 0]), 295.0, places=2)
        self.assertAlmostEqual(float(sst_out[1, 0]), 290.0, places=2)
        self.assertAlmostEqual(float(sst_out[2, 0]), 279.2, places=2)
        self.assertAlmostEqual(float(sst_out[3, 0]), 280.0, places=2)  # Land untouched
        self.assertAlmostEqual(float(ice_out[0, 0]), 0.25, places=3)
        self.assertAlmostEqual(float(ice_out[3, 0]), 0.0, places=3)    # Land ice == 0

        # Sub-hourly explicit driver brackets (RDPS 6h & GDPS 12h) — no auto model-hopping
        br_rdps = echo_prep.resolve_driver_subhourly_bracket("rdps", datetime(2026, 12, 5, 20, 30, tzinfo=timezone.utc))
        self.assertEqual(br_rdps, (datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc), 2, 3, 0.5))
        br_gdps = echo_prep.resolve_driver_subhourly_bracket("gdps", datetime(2026, 12, 5, 20, 30, tzinfo=timezone.utc))
        self.assertEqual(br_gdps, (datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc), 6, 9, 2.5 / 3.0))
        self.assertFalse(hasattr(fetch_drivers, "select_fresh_driver"))

    def test_rapid_cycle_orchestrator_dry_run_dag_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            plan_json = Path(td) / "plan_ens16.json"
            proc = subprocess.run(
                [
                    sys.executable, str(PREP_DIR / "run_rapid_cycle.py"),
                    "--domain", "southern_plains_2km",
                    "--target-cycle", "2026-12-05T21:00:00Z",
                    "--spinup-hours", "3",
                    "--handhold-minutes", "60",
                    "--handhold-step-min", "15",
                    "--forecast-hours", "6",
                    "--n-ens", "16",
                    "--driver", "gdps",
                    "--gridded-da", str(Path(td) / "raw_4d.nc"),
                    "--work-dir", str(Path(td) / "run_ens16"),
                    "--plan-json", str(plan_json),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("DRY-RUN", proc.stdout)
            plan = json.loads(plan_json.read_text(encoding="utf-8"))
            stages = plan["stages"]
            # 2 hourly cycles (18->19, 19->20) + 4 x 15-min hand-holding (20:00..21:00) + 1 free forecast = 7 stages
            self.assertEqual(len(stages), 7)
            self.assertEqual(plan["meta"]["driver"], "gdps")
            self.assertEqual(plan["meta"]["driver_lead_offset_h"], 6)
            self.assertTrue(all("--driver" in s["prep_cmd"] and "gdps" in s["prep_cmd"] for s in stages))
            with self.assertRaises(ValueError):
                run_rapid_cycle.build_rapid_cycle_plan(
                    target_cycle=datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc),
                    driver="auto",
                )
            self.assertTrue(stages[0]["cold_start"])
            self.assertEqual([s["phase"] for s in stages], [
                "hourly_cycle", "hourly_cycle",
                "handhold_15m", "handhold_15m", "handhold_15m", "handhold_15m",
                "free_forecast",
            ])
            # Exact restart chain across all 7 stages
            for k in range(1, len(stages)):
                self.assertEqual(stages[k]["restart_in"], stages[k - 1]["restart_out"])
                self.assertIsNotNone(stages[k]["restart_in"])
            # Hand-holding legs have --lh-iau-radar & --minutes 15; default 3D-cycling omits --obs-4d (zero double-assim)
            for hh in stages[2:6]:
                self.assertTrue(hh["lh_iau_enabled"])
                self.assertIn("--lh-iau-radar", hh["echo_cmd"])
                self.assertIn("--obs", hh["echo_cmd"])
                self.assertNotIn("--obs-4d", hh["echo_cmd"])
                self.assertEqual(hh["duration_min"], 15)
            # Final free forecast at T-0 MUST NOT carry --lh-iau-radar, MUST carry --gridded-da & --hours 6
            fcst = stages[-1]
            self.assertTrue(fcst["is_free_forecast"])
            self.assertFalse(fcst["lh_iau_enabled"])
            self.assertNotIn("--lh-iau-radar", fcst["echo_cmd"])
            self.assertIn("--gridded-da", fcst["echo_cmd"])
            self.assertIn("--hours", fcst["echo_cmd"])
            self.assertIsNone(fcst["restart_out"])

            # BUG-A2-1 regression: --use-obs-4d must NEVER pass the same file to --obs and --obs-4d,
            # and must omit --obs on the subsequent stage whose t=0 obs were assimilated by previous --obs-4d!
            plan_4d = run_rapid_cycle.build_rapid_cycle_plan(
                target_cycle=datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc),
                spinup_hours=2,
                handhold_minutes=60,
                n_ens=16,
                driver="rdps",
                use_obs_4d=True,
                work_dir=Path(td) / "run_4d",
            )
            st4 = plan_4d["stages"]
            # Cold start assimilates t_start via --obs AND records (t_start, t_start+60m] via distinct --obs-4d
            self.assertIsNotNone(st4[0]["obs_t0_csv"])
            self.assertIsNotNone(st4[0]["obs_4d_csv"])
            self.assertNotEqual(st4[0]["obs_t0_csv"], st4[0]["obs_4d_csv"])
            for s in st4[1:]:
                # Every subsequent stage had its valid_dt obs assimilated at end of previous leg -> NO --obs!
                self.assertIsNone(s["obs_t0_csv"])
                self.assertNotIn("--obs", s["echo_cmd"])
            # Verify time_s shifting helper filters strictly into (0, duration_s]
            src_obs = Path(td) / "end_obs.csv"
            dst_obs = Path(td) / "leg_4d_obs.csv"
            src_obs.write_text(
                "station_id,lat,lon,z_m,type,value,error_std,land_mask,holdout,time_s\n"
                "ST1,35.0,-97.0,2.0,T2m,290.0,0.9,1.0,0,-300.0\n"   # 10 min into 15-min leg -> kept (600.0)
                "ST2,35.0,-97.0,2.0,T2m,291.0,0.9,1.0,0,0.0\n"      # exact leg end -> kept (900.0)
                "ST3,35.0,-97.0,2.0,T2m,292.0,0.9,1.0,0,-1200.0\n"  # before leg start -> dropped
                "ST4,35.0,-97.0,2.0,T2m,293.0,0.9,1.0,0,120.0\n",   # after leg end -> dropped
                encoding="utf-8",
            )
            n_w = run_rapid_cycle.shift_obs_csv_for_4d_leg(src_obs, dst_obs, 900.0)
            self.assertEqual(n_w, 2)
            shifted_txt = dst_obs.read_text(encoding="utf-8")
            self.assertIn("600.00", shifted_txt)
            self.assertIn("900.00", shifted_txt)
            self.assertNotIn("ST3", shifted_txt)
            self.assertNotIn("ST4", shifted_txt)

            # Deterministic n_ens=1 plan must enable --det-3dvar and omit --obs-4d
            det_plan = run_rapid_cycle.build_rapid_cycle_plan(
                target_cycle=datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc),
                spinup_hours=2,
                handhold_minutes=60,
                n_ens=1,
                driver="gdps",
                work_dir=Path(td) / "run_det",
            )
            self.assertEqual(det_plan["meta"]["driver"], "gdps")
            for st in det_plan["stages"]:
                self.assertIn("--det-3dvar", st["echo_cmd"])
                self.assertNotIn("--obs-4d", st["echo_cmd"])

    def test_pass1_audit_regressions_gdps_lbc_wofs_and_glm_nan(self) -> None:
        # BUG-PY-1: Whole-hour non-3-hourly GDPS/GEPS cycles (19:00Z, 20:00Z) must bracket cleanly
        br19 = echo_prep.resolve_driver_subhourly_bracket("gdps", datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc))
        self.assertIsNotNone(br19)
        assert br19 is not None
        self.assertEqual(br19[:3], (datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc), 6, 9))
        self.assertAlmostEqual(br19[3], 1.0 / 3.0, places=6)

        br20 = echo_prep.resolve_driver_subhourly_bracket("gdps", datetime(2026, 12, 5, 20, 0, tzinfo=timezone.utc))
        self.assertIsNotNone(br20)
        assert br20 is not None
        self.assertEqual(br20[:3], (datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc), 6, 9))
        self.assertAlmostEqual(br20[3], 2.0 / 3.0, places=6)

        # Exact 3-hourly GDPS and whole-hour RDPS/GFS still return None
        self.assertIsNone(echo_prep.resolve_driver_subhourly_bracket("gdps", datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc)))
        self.assertIsNone(echo_prep.resolve_driver_subhourly_bracket("gdps", datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc)))
        self.assertIsNone(echo_prep.resolve_driver_subhourly_bracket("rdps", datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc)))

        # BUG-PY-2: 1-hour legs with --lbc-step 3 must ALWAYS emit >= 2 bracketing LBC slices
        self.assertEqual(echo_prep.compute_lbc_lead_hours("gdps", 1, 3), [0, 3])
        self.assertEqual(echo_prep.compute_lbc_lead_hours("rdps", 1, 3), [0, 3])
        self.assertEqual(echo_prep.compute_lbc_lead_hours("gdps", 1, 1), [0, 3])
        self.assertEqual(echo_prep.compute_lbc_lead_hours("gdps", 6, 3), [0, 3, 6])
        self.assertEqual(echo_prep.compute_lbc_lead_hours("gdps", 7, 3), [0, 3, 6, 9])

        # BUG-PY-3: wofs_cycle.py must emit valid echo run flags (--members-mode all, --lbc)
        import io
        import contextlib
        import wofs_cycle

        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                wofs_cycle.run_wofs_cycling(
                    echo_bin="/bin/echo",
                    init_nc="echo_init.nc",
                    out_dir=td,
                    n_cycles=1,
                    lbc_nc="echo_lbc.nc",
                    dry_run=True,
                )
            cmd_out = buf.getvalue()
            self.assertIn("--members-mode all", cmd_out)
            self.assertIn("--lbc echo_lbc.nc", cmd_out)
            self.assertNotIn("--save-members", cmd_out)
            self.assertNotIn("--lbc-dir", cmd_out)

        # GLM polish: 2D NaN lcl_m / cloud_top_m must fall back cleanly without dropping lightning
        z_lvls = np.array([1000.0, 5000.0, 9000.0], dtype=np.float32)
        fed = np.array([[10.0, 0.0], [0.0, 10.0]], dtype=np.float32)
        lcl_2d = np.array([[np.nan, 1600.0], [1600.0, 1600.0]], dtype=np.float32)
        ctop_2d = np.array([[np.nan, 10000.0], [10000.0, np.nan]], dtype=np.float32)
        _, z3d = fetch_obs.parse_glm_fed_grid(fed, z_lvls, lcl_m=lcl_2d, cloud_top_m=ctop_2d)
        self.assertTrue(np.isfinite(z3d[1, 0, 0]) and float(z3d[1, 0, 0]) > 25.0)
        self.assertTrue(np.isfinite(z3d[1, 1, 1]) and float(z3d[1, 1, 1]) > 25.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
