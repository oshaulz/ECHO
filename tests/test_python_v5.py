"""Comprehensive offline unit tests for ECHO v5 Wave 2/3/4 Python pipeline (0 network required)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import csv
import json
from pathlib import Path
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

import calibrate_emos
import export_grib2
import fetch_drivers
import fetch_obs
import ingest_fused_radar
import run_rapid_cycle
import static_geo
import wofs_cycle
from test_gridded_da_ingest import _FakeNCDataset


class TestPythonV5Pipeline(unittest.TestCase):
    # ========================================================================
    # 1. Wave 2.2: Mesonets (Exposure QC + Buddy Check), GOES ABI Radiances,
    #    GPS-IPW & GOES AMV -> echo_obs.csv
    # ========================================================================
    def test_mesonet_exposure_qc_buddy_check_and_thinning(self) -> None:
        cyc = datetime(2026, 5, 18, 21, 0, tzinfo=timezone.utc)
        bbox = (33.0, -101.0, 38.0, -94.0)
        recs = [
            # 4 clean open OK Mesonet stations around 25 C (well-spaced > 12 km)
            {"station_id": "NRMN", "lat": 35.24, "lon": -97.48, "temp_c": 25.2, "dewp_c": 18.0, "wspd_ms": 8.0, "wdir_deg": 180.0, "pres_hpa": 1004.0, "valid_utc": "2026-05-18T20:55:00Z"},
            {"station_id": "WASH", "lat": 34.98, "lon": -97.52, "temp_c": 25.0, "dewp_c": 17.8, "wspd_ms": 7.5, "wdir_deg": 185.0, "valid_utc": "2026-05-18T20:55:00Z"},
            {"station_id": "SPEN", "lat": 35.54, "lon": -97.34, "temp_c": 24.8, "dewp_c": 17.5, "wspd_ms": 9.0, "wdir_deg": 175.0, "valid_utc": "2026-05-18T20:55:00Z"},
            {"station_id": "ELRE", "lat": 35.55, "lon": -98.04, "temp_c": 25.5, "dewp_c": 17.2, "wspd_ms": 8.2, "wdir_deg": 190.0, "valid_utc": "2026-05-18T20:55:00Z"},
            # Gross spatial outlier (+14 C above neighbors) -> MUST be rejected by buddy check!
            {"station_id": "HOT1", "lat": 35.28, "lon": -97.45, "temp_c": 39.5, "dewp_c": 17.0, "valid_utc": "2026-05-18T20:55:00Z"},
            # Poor exposure & road-only sensor -> MUST be rejected!
            {"station_id": "BAD1", "lat": 35.70, "lon": -96.50, "temp_c": 24.0, "exposure_class": "sheltered", "valid_utc": "2026-05-18T20:55:00Z"},
            {"station_id": "BAD2", "lat": 35.80, "lon": -96.40, "temp_c": 24.0, "road_sensor_only": True, "valid_utc": "2026-05-18T20:55:00Z"},
            # Sheltered station -> keeps T2m with inflated error, drops biased wind!
            {"station_id": "SHLT", "lat": 36.20, "lon": -96.20, "temp_c": 23.0, "wspd_ms": 2.0, "wdir_deg": 90.0, "sheltered": True, "valid_utc": "2026-05-18T20:55:00Z"},
        ]
        rows = fetch_obs.parse_mesonet_records(recs, bbox, network="okmesonet", cycle_utc=cyc, thin_km=12.0)
        sids = {r["station_id"] for r in rows}
        self.assertIn("OKM_NRMN", sids)
        self.assertNotIn("OKM_HOT1", sids)
        self.assertNotIn("OKM_BAD1", sids)
        self.assertNotIn("OKM_BAD2", sids)
        self.assertIn("OKM_SHLT", sids)
        shlt_types = {r["type"] for r in rows if r["station_id"] == "OKM_SHLT"}
        self.assertIn("T2m", shlt_types)
        self.assertNotIn("U10m", shlt_types)
        shlt_t = [r for r in rows if r["station_id"] == "OKM_SHLT" and r["type"] == "T2m"][0]
        nrmn_t = [r for r in rows if r["station_id"] == "OKM_NRMN" and r["type"] == "T2m"][0]
        self.assertGreater(shlt_t["error_std"], nrmn_t["error_std"])

        # RWIS exposure inflation check
        rwis_rows = fetch_obs.parse_mesonet_records(
            [{"station_id": "I35_1", "lat": 35.3, "lon": -97.5, "temp_f": 77.0, "wspd_mph": 15.0, "wdir_deg": 180.0}],
            bbox, network="rwis", cycle_utc=cyc,
        )
        rwis_u = [r for r in rwis_rows if r["type"] == "U10m"][0]
        self.assertGreaterEqual(rwis_u["error_std"], 2.0)

    def test_goes_abi_radiances_gps_ipw_and_amv_csv_format(self) -> None:
        cyc = datetime(2026, 5, 18, 21, 0, tzinfo=timezone.utc)
        bbox = (30.0, -104.0, 42.0, -88.0)

        abi_recs = [
            {"satellite": "G16", "channel": "C08", "lat": 35.1, "lon": -97.1, "bt_k": 236.4, "sat_zenith_deg": 42.0, "valid_utc": "2026-05-18T20:56:00Z"},
            {"satellite": "G16", "channel": "C09", "lat": 35.1, "lon": -97.1, "bt_k": 244.8, "sat_zenith_deg": 42.0, "valid_utc": "2026-05-18T20:56:00Z"},
            {"satellite": "G16", "channel": "C10", "lat": 35.1, "lon": -97.1, "bt_k": 254.2, "sat_zenith_deg": 42.0, "valid_utc": "2026-05-18T20:56:00Z"},
            {"satellite": "G16", "channel": "C13", "lat": 35.1, "lon": -97.1, "bt_k": 288.5, "sat_zenith_deg": 42.0, "cloud_frac": 0.6, "valid_utc": "2026-05-18T20:56:00Z"},
            # Rejected: extreme limb zenith angle > 65 deg
            {"satellite": "G16", "channel": "C08", "lat": 36.5, "lon": -98.5, "bt_k": 230.0, "sat_zenith_deg": 72.0, "valid_utc": "2026-05-18T20:56:00Z"},
            # Rejected: unphysical BT
            {"satellite": "G16", "channel": "C13", "lat": 37.5, "lon": -98.5, "bt_k": 120.0, "sat_zenith_deg": 40.0, "valid_utc": "2026-05-18T20:56:00Z"},
        ]
        abi_rows = fetch_obs.parse_goes_abi_radiance_records(abi_recs, bbox, cycle_utc=cyc)
        self.assertEqual({r["type"] for r in abi_rows}, {"BT_WV62", "BT_WV69", "BT_WV73", "BT_IR103"})
        c13 = [r for r in abi_rows if r["type"] == "BT_IR103"][0]
        self.assertGreater(c13["error_std"], 2.5)  # All-sky cloud error inflation

        # Mock HTTP for fetch_gps_ipw_obs & fetch_goes_amv_obs (QI >= 80) and write echo_obs.csv
        ipw_resp = mock.Mock(status_code=200, text="ok")
        ipw_resp.json.return_value = {"data": [
            {"station_id": "LMNO", "lat": 36.6, "lon": -97.5, "ipw_mm": 34.2, "valid_utc": "2026-05-18T20:55:00Z"},
        ]}
        amv_resp = mock.Mock(status_code=200, text="ok")
        amv_resp.json.return_value = {"data": [
            {"satellite": "G16", "lat": 35.5, "lon": -96.5, "p_hpa": 250.0, "wdir_deg": 260.0, "wspd_ms": 38.0, "qi": 88.0, "valid_utc": "2026-05-18T20:55:00Z"},
            {"satellite": "G16", "lat": 37.5, "lon": -94.5, "p_hpa": 250.0, "wdir_deg": 260.0, "wspd_ms": 38.0, "qi": 65.0, "valid_utc": "2026-05-18T20:55:00Z"},
        ]}
        with mock.patch.object(fetch_obs, "_http_get", side_effect=[ipw_resp, amv_resp]):
            ipw_rows = fetch_obs.fetch_gps_ipw_obs(bbox, cycle_utc=cyc)
            amv_rows = fetch_obs.fetch_goes_amv_obs(bbox, cycle_utc=cyc, min_qi=80.0)
        self.assertEqual(len(ipw_rows), 1)
        self.assertEqual(len(amv_rows), 2)  # QI=65 dropped; QI=88 emits U3D + V3D

        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "echo_obs.csv"
            n_a, n_h = fetch_obs.write_obs_csv(csv_p, abi_rows + ipw_rows + amv_rows, holdout_frac=0.0)
            self.assertEqual(n_a, 7)
            self.assertEqual(n_h, 0)
            with open(csv_p, "r", encoding="utf-8") as f:
                rdr = list(csv.DictReader(f))
            self.assertEqual(len(rdr), 7)
            self.assertEqual(
                list(rdr[0].keys()),
                ["station_id", "lat", "lon", "z_m", "type", "value", "error_std", "land_mask", "holdout", "time_s"],
            )

    # ========================================================================
    # 2. Wave 4.1 GEPS Multi-Member LBC Pairing + WoFS NMEP + W3.3B Smoke
    # ========================================================================
    def test_geps_multimember_lbc_pairing_and_wofs_nmep(self) -> None:
        cyc = datetime(2026, 5, 18, 0, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            manifest = fetch_drivers.build_geps_member_lbc_manifest(cyc, n_ens=16, lead_hours=[0, 3, 6], out_dir=td)
            self.assertEqual(manifest["n_ens"], 16)
            geps_ids = [m["geps_member"] for m in manifest["members"]]
            self.assertEqual(geps_ids, list(range(16)))
            self.assertIn("mbr005", manifest["members"][5]["sample_urls"][0])

            # Test injectable fetch_fn for offline per-member LBC fetching
            calls: list[tuple[str, int, int]] = []
            def _mock_fetch(driver: str, cycle_utc: datetime, lead_hr: int, raw_dir: Path, member: int = 0, timeout: int = 60) -> Path:
                calls.append((driver, lead_hr, member))
                p = Path(raw_dir) / f"geps_f{lead_hr:03d}_m{member:02d}.grib2"
                p.write_bytes(b"GRIB")
                return p

            fetched = fetch_drivers.fetch_geps_ensemble_lbcs(cyc, n_ens=4, lead_hours=[0, 3], raw_dir=Path(td) / "raw", fetch_fn=_mock_fetch)
            self.assertEqual(sorted(fetched.keys()), [0, 1, 2, 3])
            self.assertEqual(len(calls), 8)
            self.assertEqual({c[2] for c in calls}, {0, 1, 2, 3})

            # WoFS pairing & full W4.1 NMEP thresholds
            lbc_dir = Path(td) / "lbcs"
            lbc_dir.mkdir()
            for e in range(4):
                (lbc_dir / f"echo_lbc_m{e:02d}.nc").write_bytes(b"")
            paired = wofs_cycle.pair_geps_member_lbcs(4, lbc_dir)
            self.assertEqual(len(set(paired.values())), 4)
            self.assertTrue(paired[3].endswith("echo_lbc_m03.nc"))

            # Verify WoFS self-test passes cleanly
            self.assertEqual(wofs_cycle.run_self_test(), 0)

    def test_w33b_firework_and_goes_aod_viirs_frp_smoke_plume_rise(self) -> None:
        cyc = datetime(2026, 7, 15, 12, 0, tzinfo=timezone.utc)
        url = fetch_drivers.build_firework_grib_url(cyc, "PM25", "SFC", 6)
        self.assertIn("RAQDPS-FW_PM25_SFC", url)
        self.assertIn("PT006H", url)

        # FireWork PM2.5 -> q_smoke exact unit conversion: 122.5 ug/m3 / 1.225 kg/m3 = 1e-7 kg/kg
        pm = np.array([[[0.0, 122.5, -5.0]]], dtype=np.float32)
        qs_fw = fetch_drivers.build_firework_pm25_to_qsmoke(pm, rho_air=1.225)
        self.assertEqual(float(qs_fw[0, 0, 0]), 0.0)
        self.assertEqual(float(qs_fw[0, 0, 2]), 0.0)
        self.assertAlmostEqual(float(qs_fw[0, 0, 1]), 1.0e-7, places=11)

        # GOES AOD + VIIRS FRP plume-rise profile: exact AOD integral, hard cap=4.0, FRP injection > PBL
        nz, ny, nx = 24, 4, 4
        z_1d = np.linspace(150.0, 7050.0, nz)
        dz_1d = np.full(nz, 300.0)
        z_agl = np.broadcast_to(z_1d[:, None, None], (nz, ny, nx)).copy()
        dz_3d = np.broadcast_to(dz_1d[:, None, None], (nz, ny, nx)).copy()
        rho_3d = 1.225 * np.exp(-z_agl / 8500.0)
        pblh = np.full((ny, nx), 1200.0)
        aod = np.zeros((ny, nx))
        aod[0, 0] = 0.0    # Clear sky -> exact 0.0
        aod[1, 1] = 1.2    # Aged transported smoke (FRP=0 -> confined near PBL)
        aod[2, 2] = 1.2    # Active flaming fire (FRP=800 MW -> elevated plume rise > 4 km!)
        aod[3, 3] = 8.5    # Extreme AOD -> hard-capped at 4.0
        frp = np.zeros((ny, nx))
        frp[2, 2] = 800.0

        res = fetch_drivers.initialize_smoke_field(
            z_agl, pblh, goes_aod_2d=aod, viirs_frp_2d=frp, rho_3d=rho_3d, dz_3d=dz_3d, max_aod=4.0,
        )
        qs = res["q_smoke"]
        self.assertEqual(res["source"], "GOES_AOD+VIIRS_FRP")
        self.assertEqual(res["nonzero_cols"], 3)
        self.assertEqual(float(np.max(qs[:, 0, 0])), 0.0)  # Bit-exact clear sky

        # Verify column integrated AOD = sum(rho * q_smoke * dz) * 4500 matches target AOD exactly
        col_aod = np.sum(rho_3d * qs.astype(np.float64) * dz_3d, axis=0) * 4500.0
        self.assertAlmostEqual(float(col_aod[0, 0]), 0.0, places=9)
        self.assertAlmostEqual(float(col_aod[1, 1]), 1.2, places=4)
        self.assertAlmostEqual(float(col_aod[2, 2]), 1.2, places=4)
        self.assertAlmostEqual(float(col_aod[3, 3]), 4.0, places=4)  # Hard-capped!

        # Active flaming fire (2,2) must inject significant smoke above 2.5 km vs PBL-only (1,1)
        mass_aloft_aged = float(np.sum(qs[z_1d > 2500.0, 1, 1]))
        mass_aloft_fire = float(np.sum(qs[z_1d > 2500.0, 2, 2]))
        self.assertGreater(mass_aloft_fire, 5.0 * max(1.0e-12, mass_aloft_aged))

    # ========================================================================
    # 3. Wave 3.1 / 3.4: static_geo urban_frac, forest_frac, lake_depth
    # ========================================================================
    def test_static_geo_urban_forest_and_lake_depth(self) -> None:
        ny, nx = 24, 32
        lat = np.broadcast_to(np.linspace(41.5, 48.5, ny, dtype=np.float32)[:, None], (ny, nx)).copy()
        lon = np.broadcast_to(np.linspace(-90.0, -78.0, nx, dtype=np.float32)[None, :], (ny, nx)).copy()
        land_mask = np.ones((ny, nx), dtype=np.float32)
        # Lake Superior water patch (north-west) & Lake Erie water patch (south-east)
        land_mask[16:23, 2:12] = 0.0   # ~47-48.5N, 89-85W (Superior)
        land_mask[1:5, 18:28] = 0.0    # ~41.8-42.6N, 83-79W (Erie)
        urban_mask = np.zeros((ny, nx), dtype=np.float32)
        urban_mask[8:12, 22:26] = 1.0  # Metro Toronto area
        h_topo = np.where(land_mask > 0.5, 220.0, 0.0).astype(np.float32)
        # Dark forest albedo on north land, bright open cropland on south land
        alb = np.where(lat > 45.0, 0.12, 0.25).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(static_geo, "_load_or_build_na_landcover", return_value=None):
                out = static_geo.classify_na_biome_surface_params(
                    lat, lon, land_mask, h_topo, urban_mask=urban_mask, driver_albedo=alb, cache_dir=td,
                )
        for key in ("urban_frac", "forest_frac", "lake_depth"):
            self.assertIn(key, out)
            self.assertEqual(out[key].shape, (ny, nx))

        uf, ff, ld = out["urban_frac"], out["forest_frac"], out["lake_depth"]
        water = land_mask < 0.5
        land = ~water
        self.assertTrue(np.all((uf >= 0.0) & (uf <= 1.0)))
        self.assertTrue(np.all((ff >= 0.0) & (ff <= 1.0)))
        self.assertTrue(np.all(uf[water] == 0.0))
        self.assertTrue(np.all(ff[water] == 0.0))
        self.assertTrue(np.all(uf[land] + ff[land] <= 1.0001))
        self.assertGreater(float(np.max(uf[8:12, 22:26])), 0.8)
        self.assertGreater(float(np.mean(ff[(lat > 45.5) & land])), float(np.mean(ff[(lat < 43.0) & land])) + 0.2)
        self.assertTrue(np.all(ld[land] == 0.0))
        self.assertTrue(np.all((ld[water] >= 2.0) & (ld[water] <= 250.0)))
        # Deep Lake Superior must strictly exceed shallow Lake Erie!
        self.assertGreater(float(np.max(ld[16:23, 2:12])), 3.0 * float(np.max(ld[1:5, 18:28])))

    # ========================================================================
    # 4. Wave 2.3: Continuous 24/7 Cycling + Obs Fallback + Health JSON
    #    & CMRA V3.1 Support Class / ZDR Column / Guarded Prior Handoff
    # ========================================================================
    def test_continuous_cycling_obs_fallback_and_health_json(self) -> None:
        t0 = datetime(2026, 5, 18, 0, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            plan = run_rapid_cycle.build_continuous_cycle_plan(
                start_cycle=t0, n_cycles=6, cycle_interval_min=60,
                work_dir=Path(td) / "cont", cmra_prior_handoff_dir=Path(td) / "priors",
            )
            self.assertEqual(len(plan["stages"]), 6)
            self.assertTrue(plan["stages"][0]["cold_start"])
            for k in range(1, 6):
                self.assertFalse(plan["stages"][k]["cold_start"])
                self.assertEqual(plan["stages"][k]["restart_in"], plan["stages"][k - 1]["restart_out"])
                self.assertIsNotNone(plan["stages"][k]["cmra_prior_out"])

            # Graceful obs fallback: missing obs -> prior fallback -> empty header-only CSV
            prior_csv = Path(td) / "prior_obs.csv"
            fetch_obs.write_obs_csv(
                prior_csv,
                [{"station_id": "S1", "lat": 35.0, "lon": -97.0, "z_m": 2.0, "type": "T2m", "value": 295.0, "error_std": 0.9, "land_mask": 1.0, "time_s": 0.0}],
                holdout_frac=0.0,
            )
            fb1 = run_rapid_cycle.resolve_obs_with_fallback(Path(td) / "cur1.csv", prior_obs_csv=prior_csv)
            self.assertEqual(fb1["status"], "prior_fallback")
            self.assertTrue(fb1["fallback_used"])
            self.assertEqual(fb1["obs_count"], 1)

            fb2 = run_rapid_cycle.resolve_obs_with_fallback(Path(td) / "cur2.csv", prior_obs_csv=None)
            self.assertEqual(fb2["status"], "empty_fallback")
            self.assertEqual(fb2["obs_count"], 0)
            self.assertTrue((Path(td) / "cur2.csv").exists())

            hp = run_rapid_cycle.write_cycle_health_json(
                Path(td) / "cycle_health.json",
                cycle_utc="2026-05-18T00:00:00Z", domain="southern_plains_2km",
                stages_completed=[{"index": 0, "name": "cycle_000", "obs_status": "prior_fallback"}],
                total_stages=6, fallbacks=["cycle_000:prior_fallback"], status="degraded",
                last_restart_out="restart_01Z.nc", wall_time_s=42.5,
            )
            health = json.loads(hp.read_text(encoding="utf-8"))
            self.assertEqual(health["status"], "degraded")
            self.assertEqual(health["stages_completed"], 1)
            self.assertEqual(health["fallbacks_triggered"], ["cycle_000:prior_fallback"])

    def test_cmra_v31_support_class_zdr_and_guarded_prior_handoff(self) -> None:
        nz, ny, nx = 4, 8, 8
        sup = np.zeros((nz, ny, nx), dtype=np.float32)
        sup[:, 2:6, 2:6] = 2.0   # Multi-Doppler core (MUST stay 100% obs-dominated!)
        sup[:, 1:7, 0:2] = 1.0   # Single-radar gap (MAY blend ECHO prior!)
        cmra_u = np.full((nz, ny, nx), 18.0, dtype=np.float32)
        cmra_v = np.full((nz, ny, nx), 12.0, dtype=np.float32)
        echo_u = np.full((nz, ny, nx), 8.0, dtype=np.float32)
        echo_v = np.full((nz, ny, nx), 2.0, dtype=np.float32)

        u_out, v_out, st = ingest_fused_radar.blend_cmra_with_echo_prior(
            cmra_u, cmra_v, sup, echo_u, echo_v, single_radar_prior_weight=0.40,
        )
        # support_class == 2: bit-exact unchanged!
        self.assertTrue(np.array_equal(u_out[sup == 2], cmra_u[sup == 2]))
        self.assertTrue(np.array_equal(v_out[sup == 2], cmra_v[sup == 2]))
        # support_class == 1: blended 0.6 * 18 + 0.4 * 8 = 14.0
        self.assertTrue(np.allclose(u_out[sup == 1], 14.0, atol=1e-5))
        self.assertTrue(np.allclose(v_out[sup == 1], 8.0, atol=1e-5))
        # support_class == 0: masked FILL_VALUE (-9999.0)
        self.assertTrue(np.all(u_out[sup == 0] == ingest_fused_radar.FILL_VALUE))
        self.assertEqual(st["n_sup2_untouched"], int(np.sum(sup == 2)))
        self.assertEqual(st["n_sup1_blended"], int(np.sum(sup == 1)))

        # Test export_echo_wind_prior_for_cmra with synthetic NetCDF
        with tempfile.TemporaryDirectory() as td:
            src_nc = Path(td) / "echo_fcst.nc"
            dst_nc = Path(td) / "echo_prior.nc"
            with _FakeNCDataset(str(src_nc), "w") as ds:
                ds.valid_time_utc = "2026-05-18T21:15:00Z"
                ds.createDimension("z", nz)
                ds.createDimension("y", ny)
                ds.createDimension("x", nx)
                ds.createVariable("z", "f4", ("z",))[:] = np.arange(nz, dtype=np.float32) * 1000.0
                ds.createVariable("lat", "f4", ("y",))[:] = np.linspace(35.0, 36.0, ny, dtype=np.float32)
                ds.createVariable("lon", "f4", ("x",))[:] = np.linspace(-98.0, -97.0, nx, dtype=np.float32)
                ds.createVariable("u", "f4", ("z", "y", "x"))[:] = echo_u
                ds.createVariable("v", "f4", ("z", "y", "x"))[:] = echo_v
            res = ingest_fused_radar.export_echo_wind_prior_for_cmra(src_nc, dst_nc, dataset_cls=_FakeNCDataset)
            self.assertEqual(res["shape"], [nz, ny, nx])
            with _FakeNCDataset(str(dst_nc), "r") as ds:
                self.assertIn("u_bg", ds.variables)
                self.assertIn("v_bg", ds.variables)
                self.assertEqual(getattr(ds, "prior_guard_policy"), "support_class==1_only;sup>=2_obs_dominated")

    # ========================================================================
    # 5. Wave 4.2: Offline Rolling 30-60 Day EMOS / Quantile-Mapping Calibrator
    # ========================================================================
    def test_offline_emos_and_quantile_mapping_calibrator(self) -> None:
        # Built-in self-test verifies T2m Gaussian EMOS, Wind10m Truncated-Normal EMOS, and QPF QM
        self.assertEqual(calibrate_emos.run_self_test(), 0)

        # Verify rolling 30-60 day training window selection & JSON save/load roundtrip
        t_target = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
        stamps = [t_target - timedelta(days=d) for d in (90, 61, 44, 20, 1, 0, -2)]
        mask = calibrate_emos.select_rolling_window(stamps, t_target, window_days=45)
        self.assertEqual(mask.tolist(), [False, False, True, True, True, False, False])

        # Non-inverse-crime train/test split with INDEPENDENT obs & forecast errors!
        rng = np.random.default_rng(7)
        n_tr, n_te, m_ens = 600, 400, 12

        def _t2m_split(n: int) -> tuple[np.ndarray, np.ndarray]:
            lat_sig = rng.normal(290.0, 5.0, size=n)
            y = lat_sig + rng.normal(0.0, 1.5, size=n)
            x = (lat_sig + 1.8 + rng.normal(0.0, 0.9, size=n))[:, None] + rng.normal(0.0, 0.4, size=(n, m_ens))
            return x, y

        def _wind_split(n: int) -> tuple[np.ndarray, np.ndarray]:
            lat_sig = rng.gamma(3.0, 2.5, size=n)
            y = np.maximum(0.0, lat_sig + rng.normal(0.0, 1.4, size=n))
            x = np.maximum(0.0, (1.25 * lat_sig + 1.1 + rng.normal(0.0, 0.8, size=n))[:, None] + rng.normal(0.0, 0.45, size=(n, m_ens)))
            return x, y

        def _qpf_split(n: int, *, dry_biased: bool) -> tuple[np.ndarray, np.ndarray]:
            z = rng.normal(0.0, 1.0, size=n)
            o_sig = z + rng.normal(0.0, 0.5, size=n) - 0.35
            y = np.where(o_sig > 0.0, (4.0 * np.maximum(0.0, o_sig)) ** 1.35, 0.0)
            m_sig = (z + rng.normal(0.0, 0.45, size=n))[:, None] + rng.normal(0.0, 0.35, size=(n, m_ens))
            if dry_biased:
                x = np.where(m_sig > 0.70, 0.55 * (4.0 * np.maximum(0.0, m_sig - 0.70)) ** 1.35, 0.0)
            else:
                x = np.where(m_sig > -0.05, 1.65 * (4.0 * np.maximum(0.0, m_sig + 0.05)) ** 1.35 + 0.5, 0.0)
            return x, y

        t_tr_x, t_tr_y = _t2m_split(n_tr)
        t_te_x, t_te_y = _t2m_split(n_te)
        t_em = calibrate_emos.GaussianEMOS().fit(t_tr_x, t_tr_y, window_days=45)
        t_raw = calibrate_emos.spread_skill_metrics(t_te_x, t_te_y)
        t_cal = calibrate_emos.spread_skill_metrics(t_em.calibrate_members(t_te_x), t_te_y)
        self.assertLess(t_cal["fair_crps"], 0.70 * t_raw["fair_crps"])
        self.assertTrue(0.85 <= t_cal["spread_skill_ratio"] <= 1.15)

        w_tr_x, w_tr_y = _wind_split(n_tr)
        w_te_x, w_te_y = _wind_split(n_te)
        w_em = calibrate_emos.TruncatedNormalEMOS().fit(w_tr_x, w_tr_y, window_days=45)
        w_raw = calibrate_emos.spread_skill_metrics(w_te_x, w_te_y)
        w_cal = calibrate_emos.spread_skill_metrics(w_em.calibrate_members(w_te_x), w_te_y)
        self.assertLess(w_cal["fair_crps"], 0.70 * w_raw["fair_crps"])
        self.assertTrue(0.80 <= w_cal["spread_skill_ratio"] <= 1.20)

        # Out-of-sample exceedance probability & BSS check on held-out test set!
        p_raw_hi = np.mean(w_te_x >= 10.0, axis=1)
        p_cal_hi = w_em.exceedance_prob(w_te_x, threshold=10.0)
        self.assertTrue(np.all((p_cal_hi >= 0.0) & (p_cal_hi <= 1.0)))
        bss_raw = calibrate_emos.brier_skill_score(p_raw_hi, w_te_y, threshold=10.0)
        bss_cal = calibrate_emos.brier_skill_score(p_cal_hi, w_te_y, threshold=10.0)
        self.assertGreater(bss_cal, 0.35)
        self.assertGreater(bss_cal, bss_raw + 0.10)

        # Both wet-biased and dry-biased QPF out-of-sample verification (zero phantom rain on 0.0!)
        q_tr_x, q_tr_y = _qpf_split(n_tr, dry_biased=False)
        q_te_x, q_te_y = _qpf_split(n_te, dry_biased=False)
        q_qm = calibrate_emos.QuantileMappingQPF().fit(q_tr_x, q_tr_y, window_days=45)
        self.assertLess(calibrate_emos.fair_crps(q_qm.calibrate(q_te_x), q_te_y),
                        0.75 * calibrate_emos.fair_crps(q_te_x, q_te_y))
        self.assertEqual(float(q_qm.calibrate(np.array([0.0]))[0]), 0.0)

        qd_tr_x, qd_tr_y = _qpf_split(n_tr, dry_biased=True)
        qd_te_x, qd_te_y = _qpf_split(n_te, dry_biased=True)
        qd_qm = calibrate_emos.QuantileMappingQPF().fit(qd_tr_x, qd_tr_y, window_days=45)
        self.assertTrue(qd_qm.is_dry_biased)
        self.assertEqual(float(qd_qm.calibrate(np.array([0.0]))[0]), 0.0)
        self.assertLess(calibrate_emos.fair_crps(qd_qm.calibrate(qd_te_x), qd_te_y),
                        calibrate_emos.fair_crps(qd_te_x, qd_te_y))

        with tempfile.TemporaryDirectory() as td:
            jp = calibrate_emos.save_calibration_params(
                Path(td) / "emos.json", t2m_emos=t_em, wind10m_emos=w_em, qpf_qm=qd_qm,
            )
            loaded = calibrate_emos.load_calibration_params(jp)
            self.assertAlmostEqual(loaded["t2m_emos"].a, t_em.a, places=6)
            self.assertAlmostEqual(loaded["wind10m_emos"].b, w_em.b, places=6)
            self.assertTrue(loaded["qpf_qm"].is_dry_biased)
            self.assertEqual(float(loaded["qpf_qm"].calibrate(np.array([0.0]))[0]), 0.0)

    # ========================================================================
    # 6. SFE 2027: HRRR/UPP GRIB2 + .idx + R2/S3 Uploader + status.json
    # ========================================================================
    def test_export_grib2_idx_validator_status_and_r2_upload(self) -> None:
        cyc = datetime(2026, 5, 18, 0, 0, tzinfo=timezone.utc)
        ny, nx = 16, 20
        with tempfile.TemporaryDirectory() as td:
            fcst_nc = Path(td) / "echo_forecast.nc"
            out_dir = Path(td) / "grib_out"
            with _FakeNCDataset(str(fcst_nc), "w") as ds:
                ds.valid_time_utc = "2026-05-18T00:00:00Z"
                ds.dx_m = 2000.0
                ds.dy_m = 2000.0
                ds.ref_lat = 35.5
                ds.ref_lon = -95.0
                ds.truelat1 = 30.0
                ds.truelat2 = 42.0
                ds.createDimension("time", 2)
                ds.createDimension("y", ny)
                ds.createDimension("x", nx)
                ds.createVariable("time", "f8", ("time",))[:] = np.array([0.0, 3600.0])
                ds.createVariable("lat", "f4", ("y",))[:] = np.linspace(34.0, 37.0, ny, dtype=np.float32)
                ds.createVariable("lon", "f4", ("x",))[:] = np.linspace(-97.0, -93.0, nx, dtype=np.float32)
                ds.createVariable("t2m_mean", "f4", ("time", "y", "x"))[:] = np.full((2, ny, nx), 295.0, dtype=np.float32)
                ds.createVariable("u10m_mean", "f4", ("time", "y", "x"))[:] = np.linspace(-5.0, 12.0, 2 * ny * nx, dtype=np.float32).reshape(2, ny, nx)
                ds.createVariable("v10m_mean", "f4", ("time", "y", "x"))[:] = np.full((2, ny, nx), 6.5, dtype=np.float32)
                ds.createVariable("dbz_comp_pmm", "f4", ("time", "y", "x"))[:] = np.linspace(-10.0, 62.0, 2 * ny * nx, dtype=np.float32).reshape(2, ny, nx)
                ds.createVariable("precip_pmm", "f4", ("time", "y", "x"))[:] = np.linspace(0.0, 42.0, 2 * ny * nx, dtype=np.float32).reshape(2, ny, nx)
                ds.createVariable("uh_2_5_max_swath", "f4", ("time", "y", "x"))[:] = np.linspace(0.0, 165.0, 2 * ny * nx, dtype=np.float32).reshape(2, ny, nx)
                ds.createVariable("hail_diam_max_swath", "f4", ("time", "y", "x"))[:] = np.linspace(0.0, 55.0, 2 * ny * nx, dtype=np.float32).reshape(2, ny, nx)

            exported = export_grib2.export_netcdf_to_grib2(fcst_nc, out_dir, cycle_utc=cyc, dataset_cls=_FakeNCDataset)
            self.assertEqual(len(exported), 2)
            for item in exported:
                self.assertEqual(item["n_messages"], 7)
                self.assertEqual(item["variables"], ["TMP", "UGRD", "VGRD", "REFC", "MXUPHL", "APCP", "HAIL"])
                val = export_grib2.validate_grib2_file(item["grib2_path"], item["idx_path"])
                self.assertTrue(val["valid"])
                self.assertTrue(val["idx_verified"])
                self.assertEqual(val["n_messages"], 7)
                self.assertEqual(val["offsets"][0], 0)
                self.assertGreater(val["offsets"][1], 0)

            status_p = export_grib2.write_status_json(
                out_dir / "status.json",
                cycle_utc=cyc,
                exported_items=exported,
                domain="southern_plains_2km",
                bucket_url="https://r2.echo-nwp.org/20260518/00z",
            )
            st_obj = json.loads(status_p.read_text(encoding="utf-8"))
            self.assertEqual(st_obj["completed_fhrs"], [0, 1])
            self.assertEqual(st_obj["latest_fhr"], 1)
            self.assertEqual(len(st_obj["files"]), 2)
            self.assertEqual(len(st_obj["files"][0]["sha256"]), 64)

            # Verify R2/S3 uploader with mock client AND dry_run mode
            uploaded_calls: list[tuple[str, str, str, dict]] = []
            class _MockS3:
                def upload_file(self, filename: str, bucket: str, key: str, ExtraArgs: dict) -> None:
                    uploaded_calls.append((filename, bucket, key, ExtraArgs))

            files_to_up = [exported[0]["grib2_path"], exported[0]["idx_path"], status_p]
            up_res = export_grib2.upload_to_r2_s3(
                files_to_up, bucket="echo-sfe2027", key_prefix="20260518/00z", s3_client=_MockS3(),
            )
            self.assertEqual(len(up_res), 3)
            self.assertEqual(len(uploaded_calls), 3)
            self.assertEqual(uploaded_calls[0][2], "20260518/00z/echo.t00z.wrfsfcf00.grib2")
            self.assertEqual(uploaded_calls[1][3]["ContentType"], "text/plain; charset=utf-8")
            self.assertEqual(uploaded_calls[2][3]["ContentType"], "application/json")

            dry_res = export_grib2.upload_to_r2_s3(files_to_up, bucket="echo-sfe2027", dry_run=True)
            self.assertTrue(all(d["dry_run"] for d in dry_res))


if __name__ == "__main__":
    unittest.main()
