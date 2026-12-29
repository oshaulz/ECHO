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
import echo_prep
import export_grib2
import fetch_drivers
import fetch_obs
import fetch_surface_analysis
import grid as echo_grid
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
        self.assertEqual({r["type"] for r in abi_rows}, {"ABI_WV62", "ABI_WV69", "ABI_WV73", "ABI_IR103"})
        c13 = [r for r in abi_rows if r["type"] == "ABI_IR103"][0]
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
                [
                    "station_id", "lat", "lon", "z_m", "type", "value", "error_std",
                    "land_mask", "holdout", "time_s", "quality", "aux_param",
                ],
            )
            abi_c13 = [r for r in rdr if r["type"] == "ABI_IR103"][0]
            self.assertAlmostEqual(float(abi_c13["aux_param"]), 42.0, places=2)
            amv_u = [r for r in rdr if r["type"] == "U3D"][0]
            self.assertAlmostEqual(float(amv_u["quality"]), 88.0, places=2)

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

    # ========================================================================
    # 7. Tier 2.1: write_echo_init v5 static geo + stamp_v5_static_geo helper
    # ========================================================================
    def test_echo_prep_write_echo_init_v5_static_geo_and_stamp_helper(self) -> None:
        cyc = datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc)
        preset = echo_grid.GridPreset(
            name="tiny_v5_test",
            nx=12, ny=10, nz=6,
            dx=2000.0, dy=2000.0, z_top=18000.0, dz_stretch=1.5,
            ref_lat=35.5, ref_lon=-97.0, truelat1=30.0, truelat2=42.0,
        )
        coords = echo_grid.build_grid_coords(preset)
        ny, nx, nz = preset.ny, preset.nx, preset.nz
        land_mask = np.ones((ny, nx), dtype=np.float32)
        land_mask[0:3, 0:4] = 0.0  # Boundary-connected ocean corner -> lake_depth MUST be 0.0 m
        land_mask[6:9, 7:10] = 0.0  # Enclosed inland lake -> lake_depth MUST be >= 2.0 m
        h_topo = np.where(land_mask > 0.5, 350.0, 0.0).astype(np.float32)
        urban_mask = np.zeros((ny, nx), dtype=np.float32)
        urban_mask[5:7, 3:6] = 1.0
        albedo = np.where(land_mask > 0.5, 0.16, 0.08).astype(np.float32)
        soil_avail = np.where(land_mask > 0.5, 0.45, 1.0).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(static_geo, "_load_or_build_na_landcover", return_value=None):
                v5 = echo_prep.derive_v5_static_geo_fields(
                    coords["lat"], coords["lon"], land_mask, h_topo,
                    geo={"urban_mask": urban_mask, "albedo_land": albedo, "soil_avail": soil_avail},
                    cycle_utc=cyc, cache_dir=td,
                )
            for k in ("gvf", "forest_frac", "urban_frac", "lake_depth", "soil_type"):
                self.assertIn(k, v5)
                self.assertEqual(v5[k].shape, (ny, nx))

            water = land_mask < 0.5
            land = ~water
            ocean_corner = np.zeros((ny, nx), dtype=bool)
            ocean_corner[0:3, 0:4] = True
            inland_lake = np.zeros((ny, nx), dtype=bool)
            inland_lake[6:9, 7:10] = True
            self.assertTrue(np.all(v5["gvf"][water] == 0.0))
            self.assertTrue(np.all((v5["gvf"][land] >= 0.0) & (v5["gvf"][land] <= 1.0)))
            self.assertTrue(np.all(v5["forest_frac"][water] == 0.0))
            self.assertTrue(np.all(v5["urban_frac"][water] == 0.0))
            self.assertTrue(np.all(v5["forest_frac"][land] + v5["urban_frac"][land] <= 1.0001))
            self.assertTrue(np.all(v5["lake_depth"][land] == 0.0))
            self.assertTrue(np.all(v5["lake_depth"][ocean_corner] == 0.0))
            self.assertTrue(np.all(v5["lake_depth"][inland_lake] >= 2.0))
            self.assertTrue(np.all(v5["soil_type"][water] == 0.0))
            self.assertTrue(np.all((v5["soil_type"][land] >= 1.0) & (v5["soil_type"][land] <= 12.0)))

            # Fixed-SST ocean contract: caller-supplied lake_depth == 0.0 on water MUST stay 0.0 (FLake-lite OFF)
            mixed_ld = np.zeros((ny, nx), dtype=np.float32)
            mixed_ld[0, 0] = 0.0    # Fixed-SST ocean cell -> must remain 0.0!
            mixed_ld[1, 1] = 18.0   # Inland lake cell -> preserved in [2, 250] m
            v5_ocean = echo_prep.derive_v5_static_geo_fields(
                coords["lat"], coords["lon"], land_mask, h_topo,
                geo={"forest_frac": v5["forest_frac"], "urban_frac": v5["urban_frac"], "lake_depth": mixed_ld},
                cycle_utc=cyc, cache_dir=td,
            )
            self.assertEqual(float(v5_ocean["lake_depth"][0, 0]), 0.0)
            self.assertAlmostEqual(float(v5_ocean["lake_depth"][1, 1]), 18.0, places=3)

            # Verify write_echo_init writes all 5 v5 static geo fields into NetCDF
            init_nc = Path(td) / "echo_init.nc"
            fields = {
                "u": np.zeros((nz, ny, nx), dtype=np.float32),
                "v": np.zeros((nz, ny, nx), dtype=np.float32),
                "theta": np.full((nz, ny, nx), 300.0, dtype=np.float32),
                "qv": np.full((nz, ny, nx), 0.008, dtype=np.float32),
                "h_topo": h_topo,
                "land_mask": land_mask,
                "albedo_land": albedo,
                "soil_avail": soil_avail,
                "day_of_year": 339.0,
                "utc_hour": 21.0,
                "valid_time_utc": "2026-12-05T21:00:00Z",
                "source_model": "TEST_GDPS",
                **v5,
            }
            echo_prep.write_echo_init(init_nc, preset, fields, dataset_cls=_FakeNCDataset)
            with _FakeNCDataset(str(init_nc), "r") as ds:
                for k in ("gvf", "forest_frac", "urban_frac", "lake_depth", "soil_type"):
                    self.assertIn(k, ds.variables)
                    self.assertEqual(ds.variables[k][:].shape, (ny, nx))

            # Verify stamp_v5_static_geo stamps all 5 v5 fields onto a legacy init file lacking them
            legacy_nc = Path(td) / "legacy_echo_init.nc"
            legacy_fields = {k: v for k, v in fields.items() if k not in ("gvf", "forest_frac", "urban_frac", "lake_depth", "soil_type")}
            echo_prep.write_echo_init(legacy_nc, preset, legacy_fields, dataset_cls=_FakeNCDataset)
            with _FakeNCDataset(str(legacy_nc), "r") as ds:
                self.assertNotIn("gvf", ds.variables)
            with mock.patch.object(static_geo, "_load_or_build_na_landcover", return_value=None):
                stamp_info = echo_prep.stamp_v5_static_geo(legacy_nc, cache_dir=td, dataset_cls=_FakeNCDataset)
            self.assertEqual(stamp_info["variables"], ["forest_frac", "gvf", "lake_depth", "soil_type", "urban_frac"])
            with _FakeNCDataset(str(legacy_nc), "r") as ds:
                for k in ("gvf", "forest_frac", "urban_frac", "lake_depth", "soil_type"):
                    self.assertIn(k, ds.variables)
                    self.assertEqual(ds.variables[k][:].shape, (ny, nx))

    # ========================================================================
    # 8. Tier 2.2: echo_prep Wave-2 obs wiring (rows.extend(ipw) + mesonet + ABI)
    # ========================================================================
    def test_echo_prep_wave2_obs_wiring_ipw_mesonets_and_abi(self) -> None:
        cyc = datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc)
        bbox = (32.0, -101.0, 38.0, -93.0)
        fake_ipw = [{"station_id": "GPS_LMNO", "lat": 36.6, "lon": -97.5, "z_m": 310.0, "type": "PWAT", "value": 24.5, "error_std": 1.5, "land_mask": 1.0, "time_s": 0.0}]
        fake_meso = [{"station_id": "OKM_NRMN", "lat": 35.24, "lon": -97.48, "z_m": 2.0, "type": "T2m", "value": 288.0, "error_std": 0.85, "land_mask": 1.0, "time_s": -120.0}]
        fake_abi = [{"station_id": "ABI_G19_C08_00001", "lat": 35.5, "lon": -96.5, "z_m": 0.0, "type": "ABI_WV62", "value": 235.2, "error_std": 1.6, "land_mask": 1.0, "time_s": -60.0}]

        with mock.patch.object(echo_prep, "fetch_gps_ipw_obs", return_value=fake_ipw) as m_ipw, \
             mock.patch.object(echo_prep, "fetch_mesonet_obs", return_value=fake_meso) as m_meso, \
             mock.patch.object(echo_prep, "fetch_goes_abi_radiance_obs", return_value=fake_abi) as m_abi:
            rows = echo_prep.collect_wave2_obs(
                bbox, cyc, fetch_gps_ipw=True, fetch_mesonets=True, fetch_goes_abi=True,
            )
        m_ipw.assert_called_once()
        m_meso.assert_called_once()
        m_abi.assert_called_once()
        self.assertEqual(len(rows), 3)
        self.assertEqual({r["type"] for r in rows}, {"PWAT", "T2m", "ABI_WV62"})

        # Fault tolerance: an exception in one source must not drop GPS-IPW or ABI rows
        with mock.patch.object(echo_prep, "fetch_gps_ipw_obs", return_value=fake_ipw), \
             mock.patch.object(echo_prep, "fetch_mesonet_obs", side_effect=RuntimeError("network down")), \
             mock.patch.object(echo_prep, "fetch_goes_abi_radiance_obs", return_value=fake_abi):
            rows_partial = echo_prep.collect_wave2_obs(
                bbox, cyc, fetch_gps_ipw=True, fetch_mesonets=True, fetch_goes_abi=True,
            )
        self.assertEqual({r["type"] for r in rows_partial}, {"PWAT", "ABI_WV62"})

    # ========================================================================
    # 9. Tier 2.2: AWS S3 GOES-16/18/19 ABI-L2-CMIPC & ABI-L2-DMWC fetchers
    # ========================================================================
    def test_goes_s3_url_builders_listing_and_abi_cmi_dmw_decode(self) -> None:
        cyc = datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc)
        bbox_sp = (31.0, -102.0, 40.0, -88.0)
        bbox_west = (32.0, -124.0, 48.0, -110.0)

        self.assertEqual(fetch_obs.select_goes_s3_buckets(bbox_sp), ("noaa-goes19", "noaa-goes16", "noaa-goes18"))
        self.assertEqual(fetch_obs.select_goes_s3_buckets(bbox_west), ("noaa-goes18", "noaa-goes19", "noaa-goes16"))
        bbox_na = (20.0, -140.0, 68.0, -50.0)
        # Full Disk is now default for all domains (with graceful CONUS fallback)
        self.assertEqual(fetch_obs.select_goes_s3_products("ABI-L2-CMIP", bbox_sp), ("ABI-L2-CMIPF", "ABI-L2-CMIPC"))
        self.assertEqual(fetch_obs.select_goes_s3_products("ABI-L2-CMIP", bbox_na), ("ABI-L2-CMIPF", "ABI-L2-CMIPC"))
        self.assertEqual(fetch_obs.select_goes_s3_products("ABI-L2-DMW", bbox_na), ("ABI-L2-DMWF", "ABI-L2-DMWC"))
        # Continental NA fuses BOTH GOES-East and GOES-West; regional single-hemisphere uses single group
        self.assertEqual(
            fetch_obs.select_goes_s3_bucket_groups(bbox_na),
            (fetch_obs.GOES_S3_EAST_GROUP, fetch_obs.GOES_S3_WEST_GROUP),
        )
        self.assertEqual(
            fetch_obs.select_goes_s3_bucket_groups(bbox_sp),
            (fetch_obs.GOES_S3_BUCKETS_EAST,),
        )
        # Overlap thinning must pick lower-zenith GOES-West over limb GOES-East despite small scan offset
        fused = fetch_obs.parse_goes_abi_radiance_records(
            [
                {"channel": "C13", "satellite": "G19", "lat": 49.2, "lon": -123.1, "bt_k": 265.0, "sat_zenith_deg": 63.5, "time_s": 0.0},
                {"channel": "C13", "satellite": "G18", "lat": 49.2, "lon": -123.1, "bt_k": 266.2, "sat_zenith_deg": 48.0, "time_s": 240.0},
            ],
            bbox_na,
            cycle_utc=cyc,
        )
        self.assertEqual(len(fused), 1)
        self.assertTrue(fused[0]["station_id"].startswith("ABI_G18_C13_"))
        self.assertAlmostEqual(fused[0]["aux_param"], 48.0, places=2)
        cmi_pref = fetch_obs.build_goes_s3_prefix("ABI-L2-CMIPC", cyc)
        dmw_pref = fetch_obs.build_goes_s3_prefix("ABI-L2-DMWC", cyc)
        self.assertEqual(cmi_pref, "ABI-L2-CMIPC/2026/339/21/OR_ABI-L2-CMIPC-")
        self.assertEqual(dmw_pref, "ABI-L2-DMWC/2026/339/21/OR_ABI-L2-DMWC-")
        url = fetch_obs.build_goes_s3_object_url("noaa-goes19", cmi_pref + "M6C08_G19_s20263392101170_e20263392103540_c20263392104000.nc")
        self.assertTrue(url.startswith("https://noaa-goes19.s3.amazonaws.com/ABI-L2-CMIPC/2026/339/21/"))

        # Verify PUG GRS80 (x, y) -> (lat, lon, sat_zenith_deg): exact 0 deg zenith at nadir!
        lat0, lon0, zen0 = fetch_obs._goes_abi_xy_to_latlon_zenith(
            np.array([0.0]), np.array([0.0]),
            {"longitude_of_projection_origin": -75.0},
        )
        self.assertAlmostEqual(float(lat0[0, 0]), 0.0, places=4)
        self.assertAlmostEqual(float(lon0[0, 0]), -75.0, places=4)
        self.assertAlmostEqual(float(zen0[0, 0]), 0.0, places=3)

        # Mock S3 ListObjectsV2 XML + NetCDF download for ABI-L2-CMIPC (C08) & ABI-L2-DMWC (C08)
        with tempfile.TemporaryDirectory() as td:
            cmi_key = cmi_pref + "M6C08_G19_s20263392101170_e20263392103540_c20263392104000.nc"
            dmw_key = dmw_pref + "M6C08_G19_s20263392101170_e20263392103540_c20263392104000.nc"
            cache_d = Path(td) / "goes_cache"
            cache_d.mkdir()
            cmi_nc = cache_d / Path(cmi_key).name
            dmw_nc = cache_d / Path(dmw_key).name
            # Pre-populate in-memory _FakeNCDataset + >256-byte sentinel files so fetch reads them directly
            cmi_nc.write_bytes(b"NC" * 200)
            dmw_nc.write_bytes(b"NC" * 200)

            with _FakeNCDataset(str(cmi_nc), "w") as ds:
                ds.createDimension("y", 3)
                ds.createDimension("x", 3)
                # Scan angles pointing near Southern Plains (~35N, ~-95W from GOES-East -75W)
                ds.createVariable("x", "f8", ("x",))[:] = np.array([-0.045, -0.040, -0.035])
                ds.createVariable("y", "f8", ("y",))[:] = np.array([0.092, 0.097, 0.102])
                ds.createVariable("CMI", "f4", ("y", "x"))[:] = np.full((3, 3), 236.5, dtype=np.float32)
                pv = ds.createVariable("goes_imager_projection", "i4", ())
                pv.longitude_of_projection_origin = -75.0
                pv.semi_major_axis = 6378137.0
                pv.semi_minor_axis = 6356752.31414
                pv.perspective_point_height = 35786023.0
                pv.ncattrs = lambda: ("longitude_of_projection_origin", "semi_major_axis", "semi_minor_axis", "perspective_point_height")

            with _FakeNCDataset(str(dmw_nc), "w") as ds:
                ds.createDimension("nmeasures", 2)
                ds.createVariable("lat", "f4", ("nmeasures",))[:] = np.array([35.5, 36.2], dtype=np.float32)
                ds.createVariable("lon", "f4", ("nmeasures",))[:] = np.array([-96.5, -94.0], dtype=np.float32)
                ds.createVariable("pressure", "f4", ("nmeasures",))[:] = np.array([300.0, 500.0], dtype=np.float32)
                ds.createVariable("wind_speed", "f4", ("nmeasures",))[:] = np.array([35.0, 22.0], dtype=np.float32)
                ds.createVariable("wind_direction", "f4", ("nmeasures",))[:] = np.array([270.0, 180.0], dtype=np.float32)
                ds.createVariable("DQF", "f4", ("nmeasures",))[:] = np.array([0.0, 1.0], dtype=np.float32)  # 2nd rejected

            xml_cmi = mock.Mock(status_code=200, text=f"<ListBucketResult><Contents><Key>{cmi_key}</Key></Contents></ListBucketResult>")
            xml_dmw = mock.Mock(status_code=200, text=f"<ListBucketResult><Contents><Key>{dmw_key}</Key></Contents></ListBucketResult>")

            with mock.patch.object(fetch_obs, "_http_get", return_value=xml_cmi):
                abi_s3_rows = fetch_obs.fetch_goes_abi_radiance_obs(
                    bbox_sp, cycle_utc=cyc, channels=("C08",), pixel_stride=1,
                    cache_dir=cache_d, dataset_cls=_FakeNCDataset,
                )
            self.assertGreaterEqual(len(abi_s3_rows), 1)
            self.assertEqual(abi_s3_rows[0]["type"], "ABI_WV62")
            self.assertAlmostEqual(abi_s3_rows[0]["value"], 236.5, places=1)

            with mock.patch.object(fetch_obs, "_http_get", return_value=xml_dmw):
                amv_s3_rows = fetch_obs.fetch_goes_amv_obs(
                    bbox_sp, cycle_utc=cyc, channels=("C08",),
                    cache_dir=cache_d, dataset_cls=_FakeNCDataset,
                )
            self.assertEqual(len(amv_s3_rows), 2)  # 1 good vector (DQF=0) -> U3D + V3D
            u_s3 = [r for r in amv_s3_rows if r["type"] == "U3D"][0]
            self.assertAlmostEqual(u_s3["value"], 35.0, places=2)

            # Graceful fallback to JSON when S3 returns 0 keys
            empty_xml = mock.Mock(status_code=200, text="<ListBucketResult></ListBucketResult>")
            json_fb = mock.Mock(status_code=200, text="ok")
            json_fb.json.return_value = {"data": [
                {"satellite": "G16", "lat": 35.5, "lon": -96.5, "p_hpa": 300.0, "wdir_deg": 270.0, "wspd_ms": 30.0, "qi": 90.0, "valid_utc": "2026-12-05T20:55:00Z"},
            ]}
            def _s3_empty_then_json(url: str, params: dict | None = None, **kw) -> mock.Mock:
                return empty_xml if "s3.amazonaws.com" in url else json_fb

            with mock.patch.object(fetch_obs, "_http_get", side_effect=_s3_empty_then_json):
                amv_fb = fetch_obs.fetch_goes_amv_obs(
                    bbox_sp, cycle_utc=cyc, channels=("C08",), dataset_cls=_FakeNCDataset,
                )
            self.assertEqual(len(amv_fb), 2)

    # ========================================================================
    # 10. Tier 2.3: run_rapid_cycle.py v5 CLI flags assembly
    # ========================================================================
    def test_rapid_cycle_v5_cli_flags_assembly(self) -> None:
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            plan_json = Path(td) / "plan_v5.json"
            proc = subprocess.run(
                [
                    sys.executable, str(PREP_DIR / "run_rapid_cycle.py"),
                    "--domain", "southern_plains_2km",
                    "--target-cycle", "2026-12-05T21:00:00Z",
                    "--spinup-hours", "2",
                    "--handhold-minutes", "30",
                    "--handhold-step-min", "15",
                    "--forecast-hours", "6",
                    "--n-ens", "10",
                    "--driver", "gdps",
                    "--gridded-da", str(Path(td) / "raw_4d.nc"),
                    "--ls-blend-alpha", "0.25",
                    "--caldas-soil-da",
                    "--lh-iau-radar-end",
                    "--surface-v5",
                    "--cmra-sup1-blend",
                    "--enable-spp",
                    "--hybrid-envar", "0.75",
                    "--varbc-file", "auto",
                    "--spec-nudge-tau", "3600",
                    "--fetch-gps-ipw",
                    "--fetch-mesonets",
                    "--fetch-goes-abi",
                    "--work-dir", str(Path(td) / "v5_run"),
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
            # 2h spinup with 30m handhold -> 90m (60m + 30m) hourly + 2x15m handhold + 1 free forecast = 5 stages
            self.assertEqual(len(stages), 5)

            cold = stages[0]
            self.assertTrue(cold["cold_start"])
            self.assertNotIn("--ls-blend-alpha", cold["echo_cmd"])  # Cold start has no restart_in!
            for flag in ("--caldas-soil-da", "--surface-v5", "--enable-spp", "--hybrid-envar", "--varbc-file", "--spec-nudge-tau"):
                self.assertIn(flag, cold["echo_cmd"])
            for pflag in ("--fetch-gps-ipw", "--fetch-mesonets", "--fetch-goes-abi"):
                self.assertIn(pflag, cold["prep_cmd"])

            # Warm hourly & handhold stages must carry --ls-blend-alpha 0.25
            for st in stages[1:]:
                idx_ls = st["echo_cmd"].index("--ls-blend-alpha")
                self.assertEqual(st["echo_cmd"][idx_ls + 1], "0.25")
                idx_hyb = st["echo_cmd"].index("--hybrid-envar")
                self.assertEqual(st["echo_cmd"][idx_hyb + 1], "0.75")
                idx_sn = st["echo_cmd"].index("--spec-nudge-tau")
                self.assertEqual(st["echo_cmd"][idx_sn + 1], "3600")
                idx_vbc = st["echo_cmd"].index("--varbc-file")
                self.assertTrue(st["echo_cmd"][idx_vbc + 1].endswith("varbc_state.json"))

            # Handhold legs MUST carry --lh-iau-radar-end pointing to next stage's mrms_goes.nc
            for hh in stages[2:4]:
                self.assertTrue(hh["lh_iau_enabled"])
                self.assertIn("--lh-iau-radar-end", hh["echo_cmd"])
                self.assertIsNotNone(hh["lh_iau_radar_end_nc"])
                self.assertTrue(hh["lh_iau_radar_end_nc"].endswith("mrms_goes.nc"))

            # Final free forecast: NO --lh-iau-radar-end, YES --gridded-da & --cmra-sup1-blend
            fcst = stages[-1]
            self.assertNotIn("--lh-iau-radar-end", fcst["echo_cmd"])
            self.assertIn("--gridded-da", fcst["echo_cmd"])
            self.assertIn("--cmra-sup1-blend", fcst["echo_cmd"])

    # ========================================================================
    # 11. Tier 2.2: ABI/IPW CSV type parity with C++ load_obs_csv
    # ========================================================================
    def test_abi_and_ipw_csv_type_parity_with_cpp_parser(self) -> None:
        cyc = datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc)
        bbox = (30.0, -104.0, 42.0, -88.0)
        abi_rows = fetch_obs.parse_goes_abi_radiance_records(
            [
                {"channel": "C08", "lat": 35.0, "lon": -97.0, "bt_k": 235.0, "sat_zenith_deg": 35.0},
                {"channel": "C09", "lat": 35.0, "lon": -97.0, "bt_k": 245.0, "sat_zenith_deg": 35.0},
                {"channel": "C10", "lat": 35.0, "lon": -97.0, "bt_k": 255.0, "sat_zenith_deg": 35.0},
                {"channel": "C13", "lat": 35.0, "lon": -97.0, "bt_k": 285.0, "sat_zenith_deg": 35.0},
            ],
            bbox, cycle_utc=cyc,
        )
        ipw_rows = fetch_obs.parse_gps_ipw_records(
            [{"station_id": "LMNO", "lat": 36.6, "lon": -97.5, "ipw_mm": 31.0}],
            bbox, cycle_utc=cyc,
        )
        # Must match C++ parse_obs_type() tokens in src/io/real_case_io.cpp!
        self.assertEqual({r["type"] for r in abi_rows}, {"ABI_WV62", "ABI_WV69", "ABI_WV73", "ABI_IR103"})
        self.assertEqual({r["type"] for r in ipw_rows}, {"PWAT"})

    # ========================================================================
    # 12. v5.2 Council Fixes: Historical Mesonet Gate, OKM F->C, IEM "valid",
    #     12-col CSV, METAR/SWOB Psfc, Ocean lake_depth=0, Urban Stamp,
    #     GDPS Cold Soil Moisture Floor, and --boost-manifest Schema
    # ========================================================================
    def test_v52_historical_mesonet_gate_okm_f_to_c_and_iem_valid_ts(self) -> None:
        bbox = (33.0, -101.0, 38.0, -94.0)
        # (a) Historical hindcast (> 2 h from now) MUST skip all live-only mesonet feeds with 0 HTTP calls!
        hist_cyc = datetime(2025, 12, 5, 0, 0, tzinfo=timezone.utc)
        with mock.patch.object(fetch_obs, "_http_get", side_effect=AssertionError("live endpoint must not be called")) as m_get:
            rows_hist = fetch_obs.fetch_mesonet_obs(bbox, cycle_utc=hist_cyc)
        self.assertEqual(rows_hist, [])
        m_get.assert_not_called()

        # (b1) OKM current.csv.txt: 34 F -> +1.11 C (274.26 K, NEVER +34 C = 307.15 K!), missing -999 dropped
        now_cyc = datetime.now(timezone.utc).replace(second=0, microsecond=0)
        okm_ts = now_cyc - timedelta(minutes=5)
        okm_csv = (
            "STID,LAT,LON,ELEV,YEAR,MONTH,DAY,HOUR,MINUTE,TAIR,TDEW,WSPD,WDIR,PRES\n"
            f"NRMN,35.24,-97.48,357,{okm_ts.year},{okm_ts.month},{okm_ts.day},{okm_ts.hour},{okm_ts.minute},34.0,28.0,5.0,180.0,1012.0\n"
            f"STALE,35.50,-97.20,350,2020,1,1,0,0,34.0,28.0,5.0,180.0,1012.0\n"
            f"MISS,35.70,-97.00,340,{okm_ts.year},{okm_ts.month},{okm_ts.day},{okm_ts.hour},{okm_ts.minute},-999,-999,-999,-999,-999\n"
        )
        okm_recs = fetch_obs.parse_okm_current_csv(okm_csv)
        self.assertEqual(len(okm_recs), 3)
        self.assertAlmostEqual(okm_recs[0]["temp_c"], (34.0 - 32.0) * 5.0 / 9.0, places=4)
        self.assertAlmostEqual(okm_recs[0]["dewp_c"], (28.0 - 32.0) * 5.0 / 9.0, places=4)
        self.assertIsNone(okm_recs[2]["temp_c"])

        okm_rows = fetch_obs.parse_mesonet_records(okm_recs, bbox, network="okmesonet", cycle_utc=now_cyc, max_age_s=1800.0)
        okm_sids = {r["station_id"] for r in okm_rows}
        self.assertIn("OKM_NRMN", okm_sids)
        self.assertNotIn("OKM_STALE", okm_sids)  # Stale OKM timestamp MUST be rejected!
        t2m_nrmn = [r for r in okm_rows if r["station_id"] == "OKM_NRMN" and r["type"] == "T2m"][0]
        self.assertAlmostEqual(t2m_nrmn["value"], 273.15 + (34.0 - 32.0) * 5.0 / 9.0, places=3)
        self.assertLess(t2m_nrmn["value"], 276.0)  # Must NEVER be 307.15 K (+34 C)!
        self.assertAlmostEqual(t2m_nrmn["time_s"], -300.0, places=1)

        # Verify live fetch_mesonet_obs passes through OKM F->C properly when within 2h of now
        okm_resp = mock.Mock(status_code=200, text=okm_csv)
        with mock.patch.object(fetch_obs, "_http_get", return_value=okm_resp):
            live_okm = fetch_obs.fetch_mesonet_obs(bbox, cycle_utc=now_cyc, networks=("okmesonet",))
        live_t = [r for r in live_okm if r["type"] == "T2m"]
        self.assertEqual(len(live_t), 1)
        self.assertAlmostEqual(live_t[0]["value"], 274.2611, places=2)

        # (b2) IEM RWIS "valid" timestamp parsed accurately & stale / malformed rows rejected
        cyc = datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc)
        rwis_recs = [
            {"station": "OK01", "lat": 35.30, "lon": -97.50, "tmpf": 41.0, "dwpf": 32.0, "sknt": 10.0, "drct": 180.0, "valid": "2026-12-04T23:50:00Z"},
            {"station": "OK02", "lat": 35.80, "lon": -97.10, "tmpf": 20.0, "valid": "2026-12-23T17:15:00Z"},  # 18 days stale -> REJECT!
            {"station": "OK03", "lat": 36.10, "lon": -96.80, "tmpf": 41.0, "valid": "not-a-timestamp"},      # Malformed -> REJECT!
        ]
        rwis_rows = fetch_obs.parse_mesonet_records(rwis_recs, bbox, network="rwis", cycle_utc=cyc, max_age_s=1800.0)
        rwis_sids = {r["station_id"] for r in rwis_rows}
        self.assertEqual(rwis_sids, {"RWIS_OK01"})
        rwis_t = [r for r in rwis_rows if r["type"] == "T2m"][0]
        self.assertAlmostEqual(rwis_t["time_s"], -600.0, places=1)
        self.assertAlmostEqual(rwis_t["value"], 278.15, places=2)

    def test_v52_obs_csv_12col_quality_aux_and_metar_swob_psfc(self) -> None:
        cyc = datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc)
        bbox = (30.0, -105.0, 50.0, -70.0)

        # (c) write_obs_csv preserves 12-column schema (quality col 10, aux_param col 11) matching C++ load_obs_csv
        abi_rows = fetch_obs.parse_goes_abi_radiance_records(
            [{"satellite": "G19", "channel": "C13", "lat": 35.5, "lon": -97.5, "bt_k": 284.2, "sat_zenith_deg": 47.35, "valid_utc": "2026-12-04T23:55:00Z"}],
            bbox, cycle_utc=cyc,
        )
        amv_rows = fetch_obs.parse_goes_amv_records(
            [{"satellite": "G19", "lat": 36.0, "lon": -96.0, "p_hpa": 300.0, "wdir_deg": 270.0, "wspd_ms": 34.0, "qi": 91.5, "sigma_z_m": 450.0, "valid_utc": "2026-12-04T23:50:00Z"}],
            bbox, cycle_utc=cyc, min_qi=80.0,
        )
        plain_row = [{"station_id": "METAR_KOKC", "lat": 35.39, "lon": -97.60, "z_m": 395.0, "type": "Psfc", "value": 97120.0, "error_std": 80.0, "land_mask": 1.0, "time_s": -120.0}]
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "obs_12col.csv"
            fetch_obs.write_obs_csv(csv_p, abi_rows + amv_rows + plain_row, holdout_frac=0.0)
            with open(csv_p, "r", encoding="utf-8") as f:
                raw_lines = [ln.strip().split(",") for ln in f if ln.strip()]
            self.assertEqual(len(raw_lines[0]), 12)
            self.assertEqual(raw_lines[0][10], "quality")
            self.assertEqual(raw_lines[0][11], "aux_param")
            by_type = {ln[4]: ln for ln in raw_lines[1:]}
            self.assertAlmostEqual(float(by_type["ABI_IR103"][10]), 100.0, places=2)
            self.assertAlmostEqual(float(by_type["ABI_IR103"][11]), 47.35, places=2)
            self.assertAlmostEqual(float(by_type["U3D"][10]), 91.5, places=2)
            self.assertAlmostEqual(float(by_type["U3D"][11]), 450.0, places=1)
            self.assertAlmostEqual(float(by_type["Psfc"][10]), 100.0, places=2)
            self.assertAlmostEqual(float(by_type["Psfc"][11]), 0.0, places=2)

        # (d) METAR (both altim hPa/inHg and slp fallback) and ECCC SWOB (stn_pres + mslp fallback) emit Psfc with z_m = elev_m
        metar_payload = [
            {"icaoId": "KOKC", "lat": 35.39, "lon": -97.60, "elev": 395.0, "altim": 1018.5, "temp": 4.0, "dewp": -1.0, "wspd": 10, "wdir": 180, "obsTime": cyc.timestamp() - 120},
            {"icaoId": "KDEN", "lat": 39.86, "lon": -104.67, "elevation": 1655.0, "altim": 30.12, "temp": -2.0, "dewp": -6.0, "wspd": 8, "wdir": 350, "obsTime": cyc.timestamp() - 60},
            {"icaoId": "KORD", "lat": 41.98, "lon": -87.90, "elev_m": 205.0, "slp": 1020.0, "temp": 1.0, "dewp": -3.0, "wspd": 12, "wdir": 270, "obsTime": cyc.timestamp() - 180},
        ]
        metar_resp = mock.Mock(status_code=200, text="ok")
        metar_resp.json.return_value = metar_payload
        with mock.patch.object(fetch_obs, "_http_get", return_value=metar_resp):
            metar_rows = fetch_obs.fetch_us_metar_obs((34.0, -105.0, 43.0, -86.0), cycle_utc=cyc)
        metar_psfc = {r["station_id"]: r for r in metar_rows if r["type"] == "Psfc"}
        self.assertEqual(set(metar_psfc.keys()), {"METAR_KOKC", "METAR_KDEN", "METAR_KORD"})
        self.assertAlmostEqual(metar_psfc["METAR_KOKC"]["z_m"], 395.0, places=1)
        self.assertTrue(95000.0 <= metar_psfc["METAR_KOKC"]["value"] <= 99000.0)
        self.assertAlmostEqual(metar_psfc["METAR_KDEN"]["z_m"], 1655.0, places=1)
        self.assertTrue(81000.0 <= metar_psfc["METAR_KDEN"]["value"] <= 86000.0)
        self.assertAlmostEqual(metar_psfc["METAR_KORD"]["z_m"], 205.0, places=1)
        self.assertTrue(98000.0 <= metar_psfc["METAR_KORD"]["value"] <= 101000.0)

        swob_payload = {"features": [
            {
                "geometry": {"coordinates": [-79.63, 43.68]},
                "properties": {
                    "msc_id-value": "6158731", "date_tm-value": "2026-12-04T23:55:00Z",
                    "stn_elev-value": 173.4, "air_temp": -1.5, "air_temp-qa": 100,
                    "stn_pres": 99.45, "stn_pres-uom": "kPa", "stn_pres-qa": 100,
                },
            },
            {
                "geometry": {"coordinates": [-73.74, 45.47, 36.0]},
                "properties": {
                    "msc_id-value": "7025251", "date_tm-value": "2026-12-04T23:55:00Z",
                    "air_temp": -3.0, "air_temp-qa": 100,
                    "mslp": 1018.0, "mslp-uom": "hPa", "mslp-qa": 100,
                },
            },
        ]}
        swob_resp = mock.Mock(status_code=200, text="ok")
        swob_resp.json.return_value = swob_payload
        with mock.patch.object(fetch_obs, "_http_get", return_value=swob_resp):
            swob_rows = fetch_obs.fetch_eccc_swob((41.0, -85.0, 48.0, -70.0), cycle_utc=cyc)
        swob_psfc = {r["station_id"]: r for r in swob_rows if r["type"] == "Psfc"}
        self.assertEqual(set(swob_psfc.keys()), {"SWOB_6158731", "SWOB_7025251"})
        self.assertAlmostEqual(swob_psfc["SWOB_6158731"]["z_m"], 173.4, places=1)
        self.assertAlmostEqual(swob_psfc["SWOB_6158731"]["value"], 99450.0, places=1)
        self.assertAlmostEqual(swob_psfc["SWOB_7025251"]["z_m"], 36.0, places=1)
        self.assertTrue(101000.0 <= swob_psfc["SWOB_7025251"]["value"] <= 101700.0)

        # Verify SWOB GeoMet pagination follows `next` links across pages + IEM covers PE/YT/NT/NU/MX
        p1 = mock.Mock(status_code=200, text="ok")
        p1.json.return_value = {
            "features": [swob_payload["features"][0]],
            "links": [{"rel": "next", "href": "https://api.weather.gc.ca/collections/swob-realtime/items?offset=5000"}],
        }
        p2 = mock.Mock(status_code=200, text="ok")
        p2.json.return_value = {"features": [swob_payload["features"][1]], "links": []}
        with mock.patch.object(fetch_obs, "_http_get", side_effect=[p1, p2]):
            paged = fetch_obs.fetch_eccc_swob((41.0, -85.0, 48.0, -70.0), cycle_utc=cyc)
        self.assertEqual({r["station_id"] for r in paged if r["type"] == "T2m"}, {"SWOB_6158731", "SWOB_7025251"})
        iem_nets = {n[0] for n in fetch_obs._IEM_ASOS_NETWORKS}
        self.assertTrue({"PE_ASOS", "YT_ASOS", "NT_ASOS", "NU_ASOS", "MX_ASOS"}.issubset(iem_nets))

        # Verify NOAA MADIS URL builder + NetCDF parser (DD QC, CWOP exclusion, 15km thinning, 3D ACARS)
        self.assertIn(
            "/archive/2026/12/05/LDAD/mesonet/netCDF/20261205_0000.gz",
            fetch_obs.build_madis_netcdf_url("mesonet", cyc, archive=True),
        )
        self.assertIn(
            "/point/acars/netcdf/20261205_0000.gz",
            fetch_obs.build_madis_netcdf_url("acars", cyc, archive=False),
        )
        with tempfile.TemporaryDirectory() as td:
            m_nc = Path(td) / "madis_meso.nc"
            with _FakeNCDataset(str(m_nc), "w") as ds:
                ds.createDimension("recNum", 3)
                ds.createVariable("latitude", "f4", ("recNum",))[:] = np.array([35.2, 35.21, 36.0], dtype=np.float32)
                ds.createVariable("longitude", "f4", ("recNum",))[:] = np.array([-97.4, -97.41, -96.5], dtype=np.float32)
                ds.createVariable("elevation", "f4", ("recNum",))[:] = np.array([360.0, 360.0, 250.0], dtype=np.float32)
                ds.createVariable("observationTime", "f8", ("recNum",))[:] = np.array([cyc.timestamp() - 60, cyc.timestamp() - 30, cyc.timestamp() - 120])
                ds.createVariable("temperature", "f4", ("recNum",))[:] = np.array([280.0, 281.0, 279.0], dtype=np.float32)
                ds.createVariable("temperatureDD", "S1", ("recNum",))[:] = np.array([b"V", b"V", b"Q"])  # 3rd QC-rejected!
                ds.createVariable("dewpoint", "f4", ("recNum",))[:] = np.array([276.0, 276.5, 275.0], dtype=np.float32)
                ds.createVariable("dewpointDD", "S1", ("recNum",))[:] = np.array([b"V", b"V", b"Q"])
                ds.createVariable("stationPressure", "f4", ("recNum",))[:] = np.array([97200.0, 97210.0, 98500.0], dtype=np.float32)
                ds.createVariable("stationPressureDD", "S1", ("recNum",))[:] = np.array([b"V", b"V", b"V"])
                ds.createVariable("stationId", "U8", ("recNum",))[:] = np.array(["NRMN", "CWOP1", "BAD1"])
                ds.createVariable("dataProvider", "U12", ("recNum",))[:] = np.array(["MesoWest", "APRSWXNET", "MesoWest"])
            with _FakeNCDataset(str(m_nc), "r") as ds:
                meso_rows = fetch_obs.parse_madis_netcdf_dataset(ds, "mesonet", (33.0, -100.0, 38.0, -94.0), cyc)
            # CWOP1 excluded by exclude_cwop=True; BAD1 T/Td rejected by DD='Q' (only Psfc DD='V' survives)
            t2m_sids = {r["station_id"] for r in meso_rows if r["type"] == "T2m"}
            self.assertEqual(t2m_sids, {"MESO_NRMN"})

            a_nc = Path(td) / "madis_acars.nc"
            with _FakeNCDataset(str(a_nc), "w") as ds:
                ds.createDimension("recNum", 2)
                ds.createVariable("latitude", "f4", ("recNum",))[:] = np.array([35.5, 35.51], dtype=np.float32)
                ds.createVariable("longitude", "f4", ("recNum",))[:] = np.array([-97.0, -97.01], dtype=np.float32)
                ds.createVariable("altitude", "f4", ("recNum",))[:] = np.array([5000.0, 5050.0], dtype=np.float32)
                ds.createVariable("altitudeDD", "S1", ("recNum",))[:] = np.array([b"S", b"S"])
                ds.createVariable("timeObs", "f8", ("recNum",))[:] = np.array([cyc.timestamp() - 300, cyc.timestamp() - 30])
                ds.createVariable("temperature", "f4", ("recNum",))[:] = np.array([255.0, 256.0], dtype=np.float32)
                ds.createVariable("temperatureDD", "S1", ("recNum",))[:] = np.array([b"S", b"S"])
                ds.createVariable("windDir", "f4", ("recNum",))[:] = np.array([270.0, 270.0], dtype=np.float32)
                ds.createVariable("windDirDD", "S1", ("recNum",))[:] = np.array([b"S", b"S"])
                ds.createVariable("windSpeed", "f4", ("recNum",))[:] = np.array([30.0, 32.0], dtype=np.float32)
                ds.createVariable("windSpeedDD", "S1", ("recNum",))[:] = np.array([b"S", b"S"])
                ds.createVariable("waterVaporMR", "f4", ("recNum",))[:] = np.array([0.002, 0.0025], dtype=np.float32)
            with _FakeNCDataset(str(a_nc), "r") as ds:
                acars_rows = fetch_obs.parse_madis_netcdf_dataset(ds, "acars", (33.0, -100.0, 38.0, -94.0), cyc)
            # 3D-thinned to single closest-time aircraft point with T3D, Qv3D, U3D, V3D
            self.assertEqual({r["type"] for r in acars_rows}, {"T3D", "Qv3D", "U3D", "V3D"})
            t3d = [r for r in acars_rows if r["type"] == "T3D"][0]
            self.assertAlmostEqual(t3d["value"], 256.0, places=1)

    def test_v52_lake_depth_ocean_zero_z0_oro_halved_and_urban_stamp(self) -> None:
        # (e) Boundary-connected ocean (including deep >12-cell ocean interior!) MUST be strictly 0.0 m;
        # enclosed inland lakes MUST stay > 2.0 m!
        ny, nx = 32, 40
        lat = np.broadcast_to(np.linspace(38.0, 49.0, ny, dtype=np.float32)[:, None], (ny, nx)).copy()
        lon = np.broadcast_to(np.linspace(-92.0, -68.0, nx, dtype=np.float32)[None, :], (ny, nx)).copy()
        land_mask = np.ones((ny, nx), dtype=np.float32)
        land_mask[:, 24:] = 0.0        # Large Atlantic ocean touching east/north/south borders (>15 cells wide)
        land_mask[20:28, 3:14] = 0.0   # Enclosed Lake Superior interior
        land_mask[8:13, 8:15] = 0.0    # Enclosed inland lake
        h_topo = np.where(land_mask > 0.5, 250.0, 0.0).astype(np.float32)

        ld = static_geo.estimate_lake_depth_2d(lat, lon, land_mask, h_topo=h_topo)
        self.assertTrue(np.all(ld[:, 24:] == 0.0))           # Ocean = EXACT 0.0 m (no deep_ocean=120!)
        self.assertTrue(np.all(ld[land_mask >= 0.5] == 0.0)) # Land = EXACT 0.0 m
        self.assertTrue(np.all(ld[20:28, 3:14] > 2.0))       # Enclosed Lake Superior > 2 m
        self.assertTrue(np.all(ld[8:13, 8:15] > 2.0))        # Enclosed inland lake > 2 m
        self.assertGreater(float(np.max(ld[20:28, 3:14])), 50.0)

        # P6-SFC1: z0_land = z0_veg (no +0.002 * sigma_h baked into z0_land; TOFD/OGWD/ctopo handle form drag)
        sigma_0 = np.zeros((ny, nx), dtype=np.float32)
        sigma_hi = np.full((ny, nx), 200.0, dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(static_geo, "_load_or_build_na_landcover", return_value=None):
                p0 = static_geo.classify_na_biome_surface_params(lat, lon, land_mask, h_topo, sigma_h=sigma_0, cache_dir=td)
                p1 = static_geo.classify_na_biome_surface_params(lat, lon, land_mask, h_topo, sigma_h=sigma_hi, cache_dir=td)
        land = land_mask >= 0.5
        dz0 = float(np.median(p1["z0_land"][land] - p0["z0_land"][land]))
        self.assertAlmostEqual(dz0, 0.0, places=5)

        # (f) stamp_v5_static_geo populates urban_frac > 0 via rasterize_ne_urban_mask AND via EarthEnv class 9 LUT
        preset = echo_grid.GridPreset(
            name="tiny_urban_test", nx=12, ny=10, nz=4,
            dx=2000.0, dy=2000.0, z_top=18000.0, dz_stretch=1.5,
            ref_lat=43.65, ref_lon=-79.38, truelat1=41.0, truelat2=46.0,
        )
        lm = np.ones((preset.ny, preset.nx), dtype=np.float32)
        lm[0:2, :] = 0.0  # Water edge
        ht = np.where(lm > 0.5, 120.0, 0.0).astype(np.float32)
        base_fields = {
            "u": np.zeros((preset.nz, preset.ny, preset.nx), dtype=np.float32),
            "v": np.zeros((preset.nz, preset.ny, preset.nx), dtype=np.float32),
            "theta": np.full((preset.nz, preset.ny, preset.nx), 290.0, dtype=np.float32),
            "qv": np.full((preset.nz, preset.ny, preset.nx), 0.005, dtype=np.float32),
            "h_topo": ht, "land_mask": lm,
            "day_of_year": 339.0, "utc_hour": 0.0,
            "valid_time_utc": "2026-12-05T00:00:00Z", "source_model": "TEST",
        }
        fake_urb = np.zeros((preset.ny, preset.nx), dtype=np.float32)
        fake_urb[4:7, 4:8] = 1.0
        with tempfile.TemporaryDirectory() as td:
            nc_p = Path(td) / "init_urb.nc"
            echo_prep.write_echo_init(nc_p, preset, base_fields, dataset_cls=_FakeNCDataset)
            with mock.patch.object(echo_prep, "rasterize_ne_urban_mask", return_value=fake_urb), \
                 mock.patch.object(static_geo, "_load_or_build_na_landcover", return_value=None):
                info = echo_prep.stamp_v5_static_geo(nc_p, cache_dir=td, dataset_cls=_FakeNCDataset)
            self.assertGreater(info["urban_max"], 0.8)
            with _FakeNCDataset(str(nc_p), "r") as ds:
                uf = ds.variables["urban_frac"][:]
                ff = ds.variables["forest_frac"][:]
                self.assertTrue(np.all(uf[lm < 0.5] == 0.0))
                self.assertTrue(np.all(uf[lm >= 0.5] + ff[lm >= 0.5] <= 1.0001))

            # EarthEnv dom_class_u8 == 9 urban fallback when NE urban mask is empty
            fake_lc = {
                "mode": "seasonal_u8",
                "lat": np.linspace(42.0, 45.0, 8, dtype=np.float32),
                "lon": np.linspace(-81.0, -78.0, 8, dtype=np.float32),
                "z0_sum_u8": np.full((8, 8), 180, dtype=np.uint8),
                "z0_win_u8": np.full((8, 8), 160, dtype=np.uint8),
                "soil_sum_u8": np.full((8, 8), 110, dtype=np.uint8),
                "soil_win_u8": np.full((8, 8), 80, dtype=np.uint8),
                "emiss_sum_u8": np.full((8, 8), 150, dtype=np.uint8),
                "emiss_win_u8": np.full((8, 8), 140, dtype=np.uint8),
                "alb_sum_u8": np.full((8, 8), 40, dtype=np.uint8),
                "alb_win_u8": np.full((8, 8), 45, dtype=np.uint8),
                "veg_sum_u8": np.full((8, 8), 120, dtype=np.uint8),
                "veg_win_u8": np.full((8, 8), 50, dtype=np.uint8),
                "dom_class_u8": np.full((8, 8), 9, dtype=np.uint8),  # EarthEnv Class 9 = Urban
            }
            nc_p2 = Path(td) / "init_urb_earthenv.nc"
            echo_prep.write_echo_init(nc_p2, preset, base_fields, dataset_cls=_FakeNCDataset)
            with mock.patch.object(echo_prep, "rasterize_ne_urban_mask", return_value=np.zeros_like(lm)), \
                 mock.patch.object(static_geo, "_load_or_build_na_landcover", return_value=fake_lc):
                info2 = echo_prep.stamp_v5_static_geo(nc_p2, cache_dir=td, dataset_cls=_FakeNCDataset)
            self.assertGreater(info2["urban_max"], 0.8)

    def test_v52_gdps_cold_soil_qsoil_floor_and_boost_manifest_cli(self) -> None:
        # (g) GDPS cold-soil q_soil conditioning: cold/snowy liquid-only 0.023 lifted above wilting point,
        # while BOTH warm arid deserts AND cold winter arid Sand deserts (270 K, soil_type=1, soil_avail=0.10)
        # stay dry (< 0.06, never overwritten to Silt Loam 0.191)!
        q_raw = np.full((4, 2, 5), 0.023, dtype=np.float32)
        q_raw[:, :, 1] = 0.040  # Warm arid desert
        q_raw[:, :, 2] = 0.300  # Already moist cold soil
        q_raw[:, :, 3] = 0.020  # Water pixel (untouched)
        q_raw[:, :, 4] = 0.040  # Cold winter arid Sand desert (Great Basin / Mojave night @ 270 K)
        land_mask = np.array([[1.0, 1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0, 1.0]], dtype=np.float32)
        t_soil = np.array([[270.0, 295.0, 271.0, 278.0, 270.0], [275.0, 292.0, 272.0, 278.0, 270.0]], dtype=np.float32)
        snow_swe = np.array([[15.0, 0.0, 10.0, 0.0, 0.0], [8.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        soil_type = np.array([[4.0, 2.0, 6.0, 0.0, 1.0], [4.0, 2.0, 6.0, 0.0, 1.0]], dtype=np.float32)
        soil_avail = np.array([[0.45, 0.10, 0.55, 1.0, 0.10], [0.45, 0.10, 0.55, 1.0, 0.10]], dtype=np.float32)

        q_out = fetch_drivers.condition_cold_soil_moisture(
            q_raw, land_mask, t_soil=t_soil, snow_swe=snow_swe, soil_type=soil_type, soil_avail=soil_avail,
        )
        # Col 0: cold/snowy silt loam (theta_wilt=0.10, theta_fc=0.36) lifted well above wilting point & <= theta_sat
        self.assertGreater(float(q_out[0, 0, 0]), 0.18)
        self.assertLessEqual(float(q_out[0, 0, 0]), 0.485)
        self.assertGreater(float(q_out[0, 1, 0]), 0.18)
        # Col 1: warm arid desert untouched!
        self.assertAlmostEqual(float(q_out[0, 0, 1]), 0.040, places=6)
        self.assertAlmostEqual(float(q_out[0, 1, 1]), 0.040, places=6)
        # Col 2: already-moist cold soil untouched!
        self.assertAlmostEqual(float(q_out[0, 0, 2]), 0.300, places=6)
        # Col 3: water untouched!
        self.assertAlmostEqual(float(q_out[0, 0, 3]), 0.020, places=6)
        # Col 4: cold (270 K) arid Sand desert (soil_type=1, soil_avail=0.10) stays < 0.06 (never 0.191!)
        self.assertLess(float(q_out[0, 0, 4]), 0.06)
        self.assertAlmostEqual(float(q_out[0, 0, 4]), 0.040, places=6)
        # Verify echo_prep defers cold-soil floor in regrid_surface_grib_to_echo until real soil_type/soil_avail exist
        import inspect
        sig = inspect.signature(fetch_drivers.regrid_surface_grib_to_echo)
        self.assertIn("apply_cold_soil_floor", sig.parameters)
        self.assertTrue(sig.parameters["apply_cold_soil_floor"].default)

        # (h) --boost-manifest CLI generates exact JSON schema for ECHO in-process causal Boost Period
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            bm_path = Path(td) / "boost_manifest.json"
            proc = subprocess.run(
                [
                    sys.executable, str(PREP_DIR / "run_rapid_cycle.py"),
                    "--domain", "hrrr_hrdps_2km",
                    "--target-cycle", "2026-12-05T00:00:00Z",
                    "--boost-manifest", str(bm_path),
                    "--boost-hours", "3",
                    "--boost-interval-min", "30",
                    "--handhold-minutes", "60",
                    "--handhold-step-min", "15",
                    "--work-dir", str(Path(td) / "boost_run"),
                ],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("Wrote causal boost manifest", proc.stdout)
            bm = json.loads(bm_path.read_text(encoding="utf-8"))
            self.assertEqual(bm["boost_start_utc"], "2026-12-04T21:00:00Z")
            self.assertEqual(bm["target_cycle_utc"], "2026-12-05T00:00:00Z")
            legs = bm["legs"]
            # 2h @ 30-min (4 legs) + 1h @ 15-min (4 legs) = 8 legs summing to 180 min
            self.assertEqual(len(legs), 8)
            self.assertEqual([lg["duration_min"] for lg in legs], [30, 30, 30, 30, 15, 15, 15, 15])
            self.assertEqual(sum(lg["duration_min"] for lg in legs), 180)
            for lg in legs:
                for key in ("duration_min", "obs_csv", "mrms_goes", "fused_radar", "lh_iau_radar", "lh_iau_radar_end", "lh_iau_minutes", "use_fgat"):
                    self.assertIn(key, lg)
                self.assertTrue(lg["use_fgat"])
                self.assertLessEqual(lg["lh_iau_minutes"], 15)
                self.assertLessEqual(lg["end_utc"], "2026-12-05T00:00:00Z")
            self.assertEqual(legs[-1]["end_utc"], "2026-12-05T00:00:00Z")

    # ========================================================================
    # 7. Wave 5.3 — Direct High-Res Surface Analysis (IMS/SNODAS, SMAP, GLSEA/OSTIA)
    #    & Wave 5.1 — Public Satellite Sounder Fetchers (GPS-RO, ATMS/GMI)
    # ========================================================================
    def test_w53_ims_snodas_snow_edge_sharpening_and_thermal_cap(self) -> None:
        import gzip
        import tarfile

        # 2 km-like 8x12 grid spanning lat [42.0, 44.0], lon [-86.0, -82.0]
        ny, nx = 8, 12
        lat_1d = np.linspace(42.0, 44.0, ny, dtype=np.float32)
        lon_1d = np.linspace(-86.0, -82.0, nx, dtype=np.float32)
        lon_2d, lat_2d = np.meshgrid(lon_1d, lat_1d)
        land_mask = np.ones((ny, nx), dtype=np.float32)
        land_mask[:, 10:] = 0.0  # Eastern 2 columns are water (Lake Huron)

        # Coarse 15 km GDPS prior smeared snow across the southern half (lat < 43.0)
        # AND missed snow along a narrow northern band, with overly warm t_skin = 278 K
        fields: dict[str, np.ndarray] = {
            "land_mask": land_mask.copy(),
            "snow_swe": np.where(land_mask >= 0.5, 18.0, 0.0).astype(np.float32),
            "t_skin": np.where(land_mask >= 0.5, 278.5, 276.0).astype(np.float32),
            "t2m": np.where(land_mask >= 0.5, 276.5, 274.5).astype(np.float32),
            "t_soil": np.full((4, ny, nx), 275.0, dtype=np.float32),
        }
        water_tskin_before = fields["t_skin"][land_mask < 0.5].copy()

        # Build high-res IMS 1 km ESRI ASCII (.asc.gz):
        #   south (lat < 43.0) = code 2 (snow-free land -> clears smeared GDPS snow!)
        #   north (lat >= 43.0) = code 4 (snow-covered land)
        ims_ny, ims_nx = 21, 41
        ims_cs = 0.1
        ims_rows = []
        for r in range(ims_ny):
            lat_r = 42.0 + (ims_ny - 1 - r) * ims_cs
            code = "4" if lat_r >= 43.0 else "2"
            ims_rows.append(" ".join([code] * ims_nx))
        ims_ascii = (
            f"ncols {ims_nx}\nnrows {ims_ny}\nxllcenter -86.0\nyllcenter 42.0\n"
            f"cellsize {ims_cs}\nnodata_value 0\n" + "\n".join(ims_rows) + "\n"
        )

        # Build official-format SNODAS .tar containing big-endian >i2 product 1034 (SWE mm)
        # & product 1036 (Snow Depth mm -> /1000 m) + .Hdr
        sn_ny, sn_nx = 21, 41
        sn_lat = np.linspace(44.0, 42.0, sn_ny)  # north -> south
        swe_mm = np.zeros((sn_ny, sn_nx), dtype=">i2")
        dep_mm = np.zeros((sn_ny, sn_nx), dtype=">i2")
        for r, lv in enumerate(sn_lat):
            if lv >= 43.0:
                swe_mm[r, :] = 60     # 60 kg/m^2 SWE
                dep_mm[r, :] = 240    # 0.24 m deep snowpack
            else:
                swe_mm[r, :] = 0
                dep_mm[r, :] = 0
        hdr_txt = (
            f"Number of columns: {sn_nx}\nNumber of rows: {sn_ny}\n"
            "Minimum x-axis coordinate: -86.0\nMaximum x-axis coordinate: -82.0\n"
            "Minimum y-axis coordinate: 42.0\nMaximum y-axis coordinate: 44.0\n"
            "No data value: -9999\n"
        )

        with tempfile.TemporaryDirectory() as td:
            ims_path = Path(td) / "ims_test_1km.asc.gz"
            ims_path.write_bytes(gzip.compress(ims_ascii.encode("ascii")))

            snodas_tar = Path(td) / "SNODAS_20261205.tar"
            with tarfile.open(str(snodas_tar), "w") as tf:
                for name, raw in (
                    ("us_ssmv11034tS__T0001TTNATS2026120505HP001.Hdr", hdr_txt.encode("ascii")),
                    ("us_ssmv11034tS__T0001TTNATS2026120505HP001.dat.gz", gzip.compress(swe_mm.tobytes())),
                    ("us_ssmv11036tS__T0001TTNATS2026120505HP001.dat.gz", gzip.compress(dep_mm.tobytes())),
                ):
                    ti = tarfile.TarInfo(name=name)
                    ti.size = len(raw)
                    import io as _io
                    tf.addfile(ti, _io.BytesIO(raw))

            ims_data = fetch_surface_analysis.load_ims_file(ims_path)
            snodas_data = fetch_surface_analysis.load_snodas_file(snodas_tar)
            info = fetch_surface_analysis.stamp_ims_snodas_snow(
                fields, lat_2d, lon_2d, land_mask, ims_data=ims_data, snodas_data=snodas_data,
            )

        self.assertGreater(info["snodas_cells"], 0)
        south_land = (land_mask >= 0.5) & (lat_2d < 42.85)
        north_land = (land_mask >= 0.5) & (lat_2d >= 43.15)
        water = land_mask < 0.5

        # Snow-edge sharpening: smeared southern GDPS snow cleanly eliminated to 0!
        self.assertTrue(np.all(fields["snow_swe"][south_land] == 0.0))
        self.assertTrue(np.all(fields["snow_depth"][south_land] == 0.0))
        self.assertTrue(np.all(fields["snow_cover"][south_land] == 0.0))
        self.assertTrue(np.all(fields["t_skin"][south_land] > 277.0))  # Warm snow-free land preserved

        # Northern deep snowpack: SNODAS 60 kg/m^2 & 0.24 m stamped + t_snow0/t_snow1/t_skin <= 273.15 K
        self.assertTrue(np.allclose(fields["snow_swe"][north_land], 60.0, atol=1.0))
        self.assertTrue(np.allclose(fields["snow_depth"][north_land], 0.24, atol=0.01))
        self.assertTrue(np.all(fields["snow_cover"][north_land] >= 0.99))
        self.assertTrue(np.all(fields["t_snow0"][north_land] <= 273.1501))
        self.assertTrue(np.all(fields["t_snow1"][north_land] <= 273.1501))
        self.assertTrue(np.all(fields["t_skin"][north_land] <= 273.1501))
        self.assertTrue(np.all(fields["t_snow0"][north_land] >= 200.0))
        # Sub-snow geothermal soil buffer: warm soil (> 273.15 K) capped to ~273.15 K, never pre-frozen
        # down to cold snow-crust temperature when snow is stamped over thawed ground!
        self.assertTrue(np.all(fields["t_soil"][0][north_land] <= 273.1505))
        self.assertTrue(np.all(fields["t_soil"][0][north_land] >= 273.14))

        # Water pixels strictly snow-free and water t_skin untouched
        self.assertTrue(np.all(fields["snow_swe"][water] == 0.0))
        self.assertTrue(np.all(fields["snow_depth"][water] == 0.0))
        self.assertTrue(np.all(fields["snow_cover"][water] == 0.0))
        np.testing.assert_array_equal(fields["t_skin"][water], water_tskin_before)

        # Also verify IMS polar-stereographic (x_ps, y_ps) projection path stamps cleanly
        x_ps, y_ps = fetch_surface_analysis.latlon_to_ims_polar_stereo(lat_2d, lon_2d)
        xs_1d = np.linspace(float(np.min(x_ps)) - 5000.0, float(np.max(x_ps)) + 5000.0, 16)
        ys_1d = np.linspace(float(np.min(y_ps)) - 5000.0, float(np.max(y_ps)) + 5000.0, 16)
        ims_ps = {"x_ps": xs_1d, "y_ps": ys_1d, "ims_code": np.full((16, 16), 4.0, dtype=np.float32)}
        f_ps = {"land_mask": land_mask.copy(), "snow_swe": np.zeros((ny, nx), dtype=np.float32), "t_skin": np.full((ny, nx), 277.0, dtype=np.float32)}
        fetch_surface_analysis.stamp_ims_snodas_snow(f_ps, lat_2d, lon_2d, land_mask, ims_data=ims_ps)
        self.assertTrue(np.all(f_ps["snow_cover"][land_mask >= 0.5] == 1.0))
        self.assertTrue(np.all(f_ps["snow_swe"][land_mask >= 0.5] >= 10.0))
        self.assertTrue(np.all(f_ps["t_snow0"][land_mask >= 0.5] <= 273.1501))

    def test_w53_smap_soil_moisture_porosity_and_desert_preservation(self) -> None:
        ny, nx = 4, 5
        lat_1d = np.linspace(35.0, 38.0, ny, dtype=np.float32)
        lon_1d = np.linspace(-116.0, -108.0, nx, dtype=np.float32)
        lon_2d, lat_2d = np.meshgrid(lon_1d, lat_1d)

        # Columns:
        #   0: Moist Silt Loam cropland (soil_type=4, theta_sat=0.485) -> valid SMAP sfc=0.28, rz=0.34
        #   1: Oversaturated Sand (soil_type=1, theta_sat=0.395, soil_avail=0.40) -> SMAP 0.62 clipped <= 0.395!
        #   2: Cold arid Sand desert (soil_type=1, soil_avail=0.10, t_soil=268 K, SMAP missing NaN) -> dry prior 0.04 preserved!
        #   3: Cold arid desert with dry SMAP retrieval (0.045) -> stays 0.045 (no wet floor!)
        #   4: Water pixel (land_mask=0) -> untouched bit-for-bit!
        land_mask = np.ones((ny, nx), dtype=np.float32)
        land_mask[:, 4] = 0.0
        soil_type = np.tile(np.array([4.0, 1.0, 1.0, 2.0, 0.0], dtype=np.float32), (ny, 1))
        soil_avail = np.tile(np.array([0.50, 0.40, 0.10, 0.10, 1.0], dtype=np.float32), (ny, 1))
        q_prior = np.full((4, ny, nx), 0.15, dtype=np.float32)
        q_prior[:, :, 2] = 0.040  # Cold arid desert dry prior
        q_prior[:, :, 3] = 0.050
        q_prior[:, :, 4] = 0.333  # Water sentinel
        fields: dict[str, np.ndarray] = {
            "land_mask": land_mask,
            "soil_type": soil_type,
            "soil_avail": soil_avail,
            "snow_swe": np.zeros((ny, nx), dtype=np.float32),
            "t_soil": np.full((4, ny, nx), 268.0, dtype=np.float32),
            "q_soil": q_prior.copy(),
        }

        sm_sfc = np.tile(np.array([0.28, 0.62, np.nan, 0.045, 0.45], dtype=np.float32), (ny, 1))
        sm_rz = np.tile(np.array([0.34, 0.65, np.nan, 0.055, 0.45], dtype=np.float32), (ny, 1))
        with tempfile.TemporaryDirectory() as td:
            smap_p = Path(td) / "smap_l4_test.npz"
            np.savez(str(smap_p), lat=lat_1d, lon=lon_1d, sm_surface=sm_sfc, sm_rootzone=sm_rz)
            smap_data = fetch_surface_analysis.load_smap_file(smap_p)

        info = fetch_surface_analysis.stamp_smap_soil_moisture(
            fields, lat_2d, lon_2d, land_mask, smap_data=smap_data,
        )
        self.assertGreater(info["smap_cells"], 0)
        q_out = fields["q_soil"]

        # Col 0: Silt loam 4-layer vertical profile matches surface + root-zone weighting
        self.assertAlmostEqual(float(q_out[0, 1, 0]), 0.28, places=4)
        self.assertAlmostEqual(float(q_out[1, 1, 0]), 0.35 * 0.28 + 0.65 * 0.34, places=4)
        self.assertAlmostEqual(float(q_out[2, 1, 0]), 0.34, places=4)
        self.assertAlmostEqual(float(q_out[3, 1, 0]), 0.75 * 0.34 + 0.25 * 0.15, places=4)

        # Col 1: Oversaturated Sand (theta_sat=0.395) strictly clipped to porosity (<= 0.395)
        self.assertTrue(np.all(q_out[:, :, 1] <= 0.3951))
        self.assertTrue(np.all(q_out[:, :, 1] >= 0.02))

        # Col 2 & 3: Cold arid desert protection — stays dry (< 0.06), NEVER overwritten with spurious wet floor!
        self.assertTrue(np.allclose(q_out[:, :, 2], 0.040, atol=1e-5))
        self.assertTrue(np.all(q_out[:, :, 3] <= 0.060))
        self.assertAlmostEqual(float(q_out[0, 1, 3]), 0.045, places=4)

        # Col 4: Water pixels untouched bit-for-bit!
        np.testing.assert_array_equal(q_out[:, :, 4], q_prior[:, :, 4])

    def test_w53_glsea_ostia_water_mask_isolation_and_offline_fallback(self) -> None:
        ny, nx = 6, 8
        lat_1d = np.linspace(42.5, 45.0, ny, dtype=np.float32)
        lon_1d = np.linspace(-87.0, -81.0, nx, dtype=np.float32)
        lon_2d, lat_2d = np.meshgrid(lon_1d, lat_1d)

        land_mask = np.ones((ny, nx), dtype=np.float32)
        land_mask[2:4, 2:5] = 0.0   # Inland Great Lake (Michigan/Huron)
        land_mask[2:4, 6:8] = 0.0   # Ocean/eastern water
        lake_depth = np.zeros((ny, nx), dtype=np.float32)
        lake_depth[2:4, 2:5] = 85.0

        land = land_mask >= 0.5
        fields: dict[str, np.ndarray] = {
            "land_mask": land_mask.copy(),
            "lake_depth": lake_depth.copy(),
            "sst": np.where(land, 265.0, 275.0).astype(np.float32),
            "t_skin": np.where(land, 266.25, 275.0).astype(np.float32),
            "t_lake_ml": np.where(land, 0.0, 275.0).astype(np.float32),
            "ice_frac": np.zeros((ny, nx), dtype=np.float32),
            "h_ice": np.zeros((ny, nx), dtype=np.float32),
            "t2m": np.full((ny, nx), 268.0, dtype=np.float32),
        }
        # Snapshot EVERY land pixel before stamping
        land_before = {k: fields[k][land].copy() for k in ("sst", "t_skin", "t_lake_ml", "ice_frac", "h_ice")}

        # OSTIA covers full domain (281 K, ice=0.0); GLSEA overrides Great Lakes (276.5 K, ice=0.40)
        ostia_sst = np.full((ny, nx), 281.0, dtype=np.float32)
        ostia_ice = np.full((ny, nx), 0.0, dtype=np.float32)
        glsea_lat = np.linspace(42.5, 45.0, ny, dtype=np.float32)
        glsea_lon = np.linspace(-87.0, -83.5, 5, dtype=np.float32)
        glsea_sst_c = np.full((ny, 5), 3.35, dtype=np.float32)  # 3.35 C -> 276.5 K
        glsea_ice_pct = np.full((ny, 5), 40.0, dtype=np.float32)  # 40% -> 0.40

        with tempfile.TemporaryDirectory() as td:
            ostia_p = Path(td) / "ostia_test.npz"
            glsea_p = Path(td) / "glsea_test.npz"
            np.savez(str(ostia_p), lat=lat_1d, lon=lon_1d, analysed_sst=ostia_sst, sea_ice_fraction=ostia_ice)
            np.savez(str(glsea_p), lat=glsea_lat, lon=glsea_lon, sst=glsea_sst_c, ice_frac=glsea_ice_pct)

            cyc = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
            summary = fetch_surface_analysis.apply_highres_surface_analysis(
                fields, lat_2d, lon_2d, cyc,
                glsea_file=glsea_p, ostia_file=ostia_p, allow_remote=False,
            )
            self.assertGreater(summary["water"]["glsea_cells"], 0)
            self.assertGreater(summary["water"]["ostia_cells"], 0)

            # Strict land-mask isolation: ZERO land pixel modified bit-for-bit!
            for k, arr_before in land_before.items():
                np.testing.assert_array_equal(fields[k][land], arr_before)

            # Great Lake water cells stamped with GLSEA 276.5 K, ice_frac=0.40, h_ice > 0, t_lake_ml=276.5 K
            gl_mask = (land_mask < 0.5) & (lake_depth > 0.0) & (lon_2d <= -83.6)
            self.assertTrue(np.any(gl_mask))
            self.assertTrue(np.allclose(fields["sst"][gl_mask], 276.5, atol=0.1))
            self.assertTrue(np.allclose(fields["t_lake_ml"][gl_mask], 276.5, atol=0.1))
            self.assertTrue(np.allclose(fields["ice_frac"][gl_mask], 0.40, atol=0.02))
            self.assertTrue(np.all(fields["h_ice"][gl_mask] > 0.05))
            # Ice-weighted water t_skin cooler than open-water SST when ice_frac=0.40
            self.assertTrue(np.all(fields["t_skin"][gl_mask] < 276.0))

            # Eastern ocean water cells stamped with OSTIA 281.0 K, ice_frac=0.0, h_ice=0.0
            oc_mask = (land_mask < 0.5) & (lon_2d > -83.0)
            self.assertTrue(np.allclose(fields["sst"][oc_mask], 281.0, atol=0.1))
            self.assertTrue(np.allclose(fields["t_skin"][oc_mask], 281.0, atol=0.1))
            self.assertTrue(np.all(fields["h_ice"][oc_mask] == 0.0))

            # Graceful offline fallback: remote download failures NEVER crash & preserve prior
            fields_off = {"land_mask": land_mask.copy(), "sst": np.full((ny, nx), 277.0, dtype=np.float32)}
            with mock.patch.object(fetch_surface_analysis, "_download_bytes", return_value=None):
                off_sum = fetch_surface_analysis.apply_highres_surface_analysis(
                    fields_off, lat_2d, lon_2d, cyc, raw_dir=td, allow_remote=True,
                )
            self.assertEqual(off_sum["water"]["water_stamped_cells"], 0)
            self.assertTrue(np.all(fields_off["sst"] == 277.0))

            # Verify echo_prep.write_echo_init writes all W5.3 surface fields cleanly
            preset = echo_grid.GridPreset(
                name="tiny_w53", nx=nx, ny=ny, nz=4,
                dx=2000.0, dy=2000.0, z_top=18000.0, dz_stretch=1.5,
                ref_lat=43.75, ref_lon=-84.0, truelat1=41.0, truelat2=46.0,
            )
            fields.update({
                "u": np.zeros((4, ny, nx), dtype=np.float32),
                "v": np.zeros((4, ny, nx), dtype=np.float32),
                "theta": np.full((4, ny, nx), 290.0, dtype=np.float32),
                "qv": np.full((4, ny, nx), 0.004, dtype=np.float32),
                "h_topo": np.where(land, 180.0, 0.0).astype(np.float32),
                "snow_swe": np.zeros((ny, nx), dtype=np.float32),
                "snow_depth": np.zeros((ny, nx), dtype=np.float32),
                "snow_cover": np.zeros((ny, nx), dtype=np.float32),
                "t_snow0": np.zeros((ny, nx), dtype=np.float32),
                "t_snow1": np.zeros((ny, nx), dtype=np.float32),
                "day_of_year": 339.0, "utc_hour": 12.0,
                "valid_time_utc": "2026-12-05T12:00:00Z", "source_model": "TEST_W53",
            })
            nc_out = Path(td) / "echo_init_w53.nc"
            echo_prep.write_echo_init(nc_out, preset, fields, dataset_cls=_FakeNCDataset)
            with _FakeNCDataset(str(nc_out), "r") as ds:
                for req_v in ("snow_depth", "snow_cover", "t_snow0", "t_snow1", "t_lake_ml", "h_ice", "ice_frac", "t_skin"):
                    self.assertIn(req_v, ds.variables)

    def test_w51_gpsro_parser_qc_and_12col_csv_serialization(self) -> None:
        cyc = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
        bbox = (25.0, -125.0, 55.0, -65.0)

        # Synthetic COSMIC-2 atmPrf NetCDF-like profile (heights in km -> auto-converted to m)
        class _FakeRODS:
            bad = 0
            year, month, day, hour, minute, second = 2026, 12, 5, 12, 15, 0
            rfict = 6371.0  # km
            def __init__(self, bad_flag: int = 0) -> None:
                self.bad = bad_flag
                # 15 levels from 1.0 km to 29.0 km (spacing 2 km, plus a dense duplicate at 1.2 km)
                h_km = np.array([1.0, 1.2, 3.0, 5.0, 8.0, 12.0, 18.0, 25.0, 32.0], dtype=np.float64)
                alpha = 0.022 * np.exp(-h_km / 7.2)
                self.variables = {
                    "Lat": np.full_like(h_km, 41.5),
                    "Lon": np.full_like(h_km, 272.0),  # 272 E -> -88 W normalized!
                    "Impact_parm": 6371.0 + h_km,
                    "Bend_ang": alpha,
                    "Azim": np.full_like(h_km, 137.5),
                    "L2_qual": np.full_like(h_km, 95.0),
                }

        rows = fetch_obs.parse_gpsro_netcdf_dataset(
            _FakeRODS(bad_flag=0), bbox, cycle_utc=cyc, occ_id="C2E1_0042", thin_dz_m=600.0,
        )
        # 1.2 km level thinned against 1.0 km (dz=200m < 600m) -> 8 levels kept!
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r["type"] == "GPSRO" for r in rows))
        self.assertTrue(all(r["station_id"] == "GPSRO_C2E1_0042" for r in rows))
        self.assertAlmostEqual(rows[0]["lon"], -88.0, places=4)
        self.assertAlmostEqual(rows[0]["z_m"], 1000.0, places=1)
        self.assertAlmostEqual(rows[0]["time_s"], 900.0, places=1)
        self.assertAlmostEqual(rows[0]["quality"], 95.0, places=1)
        self.assertAlmostEqual(rows[0]["aux_param"], 137.5, places=1)
        # Multipath inflation: relative error at 1 km > relative error at 18 km!
        rel_low = rows[0]["error_std"] / rows[0]["value"]
        rel_hi = rows[5]["error_std"] / rows[5]["value"]
        self.assertGreater(rel_low, 3.0 * rel_hi)

        # Bad occultation (bad=1) completely rejected
        bad_rows = fetch_obs.parse_gpsro_netcdf_dataset(_FakeRODS(bad_flag=1), bbox, cycle_utc=cyc)
        self.assertEqual(len(bad_rows), 0)

        # Verify 12-column CSV serialization + local JSON offline loader + zero-crash remote fallback
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "gpsro_obs.csv"
            n_a, n_h = fetch_obs.write_obs_csv(csv_p, rows, holdout_frac=0.0)
            self.assertEqual((n_a, n_h), (8, 0))
            with open(csv_p, "r", newline="") as f:
                parsed = list(csv.reader(f))
            self.assertEqual(len(parsed[0]), 12)
            self.assertEqual(len(parsed), 9)
            r0 = parsed[1]
            self.assertEqual(r0[4], "GPSRO")
            self.assertAlmostEqual(float(r0[3]), 1000.0, places=1)
            self.assertAlmostEqual(float(r0[5]), rows[0]["value"], places=5)
            self.assertAlmostEqual(float(r0[10]), 95.0, places=1)
            self.assertAlmostEqual(float(r0[11]), 137.5, places=1)

            # Local JSON ingestion via fetch_gpsro_obs
            jpath = Path(td) / "cosmic2.json"
            jpath.write_text(json.dumps([{
                "occ_id": "C2E2_0007", "lat": 39.0, "lon": -95.0,
                "impact_height_m": [2000.0, 6000.0, 14000.0],
                "bending_angle_rad": [0.017, 0.009, 0.003],
                "azimuth_deg": 210.0, "valid_utc": "2026-12-05T11:50:00Z",
            }]), encoding="utf-8")
            got_local = fetch_obs.fetch_gpsro_obs(bbox, cycle_utc=cyc, local_files=[jpath])
            self.assertEqual(len(got_local), 3)
            self.assertEqual(got_local[0]["type"], "GPSRO")

            # Graceful offline fallback when remote S3 listing fails
            with mock.patch.object(fetch_obs, "list_goes_s3_keys", side_effect=OSError("offline")):
                self.assertEqual(fetch_obs.fetch_gpsro_obs(bbox, cycle_utc=cyc), [])

    def test_w51_microwave_atms_gmi_thinning_scan_edge_qc_and_12col_csv(self) -> None:
        cyc = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
        bbox = (25.0, -125.0, 55.0, -65.0)

        # (a) Dense cluster of 25 ATMS footprints inside a 20x20 km patch -> thins to 1 per channel!
        #     Plus scan-edge beams (beam_pos=2, 93), high-zenith (55 deg), bad Tb (420 K), bad QC
        recs: list[dict[str, object]] = []
        for idx in range(25):
            la = 40.05 + (idx // 5) * 0.04
            lo = -89.80 + (idx % 5) * 0.04
            zen = 12.0 + 0.8 * idx  # idx=0 is most nadir (12 deg) -> should win thinning!
            for atms_ch, tb in ((1, 210.0), (5, 252.0), (6, 238.0), (16, 225.0), (20, 244.0)):
                recs.append({
                    "sensor": "ATMS", "satellite": "N20", "fov_id": f"F{idx:02d}",
                    "lat": la, "lon": lo, "atms_ch": atms_ch, "tb_k": tb,
                    "scan_zenith_deg": zen, "beam_pos": 48, "n_scan_pos": 96,
                    "land_mask": 1.0, "valid_utc": "2026-12-05T12:00:00Z", "quality": 98.0,
                })
        # Add rejected edge / bad records at a separate location (42.0, -85.0)
        recs.extend([
            # Scan-edge beam_pos=2 (< edge_skip=6) -> REJECTED
            {"sensor": "ATMS", "satellite": "N20", "lat": 42.0, "lon": -85.0, "channel_id": 3, "tb_k": 240.0, "scan_zenith_deg": 45.0, "beam_pos": 2, "n_scan_pos": 96},
            # Scan-edge beam_pos=93 (>= 90) -> REJECTED
            {"sensor": "ATMS", "satellite": "N20", "lat": 42.0, "lon": -85.0, "channel_id": 3, "tb_k": 240.0, "scan_zenith_deg": 45.0, "beam_pos": 93, "n_scan_pos": 96},
            # Excessive scan zenith 54 deg (> 50 deg ATMS limit) -> REJECTED
            {"sensor": "ATMS", "satellite": "N20", "lat": 42.0, "lon": -85.0, "channel_id": 3, "tb_k": 240.0, "scan_zenith_deg": 54.0, "beam_pos": 48, "n_scan_pos": 96},
            # Unphysical Tb 410 K -> REJECTED
            {"sensor": "ATMS", "satellite": "N20", "lat": 42.0, "lon": -85.0, "channel_id": 3, "tb_k": 410.0, "scan_zenith_deg": 20.0, "beam_pos": 48, "n_scan_pos": 96},
            # Bad qc_flag=1 -> REJECTED
            {"sensor": "ATMS", "satellite": "N20", "lat": 42.0, "lon": -85.0, "channel_id": 3, "tb_k": 240.0, "scan_zenith_deg": 20.0, "beam_pos": 48, "qc_flag": 1},
            # Valid GPM GMI conical scan (52.8 deg <= 56 deg GMI limit) at 36.0, -75.0 (ocean) -> KEPT!
            {"sensor": "GMI", "satellite": "GPM", "fov_id": "G01", "lat": 36.0, "lon": -75.0, "gmi_ch": 8, "tb_k": 218.5, "scan_zenith_deg": 52.8, "beam_pos": 110, "n_scan_pos": 221, "land_mask": 0.0, "quality": 96.0},
        ])

        mw_rows = fetch_obs.parse_microwave_records(recs, bbox, cycle_utc=cyc, thin_km=50.0)
        # 5 ATMS channels (thinned from 25*5=125 down to 5!) + 1 GMI ocean ch 4 = 6 rows!
        self.assertEqual(len(mw_rows), 6)
        self.assertTrue(all(r["type"] == "MW_TB" for r in mw_rows))
        atms_rows = [r for r in mw_rows if r["station_id"].startswith("ATMS_")]
        gmi_rows = [r for r in mw_rows if r["station_id"].startswith("GMI_")]
        self.assertEqual(len(atms_rows), 5)
        self.assertEqual(len(gmi_rows), 1)
        # Most-nadir ATMS footprint (zenith=12.0 deg) won the 50 km thinning bin!
        self.assertTrue(all(abs(r["aux_param"] - 12.0) < 1e-6 for r in atms_rows))
        self.assertEqual(sorted(int(r["z_m"]) for r in atms_rows), [0, 2, 3, 4, 5])
        self.assertEqual(int(gmi_rows[0]["z_m"]), 4)
        self.assertAlmostEqual(gmi_rows[0]["aux_param"], 52.8, places=2)
        self.assertAlmostEqual(gmi_rows[0]["land_mask"], 0.0, places=2)

        # (b) Verify ATMS SDR & GMI L1C swath array parsers + 12-col CSV serialization
        atms_swath = {
            "Latitude": np.full((2, 96), 44.0, dtype=np.float32),
            "Longitude": np.broadcast_to(np.linspace(-95.0, -75.0, 96, dtype=np.float32)[None, :], (2, 96)).copy(),
            "BrightnessTemperature": np.full((2, 96, 22), 245.0, dtype=np.float32),
            "SatelliteZenithAngle": np.broadcast_to(np.abs(np.linspace(-52.7, 52.7, 96, dtype=np.float32))[None, :], (2, 96)).copy(),
        }
        swath_rows = fetch_obs.parse_atms_sdr_dataset(atms_swath, bbox, satellite="N21", cycle_utc=cyc, thin_km=50.0)
        self.assertGreater(len(swath_rows), 0)
        self.assertTrue(all(r["type"] == "MW_TB" and r["aux_param"] <= 50.0 for r in swath_rows))
        gmi_swath = {
            "S1/Latitude": np.full((2, 24), 38.0, dtype=np.float32),
            "S1/Longitude": np.broadcast_to(np.linspace(-92.0, -80.0, 24, dtype=np.float32)[None, :], (2, 24)).copy(),
            "S1/Tc": np.full((2, 24, 9), 232.0, dtype=np.float32),
            "S2/Tc": np.full((2, 24, 4), 240.0, dtype=np.float32),
            "S1/incidenceAngle": np.full((2, 24), 52.8, dtype=np.float32),
        }
        gmi_swath_rows = fetch_obs.parse_gmi_l1c_dataset(gmi_swath, bbox, satellite="GPM", cycle_utc=cyc, thin_km=50.0)
        self.assertGreater(len(gmi_swath_rows), 0)
        # P9-DA1: GMI ch 5 -> 0 (23.8 GHz), None -> 1 (no 31.4 GHz), ch 8 -> 4 (89 GHz), S2/Tc[:,:,2] -> 5 (183.3 GHz)
        self.assertEqual(sorted({int(r["z_m"]) for r in gmi_swath_rows}), [0, 4, 5])

        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "mw_obs.csv"
            n_a, n_h = fetch_obs.write_obs_csv(csv_p, mw_rows, holdout_frac=0.0)
            self.assertEqual((n_a, n_h), (6, 0))
            with open(csv_p, "r", newline="") as f:
                parsed = list(csv.reader(f))
            self.assertEqual(len(parsed[0]), 12)
            self.assertEqual(len(parsed), 7)
            for row in parsed[1:]:
                self.assertEqual(row[4], "MW_TB")
                self.assertIn(int(float(row[3])), {0, 1, 2, 3, 4, 5})
                self.assertTrue(100.0 <= float(row[5]) <= 340.0)
                self.assertGreater(float(row[6]), 0.0)
                self.assertTrue(0.0 <= float(row[11]) <= 56.0)

            # Local JSON ingestion via fetch_microwave_obs + graceful offline fallback
            jpath = Path(td) / "atms.json"
            jpath.write_text(json.dumps(recs[:5]), encoding="utf-8")
            got_mw = fetch_obs.fetch_microwave_obs(bbox, cycle_utc=cyc, local_files=[jpath])
            self.assertEqual(len(got_mw), 5)
            with mock.patch.object(fetch_obs, "list_goes_s3_keys", side_effect=OSError("offline")):
                self.assertEqual(fetch_obs.fetch_microwave_obs(bbox, cycle_utc=cyc), [])

    def test_w51_w53_fetch_all_obs_and_echo_prep_cli_wiring(self) -> None:
        cyc = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
        bbox = (30.0, -100.0, 50.0, -75.0)
        fake_ro = [{
            "station_id": "GPSRO_TEST", "lat": 40.0, "lon": -85.0, "z_m": 8000.0,
            "type": "GPSRO", "value": 0.008, "error_std": 0.0001, "land_mask": 1.0,
            "time_s": 0.0, "quality": 100.0, "aux_param": 90.0,
        }]
        fake_mw = [{
            "station_id": "ATMS_N20_0", "lat": 41.0, "lon": -84.0, "z_m": 3.0,
            "type": "MW_TB", "value": 241.0, "error_std": 0.85, "land_mask": 1.0,
            "time_s": 0.0, "quality": 100.0, "aux_param": 18.0,
        }]

        # Verify fetch_all_obs wires GPS-RO & Microwave and honors opt-out booleans cleanly
        with mock.patch.object(fetch_obs, "fetch_gpsro_obs", return_value=fake_ro) as m_ro, \
             mock.patch.object(fetch_obs, "fetch_microwave_obs", return_value=fake_mw) as m_mw:
            got_both = fetch_obs.fetch_all_obs(
                bbox, cyc, include_surface=False, include_upper_air=False,
                include_gpsro=True, include_microwave=True,
            )
            self.assertEqual(sorted(r["type"] for r in got_both), ["GPSRO", "MW_TB"])
            m_ro.assert_called_once()
            m_mw.assert_called_once()

            got_none = fetch_obs.fetch_all_obs(
                bbox, cyc, include_surface=False, include_upper_air=False,
                include_gpsro=False, include_microwave=False,
            )
            self.assertEqual(got_none, [])

        # Verify echo_prep.collect_wave5_sat_obs wiring & zero-crash exception resilience
        with mock.patch.object(echo_prep, "fetch_gpsro_obs", side_effect=RuntimeError("offline")), \
             mock.patch.object(echo_prep, "fetch_microwave_obs", return_value=fake_mw):
            sat_rows = echo_prep.collect_wave5_sat_obs(bbox, cyc, fetch_gpsro=True, fetch_microwave=True)
            self.assertEqual([r["type"] for r in sat_rows], ["MW_TB"])

        # Verify all new CLI flags exist in echo_prep.py and fetch_obs.py --help
        import subprocess
        for script, expected_flags in (
            (
                PREP_DIR / "echo_prep.py",
                ("--surface-analysis", "--no-surface-analysis", "--ims-file", "--snodas-file",
                 "--smap-file", "--glsea-file", "--no-gpsro", "--no-microwave"),
            ),
            (
                PREP_DIR / "fetch_obs.py",
                ("--no-gpsro", "--no-microwave"),
            ),
        ):
            proc = subprocess.run(
                [sys.executable, str(script), "--help"],
                capture_output=True, text=True, check=True,
            )
            for flag in expected_flags:
                self.assertIn(flag, proc.stdout, f"Missing CLI flag {flag} in {script.name}")

    # ========================================================================
    # 13. ECHO v5.3.2 Regressions: P0-5a (echo_prep sub-snow t_soil[0]),
    #     P0-5b (fetch_surface_analysis symmetric t_sn0), and P1-3 cached
    #     echo_init.nc v532_snow_init heal in colab_v53_prep_boost.py
    # ========================================================================
    def test_v532_p05a_echo_prep_subsnow_tsoil_cap_only(self) -> None:
        ny, nx = 2, 4
        water = np.zeros((ny, nx), dtype=bool)
        water[:, 3] = True
        # Col 0: deep snow over thawed sub-snow soil (273.0 K) with cold skin (261.0 K) -> t_soil[0] MUST stay 273.0 K!
        # Col 1: deep snow over warm soil (278.0 K) -> t_soil[0] capped down to 273.15 K
        # Col 2: snow-free land (swe=0) with warm soil (278.0 K) & skin (276.0 K) -> strictly untouched
        # Col 3: water pixel -> untouched bit-for-bit
        t_soil = np.full((4, ny, nx), 273.0, dtype=np.float32)
        t_soil[0, :, 0] = 273.0
        t_soil[0, :, 1] = 278.0
        t_soil[0, :, 2] = 278.0
        t_soil[0, :, 3] = 282.0
        t_skin_init = np.array([[261.0, 275.0, 276.0, 282.0]] * ny, dtype=np.float32)
        t2m_init = np.array([[267.0, 274.0, 277.0, 282.0]] * ny, dtype=np.float32)
        sst_use = np.full((ny, nx), 282.0, dtype=np.float32)
        fields = {
            "snow_swe": np.array([[50.0, 50.0, 0.0, 0.0]] * ny, dtype=np.float32),
            "t_soil": t_soil.copy(),
            "t_skin": t_skin_init.copy(),
        }
        echo_prep.condition_snow_skin_and_topsoil(fields, water, t_skin_init, t2m_init, sst_use)

        # Col 0: sub-snow t_soil[0] preserved (never crushed down to 261 K!), t_skin guarded halfway (261+267)/2 = 264 K
        self.assertTrue(np.allclose(fields["t_soil"][0, :, 0], 273.0, atol=1e-4))
        self.assertTrue(np.allclose(fields["t_skin"][:, 0], 264.0, atol=1e-4))
        # Col 1: warm sub-snow t_soil[0] capped at 273.15 K & t_skin capped at 273.15 K
        self.assertTrue(np.allclose(fields["t_soil"][0, :, 1], 273.15, atol=1e-4))
        self.assertTrue(np.allclose(fields["t_skin"][:, 1], 273.15, atol=1e-4))
        # Col 2 & 3: snow-free land and water untouched
        self.assertTrue(np.allclose(fields["t_soil"][0, :, 2], 278.0, atol=1e-4))
        self.assertTrue(np.allclose(fields["t_skin"][:, 2], 276.0, atol=1e-4))
        self.assertTrue(np.allclose(fields["t_soil"][0, :, 3], 282.0, atol=1e-4))
        self.assertTrue(np.allclose(fields["t_skin"][:, 3], 282.0, atol=1e-4))

    def test_v532_p05b_fetch_surface_analysis_symmetric_tsn0_guard(self) -> None:
        ny, nx = 2, 3
        lat_2d = np.broadcast_to(np.linspace(43.0, 44.0, ny, dtype=np.float32)[:, None], (ny, nx)).copy()
        lon_2d = np.broadcast_to(np.linspace(-112.0, -110.0, nx, dtype=np.float32)[None, :], (ny, nx)).copy()
        land_mask = np.ones((ny, nx), dtype=np.float32)

        # Col 0: anomalously cold driver t_skin (260 K) vs t2m (270 K) -> halfway blend to 265 K
        # Col 1: milder t_skin (271 K) vs colder t2m (267 K) -> stays 271 K (no one-sided min(t_skin, t2m) cold bias!)
        # Col 2: above-freezing t_skin (276 K) & t2m (275 K) over snow -> capped at 273.15 K
        fields = {
            "land_mask": land_mask.copy(),
            "snow_swe": np.full((ny, nx), 60.0, dtype=np.float32),
            "t_skin": np.array([[260.0, 271.0, 276.0]] * ny, dtype=np.float32),
            "t2m": np.array([[270.0, 267.0, 275.0]] * ny, dtype=np.float32),
            "t_soil": np.full((4, ny, nx), 273.0, dtype=np.float32),
        }
        fetch_surface_analysis.stamp_ims_snodas_snow(fields, lat_2d, lon_2d, land_mask)
        self.assertTrue(np.allclose(fields["t_snow0"][:, 0], 265.0, atol=1e-3))
        self.assertTrue(np.allclose(fields["t_snow0"][:, 1], 271.0, atol=1e-3))
        self.assertTrue(np.allclose(fields["t_snow0"][:, 2], 273.15, atol=1e-3))
        # t_snow1 midpoint between t_snow0 and min(273.15, t_soil[0]=273.0)
        self.assertTrue(np.allclose(fields["t_snow1"][:, 0], 0.5 * (265.0 + 273.0), atol=1e-3))
        self.assertTrue(np.allclose(fields["t_snow1"][:, 1], 0.5 * (271.0 + 273.0), atol=1e-3))

    def test_v532_colab_prep_boost_cached_init_snow_heal(self) -> None:
        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import colab_v53_prep_boost

        ny, nx = 2, 4
        with tempfile.TemporaryDirectory() as td:
            init_nc = Path(td) / "cached_echo_init.nc"
            with _FakeNCDataset(str(init_nc), "w") as ds:
                ds.createDimension("y", ny)
                ds.createDimension("x", nx)
                ds.createDimension("soil", 4)
                lm = np.ones((ny, nx), dtype=np.float32)
                lm[:, 3] = 0.0  # water
                swe = np.array([[50.0, 50.0, 50.0, 0.0]] * ny, dtype=np.float32)
                t2m = np.array([[270.0, 258.0, 270.0, 280.0]] * ny, dtype=np.float32)
                tskin = np.array([[268.0, 258.0, 270.0, 280.0]] * ny, dtype=np.float32)
                tsn0 = np.array([[260.0, 258.0, 270.0, 0.0]] * ny, dtype=np.float32)
                tsn1 = np.array([[261.0, 258.0, 272.0, 0.0]] * ny, dtype=np.float32)
                tsoil = np.full((4, ny, nx), 272.0, dtype=np.float32)
                # Col 0: single-level GDPS soil (1..3=272.0 -> ts1_eff=272.9275) with crushed t_soil[0]=262.0
                tsoil[0, :, 0] = 262.0
                # Col 1: genuine multi-level permafrost [258.0, 258.5, 259.5, 261.0] -> preserved!
                tsoil[0, :, 1] = 258.0
                tsoil[1, :, 1] = 258.5
                tsoil[2, :, 1] = 259.5
                tsoil[3, :, 1] = 261.0
                # Col 2: warm sub-snow soil 277.0 -> capped to 273.15
                tsoil[0, :, 2] = 277.0
                # Col 3: water sentinel -> untouched!
                tsoil[:, :, 3] = 280.0

                ds.createVariable("land_mask", "f4", ("y", "x"))[:] = lm
                ds.createVariable("snow_swe", "f4", ("y", "x"))[:] = swe
                ds.createVariable("t2m", "f4", ("y", "x"))[:] = t2m
                ds.createVariable("t_skin", "f4", ("y", "x"))[:] = tskin
                ds.createVariable("t_snow0", "f4", ("y", "x"))[:] = tsn0
                ds.createVariable("t_snow1", "f4", ("y", "x"))[:] = tsn1
                ds.createVariable("t_soil", "f4", ("soil", "y", "x"))[:] = tsoil

            res1 = colab_v53_prep_boost.heal_v532_snow_init(init_nc, dataset_cls=_FakeNCDataset)
            self.assertFalse(res1["already_upgraded"])
            self.assertEqual(res1["healed_tsoil0_cells"], ny)
            self.assertEqual(res1["healed_tsnow0_cells"], ny)
            self.assertEqual(res1["healed_tsnow1_cells"], ny)

            exp_ts1_eff = 0.65 * 272.0 + 0.35 * 274.65
            exp_tsn0 = 0.5 * (260.0 + 270.0)
            exp_tsn1 = 0.5 * (exp_tsn0 + exp_ts1_eff)
            with _FakeNCDataset(str(init_nc), "r") as ds:
                self.assertEqual(int(getattr(ds, "v532_snow_init", 0)), 1)
                ts_out = ds.variables["t_soil"][:]
                sn0_out = ds.variables["t_snow0"][:]
                sn1_out = ds.variables["t_snow1"][:]
                self.assertTrue(np.allclose(ts_out[0, :, 0], exp_ts1_eff, atol=1e-3))
                self.assertTrue(np.allclose(sn0_out[:, 0], exp_tsn0, atol=1e-3))
                self.assertTrue(np.allclose(sn1_out[:, 0], exp_tsn1, atol=1e-3))
                self.assertTrue(np.allclose(ts_out[0, :, 1], 258.0, atol=1e-4))
                self.assertTrue(np.allclose(ts_out[0, :, 2], 273.15, atol=1e-3))
                self.assertTrue(np.allclose(ts_out[:, :, 3], 280.0, atol=1e-4))

            # Second call is a fast O(1) no-op because v532_snow_init == 1
            res2 = colab_v53_prep_boost.heal_v532_snow_init(init_nc, dataset_cls=_FakeNCDataset)
            self.assertTrue(res2["already_upgraded"])
            self.assertEqual(res2["healed_tsoil0_cells"], 0)

    def test_v532_hrrr_seb_grib2_weasd_instant_vs_accum_filter(self) -> None:
        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import colab_v53_score_vs_hrrr

        # .idx filter must accept instantaneous WEASD snowpack and reject 1-h accumulated snowfall
        self.assertTrue(
            colab_v53_score_vs_hrrr._match_hrrr_seb_idx_line(
                "78:45123400:d=2026120503:WEASD:surface:9 hour fcst:"
            )
        )
        self.assertFalse(
            colab_v53_score_vs_hrrr._match_hrrr_seb_idx_line(
                "94:54123400:d=2026120503:WEASD:surface:8-9 hour acc fcst:"
            )
        )

        # ecCodes loop must ignore a subsequent stepType=='accum' WEASD record so snowpack SWE is preserved
        fake_msgs = [
            {"shortName": "ishf", "typeOfLevel": "surface", "level": 0, "stepType": "instant", "Ni": 2, "Nj": 2, "vals": np.full(4, -10.0, dtype=np.float32)},
            {"shortName": "2t", "typeOfLevel": "heightAboveGround", "level": 2, "stepType": "instant", "Ni": 2, "Nj": 2, "vals": np.full(4, 275.0, dtype=np.float32)},
            {"shortName": "sdwe", "typeOfLevel": "surface", "level": 0, "stepType": "instant", "Ni": 2, "Nj": 2, "vals": np.full(4, 42.0, dtype=np.float32)},
            {"shortName": "sdwe", "typeOfLevel": "surface", "level": 0, "stepType": "accum", "Ni": 2, "Nj": 2, "vals": np.full(4, 0.2, dtype=np.float32)},
        ]
        idx_iter = iter(range(len(fake_msgs)))

        class _FakeEccodes:
            @staticmethod
            def codes_grib_new_from_file(_f):
                return next(idx_iter, None)

            @staticmethod
            def codes_get(gid, key):
                return fake_msgs[gid][key]

            @staticmethod
            def codes_get_values(gid):
                return fake_msgs[gid]["vals"]

            @staticmethod
            def codes_release(_gid):
                pass

        cyc = datetime(2026, 12, 5, 3, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            seb_file = cache_dir / "hrrr_seb" / "20261205_hrrr.t03z.wrfsfcf09.grib2.seb"
            seb_file.parent.mkdir(parents=True, exist_ok=True)
            seb_file.write_bytes(b"0" * 12_000)
            with mock.patch.dict(sys.modules, {"eccodes": _FakeEccodes}):
                got = colab_v53_score_vs_hrrr._read_hrrr_seb_grib2(cyc, 9, cache_dir)
        self.assertIsNotNone(got)
        self.assertTrue(np.allclose(got["swe"], 42.0, atol=1e-4))

    def test_v538_bucket4_prep_export_and_notebook_contracts(self) -> None:
        """Verify ECHO v5.3.8 Bucket 4 prep, export, verification, and notebook invariants."""
        scripts_dir = str(REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import colab_v53_prep_boost
        import colab_da_report

        # 1) SEB-1b: seasonal_greenness (19..32 N) & exact < 2e-6 bisection inverse of legacy v5.3.7 S7b
        cyc_dec = datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc)
        g_33n = float(static_geo.seasonal_greenness(np.array([33.0], dtype=np.float32), cyc_dec)[0])
        self.assertLess(g_33n, 0.20)
        rng = np.random.default_rng(123)
        q_raw = rng.uniform(0.08, 0.35, size=(4, 16, 16)).astype(np.float32)
        lm = np.ones((16, 16), dtype=np.float32)
        lm[:4, :4] = 0.0
        sa = np.full((16, 16), 0.45, dtype=np.float32)
        sa[:, :4] = 0.15  # arid
        st = np.full((16, 16), 4.0, dtype=np.float32)
        # Forward legacy v5.3.7 S7b (w_blend=0.65 * clip((sa-0.25)/0.16, 0, 1)) for bisection-inverse check
        w_sub_7 = np.clip((sa - np.float32(0.25)) / np.float32(0.16), np.float32(0.0), np.float32(1.0))
        w_b7 = np.float32(0.65) * w_sub_7
        s_isba_7 = np.clip((q_raw - np.float32(0.06)) / np.float32(0.16), np.float32(0.0), np.float32(1.0))
        q_usda_7 = np.float32(0.10) + s_isba_7 * np.float32(0.26)
        q_cal_v537 = np.where((lm >= 0.5) & (w_sub_7 > 0.0), np.minimum(np.float32(0.485), np.maximum(q_raw, (np.float32(1.0) - w_b7) * q_raw + w_b7 * q_usda_7)), q_raw).astype(np.float32)
        q_inv = colab_v53_prep_boost.invert_v537_qsoil_calibration(q_cal_v537, lm, soil_type=st, soil_avail=sa)
        self.assertLess(float(np.max(np.abs(q_inv - q_raw))), 2.0e-6)

        # 2) P6-SFC1 / WIND-TOPO3: plane-detrended 5x5 sigma_h == 0.0 on tilted 2% ramp (incl. borders)
        yy, xx = np.mgrid[0:20, 0:20]
        ramp = (500.0 + 40.0 * xx + 30.0 * yy).astype(np.float32)
        sig_ramp = static_geo._local_terrain_std(ramp, half_w=2)
        self.assertLess(float(np.max(sig_ramp)), 1.0e-5)

        # 3) P2-DA4: compact LBC default n_rim=24 and theta_p_syn preservation
        sl = {
            "u": np.zeros((4, 30, 30), dtype=np.float32),
            "v": np.zeros((4, 30, 30), dtype=np.float32),
            "theta": np.full((4, 30, 30), 300.0, dtype=np.float32),
            "theta_p": np.full((4, 30, 30), -1.5, dtype=np.float32),
            "qv": np.full((4, 30, 30), 0.005, dtype=np.float32),
        }
        pk = fetch_drivers.extract_compact_lbc_slice(sl)
        self.assertEqual(int(pk["n_rim"]), 24)
        self.assertIn("theta_p_syn", pk)

        # 4) P9-SFC1: WGS-84 ellipsoidal IMS Polar Stereo differs by ~12.45 km vs spherical at Lake Ontario
        x_ell, y_ell = fetch_surface_analysis.latlon_to_ims_polar_stereo(np.array([43.25]), np.array([-80.0]))
        x_sph, y_sph = fetch_surface_analysis.latlon_to_ims_polar_stereo(np.array([43.25]), np.array([-80.0]), radius_m=6371200.0)
        shift_km = abs(float(y_ell[0] - y_sph[0])) / 1000.0
        self.assertTrue(11.5 <= shift_km <= 13.5)

        # 5) P12-PREP2: GFS pack-ice <= 265 K preserved in coastline_preserving_lake_interp
        slat = np.broadcast_to(np.linspace(58.0, 62.0, 5)[:, None], (5, 5))
        slon = np.broadcast_to(np.linspace(-86.0, -82.0, 5)[None, :], (5, 5))
        sst_pack = np.full((5, 5), 248.0, dtype=np.float64)
        ice_pack = np.ones((5, 5), dtype=np.float64)
        sst_o, ice_o = fetch_drivers.coastline_preserving_lake_interp(
            slat, slon, sst_pack, ice_pack, slat.astype(np.float32), slon.astype(np.float32), np.zeros((5, 5), dtype=np.float32)
        )
        self.assertTrue(np.allclose(ice_o, 1.0, atol=1e-4))
        self.assertTrue(np.allclose(sst_o, 271.35, atol=1e-2))

        # 6) P10-PREP1, P10-PREP2, NCH-A3c, P14-DA1, P13-PREP1
        okm_csv = "STID,LAT,LON,ELEV,TAIR,TDEW,WSPD,WDIR,PRES\nNRMN,35.24,-97.48,362,77,60,20,180,1004\n"
        okm_recs = fetch_obs.parse_okm_current_csv(okm_csv)
        self.assertIn("wspd_mph", okm_recs[0])
        self.assertNotIn("wspd_ms", okm_recs[0])
        self.assertEqual(fetch_obs.GPSRO_S3_BUCKET, "gnss-ro-data")
        cman_rows = fetch_obs._ndbc_obs_rows("ALSN6", 40.45, -73.80, 0.0, 180.0, 10.0, 1012.0, 10.0, 5.0)
        cman_v = [r for r in cman_rows if r["type"] == "V10m"][0]
        self.assertGreaterEqual(cman_v["error_std"], 2.0)
        self.assertLess(abs(cman_v["value"]), 9.8)  # reduced from 25 m tower to 10 m
        with tempfile.TemporaryDirectory() as td:
            obs_p = Path(td) / "obs.csv"
            mixed_rows = [
                {"station_id": f"METAR_K{i:03d}", "lat": 35.0, "lon": -97.0, "z_m": 2.0, "type": "T2m", "value": 290.0, "error_std": 1.0, "land_mask": 1.0}
                for i in range(40)
            ] + [
                {"station_id": f"RAOB_72{i:03d}", "lat": 35.0, "lon": -97.0, "z_m": 5000.0, "type": "T3D", "value": 260.0, "error_std": 0.8, "land_mask": 1.0}
                for i in range(20)
            ]
            fetch_obs.write_obs_csv(obs_p, mixed_rows, holdout_frac=0.25, seed=42)
            with open(obs_p, "r", encoding="utf-8") as fh:
                parsed_obs = list(csv.DictReader(fh))
            raob_held = [r for r in parsed_obs if r["station_id"].startswith("RAOB_") and r["holdout"] == "1"]
            self.assertEqual(len(raob_held), 0)
            # P13-PREP1: reject HTML masquerading as .h5
            bad_h5 = Path(td) / "bad.h5"
            with mock.patch.object(fetch_surface_analysis, "_download_bytes", return_value=b"<!DOCTYPE html>" + b"x" * 200):
                self.assertIsNone(fetch_surface_analysis._download_to_cache("https://example.com/a.h5", bad_h5))
            self.assertFalse(bad_h5.exists())

        # 7) P3-OUT1, P4-OUT1, P17-OUT1 in export_grib2.py
        hail_spec = [s for s in export_grib2.HRRR_UPP_SPECS if s.short_name == "HAIL"][0]
        self.assertEqual((hail_spec.discipline, hail_spec.category, hail_spec.parameter), (0, 1, 31))
        sec3 = export_grib2._build_grib2_section3_lcc(10, 10, latin1_deg=35.0, latin2_deg=57.0, lad_deg=35.0)
        self.assertEqual(sec3[46], 0x30)

        # 8) colab_da_report.py:42 regex matches non-DualRes [3DVar-GPU] too
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "run.log"
            lp.write_text(
                "[Boost Leg 1/4] duration=60.0 min fgat=ON\n"
                "[3DVar-GPU] Assimilated 1200 obs (Psfc=10, UA=200, Sfc=800, IPW=5, ABI=100, GPSRO=50, MW=35, QC_rej=12, Huber_dw=4) in 2.5 s | RPCG iters=18 (rel_res=0.09) | J: 1000.0 -> 450.0\n",
                encoding="utf-8",
            )
            legs = colab_da_report.parse_run_log(lp)
            self.assertEqual(len(legs), 1)
            self.assertEqual(legs[0]["assimilated"], 1200)

        # 9) scripts/echo_v538_colab.ipynb valid JSON and strictly 0 "H100" mentions
        nb_p = REPO_ROOT / "scripts" / "echo_v538_colab.ipynb"
        self.assertTrue(nb_p.exists())
        nb_txt = nb_p.read_text(encoding="utf-8")
        self.assertNotIn("h100", nb_txt.lower())
        nb_obj = json.loads(nb_txt)
        self.assertGreaterEqual(len(nb_obj.get("cells", [])), 8)

    def test_v539_isba_usda_s7b_restore_and_repair_v539_cached_init(self) -> None:
        """Verify ECHO v5.3.9 Bucket 3 (#258): PHYS-S7b restore, repair_v539_cached_init, and v539 notebook."""
        scripts_dir = str(REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import colab_v53_prep_boost

        ny, nx = 4, 6
        lm = np.ones((ny, nx), dtype=np.float32)
        lm[:, 4:] = 0.0  # cols 4..5 are water
        sa = np.full((ny, nx), 0.45, dtype=np.float32)
        sa[:, 0] = 0.15  # col 0 is arid (0-ULP untouched)
        sa[:, 4:] = 1.0  # water
        st = np.full((ny, nx), 6.0, dtype=np.float32)  # clay-loam
        st[:, 4:] = 0.0
        q_raw = np.full((4, ny, nx), 0.14, dtype=np.float32)
        q_raw[:, :, 0] = 0.07  # col 0 is arid desert soil (<= 0.08 -> 0-ULP untouched)
        q_raw[:, :, 4:] = 0.0
        gvf_ref = np.full((ny, nx), 0.18, dtype=np.float32)
        sig_ref = np.full((ny, nx), 12.5, dtype=np.float32)
        z0_ref = np.full((ny, nx), 0.25, dtype=np.float32)
        sst_ref = np.full((ny, nx), 280.5, dtype=np.float32)
        hice_ref = np.where(lm < 0.5, 0.22, 0.0).astype(np.float32)

        q_expected = fetch_drivers.calibrate_driver_isba_to_usda_soil_moisture(
            q_raw, lm, soil_type=st, soil_avail=sa
        )

        with tempfile.TemporaryDirectory() as td:
            # (1) Cached v5.3.8 GDPS/ISBA init (v538_init_repaired=1, non-SMAP) -> restores PHYS-S7b
            #     while keeping gvf, sigma_h, z0_land, deep-lake sst, and h_ice 0-ULP bit-for-bit!
            p_v538 = Path(td) / "v538_gdps_init.nc"
            with _FakeNCDataset(str(p_v538), "w") as ds:
                ds.source_model = "GDPS_15km"
                ds.v537_init_repaired = np.int32(1)
                ds.v538_init_repaired = np.int32(1)
                ds.createDimension("y", ny)
                ds.createDimension("x", nx)
                ds.createDimension("soil", 4)
                ds.createVariable("land_mask", "f4", ("y", "x"))[:] = lm
                ds.createVariable("soil_avail", "f4", ("y", "x"))[:] = sa
                ds.createVariable("soil_type", "f4", ("y", "x"))[:] = st
                ds.createVariable("q_soil", "f4", ("soil", "y", "x"))[:] = q_raw.copy()
                ds.createVariable("gvf", "f4", ("y", "x"))[:] = gvf_ref.copy()
                ds.createVariable("sigma_h", "f4", ("y", "x"))[:] = sig_ref.copy()
                ds.createVariable("z0_land", "f4", ("y", "x"))[:] = z0_ref.copy()
                ds.createVariable("sst", "f4", ("y", "x"))[:] = sst_ref.copy()
                ds.createVariable("h_ice", "f4", ("y", "x"))[:] = hice_ref.copy()

            rep1 = colab_v53_prep_boost.repair_v539_cached_init(p_v538, dataset_cls=_FakeNCDataset)
            self.assertFalse(rep1["already_repaired"])
            self.assertEqual(rep1["qsoil_calibrated_cells"], ny * 3)  # cols 1, 2, 3 (humid land)
            with _FakeNCDataset(str(p_v538), "r") as ds:
                self.assertEqual(int(getattr(ds, "v539_init_repaired", 0)), 1)
                q_out = ds.variables["q_soil"][:]
                self.assertTrue(np.allclose(q_out, q_expected, atol=1e-6))
                # Arid (col 0) and water (cols 4..5) strictly 0-ULP untouched
                self.assertTrue(np.array_equal(q_out[:, :, 0], q_raw[:, :, 0]))
                self.assertTrue(np.array_equal(q_out[:, :, 4:], q_raw[:, :, 4:]))
                # v5.3.8 wins strictly 0-ULP untouched
                self.assertTrue(np.array_equal(ds.variables["gvf"][:], gvf_ref))
                self.assertTrue(np.array_equal(ds.variables["sigma_h"][:], sig_ref))
                self.assertTrue(np.array_equal(ds.variables["z0_land"][:], z0_ref))
                self.assertTrue(np.array_equal(ds.variables["sst"][:], sst_ref))
                self.assertTrue(np.array_equal(ds.variables["h_ice"][:], hice_ref))

            # Second call is O(1) idempotent no-op
            rep2 = colab_v53_prep_boost.repair_v539_cached_init(p_v538, dataset_cls=_FakeNCDataset)
            self.assertTrue(rep2["already_repaired"])
            self.assertEqual(rep2["qsoil_calibrated_cells"], 0)

            # (2) SMAP-stamped or GFS cached v5.3.8 init -> q_soil strictly 0-ULP untouched
            for fname, src_m, smap_f in (
                ("v538_smap_init.nc", "GDPS_15km", 1),
                ("v538_gfs_init.nc", "GFS_0p25", 0),
            ):
                p_skip = Path(td) / fname
                with _FakeNCDataset(str(p_skip), "w") as ds:
                    ds.source_model = src_m
                    ds.v537_init_repaired = np.int32(1)
                    ds.v538_init_repaired = np.int32(1)
                    if smap_f:
                        ds.v537_smap_stamped = np.int32(1)
                    ds.createDimension("y", ny)
                    ds.createDimension("x", nx)
                    ds.createDimension("soil", 4)
                    ds.createVariable("land_mask", "f4", ("y", "x"))[:] = lm
                    ds.createVariable("soil_avail", "f4", ("y", "x"))[:] = sa
                    ds.createVariable("soil_type", "f4", ("y", "x"))[:] = st
                    ds.createVariable("q_soil", "f4", ("soil", "y", "x"))[:] = q_raw.copy()
                rep_s = colab_v53_prep_boost.repair_v539_cached_init(p_skip, dataset_cls=_FakeNCDataset)
                self.assertFalse(rep_s["already_repaired"])
                self.assertEqual(rep_s["qsoil_calibrated_cells"], 0)
                with _FakeNCDataset(str(p_skip), "r") as ds:
                    self.assertEqual(int(getattr(ds, "v539_init_repaired", 0)), 1)
                    self.assertTrue(np.array_equal(ds.variables["q_soil"][:], q_raw))

            # (3) Cached v5.3.7 init running repair_v538_cached_init -> does NOT invert q_soil,
            #     stamps v539_init_repaired=1 so subsequent repair_v539_cached_init never double-calibrates!
            p_v537 = Path(td) / "v537_gdps_init.nc"
            with _FakeNCDataset(str(p_v537), "w") as ds:
                ds.source_model = "GDPS_15km"
                ds.v537_init_repaired = np.int32(1)
                ds.createDimension("y", ny)
                ds.createDimension("x", nx)
                ds.createDimension("soil", 4)
                ds.createVariable("land_mask", "f4", ("y", "x"))[:] = lm
                ds.createVariable("soil_avail", "f4", ("y", "x"))[:] = sa
                ds.createVariable("soil_type", "f4", ("y", "x"))[:] = st
                ds.createVariable("q_soil", "f4", ("soil", "y", "x"))[:] = q_expected.copy()
            rep_v8 = colab_v53_prep_boost.repair_v538_cached_init(p_v537, dataset_cls=_FakeNCDataset)
            self.assertEqual(rep_v8["qsoil_inverted_cells"], 0)
            rep_v9_after = colab_v53_prep_boost.repair_v539_cached_init(p_v537, dataset_cls=_FakeNCDataset)
            self.assertTrue(rep_v9_after["already_repaired"])
            with _FakeNCDataset(str(p_v537), "r") as ds:
                self.assertTrue(np.array_equal(ds.variables["q_soil"][:], q_expected))

        # (4) prep/echo_prep.py restores PHYS-S7b when smap_cells == 0 on ISBA drivers
        prep_src = (REPO_ROOT / "prep" / "echo_prep.py").read_text(encoding="utf-8")
        self.assertIn("calibrate_driver_isba_to_usda_soil_moisture", prep_src)
        self.assertIn("smap_cells == 0", prep_src)
        self.assertIn("nc.v539_init_repaired = 1", prep_src)

        # (5) scripts/echo_v539_colab.ipynb valid JSON, 0 "H100" mentions, smart v538 cache reuse
        nb9_p = REPO_ROOT / "scripts" / "echo_v539_colab.ipynb"
        self.assertTrue(nb9_p.exists())
        nb9_txt = nb9_p.read_text(encoding="utf-8")
        self.assertNotIn("h100", nb9_txt.lower())
        nb9_obj = json.loads(nb9_txt)
        self.assertGreaterEqual(len(nb9_obj.get("cells", [])), 8)
        self.assertIn("v538_lbc_cache", nb9_txt)
        self.assertIn("boost_obs_cache_v538", nb9_txt)
        self.assertIn("runs_v539", nb9_txt)

    def test_v540_bucket4_atms_gpsipw_buoy_static_geo_s7b_z10_and_notebook(self) -> None:
        """Verify ECHO v5.4.0 Bucket 4: ATMS enum, MADIS GPS-IPW, buoy wind, static_geo, S7b, z1=10m & v540 nb."""
        scripts_dir = str(REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import colab_v53_prep_boost
        import grid as echo_grid
        import verify as echo_verify

        cyc = datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc)
        bbox = (25.0, -110.0, 50.0, -65.0)

        # (1) ATMS LandSeaMask 8-bit category enum: {0, 6, 7} = ocean (window channels kept!),
        #     {1, 2, 3, 4, 5} = land/coast/inland water (window channels screened!).
        n_scan, n_beam = 2, 20
        lat = np.full((n_scan, n_beam), 32.0, dtype=np.float64)
        lon = np.linspace(-92.0, -78.0, n_beam, dtype=np.float64)[None, :].repeat(n_scan, axis=0)
        zen = np.full((n_scan, n_beam), 15.0, dtype=np.float64)
        bt = np.full((n_scan, n_beam, 22), 250.0, dtype=np.float64)
        # Beam 8 = Deep Ocean (7), Beam 9 = Moderate Ocean (6), Beam 10 = Shallow Ocean (0), Beam 11 = Land (1)
        lsm = np.ones((n_scan, n_beam), dtype=np.float64)
        lsm[:, 8] = 7.0
        lsm[:, 9] = 6.0
        lsm[:, 10] = 0.0
        lsm[:, 11] = 1.0
        atms_rows = fetch_obs.parse_atms_sdr_dataset(
            {"Latitude": lat, "Longitude": lon, "SatelliteZenithAngle": zen, "BrightnessTemperature": bt, "LandSeaMask": lsm},
            bbox, satellite="N20", cycle_utc=cyc, scan_utc=cyc, thin_km=5.0, edge_skip=6,
        )
        ocean_win = [r for r in atms_rows if r["land_mask"] == 0.0 and int(r["z_m"]) in (0, 1, 2, 4)]
        land_win = [r for r in atms_rows if r["land_mask"] == 1.0 and int(r["z_m"]) in (0, 1, 2, 4)]
        self.assertGreater(len(ocean_win), 0, "ATMS ocean enum {0, 6, 7} must retain window channels!")
        self.assertEqual(len(land_win), 0, "ATMS land/coast enum must screen window channels!")

        # (2) NOAA MADIS LDAD/gpsmet NetCDF parser (cm -> mm conversion, PWAT type, station dedup)
        self.assertIn("LDAD/gpsmet/netCDF", fetch_obs.GPS_IPW_API_URL)
        class _FakeVar:
            def __init__(self, arr, units=""):
                self._a = np.asarray(arr)
                self.units = units
            def __getitem__(self, item):
                return self._a[item]
        t_ep = cyc.timestamp()
        fake_gps_ds = {
            "latitude": _FakeVar([35.2, 35.2, 40.0]),
            "longitude": _FakeVar([-97.4, -97.4, -85.0]),
            "elevation": _FakeVar([350.0, 350.0, 210.0]),
            "stationId": _FakeVar([b"LMNO", b"LMNO", b"INDD"]),
            "observationTime": _FakeVar([t_ep - 600.0, t_ep - 120.0, t_ep + 300.0]),
            "precipWater": _FakeVar([2.40, 2.55, 1.80], units="cm"),
            "precipWaterDD": _FakeVar([b"V", b"V", b"S"]),
        }
        gps_rows = fetch_obs.parse_madis_gpsmet_dataset(fake_gps_ds, bbox, cyc, window_min=45)
        self.assertEqual(len(gps_rows), 2)
        by_sid = {r["station_id"]: r for r in gps_rows}
        self.assertEqual(by_sid["GPS_LMNO"]["type"], "PWAT")
        self.assertAlmostEqual(by_sid["GPS_LMNO"]["value"], 25.5, places=2)
        self.assertAlmostEqual(by_sid["GPS_INDD"]["value"], 18.0, places=2)

        # (3) Logarithmic marine buoy / C-MAN wind height reduction to 10 m
        w10_cman = fetch_obs.reduce_marine_wind_to_10m(12.0, 25.0)
        self.assertLess(w10_cman, 11.2)
        self.assertGreater(w10_cman, 10.5)
        self.assertAlmostEqual(fetch_obs.reduce_marine_wind_to_10m(10.0, 10.0), 10.0, places=6)
        fake_mar_ds = type("_FakeDS", (), {"variables": {
            "latitude": _FakeVar([40.45, 36.00]),
            "longitude": _FakeVar([-73.80, -74.50]),
            "elevation": _FakeVar([28.0, 0.0]),
            "stationId": _FakeVar([b"ALSN6", b"44014"]),
            "observationTime": _FakeVar([t_ep, t_ep]),
            "windDir": _FakeVar([180.0, 180.0]),
            "windSpeed": _FakeVar([12.0, 12.0]),
            "windDirDD": _FakeVar([b"V", b"V"]),
            "windSpeedDD": _FakeVar([b"V", b"V"]),
        }})()
        mar_rows = fetch_obs.parse_madis_netcdf_dataset(fake_mar_ds, "maritime", bbox, cyc, window_min=30)
        v_cman = [r for r in mar_rows if r["station_id"] == "BUOY_ALSN6" and r["type"] == "V10m"][0]
        v_buoy = [r for r in mar_rows if r["station_id"] == "BUOY_44014" and r["type"] == "V10m"][0]
        self.assertLess(abs(v_cman["value"]), 11.2)  # 28 m tower reduced to 10 m
        self.assertGreaterEqual(v_cman["error_std"], 2.2)
        self.assertAlmostEqual(abs(v_buoy["value"]), 12.0, places=2)  # 10 m buoy untouched

        # (4) static_geo: decoupled hydraulic soil_avail + airport/suburb urban_frac <= 0.55
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            lat_1d = np.linspace(24.0, 50.0, 27, dtype=np.float32)
            lon_1d = np.linspace(-105.0, -75.0, 31, dtype=np.float32)
            ny_lc, nx_lc = len(lat_1d), len(lon_1d)
            np.savez_compressed(
                str(cdir / "na_landcover_1km.npz"),
                lat=lat_1d, lon=lon_1d,
                z0_sum_u8=np.full((ny_lc, nx_lc), 140, dtype=np.uint8),
                z0_win_u8=np.full((ny_lc, nx_lc), 90, dtype=np.uint8),
                soil_sum_u8=np.full((ny_lc, nx_lc), int(round(0.45 * 250)), dtype=np.uint8),
                soil_win_u8=np.full((ny_lc, nx_lc), int(round(0.22 * 250)), dtype=np.uint8),
                emiss_sum_u8=np.full((ny_lc, nx_lc), 162, dtype=np.uint8),
                emiss_win_u8=np.full((ny_lc, nx_lc), 112, dtype=np.uint8),
                alb_sum_u8=np.full((ny_lc, nx_lc), 45, dtype=np.uint8),
                alb_win_u8=np.full((ny_lc, nx_lc), 58, dtype=np.uint8),
                veg_sum_u8=np.full((ny_lc, nx_lc), 195, dtype=np.uint8),
                veg_win_u8=np.full((ny_lc, nx_lc), 45, dtype=np.uint8),
                dom_class_u8=np.full((ny_lc, nx_lc), 6, dtype=np.uint8),
            )
            la2 = np.full((6, 6), 35.0, dtype=np.float32)
            lo2 = np.full((6, 6), -95.0, dtype=np.float32)
            lm2 = np.ones((6, 6), dtype=np.float32)
            ht2 = np.full((6, 6), 200.0, dtype=np.float32)
            um2 = np.zeros((6, 6), dtype=np.float32)
            um2[2:4, 2:4] = 1.0  # small airport/suburban patch (dom_class=6 -> earthenv_urban=0)
            res_win = static_geo.classify_na_biome_surface_params(
                la2, lo2, lm2, ht2, urban_mask=um2, cache_dir=cdir, cycle_utc=cyc
            )
            # v5.4.2 (#338): Reverted so_w_mod -> so_w on Grass (dom_class=6, so_s=0.45 <= 0.45):
            # soil_avail = (1 - g)*0.22 + g*0.45 ~= 0.245 in December (NOT inflated so_w_mod ~0.35!).
            self.assertGreater(float(res_win["soil_avail"][0, 0]), 0.22)
            self.assertLess(float(res_win["soil_avail"][0, 0]), 0.28)
            # Airport/grassland urban patch capped <= 0.55!
            self.assertLessEqual(float(np.max(res_win["urban_frac"])), 0.55 + 1e-6)

        # (5) v5.4.2 single-count ISBA->USDA S7b (w_blend=0.70, so_sum aridity 0.30..0.46 * ISBA wetness 0.12..0.20)
        lm_s = np.ones((2, 3), dtype=np.float32)
        lm_s[0, 2] = 0.0  # water
        st_s = np.full((2, 3), 4.0, dtype=np.float32)
        sa_s = np.array([[0.55, 0.55, 1.0], [0.25, 0.55, 0.55]], dtype=np.float32)
        q_s = np.array([[0.11, 0.20, 0.20], [0.20, 0.20, 0.40]], dtype=np.float32)
        smap_m = np.zeros((2, 3), dtype=bool)
        smap_m[1, 1] = True
        q_out_s = fetch_drivers.calibrate_driver_isba_to_usda_soil_moisture(
            q_s, lm_s, soil_type=st_s, soil_sum=sa_s, smap_valid_mask=smap_m
        )
        self.assertEqual(q_out_s[0, 0], q_s[0, 0])  # dry q<=0.12 untouched (0-ULP)
        self.assertEqual(q_out_s[0, 2], q_s[0, 2])  # water untouched (0-ULP)
        self.assertEqual(q_out_s[1, 0], q_s[1, 0])  # arid so_sum<=0.30 untouched (0-ULP)
        self.assertEqual(q_out_s[1, 1], q_s[1, 1])  # SMAP untouched (0-ULP)
        self.assertEqual(q_out_s[1, 2], q_s[1, 2])  # rain-wet untouched (0-ULP)
        # Humid SE/Midwest land (q=0.20, so_sum=0.55) calibrated with single-count w_blend=0.70
        exp_q = 0.30 * 0.20 + 0.70 * (0.10 + ((0.20 - 0.06) / 0.16) * 0.26)
        self.assertAlmostEqual(float(q_out_s[0, 1]), exp_q, places=5)

        # (6) Exact z_1 = 10.0 m (dz_0 = 20.0 m) vertical grid sync across grid.py and verify.py
        preset_conus = echo_grid.PRESETS["hrrr_hrdps_2km"]
        coords_c = echo_grid.build_grid_coords(preset_conus)
        zw_g = coords_c["zeta_w"]
        zw_v = echo_verify._compute_zeta_w(preset_conus.nz, preset_conus.z_top, preset_conus.dz_stretch)
        self.assertAlmostEqual(float(zw_g[1] - zw_g[0]), 20.0, places=4)
        self.assertAlmostEqual(float(coords_c["zeta_s"][0]), 10.0, places=4)
        np.testing.assert_allclose(zw_g, zw_v, rtol=0.0, atol=1e-12)

        # (7) colab_v53_prep_boost v540_grid_z10 guard & _repo_root
        self.assertTrue(colab_v53_prep_boost._repo_root.is_dir())
        with tempfile.TemporaryDirectory() as td:
            p_old = Path(td) / "old_init.nc"
            p_new = Path(td) / "new_init.nc"
            with _FakeNCDataset(str(p_old), "w") as ds:
                ds.v539_init_repaired = np.int32(1)
            with _FakeNCDataset(str(p_new), "w") as ds:
                ds.v540_grid_z10 = np.int32(1)
                ds.v540_init_repaired = np.int32(1)
            self.assertFalse(colab_v53_prep_boost.is_v540_grid_z10_compatible(p_old, dataset_cls=_FakeNCDataset))
            self.assertTrue(colab_v53_prep_boost.is_v540_grid_z10_compatible(p_new, dataset_cls=_FakeNCDataset))

        # (8) Verifier #300 regression checks: bytes .units + fill value in GPS-IPW,
        #     Lake Ontario buoy (ev=74.7 m MSL) NOT reduced, reduce_marine_wind_to_10m(10.0, None),
        #     and fractional coastal land_mask=0.25 populated without water sentinels
        fake_gps_bytes = {
            "latitude": _FakeVar([35.2, 36.0]),
            "longitude": _FakeVar([-97.4, -96.0]),
            "elevation": _FakeVar([350.0, 300.0]),
            "stationId": _FakeVar([b"OK01", b"OK02"]),
            "observationTime": _FakeVar([t_ep, t_ep]),
            "precipWater": _FakeVar([0.025, 99999.0], units=b"m"),
            "precipWaterDD": _FakeVar([b"V", b"V"]),
        }
        gps_b_rows = fetch_obs.parse_madis_gpsmet_dataset(fake_gps_bytes, bbox, cyc, window_min=45)
        self.assertEqual(len(gps_b_rows), 1)
        self.assertAlmostEqual(gps_b_rows[0]["value"], 25.0, places=2)

        self.assertEqual(fetch_obs.reduce_marine_wind_to_10m(10.0, None), 10.0)
        fake_gl_ds = type("_FakeDS", (), {"variables": {
            "latitude": _FakeVar([43.62]),
            "longitude": _FakeVar([-77.40]),
            "elevation": _FakeVar([74.7]),  # Lake Ontario MSL elevation — standard 3m buoy!
            "stationId": _FakeVar([b"45012"]),
            "observationTime": _FakeVar([t_ep]),
            "windDir": _FakeVar([180.0]),
            "windSpeed": _FakeVar([10.0]),
            "windDirDD": _FakeVar([b"V"]),
            "windSpeedDD": _FakeVar([b"V"]),
        }})()
        gl_rows = fetch_obs.parse_madis_netcdf_dataset(fake_gl_ds, "maritime", bbox, cyc, window_min=30)
        v_gl = [r for r in gl_rows if r["type"] == "V10m"][0]
        self.assertAlmostEqual(abs(v_gl["value"]), 10.0, places=3)
        self.assertAlmostEqual(v_gl["error_std"], 1.2, places=3)

        lm_c = np.array([[0.0, 0.25, 1.0], [0.0, 0.25, 1.0]], dtype=np.float32)
        la_c = np.full((2, 3), 35.0, dtype=np.float32)
        lo_c = np.full((2, 3), -76.0, dtype=np.float32)
        ht_c = np.where(lm_c > 0.01, 10.0, 0.0).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(static_geo, "_load_or_build_na_landcover", return_value=None):
                geo_c = static_geo.classify_na_biome_surface_params(la_c, lo_c, lm_c, ht_c, cache_dir=td)
        self.assertGreater(float(geo_c["z0_land"][0, 1]), 0.01)
        self.assertAlmostEqual(float(geo_c["z0_land"][0, 0]), 0.001, places=6)

    def test_v541_bucket3_coastal_moat_soil_avail_s7b_buoy_gpsro_repair(self) -> None:
        """Verify ECHO v5.4.1 Bucket 3: 277.5 K coastal moat fix, moderated soil_avail & S7b, buoy restriction, GPS-RO cache reuse, and repair_v541_cached_init."""
        import io
        import contextlib
        import colab_v53_prep_boost

        # (1) 277.5 K shoreline moat fix: coastline_preserving_lake_interp populates 0.50 <= lm < 0.99
        #     with real ocean SST while keeping ice_frac == 0.0 on 0.50 <= lm < 0.99!
        src_lat = np.array([[26.0, 26.0], [27.0, 27.0]], dtype=np.float32)
        src_lon = np.array([[-81.0, -80.0], [-81.0, -80.0]], dtype=np.float32)
        src_sst = np.full((2, 2), 298.5, dtype=np.float32)
        src_ice = np.full((2, 2), 0.4, dtype=np.float32)
        dst_lat = np.full((1, 4), 26.5, dtype=np.float32)
        dst_lon = np.array([[-80.8, -80.6, -80.4, -80.2]], dtype=np.float32)
        dst_lm = np.array([[0.0, 0.50, 0.875, 1.0]], dtype=np.float32)
        sst_o, ice_o = fetch_drivers.coastline_preserving_lake_interp(
            src_lat, src_lon, src_sst, src_ice, dst_lat, dst_lon, dst_lm, fallback_sst_k=277.5
        )
        self.assertAlmostEqual(float(sst_o[0, 0]), 298.5, places=3)  # lm=0.0 open ocean
        self.assertAlmostEqual(float(sst_o[0, 1]), 298.5, places=3)  # lm=0.50 coastal pixel (no 277.5 K moat!)
        self.assertAlmostEqual(float(sst_o[0, 2]), 298.5, places=3)  # lm=0.875 coastal pixel (no 277.5 K moat!)
        self.assertAlmostEqual(float(sst_o[0, 3]), 277.5, places=3)  # lm=1.0 pure inland untouched
        self.assertAlmostEqual(float(ice_o[0, 0]), 0.4, places=3)    # lm < 0.5 gets ice
        self.assertEqual(float(ice_o[0, 1]), 0.0)                    # lm=0.50 does NOT falsely get ice
        self.assertEqual(float(ice_o[0, 2]), 0.0)                    # lm=0.875 does NOT falsely get ice

        # (2) Restrict reduce_marine_wind_to_10m strictly to elevated towers (z_anem_m > 12.0 m)
        self.assertEqual(fetch_obs.reduce_marine_wind_to_10m(8.0, 3.0), 8.0)   # 3 m NDBC buoy NOT scaled upward
        self.assertEqual(fetch_obs.reduce_marine_wind_to_10m(8.0, 5.0), 8.0)   # 5 m NDBC buoy NOT scaled upward
        self.assertEqual(fetch_obs.reduce_marine_wind_to_10m(8.0, 12.0), 8.0)  # <= 12 m untouched
        self.assertLess(fetch_obs.reduce_marine_wind_to_10m(12.0, 25.0), 11.2) # 25 m C-MAN reduced to 10 m

        # (3) GPS-IPW transparency logging + GPS-RO cache reuse from case_dir/raw_grib/sat_obs
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            case_dir = td_p / "case"
            sat_dir = case_dir / "raw_grib" / "sat_obs"
            sat_dir.mkdir(parents=True, exist_ok=True)
            (sat_dir / "atmPrf_nrt_2026_339.tar.gz").write_bytes(b"fake-tar")
            cache_dir = td_p / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            out_csv = td_p / "obs_hr_0000z.csv"
            t0 = datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc)
            seen_gpsro_cache: list[Path] = []

            def _fake_gpsro(bbox, cycle_utc=None, window_min=45, cache_dir=None, max_files=80):
                seen_gpsro_cache.append(Path(cache_dir))
                return []

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), \
                 mock.patch.object(fetch_obs, "fetch_eccc_swob", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_madis_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_gps_ipw_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_nexrad_vad_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_goes_abi_radiance_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_goes_amv_obs", return_value=[]), \
                 mock.patch.object(fetch_obs, "fetch_gpsro_obs", side_effect=_fake_gpsro), \
                 mock.patch.object(fetch_obs, "fetch_microwave_obs", return_value=[]):
                colab_v53_prep_boost.build_leg_obs(
                    "leg0_0000z", (25.0, -100.0, 45.0, -80.0), t0, t0, out_csv, cache_dir,
                    is_init_leg=True, enable_w51=True, case_dir=case_dir,
                )
            self.assertIn("GPS-IPW: 0 rows", buf.getvalue())
            self.assertEqual(seen_gpsro_cache, [sat_dir])

        # (4) Fast in-place repair_v541_cached_init on a cached v540 echo_init.nc (idempotent, no double-cal)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            init_p = td_p / "echo_init.nc"
            ny, nx = 2, 4
            lm = np.array([[0.0, 0.50, 0.875, 1.0], [0.0, 0.50, 0.875, 1.0]], dtype=np.float32)
            sst = np.array([[297.0, 277.5, 277.5, 277.5], [296.0, 277.5, 277.5, 277.5]], dtype=np.float32)
            st = np.full((ny, nx), 4.0, dtype=np.float32)
            sa = np.array([[1.0, 0.45, 0.20, 0.45], [1.0, 0.45, 0.20, 0.45]], dtype=np.float32)
            q_raw = np.full((4, ny, nx), 0.18, dtype=np.float32)
            # Simulate v5.4.0's un-gated w_blend=0.35 S7b (wetness gate 0.08..0.18) stored in cached v540 init
            w_wet_540 = np.clip((q_raw - np.float32(0.08)) / np.float32(0.10), 0.0, 1.0)
            s_isba_540 = np.clip((q_raw - np.float32(0.06)) / np.float32(0.16), 0.0, 1.0)
            q_usda_540 = np.float32(0.10) + s_isba_540 * np.float32(0.26)
            wb_540 = np.float32(0.35) * w_wet_540
            q_v540 = np.where(
                lm[None, :, :] >= np.float32(0.5),
                np.minimum(np.float32(0.485), np.maximum(q_raw, (np.float32(1.0) - wb_540) * q_raw + wb_540 * q_usda_540)),
                q_raw,
            ).astype(np.float32)
            q_expected_v541 = fetch_drivers.calibrate_driver_isba_to_usda_soil_moisture(
                q_raw, lm, soil_type=st, soil_avail=sa, w_blend_max=0.50
            )
            with _FakeNCDataset(str(init_p), "w") as ds:
                ds.source_model = "GDPS_15km"
                ds.v540_grid_z10 = np.int32(1)
                ds.v540_init_repaired = np.int32(1)
                ds.createVariable("land_mask", "f4", ("y", "x"))[:] = lm
                ds.createVariable("sst", "f4", ("y", "x"))[:] = sst
                ds.createVariable("soil_type", "f4", ("y", "x"))[:] = st
                ds.createVariable("soil_avail", "f4", ("y", "x"))[:] = sa
                ds.createVariable("q_soil", "f4", ("soil", "y", "x"))[:] = q_v540
            rep1 = colab_v53_prep_boost.repair_v541_cached_init(
                init_p, static_geo_dir=td_p / "empty_geo", dataset_cls=_FakeNCDataset
            )
            self.assertFalse(rep1["already_repaired"])
            self.assertEqual(rep1["coastal_sst_repaired_cells"], 4)
            with _FakeNCDataset(str(init_p), "r") as ds:
                self.assertEqual(int(getattr(ds, "v541_init_repaired", 0)), 1)
                sst_after = np.asarray(ds.variables["sst"][:], dtype=np.float32)
                q_after = np.asarray(ds.variables["q_soil"][:], dtype=np.float32)
            # Coastal moat cells (cols 1, 2) got NN ocean SST (297 / 296), pure land (col 3) untouched
            np.testing.assert_allclose(sst_after[0, 1:3], 297.0, atol=1e-4)
            np.testing.assert_allclose(sst_after[1, 1:3], 296.0, atol=1e-4)
            np.testing.assert_allclose(sst_after[:, 3], 277.5, atol=1e-4)
            # q_soil matches exact single-count v5.4.1 S7b (no double-calibration, col 2 sa=0.20 reverted to q_raw=0.18!)
            np.testing.assert_allclose(q_after, q_expected_v541, atol=1e-5)
            # Second call is 100% idempotent
            rep2 = colab_v53_prep_boost.repair_v541_cached_init(
                init_p, static_geo_dir=td_p / "empty_geo", dataset_cls=_FakeNCDataset
            )
            self.assertTrue(rep2["already_repaired"])
            self.assertEqual(rep2["coastal_sst_repaired_cells"], 0)
            self.assertEqual(rep2["qsoil_calibrated_cells"], 0)

    def test_v542_bucket3_deep_tsoil_s7b_moisture_static_geo_repair_and_solstice(self) -> None:
        """Verify ECHO v5.4.2 Bucket 3 (#338/#339): GDPS deep t_soil, single-count S7b, q->r units,
        biome-targeted winter albedo + DOY=172 Summer Solstice neutrality, aridity-gated greenness,
        oversample=1 binary mask, and 0-ULP idempotent repair_v542_cached_init."""
        import colab_v53_prep_boost

        cyc_win = datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc)  # DOY=339 Winter
        cyc_sum = datetime(2026, 6, 21, 0, 0, tzinfo=timezone.utc)  # DOY=172 Summer Solstice

        # (1) Biome-targeted winter albedo_land + DOY=172 Summer Solstice neutrality + aridity-gated greenness
        #     Build a pre-baked v2 EarthEnv npz covering all key biomes:
        #     col 0=Decid(3), col 1=Mixed(4), col 2=Shrub(5), col 3=Grass(6), col 4=Crop(7), col 5=Barren(11)
        #     row 0=27N (subtropical MEX_STX), row 1=40N (temperate CONUS)
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            lat_1d = np.array([27.0, 40.0], dtype=np.float32)
            lon_1d = np.array([-100.0, -96.0, -92.0, -88.0, -84.0, -80.0], dtype=np.float32)
            cls_ids = [3, 4, 5, 6, 7, 11]
            # Old pre-baked v2 winter albedos from before v5.4.2
            old_alb_w = {3: 0.20, 4: 0.17, 5: 0.22, 6: 0.23, 7: 0.22, 11: 0.28}
            lut_by_id = {row[0]: row for row in static_geo._EARTHENV_SEASONAL_CLASSES}
            # Verify _EARTHENV_SEASONAL_CLASSES itself has exact v5.4.2 values
            self.assertAlmostEqual(lut_by_id[3][8], 0.155, places=6)
            self.assertAlmostEqual(lut_by_id[4][8], 0.145, places=6)
            self.assertAlmostEqual(lut_by_id[5][8], 0.220, places=6)  # Shrub untouched
            self.assertAlmostEqual(lut_by_id[6][8], 0.200, places=6)
            self.assertAlmostEqual(lut_by_id[7][8], 0.180, places=6)
            self.assertAlmostEqual(lut_by_id[11][8], 0.280, places=6)  # Barren untouched

            shp = (2, 6)
            so_s_u8 = np.zeros(shp, dtype=np.uint8)
            so_w_u8 = np.zeros(shp, dtype=np.uint8)
            al_s_u8 = np.zeros(shp, dtype=np.uint8)
            al_w_u8 = np.zeros(shp, dtype=np.uint8)
            vg_s_u8 = np.zeros(shp, dtype=np.uint8)
            vg_w_u8 = np.zeros(shp, dtype=np.uint8)
            dom_u8 = np.zeros(shp, dtype=np.uint8)
            for ci, cid in enumerate(cls_ids):
                row = lut_by_id[cid]
                so_s_u8[:, ci] = int(round(row[3] * 250))
                so_w_u8[:, ci] = int(round(row[4] * 250))
                al_s_u8[:, ci] = int(round(row[7] * 250))
                al_w_u8[:, ci] = int(round(old_alb_w[cid] * 250))
                vg_s_u8[:, ci] = int(round(row[9] * 250))
                vg_w_u8[:, ci] = int(round(row[10] * 250))
                dom_u8[:, ci] = cid
            np.savez_compressed(
                str(cdir / "na_landcover_1km.npz"),
                lat=lat_1d, lon=lon_1d,
                z0_sum_u8=np.full(shp, 140, dtype=np.uint8),
                z0_win_u8=np.full(shp, 100, dtype=np.uint8),
                soil_sum_u8=so_s_u8, soil_win_u8=so_w_u8,
                emiss_sum_u8=np.full(shp, 165, dtype=np.uint8),
                emiss_win_u8=np.full(shp, 120, dtype=np.uint8),
                alb_sum_u8=al_s_u8, alb_win_u8=al_w_u8,
                veg_sum_u8=vg_s_u8, veg_win_u8=vg_w_u8,
                dom_class_u8=dom_u8,
                source=np.array("EarthEnv_1km_Consensus_Seasonal_v2"),
            )
            lon2, lat2 = np.meshgrid(lon_1d, lat_1d)
            lm2 = np.ones(shp, dtype=np.float32)
            ht2 = np.full(shp, 200.0, dtype=np.float32)

            res_win = static_geo.classify_na_biome_surface_params(lat2, lon2, lm2, ht2, cache_dir=cdir, cycle_utc=cyc_win)
            res_sum = static_geo.classify_na_biome_surface_params(lat2, lon2, lm2, ht2, cache_dir=cdir, cycle_utc=cyc_sum)

            # Winter (40N, row 1): Decid/Mixed/Grass/Crop darkened; Shrub (col 2) & Barren (col 5) untouched!
            self.assertLess(float(res_win["albedo_land"][1, 0]), 0.165)     # Deciduous ~0.153
            self.assertLess(float(res_win["albedo_land"][1, 1]), 0.152)     # Mixed ~0.144
            self.assertAlmostEqual(float(res_win["albedo_land"][1, 2]), 0.2156, places=2)  # Shrub ~0.22 untouched
            self.assertLess(float(res_win["albedo_land"][1, 3]), 0.205)     # Grass ~0.198
            self.assertLess(float(res_win["albedo_land"][1, 4]), 0.186)     # Crop ~0.179
            self.assertAlmostEqual(float(res_win["albedo_land"][1, 5]), 0.280, places=2)   # Barren 0.28 untouched

            # Subtropical (27N, row 0): Arid Shrub (col 2, so_s=0.30) stays winter-dormant (g ~0.11, NOT 0.412!)
            g_27_arid = float(static_geo.seasonal_greenness(np.array([27.0], dtype=np.float32), cyc_win, soil_sum=np.array([0.30], dtype=np.float32))[0])
            g_27_hum = float(static_geo.seasonal_greenness(np.array([27.0], dtype=np.float32), cyc_win, soil_sum=np.array([0.60], dtype=np.float32))[0])
            g_40_any = float(static_geo.seasonal_greenness(np.array([40.0], dtype=np.float32), cyc_win, soil_sum=np.array([0.10], dtype=np.float32))[0])
            g_40_raw = float(static_geo.seasonal_greenness(np.array([40.0], dtype=np.float32), cyc_win)[0])
            self.assertLess(g_27_arid, 0.15)
            self.assertGreater(g_27_hum, 0.35)
            self.assertEqual(g_40_any, g_40_raw)  # |lat| >= 32 deg 0-ULP untouched
            # Shrub soil_avail at 27N in winter uses reverted so_w=0.18 + dormant g~0.11 -> ~0.193 (NOT ~0.28!)
            self.assertLess(float(res_win["soil_avail"][0, 2]), 0.21)

            # Summer Solstice (DOY=172): ALL biomes closely match summer alb_sum & soil_sum (Solstice neutrality!)
            for ci, cid in enumerate(cls_ids):
                row = lut_by_id[cid]
                self.assertAlmostEqual(float(res_sum["albedo_land"][1, ci]), row[7], delta=0.005)
                self.assertAlmostEqual(float(res_sum["soil_avail"][1, ci]), row[3], delta=0.015)
                self.assertAlmostEqual(float(res_sum["soil_avail_sum"][1, ci]), row[3], delta=0.005)

        # (2) GDPS multi-level deep t_soil assembly & q->r unit consistency in fetch_drivers
        class _FakeDA:
            def __init__(self, values, attrs, coords, dims=("y", "x")):
                self.values = np.asarray(values, dtype=np.float32)
                self.attrs = dict(attrs)
                self.coords = coords
                self.dims = dims
                self.sizes = {d: self.values.shape[i] for i, d in enumerate(dims)}

            def __getitem__(self, k):
                return self.coords[k]

        class _FakeCoord:
            def __init__(self, vals):
                self.values = np.asarray(vals)

        class _FakeDS:
            def __init__(self, data_vars):
                self.data_vars = data_vars

        slat = np.array([30.0, 32.0], dtype=np.float64)
        slon = np.array([-90.0, -88.0], dtype=np.float64)
        base_coords = {"latitude": _FakeCoord(slat), "longitude": _FakeCoord(slon)}
        ds_sh = _FakeDS({
            "st": _FakeDA(
                np.full((2, 2), 278.0),
                {"GRIB_shortName": "st", "GRIB_typeOfLevel": "depthBelowLandLayer", "GRIB_level": 0.0},
                {**base_coords, "depthBelowLandLayer": _FakeCoord(0.0)},
            ),
            "sh2": _FakeDA(
                np.full((2, 2), 0.015),
                {"GRIB_shortName": "2sh", "GRIB_typeOfLevel": "heightAboveGround"},
                {**base_coords, "heightAboveGround": _FakeCoord(2.0)},
            ),
        })
        ds_dp = _FakeDS({
            "st": _FakeDA(
                np.full((2, 2), 284.0),
                {"GRIB_shortName": "st", "GRIB_typeOfLevel": "depthBelowLandLayer", "GRIB_level": 0.1},
                {**base_coords, "depthBelowLandLayer": _FakeCoord(0.1)},
            ),
        })
        dlat = np.full((2, 2), 31.0, dtype=np.float32)
        dlon = np.full((2, 2), -89.0, dtype=np.float32)
        dlm = np.ones((2, 2), dtype=np.float32)
        fake_cfgrib = type("_FakeCfgrib", (), {"open_datasets": staticmethod(lambda *a, **kw: [ds_sh, ds_dp])})()
        with mock.patch.dict(sys.modules, {"cfgrib": fake_cfgrib}), \
             mock.patch.object(fetch_drivers, "xr", object() if fetch_drivers.xr is None else fetch_drivers.xr), \
             mock.patch.object(fetch_drivers, "cKDTree", object() if fetch_drivers.cKDTree is None else fetch_drivers.cKDTree):
            rg = fetch_drivers.regrid_surface_grib_to_echo("dummy.grib2", dlat, dlon, dlm, preserve_land_mask=True)
        self.assertIn("t_soil", rg)
        self.assertEqual(rg["t_soil"].shape, (4, 2, 2))
        self.assertAlmostEqual(float(rg["t_soil"][0, 0, 0]), 278.0, places=3)
        self.assertAlmostEqual(float(rg["t_soil"][3, 0, 0]), 284.0, places=3)
        # Distinct deep layers prevent false single_lvl_soil trigger in real_case_io.cpp
        self.assertGreater(abs(float(rg["t_soil"][1, 0, 0] - rg["t_soil"][2, 0, 0])), 1.0)
        # 2sh specific humidity q=0.015 converted to mixing ratio r = q/(1-q) = 0.0152284
        self.assertAlmostEqual(float(rg["q2m"][0, 0]), 0.015 / (1.0 - 0.015), places=6)

        # (3) Fast idempotent repair_v542_cached_init on BOTH cached v540 AND cached v541 inits
        for src_ver in ("v540", "v541"):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                init_p = td_p / f"echo_init_{src_ver}.nc"
                ny, nx = 2, 4
                # Fractional coastal mask (cols 0=ocean, 1=0.25 coastal->water, 2=0.75 coastal->land, 3=1.0 inland)
                lm_old = np.array([[0.0, 0.25, 0.75, 1.0], [0.0, 0.25, 0.75, 1.0]], dtype=np.float32)
                sst_old = np.array([[297.0, 277.5, 277.5, 277.5], [296.0, 277.5, 277.5, 277.5]], dtype=np.float32)
                st = np.full((ny, nx), 4.0, dtype=np.float32)
                sa_old = np.array([[1.0, 0.50, 0.25, 0.55], [1.0, 0.50, 0.25, 0.55]], dtype=np.float32)
                q_raw = np.full((4, ny, nx), 0.20, dtype=np.float32)
                q_raw[:, :, 0] = 0.0
                # Simulate cached v540 or v541 calibrated q_soil
                w_wet_old = np.clip((q_raw - np.float32(0.08)) / np.float32(0.10), 0.0, 1.0)
                s_isba_old = np.clip((q_raw - np.float32(0.06)) / np.float32(0.16), 0.0, 1.0)
                q_usda_old = np.float32(0.10) + s_isba_old * np.float32(0.26)
                if src_ver == "v540":
                    wb_old = np.float32(0.35) * w_wet_old
                else:
                    w_sa_old = np.clip((sa_old - np.float32(0.25)) / np.float32(0.16), 0.0, 1.0)[None, :, :]
                    wb_old = np.float32(0.50) * w_wet_old * w_sa_old
                q_cached = np.where(
                    lm_old[None, :, :] >= np.float32(0.5),
                    np.minimum(np.float32(0.485), np.maximum(q_raw, (np.float32(1.0) - wb_old) * q_raw + wb_old * q_usda_old)),
                    q_raw,
                ).astype(np.float32)

                t_soil_1lvl = np.broadcast_to(np.full((ny, nx), 282.0, dtype=np.float32)[None, :, :], (4, ny, nx)).copy()
                q2m_spfh = np.full((ny, nx), 0.012, dtype=np.float32)
                qv_spfh = np.full((3, ny, nx), 0.010, dtype=np.float32)

                with _FakeNCDataset(str(init_p), "w") as ds:
                    ds.source_model = "GDPS_15km"
                    ds.v540_grid_z10 = np.int32(1)
                    ds.v540_init_repaired = np.int32(1)
                    if src_ver == "v541":
                        ds.v541_init_repaired = np.int32(1)
                    ds.createVariable("land_mask", "f4", ("y", "x"))[:] = lm_old
                    ds.createVariable("sst", "f4", ("y", "x"))[:] = sst_old
                    ds.createVariable("t_skin", "f4", ("y", "x"))[:] = np.full((ny, nx), 281.0, dtype=np.float32)
                    ds.createVariable("t2m", "f4", ("y", "x"))[:] = np.full((ny, nx), 281.0, dtype=np.float32)
                    ds.createVariable("t_soil", "f4", ("soil", "y", "x"))[:] = t_soil_1lvl
                    ds.createVariable("soil_type", "f4", ("y", "x"))[:] = st
                    ds.createVariable("soil_avail", "f4", ("y", "x"))[:] = sa_old
                    ds.createVariable("q_soil", "f4", ("soil", "y", "x"))[:] = q_cached
                    ds.createVariable("q2m", "f4", ("y", "x"))[:] = q2m_spfh
                    ds.createVariable("qv", "f4", ("z", "y", "x"))[:] = qv_spfh

                rep1 = colab_v53_prep_boost.repair_v542_cached_init(
                    init_p, static_geo_dir=td_p / "empty_geo", dataset_cls=_FakeNCDataset
                )
                self.assertFalse(rep1["already_repaired"])
                self.assertEqual(rep1["restored_water_cells"], 2)
                self.assertEqual(rep1["restored_land_cells"], 2)
                self.assertTrue(rep1["single_lvl_soil"])
                self.assertTrue(rep1["qv_converted"])

                with _FakeNCDataset(str(init_p), "r") as ds:
                    self.assertEqual(int(getattr(ds, "v542_init_repaired", 0)), 1)
                    self.assertEqual(int(getattr(ds, "v542_binary_coast", 0)), 1)
                    self.assertEqual(int(getattr(ds, "v542_qv_mixing_ratio", 0)), 1)
                    self.assertEqual(int(getattr(ds, "v542_single_lvl_soil", 0)), 1)
                    lm_a = np.asarray(ds.variables["land_mask"][:], dtype=np.float32)
                    sst_a = np.asarray(ds.variables["sst"][:], dtype=np.float32)
                    q_a = np.asarray(ds.variables["q_soil"][:], dtype=np.float32)
                    q2_a = np.asarray(ds.variables["q2m"][:], dtype=np.float32)
                    qv_a = np.asarray(ds.variables["qv"][:], dtype=np.float32)

                # Binary mask {0.0, 1.0}, zero 277.5 K moat on restored water (col 1)
                self.assertEqual(set(np.unique(lm_a).tolist()), {0.0, 1.0})
                np.testing.assert_allclose(sst_a[0, 1], 297.0, atol=1e-4)
                np.testing.assert_allclose(sst_a[1, 1], 296.0, atol=1e-4)
                # q_soil matches exact single-count v5.4.2 S7b on land (col 2 arid sa=0.25 -> raw 0.20; col 3 humid sa=0.55 -> w_blend=0.70!)
                lm_bin = (lm_old >= np.float32(0.5)).astype(np.float32)
                q_raw_clean = q_raw.copy()
                q_raw_clean[:, :, 1] = 0.0
                q_exp_v542 = fetch_drivers.calibrate_driver_isba_to_usda_soil_moisture(
                    q_raw_clean, lm_bin, soil_type=st, soil_avail=sa_old, w_blend_max=0.70
                )
                np.testing.assert_allclose(q_a, q_exp_v542, atol=1e-5)
                # Moisture q -> r = q/(1-q)
                np.testing.assert_allclose(q2_a, 0.012 / (1.0 - 0.012), atol=1e-6)
                np.testing.assert_allclose(qv_a, 0.010 / (1.0 - 0.010), atol=1e-6)

                # Second call is 0-ULP bit-for-bit idempotent!
                rep2 = colab_v53_prep_boost.repair_v542_cached_init(
                    init_p, static_geo_dir=td_p / "empty_geo", dataset_cls=_FakeNCDataset
                )
                self.assertTrue(rep2["already_repaired"])
                with _FakeNCDataset(str(init_p), "r") as ds:
                    np.testing.assert_array_equal(np.asarray(ds.variables["q_soil"][:], dtype=np.float32), q_a)
                    np.testing.assert_array_equal(np.asarray(ds.variables["q2m"][:], dtype=np.float32), q2_a)
                    np.testing.assert_array_equal(np.asarray(ds.variables["qv"][:], dtype=np.float32), qv_a)

        # (4) Regression check (#348 verifier): newly-water cell flipping from lm_old >= 0.5 (e.g. 0.5625)
        #     to lm_new = 0.0 under oversample=1 with non-277.5 K land-bleed SST (290 K) MUST get NN open-water SST,
        #     and _finalize_fresh_v542_init works via dataset_cls/h5py fallback and stamps v541_init_repaired=1!
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            init_flip = td_p / "echo_init_flip.nc"
            lm_old_f = np.array([[0.0, 0.5625, 1.0], [0.0, 0.5625, 1.0]], dtype=np.float32)
            lm_bin_f = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            sst_bleed = np.array([[297.0, 290.0, 290.0], [282.0, 290.0, 290.0]], dtype=np.float32)
            with _FakeNCDataset(str(init_flip), "w") as ds:
                ds.source_model = "GDPS_15km"
                ds.ref_lat = 35.5
                ds.ref_lon = -95.0
                ds.truelat1 = 30.0
                ds.truelat2 = 42.0
                ds.dx = 2000.0
                ds.dy = 2000.0
                ds.v540_grid_z10 = np.int32(1)
                ds.v540_init_repaired = np.int32(1)
                ds.createVariable("land_mask", "f4", ("y", "x"))[:] = lm_old_f
                ds.createVariable("sst", "f4", ("y", "x"))[:] = sst_bleed
                ds.createVariable("t_skin", "f4", ("y", "x"))[:] = sst_bleed.copy()
                ds.createVariable("t2m", "f4", ("y", "x"))[:] = sst_bleed.copy()
            with mock.patch.object(static_geo, "rasterize_ne_land_mask", return_value=lm_bin_f):
                colab_v53_prep_boost.repair_v542_cached_init(
                    init_flip, static_geo_dir=td_p / "empty_geo", dataset_cls=_FakeNCDataset
                )
            with _FakeNCDataset(str(init_flip), "r") as ds:
                sst_fixed = np.asarray(ds.variables["sst"][:], dtype=np.float32)
            np.testing.assert_allclose(sst_fixed[:, 1], [297.0, 282.0], atol=1e-4)

            init_fresh = td_p / "echo_init_fresh.nc"
            with _FakeNCDataset(str(init_fresh), "w") as ds:
                ds.source_model = "GDPS_15km"
                ds.createVariable("land_mask", "f4", ("y", "x"))[:] = lm_bin_f
                ds.createVariable("t_soil", "f4", ("soil", "y", "x"))[:] = np.full((4, 2, 3), 282.0, dtype=np.float32)
            colab_v53_prep_boost._finalize_fresh_v542_init(
                init_fresh, static_geo_dir=td_p / "empty_geo", dataset_cls=_FakeNCDataset
            )
            with _FakeNCDataset(str(init_fresh), "r") as ds:
                self.assertEqual(int(getattr(ds, "v542_init_repaired", 0)), 1)
                self.assertEqual(int(getattr(ds, "v541_init_repaired", 0)), 1)
                self.assertEqual(int(getattr(ds, "v542_qv_mixing_ratio", 0)), 1)
                self.assertEqual(int(getattr(ds, "v542_single_lvl_soil", 0)), 1)

        # (5) Confirm fused_radar stays strictly "" in Boost manifest legs
        leg_entry = colab_v53_prep_boost.make_boost_leg_entry(1, "obs.csv", "mrms_0100z.nc", "mrms_0000z.nc")
        self.assertEqual(leg_entry["fused_radar"], "")

    def test_v543_bucket3_f1b_f2_f3_ims_and_cached_init_repair(self) -> None:
        """Verify ECHO v5.4.3 Bucket 3 (#367/#369): F1b urban soil_avail + <=0.35 non-core cap,
        F2 winter Grass/Crop z0_win (v2/v3/v4 + DOY=172 neutrality), F3 swe/40 snow cover,
        IMS 1.5 mm fallback & stricter warm-margin check, and 0-ULP idempotent repair_v543_cached_init."""
        import colab_v53_prep_boost

        cyc_win = datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc)  # DOY=339 Winter
        cyc_sum = datetime(2026, 6, 21, 0, 0, tzinfo=timezone.utc)  # DOY=172 Summer Solstice

        # (1) F2: _EARTHENV_SEASONAL_CLASSES + runtime LUT for pre-baked v2/v3 + v4 no double-apply + DOY=172 neutrality
        lut_by_id = {row[0]: row for row in static_geo._EARTHENV_SEASONAL_CLASSES}
        self.assertAlmostEqual(lut_by_id[6][2], 0.055, places=6)  # Grass z0_win: 0.025 -> 0.055
        self.assertAlmostEqual(lut_by_id[7][2], 0.060, places=6)  # Crop z0_win: 0.030 -> 0.060
        self.assertAlmostEqual(lut_by_id[6][1], 0.100, places=6)  # Grass z0_sum untouched
        self.assertAlmostEqual(lut_by_id[7][1], 0.180, places=6)  # Crop z0_sum untouched

        def _q_z0(val: float) -> int:
            return int(np.clip(np.rint((np.log(np.clip(val, 0.0025, 1.648)) + 6.0) * (255.0 / 6.5)), 0, 255))

        for src_tag, use_old_z0w in (
            ("EarthEnv_1km_Consensus_Seasonal_v2", True),
            ("EarthEnv_1km_Consensus_Seasonal_v3", True),
            ("EarthEnv_1km_Consensus_Seasonal_v4", False),
        ):
            with tempfile.TemporaryDirectory() as td:
                cdir = Path(td)
                lat_1d = np.array([38.0, 42.0], dtype=np.float32)
                lon_1d = np.array([-96.0, -92.0, -88.0, -84.0, -80.0], dtype=np.float32)
                # Cols: 0=Decid(3), 1=Shrub(5), 2=Grass(6), 3=Crop(7), 4=Urban(9)
                cls_ids = [3, 5, 6, 7, 9]
                old_z0w = {3: 0.45, 5: 0.08, 6: 0.025, 7: 0.030, 9: 0.85}
                shp = (2, 5)
                z0_s_u8 = np.zeros(shp, dtype=np.uint8)
                z0_w_u8 = np.zeros(shp, dtype=np.uint8)
                so_s_u8 = np.zeros(shp, dtype=np.uint8)
                so_w_u8 = np.zeros(shp, dtype=np.uint8)
                al_s_u8 = np.zeros(shp, dtype=np.uint8)
                al_w_u8 = np.zeros(shp, dtype=np.uint8)
                vg_s_u8 = np.zeros(shp, dtype=np.uint8)
                vg_w_u8 = np.zeros(shp, dtype=np.uint8)
                dom_u8 = np.zeros(shp, dtype=np.uint8)
                for ci, cid in enumerate(cls_ids):
                    row = lut_by_id[cid]
                    z0_s_u8[:, ci] = _q_z0(row[1])
                    z0_w_u8[:, ci] = _q_z0(old_z0w[cid] if use_old_z0w else row[2])
                    so_s_u8[:, ci] = int(round(row[3] * 250))
                    so_w_u8[:, ci] = int(round(row[4] * 250))
                    al_s_u8[:, ci] = int(round(row[7] * 250))
                    al_w_u8[:, ci] = int(round(row[8] * 250))
                    vg_s_u8[:, ci] = int(round(row[9] * 250))
                    vg_w_u8[:, ci] = int(round(row[10] * 250))
                    dom_u8[:, ci] = cid
                np.savez_compressed(
                    str(cdir / "na_landcover_1km.npz"),
                    lat=lat_1d, lon=lon_1d,
                    z0_sum_u8=z0_s_u8, z0_win_u8=z0_w_u8,
                    soil_sum_u8=so_s_u8, soil_win_u8=so_w_u8,
                    emiss_sum_u8=np.full(shp, 165, dtype=np.uint8),
                    emiss_win_u8=np.full(shp, 120, dtype=np.uint8),
                    alb_sum_u8=al_s_u8, alb_win_u8=al_w_u8,
                    veg_sum_u8=vg_s_u8, veg_win_u8=vg_w_u8,
                    dom_class_u8=dom_u8,
                    source=np.array(src_tag),
                )
                lon2, lat2 = np.meshgrid(lon_1d, lat_1d)
                lm2 = np.ones(shp, dtype=np.float32)
                ht2 = np.full(shp, 200.0, dtype=np.float32)

                # Airport/suburb urban_mask=1.0 on Grass (col 2) + dense downtown core on Urban (col 4)
                urb_m = np.zeros(shp, dtype=np.float32)
                urb_m[:, 2] = 1.0  # Grass-sited airport (earthenv_urban == 0 < 0.75 -> capped <= 0.35!)
                urb_m[:, 4] = 1.0  # Dense downtown core (earthenv_urban == 1.0 >= 0.75 -> preserved >= 0.75!)

                res_win_nourb = static_geo.classify_na_biome_surface_params(lat2, lon2, lm2, ht2, cache_dir=cdir, cycle_utc=cyc_win)
                res_win_urb = static_geo.classify_na_biome_surface_params(lat2, lon2, lm2, ht2, urban_mask=urb_m, cache_dir=cdir, cycle_utc=cyc_win)
                res_sum = static_geo.classify_na_biome_surface_params(lat2, lon2, lm2, ht2, cache_dir=cdir, cycle_utc=cyc_sum)

                # F2 winter z0_land: Grass (col 2) ~0.055..0.060, Crop (col 3) ~0.060..0.070 (NOT 0.025/0.030!)
                self.assertGreater(float(res_win_nourb["z0_land"][1, 2]), 0.050)
                self.assertLess(float(res_win_nourb["z0_land"][1, 2]), 0.068)
                self.assertGreater(float(res_win_nourb["z0_land"][1, 3]), 0.055)
                self.assertLess(float(res_win_nourb["z0_land"][1, 3]), 0.078)
                # Shrub (col 1) untouched at ~0.08..0.095
                self.assertGreater(float(res_win_nourb["z0_land"][1, 1]), 0.075)
                self.assertLess(float(res_win_nourb["z0_land"][1, 1]), 0.105)

                # F2 DOY=172 Summer Solstice neutrality: Grass ~0.10, Crop ~0.18
                self.assertAlmostEqual(float(res_sum["z0_land"][1, 2]), 0.10, delta=0.01)
                self.assertAlmostEqual(float(res_sum["z0_land"][1, 3]), 0.18, delta=0.015)

                # F1b: Non-core grass-sited airport (col 2) capped <= 0.35; downtown core (col 4) preserved >= 0.75!
                self.assertLessEqual(float(res_win_urb["urban_frac"][1, 2]), 0.35 + 1e-6)
                self.assertGreaterEqual(float(res_win_urb["urban_frac"][1, 4]), 0.75 - 1e-6)
                # F1b: Urban soil_avail double-penalty REMOVED (grass airport keeps natural grass soil_avail!)
                np.testing.assert_allclose(res_win_urb["soil_avail"][:, 2], res_win_nourb["soil_avail"][:, 2], atol=1e-6)

                # F3 (static_geo): Snow burial uses swe/40.0 (at SWE=20 mm -> f_snow=0.50, not 0.80!)
                swe20 = np.full(shp, 20.0, dtype=np.float32)
                res_sn = static_geo.classify_na_biome_surface_params(lat2, lon2, lm2, ht2, snow_swe=swe20, cache_dir=cdir, cycle_utc=cyc_win)
                z0_base = float(res_win_nourb["z0_land"][1, 2])
                f_open = min(1.0, max(0.0, (0.35 - z0_base) / 0.25))
                w_sn_40 = 0.5 * f_open
                z0_exp_40 = float(np.exp((1.0 - w_sn_40) * np.log(z0_base) + w_sn_40 * np.log(0.015)))
                self.assertAlmostEqual(float(res_sn["z0_land"][1, 2]), z0_exp_40, delta=0.002)

        # (2) F3 (echo_prep.py): condition_snow_skin_and_topsoil uses swe / 40.0
        water_m = np.array([[False, True]], dtype=bool)
        f_ep = {
            "snow_swe": np.array([[20.0, 0.0]], dtype=np.float32),
            "t_soil": np.full((4, 1, 2), 277.15, dtype=np.float32),
        }
        echo_prep.condition_snow_skin_and_topsoil(
            f_ep,
            water_m,
            np.array([[277.15, 280.0]], dtype=np.float32),
            np.array([[275.0, 280.0]], dtype=np.float32),
            np.array([[280.0, 280.0]], dtype=np.float32),
        )
        # f_sn = 20 / 40 = 0.5 -> t_soil[0] = 0.5*277.15 + 0.5*273.15 = 275.15 K (NOT 273.95 K from /25!)
        self.assertAlmostEqual(float(f_ep["t_soil"][0, 0, 0]), 275.15, places=3)

        # (3) #367 IMS fallback (prep/fetch_surface_analysis.py): 1.5 mm + stricter warm-margin check
        ny_i, nx_i = 2, 4
        lat_i = np.array([[51.0] * nx_i, [51.0] * nx_i], dtype=np.float32)  # Outside SNODAS
        lon_i = np.array([[-105.0, -104.0, -103.0, -102.0]] * ny_i, dtype=np.float32)
        lm_i = np.ones((ny_i, nx_i), dtype=np.float32)
        ims_i = {
            "lat": np.linspace(50.0, 52.0, 5, dtype=np.float64),
            "lon": np.linspace(-106.0, -101.0, 6, dtype=np.float64),
            "ims_code": np.full((5, 6), 4.0, dtype=np.float32),
            "source": "IMS_TEST",
        }
        # Col 0: cold (-4 C) -> 1.5 mm; Col 1: warm margin (+0.25 C = 273.4 K > 273.15 K) -> skipped!
        # Col 2: cold air (-1 C) over unfrozen root soil (+2.5 C = 275.65 K > 275.15 K) -> skipped!
        # Col 3: cold deep pre-existing snow (50 mm) -> preserved 50 mm!
        t2m_i = np.array([[269.15, 273.40, 272.15, 265.15]] * ny_i, dtype=np.float32)
        tsk_i = t2m_i.copy()
        ts_i = np.full((4, ny_i, nx_i), 272.5, dtype=np.float32)
        ts_i[1, :, 2] = 275.65
        swe_i = np.zeros((ny_i, nx_i), dtype=np.float32)
        swe_i[:, 3] = 50.0
        f_ims = {"land_mask": lm_i, "snow_swe": swe_i, "t2m": t2m_i, "t_skin": tsk_i, "t_soil": ts_i}
        fetch_surface_analysis.stamp_ims_snodas_snow(f_ims, lat_i, lon_i, lm_i, ims_data=ims_i)
        np.testing.assert_allclose(f_ims["snow_swe"][:, 0], 1.5, atol=1e-5)
        np.testing.assert_allclose(f_ims["snow_cover"][:, 0], 1.5 / 40.0, atol=1e-5)
        np.testing.assert_allclose(f_ims["snow_swe"][:, 1], 0.0, atol=1e-5)
        np.testing.assert_allclose(f_ims["snow_swe"][:, 2], 0.0, atol=1e-5)
        np.testing.assert_allclose(f_ims["snow_swe"][:, 3], 50.0, atol=1e-5)

        # (4) Fast 0-ULP idempotent repair_v543_cached_init on cached v540, v541, AND v542 inits
        #     (using a view-returning dataset backend to guard against in-place aliasing of uf_old / sa_old!)
        class _ViewNCVar:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = np.asarray(arr, dtype=np.float32).copy()

            @property
            def shape(self):
                return self._arr.shape

            def __getitem__(self, item):
                return self._arr[item]  # returns live view on [:]!

            def __setitem__(self, item, val) -> None:
                self._arr[item] = np.asarray(val, dtype=np.float32)

        class _ViewNCDataset:
            store: dict[str, dict] = {}

            def __init__(self, path: str, mode: str = "r", **_kw) -> None:
                self._key = str(path)
                if mode == "w":
                    _ViewNCDataset.store[self._key] = {"attrs": {}, "variables": {}}
                self._rec = _ViewNCDataset.store[self._key]
                object.__setattr__(self, "variables", self._rec["variables"])

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                return False

            def createVariable(self, name: str, _dtype: str, _dims: tuple[str, ...]):
                v = _ViewNCVar(np.zeros((1,), dtype=np.float32))
                self._rec["variables"][name] = v
                return v

            def __getattr__(self, name: str):
                attrs = object.__getattribute__(self, "_rec")["attrs"]
                if name in attrs:
                    return attrs[name]
                raise AttributeError(name)

            def __setattr__(self, name: str, value) -> None:
                if name.startswith("_") or name == "variables":
                    object.__setattr__(self, name, value)
                else:
                    object.__getattribute__(self, "_rec")["attrs"][name] = value

        for src_ver in ("v540", "v541", "v542"):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                init_p = td_p / f"echo_init_{src_ver}.nc"
                ny, nx = 2, 5
                # Row 0: lat=51 N (outside CONUS SNODAS); Row 1: lat=40 N (inside CONUS SNODAS)
                lat_c = np.array([[51.0] * nx, [40.0] * nx], dtype=np.float32)
                lon_c = np.array([[-100.0, -98.0, -96.0, -94.0, -92.0]] * ny, dtype=np.float32)
                lm_c = np.ones((ny, nx), dtype=np.float32)
                lm_c[:, 0] = 0.0  # Col 0 = water
                # Cols: 0=water, 1=airport (f_urb=0.55, degraded soil_avail), 2=downtown (f_urb=0.85),
                #       3=rural warm thin snow (3.5 mm, T2m=275.5 K), 4=rural cold/moderate snow (20.0 mm, T2m=268 K)
                uf_c = np.array([[0.0, 0.55, 0.85, 0.0, 0.0]] * ny, dtype=np.float32)
                sa_nat = np.array([[1.0, 0.45, 0.45, 0.55, 0.55]] * ny, dtype=np.float32)
                sa_deg = sa_nat.copy()
                sa_deg[:, 1] = (1.0 - 0.55) * 0.45 + 0.55 * 0.18  # v5.4.0-v5.4.2 double-degraded airport = 0.3015
                sa_deg[:, 2] = (1.0 - 0.85) * 0.45 + 0.85 * 0.18  # v5.4.0-v5.4.2 double-degraded downtown = 0.2205
                st_c = np.full((ny, nx), 4.0, dtype=np.float32)
                q_raw = np.full((4, ny, nx), 0.20, dtype=np.float32)
                q_raw[:, :, 0] = 0.0

                if src_ver == "v540":
                    w_wet_540 = np.clip((q_raw - np.float32(0.08)) / np.float32(0.10), 0.0, 1.0)
                    s_isba = np.clip((q_raw - np.float32(0.06)) / np.float32(0.16), 0.0, 1.0)
                    q_usda = np.float32(0.10) + s_isba * np.float32(0.26)
                    wb = np.float32(0.35) * w_wet_540
                    q_init = np.where(lm_c[None, :, :] >= 0.5, (1.0 - wb) * q_raw + wb * q_usda, 0.0).astype(np.float32)
                    q2m_init = np.full((ny, nx), 0.012, dtype=np.float32)
                    qv_init = np.full((3, ny, nx), 0.010, dtype=np.float32)
                elif src_ver == "v541":
                    w_wet_541 = np.clip((q_raw - np.float32(0.08)) / np.float32(0.10), 0.0, 1.0)
                    w_sa_541 = np.clip((sa_deg - np.float32(0.25)) / np.float32(0.16), 0.0, 1.0)[None, :, :]
                    s_isba = np.clip((q_raw - np.float32(0.06)) / np.float32(0.16), 0.0, 1.0)
                    q_usda = np.float32(0.10) + s_isba * np.float32(0.26)
                    wb = np.float32(0.50) * w_wet_541 * w_sa_541
                    q_init = np.where(lm_c[None, :, :] >= 0.5, (1.0 - wb) * q_raw + wb * q_usda, 0.0).astype(np.float32)
                    q2m_init = np.full((ny, nx), 0.012, dtype=np.float32)
                    qv_init = np.full((3, ny, nx), 0.010, dtype=np.float32)
                else:
                    q_init = fetch_drivers.calibrate_driver_isba_to_usda_soil_moisture(
                        q_raw, lm_c, soil_type=st_c, soil_avail=sa_deg, w_blend_max=0.70
                    )
                    q2m_init = np.full((ny, nx), 0.012 / (1.0 - 0.012), dtype=np.float32)
                    qv_init = np.full((3, ny, nx), 0.010 / (1.0 - 0.010), dtype=np.float32)

                swe_c = np.array([[0.0, 0.0, 0.0, 3.5, 20.0]] * ny, dtype=np.float32)
                dep_c = (swe_c / 250.0).astype(np.float32)
                cov_c = np.clip(swe_c / 25.0, 0.0, 1.0).astype(np.float32)  # old /25 cover (0.14 and 0.80)
                t2m_c = np.array([[280.0, 282.0, 282.0, 275.5, 268.0]] * ny, dtype=np.float32)
                tsk_c = np.where(swe_c > 0.0, np.minimum(273.15, t2m_c), t2m_c).astype(np.float32)
                ts_c = np.full((4, ny, nx), 276.0, dtype=np.float32)
                ts_c[0, :, 3] = 273.15

                with _ViewNCDataset(str(init_p), "w") as ds:
                    ds.source_model = "GDPS_15km"
                    ds.v540_grid_z10 = np.int32(1)
                    ds.v540_init_repaired = np.int32(1)
                    if src_ver in ("v541", "v542"):
                        ds.v541_init_repaired = np.int32(1)
                    if src_ver == "v542":
                        ds.v542_init_repaired = np.int32(1)
                        ds.v542_binary_coast = np.int32(1)
                        ds.v542_qv_mixing_ratio = np.int32(1)
                        ds.v542_qsoil_s7b_applied = np.int32(1)
                        ds.v542_qsoil_s7b_w_blend = np.float32(0.70)
                    for k_v, arr_v in (
                        ("lat", lat_c), ("lon", lon_c), ("land_mask", lm_c),
                        ("sst", np.full((ny, nx), 280.0, dtype=np.float32)),
                        ("t_skin", tsk_c), ("t2m", t2m_c), ("t_soil", ts_c),
                        ("soil_type", st_c), ("soil_avail", sa_deg), ("urban_frac", uf_c),
                        ("forest_frac", np.zeros((ny, nx), dtype=np.float32)),
                        ("q_soil", q_init), ("q2m", q2m_init), ("qv", qv_init),
                        ("snow_swe", swe_c), ("snow_depth", dep_c), ("snow_cover", cov_c),
                        ("t_snow0", np.where(swe_c > 0.0, 272.0, 0.0).astype(np.float32)),
                        ("t_snow1", np.where(swe_c > 0.0, 272.5, 0.0).astype(np.float32)),
                    ):
                        ds.variables[k_v] = _ViewNCVar(arr_v)

                rep1 = colab_v53_prep_boost.repair_v543_cached_init(
                    init_p, static_geo_dir=td_p / "empty_geo", dataset_cls=_ViewNCDataset
                )
                self.assertFalse(rep1["already_repaired"])
                self.assertEqual(rep1["ims_warm_trimmed_cells"], 1)   # ONLY row 0 (51 N), col 3!
                self.assertEqual(rep1["urban_capped_cells"], 2)       # Both rows col 1 (0.55 -> 0.35)!
                self.assertGreaterEqual(rep1["qsoil_recalibrated_cells"], 4)

                with _ViewNCDataset(str(init_p), "r") as ds:
                    self.assertEqual(int(getattr(ds, "v541_init_repaired", 0)), 1)
                    self.assertEqual(int(getattr(ds, "v542_init_repaired", 0)), 1)
                    self.assertEqual(int(getattr(ds, "v543_init_repaired", 0)), 1)
                    uf_a = np.asarray(ds.variables["urban_frac"][:], dtype=np.float32).copy()
                    sa_a = np.asarray(ds.variables["soil_avail"][:], dtype=np.float32).copy()
                    q_a = np.asarray(ds.variables["q_soil"][:], dtype=np.float32).copy()
                    q2_a = np.asarray(ds.variables["q2m"][:], dtype=np.float32).copy()
                    qv_a = np.asarray(ds.variables["qv"][:], dtype=np.float32).copy()
                    swe_a = np.asarray(ds.variables["snow_swe"][:], dtype=np.float32).copy()
                    cov_a = np.asarray(ds.variables["snow_cover"][:], dtype=np.float32).copy()
                    tsk_a = np.asarray(ds.variables["t_skin"][:], dtype=np.float32).copy()

                # Non-core airport capped <= 0.35; dense downtown core 0.85 preserved untouched!
                np.testing.assert_allclose(uf_a[:, 1], 0.35, atol=1e-6)
                np.testing.assert_allclose(uf_a[:, 2], 0.85, atol=1e-6)
                # Urban double-penalty restored cleanly back to 0.45!
                np.testing.assert_allclose(sa_a[:, 1:3], 0.45, atol=1e-4)
                # q_soil matches exact single-count v5.4.2/v5.4.3 S7b with restored sa_nat (ZERO double-calibration!)
                q_exp = fetch_drivers.calibrate_driver_isba_to_usda_soil_moisture(
                    q_raw, lm_c, soil_type=st_c, soil_avail=sa_nat, w_blend_max=0.70
                )
                np.testing.assert_allclose(q_a, q_exp, atol=1e-4)
                # ZERO double-conversion of q -> r!
                np.testing.assert_allclose(q2_a, 0.012 / (1.0 - 0.012), atol=1e-6)
                np.testing.assert_allclose(qv_a, 0.010 / (1.0 - 0.010), atol=1e-6)
                # Snow trim: row 0 (51 N) col 3 cleared to 0.0 + warm t_skin restored;
                # row 1 (40 N CONUS SNODAS) col 3 preserved at 3.5 mm with F3 snow_cover=3.5/40.0;
                # col 4 (20 mm) preserved with F3 snow_cover=20.0/40.0=0.50!
                self.assertEqual(float(swe_a[0, 3]), 0.0)
                self.assertGreater(float(tsk_a[0, 3]), 274.5)
                self.assertAlmostEqual(float(swe_a[1, 3]), 3.5, places=5)
                self.assertAlmostEqual(float(cov_a[1, 3]), 3.5 / 40.0, places=5)
                np.testing.assert_allclose(swe_a[:, 4], 20.0, atol=1e-5)
                np.testing.assert_allclose(cov_a[:, 4], 0.50, atol=1e-5)

                # Second call is 0-ULP bit-for-bit idempotent!
                rep2 = colab_v53_prep_boost.repair_v543_cached_init(
                    init_p, static_geo_dir=td_p / "empty_geo", dataset_cls=_ViewNCDataset
                )
                self.assertTrue(rep2["already_repaired"])
                with _ViewNCDataset(str(init_p), "r") as ds:
                    np.testing.assert_array_equal(np.asarray(ds.variables["soil_avail"][:], dtype=np.float32), sa_a)
                    np.testing.assert_array_equal(np.asarray(ds.variables["urban_frac"][:], dtype=np.float32), uf_a)
                    np.testing.assert_array_equal(np.asarray(ds.variables["q_soil"][:], dtype=np.float32), q_a)
                    np.testing.assert_array_equal(np.asarray(ds.variables["q2m"][:], dtype=np.float32), q2_a)
                    np.testing.assert_array_equal(np.asarray(ds.variables["qv"][:], dtype=np.float32), qv_a)
                    np.testing.assert_array_equal(np.asarray(ds.variables["snow_swe"][:], dtype=np.float32), swe_a)
                    np.testing.assert_array_equal(np.asarray(ds.variables["snow_cover"][:], dtype=np.float32), cov_a)

        # (5) Verifier #378 regressions: _H5CompatDataset decodes bytes valid_time_utc (DOY=339 winter, NOT DOY=172!),
        #     and local prep/.ne50m_cache dir is passed directly to rasterize_ne_urban_mask (0 network downloads!).
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cdir_h5 = td_p / "geo"
            cdir_h5.mkdir(parents=True, exist_ok=True)
            lat_h = np.array([40.0, 42.0], dtype=np.float32)
            lon_h = np.array([-90.0, -88.0], dtype=np.float32)
            shp_h = (2, 2)
            np.savez_compressed(
                str(cdir_h5 / "na_landcover_1km.npz"),
                lat=lat_h, lon=lon_h,
                z0_sum_u8=np.full(shp_h, _q_z0(0.18), dtype=np.uint8),
                z0_win_u8=np.full(shp_h, _q_z0(0.030), dtype=np.uint8),
                soil_sum_u8=np.full(shp_h, int(round(0.55 * 250)), dtype=np.uint8),
                soil_win_u8=np.full(shp_h, int(round(0.25 * 250)), dtype=np.uint8),
                emiss_sum_u8=np.full(shp_h, 175, dtype=np.uint8),
                emiss_win_u8=np.full(shp_h, 112, dtype=np.uint8),
                alb_sum_u8=np.full(shp_h, int(round(0.17 * 250)), dtype=np.uint8),
                alb_win_u8=np.full(shp_h, int(round(0.22 * 250)), dtype=np.uint8),
                veg_sum_u8=np.full(shp_h, int(round(0.85 * 250)), dtype=np.uint8),
                veg_win_u8=np.full(shp_h, int(round(0.12 * 250)), dtype=np.uint8),
                dom_class_u8=np.full(shp_h, 7, dtype=np.uint8),  # Cropland
                source=np.array("EarthEnv_1km_Consensus_Seasonal_v2"),
            )
            h5_init = td_p / "echo_init_h5_bytes.nc"
            lon2h, lat2h = np.meshgrid(lon_h, lat_h)
            h5_store: dict[str, dict] = {
                str(h5_init): {
                    "attrs": {
                        "source_model": np.bytes_(b"GDPS_15km"),
                        "valid_time_utc": np.bytes_(b"2026-12-05T00:00:00Z"),
                        "v540_grid_z10": np.int32(1),
                        "v540_init_repaired": np.int32(1),
                        "v541_init_repaired": np.int32(1),
                        "v542_init_repaired": np.int32(1),
                        "v542_binary_coast": np.int32(1),
                        "v542_qv_mixing_ratio": np.int32(1),
                        "v542_qsoil_s7b_applied": np.int32(1),
                    },
                    "vars": {
                        "lat": _ViewNCVar(lat2h),
                        "lon": _ViewNCVar(lon2h),
                        "land_mask": _ViewNCVar(np.ones(shp_h, dtype=np.float32)),
                        "h_topo": _ViewNCVar(np.full(shp_h, 250.0, dtype=np.float32)),
                        "z0_land": _ViewNCVar(np.full(shp_h, 0.030, dtype=np.float32)),
                        "soil_avail": _ViewNCVar(np.full(shp_h, 0.30, dtype=np.float32)),
                        "albedo_land": _ViewNCVar(np.full(shp_h, 0.22, dtype=np.float32)),
                        "emiss_land": _ViewNCVar(np.full(shp_h, 0.95, dtype=np.float32)),
                        "gvf": _ViewNCVar(np.full(shp_h, 0.50, dtype=np.float32)),
                        "urban_frac": _ViewNCVar(np.zeros(shp_h, dtype=np.float32)),
                        "forest_frac": _ViewNCVar(np.zeros(shp_h, dtype=np.float32)),
                        "lake_depth": _ViewNCVar(np.zeros(shp_h, dtype=np.float32)),
                    },
                }
            }

            class _FakeH5File:
                def __init__(self, path: str, _mode: str = "r+") -> None:
                    self._rec = h5_store[str(path)]
                    self.attrs = self._rec["attrs"]

                def __contains__(self, k: str) -> bool:
                    return k in self._rec["vars"]

                def __getitem__(self, k: str):
                    return self._rec["vars"][k]

                def close(self) -> None:
                    pass

            fake_h5py = type("_FakeH5py", (), {"File": _FakeH5File})()
            with mock.patch.dict(sys.modules, {"netCDF4": None, "h5py": fake_h5py}):
                rep_h5 = colab_v53_prep_boost.repair_v543_cached_init(
                    h5_init, static_geo_dir=cdir_h5, dataset_cls=None
                )
            self.assertFalse(rep_h5["already_repaired"])
            self.assertTrue(rep_h5["static_geo_refreshed"])
            rec_h5 = h5_store[str(h5_init)]
            self.assertEqual(int(rec_h5["attrs"]["v543_init_repaired"]), 1)
            # DOY=339 winter Cropland: gvf ~0.20 (NOT summer ~0.82!), z0_land ~0.068 (NOT summer ~0.17!)
            self.assertLess(float(rec_h5["vars"]["gvf"][:][0, 0]), 0.30)
            self.assertGreater(float(rec_h5["vars"]["z0_land"][:][0, 0]), 0.055)
            self.assertLess(float(rec_h5["vars"]["z0_land"][:][0, 0]), 0.085)

            # _finalize_fresh_v543_init stamps v541/v542/v543 flags cleanly
            init_f = td_p / "echo_init_fresh_v543.nc"
            with _FakeNCDataset(str(init_f), "w") as ds:
                ds.source_model = "GDPS_15km"
                ds.createVariable("land_mask", "f4", ("y", "x"))[:] = np.ones((2, 2), dtype=np.float32)
                ds.createVariable("t_soil", "f4", ("soil", "y", "x"))[:] = np.full((4, 2, 2), 282.0, dtype=np.float32)
            colab_v53_prep_boost._finalize_fresh_v543_init(
                init_f, static_geo_dir=td_p / "empty_geo", dataset_cls=_FakeNCDataset
            )
            with _FakeNCDataset(str(init_f), "r") as ds:
                self.assertEqual(int(getattr(ds, "v541_init_repaired", 0)), 1)
                self.assertEqual(int(getattr(ds, "v542_init_repaired", 0)), 1)
                self.assertEqual(int(getattr(ds, "v543_init_repaired", 0)), 1)

        # (6) Confirm fused_radar stays strictly "" in Boost manifest legs
        leg_entry = colab_v53_prep_boost.make_boost_leg_entry(1, "obs.csv", "mrms_0100z.nc", "mrms_0000z.nc")
        self.assertEqual(leg_entry["fused_radar"], "")


if __name__ == "__main__":
    unittest.main()
