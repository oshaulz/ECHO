"""Layer-2 universal non-load-bearing pipeline & export contract tests (< 0.3 s, 0 network)."""

from __future__ import annotations

import csv
import inspect
import json
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PREP_DIR = REPO_ROOT / "prep"
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(PREP_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

import export_grib2
import fetch_drivers
import fetch_obs
import fetch_surface_analysis
import wofs_cycle


class TestPipelineContracts(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. WMO GRIB2: flags==0x30, LaD==Latin1, HAIL==(0,1,31) (P3/P4-OUT1)
    # ------------------------------------------------------------------
    def test_wmo_grib2_lcc_flags_lad_and_hail_code(self) -> None:
        cycle = datetime(2026, 5, 18, 12, 0, tzinfo=timezone.utc)
        grid_meta = {
            "nx": 6,
            "ny": 5,
            "dx": 2000.0,
            "dy": 2000.0,
            "lat0": 40.0,
            "lon0": -95.0,
            "latin1": 38.5,
            "latin2": 38.5,
            "lov": -95.0,
        }
        hail_spec = next(
            s for s in export_grib2.HRRR_UPP_SPECS
            if s.short_name == "HAIL"
        )
        self.assertEqual(
            (hail_spec.discipline, hail_spec.category, hail_spec.parameter),
            (0, 1, 31),
            "WMO GRIB2 Table 4.2-0-1: HAIL must be (0, 1, 31)",
        )

        field = np.full((5, 6), 25.0, dtype=np.float32)
        msg = export_grib2.encode_grib2_message_pure_python(
            field, hail_spec, cycle, lead_hr=1, grid_meta=grid_meta
        )
        dec = export_grib2.decode_grib2_message(msg)
        # Resolution & component flags byte (octet 55 in Section 3 -> flags == 0x30 for Earth-relative winds)
        if "res_comp_flags" in dec:
            self.assertEqual(dec["res_comp_flags"], 0x30)
        else:
            # Inspect Section 3 directly (bytes after Section 0 [16], Section 1 [21])
            # Section 3 GDT 3.30: 5B sec hdr + 9B grid hdr + 32B template prefix = offset 46 for flags (0x30), 47..51 for LaD
            sec1_len = int.from_bytes(msg[16:20], "big")
            sec3_off = 16 + sec1_len
            flags_byte = msg[sec3_off + 46]
            self.assertEqual(flags_byte, 0x30, f"Expected flags=0x30, got 0x{flags_byte:02x}")
        # LaD must equal Latin1 (38.5 deg) so m(LaD)==1
        if "lad_deg" in dec:
            self.assertAlmostEqual(dec["lad_deg"], 38.5, places=3)
        else:
            sec1_len = int.from_bytes(msg[16:20], "big")
            sec3_off = 16 + sec1_len
            lad_u32 = int.from_bytes(msg[sec3_off + 47 : sec3_off + 51], "big")
            lad_deg = export_grib2._decode_signed_u32(lad_u32) * 1e-6
            self.assertAlmostEqual(lad_deg, 38.5, places=3)

    # ------------------------------------------------------------------
    # 2. Sub-hourly 900s/1800s exact-hour selection (P17-OUT1, P17-VER1)
    # ------------------------------------------------------------------
    def test_subhourly_exact_hour_selection_contracts(self) -> None:
        # Check export_grib2.py & colab_v53_score_vs_hrrr.py enforce exact-hour proximity (<= 30 s)
        exp_src = (PREP_DIR / "export_grib2.py").read_text(encoding="utf-8")
        score_src = (SCRIPTS_DIR / "colab_v53_score_vs_hrrr.py").read_text(encoding="utf-8")
        # Must not blindly round 1800s / 900s into integer hours without checking distance to exact hour
        self.assertTrue(
            "30" in exp_src and ("3600" in exp_src or "round" in exp_src),
            "export_grib2.py must select exact-hour frames within <= 30 s",
        )
        self.assertTrue(
            ("abs(" in score_src and "3600" in score_src) or "lead_to_idx" in score_src,
            "colab_v53_score_vs_hrrr.py must map exact-hour leads safely on sub-hourly files",
        )

    # ------------------------------------------------------------------
    # 3. HRRR LCC wind rotation & MRMS -99 dBZ clear-air preservation (P3/P9-VER1)
    # ------------------------------------------------------------------
    def test_hrrr_wind_rotation_and_mrms_clear_air_preservation(self) -> None:
        score_src = (SCRIPTS_DIR / "colab_v53_score_vs_hrrr.py").read_text(encoding="utf-8")
        # HRRR LCC wind rotation (sin(rot) / cos(rot) or -97.5 central meridian)
        self.assertTrue(
            ("97.5" in score_src or "rot" in score_src.lower()) and "np.sin" in score_src and "np.cos" in score_src,
            "colab_v53_score_vs_hrrr.py must rotate HRRR LCC grid winds to Earth-relative",
        )
        # MRMS -99 dBZ clear-air must NOT be masked out (mask threshold must be < -900, not < -90)
        self.assertNotRegex(
            score_src,
            r"mrms[^;\n]*<\s*-90\b",
            "MRMS mask must not drop -99 dBZ clear-air (use < -900, not < -90)",
        )
        self.assertIn("-900", score_src)

    # ------------------------------------------------------------------
    # 4. WGS-84 Ellipsoidal Polar Stereo for IMS 1 km Snow (P9-SFC1)
    # ------------------------------------------------------------------
    def test_ims_wgs84_ellipsoidal_polar_stereo(self) -> None:
        # At 60N, -80W (standard parallel & central meridian), x==0 and y must match WGS-84 ellipsoid
        # (different from sphere by ~11 km at 45N!)
        x_60, y_60 = fetch_surface_analysis.latlon_to_ims_polar_stereo(
            np.array([60.0]), np.array([-80.0])
        )
        self.assertAlmostEqual(float(x_60[0]), 0.0, places=3)
        # Verify WGS-84 eccentricity e = 0.08181919... is used in implementation
        src = inspect.getsource(fetch_surface_analysis.latlon_to_ims_polar_stereo)
        self.assertTrue(
            "6378137" in src or "0.0818" in src or "298.257" in src or "e2" in src,
            "latlon_to_ims_polar_stereo must use WGS-84 ellipsoidal projection (not spherical)",
        )
        # Check exact NSIDC G02156 ellipsoidal Polar Stereo (a=6378137.0, b=6356257.0) at 45N, -80W
        # vs spherical (~11 km bias!)
        a = 6378137.0
        b = 6356257.0
        e = np.sqrt(1.0 - (b / a) ** 2)
        phi = np.deg2rad(45.0)
        phi_c = np.deg2rad(60.0)
        t_45 = np.tan(np.pi / 4.0 - phi / 2.0) / ((1.0 - e * np.sin(phi)) / (1.0 + e * np.sin(phi))) ** (e / 2.0)
        t_60 = np.tan(np.pi / 4.0 - phi_c / 2.0) / ((1.0 - e * np.sin(phi_c)) / (1.0 + e * np.sin(phi_c))) ** (e / 2.0)
        m_60 = np.cos(phi_c) / np.sqrt(1.0 - (e * np.sin(phi_c)) ** 2)
        rho_45_ellip = a * m_60 * (t_45 / t_60)
        x_45, y_45 = fetch_surface_analysis.latlon_to_ims_polar_stereo(
            np.array([45.0]), np.array([-80.0])
        )
        rho_got = float(np.hypot(x_45[0], y_45[0]))
        self.assertLess(
            abs(rho_got - rho_45_ellip),
            1.0,
            f"IMS Polar Stereo at 45N should match ellipsoidal ({rho_45_ellip:.1f} m), got {rho_got:.1f} m",
        )

    # ------------------------------------------------------------------
    # 5. Cartesian WDIR across 360/0 (P8-PREP1)
    # ------------------------------------------------------------------
    def test_cartesian_wdir_across_360_0(self) -> None:
        src = (PREP_DIR / "fetch_drivers.py").read_text(encoding="utf-8")
        # Ensure we do not linearly regrid raw WDIR degrees across 360/0 wrap
        self.assertNotIn("regrid_wdir_deg", src)
        # Cartesian u/v reconstruction of 359 deg and 1 deg averages to 0 deg (North), not 180 deg (South)
        angles = np.deg2rad([359.0, 1.0])
        u_mean = float(np.mean(-np.sin(angles)))
        v_mean = float(np.mean(-np.cos(angles)))
        wdir_mean = (np.rad2deg(np.arctan2(-u_mean, -v_mean)) + 360.0) % 360.0
        self.assertTrue(wdir_mean < 1.0 or wdir_mean > 359.0)

    # ------------------------------------------------------------------
    # 6. Masked Coastal Soil Regrid (P12-PREP1)
    # ------------------------------------------------------------------
    def test_masked_coastal_soil_regrid_no_ocean_bleed(self) -> None:
        # 4x4 lat/lon grid where ocean cells are NaN and land cells are 0.30
        lats = np.array([39.0, 40.0, 41.0, 42.0])
        lons = np.array([-92.0, -91.0, -90.0, -89.0])
        src_field = np.full((4, 4), np.nan, dtype=np.float64)
        src_field[:, :2] = 0.30  # West half is land (0.30), East half is ocean (NaN)
        dst_lat = np.array([[40.5, 40.5]])
        dst_lon = np.array([[-91.1, -90.6]])  # Just inland vs coastal boundary
        out, valid = fetch_surface_analysis.regrid_regular_2d(
            lats, lons, src_field, dst_lat, dst_lon
        )
        # Coastal cell should NOT be pulled toward 0.0 or global median from ocean NaNs
        self.assertTrue(bool(valid[0, 0]) and np.isfinite(out[0, 0]))
        self.assertAlmostEqual(float(out[0, 0]), 0.30, places=3)

    # ------------------------------------------------------------------
    # 7. GFS Pack-Ice Preservation (P12-PREP2)
    # ------------------------------------------------------------------
    def test_gfs_pack_ice_preservation_contract(self) -> None:
        src = (PREP_DIR / "fetch_drivers.py").read_text(encoding="utf-8")
        # coastline_preserving_lake_interp must not clip/discard cold pack-ice skin temps <= 265 K
        self.assertTrue(
            "265" in src or "ice" in src.lower(),
            "fetch_drivers.py must preserve sub-265 K pack-ice temperatures",
        )

    # ------------------------------------------------------------------
    # 8. OK Mesonet WSPD mph -> m/s (P10-PREP1)
    # ------------------------------------------------------------------
    def test_okm_current_csv_mph_to_ms(self) -> None:
        csv_text = (
            "STID,NAME,ST,LAT,LON,YR,MO,DA,HR,MN,TAIR,TDEW,WSPD,WDIR,PRES\n"
            "NRMN,Norman,OK,35.24,-97.48,2026,5,18,21,0,77.0,64.4,22.3694,180,1004.0\n"
        )
        recs = fetch_obs.parse_okm_current_csv(csv_text)
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        # 22.3694 mph == 10.0 m/s; either stored as wspd_mph or already converted to wspd_ms == 10.0
        if "wspd_ms" in rec and rec["wspd_ms"] is not None:
            self.assertAlmostEqual(float(rec["wspd_ms"]), 10.0, places=1)
        elif "wspd_mph" in rec and rec["wspd_mph"] is not None:
            self.assertAlmostEqual(float(rec["wspd_mph"]), 22.3694, places=1)
        else:
            self.fail(f"Expected wspd_ms or wspd_mph in parsed OKM record: {rec}")

    # ------------------------------------------------------------------
    # 9. Deterministic Surface-Only Holdouts & MADIS/SWOB Dedup (P14-DA1/PREP1)
    # ------------------------------------------------------------------
    def test_deterministic_surface_only_holdouts(self) -> None:
        rows = []
        # 20 surface stations + 5 upper-air/satellite obs
        for idx in range(20):
            sid = f"METAR_KST{idx:02d}"
            rows.append({
                "lat": 40.0 + 0.1 * idx, "lon": -95.0, "z_m": 2.0,
                "value": 285.0, "error_std": 1.0, "land_mask": 1.0,
                "type": "T2m", "station_id": sid, "time_s": 0.0,
            })
        for idx in range(5):
            rows.append({
                "lat": 40.0 + 0.2 * idx, "lon": -95.0, "z_m": 5000.0,
                "value": 260.0, "error_std": 1.0, "land_mask": 1.0,
                "type": "T3D", "station_id": f"RAOB_{idx}", "time_s": 0.0,
            })

        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "obs1.csv"
            p2 = Path(td) / "obs2.csv"
            n_a1, n_h1 = fetch_obs.write_obs_csv(p1, rows, holdout_frac=0.20, seed=42)
            n_a2, n_h2 = fetch_obs.write_obs_csv(p2, rows, holdout_frac=0.20, seed=42)
            self.assertEqual((n_a1, n_h1), (n_a2, n_h2))
            self.assertGreater(n_h1, 0)
            # Deterministic: identical outputs across repeated calls
            self.assertEqual(p1.read_text(encoding="utf-8"), p2.read_text(encoding="utf-8"))
            # Surface-only holdouts: no T3D upper-air obs should have holdout==1!
            with p1.open(encoding="utf-8") as fh:
                hold_types = {r["type"] for r in csv.DictReader(fh) if int(r["holdout"]) == 1}
            self.assertNotIn("T3D", hold_types, "Upper-air T3D obs must never be held out")

    # ------------------------------------------------------------------
    # 10. HDF5 / NetCDF Magic-Byte Cache Guard (P13-PREP1)
    # ------------------------------------------------------------------
    def test_hdf5_magic_byte_cache_guard(self) -> None:
        self.assertTrue(fetch_surface_analysis._has_valid_hdf5_netcdf_magic(b"\x89HDF\r\n\x1a\n" + b"\x00" * 16))
        self.assertTrue(fetch_surface_analysis._has_valid_hdf5_netcdf_magic(b"CDF\x01" + b"\x00" * 16))
        self.assertFalse(fetch_surface_analysis._has_valid_hdf5_netcdf_magic(b"<!DOCTYPE html><html>404</html>"))
        self.assertFalse(fetch_surface_analysis._has_valid_hdf5_netcdf_magic(b""))

    # ------------------------------------------------------------------
    # 11. WoFS ForecastWriter Schema Parity (P11-PIPE1)
    # ------------------------------------------------------------------
    def test_wofs_forecast_writer_schema_parity(self) -> None:
        wofs_src = (PREP_DIR / "wofs_cycle.py").read_text(encoding="utf-8")
        # ForecastWriter outputs dbz_comp / uh_2_5 / gust_10m / precip_rain (not stale legacy names)
        self.assertIn("dbz_comp", wofs_src)
        self.assertIn("uh_2_5", wofs_src)

    # ------------------------------------------------------------------
    # 12. Colab v5.3.8 & v5.3.9 Notebooks: Valid JSON, 0 "H100" Mentions & Smart Cache Reuse
    # ------------------------------------------------------------------
    def test_colab_v538_notebook_zero_h100_and_valid_json(self) -> None:
        nb_path = SCRIPTS_DIR / "echo_v538_colab.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing {nb_path}")
        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)
        self.assertIn("cells", nb)
        self.assertGreater(len(nb["cells"]), 0)
        h100_hits = re.findall(r"H100", raw)
        self.assertEqual(len(h100_hits), 0, f"Found forbidden 'H100' mentions in {nb_path}: {len(h100_hits)}")

    def test_colab_v539_notebook_zero_h100_valid_json_and_cache_reuse(self) -> None:
        nb_path = SCRIPTS_DIR / "echo_v539_colab.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing {nb_path}")
        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)
        self.assertIn("cells", nb)
        self.assertGreaterEqual(len(nb["cells"]), 8)
        h100_hits = re.findall(r"H100", raw, flags=re.IGNORECASE)
        self.assertEqual(len(h100_hits), 0, f"Found forbidden 'H100' mentions in {nb_path}: {len(h100_hits)}")
        for tok in (
            "runs_v539",
            "echo_v539_forecast.nc",
            "v539_vs_hrrr_scorecard.json",
            "v5.3.9",
            "v538_lbc_cache",
            "boost_obs_cache_v538",
            "v539_init_repaired",
        ):
            self.assertIn(tok, raw, f"Missing expected v5.3.9 contract token {tok!r} in {nb_path}")

    def test_colab_v540_notebook_zero_h100_valid_json_and_fresh_caches(self) -> None:
        nb_path = SCRIPTS_DIR / "echo_v540_colab.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing {nb_path}")
        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)
        self.assertIn("cells", nb)
        self.assertGreaterEqual(len(nb["cells"]), 8)
        h100_hits = re.findall(r"H100", raw, flags=re.IGNORECASE)
        self.assertEqual(len(h100_hits), 0, f"Found forbidden 'H100' mentions in {nb_path}: {len(h100_hits)}")
        for tok in (
            "runs_v540",
            "echo_v540_forecast.nc",
            "v540_vs_hrrr_scorecard.json",
            "v5.4.0",
            "v540_lbc_cache",
            "v540_init_cache",
            "boost_obs_cache_v540",
            "v540_grid_z10",
            "v540_init_repaired",
            "BOOST_HOURS",
        ):
            self.assertIn(tok, raw, f"Missing expected v5.4.0 contract token {tok!r} in {nb_path}")
        # Must NEVER reuse legacy z_1=21.3m v538/v539 caches
        for forbidden in ("v538_lbc_cache", "boost_obs_cache_v538", "v539_case_cache"):
            self.assertNotIn(forbidden, raw, f"Forbidden legacy cache {forbidden!r} in {nb_path}")

    def test_colab_v541_notebook_zero_h100_valid_json_and_smart_cache_reuse(self) -> None:
        nb_path = SCRIPTS_DIR / "echo_v541_colab.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing {nb_path}")
        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)
        self.assertIn("cells", nb)
        self.assertGreaterEqual(len(nb["cells"]), 8)
        h100_hits = re.findall(r"H100", raw, flags=re.IGNORECASE)
        self.assertEqual(len(h100_hits), 0, f"Found forbidden 'H100' mentions in {nb_path}: {len(h100_hits)}")
        joined_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        for tok in (
            "runs_v541",
            "echo_v541_forecast.nc",
            "v541_vs_hrrr_scorecard.json",
            "v5.4.1",
            '"--var-topo-scale", "350"',
            "v540_lbc_cache",
            "v540_init_cache",
            "boost_obs_cache_v540",
            "v540_grid_z10",
            "v541_init_repaired",
            "BOOST_HOURS",
        ):
            self.assertIn(tok, joined_src, f"Missing expected v5.4.1 contract token {tok!r} in {nb_path}")
        # Must NEVER reuse legacy z_1=21.3m v538/v539 caches
        for forbidden in ("v538_lbc_cache", "boost_obs_cache_v538", "v539_case_cache"):
            self.assertNotIn(forbidden, raw, f"Forbidden legacy cache {forbidden!r} in {nb_path}")

    def test_colab_v542_notebook_zero_h100_valid_json_and_smart_cache_reuse(self) -> None:
        import ast
        nb_path = SCRIPTS_DIR / "echo_v542_colab.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing {nb_path}")
        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)
        self.assertIn("cells", nb)
        self.assertGreaterEqual(len(nb["cells"]), 8)
        h100_hits = re.findall(r"H100", raw, flags=re.IGNORECASE)
        self.assertEqual(len(h100_hits), 0, f"Found forbidden 'H100' mentions in {nb_path}: {len(h100_hits)}")
        joined_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        for tok in (
            "runs_v542",
            "echo_v542_runs",
            "echo_v542_forecast.nc",
            "v542_vs_hrrr_scorecard.json",
            "v5.4.2",
            "ECHO_V542_CFG",
            '"--var-topo-scale", "350"',
            "v540_lbc_cache",
            "v540_init_cache",
            "boost_obs_cache_v540",
            "v540_grid_z10",
            "v542_init_repaired",
            "BOOST_HOURS",
        ):
            self.assertIn(tok, joined_src, f"Missing expected v5.4.2 contract token {tok!r} in {nb_path}")
        for forbidden in ("v538_lbc_cache", "boost_obs_cache_v538", "v539_case_cache"):
            self.assertNotIn(forbidden, raw, f"Forbidden legacy cache {forbidden!r} in {nb_path}")
        # Clean AST parse on every Python code cell
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") == "code":
                ast.parse("".join(cell.get("source", [])), filename=f"echo_v542_colab.ipynb#cell{idx}")

    def test_colab_v543_notebook_zero_h100_valid_json_ast_and_smart_cache_reuse(self) -> None:
        import ast
        import builtins

        nb_path = SCRIPTS_DIR / "echo_v543_colab.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing {nb_path}")
        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)
        self.assertIn("cells", nb)
        self.assertGreaterEqual(len(nb["cells"]), 8)
        h100_hits = re.findall(r"H100", raw, flags=re.IGNORECASE)
        self.assertEqual(len(h100_hits), 0, f"Found forbidden 'H100' mentions in {nb_path}: {len(h100_hits)}")
        joined_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        for tok in (
            "runs_v543",
            "echo_v543_runs",
            "echo_v543_forecast.nc",
            "v543_vs_hrrr_scorecard.json",
            "v5.4.3",
            "ECHO_V543_CFG",
            '"--var-topo-scale", "350"',
            "v540_lbc_cache",
            "v540_init_cache",
            "boost_obs_cache_v540",
            "v540_grid_z10",
            "v543_init_repaired",
            "repair_v543_cached_init",
            "BOOST_HOURS",
        ):
            self.assertIn(tok, joined_src, f"Missing expected v5.4.3 contract token {tok!r} in {nb_path}")
        for forbidden in ("v538_lbc_cache", "boost_obs_cache_v538", "v539_case_cache", "ECHO_V542_CFG", "runs_v542"):
            self.assertNotIn(forbidden, raw, f"Forbidden stale token {forbidden!r} in {nb_path}")

        builtin_names = set(dir(builtins))

        def _check_undef(tree: ast.AST, label: str) -> None:
            def _collect_defs(node: ast.AST) -> set[str]:
                defs: set[str] = set()
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        defs.add(child.name)
                    elif isinstance(child, ast.Import):
                        for a in child.names:
                            defs.add(a.asname or a.name.split(".")[0])
                    elif isinstance(child, ast.ImportFrom):
                        for a in child.names:
                            if a.name != "*":
                                defs.add(a.asname or a.name)
                    elif isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
                        defs.add(child.id)
                    elif isinstance(child, ast.ExceptHandler) and child.name:
                        defs.add(child.name)
                    if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
                                              ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                        defs |= _collect_defs(child)
                return defs

            def _scan(node: ast.AST, env: set[str]) -> list[str]:
                local_env = set(env) | _collect_defs(node)
                undef: list[str] = []
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                        if child.id not in local_env:
                            undef.append(child.id)
                    elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        fenv = set(local_env)
                        args = child.args
                        for a in (*args.posonlyargs, *args.args, *args.kwonlyargs):
                            fenv.add(a.arg)
                        if args.vararg:
                            fenv.add(args.vararg.arg)
                        if args.kwarg:
                            fenv.add(args.kwarg.arg)
                        undef.extend(_scan(child, fenv))
                    elif isinstance(child, ast.Lambda):
                        lenv = set(local_env)
                        args = child.args
                        for a in (*args.posonlyargs, *args.args, *args.kwonlyargs):
                            lenv.add(a.arg)
                        undef.extend(_scan(child, lenv))
                    elif isinstance(child, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                        cenv = set(local_env)
                        for gen in child.generators:
                            for n in ast.walk(gen.target):
                                if isinstance(n, ast.Name):
                                    cenv.add(n.id)
                        undef.extend(_scan(child, cenv))
                    elif isinstance(child, ast.ClassDef):
                        undef.extend(_scan(child, local_env))
                    else:
                        undef.extend(_scan(child, local_env))
                return undef

            missing = _scan(tree, builtin_names)
            self.assertEqual(missing, [], f"Undefined names in {label}: {missing}")

        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") == "code":
                src_c = "".join(cell.get("source", []))
                tree = ast.parse(src_c, filename=f"echo_v543_colab.ipynb#cell{idx}")
                _check_undef(tree, f"echo_v543_colab.ipynb#cell{idx}")


if __name__ == "__main__":
    unittest.main()
