#!/usr/bin/env python3
"""Unit tests for ECHO v5.3.4 prep, coastal mask upgrade, 36h LBC extension, Simpson-free scoring & Colab notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "prep"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import static_geo  # noqa: E402
import echo_prep  # noqa: E402
import colab_v53_prep_boost as prep_boost  # noqa: E402
import colab_v53_score_vs_hrrr as score_mod  # noqa: E402
from grid import LambertConformalProjection  # noqa: E402


class _FakeNCVar:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr).copy()

    def __getitem__(self, key):
        return self._arr[key]

    def __setitem__(self, key, val) -> None:
        self._arr[key] = val


class _FakeNCDataset:
    """In-memory NetCDF4 mock matching netCDF4.Dataset interface."""

    store: dict[str, dict[str, object]] = {}

    def __init__(self, path: str, mode: str = "r") -> None:
        self._path = str(path)
        rec = self.store[self._path]
        object.__setattr__(self, "variables", rec["variables"])
        object.__setattr__(self, "_attrs", rec["attrs"])

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def __getattr__(self, name: str):
        attrs = object.__getattribute__(self, "_attrs")
        if name in attrs:
            return attrs[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, value) -> None:
        if name.startswith("_") or name == "variables":
            object.__setattr__(self, name, value)
        else:
            object.__getattribute__(self, "_attrs")[name] = value


class TestV534PrepScoreAndColab(unittest.TestCase):
    def test_p0_s_coast_4x4_supersampled_land_mask_and_open_water_zero_ulp(self) -> None:
        """4x4 supersampled rasterize_ne_land_mask produces exact k/16 coastal fractions and exact 0.0f open water."""
        proj = LambertConformalProjection(35.0, -95.0, 30.0, 40.0)
        nx, ny, dx, dy = 40, 40, 2000.0, 2000.0

        # Build a slanted land polygon in the center of the domain + small interior lake
        x_ring = np.array([-15500.0, 14500.0, 17500.0, -12500.0, -15500.0], dtype=np.float64)
        y_ring = np.array([-14500.0, -17500.0, 13500.0, 16500.0, -14500.0], dtype=np.float64)
        lats, lons = proj.xy_to_latlon(x_ring, y_ring)
        land_gj = {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {},
                "geometry": {"type": "Polygon", "coordinates": [list(zip(lons.tolist(), lats.tolist()))]},
            }],
        }
        lakes_gj = {"type": "FeatureCollection", "features": []}

        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp)
            # Pad > 4096 B so _ensure_ne_geojson uses the local synthetic GeoJSON deterministically offline
            (cdir / "ne_10m_land.geojson").write_text(json.dumps(land_gj) + (" " * 4200), encoding="utf-8")
            (cdir / "ne_10m_lakes.geojson").write_text(json.dumps(lakes_gj) + (" " * 4200), encoding="utf-8")

            lm4 = static_geo.rasterize_ne_land_mask(proj, nx, ny, dx, dy, cdir, oversample=4)
            self.assertEqual(lm4.shape, (ny, nx))
            self.assertEqual(lm4.dtype, np.float32)

            # Interior land is exact 1.0f; coastal strip has genuine fractional values (k/16)
            frac_cells = (lm4 > 0.0) & (lm4 < 1.0)
            self.assertGreater(int(np.sum(frac_cells)), 20)
            self.assertGreater(int(np.sum(lm4 == 1.0)), 100)
            # Every value is an exact dyadic rational k/16
            np.testing.assert_array_equal(lm4 * 16.0, np.rint(lm4 * 16.0))

            # Open water >2 km offshore (outer 5-cell border) is EXACT IEEE-754 +0.0f (0x00000000)
            border_water = np.concatenate([lm4[:5, :].ravel(), lm4[-5:, :].ravel(), lm4[:, :5].ravel(), lm4[:, -5:].ravel()])
            self.assertTrue(np.all(border_water.view(np.uint32) == np.uint32(0)))

    def test_p0_s_coast_populate_fractional_land_tiles_and_idempotent_upgrade(self) -> None:
        """upgrade_v534_coastal_land_mask fills land props on newly fractional pixels & preserves open water 0-ULP."""
        ny, nx = 16, 16
        lm_old = np.zeros((ny, nx), dtype=np.float32)
        lm_old[5:11, 5:11] = 1.0

        lm_new = lm_old.copy()
        # Add newly fractional coastal ring (0.25) adjacent to core land; keep corners exact 0.0f
        lm_new[4, 5:11] = 0.25
        lm_new[11, 5:11] = 0.375

        z0 = np.where(lm_old >= 0.5, 0.42, 0.001).astype(np.float32)
        alb = np.where(lm_old >= 0.5, 0.19, 0.08).astype(np.float32)
        emiss = np.where(lm_old >= 0.5, 0.96, 0.985).astype(np.float32)
        soil_a = np.where(lm_old >= 0.5, 0.48, 1.0).astype(np.float32)
        gvf = np.where(lm_old >= 0.5, 0.55, 0.0).astype(np.float32)
        forest = np.where(lm_old >= 0.5, 0.30, 0.0).astype(np.float32)
        urban = np.where(lm_old >= 0.5, 0.20, 0.0).astype(np.float32)
        soil_t = np.where(lm_old >= 0.5, 4.0, 0.0).astype(np.float32)
        t_skin = np.where(lm_old >= 0.5, 290.0, 282.0).astype(np.float32)
        sst = np.full((ny, nx), 282.0, dtype=np.float32)
        t_soil = np.where(lm_old[None, :, :] >= 0.5, 288.0, 273.15).repeat(4, axis=0).astype(np.float32)
        q_soil = np.where(lm_old[None, :, :] >= 0.5, 0.26, 0.0).repeat(4, axis=0).astype(np.float32)

        key = "/virtual/echo_init_v534.nc"
        _FakeNCDataset.store[key] = {
            "attrs": {"dx": 2000.0, "dy": 2000.0, "ref_lat": 35.0, "ref_lon": -95.0, "truelat1": 30.0, "truelat2": 40.0},
            "variables": {
                "land_mask": _FakeNCVar(lm_old),
                "z0_land": _FakeNCVar(z0),
                "albedo_land": _FakeNCVar(alb),
                "emiss_land": _FakeNCVar(emiss),
                "soil_avail": _FakeNCVar(soil_a),
                "gvf": _FakeNCVar(gvf),
                "forest_frac": _FakeNCVar(forest),
                "urban_frac": _FakeNCVar(urban),
                "soil_type": _FakeNCVar(soil_t),
                "t_skin": _FakeNCVar(t_skin),
                "sst": _FakeNCVar(sst),
                "t_soil": _FakeNCVar(t_soil),
                "q_soil": _FakeNCVar(q_soil),
            },
        }

        res1 = prep_boost.upgrade_v534_coastal_land_mask(
            Path(key),
            dataset_cls=_FakeNCDataset,
            land_mask_fn=lambda *a: lm_new,
        )
        self.assertFalse(res1["already_upgraded"])
        self.assertEqual(res1["fractional_cells"], 12)
        self.assertEqual(res1["newly_coastal_cells"], 12)

        vs = _FakeNCDataset.store[key]["variables"]
        # Newly coastal pixel (4, 7) must have full land-tile properties copied from nearest land neighbor
        self.assertAlmostEqual(float(vs["land_mask"][4, 7]), 0.25)
        self.assertAlmostEqual(float(vs["z0_land"][4, 7]), 0.42, places=5)
        self.assertAlmostEqual(float(vs["albedo_land"][4, 7]), 0.19, places=5)
        self.assertAlmostEqual(float(vs["soil_avail"][4, 7]), 0.48, places=5)
        self.assertAlmostEqual(float(vs["gvf"][4, 7]), 0.55, places=5)
        self.assertAlmostEqual(float(vs["soil_type"][4, 7]), 4.0, places=5)
        self.assertAlmostEqual(float(vs["t_soil"][0, 4, 7]), 288.0, places=4)
        self.assertAlmostEqual(float(vs["q_soil"][0, 4, 7]), 0.26, places=5)
        # Water tile SST must remain untouched
        self.assertAlmostEqual(float(vs["sst"][4, 7]), 282.0, places=5)

        # Open water pixel (0, 0) must remain 0-ULP untouched
        self.assertEqual(vs["land_mask"][0, 0].view(np.uint32), np.uint32(0))
        self.assertAlmostEqual(float(vs["z0_land"][0, 0]), 0.001, places=6)
        self.assertAlmostEqual(float(vs["soil_type"][0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(vs["q_soil"][0, 0, 0]), 0.0, places=6)

        # Second call is O(1) idempotent skip (v534_coastal_mask == 1)
        self.assertEqual(int(_FakeNCDataset.store[key]["attrs"]["v534_coastal_mask"]), 1)
        res2 = prep_boost.upgrade_v534_coastal_land_mask(
            Path(key),
            dataset_cls=_FakeNCDataset,
            land_mask_fn=lambda *a: np.ones((ny, nx), dtype=np.float32),
        )
        self.assertTrue(res2["already_upgraded"])
        self.assertAlmostEqual(float(vs["land_mask"][0, 0]), 0.0)

    def test_p1_feat_32h_lbc_extension_detection(self) -> None:
        """Cached 21h LBC triggers extension for 32h+3h=35h run; extended 36h LBC is reused cleanly."""
        k21 = "/virtual/lbc_21h.nc"
        k36 = "/virtual/lbc_36h.nc"
        k36_hr = "/virtual/lbc_36h_hourly.nc"
        _FakeNCDataset.store[k21] = {"attrs": {}, "variables": {"time_s": _FakeNCVar(np.arange(0, 22, 3, dtype=np.float64) * 3600.0)}}
        _FakeNCDataset.store[k36] = {"attrs": {}, "variables": {"time_s": _FakeNCVar(np.arange(0, 37, 3, dtype=np.float64) * 3600.0)}}
        _FakeNCDataset.store[k36_hr] = {"attrs": {}, "variables": {"time_s": _FakeNCVar(np.arange(0, 36, 1, dtype=np.float64) * 3600.0)}}

        # 21h LBC: OK for 18+3=21h, needs extension for 32+3=35h
        need_21, n21, h21, _ = prep_boost.lbc_needs_extension(Path(k21), "gdps", 21, dataset_cls=_FakeNCDataset)
        self.assertFalse(need_21)
        self.assertEqual(n21, 8)
        self.assertAlmostEqual(h21, 21.0)

        need_35, n35, h35, req35 = prep_boost.lbc_needs_extension(Path(k21), "gdps", 35, dataset_cls=_FakeNCDataset)
        self.assertTrue(need_35)
        self.assertEqual(n35, 8)
        self.assertEqual(req35, 13)
        self.assertAlmostEqual(h35, 21.0)

        # 36h GDPS (13 slices) & 36-level hourly LBC: both satisfy 35h window
        need_36, n36, h36, _ = prep_boost.lbc_needs_extension(Path(k36), "gdps", 35, dataset_cls=_FakeNCDataset)
        self.assertFalse(need_36)
        self.assertEqual(n36, 13)
        self.assertAlmostEqual(h36, 36.0)

        need_hr, nhr, hhr, _ = prep_boost.lbc_needs_extension(Path(k36_hr), "gfs", 35, lbc_step=1, dataset_cls=_FakeNCDataset)
        self.assertFalse(need_hr)
        self.assertEqual(nhr, 36)
        self.assertAlmostEqual(hhr, 35.0)

    def test_p1_diag_simpsons_paradox_nosnow_common_and_extended_dashboard(self) -> None:
        """[NOSNOW_COMMON] eliminates snow-footprint Simpson's Paradox and dashboard handles f021-f032 HRRR=None."""
        # 100 land cells:
        #   0..11 (12%): both snow (-10 C)
        #   12..15 (4%): ECHO snow, HRRR snow-free (-8 C, northern cold margin!)
        #   16..99 (84%): both snow-free -> ECHO is -0.50 C colder than HRRR (11.50 C vs 12.00 C)
        n = 100
        e_land = np.ones((10, 10), dtype=bool)
        h_land = np.ones((10, 10), dtype=bool)
        e_swe = np.zeros(n, dtype=np.float32)
        h_swe = np.zeros(n, dtype=np.float32)
        e_swe[:16] = 10.0
        h_swe[:12] = 10.0

        t_hrrr = np.full(n, 12.0, dtype=np.float32)
        t_hrrr[:12] = -10.0
        t_hrrr[12:16] = -8.0
        t_echo = t_hrrr - np.float32(0.50)

        # Separate snow-free masks create Simpson's paradox: ECHO looks WARMER (+0.41 C) despite being -0.50 C colder everywhere!
        e_sep = float(np.mean(t_echo[e_swe < 1.0]))
        h_sep = float(np.mean(t_hrrr[h_swe < 1.0]))
        self.assertGreater(e_sep - h_sep, 0.35)

        # Intersected [NOSNOW_COMMON] recovers the EXACT true -0.50 C cold bias!
        ns_common, fse, fsh, fnc = score_mod.compute_common_snowfree_mask(
            e_land, e_swe.reshape(10, 10), h_land, h_swe.reshape(10, 10),
        )
        self.assertAlmostEqual(fse, 16.0, places=2)
        self.assertAlmostEqual(fsh, 12.0, places=2)
        self.assertAlmostEqual(fnc, 84.0, places=2)
        e_com = float(np.mean(t_echo.reshape(10, 10)[ns_common]))
        h_com = float(np.mean(t_hrrr.reshape(10, 10)[ns_common]))
        self.assertAlmostEqual(e_com - h_com, -0.50, places=5)

        # Dashboard renders cleanly when extended leads (f021..f032) have hrrr=None
        sc = {
            "meta": {"domain": "hrrr_hrdps_2km", "init_utc": "2026-12-05T03:00:00Z"},
            "radar": {
                "f018": {"valid_utc": "21Z", "echo": {"fss20_15": 0.65, "fss40_35": 0.31}, "hrrr": {"fss20_15": 0.60, "fss40_35": 0.20}},
                "f024": {"valid_utc": "03Z", "echo": {"fss20_15": 0.58, "fss40_35": 0.25}, "hrrr": None, "echo_only": True},
            },
            "qpf": {
                "00-18h": {"echo": {"fss20_1mm": 0.72, "fss20_5mm": 0.55}, "hrrr": {"fss20_1mm": 0.70, "fss20_5mm": 0.52}},
                "18-24h": {"echo": {"fss20_1mm": 0.64, "fss20_5mm": 0.46}, "hrrr": None, "echo_only": True},
            },
            "surface": {
                "f018": {
                    "valid_utc": "21Z",
                    "T2m": {"echo": {"rmse": 1.75, "bias": -0.25}, "hrrr": {"rmse": 1.82, "bias": -0.43}},
                    "Q2m": {"echo": {"rmse": 0.94, "bias": +0.02}, "hrrr": {"rmse": 1.05, "bias": -0.15}},
                    "U10m": {"echo": {"rmse": 1.72, "bias": 0.0}, "hrrr": {"rmse": 1.85, "bias": 0.0}},
                    "V10m": {"echo": {"rmse": 1.80, "bias": 0.0}, "hrrr": {"rmse": 1.92, "bias": 0.0}},
                },
                "f032": {
                    "valid_utc": "11Z",
                    "echo_only": True,
                    "T2m": {"echo": {"rmse": 1.92, "bias": -0.20}, "hrrr": None},
                    "Q2m": {"echo": {"rmse": 1.02, "bias": -0.08}, "hrrr": None},
                    "U10m": {"echo": {"rmse": 1.95, "bias": 0.0}, "hrrr": None},
                    "V10m": {"echo": {"rmse": 2.01, "bias": 0.0}, "hrrr": None},
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "dash.png"
            score_mod.plot_dashboard(sc, out_png)
            self.assertTrue(out_png.exists() and out_png.stat().st_size > 10_000)

    def test_echo_v534_colab_notebook_structure_and_rules(self) -> None:
        """Validate scripts/echo_v534_colab.ipynb JSON, AST of all code cells, 0 H100, GSD Cloud Analysis & 32h wiring."""
        nb_path = REPO_ROOT / "scripts" / "echo_v534_colab.ipynb"
        self.assertTrue(nb_path.exists(), "scripts/echo_v534_colab.ipynb must exist")
        raw_text = nb_path.read_text(encoding="utf-8")

        # Standing rule: ZERO mentions of H100 anywhere!
        self.assertEqual(raw_text.lower().count("h100"), 0, "Forbidden 'H100' string found in echo_v534_colab.ipynb!")
        self.assertIn("NVIDIA RTX Pro A6000", raw_text)
        self.assertIn("GSD Cloud Analysis", raw_text)

        nb = json.loads(raw_text)
        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 8)

        code_sources: list[str] = []
        for idx, cell in enumerate(cells):
            if cell.get("cell_type") == "code":
                src = "".join(cell.get("source", []))
                code_sources.append(src)
                # Every code cell must be valid Python AST
                ast.parse(src, filename=f"echo_v534_colab.ipynb:cell_{idx}")

        all_code = "\n".join(code_sources)
        self.assertIn("FORECAST_HOURS = 32", all_code)
        self.assertIn("runs_v534", all_code)
        self.assertIn("v534_lbc_cache", all_code)
        self.assertIn("v534_coastal_mask", all_code)
        for tname in (
            "test_physics_invariants",
            "test_surface_v5",
            "test_satellite_ops",
            "test_dual_res_envar",
            "test_v5_integration",
        ):
            self.assertIn(tname, all_code)
        self.assertIn("ECHO_CHECK_NAN", all_code)
        self.assertIn("21, 24, 27, 30, 32", all_code)
        self.assertIn("export_echo_mp4s.py", all_code)
        self.assertIn("t2m,td2m,refl,uh,ir13", all_code)
        self.assertIn("--drive-dir", all_code)


if __name__ == "__main__":
    unittest.main(verbosity=2)
