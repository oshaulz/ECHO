#!/usr/bin/env python3
"""Unit tests for ECHO v5.3.5 binary coastal land_mask repair, surface obs dedup, 03Z DA report & Colab notebook."""

from __future__ import annotations

import ast
import csv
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
import colab_da_report as da_report  # noqa: E402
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


class TestV535PrepVizAndColab(unittest.TestCase):
    def test_default_binary_land_mask_and_water_masks(self) -> None:
        """Default rasterize_ne_land_mask produces clean binary {0.0f, 1.0f} & derive_v5_static_geo uses lm < 0.5."""
        proj = LambertConformalProjection(35.0, -95.0, 30.0, 40.0)
        nx, ny, dx, dy = 36, 36, 2000.0, 2000.0

        x_ring = np.array([-13500.0, 12500.0, 15500.0, -10500.0, -13500.0], dtype=np.float64)
        y_ring = np.array([-12500.0, -15500.0, 11500.0, 14500.0, -12500.0], dtype=np.float64)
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
            (cdir / "ne_10m_land.geojson").write_text(json.dumps(land_gj) + (" " * 4200), encoding="utf-8")
            (cdir / "ne_10m_lakes.geojson").write_text(json.dumps(lakes_gj) + (" " * 4200), encoding="utf-8")

            # v5.4.2 (#338) default oversample=1 produces crisp strictly binary {0.0, 1.0};
            # explicit oversample=4 still produces exact dyadic k/16 coastal fractions when requested.
            lm_bin = static_geo.rasterize_ne_land_mask(proj, nx, ny, dx, dy, cdir)
            self.assertEqual(lm_bin.shape, (ny, nx))
            self.assertEqual(lm_bin.dtype, np.float32)
            uniq = set(np.unique(lm_bin).tolist())
            self.assertEqual(uniq, {0.0, 1.0})

            lm_frac = static_geo.rasterize_ne_land_mask(proj, nx, ny, dx, dy, cdir, oversample=4)
            self.assertEqual(lm_frac.shape, (ny, nx))
            self.assertEqual(lm_frac.dtype, np.float32)
            self.assertTrue(np.all((lm_frac >= 0.0) & (lm_frac <= 1.0)))
            self.assertTrue(np.any((lm_frac > 0.0) & (lm_frac < 1.0)))

            # Verify derive_v5_static_geo_fields populates fractional coastal land tile (lm = 0.25 > 0.01)
            # while keeping open-water cells (lm = 0.0 <= 0.01) strictly water (0 gvf, 0 soil_type)
            lat2 = np.full((ny, nx), 35.0, dtype=np.float32)
            lon2 = np.full((ny, nx), -95.0, dtype=np.float32)
            ht = np.where(lm_bin >= 0.5, 150.0, 0.0).astype(np.float32)
            lm_frac_test = lm_bin.copy()
            lm_frac_test[0, 0] = 0.25  # fractional coastal cell (> 0.01 -> populated land tile)
            lm_frac_test[0, 1] = 0.0   # pure water cell (<= 0.01 -> water sentinel)
            v5 = echo_prep.derive_v5_static_geo_fields(lat2, lon2, lm_frac_test, ht)
            self.assertGreater(float(v5["soil_type"][0, 0]), 0.0)
            self.assertEqual(float(v5["soil_type"][0, 1]), 0.0)
            self.assertEqual(float(v5["gvf"][0, 1]), 0.0)

    def test_repair_v535_binary_coastal_land_mask_roundtrip_and_zero_ulp_skip(self) -> None:
        """Upgrading a v5.3.3 init file via v5.3.4 and running repair_v535 restores clean binary mask & props bit-for-bit."""
        ny, nx = 16, 16
        lm_v533 = np.zeros((ny, nx), dtype=np.float32)
        lm_v533[5:11, 5:11] = 1.0

        # Simulate v5.3.4 4x4 fractional mask including:
        #   - newly fractional shoreline water (row 4: 0.25, row 11: 0.375)
        #   - PIL-quantization 0->1 shift (row 3, col 7: lm_v533=0.0, lm_v534=0.5625)
        #   - PIL-quantization 1->0 shift (row 5, col 5: lm_v533=1.0, lm_v534=0.3125)
        lm_v534 = lm_v533.copy()
        lm_v534[4, 5:11] = 0.25
        lm_v534[11, 5:11] = 0.375
        lm_v534[3, 7] = 0.5625
        lm_v534[5, 5] = 0.3125

        sst = np.linspace(281.0, 286.0, ny * nx, dtype=np.float32).reshape(ny, nx)
        ice_frac = np.zeros((ny, nx), dtype=np.float32)
        ice_frac[11, 8] = 0.40  # Partial sea/lake ice on one coastal water cell
        t2m = np.full((ny, nx), 269.0, dtype=np.float32)
        t_ice_sfc = np.minimum(np.float32(271.35), np.minimum(np.float32(273.15), t2m))
        t_skin_wat_expected = np.where(
            ice_frac > 0.0,
            (np.float32(1.0) - ice_frac) * sst + ice_frac * t_ice_sfc,
            sst,
        ).astype(np.float32)

        orig = {
            "land_mask": lm_v533.copy(),
            "z0_land": np.where(lm_v533 >= 0.5, 0.42, 0.001).astype(np.float32),
            "albedo_land": np.where(lm_v533 >= 0.5, 0.19, 0.08).astype(np.float32),
            "emiss_land": np.where(lm_v533 >= 0.5, 0.96, 0.985).astype(np.float32),
            "soil_avail": np.where(lm_v533 >= 0.5, 0.48, 1.0).astype(np.float32),
            "gvf": np.where(lm_v533 >= 0.5, 0.55, 0.0).astype(np.float32),
            "forest_frac": np.where(lm_v533 >= 0.5, 0.30, 0.0).astype(np.float32),
            "urban_frac": np.where(lm_v533 >= 0.5, 0.20, 0.0).astype(np.float32),
            "soil_type": np.where(lm_v533 >= 0.5, 4.0, 0.0).astype(np.float32),
            "t_skin": np.where(lm_v533 >= 0.5, 290.0, t_skin_wat_expected).astype(np.float32),
            "sst": sst.copy(),
            "ice_frac": ice_frac.copy(),
            "t2m": t2m.copy(),
            "snow_cover": np.where(lm_v533 >= 0.5, 0.1, 0.0).astype(np.float32),
            "t_soil": np.where(lm_v533[None, :, :] >= 0.5, 288.0, sst[None, :, :]).repeat(4, axis=0).astype(np.float32),
            "q_soil": np.where(lm_v533[None, :, :] >= 0.5, 0.26, 0.0).repeat(4, axis=0).astype(np.float32),
        }

        # 1. Clean untouched pre-v5.3.4 archive -> O(1) 0-ULP fast skip (zero array writes!)
        k_clean = "/virtual/echo_init_clean_v533.nc"
        _FakeNCDataset.store[k_clean] = {
            "attrs": {"dx": 2000.0, "dy": 2000.0, "ref_lat": 35.0, "ref_lon": -95.0, "truelat1": 30.0, "truelat2": 40.0},
            "variables": {k: _FakeNCVar(v) for k, v in orig.items()},
        }
        skip_res = prep_boost.repair_v535_binary_coastal_land_mask(
            Path(k_clean),
            dataset_cls=_FakeNCDataset,
            land_mask_fn=lambda *_a: np.ones((ny, nx), dtype=np.float32),  # Must NOT even be called!
        )
        self.assertTrue(skip_res["already_binary"])
        self.assertEqual(skip_res["repaired_water_cells"], 0)
        self.assertEqual(int(_FakeNCDataset.store[k_clean]["attrs"]["v535_binary_coast"]), 1)
        for k, v in orig.items():
            np.testing.assert_array_equal(_FakeNCDataset.store[k_clean]["variables"][k][:], v)

        # 2. Upgrade via v5.3.4 then repair via v5.3.5 -> exact bit-for-bit restoration!
        k_upg = "/virtual/echo_init_upgraded_v534.nc"
        _FakeNCDataset.store[k_upg] = {
            "attrs": {"dx": 2000.0, "dy": 2000.0, "ref_lat": 35.0, "ref_lon": -95.0, "truelat1": 30.0, "truelat2": 40.0},
            "variables": {k: _FakeNCVar(v) for k, v in orig.items()},
        }
        prep_boost.upgrade_v534_coastal_land_mask(
            Path(k_upg),
            dataset_cls=_FakeNCDataset,
            land_mask_fn=lambda *_a: lm_v534,
        )
        self.assertEqual(int(_FakeNCDataset.store[k_upg]["attrs"]["v534_coastal_mask"]), 1)

        rep1 = prep_boost.repair_v535_binary_coastal_land_mask(
            Path(k_upg),
            dataset_cls=_FakeNCDataset,
            land_mask_fn=lambda *_a: lm_v533,
        )
        self.assertFalse(rep1["already_binary"])
        self.assertTrue(rep1["had_v534_attr"])
        self.assertEqual(rep1["repaired_water_cells"], 13)  # 6 + 6 + (3,7)
        self.assertEqual(int(_FakeNCDataset.store[k_upg]["attrs"]["v534_coastal_mask"]), 0)
        self.assertEqual(int(_FakeNCDataset.store[k_upg]["attrs"]["v535_binary_coast"]), 1)

        vs = _FakeNCDataset.store[k_upg]["variables"]
        for k, v in orig.items():
            np.testing.assert_array_equal(vs[k][:], v, err_msg=f"Variable {k} failed exact bit-for-bit restoration!")
        # Specifically verify ice-free coastal water t_skin is 0-ULP equal to sst
        self.assertEqual(vs["t_skin"][4, 7].view(np.uint32), orig["sst"][4, 7].view(np.uint32))

        # 3. Second repair call is O(1) idempotent fast skip
        rep2 = prep_boost.repair_v535_binary_coastal_land_mask(
            Path(k_upg),
            dataset_cls=_FakeNCDataset,
            land_mask_fn=lambda *_a: np.zeros((ny, nx), dtype=np.float32),
        )
        self.assertTrue(rep2["already_binary"])
        np.testing.assert_array_equal(vs["land_mask"][:], lm_v533)

        # 4. From-scratch v5.3.4 file with reverse-direction PIL shift (lm_4x == 0.0 where lm_1x == 1.0)
        k_scratch = "/virtual/echo_init_scratch_v534.nc"
        lm_scratch = lm_v533.copy()
        lm_scratch[5, 5] = 0.0  # Was ocean sentinel in from-scratch v5.3.4, becomes land 1.0 in binary lm_v533
        scratch_vars = {k: _FakeNCVar(v) for k, v in orig.items()}
        scratch_vars["land_mask"] = _FakeNCVar(lm_scratch)
        scratch_vars["z0_land"][5, 5] = 0.001
        scratch_vars["albedo_land"][5, 5] = 0.08
        scratch_vars["soil_avail"][5, 5] = 1.0
        scratch_vars["soil_type"][5, 5] = 0.0
        scratch_vars["q_soil"][:, 5, 5] = 0.0
        _FakeNCDataset.store[k_scratch] = {
            "attrs": {"v534_coastal_mask": 1},
            "variables": scratch_vars,
        }
        rep_s = prep_boost.repair_v535_binary_coastal_land_mask(
            Path(k_scratch),
            dataset_cls=_FakeNCDataset,
            land_mask_fn=lambda *_a: lm_v533,
        )
        self.assertEqual(rep_s["repaired_land_cells"], 1)
        self.assertAlmostEqual(float(scratch_vars["z0_land"][5, 5]), 0.42, places=5)
        self.assertAlmostEqual(float(scratch_vars["soil_type"][5, 5]), 4.0, places=5)
        self.assertAlmostEqual(float(scratch_vars["q_soil"][0, 5, 5]), 0.26, places=5)

    def test_dedup_surface_against_intralist_hfmetar_and_metar(self) -> None:
        """dedup_surface_against removes duplicate hfmetar + metar reports, keeping lowest (error_std, |dt|)."""
        existing_swob: set = set()
        prep_boost.add_bins([{"lat": 43.68, "lon": -79.63, "type": "T2m"}], existing_swob, 0.02)

        rows = [
            # Duplicate of SWOB station -> dropped
            {"station_id": "METAR_CYYZ", "lat": 43.681, "lon": -79.631, "type": "T2m", "value": 274.0, "error_std": 0.75, "time_s": 1700.0},
            # KLIT 5-min hfmetar far from leg end (target_time_s = 1800.0)
            {"station_id": "METAR_KLIT", "lat": 34.73, "lon": -92.22, "type": "T2m", "value": 281.2, "error_std": 0.75, "time_s": 120.0},
            # KLIT hourly metar right near leg end -> must win over earlier hfmetar!
            {"station_id": "METAR_KLIT", "lat": 34.7302, "lon": -92.2201, "type": "T2m", "value": 281.6, "error_std": 0.75, "time_s": 1680.0},
            # KLIT Q2m with lower error_std wins regardless of order
            {"station_id": "METAR_KLIT", "lat": 34.73, "lon": -92.22, "type": "Q2m", "value": 0.0051, "error_std": 0.80, "time_s": 1750.0},
            {"station_id": "METAR_KLIT", "lat": 34.73, "lon": -92.22, "type": "Q2m", "value": 0.0053, "error_std": 0.65, "time_s": 1500.0},
            # Upper-air ACARS row at same lat/lon -> never deduplicated by surface dedup
            {"station_id": "ACARS_1", "lat": 34.73, "lon": -92.22, "type": "T3D", "value": 255.0, "error_std": 1.0, "time_s": 900.0},
        ]
        deduped = prep_boost.dedup_surface_against(rows, existing_swob, bin_deg=0.02, target_time_s=1800.0)
        self.assertEqual(len(deduped), 3)
        self.assertEqual([r["type"] for r in deduped], ["T2m", "Q2m", "T3D"])
        self.assertAlmostEqual(deduped[0]["value"], 281.6)
        self.assertAlmostEqual(deduped[1]["value"], 0.0053)

    def test_da_report_03z_assim_and_holdout_water_split(self) -> None:
        """colab_da_report.eval_f000_station_fit reports both assim_water and holdout_water at 03Z (f000)."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            nc_p = td / "echo_v535_forecast.nc"
            csv_p = td / "obs_hr_0300z.csv"
            ny, nx = 64, 72
            lats = np.linspace(30.2, 32.8, ny, dtype=np.float32)
            lons = np.linspace(-94.0, -91.0, nx, dtype=np.float32)
            lon2, lat2 = np.meshgrid(lons, lats)
            land = np.where(lat2 >= 31.8, 1.0, 0.0).astype(np.float32)
            t2m = np.full((1, ny, nx), 285.0, dtype=np.float32)

            sys.path.insert(0, str(REPO_ROOT / "tests" / "python"))
            from test_export_echo_mp4s import write_synthetic_nc3

            write_synthetic_nc3(
                nc_p,
                dims={"time": 1, "y": ny, "x": nx},
                global_attrs={"init_utc": "2026-12-05T03:00:00Z"},
                variables={
                    "lat": (("y", "x"), lat2, {}),
                    "lon": (("y", "x"), lon2, {}),
                    "land_mask": (("y", "x"), land, {}),
                    "t2m_mean": (("time", "y", "x"), t2m, {}),
                },
            )

            with csv_p.open("w", newline="") as fp:
                w = csv.writer(fp)
                w.writerow(["station_id", "lat", "lon", "z_m", "type", "value", "error_std", "land_mask", "holdout", "time_s"])
                for k in range(6):
                    w.writerow([f"BUOY_A{k}", 30.5 + 0.1 * k, -93.0, 0.0, "T2m", 284.5, 0.8, 0.0, 0, 0.0])
                    w.writerow([f"BUOY_H{k}", 30.6 + 0.1 * k, -92.0, 0.0, "T2m", 284.0, 0.8, 0.0, 1, 0.0])

            res = da_report.eval_f000_station_fit(nc_p, csv_p)
            self.assertIsNotNone(res)
            assert res is not None
            t2_stats = res["stats"]["T2m"]
            self.assertIn("assim_water", t2_stats)
            self.assertIn("holdout_water", t2_stats)
            self.assertEqual(t2_stats["assim_water"]["n"], 6)
            self.assertEqual(t2_stats["holdout_water"]["n"], 6)
            self.assertAlmostEqual(t2_stats["assim_water"]["bias"], 0.5, places=3)
            self.assertAlmostEqual(t2_stats["holdout_water"]["bias"], 1.0, places=3)

    def test_echo_v535_colab_notebook_structure_and_rules(self) -> None:
        """Validate scripts/echo_v535_colab.ipynb JSON, AST, 0 H100, A100/A6000 auto-detect, GSD Cloud Analysis & 32h/72h-LBC wiring."""
        nb_path = REPO_ROOT / "scripts" / "echo_v535_colab.ipynb"
        self.assertTrue(nb_path.exists(), "scripts/echo_v535_colab.ipynb must exist")
        raw_text = nb_path.read_text(encoding="utf-8")

        # Hard standing rule: ZERO mentions of H100 anywhere!
        self.assertEqual(raw_text.lower().count("h100"), 0, "Forbidden 'H100' string found in echo_v535_colab.ipynb!")
        self.assertIn("NVIDIA RTX Pro A6000", raw_text)
        self.assertIn("A100 80 GB", raw_text)
        self.assertIn("GSD Cloud Analysis", raw_text)

        nb = json.loads(raw_text)
        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 9)

        code_sources: list[str] = []
        for idx, cell in enumerate(cells):
            if cell.get("cell_type") == "code":
                src = "".join(cell.get("source", []))
                code_sources.append(src)
                ast.parse(src, filename=f"echo_v535_colab.ipynb:cell_{idx}")

        all_code = "\n".join(code_sources)
        self.assertIn("FORECAST_HOURS = 18", all_code)
        self.assertIn("set to 32 for extended 32h run", all_code)
        self.assertIn("range(3, _fh + 1, 3)", all_code)
        self.assertIn("ECHO_V535_CFG", all_code)
        self.assertIn("runs_v535", all_code)
        self.assertIn("Kokkos_ARCH_AMPERE80", all_code)
        self.assertIn("Kokkos_ARCH_BLACKWELL120", all_code)
        self.assertIn("v534_lbc_cache", all_code)
        self.assertIn("boost_obs_cache", all_code)
        self.assertIn("v535_binary_coast", all_code)
        self.assertIn("colab_da_report.py", all_code)
        for tname in (
            "test_physics_invariants",
            "test_surface_v5",
            "test_satellite_ops",
            "test_dual_res_envar",
            "test_v5_integration",
        ):
            self.assertIn(tname, all_code)
        self.assertIn("ECHO_CHECK_NAN", all_code)
        self.assertIn("export_echo_mp4s.py", all_code)
        self.assertIn("t2m,td2m,refl,uh,ir13,ir13_sim", all_code)
        self.assertIn("--drive-dir", all_code)

        # Verify dynamic lead-list formula works identically for default 18h and extended 32h
        def _derive_leads(fh: int) -> list[int]:
            _fh = max(1, int(fh))
            leads = [h for h in range(3, _fh + 1, 3)]
            if not leads or leads[-1] != _fh:
                leads.append(_fh)
            return leads

        self.assertEqual(_derive_leads(18), [3, 6, 9, 12, 15, 18])
        self.assertEqual(_derive_leads(32), [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 32])


if __name__ == "__main__":
    unittest.main(verbosity=2)
