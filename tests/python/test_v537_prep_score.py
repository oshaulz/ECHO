#!/usr/bin/env python3
"""Unit tests for ECHO v5.3.7 bridged-marine SST gating, PHYS-S7b/S7c soil & urban fixes,
compact LBC `nr <= n_rim` cache compatibility, unified `repair_v537_cached_init`, 30-spec GRIB2,
viz banners, `echo_v537_colab.ipynb`, and `$`-free `README.md` / `CITATION.cff` / `.zenodo.json`.
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "prep"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import echo_prep  # noqa: E402
import export_grib2 as grib  # noqa: E402
import fetch_drivers  # noqa: E402
import fetch_surface_analysis  # noqa: E402
from grid import GridPreset  # noqa: E402
import static_geo  # noqa: E402
import colab_v53_prep_boost as prep_boost  # noqa: E402
import colab_v53_score_vs_hrrr as score_mod  # noqa: E402
import colab_da_report as da_report  # noqa: E402
import export_echo_mp4s as mp4_mod  # noqa: E402


class _FakeNCVar:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr).copy()

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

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


class TestV537PrepGribAndColab(unittest.TestCase):
    def test_bridged_marine_water_mask_estuaries_vs_inland_lakes_and_ostia_gate(self) -> None:
        """Verify 25/25 named water-body topology (9 tidal estuaries vs 16 inland lakes) & marine-only OSTIA gate."""
        ny, nx = 96, 128  # 2 km grid (192 km x 256 km)
        lat_1d = np.linspace(32.0, 33.8, ny, dtype=np.float32)
        lon_1d = np.linspace(-123.0, -120.4, nx, dtype=np.float32)
        lon2, lat2 = np.meshgrid(lon_1d, lat_1d)

        lm = np.ones((ny, nx), dtype=np.float32)
        h_topo = np.full((ny, nx), 260.0, dtype=np.float32)

        # Open ocean along west, south, and east boundaries (h_topo = 0 m)
        lm[:, :3] = 0.0; h_topo[:, :3] = 0.0
        lm[:3, :] = 0.0; h_topo[:3, :] = 0.0
        lm[:, -3:] = 0.0; h_topo[:, -3:] = 0.0

        # 9 Sea-level Tidal Bays / Estuaries (1-2 cell <=4 km sea-level inlet or <=15 km coastal lagoon, h_topo <= 15 m)
        estuaries_9 = [
            ("San Francisco + San Pablo + Suisun Bay", (8, 12, 5, 9),   (9, 11, 3, 5), 3.0, 0.0),
            ("Puget Sound",                            (18, 22, 5, 9),  (19, 21, 3, 5), 2.0, 0.0),
            ("Galveston Bay TX",                       (5, 9, 18, 23),  (3, 5, 19, 21), 2.0, 0.0),
            ("Laguna Madre TX",                        (6, 10, 32, 37), None, 0.0, 1.0),  # 6..14 km coastal lagoon
            ("Lake Pontchartrain LA",                  (5, 9, 48, 53),  (3, 5, 49, 51), 1.0, 0.0),
            ("Pamlico + Albemarle Sound NC",           (10, 14, 120, 124), (11, 13, 124, 125), 2.0, 0.0),
            ("Chesapeake Bay MD/VA",                   (22, 26, 120, 124), (23, 25, 124, 125), 0.0, 0.0),
            ("Delaware Bay DE/NJ",                     (34, 38, 120, 124), (35, 37, 124, 125), 0.0, 0.0),
            ("Long Island Sound NY/CT",                (46, 50, 120, 124), (47, 49, 124, 125), 1.0, 0.0),
        ]
        for _, (j0, j1, i0, i1), inlet, h_inlet, h_bay in estuaries_9:
            lm[j0:j1, i0:i1] = 0.0
            h_topo[j0:j1, i0:i1] = h_bay
            if inlet is not None:
                ij0, ij1, ii0, ii1 = inlet
                h_topo[ij0:ij1, ii0:ii1] = h_inlet

        # 16 Continental Inland Lakes (MUST ALL BE 0% MARINE!)
        inland_lakes_16 = [
            ("Salton Sea CA (-72m desert basin)",       (24, 28, 22, 26), -72.0),
            ("Lake Mead NV/AZ",                         (24, 28, 34, 38), 329.0),
            ("Lake Mohave NV/AZ",                       (24, 28, 46, 50), 197.0),
            ("Lake Havasu AZ/CA",                       (24, 28, 58, 62), 137.0),
            ("Lake Tahoe CA/NV",                        (38, 42, 22, 26), 1897.0),
            ("Pyramid Lake NV",                         (38, 42, 34, 38), 1157.0),
            ("Lake Powell UT/AZ",                       (38, 42, 46, 50), 1100.0),
            ("Great Salt Lake UT",                      (38, 42, 58, 62), 1277.0),
            ("Yellowstone Lake WY",                     (52, 56, 22, 26), 2357.0),
            ("Lake Okeechobee FL (4m, 73km inland)",    (52, 56, 46, 50), 4.0),
            ("Lake Champlain VT/NY (30m)",              (52, 56, 70, 74), 30.0),
            ("Lake Texoma OK/TX",                       (66, 70, 34, 38), 188.0),
            ("Toledo Bend TX/LA",                       (66, 70, 58, 62), 52.0),
            ("Lake Superior [GLSEA] (border 183m)",     (92, 96, 30, 38), 183.0),
            ("Lake Ontario [GLSEA] (75m)",              (80, 84, 70, 76), 75.0),
            ("Lake Winnipeg MB (217m)",                 (80, 84, 90, 96), 217.0),
        ]
        for _, (j0, j1, i0, i1), h_lk in inland_lakes_16:
            lm[j0:j1, i0:i1] = 0.0
            h_topo[j0:j1, i0:i1] = h_lk

        self.assertEqual(len(estuaries_9) + len(inland_lakes_16), 25)
        marine = static_geo.build_marine_water_mask(lm, h_topo, dx_km=2.0, max_coastal_dist_km=15.0)

        for name, (j0, j1, i0, i1), *_ in estuaries_9:
            self.assertTrue(np.all(marine[j0:j1, i0:i1]), f"Tidal estuary {name} must be 100% marine!")
        for name, (j0, j1, i0, i1), _ in inland_lakes_16:
            self.assertFalse(np.any(marine[j0:j1, i0:i1]), f"Inland lake {name} must be 0% marine!")

        # Verify stamp_glsea_ostia_water stamps 295 K MUR/OSTIA ONLY on marine pixels, leaving all 16 inland lakes at 276 K!
        fields = {
            "land_mask": lm.copy(),
            "h_topo": h_topo.copy(),
            "sst": np.where(lm < 0.5, 276.0, 270.0).astype(np.float32),
            "t_skin": np.where(lm < 0.5, 276.0, 270.0).astype(np.float32),
            "t_lake_ml": np.where(lm < 0.5, 276.0, 0.0).astype(np.float32),
            "ice_frac": np.zeros((ny, nx), dtype=np.float32),
            "h_ice": np.zeros((ny, nx), dtype=np.float32),
            "t2m": np.full((ny, nx), 275.0, dtype=np.float32),
        }
        ostia_data = {
            "lat": lat_1d.astype(np.float64),
            "lon": lon_1d.astype(np.float64),
            "sst": np.full((ny, nx), 295.0, dtype=np.float32),
            "ice_frac": np.zeros((ny, nx), dtype=np.float32),
            "h_ice": None,
            "source": "OSTIA_MUR_TEST",
        }
        res = fetch_surface_analysis.stamp_glsea_ostia_water(
            fields, lat2, lon2, lm, ostia_data=ostia_data, dx_km=2.0
        )
        self.assertEqual(res["ostia_cells"], int(np.sum(marine)))
        np.testing.assert_allclose(fields["sst"][marine], 295.0, atol=1e-4)
        inland = (lm < 0.5) & (~marine)
        np.testing.assert_array_equal(fields["sst"][inland], np.full(int(np.sum(inland)), 276.0, dtype=np.float32))
        np.testing.assert_array_equal(fields["t_skin"][lm >= 0.5], np.full(int(np.sum(lm >= 0.5)), 270.0, dtype=np.float32))

    def test_phys_s7b_isba_to_usda_porosity_calibration_and_zero_ulp_guards(self) -> None:
        """Verify PHYS-S7b (v5.4.2 #338 single-count w_blend=0.70, so_sum aridity * ISBA wetness gated) translates humid ISBA q_soil while staying 0-ULP on arid deserts, water & SMAP."""
        ny, nx = 4, 4
        lm = np.ones((ny, nx), dtype=np.float32)
        lm[0, :] = 0.0  # Row 0: water
        soil_type = np.full((ny, nx), 4.0, dtype=np.float32)  # USDA Silt loam (wilt=0.10, fc=0.36, sat=0.485)
        soil_sum = np.array([
            [1.00, 1.00, 1.00, 1.00],  # Row 0: water
            [0.10, 0.25, 0.30, 0.30],  # Row 1: arid desert/shrub (so_sum <= 0.30) -> 0-ULP!
            [0.55, 0.55, 0.55, 0.55],  # Row 2: humid Midwest/SE silt-loam (col 0 moist ISBA=0.20, col 1 rain-wet=0.40, col 2 SMAP=True, col 3 dry q=0.11)
            [0.38, 0.38, 0.38, 0.38],  # Row 3: transitional (q=0.16 -> w_wet=0.5, so_sum=0.38 -> w_arid=0.5)
        ], dtype=np.float32)
        q_raw = np.full((4, ny, nx), 0.20, dtype=np.float32)
        q_raw[:, 1, :] = 0.18  # Arid so_sum <= 0.30 -> w_arid = 0 -> 0-ULP!
        q_raw[:, 2, 1] = 0.40  # Rain-wet > q_usda -> max(q_raw, ...) preserves 0.40!
        q_raw[:, 2, 3] = 0.11  # Dry ISBA (<= 0.12 -> w_wet = 0 -> 0-ULP!)
        q_raw[:, 3, :] = 0.16  # Transitional wetness -> w_wet = 0.5, w_arid = 0.5 -> w_sub = 0.25
        smap_mask = np.zeros((ny, nx), dtype=bool)
        smap_mask[2, 2] = True  # Valid SMAP L4 -> 0-ULP bypassed!

        q_cal = fetch_drivers.calibrate_driver_isba_to_usda_soil_moisture(
            q_raw, lm, soil_type=soil_type, soil_sum=soil_sum, smap_valid_mask=smap_mask
        )

        # 0-ULP bit-exact identity on water, arid (so_sum <= 0.30), dry (q <= 0.12), rain-wet (0.40), and SMAP
        np.testing.assert_array_equal(q_cal[:, 0, :], q_raw[:, 0, :])
        np.testing.assert_array_equal(q_cal[:, 1, :], q_raw[:, 1, :])
        np.testing.assert_array_equal(q_cal[:, 2, 1], q_raw[:, 2, 1])
        np.testing.assert_array_equal(q_cal[:, 2, 2], q_raw[:, 2, 2])
        np.testing.assert_array_equal(q_cal[:, 2, 3], q_raw[:, 2, 3])

        # Exact analytical check on Row 2 Col 0 (q=0.20 -> w_wet=1.0, so_sum=0.55 -> w_arid=1.0, w_blend=0.70, s_isba=0.875)
        s_isba = (0.20 - 0.06) / 0.16
        q_usda = 0.10 + s_isba * (0.36 - 0.10)
        q_exp = 0.30 * 0.20 + 0.70 * q_usda
        np.testing.assert_allclose(q_cal[:, 2, 0], q_exp, rtol=1e-6, atol=1e-6)
        self.assertGreater(float(q_cal[0, 3, 0]), 0.16)
        self.assertLess(float(q_cal[0, 3, 0]), float(q_cal[0, 2, 0]))

    def test_phys_s7c_airport_urban_roughness_eliminates_fake_forest_canopy(self) -> None:
        """Verify PHYS-S7c preserves z0_land >= 0.85 m building drag on grassland airports with forest_frac == 0."""
        ny, nx = 12, 12
        lat, lon = np.meshgrid(
            np.linspace(38.0, 39.0, ny, dtype=np.float32),
            np.linspace(-97.0, -96.0, nx, dtype=np.float32),
            indexing="ij",
        )
        lm = np.ones((ny, nx), dtype=np.float32)
        h_topo = np.full((ny, nx), 300.0, dtype=np.float32)
        # Bright grassland/cropland albedo (0.26 -> f_canopy = 0.0, natural z0_veg = 0.14 m -> forest_raw = 0.0)
        alb_grass = np.full((ny, nx), 0.26, dtype=np.float32)
        urban_mask = np.zeros((ny, nx), dtype=np.float32)
        urban_mask[4:8, 4:8] = 1.0  # ASOS airport / urban core surrounded by grassland

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(static_geo, "_load_or_build_na_landcover", return_value=None):
                out_grass = static_geo.classify_na_biome_surface_params(
                    lat, lon, lm, h_topo, urban_mask=urban_mask, driver_albedo=alb_grass, cache_dir=td
                )
                # Wooded suburb (dark forest albedo 0.12 -> forest_raw = 1.0)
                alb_forest = np.full((ny, nx), 0.12, dtype=np.float32)
                out_wooded = static_geo.classify_na_biome_surface_params(
                    lat, lon, lm, h_topo, urban_mask=urban_mask, driver_albedo=alb_forest, cache_dir=td
                )

        # Grassland airport keeps >= 0.85 m aerodynamic building drag with ZERO fake forest canopy!
        self.assertGreaterEqual(float(np.min(out_grass["z0_land"][5:7, 5:7])), 0.85)
        np.testing.assert_allclose(out_grass["forest_frac"], 0.0, atol=1e-6)

        # Wooded suburb obeys forest_frac <= (1 - urban_frac)^2 wherever urban_frac >= 0.15, and 1.0 in rural forest
        uf_w = out_wooded["urban_frac"]
        ff_w = out_wooded["forest_frac"]
        urb_m = uf_w >= 0.15
        self.assertTrue(np.any(urb_m))
        self.assertTrue(np.all(ff_w[urb_m] <= (1.0 - uf_w[urb_m]) ** 2 + 1.0e-5))
        np.testing.assert_allclose(ff_w[uf_w == 0.0], 1.0, atol=1e-6)

    def test_compact_lbc_rim_width_24_default_and_cached_nrim4_compatibility(self) -> None:
        """Verify echo_prep --rim-width defaults to 24 and seamlessly reuses/conforms cached n_rim=4 LBC slices."""
        # Check CLI parser default --rim-width == 24
        prep_src = (REPO_ROOT / "prep" / "echo_prep.py").read_text(encoding="utf-8")
        self.assertIn('"--rim-width", type=int, default=24', prep_src)

        preset = GridPreset("mini_test", nx=40, ny=32, nz=6, dx=2000.0, dy=2000.0, z_top=16000.0, dz_stretch=1.0, ref_lat=38.0, ref_lon=-97.0, truelat1=35.0, truelat2=41.0)
        z, y, x = np.meshgrid(
            np.arange(preset.nz, dtype=np.float32),
            np.linspace(0.0, 1.0, preset.ny, dtype=np.float32),
            np.linspace(0.0, 1.0, preset.nx, dtype=np.float32),
            indexing="ij",
        )
        # Linear 3D field -> synoptic bilinear prolongation is mathematically exact!
        u3 = (10.0 + 4.0 * x - 3.0 * y + 0.5 * z).astype(np.float32)
        sl_full = {"u": u3, "v": -0.5 * u3, "theta": 300.0 + u3, "qv": np.full_like(u3, 0.008), "pi_p": np.zeros_like(u3)}
        pk_nr4 = fetch_drivers.extract_compact_lbc_slice(sl_full, n_rim=4, stride_syn=8)
        self.assertEqual(int(pk_nr4["n_rim"]), 4)

        # Conform cached n_rim=4 slice -> target n_rim=24
        pk_nr24 = echo_prep._conform_compact_lbc_slice_rim(pk_nr4, 24, preset.ny, preset.nx)
        self.assertEqual(int(pk_nr24["n_rim"]), 24)
        self.assertEqual(pk_nr24["u_west"].shape, (preset.nz, preset.ny, 24))
        self.assertEqual(pk_nr24["u_east"].shape, (preset.nz, preset.ny, 24))
        self.assertEqual(pk_nr24["u_south"].shape, (preset.nz, 24, preset.nx))
        self.assertEqual(pk_nr24["u_north"].shape, (preset.nz, 24, preset.nx))

        # Outer 4 full-res cells preserved 0-ULP bit-for-bit, inner 4..23 prolongated smoothly from syn!
        np.testing.assert_array_equal(pk_nr24["u_west"][:, :, :4], pk_nr4["u_west"])
        np.testing.assert_array_equal(pk_nr24["u_east"][:, :, -4:], pk_nr4["u_east"])
        np.testing.assert_array_equal(pk_nr24["u_south"][:, :4, :], pk_nr4["u_south"])
        np.testing.assert_array_equal(pk_nr24["u_north"][:, -4:, :], pk_nr4["u_north"])
        np.testing.assert_allclose(pk_nr24["u_west"], u3[:, :, :24], atol=1.0e-4)
        np.testing.assert_allclose(pk_nr24["u_east"], u3[:, :, -24:], atol=1.0e-4)

        # Test _load_compatible_existing_lbc_slices loading cached n_rim=4 file when requested n_rim=24
        with tempfile.TemporaryDirectory() as td:
            lbc_p = Path(td) / "echo_lbc.nc"
            lbc_p.write_bytes(b"0" * 2048)  # >= 1024-byte size guard
            vvars: dict[str, _FakeNCVar] = {"time_s": _FakeNCVar(np.array([0.0, 10800.0], dtype=np.float64))}
            for vn in ("u", "v", "theta", "qv", "pi_p"):
                vvars[f"{vn}_syn"] = _FakeNCVar(np.stack([pk_nr4[f"{vn}_syn"], pk_nr4[f"{vn}_syn"]], axis=0))
                for side in ("west", "east", "south", "north"):
                    vvars[f"{vn}_{side}"] = _FakeNCVar(np.stack([pk_nr4[f"{vn}_{side}"], pk_nr4[f"{vn}_{side}"]], axis=0))
            _FakeNCDataset.store[str(lbc_p)] = {
                "attrs": {"format": "ECHO_COMPACT_LBC_V1", "source_model": "GDPS_15km", "n_rim": 4},
                "variables": vvars,
            }
            with mock.patch.object(echo_prep, "Dataset", _FakeNCDataset):
                reused = echo_prep._load_compatible_existing_lbc_slices(
                    lbc_p, preset, compact_lbc=True, n_rim=24, stride_syn=8, expected_src_prefix="GDPS"
                )
            self.assertEqual(sorted(reused.keys()), [0, 10800])
            self.assertEqual(int(reused[0]["n_rim"]), 24)
            self.assertEqual(reused[0]["u_west"].shape, (preset.nz, preset.ny, 24))
            np.testing.assert_array_equal(reused[0]["u_west"][:, :, :4], pk_nr4["u_west"])

    def test_repair_v537_cached_init_unified_idempotent_and_zero_ulp_isolation(self) -> None:
        """Verify repair_v537_cached_init repairs warm inland lakes, ISBA q_soil, & urban forest_frac idempotently."""
        ny, nx = 24, 30
        lat_1d = np.linspace(38.0, 44.0, ny, dtype=np.float32)
        lon_1d = np.linspace(-124.0, -82.0, nx, dtype=np.float32)
        lon2, lat2 = np.meshgrid(lon_1d, lat_1d)

        lm = np.ones((ny, nx), dtype=np.float32)
        h_topo = np.full((ny, nx), 350.0, dtype=np.float32)
        lake_depth = np.zeros((ny, nx), dtype=np.float32)

        # 1) Pacific Ocean on west border (cols 0..2, h_topo = 0 m, warm 291 K) -> MUST stay 0-ULP untouched!
        lm[:, :3] = 0.0
        h_topo[:, :3] = 0.0

        # 2) Great Lakes GLSEA water (rows 16..20, cols 24..28, lat ~42.5N, lon ~-85W, h_topo = 176 m, 281.5 K) -> 0-ULP untouched!
        lm[16:20, 24:28] = 0.0
        h_topo[16:20, 24:28] = 176.0
        lake_depth[16:20, 24:28] = 85.0

        # 3) Lake Tahoe / Great Basin warm-bug inland lake (rows 6..10, cols 10..14, h_topo = 1897 m, MUR bug 292.2 K + 1 cell cliff 275.5 K)
        lm[6:10, 10:14] = 0.0
        h_topo[6:10, 10:14] = 1897.0
        lake_depth[6:10, 10:14] = 120.0

        t2m = np.full((ny, nx), 273.5, dtype=np.float32)
        t_soil = np.full((4, ny, nx), 275.0, dtype=np.float32)
        sst = np.full((ny, nx), 275.0, dtype=np.float32)
        sst[:, :3] = 291.0
        sst[16:20, 24:28] = 281.5
        sst[6:10, 10:14] = 292.2  # +19.05 C tropical MUR bug!
        sst[6, 10] = 275.5        # Intra-lake missed MUR stride arm
        t_skin = sst.copy()
        t_lake_ml = np.where(lm < 0.5, sst, 0.0).astype(np.float32)
        ice_frac = np.zeros((ny, nx), dtype=np.float32)
        h_ice = np.zeros((ny, nx), dtype=np.float32)

        # Soil & urban test fields (v5.4.0: arid q_soil=0.07 <= 0.08 stays 0-ULP; moist block calibrated with w_blend=0.35)
        soil_avail = np.full((ny, nx), 0.20, dtype=np.float32)
        soil_avail[12:16, 16:20] = 0.45
        soil_type = np.full((ny, nx), 4.0, dtype=np.float32)
        q_soil = np.full((4, ny, nx), 0.07, dtype=np.float32)
        q_soil[:, 12:16, 16:20] = 0.18

        urban_frac = np.zeros((ny, nx), dtype=np.float32)
        urban_frac[2:5, 16:19] = 0.50
        forest_frac = np.full((ny, nx), 0.60, dtype=np.float32)
        forest_frac[lm < 0.5] = 0.0

        vkey = "/virtual/echo_init_v536_cached.nc"
        _FakeNCDataset.store[vkey] = {
            "attrs": {"dx": 2000.0, "dy": 2000.0, "v535_binary_coast": 1, "v536_snow_init": 1},
            "variables": {
                "lat": _FakeNCVar(lat2),
                "lon": _FakeNCVar(lon2),
                "land_mask": _FakeNCVar(lm),
                "h_topo": _FakeNCVar(h_topo),
                "lake_depth": _FakeNCVar(lake_depth),
                "t2m": _FakeNCVar(t2m),
                "t_soil": _FakeNCVar(t_soil),
                "sst": _FakeNCVar(sst),
                "t_skin": _FakeNCVar(t_skin),
                "t_lake_ml": _FakeNCVar(t_lake_ml),
                "ice_frac": _FakeNCVar(ice_frac),
                "h_ice": _FakeNCVar(h_ice),
                "soil_avail": _FakeNCVar(soil_avail),
                "soil_type": _FakeNCVar(soil_type),
                "q_soil": _FakeNCVar(q_soil),
                "urban_frac": _FakeNCVar(urban_frac),
                "forest_frac": _FakeNCVar(forest_frac),
            },
        }

        rep1 = prep_boost.repair_v537_cached_init(Path(vkey), dataset_cls=_FakeNCDataset)
        self.assertFalse(rep1["already_repaired"])
        self.assertEqual(rep1["inland_lake_repaired_cells"], 15)  # 15 warm MUR cells healed to match equilibrium!
        self.assertEqual(rep1["qsoil_calibrated_cells"], 16)      # 4x4 humid block calibrated
        self.assertEqual(rep1["urban_forest_clamped_cells"], 9)   # 3x3 urban block clamped <= (1 - 0.5)^2 = 0.25
        self.assertEqual(int(_FakeNCDataset.store[vkey]["attrs"]["v537_init_repaired"]), 1)

        vs = _FakeNCDataset.store[vkey]["variables"]
        # Ocean & Great Lakes GLSEA preserved 0-ULP bit-for-bit!
        np.testing.assert_array_equal(vs["sst"][:, :3], sst[:, :3])
        np.testing.assert_array_equal(vs["sst"][16:20, 24:28], sst[16:20, 24:28])
        # Warm alpine lake cooled from 292.2 K (+19.05 C) down to ~278.65 K (+5.5 C) with <1.5 K intra-lake spread!
        healed_lake = vs["sst"][6:10, 10:14]
        self.assertTrue(np.all((healed_lake >= 275.0) & (healed_lake <= 280.5)))
        np.testing.assert_allclose(vs["t_skin"][6:10, 10:14], healed_lake, atol=1e-5)

        # Arid q_soil (0.07 <= 0.08) preserved 0-ULP; moist block lifted > 0.215 (w_blend=0.35)
        np.testing.assert_array_equal(vs["q_soil"][:, 2:5, 5:9], q_soil[:, 2:5, 5:9])
        self.assertTrue(np.all(vs["q_soil"][:, 12:16, 16:20] > 0.215))

        # Urban forest clamped to 0.25; rural forest preserved 0-ULP at 0.60
        np.testing.assert_allclose(vs["forest_frac"][2:5, 16:19], 0.25, atol=1e-6)
        np.testing.assert_array_equal(vs["forest_frac"][12:15, 5:8], forest_frac[12:15, 5:8])

        # Second call is O(1) idempotent fast skip
        snap_sst = vs["sst"][:].copy()
        rep2 = prep_boost.repair_v537_cached_init(Path(vkey), dataset_cls=_FakeNCDataset)
        self.assertTrue(rep2["already_repaired"])
        np.testing.assert_array_equal(vs["sst"][:], snap_sst)

    def test_echo_v537_colab_notebook_viz_banners_and_zenodo_readme_invariants(self) -> None:
        """Verify scripts/echo_v537_colab.ipynb, 30-spec GRIB2, SPC outlines on refl/uh only, & 0-'$' README v5.3.7 sync."""
        self.assertEqual(len(grib.HRRR_UPP_SPECS), 30)

        nb_path = REPO_ROOT / "scripts" / "echo_v537_colab.ipynb"
        self.assertTrue(nb_path.exists(), "scripts/echo_v537_colab.ipynb must exist")
        raw_text = nb_path.read_text(encoding="utf-8")

        # Hard standing rule: ZERO mentions of forbidden 'h100' string anywhere!
        self.assertEqual(raw_text.lower().count("h100"), 0, "Forbidden GPU string found in echo_v537_colab.ipynb!")
        self.assertIn("NVIDIA RTX Pro A6000", raw_text)
        self.assertIn("A100 80 GB", raw_text)
        self.assertIn("GSD Cloud Analysis", raw_text)

        nb = json.loads(raw_text)
        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 10)

        code_sources: list[str] = []
        for idx, cell in enumerate(cells):
            if cell.get("cell_type") == "code":
                src = "".join(cell.get("source", []))
                code_sources.append(src)
                ast.parse(src, filename=f"echo_v537_colab.ipynb:cell_{idx}")
                self.assertNotIn("ECHO_V536_CFG", src)
                self.assertNotIn("echo_v536_forecast.nc", src)
                self.assertNotIn("runs_v536", src)

        all_code = "\n".join(code_sources)
        for req in (
            "FORECAST_HOURS = 18",
            "set to 32 for extended 32h run",
            "ECHO_V537_CFG",
            "echo_v537_runs",
            "runs_v537",
            "echo_v537_forecast.nc",
            "v535_lbc_cache",
            "boost_obs_cache",
            "archives",
            "v537_init_repaired",
            "export_grib2.py",
            "--stride",
            'stage / "grib2_diag"',
            'stage / "grib2_idx"',
        ):
            self.assertIn(req, all_code, f"Missing {req!r} in echo_v537_colab.ipynb")

        # Verify v5.3.5 and v5.3.6 notebooks remain untouched on disk
        self.assertTrue((REPO_ROOT / "scripts" / "echo_v535_colab.ipynb").exists())
        self.assertTrue((REPO_ROOT / "scripts" / "echo_v536_colab.ipynb").exists())

        # Verify default banners in score, DA report, and MP4 exporter (SPC outlines strictly refl/uh only!)
        self.assertRegex(da_report._infer_version_label(Path("/tmp/custom_run")), r"^v5\.[34]\.\d+$")
        self.assertEqual(da_report._infer_version_label(Path("/tmp/v537_hrrr_hrdps_2km")), "v5.3.7")
        score_src = (REPO_ROOT / "scripts" / "colab_v53_score_vs_hrrr.py").read_text(encoding="utf-8")
        self.assertRegex(score_src, r'version_label: str = "v5\.[34]\.\d+"')
        mp4_src = (REPO_ROOT / "scripts" / "export_echo_mp4s.py").read_text(encoding="utf-8")
        self.assertIn("DEFAULT_VERSION_LABEL", mp4_src)
        self.assertIn("show_spc=False", mp4_src)
        self.assertIn("_draw_spc_legend(axes[0], spc_features)", mp4_src)

        # Verify README.md (0 '$' signs!), CITATION.cff, and .zenodo.json synced to active v5.x release
        readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(readme_txt.count("$"), 0, "README.md must contain 0 '$' signs!")
        self.assertRegex(readme_txt, r"scripts/echo_v5[34]\d_colab\.ipynb")
        self.assertRegex(readme_txt, r"version = \{5\.[34]\.\d+\}")

        cff_txt = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertRegex(cff_txt, r'version: "5\.[34]\.\d+"')

        zenodo = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
        self.assertRegex(str(zenodo.get("version", "")), r"^5\.[34]\.\d+$")


if __name__ == "__main__":
    unittest.main(verbosity=2)
