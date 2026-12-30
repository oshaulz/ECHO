#!/usr/bin/env python3
"""Unit tests for ECHO v5.3.6 IMS snow-margin guard, Drive echo_init.nc repair, dashboards/MP4 polish & Colab notebook."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "prep"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fetch_surface_analysis  # noqa: E402
import colab_v53_prep_boost as prep_boost  # noqa: E402
import colab_v53_score_vs_hrrr as score_mod  # noqa: E402
import colab_da_report as da_report  # noqa: E402
import export_echo_mp4s as mp4_mod  # noqa: E402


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


class TestV536PrepVizAndColab(unittest.TestCase):
    def test_stamp_ims_snodas_snow_protects_snodas_and_warm_margins(self) -> None:
        """Binary IMS code==4 must NEVER overwrite valid 0..9.9 kg/m^2 SNODAS or warm (>273.65 K) cells to 10 kg/m^2."""
        ny, nx = 4, 5
        lat_1d = np.array([36.0, 38.0, 44.0, 50.0], dtype=np.float32)  # Row 3 (50 N) is outside SNODAS bbox
        lon_1d = np.linspace(-100.0, -96.0, nx, dtype=np.float32)
        lon2, lat2 = np.meshgrid(lon_1d, lat_1d)
        land_mask = np.ones((ny, nx), dtype=np.float32)
        land_mask[:, 4] = 0.0  # Col 4 is water

        # SNODAS covers lat [35.5, 45.0] (rows 0..2), leaving row 3 (50 N) outside SNODAS (~snodas_valid):
        #   Row 0 (36 N): SNODAS SWE = 0.0 (melted afternoon snow), IMS = 4 -> MUST stay 0.0!
        #   Row 1 (38 N): SNODAS SWE = 0.6 (trace <1 kg/m^2), depth = 0.003, IMS = 4 -> MUST stay ~0.6 (not 10.0)!
        #   Row 2 (44 N): SNODAS SWE = 35.0 (deep snowpack), depth = 0.14, IMS = 4 -> stays ~35.0
        #   Row 3 (50 N, outside SNODAS):
        #       Cols 0..1: warm marginal t2m = 274.5 K (> 273.65 K), IMS = 4 -> skipped (stays 0.0, warm t_skin preserved!)
        #       Cols 2..3: sub-freezing t2m = 269.5 K, t_skin = 270.0 K, IMS = 4 -> conservative 3.5 kg/m^2 (not 10.0!)
        sn_lat = np.array([45.0, 44.0, 38.0, 36.0, 35.5], dtype=np.float64)
        sn_lon = np.linspace(-101.0, -95.0, 7, dtype=np.float64)
        sn_swe = np.array([
            [35.0] * 7,
            [35.0] * 7,
            [0.6] * 7,
            [0.0] * 7,
            [0.0] * 7,
        ], dtype=np.float32)
        sn_dep = (sn_swe / 250.0).astype(np.float32)
        snodas_data = {"lat": sn_lat, "lon": sn_lon, "snow_swe": sn_swe, "snow_depth": sn_dep, "source": "SNODAS_TEST"}

        ims_lat = np.linspace(35.0, 51.0, 17, dtype=np.float64)
        ims_lon = np.linspace(-101.0, -95.0, 13, dtype=np.float64)
        ims_data = {
            "lat": ims_lat,
            "lon": ims_lon,
            "ims_code": np.full((17, 13), 4.0, dtype=np.float32),  # Binary IMS says snow everywhere!
            "source": "IMS_TEST",
        }

        t2m = np.full((ny, nx), 271.0, dtype=np.float32)
        t_skin = np.full((ny, nx), 271.5, dtype=np.float32)
        t2m[0, :] = 276.0
        t_skin[0, :] = 277.0
        t2m[3, :2] = 274.5   # Warm marginal outside SNODAS
        t_skin[3, :2] = 275.0
        t2m[3, 2:4] = 269.5  # Cold sub-freezing outside SNODAS
        t_skin[3, 2:4] = 270.0
        t_skin[:, 4] = 281.0  # Water

        fields = {
            "land_mask": land_mask.copy(),
            "snow_swe": np.zeros((ny, nx), dtype=np.float32),
            "t2m": t2m.copy(),
            "t_skin": t_skin.copy(),
            "t_soil": np.full((4, ny, nx), 273.5, dtype=np.float32),
        }
        info = fetch_surface_analysis.stamp_ims_snodas_snow(
            fields, lat2, lon2, land_mask, ims_data=ims_data, snodas_data=snodas_data,
        )

        # Row 0: SNODAS 0.0 protected against IMS code==4 -> 0.0 SWE & warm t_skin untouched
        np.testing.assert_allclose(fields["snow_swe"][0, :4], 0.0, atol=1e-5)
        np.testing.assert_allclose(fields["snow_cover"][0, :4], 0.0, atol=1e-5)
        np.testing.assert_allclose(fields["t_skin"][0, :4], 277.0, atol=1e-5)

        # Row 1: SNODAS 0.6 (< 1.0 kg/m^2) protected against IMS 10.0 inflation!
        self.assertTrue(np.all(fields["snow_swe"][1, :4] < 1.0))
        np.testing.assert_allclose(fields["snow_swe"][1, :4], 0.6, atol=0.05)

        # Row 2: Deep SNODAS 35.0 preserved + t_skin <= 273.15 K
        np.testing.assert_allclose(fields["snow_swe"][2, :4], 35.0, atol=0.5)
        self.assertTrue(np.all(fields["t_skin"][2, :4] <= 273.1501))

        # Row 3 Cols 0..1 (~snodas_valid, warm t2m=274.5 > 273.65): skipped!
        self.assertEqual(info["ims_warm_skipped_cells"], 2)
        np.testing.assert_allclose(fields["snow_swe"][3, :2], 0.0, atol=1e-5)
        np.testing.assert_allclose(fields["t_skin"][3, :2], 275.0, atol=1e-5)

        # Row 3 Cols 2..3 (~snodas_valid, cold t2m=269.5): v5.4.3 (#367) tightened 1.5 kg/m^2 & F3 cover=1.5/40.0
        self.assertEqual(info["ims_added_cells"], 2)
        np.testing.assert_allclose(fields["snow_swe"][3, 2:4], 1.5, atol=1e-5)
        np.testing.assert_allclose(fields["snow_depth"][3, 2:4], 1.5 / 250.0, atol=1e-5)
        np.testing.assert_allclose(fields["snow_cover"][3, 2:4], 1.5 / 40.0, atol=1e-5)

        # Col 4 (water): 0-ULP untouched
        np.testing.assert_array_equal(fields["t_skin"][:, 4], t_skin[:, 4])
        np.testing.assert_array_equal(fields["snow_swe"][:, 4], np.zeros(ny, dtype=np.float32))

    def test_repair_v536_ims_snow_margin_idempotent_and_zero_ulp_preservation(self) -> None:
        """repair_v536_ims_snow_margin repairs cached Drive echo_init.nc in-place and skips 0-ULP on re-run."""
        ny, nx = 4, 4
        lat_1d = np.array([36.0, 39.0, 46.0, 51.0], dtype=np.float32)
        lon_1d = np.linspace(-99.0, -96.0, nx, dtype=np.float32)
        lon2, lat2 = np.meshgrid(lon_1d, lat_1d)
        lm = np.ones((ny, nx), dtype=np.float32)
        lm[:, 3] = 0.0  # Col 3 is water

        # Simulate pre-v5.3.6 cached Drive echo_init.nc:
        #   Row 0 (36 N, inside SNODAS=0.0): clobbered by old IMS to (10.0, 0.04, 1.0) with t2m=276 K, t_skin clamped to 273.15 K
        #   Row 1 (39 N, genuine deep snowpack): (55.0, 0.22, 1.0) -> MUST stay 0-ULP untouched!
        #   Row 2 (46 N, outside SNODAS, warm t2m=275.0 K): old IMS (10.0, 0.04, 1.0) -> cleared to 0.0 & warm t_skin restored!
        #   Row 3 (51 N, outside SNODAS, cold t2m=268.0 K): old IMS (10.0, 0.04, 1.0) -> trimmed to 3.5 kg/m^2 & cover=0.14!
        swe = np.array([
            [10.0, 10.0, 0.0, 0.0],
            [55.0, 55.0, 55.0, 0.0],
            [10.0, 10.0, 10.0, 0.0],
            [10.0, 10.0, 10.0, 0.0],
        ], dtype=np.float32)
        dep = (swe / 250.0).astype(np.float32)
        cov = np.where(swe > 0.0, 1.0, 0.0).astype(np.float32)
        t2m = np.array([
            [276.0, 275.5, 278.0, 281.0],
            [266.0, 266.0, 266.0, 280.0],
            [275.0, 274.8, 274.2, 279.0],
            [268.0, 269.0, 270.0, 277.0],
        ], dtype=np.float32)
        t_skin = np.where((lm >= 0.5) & (swe > 0.0), np.minimum(273.15, t2m), t2m).astype(np.float32)
        tsn0 = np.where(swe > 0.0, np.minimum(273.15, t2m), 0.0).astype(np.float32)
        tsn1 = np.where(swe > 0.0, np.minimum(273.15, 0.5 * (tsn0 + 273.15)), 0.0).astype(np.float32)
        t_soil = np.full((4, ny, nx), 275.5, dtype=np.float32)
        t_soil[:, 1, :3] = 272.5  # Cold sub-snow soil under row 1 deep snow
        t_soil[:, 3, :3] = 271.0  # Cold soil under row 3
        t_soil[0] = np.where((lm >= 0.5) & (swe > 0.0), np.minimum(t_soil[0], 273.15), t_soil[0]).astype(np.float32)

        snodas_sub = {
            "lat": np.array([41.0, 39.0, 36.0, 35.0], dtype=np.float64),
            "lon": np.linspace(-100.0, -95.0, 6, dtype=np.float64),
            "snow_swe": np.array([[55.0] * 6, [55.0] * 6, [0.0] * 6, [0.0] * 6], dtype=np.float32),
            "snow_depth": np.array([[0.22] * 6, [0.22] * 6, [0.0] * 6, [0.0] * 6], dtype=np.float32),
        }

        vkey = "/virtual/echo_init_v535_cached.nc"
        _FakeNCDataset.store[vkey] = {
            "attrs": {"v532_snow_init": 1, "v535_binary_coast": 1},
            "variables": {
                "lat": _FakeNCVar(lat2),
                "lon": _FakeNCVar(lon2),
                "land_mask": _FakeNCVar(lm),
                "snow_swe": _FakeNCVar(swe),
                "snow_depth": _FakeNCVar(dep),
                "snow_cover": _FakeNCVar(cov),
                "t2m": _FakeNCVar(t2m),
                "t_skin": _FakeNCVar(t_skin),
                "t_snow0": _FakeNCVar(tsn0),
                "t_snow1": _FakeNCVar(tsn1),
                "t_soil": _FakeNCVar(t_soil),
            },
        }

        rep1 = prep_boost.repair_v536_ims_snow_margin(
            Path(vkey),
            snodas_data=snodas_sub,
            dataset_cls=_FakeNCDataset,
        )
        self.assertFalse(rep1["already_repaired"])
        self.assertEqual(rep1["snodas_restored_cells"], 2)  # Row 0 cols 0..1 restored to 0.0 from SNODAS
        self.assertEqual(rep1["warm_cleared_cells"], 3)     # Row 2 cols 0..2 cleared on warm t2m > 273.65 K
        self.assertEqual(rep1["cold_trimmed_cells"], 3)     # Row 3 cols 0..2 trimmed to 3.5 kg/m^2
        self.assertEqual(int(_FakeNCDataset.store[vkey]["attrs"]["v536_snow_init"]), 1)

        vs = _FakeNCDataset.store[vkey]["variables"]
        # Row 0 & Row 2 cleared to 0.0 with warm t_skin (> 274 K) and t_soil[0] restored (> 275 K)
        np.testing.assert_allclose(vs["snow_swe"][0, :2], 0.0, atol=1e-5)
        np.testing.assert_allclose(vs["snow_swe"][2, :3], 0.0, atol=1e-5)
        self.assertTrue(np.all(vs["t_skin"][0, :2] > 275.0))
        self.assertTrue(np.all(vs["t_skin"][2, :3] > 274.5))
        np.testing.assert_allclose(vs["t_soil"][0, 0, :2], 275.5, atol=1e-5)
        np.testing.assert_allclose(vs["t_snow0"][2, :3], 0.0, atol=1e-5)

        # Row 3 cold trimmed to 3.5 kg/m^2 & cover = 0.14
        np.testing.assert_allclose(vs["snow_swe"][3, :3], 3.5, atol=1e-5)
        np.testing.assert_allclose(vs["snow_cover"][3, :3], 0.14, atol=1e-5)

        # Row 1 deep snowpack & Col 3 water preserved 0-ULP bit-for-bit!
        np.testing.assert_array_equal(vs["snow_swe"][1, :], swe[1, :])
        np.testing.assert_array_equal(vs["t_skin"][1, :], t_skin[1, :])
        np.testing.assert_array_equal(vs["t_skin"][:, 3], t_skin[:, 3])

        # Second call is O(1) idempotent fast skip
        snap_swe = vs["snow_swe"][:].copy()
        rep2 = prep_boost.repair_v536_ims_snow_margin(Path(vkey), dataset_cls=_FakeNCDataset)
        self.assertTrue(rep2["already_repaired"])
        np.testing.assert_array_equal(vs["snow_swe"][:], snap_swe)

    def test_dashboards_and_mp4_polish_invariants(self) -> None:
        """Verify Q2m legend fix, DA panel (f) >=1.18x ylim headroom + VarBC log parse, IR13 °C/GOES Min badge & SPC rank order."""
        # 1) Score dashboard source must NOT contain stale 'ECHO v5.3.4 Q2m RMSE'
        score_src = (REPO_ROOT / "scripts" / "colab_v53_score_vs_hrrr.py").read_text(encoding="utf-8")
        self.assertNotIn("v5.3.4 Q2m", score_src)
        self.assertIn("ECHO {version_label} Q2m RMSE", score_src)

        # 2) DA report parses optional per-leg VarBC c0=[...] and enforces >=1.18x ylim headroom on panel (f)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            sample_log = td / "echo_v536_run.log"
            sample_log.write_text(
                "  [Boost Leg 1/4] duration=60.0 min (360 steps), fgat=ON\n"
                "    LH-IAU  : Active (60.0 min, echo_cells=41200, moving_end=ON)\n"
                "    Obs CSV : Loaded 118643 obs (39605 holdout skipped)\n"
                "[DualRes-EnVar-GPU] Assimilated 77587 obs (Psfc=4261, UA=17506, Sfc=19686, IPW=0, ABI=35959, GPSRO=175, MW=0, QC_rej=18346, Huber_dw=313) in 181.20 s | beta=0.35 | outer=2 | RPCG iters=160 (rel_res=1.17e-01) | J: 41661.99 -> 11051.81\n"
                "  VarBC     : Saved ABI bias state (boost-leg, beta0=[-0.42, -0.35, -0.28, -0.55] K) -> /tmp/varbc_final.json\n"
                "[Boost Period] Complete (180.0 min spun up; forecast t0=2026-12-05T03:00:00Z, LBC offset=10800 s)\n"
                "  VarBC     : Saved ABI bias state (post-3DVar, beta0=[9.99, 9.99, 9.99, 9.99] K) -> /tmp/varbc_final.json\n",
                encoding="utf-8",
            )
            legs = da_report.parse_run_log(sample_log)
            self.assertEqual(len(legs), 1)
            self.assertEqual(legs[0]["varbc_beta0"], [-0.42, -0.35, -0.28, -0.55])
            self.assertEqual(legs[0]["lh_iau_min"], 60.0)
            self.assertEqual(legs[0]["lh_iau_cells"], 41200)
            self.assertEqual(legs[0]["lh_iau_moving"], "ON")

            # Check panel (f) ylim headroom >= 1.18 * max_bar
            import matplotlib.pyplot as plt
            captured_ylims: list[tuple[float, float]] = []
            orig_savefig = plt.Figure.savefig

            def _spy_savefig(fig_self, *a, **kw):
                captured_ylims.append(fig_self.axes[-1].get_ylim())
                return orig_savefig(fig_self, *a, **kw)

            plt.Figure.savefig = _spy_savefig  # type: ignore[assignment]
            try:
                f000_mock = {
                    "stats": {
                        "T2m": {"assim": {"rmse": 1.26, "bias": -0.15}, "holdout": {"rmse": 1.38, "bias": -0.21}},
                        "V10m": {"assim": {"rmse": 1.42, "bias": 0.05}, "holdout": {"rmse": 1.65, "bias": 0.01}},
                    },
                    "preview": {"t2c": None, "dbz": None, "land": None},
                }
                da_report.plot_da_dashboard(legs, None, {}, f000_mock, td / "da.png")
                self.assertEqual(len(captured_ylims), 1)
                self.assertGreaterEqual(captured_ylims[0][1], 1.65 * 1.18)
            finally:
                plt.Figure.savefig = orig_savefig  # type: ignore[assignment]

        # 3) MP4 SPC legend row-major ordering (TSTM -> MRGL -> SLGT -> ENH -> MDT -> HIGH) & IR13 °C + GOES Min badge
        unordered_spc = [
            {"label": "ENH", "rank": 5, "color": "#FF9900", "lw": 2.3, "ls": "-"},
            {"label": "TSTM", "rank": 2, "color": "#76C776", "lw": 1.3, "ls": "--"},
            {"label": "SLGT", "rank": 4, "color": "#FFE600", "lw": 2.0, "ls": "-"},
            {"label": "MRGL", "rank": 3, "color": "#009944", "lw": 1.7, "ls": "-"},
        ]
        handles4, ncol4 = mp4_mod._order_spc_legend_handles_row_major(unordered_spc)
        self.assertEqual(ncol4, 4)
        self.assertEqual([h.get_label() for h in handles4], ["SPC TSTM", "SPC MRGL", "SPC SLGT", "SPC ENH"])

        # For 6 categories across 3 columns x 2 rows, row 0 must read [TSTM, MRGL, SLGT] and row 1 [ENH, MDT, HIGH]
        all6 = unordered_spc + [
            {"label": "HIGH", "rank": 7, "color": "#FF00FF", "lw": 2.9, "ls": "-"},
            {"label": "MDT", "rank": 6, "color": "#FF0000", "lw": 2.6, "ls": "-"},
        ]
        handles6, ncol6 = mp4_mod._order_spc_legend_handles_row_major(all6)
        self.assertEqual(ncol6, 3)
        # Matplotlib fills 3 columns of 2 rows each: col0=[0,1], col1=[2,3], col2=[4,5] -> row0=[0,2,4], row1=[1,3,5]
        lbls6 = [h.get_label() for h in handles6]
        self.assertEqual([lbls6[0], lbls6[2], lbls6[4]], ["SPC TSTM", "SPC MRGL", "SPC SLGT"])
        self.assertEqual([lbls6[1], lbls6[3], lbls6[5]], ["SPC ENH", "SPC MDT", "SPC HIGH"])

        # Check rendered IR13 text badges use °C + GOES Min: and ECHO v5.3.6 header
        import matplotlib.pyplot as plt
        seen_texts: list[str] = []
        orig_f2r = mp4_mod._fig_to_rgb

        def _spy_rgb(fig):
            for t in fig.texts:
                seen_texts.append(t.get_text())
            for ax in fig.axes:
                for t in ax.texts:
                    seen_texts.append(t.get_text())
            return orig_f2r(fig)

        mp4_mod._fig_to_rgb = _spy_rgb  # type: ignore[assignment]
        try:
            lats = np.linspace(30.0, 36.0, 16, dtype=np.float32)
            lons = np.linspace(-100.0, -92.0, 20, dtype=np.float32)
            lon2, lat2 = np.meshgrid(lons, lats)
            vg = mp4_mod.ViewGrid("spc", "SPC Day 1 ENH", (-100.0, -92.0, 30.0, 36.0), lat2, lon2, {}, max_px=48)
            e_ir = np.full((vg.ny, vg.nx), -42.5, dtype=np.float32)
            o_ir = np.full((vg.ny, vg.nx), -51.2, dtype=np.float32)
            mp4_mod.render_comparison_frame(
                var_key="ir13", vg=vg, map_layers=[], spc_features=[], land_mask_view=None,
                echo_field=e_ir, obs_field=o_ir, obs_source_label="GOES-19 (RadF)",
                lead_sec=18 * 3600.0, valid_utc=datetime(2026, 12, 5, 21, 0, tzinfo=timezone.utc),
                show_diff=True, dpi=72,
            )
        finally:
            mp4_mod._fig_to_rgb = orig_f2r  # type: ignore[assignment]
            plt.close("all")

        joined_txt = "\n".join(seen_texts)
        self.assertRegex(joined_txt, r"ECHO v5\.[34]\.\d+\s*·")
        self.assertIn("GOES Min: -51.2°C", joined_txt)
        self.assertIn("RMSE: 8.70°C", joined_txt)
        self.assertNotIn("RMSE: 8.70 K", joined_txt)

    def test_echo_v536_colab_notebook_and_metadata_sync(self) -> None:
        """Validate scripts/echo_v536_colab.ipynb, GRIB2 export wiring, 0 forbidden GPU prose, & README/Zenodo/CFF sync."""
        nb_path = REPO_ROOT / "scripts" / "echo_v536_colab.ipynb"
        self.assertTrue(nb_path.exists(), "scripts/echo_v536_colab.ipynb must exist")
        raw_text = nb_path.read_text(encoding="utf-8")

        # Hard standing rule: ZERO mentions of forbidden 'h100' string anywhere in notebook!
        self.assertEqual(raw_text.lower().count("h100"), 0, "Forbidden GPU string found in echo_v536_colab.ipynb!")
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
                ast.parse(src, filename=f"echo_v536_colab.ipynb:cell_{idx}")

        all_code = "\n".join(code_sources)
        for req in (
            "FORECAST_HOURS = 18",
            "set to 32 for extended 32h run",
            "ECHO_V536_CFG",
            "runs_v536",
            "Kokkos_ARCH_AMPERE80",
            "Kokkos_ARCH_HOPPER90",
            "Kokkos_ARCH_BLACKWELL120",
            "v534_lbc_cache",
            "boost_obs_cache",
            "v535_binary_coast",
            "v536_snow_init",
            "colab_da_report.py",
            "export_echo_mp4s.py",
            "t2m,td2m,refl,uh,ir13,ir13_sim",
            "EXPORT_GRIB2",
            "export_grib2.py",
            "--in-nc",
            "--out-dir",
            "--leads",
            "--drive-dir",
            "--skip-existing",
            "--inspect-idx",
            "INCLUDE_DIAG_GRIB2_IN_ZIP = True",
            "--stride",
            'stage / "grib2_diag"',
            'stage / "grib2_idx"',
            'GRIB2_DIR.glob("*.grib2.idx")',
        ):
            self.assertIn(req, all_code, f"Missing {req!r} in echo_v536_colab.ipynb")

        # Verify README.md (0 '$' characters + active v5.x sync), CITATION.cff, and .zenodo.json
        readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(readme_txt.count("$"), 0, "README.md must contain 0 '$' characters!")
        self.assertRegex(readme_txt, r"scripts/echo_v5[34]\d_colab\.ipynb")
        self.assertRegex(readme_txt, r"version = \{5\.[34]\.\d+\}")

        cff_txt = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertRegex(cff_txt, r'version: "5\.[34]\.\d+"')

        zenodo = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
        self.assertRegex(str(zenodo.get("version", "")), r"^5\.[34]\.\d+$")

    def test_moving_storm_lh_iau_60min_duty_cycle(self) -> None:
        """Moving-storm Boost legs (h > 0 with prev_rad & rad_str) must use 60.0 min (100% duty cycle) with fused_radar=''."""
        rad_files = ["/run/radar/mrms_0000z.nc", "/run/radar/mrms_0100z.nc", "/run/radar/mrms_0200z.nc", "/run/radar/mrms_0300z.nc"]
        legs = [
            prep_boost.make_boost_leg_entry(
                h,
                f"/run/obs/obs_hr_0{h}00z.csv",
                rad_files[h],
                rad_files[h - 1] if h > 0 else "",
            )
            for h in range(4)
        ]
        # Leg 0 (00Z static anchor): duration=0, lh_iau_minutes=0.0, fgat=False
        self.assertEqual(legs[0]["duration_min"], 0.0)
        self.assertEqual(legs[0]["lh_iau_minutes"], 0.0)
        self.assertEqual(legs[0]["lh_iau_radar"], "")
        self.assertEqual(legs[0]["lh_iau_radar_end"], "")
        self.assertEqual(legs[0]["fused_radar"], "")
        self.assertFalse(legs[0]["use_fgat"])

        # Moving-storm Legs 1..3 (01Z, 02Z, 03Z): 100% 60-minute duty cycle across prev_rad -> rad_str, fused_radar=""
        for h in (1, 2, 3):
            self.assertEqual(legs[h]["duration_min"], 60.0)
            self.assertEqual(legs[h]["lh_iau_minutes"], 60.0)
            self.assertEqual(legs[h]["lh_iau_radar"], rad_files[h - 1])
            self.assertEqual(legs[h]["lh_iau_radar_end"], rad_files[h])
            self.assertEqual(legs[h]["fused_radar"], "")
            self.assertTrue(legs[h]["use_fgat"])

        # Missing radar endpoint gracefully disables LH-IAU on that leg (0.0 min)
        missing_end = prep_boost.make_boost_leg_entry(2, "/run/obs/obs_hr_0200z.csv", "", rad_files[1])
        self.assertEqual(missing_end["lh_iau_minutes"], 0.0)
        self.assertEqual(missing_end["lh_iau_radar"], "")
        self.assertEqual(missing_end["lh_iau_radar_end"], "")
        self.assertEqual(missing_end["fused_radar"], "")

        # Verify colab_v53_prep_boost.py CLI --lh-iau-minutes default is 60.0
        prep_src = (REPO_ROOT / "scripts" / "colab_v53_prep_boost.py").read_text(encoding="utf-8")
        self.assertIn('"--lh-iau-minutes"', prep_src)
        self.assertNotIn('"lh_iau_minutes": 15.0', prep_src)



if __name__ == "__main__":
    unittest.main(verbosity=2)
