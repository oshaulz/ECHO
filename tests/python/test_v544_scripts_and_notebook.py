#!/usr/bin/env python3
"""Unit tests for ECHO v5.4.4 scripts, dynamic cycle-hour DA reporting,
MP4 version labels, HRRR scorer defaults, Colab notebook, and release docs.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
from datetime import datetime, timezone
import inspect
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "tests" / "python"))

import colab_da_report as da_report  # noqa: E402
import colab_v53_score_vs_hrrr as score_mod  # noqa: E402
import export_echo_mp4s as mp4_mod  # noqa: E402
from test_export_echo_mp4s import write_synthetic_nc3  # noqa: E402


class TestV544ScriptsAndNotebook(unittest.TestCase):
    def test_export_echo_mp4s_version_label_cli_formatting_and_render(self) -> None:
        """Verify export_echo_mp4s.py --version-label defaults to v5.4.4 and formats headers cleanly."""
        self.assertEqual(mp4_mod.DEFAULT_VERSION_LABEL, "v5.4.4")
        self.assertEqual(mp4_mod._format_echo_version_label("v5.4.4"), "ECHO v5.4.4")
        self.assertEqual(mp4_mod._format_echo_version_label("ECHO v5.4.4"), "ECHO v5.4.4")
        self.assertEqual(mp4_mod._format_echo_version_label("echo v5.5.0"), "ECHO v5.5.0")
        self.assertEqual(mp4_mod._format_echo_version_label("ECHO"), "ECHO")
        self.assertEqual(mp4_mod._format_echo_version_label(""), "ECHO v5.4.4")
        self.assertEqual(mp4_mod._format_echo_version_label(None), "ECHO v5.4.4")

        ap = mp4_mod.build_arg_parser()
        args_default = ap.parse_args(["--forecast-nc", "fcst.nc", "--out-dir", "out"])
        self.assertEqual(args_default.version_label, "v5.4.4")
        args_custom = ap.parse_args([
            "--forecast-nc", "fcst.nc", "--out-dir", "out", "--version-label", "ECHO v5.4.9",
        ])
        self.assertEqual(args_custom.version_label, "ECHO v5.4.9")

        # Verify no hardcoded v5.3.7 strings remain in export_echo_mp4s.py
        mp4_src = (REPO_ROOT / "scripts" / "export_echo_mp4s.py").read_text(encoding="utf-8")
        self.assertNotIn("v5.3.7", mp4_src)

        # Render single frame with default v5.4.4 and with already-prefixed 'ECHO v5.4.9'
        import matplotlib.pyplot as plt

        lat2, lon2 = np.meshgrid(
            np.linspace(30.0, 36.0, 16, dtype=np.float32),
            np.linspace(-100.0, -92.0, 20, dtype=np.float32),
            indexing="ij",
        )
        vg = mp4_mod.ViewGrid("spc", "Southern Plains", (-100.0, -92.0, 30.0, 36.0), lat2, lon2, {})
        field = np.full((vg.ny, vg.nx), 60.0, dtype=np.float32)

        def _capture_texts(ver_kw: dict) -> str:
            texts: list[str] = []
            orig = mp4_mod._fig_to_rgb

            def _spy(fig):
                for t in fig.texts:
                    texts.append(t.get_text())
                return np.zeros((16, 16, 3), dtype=np.uint8)

            mp4_mod._fig_to_rgb = _spy  # type: ignore[assignment]
            try:
                mp4_mod.render_comparison_frame(
                    var_key="t2m",
                    vg=vg,
                    map_layers=[],
                    spc_features=[],
                    land_mask_view=None,
                    echo_field=field,
                    obs_field=field,
                    obs_source_label="RTMA",
                    lead_sec=3600.0,
                    valid_utc=datetime(2026, 12, 5, 4, 0, tzinfo=timezone.utc),
                    dpi=72,
                    **ver_kw,
                )
            finally:
                mp4_mod._fig_to_rgb = orig  # type: ignore[assignment]
                plt.close("all")
            return "\n".join(texts)

        txt_default = _capture_texts({})
        self.assertIn("ECHO v5.4.4 ·", txt_default)
        self.assertNotIn("ECHO v5.3.7", txt_default)

        txt_prefixed = _capture_texts({"version_label": "ECHO v5.4.9"})
        self.assertIn("ECHO v5.4.9 ·", txt_prefixed)
        self.assertNotIn("ECHO ECHO", txt_prefixed)

    def test_colab_da_report_dynamic_cycle_hour_derivation(self) -> None:
        """Verify colab_da_report derives 03Z / 06Z / custom cycle hours from manifest, NetCDF, obs CSV, or --init-utc."""
        self.assertEqual(da_report._infer_version_label(Path("/tmp/custom_run")), "v5.4.4")
        self.assertEqual(da_report._infer_version_label(Path("/tmp/v544_hrrr_hrdps_2km")), "v5.4.4")
        self.assertEqual(da_report._infer_version_label(Path("/tmp/v543_sp_2km")), "v5.4.3")
        self.assertEqual(da_report._infer_version_label(Path("/tmp/custom_run"), "v5.4.9"), "v5.4.9")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1) 3h boost manifest -> 03Z
            d_03 = root / "run_03z"
            d_03.mkdir()
            (d_03 / "boost_manifest.json").write_text(
                json.dumps({
                    "boost_start_utc": "2026-12-05T00:00:00Z",
                    "free_forecast_start_utc": "2026-12-05T03:00:00Z",
                    "legs": [{"duration_min": 0.0, "obs_csv": "obs_hr_0000z.csv"}],
                }),
                encoding="utf-8",
            )
            self.assertEqual(da_report._infer_cycle_label(d_03), "03Z")

            # 2) 6h boost manifest -> 06Z
            d_06 = root / "run_06z"
            d_06.mkdir()
            (d_06 / "boost_manifest.json").write_text(
                json.dumps({
                    "boost_start_utc": "2026-12-05T00:00:00Z",
                    "free_forecast_start_utc": "2026-12-05T06:00:00Z",
                    "legs": [{"duration_min": 60.0, "obs_csv": "obs_hr_0600z.csv"}],
                }),
                encoding="utf-8",
            )
            self.assertEqual(da_report._infer_cycle_label(d_06), "06Z")

            # 3) Explicit --init-utc overrides manifest (full ISO & shorthand)
            self.assertEqual(da_report._infer_cycle_label(d_03, explicit_init_utc="2026-12-05T12:00:00Z"), "12Z")
            self.assertEqual(da_report._infer_cycle_label(d_03, explicit_init_utc="06Z"), "06Z")
            self.assertEqual(da_report._infer_cycle_label(d_03, explicit_init_utc="2026-12-05T06:30:00Z"), "0630Z")

            # 4) Manifest without free_forecast_start_utc derives from boost_start_utc + leg durations
            d_dur = root / "run_dur"
            d_dur.mkdir()
            (d_dur / "boost_manifest.json").write_text(
                json.dumps({
                    "boost_start_utc": "2026-12-05T00:00:00Z",
                    "legs": [{"duration_min": 0.0}] + [{"duration_min": 60.0} for _ in range(6)],
                }),
                encoding="utf-8",
            )
            self.assertEqual(da_report._infer_cycle_label(d_dur), "06Z")

            # 5) Forecast NetCDF init_utc global attribute (no manifest)
            d_nc = root / "run_nc"
            d_nc.mkdir()
            nc_p = d_nc / "echo_v544_forecast.nc"
            write_synthetic_nc3(
                nc_p,
                dims={"time": 1, "y": 4, "x": 4},
                global_attrs={"init_utc": "2026-12-05T06:00:00Z"},
                variables={"lat": (("y", "x"), np.full((4, 4), 35.0, dtype=np.float32), {})},
            )
            self.assertEqual(da_report._infer_cycle_label(d_nc, nc_path=nc_p), "06Z")

            # 6) Obs CSV filename fallback (no manifest, no NetCDF)
            d_obs = root / "run_obs"
            d_obs.mkdir()
            self.assertEqual(
                da_report._infer_cycle_label(d_obs, obs_csv=d_obs / "obs_hr_0600z.csv"),
                "06Z",
            )

            # 7) Clean fallback to 03Z when nothing is available
            d_empty = root / "run_empty"
            d_empty.mkdir()
            self.assertEqual(da_report._infer_cycle_label(d_empty), "03Z")

    def test_colab_da_report_dashboard_and_cli_use_dynamic_cycle_label(self) -> None:
        """Verify plot_da_dashboard and CLI output replace hardcoded 03Z with dynamic 06Z on a 6h boost run."""
        import matplotlib.pyplot as plt

        # Capture all figure/axis titles & labels rendered by plot_da_dashboard for a 06Z cycle
        captured: list[str] = []
        orig_savefig = plt.Figure.savefig

        def _spy_savefig(self_fig, *args, **kwargs):
            for t in self_fig.texts:
                captured.append(t.get_text())
            for ax in self_fig.axes:
                captured.append(ax.get_title())
                captured.append(ax.get_ylabel())
            return orig_savefig(self_fig, *args, **kwargs)

        f000_mock = {
            "stats": {
                "T2m": {
                    "assim": {"n": 20, "rmse": 1.1, "bias": -0.1},
                    "holdout": {"n": 10, "rmse": 1.3, "bias": -0.2},
                }
            },
            "preview": {
                "t2c": np.zeros((4, 4), dtype=np.float32),
                "dbz": np.full((4, 4), 20.0, dtype=np.float32),
                "land": np.ones((4, 4), dtype=np.float32),
            },
        }
        obs_pts_mock = {"Sfc/Psfc": (np.array([-97.0], dtype=np.float32), np.array([35.0], dtype=np.float32))}

        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "dash_06z.png"
            with mock.patch.object(plt.Figure, "savefig", _spy_savefig):
                da_report.plot_da_dashboard(
                    legs=[],
                    varbc=None,
                    obs_pts=obs_pts_mock,
                    f000=f000_mock,
                    out_png=out_png,
                    version_label="v5.4.4",
                    cycle_label="06Z",
                )
            self.assertTrue(out_png.exists())

        joined = "\n".join(captured)
        self.assertIn("ECHO v5.4.4 Wave 5 Boost DA & 06Z Analysis Diagnostic Dashboard", joined)
        self.assertIn("Live 06Z Multi-Sensor Observation Coverage", joined)
        self.assertIn("f000 (06Z) Post-Boost Composite Reflectivity", joined)
        self.assertIn("06Z Analysis RMSE", joined)
        self.assertIn("06Z Post-Boost Station Fit", joined)
        self.assertNotIn("03Z", joined)

        # End-to-end CLI main() check on a synthetic 06Z run directory (with NetCDF + obs CSV)
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "v544_southern_plains_2km_boost6h"
            (rdir / "obs").mkdir(parents=True)
            (rdir / "boost_manifest.json").write_text(
                json.dumps({
                    "boost_start_utc": "2026-12-05T00:00:00Z",
                    "free_forecast_start_utc": "2026-12-05T06:00:00Z",
                    "legs": [{"duration_min": 60.0, "obs_csv": str(rdir / "obs" / "obs_hr_0600z.csv")}],
                }),
                encoding="utf-8",
            )
            ny, nx = 24, 24
            lat2, lon2 = np.meshgrid(
                np.linspace(34.0, 35.0, ny, dtype=np.float32),
                np.linspace(-98.0, -97.0, nx, dtype=np.float32),
                indexing="ij",
            )
            write_synthetic_nc3(
                rdir / "echo_v544_forecast.nc",
                dims={"time": 1, "y": ny, "x": nx},
                global_attrs={"init_utc": "2026-12-05T06:00:00Z"},
                variables={
                    "lat": (("y", "x"), lat2, {}),
                    "lon": (("y", "x"), lon2, {}),
                    "land_mask": (("y", "x"), np.ones((ny, nx), dtype=np.float32), {}),
                    "t2m_mean": (("time", "y", "x"), np.full((1, ny, nx), 280.0, dtype=np.float32), {}),
                    "q2m_mean": (("time", "y", "x"), np.full((1, ny, nx), 0.005, dtype=np.float32), {}),
                    "dbz_comp_mean": (("time", "y", "x"), np.full((1, ny, nx), 15.0, dtype=np.float32), {}),
                },
            )
            obs_lines = ["type,lat,lon,value,time_s,holdout"]
            for i in range(6):
                obs_lines.append(f"T2m,{34.1 + 0.1 * i:.3f},{-97.8 + 0.1 * i:.3f},280.5,0.0,0")
                obs_lines.append(f"T2m,{34.15 + 0.1 * i:.3f},{-97.75 + 0.1 * i:.3f},280.8,0.0,1")
            (rdir / "obs" / "obs_hr_0600z.csv").write_text("\n".join(obs_lines) + "\n", encoding="utf-8")

            cli_png = rdir / "out_06z.png"
            buf = io.StringIO()
            argv = [
                "colab_da_report.py",
                "--run-dir", str(rdir),
                "--out-png", str(cli_png),
                "--drive-dir", str(rdir / "no_drive_parent" / "sub"),
            ]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf):
                rc = da_report.main()
            self.assertEqual(rc, 0)
            self.assertTrue(cli_png.exists())
            out_txt = buf.getvalue()
            self.assertIn("[06Z Post-Boost Analysis (f000)", out_txt)
            self.assertIn("06Z T2m split:", out_txt)
            self.assertNotIn("03Z", out_txt)

    def test_colab_v53_score_vs_hrrr_v544_defaults(self) -> None:
        """Verify colab_v53_score_vs_hrrr.py defaults to v5.4.4 in plot_dashboard and CLI arguments."""
        sig = inspect.signature(score_mod.plot_dashboard)
        self.assertEqual(sig.parameters["version_label"].default, "v5.4.4")

        score_src = (REPO_ROOT / "scripts" / "colab_v53_score_vs_hrrr.py").read_text(encoding="utf-8")
        self.assertNotIn("v5.3.7", score_src)
        self.assertIn('default="v5.4.4"', score_src)
        self.assertIn("Score ECHO v5.4.4 forecast", score_src)

        import matplotlib.pyplot as plt

        captured: list[str] = []
        orig_savefig = plt.Figure.savefig

        def _spy_savefig(self_fig, *args, **kwargs):
            for t in self_fig.texts:
                captured.append(t.get_text())
            for ax in self_fig.axes:
                leg = ax.get_legend()
                if leg:
                    for lt in leg.get_texts():
                        captured.append(lt.get_text())
            return orig_savefig(self_fig, *args, **kwargs)

        sc = {
            "meta": {"domain": "hrrr_hrdps_2km", "init_utc": "2026-12-05T03:00:00Z"},
            "radar": {
                "f003": {
                    "valid_utc": "06Z",
                    "echo": {"fss40_35": 0.25, "fss20_15": 0.65},
                    "hrrr": {"fss40_35": 0.20, "fss20_15": 0.60},
                }
            },
            "qpf": {},
            "surface": {
                "f003": {
                    "valid_utc": "06Z",
                    "T2m": {"echo": {"rmse": 1.8}, "hrrr": {"rmse": 1.9}},
                    "Q2m": {"echo": {"rmse": 0.7}, "hrrr": {"rmse": 0.8}},
                    "U10m": {"echo": {"rmse": 1.5}, "hrrr": {"rmse": 1.6}},
                    "V10m": {"echo": {"rmse": 1.6}, "hrrr": {"rmse": 1.7}},
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "score_v544.png"
            with mock.patch.object(plt.Figure, "savefig", _spy_savefig):
                score_mod.plot_dashboard(sc, out_png)
            self.assertTrue(out_png.exists())
        joined = "\n".join(captured)
        self.assertIn("ECHO v5.4.4", joined)
        self.assertNotIn("v5.3.7", joined)

    def test_echo_v544_colab_notebook_json_ast_and_invariants(self) -> None:
        """Validate scripts/echo_v544_colab.ipynb JSON, AST/undefined names, 0 H100, v540 cache reuse & CLI wiring."""
        nb_path = REPO_ROOT / "scripts" / "echo_v544_colab.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing {nb_path}")
        self.assertTrue((REPO_ROOT / "scripts" / "echo_v543_colab.ipynb").exists(), "Past v5.4.3 notebook must remain intact")

        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)
        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 10)

        # Standing rule: ZERO 'H100' mentions (case-insensitive) and ZERO issue/board hash tags
        self.assertEqual(len(re.findall(r"h100", raw, flags=re.IGNORECASE)), 0, "Forbidden GPU string in echo_v544_colab.ipynb")
        self.assertIsNone(re.search(r"#[0-9]{3}\b", raw), f"Unexpected numeric hash tag in {nb_path}")

        joined_src = "\n".join("".join(c.get("source", [])) for c in cells)
        for tok in (
            "ECHO v5.4.4",
            "NVIDIA RTX Pro A6000",
            "A100 80 GB",
            "BOOST_HOURS = 3",
            "ECHO_V544_CFG",
            "echo_v544_runs",
            "runs_v544",
            "echo_v544_forecast.nc",
            "echo_v544_run.log",
            "v544_vs_hrrr_scorecard.json",
            "v544_da_boost_dashboard.png",
            "v540_init_cache",
            "v540_lbc_cache",
            "boost_obs_cache_v540",
            "v540_grid_z10",
            "repair_v543_cached_init",
            "v543_init_repaired",
            'fused_radar = ""',
            '"--version-label", "v5.4.4"',
            '"--init-utc", CFG["FREE_INIT_ISO"]',
        ):
            self.assertIn(tok, joined_src, f"Missing expected v5.4.4 contract token {tok!r} in {nb_path}")

        # Verify --version-label v5.4.4 is passed to all 3 reporting/export scripts
        self.assertEqual(joined_src.count('"--version-label", "v5.4.4"'), 3)

        # Ensure no stale v543 runtime config/output paths leaked into v544 notebook
        for stale in ("ECHO_V543_CFG", "echo_v543_runs", "echo_v543_forecast.nc", "echo_v543_run.log", "runs_v543", "v543_vs_hrrr"):
            self.assertNotIn(stale, joined_src, f"Stale v543 token {stale!r} in {nb_path}")

        # AST parse & undefined-name check on every Python code cell
        builtin_names = set(dir(builtins))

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
                else:
                    undef.extend(_scan(child, local_env))
            return undef

        for idx, cell in enumerate(cells):
            if cell.get("cell_type") == "code":
                src_c = "".join(cell.get("source", []))
                tree = ast.parse(src_c, filename=f"echo_v544_colab.ipynb#cell{idx}")
                missing = _scan(tree, builtin_names)
                self.assertEqual(missing, [], f"Undefined names in echo_v544_colab.ipynb#cell{idx}: {missing}")

    def test_v544_readme_citation_and_zenodo_metadata_sync(self) -> None:
        """Verify README.md (0 '$', wind MP4 URL intact, v5.4.4 highlights & test counts), CITATION.cff, & .zenodo.json."""
        readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(readme_txt.count("$"), 0, "README.md must contain ZERO '$' signs!")
        self.assertIn("https://github.com/user-attachments/assets/4daa8692-2ba6-4fde-8cd4-12f89a0d3438", readme_txt)
        self.assertIn("ECHO v5.4.4", readme_txt)
        self.assertIn("scripts/echo_v544_colab.ipynb", readme_txt)
        self.assertIn("version = {5.4.4}", readme_txt)
        self.assertIn("26 CTest targets", readme_txt)
        self.assertRegex(readme_txt, r"\b12[0-9] tests\b")
        self.assertRegex(readme_txt, r"\b12[0-9] offline `pytest` unit tests\b")
        self.assertIn("Clapp-Hornberger", readme_txt)
        self.assertIn("Band-0", readme_txt)
        self.assertIn("Morning Skin Capacitor", readme_txt)
        self.assertIsNone(re.search(r"#[0-9]{3}\b", readme_txt))

        cff_txt = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn('version: "5.4.4"', cff_txt)

        zenodo = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
        self.assertEqual(zenodo.get("version"), "5.4.4")


if __name__ == "__main__":
    unittest.main(verbosity=2)
