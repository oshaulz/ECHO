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
        self.assertIn("Operational NOAA HRRR & Blind Obs", joined)
        self.assertNotIn("RRFS", joined)
        self.assertNotIn("v5.3.7", joined)

    def test_colab_v53_score_rrfs_subset_grib_decode_and_3way_dashboard(self) -> None:
        """Verify operational NOAA RRFS .idx URL/range fetch, maxref/WMO 0/16/5 GRIB decode, and 3-way dashboard."""
        import matplotlib.pyplot as plt

        # 1) Verify download_rrfs_subset URL, .idx pattern match (including WMO REFC & 0-3h APCP), and byte slicing
        sample_idx = "\n".join([
            "1:0:d=2026122803:REFC:entire atmosphere (considered as a single layer):3 hour fcst:",
            "10:100:d=2026122803:GUST:surface:3 hour fcst:",
            "74:200:d=2026122803:TMP:2 m above ground:3 hour fcst:",
            "75:300:d=2026122803:SPFH:2 m above ground:3 hour fcst:",
            "88:400:d=2026122803:UGRD:10 m above ground:3 hour fcst:",
            "89:500:d=2026122803:VGRD:10 m above ground:3 hour fcst:",
            "97:600:d=2026122803:APCP:surface:2-3 hour acc fcst:",
            "98:700:d=2026122803:APCP:surface:0-3 hour acc fcst:",
            "140:800:d=2026122803:CAPE:surface:3 hour fcst:",
            "141:900:d=2026122803:PRES:surface:3 hour fcst:",
        ])
        seen_urls: list[str] = []
        seen_ranges: list[str] = []

        class _FakeResp:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self) -> bytes:
                return self._payload

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *exc) -> None:
                return None

        def _fake_urlopen(req, timeout=30):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            seen_urls.append(url)
            if url.endswith(".idx"):
                return _FakeResp(sample_idx.encode("utf-8"))
            rng = req.get_header("Range") if hasattr(req, "get_header") else ""
            seen_ranges.append(rng)
            return _FakeResp(b"GRIB" + b"\x00" * 1600)

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                out_p = score_mod.download_rrfs_subset(
                    datetime(2026, 12, 28, 3, 0, tzinfo=timezone.utc), 3, Path(td)
                )
            self.assertIsNotNone(out_p)
            assert out_p is not None
            self.assertTrue(out_p.exists())
            self.assertIn(
                "https://noaa-rrfs-ops-pds.s3.amazonaws.com/rrfs.20261228/03/rrfs.t03z.2dfld.3km.f003.conus.grib2.idx",
                seen_urls[0],
            )
            # Must fetch all 8 wanted fields (skipping 2-3h APCP and PRES)
            self.assertEqual(len(seen_ranges), 8)
            self.assertIn("bytes=0-99", seen_ranges)
            self.assertIn("bytes=700-799", seen_ranges)
            self.assertNotIn("bytes=600-699", seen_ranges)

        # 2) Verify _read_grib2_sfc_vars decodes RRFS WMO REFC (shortName='maxref' and unknown disc=0/cat=16/num=5)
        for refc_sn, extra_codes in (
            ("maxref", {}),
            ("unknown", {"discipline": 0, "parameterCategory": 16, "parameterNumber": 5}),
        ):
            msgs = [
                {
                    "shortName": refc_sn,
                    "typeOfLevel": "entireAtmosphere",
                    "level": 0,
                    "stepType": "instant",
                    "Ni": 2,
                    "Nj": 2,
                    "latitudes": np.array([40.0, 40.0, 41.0, 41.0]),
                    "longitudes": np.array([260.0, 261.0, 260.0, 261.0]),
                    "values": np.array([10.0, 25.0, 35.0, 45.0]),
                    **extra_codes,
                },
                {
                    "shortName": "2t",
                    "typeOfLevel": "heightAboveGround",
                    "level": 2,
                    "stepType": "instant",
                    "Ni": 2,
                    "Nj": 2,
                    "values": np.full(4, 275.0),
                },
                {
                    "shortName": "tp",
                    "typeOfLevel": "surface",
                    "level": 0,
                    "stepType": "accum",
                    "stepRange": "0-3",
                    "Ni": 2,
                    "Nj": 2,
                    "values": np.full(4, 2.5),
                },
            ]
            idx_iter = iter(range(len(msgs)))

            class _FakeEccodes:
                @staticmethod
                def codes_grib_new_from_file(_f):
                    return next(idx_iter, None)

                @staticmethod
                def codes_get(gid, key):
                    if key not in msgs[gid]:
                        raise KeyError(key)
                    return msgs[gid][key]

                @staticmethod
                def codes_get_array(gid, key):
                    return msgs[gid][key]

                @staticmethod
                def codes_get_values(gid):
                    return msgs[gid]["values"]

                @staticmethod
                def codes_release(_gid):
                    pass

            with tempfile.TemporaryDirectory() as td:
                dummy_grib = Path(td) / "dummy_rrfs.grib2.sub"
                dummy_grib.write_bytes(b"GRIB")
                with mock.patch.dict(sys.modules, {"eccodes": _FakeEccodes}):
                    parsed = score_mod._read_grib2_sfc_vars(dummy_grib)
            self.assertIsNotNone(parsed)
            assert parsed is not None
            self.assertIn("refc", parsed)
            self.assertEqual(parsed["refc"].shape, (2, 2))
            self.assertAlmostEqual(float(parsed["refc"][1, 1]), 45.0, places=4)
            self.assertAlmostEqual(float(parsed["tp"][0, 0]), 2.5, places=4)
            self.assertAlmostEqual(float(parsed["lon"][0, 0]), -100.0, places=4)

        # 3) Verify 3-way ECHO vs HRRR vs RRFS dashboard renders cleanly with RRFS titles & legends
        captured: list[str] = []
        orig_savefig = plt.Figure.savefig

        def _spy_savefig(self_fig, *args, **kwargs):
            for t in self_fig.texts:
                captured.append(t.get_text())
            for ax in self_fig.axes:
                captured.append(ax.get_title())
                leg = ax.get_legend()
                if leg:
                    for lt in leg.get_texts():
                        captured.append(lt.get_text())
            return orig_savefig(self_fig, *args, **kwargs)

        sc_3way = {
            "meta": {
                "domain": "ne_pacific_2km",
                "init_utc": "2026-12-28T03:00:00Z",
                "hrrr_leads": [3, 6],
                "rrfs_leads": [3, 6],
            },
            "radar": {
                "f003": {
                    "valid_utc": "06Z",
                    "echo": {"fss40_35": 0.25, "fss20_15": 0.65},
                    "hrrr": {"fss40_35": 0.20, "fss20_15": 0.60},
                    "rrfs": {"fss40_35": 0.22, "fss20_15": 0.62},
                },
                "f006": {
                    "valid_utc": "09Z",
                    "echo": {"fss40_35": 0.35, "fss20_15": 0.70},
                    "hrrr": {"fss40_35": 0.25, "fss20_15": 0.63},
                    "rrfs": {"fss40_35": 0.28, "fss20_15": 0.66},
                },
            },
            "qpf": {
                "00-06h": {
                    "echo": {"fss20_1mm": 0.75, "fss20_5mm": 0.62},
                    "hrrr": {"fss20_1mm": 0.70, "fss20_5mm": 0.55},
                    "rrfs": {"fss20_1mm": 0.72, "fss20_5mm": 0.58},
                }
            },
            "surface": {
                "f003": {
                    "valid_utc": "06Z",
                    "T2m": {"echo": {"rmse": 2.1}, "hrrr": {"rmse": 2.3}, "rrfs": {"rmse": 2.2}},
                    "Q2m": {"echo": {"rmse": 0.55}, "hrrr": {"rmse": 0.61}, "rrfs": {"rmse": 0.58}},
                    "U10m": {"echo": {"rmse": 2.1}, "hrrr": {"rmse": 2.25}, "rrfs": {"rmse": 2.20}},
                    "V10m": {"echo": {"rmse": 2.2}, "hrrr": {"rmse": 2.43}, "rrfs": {"rmse": 2.35}},
                },
                "f006": {
                    "valid_utc": "09Z",
                    "T2m": {"echo": {"rmse": 2.4}, "hrrr": {"rmse": 2.7}, "rrfs": {"rmse": 2.6}},
                    "Q2m": {"echo": {"rmse": 0.65}, "hrrr": {"rmse": 0.68}, "rrfs": {"rmse": 0.67}},
                    "U10m": {"echo": {"rmse": 2.3}, "hrrr": {"rmse": 2.55}, "rrfs": {"rmse": 2.45}},
                    "V10m": {"echo": {"rmse": 2.1}, "hrrr": {"rmse": 2.45}, "rrfs": {"rmse": 2.38}},
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "score_3way.png"
            with mock.patch.object(plt.Figure, "savefig", _spy_savefig):
                score_mod.plot_dashboard(sc_3way, out_png)
            self.assertTrue(out_png.exists())
            self.assertGreater(out_png.stat().st_size, 20_000)

        joined = "\n".join(captured)
        self.assertIn("Operational NOAA HRRR & RRFS & Blind Obs", joined)
        self.assertIn("NOAA RRFS (3 km)", joined)
        self.assertIn("RRFS FSS20(15)", joined)
        self.assertIn("RRFS ≥1 mm", joined)
        self.assertIn("RRFS ≥5 mm", joined)
        self.assertIn("RRFS T2m RMSE", joined)
        self.assertIn("RRFS Q2m RMSE", joined)
        self.assertIn("RRFS U10m", joined)
        self.assertIn("RRFS V10m", joined)
        score_src = (REPO_ROOT / "scripts" / "colab_v53_score_vs_hrrr.py").read_text(encoding="utf-8")
        self.assertIn('"--no-rrfs"', score_src)

    def test_colab_v53_score_seb_clips_hrrr_to_echo_domain(self) -> None:
        """Verify Section 4B HRRR snow footprint and SEB averages clip to the overlapping ECHO CONUS domain."""
        import types

        # Build a West-only ECHO domain (lon -120..-108) where 50% of land is snow-covered,
        # and a full-CONUS HRRR grid (lon -120..-72) that matches ECHO in the West (50% snow, T2m=-5 C)
        # but is completely snow-free & warm (+15 C) in the East (outside ECHO).
        ny_e, nx_e = 16, 16
        lat_e, lon_e = np.meshgrid(
            np.linspace(34.0, 46.0, ny_e, dtype=np.float32),
            np.linspace(-120.0, -108.0, nx_e, dtype=np.float32),
            indexing="ij",
        )
        e_swe = np.where(lat_e >= 40.0, 20.0, 0.0).astype(np.float32)

        ny_h, nx_h = 16, 64
        lat_h, lon_h = np.meshgrid(
            np.linspace(34.0, 46.0, ny_h, dtype=np.float32),
            np.linspace(-120.0, -72.0, nx_h, dtype=np.float32),
            indexing="ij",
        )
        h_swe = np.where((lon_h <= -107.5) & (lat_h >= 40.0), 20.0, 0.0).astype(np.float32)
        h_t2k = np.where(lon_h <= -107.5, 268.15, 288.15).astype(np.float32)
        h_dswrf = np.where(lon_h <= -107.5, 100.0, 400.0).astype(np.float32)

        class _FakeH5File:
            def __init__(self) -> None:
                self.attrs = {"dx": 2000.0}
                self._d = {
                    "lat": lat_e,
                    "lon": lon_e,
                    "land_mask": np.ones((ny_e, nx_e), dtype=np.float32),
                    "time_s": np.array([0.0, 3 * 3600.0], dtype=np.float64),
                    "t2m_mean": np.full((2, ny_e, nx_e), 268.15, dtype=np.float32),
                    "q2m_mean": np.full((2, ny_e, nx_e), 0.002, dtype=np.float32),
                    "u10m_mean": np.zeros((2, ny_e, nx_e), dtype=np.float32),
                    "v10m_mean": np.zeros((2, ny_e, nx_e), dtype=np.float32),
                    "dbz_comp_mean": np.zeros((2, ny_e, nx_e), dtype=np.float32),
                    "hfx_mean": np.full((2, ny_e, nx_e), -20.0, dtype=np.float32),
                    "lhfx_mean": np.full((2, ny_e, nx_e), 5.0, dtype=np.float32),
                    "pblh_mean": np.full((2, ny_e, nx_e), 200.0, dtype=np.float32),
                    "sw_down_mean": np.full((2, ny_e, nx_e), 100.0, dtype=np.float32),
                    "t_skin_mean": np.full((2, ny_e, nx_e), 266.15, dtype=np.float32),
                    "snow_swe_mean": np.stack([e_swe, e_swe], axis=0),
                }

            def __contains__(self, k: str) -> bool:
                return k in self._d

            def __getitem__(self, k: str):
                return self._d[k]

            def close(self) -> None:
                pass

        class _FakeKDTree:
            def __init__(self, pts: np.ndarray) -> None:
                self._pts = np.asarray(pts, dtype=np.float64)

            def query(self, q: np.ndarray):
                q = np.asarray(q, dtype=np.float64)
                d2 = np.sum((q[:, None, :] - self._pts[None, :, :]) ** 2, axis=2)
                idx = np.argmin(d2, axis=1)
                dist = np.sqrt(d2[np.arange(len(q)), idx])
                return dist, idx

        fake_h5py = types.ModuleType("h5py")
        fake_h5py.File = lambda *a, **kw: _FakeH5File()  # type: ignore[attr-defined]
        fake_scipy = types.ModuleType("scipy")
        fake_ndimage = types.ModuleType("scipy.ndimage")
        fake_ndimage.distance_transform_edt = lambda m: np.zeros_like(m, dtype=np.float32)  # type: ignore[attr-defined]
        fake_spatial = types.ModuleType("scipy.spatial")
        fake_spatial.cKDTree = _FakeKDTree  # type: ignore[attr-defined]
        fake_scipy.ndimage = fake_ndimage  # type: ignore[attr-defined]
        fake_scipy.spatial = fake_spatial  # type: ignore[attr-defined]
        fake_fetch_obs = types.ModuleType("fetch_obs")
        fake_fetch_obs.fetch_eccc_swob = lambda *a, **kw: []  # type: ignore[attr-defined]
        fake_fetch_obs.fetch_madis_obs = lambda *a, **kw: []  # type: ignore[attr-defined]

        hrrr_sfc = {
            "lat": lat_h,
            "lon": lon_h,
            "refc": np.zeros((ny_h, nx_h), dtype=np.float32),
            "t2m": h_t2k,
            "q2m": np.full((ny_h, nx_h), 2.0, dtype=np.float32),
            "u10m": np.zeros((ny_h, nx_h), dtype=np.float32),
            "v10m": np.zeros((ny_h, nx_h), dtype=np.float32),
            "tp": np.zeros((ny_h, nx_h), dtype=np.float32),
        }
        hrrr_seb = {
            "land": np.ones((ny_h, nx_h), dtype=np.float32),
            "swe": h_swe,
            "t2m": h_t2k,
            "t_skin": h_t2k - np.float32(2.0),
            "dswrf": h_dswrf,
            "hfx": np.full((ny_h, nx_h), -20.0, dtype=np.float32),
            "lhfx": np.full((ny_h, nx_h), 5.0, dtype=np.float32),
            "pblh": np.full((ny_h, nx_h), 200.0, dtype=np.float32),
            "q2m": np.full((ny_h, nx_h), 2.0, dtype=np.float32),
        }

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_json = root / "sc.json"
            argv = [
                "colab_v53_score_vs_hrrr.py",
                "--repo-root", str(REPO_ROOT),
                "--forecast-nc", str(root / "dummy.nc"),
                "--init-utc", "2026-12-28T03:00:00Z",
                "--domain", "ne_pacific_2km",
                "--leads", "3",
                "--no-rrfs",
                "--cache-dir", str(root / "cache"),
                "--out-json", str(out_json),
                "--out-png", str(root / "dash.png"),
            ]
            mod_patches = {
                "h5py": fake_h5py,
                "scipy": fake_scipy,
                "scipy.ndimage": fake_ndimage,
                "scipy.spatial": fake_spatial,
                "fetch_obs": fake_fetch_obs,
            }
            with (
                mock.patch.dict(sys.modules, mod_patches),
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(score_mod, "read_hrrr_vars", return_value=hrrr_sfc),
                mock.patch.object(score_mod, "fetch_hrrr_seb_hour", return_value=hrrr_seb),
                mock.patch.object(score_mod, "fetch_mrms_field", return_value=None),
                mock.patch.object(score_mod, "plot_dashboard", return_value=None),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = score_mod.main()
            self.assertEqual(rc, 0)
            sc = json.loads(out_json.read_text(encoding="utf-8"))
            seb = sc["seb_vs_hrrr"]["f003"]
            # Without domain clipping, HRRR full-CONUS f_snow would be ~12.5% and T2m ~+10 C!
            # With domain clipping to ECHO's West domain, both models match identically (50%, -5.0 C, 100 W/m2).
            self.assertAlmostEqual(seb["f_snow_echo_pct"], 50.0, places=1)
            self.assertAlmostEqual(seb["f_snow_hrrr_pct"], 50.0, places=1)
            self.assertAlmostEqual(seb["f_nosnow_common_pct"], 50.0, places=1)
            self.assertAlmostEqual(seb["hrrr"]["all_land"]["t2m_c"], -5.0, places=2)
            self.assertAlmostEqual(seb["hrrr"]["all_land"]["sw_dn"], 100.0, places=1)
            self.assertIsNone(seb["hrrr"]["east"]["t2m_c"])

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

    def test_colab_da_report_panel_a_includes_mw_and_notebook_flush(self) -> None:
        """Verify colab_da_report.py panel (a) stacks MW so bar height sums to total assimilated obs, and v5.4.4 notebook flushes logs with zero H100 strings."""
        import matplotlib.pyplot as plt

        legs = [
            {
                "leg": 1, "total_legs": 3, "dur_min": 0.0, "fgat": "OFF",
                "assimilated": 15000, "Psfc": 1000, "UA": 1500, "Sfc": 4000,
                "IPW": 500, "ABI": 5000, "GPSRO": 200, "MW": 2800,
                "QC_rej": 600, "Huber_dw": 120, "da_s": 8.0, "rpcg_iters": 24,
                "rel_res": 4.2e-3, "J0": 25000.0, "J1": 11000.0,
            },
            {
                "leg": 2, "total_legs": 3, "dur_min": 60.0, "fgat": "ON",
                "assimilated": 12000, "Psfc": 1000, "UA": 1500, "Sfc": 4000,
                "IPW": 500, "ABI": 4800, "GPSRO": 200, "MW": 0,
                "QC_rej": 400, "Huber_dw": 90, "da_s": 7.5, "rpcg_iters": 20,
                "rel_res": 3.8e-3, "J0": 18000.0, "J1": 9000.0,
            },
        ]
        captured_axes = []
        orig_savefig = plt.Figure.savefig

        def _spy_savefig(fig, *args, **kwargs):
            captured_axes.append(fig.axes[0])
            return orig_savefig(fig, *args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "da_mw_panel.png"
            with mock.patch.object(plt.Figure, "savefig", _spy_savefig):
                da_report.plot_da_dashboard(
                    legs=legs, varbc=None, obs_pts={}, f000=None,
                    out_png=out_png, version_label="v5.4.4", cycle_label="03Z",
                )
            self.assertTrue(out_png.exists() and out_png.stat().st_size > 1000)

        ax0 = captured_axes[0]
        handles, labels = ax0.get_legend_handles_labels()
        self.assertIn("MW", labels)
        self.assertIn("IPW", labels)
        # Sum stacked bar heights at Leg 1 (x=0) and Leg 2 (x=1)
        leg1_sum = 0.0
        leg2_sum = 0.0
        for cont in ax0.containers:
            if len(cont.patches) == 2:
                leg1_sum += cont.patches[0].get_height()
                leg2_sum += cont.patches[1].get_height()
        self.assertAlmostEqual(leg1_sum, 15.0, places=3)
        self.assertAlmostEqual(leg2_sum, 12.0, places=3)

        nb_txt = (REPO_ROOT / "scripts" / "echo_v544_colab.ipynb").read_text(encoding="utf-8")
        self.assertNotIn("H100", nb_txt)
        self.assertIn("lf.flush()", nb_txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
