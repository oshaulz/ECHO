#!/usr/bin/env python3
"""Unit tests for US MADIS missing warning and JSON scorecard flag in colab_v53_score_vs_hrrr.py."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import colab_v53_score_vs_hrrr as score_mod  # noqa: E402


class _FakeH5File(dict):
    def __init__(self, data: dict[str, np.ndarray], attrs: dict[str, object]) -> None:
        super().__init__(data)
        self.attrs = attrs

    def close(self) -> None:
        pass


class _FakeKDTree:
    def __init__(self, pts: np.ndarray) -> None:
        self._pts = np.asarray(pts, dtype=np.float64)

    def query(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q_arr = np.asarray(q, dtype=np.float64)
        d2 = np.sum((q_arr[:, None, :] - self._pts[None, :, :]) ** 2, axis=2)
        idx = np.argmin(d2, axis=1)
        dist = np.sqrt(d2[np.arange(len(q_arr)), idx])
        return dist, idx


def _make_synthetic_forecast() -> _FakeH5File:
    ny, nx = 8, 10
    lat1 = np.linspace(38.0, 48.0, ny, dtype=np.float32)
    lon1 = np.linspace(-100.0, -82.0, nx, dtype=np.float32)
    lat2, lon2 = np.meshgrid(lat1, lon1, indexing="ij")
    times = np.array([0.0, 10800.0], dtype=np.float64)  # f000, f003
    data = {
        "lat": lat2,
        "lon": lon2,
        "land_mask": np.ones((ny, nx), dtype=np.float32),
        "time_s": times,
        "t2m_mean": np.full((2, ny, nx), 275.0, dtype=np.float32),
        "q2m_mean": np.full((2, ny, nx), 0.004, dtype=np.float32),
        "u10m_mean": np.full((2, ny, nx), 3.0, dtype=np.float32),
        "v10m_mean": np.full((2, ny, nx), -2.0, dtype=np.float32),
        "refc_mean": np.zeros((2, ny, nx), dtype=np.float32),
        "precip_accum_mean": np.zeros((2, ny, nx), dtype=np.float32),
    }
    return _FakeH5File(data, {"dx": np.float32(2000.0)})


def _make_station_rows(prefix: str, count: int, lat0: float, lon0: float) -> list[dict]:
    rows: list[dict] = []
    for i in range(count):
        lat = lat0 + 0.01 * (i % 5)
        lon = lon0 + 0.01 * (i // 5)
        rows.append(
            {
                "station_id": f"{prefix}{i:03d}",
                "type": "T2m",
                "lat": lat,
                "lon": lon,
                "value": 275.5,
                "time_s": 0.0,
            }
        )
    return rows


class TestScoreMadisMissingWarning(unittest.TestCase):
    def _run_scorer(
        self,
        swob_rows: list[dict],
        madis_rows: list[dict],
    ) -> tuple[int, str, dict]:
        fake_h5 = _make_synthetic_forecast()

        fake_h5py = types.ModuleType("h5py")
        fake_h5py.File = lambda *a, **kw: fake_h5  # type: ignore[attr-defined]

        fake_scipy = types.ModuleType("scipy")
        fake_ndimage = types.ModuleType("scipy.ndimage")
        fake_ndimage.distance_transform_edt = lambda mask: np.zeros_like(mask, dtype=np.float32)  # type: ignore[attr-defined]
        fake_spatial = types.ModuleType("scipy.spatial")
        fake_spatial.cKDTree = _FakeKDTree  # type: ignore[attr-defined]
        fake_scipy.ndimage = fake_ndimage  # type: ignore[attr-defined]
        fake_scipy.spatial = fake_spatial  # type: ignore[attr-defined]

        fake_fetch_obs = types.ModuleType("fetch_obs")
        fake_fetch_obs.fetch_eccc_swob = lambda *a, **kw: list(swob_rows)  # type: ignore[attr-defined]
        fake_fetch_obs.fetch_madis_obs = lambda *a, **kw: list(madis_rows)  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_json = root / "scorecard.json"
            out_png = root / "dashboard.png"
            argv = [
                "colab_v53_score_vs_hrrr.py",
                "--repo-root",
                str(REPO_ROOT),
                "--forecast-nc",
                str(root / "dummy.nc"),
                "--init-utc",
                "2026-12-05T03:00:00Z",
                "--domain",
                "hrrr_conus_2km",
                "--leads",
                "3",
                "--cache-dir",
                str(root / "cache"),
                "--out-json",
                str(out_json),
                "--out-png",
                str(out_png),
            ]
            buf = io.StringIO()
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
                mock.patch.object(score_mod, "read_hrrr_vars", return_value=None),
                mock.patch.object(score_mod, "read_rrfs_vars", return_value=None),
                mock.patch.object(score_mod, "fetch_mrms_field", return_value=None),
                mock.patch.object(score_mod, "plot_dashboard", return_value=None),
                contextlib.redirect_stdout(buf),
            ):
                rc = score_mod.main()
            scorecard = json.loads(out_json.read_text(encoding="utf-8"))
            return rc, buf.getvalue(), scorecard

    def test_madis_zero_with_swob_warns_and_sets_flag(self) -> None:
        swob = _make_station_rows("CA", 25, 46.5, -90.0)
        rc, out, sc = self._run_scorer(swob_rows=swob, madis_rows=[])
        self.assertEqual(rc, 0)
        self.assertIn("[WARN]", out)
        self.assertIn("0 US MADIS", out)
        self.assertIn("SWOB rows=25", out)
        self.assertIn("f003", sc["surface"])
        self.assertIs(sc["surface"]["f003"]["us_madis_missing"], True)

    def test_madis_zero_with_no_rows_still_warns(self) -> None:
        rc, out, sc = self._run_scorer(swob_rows=[], madis_rows=[])
        self.assertEqual(rc, 0)
        self.assertIn("[WARN]", out)
        self.assertIn("0 US MADIS", out)
        self.assertIn("SWOB rows=0", out)
        self.assertNotIn("f003", sc["surface"])

    def test_madis_present_does_not_warn_and_clears_flag(self) -> None:
        swob = _make_station_rows("CA", 5, 46.5, -90.0)
        madis = _make_station_rows("US", 25, 40.0, -92.0)
        rc, out, sc = self._run_scorer(swob_rows=swob, madis_rows=madis)
        self.assertEqual(rc, 0)
        self.assertNotIn("[WARN]", out)
        self.assertIn("f003", sc["surface"])
        self.assertIs(sc["surface"]["f003"]["us_madis_missing"], False)

    def test_plot_dashboard_accepts_us_madis_missing_field(self) -> None:
        sc = {
            "meta": {"domain": "hrrr_conus_2km", "init_utc": "2026-12-05T03:00:00Z"},
            "radar": {},
            "qpf": {},
            "surface": {
                "f003": {
                    "valid_utc": "06Z",
                    "echo_only": True,
                    "us_madis_missing": True,
                    "T2m": {"echo": {"rmse": 1.4, "bias": 0.1}, "hrrr": None},
                    "Q2m": {"echo": {"rmse": 0.5, "bias": 0.0}, "hrrr": None},
                    "U10m": {"echo": {"rmse": 1.8, "bias": 0.0}, "hrrr": None},
                    "V10m": {"echo": {"rmse": 1.7, "bias": 0.0}, "hrrr": None},
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "dash.png"
            score_mod.plot_dashboard(sc, out_png)
            self.assertTrue(out_png.exists())
            self.assertGreater(out_png.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
