"""Offline analytical unit tests for ECHO's 4-Regime Blind Verification Suite (prep/verify_suite.py)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PREP_DIR = REPO_ROOT / "prep"
sys.path.insert(0, str(PREP_DIR))

import verify_suite


class TestVerifySuite(unittest.TestCase):
    def test_exact_fss_fbi_and_rmse_bias_identities(self) -> None:
        obs = np.full((32, 32), -10.0, dtype=np.float32)
        obs[10:20, 10:20] = 45.0
        # Identical forecast -> exact FSS = 1.0, FBI = 1.0
        perfect = verify_suite.compute_fss_fbi(obs, obs, thresh=35.0, radius_km=20.0, dx_km=2.0)
        self.assertAlmostEqual(perfect["fss"], 1.0, places=6)
        self.assertAlmostEqual(perfect["fbi"], 1.0, places=6)

        # 2x larger area -> exact FBI = 2.0, FSS < 1.0
        big = np.full((32, 32), -10.0, dtype=np.float32)
        big[10:20, 5:25] = 45.0
        st_big = verify_suite.compute_fss_fbi(big, obs, thresh=35.0, radius_km=10.0, dx_km=2.0)
        self.assertAlmostEqual(st_big["fbi"], 2.0, places=6)
        self.assertTrue(0.5 < st_big["fss"] < 1.0)

        # Analytical RMSE & Bias: constant +2.5 K error on valid mask -> RMSE=2.5, Bias=+2.5
        t_obs = np.full((16, 16), 280.0, dtype=np.float64)
        t_fcst = t_obs + 2.5
        mask = np.ones((16, 16), dtype=bool)
        mask[0, :] = False
        t_fcst[0, :] = 999.0  # Masked out -> must not contaminate score
        rb = verify_suite.compute_rmse_bias(t_fcst, t_obs, mask=mask)
        self.assertAlmostEqual(rb["rmse"], 2.5, places=6)
        self.assertAlmostEqual(rb["bias"], 2.5, places=6)
        self.assertEqual(int(rb["n"]), 240)

    def test_exact_2d_phase_shift_recovery(self) -> None:
        # 80x80 grid at dx=dy=2 km; place Gaussian MCS core at (36, 48)
        yy, xx = np.mgrid[0:80, 0:80].astype(np.float64)
        obs = 55.0 * np.exp(-((yy - 36.0) ** 2 + (xx - 48.0) ** 2) / (2.0 * 6.0 ** 2))
        # Displace forecast by (-40 km, +20 km) = (-20 cells in x, +10 cells in y)
        fcst = np.roll(obs, shift=(10, -20), axis=(0, 1))
        sh = verify_suite.compute_phase_shift_km(fcst, obs, dx_km=2.0, thresh=20.0)
        self.assertAlmostEqual(sh["dx_km"], -40.0, places=5)
        self.assertAlmostEqual(sh["dy_km"], +20.0, places=5)
        self.assertAlmostEqual(sh["peak_corr"], 1.0, places=5)

    def test_all_four_regimes_scorecard_and_cli(self) -> None:
        yy, xx = np.mgrid[0:48, 0:48].astype(np.float64)
        storm = 52.0 * np.exp(-((yy - 24.0) ** 2 + (xx - 24.0) ** 2) / (2.0 * 5.0 ** 2))
        storm_shifted = np.roll(storm, shift=(5, -10), axis=(0, 1))  # (-20 km, +10 km) at 2 km
        base_2d = np.full((48, 48), 285.0)

        reports = [
            verify_suite.score_regime(
                "southern_plains_severe",
                {"ECHO": {"dbz": storm, "uh": storm, "t2m": base_2d + 0.5, "q2m": base_2d * 1e-5, "u10m": base_2d * 0.01},
                 "HRRR": {"dbz": storm_shifted, "uh": storm_shifted, "t2m": base_2d + 1.5, "q2m": base_2d * 1e-5, "u10m": base_2d * 0.01}},
                {"dbz": storm, "uh": storm, "t2m": base_2d, "q2m": base_2d * 1e-5, "u10m": base_2d * 0.01},
                dx_km=2.0,
            ),
            verify_suite.score_regime(
                "great_lakes_les",
                {"ECHO": {"dbz": storm, "swe": base_2d * 0.01, "qpf": base_2d * 0.01, "t2m_shore": base_2d + 0.4}},
                {"dbz": storm, "swe": base_2d * 0.01, "qpf": base_2d * 0.01, "t2m_shore": base_2d},
                dx_km=2.0,
            ),
            verify_suite.score_regime(
                "continental_72h_synoptic",
                {"ECHO": {k: base_2d + 1.0 for k in ("z500", "t500", "uv500", "psfc", "t2m", "q2m", "uv10m")}},
                {k: base_2d for k in ("z500", "t500", "uv500", "psfc", "t2m", "q2m", "uv10m")},
                dx_km=2.0,
            ),
            verify_suite.score_regime(
                "warm_season_mcs",
                {"ECHO": {"dbz": storm_shifted, "t2m_coldpool": base_2d - 1.0}},
                {"dbz": storm, "t2m_coldpool": base_2d},
                dx_km=2.0,
            ),
        ]
        self.assertAlmostEqual(reports[0]["models"]["ECHO"]["fss20_ge35"], 1.0, places=6)
        self.assertLess(reports[0]["models"]["HRRR"]["fss20_ge35"], 1.0)
        self.assertAlmostEqual(reports[1]["models"]["ECHO"]["t2m_shore_rmse"], 0.4, places=6)
        self.assertAlmostEqual(reports[2]["models"]["ECHO"]["psfc_rmse"], 1.0, places=6)
        self.assertAlmostEqual(reports[3]["models"]["ECHO"]["phase_dx_km"], -20.0, places=5)
        self.assertAlmostEqual(reports[3]["models"]["ECHO"]["phase_dy_km"], +10.0, places=5)

        md = verify_suite.format_markdown_scorecard(reports)
        for rname in verify_suite.REGIME_SPECS:
            self.assertIn(rname, md)

        # CLI --input-json -> --out-json & --out-md roundtrip
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "in.json"
            out_j = Path(td) / "out.json"
            out_m = Path(td) / "out.md"
            payload = [{
                "regime": "warm_season_mcs",
                "dx_km": 2.0,
                "obs": {"dbz": storm.tolist(), "t2m_coldpool": base_2d.tolist()},
                "models": {"ECHO": {"dbz": storm_shifted.tolist(), "t2m_coldpool": (base_2d - 0.5).tolist()}},
            }]
            in_p.write_text(json.dumps(payload), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(PREP_DIR / "verify_suite.py"), "--input-json", str(in_p),
                 "--out-json", str(out_j), "--out-md", str(out_m)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("warm_season_mcs", proc.stdout)
            saved = json.loads(out_j.read_text(encoding="utf-8"))
            self.assertAlmostEqual(saved[0]["models"]["ECHO"]["phase_dx_km"], -20.0, places=5)
            self.assertTrue(out_m.exists() and "phase_dx_km" in out_m.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
