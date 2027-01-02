#!/usr/bin/env python3
"""Unit and end-to-end tests for scripts/export_echo_mp4s.py."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import export_echo_mp4s as mod  # noqa: E402


# =============================================================================
# Minimal Pure-Python NetCDF-3 Classic Writer (so tests run with zero NetCDF deps)
# =============================================================================

def _pad4(b: bytes) -> bytes:
    rem = len(b) % 4
    return b + (b"\x00" * (4 - rem) if rem else b"")


def _nc3_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack(">I", len(raw)) + _pad4(raw)


def _nc3_attrs(attrs: dict[str, object]) -> bytes:
    if not attrs:
        return struct.pack(">II", 0, 0)
    parts = [struct.pack(">II", 12, len(attrs))]
    for name, val in attrs.items():
        parts.append(_nc3_str(name))
        if isinstance(val, str):
            raw = val.encode("utf-8")
            parts.append(struct.pack(">II", 2, len(raw)) + _pad4(raw))
        else:
            parts.append(struct.pack(">II", 6, 1) + struct.pack(">d", float(val)))
    return b"".join(parts)


def write_synthetic_nc3(
    path: Path,
    *,
    dims: dict[str, int],
    global_attrs: dict[str, object],
    variables: dict[str, tuple[tuple[str, ...], np.ndarray, dict[str, object]]],
) -> None:
    """Write a standard NetCDF-3 Classic (CDF\\x01) file with fixed-size dimensions."""
    dim_names = list(dims.keys())
    dim_id_map = {n: i for i, n in enumerate(dim_names)}

    # Build header with placeholder offsets first, then patch exact offsets
    header_prefix = bytearray()
    header_prefix.extend(b"CDF\x01")
    header_prefix.extend(struct.pack(">I", 0))  # numrecs = 0 (all fixed dims)
    header_prefix.extend(struct.pack(">II", 10, len(dim_names)))
    for dn in dim_names:
        header_prefix.extend(_nc3_str(dn))
        header_prefix.extend(struct.pack(">I", int(dims[dn])))
    header_prefix.extend(_nc3_attrs(global_attrs))

    var_names = list(variables.keys())
    var_metas: list[tuple[str, list[int], dict[str, object], int, bytes]] = []
    for vn in var_names:
        vdims, arr, vattrs = variables[vn]
        a = np.asarray(arr)
        if a.dtype == np.float64:
            nc_type = 6
            raw = a.astype(">f8").tobytes()
        else:
            nc_type = 5
            raw = a.astype(">f4").tobytes()
        raw_padded = _pad4(raw)
        var_metas.append((vn, [dim_id_map[d] for d in vdims], vattrs, nc_type, raw_padded))

    def _build_var_list(offsets: list[int]) -> bytes:
        out = bytearray(struct.pack(">II", 11, len(var_metas)))
        for (vn, dids, vattrs, nc_type, raw_padded), off in zip(var_metas, offsets):
            out.extend(_nc3_str(vn))
            out.extend(struct.pack(">I", len(dids)))
            for did in dids:
                out.extend(struct.pack(">I", did))
            out.extend(_nc3_attrs(vattrs))
            out.extend(struct.pack(">III", nc_type, len(raw_padded), off))
        return bytes(out)

    dummy_vl = _build_var_list([0] * len(var_metas))
    data_start = len(header_prefix) + len(dummy_vl)
    offsets: list[int] = []
    cur = data_start
    for _, _, _, _, raw_padded in var_metas:
        offsets.append(cur)
        cur += len(raw_padded)

    final_bytes = bytes(header_prefix) + _build_var_list(offsets) + b"".join(m[4] for m in var_metas)
    path.write_bytes(final_bytes)


def make_synthetic_forecast_nc(
    path: Path,
    *,
    nt: int = 3,
    ny: int = 40,
    nx: int = 56,
    include_uh: bool = True,
    include_ir13: bool = True,
    q_in_g_per_kg: bool = False,
) -> Path:
    """Create a realistic synthetic ECHO Southern Plains forecast NetCDF file."""
    lats = np.linspace(29.0, 38.0, ny, dtype=np.float32)
    lons = np.linspace(-103.0, -90.0, nx, dtype=np.float32)
    lon2, lat2 = np.meshgrid(lons, lats)
    h_topo = np.clip(((-95.0 - lon2) * 120.0), 0.0, 1400.0).astype(np.float32)
    land_mask = np.where((lat2 < 30.2) & (lon2 > -96.0), 0.0, 1.0).astype(np.float32)

    times_s = np.arange(nt, dtype=np.float64) * 3600.0
    t2m = np.empty((nt, ny, nx), dtype=np.float32)
    q2m = np.empty((nt, ny, nx), dtype=np.float32)
    dbz = np.empty((nt, ny, nx), dtype=np.float32)
    uh = np.empty((nt, ny, nx), dtype=np.float32)
    bt_ir103 = np.empty((nt, ny, nx), dtype=np.float32)

    for ti in range(nt):
        # Warm moist sector east of dryline (-99 deg), cooler dry air west
        t_c = 22.0 + 2.5 * ti - 0.8 * (lat2 - 33.0) + 0.4 * (lon2 + 97.0)
        t2m[ti] = t_c + 273.15
        q_kg = np.where(lon2 > -99.0 + 0.4 * ti, 0.0145, 0.0045).astype(np.float32)
        q2m[ti] = q_kg * 1000.0 if q_in_g_per_kg else q_kg
        # Supercell tracking NE across TX/OK
        cx = -98.0 + 1.2 * ti
        cy = 32.5 + 0.8 * ti
        r2 = (lon2 - cx) ** 2 + (lat2 - cy) ** 2
        dbz[ti] = np.clip(62.0 * np.exp(-r2 / 0.85) - 4.0, -10.0, 68.0).astype(np.float32)
        uh[ti] = np.clip(195.0 * np.exp(-r2 / 0.25), 0.0, 220.0).astype(np.float32)
        # Simulated 10.3 um Clean IR BT [K]: warm clear ground (~294 K) + cold overshooting anvil (~204 K)
        bt_ir103[ti] = np.clip(294.0 - 90.0 * np.exp(-r2 / 1.4), 195.0, 305.0).astype(np.float32)

    variables: dict[str, tuple[tuple[str, ...], np.ndarray, dict[str, object]]] = {
        "time_s": (("time",), times_s, {"units": "seconds since init"}),
        "lat": (("y", "x"), lat2, {"units": "degrees_north"}),
        "lon": (("y", "x"), lon2, {"units": "degrees_east"}),
        "h_topo": (("y", "x"), h_topo, {"units": "m"}),
        "land_mask": (("y", "x"), land_mask, {"units": "1"}),
        "t2m_mean": (("time", "y", "x"), t2m, {"units": "K"}),
        "q2m_mean": (("time", "y", "x"), q2m, {"units": "g kg-1" if q_in_g_per_kg else "kg kg-1"}),
        "dbz_comp_mean": (("time", "y", "x"), dbz, {"units": "dBZ"}),
    }
    if include_uh:
        variables["uh_2_5_mean"] = (("time", "y", "x"), uh, {"units": "m2 s-2"})
    if include_ir13:
        variables["bt_ir103_mean"] = (("time", "y", "x"), bt_ir103, {"units": "K"})

    write_synthetic_nc3(
        path,
        dims={"time": nt, "y": ny, "x": nx},
        global_attrs={"valid_time_init_utc": "2026-12-05T18:00:00Z", "p_sfc_ref": 101325.0},
        variables=variables,
    )
    return path


# =============================================================================
# Test Cases
# =============================================================================

class TestExportEchoMP4s(unittest.TestCase):
    _stub_ffmpeg_tmp: tempfile.TemporaryDirectory[str] | None = None
    _orig_ffmpeg_env: str | None = None

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # Use real ffmpeg whenever available; inside isolated/sandboxed test runners
        # without ffmpeg on PATH, install a strict RGB24-pipe -> ISO-BMFF H.264 stub.
        if mod.find_ffmpeg_exe() is None:
            import os

            cls._orig_ffmpeg_env = os.environ.get("FFMPEG_BIN")
            cls._stub_ffmpeg_tmp = tempfile.TemporaryDirectory()
            stub_path = Path(cls._stub_ffmpeg_tmp.name) / "ffmpeg"
            stub_code = (
                f"#!{sys.executable}\n"
                "import struct, sys\n"
                "args = sys.argv[1:]\n"
                "if '-f' in args and 'null' in args:\n"
                "    idx = args.index('-i')\n"
                "    data = open(args[idx + 1], 'rb').read()\n"
                "    assert data[4:8] == b'ftyp' and b'moov' in data and b'avc1' in data\n"
                "    sys.exit(0)\n"
                "sz = args[args.index('-s') + 1]\n"
                "w, h = [int(v) for v in sz.split('x')]\n"
                "assert w % 2 == 0 and h % 2 == 0\n"
                "raw = sys.stdin.buffer.read()\n"
                "frame_bytes = w * h * 3\n"
                "assert len(raw) > 0 and len(raw) % frame_bytes == 0\n"
                "out_path = args[-1]\n"
                "ftyp = struct.pack('>I4s4sI4s', 20, b'ftyp', b'isom', 512, b'avc1')\n"
                "moov_body = b'avc1' + struct.pack('>III', w, h, len(raw) // frame_bytes) + (b'\\x00' * 4096)\n"
                "moov = struct.pack('>I4s', 8 + len(moov_body), b'moov') + moov_body\n"
                "mdat_body = raw[:4096]\n"
                "mdat = struct.pack('>I4s', 8 + len(mdat_body), b'mdat') + mdat_body\n"
                "open(out_path, 'wb').write(ftyp + moov + mdat)\n"
            )
            stub_path.write_text(stub_code, encoding="utf-8")
            stub_path.chmod(0o755)
            os.environ["FFMPEG_BIN"] = str(stub_path)

    @classmethod
    def tearDownClass(cls) -> None:
        import os

        if cls._stub_ffmpeg_tmp is not None:
            if cls._orig_ffmpeg_env is None:
                os.environ.pop("FFMPEG_BIN", None)
            else:
                os.environ["FFMPEG_BIN"] = cls._orig_ffmpeg_env
            cls._stub_ffmpeg_tmp.cleanup()
            cls._stub_ffmpeg_tmp = None
        super().tearDownClass()
    def test_bolton_td2m_accuracy_and_units(self) -> None:
        # 1. Exact saturation at T = 20 C, p = 1013.25 hPa:
        #    e_s(20 C) = 6.112 * exp(17.67 * 20 / 263.5) = 23.369 hPa
        #    w_s = 0.62198 * e_s / (p - e_s) = 0.014681 -> q_s = w_s / (1 + w_s) = 0.014469 kg/kg
        p_pa = np.array([[101325.0, 101325.0]], dtype=np.float32)
        q_kg = np.array([[0.014469, 0.007568]], dtype=np.float32)  # 20 C sat & ~10 C dewpoint
        t_k = np.array([[293.15, 303.15]], dtype=np.float32)

        td_from_kg = mod.compute_td2m_bolton_k(q_kg, p_pa, t2m_k=t_k, q_units="kg kg-1")
        td_from_g = mod.compute_td2m_bolton_k(q_kg * 1000.0, p_pa, t2m_k=t_k, q_units="g/kg")
        td_auto_g = mod.compute_td2m_bolton_k(q_kg * 1000.0, p_pa, t2m_k=t_k)

        np.testing.assert_allclose(td_from_kg - 273.15, [[20.0, 10.0]], atol=0.10)
        np.testing.assert_allclose(td_from_kg, td_from_g, atol=1.0e-4)
        np.testing.assert_allclose(td_from_kg, td_auto_g, atol=1.0e-4)

        # 2. Supersaturation clamp: Td must never exceed T2m
        td_sup = mod.compute_td2m_bolton_k(np.array([[0.025]]), np.array([[101325.0]]), t2m_k=np.array([[290.0]]))
        self.assertLessEqual(float(td_sup[0, 0]), 290.0 + 1.0e-5)

        # 3. Elevation hypsometric pressure effect: Denver (1600 m) has lower p_sfc -> lower Td for same q
        p_denver = mod.estimate_psfc_pa_from_topo(np.array([[1600.0]]), (1, 1))
        self.assertAlmostEqual(float(p_denver[0, 0]), 83530.0, delta=600.0)
        td_sl = mod.compute_td2m_bolton_k(np.array([[0.010]]), np.array([[101325.0]]))
        td_dn = mod.compute_td2m_bolton_k(np.array([[0.010]]), p_denver)
        self.assertGreater(float(td_sl[0, 0] - td_dn[0, 0]), 2.0)

    def test_mesonet_colormaps_exact_anchors(self) -> None:
        # Dewpoint 59.9 F (green) -> 60.0 F (teal) severe-weather moisture jump from mesonet presets.rs
        lo, hi = mod.MESONET_DEWPOINT_DOMAIN_F
        c59 = mod.CMAP_MESONET_DEWPOINT((59.8 - lo) / (hi - lo))
        c60 = mod.CMAP_MESONET_DEWPOINT((60.2 - lo) / (hi - lo))
        # At 59.8 F green dominates blue; at 60.2 F blue overtakes green
        self.assertGreater(c59[1], c59[2])
        self.assertGreater(c60[2], c60[1])

        # Temp freezing transition (-1 C cyan-blue -> +1 C green)
        tlo, thi = mod.MESONET_TEMP_DOMAIN_C
        c_neg = mod.CMAP_MESONET_TEMP((-1.5 - tlo) / (thi - tlo))
        c_pos = mod.CMAP_MESONET_TEMP((1.5 - tlo) / (thi - tlo))
        self.assertGreater(c_neg[2], c_neg[1])
        self.assertGreater(c_pos[1], c_pos[2])

        # Reflectivity endpoints match mesonet presets.rs
        r0 = tuple(int(round(v * 255)) for v in mod.CMAP_MESONET_REFL(0.0)[:3])
        r1 = tuple(int(round(v * 255)) for v in mod.CMAP_MESONET_REFL(1.0)[:3])
        self.assertEqual(r0, (4, 233, 231))
        self.assertEqual(r1, (253, 253, 253))

        # Exact Mesonet IR Band 13 endpoints & key convective enhancement anchors (180..320 K)
        ilo, ihi = mod.MESONET_IR_DOMAIN_K
        self.assertEqual((ilo, ihi), (180.0, 320.0))
        ir0 = tuple(int(round(v * 255)) for v in mod.CMAP_MESONET_IR(0.0)[:3])
        ir1 = tuple(int(round(v * 255)) for v in mod.CMAP_MESONET_IR(1.0)[:3])
        self.assertEqual(ir0, (255, 255, 255))  # 180 K overshooting top white
        self.assertEqual(ir1, (10, 10, 10))     # 320 K hot ground dark
        # -64 C (209.15 K) bright convective red (235, 40, 20)
        c_m64 = mod.CMAP_MESONET_IR(((-64.0 + 273.15) - ilo) / (ihi - ilo))
        self.assertGreater(c_m64[0], 0.85)
        self.assertLess(c_m64[2], 0.15)

    def test_goes_planck_bt_and_abi_fixed_grid_projection(self) -> None:
        # Real GOES-19 ABI Band 13 Planck constants
        fk1, fk2, bc1, bc2 = 10803.3, 1392.74, 0.0755, 0.99975
        rad = np.array([[10.0, 50.0, 100.0, 0.0, -5.0, np.nan]], dtype=np.float64)
        bt = mod.planck_radiance_to_bt_k(rad, fk1, fk2, bc1, bc2)
        # Higher radiance -> warmer brightness temperature in physical ~195..305 K range
        self.assertTrue(190.0 < float(bt[0, 0]) < 210.0)
        self.assertTrue(250.0 < float(bt[0, 1]) < 268.0)
        self.assertTrue(290.0 < float(bt[0, 2]) < 305.0)
        self.assertTrue(np.isnan(bt[0, 3]) and np.isnan(bt[0, 4]) and np.isnan(bt[0, 5]))

        # Geostationary projection sanity: nadir (0 N, -75 W) -> (x=0, y=0, visible=True); antipode invisible
        proj = {
            "perspective_point_height": 35786023.0,
            "semi_major_axis": 6378137.0,
            "semi_minor_axis": 6356752.31414,
            "longitude_of_projection_origin": -75.0,
            "sweep_angle_axis": "x",
        }
        x_r, y_r, vis = mod.goes_latlon_to_abi_xy(np.array([0.0, 32.78, 0.0]), np.array([-75.0, -96.80, 105.0]), proj)
        self.assertAlmostEqual(float(x_r[0]), 0.0, places=6)
        self.assertAlmostEqual(float(y_r[0]), 0.0, places=6)
        self.assertTrue(bool(vis[0]) and bool(vis[1]))
        self.assertFalse(bool(vis[2]))
        # Dallas (32.78 N, -96.80 W) is NW of nadir -> x < 0, y > 0
        self.assertLess(float(x_r[1]), 0.0)
        self.assertGreater(float(y_r[1]), 0.0)

        # Bilinear sampling on synthetic GOES ABI fixed grid (x ascending, y descending)
        gx = np.linspace(-0.10, 0.04, 141)
        gy = np.linspace(0.13, 0.04, 91)  # descending top-to-bottom like real ABI L1b!
        xx, yy = np.meshgrid(gx, gy)
        bt_grid = (260.0 + 100.0 * xx - 50.0 * yy).astype(np.float32)
        goes_data = {"x_rad": gx, "y_rad": gy, "bt_k": bt_grid, "proj": proj}
        sampled = mod.sample_goes_abi_to_latlon(goes_data, np.array([[32.78, 0.0]]), np.array([[-96.80, 105.0]]))
        exp_dal = 260.0 + 100.0 * float(x_r[1]) - 50.0 * float(y_r[1])
        self.assertAlmostEqual(float(sampled[0, 0]), exp_dal, places=3)
        self.assertTrue(np.isnan(sampled[0, 1]))

    def test_spc_geojson_bbox_colors_and_fallback(self) -> None:
        gj = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"LABEL": "SLGT", "DN": 4},
                    "geometry": {"type": "Polygon", "coordinates": [[[-100, 31], [-93, 31], [-93, 36], [-100, 36], [-100, 31]]]},
                },
                {
                    "type": "Feature",
                    "properties": {"LABEL": "ENH", "DN": 5},
                    "geometry": {"type": "Polygon", "coordinates": [[[-98, 32], [-95, 32], [-95, 34.5], [-98, 34.5], [-98, 32]]]},
                },
            ],
        }
        feats = mod.parse_spc_outlook_features(gj)
        self.assertEqual([f["label"] for f in feats], ["SLGT", "ENH"])
        self.assertEqual(feats[0]["color"], "#FFE600")
        self.assertEqual(feats[1]["color"], "#FF9900")

        dom = (-125.0, -68.0, 24.0, 50.0)
        res = mod.compute_spc_aoi_bbox(feats, dom)
        self.assertIsNotNone(res)
        assert res is not None
        bbox, lbl = res
        self.assertEqual(lbl, "SPC Day 1 ENH")
        # Must encompass ENH polygon with padding
        self.assertLess(bbox[0], -98.0)
        self.assertGreater(bbox[1], -95.0)
        self.assertLess(bbox[2], 32.0)
        self.assertGreater(bbox[3], 34.5)

        # Fallback when no SPC features exist -> auto peak convective activity bbox
        lats = np.linspace(25.0, 48.0, 40)
        lons = np.linspace(-110.0, -80.0, 50)
        lon2, lat2 = np.meshgrid(lons, lats)
        act = np.exp(-((lon2 + 95.0) ** 2 + (lat2 - 35.0) ** 2) / 1.5) * 60.0
        tag, lbl_fb, bbox_fb = mod.resolve_zoom_spec("spc", lat2, lon2, [], act)
        self.assertEqual(tag, "spc")
        self.assertIn("No SPC Risk", lbl_fb)
        self.assertTrue(bbox_fb[0] < -95.0 < bbox_fb[1])
        self.assertTrue(bbox_fb[2] < 35.0 < bbox_fb[3])

    def test_spc_reports_csv_utc_rollover(self) -> None:
        csv_txt = "\n".join([
            "Time,F_Scale,Location,County,State,Lat,Lon,Comments",
            "2038,UNK,3 E Nacogdoches,Nacogdoches,TX,31.60,-94.60,EF2 tornado",
            "0115,UNK,2 N Shreveport,Caddo,LA,32.55,-93.75,After midnight UTC",
            "Time,Size,Location,County,State,Lat,Lon,Comments",
            "2110,175,4 W Tyler,Smith,TX,32.35,-95.35,Golf ball hail",
            "Time,Speed,Location,County,State,Lat,Lon,Comments",
            "2200,65,5 S Dallas,Dallas,TX,32.70,-96.80,Trees down",
        ])
        spc_dt = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
        rpts = mod.parse_spc_reports_csv(csv_txt, spc_dt)
        self.assertEqual(len(rpts), 4)
        self.assertEqual([r["kind"] for r in rpts], ["torn", "torn", "hail", "wind"])
        # 2038Z is on Dec 5; 0115Z rolls over to Dec 6!
        self.assertEqual(rpts[0]["utc"], datetime(2026, 12, 5, 20, 38, tzinfo=timezone.utc))
        self.assertEqual(rpts[1]["utc"], datetime(2026, 12, 6, 1, 15, tzinfo=timezone.utc))

    def test_rtma_and_mrms_regridding_and_fss(self) -> None:
        # Synthetic RTMA LCC grid matching official NDFD 2.5 km projection
        rtma_grid = {
            "r_earth": 6371200.0, "nx": 120, "ny": 100,
            "la1": 28.0, "lo1": -102.0, "lad": 25.0, "lov": -95.0,
            "dx": 10000.0, "dy": 10000.0, "latin1": 25.0, "latin2": 25.0,
        }
        proj = mod.LambertConformal(25.0, -95.0, 25.0, 25.0, r_earth=6371200.0)
        x0, y0 = proj.latlon_to_xy(np.array([28.0]), np.array([-102.0]))
        jj, ii = np.meshgrid(np.arange(100), np.arange(120), indexing="ij")
        # Linear field in grid indices -> bilinear interpolation must be exact
        vals = (270.0 + 0.1 * ii + 0.2 * jj).astype(np.float32)

        q_lat = np.array([[32.0, 65.0]], dtype=np.float64)  # 65 N is outside RTMA grid
        q_lon = np.array([[-96.0, -96.0]], dtype=np.float64)
        sampled = mod.sample_rtma_to_latlon(rtma_grid, vals, q_lat, q_lon)
        qx, qy = proj.latlon_to_xy(np.array([32.0]), np.array([-96.0]))
        expected = 270.0 + 0.1 * ((float(qx[0]) - float(x0[0])) / 10000.0) + 0.2 * ((float(qy[0]) - float(y0[0])) / 10000.0)
        self.assertAlmostEqual(float(sampled[0, 0]), expected, places=3)
        self.assertTrue(np.isnan(sampled[0, 1]))  # Out-of-bounds cleanly NaN

        # MRMS local max-pooling preserves narrow 1-cell rotation peak
        mlat = np.linspace(30.0, 35.0, 501)  # 0.01 deg
        mlon = np.linspace(-100.0, -95.0, 501)
        mvals = np.zeros((501, 501), dtype=np.float32)
        mvals[251, 251] = 14.0  # narrow spike 1 cell offset from (32.5, -97.5)
        qlat2 = np.array([[32.50]])
        qlon2 = np.array([[-97.50]])
        pooled = mod.sample_regular_latlon(mlat, mlon, mvals, qlat2, qlon2, pool_max_radius=2)
        self.assertAlmostEqual(float(pooled[0, 0]), 14.0, places=4)

        # FSS check: identical fields -> 1.0, disjoint fields -> 0.0
        a = np.zeros((30, 30), dtype=np.float32)
        b = np.zeros((30, 30), dtype=np.float32)
        a[10:15, 10:15] = 45.0
        b[10:15, 10:15] = 45.0
        self.assertAlmostEqual(mod.compute_fss(a, b, 35.0, 10.0, 2.0), 1.0, places=6)
        b[:] = 0.0
        b[0:3, 0:3] = 45.0
        self.assertLess(mod.compute_fss(a, b, 35.0, 4.0, 2.0), 0.05)

    def test_spc_outlines_only_on_refl_and_uh(self) -> None:
        """Verify SPC Day 1 outlines are drawn ONLY on refl/uh and NOT on t2m/td2m."""
        lats = np.linspace(30.0, 36.0, 20, dtype=np.float32)
        lons = np.linspace(-100.0, -92.0, 24, dtype=np.float32)
        lon2, lat2 = np.meshgrid(lons, lats)
        vg = mod.ViewGrid("spc", "SPC Day 1 ENH", (-100.0, -92.0, 30.0, 36.0), lat2, lon2, {}, max_px=64)
        spc_feats = mod.parse_spc_outlook_features({
            "features": [{
                "properties": {"LABEL": "ENH", "DN": 5},
                "geometry": {"type": "Polygon", "coordinates": [[[-98, 32], [-94, 32], [-94, 34], [-98, 34], [-98, 32]]]},
            }]
        })
        field = np.full((vg.ny, vg.nx), 65.0, dtype=np.float32)

        # Render t2m & td2m with and without spc_feats -> must be pixel-identical (no SPC outlines on t2m/td2m!)
        for sfc_v in ("t2m", "td2m"):
            rgb_sfc_with = mod.render_comparison_frame(
                var_key=sfc_v, vg=vg, map_layers=[], spc_features=spc_feats, land_mask_view=None,
                echo_field=field, obs_field=field, obs_source_label="RTMA", lead_sec=3600.0,
                valid_utc=datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc), units="C", dpi=72,
            )
            rgb_sfc_without = mod.render_comparison_frame(
                var_key=sfc_v, vg=vg, map_layers=[], spc_features=[], land_mask_view=None,
                echo_field=field, obs_field=field, obs_source_label="RTMA", lead_sec=3600.0,
                valid_utc=datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc), units="C", dpi=72,
            )
            np.testing.assert_array_equal(rgb_sfc_with, rgb_sfc_without)

        # Render ir13 & ir13_sim with and without spc_feats -> MUST be pixel-identical (STRICT RULE: NO SPC outlines!)
        ir_field = np.full((vg.ny, vg.nx), -45.0, dtype=np.float32)
        for sd in (False, True):
            rgb_ir_with = mod.render_comparison_frame(
                var_key="ir13", vg=vg, map_layers=[], spc_features=spc_feats, land_mask_view=None,
                echo_field=ir_field, obs_field=ir_field, obs_source_label="GOES-19", lead_sec=3600.0,
                valid_utc=datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc), show_diff=sd, dpi=72,
            )
            rgb_ir_without = mod.render_comparison_frame(
                var_key="ir13", vg=vg, map_layers=[], spc_features=[], land_mask_view=None,
                echo_field=ir_field, obs_field=ir_field, obs_source_label="GOES-19", lead_sec=3600.0,
                valid_utc=datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc), show_diff=sd, dpi=72,
            )
            np.testing.assert_array_equal(rgb_ir_with, rgb_ir_without)

        rgb_ir_sim_with = mod.render_comparison_frame(
            var_key="ir13_sim", vg=vg, map_layers=[], spc_features=spc_feats, land_mask_view=None,
            echo_field=ir_field, obs_field=None, obs_source_label="SIM", lead_sec=3600.0,
            valid_utc=datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc), show_diff=True, dpi=72,
        )
        rgb_ir_sim_without = mod.render_comparison_frame(
            var_key="ir13_sim", vg=vg, map_layers=[], spc_features=[], land_mask_view=None,
            echo_field=ir_field, obs_field=None, obs_source_label="SIM", lead_sec=3600.0,
            valid_utc=datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc), show_diff=True, dpi=72,
        )
        np.testing.assert_array_equal(rgb_ir_sim_with, rgb_ir_sim_without)
        # Single-panel ir13_sim must remain compact single-panel width (< 2-panel ir13) even when show_diff=True
        rgb_ir_2p = mod.render_comparison_frame(
            var_key="ir13", vg=vg, map_layers=[], spc_features=[], land_mask_view=None,
            echo_field=ir_field, obs_field=ir_field, obs_source_label="GOES-19", lead_sec=3600.0,
            valid_utc=datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc), show_diff=False, dpi=72,
        )
        self.assertLess(rgb_ir_sim_without.shape[1], rgb_ir_2p.shape[1])

        # Render refl & uh with and without spc_feats -> MUST differ because SPC outline is drawn!
        for conv_v in ("refl", "uh"):
            rgb_conv_with = mod.render_comparison_frame(
                var_key=conv_v, vg=vg, map_layers=[], spc_features=spc_feats, land_mask_view=None,
                echo_field=field, obs_field=field, obs_source_label="MRMS", lead_sec=3600.0,
                valid_utc=datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc), dpi=72,
            )
            rgb_conv_without = mod.render_comparison_frame(
                var_key=conv_v, vg=vg, map_layers=[], spc_features=[], land_mask_view=None,
                echo_field=field, obs_field=field, obs_source_label="MRMS", lead_sec=3600.0,
                valid_utc=datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc), dpi=72,
            )
            self.assertGreater(int(np.sum(rgb_conv_with != rgb_conv_without)), 500)

    def test_header_and_title_text_zero_bounding_box_overlap(self) -> None:
        """Two-line stacked header on ir13_sim & narrow zooms guarantees zero text/axes bounding-box collision."""
        import matplotlib.pyplot as plt

        captured: list[tuple[str, str, list, list]] = []
        orig_fig_to_rgb = mod._fig_to_rgb

        def _inspect_fig_to_rgb(fig):
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            fig_w_px, fig_h_px = fig.canvas.get_width_height()
            hdr_boxes = []
            for txt in fig.texts:
                if txt.get_visible() and txt.get_text().strip():
                    bb = txt.get_window_extent(renderer)
                    hdr_boxes.append((txt.get_text(), bb))
                    # Must stay inside horizontal figure canvas bounds
                    self.assertGreaterEqual(bb.x0, -1.0, f"Header text clipped left: {txt.get_text()}")
                    self.assertLessEqual(bb.x1, fig_w_px + 2.0, f"Header text clipped right: {txt.get_text()}")
                    self.assertLessEqual(bb.y1, fig_h_px + 2.0, f"Header text clipped top: {txt.get_text()}")
            title_and_ax_boxes = []
            for ax in fig.axes:
                ax_bb = ax.get_window_extent(renderer)
                # Exclude horizontal colorbar axes (height < 0.08 * fig_h) from top-header check
                if ax_bb.height > 0.15 * fig_h_px:
                    title_and_ax_boxes.append(("ax_frame", ax_bb))
                    if ax.title.get_visible() and ax.title.get_text().strip():
                        title_and_ax_boxes.append((ax.title.get_text(), ax.title.get_window_extent(renderer)))
            captured.append((f"{fig_w_px}x{fig_h_px}", str(len(fig.axes)), hdr_boxes, title_and_ax_boxes))
            return orig_fig_to_rgb(fig)

        mod._fig_to_rgb = _inspect_fig_to_rgb  # type: ignore[assignment]
        try:
            lats = np.linspace(18.0, 68.0, 36, dtype=np.float32)
            lons = np.linspace(-156.0, -38.0, 48, dtype=np.float32)
            lon2, lat2 = np.meshgrid(lons, lats)
            zoom_cases = [
                ("spc", "SPC Day 1 ENH", (-101.33, -88.44, 30.14, 38.05)),
                ("full", "Full ECHO Domain", (-156.27, -37.73, 18.32, 68.76)),
                ("narrow", "Peak Activity (No SPC Risk)", (-99.0, -91.0, 29.0, 39.5)),
            ]
            for ztag, zlbl, zbbox in zoom_cases:
                vg = mod.ViewGrid(ztag, zlbl, zbbox, lat2, lon2, {}, max_px=64)
                fld = np.full((vg.ny, vg.nx), -20.0, dtype=np.float32)
                for vkey in ("ir13_sim", "ir13", "uh", "refl", "t2m", "td2m"):
                    captured.clear()
                    rgb = mod.render_comparison_frame(
                        var_key=vkey,
                        vg=vg,
                        map_layers=[],
                        spc_features=[],
                        land_mask_view=None,
                        echo_field=fld,
                        obs_field=None if vkey == "ir13_sim" else fld,
                        obs_source_label="GOES-19 (RadC)" if "ir" in vkey else "Mid-Level Rotation Track",
                        lead_sec=18 * 3600.0 + 1800.0,
                        valid_utc=datetime(2026, 12, 5, 21, 30, tzinfo=timezone.utc),
                        units="C",
                        dpi=150,
                    )
                    self.assertEqual(rgb.ndim, 3)
                    self.assertEqual(len(captured), 1)
                    _, _, hdr_boxes, title_and_ax_boxes = captured[0]
                    self.assertEqual(len(hdr_boxes), 2)
                    # Header texts must NEVER overlap each other horizontally & vertically!
                    (_, b0), (_, b1) = hdr_boxes
                    self.assertFalse(
                        b0.overlaps(b1),
                        f"Header overlap on var={vkey}, zoom={ztag}: {b0} vs {b1}",
                    )
                    # Header texts must NEVER collide with subplot titles or map axes frames!
                    for h_txt, h_bb in hdr_boxes:
                        for t_txt, t_bb in title_and_ax_boxes:
                            self.assertFalse(
                                h_bb.overlaps(t_bb),
                                f"Header '{h_txt}' overlapped '{t_txt}' on var={vkey}, zoom={ztag}: {h_bb} vs {t_bb}",
                            )
        finally:
            mod._fig_to_rgb = orig_fig_to_rgb  # type: ignore[assignment]
            plt.close("all")

    def test_end_to_end_synthetic_nc_to_mp4s_and_drive_autosave(self) -> None:
        ffmpeg_exe = mod.find_ffmpeg_exe()
        self.assertIsNotNone(ffmpeg_exe, "ffmpeg executable must be available to verify real H.264 MP4 export")

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            nc_path = make_synthetic_forecast_nc(td / "synthetic_echo.nc", nt=3, ny=32, nx=44, include_uh=True)
            out_dir = td / "out"
            cache_dir = td / "cache"
            drive_dir = td / "fake_drive"

            # Pre-seed SPC cache so offline test exercises real SPC zoom & report overlays
            spc_dir = cache_dir / "spc"
            spc_dir.mkdir(parents=True, exist_ok=True)
            (spc_dir / "day1otlk_20261205_cat.geojson").write_text(json.dumps({
                "type": "FeatureCollection",
                "features": [{
                    "type": "Feature",
                    "properties": {"LABEL": "ENH", "DN": 5},
                    "geometry": {"type": "Polygon", "coordinates": [[[-99, 31], [-94, 31], [-94, 35], [-99, 35], [-99, 31]]]},
                }],
            }))

            res = mod.export_echo_mp4s(
                forecast_nc=nc_path,
                out_dir=out_dir,
                cache_dir=cache_dir,
                vars_list=["t2m", "td2m", "refl", "uh", "ir13", "ir13_sim"],
                zooms_list=["spc", "full"],
                units="F",
                show_diff=True,
                fps=2.0,
                dpi=72,
                crf=23,
                drive_dir=str(drive_dir),
                offline=True,
                save_previews=True,
            )

            expected_names = [
                "t2m_vs_rtma_spc.mp4", "t2m_vs_rtma_full.mp4",
                "td2m_vs_rtma_spc.mp4", "td2m_vs_rtma_full.mp4",
                "refl_vs_mrms_spc.mp4", "refl_vs_mrms_full.mp4",
                "uh_tracks_vs_mrms_spc.mp4", "uh_tracks_vs_mrms_full.mp4",
                "ir13_vs_goes_spc.mp4", "ir13_vs_goes_full.mp4",
                "ir13_sim_spc.mp4", "ir13_sim_full.mp4",
            ]
            self.assertEqual(len(res["videos"]), len(expected_names))

            for fname in expected_names:
                mp4 = out_dir / fname
                self.assertTrue(mp4.exists(), f"Missing {fname}")
                raw = mp4.read_bytes()
                self.assertGreater(len(raw), 4096, f"{fname} unexpectedly small ({len(raw)} B)")
                # Valid ISO BMFF MP4 + H.264 (avc1) + faststart moov check
                self.assertEqual(raw[4:8], b"ftyp", f"{fname} missing MP4 ftyp header")
                self.assertIn(b"moov", raw, f"{fname} missing MP4 moov atom")
                self.assertIn(b"avc1", raw, f"{fname} missing H.264 avc1 codec box")
                # Immediate Google Drive auto-save check (both MP4 and preview PNG)
                drv_mp4 = drive_dir / fname
                drv_png = drive_dir / fname.replace(".mp4", ".png")
                self.assertTrue(drv_mp4.exists() and drv_mp4.stat().st_size == len(raw))
                self.assertTrue(drv_png.exists() and drv_png.stat().st_size > 1000)

            # Verify one MP4 decodes cleanly via ffmpeg null muxer
            chk = subprocess.run(
                [str(ffmpeg_exe), "-v", "error", "-i", str(out_dir / "refl_vs_mrms_spc.mp4"), "-f", "null", "-"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(chk.returncode, 0, f"ffmpeg decode check failed: {chk.stderr}")
            self.assertEqual(chk.stderr.strip(), "")

    def test_uh_graceful_fallback_without_uh_var(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            nc_path = make_synthetic_forecast_nc(td / "no_uh.nc", nt=2, ny=24, nx=32, include_uh=False, q_in_g_per_kg=True)
            res = mod.export_echo_mp4s(
                forecast_nc=nc_path,
                out_dir=td / "out",
                cache_dir=td / "cache",
                vars_list=["td2m", "uh"],
                zooms_list=["auto"],
                dpi=72,
                drive_dir="none",
                offline=True,
                save_previews=False,
            )
            self.assertEqual(len(res["videos"]), 2)
            for item in res["videos"]:
                p = Path(item["mp4"])
                self.assertTrue(p.exists() and p.stat().st_size > 2048)

    def test_ir13_gracefully_skipped_on_older_nc_without_bt_ir103(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            nc_path = make_synthetic_forecast_nc(td / "older_v533.nc", nt=2, ny=24, nx=32, include_ir13=False)
            res = mod.export_echo_mp4s(
                forecast_nc=nc_path,
                out_dir=td / "out",
                cache_dir=td / "cache",
                vars_list=None,  # Uses default ["t2m", "td2m", "refl", "uh", "ir13", "ir13_sim"]
                zooms_list=["full"],
                dpi=72,
                drive_dir="none",
                offline=True,
                save_previews=False,
            )
            exported_vars = [v["var"] for v in res["videos"]]
            self.assertEqual(exported_vars, ["t2m", "td2m", "refl", "uh"])

    def test_ir13_sim_solo_skips_goes_download_and_saves_to_drive(self) -> None:
        """Running --vars ir13_sim solo must NEVER fetch GOES-19 obs, produces valid H.264, and syncs to Drive."""
        ffmpeg_exe = mod.find_ffmpeg_exe()
        self.assertIsNotNone(ffmpeg_exe)

        orig_goes = mod.fetch_goes_ir13
        orig_spc_otlk = mod.fetch_spc_day1_outlook
        orig_spc_rpts = mod.fetch_spc_storm_reports

        def _forbid_goes(*_a, **_kw):
            raise AssertionError("fetch_goes_ir13 must NOT be called for solo ir13_sim!")

        mod.fetch_goes_ir13 = _forbid_goes  # type: ignore[assignment]
        mod.fetch_spc_day1_outlook = lambda *_a, **_kw: None  # type: ignore[assignment]
        mod.fetch_spc_storm_reports = lambda *_a, **_kw: []  # type: ignore[assignment]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                td = Path(tmp)
                nc_path = make_synthetic_forecast_nc(td / "sim_only.nc", nt=2, ny=24, nx=32, include_ir13=True)
                out_dir = td / "out"
                drive_dir = td / "fake_drive"
                res = mod.export_echo_mp4s(
                    forecast_nc=nc_path,
                    out_dir=out_dir,
                    cache_dir=td / "cache",
                    vars_list=["ir13_sim"],
                    zooms_list=["full"],
                    dpi=72,
                    crf=23,
                    drive_dir=str(drive_dir),
                    offline=False,  # Deliberately online to prove GOES fetch is skipped!
                    save_previews=True,
                )
                self.assertEqual(len(res["videos"]), 1)
                self.assertEqual(res["videos"][0]["var"], "ir13_sim")
                mp4 = out_dir / "ir13_sim_full.mp4"
                raw = mp4.read_bytes()
                self.assertGreater(len(raw), 4096)
                self.assertEqual(raw[4:8], b"ftyp")
                self.assertIn(b"avc1", raw)
                self.assertTrue((drive_dir / "ir13_sim_full.mp4").exists())
                self.assertTrue((drive_dir / "ir13_sim_full.png").exists())
                chk = subprocess.run(
                    [str(ffmpeg_exe), "-v", "error", "-i", str(mp4), "-f", "null", "-"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(chk.returncode, 0, f"ffmpeg decode failed: {chk.stderr}")
        finally:
            mod.fetch_goes_ir13 = orig_goes  # type: ignore[assignment]
            mod.fetch_spc_day1_outlook = orig_spc_otlk  # type: ignore[assignment]
            mod.fetch_spc_storm_reports = orig_spc_rpts  # type: ignore[assignment]

    def test_dual_cadence_15min_subhourly_and_hourly_mp4s(self) -> None:
        """15-min subhourly NetCDF drives refl/t2m/td2m/pwat/gust at 4x cadence while ir13_sim stays hourly."""
        ffmpeg_exe = mod.find_ffmpeg_exe()
        if ffmpeg_exe is None:
            self.skipTest("ffmpeg not installed on host")

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            hr_nc = make_synthetic_forecast_nc(td / "echo_v544_forecast.nc", nt=2, ny=20, nx=28, include_ir13=True)
            sh_nc = td / "echo_v544_subhourly.nc"
            ny, nx, nt_sh = 20, 28, 5  # 0, 900, 1800, 2700, 3600 s (15-min cadence)
            lat1d = np.linspace(29.0, 38.0, ny, dtype=np.float32)
            lon1d = np.linspace(-103.0, -90.0, nx, dtype=np.float32)
            lon2d, lat2d = np.meshgrid(lon1d, lat1d)
            write_synthetic_nc3(
                sh_nc,
                dims={"time": nt_sh, "y": ny, "x": nx},
                variables={
                    "time_s": (("time",), np.arange(nt_sh, dtype=np.float64) * 900.0, {"units": "seconds since init"}),
                    "lat": (("y", "x"), lat2d, {"units": "degrees_north"}),
                    "lon": (("y", "x"), lon2d, {"units": "degrees_east"}),
                    "t2m_mean": (("time", "y", "x"), np.full((nt_sh, ny, nx), 285.0, dtype=np.float32), {"units": "K"}),
                    "q2m_mean": (("time", "y", "x"), np.full((nt_sh, ny, nx), 0.0075, dtype=np.float32), {"units": "kg kg-1"}),
                    "p_sfc_mean": (("time", "y", "x"), np.full((nt_sh, ny, nx), 98000.0, dtype=np.float32), {"units": "Pa"}),
                    "dbz_comp_mean": (("time", "y", "x"), np.full((nt_sh, ny, nx), 32.0, dtype=np.float32), {"units": "dBZ"}),
                    "pwat_mm_mean": (("time", "y", "x"), np.full((nt_sh, ny, nx), 24.5, dtype=np.float32), {"units": "mm"}),
                    "gust_10m_mean": (("time", "y", "x"), np.full((nt_sh, ny, nx), 18.0, dtype=np.float32), {"units": "m s-1"}),
                },
                global_attrs={"Conventions": "CF-1.10", "valid_time_init_utc": "2026-12-28T03:00:00Z"},
            )

            out_dir = td / "out"
            res = mod.export_echo_mp4s(
                forecast_nc=hr_nc,
                subhourly_nc="auto",
                out_dir=out_dir,
                cache_dir=td / "cache",
                vars_list=["t2m", "td2m", "refl", "pwat", "gust", "ir13_sim"],
                zooms_list=["full"],
                fps=2.0,
                dpi=72,
                crf=23,
                drive_dir="none",
                offline=True,
                save_previews=False,
            )
            by_var = {v["var"]: v for v in res["videos"]}
            self.assertEqual(set(by_var.keys()), {"t2m", "td2m", "refl", "pwat", "gust", "ir13_sim"})
            for k in ("t2m", "td2m", "refl", "pwat", "gust"):
                self.assertEqual(by_var[k]["frames"], 5, f"{k} must render 5 15-min frames")
                self.assertTrue(by_var[k]["subhourly"])
                self.assertAlmostEqual(by_var[k]["fps"], 8.0, places=3)
            self.assertEqual(by_var["ir13_sim"]["frames"], 2, "ir13_sim must stay at hourly cadence")
            self.assertFalse(by_var["ir13_sim"]["subhourly"])
            self.assertAlmostEqual(by_var["ir13_sim"]["fps"], 2.0, places=3)
            for fn in ("pwat_sim_full.mp4", "gust_sim_full.mp4", "refl_vs_mrms_full.mp4"):
                mp4_p = out_dir / fn
                self.assertTrue(mp4_p.exists())
                raw = mp4_p.read_bytes()
                self.assertEqual(raw[4:8], b"ftyp")
                self.assertIn(b"avc1", raw)
                chk = subprocess.run(
                    [str(ffmpeg_exe), "-v", "error", "-i", str(mp4_p), "-f", "null", "-"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(chk.returncode, 0, f"ffmpeg decode failed for {fn}: {chk.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
