#!/usr/bin/env python3
"""Comprehensive unit and integration tests for `prep/export_grib2.py`.

Covers:
  1. WMO FM 92 GRIB2 binary round-trip encoding & decoding across the full NOAA HRRR / ECHO
     diagnostic suite (`TMP`, `SPFH`, `DPT`, `RH`, `UGRD`, `VGRD`, `GUST`, `PRMSL`, `PRES`,
     `TMP:surface`, `WEASD`, `LAND`, `DSWRF`, `DLWRF`, `ULWRF`, `SHTFL`, `LHTFL`, `HPBL`,
     `REFC`, `REFD`, `MXUPHL` w/ `swath_uh_2_5_max`, `APCP`, `BRTMP` GOES Band 13), including
     PDT 4.0 & PDT 4.8, two-surface layers (`5000-2000 m above ground`), and Section 6 bitmaps.
  2. Exact Bolton (1980) `DPT:2 m above ground` & `RH:2 m above ground` on-the-fly derivation
     (with `p_sfc_mean`, `mslp_mean`, or hypsometric `h_topo` pressure, `g/kg` normalization,
     and physical supersaturation clamping `Td <= T2m`).
  3. Exact NOAA/NOMADS/Herbie `wgrib2 -s` `.grib2.idx` colon-delimited inventory (`anl`,
     `{h} hour fcst`, `0-{h} hour acc fcst`, `0-{h} hour max fcst`, byte lengths summing to
     exact `.grib2` file size) and O(1) single-message byte-range `read_grib2_field_by_idx`.
  4. Live mid-run `h5py.File(..., "r", locking=False)` 1-slice-at-a-time streaming, LCC
     projection auto-extraction, `--leads` filtering, `--drive-dir` atomic `.part` sync, and CLI.
"""

from __future__ import annotations

import builtins
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "prep") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "prep"))

import export_grib2 as grib  # noqa: E402


# ============================================================================
# Synthetic Pure-Python NetCDF-3 Classic Writer & Mock Live `h5py` Harness
# ============================================================================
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
) -> Path:
    """Write a standard NetCDF-3 Classic (`CDF\\x01`) file with zero external NetCDF C deps."""
    dim_names = list(dims.keys())
    dim_id_map = {n: i for i, n in enumerate(dim_names)}

    hdr = bytearray(b"CDF\x01")
    hdr.extend(struct.pack(">I", 0))  # numrecs = 0
    hdr.extend(struct.pack(">II", 10, len(dim_names)))
    for dn in dim_names:
        hdr.extend(_nc3_str(dn))
        hdr.extend(struct.pack(">I", int(dims[dn])))
    hdr.extend(_nc3_attrs(global_attrs))

    var_metas: list[tuple[str, list[int], dict[str, object], int, bytes]] = []
    for vn, (vdims, arr, vattrs) in variables.items():
        a = np.asarray(arr)
        if a.dtype == np.float64:
            nc_type, raw = 6, a.astype(">f8").tobytes()
        else:
            nc_type, raw = 5, a.astype(">f4").tobytes()
        var_metas.append((vn, [dim_id_map[d] for d in vdims], vattrs, nc_type, _pad4(raw)))

    def _pack_var_table(offsets: list[int]) -> bytes:
        out = bytearray(struct.pack(">II", 11, len(var_metas)))
        for (vn, dids, vattrs, nc_type, raw_padded), off in zip(var_metas, offsets):
            out.extend(_nc3_str(vn))
            out.extend(struct.pack(">I", len(dids)))
            for did in dids:
                out.extend(struct.pack(">I", did))
            out.extend(_nc3_attrs(vattrs))
            out.extend(struct.pack(">III", nc_type, len(raw_padded), off))
        return bytes(out)

    dummy_tbl = _pack_var_table([0] * len(var_metas))
    cur = len(hdr) + len(dummy_tbl)
    offsets: list[int] = []
    for *_, raw_padded in var_metas:
        offsets.append(cur)
        cur += len(raw_padded)

    path.write_bytes(bytes(hdr) + _pack_var_table(offsets) + b"".join(m[4] for m in var_metas))
    return path


class _MockH5Dataset:
    """Simulates a chunked HDF5 dataset and enforces 1-slice-at-a-time access on 3D fields."""

    def __init__(self, name: str, arr: np.ndarray, attrs: dict[str, object] | None = None) -> None:
        self.name = name
        self._arr = np.asarray(arr)
        self.shape = self._arr.shape
        self.attrs = dict(attrs or {})
        self.slice_calls: list[object] = []

    def __getitem__(self, key: object) -> np.ndarray:
        self.slice_calls.append(key)
        if self._arr.ndim == 3 and key == slice(None):
            raise AssertionError(
                f"Forbidden full-3D load `ds[{self.name!r}][:]`! Streaming mode must read 1 2D slice at a time."
            )
        return self._arr[key]  # type: ignore[index]


class _MockH5File:
    def __init__(
        self,
        datasets: dict[str, _MockH5Dataset],
        attrs: dict[str, object],
        open_calls: list[tuple[str, str, dict[str, object]]],
        path: str,
        mode: str = "r",
        **kwargs: object,
    ) -> None:
        open_calls.append((path, mode, dict(kwargs)))
        self._datasets = datasets
        self.attrs = dict(attrs)
        self.closed = False

    def keys(self) -> list[str]:
        return list(self._datasets.keys())

    def __getitem__(self, key: str) -> _MockH5Dataset:
        return self._datasets[key]

    def close(self) -> None:
        self.closed = True


# ============================================================================
# Synthetic Realistic ECHO Diagnostic Field Generator
# ============================================================================
def build_full_diagnostic_fields(ny: int = 24, nx: int = 32) -> dict[str, np.ndarray]:
    y, x = np.meshgrid(
        np.linspace(0.0, 1.0, ny, dtype=np.float64),
        np.linspace(0.0, 1.0, nx, dtype=np.float64),
        indexing="ij",
    )
    r2 = (x - 0.55) ** 2 + (y - 0.45) ** 2

    t2m = 285.0 + 14.0 * (1.0 - y) + 4.0 * x
    q2m = 0.0035 + 0.0135 * np.clip(x, 0.0, 1.0)
    p_sfc = 101325.0 - 14000.0 * np.clip(0.4 - x, 0.0, 0.4)
    mslp = 100800.0 + 1200.0 * np.cos(math.pi * x) - 900.0 * np.exp(-r2 / 0.06)

    return {
        "t2m_mean": t2m,
        "q2m_mean": q2m,
        "u10m_mean": -6.5 + 18.0 * x,
        "v10m_mean": 4.0 + 11.0 * (1.0 - y),
        "swath_gust_10m_max": 12.0 + 22.0 * np.exp(-r2 / 0.08),
        "mslp_mean": mslp,
        "p_sfc_mean": p_sfc,
        "t_skin_mean": t2m + 3.5 * np.sin(math.pi * x),
        "snow_swe_mean": np.where(y > 0.75, 18.5 * (y - 0.75) * 4.0, 0.0),
        "snow_depth_m_mean": np.where(y > 0.75, 0.085 * (y - 0.75) * 4.0, 0.0),
        "land_mask": np.where((y < 0.15) & (x > 0.65), 0.0, 1.0),
        "sw_down_mean": 680.0 * (1.0 - 0.65 * np.exp(-r2 / 0.09)),
        "lw_down_mean": 325.0 + 75.0 * np.exp(-r2 / 0.09),
        "olr_mean": 275.0 - 115.0 * np.exp(-r2 / 0.08),
        "hfx_mean": -35.0 + 290.0 * (1.0 - y),
        "lhfx_mean": 25.0 + 340.0 * x,
        "pblh_mean": 450.0 + 1850.0 * (1.0 - 0.5 * y),
        "dbz_comp_pmm": np.clip(64.0 * np.exp(-r2 / 0.04) - 5.0, -10.0, 66.0),
        "dbz_1km_mean": np.clip(59.0 * np.exp(-r2 / 0.035) - 8.0, -10.0, 62.0),
        "swath_uh_2_5_max": 215.0 * np.exp(-r2 / 0.02),
        "precip_pmm": 58.0 * np.exp(-r2 / 0.05),
        "bt_ir103_mean": 296.0 - 94.0 * np.exp(-r2 / 0.07),
        "cape_mean": 3100.0 * np.clip(x - 0.2, 0.0, 1.0),
        "sbcin_mean": -925.0 * np.clip(0.35 - x, 0.0, 0.35) - 25.0,
        "pwat_mm_mean": 14.0 + 36.0 * x,
        "swath_hail_mm_max": 52.0 * np.exp(-r2 / 0.018),
        "snow_accum_cm_mean": np.where(y > 0.8, 12.0 * (y - 0.8) * 5.0, 0.0),
        "fzra_accum_mm_mean": np.where((y > 0.7) & (y <= 0.8), 4.5, 0.0),
    }


# ============================================================================
# Unit & Integration Tests
# ============================================================================
class TestExportGrib2Suite(unittest.TestCase):
    def test_bolton_1980_dpt_and_rh_exact_analytic_inversion(self) -> None:
        """Verify derived DPT [K] and RH [%] invert Bolton (1980) saturation vapor pressure."""
        t2m_c = np.array([[20.0, 30.0, -10.0], [15.0, 25.0, 2.0]], dtype=np.float64)
        t2m_k = t2m_c + 273.15
        psfc_pa = np.array([[100000.0, 95000.0, 82000.0], [101325.0, 90000.0, 70000.0]], dtype=np.float64)
        target_rh = np.array([[50.0, 75.0, 40.0], [90.0, 20.0, 100.0]], dtype=np.float64)

        # Forward Bolton (1980): es -> e -> mixing ratio w -> specific humidity q
        es_hpa = 6.112 * np.exp((17.67 * t2m_c) / (t2m_c + 243.5))
        e_hpa = (target_rh / 100.0) * es_hpa
        p_hpa = psfc_pa * 0.01
        w = (0.62198 * e_hpa) / (p_hpa - e_hpa)
        q2m = w / (1.0 + w)

        td_k = grib.compute_td2m_bolton_k(q2m, psfc_pa, t2m_k=t2m_k)
        rh_pct = grib.compute_rh2m_bolton_pct(t2m_k, q2m, psfc_pa)

        # Forward check: es(Td) must equal e_hpa to machine precision, and Td == T2m at RH=100%
        td_c = td_k - 273.15
        es_from_td = 6.112 * np.exp((17.67 * td_c) / (td_c + 243.5))
        np.testing.assert_allclose(es_from_td, e_hpa, rtol=1.0e-11, atol=1.0e-11)
        np.testing.assert_allclose(rh_pct, target_rh, rtol=1.0e-11, atol=1.0e-11)
        self.assertAlmostEqual(float(td_k[1, 2]), float(t2m_k[1, 2]), places=9)

        # g/kg auto-detection + supersaturation clamping (Td <= T2m and RH <= 100%)
        td_gkg = grib.compute_td2m_bolton_k(q2m * 1000.0, psfc_pa, t2m_k=t2m_k)
        np.testing.assert_allclose(td_gkg, td_k, rtol=1.0e-11, atol=1.0e-11)
        td_supersat = grib.compute_td2m_bolton_k(q2m * 3.0, psfc_pa, t2m_k=t2m_k)
        self.assertTrue(np.all(td_supersat <= t2m_k + 1.0e-12))

    def test_full_diagnostic_roundtrip_wmo_codes_and_noaa_idx_format(self) -> None:
        """Test binary WMO GRIB2 round-trip across all 30 HRRR/SEB/GOES-IR13 specs + .idx format."""
        self.assertEqual(len(grib.HRRR_UPP_SPECS), 30)
        cyc = datetime(2026, 12, 5, 3, 0, tzinfo=timezone.utc)
        fields = build_full_diagnostic_fields(ny=20, nx=26)
        grid_meta = {
            "lat1_deg": 21.138,
            "lon1_deg": -122.72,
            "lad_deg": 38.5,
            "lov_deg": -97.5,
            "latin1_deg": 38.5,
            "latin2_deg": 38.5,
            "dx_m": 2000.0,
            "dy_m": 2000.0,
        }

        required_idx_keys = {
            "TMP:2 m above ground",
            "SPFH:2 m above ground",
            "DPT:2 m above ground",
            "RH:2 m above ground",
            "UGRD:10 m above ground",
            "VGRD:10 m above ground",
            "GUST:surface",
            "PRMSL:mean sea level",
            "PRES:surface",
            "TMP:surface",
            "WEASD:surface",
            "LAND:surface",
            "DSWRF:surface",
            "DLWRF:surface",
            "ULWRF:top of atmosphere",
            "SHTFL:surface",
            "LHTFL:surface",
            "HPBL:surface",
            "REFC:entire atmosphere",
            "REFD:1000 m above ground",
            "MXUPHL:5000-2000 m above ground",
            "APCP:surface",
            "BRTMP:top of atmosphere",
        }

        with tempfile.TemporaryDirectory() as td:
            # 1. Analysis f000 ("anl")
            grib_f00 = Path(td) / "echo.t03z.wrfsfcf00.grib2"
            res0 = grib.export_fields_to_grib2(fields, grib_f00, cyc, lead_hr=0, grid_meta=grid_meta)
            val0 = grib.validate_grib2_file(res0["grib2_path"], res0["idx_path"])
            self.assertTrue(val0["valid"] and val0["idx_verified"])
            idx0_recs = grib.parse_grib2_idx(res0["idx_path"])
            self.assertTrue(all(r["fcst_str"] == "anl" for r in idx0_recs))
            self.assertTrue(all(r["raw_line"].endswith(":anl:") for r in idx0_recs))

            # 2. Forecast f006 ("6 hour fcst", "0-6 hour acc fcst", "0-6 hour max fcst")
            grib_f06 = Path(td) / "echo.t03z.wrfsfcf06.grib2"
            res6 = grib.export_fields_to_grib2(fields, grib_f06, cyc, lead_hr=6, grid_meta=grid_meta)
            val6 = grib.validate_grib2_file(res6["grib2_path"], res6["idx_path"])
            self.assertTrue(val6["valid"] and val6["idx_verified"])
            self.assertEqual(res6["n_messages"], len(grib.HRRR_UPP_SPECS))
            self.assertTrue(required_idx_keys.issubset(set(res6["idx_fields"])))

            idx6_recs = grib.parse_grib2_idx(res6["idx_path"])
            self.assertEqual(sum(r["length"] for r in idx6_recs), grib_f06.stat().st_size)

            by_key = {f"{r['short_name']}:{r['level_desc']}": r for r in idx6_recs}
            self.assertEqual(by_key["TMP:2 m above ground"]["fcst_str"], "6 hour fcst")
            self.assertEqual(by_key["BRTMP:top of atmosphere"]["fcst_str"], "6 hour fcst")
            self.assertEqual(by_key["APCP:surface"]["fcst_str"], "0-6 hour acc fcst")
            self.assertEqual(by_key["ASNOW:surface"]["fcst_str"], "0-6 hour acc fcst")
            self.assertEqual(by_key["SNOD:surface"]["fcst_str"], "6 hour fcst")
            self.assertEqual(by_key["FRZR:surface"]["fcst_str"], "0-6 hour acc fcst")
            self.assertEqual(by_key["MXUPHL:5000-2000 m above ground"]["fcst_str"], "0-6 hour max fcst")
            self.assertEqual(by_key["HAIL:surface"]["fcst_str"], "0-6 hour max fcst")

            # Verify exact colon-delimited wgrib2 -s line syntax
            self.assertEqual(
                by_key["TMP:2 m above ground"]["raw_line"],
                "1:0:d=2026120503:TMP:2 m above ground:6 hour fcst:",
            )

            # 3. Round-trip decode EVERY message and verify values + WMO metadata + LCC grid
            # v5.4.2 (#339): ECHO q2m_mean is internal mixing ratio r -> exported SPFH is q = r / (1 + r),
            # and derived DPT/RH use is_mixing_ratio=True (ZERO double-conversion!).
            expected_spfh = grib.mixing_ratio_to_spfh_kgkg(fields["q2m_mean"])
            expected_dpt = grib.compute_td2m_bolton_k(
                fields["q2m_mean"], fields["p_sfc_mean"], t2m_k=fields["t2m_mean"], is_mixing_ratio=True,
            )
            expected_rh = grib.compute_rh2m_bolton_pct(
                fields["t2m_mean"], fields["q2m_mean"], fields["p_sfc_mean"], is_mixing_ratio=True,
            )

            for spec in grib.HRRR_UPP_SPECS:
                key = f"{spec.short_name}:{spec.level_desc}"
                dec = grib.read_grib2_field_by_idx(grib_f06, f":{key}:")
                assert isinstance(dec, dict)
                self.assertEqual(dec["short_name"], spec.short_name)
                self.assertEqual(dec["level_desc"], spec.level_desc)
                self.assertEqual(dec["discipline"], spec.discipline)
                self.assertEqual(dec["category"], spec.category)
                self.assertEqual(dec["parameter"], spec.parameter)
                self.assertEqual(dec["level_type"], spec.level_type)
                self.assertEqual(dec["level_value"], spec.level_value)
                self.assertEqual(dec["second_level_type"], spec.second_level_type)
                self.assertEqual(dec["second_level_value"], spec.second_level_value)
                self.assertEqual(dec["lead_hr"], 6)
                self.assertEqual(dec["cycle_utc"], cyc)
                self.assertEqual(dec["pdt_num"], 8 if spec.pdt_num == 8 else 0)

                gm = dec["grid_meta"]
                self.assertAlmostEqual(gm["lat1_deg"], 21.138, places=4)
                self.assertAlmostEqual(gm["lon1_deg"], -122.72, places=4)
                self.assertAlmostEqual(gm["lad_deg"], 38.5, places=4)
                self.assertAlmostEqual(gm["lov_deg"], -97.5, places=4)
                self.assertAlmostEqual(gm["dx_m"], 2000.0, places=2)
                self.assertAlmostEqual(gm["dy_m"], 2000.0, places=2)

                if key == "SPFH:2 m above ground":
                    ref = expected_spfh
                elif key == "DPT:2 m above ground":
                    ref = expected_dpt
                elif key == "RH:2 m above ground":
                    ref = expected_rh
                else:
                    src_name = next(c for c in spec.nc_candidates if c in fields)
                    ref = fields[src_name] * spec.scale_factor

                span = float(np.max(ref) - np.min(ref))
                tol = max(1.0e-6, 2.5 * span / 65535.0)
                np.testing.assert_allclose(dec["values"], ref, rtol=0.0, atol=tol, err_msg=f"Mismatch in {key}")

    def test_o1_byte_range_reader_seeks_and_reads_single_message_only(self) -> None:
        """Prove `read_grib2_field_by_idx` seeks directly to `byte_offset` and reads ONLY 1 message."""
        cyc = datetime(2026, 12, 5, 3, 0, tzinfo=timezone.utc)
        fields = build_full_diagnostic_fields(ny=28, nx=36)

        with tempfile.TemporaryDirectory() as td:
            grib_p = Path(td) / "echo.t03z.wrfsfcf12.grib2"
            grib.export_fields_to_grib2(fields, grib_p, cyc, lead_hr=12)
            total_sz = grib_p.stat().st_size
            entries = grib.parse_grib2_idx(grib_p)
            self.assertGreater(len(entries), 20)

            # Test regex queries (Herbie style) + first, middle, and final message byte-range reads
            rad_hits = grib.query_grib2_idx(grib_p, r":(DSWRF|DLWRF|ULWRF):")
            self.assertEqual([r["short_name"] for r in rad_hits], ["DSWRF", "DLWRF", "ULWRF"])

            real_open = builtins.open
            io_log: list[tuple[int, int]] = []

            class _SpyBinaryReader:
                def __init__(self, fh: io.BufferedReader) -> None:
                    self._fh = fh
                    self._last_seek = 0

                def seek(self, offset: int, whence: int = 0) -> int:
                    self._last_seek = offset
                    return self._fh.seek(offset, whence)

                def read(self, n: int = -1) -> bytes:
                    chunk = self._fh.read(n)
                    io_log.append((self._last_seek, len(chunk)))
                    return chunk

                def __enter__(self) -> "_SpyBinaryReader":
                    return self

                def __exit__(self, *args: object) -> None:
                    self._fh.close()

            def _wrapped_open(file: object, mode: str = "r", *args: object, **kwargs: object) -> object:
                fh = real_open(file, mode, *args, **kwargs)  # type: ignore[call-overload]
                if "b" in mode and Path(str(file)) == grib_p:
                    return _SpyBinaryReader(fh)  # type: ignore[arg-type]
                return fh

            for target_pat in (":TMP:2 m above ground:", "BRTMP:top of atmosphere", f":{entries[-1]['short_name']}:"):
                io_log.clear()
                expected_rec = grib.query_grib2_idx(entries, target_pat)[0]
                with mock.patch("builtins.open", side_effect=_wrapped_open):
                    dec = grib.read_grib2_field_by_idx(grib_p, target_pat)
                assert isinstance(dec, dict)
                self.assertEqual(len(io_log), 1, "Must perform exactly 1 seek+read syscall on .grib2")
                seek_off, n_read = io_log[0]
                self.assertEqual(seek_off, expected_rec["byte_offset"])
                self.assertEqual(n_read, expected_rec["length"])
                self.assertLess(n_read, total_sz // 10)
                self.assertEqual(dec["bytes_read"], expected_rec["length"])

    def test_nan_bitmap_and_subarctic_spfh_precision(self) -> None:
        """Verify WMO Section 6 bitmap preserves NaNs and low-amplitude SPFH retains 16-bit precision."""
        cyc = datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc)
        ny, nx = 16, 20
        q_winter = np.linspace(0.00035, 0.00215, ny * nx, dtype=np.float64).reshape(ny, nx)
        t2m_masked = np.linspace(255.0, 278.0, ny * nx, dtype=np.float64).reshape(ny, nx)
        t2m_masked[2:5, 4:9] = np.nan
        t2m_masked[12, 15] = np.nan

        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "bitmap_test.grib2"
            grib.export_fields_to_grib2(
                {"t2m_mean": t2m_masked, "q2m_mean": q_winter},
                gp, cyc, lead_hr=3, derive_diagnostics=False,
            )
            dec_t = grib.read_grib2_field_by_idx(gp, ":TMP:2 m above ground:")
            dec_q = grib.read_grib2_field_by_idx(gp, ":SPFH:2 m above ground:")
            assert isinstance(dec_t, dict) and isinstance(dec_q, dict)

            self.assertTrue(dec_t["packing"]["has_bitmap"])
            self.assertFalse(dec_q["packing"]["has_bitmap"])
            np.testing.assert_array_equal(np.isnan(dec_t["values"]), np.isnan(t2m_masked))
            valid = np.isfinite(t2m_masked)
            np.testing.assert_allclose(dec_t["values"][valid], t2m_masked[valid], atol=1.0e-3)
            # Sub-arctic SPFH span is 0.0018 kg/kg -> 16-bit quantization error must be < 1e-7 kg/kg!
            # v5.4.2 (#339): q_winter is ECHO mixing ratio r -> exported WMO SPFH is r / (1 + r).
            np.testing.assert_allclose(dec_q["values"], q_winter / (1.0 + q_winter), atol=1.0e-7)

    def test_live_h5py_locking_false_streaming_leads_and_drive_sync(self) -> None:
        """Verify `h5py.File(..., locking=False)` 1-slice streaming, `--leads`, and `--drive-dir`."""
        nt, ny, nx = 5, 18, 22
        times_s = np.array([0, 3, 6, 9, 12], dtype=np.float64) * 3600.0
        lats = np.linspace(29.5, 38.5, ny, dtype=np.float32)
        lons = np.linspace(-103.5, -92.5, nx, dtype=np.float32)
        lon2, lat2 = np.meshgrid(lons, lats)
        h_topo = np.linspace(100.0, 1800.0, ny * nx, dtype=np.float32).reshape(ny, nx)
        land_mask = np.ones((ny, nx), dtype=np.float32)

        t2m_3d = np.full((nt, ny, nx), 292.0, dtype=np.float32)
        for ti in range(nt):
            t2m_3d[ti] += float(ti) * 1.5
        # Inject ECHO _FillValue = -999.0 at corner to verify fill-to-NaN masking, while keeping valid CIN = -925 J/kg!
        t2m_3d[:, 0, 0] = -999.0
        q2m_3d = np.full((nt, ny, nx), 0.011, dtype=np.float32)
        cin_3d = np.full((nt, ny, nx), -925.0, dtype=np.float32)
        uh_3d = np.linspace(0.0, 180.0, nt * ny * nx, dtype=np.float32).reshape(nt, ny, nx)
        ir13_3d = np.linspace(205.0, 298.0, nt * ny * nx, dtype=np.float32).reshape(nt, ny, nx)

        datasets = {
            "time_s": _MockH5Dataset("time_s", times_s, {"units": "seconds since init"}),
            "lat": _MockH5Dataset("lat", lat2, {"units": "degrees_north"}),
            "lon": _MockH5Dataset("lon", lon2, {"units": "degrees_east"}),
            "h_topo": _MockH5Dataset("h_topo", h_topo, {"units": "m"}),
            "land_mask": _MockH5Dataset("land_mask", land_mask, {"units": "1"}),
            "t2m_mean": _MockH5Dataset("t2m_mean", t2m_3d, {"units": "K", "_FillValue": -999.0}),
            "q2m_mean": _MockH5Dataset("q2m_mean", q2m_3d, {"units": "kg kg-1"}),
            "sbcin_mean": _MockH5Dataset("sbcin_mean", cin_3d, {"units": "J kg-1", "_FillValue": -999.0}),
            "swath_uh_2_5_max": _MockH5Dataset("swath_uh_2_5_max", uh_3d, {"units": "m2 s-2"}),
            "bt_ir103_mean": _MockH5Dataset("bt_ir103_mean", ir13_3d, {"units": "K"}),
        }
        g_attrs = {
            "valid_time_init_utc": b"2026-12-05T03:00:00Z",
            "dx": np.array([2000.0]),
            "dy": np.array([2000.0]),
            "ref_lat": 34.0,
            "ref_lon": -98.0,
            "truelat1": 30.0,
            "truelat2": 40.0,
            "p_sfc_ref": 101325.0,
        }
        open_calls: list[tuple[str, str, dict[str, object]]] = []

        class _FakeH5Module:
            @staticmethod
            def File(path: str, mode: str = "r", **kwargs: object) -> _MockH5File:
                return _MockH5File(datasets, g_attrs, open_calls, path, mode, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            fake_nc = Path(td) / "echo_v536_forecast.nc"
            # Write non-CDF HDF5 magic signature so _ForecastNetCDFStream selects h5py backend
            fake_nc.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 32)
            out_dir = Path(td) / "grib_local"
            drive_dir = Path(td) / "drive_mirror"

            exported = grib.export_netcdf_to_grib2(
                fake_nc,
                out_dir,
                lead_hours="0,6,12",
                h5py_module=_FakeH5Module,
                drive_dir=drive_dir,
            )

            # 1. Verify h5py.File(..., "r", locking=False) was used and only 3 leads were streamed
            self.assertEqual(len(open_calls), 1)
            self.assertEqual(open_calls[0][1], "r")
            self.assertIs(open_calls[0][2].get("locking"), False)
            self.assertEqual([r["lead_hr"] for r in exported], [0, 6, 12])
            self.assertTrue(all(r["nc_backend"] == "h5py" for r in exported))

            # Verify lat/lon were NOT read via `[:]` full-grid load when LCC attrs exist
            self.assertNotIn(slice(None), datasets["lat"].slice_calls)
            self.assertNotIn(slice(None), datasets["lon"].slice_calls)

            # 2. Verify atomic Drive sync (.grib2 + .grib2.idx) with zero leftover .part files
            self.assertEqual(list(drive_dir.glob("*.part")), [])
            self.assertEqual(list(out_dir.glob("*.part")), [])
            for item in exported:
                lp = Path(item["grib2_path"])
                dp = drive_dir / lp.name
                self.assertTrue(dp.exists())
                self.assertEqual(hashlib.sha256(dp.read_bytes()).hexdigest(), item["sha256"])
                self.assertTrue((drive_dir / (lp.name + ".idx")).exists())

            # 3. Verify -999.0 fill masked to NaN in TMP, while valid CIN = -925.0 J/kg is preserved!
            grib_f06 = out_dir / "echo.t03z.wrfsfcf06.grib2"
            t_dec = grib.read_grib2_field_by_idx(grib_f06, ":TMP:2 m above ground:", as_array=True)
            cin_dec = grib.read_grib2_field_by_idx(grib_f06, ":CIN:surface:", as_array=True)
            dpt_dec = grib.read_grib2_field_by_idx(grib_f06, ":DPT:2 m above ground:", as_array=True)
            assert isinstance(t_dec, np.ndarray) and isinstance(cin_dec, np.ndarray) and isinstance(dpt_dec, np.ndarray)
            self.assertTrue(np.isnan(t_dec[0, 0]))
            self.assertAlmostEqual(float(t_dec[1, 1]), 295.0, places=3)
            self.assertTrue(np.all(np.isfinite(cin_dec)))
            self.assertAlmostEqual(float(cin_dec[0, 0]), -925.0, places=3)
            # High-terrain right column (h_topo ~ 1800 m -> lower psfc -> lower Td than low-terrain left!)
            self.assertLess(float(dpt_dec[-1, -1]), float(dpt_dec[0, 1]))

    def test_pure_nc3_lcc_auto_inference_and_cli_modes(self) -> None:
        """Test CLI export (`--leads`, `--drive-dir`), `--inspect-idx`, and `--extract` on real NC3."""
        nt, ny, nx = 3, 14, 18
        lats = np.linspace(33.0, 35.6, ny, dtype=np.float32)
        lons = np.linspace(-99.0, -95.6, nx, dtype=np.float32)
        lon2, lat2 = np.meshgrid(lons, lats)
        times_s = np.array([0.0, 10800.0, 21600.0], dtype=np.float64)
        t2m = np.linspace(286.0, 302.0, nt * ny * nx, dtype=np.float32).reshape(nt, ny, nx)
        q2m = np.full((nt, ny, nx), 0.0105, dtype=np.float32)
        ir13 = np.linspace(210.0, 294.0, nt * ny * nx, dtype=np.float32).reshape(nt, ny, nx)

        with tempfile.TemporaryDirectory() as td:
            nc_path = write_synthetic_nc3(
                Path(td) / "synthetic_echo.nc",
                dims={"time": nt, "y": ny, "x": nx},
                # Omit dx/dy/ref_lat to test automatic great-circle LCC geometry extraction from lat/lon!
                global_attrs={"valid_time_init_utc": "2026-05-08T03:00:00Z"},
                variables={
                    "time_s": (("time",), times_s, {"units": "seconds since init"}),
                    "lat": (("y", "x"), lat2, {"units": "degrees_north"}),
                    "lon": (("y", "x"), lon2, {"units": "degrees_east"}),
                    "t2m_mean": (("time", "y", "x"), t2m, {"units": "K"}),
                    "q2m_mean": (("time", "y", "x"), q2m, {"units": "kg kg-1"}),
                    "bt_ir103_mean": (("time", "y", "x"), ir13, {"units": "K"}),
                },
            )
            out_dir = Path(td) / "cli_out"
            drive_dir = Path(td) / "cli_drive"

            rc = grib.main([
                "--forecast-nc", str(nc_path),
                "--out-dir", str(out_dir),
                "--leads", "0,6",
                "--drive-dir", str(drive_dir),
            ])
            self.assertEqual(rc, 0)

            grib_f06 = out_dir / "echo.t03z.wrfsfcf06.grib2"
            self.assertTrue(grib_f06.exists())
            self.assertFalse((out_dir / "echo.t03z.wrfsfcf03.grib2").exists())
            self.assertTrue((drive_dir / "echo.t03z.wrfsfcf06.grib2").exists())
            self.assertTrue((drive_dir / "echo.t03z.wrfsfcf06.grib2.idx").exists())
            self.assertTrue((drive_dir / "status.json").exists())

            st = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(st["completed_fhrs"], [0, 6])

            # CLI --inspect-idx mode
            rc_insp = grib.main(["--inspect-idx", str(grib_f06)])
            self.assertEqual(rc_insp, 0)

            # CLI --extract mode (-> .npy & single-message .grib2)
            out_npy = Path(td) / "ir13_f06.npy"
            out_sub = Path(td) / "ir13_f06_single.grib2"
            rc_ext = grib.main([
                "--grib2", str(grib_f06),
                "--extract", "BRTMP:top of atmosphere",
                "--out-npy", str(out_npy),
                "--out-grib2", str(out_sub),
            ])
            self.assertEqual(rc_ext, 0)
            arr_npy = np.load(out_npy)
            self.assertEqual(arr_npy.shape, (ny, nx))
            np.testing.assert_allclose(arr_npy, ir13[2], atol=5.0e-3)

            sub_val = grib.validate_grib2_file(out_sub)
            self.assertEqual(sub_val["n_messages"], 1)
            sub_dec = grib.decode_grib2_message(out_sub.read_bytes())
            self.assertGreater(sub_dec["grid_meta"]["dx_m"], 10000.0)
            self.assertAlmostEqual(sub_dec["grid_meta"]["lat1_deg"], 33.0, places=3)
            self.assertAlmostEqual(sub_dec["grid_meta"]["lon1_deg"], -99.0, places=3)

    def test_cross_compat_with_mp4_rtma_grib2_decoder_and_lead_drive_helpers(self) -> None:
        """Verify independent RTMA GRIB2 decoder in `scripts/export_echo_mp4s.py` decodes our GRIB2."""
        if str(REPO_ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import export_echo_mp4s as mp4_mod  # noqa: WPS433

        cyc = datetime(2026, 12, 5, 3, 0, tzinfo=timezone.utc)
        fields = build_full_diagnostic_fields(ny=16, nx=20)
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "echo.t03z.wrfsfcf03.grib2"
            grib.export_fields_to_grib2(fields, gp, cyc, lead_hr=3)
            ext = grib.read_grib2_field_by_idx(gp, ":DPT:2 m above ground:")
            assert isinstance(ext, dict)
            dec_indep = mp4_mod.decode_rtma_grib2_simple_lcc(ext["raw_bytes"])
            self.assertIsNotNone(dec_indep)
            assert dec_indep is not None
            gdt_info, vals_indep = dec_indep
            self.assertEqual((gdt_info["ny"], gdt_info["nx"]), (16, 20))
            np.testing.assert_allclose(vals_indep, ext["values"], atol=1.0e-3)

        self.assertEqual(grib.parse_leads_arg("0-18:6"), {0, 6, 12, 18})
        self.assertEqual(grib.parse_leads_arg("f00, f03, f09"), {0, 3, 9})
        self.assertIsNone(grib.parse_leads_arg("all"))
        self.assertIsNone(grib.resolve_drive_dir("none", cyc))

    def test_subprocess_cli_constant_fields_and_skip_existing(self) -> None:
        """Test real subprocess CLI execution, constant-value DRT 5.0 (0-bpv), and `--skip-existing`."""
        nt, ny, nx = 2, 10, 12
        lats = np.linspace(34.0, 36.0, ny, dtype=np.float32)
        lons = np.linspace(-98.0, -96.0, nx, dtype=np.float32)
        lon2, lat2 = np.meshgrid(lons, lats)
        script = REPO_ROOT / "prep" / "export_grib2.py"

        with tempfile.TemporaryDirectory() as td:
            nc_p = write_synthetic_nc3(
                Path(td) / "const_fcst.nc",
                dims={"time": nt, "y": ny, "x": nx},
                global_attrs={
                    "valid_time_init_utc": "2026-12-05T03:00:00Z",
                    "dx": 2000.0, "dy": 2000.0,
                    "ref_lat": 35.0, "ref_lon": -97.0,
                    "truelat1": 35.0, "truelat2": 35.0,
                },
                variables={
                    "time_s": (("time",), np.array([0.0, 10800.0], dtype=np.float64), {}),
                    "lat": (("y", "x"), lat2, {}),
                    "lon": (("y", "x"), lon2, {}),
                    "t2m_mean": (("time", "y", "x"), np.full((nt, ny, nx), 288.25, dtype=np.float32), {}),
                    "precip_total_mean": (("time", "y", "x"), np.zeros((nt, ny, nx), dtype=np.float32), {}),
                },
            )
            out_dir = Path(td) / "sub_out"
            # Export f00 only via subprocess
            cp1 = subprocess.run(
                [sys.executable, str(script), "--in-nc", str(nc_p), "--out-dir", str(out_dir), "--leads", "0"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("Exported 1 forecast hour(s)", cp1.stdout)
            f00_p = out_dir / "echo.t03z.wrfsfcf00.grib2"
            mtime_f00 = f00_p.stat().st_mtime_ns

            # Poll mid-run with --skip-existing and --leads 0,3 -> f00 untouched, f03 newly exported!
            cp2 = subprocess.run(
                [
                    sys.executable, str(script),
                    "--in-nc", str(nc_p), "--out-dir", str(out_dir),
                    "--leads", "0,3", "--skip-existing",
                ],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("Exported 2 forecast hour(s)", cp2.stdout)
            self.assertEqual(f00_p.stat().st_mtime_ns, mtime_f00)
            f03_p = out_dir / "echo.t03z.wrfsfcf03.grib2"
            self.assertTrue(f03_p.exists())

            # Subprocess --extract on constant 0.0 APCP and constant 288.25 TMP
            cp3 = subprocess.run(
                [sys.executable, str(script), "--grib2", str(f03_p), "--extract", ":APCP:surface:"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("APCP:surface:0-3 hour acc fcst", cp3.stdout)
            apcp_arr = grib.read_grib2_field_by_idx(f03_p, ":APCP:surface:", as_array=True)
            tmp_arr = grib.read_grib2_field_by_idx(f03_p, ":TMP:2 m above ground:", as_array=True)
            np.testing.assert_array_equal(apcp_arr, np.zeros((ny, nx), dtype=np.float64))
            np.testing.assert_allclose(tmp_arr, 288.25, atol=1.0e-5)

    def test_stride_4_subsampling_lcc_gds_scaling_and_0ulp_stride1_parity(self) -> None:
        """Verify `--stride 4` subsamples `[::4, ::4]`, scales LCC GDS `dx_m*4, dy_m*4`, and keeps `(lat[0,0], lon[0,0])`."""
        nt, ny, nx = 2, 32, 40
        lats = np.linspace(24.25, 46.75, ny, dtype=np.float32)
        lons = np.linspace(-118.5, -76.5, nx, dtype=np.float32)
        lon2, lat2 = np.meshgrid(lons, lats)
        h_topo = np.linspace(50.0, 1650.0, ny * nx, dtype=np.float32).reshape(ny, nx)
        fields_0 = build_full_diagnostic_fields(ny=ny, nx=nx)
        script = REPO_ROOT / "prep" / "export_grib2.py"

        variables: dict[str, tuple[tuple[str, ...], np.ndarray, dict[str, object]]] = {
            "time_s": (("time",), np.array([0.0, 21600.0], dtype=np.float64), {"units": "seconds since init"}),
            "lat": (("y", "x"), lat2, {"units": "degrees_north"}),
            "lon": (("y", "x"), lon2, {"units": "degrees_east"}),
            "h_topo": (("y", "x"), h_topo, {"units": "m"}),
            "land_mask": (("y", "x"), fields_0["land_mask"].astype(np.float32), {"units": "1"}),
        }
        for k, v2d in fields_0.items():
            if k == "land_mask":
                continue
            v3 = np.stack([v2d, v2d + 1.25], axis=0).astype(np.float32)
            variables[k] = (("time", "y", "x"), v3, {})

        with tempfile.TemporaryDirectory() as td:
            nc_p = write_synthetic_nc3(
                Path(td) / "echo_full_2km.nc",
                dims={"time": nt, "y": ny, "x": nx},
                global_attrs={
                    "valid_time_init_utc": "2026-12-05T03:00:00Z",
                    "dx": 2000.0,
                    "dy": 2000.0,
                    "ref_lat": 38.5,
                    "ref_lon": -97.5,
                    "truelat1": 38.5,
                    "truelat2": 38.5,
                },
                variables=variables,
            )

            # 1. Verify default vs explicit stride=1 are 0-ULP bit-for-bit identical
            dir_def = Path(td) / "out_default"
            dir_s1 = Path(td) / "out_s1"
            res_def = grib.export_netcdf_to_grib2(nc_p, dir_def, lead_hours="6")
            res_s1 = grib.export_netcdf_to_grib2(nc_p, dir_s1, lead_hours="6", stride=1)
            self.assertEqual(res_def[0]["sha256"], res_s1[0]["sha256"])
            self.assertEqual(res_def[0]["stride"], 1)

            # 2. Export `--stride 4` via CLI subprocess -> (ny//4, nx//4) = (8, 10) and dx=dy=8000.0 m
            dir_s4 = Path(td) / "out_s4"
            subprocess.run(
                [
                    sys.executable, str(script),
                    "--in-nc", str(nc_p),
                    "--out-dir", str(dir_s4),
                    "--leads", "6",
                    "--stride", "4",
                ],
                capture_output=True, text=True, check=True,
            )
            grib_f06_s1 = dir_def / "echo.t03z.wrfsfcf06.grib2"
            grib_f06_s4 = dir_s4 / "echo.t03z.wrfsfcf06.grib2"
            val_s4 = grib.validate_grib2_file(grib_f06_s4, str(grib_f06_s4) + ".idx")
            self.assertTrue(val_s4["valid"] and val_s4["idx_verified"])
            self.assertEqual(val_s4["n_messages"], len(grib.HRRR_UPP_SPECS))
            self.assertLess(grib_f06_s4.stat().st_size, grib_f06_s1.stat().st_size // 4)

            for pat in (
                ":TMP:2 m above ground:",
                ":DPT:2 m above ground:",
                ":RH:2 m above ground:",
                ":DSWRF:surface:",
                ":MXUPHL:5000-2000 m above ground:",
                ":BRTMP:top of atmosphere:",
                ":LAND:surface:",
            ):
                dec1 = grib.read_grib2_field_by_idx(grib_f06_s1, pat)
                dec4 = grib.read_grib2_field_by_idx(grib_f06_s4, pat)
                assert isinstance(dec1, dict) and isinstance(dec4, dict)
                self.assertEqual((dec4["ny"], dec4["nx"]), (ny // 4, nx // 4))
                gm4 = dec4["grid_meta"]
                self.assertAlmostEqual(gm4["dx_m"], 8000.0, places=2)
                self.assertAlmostEqual(gm4["dy_m"], 8000.0, places=2)
                self.assertAlmostEqual(gm4["lat1_deg"], float(lat2[0, 0]), places=4)
                self.assertAlmostEqual(gm4["lon1_deg"], float(lon2[0, 0]), places=4)
                self.assertAlmostEqual(gm4["lad_deg"], 38.5, places=4)
                self.assertAlmostEqual(gm4["lov_deg"], -97.5, places=4)

                ref_sub = dec1["values"][::4, ::4]
                span = max(1.0, float(np.nanmax(dec1["values"]) - np.nanmin(dec1["values"])))
                np.testing.assert_allclose(dec4["values"], ref_sub, atol=4.0 * span / 65535.0)

            with self.assertRaises(ValueError):
                grib.export_fields_to_grib2(fields_0, Path(td) / "bad.grib2", datetime(2026, 12, 5, 3, tzinfo=timezone.utc), 0, stride=0)

    def test_snod_vs_asnow_wmo_semantics_swe_fallback_and_psfc_bolton_priority(self) -> None:
        """Verify SNOD (0/1/11 PDT 4.0) vs ASNOW (0/1/29 PDT 4.8) + SWE*0.004 fallback + dynamic p_sfc_mean Bolton."""
        cyc = datetime(2026, 12, 5, 3, 0, tzinfo=timezone.utc)
        fields = build_full_diagnostic_fields(ny=12, nx=14)
        # Make p_sfc_mean distinctly lower (780 hPa mountain cyclone) than standard sea-level 1013.25 hPa
        fields["p_sfc_mean"] = np.full((12, 14), 78000.0, dtype=np.float64)
        fields.pop("snow_depth_m_mean", None)  # Force SWE * 0.004 fallback for SNOD!

        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "echo.t03z.wrfsfcf06.grib2"
            res = grib.export_fields_to_grib2(fields, gp, cyc, lead_hr=6)
            self.assertEqual(res["n_messages"], 30)

            dec_snod = grib.read_grib2_field_by_idx(gp, ":SNOD:surface:")
            dec_asnow = grib.read_grib2_field_by_idx(gp, ":ASNOW:surface:")
            dec_dpt = grib.read_grib2_field_by_idx(gp, ":DPT:2 m above ground:")
            assert isinstance(dec_snod, dict) and isinstance(dec_asnow, dict) and isinstance(dec_dpt, dict)

            # SNOD = instantaneous total snow depth (0/1/11, PDT 4.0 -> "6 hour fcst"), SWE * 0.004 fallback
            self.assertEqual((dec_snod["discipline"], dec_snod["category"], dec_snod["parameter"]), (0, 1, 11))
            self.assertEqual(dec_snod["pdt_num"], 0)
            self.assertEqual(dec_snod["fcst_str"], "6 hour fcst")
            np.testing.assert_allclose(dec_snod["values"], fields["snow_swe_mean"] * 0.004, atol=1.0e-4)

            # ASNOW = forecast snowfall accumulation (0/1/29, PDT 4.8 -> "0-6 hour acc fcst"), snow_accum_cm * 0.01
            self.assertEqual((dec_asnow["discipline"], dec_asnow["category"], dec_asnow["parameter"]), (0, 1, 29))
            self.assertEqual(dec_asnow["pdt_num"], 8)
            self.assertEqual(dec_asnow["stat_proc"], 1)
            self.assertEqual(dec_asnow["fcst_str"], "0-6 hour acc fcst")
            np.testing.assert_allclose(dec_asnow["values"], fields["snow_accum_cm_mean"] * 0.01, atol=1.0e-4)

            # Bolton DPT must use p_sfc_mean = 78000 Pa (not 101325 Pa!) and is_mixing_ratio=True (#339)
            dpt_expected = grib.compute_td2m_bolton_k(
                fields["q2m_mean"], fields["p_sfc_mean"], t2m_k=fields["t2m_mean"], is_mixing_ratio=True
            )
            dpt_wrong_slp = grib.compute_td2m_bolton_k(
                fields["q2m_mean"], np.full((12, 14), 101325.0), t2m_k=fields["t2m_mean"], is_mixing_ratio=True
            )
            np.testing.assert_allclose(dec_dpt["values"], dpt_expected, atol=2.0e-3)
            self.assertGreater(float(np.max(np.abs(dec_dpt["values"] - dpt_wrong_slp))), 1.5)

    def test_v542_mixing_ratio_spfh_export_and_no_double_conversion(self) -> None:
        """Verify ECHO internal mixing ratio r exports as WMO SPFH = r/(1+r) and Td/RH do NOT double-convert (#339)."""
        cyc = datetime(2026, 12, 5, 3, 0, tzinfo=timezone.utc)
        ny, nx = 6, 8
        r_echo = np.linspace(0.005, 0.018, ny * nx, dtype=np.float64).reshape(ny, nx)
        t2m_k = np.full((ny, nx), 300.0, dtype=np.float64)
        psfc_pa = np.full((ny, nx), 101000.0, dtype=np.float64)

        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "v542_moisture.grib2"
            grib.export_fields_to_grib2(
                {"t2m_mean": t2m_k, "q2m_mean": r_echo, "p_sfc_mean": psfc_pa},
                gp, cyc, lead_hr=3, derive_diagnostics=True,
            )
            dec_q = grib.read_grib2_field_by_idx(gp, ":SPFH:2 m above ground:")
            dec_td = grib.read_grib2_field_by_idx(gp, ":DPT:2 m above ground:")
            dec_rh = grib.read_grib2_field_by_idx(gp, ":RH:2 m above ground:")
            assert isinstance(dec_q, dict) and isinstance(dec_td, dict) and isinstance(dec_rh, dict)

            q_expected = r_echo / (1.0 + r_echo)
            np.testing.assert_allclose(dec_q["values"], q_expected, atol=1.0e-6)
            # Td/RH derived from ECHO r MUST equal Td/RH computed from exported WMO specific humidity q = r/(1+r)
            td_from_spfh = grib.compute_td2m_bolton_k(q_expected, psfc_pa, t2m_k=t2m_k, is_mixing_ratio=False)
            rh_from_spfh = grib.compute_rh2m_bolton_pct(t2m_k, q_expected, psfc_pa, is_mixing_ratio=False)
            td_double_bug = grib.compute_td2m_bolton_k(r_echo, psfc_pa, t2m_k=t2m_k, is_mixing_ratio=False)
            np.testing.assert_allclose(dec_td["values"], td_from_spfh, atol=2.0e-3)
            np.testing.assert_allclose(dec_rh["values"], rh_from_spfh, atol=2.0e-2)
            # At r=18 g/kg, avoiding double-conversion removes ~0.27 K spurious warm Td bias!
            self.assertGreater(float(np.max(td_double_bug - dec_td["values"])), 0.20)


if __name__ == "__main__":
    unittest.main()
