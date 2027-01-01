"""Offline unit tests for ECMWF IFS ENS (enfo/pf) coarse DualRes-EnVar prep and 30-min rapid-refresh boost legs."""

from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import urllib.error

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "prep"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import colab_v53_prep_boost as cpb
import fetch_drivers as fd
from grid import GridPreset, PRESETS, build_sleve_z_s


def _read_netcdf4_for_test(path: Path) -> dict:
    """Read back a real NetCDF-4 file using netCDF4 if installed, else system libnetcdf via ctypes."""
    try:
        import netCDF4 as nc4  # type: ignore

        with nc4.Dataset(str(path), "r") as ds:
            dims = {k: int(len(v)) for k, v in ds.dimensions.items()}
            attrs = {k: getattr(ds, k) for k in ds.ncattrs()}
            variables = {}
            var_dims = {}
            var_units = {}
            for vn, v in ds.variables.items():
                variables[vn] = np.asarray(v[:])
                var_dims[vn] = tuple(v.dimensions)
                var_units[vn] = getattr(v, "units", "")
            return {"dims": dims, "attrs": attrs, "variables": variables, "var_dims": var_dims, "var_units": var_units}
    except ImportError:
        pass

    libnc = fd._load_system_libnetcdf()
    assert libnc is not None, "Neither netCDF4 nor system libnetcdf available for NetCDF-4 read-back"

    NC_NOWRITE = 0
    NC_GLOBAL = -1
    NC_CHAR = 2
    NC_INT = 4
    NC_FLOAT = 5
    NC_DOUBLE = 6

    ncid = ctypes.c_int(-1)
    assert libnc.nc_open(str(path).encode("utf-8"), ctypes.c_int(NC_NOWRITE), ctypes.byref(ncid)) == 0
    try:
        ndims = ctypes.c_int(0)
        nvars = ctypes.c_int(0)
        ngatts = ctypes.c_int(0)
        unlim = ctypes.c_int(0)
        assert libnc.nc_inq(ncid, ctypes.byref(ndims), ctypes.byref(nvars), ctypes.byref(ngatts), ctypes.byref(unlim)) == 0

        dims: dict[str, int] = {}
        dim_names: dict[int, str] = {}
        for did in range(ndims.value):
            nbuf = ctypes.create_string_buffer(256)
            dlen = ctypes.c_size_t(0)
            assert libnc.nc_inq_dim(ncid, ctypes.c_int(did), nbuf, ctypes.byref(dlen)) == 0
            dname = nbuf.value.decode("utf-8")
            dims[dname] = int(dlen.value)
            dim_names[did] = dname

        def _read_attr(varid: int, aname: str):
            xtype = ctypes.c_int(0)
            alen = ctypes.c_size_t(0)
            assert libnc.nc_inq_att(ncid, ctypes.c_int(varid), aname.encode("utf-8"), ctypes.byref(xtype), ctypes.byref(alen)) == 0
            if xtype.value == NC_CHAR:
                buf = ctypes.create_string_buffer(alen.value + 1)
                assert libnc.nc_get_att_text(ncid, ctypes.c_int(varid), aname.encode("utf-8"), buf) == 0
                return buf.raw[: alen.value].decode("utf-8").rstrip("\x00")
            if xtype.value == NC_INT:
                val = ctypes.c_int(0)
                assert libnc.nc_get_att_int(ncid, ctypes.c_int(varid), aname.encode("utf-8"), ctypes.byref(val)) == 0
                return int(val.value)
            val_d = ctypes.c_double(0.0)
            assert libnc.nc_get_att_double(ncid, ctypes.c_int(varid), aname.encode("utf-8"), ctypes.byref(val_d)) == 0
            return float(val_d.value)

        attrs: dict = {}
        for aid in range(ngatts.value):
            abuf = ctypes.create_string_buffer(256)
            assert libnc.nc_inq_attname(ncid, ctypes.c_int(NC_GLOBAL), ctypes.c_int(aid), abuf) == 0
            aname = abuf.value.decode("utf-8")
            attrs[aname] = _read_attr(NC_GLOBAL, aname)

        variables: dict[str, np.ndarray] = {}
        var_dims: dict[str, tuple[str, ...]] = {}
        var_units: dict[str, str] = {}
        for vid in range(nvars.value):
            vbuf = ctypes.create_string_buffer(256)
            vtype = ctypes.c_int(0)
            vnd = ctypes.c_int(0)
            vdids = (ctypes.c_int * 8)()
            vnatts = ctypes.c_int(0)
            assert libnc.nc_inq_var(
                ncid, ctypes.c_int(vid), vbuf, ctypes.byref(vtype), ctypes.byref(vnd), vdids, ctypes.byref(vnatts)
            ) == 0
            vname = vbuf.value.decode("utf-8")
            dnames = tuple(dim_names[vdids[i]] for i in range(vnd.value))
            shape = tuple(dims[d] for d in dnames)
            var_dims[vname] = dnames
            if vtype.value == NC_FLOAT:
                arr = np.empty(shape, dtype=np.float32)
                assert libnc.nc_get_var_float(ncid, ctypes.c_int(vid), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) == 0
            elif vtype.value == NC_DOUBLE:
                arr = np.empty(shape, dtype=np.float64)
                assert libnc.nc_get_var_double(ncid, ctypes.c_int(vid), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))) == 0
            else:
                raise AssertionError(f"Unexpected var type {vtype.value} for {vname}")
            variables[vname] = arr
            units_str = ""
            for aid in range(vnatts.value):
                abuf = ctypes.create_string_buffer(256)
                assert libnc.nc_inq_attname(ncid, ctypes.c_int(vid), ctypes.c_int(aid), abuf) == 0
                if abuf.value.decode("utf-8") == "units":
                    units_str = str(_read_attr(vid, "units"))
            var_units[vname] = units_str

        return {"dims": dims, "attrs": attrs, "variables": variables, "var_dims": var_dims, "var_units": var_units}
    finally:
        libnc.nc_close(ncid)


def test_ecmwf_ens_urls_index_parsing_selection_and_gap_coalescing():
    # 1) URLs across all 4 cycles (00/06/12/18Z all use stream enfo and -enfo-ef)
    for hh in (0, 6, 12, 18):
        dt = datetime(2026, 12, 31, hh, 0, tzinfo=timezone.utc)
        u_s3 = fd.build_ecmwf_ens_grib_url(dt, 3)
        u_cdn = fd.build_ecmwf_ens_grib_url(dt, 3, base_url=fd.ECMWF_CDN_BASE, ext="index")
        assert u_s3 == (
            f"https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/"
            f"20261231/{hh:02d}z/ifs/0p25/enfo/20261231{hh:02d}0000-3h-enfo-ef.grib2"
        )
        assert u_cdn == (
            f"https://data.ecmwf.int/forecasts/"
            f"20261231/{hh:02d}z/ifs/0p25/enfo/20261231{hh:02d}0000-3h-enfo-ef.index"
        )
        cands = fd._ecmwf_ens_candidate_grib_urls(dt, 3)
        assert (
            len(cands) == 3
            and "storage.googleapis.com" in cands[0]
            and "amazonaws.com" in cands[1]
            and "data.ecmwf.int" in cands[2]
        )

    # 2) Build synthetic .index with cf (control) + pf members 1..30 + unused vars (d, vo, w, tp)
    lines = []
    off = 0
    # Control member (type=cf) must be excluded
    lines.append(json.dumps({
        "stream": "enfo", "type": "cf", "levtype": "sfc", "param": "sp", "_offset": off, "_length": 1000,
    }))
    off += 1000

    for mbr in range(1, 31):
        # Mix int and string 'number' representations
        num_val = mbr if (mbr % 2 == 0) else str(mbr)
        for lvl in fd.ECMWF_PRESSURE_LEVELS_HPA:
            for p in ("t", "q", "u", "v", "gh", "w", "vo"):
                # Small 4096 B unused var records sit between wanted records -> should coalesce with max_gap_bytes=65536
                length = 4096 if p in ("w", "vo") else 10000
                lines.append(json.dumps({
                    "stream": "enfo", "type": "pf", "number": num_val, "levtype": "pl",
                    "levelist": str(lvl), "param": p, "_offset": off, "_length": length,
                }))
                off += length
        # Insert a 120 KiB gap (> 65536 B) of unused vars before surface records
        lines.append(json.dumps({
            "stream": "enfo", "type": "pf", "number": num_val, "levtype": "pl",
            "levelist": "500", "param": "d", "_offset": off, "_length": 120000,
        }))
        off += 120000
        for p in ("sp", "2t", "2d", "10u", "10v", "tp"):
            length = 5000
            lines.append(json.dumps({
                "stream": "enfo", "type": "pf", "number": num_val, "levtype": "sfc",
                "param": p, "_offset": off, "_length": length,
            }))
            off += length

    entries = fd._parse_ecmwf_index("\n".join(lines) + "\n")
    assert entries[0]["type"] == "cf" and entries[0]["number"] == ""
    assert entries[1]["type"] == "pf" and entries[1]["number"] == "1"

    selected = fd.select_ecmwf_ens_index_records(entries, n_members=24)
    # Exact 75 msgs/member * 24 members = 1,800 messages
    assert len(selected) == 75 * 24
    assert {int(r["number"]) for r in selected} == set(range(1, 25))
    assert all(r["type"] == "pf" for r in selected)
    assert all(r["param"] not in ("w", "vo", "d", "tp") for r in selected)

    # 3) Gap-tolerant coalescing:
    #    - Strict (max_gap_bytes=0) splits across every 8 KiB (w+vo) gap -> hundreds of spans
    #    - Gap-tolerant (max_gap_bytes=65536) collapses every 8 KiB (w+vo) & 5 KiB (tp) gap
    #      while splitting cleanly across each member's 120 KiB 'd' gap (24 splits -> 25 spans)!
    spans_strict = fd._coalesce_contiguous_ranges(selected, max_gap_bytes=0)
    spans_gap = fd._coalesce_contiguous_ranges(selected, max_gap_bytes=65536)
    assert len(spans_strict) > 300
    assert len(spans_gap) == 25

    groups = fd._group_ecmwf_records_into_spans(selected, max_gap_bytes=65536, max_span_bytes=64 * 1024 * 1024)
    assert len(groups) == 25
    assert sum(len(recs) for _, recs in groups) == len(selected)
    for (b0, b1), recs in groups:
        for r in recs:
            assert r["offset"] >= b0 and r["end"] <= b1

    # 4) Per-(member, level) fallback z->gh and r->q when gh or q is absent
    fb_lines = [
        json.dumps({"type": "pf", "number": "1", "levtype": "pl", "levelist": "500", "param": "t", "_offset": 0, "_length": 100}),
        json.dumps({"type": "pf", "number": "1", "levtype": "pl", "levelist": "500", "param": "u", "_offset": 100, "_length": 100}),
        json.dumps({"type": "pf", "number": "1", "levtype": "pl", "levelist": "500", "param": "v", "_offset": 200, "_length": 100}),
        json.dumps({"type": "pf", "number": "1", "levtype": "pl", "levelist": "500", "param": "z", "_offset": 300, "_length": 100}),
        json.dumps({"type": "pf", "number": "1", "levtype": "pl", "levelist": "500", "param": "r", "_offset": 400, "_length": 100}),
    ]
    fb_sel = fd.select_ecmwf_ens_index_records(fd._parse_ecmwf_index("\n".join(fb_lines)), n_members=2)
    assert {r["param"] for r in fb_sel} == {"t", "u", "v", "z", "r"}


def test_ecmwf_ens_in_memory_eccodes_decode_and_bbox_crop(monkeypatch):
    """Verify eccodes.codes_new_from_message decode, lon wrap normalization, bitmap NaN, and bbox crop."""
    # Global 1-deg test grid (181 x 360) with ECMWF lon starting at 180.0 (wrapping to +179.0) and lat N->S
    nj, ni = 181, 360
    lat_orig = np.linspace(90.0, -90.0, nj)
    lon_orig_raw = (180.0 + np.arange(ni, dtype=np.float64)) % 360.0
    lon_norm = ((lon_orig_raw + 180.0) % 360.0) - 180.0
    lat2, lon2 = np.meshgrid(lat_orig, lon_norm, indexing="ij")
    field = (250.0 + 0.3 * lat2 + 0.1 * lon2).astype(np.float64)
    field[0, 0] = 9999.0  # bitmap missing sentinel outside bbox

    released: list[int] = []

    class _FakeEccodes:
        @staticmethod
        def codes_new_from_message(msg_bytes: bytes) -> int:
            assert msg_bytes == b"GRIB2_FAKE_MSG"
            return 42

        @staticmethod
        def codes_get(gid: int, key: str):
            assert gid == 42
            return {
                "Ni": ni,
                "Nj": nj,
                "latitudeOfFirstGridPointInDegrees": 90.0,
                "latitudeOfLastGridPointInDegrees": -90.0,
                "longitudeOfFirstGridPointInDegrees": 180.0,
                "iDirectionIncrementInDegrees": 1.0,
                "iScansNegatively": 0,
                "bitmapPresent": 1,
                "missingValue": 9999.0,
            }[key]

        @staticmethod
        def codes_get_array(gid: int, key: str):
            assert gid == 42
            if key == "distinctLatitudes":
                return lat_orig[::-1]  # Deliberately ascending to verify scan-order orientation fix
            if key == "distinctLongitudes":
                return lon_orig_raw
            raise KeyError(key)

        @staticmethod
        def codes_get_values(gid: int):
            assert gid == 42
            return field.ravel()

        @staticmethod
        def codes_release(gid: int) -> None:
            released.append(gid)

    monkeypatch.setitem(sys.modules, "eccodes", _FakeEccodes)

    na_bbox = (25.0, -130.0, 55.0, -65.0)
    lat_sub, lon_sub, vals_sub = fd._decode_ecmwf_ens_grib_message(
        b"GRIB2_FAKE_MSG", bbox=na_bbox, bbox_pad_deg=1.0
    )
    assert released == [42]
    assert np.all(np.diff(lat_sub) > 0)
    assert np.all(np.diff(lon_sub) > 0)
    assert lat_sub[0] >= 24.0 and lat_sub[-1] <= 56.0
    assert lon_sub[0] >= -131.0 and lon_sub[-1] <= -64.0
    assert vals_sub.shape == (lat_sub.size, lon_sub.size)
    # Cropped grid is ~33x67 (~3.4% of global 181x360) and matches analytical lat/lon formula exactly
    la_s2, lo_s2 = np.meshgrid(lat_sub, lon_sub, indexing="ij")
    np.testing.assert_allclose(vals_sub, 250.0 + 0.3 * la_s2 + 0.1 * lo_s2, atol=1e-10)


def test_ecmwf_ens_subterranean_masking_and_pbl_anchor_rockies_and_plains():
    """Verify subterranean masking, 2m/10m PBL anchoring, mixing ratio conversion, and isothermal top."""
    p_hpa = np.array(fd.ECMWF_PRESSURE_LEVELS_HPA, dtype=np.float64)  # 1000 .. 10 hPa
    p_pa = p_hpa * 100.0
    nlev = p_hpa.size
    ny_c, nx_c = 2, 3

    # Column 0: Rockies (h_topo=2500 m, sp=74500 Pa) -> 1000, 925, 850 hPa subterranean!
    # Column 1: Plains  (h_topo=200 m,  sp=99500 Pa) -> 1000 hPa masked (p > sp - 1500), 925 hPa valid!
    # Column 2: Coast   (h_topo=0 m,    sp=102500 Pa) -> 1000 hPa valid (p <= 101000, gh=210 m > 30 m)!
    h_topo_c = np.array([
        [2500.0, 200.0, 0.0],
        [2500.0, 200.0, 0.0],
    ], dtype=np.float64)
    sp = np.array([
        [74500.0, 99500.0, 102500.0],
        [74500.0, 99500.0, 102500.0],
    ], dtype=np.float64)

    # Standard-like geopotential heights (with slight surface pressure offset for column 2)
    z_std = 44330.0 * (1.0 - (p_pa / 101325.0) ** 0.190295)
    gh_pl = np.broadcast_to(z_std[:, None, None], (nlev, ny_c, nx_c)).copy()
    gh_pl[:, :, 2] += 100.0  # 1000 hPa at ~211 m > 30 m on high-pressure coastal column

    # Smooth tropospheric + stratospheric temperature, specific humidity, and winds
    t_base = np.where(z_std <= 11000.0, 288.0 - 0.0065 * z_std, 216.5)
    t_pl = np.broadcast_to(t_base[:, None, None], (nlev, ny_c, nx_c)).copy()
    q_pl = np.broadcast_to(np.clip(0.012 * np.exp(-z_std / 2800.0), 1e-6, 0.02)[:, None, None], (nlev, ny_c, nx_c)).copy()
    u_pl = np.broadcast_to((5.0 + 0.0015 * z_std)[:, None, None], (nlev, ny_c, nx_c)).copy()
    v_pl = np.broadcast_to((-2.0 + 0.0005 * z_std)[:, None, None], (nlev, ny_c, nx_c)).copy()

    # Distinct surface 2m/10m anchors
    t2m = np.array([[270.0, 282.0, 285.0], [270.0, 282.0, 285.0]], dtype=np.float64)
    d2m = np.array([[265.0, 276.0, 281.0], [265.0, 276.0, 281.0]], dtype=np.float64)
    u10m = np.array([[3.5, 6.0, 8.5], [3.5, 6.0, 8.5]], dtype=np.float64)
    v10m = np.array([[-1.5, 2.5, -4.0], [-1.5, 2.5, -4.0]], dtype=np.float64)

    # Custom vertical target levels spanning 2m AGL, 10m AGL, mid-PBL, mid-trop, and above 10 hPa (34 km)
    z_agl_levels = np.array([2.0, 10.0, 250.0, 1500.0, 5000.0, 12000.0, 34000.0], dtype=np.float64)
    z_s_c = h_topo_c[None, :, :] + z_agl_levels[:, None, None]
    z_s_c[-1] = 34000.0  # Strictly above 10 hPa (~31 km) everywhere

    out_clean = fd.regrid_ecmwf_ens_member_vertical(
        p_hpa=p_hpa, t_pl=t_pl, u_pl=u_pl, v_pl=v_pl, gh_pl=gh_pl, q_pl=q_pl,
        sp=sp, t2m=t2m, d2m=d2m, u10m=u10m, v10m=v10m, h_topo_c=h_topo_c, z_s_c=z_s_c,
    )

    # 1) Corrupt subterranean levels (1000, 925, 850 hPa over Rockies col 0; 1000 hPa over Plains col 1)
    t_corrupt = t_pl.copy()
    q_corrupt = q_pl.copy()
    u_corrupt = u_pl.copy()
    v_corrupt = v_pl.copy()
    for l_sub in (0, 1, 2):  # 1000, 925, 850 hPa
        t_corrupt[l_sub, :, 0] = 399.0
        q_corrupt[l_sub, :, 0] = 0.039
        u_corrupt[l_sub, :, 0] = 250.0
        v_corrupt[l_sub, :, 0] = -250.0
    t_corrupt[0, :, 1] = 399.0
    u_corrupt[0, :, 1] = 250.0

    out_corrupt = fd.regrid_ecmwf_ens_member_vertical(
        p_hpa=p_hpa, t_pl=t_corrupt, u_pl=u_corrupt, v_pl=v_corrupt, gh_pl=gh_pl, q_pl=q_corrupt,
        sp=sp, t2m=t2m, d2m=d2m, u10m=u10m, v10m=v10m, h_topo_c=h_topo_c, z_s_c=z_s_c,
    )

    # Subterranean corruption must produce 0-ULP bit-identical output on Rockies AND Plains!
    for vn in ("T", "qv", "u", "v", "psfc"):
        assert np.array_equal(out_clean[vn], out_corrupt[vn]), f"Subterranean leak detected in {vn}"
        assert np.all(np.isfinite(out_clean[vn]))

    # 2) Exact 2m temperature & Bolton q_2m mixing ratio anchor at k=0 (z_0 = h_topo + 2 m)
    np.testing.assert_allclose(out_clean["T"][0], t2m, atol=1e-4)
    td_c = d2m - 273.15
    e_2m = 611.2 * np.exp(17.67 * td_c / (td_c + 243.5))
    q_2m_exp = 0.62197 * e_2m / np.maximum(100.0, sp - e_2m)
    np.testing.assert_allclose(out_clean["qv"][0], q_2m_exp, rtol=1e-4, atol=1e-6)

    # 3) Exact 10m wind anchor at k=1 (z_0u = h_topo + 10 m)
    np.testing.assert_allclose(out_clean["u"][1], u10m, atol=1e-5)
    np.testing.assert_allclose(out_clean["v"][1], v10m, atol=1e-5)

    # 4) Rockies mid-PBL (z = 2750 m, between anchor 2510 m and 700 hPa ~3012 m) interpolates linearly to 700 hPa
    z_700 = gh_pl[3, 0, 0]
    w_u_exp = (2750.0 - 2510.0) / (z_700 - 2510.0)
    u_exp_rockies = (1.0 - w_u_exp) * u10m[0, 0] + w_u_exp * u_pl[3, 0, 0]
    np.testing.assert_allclose(out_clean["u"][2, 0, 0], u_exp_rockies, atol=1e-4)

    # 5) Above 10 hPa (z = 34 km), extrapolate_isothermal_top holds T(34 km) == T(10 hPa)
    np.testing.assert_allclose(out_clean["T"][-1], t_pl[-1], atol=1e-3)

    # 6) psfc stored in Pascals
    np.testing.assert_allclose(out_clean["psfc"], sp, atol=1e-2)


def test_atomic_netcdf4_schema_roundtrip_1time_and_2time(tmp_path):
    """Verify real NetCDF-4 atomic write (.tmp.<pid> + replace), 1-time & 2-time schema, and finite checks."""
    rng = np.random.default_rng(12345)
    ne, nz, ny_c, nx_c = 4, 10, 6, 8

    def _make_arrays(nt: int):
        T = (270.0 + 15.0 * rng.standard_normal((nt, ne, nz, ny_c, nx_c))).astype(np.float32)
        T = np.clip(T, 190.0, 320.0)
        qv = np.clip(0.005 + 0.003 * rng.random((nt, ne, nz, ny_c, nx_c)), 1e-6, 0.025).astype(np.float32)
        u = (10.0 * rng.standard_normal((nt, ne, nz, ny_c, nx_c))).astype(np.float32)
        v = (8.0 * rng.standard_normal((nt, ne, nz, ny_c, nx_c))).astype(np.float32)
        psfc = (98000.0 + 2000.0 * rng.standard_normal((nt, ne, ny_c, nx_c))).astype(np.float32)
        return T, qv, u, v, psfc

    # (a) 1-time NetCDF-4 round-trip
    T1, qv1, u1, v1, ps1 = _make_arrays(1)
    p1 = tmp_path / "echo_ecmwf_ens_1t.nc"
    fd.write_coarse_ensemble_netcdf(
        p1, T=T1, qv=qv1, u=u1, v=v1, psfc=ps1, time_s=[10800.0],
        dual_res_stride=10, cycle_utc=datetime(2026, 12, 31, 0, 0, tzinfo=timezone.utc),
        domain="hrrr_hrdps_2km",
    )
    assert p1.exists() and not list(tmp_path.glob("*.tmp.*"))
    r1 = _read_netcdf4_for_test(p1)
    assert r1["dims"] == {"time": 1, "ens": ne, "z": nz, "y": ny_c, "x": nx_c}
    assert r1["var_dims"]["T"] == ("time", "ens", "z", "y", "x")
    assert r1["var_dims"]["psfc"] == ("time", "ens", "y", "x")
    assert r1["var_dims"]["time_s"] == ("time",)
    assert r1["attrs"]["dual_res_stride"] == 10
    assert r1["attrs"]["temp_var"] == "T"
    assert r1["attrs"]["wind_frame"] == "earth"
    assert r1["attrs"]["source"] == "ECMWF_IFS_ENS_0p25"
    np.testing.assert_allclose(r1["variables"]["T"], T1, atol=2e-3)
    np.testing.assert_allclose(r1["variables"]["qv"], qv1, atol=1e-5)
    np.testing.assert_allclose(r1["variables"]["u"], u1, atol=2e-3)
    np.testing.assert_allclose(r1["variables"]["v"], v1, atol=2e-3)
    np.testing.assert_allclose(r1["variables"]["psfc"], ps1, atol=2e-3)
    np.testing.assert_allclose(r1["variables"]["time_s"], [10800.0], atol=1e-9)

    # (b) 2-time 4D-EnVar NetCDF-4 round-trip (f000 & f003 -> time_s = [0.0, 10800.0])
    T2, qv2, u2, v2, ps2 = _make_arrays(2)
    p2 = tmp_path / "echo_ecmwf_ens_2t.nc"
    fd.write_coarse_ensemble_netcdf(
        p2, T=T2, qv=qv2, u=u2, v=v2, psfc=ps2, time_s=[0.0, 10800.0],
        dual_res_stride=10, cycle_utc=datetime(2026, 12, 31, 0, 0, tzinfo=timezone.utc),
    )
    assert p2.exists() and not list(tmp_path.glob("*.tmp.*"))
    r2 = _read_netcdf4_for_test(p2)
    assert r2["dims"] == {"time": 2, "ens": ne, "z": nz, "y": ny_c, "x": nx_c}
    assert r2["var_dims"]["T"] == ("time", "ens", "z", "y", "x")
    assert r2["var_dims"]["psfc"] == ("time", "ens", "y", "x")
    np.testing.assert_allclose(r2["variables"]["time_s"], [0.0, 10800.0], atol=1e-9)
    np.testing.assert_allclose(r2["variables"]["T"], T2, atol=2e-3)
    np.testing.assert_allclose(r2["variables"]["psfc"], ps2, atol=2e-3)

    # (c) Backward-compatible 4D squeezed single-time option
    p4d = tmp_path / "echo_ecmwf_ens_4d.nc"
    fd.write_coarse_ensemble_netcdf(
        p4d, T=T1, qv=qv1, u=u1, v=v1, psfc=ps1, time_s=[0.0],
        dual_res_stride=8, squeeze_single_time=True,
    )
    r4d = _read_netcdf4_for_test(p4d)
    assert r4d["var_dims"]["T"] == ("ens", "z", "y", "x")
    assert r4d["var_dims"]["psfc"] == ("ens", "y", "x")
    assert r4d["attrs"]["dual_res_stride"] == 8

    # (d) Finite validation rejects NaN/Inf/negative qv cleanly without leaving tmp files
    T_bad = T1.copy()
    T_bad[0, 0, 0, 0, 0] = np.nan
    p_bad = tmp_path / "echo_bad.nc"
    with pytest.raises(ValueError, match="Non-finite"):
        fd.write_coarse_ensemble_netcdf(p_bad, T=T_bad, qv=qv1, u=u1, v=v1, psfc=ps1, time_s=[0.0])
    assert not p_bad.exists()
    assert not list(tmp_path.glob("*.tmp.*"))


def test_end_to_end_ecmwf_ens_fetch_build_with_failover_and_2_leads(monkeypatch, tmp_path):
    """End-to-end offline fetch_and_build_ecmwf_ens_coarse_nc test with S3->CDN failover and 2 lead times."""
    # Verify exact continental coarse grid geometry matches C++ DualResEnVarOp (320x256x60 at stride=10)
    cgrid_na = fd.compute_coarse_dual_res_grid(PRESETS["hrrr_hrdps_2km"], dual_res_stride=10)
    assert (cgrid_na["nx_c"], cgrid_na["ny_c"], cgrid_na["nz"]) == (320, 256, 60)

    # Small synthetic GridPreset for fast end-to-end pipeline verification
    mini = GridPreset(
        name="ens_test_mini", nx=60, ny=40, nz=12,
        dx=20000.0, dy=20000.0, z_top=32000.0, dz_stretch=2.0,
        ref_lat=42.0, ref_lon=-100.0, truelat1=35.0, truelat2=50.0,
    )
    n_mem = 4
    src_lat = np.linspace(25.0, 58.0, 18)
    src_lon = np.linspace(-125.0, -75.0, 26)
    p_levels = list(fd.ECMWF_PRESSURE_LEVELS_HPA)

    # Build synthetic binary blob + .index for each lead hour (f000 and f003)
    # Each fake message payload packs (lead_hr, member, param_code, level_hpa) in 16 bytes
    param_to_id = {"t": 1, "q": 2, "u": 3, "v": 4, "gh": 5, "sp": 6, "2t": 7, "2d": 8, "10u": 9, "10v": 10}
    id_to_param = {v: k for k, v in param_to_id.items()}

    lead_blobs: dict[int, tuple[bytes, bytes]] = {}
    for lh in (0, 3):
        idx_lines = []
        blob_parts = []
        off = 0
        for mbr in range(1, n_mem + 1):
            for lvl in p_levels:
                for p in ("t", "q", "u", "v", "gh"):
                    msg = struct.pack("<iiii", lh, mbr, param_to_id[p], int(lvl))
                    idx_lines.append(json.dumps({
                        "stream": "enfo", "type": "pf", "number": str(mbr), "levtype": "pl",
                        "levelist": str(lvl), "param": p, "_offset": off, "_length": len(msg),
                    }))
                    blob_parts.append(msg)
                    off += len(msg)
            # Small 64 B unused gap (coalesced by max_gap_bytes=65536)
            blob_parts.append(b"\x00" * 64)
            off += 64
            for p in ("sp", "2t", "2d", "10u", "10v"):
                msg = struct.pack("<iiii", lh, mbr, param_to_id[p], 0)
                idx_lines.append(json.dumps({
                    "stream": "enfo", "type": "pf", "number": str(mbr), "levtype": "sfc",
                    "param": p, "_offset": off, "_length": len(msg),
                }))
                blob_parts.append(msg)
                off += len(msg)
        lead_blobs[lh] = (("\n".join(idx_lines) + "\n").encode("utf-8"), b"".join(blob_parts))

    cdn_failover_hits: list[str] = []

    def _fake_http_fetch(url, byte_range=None, **kw):
        lh = 3 if "-3h-" in url else 0
        # Force GCS + AWS S3 failure on lead 3 to exercise 3-tier failover to data.ecmwf.int!
        if lh == 3 and ("storage.googleapis.com" in url or "amazonaws.com" in url):
            raise urllib.error.HTTPError(url, 503, "SlowDown", {}, None)
        if "data.ecmwf.int" in url:
            cdn_failover_hits.append(url)
        idx_b, grib_b = lead_blobs[lh]
        if url.endswith(".index"):
            return idx_b
        b0, b1 = byte_range
        return grib_b[b0 : b1 + 1]

    def _fake_decoder(msg_bytes: bytes, *, bbox=None, bbox_pad_deg=1.0):
        lh, mbr, pid, lvl = struct.unpack("<iiii", msg_bytes)
        p = id_to_param[pid]
        la2, lo2 = np.meshgrid(src_lat, src_lon, indexing="ij")
        m_shift = 0.8 * (mbr - 2.5)
        t_shift = 0.5 * lh
        if p == "gh":
            z_std = 44330.0 * (1.0 - ((lvl * 100.0) / 101325.0) ** 0.190295)
            vals = np.full_like(la2, z_std + 15.0 * m_shift)
        elif p == "t":
            z_std = 44330.0 * (1.0 - ((lvl * 100.0) / 101325.0) ** 0.190295)
            vals = np.where(z_std <= 11000.0, 286.0 - 0.0062 * z_std, 218.0) + 0.5 * m_shift + 0.2 * t_shift - 0.15 * (la2 - 40.0)
        elif p == "q":
            z_std = 44330.0 * (1.0 - ((lvl * 100.0) / 101325.0) ** 0.190295)
            vals = np.full_like(la2, np.clip(0.010 * np.exp(-z_std / 2800.0) * (1.0 + 0.05 * m_shift), 1e-6, 0.025))
        elif p == "u":
            vals = 8.0 + 0.01 * (1000.0 - lvl) + 1.2 * m_shift + 0.4 * t_shift + 0.0 * la2
        elif p == "v":
            vals = -2.0 + 0.7 * m_shift - 0.3 * t_shift + 0.0 * la2
        elif p == "sp":
            vals = 96000.0 + 250.0 * m_shift - 80.0 * t_shift + 0.0 * la2
        elif p == "2t":
            vals = 280.0 + 0.6 * m_shift + 0.3 * t_shift - 0.15 * (la2 - 40.0)
        elif p == "2d":
            vals = 275.0 + 0.4 * m_shift + 0.2 * t_shift - 0.15 * (la2 - 40.0)
        elif p == "10u":
            vals = 4.5 + 0.8 * m_shift + 0.2 * t_shift + 0.0 * la2
        elif p == "10v":
            vals = -1.2 + 0.5 * m_shift - 0.1 * t_shift + 0.0 * la2
        else:
            raise AssertionError(p)
        return fd._crop_latlon_grid_to_bbox(src_lat, src_lon, vals, bbox, bbox_pad_deg=bbox_pad_deg)

    monkeypatch.setattr(fd, "_http_fetch_bytes", _fake_http_fetch)
    out_nc = tmp_path / "echo_ecmwf_ens_coarse.nc"
    cyc = datetime(2026, 12, 31, 0, 0, tzinfo=timezone.utc)
    meta = fd.fetch_and_build_ecmwf_ens_coarse_nc(
        cyc, [0, 3], out_nc,
        preset=mini, domain="ens_test_mini", dual_res_stride=10, n_members=n_mem,
        max_workers=4, retries=1, backoff_base=0.0, decode_msg_fn=_fake_decoder,
    )

    assert out_nc.exists()
    assert len(cdn_failover_hits) >= 2  # Both .index and .grib2 failed over on lead 3
    assert meta["shape"] == [2, 4, 12, 4, 6]
    assert meta["time_s"] == [0.0, 10800.0]
    assert meta["dual_res_stride"] == 10

    rd = _read_netcdf4_for_test(out_nc)
    assert rd["dims"] == {"time": 2, "ens": 4, "z": 12, "y": 4, "x": 6}
    assert rd["attrs"]["dual_res_stride"] == 10
    assert rd["attrs"]["temp_var"] == "T"
    assert rd["attrs"]["wind_frame"] == "earth"
    np.testing.assert_allclose(rd["variables"]["time_s"], [0.0, 10800.0])
    # Non-zero ensemble spread across members AND non-zero baroclinic evolution from f000 -> f003
    assert float(np.std(rd["variables"]["T"][0], axis=0).mean()) > 0.2
    assert float(np.abs(rd["variables"]["T"][1] - rd["variables"]["T"][0]).mean()) > 0.2
    assert float(np.abs(rd["variables"]["psfc"][1] - rd["variables"]["psfc"][0]).mean()) > 100.0


def test_rapid_refresh_final_hour_5leg_manifest_and_0_15_30_waypoints(monkeypatch, tmp_path):
    """Verify --rapid-refresh-final-hour 5-leg schedule, [0,15,30] waypoints, and --ecmwf-ens CLI wiring."""
    ap = cpb.build_arg_parser()

    # 1) Backward-compatible defaults (both rapid-refresh and ecmwf-ens disabled by default)
    args_def = ap.parse_args(["--cycle", "2026-12-31T00:00:00Z", "--out-dir", str(tmp_path)])
    assert args_def.rapid_refresh_final_hour is False
    assert args_def.ecmwf_ens is False
    assert args_def.ecmwf_ens_members == 24
    assert args_def.ecmwf_ens_stride == 10

    # 2) ECMWF ENS cycle/lead resolution (synoptic 00Z vs off-synoptic 03Z)
    p_cyc, p_leads, t_s, base_l = cpb.resolve_ecmwf_ens_cycle_and_leads(
        datetime(2026, 12, 31, 0, 0, tzinfo=timezone.utc), boost_hours=3
    )
    assert p_cyc == datetime(2026, 12, 31, 0, 0, tzinfo=timezone.utc)
    assert p_leads == [0, 3] and t_s == [0.0, 10800.0] and base_l == 0

    p_cyc3, p_leads3, t_s3, base_l3 = cpb.resolve_ecmwf_ens_cycle_and_leads(
        datetime(2026, 12, 31, 3, 0, tzinfo=timezone.utc), boost_hours=3
    )
    assert p_cyc3 == datetime(2026, 12, 31, 0, 0, tzinfo=timezone.utc)
    assert p_leads3 == [3, 6] and t_s3 == [0.0, 10800.0] and base_l3 == 3

    # 3) Rapid-refresh 5-leg schedule for 3h boost (00Z -> 03Z)
    t0 = datetime(2026, 12, 31, 0, 0, tzinfo=timezone.utc)
    sched_std = cpb.build_boost_leg_schedule(t0, 3, rapid_refresh_final_hour=False)
    assert len(sched_std) == 4
    assert [s["tag"] for s in sched_std] == ["0000z", "0100z", "0200z", "0300z"]
    assert [s["duration_min"] for s in sched_std] == [0.0, 60.0, 60.0, 60.0]
    assert all(not s["rapid_refresh"] for s in sched_std)

    sched_rr = cpb.build_boost_leg_schedule(t0, 3, rapid_refresh_final_hour=True)
    assert len(sched_rr) == 5
    assert [s["tag"] for s in sched_rr] == ["0000z", "0100z", "0200z", "0230z", "0300z"]
    assert [s["duration_min"] for s in sched_rr] == [0.0, 60.0, 60.0, 30.0, 30.0]
    assert [s["rapid_refresh"] for s in sched_rr] == [False, False, False, True, True]
    assert [s["is_final_hour"] for s in sched_rr] == [False, False, False, True, True]

    # 4) 30-min sub-hourly waypoints -> exact [0.0, 15.0, 30.0] min
    rad_dir = tmp_path / "rr_rad"
    raw_dir = tmp_path / "rr_raw"
    rad_dir.mkdir()
    raw_dir.mkdir()
    p_0200 = rad_dir / "mrms_0200z.nc"
    p_0230 = rad_dir / "mrms_0230z.nc"
    p_0300 = rad_dir / "mrms_0300z.nc"
    for p in (p_0200, p_0230, p_0300):
        p.write_bytes(b"R" * 250_000)

    def _fake_mrms_wp(cyc_utc, bbox, dst_path, raw_rad, **kw):
        Path(dst_path).write_bytes(b"W" * 70_000)
        return {"path": str(dst_path)}

    wps_a = cpb.fetch_subhourly_lh_iau_waypoints(
        "leg3_0230z", datetime(2026, 12, 31, 2, 0, tzinfo=timezone.utc),
        str(p_0200), str(p_0230), (30.0, -110.0, 50.0, -80.0), rad_dir, raw_dir,
        levels_km=(1.0, 3.0), stride=1, step_min=15, leg_duration_min=30, fetch_fn=_fake_mrms_wp,
    )
    assert wps_a is not None
    assert [w["time_min"] for w in wps_a] == [0.0, 15.0, 30.0]
    assert [Path(w["path"]).name for w in wps_a] == ["mrms_0200z.nc", "mrms_0215z.nc", "mrms_0230z.nc"]

    wps_b = cpb.fetch_subhourly_lh_iau_waypoints(
        "leg4_0300z", datetime(2026, 12, 31, 2, 30, tzinfo=timezone.utc),
        str(p_0230), str(p_0300), (30.0, -110.0, 50.0, -80.0), rad_dir, raw_dir,
        levels_km=(1.0, 3.0), stride=1, step_min=15, leg_duration_min=30, fetch_fn=_fake_mrms_wp,
    )
    assert wps_b is not None
    assert [w["time_min"] for w in wps_b] == [0.0, 15.0, 30.0]
    assert [Path(w["path"]).name for w in wps_b] == ["mrms_0230z.nc", "mrms_0245z.nc", "mrms_0300z.nc"]

    # 5) Full colab_v53_prep_boost.main() end-to-end offline check:
    #    (a) WITH --rapid-refresh-final-hour --ecmwf-ens -> 5-leg manifest + ecmwf_ens_nc
    #    (b) WITHOUT flags -> legacy 4-leg manifest (zero regression!)
    obs_windows: list[tuple[str, float]] = []

    def _fake_base_prep(*a, **kw):
        return "ecmwf"

    def _fake_build_leg_obs(name, bbox, t_start, t_end, out_csv, cache_dir, **kw):
        obs_windows.append((name, (t_end - t_start).total_seconds() / 60.0))
        Path(out_csv).write_text("METAR_TEST\n", encoding="utf-8")
        return 10

    def _fake_mrms_main(cyc_utc, bbox, dst_path, raw_rad, **kw):
        Path(dst_path).write_bytes(b"M" * 250_000)
        return {"path": str(dst_path)}

    def _fake_ens_builder(cyc, leads, dst_path, **kw):
        Path(dst_path).write_bytes(b"E" * 2_000_000)
        return {
            "path": str(dst_path),
            "shape": [len(leads), int(kw["n_members"]), 40, 8, 8],
            "n_members": int(kw["n_members"]),
            "dual_res_stride": int(kw["dual_res_stride"]),
            "lead_hours": list(leads),
            "time_s": list(kw["time_s"]),
            "cycle_utc": cyc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "size_bytes": 2_000_000,
        }

    import ingest_fused_radar
    monkeypatch.setattr(cpb, "run_base_prep", _fake_base_prep)
    monkeypatch.setattr(cpb, "build_leg_obs", _fake_build_leg_obs)
    monkeypatch.setattr(ingest_fused_radar, "fetch_mrms_goes_fused_radar", _fake_mrms_main)
    monkeypatch.setattr(fd, "fetch_and_build_ecmwf_ens_coarse_nc", _fake_ens_builder)

    out_rr = tmp_path / "run_rr"
    monkeypatch.setattr(
        sys, "argv",
        [
            "colab_v53_prep_boost.py",
            "--repo-root", str(REPO_ROOT),
            "--domain", "hrrr_hrdps_mini",
            "--driver", "ecmwf",
            "--cycle", "2026-12-31T00:00:00Z",
            "--boost-hours", "3",
            "--forecast-hours", "6",
            "--rapid-refresh-final-hour",
            "--ecmwf-ens",
            "--ecmwf-ens-members", "24",
            "--ecmwf-ens-stride", "10",
            "--out-dir", str(out_rr),
        ],
    )
    assert cpb.main() == 0
    mf_rr = json.loads((out_rr / "boost_manifest.json").read_text(encoding="utf-8"))
    assert mf_rr["rapid_refresh_final_hour"] is True
    assert mf_rr["ecmwf_ens_nc"] == str((out_rr / "case" / "echo_ecmwf_ens_coarse.nc").resolve())
    assert mf_rr["ecmwf_ens_members"] == 24
    assert mf_rr["ecmwf_ens_stride"] == 10
    assert mf_rr["ecmwf_ens_leads"] == [0, 3]
    assert mf_rr["ecmwf_ens_time_s"] == [0.0, 10800.0]

    legs_rr = mf_rr["legs"]
    assert len(legs_rr) == 5
    assert [l["duration_min"] for l in legs_rr] == [0.0, 60.0, 60.0, 30.0, 30.0]
    assert [Path(l["obs_csv"]).name for l in legs_rr] == [
        "obs_hr_0000z.csv", "obs_hr_0100z.csv", "obs_hr_0200z.csv", "obs_hr_0230z.csv", "obs_hr_0300z.csv"
    ]
    assert [Path(l["mrms_goes"]).name for l in legs_rr] == [
        "mrms_0000z.nc", "mrms_0100z.nc", "mrms_0200z.nc", "mrms_0230z.nc", "mrms_0300z.nc"
    ]
    assert legs_rr[3]["rapid_refresh"] is True and legs_rr[3]["lh_iau_minutes"] == 30.0
    assert legs_rr[4]["rapid_refresh"] is True and legs_rr[4]["lh_iau_minutes"] == 30.0
    assert "rapid_refresh" not in legs_rr[1] and "rapid_refresh" not in legs_rr[2]
    assert [w["time_min"] for w in legs_rr[3]["lh_iau_radar_waypoints"]] == [0.0, 15.0, 30.0]
    assert [w["time_min"] for w in legs_rr[4]["lh_iau_radar_waypoints"]] == [0.0, 15.0, 30.0]
    assert [w for _, w in obs_windows] == [0.0, 60.0, 60.0, 30.0, 30.0]

    # (b) Disabled flags -> exact 4-leg backward-compatible manifest
    obs_windows.clear()
    out_std = tmp_path / "run_std"
    monkeypatch.setattr(
        sys, "argv",
        [
            "colab_v53_prep_boost.py",
            "--repo-root", str(REPO_ROOT),
            "--domain", "hrrr_hrdps_mini",
            "--driver", "ecmwf",
            "--cycle", "2026-12-31T00:00:00Z",
            "--boost-hours", "3",
            "--forecast-hours", "6",
            "--out-dir", str(out_std),
        ],
    )
    assert cpb.main() == 0
    mf_std = json.loads((out_std / "boost_manifest.json").read_text(encoding="utf-8"))
    assert "rapid_refresh_final_hour" not in mf_std
    assert "ecmwf_ens_nc" not in mf_std
    assert len(mf_std["legs"]) == 4
    assert [l["duration_min"] for l in mf_std["legs"]] == [0.0, 60.0, 60.0, 60.0]
    assert mf_std["legs"][3]["lh_iau_radar_waypoints"] is not None
    assert [w["time_min"] for w in mf_std["legs"][3]["lh_iau_radar_waypoints"]] == [0.0, 15.0, 30.0, 45.0, 60.0]


def test_ecmwf_ens_0p1_split_fetch_fallback_and_cli_wiring(monkeypatch, tmp_path):
    """Verify --ecmwf-ens-res 0p1 split -pl/-sfc fetch, 0p1->0p25 fallback on 404, and CLI/notebook wiring."""
    # 1) 0p1 split URLs across all 4 cycles (00/06/12/18Z)
    for hh in (0, 6, 12, 18):
        dt = datetime(2026, 12, 31, hh, 0, tzinfo=timezone.utc)
        assert fd.build_ecmwf_ens_grib_url(dt, 3, resolution="0p1", subset="pl") == (
            f"https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/"
            f"20261231/{hh:02d}z/ifs/0p1/enfo/20261231{hh:02d}0000-3h-enfo-ef-pl.grib2"
        )
        assert fd.build_ecmwf_ens_grib_url(dt, 3, base_url=fd.ECMWF_CDN_BASE, resolution="0p1", subset="sfc", ext="index") == (
            f"https://data.ecmwf.int/forecasts/"
            f"20261231/{hh:02d}z/ifs/0p1/enfo/20261231{hh:02d}0000-3h-enfo-ef-sfc.index"
        )

    # 2) Build synthetic split 0p1 (-pl + -sfc) and combined 0p25 blobs for 3 members
    mini = GridPreset(
        name="ens_0p1_mini", nx=40, ny=30, nz=10,
        dx=20000.0, dy=20000.0, z_top=32000.0, dz_stretch=2.0,
        ref_lat=42.0, ref_lon=-100.0, truelat1=35.0, truelat2=50.0,
    )
    n_mem = 3
    src_lat = np.linspace(28.0, 56.0, 29)
    src_lon = np.linspace(-120.0, -80.0, 41)
    p_levels = list(fd.ECMWF_PRESSURE_LEVELS_HPA)
    param_to_id = {"t": 1, "q": 2, "u": 3, "v": 4, "gh": 5, "sp": 6, "2t": 7, "2d": 8, "10u": 9, "10v": 10}
    id_to_param = {v: k for k, v in param_to_id.items()}

    pl_lines, pl_parts, pl_off = [], [], 0
    sfc_lines, sfc_parts, sfc_off = [], [], 0
    comb_lines, comb_parts, comb_off = [], [], 0
    for mbr in range(1, n_mem + 1):
        for lvl in p_levels:
            for p in ("t", "q", "u", "v", "gh"):
                msg = struct.pack("<iiii", 0, mbr, param_to_id[p], int(lvl))
                pl_lines.append(json.dumps({
                    "stream": "enfo", "type": "pf", "number": str(mbr), "levtype": "pl",
                    "levelist": str(lvl), "param": p, "_offset": pl_off, "_length": len(msg),
                }))
                pl_parts.append(msg)
                pl_off += len(msg)
                comb_lines.append(json.dumps({
                    "stream": "enfo", "type": "pf", "number": str(mbr), "levtype": "pl",
                    "levelist": str(lvl), "param": p, "_offset": comb_off, "_length": len(msg),
                }))
                comb_parts.append(msg)
                comb_off += len(msg)
        for p in ("sp", "2t", "2d", "10u", "10v"):
            msg = struct.pack("<iiii", 0, mbr, param_to_id[p], 0)
            sfc_lines.append(json.dumps({
                "stream": "enfo", "type": "pf", "number": str(mbr), "levtype": "sfc",
                "param": p, "_offset": sfc_off, "_length": len(msg),
            }))
            sfc_parts.append(msg)
            sfc_off += len(msg)
            comb_lines.append(json.dumps({
                "stream": "enfo", "type": "pf", "number": str(mbr), "levtype": "sfc",
                "param": p, "_offset": comb_off, "_length": len(msg),
            }))
            comb_parts.append(msg)
            comb_off += len(msg)

    pl_idx_b, pl_grib_b = ("\n".join(pl_lines) + "\n").encode("utf-8"), b"".join(pl_parts)
    sfc_idx_b, sfc_grib_b = ("\n".join(sfc_lines) + "\n").encode("utf-8"), b"".join(sfc_parts)
    comb_idx_b, comb_grib_b = ("\n".join(comb_lines) + "\n").encode("utf-8"), b"".join(comb_parts)

    def _fake_decoder(msg_bytes: bytes, *, bbox=None, bbox_pad_deg=1.0):
        _, mbr, pid, lvl = struct.unpack("<iiii", msg_bytes)
        p = id_to_param[pid]
        la2, lo2 = np.meshgrid(src_lat, src_lon, indexing="ij")
        m_shift = 0.7 * (mbr - 2.0)
        if p == "gh":
            z_std = 44330.0 * (1.0 - ((lvl * 100.0) / 101325.0) ** 0.190295)
            vals = np.full_like(la2, z_std + 12.0 * m_shift)
        elif p == "t":
            z_std = 44330.0 * (1.0 - ((lvl * 100.0) / 101325.0) ** 0.190295)
            vals = np.where(z_std <= 11000.0, 285.0 - 0.0062 * z_std, 217.5) + 0.5 * m_shift + 0.0 * la2
        elif p == "q":
            z_std = 44330.0 * (1.0 - ((lvl * 100.0) / 101325.0) ** 0.190295)
            vals = np.full_like(la2, np.clip(0.009 * np.exp(-z_std / 2800.0), 1e-6, 0.025))
        elif p == "u":
            vals = 7.0 + m_shift + 0.0 * la2
        elif p == "v":
            vals = -1.5 + 0.5 * m_shift + 0.0 * la2
        elif p == "sp":
            vals = 96500.0 + 200.0 * m_shift + 0.0 * la2
        elif p == "2t":
            vals = 281.0 + 0.4 * m_shift + 0.0 * la2
        elif p == "2d":
            vals = 276.0 + 0.3 * m_shift + 0.0 * la2
        elif p == "10u":
            vals = 4.0 + 0.6 * m_shift + 0.0 * la2
        elif p == "10v":
            vals = -1.0 + 0.4 * m_shift + 0.0 * la2
        else:
            raise AssertionError(p)
        return fd._crop_latlon_grid_to_bbox(src_lat, src_lon, vals, bbox, bbox_pad_deg=bbox_pad_deg)

    # (a) 0p1 split fetch succeeds across -pl and -sfc
    hits_0p1: list[str] = []

    def _fake_http_0p1(url, byte_range=None, **kw):
        hits_0p1.append(url)
        if "/0p1/enfo/" in url and "-pl." in url:
            if url.endswith(".index"):
                return pl_idx_b
            b0, b1 = byte_range
            return pl_grib_b[b0 : b1 + 1]
        if "/0p1/enfo/" in url and "-sfc." in url:
            if url.endswith(".index"):
                return sfc_idx_b
            b0, b1 = byte_range
            return sfc_grib_b[b0 : b1 + 1]
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(fd, "_http_fetch_bytes", _fake_http_0p1)
    cyc = datetime(2026, 12, 31, 6, 0, tzinfo=timezone.utc)
    out_0p1 = tmp_path / "ens_0p1.nc"
    meta_0p1 = fd.fetch_and_build_ecmwf_ens_coarse_nc(
        cyc, [0], out_0p1, preset=mini, domain="ens_0p1_mini",
        dual_res_stride=10, n_members=n_mem, ens_res="0p1",
        max_workers=4, retries=1, backoff_base=0.0, decode_msg_fn=_fake_decoder,
    )
    assert meta_0p1["ecmwf_ens_res"] == "0p1"
    assert any("-enfo-ef-pl." in u for u in hits_0p1)
    assert any("-enfo-ef-sfc." in u for u in hits_0p1)
    rd_0p1 = _read_netcdf4_for_test(out_0p1)
    assert rd_0p1["attrs"]["source"] == "ECMWF_IFS_ENS_0p1"
    assert rd_0p1["dims"] == {"time": 1, "ens": 3, "z": 10, "y": 3, "x": 4}

    # (b) 0p1 returns 404 -> automatic fallback to 0p25 combined file!
    hits_fb: list[str] = []

    def _fake_http_0p1_404(url, byte_range=None, **kw):
        hits_fb.append(url)
        if "/0p1/" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if url.endswith(".index"):
            return comb_idx_b
        b0, b1 = byte_range
        return comb_grib_b[b0 : b1 + 1]

    monkeypatch.setattr(fd, "_http_fetch_bytes", _fake_http_0p1_404)
    out_fb = tmp_path / "ens_fb.nc"
    meta_fb = fd.fetch_and_build_ecmwf_ens_coarse_nc(
        cyc, [0], out_fb, preset=mini, domain="ens_0p1_mini",
        dual_res_stride=10, n_members=n_mem, ens_res="0p1",
        max_workers=4, retries=1, backoff_base=0.0, decode_msg_fn=_fake_decoder,
    )
    assert meta_fb["ecmwf_ens_res"] == "0p25"
    assert any("/0p1/enfo/" in u for u in hits_fb)
    assert any("/0p25/enfo/" in u for u in hits_fb)
    rd_fb = _read_netcdf4_for_test(out_fb)
    assert rd_fb["attrs"]["source"] == "ECMWF_IFS_ENS_0p25"

    # (c) CLI default is 0p25, accepts 0p1, and notebook exposes ECMWF_ENS_RES toggle
    ap = cpb.build_arg_parser()
    assert ap.parse_args(["--cycle", "2026-12-31T00:00:00Z", "--out-dir", str(tmp_path)]).ecmwf_ens_res == "0p25"
    assert ap.parse_args([
        "--cycle", "2026-12-31T00:00:00Z", "--out-dir", str(tmp_path), "--ecmwf-ens", "--ecmwf-ens-res", "0p1"
    ]).ecmwf_ens_res == "0p1"

    nb_src = "\n".join("".join(c.get("source", [])) for c in json.loads(
        (REPO_ROOT / "scripts" / "echo_v544_colab.ipynb").read_text(encoding="utf-8")
    )["cells"])
    assert 'ECMWF_ENS_RES = "0p25" #@param ["0p25", "0p1"]' in nb_src
    assert '"--ecmwf-ens-res"' in nb_src
