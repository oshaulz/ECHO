"""Offline unit tests for GFS SOTYP (STATSGO soil type) and 4-layer SOILW support."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "prep"))

import echo_prep as ep
import fetch_drivers as fd


class _FakeDataArray:
    """Minimal xarray.DataArray stand-in supporting 2D and 3D soil/surface indexing."""

    def __init__(
        self,
        values: np.ndarray,
        coords: dict[str, "_FakeDataArray"] | None = None,
        attrs: dict | None = None,
        dims: tuple[str, ...] = (),
    ):
        self.values = np.asarray(values)
        self.coords = coords or {}
        self.attrs = attrs or {}
        self.dims = dims
        self.sizes = {d: self.values.shape[i] for i, d in enumerate(dims)}

    def __getitem__(self, key: str) -> "_FakeDataArray":
        return self.coords[key]

    def isel(self, indexers: dict[str, int]) -> "_FakeDataArray":
        sl: list = [slice(None)] * self.values.ndim
        new_dims: list[str] = []
        new_coords = dict(self.coords)
        for i, d in enumerate(self.dims):
            if d in indexers:
                sl[i] = indexers[d]
                if d in new_coords:
                    new_coords[d] = _FakeDataArray(np.asarray(new_coords[d].values[indexers[d]]))
            else:
                new_dims.append(d)
        return _FakeDataArray(
            self.values[tuple(sl)],
            coords=new_coords,
            attrs=dict(self.attrs),
            dims=tuple(new_dims),
        )


class _FakeDataset:
    def __init__(self, data_vars: dict[str, _FakeDataArray], coords: dict[str, _FakeDataArray]):
        self.data_vars = data_vars
        self.coords = coords

    def __contains__(self, key: str) -> bool:
        return key in self.data_vars or key in self.coords

    def __getitem__(self, key: str) -> _FakeDataArray:
        if key in self.data_vars:
            return self.data_vars[key]
        return self.coords[key]

    def close(self) -> None:
        pass


def _ensure_kdtree(monkeypatch) -> None:
    if fd.cKDTree is None:
        class _MiniKDTree:
            def __init__(self, pts):
                self._pts = np.asarray(pts, dtype=np.float64)

            def query(self, q, k=1, **kw):
                q_arr = np.asarray(q, dtype=np.float64)
                d2 = np.sum((q_arr[:, None, :] - self._pts[None, :, :]) ** 2, axis=-1)
                if k == 1:
                    idx = np.argmin(d2, axis=-1)
                    return np.sqrt(d2[np.arange(len(q_arr)), idx]), idx
                idx = np.argsort(d2, axis=-1)[:, :k]
                d = np.sqrt(d2[np.arange(len(q_arr))[:, None], idx])
                return d, idx

        monkeypatch.setattr(fd, "cKDTree", _MiniKDTree)


def test_fetch_gfs_surface_grib_selects_sotyp_and_4layer_soilw(monkeypatch, tmp_path):
    """fetch_gfs_surface_grib must request SOTYP:surface and all four SOILW depth layers."""
    records = [
        ("LAND", "surface", "anl"),
        ("HGT", "surface", "anl"),
        ("PRES", "surface", "anl"),
        ("ICEC", "surface", "anl"),
        ("TMP", "surface", "anl"),
        ("WEASD", "surface", "anl"),
        ("SNOD", "surface", "anl"),
        ("SOTYP", "surface", "anl"),
        ("TSOIL", "0-0.1 m below ground", "anl"),
        ("TSOIL", "0.1-0.4 m below ground", "anl"),
        ("TSOIL", "0.4-1 m below ground", "anl"),
        ("TSOIL", "1-2 m below ground", "anl"),
        ("SOILW", "0-0.1 m below ground", "anl"),
        ("SOILW", "0.1-0.4 m below ground", "anl"),
        ("SOILW", "0.4-1 m below ground", "anl"),
        ("SOILW", "1-2 m below ground", "anl"),
        ("TMP", "2 m above ground", "anl"),
        ("SPFH", "2 m above ground", "anl"),
        ("DPT", "2 m above ground", "anl"),
        ("RH", "2 m above ground", "anl"),
        ("UGRD", "10 m above ground", "anl"),
        ("VGRD", "10 m above ground", "anl"),
        # Must be excluded: averaged / unrelated records
        ("TMP", "surface", "0-6 hour ave fcst"),
        ("APCP", "surface", "0-6 hour acc fcst"),
        ("VGTYP", "surface", "anl"),
    ]
    rec_size = 256
    lines = []
    offset = 0
    for idx_num, (var, lvl, fcst) in enumerate(records, start=1):
        lines.append(f"{idx_num}:{offset}:d=2026122800:{var}:{lvl}:{fcst}:")
        offset += rec_size
    idx_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    captured_selected: list[tuple[str, str]] = []

    def _fake_http_fetch(url, **kw):
        assert url.endswith(".idx")
        return idx_bytes

    def _fake_download_subset(grib_url, dst_path, selected, timeout=60):
        captured_selected.extend((r["var"], r["level"]) for r in selected)
        dst_path.write_bytes(b"GRIB" * 1025)
        return dst_path

    monkeypatch.setattr(fd, "_http_fetch_bytes", _fake_http_fetch)
    monkeypatch.setattr(fd, "_download_gfs_idx_subset", _fake_download_subset)

    cycle = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
    out_path = fd.fetch_gfs_surface_grib(cycle, 0, tmp_path)
    assert out_path is not None and out_path.exists()

    sel_set = set(captured_selected)
    assert ("SOTYP", "surface") in sel_set
    assert ("SOILW", "0-0.1 m below ground") in sel_set
    assert ("SOILW", "0.1-0.4 m below ground") in sel_set
    assert ("SOILW", "0.4-1 m below ground") in sel_set
    assert ("SOILW", "1-2 m below ground") in sel_set
    assert ("APCP", "surface") not in sel_set
    assert ("VGTYP", "surface") not in sel_set
    # Exactly the 22 instantaneous wanted surface/soil/2m/10m pairs (no duplicate TMP:surface ave)
    assert len(captured_selected) == 22


def test_regrid_nearest_2d_preserves_exact_categories_rectilinear_and_curvilinear(monkeypatch, tmp_path):
    """Categorical SOTYP regrid must never blend adjacent soil classes on rectilinear or curvilinear grids."""
    _ensure_kdtree(monkeypatch)
    monkeypatch.setattr(fd, "xr", SimpleNamespace())

    # --- 1) Rectilinear grid (N->S lat, 0..360 lon as in GFS 0.25-deg) ---
    src_lat = np.array([42.0, 41.0, 40.0, 39.0], dtype=np.float64)
    src_lon_360 = np.array([250.0, 251.0, 252.0, 253.0], dtype=np.float64)  # -110..-107
    # Sharp boundary between class 1 (Sand, west) and class 12 (Clay, east), and class 3 vs 9 in N/S
    sotyp_rect = np.array(
        [
            [1.0, 1.0, 12.0, 12.0],
            [1.0, 1.0, 12.0, 12.0],
            [3.0, 3.0, 9.0, 9.0],
            [3.0, 3.0, 9.0, 9.0],
        ],
        dtype=np.float64,
    )
    c_rect = {
        "latitude": _FakeDataArray(src_lat),
        "longitude": _FakeDataArray(src_lon_360),
    }
    ds_rect = _FakeDataset(
        {
            "sotyp": _FakeDataArray(
                sotyp_rect,
                c_rect,
                {"GRIB_shortName": "sotyp", "GRIB_name": "Soil type", "GRIB_typeOfLevel": "surface"},
                ("latitude", "longitude"),
            ),
        },
        c_rect,
    )
    monkeypatch.setitem(sys.modules, "cfgrib", SimpleNamespace(open_datasets=lambda *a, **kw: [ds_rect]))

    # Query points straddling boundaries at wx=0.49 vs 0.51 and wy=0.49 vs 0.51
    dst_lat_1d = np.array([39.51, 40.49, 40.51, 41.49], dtype=np.float64)
    dst_lon_1d = np.array([-109.51, -108.51, -108.49, -107.49], dtype=np.float64)
    dst_lat, dst_lon = np.meshgrid(dst_lat_1d, dst_lon_1d, indexing="ij")
    dst_lm = np.ones_like(dst_lat, dtype=np.float32)

    dummy = tmp_path / "gfs_rect.grib2"
    dummy.write_bytes(b"GRIB")
    out_rect = fd.regrid_surface_grib_to_echo(dummy, dst_lat, dst_lon, dst_lm, preserve_land_mask=True)
    assert "soil_type" in out_rect
    st_rect = out_rect["soil_type"]
    assert st_rect.dtype == np.float32
    # Must contain ONLY the exact source categories (no bilinear intermediate 6/7/5/etc.)
    assert set(np.unique(st_rect).tolist()).issubset({1.0, 3.0, 9.0, 12.0})
    # Check exact nearest selection across x=-108.5 (wx=0.49 -> lon=-109, wx=0.51 -> lon=-108)
    # and y=40.5 (wy=0.49 -> lat=40 [3/9], wy=0.51 -> lat=41 [1/12])
    expected_rect = np.array(
        [
            [3.0, 3.0, 9.0, 9.0],    # lat=39.51 -> nearest 40.0
            [3.0, 3.0, 9.0, 9.0],    # lat=40.49 -> nearest 40.0
            [1.0, 1.0, 12.0, 12.0],  # lat=40.51 -> nearest 41.0
            [1.0, 1.0, 12.0, 12.0],  # lat=41.49 -> nearest 41.0
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(st_rect, expected_rect)

    # --- 2) Curvilinear 2D lat/lon grid ---
    g_lat, g_lon = np.meshgrid(np.linspace(38.0, 42.0, 5), np.linspace(-111.0, -107.0, 5), indexing="ij")
    # Slight curvilinear warp
    g_lat_c = g_lat + 0.05 * np.sin(np.deg2rad((g_lon + 109.0) * 30.0))
    g_lon_c = g_lon + 0.05 * np.cos(np.deg2rad((g_lat - 40.0) * 30.0))
    sotyp_curv = np.where(g_lon_c < -109.0, 2.0, 11.0)
    c_curv = {"latitude": _FakeDataArray(g_lat_c), "longitude": _FakeDataArray(g_lon_c)}
    ds_curv = _FakeDataset(
        {
            "slt": _FakeDataArray(
                sotyp_curv,
                c_curv,
                {"GRIB_shortName": "slt", "GRIB_name": "Soil type", "GRIB_typeOfLevel": "surface"},
                ("y", "x"),
            ),
        },
        c_curv,
    )
    monkeypatch.setitem(sys.modules, "cfgrib", SimpleNamespace(open_datasets=lambda *a, **kw: [ds_curv]))
    out_curv = fd.regrid_surface_grib_to_echo(dummy, dst_lat, dst_lon, dst_lm, preserve_land_mask=True)
    assert "soil_type" in out_curv
    st_curv = out_curv["soil_type"]
    assert st_curv.dtype == np.float32
    assert set(np.unique(st_curv).tolist()) == {2.0, 11.0}


def test_statsgo_lut_fv3_non_integer_and_coastal_fallback():
    """Verify explicit STATSGO LUT (1..16, FV3 non-integer, invalid/NaN) and coastal land 0 -> biome fallback."""
    raw = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0, 0.0, np.nan],
            [6.79, 3.27, 5.01, 2.41, 17.0, -2.0],
        ],
        dtype=np.float64,
    )
    water = np.zeros(raw.shape, dtype=bool)
    water[0, 0] = True  # Water mask must zero even valid class 1

    mapped = fd.map_statsgo_soil_type_to_usda(raw, water=water)
    expected = np.array(
        [
            [0.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            [4.0, 0.0, 3.0, 4.0, 0.0, 0.0],
            [7.0, 3.0, 5.0, 2.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    assert mapped.dtype == np.float32
    np.testing.assert_array_equal(mapped, expected)

    # Now test echo_prep.derive_v5_static_geo_fields coastal land 0 -> biome fallback (NEVER 1 = Sand!)
    ny, nx = 2, 4
    lat = np.full((ny, nx), 45.0, dtype=np.float32)
    lon = np.full((ny, nx), -122.0, dtype=np.float32)
    land_mask = np.array(
        [
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    h_topo = np.full((ny, nx), 200.0, dtype=np.float32)
    # Row 0: water, coastal-0 (forested -> st_fallback=6), coastal-0 (plains -> st_fallback=4), valid driver=9
    # Row 1: NaN (moist -> st_fallback=8), out-of-range 14 (arid -> st_fallback=2), valid non-int 6.79 -> 7, water
    driver_st = np.array(
        [
            [7.0, 0.0, 0.0, 9.0],
            [np.nan, 14.0, 6.79, 5.0],
        ],
        dtype=np.float32,
    )
    forest_frac = np.array(
        [
            [0.0, 0.65, 0.10, 0.10],
            [0.10, 0.0, 0.10, 0.0],
        ],
        dtype=np.float32,
    )
    soil_avail = np.array(
        [
            [1.0, 0.45, 0.45, 0.45],
            [0.75, 0.10, 0.45, 1.0],
        ],
        dtype=np.float32,
    )
    geo = {
        "soil_type": driver_st,
        "forest_frac": forest_frac,
        "urban_frac": np.zeros((ny, nx), dtype=np.float32),
        "lake_depth": np.zeros((ny, nx), dtype=np.float32),
        "gvf": np.where(land_mask > 0.5, 0.5, 0.0).astype(np.float32),
        "soil_avail": soil_avail,
        "albedo_land": np.full((ny, nx), 0.18, dtype=np.float32),
    }
    res = ep.derive_v5_static_geo_fields(lat, lon, land_mask, h_topo, geo=geo)
    st_out = res["soil_type"]
    expected_ep = np.array(
        [
            [0.0, 6.0, 4.0, 9.0],
            [8.0, 2.0, 7.0, 0.0],
        ],
        dtype=np.float32,
    )
    assert st_out.dtype == np.float32
    np.testing.assert_array_equal(st_out, expected_ep)
    # Explicitly assert coastal 0 land cells NEVER became 1 = Sand
    assert st_out[0, 1] != 1.0 and st_out[0, 2] != 1.0

    # Without driver soil_type (GDPS/ECMWF path), exact biome fallback is produced
    geo_no_st = {k: v for k, v in geo.items() if k != "soil_type"}
    res_no_st = ep.derive_v5_static_geo_fields(lat, lon, land_mask, h_topo, geo=geo_no_st)
    expected_bio = np.array(
        [
            [0.0, 6.0, 4.0, 4.0],
            [8.0, 2.0, 4.0, 0.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(res_no_st["soil_type"], expected_bio)


@pytest.mark.parametrize("depths_cm", [False, True])
def test_gfs_4layer_split_2d_soilw_assembles_in_depth_order(monkeypatch, tmp_path, depths_cm):
    """Four split 2D GFS SOILW datasets (even out of order, in m or cm) assemble into depth-sorted (4, ny, nx)."""
    _ensure_kdtree(monkeypatch)
    monkeypatch.setattr(fd, "xr", SimpleNamespace())

    src_lat = np.linspace(50.0, 30.0, 21)
    src_lon = np.linspace(-125.0, -95.0, 31)
    lat2, lon2 = np.meshgrid(src_lat, src_lon, indexing="ij")
    c_2d = {"latitude": _FakeDataArray(src_lat), "longitude": _FakeDataArray(src_lon)}

    # Deliberately out-of-order layers: (1-2m, 0-0.1m, 0.4-1m, 0.1-0.4m)
    layer_specs = [
        (100.0 if depths_cm else 1.0, 0.37),
        (0.0, 0.14),
        (40.0 if depths_cm else 0.4, 0.29),
        (10.0 if depths_cm else 0.1, 0.21),
    ]
    ds_list = []
    for d_val, q_val in layer_specs:
        arr = np.full(lat2.shape, q_val, dtype=np.float64)
        # Ocean NaN bitmap on west edge (lon < -120)
        arr = np.where(lon2 < -120.0, np.nan, arr)
        coords = {**c_2d, "depthBelowLandLayer": _FakeDataArray(np.asarray(d_val, dtype=np.float64))}
        da = _FakeDataArray(
            arr,
            coords,
            {
                "GRIB_shortName": "soilw",
                "GRIB_name": "Volumetric soil moisture content",
                "GRIB_typeOfLevel": "depthBelowLandLayer",
                "GRIB_level": d_val,
                "units": "Proportion",
            },
            ("latitude", "longitude"),
        )
        ds_list.append(_FakeDataset({"soilw": da}, coords))

    monkeypatch.setitem(sys.modules, "cfgrib", SimpleNamespace(open_datasets=lambda *a, **kw: ds_list))

    dst_lat, dst_lon = np.meshgrid(np.linspace(34.0, 46.0, 8), np.linspace(-118.0, -100.0, 10), indexing="ij")
    dst_lm = np.ones_like(dst_lat, dtype=np.float32)

    dummy = tmp_path / "gfs_4layer_soilw.grib2"
    dummy.write_bytes(b"GRIB")
    out = fd.regrid_surface_grib_to_echo(
        dummy, dst_lat, dst_lon, dst_lm, preserve_land_mask=True, apply_cold_soil_floor=False
    )
    assert "q_soil" in out
    q = out["q_soil"]
    assert q.shape == (4, 8, 10)
    assert q.dtype == np.float32
    np.testing.assert_allclose(q[0], 0.14, atol=1e-5)
    np.testing.assert_allclose(q[1], 0.21, atol=1e-5)
    np.testing.assert_allclose(q[2], 0.29, atol=1e-5)
    np.testing.assert_allclose(q[3], 0.37, atol=1e-5)


def test_gdps_1layer_and_ecmwf_4layer_soilw_unchanged(monkeypatch, tmp_path):
    """1-layer GDPS SOILW broadcasts identically to (4, ny, nx) and 4-layer ECMWF vsw stays bit-exact."""
    _ensure_kdtree(monkeypatch)
    monkeypatch.setattr(fd, "xr", SimpleNamespace())

    src_lat = np.linspace(50.0, 30.0, 21)
    src_lon = np.linspace(-125.0, -95.0, 31)
    lat2, lon2 = np.meshgrid(src_lat, src_lon, indexing="ij")
    c_2d = {"latitude": _FakeDataArray(src_lat), "longitude": _FakeDataArray(src_lon)}
    dst_lat, dst_lon = np.meshgrid(np.linspace(34.0, 46.0, 6), np.linspace(-118.0, -100.0, 8), indexing="ij")
    dst_lm = np.ones_like(dst_lat, dtype=np.float32)
    dummy = tmp_path / "soilw_compat.grib2"
    dummy.write_bytes(b"GRIB")

    # --- 1-layer GDPS ---
    gdps_q = np.full(lat2.shape, 0.26, dtype=np.float64)
    c_gdps = {**c_2d, "depthBelowLandLayer": _FakeDataArray(np.asarray(0.0, dtype=np.float64))}
    ds_gdps = _FakeDataset(
        {
            "soilw": _FakeDataArray(
                gdps_q,
                c_gdps,
                {"GRIB_shortName": "soilw", "GRIB_name": "Volumetric soil moisture content", "GRIB_typeOfLevel": "depthBelowLandLayer"},
                ("latitude", "longitude"),
            )
        },
        c_gdps,
    )
    monkeypatch.setitem(sys.modules, "cfgrib", SimpleNamespace(open_datasets=lambda *a, **kw: [ds_gdps]))
    out_gdps = fd.regrid_surface_grib_to_echo(
        dummy, dst_lat, dst_lon, dst_lm, preserve_land_mask=True, apply_cold_soil_floor=False
    )
    assert "soil_type" not in out_gdps
    assert out_gdps["q_soil"].shape == (4, 6, 8)
    for k in range(4):
        np.testing.assert_allclose(out_gdps["q_soil"][k], 0.26, atol=1e-6)
        np.testing.assert_array_equal(out_gdps["q_soil"][k], out_gdps["q_soil"][0])

    # --- 4-layer ECMWF vsw ---
    lsm = np.where(lon2 >= -120.0, 1.0, 0.0)
    soil_lvls = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    vsw_vals = [0.22, 0.27, 0.34, 0.72]  # layer 4 exceeds 0.48 -> clips to 0.48
    vsw = np.stack([np.where(lsm >= 0.5, v, 0.0) for v in vsw_vals], axis=0)
    c_sol = {**c_2d, "soilLayer": _FakeDataArray(soil_lvls)}
    ds_lsm = _FakeDataset(
        {"lsm": _FakeDataArray(lsm, c_2d, {"GRIB_shortName": "lsm", "GRIB_name": "Land-sea mask", "GRIB_typeOfLevel": "surface"}, ("latitude", "longitude"))},
        c_2d,
    )
    ds_vsw = _FakeDataset(
        {"vsw": _FakeDataArray(vsw, c_sol, {"GRIB_shortName": "vsw", "GRIB_name": "Volumetric soil moisture", "GRIB_typeOfLevel": "soilLayer"}, ("soilLayer", "latitude", "longitude"))},
        c_sol,
    )
    monkeypatch.setitem(sys.modules, "cfgrib", SimpleNamespace(open_datasets=lambda *a, **kw: [ds_lsm, ds_vsw]))
    out_ec = fd.regrid_surface_grib_to_echo(
        dummy, dst_lat, dst_lon, dst_lm, preserve_land_mask=True, apply_cold_soil_floor=True
    )
    assert "soil_type" not in out_ec
    assert out_ec["q_soil"].shape == (4, 6, 8)
    np.testing.assert_allclose(out_ec["q_soil"][0], 0.22, atol=1e-5)
    np.testing.assert_allclose(out_ec["q_soil"][1], 0.27, atol=1e-5)
    np.testing.assert_allclose(out_ec["q_soil"][2], 0.34, atol=1e-5)
    np.testing.assert_allclose(out_ec["q_soil"][3], 0.48, atol=1e-5)
