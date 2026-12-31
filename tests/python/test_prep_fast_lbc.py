"""Tests for fast compact-direct LBC regridding, cropped bilinear plans, and driver cache plumbing."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "prep"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fetch_drivers as fd
from grid import build_sleve_z_s


class _FakeDataArray:
    def __init__(self, values: np.ndarray, attrs: dict | None = None):
        self.values = values
        self.attrs = attrs or {}


class _FakeDataset:
    def __init__(self, data_vars: dict[str, _FakeDataArray], coords: dict[str, _FakeDataArray]):
        self._data_vars = data_vars
        self.coords = coords

    def __contains__(self, key: str) -> bool:
        return key in self._data_vars or key in self.coords

    def __getitem__(self, key: str) -> _FakeDataArray:
        if key in self._data_vars:
            return self._data_vars[key]
        return self.coords[key]

    def close(self) -> None:
        pass


def _make_fake_global_grib_ds(nlev: int = 12) -> _FakeDataset:
    src_lat = np.linspace(90.0, -90.0, 91)  # descending like GDPS
    src_lon = np.linspace(0.0, 358.0, 180)  # 0..360 like GDPS
    p_hpa = np.array([1000, 925, 850, 700, 500, 400, 300, 250, 200, 100, 50, 10][:nlev], dtype=np.float64)
    lat2, lon2 = np.meshgrid(src_lat, src_lon, indexing="ij")
    z_base = 44330.0 * (1.0 - (p_hpa / 1013.25) ** 0.190295)

    gh = z_base[:, None, None] + 120.0 * np.sin(np.deg2rad(lat2))[None, :, :] * np.cos(np.deg2rad(lon2))[None, :, :]
    t = (290.0 - 0.0065 * np.minimum(z_base, 11000.0))[:, None, None] - 0.35 * np.abs(lat2 - 20.0)[None, :, :]
    u = 5.0 + 0.0015 * z_base[:, None, None] + 4.0 * np.cos(np.deg2rad(2.0 * lat2))[None, :, :]
    v = -2.0 + 3.0 * np.sin(np.deg2rad(lon2))[None, :, :] * np.ones((nlev, 1, 1))
    q = np.clip(0.014 * np.exp(-z_base[:, None, None] / 2800.0) * (1.0 + 0.15 * np.cos(np.deg2rad(lat2))[None, :, :]), 1e-6, 0.03)

    coords = {
        "latitude": _FakeDataArray(src_lat),
        "longitude": _FakeDataArray(src_lon),
        "isobaricInhPa": _FakeDataArray(p_hpa),
    }
    data_vars = {
        "gh": _FakeDataArray(gh),
        "t": _FakeDataArray(t),
        "u": _FakeDataArray(u),
        "v": _FakeDataArray(v),
        "q": _FakeDataArray(q),
    }
    return _FakeDataset(data_vars, coords)


def test_cropped_rect_bilinear_plan_exact_parity():
    src_lat = np.linspace(90.0, -90.0, 181)
    src_lon = ((np.linspace(0.0, 359.0, 360) + 180.0) % 360.0) - 180.0
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((5, src_lat.size, src_lon.size))

    dst_lat = np.linspace(24.0, 52.0, 40)[:, None] * np.ones((1, 50))
    dst_lon = np.ones((40, 1)) * np.linspace(-125.0, -65.0, 50)[None, :]

    lat_ord_sub, lon_ord_sub, j0, j1, wy, i0, i1, wx = fd._get_rect_bilinear_plan(src_lat, src_lon, dst_lat, dst_lon)
    assert lat_ord_sub.size < src_lat.size // 3
    assert lon_ord_sub.size < src_lon.size // 3

    cropped = raw[:, lat_ord_sub, :][:, :, lon_ord_sub]
    got = (1.0 - wy) * ((1.0 - wx) * cropped[:, j0, i0] + wx * cropped[:, j0, i1]) + wy * (
        (1.0 - wx) * cropped[:, j1, i0] + wx * cropped[:, j1, i1]
    )

    # Full uncropped reference
    lat_ord = np.argsort(src_lat)
    lon_ord = np.argsort(src_lon)
    lat_1d = src_lat[lat_ord]
    lon_1d = src_lon[lon_ord]
    j1_f = np.clip(np.searchsorted(lat_1d, dst_lat, side="right"), 1, lat_1d.size - 1)
    j0_f = j1_f - 1
    wy_f = np.clip((dst_lat - lat_1d[j0_f]) / np.maximum(lat_1d[j1_f] - lat_1d[j0_f], 1e-12), 0.0, 1.0)
    i1_f = np.clip(np.searchsorted(lon_1d, dst_lon, side="right"), 1, lon_1d.size - 1)
    i0_f = i1_f - 1
    wx_f = np.clip((dst_lon - lon_1d[i0_f]) / np.maximum(lon_1d[i1_f] - lon_1d[i0_f], 1e-12), 0.0, 1.0)
    full = raw[:, lat_ord, :][:, :, lon_ord]
    ref = (1.0 - wy_f) * ((1.0 - wx_f) * full[:, j0_f, i0_f] + wx_f * full[:, j0_f, i1_f]) + wy_f * (
        (1.0 - wx_f) * full[:, j1_f, i0_f] + wx_f * full[:, j1_f, i1_f]
    )
    assert np.array_equal(got, ref)


def test_regrid_grib_to_compact_lbc_0ulp_parity(monkeypatch, tmp_path):
    fake_ds = _make_fake_global_grib_ds()
    fake_cfgrib = SimpleNamespace(open_datasets=lambda *a, **kw: [fake_ds])
    monkeypatch.setitem(sys.modules, "cfgrib", fake_cfgrib)
    monkeypatch.setattr(fd, "xr", SimpleNamespace())
    monkeypatch.setattr(fd, "cKDTree", object())
    monkeypatch.setattr(fd, "RegularGridInterpolator", object())

    ny, nx, nz = 64, 80, 20
    dst_lat = np.linspace(26.0, 50.0, ny)[:, None] * np.ones((1, nx))
    dst_lon = np.ones((ny, 1)) * np.linspace(-120.0, -75.0, nx)[None, :]
    z_top = 32000.0
    zeta_w = np.linspace(0.0, z_top, nz + 1)
    zeta_s = 0.5 * (zeta_w[:-1] + zeta_w[1:])
    h_topo = 2600.0 * np.exp(-((dst_lat - 39.0) ** 2 + (dst_lon + 105.0) ** 2) / 18.0)
    z_s_3d = build_sleve_z_s(zeta_w, h_topo, z_top)

    dummy_grib = tmp_path / "gdps_f000.grib2"
    dummy_grib.write_bytes(b"GRIB")

    # Full f000 to establish frozen ref_prof
    full_s0 = fd.regrid_grib_to_echo(
        dummy_grib, dst_lat, dst_lon, zeta_s, h_topo=h_topo, z_s_3d=z_s_3d, z_top=z_top
    )
    ref_prof = full_s0["ref_prof"]

    # Full regrid -> extract_compact_lbc_slice reference
    full_sl = fd.regrid_grib_to_echo(
        dummy_grib, dst_lat, dst_lon, zeta_s, h_topo=h_topo, z_s_3d=z_s_3d, z_top=z_top, ref_prof=ref_prof
    )
    ref_compact = fd.extract_compact_lbc_slice(full_sl, n_rim=10, stride_syn=8)

    # Fast compact-direct regrid
    fast_compact = fd.regrid_grib_to_compact_lbc(
        dummy_grib,
        dst_lat,
        dst_lon,
        zeta_s,
        h_topo=h_topo,
        z_s_3d=z_s_3d,
        z_top=z_top,
        ref_prof=ref_prof,
        n_rim=10,
        stride_syn=8,
    )

    assert set(fast_compact.keys()) == set(ref_compact.keys())
    for k in ref_compact:
        if isinstance(ref_compact[k], np.ndarray):
            assert fast_compact[k].shape == ref_compact[k].shape, k
            assert np.array_equal(fast_compact[k], ref_compact[k]), (
                f"Mismatch on {k}: max_diff={np.max(np.abs(fast_compact[k] - ref_compact[k]))}"
            )
        else:
            assert int(fast_compact[k]) == int(ref_compact[k])


def test_compact_lbc_domains_and_notebook_driver_cache():
    import colab_v53_prep_boost as cpb

    for dom in ("hrrr_hrdps_2km", "hrrr_conus_2km", "canada_severe_2km", "canada_2p5km"):
        assert dom in cpb.COMPACT_LBC_DOMAINS

    nb = json.loads((REPO_ROOT / "scripts" / "echo_v544_colab.ipynb").read_text())
    src_all = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "--driver-cache-dir" in src_all
    assert "driver_raw_cache" in src_all
    assert "H100" not in src_all


def test_lbc_atomic_write_and_fill_value_guards(tmp_path, monkeypatch):
    import pickle
    from types import SimpleNamespace
    import colab_v53_prep_boost as cpb
    import echo_prep as ep

    class _FakeVar:
        def __init__(self, shape):
            self._arr = np.full(shape, np.float32(9.96921e36), dtype=np.float32)
            self.shape = shape
            self.ndim = len(shape)

        def __setitem__(self, key, val):
            self._arr[key] = val

        def __getitem__(self, key):
            return self._arr[key]

        def __len__(self):
            return self._arr.shape[0]

    class _FakeNCFile:
        def __init__(self, path_str, mode="r", format=None):
            self._path = Path(path_str)
            self._mode = mode
            self.dimensions = {}
            self.variables = {}
            self._attrs = {}
            if mode in ("r", "r+"):
                data = pickle.loads(self._path.read_bytes())
                self.dimensions = data["dims"]
                for k, arr in data["vars"].items():
                    v = _FakeVar(arr.shape)
                    v._arr = arr
                    self.variables[k] = v
                self._attrs = data["attrs"]

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            if self._mode in ("w", "r+"):
                raw_vars = {k: v._arr for k, v in self.variables.items()}
                self._path.write_bytes(pickle.dumps({"dims": self.dimensions, "vars": raw_vars, "attrs": self._attrs}))
            return False

        def set_auto_mask(self, flag):
            pass

        def createDimension(self, name, size):
            self.dimensions[name] = int(size)

        def createVariable(self, name, dtype, dims, **kwargs):
            shape = tuple(self.dimensions[d] for d in dims)
            v = _FakeVar(shape)
            self.variables[name] = v
            return v

        def __setattr__(self, name, value):
            if name in ("_path", "_mode", "dimensions", "variables", "_attrs"):
                object.__setattr__(self, name, value)
            else:
                self._attrs[name] = value

        def __getattr__(self, name):
            if name in self._attrs:
                return self._attrs[name]
            raise AttributeError(name)

    monkeypatch.setattr(ep, "Dataset", _FakeNCFile)

    preset = SimpleNamespace(nx=16, ny=16, nz=4, dx=2000.0, dy=2000.0, z_top=12000.0, dz_stretch=1.5)
    shape = (preset.nz, preset.ny, preset.nx)
    sl0 = {
        "u": np.ones(shape, dtype=np.float32) * 5.0,
        "v": np.ones(shape, dtype=np.float32) * -3.0,
        "theta": np.ones(shape, dtype=np.float32) * 290.0,
        "theta_p": np.ones(shape, dtype=np.float32) * 1.5,
        "qv": np.ones(shape, dtype=np.float32) * 0.005,
        "pi_p": np.ones(shape, dtype=np.float32) * 0.001,
    }
    good_lbc = tmp_path / "echo_lbc.nc"
    ep.write_echo_compact_lbc(good_lbc, preset, [0.0, 10800.0], [sl0, sl0], n_rim=4, stride_syn=4, source_model="GFS_0p25")
    assert good_lbc.exists()
    assert list(tmp_path.glob("echo_lbc.nc.tmp*")) == []
    assert cpb.is_lbc_data_valid(good_lbc, dataset_cls=_FakeNCFile)

    # Inject NC_FILL_FLOAT (9.96921e+36) into theta_p_west at t=0: must be rejected!
    corrupt_lbc = tmp_path / "echo_lbc_corrupt.nc"
    corrupt_lbc.write_bytes(good_lbc.read_bytes())
    with _FakeNCFile(str(corrupt_lbc), "r+") as ds:
        ds.variables["theta_p_west"][0] = np.float32(9.96921e36)
    assert not cpb.is_lbc_data_valid(corrupt_lbc, dataset_cls=_FakeNCFile)

    # Atomic write failure must leave no half-written target file or leftover .tmp file
    bad_sl = dict(sl0)
    bad_sl["theta_p"] = np.full(shape, np.float32(9.96921e36), dtype=np.float32)
    aborted_lbc = tmp_path / "echo_lbc_aborted.nc"
    with pytest.raises(ValueError, match="Non-finite or fill value"):
        ep.write_echo_compact_lbc(aborted_lbc, preset, [0.0], [bad_sl], n_rim=4, stride_syn=4, source_model="GFS_0p25")
    assert not aborted_lbc.exists()
    assert list(tmp_path.glob("echo_lbc_aborted.nc.tmp*")) == []
