"""Offline unit tests for ECMWF IFS 0.25-deg Open Data driver support."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import urllib.error
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "prep"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import colab_v53_prep_boost as cpb
import echo_prep as ep
import fetch_drivers as fd
from grid import build_sleve_z_s


class _FakeDataArray:
    """Minimal xarray.DataArray stand-in supporting 2D and 3D soilLayer/isobaric indexing."""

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


def _make_sample_ecmwf_index_lines(stream: str = "oper") -> str:
    entries = []
    off = 0
    # 14 pressure levels for t, u, v, gh, q (plus r and z as fallbacks on select levels)
    for lvl in fd.ECMWF_PRESSURE_LEVELS_HPA:
        for param in ("t", "u", "v", "gh", "q", "w"):
            length = 200
            entries.append({
                "domain": "g", "date": "20261228", "time": "0000", "stream": stream,
                "type": "fc", "levtype": "pl", "levelist": str(lvl), "step": "0",
                "param": param, "_offset": off, "_length": length,
            })
            off += length
    # Surface fields (including asn which must be excluded by fetch_ecmwf_surface_grib)
    for param in ("2t", "2d", "10u", "10v", "msl", "sp", "skt", "z", "lsm", "sd", "rsn", "sithick", "asn", "tp"):
        length = 150
        entries.append({
            "domain": "g", "date": "20261228", "time": "0000", "stream": stream,
            "type": "fc", "levtype": "sfc", "step": "0",
            "param": param, "_offset": off, "_length": length,
        })
        off += length
    # 4-layer soil temperature and volumetric soil water
    for lvl in ("1", "2", "3", "4"):
        for param in ("sot", "vsw"):
            length = 120
            entries.append({
                "domain": "g", "date": "20261228", "time": "0000", "stream": stream,
                "type": "fc", "levtype": "sol", "levelist": lvl, "step": "0",
                "param": param, "_offset": off, "_length": length,
            })
            off += length
    return "\n".join(json.dumps(e) for e in entries) + "\n"


def test_ecmwf_stream_and_url_builders():
    dt00 = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
    dt06 = datetime(2026, 12, 28, 6, 0, tzinfo=timezone.utc)
    dt12 = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
    dt18 = datetime(2026, 12, 28, 18, 0, tzinfo=timezone.utc)

    assert fd.ecmwf_stream_for_cycle(dt00) == "oper"
    assert fd.ecmwf_stream_for_cycle(dt12) == "oper"
    assert fd.ecmwf_stream_for_cycle(dt06) == "scda"
    assert fd.ecmwf_stream_for_cycle(dt18) == "scda"

    assert fd.build_ecmwf_grib_url(dt00, 3) == (
        "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/"
        "20261228/00z/ifs/0p25/oper/20261228000000-3h-oper-fc.grib2"
    )
    assert fd.build_ecmwf_grib_url(dt00, 3, base_url=fd.ECMWF_CDN_BASE, ext="index") == (
        "https://data.ecmwf.int/forecasts/"
        "20261228/00z/ifs/0p25/oper/20261228000000-3h-oper-fc.index"
    )
    assert fd.build_ecmwf_grib_url(dt06, 12) == (
        "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/"
        "20261228/06z/ifs/0p25/scda/20261228060000-12h-scda-fc.grib2"
    )

    # Candidate ordering: 00Z tries GCS -> S3 -> CDN for oper; 06Z tries scda (GCS, S3, CDN) then oper (GCS, S3, CDN)
    cands_00 = fd._ecmwf_candidate_grib_urls(dt00, 6)
    assert [st for st, _ in cands_00] == ["oper", "oper", "oper"]
    assert (
        "storage.googleapis.com" in cands_00[0][1]
        and "amazonaws.com" in cands_00[1][1]
        and "data.ecmwf.int" in cands_00[2][1]
    )

    cands_06 = fd._ecmwf_candidate_grib_urls(dt06, 6)
    assert [st for st, _ in cands_06] == ["scda", "scda", "scda", "oper", "oper", "oper"]
    assert (
        "storage.googleapis.com" in cands_06[0][1]
        and "amazonaws.com" in cands_06[1][1]
        and "data.ecmwf.int" in cands_06[2][1]
    )
    assert (
        "storage.googleapis.com" in cands_06[3][1]
        and "amazonaws.com" in cands_06[4][1]
        and "data.ecmwf.int" in cands_06[5][1]
    )


def test_parse_ecmwf_index_and_coalesce():
    txt = "\n".join([
        "",
        "not valid json",
        json.dumps({"param": "t", "levtype": "pl", "levelist": "500", "_offset": 500, "_length": 100}),
        json.dumps({"param": "bad", "_offset": 100, "_length": 0}),
        json.dumps({"param": "z", "levtype": "sfc", "_offset": 0, "_length": 250}),
        json.dumps({"param": "sp", "levtype": "sfc", "_offset": 250, "_length": 250}),
    ])
    recs = fd._parse_ecmwf_index(txt)
    assert len(recs) == 3
    assert [(r["param"], r["offset"], r["end"]) for r in recs] == [
        ("z", 0, 249),
        ("sp", 250, 499),
        ("t", 500, 599),
    ]
    # All three are strictly contiguous -> coalesce into a single HTTP Range span
    assert fd._coalesce_contiguous_ranges(recs) == [(0, 599)]
    # Dropping the middle message splits into two disjoint ranges
    assert fd._coalesce_contiguous_ranges([recs[0], recs[2]]) == [(0, 249), (500, 599)]


def test_ecmwf_503_retry_and_cdn_failover(monkeypatch, tmp_path):
    idx_txt = _make_sample_ecmwf_index_lines("oper")
    recs = fd._parse_ecmwf_index(idx_txt)
    total_size = max(r["end"] for r in recs) + 1
    fake_grib_blob = bytes((i % 251) for i in range(total_size))

    calls: list[tuple[str, tuple[int, int | None] | None]] = []
    sleeps: list[float] = []
    monkeypatch.setattr(fd.time, "sleep", lambda dt: sleeps.append(dt))

    # Scenario A: S3 returns 503 SlowDown twice then succeeds on 3rd attempt (urllib path)
    monkeypatch.setattr(fd, "requests", None)
    s3_attempts = {"idx": 0}

    class _FakeResp:
        def __init__(self, status: int, data: bytes):
            self.status = status
            self._data = data

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _urlopen_retry(req, timeout=60, context=None):
        url = req.full_url
        rng_hdr = req.headers.get("Range")
        calls.append((url, rng_hdr))
        if url.endswith(".index"):
            s3_attempts["idx"] += 1
            if s3_attempts["idx"] <= 2:
                raise urllib.error.HTTPError(url, 503, "SlowDown", {}, None)
            return _FakeResp(200, idx_txt.encode("utf-8"))
        b0, b1 = map(int, rng_hdr.split("=")[1].split("-"))
        return _FakeResp(206, fake_grib_blob[b0 : b1 + 1])

    monkeypatch.setattr(fd.urllib.request, "urlopen", _urlopen_retry)
    dt00 = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
    p3d = fd.fetch_ecmwf_multilevel_grib(dt00, 0, tmp_path, retries=4, backoff_base=0.5)
    assert p3d.exists()
    assert s3_attempts["idx"] == 3
    # Exponential backoff: 0.5s then 1.0s
    assert sleeps == [0.5, 1.0]
    # 14 levels * 5 vars (t, u, v, gh, q) * 200 bytes = 14,000 bytes (w excluded!)
    assert p3d.stat().st_size == 14 * 5 * 200

    # Scenario B: GCS & S3 persistently 503 -> automatic 3-tier failover to data.ecmwf.int for surface+soil!
    sleeps.clear()
    cdn_hits: list[str] = []

    def _urlopen_failover(req, timeout=60, context=None):
        url = req.full_url
        if "storage.googleapis.com" in url or "amazonaws.com" in url:
            raise urllib.error.HTTPError(url, 503, "SlowDown", {}, None)
        cdn_hits.append(url)
        if url.endswith(".index"):
            return _FakeResp(200, idx_txt.encode("utf-8"))
        rng_hdr = req.headers.get("Range")
        b0, b1 = map(int, rng_hdr.split("=")[1].split("-"))
        return _FakeResp(206, fake_grib_blob[b0 : b1 + 1])

    monkeypatch.setattr(fd.urllib.request, "urlopen", _urlopen_failover)
    psfc = fd.fetch_ecmwf_surface_grib(dt00, 0, tmp_path, retries=3, backoff_base=0.25)
    assert psfc is not None and psfc.exists()
    assert any("data.ecmwf.int" in u for u in cdn_hits)
    # GCS retried twice (0.25s, 0.5s), then AWS S3 retried twice (0.25s, 0.5s) before failing over to CDN
    assert sleeps == [0.25, 0.5, 0.25, 0.5]
    # 12 sfc vars (asn & tp excluded!) * 150 B + 8 sol vars (4 sot + 4 vsw) * 120 B = 2760 B
    assert psfc.stat().st_size == 12 * 150 + 8 * 120

    # Scenario C: 06Z scda returns 404 (no sleep!) and falls back immediately to 06Z oper
    sleeps.clear()
    seen_06: list[str] = []
    idx_06_oper = _make_sample_ecmwf_index_lines("oper")

    def _urlopen_06_fallback(req, timeout=60, context=None):
        url = req.full_url
        seen_06.append(url)
        if "/scda/" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if url.endswith(".index"):
            return _FakeResp(200, idx_06_oper.encode("utf-8"))
        rng_hdr = req.headers.get("Range")
        b0, b1 = map(int, rng_hdr.split("=")[1].split("-"))
        return _FakeResp(206, fake_grib_blob[b0 : b1 + 1])

    monkeypatch.setattr(fd.urllib.request, "urlopen", _urlopen_06_fallback)
    dt06 = datetime(2026, 12, 28, 6, 0, tzinfo=timezone.utc)
    p06 = fd.fetch_ecmwf_multilevel_grib(dt06, 3, tmp_path, ecmwf_res="0p25", retries=3, backoff_base=1.0)
    assert p06.exists()
    assert sleeps == [], "HTTP 404 must fail over immediately without sleeping"
    assert any("/scda/" in u for u in seen_06)
    assert any("/oper/" in u and "storage.googleapis.com" in u for u in seen_06)


def test_ecmwf_multilevel_r_and_z_fallbacks(monkeypatch, tmp_path):
    """When gh or q is absent on a pressure level, fall back to z and r on that level."""
    recs_json = []
    off = 0
    for lvl in fd.ECMWF_PRESSURE_LEVELS_HPA[:6]:
        # Omit gh on 500 hPa (supply z); omit q on 850 hPa (supply r)
        params = ["t", "u", "v"]
        params.append("z" if lvl == 500 else "gh")
        params.append("r" if lvl == 850 else "q")
        for p in params:
            recs_json.append(json.dumps({
                "levtype": "pl", "levelist": str(lvl), "param": p, "_offset": off, "_length": 100,
            }))
            off += 100
    idx_bytes = ("\n".join(recs_json) + "\n").encode("utf-8")
    grib_blob = b"X" * off

    def _fake_fetch(url, byte_range=None, **kw):
        if url.endswith(".index"):
            return idx_bytes
        b0, b1 = byte_range
        return grib_blob[b0 : b1 + 1]

    monkeypatch.setattr(fd, "_http_fetch_bytes", _fake_fetch)
    dt = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
    out = fd.fetch_ecmwf_multilevel_grib(dt, 6, tmp_path)
    assert out.exists() and out.stat().st_size == 6 * 5 * 100


def test_ecmwf_surface_decoding_units_soil_snow_orog_seaice(monkeypatch, tmp_path):
    """Verify ECMWF sfc + 4-layer sol decoding: OROG z/g, sd*1000+rsn, 4-layer sot/vsw [0.02,0.48], asn ignored, sithick."""
    # Source ECMWF-like grid: N->S lat [60..20], lon [-130..-70]
    src_lat = np.linspace(60.0, 20.0, 41)
    src_lon = np.linspace(-130.0, -70.0, 61)
    lat2, lon2 = np.meshgrid(src_lat, src_lon, indexing="ij")

    # West half (lon < -105) is ocean (lsm=0), East half (lon >= -105) is land (lsm=1)
    lsm = np.where(lon2 >= -105.0, 1.0, 0.0)
    # Surface geopotential z [m^2/s^2] -> OROG = z / 9.80665 = 1500 m on land
    z_sfc = np.where(lsm >= 0.5, 1500.0 * 9.80665, 0.0)
    # Snow water equivalent sd [m of water equivalent]: 0.08 m -> 80 kg/m^2 on northern land (lat > 42)
    sd_mwe = np.where((lsm >= 0.5) & (lat2 > 42.0), 0.08, 0.0)
    # Snow density rsn [kg/m^3]: 250 kg/m^3 -> snow_depth = 80 / 250 = 0.32 m
    rsn = np.full_like(lat2, 250.0)
    # Snow albedo asn (0.85) — must NOT overwrite albedo_land!
    asn = np.full_like(lat2, 0.85)
    # Skin temp: 279 K open ocean, 260 K Arctic sea-ice (lat > 52 ocean), 268 K land
    skt = np.where(lsm >= 0.5, 268.0, np.where(lat2 > 52.0, 260.0, 279.0))
    # Sea ice thickness sithick [m]: 0.6 m on lat > 52 ocean, 0 on open ocean, NaN on land
    sithick = np.where(lsm >= 0.5, np.nan, np.where(lat2 > 52.0, 0.6, 0.0))

    # 4-layer soil temp (sot) & volumetric soil water (vsw) on soilLayer=[1,2,3,4]
    # Deliberately set ocean vsw=0.0 and ocean sot=295 K, plus high organic peat vsw=0.766 on a strip
    # to verify coastal masking & [0.02, 0.48] clipping!
    soil_lvls = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    sot = np.empty((4, src_lat.size, src_lon.size), dtype=np.float64)
    vsw = np.empty((4, src_lat.size, src_lon.size), dtype=np.float64)
    sot_land_vals = [269.0, 272.0, 276.0, 281.0]
    vsw_land_vals = [0.24, 0.29, 0.33, 0.38]
    for k in range(4):
        sot[k] = np.where(lsm >= 0.5, sot_land_vals[k], 295.0)
        vsw_k = np.where(lsm >= 0.5, vsw_land_vals[k], 0.0)
        # Organic peat patch with HTESSEL porosity 0.766 -> must clip cleanly to 0.48
        vsw_k = np.where((lsm >= 0.5) & (lon2 > -85.0), 0.766, vsw_k)
        # Arid dry patch 0.005 -> must clip cleanly to 0.02
        vsw_k = np.where((lsm >= 0.5) & (lat2 < 30.0) & (lon2 <= -85.0), 0.005, vsw_k)
        vsw[k] = vsw_k

    t2m = np.full_like(lat2, 271.0)
    d2m = np.full_like(lat2, 267.0)
    u10 = np.full_like(lat2, 6.5)
    v10 = np.full_like(lat2, -3.2)

    c_2d = {"latitude": _FakeDataArray(src_lat), "longitude": _FakeDataArray(src_lon)}
    c_sol = {**c_2d, "soilLayer": _FakeDataArray(soil_lvls)}

    ds_sfc = _FakeDataset(
        {
            "lsm": _FakeDataArray(lsm, c_2d, {"GRIB_shortName": "lsm", "GRIB_name": "Land-sea mask", "GRIB_typeOfLevel": "surface", "units": "(0 - 1)"}, ("latitude", "longitude")),
            "z": _FakeDataArray(z_sfc, c_2d, {"GRIB_shortName": "z", "GRIB_name": "Geopotential", "GRIB_typeOfLevel": "surface", "units": "m**2 s**-2"}, ("latitude", "longitude")),
            "sd": _FakeDataArray(sd_mwe, c_2d, {"GRIB_shortName": "sd", "GRIB_name": "Snow depth", "GRIB_typeOfLevel": "surface", "units": "m of water equivalent"}, ("latitude", "longitude")),
            "rsn": _FakeDataArray(rsn, c_2d, {"GRIB_shortName": "rsn", "GRIB_name": "Snow density", "GRIB_typeOfLevel": "surface", "units": "kg m**-3"}, ("latitude", "longitude")),
            "asn": _FakeDataArray(asn, c_2d, {"GRIB_shortName": "asn", "GRIB_name": "Snow albedo", "GRIB_typeOfLevel": "surface", "units": "(0 - 1)"}, ("latitude", "longitude")),
            "skt": _FakeDataArray(skt, c_2d, {"GRIB_shortName": "skt", "GRIB_name": "Skin temperature", "GRIB_typeOfLevel": "surface", "units": "K"}, ("latitude", "longitude")),
            "sithick": _FakeDataArray(sithick, c_2d, {"GRIB_shortName": "sithick", "GRIB_name": "Sea ice thickness", "GRIB_typeOfLevel": "surface", "units": "m"}, ("latitude", "longitude")),
        },
        c_2d,
    )
    ds_sol = _FakeDataset(
        {
            "sot": _FakeDataArray(sot, c_sol, {"GRIB_shortName": "sot", "GRIB_name": "Soil temperature", "GRIB_typeOfLevel": "soilLayer", "units": "K"}, ("soilLayer", "latitude", "longitude")),
            "vsw": _FakeDataArray(vsw, c_sol, {"GRIB_shortName": "vsw", "GRIB_name": "Volumetric soil moisture", "GRIB_typeOfLevel": "soilLayer", "units": "m**3 m**-3"}, ("soilLayer", "latitude", "longitude")),
        },
        c_sol,
    )
    ds_2m = _FakeDataset(
        {
            "t2m": _FakeDataArray(t2m, c_2d, {"GRIB_shortName": "2t", "GRIB_name": "2 metre temperature", "GRIB_typeOfLevel": "heightAboveGround", "units": "K"}, ("latitude", "longitude")),
            "d2m": _FakeDataArray(d2m, c_2d, {"GRIB_shortName": "2d", "GRIB_name": "2 metre dewpoint temperature", "GRIB_typeOfLevel": "heightAboveGround", "units": "K"}, ("latitude", "longitude")),
            "u10": _FakeDataArray(u10, c_2d, {"GRIB_shortName": "10u", "GRIB_name": "10 metre U wind component", "GRIB_typeOfLevel": "heightAboveGround", "units": "m s**-1", "GRIB_uvRelativeToGrid": 0}, ("latitude", "longitude")),
            "v10": _FakeDataArray(v10, c_2d, {"GRIB_shortName": "10v", "GRIB_name": "10 metre V wind component", "GRIB_typeOfLevel": "heightAboveGround", "units": "m s**-1", "GRIB_uvRelativeToGrid": 0}, ("latitude", "longitude")),
        },
        c_2d,
    )

    monkeypatch.setitem(sys.modules, "cfgrib", SimpleNamespace(open_datasets=lambda *a, **kw: [ds_sfc, ds_sol, ds_2m]))
    monkeypatch.setattr(fd, "xr", SimpleNamespace())
    # Pure-NumPy k-NN inside coastline_preserving_lake_interp works when cKDTree is None;
    # regrid_surface_grib_to_echo checks `if xr is None or cKDTree is None`, so test with a lightweight sentinel
    # only if scipy is unavailable.
    if fd.cKDTree is None:
        # Provide minimal KDTree backed by exact NumPy Euclidean distance for offline test environments without scipy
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

    dst_lat_1d = np.linspace(26.0, 56.0, 16)
    dst_lon_1d = np.linspace(-120.0, -76.0, 20)
    dst_lat, dst_lon = np.meshgrid(dst_lat_1d, dst_lon_1d, indexing="ij")
    dst_lm = np.where(dst_lon >= -105.0, 1.0, 0.0).astype(np.float32)

    dummy_grib = tmp_path / "ecmwf_sfc.grib2"
    dummy_grib.write_bytes(b"GRIB")
    out = fd.regrid_surface_grib_to_echo(
        dummy_grib, dst_lat, dst_lon, dst_lm, preserve_land_mask=True, apply_cold_soil_floor=True
    )

    # 1) asn snow albedo must NOT overwrite albedo_land
    assert "albedo_land" not in out

    # 2) OROG: z / 9.80665 == 1500 m on interior land, 0 on water
    interior_land = dst_lon >= -103.0
    water = dst_lm < 0.5
    assert np.allclose(out["h_topo"][interior_land], 1500.0, atol=1.0)
    assert np.all(out["h_topo"][water] == 0.0)

    # 3) SWE = sd * 1000 == 80 kg/m^2, snow_depth = SWE / rsn == 0.32 m on snowy land, 0 on water
    snow_land = (dst_lon >= -103.0) & (dst_lat >= 44.0)
    assert np.allclose(out["snow_swe"][snow_land], 80.0, atol=1.0)
    assert np.allclose(out["snow_depth"][snow_land], 0.32, atol=0.01)
    assert np.all(out["snow_swe"][water] == 0.0)
    assert np.all(out["snow_depth"][water] == 0.0)

    # 4) 4-layer soil temperature (sot): exact 4 distinct layers, zero ocean 295 K bleed onto coastal land!
    assert out["t_soil"].shape == (4, 16, 20)
    for k, expected_t in enumerate(sot_land_vals):
        assert np.allclose(out["t_soil"][k][dst_lm >= 0.5], expected_t, atol=0.1), f"layer {k}"

    # 5) 4-layer volumetric soil water (vsw): clipped cleanly to [0.02, 0.48], zero ocean 0.0 bleed,
    #    zero GDPS ISBA rescaling, and zero cold-soil floor mutation on arid dry patch!
    assert out["q_soil"].shape == (4, 16, 20)
    assert float(out["q_soil"].min()) >= 0.02 - 1e-6
    assert float(out["q_soil"].max()) <= 0.48 + 1e-6
    mid_land = (dst_lon >= -103.0) & (dst_lon <= -87.0) & (dst_lat >= 32.0)
    for k, expected_q in enumerate(vsw_land_vals):
        assert np.allclose(out["q_soil"][k][mid_land], expected_q, atol=1e-4), f"q_soil layer {k}"
    peat_land = dst_lon >= -83.0
    assert np.allclose(out["q_soil"][:, peat_land], 0.48, atol=1e-5)
    arid_land = (dst_lon >= -103.0) & (dst_lon <= -87.0) & (dst_lat <= 28.0)
    assert np.allclose(out["q_soil"][:, arid_land], 0.02, atol=1e-5)

    # 6) Sea ice derived from sithick + pack-ice SST clamped to 271.35 K (open ocean stays 279 K)
    ice_ocean = water & (dst_lat >= 54.0)
    open_ocean = water & (dst_lat <= 48.0)
    assert np.allclose(out["ice_frac"][ice_ocean], 1.0, atol=0.05)
    assert np.allclose(out["ice_frac"][open_ocean], 0.0, atol=0.05)
    assert np.allclose(out["sst"][ice_ocean], 271.35, atol=0.5)
    assert np.allclose(out["sst"][open_ocean], 279.0, atol=0.5)

    # 7) 2m T, 2m q derived from 2d, and 10m winds
    assert np.allclose(out["t2m"], 271.0, atol=0.1)
    assert float(out["q2m"].min()) > 0.001 and float(out["q2m"].max()) < 0.005
    assert np.allclose(out["u10m"], 6.5, atol=0.1)
    assert np.allclose(out["v10m"], -3.2, atol=0.1)


@pytest.mark.parametrize("height_var", ["gh", "z"])
def test_ecmwf_compact_lbc_0ulp_parity(monkeypatch, tmp_path, height_var):
    """Verify exact 0-ULP parity between compact-direct and full->extract LBC on ECMWF 14-level grid."""
    src_lat = np.linspace(90.0, -90.0, 91)  # ECMWF N->S
    src_lon = np.linspace(-180.0, 178.0, 180)  # ECMWF -180..179.75
    p_hpa = np.array(fd.ECMWF_PRESSURE_LEVELS_HPA, dtype=np.float64)
    nlev = len(p_hpa)
    lat2, lon2 = np.meshgrid(src_lat, src_lon, indexing="ij")
    z_base = 44330.0 * (1.0 - (p_hpa / 1013.25) ** 0.190295)

    gh = z_base[:, None, None] + 110.0 * np.cos(np.deg2rad(lat2))[None, :, :] * np.sin(np.deg2rad(lon2))[None, :, :]
    t = (288.0 - 0.0062 * np.minimum(z_base, 11000.0))[:, None, None] - 0.30 * np.abs(lat2 - 15.0)[None, :, :]
    u = 6.0 + 0.0014 * z_base[:, None, None] + 5.0 * np.sin(np.deg2rad(2.0 * lat2))[None, :, :]
    v = -3.0 + 2.5 * np.cos(np.deg2rad(lon2))[None, :, :] * np.ones((nlev, 1, 1))
    q = np.clip(
        0.012 * np.exp(-z_base[:, None, None] / 2900.0) * (1.0 + 0.12 * np.cos(np.deg2rad(lat2))[None, :, :]),
        1e-7, 0.025,
    )

    coords = {
        "latitude": _FakeDataArray(src_lat),
        "longitude": _FakeDataArray(src_lon),
        "isobaricInhPa": _FakeDataArray(p_hpa),
    }
    data_vars = {
        height_var: _FakeDataArray(gh * 9.80665 if height_var == "z" else gh),
        "t": _FakeDataArray(t),
        "u": _FakeDataArray(u, attrs={"GRIB_uvRelativeToGrid": 0}),
        "v": _FakeDataArray(v, attrs={"GRIB_uvRelativeToGrid": 0}),
        "q": _FakeDataArray(q),
    }
    fake_ds = _FakeDataset(data_vars, coords)
    monkeypatch.setitem(sys.modules, "cfgrib", SimpleNamespace(open_datasets=lambda *a, **kw: [fake_ds]))
    monkeypatch.setattr(fd, "xr", SimpleNamespace())
    monkeypatch.setattr(fd, "cKDTree", object())
    monkeypatch.setattr(fd, "RegularGridInterpolator", object())

    ny, nx, nz = 48, 64, 24
    dst_lat = np.linspace(28.0, 52.0, ny)[:, None] * np.ones((1, nx))
    dst_lon = np.ones((ny, 1)) * np.linspace(-135.0, -100.0, nx)[None, :]
    z_top = 32000.0
    zeta_w = np.linspace(0.0, z_top, nz + 1)
    zeta_s = 0.5 * (zeta_w[:-1] + zeta_w[1:])
    h_topo = 2200.0 * np.exp(-((dst_lat - 40.0) ** 2 + (dst_lon + 112.0) ** 2) / 14.0)
    z_s_3d = build_sleve_z_s(zeta_w, h_topo, z_top)

    dummy_grib = tmp_path / f"ecmwf_3d_{height_var}.grib2"
    dummy_grib.write_bytes(b"GRIB")

    full_s0 = fd.regrid_grib_to_echo(
        dummy_grib, dst_lat, dst_lon, zeta_s, h_topo=h_topo, z_s_3d=z_s_3d, z_top=z_top
    )
    ref_prof = full_s0["ref_prof"]
    ref_compact = fd.extract_compact_lbc_slice(full_s0, n_rim=12, stride_syn=8)
    fast_compact = fd.regrid_grib_to_compact_lbc(
        dummy_grib, dst_lat, dst_lon, zeta_s,
        h_topo=h_topo, z_s_3d=z_s_3d, z_top=z_top, ref_prof=ref_prof, n_rim=12, stride_syn=8,
    )

    assert set(fast_compact.keys()) == set(ref_compact.keys())
    for k in ref_compact:
        if isinstance(ref_compact[k], np.ndarray):
            assert np.array_equal(fast_compact[k], ref_compact[k]), f"0-ULP mismatch on {k}"
        else:
            assert int(fast_compact[k]) == int(ref_compact[k])


def test_echo_prep_ecmwf_cadence_offsets_brackets_and_colab_wiring():
    # 1) compute_lbc_lead_hours: 3h up to parent 144h, 6h above parent 144h (synoptic & off-synoptic)
    assert ep.compute_lbc_lead_hours("ecmwf", 18, 3) == [0, 3, 6, 9, 12, 15, 18]
    assert ep.compute_lbc_lead_hours("ecmwf", 20, 1) == [0, 3, 6, 9, 12, 15, 18, 21]
    leads_162 = ep.compute_lbc_lead_hours("ecmwf", 162, 3)
    assert leads_162[-4:] == [144, 150, 156, 162]
    assert 147 not in leads_162

    # Off-synoptic 03Z ECMWF (lead_offset_h=3) past parent 144h must never request odd parent leads (>144h)
    leads_off_144 = ep.compute_lbc_lead_hours("ecmwf", 144, 3, lead_offset_h=3)
    parent_off_144 = [h + 3 for h in leads_off_144]
    assert leads_off_144[-1] >= 144
    assert all(p % 6 == 0 for p in parent_off_144 if p > 144), parent_off_144[-5:]
    assert parent_off_144[-3:] == [141, 144, 150]

    leads_off_150 = ep.compute_lbc_lead_hours("ecmwf", 150, 3, lead_offset_h=3)
    parent_off_150 = [h + 3 for h in leads_off_150]
    assert leads_off_150[-1] >= 150
    assert parent_off_150[-3:] == [144, 150, 156]

    # Sub-hourly ECMWF extending past parent 144h must also snap to 6-hourly parent leads
    sub_leads = ep._compute_subhourly_driver_leads("ecmwf", 0, 3, 1.5, 150, 3)
    assert (sub_leads[-1] - 1.5) >= 150.0
    assert all(p % 6 == 0 for p in sub_leads if p > 144), sub_leads[-5:]
    assert sub_leads[-3:] == [144, 150, 156]

    # 2) resolve_driver_cycle_offset: 00/06/12/18Z offset=0; 03/09/15/21Z offset=3; non-3h raises
    for h in (0, 6, 12, 18):
        dt = datetime(2026, 12, 28, h, 0, tzinfo=timezone.utc)
        assert ep.resolve_driver_cycle_offset("ecmwf", dt) == (dt, 0)
    dt09 = datetime(2026, 12, 28, 9, 0, tzinfo=timezone.utc)
    assert ep.resolve_driver_cycle_offset("ecmwf", dt09) == (datetime(2026, 12, 28, 6, 0, tzinfo=timezone.utc), 3)
    with pytest.raises(ValueError):
        ep.resolve_driver_cycle_offset("ecmwf", datetime(2026, 12, 28, 7, 0, tzinfo=timezone.utc))

    # 3) resolve_driver_subhourly_bracket
    assert ep.resolve_driver_subhourly_bracket("ecmwf", datetime(2026, 12, 28, 6, 0, tzinfo=timezone.utc)) is None
    assert ep.resolve_driver_subhourly_bracket("ecmwf", datetime(2026, 12, 28, 9, 0, tzinfo=timezone.utc)) is None
    par, lo, hi, alpha = ep.resolve_driver_subhourly_bracket("ecmwf", datetime(2026, 12, 28, 1, 30, tzinfo=timezone.utc))
    assert par == datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
    assert (lo, hi) == (0, 3) and abs(alpha - 0.5) < 1e-9
    par2, lo2, hi2, alpha2 = ep.resolve_driver_subhourly_bracket("ecmwf", datetime(2026, 12, 28, 7, 0, tzinfo=timezone.utc))
    assert par2 == datetime(2026, 12, 28, 6, 0, tzinfo=timezone.utc)
    assert (lo2, hi2) == (0, 3) and abs(alpha2 - (1.0 / 3.0)) < 1e-9

    # 4) latest_valid_cycle
    now = datetime(2026, 12, 28, 14, 30, tzinfo=timezone.utc)
    assert fd.latest_valid_cycle("ecmwf", now_utc=now, hours=48) == datetime(2026, 12, 28, 6, 0, tzinfo=timezone.utc)
    assert fd.latest_valid_cycle("ecmwf", now_utc=now, hours=120) == datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)

    # 5) colab_v53_prep_boost: ISBA rescaling disabled for ECMWF_IFS_0p25 & ecmwf->gfs fallback wired
    src_cpb = (REPO_ROOT / "scripts" / "colab_v53_prep_boost.py").read_text(encoding="utf-8")
    assert '"ECMWF"' in src_cpb
    assert 'if driver in ("gdps", "ecmwf"):' in src_cpb
    # Every ISBA exclusion tuple in colab_v53_prep_boost.py must exclude ECMWF
    for line in src_cpb.splitlines():
        if "is_isba_" in line and "not any(" in line:
            assert '"ECMWF"' in line, f"Missing ECMWF exclusion on line: {line}"

    # 6) scripts/echo_v544_colab.ipynb: DRIVER dropdown includes ecmwf, default remains gdps,
    #    installs eccodeslib + libaec-dev and verifies ecCodes >= 2.36.0 for Cycle 49r1 tables/CCSDS, zero H100
    nb_raw = (REPO_ROOT / "scripts" / "echo_v544_colab.ipynb").read_text(encoding="utf-8")
    nb = json.loads(nb_raw)
    src_all = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert 'DRIVER = "gdps" #@param ["gdps", "gfs", "ecmwf"]' in src_all
    assert '"eccodeslib"' in src_all
    assert "libaec-dev" in src_all
    assert "codes_get_api_version" in src_all
    assert "H100" not in nb_raw and "h100" not in nb_raw.lower()


def _make_sample_ecmwf_0p1_split_indices(stream: str = "oper") -> tuple[str, str]:
    """Build realistic 0p1 split -pl.index and -sfc.index JSON-lines inventories."""
    pl_entries = []
    pl_off = 0
    for lvl in fd.ECMWF_PRESSURE_LEVELS_HPA:
        for param in ("t", "u", "v", "gh", "q", "w", "d", "vo"):
            length = 220
            pl_entries.append({
                "domain": "g", "date": "20261231", "time": "0600", "stream": stream,
                "type": "fc", "levtype": "pl", "levelist": str(lvl), "step": "0",
                "param": param, "_offset": pl_off, "_length": length,
            })
            pl_off += length

    sfc_entries = []
    sfc_off = 0
    for param in ("2t", "2d", "10u", "10v", "msl", "sp", "skt", "z", "lsm", "sd", "rsn", "sithick", "asn", "tp"):
        length = 160
        sfc_entries.append({
            "domain": "g", "date": "20261231", "time": "0600", "stream": stream,
            "type": "fc", "levtype": "sfc", "step": "0",
            "param": param, "_offset": sfc_off, "_length": length,
        })
        sfc_off += length
    for lvl in ("1", "2", "3", "4"):
        for param in ("sot", "vsw"):
            length = 130
            sfc_entries.append({
                "domain": "g", "date": "20261231", "time": "0600", "stream": stream,
                "type": "fc", "levtype": "sol", "levelist": lvl, "step": "0",
                "param": param, "_offset": sfc_off, "_length": length,
            })
            sfc_off += length

    return (
        "\n".join(json.dumps(e) for e in pl_entries) + "\n",
        "\n".join(json.dumps(e) for e in sfc_entries) + "\n",
    )


def test_ecmwf_0p1_urls_split_pl_sfc_merge_and_404_fallback(monkeypatch, tmp_path):
    """Verify 0p1 split -pl/-sfc URLs, byte-range merge, atomic write, and automatic 0p1->0p25 fallback on 404."""
    dt00 = datetime(2026, 12, 31, 0, 0, tzinfo=timezone.utc)
    dt06 = datetime(2026, 12, 31, 6, 0, tzinfo=timezone.utc)

    # 1) 0p1 URLs use stream 'oper' for BOTH 00Z and 06Z, with -pl/-sfc suffixes
    assert fd.build_ecmwf_grib_url(dt06, 0, resolution="0p1", subset="pl") == (
        "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/"
        "20261231/06z/ifs/0p1/oper/20261231060000-0h-oper-fc-pl.grib2"
    )
    assert fd.build_ecmwf_grib_url(dt06, 0, base_url=fd.ECMWF_CDN_BASE, resolution="0p1", subset="sfc", ext="index") == (
        "https://data.ecmwf.int/forecasts/"
        "20261231/06z/ifs/0p1/oper/20261231060000-0h-oper-fc-sfc.index"
    )
    cands_00_pl = fd._ecmwf_candidate_grib_urls(dt00, 3, resolution="0p1", subset="pl")
    assert [st for st, _ in cands_00_pl] == ["oper", "oper", "oper"]
    assert all("/ifs/0p1/oper/" in u and u.endswith("-oper-fc-pl.grib2") for _, u in cands_00_pl)
    cands_06_sfc = fd._ecmwf_candidate_grib_urls(dt06, 0, resolution="0p1", subset="sfc")
    assert [st for st, _ in cands_06_sfc] == ["oper", "oper", "oper", "scda", "scda", "scda"]
    assert all("/ifs/0p1/" in u and u.endswith("-fc-sfc.grib2") for _, u in cands_06_sfc)

    pl_idx_txt, sfc_idx_txt = _make_sample_ecmwf_0p1_split_indices("oper")
    pl_recs = fd._parse_ecmwf_index(pl_idx_txt)
    sfc_recs = fd._parse_ecmwf_index(sfc_idx_txt)
    pl_blob = bytes((65 + (i % 26)) for i in range(max(r["end"] for r in pl_recs) + 1))
    sfc_blob = bytes((97 + (i % 26)) for i in range(max(r["end"] for r in sfc_recs) + 1))

    comb_idx_txt = _make_sample_ecmwf_index_lines("oper")
    comb_recs = fd._parse_ecmwf_index(comb_idx_txt)
    comb_blob = bytes((48 + (i % 10)) for i in range(max(r["end"] for r in comb_recs) + 1))

    sleeps: list[float] = []
    monkeypatch.setattr(fd.time, "sleep", lambda dt: sleeps.append(dt))

    # 2) Live-style 0p1 split fetch: unified fetch_ecmwf_grib merges -pl + -sfc byte-ranges atomically
    seen_0p1: list[str] = []

    def _fake_fetch_0p1(url, byte_range=None, **kw):
        seen_0p1.append(url)
        if "/0p1/" in url and "-pl." in url:
            if url.endswith(".index"):
                return pl_idx_txt.encode("utf-8")
            b0, b1 = byte_range
            return pl_blob[b0 : b1 + 1]
        if "/0p1/" in url and "-sfc." in url:
            if url.endswith(".index"):
                return sfc_idx_txt.encode("utf-8")
            b0, b1 = byte_range
            return sfc_blob[b0 : b1 + 1]
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(fd, "_http_fetch_bytes", _fake_fetch_0p1)
    d_0p1 = tmp_path / "case_0p1"
    merged_0p1 = fd.fetch_ecmwf_grib(dt06, 0, d_0p1, ecmwf_res="auto", retries=2, backoff_base=0.1)
    assert merged_0p1.exists()
    assert "0p1" in merged_0p1.name
    assert not list(d_0p1.glob("*.tmp.*")), "Atomic write must not leave .tmp.<pid> files"
    # Expected size: (14 levels * 5 pl params * 220 B) + (12 sfc * 160 B + 8 sol * 130 B)
    expected_pl_len = 14 * 5 * 220
    expected_sfc_len = 12 * 160 + 8 * 130
    assert merged_0p1.stat().st_size == expected_pl_len + expected_sfc_len
    assert any("/0p1/oper/" in u and "-pl." in u for u in seen_0p1)
    assert any("/0p1/oper/" in u and "-sfc." in u for u in seen_0p1)

    # Also verify split fetch_ecmwf_multilevel_grib + fetch_ecmwf_surface_grib independently
    p3d_0p1 = fd.fetch_ecmwf_multilevel_grib(dt06, 0, d_0p1, ecmwf_res="auto", retries=2, backoff_base=0.1)
    psfc_0p1 = fd.fetch_ecmwf_surface_grib(dt06, 0, d_0p1, ecmwf_res="auto", retries=2, backoff_base=0.1)
    assert p3d_0p1.exists() and "0p1" in p3d_0p1.name and p3d_0p1.stat().st_size == expected_pl_len
    assert psfc_0p1 is not None and psfc_0p1.exists() and "0p1" in psfc_0p1.name and psfc_0p1.stat().st_size == expected_sfc_len
    assert merged_0p1.read_bytes() == p3d_0p1.read_bytes() + psfc_0p1.read_bytes()

    # 3) Automatic 0p1 -> 0p25 fallback when 0p1 returns HTTP 404 (e.g. older cycles), with ZERO sleep!
    sleeps.clear()
    seen_fb: list[str] = []

    def _fake_fetch_404_0p1(url, byte_range=None, **kw):
        seen_fb.append(url)
        if "/0p1/" in url or "/scda/" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if url.endswith(".index"):
            return comb_idx_txt.encode("utf-8")
        b0, b1 = byte_range
        return comb_blob[b0 : b1 + 1]

    monkeypatch.setattr(fd, "_http_fetch_bytes", _fake_fetch_404_0p1)
    d_fb = tmp_path / "case_fb"
    p3d_fb = fd.fetch_ecmwf_multilevel_grib(dt06, 3, d_fb, ecmwf_res="auto", retries=3, backoff_base=0.5)
    psfc_fb = fd.fetch_ecmwf_surface_grib(dt06, 3, d_fb, ecmwf_res="auto", retries=3, backoff_base=0.5)
    merged_fb = fd.fetch_ecmwf_grib(dt06, 3, d_fb, ecmwf_res="auto", retries=3, backoff_base=0.5)
    assert sleeps == [], "404 fallback from 0p1 -> 0p25 must not sleep"
    assert p3d_fb.exists() and "0p1" not in p3d_fb.name and p3d_fb.stat().st_size == 14 * 5 * 200
    assert psfc_fb is not None and psfc_fb.exists() and "0p1" not in psfc_fb.name
    assert psfc_fb.stat().st_size == 12 * 150 + 8 * 120
    assert merged_fb.exists() and "0p25" in merged_fb.name
    assert merged_fb.stat().st_size == 14 * 5 * 200 + 12 * 150 + 8 * 120
    assert any("/ifs/0p1/" in u for u in seen_fb)
    assert any("/ifs/0p25/" in u for u in seen_fb)


def test_ecmwf_0p1_1801x3600_bbox_crop_decode_3d_and_surface(monkeypatch, tmp_path):
    """Verify fast low-RAM bbox-cropped 3D & surface decode on full 0.1-deg (1801x3600) ECMWF grid."""
    src_lat = np.round(np.linspace(90.0, -90.0, 1801), 4)
    src_lon = np.round(np.linspace(-180.0, 179.9, 3600), 4)
    p_hpa = np.array(fd.ECMWF_PRESSURE_LEVELS_HPA, dtype=np.float64)
    z_base = 44330.0 * (1.0 - (p_hpa / 101325.0) ** 0.190295)

    # Lazy 3D DataArray stand-in (14 x 1801 x 3600) proving level-by-level decode never loads all 14 global levels at once
    class _Lazy0p1IsoArray:
        def __init__(self, fn_level):
            self._fn = fn_level
            self.dims = ("isobaricInhPa", "latitude", "longitude")
            self.sizes = {"isobaricInhPa": len(p_hpa), "latitude": 1801, "longitude": 3600}
            self.attrs = {"GRIB_uvRelativeToGrid": 0}
            self.coords = {
                "isobaricInhPa": _FakeDataArray(p_hpa),
                "latitude": _FakeDataArray(src_lat),
                "longitude": _FakeDataArray(src_lon),
            }
            self.isel_calls = 0

        @property
        def values(self):
            raise AssertionError("Should decode level-by-level via .isel() and crop immediately instead of materializing global 3D!")

        def isel(self, indexers: dict[str, int]):
            self.isel_calls += 1
            k = int(indexers["isobaricInhPa"])
            return _FakeDataArray(
                self._fn(k),
                coords={"latitude": self.coords["latitude"], "longitude": self.coords["longitude"]},
                attrs=self.attrs,
                dims=("latitude", "longitude"),
            )

    lat_col = src_lat[:, None].astype(np.float32)
    lon_row = src_lon[None, :].astype(np.float32)

    da_gh = _Lazy0p1IsoArray(lambda k: (np.float32(z_base[k]) + np.float32(2.0) * lat_col + np.float32(0.0) * lon_row))
    da_t = _Lazy0p1IsoArray(lambda k: (np.float32(288.0 - 0.006 * min(z_base[k], 11000.0)) - np.float32(0.25) * np.abs(lat_col - 40.0) + np.float32(0.0) * lon_row))
    da_u = _Lazy0p1IsoArray(lambda k: (np.float32(5.0 + 0.0012 * z_base[k]) + np.float32(0.05) * lat_col + np.float32(0.0) * lon_row))
    da_v = _Lazy0p1IsoArray(lambda k: (np.float32(-2.0) + np.float32(0.02) * lon_row + np.float32(0.0) * lat_col))
    da_q = _Lazy0p1IsoArray(lambda k: np.full((1801, 3600), np.float32(max(1e-6, 0.011 * np.exp(-z_base[k] / 2800.0))), dtype=np.float32))

    coords_3d = {
        "latitude": _FakeDataArray(src_lat),
        "longitude": _FakeDataArray(src_lon),
        "isobaricInhPa": _FakeDataArray(p_hpa),
    }
    fake_ds_3d = _FakeDataset({"gh": da_gh, "t": da_t, "u": da_u, "v": da_v, "q": da_q}, coords_3d)

    monkeypatch.setitem(sys.modules, "cfgrib", SimpleNamespace(open_datasets=lambda *a, **kw: [fake_ds_3d]))
    monkeypatch.setattr(fd, "xr", SimpleNamespace())
    monkeypatch.setattr(fd, "cKDTree", object())
    monkeypatch.setattr(fd, "RegularGridInterpolator", object())

    ny, nx, nz = 20, 24, 16
    dst_lat = np.linspace(38.0, 46.0, ny)[:, None] * np.ones((1, nx))
    dst_lon = np.ones((ny, 1)) * np.linspace(-92.0, -78.0, nx)[None, :]
    z_top = 32000.0
    zeta_w = np.linspace(0.0, z_top, nz + 1)
    zeta_s = 0.5 * (zeta_w[:-1] + zeta_w[1:])
    h_topo = np.full((ny, nx), 250.0, dtype=np.float64)
    z_s_3d = build_sleve_z_s(zeta_w, h_topo, z_top)

    dummy_3d = tmp_path / "ecmwf_0p1_3d.grib2"
    dummy_3d.write_bytes(b"GRIB")
    out_3d = fd.regrid_grib_to_echo(
        dummy_3d, dst_lat, dst_lon, zeta_s, h_topo=h_topo, z_s_3d=z_s_3d, z_top=z_top
    )
    assert da_t.isel_calls == len(p_hpa)
    assert out_3d["u"].shape == (nz, ny, nx)
    assert all(np.all(np.isfinite(out_3d[k])) for k in ("u", "v", "theta", "qv", "pi_p", "p_sfc"))

    # Surface + 4-layer soil on full 0.1-deg (1801x3600) grid
    lsm_0p1 = np.where(lon_row >= -86.0, np.float32(1.0), np.float32(0.0)) + np.zeros_like(lat_col)
    skt_0p1 = np.where(lsm_0p1 >= 0.5, np.float32(270.0), np.float32(280.0))
    t2m_0p1 = np.full((1801, 3600), np.float32(272.5), dtype=np.float32)
    soil_lvls = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

    class _Lazy0p1SoilArray:
        def __init__(self, vals_per_layer):
            self._vals = vals_per_layer
            self.dims = ("soilLayer", "latitude", "longitude")
            self.sizes = {"soilLayer": 4, "latitude": 1801, "longitude": 3600}
            self.coords = {
                "soilLayer": _FakeDataArray(soil_lvls),
                "latitude": _FakeDataArray(src_lat),
                "longitude": _FakeDataArray(src_lon),
            }
            self.attrs = {}

        def isel(self, indexers: dict[str, int]):
            k = int(indexers["soilLayer"])
            arr = np.where(lsm_0p1 >= 0.5, np.float32(self._vals[k]), np.float32(0.0))
            return _FakeDataArray(arr, coords={"latitude": self.coords["latitude"], "longitude": self.coords["longitude"]}, attrs=self.attrs, dims=("latitude", "longitude"))

    da_sot = _Lazy0p1SoilArray([268.0, 271.0, 275.0, 279.0])
    da_sot.attrs = {"GRIB_shortName": "sot", "GRIB_name": "Soil temperature", "GRIB_typeOfLevel": "soilLayer", "units": "K"}
    da_vsw = _Lazy0p1SoilArray([0.22, 0.27, 0.31, 0.35])
    da_vsw.attrs = {"GRIB_shortName": "vsw", "GRIB_name": "Volumetric soil moisture", "GRIB_typeOfLevel": "soilLayer", "units": "m**3 m**-3"}

    c_2d = {"latitude": _FakeDataArray(src_lat), "longitude": _FakeDataArray(src_lon)}
    ds_sfc = _FakeDataset(
        {
            "lsm": _FakeDataArray(lsm_0p1, c_2d, {"GRIB_shortName": "lsm", "GRIB_name": "Land-sea mask", "GRIB_typeOfLevel": "surface"}, ("latitude", "longitude")),
            "skt": _FakeDataArray(skt_0p1, c_2d, {"GRIB_shortName": "skt", "GRIB_name": "Skin temperature", "GRIB_typeOfLevel": "surface", "units": "K"}, ("latitude", "longitude")),
            "t2m": _FakeDataArray(t2m_0p1, c_2d, {"GRIB_shortName": "2t", "GRIB_name": "2 metre temperature", "GRIB_typeOfLevel": "heightAboveGround", "units": "K"}, ("latitude", "longitude")),
        },
        c_2d,
    )
    ds_sol = _FakeDataset({"sot": da_sot, "vsw": da_vsw}, {**c_2d, "soilLayer": _FakeDataArray(soil_lvls)})

    monkeypatch.setitem(sys.modules, "cfgrib", SimpleNamespace(open_datasets=lambda *a, **kw: [ds_sfc, ds_sol]))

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

    if fd.cKDTree is None or not callable(fd.cKDTree):
        monkeypatch.setattr(fd, "cKDTree", _MiniKDTree)

    dst_lm = np.where(dst_lon >= -86.0, 1.0, 0.0).astype(np.float32)
    dummy_sfc = tmp_path / "ecmwf_0p1_sfc.grib2"
    dummy_sfc.write_bytes(b"GRIB")
    out_sfc = fd.regrid_surface_grib_to_echo(
        dummy_sfc, dst_lat, dst_lon, dst_lm, preserve_land_mask=True, apply_cold_soil_floor=True
    )
    assert out_sfc["t_soil"].shape == (4, ny, nx)
    assert out_sfc["q_soil"].shape == (4, ny, nx)
    land = dst_lm >= 0.5
    for k, (exp_t, exp_q) in enumerate(zip([268.0, 271.0, 275.0, 279.0], [0.22, 0.27, 0.31, 0.35])):
        assert np.allclose(out_sfc["t_soil"][k][land], exp_t, atol=0.1)
        assert np.allclose(out_sfc["q_soil"][k][land], exp_q, atol=1e-4)
    assert np.allclose(out_sfc["sst"][dst_lm < 0.5], 280.0, atol=0.2)
    assert np.allclose(out_sfc["t2m"], 272.5, atol=0.1)


def test_anchor_low_level_qv_to_q2m():
    """Verify near-surface qv->q2m anchor heals ECMWF coarse-isobaric drop without supersaturating or touching aloft."""
    import echo_prep as ep

    z_agl_1d = np.array([10.0, 90.0, 230.0, 500.0, 700.0, 1500.0], dtype=np.float64)
    nz, ny, nx = len(z_agl_1d), 2, 2
    h_topo = np.array([[500.0, 2000.0], [0.0, 1200.0]], dtype=np.float32)
    z_s_3d = h_topo[None, :, :] + z_agl_1d[:, None, None]
    p_sfc = np.array([[95000.0, 79000.0], [101000.0, 87500.0]], dtype=np.float32)
    # Cell (0,0): typical winter Western land (T~276 K, qv0=2.99 g/kg, q2m=3.20 g/kg, qsat~4.9 g/kg)
    # Cell (0,1): cold mountain cell (T~260 K, qsat~1.5 g/kg, q2m=3.20 g/kg -> must clamp <= 0.98*qsat!)
    theta = np.full((nz, ny, nx), 282.0, dtype=np.float32)
    theta[:, 0, 1] = 278.0  # at 790 hPa -> T ~ 260 K (qsat ~ 1.5 g/kg)
    qv = np.full((nz, ny, nx), 2.95e-3, dtype=np.float32)
    qv[0] = 2.99e-3
    qv[2] = 2.82e-3
    qv[4:] = 2.50e-3
    q2m = np.full((ny, nx), 3.20e-3, dtype=np.float32)

    out = ep.anchor_low_level_qv_to_q2m(qv, theta, p_sfc, z_s_3d, h_topo, q2m)
    # 1) Cell (0,0): heals 2.99 -> ~3.19 g/kg at 10 m, 2.95 -> ~3.14 at 90 m, 2.82 -> ~3.01 at 230 m,
    #    and smoothly blends residual-layer moisture up to default top_m = 1100 m (k=4 at 700 m)
    assert out[0, 0, 0] > 3.17e-3 and out[0, 0, 0] <= 3.20e-3
    assert out[1, 0, 0] > 3.08e-3 and out[1, 0, 0] < out[0, 0, 0]
    assert out[2, 0, 0] > 2.92e-3 and out[2, 0, 0] < out[1, 0, 0]
    assert out[4, 0, 0] > qv[4, 0, 0] and out[4, 0, 0] < out[3, 0, 0]
    # 2) Strictly untouched above default top_m = 1100 m (k=5 at 1500 m)
    np.testing.assert_allclose(out[5:], qv[5:], rtol=0.0, atol=0.0)
    #    And explicit top_m = 600 m leaves k=4 (700 m) strictly untouched
    out_600 = ep.anchor_low_level_qv_to_q2m(qv, theta, p_sfc, z_s_3d, h_topo, q2m, scale_m=250.0, top_m=600.0)
    np.testing.assert_allclose(out_600[4:], qv[4:], rtol=0.0, atol=0.0)
    # 3) Cold mountain cell (0,1): clamped to <= 0.98 * qsat (~1.5 g/kg), never supersaturated!
    assert out[0, 0, 1] < 2.0e-3


def test_htessel_to_usda_soil_moisture_translation():
    """Verify ECMWF H-TESSEL -> USDA relative-wetness mapping dries arid SW sand/sandy-loam while keeping wet soils & water/SMAP intact."""
    import fetch_drivers as fd

    # Columns: [0]=water, [1]=arid desert sandy loam (st=3), [2]=arid desert sand (st=1),
    #          [3]=wet PNW sandy loam (st=3), [4]=wet silt loam (st=4), [5]=SMAP-stamped desert (st=3),
    #          [6]=fractional coastal desert sandy loam (lm=0.25, st=3), [7]=zero-sentinel land cell
    lm = np.array([[0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.25, 1.0]], dtype=np.float32)
    st = np.array([[4.0, 3.0, 1.0, 3.0, 4.0, 3.0, 3.0, 3.0]], dtype=np.float32)
    smap_mask = np.array([[False, False, False, False, False, True, False, False]], dtype=bool)
    q_raw = np.broadcast_to(
        np.array([[[0.25, 0.18, 0.17, 0.36, 0.35, 0.18, 0.18, 0.0]]], dtype=np.float32), (4, 1, 8)
    ).copy()

    q_cal = fd.calibrate_driver_htessel_to_usda_soil_moisture(
        q_raw, lm, soil_type=st, smap_valid_mask=smap_mask
    )
    # Water, SMAP-valid, and zero-sentinel pixels are exact 0-ULP untouched
    np.testing.assert_array_equal(q_cal[:, 0, 0], q_raw[:, 0, 0])
    np.testing.assert_array_equal(q_cal[:, 0, 5], q_raw[:, 0, 5])
    np.testing.assert_array_equal(q_cal[:, 0, 7], q_raw[:, 0, 7])
    # Fractional coastal desert sandy loam (0.01 < lm < 0.5) matches full land translation
    np.testing.assert_array_equal(q_cal[:, 0, 6], q_cal[:, 0, 1])
    # Arid desert sandy loam (0.18 in H-TESSEL ~ 15% available water) drops near USDA wilting point (~0.105 << 0.25 fc)
    assert 0.09 < float(q_cal[0, 0, 1]) < 0.12
    # Arid desert sand (0.17 in H-TESSEL ~ 10% available water) drops near USDA sand wilting point (~0.052 << 0.16 fc)
    assert 0.04 < float(q_cal[0, 0, 2]) < 0.07
    # Genuinely wet PNW sandy loam (0.36 > H-TESSEL fc 0.347) stays above USDA fc (0.25)
    assert float(q_cal[0, 0, 3]) > 0.26
    # Genuinely wet silt loam (0.35) stays wet (~0.36)
    assert 0.34 < float(q_cal[0, 0, 4]) < 0.38


def test_repair_v543_cached_ecmwf_init_moisture_anchor_and_htessel_idempotent(tmp_path):
    """Verify repair_v543_cached_init upgrades an already-v543-repaired cached ECMWF init with deepened qv->q2m anchoring & H-TESSEL soil translation idempotently."""
    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import colab_v53_prep_boost as boost

    class _Var:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

        def __getitem__(self, sl):
            return self._arr[sl]

        def __setitem__(self, sl, val):
            self._arr[sl] = np.asarray(val, dtype=np.float32)

    store = {}

    class _DS:
        def __init__(self, path, mode="r"):
            self._p = str(path)
            if self._p not in store:
                store[self._p] = {"attrs": {}, "vars": {}}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        @property
        def variables(self):
            return store[self._p]["vars"]

        def __getattr__(self, name):
            if name.startswith("_"):
                return super().__getattribute__(name)
            attrs = store[self._p]["attrs"]
            if name in attrs:
                return attrs[name]
            raise AttributeError(name)

        def __setattr__(self, name, val):
            if name.startswith("_"):
                super().__setattr__(name, val)
            else:
                store[self._p]["attrs"][name] = val

    init_p = tmp_path / "cached_ecmwf_init.nc"
    nz, ny, nx = 60, 2, 2
    with _DS(init_p, "w") as ds:
        ds.source_model = "ECMWF-IFS"
        ds.z_top = np.float32(32000.0)
        ds.dz_stretch = np.float32(2.2)
        ds.v541_init_repaired = np.int32(1)
        ds.v542_init_repaired = np.int32(1)
        ds.v543_init_repaired = np.int32(1)
        ds.variables["land_mask"] = _Var(np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float32))
        ds.variables["h_topo"] = _Var(np.array([[200.0, 400.0], [0.0, 300.0]], dtype=np.float32))
        ds.variables["p_sfc"] = _Var(np.array([[98500.0, 96000.0], [101200.0, 97500.0]], dtype=np.float32))
        ds.variables["theta"] = _Var(np.full((nz, ny, nx), 284.0, dtype=np.float32))
        ds.variables["qv"] = _Var(np.full((nz, ny, nx), 2.8e-3, dtype=np.float32))
        ds.variables["q2m"] = _Var(np.full((ny, nx), 3.6e-3, dtype=np.float32))
        ds.variables["soil_type"] = _Var(np.array([[3.0, 3.0], [4.0, 4.0]], dtype=np.float32))
        ds.variables["q_soil"] = _Var(
            np.broadcast_to(np.array([[[0.18, 0.36], [0.25, 0.35]]], dtype=np.float32), (4, ny, nx)).copy()
        )

    rep1 = boost.repair_v543_cached_init(init_p, static_geo_dir=tmp_path / "no_geo", dataset_cls=_DS)
    assert not rep1["already_repaired"]
    assert rep1["qv_anchored_cells"] == 4
    assert rep1["htessel_qsoil_cells"] == 3  # 3 land cells, 1 water cell untouched

    with _DS(init_p, "r") as ds:
        assert int(getattr(ds, "echo_qv_anchored_deep", 0)) == 1
        assert int(getattr(ds, "echo_htessel_qsoil_calibrated", 0)) == 1
        qv_1 = ds.variables["qv"][:].copy()
        qs_1 = ds.variables["q_soil"][:].copy()
    assert float(qv_1[0, 0, 0]) > 3.4e-3
    assert abs(float(qv_1[-1, 0, 0]) - 2.8e-3) < 1e-7  # aloft untouched
    assert 0.09 < float(qs_1[0, 0, 0]) < 0.12  # arid SW sandy loam translated
    assert float(qs_1[0, 0, 1]) > 0.26         # wet sandy loam preserved
    assert float(qs_1[0, 1, 0]) == 0.25        # water untouched

    # Second call is exact 0-ULP idempotent
    rep2 = boost.repair_v543_cached_init(init_p, static_geo_dir=tmp_path / "no_geo", dataset_cls=_DS)
    assert rep2["already_repaired"]
    with _DS(init_p, "r") as ds:
        np.testing.assert_array_equal(ds.variables["qv"][:], qv_1)
        np.testing.assert_array_equal(ds.variables["q_soil"][:], qs_1)


def test_repair_v543_cached_init_driver_guards_and_sliced_mountain_parity(tmp_path):
    """Verify H-TESSEL soil translation never touches GDPS/missing-driver/SMAP inits, and level-sliced repair matches full-3D 0-ULP over 4 km mountains."""
    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import colab_v53_prep_boost as boost
    from grid import build_sleve_z_s, build_zeta_w

    class _ShapedVar:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

        @property
        def shape(self):
            return self._arr.shape

        def __getitem__(self, sl):
            return self._arr[sl]

        def __setitem__(self, sl, val):
            self._arr[sl] = np.asarray(val, dtype=np.float32)

    store = {}

    class _DS:
        def __init__(self, path, mode="r"):
            self._p = str(path)
            if self._p not in store:
                store[self._p] = {"attrs": {}, "vars": {}}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        @property
        def variables(self):
            return store[self._p]["vars"]

        def __getattr__(self, name):
            if name.startswith("_"):
                return super().__getattribute__(name)
            attrs = store[self._p]["attrs"]
            if name in attrs:
                return attrs[name]
            raise AttributeError(name)

        def __setattr__(self, name, val):
            if name.startswith("_"):
                super().__setattr__(name, val)
            else:
                store[self._p]["attrs"][name] = val

    nz, ny, nx = 60, 2, 2
    ht_mtn = np.array([[4200.0, 2800.0], [-85.0, 0.0]], dtype=np.float32)
    ps_mtn = np.array([[60000.0, 72000.0], [102000.0, 101200.0]], dtype=np.float32)
    th_mtn = np.full((nz, ny, nx), 290.0, dtype=np.float32)
    qv_mtn = np.full((nz, ny, nx), 2.2e-3, dtype=np.float32)
    q2_mtn = np.full((ny, nx), 3.1e-3, dtype=np.float32)
    qs_raw = np.full((4, ny, nx), 0.18, dtype=np.float32)

    # 1) Missing driver, GDPS, and SMAP-stamped ECMWF must NEVER alter q_soil via H-TESSEL mapping
    for tag, src_val, smap_flag in (
        ("missing", None, 0),
        ("gdps", "GDPS_10.0.0", 0),
        ("ecmwf_smap", "ECMWF-IFS", 1),
    ):
        p = tmp_path / f"init_{tag}.nc"
        with _DS(p, "w") as ds:
            if src_val is not None:
                ds.source_model = src_val
            if smap_flag:
                ds.v537_smap_stamped = np.int32(1)
            ds.z_top = np.float32(32000.0)
            ds.dz_stretch = np.float32(2.2)
            ds.v541_init_repaired = np.int32(1)
            ds.v542_init_repaired = np.int32(1)
            ds.v543_init_repaired = np.int32(1)
            ds.variables["land_mask"] = _ShapedVar(np.ones((ny, nx), dtype=np.float32))
            ds.variables["h_topo"] = _ShapedVar(ht_mtn.copy())
            ds.variables["p_sfc"] = _ShapedVar(ps_mtn.copy())
            ds.variables["theta"] = _ShapedVar(th_mtn.copy())
            ds.variables["qv"] = _ShapedVar(qv_mtn.copy())
            ds.variables["q2m"] = _ShapedVar(q2_mtn.copy())
            ds.variables["soil_type"] = _ShapedVar(np.full((ny, nx), 3.0, dtype=np.float32))
            ds.variables["q_soil"] = _ShapedVar(qs_raw.copy())

        rep = boost.repair_v543_cached_init(p, static_geo_dir=tmp_path / "no_geo", dataset_cls=_DS)
        assert rep["htessel_qsoil_cells"] == 0
        with _DS(p, "r") as ds:
            np.testing.assert_array_equal(ds.variables["q_soil"][:], qs_raw)
            if tag == "ecmwf_smap":
                # Verify level-sliced anchoring matches full-3D anchor_low_level_qv_to_q2m 0-ULP on 4.2 km mountains + -85 m basin
                zeta_w = build_zeta_w(nz, float(ds.z_top), float(ds.dz_stretch))
                z_s_full = build_sleve_z_s(zeta_w, ht_mtn, float(ds.z_top))
                qv_ref = ep.anchor_low_level_qv_to_q2m(qv_mtn, th_mtn, ps_mtn, z_s_full, ht_mtn, q2_mtn)
                np.testing.assert_array_equal(ds.variables["qv"][:], qv_ref)

