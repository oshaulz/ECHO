"""Exact Python mirror of ECHO's Lambert Conformal Conic (LCC) projection and SLEVE grid."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

R_EARTH = 6371229.0


@dataclass
class GridPreset:
    name: str
    nx: int
    ny: int
    nz: int
    dx: float
    dy: float
    z_top: float
    dz_stretch: float
    ref_lat: float
    ref_lon: float
    truelat1: float
    truelat2: float


PRESETS: dict[str, GridPreset] = {
    "hrrr_hrdps_2km": GridPreset(
        name="hrrr_hrdps_2km",
        nx=3200, ny=2560, nz=60,
        dx=2000.0, dy=2000.0, z_top=32000.0, dz_stretch=2.2,
        ref_lat=46.0, ref_lon=-97.0, truelat1=35.0, truelat2=57.0,
    ),
    "hrrr_conus_2km": GridPreset(
        name="hrrr_conus_2km",
        nx=2688, ny=1600, nz=60,
        dx=2000.0, dy=2000.0, z_top=32000.0, dz_stretch=2.2,
        ref_lat=38.5, ref_lon=-97.5, truelat1=38.5, truelat2=38.5,
    ),
    "canada_severe_2km": GridPreset(
        name="canada_severe_2km",
        nx=2432, ny=1152, nz=60,
        dx=2000.0, dy=2000.0, z_top=32000.0, dz_stretch=2.2,
        ref_lat=49.5, ref_lon=-92.0, truelat1=44.0, truelat2=56.0,
    ),
    "ne_pacific_2km": GridPreset(
        name="ne_pacific_2km",
        nx=2048, ny=1792, nz=60,
        dx=2000.0, dy=2000.0, z_top=32000.0, dz_stretch=2.2,
        ref_lat=42.5, ref_lon=-130.0, truelat1=30.0, truelat2=54.0,
    ),
    "hrrr_hrdps_mini": GridPreset(
        name="hrrr_hrdps_mini",
        nx=64, ny=64, nz=40,
        dx=2000.0, dy=2000.0, z_top=32000.0, dz_stretch=2.2,
        ref_lat=46.0, ref_lon=-97.0, truelat1=35.0, truelat2=57.0,
    ),
    "great_lakes_2km": GridPreset(
        name="great_lakes_2km",
        nx=720, ny=480, nz=60,
        dx=2000.0, dy=2000.0, z_top=20000.0, dz_stretch=2.2,
        ref_lat=44.5, ref_lon=-79.5, truelat1=42.0, truelat2=47.0,
    ),
    "southern_plains_2km": GridPreset(
        name="southern_plains_2km",
        nx=640, ny=512, nz=60,
        dx=2000.0, dy=2000.0, z_top=32000.0, dz_stretch=1.8,
        ref_lat=35.5, ref_lon=-95.0, truelat1=30.0, truelat2=42.0,
    ),
    "great_lakes_3km": GridPreset(
        name="great_lakes_3km",
        nx=480, ny=320, nz=50,
        dx=3000.0, dy=3000.0, z_top=20000.0, dz_stretch=2.2,
        ref_lat=44.5, ref_lon=-79.5, truelat1=42.0, truelat2=47.0,
    ),
    "great_lakes_mini": GridPreset(
        name="great_lakes_mini",
        nx=64, ny=48, nz=40,
        dx=6000.0, dy=6000.0, z_top=18000.0, dz_stretch=1.8,
        ref_lat=44.5, ref_lon=-79.5, truelat1=42.0, truelat2=47.0,
    ),
    "canada_2p5km": GridPreset(
        name="canada_2p5km",
        nx=2500, ny=1300, nz=50,
        dx=2500.0, dy=2500.0, z_top=20000.0, dz_stretch=2.2,
        ref_lat=54.0, ref_lon=-96.0, truelat1=49.0, truelat2=63.0,
    ),
}


class LambertConformalProjection:
    """Bit-for-bit analytical mirror of src/core/map_projection.hpp."""

    def __init__(self, ref_lat: float, ref_lon: float, truelat1: float, truelat2: float):
        deg2rad = math.pi / 180.0
        self.lat0 = ref_lat * deg2rad
        self.lon0 = ref_lon * deg2rad
        self.phi1 = truelat1 * deg2rad
        self.phi2 = truelat2 * deg2rad

        if abs(self.phi1 - self.phi2) < 1e-6:
            self.cone_n = math.sin(self.phi1)
        else:
            num = math.log(math.cos(self.phi1) / math.cos(self.phi2))
            den = math.log(
                math.tan(0.25 * math.pi + 0.5 * self.phi2)
                / math.tan(0.25 * math.pi + 0.5 * self.phi1)
            )
            self.cone_n = num / den

        self.F = (
            math.cos(self.phi1)
            * (math.tan(0.25 * math.pi + 0.5 * self.phi1) ** self.cone_n)
        ) / self.cone_n
        self.rho0 = R_EARTH * self.F / (
            math.tan(0.25 * math.pi + 0.5 * self.lat0) ** self.cone_n
        )

    def latlon_to_xy(self, lat_deg: np.ndarray, lon_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lat = np.deg2rad(lat_deg)
        lon = np.deg2rad(lon_deg)
        rho = R_EARTH * self.F / (np.tan(0.25 * math.pi + 0.5 * lat) ** self.cone_n)
        dlon = ((lon - self.lon0 + math.pi) % (2.0 * math.pi)) - math.pi
        theta = self.cone_n * dlon
        x = rho * np.sin(theta)
        y = self.rho0 - rho * np.cos(theta)
        return x, y

    def xy_to_latlon(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dy_c = self.rho0 - y
        sign_n = 1.0 if self.cone_n >= 0.0 else -1.0
        rho = sign_n * np.sqrt(x * x + dy_c * dy_c)
        theta = np.arctan2(sign_n * x, sign_n * dy_c)
        lat = 2.0 * np.arctan((R_EARTH * self.F / rho) ** (1.0 / self.cone_n)) - 0.5 * math.pi
        lon = self.lon0 + theta / self.cone_n
        return np.rad2deg(lat), np.rad2deg(lon)


def build_sleve_z_s(
    zeta_w: np.ndarray,
    h_topo: np.ndarray,
    z_top: float,
    s1: float = 12000.0,
    s2: float = 3500.0,
) -> np.ndarray:
    """Exact Python mirror of Grid::rebuild_metrics() SLEVE 3D cell-center heights z_s(k, j, i)."""
    h_arr = np.asarray(h_topo, dtype=np.float64)
    h1 = h_arr.copy()
    # 6-pass 2D binomial smoothing extracts large-scale terrain envelope h1
    for _ in range(6):
        hp = np.pad(h1, ((1, 1), (1, 1)), mode="edge")
        h1 = (
            0.25 * hp[1:-1, 1:-1]
            + 0.125 * (hp[1:-1, :-2] + hp[1:-1, 2:] + hp[:-2, 1:-1] + hp[2:, 1:-1])
            + 0.0625 * (hp[:-2, :-2] + hp[:-2, 2:] + hp[2:, :-2] + hp[2:, 2:])
        )
    h2 = h_arr - h1

    zt = float(z_top)
    zw_1d = np.asarray(zeta_w, dtype=np.float64)[:, None, None]
    b1 = np.sinh((zt - zw_1d) / s1) / math.sinh(zt / s1)
    b2 = np.sinh((zt - zw_1d) / s2) / math.sinh(zt / s2)
    z_w = zw_1d + h1[None, :, :] * b1 + h2[None, :, :] * b2
    return 0.5 * (z_w[:-1] + z_w[1:])


def build_zeta_w(nz: int, z_top: float, dz_stretch: float) -> np.ndarray:
    """Return 1D controlled-dz_min stretched half-level coordinates zeta_w [m] (length nz + 1)."""
    eta_w = np.arange(nz + 1, dtype=np.float64) / float(nz)
    stretch = max(1.0, float(dz_stretch))
    if stretch > 1.01 and nz > 1:
        eta1 = 1.0 / float(nz)
        dz_unif = float(z_top) * eta1
        dz_pow = float(z_top) * (eta1 ** stretch)
        dz_floor = (
            max(18.0, min(25.0, 0.0375 * dz_unif))
            if z_top >= 12000.0
            else min(25.0, 0.0375 * dz_unif)
        )
        dz_floor = min(dz_floor, dz_unif)
        blend_a = 1.0
        if dz_pow < dz_floor and dz_unif > dz_pow + 1.0e-12:
            blend_a = max(0.0, min(1.0, (dz_unif - dz_floor) / (dz_unif - dz_pow)))
        return float(z_top) * ((1.0 - blend_a) * eta_w + blend_a * (eta_w ** stretch))
    return float(z_top) * (eta_w ** stretch)


def build_grid_coords(preset: GridPreset) -> dict[str, np.ndarray]:
    """Return 2D interior (lat, lon) and 1D controlled-dz_min stretched vertical levels zeta_s [m]."""
    proj = LambertConformalProjection(
        preset.ref_lat, preset.ref_lon, preset.truelat1, preset.truelat2
    )
    xc = (np.arange(preset.nx, dtype=np.float64) + 0.5 - 0.5 * preset.nx) * preset.dx
    yc = (np.arange(preset.ny, dtype=np.float64) + 0.5 - 0.5 * preset.ny) * preset.dy
    xx, yy = np.meshgrid(xc, yc)
    lat, lon = proj.xy_to_latlon(xx, yy)

    zeta_w = build_zeta_w(preset.nz, preset.z_top, preset.dz_stretch)
    zeta_s = 0.5 * (zeta_w[:-1] + zeta_w[1:])

    return {
        "lat": lat.astype(np.float32),
        "lon": lon.astype(np.float32),
        "x_c": xc.astype(np.float64),
        "y_c": yc.astype(np.float64),
        "zeta_w": zeta_w.astype(np.float64),
        "zeta_s": zeta_s.astype(np.float64),
        "bbox": np.array([lat.min(), lon.min(), lat.max(), lon.max()], dtype=np.float64),
    }
