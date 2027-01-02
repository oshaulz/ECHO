"""GEPS ensemble LBC pairing and FireWork wildfire smoke initialization."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from typing import Any, Sequence
import numpy as np

_PREP_DIR = str(Path(__file__).resolve().parent.parent)
if _PREP_DIR not in sys.path:
    sys.path.insert(0, _PREP_DIR)
from grid import GridPreset

_FACADE: Any = None


def _facade() -> Any:
    global _FACADE
    if _FACADE is None:
        import importlib
        if __package__ and __package__.startswith("prep."):
            _FACADE = importlib.import_module("prep.fetch_drivers")
        else:
            _FACADE = importlib.import_module("fetch_drivers")
    return _FACADE
GEPS_NUM_MEMBERS = 21  # Control mbr000 + 20 perturbed members mbr001..mbr020
FIREWORK_DATAMART_BASE = "https://dd.weather.gc.ca/today/model_raqdps-fw/10km"


def build_geps_grib_url(*args: Any, **kwargs: Any) -> Any:
    return _facade().build_geps_grib_url(*args, **kwargs)


def fetch_eccc_multilevel_grib(*args: Any, **kwargs: Any) -> Any:
    return _facade().fetch_eccc_multilevel_grib(*args, **kwargs)


def _list_datamart_grib_links(*args: Any, **kwargs: Any) -> Any:
    return _facade()._list_datamart_grib_links(*args, **kwargs)


def download_file(*args: Any, **kwargs: Any) -> Any:
    return _facade().download_file(*args, **kwargs)


def pair_geps_member_id(
    echo_member: int,
    *,
    n_geps_members: int = GEPS_NUM_MEMBERS,
    include_control: bool = True,
) -> int:
    """Deterministically map ECHO ensemble member index e -> distinct ECCC GEPS member index.

    Member 0 pairs with GEPS control (0) when include_control=True; members 1..20 map 1-to-1
    to perturbed GEPS members 1..20 (wrapping cyclically only if n_ens > n_geps_members).
    """
    if echo_member < 0:
        raise ValueError(f"echo_member must be >= 0, got {echo_member}")
    if include_control:
        return int(echo_member % max(1, n_geps_members))
    n_pert = max(1, n_geps_members - 1)
    return 1 + int(echo_member % n_pert)


def build_geps_member_lbc_manifest(
    cycle_utc: datetime,
    n_ens: int,
    lead_hours: Sequence[int],
    out_dir: str | Path,
    *,
    include_control: bool = True,
) -> dict[str, Any]:
    """Build deterministic per-member ECCC GEPS LBC pairing manifest for n_ens members."""
    if n_ens < 1:
        raise ValueError("n_ens must be >= 1")
    cyc = cycle_utc.astimezone(timezone.utc)
    root = Path(out_dir)
    leads = [int(h) for h in lead_hours]
    members: list[dict[str, Any]] = []
    for e in range(n_ens):
        gm = pair_geps_member_id(e, include_control=include_control)
        lbc_path = root / f"echo_lbc_m{e:02d}.nc"
        grib_urls = [build_geps_grib_url(cyc, "TMP", "ISBL_0500", lh, member=gm) for lh in leads]
        members.append({
            "echo_member": int(e),
            "geps_member": int(gm),
            "geps_tag": f"mbr{gm:03d}",
            "lbc_nc": str(lbc_path),
            "sample_urls": grib_urls,
        })
    return {
        "driver": "geps",
        "cycle_utc": cyc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_ens": int(n_ens),
        "lead_hours": leads,
        "members": members,
    }


def fetch_geps_ensemble_lbcs(
    cycle_utc: datetime,
    n_ens: int,
    lead_hours: Sequence[int],
    raw_dir: str | Path,
    *,
    include_control: bool = True,
    timeout: int = 60,
    fetch_fn: Any = None,
) -> dict[int, list[Path]]:
    """Fetch multi-level ECCC GEPS GRIB2 files per paired ECHO member e -> GEPS member e.

    Supports injectable `fetch_fn(driver, cycle_utc, lead_hr, raw_dir, member=gm, timeout=timeout)`
    for deterministic offline verification without network access.
    """
    cyc = cycle_utc.astimezone(timezone.utc)
    rdir = Path(raw_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    fetcher = fetch_fn if fetch_fn is not None else fetch_eccc_multilevel_grib
    per_member: dict[int, list[Path]] = {}
    for e in range(n_ens):
        gm = pair_geps_member_id(e, include_control=include_control)
        member_dir = rdir / f"geps_m{gm:03d}"
        member_dir.mkdir(parents=True, exist_ok=True)
        files: list[Path] = []
        for lh in lead_hours:
            files.append(Path(fetcher("geps", cyc, int(lh), member_dir, member=gm, timeout=timeout)))
        per_member[int(e)] = files
    return per_member


# ============================================================================
# B: ECCC FireWork / GOES ABI AOD + VIIRS FRP Wildfire Smoke Profile
# ============================================================================
def build_firework_grib_url(
    cycle_utc: datetime,
    var_code: str = "PM25",
    level_code: str = "SFC",
    lead_hr: int = 0,
) -> str:
    """Construct ECCC FireWork / RAQDPS 10 km smoke PM2.5 GRIB2 URL on MSC Datamart."""
    cyc = cycle_utc.astimezone(timezone.utc)
    hh = f"{cyc.hour:02d}"
    stamp = cyc.strftime("%Y%m%dT%HZ")
    fff = f"{int(lead_hr):03d}"
    fname = f"{stamp}_MSC_RAQDPS-FW_{var_code}_{level_code}_RLatLon0.09_PT{fff}H.grib2"
    return f"{FIREWORK_DATAMART_BASE}/{hh}/{fff}/{fname}"


def build_firework_pm25_to_qsmoke(
    pm25_ug_m3: np.ndarray,
    rho_air: np.ndarray | float = 1.225,
    max_qsmoke: float = 5.0e-5,
) -> np.ndarray:
    """Convert ECCC FireWork PM2.5 mass concentration [ug m^-3] -> ECHO q_smoke [kg kg^-1]."""
    pm = np.asarray(pm25_ug_m3, dtype=np.float64)
    rho = np.maximum(0.05, np.asarray(rho_air, dtype=np.float64))
    clean = np.where(np.isfinite(pm) & (pm > 0.0), pm, 0.0)
    q_s = np.clip((clean * 1.0e-9) / rho, 0.0, float(max_qsmoke))
    return q_s.astype(np.float32)


def compute_smoke_plume_rise_profile(
    z_agl_3d: np.ndarray,
    pblh_2d: np.ndarray,
    aod_550_2d: np.ndarray,
    frp_mw_2d: np.ndarray | None = None,
    *,
    rho_3d: np.ndarray | None = None,
    dz_3d: np.ndarray | None = None,
    mec_m2_g: float = 4.5,
    max_aod: float = 4.0,
    plume_top_cap_m: float = 6000.0,
) -> np.ndarray:
    """Build mass-conserving 3D q_smoke [kg kg^-1] vertical plume-rise profile from GOES AOD + VIIRS FRP.

    Enforces smoke plume constraints:
      - Bit-exact 0.0 q_smoke wherever aod_550 <= 0 or non-finite.
      - Column AOD hard-capped at max_aod (default 4.0).
      - Active flaming fires (VIIRS FRP > 0 MW) inject into a buoyant plume-rise envelope
        z_top = clip(max(pblh, 1200 + 280 * FRP^0.4), 500, plume_top_cap_m) with an elevated
        detrainment peak; aged/transported smoke (FRP == 0) mixes uniformly inside the PBL.
      - Exact optical-depth integral: sum_k (rho_k * q_smoke_k * dz_k) * (mec_m2_g * 1000) == aod_eff.
    """
    z_agl = np.asarray(z_agl_3d, dtype=np.float64)
    if z_agl.ndim != 3:
        raise ValueError(f"Expected 3D z_agl_3d (nz, ny, nx), got {z_agl.shape}")
    nz, ny, nx = z_agl.shape

    aod = np.asarray(aod_550_2d, dtype=np.float64)
    pblh = np.clip(np.asarray(pblh_2d, dtype=np.float64), 300.0, plume_top_cap_m)
    if aod.shape != (ny, nx) or pblh.shape != (ny, nx):
        raise ValueError(f"2D shape mismatch: aod={aod.shape}, pblh={pblh.shape}, expected {(ny, nx)}")

    if frp_mw_2d is not None:
        frp = np.where(np.isfinite(frp_mw_2d) & (frp_mw_2d > 0.0), np.asarray(frp_mw_2d, dtype=np.float64), 0.0)
    else:
        frp = np.zeros((ny, nx), dtype=np.float64)

    if rho_3d is not None:
        rho = np.maximum(0.05, np.asarray(rho_3d, dtype=np.float64))
    else:
        rho = 1.225 * np.exp(-np.maximum(0.0, z_agl) / 8500.0)

    if dz_3d is not None:
        dz = np.maximum(1.0, np.asarray(dz_3d, dtype=np.float64))
    else:
        dz = np.empty_like(z_agl)
        if nz == 1:
            dz[0] = np.maximum(100.0, 2.0 * z_agl[0])
        else:
            dz[0] = np.maximum(10.0, z_agl[1] - z_agl[0])
            dz[-1] = np.maximum(10.0, z_agl[-1] - z_agl[-2])
            if nz > 2:
                dz[1:-1] = np.maximum(10.0, 0.5 * (z_agl[2:] - z_agl[:-2]))

    aod_eff = np.where(np.isfinite(aod) & (aod > 0.0), np.minimum(aod, float(max_aod)), 0.0)
    # Buoyant plume-rise ceiling from VIIRS FRP [MW] (Freitas-style power law bounded by plume_top_cap_m)
    z_buoy = np.where(frp > 0.0, 1200.0 + 280.0 * np.power(np.maximum(frp, 0.0), 0.4), 0.0)
    z_top = np.clip(np.maximum(pblh, z_buoy), 500.0, float(plume_top_cap_m))
    has_fire = frp > 0.0

    # Vertical normalized mass-weighting kernel w(k, j, i)
    z_top_3 = z_top[None, :, :]
    pbl_3 = pblh[None, :, :]
    # Transported smoke: uniform within PBL with smooth Gaussian detrainment tail above PBL
    w_pbl = np.where(z_agl <= pbl_3, 1.0, np.exp(-0.5 * ((z_agl - pbl_3) / np.maximum(150.0, 0.25 * pbl_3)) ** 2))
    w_pbl = np.where(z_agl <= z_top_3 + 500.0, w_pbl, 0.0)
    # Active flaming fire: parabolic/Gaussian plume core peaking near 0.65 * z_top (elevated injection!)
    z_core = 0.65 * z_top_3
    z_sig = np.maximum(250.0, 0.28 * z_top_3)
    w_fire = np.where(
        z_agl <= z_top_3,
        0.25 + 0.75 * np.exp(-0.5 * ((z_agl - z_core) / z_sig) ** 2),
        0.0,
    )
    w = np.where(has_fire[None, :, :], w_fire, w_pbl)
    w = np.where(aod_eff[None, :, :] > 0.0, w, 0.0)

    # Normalize column mass integral so sum_k(rho * q_smoke * dz) * mec_m2_kg == aod_eff exactly
    mec_m2_kg = max(100.0, float(mec_m2_g) * 1000.0)
    col_mass_target = aod_eff / mec_m2_kg  # [kg m^-2]
    denom = np.sum(w * rho * dz, axis=0)
    # Fallback to lowest level if z_agl[0] > z_top
    fallback_k0 = (aod_eff > 0.0) & (denom <= 1.0e-12)
    if np.any(fallback_k0):
        w[0] = np.where(fallback_k0, 1.0, w[0])
        denom = np.sum(w * rho * dz, axis=0)

    scale = np.where((aod_eff > 0.0) & (denom > 1.0e-12), col_mass_target / np.maximum(denom, 1.0e-12), 0.0)
    q_smoke = np.where(aod_eff[None, :, :] > 0.0, w * scale[None, :, :], 0.0)
    return q_smoke.astype(np.float32)


def initialize_smoke_field(
    z_agl_3d: np.ndarray,
    pblh_2d: np.ndarray,
    *,
    firework_pm25_3d: np.ndarray | None = None,
    goes_aod_2d: np.ndarray | None = None,
    viirs_frp_2d: np.ndarray | None = None,
    rho_3d: np.ndarray | None = None,
    dz_3d: np.ndarray | None = None,
    max_aod: float = 4.0,
) -> dict[str, Any]:
    """Initialize 3D q_smoke [kg kg^-1] from ECCC FireWork PM2.5 (primary) or GOES AOD + VIIRS FRP."""
    z_agl = np.asarray(z_agl_3d, dtype=np.float64)
    nz, ny, nx = z_agl.shape
    rho = (
        np.maximum(0.05, np.asarray(rho_3d, dtype=np.float64))
        if rho_3d is not None
        else 1.225 * np.exp(-np.maximum(0.0, z_agl) / 8500.0)
    )
    if firework_pm25_3d is not None:
        q_smoke = build_firework_pm25_to_qsmoke(firework_pm25_3d, rho_air=rho)
        source = "ECCC_FIREWORK_PM25"
    elif goes_aod_2d is not None:
        q_smoke = compute_smoke_plume_rise_profile(
            z_agl, pblh_2d, goes_aod_2d, viirs_frp_2d,
            rho_3d=rho, dz_3d=dz_3d, max_aod=max_aod,
        )
        source = "GOES_AOD+VIIRS_FRP" if viirs_frp_2d is not None else "GOES_AOD"
    else:
        q_smoke = np.zeros((nz, ny, nx), dtype=np.float32)
        source = "NONE"

    return {
        "q_smoke": q_smoke,
        "source": source,
        "max_q_smoke": float(np.max(q_smoke)),
        "nonzero_cols": int(np.sum(np.any(q_smoke > 0.0, axis=0))),
    }


# ============================================================================
# ECMWF IFS ENS (0.25-deg enfo/pf) -> Coarse DualRes-EnVar NetCDF-4
# ============================================================================
ECMWF_ENS_PL_VARS: tuple[str, ...] = ("t", "q", "u", "v", "gh")
ECMWF_ENS_SFC_VARS: tuple[str, ...] = ("sp", "2t", "2d", "10u", "10v")
