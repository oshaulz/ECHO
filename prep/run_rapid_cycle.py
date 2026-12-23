#!/usr/bin/env python3
"""ECHO Hourly Self-Cycling + 60-Min (4 x 15 min) HRRR-Style Hand-Holding Orchestrator.

Workflow:
  1. Cold-start ONCE from synoptic 00/12Z GDPS or fresh 6-hourly 00/06/12/18Z RDPS/GFS.
  2. Self-cycle ECHO hourly (T_start -> ... -> T-60) with live obs (3D-Var / 4D-LETKF) + LBCs.
  3. Run HRRR-style 4 x 15 min hand-holding spin-up (T-60 -> T-45 -> T-30 -> T-15 -> T-0)
     with Dual-Phase --lh-iau-radar + --mrms-goes + optional --gridded-da + --obs-4d.
  4. Launch a 100% free-running forecast at T-0 (NO --lh-iau-radar) for --forecast-hours.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import PRESETS


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tag_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y%m%d_%H%MZ")


def _resolve_stage_gridded_da(
    valid_dt: datetime,
    is_final_t0: bool,
    gridded_da: str | Path | None,
    gridded_da_dir: str | Path | None,
) -> str | None:
    if is_final_t0 and gridded_da is not None:
        return str(Path(gridded_da))
    if gridded_da_dir is not None:
        d = Path(gridded_da_dir)
        for pat in (
            f"*{valid_dt.strftime('%Y%m%d_%H%M')}*.nc",
            f"*{valid_dt.strftime('%Y%m%d%H%M')}*.nc",
        ):
            matches = sorted(d.glob(pat))
            if matches:
                return str(matches[0])
    return None


def shift_obs_csv_for_4d_leg(
    src_csv: str | Path,
    dst_csv: str | Path,
    leg_duration_s: float,
) -> int:
    """Shift an end-of-leg echo_obs.csv (time_s relative to leg end) into leg-start [0, leg_duration_s].

    Keeps only observations whose shifted time falls inside (0.0, leg_duration_s] so each obs
    is recorded along the leg and assimilated exactly once at leg end (zero double-counting).
    Returns the number of written rows.
    """
    written = 0
    with open(src_csv, "r", newline="", encoding="utf-8") as fin, \
         open(dst_csv, "w", newline="", encoding="utf-8") as fout:
        reader = csv.DictReader(fin)
        if not reader.fieldnames:
            return 0
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            try:
                t_rel_end = float(row.get("time_s", "0.0"))
            except (TypeError, ValueError):
                continue
            t_from_start = float(leg_duration_s) + t_rel_end
            if 0.0 < t_from_start <= float(leg_duration_s) + 1.0e-6:
                row["time_s"] = f"{min(float(leg_duration_s), t_from_start):.2f}"
                writer.writerow(row)
                written += 1
    return written


def build_rapid_cycle_plan(
    *,
    target_cycle: datetime,
    domain: str = "southern_plains_2km",
    config_file: str = "configs/southern_plains_2km.toml",
    echo_bin: str = "build/cuda-release/echo",
    work_dir: str | Path = "./runs/rapid_cycle",
    driver: str = "gdps",
    spinup_hours: int = 3,
    handhold_minutes: int = 60,
    handhold_step_min: int = 15,
    forecast_hours: int = 6,
    out_interval_s: int = 900,
    n_ens: int = 16,
    members_mode: str = "all",
    compress: str = "deflate",
    gridded_da: str | Path | None = None,
    gridded_da_dir: str | Path | None = None,
    highres_geo: bool = True,
    compact_lbc: bool = False,
    det_3dvar: bool = True,
    use_obs_4d: bool = False,
    warm_restart_in: str | Path | None = None,
    allow_obs_fallback: bool = True,
    health_json: str | Path | None = None,
    cmra_prior_handoff_dir: str | Path | None = None,
    ls_blend_alpha: float | None = None,
    caldas_soil_da: bool = False,
    lh_iau_radar_end: bool = False,
    surface_v5: bool = False,
    cmra_sup1_blend: bool = False,
    enable_spp: bool = False,
    hybrid_envar: float | None = None,
    varbc_file: str | Path | None = None,
    spec_nudge_tau: float | None = None,
    fetch_gps_ipw: bool = False,
    fetch_mesonets: bool = False,
    fetch_goes_abi: bool = False,
) -> dict[str, Any]:
    """Construct the complete hourly self-cycling + 4 x 15 min hand-holding + free-forecast DAG."""
    if domain not in PRESETS:
        raise ValueError(f"Unknown domain preset {domain!r}")
    sel_driver = driver.strip().lower()
    if sel_driver not in ("gdps", "geps", "rdps", "gfs"):
        raise ValueError(f"Explicit synoptic driver required (gdps | geps | rdps | gfs), got {driver!r}")
    if spinup_hours < 1:
        raise ValueError("spinup_hours must be >= 1")
    if handhold_minutes < 0 or (handhold_minutes > 0 and handhold_minutes % handhold_step_min != 0):
        raise ValueError("handhold_minutes must be a non-negative multiple of handhold_step_min")

    t0 = target_cycle.astimezone(timezone.utc)
    t_handhold_start = t0 - timedelta(minutes=handhold_minutes)
    t_start = t0 - timedelta(hours=spinup_hours)
    if t_start > t_handhold_start:
        raise ValueError("spinup_hours window must be >= handhold_minutes")

    cadence_h = 6 if sel_driver in ("rdps", "gfs") else 12
    sel_off_h = int(t_start.hour % cadence_h)
    sel_parent = (t_start - timedelta(hours=sel_off_h)).replace(minute=0, second=0, microsecond=0)
    sel_reason = f"single explicit driver={sel_driver} (parent {sel_parent.strftime('%HZ')} +{sel_off_h}h)"

    root = Path(work_dir)
    cases_root = root / "cases"
    restarts_root = root / "restarts"
    py_exe = sys.executable or "python3"
    prep_script = str(Path(__file__).resolve().parent / "echo_prep.py")

    stages: list[dict[str, Any]] = []
    prev_restart: str | None = str(warm_restart_in) if warm_restart_in is not None else None
    prev_assimilated_end_via_4d = False
    enable_4d_legs = bool(use_obs_4d and n_ens >= 2)
    resolved_varbc_file: str | None = None
    if varbc_file is not None:
        vf_str = str(varbc_file).strip()
        if vf_str.lower() == "auto":
            resolved_varbc_file = str(restarts_root / "varbc_state.json")
        elif vf_str:
            resolved_varbc_file = vf_str

    def _add_stage(
        phase: str,
        name: str,
        valid_dt: datetime,
        duration_min: int,
        *,
        is_free_forecast: bool,
        use_lh_iau: bool,
        stage_hours_lbc: int,
        raw_gda: str | None,
    ) -> None:
        nonlocal prev_restart, prev_assimilated_end_via_4d
        tag = _tag_utc(valid_dt)
        case_dir = cases_root / f"case_{tag}"
        out_nc = str(root / "echo_forecast.nc") if is_free_forecast else str(restarts_root / f"{name}_{tag}.nc")
        next_dt = valid_dt + timedelta(minutes=duration_min)
        next_case_dir = cases_root / f"case_{_tag_utc(next_dt)}"
        restart_out = None if is_free_forecast else str(restarts_root / f"restart_{_tag_utc(next_dt)}.nc")

        prep_cmd = [
            py_exe, prep_script,
            "--domain", domain,
            "--driver", sel_driver,
            "--cycle", _iso_utc(valid_dt),
            "--hours", str(max(1, stage_hours_lbc)),
            "--fetch-obs",
            "--fetch-radar",
            "--out-dir", str(case_dir),
        ]
        if highres_geo:
            prep_cmd.append("--highres-geo")
        if compact_lbc:
            prep_cmd.append("--compact-lbc")
        if fetch_gps_ipw:
            prep_cmd.append("--fetch-gps-ipw")
        if fetch_mesonets:
            prep_cmd.append("--fetch-mesonets")
        if fetch_goes_abi:
            prep_cmd.append("--fetch-goes-abi")
        if raw_gda is not None:
            prep_cmd.extend(["--gridded-da", raw_gda])

        # Strict non-double-counting DA schedule:
        #   - If previous leg already assimilated valid_dt obs via --obs-4d, omit --obs at t=0 here!
        #   - Never pass the same file to both --obs and --obs-4d on any stage.
        use_t0_obs = not prev_assimilated_end_via_4d
        obs_4d_file: str | None = None
        obs_4d_src_csv: str | None = None
        if enable_4d_legs and not is_free_forecast:
            obs_4d_src_csv = str(next_case_dir / "echo_obs.csv")
            obs_4d_file = str(case_dir / f"echo_obs_4d_to_{_tag_utc(next_dt)}.csv")

        echo_cmd = [
            str(echo_bin), "run",
            "--config", str(config_file),
            "--init", str(case_dir / "echo_init.nc"),
            "--lbc", str(case_dir / "echo_lbc.nc"),
            "--mrms-goes", str(case_dir / "mrms_goes.nc"),
            "--n-ens", str(n_ens),
            "--out-interval", str(out_interval_s if is_free_forecast else max(900, duration_min * 60)),
            "--compress", compress,
            "--out", out_nc,
        ]
        if use_t0_obs:
            echo_cmd.extend(["--obs", str(case_dir / "echo_obs.csv")])
        if obs_4d_file is not None:
            echo_cmd.extend(["--obs-4d", obs_4d_file])
        if is_free_forecast:
            echo_cmd.extend(["--hours", str(forecast_hours), "--members-mode", members_mode])
        else:
            echo_cmd.extend(["--minutes", str(duration_min), "--members-mode", "none"])
        if prev_restart is not None:
            echo_cmd.extend(["--restart-in", prev_restart])
        if restart_out is not None:
            echo_cmd.extend(["--restart-out", restart_out])
        if n_ens == 1 and det_3dvar:
            echo_cmd.append("--det-3dvar")
        if prev_restart is not None and ls_blend_alpha is not None and float(ls_blend_alpha) > 0.0:
            echo_cmd.extend(["--ls-blend-alpha", f"{float(ls_blend_alpha):g}"])
        if caldas_soil_da:
            echo_cmd.append("--caldas-soil-da")
        if surface_v5:
            echo_cmd.append("--surface-v5")
        if enable_spp and n_ens >= 2:
            echo_cmd.append("--enable-spp")
        if hybrid_envar is not None and float(hybrid_envar) > 0.0:
            echo_cmd.extend(["--hybrid-envar", f"{float(hybrid_envar):g}"])
        if resolved_varbc_file is not None:
            echo_cmd.extend(["--varbc-file", resolved_varbc_file])
        if spec_nudge_tau is not None and float(spec_nudge_tau) > 0.0:
            echo_cmd.extend(["--spec-nudge-tau", f"{float(spec_nudge_tau):g}"])
        lh_iau_end_nc: str | None = None
        if use_lh_iau and not is_free_forecast:
            echo_cmd.extend([
                "--lh-iau-radar", str(case_dir / "mrms_goes.nc"),
                "--lh-iau-minutes", str(min(60, duration_min)),
            ])
            if lh_iau_radar_end:
                lh_iau_end_nc = str(next_case_dir / "mrms_goes.nc")
                echo_cmd.extend(["--lh-iau-radar-end", lh_iau_end_nc])
        if raw_gda is not None:
            echo_cmd.extend(["--gridded-da", str(case_dir / "fused_radar.nc")])
            if cmra_sup1_blend:
                echo_cmd.append("--cmra-sup1-blend")

        stages.append({
            "index": len(stages),
            "phase": phase,
            "name": name,
            "valid_utc": _iso_utc(valid_dt),
            "end_utc": _iso_utc(next_dt),
            "duration_min": duration_min,
            "cold_start": prev_restart is None,
            "is_free_forecast": is_free_forecast,
            "lh_iau_enabled": bool(use_lh_iau and not is_free_forecast),
            "lh_iau_radar_end_nc": lh_iau_end_nc,
            "case_dir": str(case_dir),
            "obs_t0_csv": str(case_dir / "echo_obs.csv") if use_t0_obs else None,
            "obs_4d_csv": obs_4d_file,
            "obs_4d_src_csv": obs_4d_src_csv,
            "restart_in": prev_restart,
            "restart_out": restart_out,
            "out_nc": out_nc,
            "prep_cmd": prep_cmd,
            "echo_cmd": echo_cmd,
        })
        prev_restart = restart_out
        prev_assimilated_end_via_4d = (obs_4d_file is not None)

    # Phase 1: Cold start + hourly self-cycling (T_start -> T_handhold_start)
    cur = t_start
    hr_idx = 0
    while cur < t_handhold_start:
        rem_min = int(round((t_handhold_start - cur).total_seconds() / 60.0))
        step_min = min(60, rem_min)
        _add_stage(
            "hourly_cycle",
            "cold_start" if hr_idx == 0 else f"hourly_{hr_idx:02d}",
            cur,
            step_min,
            is_free_forecast=False,
            use_lh_iau=False,
            stage_hours_lbc=max(1, (step_min + 59) // 60),
            raw_gda=None,
        )
        cur += timedelta(minutes=step_min)
        hr_idx += 1

    # Phase 2: HRRR-style 60-min (4 x 15 min) hand-holding spin-up (T-60 -> T-0)
    hh_idx = 1
    while cur < t0:
        raw_gda = _resolve_stage_gridded_da(cur, False, gridded_da, gridded_da_dir)
        _add_stage(
            "handhold_15m",
            f"handhold_{hh_idx:02d}",
            cur,
            handhold_step_min,
            is_free_forecast=False,
            use_lh_iau=True,
            stage_hours_lbc=1,
            raw_gda=raw_gda,
        )
        cur += timedelta(minutes=handhold_step_min)
        hh_idx += 1

    # Phase 3: Clean free forecast at T-0 (strictly NO --lh-iau-radar)
    raw_gda_t0 = _resolve_stage_gridded_da(t0, True, gridded_da, gridded_da_dir)
    _add_stage(
        "free_forecast",
        "forecast_t0",
        t0,
        forecast_hours * 60,
        is_free_forecast=True,
        use_lh_iau=False,
        stage_hours_lbc=forecast_hours,
        raw_gda=raw_gda_t0,
    )

    return {
        "meta": {
            "domain": domain,
            "config_file": config_file,
            "target_cycle_utc": _iso_utc(t0),
            "spinup_start_utc": _iso_utc(t_start),
            "handhold_start_utc": _iso_utc(t_handhold_start),
            "spinup_hours": spinup_hours,
            "handhold_minutes": handhold_minutes,
            "handhold_step_min": handhold_step_min,
            "forecast_hours": forecast_hours,
            "n_ens": n_ens,
            "driver": sel_driver,
            "driver_parent_utc": _iso_utc(sel_parent),
            "driver_lead_offset_h": sel_off_h,
            "driver_reason": sel_reason,
            "work_dir": str(root),
            "raw_grib_cache": str(root / "raw_grib_cache"),
            "warm_start_chain": warm_restart_in is not None,
            "allow_obs_fallback": bool(allow_obs_fallback),
            "health_json": str(health_json) if health_json is not None else str(root / "cycle_health.json"),
            "cmra_prior_handoff_dir": str(cmra_prior_handoff_dir) if cmra_prior_handoff_dir is not None else None,
        },
        "stages": stages,
    }


OBS_CSV_HEADER = [
    "station_id", "lat", "lon", "z_m", "type", "value", "error_std",
    "land_mask", "holdout", "time_s", "quality", "aux_param",
]


def build_boost_manifest(
    *,
    target_cycle: datetime,
    work_dir: str | Path = "./runs/rapid_cycle",
    boost_hours: float = 3.0,
    boost_interval_min: int = 30,
    final_hour_interval_min: int = 15,
    final_hour_minutes: int = 60,
    domain: str = "southern_plains_2km",
    driver: str = "gdps",
    use_fgat: bool = True,
    lh_iau_radar_end: bool = True,
    gridded_da: str | Path | None = None,
    gridded_da_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate JSON manifest for ECHO's in-process causal Pre-Forecast Boost Period (t0-boost_hours -> t0).

    Matches src/main.cpp --boost-manifest schema:
      {"legs": [{"duration_min": 30, "obs_csv": "...", "mrms_goes": "...", "fused_radar": "...",
                 "lh_iau_radar": "...", "lh_iau_radar_end": "...", "lh_iau_minutes": 15, "use_fgat": true}]}
    Supports coarser early legs (default 30 min) transitioning to higher-frequency final-hour
    storm-scale legs (default 15 min) with FGAT obs_csv (time_s in [0, duration_min*60]) and MRMS+GOES.
    """
    total_min = int(round(float(boost_hours) * 60.0))
    if total_min <= 0:
        raise ValueError("boost_hours must be > 0")
    early_step = int(boost_interval_min)
    final_step = int(final_hour_interval_min)
    if early_step < 5 or final_step < 5:
        raise ValueError("boost_interval_min and final_hour_interval_min must be >= 5")

    t0 = target_cycle.astimezone(timezone.utc)
    t_start = t0 - timedelta(minutes=total_min)
    eff_final_min = min(total_min, max(0, int(final_hour_minutes)))
    if early_step <= final_step:
        eff_final_min = 0
    t_final_start = t0 - timedelta(minutes=eff_final_min)

    root = Path(work_dir)
    cases_root = root / "cases"
    legs: list[dict[str, Any]] = []

    def _append_leg(cur_dt: datetime, step_min: int, phase: str) -> None:
        nxt_dt = cur_dt + timedelta(minutes=step_min)
        cur_tag = _tag_utc(cur_dt)
        nxt_tag = _tag_utc(nxt_dt)
        cur_case = cases_root / f"case_{cur_tag}"
        nxt_case = cases_root / f"case_{nxt_tag}"
        is_final_t0 = (nxt_dt >= t0)
        raw_gda = _resolve_stage_gridded_da(nxt_dt, is_final_t0, gridded_da, gridded_da_dir)
        fused_nc = str(nxt_case / "fused_radar.nc") if raw_gda is not None else ""
        obs_csv = (
            str(cur_case / f"echo_obs_fgat_to_{nxt_tag}.csv")
            if use_fgat
            else str(nxt_case / "echo_obs.csv")
        )
        legs.append({
            "index": len(legs),
            "phase": phase,
            "start_utc": _iso_utc(cur_dt),
            "end_utc": _iso_utc(nxt_dt),
            "duration_min": int(step_min),
            "obs_csv": obs_csv,
            "obs_src_csv": str(nxt_case / "echo_obs.csv"),
            "mrms_goes": str(nxt_case / "mrms_goes.nc"),
            "fused_radar": fused_nc,
            "lh_iau_radar": str(cur_case / "mrms_goes.nc"),
            "lh_iau_radar_end": str(nxt_case / "mrms_goes.nc") if lh_iau_radar_end else "",
            "lh_iau_minutes": int(min(step_min, 15)),
            "use_fgat": bool(use_fgat),
        })

    cur = t_start
    while cur < t_final_start:
        rem = int(round((t_final_start - cur).total_seconds() / 60.0))
        step = min(early_step, rem)
        _append_leg(cur, step, "early_boost")
        cur += timedelta(minutes=step)

    while cur < t0:
        rem = int(round((t0 - cur).total_seconds() / 60.0))
        step = min(final_step, rem)
        _append_leg(cur, step, "final_hour_boost")
        cur += timedelta(minutes=step)

    return {
        "schema_version": "echo.boost_manifest.v1",
        "domain": domain,
        "driver": driver.strip().lower(),
        "target_cycle_utc": _iso_utc(t0),
        "boost_start_utc": _iso_utc(t_start),
        "boost_hours": float(boost_hours),
        "boost_interval_min": early_step,
        "final_hour_interval_min": final_step,
        "init_case_dir": str(cases_root / f"case_{_tag_utc(t_start)}"),
        "legs": legs,
    }


def _count_csv_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    try:
        with open(path, "r", encoding="utf-8") as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return 0


def resolve_obs_with_fallback(
    obs_csv: str | Path,
    *,
    prior_obs_csv: str | Path | None = None,
    max_fallback_shift_s: float = -3600.0,
) -> dict[str, Any]:
    """Ensure a valid echo_obs.csv always exists for 24/7 unattended cycling (graceful obs fallback).

    1. If obs_csv exists with >= 1 observation row -> status='live'.
    2. Else if prior_obs_csv exists with >= 1 row -> copies prior obs with shifted time_s -> status='prior_fallback'.
    3. Else writes a valid header-only echo_obs.csv so ECHO cycles cleanly on LBCs+radar -> status='empty_fallback'.
    """
    dst = Path(obs_csv)
    dst.parent.mkdir(parents=True, exist_ok=True)
    n_live = _count_csv_rows(dst)
    if n_live > 0:
        return {"status": "live", "obs_count": n_live, "fallback_used": False, "path": str(dst)}

    if prior_obs_csv is not None:
        src = Path(prior_obs_csv)
        if _count_csv_rows(src) > 0:
            copied = 0
            with open(src, "r", newline="", encoding="utf-8") as fin, \
                 open(dst, "w", newline="", encoding="utf-8") as fout:
                reader = csv.DictReader(fin)
                fieldnames = list(reader.fieldnames or OBS_CSV_HEADER)
                writer = csv.DictWriter(fout, fieldnames=fieldnames)
                writer.writeheader()
                for row in reader:
                    try:
                        t_prev = float(row.get("time_s", "0.0"))
                    except (TypeError, ValueError):
                        t_prev = 0.0
                    row["time_s"] = f"{t_prev + float(max_fallback_shift_s):.2f}"
                    writer.writerow(row)
                    copied += 1
            if copied > 0:
                return {"status": "prior_fallback", "obs_count": copied, "fallback_used": True, "path": str(dst)}

    with open(dst, "w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        writer.writerow(OBS_CSV_HEADER)
    return {"status": "empty_fallback", "obs_count": 0, "fallback_used": True, "path": str(dst)}


def write_cycle_health_json(
    health_path: str | Path,
    *,
    cycle_utc: str,
    domain: str,
    stages_completed: list[dict[str, Any]],
    total_stages: int,
    fallbacks: list[str],
    status: str = "ok",
    last_restart_out: str | None = None,
    wall_time_s: float = 0.0,
) -> Path:
    """Write structured 24/7 operational cycle health JSON for monitoring & alerting."""
    hp = Path(health_path)
    hp.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "echo.cycle_health.v1",
        "updated_utc": _iso_utc(datetime.now(timezone.utc)),
        "cycle_utc": cycle_utc,
        "domain": domain,
        "status": status,
        "stages_completed": len(stages_completed),
        "total_stages": int(total_stages),
        "fallbacks_triggered": list(fallbacks),
        "last_restart_out": last_restart_out,
        "wall_time_s": round(float(wall_time_s), 3),
        "stages": stages_completed,
    }
    tmp = hp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(hp)
    return hp


def build_continuous_cycle_plan(
    *,
    start_cycle: datetime,
    n_cycles: int = 24,
    cycle_interval_min: int = 60,
    domain: str = "southern_plains_2km",
    config_file: str = "configs/southern_plains_2km.toml",
    echo_bin: str = "build/cuda-release/echo",
    work_dir: str | Path = "./runs/continuous_24x7",
    driver: str = "gdps",
    n_ens: int = 1,
    warm_restart_in: str | Path | None = None,
    gridded_da_dir: str | Path | None = None,
    cmra_prior_handoff_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build a continuous 24/7 warm self-cycling DAG chaining restarts across n_cycles legs."""
    if n_cycles < 1:
        raise ValueError("n_cycles must be >= 1")
    if cycle_interval_min < 5:
        raise ValueError("cycle_interval_min must be >= 5")
    t_cur = start_cycle.astimezone(timezone.utc)
    root = Path(work_dir)
    restarts_root = root / "restarts"
    cases_root = root / "cases"
    py_exe = sys.executable or "python3"
    prep_script = str(Path(__file__).resolve().parent / "echo_prep.py")
    prior_dir = Path(cmra_prior_handoff_dir) if cmra_prior_handoff_dir else None

    stages: list[dict[str, Any]] = []
    prev_restart: str | None = str(warm_restart_in) if warm_restart_in is not None else None
    for idx in range(n_cycles):
        nxt = t_cur + timedelta(minutes=cycle_interval_min)
        tag = _tag_utc(t_cur)
        cdir = cases_root / f"case_{tag}"
        out_nc = str(restarts_root / f"cycle_{idx:03d}_{tag}.nc")
        restart_out = str(restarts_root / f"restart_{_tag_utc(nxt)}.nc")
        raw_gda = _resolve_stage_gridded_da(t_cur, False, None, gridded_da_dir)
        prep_cmd = [
            py_exe, prep_script,
            "--domain", domain, "--driver", driver,
            "--cycle", _iso_utc(t_cur),
            "--hours", str(max(1, (cycle_interval_min + 59) // 60)),
            "--fetch-obs", "--fetch-radar",
            "--out-dir", str(cdir),
        ]
        if raw_gda is not None:
            prep_cmd.extend(["--gridded-da", raw_gda])
        echo_cmd = [
            str(echo_bin), "run",
            "--config", str(config_file),
            "--init", str(cdir / "echo_init.nc"),
            "--lbc", str(cdir / "echo_lbc.nc"),
            "--obs", str(cdir / "echo_obs.csv"),
            "--mrms-goes", str(cdir / "mrms_goes.nc"),
            "--n-ens", str(n_ens),
            "--minutes", str(cycle_interval_min),
            "--out", out_nc,
            "--restart-out", restart_out,
        ]
        if prev_restart is not None:
            echo_cmd.extend(["--restart-in", prev_restart])
        if n_ens == 1:
            echo_cmd.append("--det-3dvar")
        if raw_gda is not None:
            echo_cmd.extend(["--gridded-da", str(cdir / "fused_radar.nc")])
        prior_out = str(prior_dir / f"echo_prior_{_tag_utc(nxt)}.nc") if prior_dir else None

        stages.append({
            "index": idx,
            "phase": "continuous_warm" if prev_restart is not None else "continuous_cold",
            "name": f"cycle_{idx:03d}",
            "valid_utc": _iso_utc(t_cur),
            "end_utc": _iso_utc(nxt),
            "duration_min": int(cycle_interval_min),
            "cold_start": prev_restart is None,
            "is_free_forecast": False,
            "lh_iau_enabled": False,
            "case_dir": str(cdir),
            "obs_t0_csv": str(cdir / "echo_obs.csv"),
            "obs_4d_csv": None,
            "obs_4d_src_csv": None,
            "restart_in": prev_restart,
            "restart_out": restart_out,
            "cmra_prior_out": prior_out,
            "out_nc": out_nc,
            "prep_cmd": prep_cmd,
            "echo_cmd": echo_cmd,
        })
        prev_restart = restart_out
        t_cur = nxt

    return {
        "meta": {
            "mode": "continuous_24x7",
            "domain": domain,
            "config_file": config_file,
            "target_cycle_utc": _iso_utc(start_cycle.astimezone(timezone.utc)),
            "spinup_start_utc": _iso_utc(start_cycle.astimezone(timezone.utc)),
            "handhold_start_utc": _iso_utc(start_cycle.astimezone(timezone.utc)),
            "forecast_hours": 0,
            "n_ens": int(n_ens),
            "driver": driver,
            "driver_reason": f"continuous 24/7 warm cycling ({n_cycles} x {cycle_interval_min} min)",
            "work_dir": str(root),
            "raw_grib_cache": str(root / "raw_grib_cache"),
            "allow_obs_fallback": True,
            "health_json": str(root / "cycle_health.json"),
            "cmra_prior_handoff_dir": str(prior_dir) if prior_dir else None,
        },
        "stages": stages,
    }


def execute_rapid_cycle_plan(plan: dict[str, Any], *, dry_run: bool = False) -> int:
    """Execute (or print under --dry-run) all stages of a rapid-cycle plan."""
    meta = plan["meta"]
    print("======================================================================")
    print("  ECHO Hourly Self-Cycling + 60-Min HRRR-Style Hand-Holding Plan")
    print("======================================================================")
    print(f"  Domain / Ens   : {meta['domain']} (n_ens={meta['n_ens']})")
    print(f"  Driver         : {meta['driver'].upper()} — {meta['driver_reason']}")
    print(f"  Window         : {meta['spinup_start_utc']} -> {meta['handhold_start_utc']} -> {meta['target_cycle_utc']} (+{meta['forecast_hours']}h)")
    print(f"  Stages         : {len(plan['stages'])} total | mode={'DRY-RUN' if dry_run else 'EXECUTE'}")
    print("======================================================================")

    raw_cache = Path(meta["raw_grib_cache"])
    health_json_path = Path(meta.get("health_json") or (Path(meta["work_dir"]) / "cycle_health.json"))
    allow_obs_fb = bool(meta.get("allow_obs_fallback", True))
    if not dry_run:
        raw_cache.mkdir(parents=True, exist_ok=True)
        (Path(meta["work_dir"]) / "restarts").mkdir(parents=True, exist_ok=True)

    t_wall0 = time.monotonic()
    completed_stages: list[dict[str, Any]] = []
    fallbacks: list[str] = []
    prev_obs_csv: Path | None = None
    last_restart: str | None = None

    for st in plan["stages"]:
        flags = []
        if st["cold_start"]:
            flags.append("COLD")
        else:
            flags.append("WARM")
        if st["lh_iau_enabled"]:
            flags.append("LH-IAU")
        if st["is_free_forecast"]:
            flags.append("FREE-FCST")
        print(
            f"\n[Stage {st['index']:02d} | {st['phase']:<13s} | {','.join(flags)}] "
            f"{st['valid_utc']} -> {st['end_utc']} ({st['duration_min']} min)",
            flush=True,
        )
        print("  PREP:", " ".join(st["prep_cmd"]), flush=True)
        print("  ECHO:", " ".join(st["echo_cmd"]), flush=True)
        if dry_run:
            continue

        cdir = Path(st["case_dir"])
        cdir.mkdir(parents=True, exist_ok=True)
        grib_link = cdir / "raw_grib"
        if not grib_link.exists():
            grib_link.symlink_to(raw_cache.resolve())
        if not (cdir / "echo_init.nc").exists():
            subprocess.run(st["prep_cmd"], check=True)
        # Graceful obs-feed fallback so 24/7 cycling never crashes on transient obs outages
        obs_info = {"status": "skipped", "obs_count": 0, "fallback_used": False}
        if st.get("obs_t0_csv") and allow_obs_fb:
            obs_info = resolve_obs_with_fallback(st["obs_t0_csv"], prior_obs_csv=prev_obs_csv)
            if obs_info["fallback_used"]:
                fallbacks.append(f"{st['name']}:{obs_info['status']}")
            elif obs_info["obs_count"] > 0:
                prev_obs_csv = Path(st["obs_t0_csv"])
        # In 4D-LETKF leg mode or moving-storm --lh-iau-radar-end mode, prepare next-stage case first
        needs_next_case = bool(st.get("obs_4d_csv") and st.get("obs_4d_src_csv")) or bool(st.get("lh_iau_radar_end_nc"))
        if needs_next_case:
            nxt_idx = st["index"] + 1
            if nxt_idx < len(plan["stages"]):
                nxt_st = plan["stages"][nxt_idx]
                ncdir = Path(nxt_st["case_dir"])
                ncdir.mkdir(parents=True, exist_ok=True)
                ngrib = ncdir / "raw_grib"
                if not ngrib.exists():
                    ngrib.symlink_to(raw_cache.resolve())
                missing_obs4d = bool(st.get("obs_4d_src_csv")) and not Path(st["obs_4d_src_csv"]).exists()
                missing_radar_end = bool(st.get("lh_iau_radar_end_nc")) and not Path(st["lh_iau_radar_end_nc"]).exists()
                if missing_obs4d or missing_radar_end:
                    subprocess.run(nxt_st["prep_cmd"], check=True)
            if st.get("obs_4d_csv") and st.get("obs_4d_src_csv") and Path(st["obs_4d_src_csv"]).exists():
                shift_obs_csv_for_4d_leg(st["obs_4d_src_csv"], st["obs_4d_csv"], float(st["duration_min"]) * 60.0)
        subprocess.run(st["echo_cmd"], check=True)
        last_restart = st.get("restart_out") or last_restart
        completed_stages.append({
            "index": st["index"],
            "name": st["name"],
            "valid_utc": st["valid_utc"],
            "obs_status": obs_info["status"],
            "obs_count": obs_info["obs_count"],
            "restart_out": st.get("restart_out"),
        })
        write_cycle_health_json(
            health_json_path,
            cycle_utc=meta["target_cycle_utc"],
            domain=meta["domain"],
            stages_completed=completed_stages,
            total_stages=len(plan["stages"]),
            fallbacks=fallbacks,
            status="degraded" if fallbacks else "ok",
            last_restart_out=last_restart,
            wall_time_s=time.monotonic() - t_wall0,
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ECHO hourly self-cycling + 4x15-min hand-holding orchestrator")
    ap.add_argument("--domain", choices=sorted(PRESETS.keys()), default="southern_plains_2km")
    ap.add_argument("--config", default="configs/southern_plains_2km.toml")
    ap.add_argument("--echo-bin", default="build/cuda-release/echo")
    ap.add_argument("--target-cycle", required=True, help="Free-forecast launch UTC ISO timestamp (T-0), e.g. 2026-12-05T21:00:00Z")
    ap.add_argument("--spinup-hours", type=int, default=3, help="Total pre-forecast cycling window [h] (default: 3)")
    ap.add_argument("--handhold-minutes", type=int, default=60, help="Pre-forecast 15-min hand-holding window [min] (default: 60)")
    ap.add_argument("--handhold-step-min", type=int, default=15, help="Hand-holding cycle step [min] (default: 15)")
    ap.add_argument("--forecast-hours", type=int, default=6, help="Free-forecast horizon [h] (default: 6)")
    ap.add_argument("--out-interval", type=int, default=900, help="Free-forecast output cadence [s] (default: 900)")
    ap.add_argument("--n-ens", type=int, default=16, help="Ensemble size (1 = deterministic --det-3dvar; >=2 = ensemble)")
    ap.add_argument("--driver", choices=["gdps", "geps", "rdps", "gfs"], default="gdps", help="Single explicit synoptic driver across all stages (default: gdps; no model-hopping)")
    ap.add_argument("--members-mode", choices=["all", "radar", "none"], default="all")
    ap.add_argument("--compress", choices=["deflate", "zstd", "none"], default="deflate")
    ap.add_argument("--gridded-da", default=None, help="Optional raw 4D multi-radar NetCDF-4 for T-0 Gridded DA")
    ap.add_argument("--gridded-da-dir", default=None, help="Optional directory of timestamped 4D multi-radar files for hand-holding legs")
    ap.add_argument("--compact-lbc", action="store_true", help="Pass --compact-lbc to echo_prep.py")
    ap.add_argument("--no-highres-geo", action="store_true", help="Disable --highres-geo in echo_prep.py")
    ap.add_argument("--use-obs-4d", action="store_true", help="Use non-overlapping async --obs-4d across warm ensemble legs")
    ap.add_argument("--ls-blend-alpha", type=float, default=None, help="Scale-selective 2D DCT-II parent large-scale blend alpha in [0, 1] on warm legs")
    ap.add_argument("--caldas-soil-da", action="store_true", help="Pass --caldas-soil-da to echo run")
    ap.add_argument("--lh-iau-radar-end", action="store_true", help="Pass next-stage mrms_goes.nc as --lh-iau-radar-end on hand-holding legs")
    ap.add_argument("--surface-v5", action="store_true", help="Pass --surface-v5 to echo run")
    ap.add_argument("--cmra-sup1-blend", action="store_true", help="Pass --cmra-sup1-blend to echo run on Gridded DA stages")
    ap.add_argument("--enable-spp", action="store_true", help="Pass --enable-spp to echo run when n_ens >= 2")
    ap.add_argument("--hybrid-envar", type=float, default=None, help="Hybrid 3D/4D-EnVar ensemble covariance weight beta in [0, 1]")
    ap.add_argument("--varbc-file", default=None, help="Persistent GOES ABI VarBC JSON file path (or 'auto' for work_dir/restarts/varbc_state.json)")
    ap.add_argument("--spec-nudge-tau", type=float, default=None, help="Spectral nudging relaxation timescale [s]")
    ap.add_argument("--fetch-gps-ipw", action="store_true", help="Pass --fetch-gps-ipw to echo_prep.py")
    ap.add_argument("--fetch-mesonets", action="store_true", help="Pass --fetch-mesonets to echo_prep.py")
    ap.add_argument("--fetch-goes-abi", action="store_true", help="Pass --fetch-goes-abi to echo_prep.py")
    ap.add_argument("--work-dir", default="./runs/rapid_cycle")
    ap.add_argument("--plan-json", default=None, help="Optional path to write the generated cycle DAG JSON")
    ap.add_argument("--boost-manifest", default=None, help="Write in-process causal Pre-Forecast Boost Period JSON manifest to this path")
    ap.add_argument("--boost-hours", type=float, default=3.0, help="Pre-forecast boost window duration [h] (default: 3.0)")
    ap.add_argument("--boost-interval-min", type=int, default=30, help="Early boost leg interval [min] before final hour (default: 30; final hour uses --handhold-step-min)")
    ap.add_argument("--dry-run", action="store_true", help="Build & print full cycle DAG without executing binaries")
    args = ap.parse_args()

    t0 = datetime.fromisoformat(args.target_cycle.replace("Z", "+00:00")).astimezone(timezone.utc)
    if args.boost_manifest:
        manifest = build_boost_manifest(
            target_cycle=t0,
            work_dir=args.work_dir,
            boost_hours=args.boost_hours,
            boost_interval_min=args.boost_interval_min,
            final_hour_interval_min=args.handhold_step_min,
            final_hour_minutes=args.handhold_minutes,
            domain=args.domain,
            driver=args.driver,
            use_fgat=True,
            lh_iau_radar_end=True,
            gridded_da=args.gridded_da,
            gridded_da_dir=args.gridded_da_dir,
        )
        bm_p = Path(args.boost_manifest)
        bm_p.parent.mkdir(parents=True, exist_ok=True)
        bm_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(
            f"[run_rapid_cycle] Wrote causal boost manifest -> {bm_p} "
            f"({len(manifest['legs'])} legs, {manifest['boost_start_utc']} -> {manifest['target_cycle_utc']})",
            flush=True,
        )
        if not args.plan_json:
            return 0
    plan = build_rapid_cycle_plan(
        target_cycle=t0,
        domain=args.domain,
        config_file=args.config,
        echo_bin=args.echo_bin,
        work_dir=args.work_dir,
        driver=args.driver,
        spinup_hours=args.spinup_hours,
        handhold_minutes=args.handhold_minutes,
        handhold_step_min=args.handhold_step_min,
        forecast_hours=args.forecast_hours,
        out_interval_s=args.out_interval,
        n_ens=args.n_ens,
        members_mode=args.members_mode,
        compress=args.compress,
        gridded_da=args.gridded_da,
        gridded_da_dir=args.gridded_da_dir,
        highres_geo=not args.no_highres_geo,
        compact_lbc=args.compact_lbc,
        use_obs_4d=args.use_obs_4d,
        ls_blend_alpha=args.ls_blend_alpha,
        caldas_soil_da=args.caldas_soil_da,
        lh_iau_radar_end=args.lh_iau_radar_end,
        surface_v5=args.surface_v5,
        cmra_sup1_blend=args.cmra_sup1_blend,
        enable_spp=args.enable_spp,
        hybrid_envar=args.hybrid_envar,
        varbc_file=args.varbc_file,
        spec_nudge_tau=args.spec_nudge_tau,
        fetch_gps_ipw=args.fetch_gps_ipw,
        fetch_mesonets=args.fetch_mesonets,
        fetch_goes_abi=args.fetch_goes_abi,
    )
    if args.plan_json:
        pj = Path(args.plan_json)
        pj.parent.mkdir(parents=True, exist_ok=True)
        pj.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return execute_rapid_cycle_plan(plan, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
