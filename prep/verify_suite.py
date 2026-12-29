#!/usr/bin/env python3
"""Compact 4-Regime Blind Verification Suite (ECHO vs. HRRR / HRDPS / MRMS / METAR)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np

REGIME_SPECS: dict[str, dict[str, Any]] = {
    "southern_plains_severe": {
        "title": "Southern Plains Severe (Supercell / Squall Line)",
        "fss": [("dbz", 35.0, 20.0), ("dbz", 15.0, 20.0)],
        "scalars": ("uh", "t2m", "q2m", "u10m"),
        "phase_shift": None,
    },
    "great_lakes_les": {
        "title": "Great Lakes Lake-Effect Snowbands",
        "fss": [("dbz", 15.0, 10.0), ("dbz", 25.0, 20.0)],
        "scalars": ("swe", "qpf", "t2m_shore"),
        "phase_shift": None,
    },
    "continental_72h_synoptic": {
        "title": "Continental 72 h Synoptic & Diurnal",
        "fss": [],
        "scalars": ("z500", "t500", "uv500", "psfc", "t2m", "q2m", "uv10m"),
        "phase_shift": None,
    },
    "warm_season_mcs": {
        "title": "Warm-Season Nocturnal LLJ / MCS",
        "fss": [("dbz", 35.0, 20.0)],
        "scalars": ("t2m_coldpool",),
        "phase_shift": ("dbz", 20.0),
    },
}


def compute_rmse_bias(fcst: np.ndarray, obs: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    """Exact RMSE, mean Bias (fcst - obs), and valid sample count."""
    f, o = np.asarray(fcst, dtype=np.float64), np.asarray(obs, dtype=np.float64)
    vm = np.isfinite(f) & np.isfinite(o)
    if mask is not None:
        vm &= np.asarray(mask, dtype=bool)
    n = int(np.sum(vm))
    if n == 0:
        return {"rmse": float("nan"), "bias": float("nan"), "n": 0.0}
    diff = f[vm] - o[vm]
    return {"rmse": float(np.sqrt(np.mean(diff * diff))), "bias": float(np.mean(diff)), "n": float(n)}


def _box_mean_2d(field: np.ndarray, half_w: int) -> np.ndarray:
    """O(ny*nx) summed-area-table 2D neighborhood mean."""
    r = max(0, int(half_w))
    if r == 0:
        return field.astype(np.float64, copy=False)
    p = np.pad(field.astype(np.float64), ((r, r), (r, r)), mode="edge")
    cs = np.pad(p, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    w = 2 * r + 1
    return (cs[w:, w:] - cs[:-w, w:] - cs[w:, :-w] + cs[:-w, :-w]) / float(w * w)


def compute_fss_fbi(
    fcst: np.ndarray, obs: np.ndarray, thresh: float, radius_km: float, dx_km: float, mask: np.ndarray | None = None
) -> dict[str, float]:
    """Exact Roberts-Lean Fractions Skill Score (FSS) and Frequency Bias Index (FBI)."""
    f, o = np.asarray(fcst, dtype=np.float64), np.asarray(obs, dtype=np.float64)
    vm = np.isfinite(f) & np.isfinite(o)
    if mask is not None:
        vm &= np.asarray(mask, dtype=bool)
    fb, ob = ((f >= thresh) & vm).astype(np.float64), ((o >= thresh) & vm).astype(np.float64)
    n_f, n_o = float(np.sum(fb)), float(np.sum(ob))
    fbi = (n_f / n_o) if n_o > 0.0 else (1.0 if n_f == 0.0 else float("inf"))
    hw = max(0, int(round(float(radius_km) / max(0.5, float(dx_km)))))
    pf, po = _box_mean_2d(fb, hw)[vm], _box_mean_2d(ob, hw)[vm]
    den = float(np.sum(pf * pf + po * po))
    fss = (1.0 - float(np.sum((pf - po) ** 2)) / den) if den > 1.0e-12 else float("nan")
    return {"fss": fss, "fbi": fbi}


def compute_phase_shift_km(
    fcst: np.ndarray, obs: np.ndarray, dx_km: float, dy_km: float | None = None, thresh: float | None = None
) -> dict[str, float]:
    """Recover 2D propagation shift (dx_km, dy_km) via zero-padded 2D FFT cross-correlation.

    If `fcst(y, x) = obs(y - sy, x - sx)`, returns `dx_km = sx * dx_km`, `dy_km = sy * dy_km`.
    """
    dy = float(dx_km if dy_km is None else dy_km)
    f = np.where(np.isfinite(fcst), np.asarray(fcst, dtype=np.float64), 0.0)
    o = np.where(np.isfinite(obs), np.asarray(obs, dtype=np.float64), 0.0)
    if thresh is not None:
        f, o = np.maximum(0.0, f - float(thresh)), np.maximum(0.0, o - float(thresh))
    else:
        f, o = f - float(np.mean(f)), o - float(np.mean(o))
    nf, no = float(np.linalg.norm(f)), float(np.linalg.norm(o))
    if nf <= 1.0e-12 or no <= 1.0e-12:
        return {"dx_km": float("nan"), "dy_km": float("nan"), "peak_corr": float("nan")}
    ny, nx = f.shape
    py, px = 2 * ny, 2 * nx
    cc = np.fft.irfft2(np.fft.rfft2(f, s=(py, px)) * np.conj(np.fft.rfft2(o, s=(py, px))), s=(py, px))
    iy, ix = np.unravel_index(int(np.argmax(cc)), cc.shape)
    sy = int(iy) - py if iy > py // 2 else int(iy)
    sx = int(ix) - px if ix > px // 2 else int(ix)
    return {"dx_km": sx * float(dx_km), "dy_km": sy * dy, "peak_corr": float(cc[iy, ix] / (nf * no))}


def score_regime(
    regime: str,
    models_fields: dict[str, dict[str, np.ndarray]],
    obs_fields: dict[str, np.ndarray],
    *,
    dx_km: float = 2.0,
    dy_km: float | None = None,
    masks: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Score one canonical regime across ECHO and baseline models (HRRR/HRDPS)."""
    if regime not in REGIME_SPECS:
        raise ValueError(f"Unknown regime {regime!r}; choose from {sorted(REGIME_SPECS)}")
    spec, m_map = REGIME_SPECS[regime], masks or {}
    out_models: dict[str, dict[str, Any]] = {}
    for mname, fields in models_fields.items():
        res: dict[str, Any] = {}
        for fkey, th, r_km in spec["fss"]:
            if fkey in fields and fkey in obs_fields:
                st = compute_fss_fbi(fields[fkey], obs_fields[fkey], th, r_km, dx_km, m_map.get(fkey))
                res[f"fss{int(r_km)}_ge{int(th)}"], res[f"fbi_ge{int(th)}"] = st["fss"], st["fbi"]
        for skey in spec["scalars"]:
            if skey in fields and skey in obs_fields:
                st = compute_rmse_bias(fields[skey], obs_fields[skey], m_map.get(skey))
                res[f"{skey}_rmse"], res[f"{skey}_bias"] = st["rmse"], st["bias"]
        if spec["phase_shift"] is not None:
            pkey, pth = spec["phase_shift"]
            if pkey in fields and pkey in obs_fields:
                sh = compute_phase_shift_km(fields[pkey], obs_fields[pkey], dx_km, dy_km, thresh=pth)
                res["phase_dx_km"], res["phase_dy_km"], res["phase_corr"] = sh["dx_km"], sh["dy_km"], sh["peak_corr"]
        out_models[mname] = res
    return {"regime": regime, "title": spec["title"], "dx_km": float(dx_km), "models": out_models}


def format_markdown_scorecard(reports: list[dict[str, Any]]) -> str:
    """Render a compact Markdown verification scorecard across regimes and models."""
    lines = ["# ECHO 4-Regime Blind Verification Scorecard", ""]
    for rep in reports:
        lines.append(f"## {rep['title']} (`{rep['regime']}`)")
        models = rep["models"]
        metrics = sorted({k for md in models.values() for k in md})
        if not metrics:
            lines.extend(["_No matching fields scored._", ""])
            continue
        mnames = list(models.keys())
        lines.append("| Metric | " + " | ".join(mnames) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(mnames)) + "|")
        for mk in metrics:
            vals = [f"{models[m][mk]:.3f}" if mk in models[m] and np.isfinite(models[m][mk]) else "—" for m in mnames]
            lines.append(f"| `{mk}` | " + " | ".join(vals) + " |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="ECHO 4-Regime Blind Verification Suite")
    ap.add_argument("--list-regimes", action="store_true", help="List supported verification regimes")
    ap.add_argument("--input-json", default=None, help="JSON bundle of regime field arrays for batch scoring")
    ap.add_argument("--out-json", default=None, help="Optional JSON scorecard output path")
    ap.add_argument("--out-md", default=None, help="Optional Markdown scorecard output path")
    args = ap.parse_args()
    if args.list_regimes:
        for k, v in REGIME_SPECS.items():
            print(f"{k}: {v['title']}")
        return 0
    if not args.input_json:
        ap.error("--input-json is required unless --list-regimes is set")
    raw = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    reports = [
        score_regime(
            item["regime"],
            {m: {k: np.asarray(v) for k, v in flds.items()} for m, flds in item["models"].items()},
            {k: np.asarray(v) for k, v in item["obs"].items()},
            dx_km=float(item.get("dx_km", 2.0)),
        )
        for item in raw
    ]
    md = format_markdown_scorecard(reports)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
