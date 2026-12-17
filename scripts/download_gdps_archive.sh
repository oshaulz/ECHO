#!/usr/bin/env bash
# Download a complete, resumable ECCC GDPS (surface + 3D multi-level) GRIB2 archive
# straight to an external USB drive (e.g. /Volumes/Shaulz) or local folder using
# ECHO's own prep/fetch_drivers.py, so historical events can be replayed anytime in
# Google Colab or locally even after ECCC Datamart's rolling archive window expires.
#
# Usage:
#   bash scripts/download_gdps_archive.sh
#   bash scripts/download_gdps_archive.sh --cycle 2026-12-05T00:00Z --hours 72 --step 3 \
#       --out /Volumes/Shaulz/ECHO_GDPS_20261205_00Z
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CYCLE="${CYCLE:-2026-12-05T00:00Z}"
DRIVER="${DRIVER:-gdps}"
HOURS="${HOURS:-72}"
STEP="${STEP:-3}"
OUT_DIR="${OUT_DIR:-}"
TIMEOUT="${TIMEOUT:-90}"

usage() {
    cat <<EOF
Usage: $0 [options]

Options:
  --cycle <ISO>     Cycle UTC timestamp (default: 2026-12-05T00:00Z)
  --driver <name>   ECCC driver: gdps | rdps | geps (default: gdps)
  --hours <H>       Forecast horizon in hours (default: 72)
  --step <S>        Lead hour cadence (default: 3)
  --out <dir>       Destination directory (default: /Volumes/Shaulz/ECHO_GDPS_20261205_00Z)
  --timeout <sec>   Per-request HTTP timeout in seconds (default: 90)
  -h, --help        Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --cycle)   CYCLE="$2"; shift 2 ;;
        --driver)  DRIVER="$2"; shift 2 ;;
        --hours)   HOURS="$2"; shift 2 ;;
        --step)    STEP="$2"; shift 2 ;;
        --out)     OUT_DIR="$2"; shift 2 ;;
        --timeout) TIMEOUT="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "ERROR: Unknown option '$1'" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [ -z "$OUT_DIR" ]; then
    CYCLE_TAG="$(echo "$CYCLE" | tr -cd '0-9' | cut -c1-10)"
    DRV_UP="$(echo "$DRIVER" | tr '[:lower:]' '[:upper:]')"
    if [ "${#CYCLE_TAG}" -ge 10 ]; then
        OUT_DIR="/Volumes/Shaulz/ECHO_${DRV_UP}_${CYCLE_TAG:0:8}_${CYCLE_TAG:8:2}Z"
    else
        OUT_DIR="/Volumes/Shaulz/ECHO_GDPS_20261205_00Z"
    fi
fi

# Verify external volume is mounted if targeting /Volumes/<name>/...
if [[ "$OUT_DIR" == /Volumes/* ]]; then
    VOL_ROOT="$(echo "$OUT_DIR" | awk -F/ '{print "/"$2"/"$3}')"
    if [ ! -d "$VOL_ROOT" ]; then
        echo "ERROR: USB volume '${VOL_ROOT}' is not mounted!" >&2
        echo "       Plug in '${VOL_ROOT}' or specify a different destination via --out <dir>." >&2
        exit 1
    fi
fi

PY_BIN="python3"
if [ -x "${ROOT_DIR}/.venv/bin/python3" ]; then
    PY_BIN="${ROOT_DIR}/.venv/bin/python3"
fi

RAW_DIR="${OUT_DIR}/raw_grib"
mkdir -p "$RAW_DIR"

echo "====================================================================="
echo "  ECHO ECCC GRIB2 Archive Downloader (Resumable)"
echo "====================================================================="
echo "  Driver  : ${DRIVER}"
echo "  Cycle   : ${CYCLE}"
echo "  Horizon : 0..${HOURS} h (step ${STEP} h)"
echo "  Output  : ${RAW_DIR}"
echo "  Python  : ${PY_BIN}"
echo "====================================================================="

"$PY_BIN" - "$ROOT_DIR" "$DRIVER" "$CYCLE" "$HOURS" "$STEP" "$RAW_DIR" "$OUT_DIR" "$TIMEOUT" <<'PY'
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

root_dir, driver, cycle_str, hours_s, step_s, raw_dir_s, out_dir_s, timeout_s = sys.argv[1:9]
hours = int(hours_s)
step = max(1, int(step_s))
timeout = int(timeout_s)
raw_dir = Path(raw_dir_s)
out_dir = Path(out_dir_s)

sys.path.insert(0, str(Path(root_dir) / "prep"))
from fetch_drivers import fetch_eccc_multilevel_grib, fetch_eccc_surface_grib

cycle_utc = datetime.fromisoformat(cycle_str.replace("Z", "+00:00")).astimezone(timezone.utc)
leads = list(range(0, hours + 1, step))
if leads[-1] != hours:
    leads.append(hours)

t_all0 = time.perf_counter()
downloaded_files: list[dict] = []

# 1. f000 Surface GRIB2 (snowpack, skin temp, SST, ice, soil, 2m T/q, 10m winds)
sfc_expected = raw_dir / f"{driver}_sfc_v2_f000_m00.grib2"
sfc_existed = sfc_expected.exists() and sfc_expected.stat().st_size > 4096
t0 = time.perf_counter()
print(f"[archive] [ 0/{len(leads)}] Surface f000 ({driver}) ...", flush=True)
sfc_p = fetch_eccc_surface_grib(driver, cycle_utc, 0, raw_dir, member=0, timeout=min(60, timeout))
dt = time.perf_counter() - t0
if sfc_p is not None and sfc_p.exists():
    sz = sfc_p.stat().st_size
    tag = "skip (cached)" if sfc_existed else f"done ({dt:.1f}s)"
    print(f"          -> {sfc_p.name} ({sz / 1e6:.2f} MB) [{tag}]", flush=True)
    downloaded_files.append({"lead_hr": 0, "kind": "surface", "file": sfc_p.name, "bytes": sz})
else:
    print("          -> WARNING: f000 surface GRIB2 unavailable", flush=True)

# 2. Multi-level 3D GRIB2 across 0, step, ..., hours
failed_leads: list[int] = []
for idx, lh in enumerate(leads, start=1):
    ml_expected = raw_dir / f"{driver}_f{lh:03d}_m00.grib2"
    existed = ml_expected.exists() and ml_expected.stat().st_size > 4096
    t0 = time.perf_counter()
    print(f"[archive] [{idx:2d}/{len(leads)}] 3D multi-level f{lh:03d} ({driver}) ...", flush=True)
    try:
        ml_p = fetch_eccc_multilevel_grib(driver, cycle_utc, lh, raw_dir, member=0, timeout=timeout)
        dt = time.perf_counter() - t0
        sz = ml_p.stat().st_size
        tag = "skip (cached)" if existed else f"done ({dt:.1f}s)"
        print(f"          -> {ml_p.name} ({sz / 1e6:.2f} MB) [{tag}]", flush=True)
        downloaded_files.append({"lead_hr": lh, "kind": "multilevel", "file": ml_p.name, "bytes": sz})
    except Exception as exc:
        dt = time.perf_counter() - t0
        print(f"          -> FAILED f{lh:03d} after {dt:.1f}s: {exc}", flush=True)
        failed_leads.append(lh)

total_bytes = sum(f["bytes"] for f in downloaded_files)
total_s = time.perf_counter() - t_all0

manifest = {
    "driver": driver,
    "cycle_utc": cycle_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
    "hours": hours,
    "step": step,
    "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "total_files": len(downloaded_files),
    "total_bytes": total_bytes,
    "failed_leads": failed_leads,
    "files": downloaded_files,
}
(out_dir / "archive_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

print("\n=====================================================================")
print(f"  Archive Complete: {len(downloaded_files)} GRIB2 files | {total_bytes / 1e9:.2f} GB ({total_bytes / 1e6:.1f} MB) in {total_s:.1f}s")
print(f"  Directory       : {raw_dir}")
print(f"  Manifest        : {out_dir / 'archive_manifest.json'}")
if failed_leads:
    print(f"  FAILED LEADS    : {failed_leads} (re-run this script to resume only missing leads!)")
print("=====================================================================")
if failed_leads:
    raise SystemExit(2)
PY

echo ""
echo "Replay anytime with:"
echo "  python3 prep/echo_prep.py --domain hrrr_hrdps_2km --driver ${DRIVER} --cycle ${CYCLE} --hours ${HOURS} --compact-lbc --highres-geo --fetch-obs --fetch-radar --out-dir ${OUT_DIR}"
