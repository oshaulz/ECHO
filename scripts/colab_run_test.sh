#!/usr/bin/env bash
# Turnkey real-data prep, Drive archival/reuse, GPU ECHO-GALE forecast (ECHO_GALE_PROFILE=1),
# head-to-head verification (obs + HRRR + MRMS), and 15-min H.264 MP4 export.
#
# Configurable environment variables:
#   WORKDIR               (default: repo root)
#   PRESET                (default: cuda-release)
#   EVENT_PRESET          (default: custom | dec5_tornado_outbreak_72h | live_great_lakes_24h | live_na_72h)
#   DOMAIN                (default: great_lakes_2km | hrrr_hrdps_2km)
#   DRIVER                (default: gdps | gfs | rdps | hrrr)
#   HOURS                 (default: 24)
#   OUT_INTERVAL_S        (default: 900 -> 15-min frames)
#   CYCLE                 (default: yesterday 12:00 UTC, e.g. 2026-12-16T12:00:00Z)
#   OUT_ROOT              (default: /content/echo_runs)
#   DRIVE_DIR             (default: /content/drive/MyDrive/ECHO)
#   ARCHIVE_CASE_TO_DRIVE (default: 0; set 1 to archive case + raw GRIBs to $DRIVE_DIR/archives/...)
#   REUSE_DRIVE_ARCHIVE   (default: 0; set 1 to reuse $DRIVE_DIR/archives/.../echo_init.nc if present)
#   PREP_ONLY             (default: 0; set 1 to prepare, audit & archive case to Drive without GPU run)
#   EXPORT_MP4            (default: 1)
#   EXPORT_SHOWCASE       (default: 0; set 1 for full multi-variable showcase gallery)
#   COMPARE_MAX_LEAD_H    (default: min(HOURS, 24) for MRMS/HRRR comparison)
#   SAVE_DIR              (optional Google Drive sync destination for scorecard/PNGs/MP4s)
set -euo pipefail

WORKDIR="${WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PRESET="${PRESET:-cuda-release}"
EVENT_PRESET="${EVENT_PRESET:-custom}"
DOMAIN="${DOMAIN:-great_lakes_2km}"
DRIVER="${DRIVER:-gdps}"
HOURS="${HOURS:-24}"
OUT_INTERVAL_S="${OUT_INTERVAL_S:-900}"
CYCLE="${CYCLE:-}"
OUT_ROOT="${OUT_ROOT:-/content/echo_runs}"
DRIVE_DIR="${DRIVE_DIR:-/content/drive/MyDrive/ECHO}"
ARCHIVE_CASE_TO_DRIVE="${ARCHIVE_CASE_TO_DRIVE:-0}"
REUSE_DRIVE_ARCHIVE="${REUSE_DRIVE_ARCHIVE:-0}"
PREP_ONLY="${PREP_ONLY:-0}"
EXPORT_MP4="${EXPORT_MP4:-1}"
EXPORT_SHOWCASE="${EXPORT_SHOWCASE:-0}"
COMPARE_MAX_LEAD_H="${COMPARE_MAX_LEAD_H:-}"
SAVE_DIR="${SAVE_DIR:-}"

YESTERDAY_12Z="$(python3 -c 'from datetime import datetime, timedelta, timezone; print((datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%dT12:00:00Z"))')"

case "$EVENT_PRESET" in
    dec5_tornado_outbreak_72h)
        DOMAIN="hrrr_hrdps_2km"
        DRIVER="gdps"
        CYCLE="2026-12-05T00:00:00Z"
        HOURS="72"
        OUT_INTERVAL_S="900"
        ;;
    live_great_lakes_24h)
        DOMAIN="great_lakes_2km"
        DRIVER="gdps"
        CYCLE="$YESTERDAY_12Z"
        HOURS="24"
        OUT_INTERVAL_S="900"
        ;;
    live_na_72h)
        DOMAIN="hrrr_hrdps_2km"
        DRIVER="gdps"
        CYCLE="$YESTERDAY_12Z"
        HOURS="72"
        OUT_INTERVAL_S="900"
        ;;
    custom|"")
        if [ -z "$CYCLE" ]; then
            CYCLE="$YESTERDAY_12Z"
        fi
        ;;
    *)
        echo "ERROR: Unknown EVENT_PRESET='${EVENT_PRESET}' (expected dec5_tornado_outbreak_72h | live_great_lakes_24h | live_na_72h | custom)" >&2
        exit 1
        ;;
esac

cd "$WORKDIR"

ECHO_BIN="${WORKDIR}/build/${PRESET}/echo"
if [ "$PREP_ONLY" != "1" ] && [ ! -x "$ECHO_BIN" ]; then
    echo "ERROR: ECHO executable not found at ${ECHO_BIN}. Run scripts/colab_setup.sh first." >&2
    exit 1
fi

case "$DOMAIN" in
    great_lakes_2km)       CONFIG_FILE="configs/great_lakes_2km.toml" ;;
    hrrr_hrdps_2km)        CONFIG_FILE="configs/hrrr_hrdps_2km.toml" ;;
    north_america_6to12km) CONFIG_FILE="configs/north_america_6km.toml" ;;
    *)
        echo "WARNING: No dedicated config for '${DOMAIN}'; using configs/great_lakes_2km.toml"
        CONFIG_FILE="configs/great_lakes_2km.toml"
        ;;
esac

CYCLE_TAG="$(echo "$CYCLE" | tr -cd '0-9' | cut -c1-10)"
RUN_TAG="${DOMAIN}_${DRIVER}_${CYCLE_TAG}_${HOURS}h"
RUN_DIR="${OUT_ROOT}/${RUN_TAG}"
CASE_DIR="${RUN_DIR}/case"
VIZ_DIR="${RUN_DIR}/viz"
FORECAST_NC="${RUN_DIR}/echo_forecast.nc"
SCORECARD="${RUN_DIR}/scorecard.txt"
CASE_ARCHIVE="${DRIVE_DIR%/}/archives/${CYCLE_TAG}_${DOMAIN}_${DRIVER}"

mkdir -p "$CASE_DIR" "$VIZ_DIR"

echo "====================================================================="
echo "  ECHO Real-Data Colab Test Runner"
echo "====================================================================="
echo "  EVENT_PRESET   : ${EVENT_PRESET}"
echo "  DOMAIN         : ${DOMAIN} (${CONFIG_FILE})"
echo "  DRIVER / CYCLE : ${DRIVER} @ ${CYCLE}"
echo "  HORIZON / STEP : ${HOURS} h (output every ${OUT_INTERVAL_S} s)"
echo "  RUN_DIR        : ${RUN_DIR}"
echo "  CASE_ARCHIVE   : ${CASE_ARCHIVE} (reuse=${REUSE_DRIVE_ARCHIVE}, archive=${ARCHIVE_CASE_TO_DRIVE})"
echo "  PREP_ONLY      : ${PREP_ONLY}"
echo "  EXPORT_MP4     : ${EXPORT_MP4} (EXPORT_SHOWCASE=${EXPORT_SHOWCASE})"
echo "  SAVE_DIR       : ${SAVE_DIR:-<none>}"
echo "====================================================================="

# ── Step A: Real-Data Prep (or Drive Archive Reuse) & Init/Obs/SST Audit ────
REUSED_ARCHIVE=0
if [ "$REUSE_DRIVE_ARCHIVE" = "1" ] && [ -s "${CASE_ARCHIVE}/echo_init.nc" ]; then
    echo ""
    echo "[Step A] Reusing archived case from Google Drive: ${CASE_ARCHIVE}"
    for f in echo_init.nc echo_lbc.nc echo_obs.csv fused_radar.nc; do
        if [ -s "${CASE_ARCHIVE}/${f}" ]; then
            src_sz="$(stat -c%s "${CASE_ARCHIVE}/${f}" 2>/dev/null || stat -f%z "${CASE_ARCHIVE}/${f}")"
            dst_sz="$(stat -c%s "${CASE_DIR}/${f}" 2>/dev/null || stat -f%z "${CASE_DIR}/${f}" 2>/dev/null || echo 0)"
            if [ -s "${CASE_DIR}/${f}" ] && [ "$src_sz" = "$dst_sz" ]; then
                echo "  Kept local ${f} ($(du -h "${CASE_DIR}/${f}" | awk '{print $1}'))"
            else
                cp -f "${CASE_ARCHIVE}/${f}" "${CASE_DIR}/${f}"
                echo "  Restored ${f} ($(du -h "${CASE_DIR}/${f}" | awk '{print $1}'))"
            fi
        fi
    done
    # Leave raw GRIBs on Drive only (not needed by echo run; saves ~8-10 GB on /content)
    rm -rf "${CASE_DIR}/raw_grib"
    REUSED_ARCHIVE=1
else
    echo ""
    echo "[Step A] Preparing real-data case (echo_prep.py)..."
    PREP_ARGS=(
        prep/echo_prep.py
        --domain "$DOMAIN"
        --driver "$DRIVER"
        --cycle "$CYCLE"
        --hours "$HOURS"
        --highres-geo
        --fetch-obs
        --fetch-radar
        --out-dir "$CASE_DIR"
    )
    if [ "$DOMAIN" = "hrrr_hrdps_2km" ]; then
        PREP_ARGS+=(--compact-lbc)
    fi
    python3 "${PREP_ARGS[@]}" 2>&1 | tee "${RUN_DIR}/prep.log"
fi

# Archive prepared case + raw driver GRIBs to Google Drive if requested
if [ "$ARCHIVE_CASE_TO_DRIVE" = "1" ] && [ "$REUSED_ARCHIVE" = "0" ]; then
    DRIVE_ROOT="$(dirname "$DRIVE_DIR")"
    if [ -d "$DRIVE_ROOT" ] || [ -d "$DRIVE_DIR" ]; then
        echo ""
        echo "[Step A Archive] Saving prepared case & raw GRIBs -> ${CASE_ARCHIVE}"
        mkdir -p "${CASE_ARCHIVE}"
        for f in echo_init.nc echo_lbc.nc echo_obs.csv fused_radar.nc; do
            if [ -s "${CASE_DIR}/${f}" ]; then
                cp -f "${CASE_DIR}/${f}" "${CASE_ARCHIVE}/${f}"
            fi
        done
        if [ -d "${CASE_DIR}/raw_grib" ]; then
            mkdir -p "${CASE_ARCHIVE}/raw"
            cp -rf "${CASE_DIR}/raw_grib/." "${CASE_ARCHIVE}/raw/"
        fi
        cp -f "${RUN_DIR}/prep.log" "${CASE_ARCHIVE}/prep.log" 2>/dev/null || true
        echo "  Archived to ${CASE_ARCHIVE} ($(du -sh "$CASE_ARCHIVE" | awk '{print $1}'))"
    else
        echo "  WARNING: Drive mount (${DRIVE_ROOT}) not found; skipping case archive."
    fi
fi

echo ""
echo "[Step A Audit] Verifying echo_init.nc (EarthEnv LUT + Great Lakes SST) & echo_obs.csv..."
python3 - "$DOMAIN" "$CASE_DIR" "$WORKDIR" <<'PY' | tee "${RUN_DIR}/init_audit.txt"
import csv
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from netCDF4 import Dataset

domain, case_dir, workdir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(workdir / "prep"))
from grid import PRESETS, build_grid_coords

init_nc = case_dir / "echo_init.nc"
obs_csv = case_dir / "echo_obs.csv"
lc_npz  = workdir / "static_geo" / "na_landcover_1km.npz"

print(f"Offline landcover NPZ present : {lc_npz.exists()} ({lc_npz.stat().st_size / 1e6:.1f} MB)" if lc_npz.exists() else "Offline landcover NPZ present : False")

with Dataset(str(init_nc), "r") as nc:
    nz, ny, nx = nc.dimensions["z"].size, nc.dimensions["y"].size, nc.dimensions["x"].size
    print(f"echo_init.nc grid             : {nx} x {ny} x {nz} (dx={getattr(nc, 'dx', '?')} m, valid={getattr(nc, 'valid_time_utc', '?')}, src={getattr(nc, 'source_model', '?')})")
    lm = np.asarray(nc.variables["land_mask"][:], dtype=np.float32)
    land = lm >= 0.5
    water = lm < 0.5
    if "z0_land" in nc.variables and "albedo_land" in nc.variables:
        z0 = np.asarray(nc.variables["z0_land"][:], dtype=np.float32)[land]
        alb = np.asarray(nc.variables["albedo_land"][:], dtype=np.float32)[land]
        print(f"Land roughness z0_land [m]    : min={float(np.nanmin(z0)):.4f}, med={float(np.nanmedian(z0)):.3f}, max={float(np.nanmax(z0)):.3f}, std={float(np.nanstd(z0)):.3f}")
        print(f"Land albedo_land              : min={float(np.nanmin(alb)):.3f}, med={float(np.nanmedian(alb)):.3f}, max={float(np.nanmax(alb)):.3f}, std={float(np.nanstd(alb)):.3f}")
    if "sst" in nc.variables and domain in PRESETS:
        coords = build_grid_coords(PRESETS[domain])
        lat, lon = coords["lat"], coords["lon"]
        sst_c = np.asarray(nc.variables["sst"][:], dtype=np.float32) - 273.15
        gl_water = water & (lat >= 41.0) & (lat <= 49.0) & (lon >= -92.5) & (lon <= -75.5)
        n_gl = int(np.sum(gl_water))
        if n_gl > 0:
            vals = sst_c[gl_water]
            fin = np.isfinite(vals)
            dy_s = np.abs(np.diff(sst_c, axis=0))[gl_water[:-1, :] & gl_water[1:, :]]
            dx_s = np.abs(np.diff(sst_c, axis=1))[gl_water[:, :-1] & gl_water[:, 1:]]
            grads = np.concatenate([dy_s[np.isfinite(dy_s)], dx_s[np.isfinite(dx_s)]])
            p99_g = float(np.percentile(grads, 99)) if grads.size else float("nan")
            max_g = float(np.max(grads)) if grads.size else float("nan")
            print(f"Great Lakes SST continuity    : {n_gl:,} water cells ({100.0*np.mean(fin):.1f}% finite), "
                  f"T=[{float(np.nanmin(vals)):.2f}, {float(np.nanmedian(vals)):.2f}, {float(np.nanmax(vals)):.2f}] C, "
                  f"|dSST| p99={p99_g:.3f} C max={max_g:.2f} C")

if obs_csv.exists() and obs_csv.stat().st_size > 0:
    by_var = Counter()
    by_src = Counter()
    stns = set()
    with obs_csv.open("r", newline="") as f:
        for row in csv.DictReader(f):
            var = (row.get("var") or row.get("variable") or row.get("type") or "?").strip()
            sid = (row.get("station_id") or row.get("station") or "").strip()
            by_var[var] += 1
            stns.add(sid)
            u = sid.upper()
            if u.startswith("AMDAR"):
                by_src["AMDAR"] += 1
            elif u.startswith("RAOB"):
                by_src["RAOB"] += 1
            elif u.startswith("NDBC") or (len(u) == 5 and u.isdigit()):
                by_src["NDBC"] += 1
            elif u.startswith("METAR") or (len(u) == 4 and u[0] in ("K", "P")):
                by_src["US-METAR"] += 1
            else:
                by_src["ECCC/SWOB-other"] += 1
    print(f"echo_obs.csv totals           : {sum(by_var.values()):,} obs across {len(stns):,} stations")
    print(f"  By source                   : {dict(by_src)}")
    print(f"  By variable                 : {dict(by_var)}")
else:
    print("echo_obs.csv totals           : <missing or empty>")
PY

if [ "$PREP_ONLY" = "1" ]; then
    if [ -d "$CASE_ARCHIVE" ]; then
        cp -f "${RUN_DIR}/init_audit.txt" "${CASE_ARCHIVE}/init_audit.txt" 2>/dev/null || true
    fi
    echo ""
    echo "[colab-run] PREP_ONLY=1 complete! Case archived/ready at: ${CASE_ARCHIVE}"
    exit 0
fi

# ── Step B: GPU Forecast Integration with ECHO_GALE_PROFILE=1 ────────────────
echo ""
echo "[Step B] Running GPU ECHO-GALE forecast (${HOURS} h, output every ${OUT_INTERVAL_S} s)..."
RUN_ARGS=(
    run
    --config "$CONFIG_FILE"
    --init "${CASE_DIR}/echo_init.nc"
    --n-ens 1
    --hours "$HOURS"
    --out-interval "$OUT_INTERVAL_S"
    --no-members
    --out "$FORECAST_NC"
)
if [ -s "${CASE_DIR}/echo_lbc.nc" ]; then
    RUN_ARGS+=(--lbc "${CASE_DIR}/echo_lbc.nc")
fi
if [ -s "${CASE_DIR}/echo_obs.csv" ]; then
    RUN_ARGS+=(--obs "${CASE_DIR}/echo_obs.csv")
fi
if [ -s "${CASE_DIR}/fused_radar.nc" ] && [ "$(stat -c%s "${CASE_DIR}/fused_radar.nc" 2>/dev/null || stat -f%z "${CASE_DIR}/fused_radar.nc")" -gt 1024 ]; then
    RUN_ARGS+=(--fused-radar "${CASE_DIR}/fused_radar.nc" --radar-nudge)
fi

VRAM_LOG="${RUN_DIR}/vram_samples.txt"
: > "$VRAM_LOG"
VRAM_PID=""
cleanup_vram() {
    if [ -n "$VRAM_PID" ]; then
        kill "$VRAM_PID" 2>/dev/null || true
        wait "$VRAM_PID" 2>/dev/null || true
    fi
}
trap cleanup_vram EXIT

if command -v nvidia-smi >/dev/null 2>&1; then
    (
        while true; do
            nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$VRAM_LOG" 2>/dev/null || true
            sleep 1
        done
    ) &
    VRAM_PID=$!
fi

T0_S=$(date +%s)
ECHO_GALE_PROFILE=1 "$ECHO_BIN" "${RUN_ARGS[@]}" 2>&1 | tee "${RUN_DIR}/forecast.log"
T1_S=$(date +%s)
WALL_S=$((T1_S - T0_S))

cleanup_vram
VRAM_PID=""

PEAK_VRAM_MB="$(awk 'BEGIN{m=0} $1+0>m{m=$1+0} END{print m}' "$VRAM_LOG" 2>/dev/null || echo 0)"
echo "[Step B] Forecast wall time: ${WALL_S} s | Peak GPU VRAM: ${PEAK_VRAM_MB} MiB"

# ── Step C: Verification & 15-Min H.264 MP4 Export ───────────────────────────
echo ""
echo "[Step C] Running verification & 15-min H.264 MP4 export..."

EVAL_LEADS="$(python3 - "$HOURS" <<'PY'
import sys
h = int(float(sys.argv[1]))
leads = [x for x in (3, 6, 9, 12, 15, 18, 21, 24) if x <= h]
if not leads:
    leads = [max(1, h)]
print(",".join(str(x) for x in leads))
PY
)"
if [ -z "$COMPARE_MAX_LEAD_H" ]; then
    COMPARE_MAX_LEAD_H="$(python3 -c 'import sys; print(min(int(float(sys.argv[1])), 24))' "$HOURS")"
fi
echo "  Evaluation lead hours: ${EVAL_LEADS} (MRMS/HRRR max lead: ${COMPARE_MAX_LEAD_H} h)"

if [ -s "${CASE_DIR}/echo_obs.csv" ]; then
    VERIFY_ARGS=(
        prep/verify.py
        --forecast "$FORECAST_NC"
        --obs "${CASE_DIR}/echo_obs.csv"
        --lead-hours 0
        --compare-hrrr
        --init "${CASE_DIR}/echo_init.nc"
        --json "${RUN_DIR}/verify_f000.json"
    )
    if [ -s "${CASE_DIR}/echo_lbc.nc" ]; then
        VERIFY_ARGS+=(--lbc-baseline "${CASE_DIR}/echo_lbc.nc")
    fi
    python3 "${VERIFY_ARGS[@]}" 2>&1 | tee "${RUN_DIR}/verify_f000.log" || echo "WARNING: verify.py returned non-zero"
fi

python3 prep/compare_hrrr_fields.py \
    --forecast "$FORECAST_NC" \
    --out-dir "$VIZ_DIR" \
    --leads "$EVAL_LEADS" \
    --ne-cache "${WORKDIR}/prep/.ne50m_cache" \
    2>&1 | tee "${RUN_DIR}/compare_hrrr_fields.log" || echo "WARNING: compare_hrrr_fields.py returned non-zero"

python3 prep/compare_mrms_hrrr.py \
    --forecast "$FORECAST_NC" \
    --out-dir "$VIZ_DIR" \
    --leads auto \
    --max-lead-h "$COMPARE_MAX_LEAD_H" \
    --eval-leads "$EVAL_LEADS" \
    --format mp4 \
    --ne-cache "${WORKDIR}/prep/.ne50m_cache" \
    2>&1 | tee "${RUN_DIR}/compare_mrms_hrrr.log" || echo "WARNING: compare_mrms_hrrr.py returned non-zero"

if [ "$EXPORT_MP4" = "1" ]; then
    python3 prep/make_gifs.py \
        --forecast "$FORECAST_NC" \
        --out-dir "$VIZ_DIR" \
        --format mp4 \
        --prefix "$DOMAIN" \
        --ne-cache "${WORKDIR}/prep/.ne50m_cache" \
        2>&1 | tee "${RUN_DIR}/make_mp4.log"

    if [ "$EXPORT_SHOWCASE" = "1" ]; then
        SHOWCASE_ARGS=(
            prep/make_showcase_graphics.py
            --forecast "$FORECAST_NC"
            --out-dir "${VIZ_DIR}/showcase"
            --format mp4
            --ne-cache "${WORKDIR}/prep/.ne50m_cache"
        )
        if [ "$DOMAIN" != "hrrr_hrdps_2km" ]; then
            SHOWCASE_ARGS+=(--skip-regions)
        fi
        python3 "${SHOWCASE_ARGS[@]}" 2>&1 | tee "${RUN_DIR}/showcase.log"
    fi
fi

# ── Step D: Consolidated Scorecard & Optional Google Drive Sync ──────────────
echo ""
echo "[Step D] Writing consolidated scorecard -> ${SCORECARD}"
{
    echo "====================================================================="
    echo "  ECHO Colab GPU Test Scorecard (${RUN_TAG})"
    echo "====================================================================="
    echo "Timestamp UTC  : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "Git Commit     : $(git log -n 1 --oneline)"
    echo "GPU            : $(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader 2>/dev/null | head -n 1 || echo 'N/A')"
    echo "Event Preset   : ${EVENT_PRESET}"
    echo "Domain / Cfg   : ${DOMAIN} (${CONFIG_FILE})"
    echo "Driver / Cycle : ${DRIVER} @ ${CYCLE}"
    echo "Horizon / Step : ${HOURS} h, output every ${OUT_INTERVAL_S} s"
    echo "Wall Clock     : ${WALL_S} s"
    echo "Peak GPU VRAM  : ${PEAK_VRAM_MB} MiB"
    echo ""
    echo "--- Init, Offline Static Geo, Great Lakes SST & Obs Audit ---"
    cat "${RUN_DIR}/init_audit.txt" 2>/dev/null || true
    echo ""
    echo "--- Forecast Performance & ECHO_GALE_PROFILE Summary ---"
    grep -E "Completed ECHO-GALE|ms/step|MCUPS|GALE_PROFILE|PROFILE|Step[0-9]|Helm|PBL|P3|Rad|Surface" "${RUN_DIR}/forecast.log" | tail -n 35 || true
    echo ""
    echo "--- Surface Verification (verify.py f000) ---"
    cat "${RUN_DIR}/verify_f000.log" 2>/dev/null | tail -n 45 || true
    echo ""
    echo "--- Spatial Field Verification vs HRRR (compare_hrrr_fields.py) ---"
    grep -E "===|RMSE|Bias|Pearson|T2m|Td2m|Wind|Jet|500" "${RUN_DIR}/compare_hrrr_fields.log" 2>/dev/null || true
    echo ""
    echo "--- Radar Reflectivity Verification vs MRMS & HRRR (compare_mrms_hrrr.py) ---"
    grep -E "===|Thresh|dBZ|Wrote" "${RUN_DIR}/compare_mrms_hrrr.log" 2>/dev/null || true
    echo ""
    echo "--- Exported Media Artifacts (.mp4 & .png) ---"
    find "$VIZ_DIR" -type f \( -name "*.mp4" -o -name "*.png" \) | sort | while read -r f; do
        sz="$(du -h "$f" | awk '{print $1}')"
        if [[ "$f" == *.mp4 ]] && command -v ffprobe >/dev/null 2>&1; then
            meta="$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames -of csv=p=0 "$f" 2>/dev/null || echo '?')"
            echo "  ${f} (${sz}) [${meta}]"
        else
            echo "  ${f} (${sz})"
        fi
    done
} > "$SCORECARD"

cat "$SCORECARD"

if [ -n "$SAVE_DIR" ]; then
    DRIVE_ROOT="$(dirname "$DRIVE_DIR")"
    if [ -d "$DRIVE_ROOT" ] || [ -d "$SAVE_DIR" ]; then
        DEST="${SAVE_DIR%/}/${RUN_TAG}"
        echo ""
        echo "[Step D] Syncing scorecard, logs, PNGs & MP4s -> ${DEST}"
        mkdir -p "${DEST}/viz"
        cp -f "$SCORECARD" "${RUN_DIR}/init_audit.txt" "${RUN_DIR}"/*.log "${RUN_DIR}"/*.json "$DEST/" 2>/dev/null || true
        cp -rf "${VIZ_DIR}/." "${DEST}/viz/" 2>/dev/null || true
        echo "  Saved to ${DEST}"
    else
        echo "  WARNING: Drive mount (${DRIVE_ROOT}) not found; skipping SAVE_DIR sync."
    fi
fi

echo ""
echo "[colab-run] Complete! Scorecard: ${SCORECARD}"
