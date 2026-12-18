#!/usr/bin/env bash
#SBATCH --job-name=echo_sp2km_abc_gda
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=echo_sp2km_abc_gda_%j.out
#
# Nibi H100 3-Way A/B/C 16-member Ensemble Experiment:
#   Run A (CTRL)       : 21:00Z Control (Phase 1 Mean-OI, full members/PMM/NMEP, NO radar)
#   Run B (GDA Cold)   : 21:00Z Cold-Start --mrms-goes + --gridded-da (Phase 1 M1+P1+P2+P3+M2)
#   Run C (GDA Cycled) : Phase 2 30-min Rapid-Refresh Cycling (20:30 -> 20:45 -> 21:00Z)
#                        with live MRMS+GOES at 20:30Z & 20:45Z, then full --mrms-goes +
#                        --gridded-da + warm-cycle MM-LETKF at 21:00Z -> 6 h forecast
#
# Domain : southern_plains_2km (640 x 512 x 60, dx = 2 km, z_top = 32 km)
# Window : 2026-12-05T21:00:00Z -> 2026-12-06T03:00:00Z (6 h, 15-min H.264 MP4 output)
#
# Usage:
#   GRIDDED_DA_RAW=/path/to/radar_4d_analysis.nc sbatch scripts/nibi_ab_gridded_da.sbatch
#   # Optional toggles: RUN_CTRL=1 RUN_COLD_GDA=1 RUN_CYCLED_GDA=1 EXPORT_MP4=1
set -euo pipefail

WORKDIR="${WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PRESET="${PRESET:-cuda-release}"
DOMAIN="${DOMAIN:-southern_plains_2km}"
CONFIG_FILE="${CONFIG_FILE:-configs/southern_plains_2km.toml}"
DRIVER="${DRIVER:-gdps}"
CYCLE="${CYCLE:-2026-12-05T21:00:00Z}"
HOURS="${HOURS:-6}"
OUT_INTERVAL_S="${OUT_INTERVAL_S:-900}"
N_ENS="${N_ENS:-16}"
MEMBERS_MODE="${MEMBERS_MODE:-all}"
GRIDDED_DA_RAW="${GRIDDED_DA_RAW:-}"
OUT_ROOT="${OUT_ROOT:-/project/def-connell/oshaulz/echo_sp2km_abc_21z}"
RUN_CTRL="${RUN_CTRL:-1}"
RUN_COLD_GDA="${RUN_COLD_GDA:-1}"
RUN_CYCLED_GDA="${RUN_CYCLED_GDA:-1}"
EXPORT_MP4="${EXPORT_MP4:-1}"

cd "$WORKDIR"

ECHO_BIN="${WORKDIR}/build/${PRESET}/echo"
if [ ! -x "$ECHO_BIN" ]; then
    echo "ERROR: ECHO executable not found at ${ECHO_BIN}. Build ${PRESET} first." >&2
    exit 1
fi

CASE_21Z="${OUT_ROOT}/case_2100z"
CASE_2030Z="${OUT_ROOT}/case_2030z"
CASE_2045Z="${OUT_ROOT}/case_2045z"
RAW_GRIB_CACHE="${OUT_ROOT}/raw_grib_cache"
RESTART_DIR="${OUT_ROOT}/restarts"
VIZ_DIR="${OUT_ROOT}/viz"

CTRL_NC="${OUT_ROOT}/echo_ctrl_n${N_ENS}.nc"
GDA_COLD_NC="${OUT_ROOT}/echo_gda_cold_n${N_ENS}.nc"
GDA_CYCLED_NC="${OUT_ROOT}/echo_gda_cycled_n${N_ENS}.nc"
mkdir -p "$CASE_21Z" "$RAW_GRIB_CACHE" "$RESTART_DIR" "$VIZ_DIR"

# Compute rapid-refresh spin-up timestamps (CYCLE - 30 min, CYCLE - 15 min)
CYCLE_M30="$(python3 -c "from datetime import datetime, timedelta; dt=datetime.fromisoformat('${CYCLE}'.replace('Z','+00:00')); print((dt-timedelta(minutes=30)).strftime('%Y-%m-%dT%H:%M:%SZ'))")"
CYCLE_M15="$(python3 -c "from datetime import datetime, timedelta; dt=datetime.fromisoformat('${CYCLE}'.replace('Z','+00:00')); print((dt-timedelta(minutes=15)).strftime('%Y-%m-%dT%H:%M:%SZ'))")"

echo "====================================================================="
echo "  ECHO Nibi H100 3-Way A/B/C Ensemble Experiment (Phase 1 + Phase 2)"
echo "====================================================================="
echo "  Domain / Config : ${DOMAIN} (${CONFIG_FILE})"
echo "  Driver / Cycle  : ${DRIVER} @ ${CYCLE} (${HOURS} h, dt_out=${OUT_INTERVAL_S} s)"
echo "  Spin-up Cycles  : ${CYCLE_M30} -> ${CYCLE_M15} -> ${CYCLE}"
echo "  Ensemble / Mode : n_ens = ${N_ENS} (--members-mode ${MEMBERS_MODE})"
echo "  Gridded DA Input: ${GRIDDED_DA_RAW:-<auto MRMS+GOES fallback>}"
echo "  Run Toggles     : CTRL=${RUN_CTRL} COLD_GDA=${RUN_COLD_GDA} CYCLED_GDA=${RUN_CYCLED_GDA}"
echo "  Output Root     : ${OUT_ROOT}"
echo "====================================================================="
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv || true

link_raw_cache() {
    local target_dir="$1"
    mkdir -p "$target_dir"
    if [ ! -e "${target_dir}/raw_grib" ]; then
        ln -s "$RAW_GRIB_CACHE" "${target_dir}/raw_grib"
    fi
}

# 1. Prepare 21:00Z real-data case (fetches BOTH full-domain mrms_goes.nc AND regional fused_radar.nc)
link_raw_cache "$CASE_21Z"
if [ ! -s "${CASE_21Z}/echo_init.nc" ] || [ ! -s "${CASE_21Z}/echo_lbc.nc" ]; then
    PREP_ARGS=(
        prep/echo_prep.py
        --domain "$DOMAIN"
        --driver "$DRIVER"
        --cycle "$CYCLE"
        --hours "$HOURS"
        --highres-geo
        --fetch-obs
        --fetch-radar
        --out-dir "$CASE_21Z"
    )
    if [ -n "$GRIDDED_DA_RAW" ]; then
        PREP_ARGS+=(--gridded-da "$GRIDDED_DA_RAW")
    fi
    python3 "${PREP_ARGS[@]}" 2>&1 | tee "${OUT_ROOT}/prep_2100z.log"
else
    if [ -n "$GRIDDED_DA_RAW" ] && [ ! -s "${CASE_21Z}/fused_radar.nc" ]; then
        python3 prep/ingest_fused_radar.py --normalize "$GRIDDED_DA_RAW" --out "${CASE_21Z}/fused_radar.nc"
    fi
fi

if [ ! -s "${CASE_21Z}/fused_radar.nc" ]; then
    echo "ERROR: Missing normalized ${CASE_21Z}/fused_radar.nc for Gridded DA runs." >&2
    exit 1
fi

COMMON_21Z_ARGS=(
    run
    --config "$CONFIG_FILE"
    --init "${CASE_21Z}/echo_init.nc"
    --lbc "${CASE_21Z}/echo_lbc.nc"
    --n-ens "$N_ENS"
    --hours "$HOURS"
    --out-interval "$OUT_INTERVAL_S"
    --members-mode "$MEMBERS_MODE"
)
if [ -s "${CASE_21Z}/echo_obs.csv" ]; then
    COMMON_21Z_ARGS+=(--obs "${CASE_21Z}/echo_obs.csv")
fi

RADAR_21Z_ARGS=()
if [ -s "${CASE_21Z}/mrms_goes.nc" ]; then
    RADAR_21Z_ARGS+=(--mrms-goes "${CASE_21Z}/mrms_goes.nc")
fi
RADAR_21Z_ARGS+=(--gridded-da "${CASE_21Z}/fused_radar.nc")

# 2. Run A: 21:00Z Control 16-member ensemble (Phase 1 Mean-OI + full members/PMM/NMEP, NO radar)
if [ "$RUN_CTRL" = "1" ]; then
    echo ""
    echo "[Run A] Control ${N_ENS}-member ensemble -> ${CTRL_NC}"
    ECHO_GALE_PROFILE=1 "$ECHO_BIN" "${COMMON_21Z_ARGS[@]}" --out "$CTRL_NC" 2>&1 | tee "${OUT_ROOT}/run_a_ctrl.log"
fi

# 3. Run B: 21:00Z Cold-Start Gridded DA (--mrms-goes Pass A + --gridded-da Pass B)
if [ "$RUN_COLD_GDA" = "1" ]; then
    echo ""
    echo "[Run B] Cold-Start Gridded DA ${N_ENS}-member ensemble -> ${GDA_COLD_NC}"
    ECHO_GALE_PROFILE=1 "$ECHO_BIN" "${COMMON_21Z_ARGS[@]}" "${RADAR_21Z_ARGS[@]}" --out "$GDA_COLD_NC" \
        2>&1 | tee "${OUT_ROOT}/run_b_gda_cold.log"
fi

# 4. Run C: Phase 2 30-min Rapid-Refresh Cycling (20:30Z -> 20:45Z -> 21:00Z -> +6h)
if [ "$RUN_CYCLED_GDA" = "1" ]; then
    echo ""
    echo "[Run C] Preparing 30-min rapid-refresh spin-up cases (${CYCLE_M30} & ${CYCLE_M15})..."
    link_raw_cache "$CASE_2030Z"
    if [ ! -s "${CASE_2030Z}/echo_init.nc" ] || [ ! -s "${CASE_2030Z}/echo_lbc.nc" ]; then
        python3 prep/echo_prep.py \
            --domain "$DOMAIN" \
            --driver "$DRIVER" \
            --cycle "$CYCLE_M30" \
            --hours 1 \
            --highres-geo \
            --fetch-obs \
            --fetch-radar \
            --out-dir "$CASE_2030Z" \
            2>&1 | tee "${OUT_ROOT}/prep_2030z.log"
    fi

    link_raw_cache "$CASE_2045Z"
    if [ ! -s "${CASE_2045Z}/echo_init.nc" ] || [ ! -s "${CASE_2045Z}/echo_lbc.nc" ]; then
        python3 prep/echo_prep.py \
            --domain "$DOMAIN" \
            --driver "$DRIVER" \
            --cycle "$CYCLE_M15" \
            --hours 1 \
            --highres-geo \
            --fetch-obs \
            --fetch-radar \
            --out-dir "$CASE_2045Z" \
            2>&1 | tee "${OUT_ROOT}/prep_2045z.log"
    fi

    SPINUP_2030_ARGS=(
        run
        --config "$CONFIG_FILE"
        --init "${CASE_2030Z}/echo_init.nc"
        --lbc "${CASE_2030Z}/echo_lbc.nc"
        --n-ens "$N_ENS"
        --minutes 15
        --out-interval 900
        --members-mode none
        --out "${RESTART_DIR}/spinup_2030z.nc"
        --restart-out "${RESTART_DIR}/restart_2045z.nc"
    )
    [ -s "${CASE_2030Z}/echo_obs.csv" ] && SPINUP_2030_ARGS+=(--obs "${CASE_2030Z}/echo_obs.csv")
    [ -s "${CASE_2030Z}/mrms_goes.nc" ] && SPINUP_2030_ARGS+=(--mrms-goes "${CASE_2030Z}/mrms_goes.nc")

    echo ""
    echo "[Run C / Cycle 1] Cold-start spin-up ${CYCLE_M30} -> ${CYCLE_M15} (15 min)..."
    ECHO_GALE_PROFILE=1 "$ECHO_BIN" "${SPINUP_2030_ARGS[@]}" 2>&1 | tee "${OUT_ROOT}/run_c_spinup_2030z.log"

    SPINUP_2045_ARGS=(
        run
        --config "$CONFIG_FILE"
        --init "${CASE_2045Z}/echo_init.nc"
        --lbc "${CASE_2045Z}/echo_lbc.nc"
        --restart-in "${RESTART_DIR}/restart_2045z.nc"
        --n-ens "$N_ENS"
        --minutes 15
        --out-interval 900
        --members-mode none
        --out "${RESTART_DIR}/spinup_2045z.nc"
        --restart-out "${RESTART_DIR}/restart_2100z.nc"
    )
    [ -s "${CASE_2045Z}/echo_obs.csv" ] && SPINUP_2045_ARGS+=(--obs "${CASE_2045Z}/echo_obs.csv")
    [ -s "${CASE_2045Z}/mrms_goes.nc" ] && SPINUP_2045_ARGS+=(--mrms-goes "${CASE_2045Z}/mrms_goes.nc")

    echo ""
    echo "[Run C / Cycle 2] Warm-cycle spin-up ${CYCLE_M15} -> ${CYCLE} (15 min)..."
    ECHO_GALE_PROFILE=1 "$ECHO_BIN" "${SPINUP_2045_ARGS[@]}" 2>&1 | tee "${OUT_ROOT}/run_c_spinup_2045z.log"

    echo ""
    echo "[Run C / Forecast] Warm-cycled 21:00Z + MM-LETKF + MRMS/GOES + Gridded DA -> ${GDA_CYCLED_NC}"
    ECHO_GALE_PROFILE=1 "$ECHO_BIN" \
        "${COMMON_21Z_ARGS[@]}" \
        --restart-in "${RESTART_DIR}/restart_2100z.nc" \
        "${RADAR_21Z_ARGS[@]}" \
        --out "$GDA_CYCLED_NC" \
        2>&1 | tee "${OUT_ROOT}/run_c_gda_cycled.log"
fi

# 5. Surface obs verification (+0h analysis & spread check across A/B/C)
if [ -s "${CASE_21Z}/echo_obs.csv" ]; then
    echo ""
    echo "[Verify] Running blind-holdout surface verification (T2m/Q2m/U10m/V10m/wind10m)..."
    for tag_pair in "ctrl:${CTRL_NC}" "gda_cold:${GDA_COLD_NC}" "gda_cycled:${GDA_CYCLED_NC}"; do
        tag="${tag_pair%%:*}"
        nc_p="${tag_pair#*:}"
        if [ -s "$nc_p" ]; then
            python3 prep/verify.py \
                --forecast "$nc_p" \
                --obs "${CASE_21Z}/echo_obs.csv" \
                --lead-hours 0 \
                2>&1 | tee "${OUT_ROOT}/verify_sfc_${tag}.log" || true
        fi
    done
fi

# 6. Head-to-head MRMS vs. Control vs. Gridded DA (Cold & Cycled) vs. HRRR (PMM + 40 km NMEP)
echo ""
echo "[Verify] Running MRMS/HRRR reflectivity scorecards (Mean + PMM + 40 km NMEP) & 15-min MP4 export..."
if [ -s "$CTRL_NC" ] && [ -s "$GDA_COLD_NC" ]; then
    python3 prep/compare_mrms_hrrr.py \
        --forecast "$CTRL_NC" \
        --forecast-radar "$GDA_COLD_NC" \
        --radar-label "ECHO 2 km (Cold GDA)" \
        --stem compare_mrms_hrrr_ab_cold \
        --out-dir "$VIZ_DIR" \
        --leads auto \
        --max-lead-h "$HOURS" \
        --eval-leads "0,1,2,3,4,5,6" \
        --format mp4 \
        --ne-cache "${WORKDIR}/prep/.ne50m_cache" \
        2>&1 | tee "${OUT_ROOT}/compare_ab_cold_mrms.log" || echo "WARNING: compare_mrms_hrrr.py (A vs B) returned non-zero"
fi

if [ -s "$CTRL_NC" ] && [ -s "$GDA_CYCLED_NC" ]; then
    python3 prep/compare_mrms_hrrr.py \
        --forecast "$CTRL_NC" \
        --forecast-radar "$GDA_CYCLED_NC" \
        --radar-label "ECHO 2 km (Cycled GDA)" \
        --stem compare_mrms_hrrr_ac_cycled \
        --out-dir "$VIZ_DIR" \
        --leads auto \
        --max-lead-h "$HOURS" \
        --eval-leads "0,1,2,3,4,5,6" \
        --format mp4 \
        --ne-cache "${WORKDIR}/prep/.ne50m_cache" \
        2>&1 | tee "${OUT_ROOT}/compare_ac_cycled_mrms.log" || echo "WARNING: compare_mrms_hrrr.py (A vs C) returned non-zero"
fi

if [ "$EXPORT_MP4" = "1" ]; then
    [ -s "$CTRL_NC" ] && python3 prep/make_gifs.py --forecast "$CTRL_NC" --out-dir "${VIZ_DIR}/ctrl" --format mp4 --prefix sp2km_ctrl --ne-cache "${WORKDIR}/prep/.ne50m_cache"
    [ -s "$GDA_COLD_NC" ] && python3 prep/make_gifs.py --forecast "$GDA_COLD_NC" --out-dir "${VIZ_DIR}/gda_cold" --format mp4 --prefix sp2km_gda_cold --ne-cache "${WORKDIR}/prep/.ne50m_cache"
    [ -s "$GDA_CYCLED_NC" ] && python3 prep/make_gifs.py --forecast "$GDA_CYCLED_NC" --out-dir "${VIZ_DIR}/gda_cycled" --format mp4 --prefix sp2km_gda_cycled --ne-cache "${WORKDIR}/prep/.ne50m_cache"
fi

echo ""
echo "[Done] 3-Way A/B/C Gridded DA ensemble experiment complete -> ${OUT_ROOT}"
