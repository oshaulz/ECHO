#!/usr/bin/env bash
# Turnkey Google Colab (G4 Blackwell 96 GB / H100 80 GB / A100 / L4) setup,
# offline static-geo restore, CUDA build, and 18/18 CTest verification for ECHO.
#
# Configurable environment variables:
#   REPO_URL          (default: https://github.com/oshaulz/ECHO.git)
#   BRANCH            (default: perf-improvements)
#   WORKDIR           (default: /content/ECHO)
#   STATIC_BUNDLE_DIR (default: /content/drive/MyDrive/ECHO)
#   PRESET            (default: cuda-release)
#   RUN_CTEST         (default: 1; set 0 to build without running full CTest/bench)
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/oshaulz/ECHO.git}"
BRANCH="${BRANCH:-perf-improvements}"
WORKDIR="${WORKDIR:-/content/ECHO}"
STATIC_BUNDLE_DIR="${STATIC_BUNDLE_DIR:-/content/drive/MyDrive/ECHO}"
PRESET="${PRESET:-cuda-lean}"
RUN_CTEST="${RUN_CTEST:-1}"

echo "====================================================================="
echo "  ECHO Colab CUDA Setup & Offline Static-Geo Restore"
echo "====================================================================="
echo "  REPO_URL          : ${REPO_URL}"
echo "  BRANCH            : ${BRANCH}"
echo "  WORKDIR           : ${WORKDIR}"
echo "  STATIC_BUNDLE_DIR : ${STATIC_BUNDLE_DIR}"
echo "  PRESET            : ${PRESET}"
echo "  RUN_CTEST         : ${RUN_CTEST}"
echo "====================================================================="

# 1. Inspect GPU & CUDA toolchain
echo ""
echo "[1/5] GPU & CUDA Toolchain"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
else
    echo "WARNING: nvidia-smi not found (no GPU attached?)"
fi
if command -v nvcc >/dev/null 2>&1; then
    nvcc --version | tail -n 2
else
    echo "WARNING: nvcc not found on PATH"
fi

# 2. Install system packages (NetCDF4, ecCodes, CMake, Ninja, FFmpeg for H.264 MP4 export)
echo ""
echo "[2/5] System Dependencies"
if command -v apt-get >/dev/null 2>&1; then
    SUDO=""
    if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
        SUDO="sudo"
    fi
    if [ "$(id -u)" -eq 0 ] || [ -n "$SUDO" ]; then
        $SUDO apt-get update -qq || echo "  Note: apt-get update hit an unrelated mirror warning (continuing)"
        $SUDO apt-get install -y -qq libnetcdf-dev libeccodes-dev libeccodes-tools cmake ninja-build ffmpeg >/dev/null
        echo "  Installed/verified: libnetcdf-dev libeccodes-dev libeccodes-tools cmake ninja-build ffmpeg"
    else
        echo "  Non-root without sudo; skipping apt-get install"
    fi
fi
# Ensure CMake >= 3.24 (CMakeLists.txt minimum; Ubuntu 22.04 apt ships 3.22)
if ! python3 -c 'import re, subprocess, sys; m = re.search(r"(\d+)\.(\d+)", subprocess.check_output(["cmake", "--version"], text=True)); sys.exit(0 if (m and (int(m.group(1)), int(m.group(2))) >= (3, 24)) else 1)'; then
    echo "  Upgrading CMake via pip (>= 3.28 required for ECHO v5.3)..."
    pip install -q "cmake>=3.28"
fi
echo "  $(cmake --version | head -n 1)"
command -v ffmpeg >/dev/null 2>&1 && ffmpeg -version | head -n 1 || echo "  Note: system ffmpeg absent; will rely on imageio-ffmpeg"

# 3. Clone or update ECHO repo & checkout requested branch
echo ""
echo "[3/5] Repository Sync (${WORKDIR} @ ${BRANCH})"
if [ -d "${WORKDIR}/.git" ]; then
    cd "$WORKDIR"
    git fetch --all --prune
    if git show-ref --verify --quiet "refs/heads/${BRANCH}"; then
        git checkout "$BRANCH"
        git pull --ff-only origin "$BRANCH" || true
    elif git show-ref --verify --quiet "refs/remotes/origin/${BRANCH}"; then
        git checkout -b "$BRANCH" "origin/${BRANCH}"
    else
        echo "  Branch '${BRANCH}' not found on origin; staying on $(git rev-parse --abbrev-ref HEAD)"
    fi
else
    mkdir -p "$(dirname "$WORKDIR")"
    if ! git clone --branch "$BRANCH" "$REPO_URL" "$WORKDIR"; then
        echo "  Branch '${BRANCH}' not yet on remote; cloning default branch..."
        git clone "$REPO_URL" "$WORKDIR"
    fi
    cd "$WORKDIR"
fi
echo "  HEAD: $(git log -n 1 --oneline)"

# Install Python prep/viz dependencies
echo "  Installing Python dependencies..."
pip install -q --upgrade pip >/dev/null 2>&1 || true
if [ -f "prep/requirements.txt" ]; then
    pip install -q -r prep/requirements.txt
fi
pip install -q cfgrib eccodes scipy tifffile imageio-ffmpeg

# 4. Zero-anti-bot offline static geo restore (EarthEnv landcover + Natural Earth 50m)
echo ""
echo "[4/5] Offline Static-Geo Restore (Zero EarthEnv HTTP Scraping)"
mkdir -p "${WORKDIR}/static_geo" "${WORKDIR}/prep/.ne50m_cache" "${WORKDIR}/prep/.static_geo"

SEARCH_DIRS=("$STATIC_BUNDLE_DIR" "/content" "/content/colab_bundle" "${WORKDIR}/colab_bundle")

# 4a. Extract full 1 km or compact 2 km tarball if present (only static_geo/ and prep/.ne50m_cache/)
restore_tarball() {
    local tb="$1"
    echo "  Extracting offline bundle: ${tb}"
    local tmp_ext
    tmp_ext="$(mktemp -d)"
    tar -xzf "$tb" -C "$tmp_ext"
    if [ -f "${tmp_ext}/static_geo/na_landcover_1km.npz" ]; then
        cp -f "${tmp_ext}/static_geo/na_landcover_1km.npz" "${WORKDIR}/static_geo/na_landcover_1km.npz"
    elif [ -f "${tmp_ext}/static_geo/na_landcover_2km.npz" ] && [ ! -f "${WORKDIR}/static_geo/na_landcover_1km.npz" ]; then
        cp -f "${tmp_ext}/static_geo/na_landcover_2km.npz" "${WORKDIR}/static_geo/na_landcover_2km.npz"
        ln -sfn "${WORKDIR}/static_geo/na_landcover_2km.npz" "${WORKDIR}/static_geo/na_landcover_1km.npz"
    fi
    if [ -d "${tmp_ext}/prep/.ne50m_cache" ]; then
        cp -f "${tmp_ext}/prep/.ne50m_cache/"*.geojson "${WORKDIR}/prep/.ne50m_cache/" 2>/dev/null || true
    fi
    if [ -d "${tmp_ext}/prep/.static_geo" ]; then
        cp -rf "${tmp_ext}/prep/.static_geo/." "${WORKDIR}/prep/.static_geo/" 2>/dev/null || true
    fi
    rm -rf "$tmp_ext"
}

if [ ! -s "${WORKDIR}/static_geo/na_landcover_1km.npz" ] || [ -z "$(ls -A "${WORKDIR}/prep/.ne50m_cache/"*.geojson 2>/dev/null || true)" ]; then
    # Prefer full 1 km bundle first, then compact 2 km bundle
    for tb_name in "echo_colab_static_bundle.tar.gz" "echo_colab_static_bundle_2km.tar.gz"; do
        for d in "${SEARCH_DIRS[@]}"; do
            if [ -n "$d" ] && [ -f "${d}/${tb_name}" ]; then
                restore_tarball "${d}/${tb_name}"
                break 2
            fi
        done
    done
fi

# 4b. Check standalone na_landcover_1km.npz / na_landcover_2km.npz
if [ ! -s "${WORKDIR}/static_geo/na_landcover_1km.npz" ]; then
    for d in "${SEARCH_DIRS[@]}"; do
        [ -n "$d" ] || continue
        for cand in "${d}/na_landcover_1km.npz" "${d}/static_geo/na_landcover_1km.npz"; do
            if [ -s "$cand" ]; then
                echo "  Restoring 1 km EarthEnv LUT from ${cand}"
                cp -f "$cand" "${WORKDIR}/static_geo/na_landcover_1km.npz"
                break 2
            fi
        done
    done
fi

if [ ! -s "${WORKDIR}/static_geo/na_landcover_1km.npz" ]; then
    for d in "${SEARCH_DIRS[@]}"; do
        [ -n "$d" ] || continue
        for cand in "${d}/na_landcover_2km.npz" "${d}/static_geo/na_landcover_2km.npz"; do
            if [ -s "$cand" ]; then
                echo "  Restoring 2 km compact EarthEnv LUT from ${cand} -> static_geo/na_landcover_1km.npz"
                cp -f "$cand" "${WORKDIR}/static_geo/na_landcover_2km.npz"
                ln -sfn "${WORKDIR}/static_geo/na_landcover_2km.npz" "${WORKDIR}/static_geo/na_landcover_1km.npz"
                break 2
            fi
        done
    done
fi

# 4c. If raw consensus_full_class_*.tif exist locally/on Drive, bake them offline
if [ ! -s "${WORKDIR}/static_geo/na_landcover_1km.npz" ]; then
    for d in "${SEARCH_DIRS[@]}" "${WORKDIR}/static_geo/earthenv_1km" "${STATIC_BUNDLE_DIR}/earthenv_1km" "/content/earthenv_1km"; do
        [ -n "$d" ] && [ -d "$d" ] || continue
        n_tifs=$(ls "$d"/consensus_full_class_*.tif "$d"/consensus_full_class_*.tiff 2>/dev/null | wc -l | tr -d '[:space:]')
        if [ "${n_tifs:-0}" -ge 6 ]; then
            echo "  Found ${n_tifs} EarthEnv GeoTIFFs in ${d}; baking offline into static_geo/na_landcover_1km.npz..."
            python3 "${WORKDIR}/prep/static_geo.py" --bake-earthenv "$d" --out "${WORKDIR}/static_geo/na_landcover_1km.npz"
            break
        fi
    done
fi

# 4d. Check standalone ne50m_cache / static_geo_cache folders
for d in "${SEARCH_DIRS[@]}"; do
    [ -n "$d" ] || continue
    for nd in "${d}/ne50m_cache" "${d}/.ne50m_cache" "${d}/prep/.ne50m_cache"; do
        if [ -d "$nd" ] && [ -n "$(ls -A "$nd"/*.geojson 2>/dev/null || true)" ]; then
            cp -f "$nd"/*.geojson "${WORKDIR}/prep/.ne50m_cache/" 2>/dev/null || true
        fi
    done
    for sd in "${d}/static_geo_cache" "${d}/.static_geo" "${d}/prep/.static_geo"; do
        if [ -d "$sd" ]; then
            cp -rf "$sd/." "${WORKDIR}/prep/.static_geo/" 2>/dev/null || true
        fi
    done
done

# Verify restored offline static geo (no HTTP downloads!)
if [ -s "${WORKDIR}/static_geo/na_landcover_1km.npz" ]; then
    python3 - "${WORKDIR}/static_geo/na_landcover_1km.npz" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path("prep").resolve()))
from static_geo import _decode_landcover_npz
lc = _decode_landcover_npz(Path(sys.argv[1]))
print(f"  [OK] Offline EarthEnv LUT ready: mode={lc['mode']}, shape=({len(lc['lat'])}, {len(lc['lon'])})")
PY
else
    echo "  WARNING: na_landcover_1km.npz not found in ${STATIC_BUNDLE_DIR} or /content."
    echo "           Upload echo_colab_static_bundle.tar.gz (or _2km.tar.gz) to avoid GFS MODIS fallback."
fi
N_GEO=$(ls "${WORKDIR}/prep/.ne50m_cache/"*.geojson 2>/dev/null | wc -l | tr -d '[:space:]')
echo "  [OK] Natural Earth 50m vector cache: ${N_GEO} GeoJSON files in prep/.ne50m_cache/"

# 5. CUDA Build (+ optional 18/18 CTest gate suite)
echo ""
echo "[5/5] CUDA Build & Verification (${PRESET}, RUN_CTEST=${RUN_CTEST})"
cd "$WORKDIR"
if [ "$RUN_CTEST" = "1" ]; then
    bash scripts/build_and_bench_cuda.sh "$PRESET"
else
    CC_RAW=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || echo "8.0")
    KOKKOS_ARCH_FLAG="-DKokkos_ARCH_AMPERE80=ON"
    case "$CC_RAW" in
        7.0*) KOKKOS_ARCH_FLAG="-DKokkos_ARCH_VOLTA70=ON" ;;
        7.5*) KOKKOS_ARCH_FLAG="-DKokkos_ARCH_TURING75=ON" ;;
        8.0*) KOKKOS_ARCH_FLAG="-DKokkos_ARCH_AMPERE80=ON" ;;
        8.6*) KOKKOS_ARCH_FLAG="-DKokkos_ARCH_AMPERE86=ON" ;;
        8.7*) KOKKOS_ARCH_FLAG="-DKokkos_ARCH_AMPERE87=ON" ;;
        8.9*) KOKKOS_ARCH_FLAG="-DKokkos_ARCH_ADA89=ON" ;;
        9.0*) KOKKOS_ARCH_FLAG="-DKokkos_ARCH_HOPPER90=ON" ;;
        10.*) KOKKOS_ARCH_FLAG="-DKokkos_ARCH_BLACKWELL100=ON" ;;
        12.*) KOKKOS_ARCH_FLAG="-DKokkos_ARCH_BLACKWELL120=ON" ;;
        *)    echo "  Unknown CC ${CC_RAW}; defaulting to AMPERE80" ;;
    esac
    if [ ! -f "third_party/kokkos/CMakeLists.txt" ]; then
        mkdir -p third_party
        git clone --depth 1 --branch 5.3.0 https://github.com/kokkos/kokkos.git third_party/kokkos
    fi
    NVCC_WRAPPER="${WORKDIR}/third_party/kokkos/bin/nvcc_wrapper"
    chmod +x "$NVCC_WRAPPER"
    cmake --preset "$PRESET" -DCMAKE_CXX_COMPILER="$NVCC_WRAPPER" "$KOKKOS_ARCH_FLAG"
    NPROC=$(nproc 2>/dev/null || echo 4)
    cmake --build --preset "$PRESET" -j "$NPROC"
    "./build/${PRESET}/echo" info
    "./build/${PRESET}/echo" config-check --config configs/hrrr_hrdps_2km.toml
fi

echo ""
echo "[colab-setup] Complete! Binary ready at: ${WORKDIR}/build/${PRESET}/echo"
