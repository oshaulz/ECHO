#!/usr/bin/env bash
# Turnkey NVIDIA CUDA build, verification, compute-sanitizer, and roofline harness for ECHO (ECHO-GALE).
# Works out of the box on Google Colab (T4 / L4 / A100 / H100), NVIDIA H100 MIG,
# and Linux CUDA workstations.
#
# Usage:
#   bash scripts/build_and_bench_cuda.sh              # Default: cuda-release (ECHO-GALE + FP64 solver)
#   bash scripts/build_and_bench_cuda.sh cuda-lean    # Lean BF16 storage + CUDA Graphs
#   bash scripts/build_and_bench_cuda.sh cuda-mpi     # Multi-GPU CUDA + GPU-Aware MPI
set -euo pipefail

PRESET="${1:-cuda-release}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "====================================================================="
echo "  ECHO (ECHO-GALE) CUDA Build, Gate Suite & Roofline Harness (${PRESET})"
echo "====================================================================="

# 1. Detect GPU and map to exact Kokkos architecture flag
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs || echo "Unknown")
CC_RAW=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:]' || echo "8.0")
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]' || echo "0")
echo "Detected GPU : ${GPU_NAME} (CC ${CC_RAW}, ${VRAM_MB} MB VRAM)"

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
    *)    echo "Unknown compute capability ${CC_RAW}; defaulting to AMPERE80" ;;
esac
echo "Kokkos Arch  : ${KOKKOS_ARCH_FLAG}"

# 2. Ensure Kokkos 5.3.0 is vendored
if [ ! -f "third_party/kokkos/CMakeLists.txt" ]; then
    echo "Cloning Kokkos 5.3.0..."
    mkdir -p third_party
    git clone --depth 1 --branch 5.3.0 https://github.com/kokkos/kokkos.git third_party/kokkos
fi

# 3. Install NetCDF-C on Debian/Ubuntu/Colab if missing (non-fatal if no sudo/root)
if ! ldconfig -p 2>/dev/null | grep -q libnetcdf; then
    if [ "$(id -u)" -eq 0 ] && command -v apt-get >/dev/null 2>&1; then
        echo "Installing libnetcdf-dev for CF-1.10 NetCDF-4 I/O..."
        apt-get update -qq && apt-get install -y -qq libnetcdf-dev cmake ninja-build >/dev/null
    fi
fi

# 4. Configure & build with Kokkos nvcc_wrapper
NVCC_WRAPPER="${ROOT_DIR}/third_party/kokkos/bin/nvcc_wrapper"
chmod +x "$NVCC_WRAPPER"

echo "Configuring CMake preset '${PRESET}'..."
cmake --preset "${PRESET}" \
    -DCMAKE_CXX_COMPILER="${NVCC_WRAPPER}" \
    "${KOKKOS_ARCH_FLAG}"

NPROC=$(nproc 2>/dev/null || echo 4)
echo "Building ECHO CUDA targets (-j ${NPROC})..."
cmake --build --preset "${PRESET}" -j "${NPROC}"

# 5. CLI & hrrr_hrdps_2km config audit
echo ""
echo "Auditing ECHO presets & continental hrrr_hrdps_2km.toml VRAM budget..."
"./build/${PRESET}/echo" info
"./build/${PRESET}/echo" config-check --config configs/hrrr_hrdps_2km.toml

# 6. Run live CUDA smoke test (wrapped in compute-sanitizer if available)
echo ""
if command -v compute-sanitizer >/dev/null 2>&1; then
    echo "Running CUDA compute-sanitizer --tool memcheck on ECHO-GALE smoke test..."
    compute-sanitizer --tool memcheck --error-exitcode 1 "./build/${PRESET}/echo" smoke
else
    echo "compute-sanitizer not found; running ECHO-GALE smoke test directly..."
    "./build/${PRESET}/echo" smoke
fi

# 7. Run all 17 CTest gates (incl. bench_gale_2d, bench_gale_3d, bench_gale_gate2, test_gale_e2e)
echo ""
echo "Running full 17-test ECHO verification suite on ${GPU_NAME}..."
ctest --test-dir "build/${PRESET}" --output-on-failure

# 8. Run GPU ensemble throughput & roofline benchmark
echo ""
echo "Running GPU Batched Ensemble Throughput Benchmark..."
"./build/${PRESET}/bench_perf"

echo ""
echo "Done! ECHO (ECHO-GALE) executable ready at: build/${PRESET}/echo"
