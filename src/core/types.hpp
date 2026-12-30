#pragma once

#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#if defined(KOKKOS_ENABLE_CUDA) && defined(__CUDACC__)
#include <cuda_bf16.h>
#endif

#define ECHO_INLINE KOKKOS_INLINE_FUNCTION

namespace echo {

// Primary prognostic field precision (FP32 for 2x GPU memory bandwidth & Metal compatibility)
using Real = float;

// Guaranteed 2-byte IEEE-754 BFloat16 storage type (same 8-bit exponent range as FP32: 1e-38..3e38).
// Uses single-cycle hardware __nv_bfloat16 on CUDA Ampere/Ada/Hopper/Blackwell (sm_80+) and
// exact round-to-nearest-even bit-packing on CPU/other backends.
struct BFloat16 {
    uint16_t bits = 0;

    BFloat16() = default;

    ECHO_INLINE explicit BFloat16(float f) {
#if defined(KOKKOS_ENABLE_CUDA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        __nv_bfloat16 bf = __float2bfloat16_rn(f);
        bits = static_cast<uint16_t>(__bfloat16_as_ushort(bf));
#else
        const uint32_t u = Kokkos::bit_cast<uint32_t>(f);
        // Exact IEEE-754 round-to-nearest-even (preserving NaN)
        if ((u & 0x7fffffffu) > 0x7f800000u) {
            bits = static_cast<uint16_t>((u >> 16) | 0x0040u);
        } else {
            uint32_t lsb = (u >> 16) & 1u;
            uint32_t rounding_bias = 0x7fffu + lsb;
            bits = static_cast<uint16_t>((u + rounding_bias) >> 16);
        }
#endif
    }

    ECHO_INLINE explicit BFloat16(double d) : BFloat16(static_cast<float>(d)) {}

    ECHO_INLINE operator float() const {
#if defined(KOKKOS_ENABLE_CUDA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        __nv_bfloat16 bf = __ushort_as_bfloat16(bits);
        return __bfloat162float(bf);
#else
        const uint32_t u = static_cast<uint32_t>(bits) << 16;
        return Kokkos::bit_cast<float>(u);
#endif
    }

    ECHO_INLINE BFloat16& operator=(float f) {
        *this = BFloat16(f);
        return *this;
    }

    ECHO_INLINE BFloat16& operator+=(float rhs) {
        *this = BFloat16(static_cast<float>(*this) + rhs);
        return *this;
    }

    ECHO_INLINE BFloat16& operator-=(float rhs) {
        *this = BFloat16(static_cast<float>(*this) - rhs);
        return *this;
    }
};
static_assert(sizeof(BFloat16) == 2, "echo::BFloat16 must be exactly 2 bytes");

// Lean storage precision for slow tendencies, turbulence diagnostics, and optional hydrometeors:
// FP32 by default; 2-byte BFloat16 when ECHO_USE_BF16_STORAGE=1 (compute always stays in FP32/FP64).
#if defined(ECHO_USE_BF16_STORAGE) && (ECHO_USE_BF16_STORAGE == 1)
using StorageReal = BFloat16;
#else
using StorageReal = Real;
#endif

// Vertical solver & hydrostatic reference precision (FP64 on CPU/CUDA/ROCm, FP32 on Metal)
#if defined(ECHO_USE_FP64_SOLVER) && (ECHO_USE_FP64_SOLVER == 1)
using SolverReal = double;
#else
using SolverReal = float;
#endif

// Kokkos execution and memory spaces
using ExecSpace = Kokkos::DefaultExecutionSpace;
using MemSpace = ExecSpace::memory_space;
using HostExecSpace = Kokkos::DefaultHostExecutionSpace;
using HostMemSpace = Kokkos::HostSpace;

// LayoutRight keeps the last index (i / x-direction) contiguous in memory:
//  - 100% coalesced 128-byte warp reads/writes on CUDA/ROCm across horizontal stencils AND vertical columns
//  - 100% SIMD auto-vectorization (NEON/AVX) on CPU OpenMP
using Layout = Kokkos::LayoutRight;

template <typename T = Real>
using View1D = Kokkos::View<T*, Layout, MemSpace>;

template <typename T = Real>
using View2D = Kokkos::View<T**, Layout, MemSpace>;

template <typename T = Real>
using View3D = Kokkos::View<T***, Layout, MemSpace>;

template <typename T = Real>
using View4D = Kokkos::View<T****, Layout, MemSpace>;

// Performance-tuned non-aliasing & read-only texture-cache (__ldg on CUDA) View aliases
template <typename T = Real>
using View3DRestrict = Kokkos::View<T***, Layout, MemSpace, Kokkos::MemoryTraits<Kokkos::Restrict>>;

template <typename T = Real>
using View4DRestrict = Kokkos::View<T****, Layout, MemSpace, Kokkos::MemoryTraits<Kokkos::Restrict>>;

template <typename T = Real>
using ConstView3DRandom = Kokkos::View<const T***, Layout, MemSpace, Kokkos::MemoryTraits<Kokkos::RandomAccess>>;

// Warp-coalesced LayoutRight MDRangePolicy helpers: explicit Iterate::Right + {1,1,4,32} / {1,4,32}
// tiles on GPU so threadIdx.x maps strictly to the contiguous last index (i / x-direction)!
// (Kokkos CUDA defaults Rank<N> to Iterate::Left, which maps threadIdx.x to dim 0 -> 87.5% idle warps!)
using Policy3DRight = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;
using Policy4DRight = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<4, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;

inline Policy4DRight
make_policy_4d(const Kokkos::Array<int, 4>& lo, const Kokkos::Array<int, 4>& hi) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    return Policy4DRight(lo, hi, {1, 1, 4, 32});
#else
    return Policy4DRight(lo, hi);
#endif
}

inline Policy3DRight
make_policy_3d(const Kokkos::Array<int, 3>& lo, const Kokkos::Array<int, 3>& hi) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    return Policy3DRight(lo, hi, {1, 4, 32});
#else
    return Policy3DRight(lo, hi);
#endif
}

template <typename T = Real>
using HostView1D = typename View1D<T>::host_mirror_type;

template <typename T = Real>
using HostView2D = typename View2D<T>::host_mirror_type;

template <typename T = Real>
using HostView3D = typename View3D<T>::host_mirror_type;

template <typename T = Real>
using HostView4D = typename View4D<T>::host_mirror_type;

// Physical constants (SI units, WMO/CM1 standard)
namespace phys {
inline constexpr double g       = 9.80665;        // Gravitational acceleration [m s^-2]
inline constexpr double Rd      = 287.05;         // Dry air gas constant [J kg^-1 K^-1]
inline constexpr double Rv      = 461.50;         // Water vapor gas constant [J kg^-1 K^-1]
inline constexpr double cp      = 1004.5;         // Specific heat of dry air at constant p [J kg^-1 K^-1]
inline constexpr double cv      = cp - Rd;        // Specific heat at constant volume [717.45 J kg^-1 K^-1]
inline constexpr double gamma   = cp / cv;        // Ratio of specific heats (~1.4001)
inline constexpr double Rd_cp   = Rd / cp;        // Poisson constant (~0.28576)
inline constexpr double Rd_cv   = Rd / cv;        // Rd / cv (~0.40010)
inline constexpr double cv_Rd   = cv / Rd;        // cv / Rd (~2.4994)
inline constexpr double eps_v   = Rd / Rv;        // Molecular weight ratio (~0.62199)
inline constexpr double rv_rd_m1 = (Rv / Rd) - 1.0; // Virtual temperature factor (~0.60773)
inline constexpr double p0      = 100000.0;       // Reference surface pressure [Pa]
inline constexpr double T0      = 273.15;         // Triple point temperature [K]
inline constexpr double Lv      = 2.501e6;        // Latent heat of vaporization [J kg^-1]
inline constexpr double Lf      = 3.337e5;        // Latent heat of fusion [J kg^-1]
inline constexpr double Ls      = Lv + Lf;        // Latent heat of sublimation [J kg^-1]
inline constexpr double rho_w   = 1000.0;         // Liquid water density [kg m^-3]
inline constexpr double rho_i   = 917.0;          // Pure solid ice density [kg m^-3]
inline constexpr double omega_e = 7.2921159e-5;   // Earth angular velocity [rad s^-1]
inline constexpr double R_earth = 6371229.0;      // Mean Earth radius [m]
inline constexpr double pi_num  = 3.14159265358979323846;
}  // namespace phys

// Horizontal boundary condition types
enum class BoundaryType : int {
    Periodic = 0,
    Open     = 1,  // Zero-gradient / radiative outflow
    Davies   = 2   // Lateral relaxation sponge toward external RDPS/RAP/RRFS LBCs
};

// Grid and domain configuration
struct GridConfig {
    int nx = 64;             // Interior cells in x
    int ny = 64;             // Interior cells in y
    int nz = 50;             // Vertical full-levels
    int ng = 3;              // Horizontal ghost cells (3 supports 5th-order WENO5)
    int n_ens = 1;           // Batched ensemble member count

    double dx = 2000.0;      // Horizontal grid spacing x [m] (default 2 km)
    double dy = 2000.0;      // Horizontal grid spacing y [m] (default 2 km)
    double z_top = 20000.0;  // Model top height [m]

    // Vertical stretching (z_stretch = 1.0 gives uniform levels; > 1.0 clusters levels near ground)
    double dz_stretch = 1.0;

    // GEM/HRDPS-style variable-resolution horizontal stretching
    // Uniform fine (dx, dy) in the interior core_frac, smoothly C^2-stretching to outer_stretch_ratio*(dx, dy)
    bool enable_horiz_stretch = false;
    double core_frac_x = 0.50;
    double core_frac_y = 0.50;
    double outer_stretch_ratio = 3.0;

    // SLEVE terrain-following decay scales [m]
    double sleve_s1 = 12000.0;  // Large-scale terrain decay scale
    double sleve_s2 = 4000.0;   // Small-scale terrain decay scale

    // Horizontal boundary conditions
    BoundaryType bc_x = BoundaryType::Periodic;
    BoundaryType bc_y = BoundaryType::Periodic;

    // Map projection & Coriolis (default: Greater Great Lakes Chicago -> Quebec City LCC)
    bool enable_coriolis = false;
    bool enable_map_factors = false;
    double ref_lat = 44.5;    // Domain center latitude [deg N]
    double ref_lon = -79.5;   // Domain center longitude [deg E]
    double truelat1 = 42.0;   // LCC standard parallel 1 [deg N]
    double truelat2 = 47.0;   // LCC standard parallel 2 [deg N]

    // Convenience preset for the operational Greater Great Lakes 2 km domain (Chicago to Quebec City)
    static GridConfig great_lakes_2km(int ensemble_members = 16) {
        GridConfig cfg;
        cfg.nx = 720;         // 1440 km E-W (Chicago ~87.6W to Quebec City ~71.2W + buffer)
        cfg.ny = 480;         //  960 km N-S (~39.5N to ~48.5N)
        cfg.nz = 60;
        cfg.ng = 3;
        cfg.n_ens = ensemble_members;
        cfg.dx = 2000.0;
        cfg.dy = 2000.0;
        cfg.z_top = 20000.0;
        cfg.dz_stretch = 2.2;
        cfg.sleve_s1 = 12000.0;
        cfg.sleve_s2 = 3500.0;
        cfg.bc_x = BoundaryType::Davies;
        cfg.bc_y = BoundaryType::Davies;
        cfg.enable_coriolis = true;
        cfg.enable_map_factors = true;
        cfg.ref_lat = 44.5;
        cfg.ref_lon = -79.5;
        cfg.truelat1 = 42.0;
        cfg.truelat2 = 47.0;
        return cfg;
    }

    // Variable-resolution GEM/HRDPS-style North America domain:
    // Uniform 2 km Great Lakes core smoothly C^2-stretched to 7 km outer wings (~2200 km x 1500 km, zero nest boundaries!)
    static GridConfig north_america_stretched_gl2km(int ensemble_members = 16) {
        GridConfig cfg = great_lakes_2km(ensemble_members);
        cfg.nx = 640;
        cfg.ny = 440;
        cfg.enable_horiz_stretch = true;
        cfg.core_frac_x = 0.55;
        cfg.core_frac_y = 0.55;
        cfg.outer_stretch_ratio = 3.5;  // 2.0 km core -> 7.0 km outer domain
        return cfg;
    }

    // North America C^2 stretched continental domain (9,662 x 8,413 km, ~0.2N -> 81.8N):
    // Uniform 6.0 km core across CONUS + Canada (4,440 x 3,696 km) stretching smoothly to 12.0 km
    // in the outer Arctic/Caribbean/ocean wings; driven on the outer rim by ECCC GDPS 10.0.0.
    static GridConfig north_america_6to12km(int ensemble_members = 1) {
        GridConfig cfg;
        cfg.nx = 1320;
        cfg.ny = 1140;
        cfg.nz = 60;
        cfg.ng = 3;
        cfg.n_ens = ensemble_members;
        cfg.dx = 6000.0;
        cfg.dy = 6000.0;
        cfg.z_top = 22000.0;
        cfg.dz_stretch = 2.2;
        cfg.enable_horiz_stretch = true;
        cfg.core_frac_x = 0.56;
        cfg.core_frac_y = 0.54;
        cfg.outer_stretch_ratio = 2.0;  // 6.0 km uniform core -> 12.0 km outer wings
        cfg.sleve_s1 = 12000.0;
        cfg.sleve_s2 = 3500.0;
        cfg.bc_x = BoundaryType::Davies;
        cfg.bc_y = BoundaryType::Davies;
        cfg.enable_coriolis = true;
        cfg.enable_map_factors = true;
        cfg.ref_lat = 46.0;
        cfg.ref_lon = -96.0;
        cfg.truelat1 = 25.0;
        cfg.truelat2 = 62.0;
        return cfg;
    }

    // Continental HRRR + HRDPS unified 2 km uniform domain (6,400 x 5,120 km, 491.52M cells):
    // Unites CONUS (HRRR) and Canada (HRDPS) on one uniform 2 km LCC grid up to z_top = 32 km,
    // fitting cleanly on a single 24 GB GPU (~14.4 GB VRAM) with ECHO-GALE.
    static GridConfig hrrr_hrdps_2km(int ensemble_members = 1) {
        GridConfig cfg;
        cfg.nx = 3200;
        cfg.ny = 2560;
        cfg.nz = 60;
        cfg.ng = 3;
        cfg.n_ens = ensemble_members;
        cfg.dx = 2000.0;
        cfg.dy = 2000.0;
        cfg.z_top = 32000.0;
        cfg.dz_stretch = 2.2;
        cfg.sleve_s1 = 12000.0;
        cfg.sleve_s2 = 3500.0;
        cfg.bc_x = BoundaryType::Davies;
        cfg.bc_y = BoundaryType::Davies;
        cfg.enable_coriolis = true;
        cfg.enable_map_factors = true;
        cfg.ref_lat = 46.0;
        cfg.ref_lon = -97.0;
        cfg.truelat1 = 35.0;
        cfg.truelat2 = 57.0;
        return cfg;
    }

    // Exact HRRR-sized CONUS 2 km uniform domain (5,376 x 3,200 km, 258.05M cells, ~1.9x faster than hrrr_hrdps_2km)
    static GridConfig hrrr_conus_2km(int ensemble_members = 1) {
        GridConfig cfg = hrrr_hrdps_2km(ensemble_members);
        cfg.nx = 2688;
        cfg.ny = 1600;
        cfg.ref_lat = 38.5;
        cfg.ref_lon = -97.5;
        cfg.truelat1 = 38.5;
        cfg.truelat2 = 38.5;
        return cfg;
    }

    // Canadian Severe Weather 2 km uniform domain (4,864 x 2,304 km, 168.1M cells, ~19 GiB / 4-member on 1x Blackwell):
    // Covers Vancouver & Alberta Hail Alley across the Prairies, Great Lakes, ON/QC, and Maritimes + US Northern Plains inflow.
    static GridConfig canada_severe_2km(int ensemble_members = 1) {
        GridConfig cfg = hrrr_hrdps_2km(ensemble_members);
        cfg.nx = 2432;
        cfg.ny = 1152;
        cfg.ref_lat = 49.5;
        cfg.ref_lon = -92.0;
        cfg.truelat1 = 44.0;
        cfg.truelat2 = 56.0;
        return cfg;
    }

    // NE Pacific / West Coast Atmospheric River 2 km uniform domain (4,096 x 3,584 km, 220.2M cells, ~2.2x faster than hrrr_hrdps_2km):
    // Covers Gulf of Alaska, BC/WA/OR/CA/Baja, Rockies/Southwest, and ~2,500 km upstream NE Pacific moisture fetch (24.1-58.7N, 162.9-97.1W).
    static GridConfig ne_pacific_2km(int ensemble_members = 1) {
        GridConfig cfg = hrrr_hrdps_2km(ensemble_members);
        cfg.nx = 2048;
        cfg.ny = 1792;
        cfg.ref_lat = 42.5;
        cfg.ref_lon = -130.0;
        cfg.truelat1 = 30.0;
        cfg.truelat2 = 54.0;
        return cfg;
    }

    ECHO_INLINE int nx_tot() const { return nx + 2 * ng; }
    ECHO_INLINE int ny_tot() const { return ny + 2 * ng; }
};

// Optional ECHO-PULSE (Plume & Updraft Lagrangian Super-particle Engine) mode
enum class PulseMode : int {
    Off             = 0,  // Disabled (zero memory, zero runtime overhead)
    HardenedPulse   = 1,  // Path A: 6-12 km host + Species A plumes + Species B P3 super-particles
    HybridAmrPulseB = 2   // Path B: Dynamic sparse 2 km AMR patches + Species B P3 super-particles only
};

// Optional ECHO-PULSE configuration (disabled by default; strictly FP32 accumulators)
struct PulseConfig {
    bool enabled = false;
    PulseMode mode = PulseMode::Off;

    // Species & physics feature toggles
    bool enable_plumes = true;              // Species A: 3D buoyant convective/lake plumes
    bool enable_super_particles = true;     // Species B: 3D P3 rain/snow/graupel/hail super-particles
    bool enable_surface_swath_2km = true;   // 2 km 2D FP32 surface rain/snow/hail/UH swath canvas
    bool enable_lake_fetch_plumes = true;   // Sub-grid 1 km Great Lakes water/ice fetch spawning
    bool enable_cold_pool_wake = true;      // Sub-grid cold-pool wake parameterization
    bool enable_dynamic_suction = true;     // Rotunno-Klemp dynamic suction + Magnus drift
    bool enable_plume_merging = true;       // Conservative proximity plume merging
    bool enable_anvil_radiation = true;     // Detrained qc/qi anvil fraction fed into radiation
    bool enable_post_da_sync = true;        // Post-4D-LETKF gridded multi-radar particle reconciliation across IAU

    // Sub-stepping, pool sizing (scaled per ensemble member), and GPU tuning
    double sub_dt = 6.0;                    // Lagrangian particle substep [s]
    int plumes_per_member = 250000;         // Soft per-member Species A capacity (64 B/plume)
    int super_particles_per_member = 1000000; // Soft per-member Species B capacity (48 B/particle)
    double overflow_merge_frac = 0.85;      // Trigger conservation-safe merge/evict at pool watermark
    int sort_interval_steps = 5;            // Radix sort (ens, cell, phase) & parallel_scan cadence
    double spatial_hash_dx_m = 2000.0;      // Sparse 3D A<->B hash brick horizontal width [m]
    double spatial_hash_dz_m = 500.0;       // Sparse 3D A<->B hash brick vertical height [m]

    // Plume dynamics & Arakawa-Wu scale-awareness parameters
    double entrainment_coeff = 0.20;        // Fractional entrainment c_eps (eps = c_eps / R_p)
    double virtual_mass_gamma = 0.50;       // Virtual mass coefficient gamma_v
    double drag_coeff = 0.25;               // Aerodynamic form drag C_d
    double dx_explicit_m = 1500.0;          // Resolution floor where plumes ramp off [m]
    double dx_param_m = 12000.0;            // Resolution ceiling where plumes carry full flux [m]
    bool stochastic_spawn = true;           // Per-member RNG jitter for ensemble spread
};

// Runtime configuration for the ECHO-GALE dynamical core (default ECHO backend)
struct GaleSettings {
    double alpha_si                 = 0.55;  // Semi-implicit Crank-Nicolson off-centering parameter
    int    n_fast_modes             = 15;    // Global fast vertical normal modes (m = 0 .. n_fast_modes - 1)
    int    cheb_local_sweeps        = 6;     // Optimal local Chebyshev sweeps for m >= n_fast_modes
    int    cheb_outer_iters         = 8;     // Static outer zero-Allreduce Fused Chebyshev iterations
    double cheb_lmin                = 0.48;  // Lower spectral bound for P_SLEVE^{-1} H_SLEVE
    double cheb_lmax                = 1.26;  // Upper spectral bound for P_SLEVE^{-1} H_SLEVE
    double tucker_eps               = 1.0e-2;
    double rh_guard_thresh          = 0.95;
    int    duhamel_window_steps     = 18;    // Steps per coarse relative-displacement flow map
    double duhamel_max_strain       = 1.5;   // Max Cauchy-Green strain before map reset / FFSL fallback
    bool   enable_duhamel           = true;
    bool   enable_qdeim             = true;
    bool   enable_wet_p3_compaction = true;
    bool   enable_cuda_graphs       = true;
    bool   enable_hazards           = false;
    bool   enable_ab2_traj          = true;  // 2nd-order AB2 horizontal trajectories (1.5*u^n - 0.5*u^{n-1}) using post-physics winds
    double ab2_max_vram_gib         = 4.0;   // Auto-gate: disable AB2 history if FP32 (u+v) exceeds cap [GiB] (<0 unlimited, 0 disables)
    bool   helm_warm_start          = true;  // HELM-P6: damped BF16 dphi_prev warm-start across consecutive steps
    float  helm_warm_damp           = 0.8f;  // HELM-P6: damping factor alpha in x_0 = alpha * dphi_prev
    int    cheb_outer_iters_warm    = 6;     // HELM-P6: warm-started outer Chebyshev iterations (cold uses cheb_outer_iters)
};

// Selectable dynamical core backend
enum class DycoreType : int {
    RK3Hevi = 0,  // Wicker-Skamarock RK3 + WENO5-Z + HEVI (reference baseline)
    GALE    = 1   // ECHO-GALE: Semi-Implicit FFSL + Fused Chebyshev 3D SLEVE Helmholtz + Tucker/Q-DEIM
};

// Runtime dynamics & physics configuration
struct ModelConfig {
    DycoreType dycore = DycoreType::GALE;
    double dt = 10.0;                // Macro-timestep [s] (60 s ECHO-GALE; 10-12 s RK3-HEVI)
    int n_acoustic = 6;              // Acoustic sub-steps per full RK3 step (unused by GALE)
    double div_damp_alpha = 0.08;    // 3D acoustic divergence damping coefficient
    double hevi_beta = 0.1;          // Vertical implicit off-centering (0 = CN, 0.1 = slightly implicit)
    double rayleigh_depth = 5000.0;  // Upper-lid Klemp implicit Rayleigh sponge thickness [m]
    double rayleigh_tau = 300.0;     // Upper-lid Rayleigh damping timescale [s] (0 = disabled)

    // ECHO-GALE dynamical core & solver settings
    GaleSettings gale;

    // Lateral Davies relaxation sponge (active when bc == Davies)
    int davies_width = 10;
    double davies_tau = 180.0;

    // Optional large-scale spectral nudging toward GDPS 10.0.0 above PBL
    bool enable_spectral_nudging = false;
    double spectral_nudge_wavelength_m = 2000000.0; // Low-pass wavelength cutoff [m]
    double spectral_nudge_tau = 3600.0;             // Relaxation timescale [s]
    Real spec_nudge_tau_s = Real(3600.0);           // W2.4 calibrated 4-day spectral nudging timescale [s]
    bool spec_nudge_ens_mean_only = true;           // W2.4 ensemble-safe nudging (nudge mean only to preserve spread)

    // Physics switches
    bool enable_turbulence = true;
    double smag_cs = 0.20;           // 2D horizontal Smagorinsky constant (HRRR v4 km_opt=4 / ICON-D2)
    double prandtl_t = 0.333333;     // 3D LES / vertical turbulent Prandtl number (Kh_v = Km / Pr_t)
    double prandtl_t_horiz = 1.0;    // 2D horizontal scalar Prandtl number (Kh_h = Km / Pr_t_horiz; HRRR v4 / ICON-D2)
    double k_min = 0.0;              // Explicit background viscosity [m^2 s^-1]

    bool enable_pbl_tke = false;     // Scale-aware 1.5-order TKE PBL + nonlocal implicit vertical mixing
    bool enable_surface = false;     // Revised MOST surface layer + Great Lakes water/ice tiling + 4-layer soil/snow
    bool enable_surface_v5 = false;  // W3.1/W3.4 2-layer snowpack + 2-source canopy + FLake-lite + Urban Canopy
    bool enable_radiation = false;   // Custom 2-stream multi-band SW/LW radiation with P3 cloud optics
    double rad_dt = 300.0;           // Radiation update cadence [s] (default 5 min)
    int start_day_of_year = 15;      // Day of year [1..366] for solar zenith calculation
    double start_utc_seconds = 0.0;  // Simulation start time in UTC seconds [0..86400)

    bool enable_microphysics = false;
    bool enable_p3_ice = true;       // Enable P3 mixed-phase ice/rime physics (false = warm-rain only)
    bool enable_p3_2cat_ice = false; // Stage-B 2-category P3 ice (Cat 1 snow/anvil + Cat 2 graupel/hail; 0 B VRAM when OFF)
    bool enable_p3_3mom_ice = false; // W3.3A 3-moment P3 ice (prognostic 6th-moment Zi -> dynamic mu_i; 0 B VRAM when OFF)
    double p3_nc0 = 1.0e8;           // Prescribed cloud droplet concentration [kg^-1] (continental ~1e8)

    // W3.3B opt-in 1-tracer wildfire smoke (0 B VRAM & 0-ULP identity when OFF)
    bool enable_smoke_tracer = false; // Prognostic wildfire smoke mass mixing ratio q_smoke [kg kg^-1]
    bool smoke_rad_feedback  = false; // Couple q_smoke into SW/LW Delta-Eddington radiation
    bool smoke_ccn_feedback  = false; // Bounded concave Twomey CCN boost (<= 1.5e9 kg^-1) in P3 warm rain

    // Optional ECHO-PULSE meshless sub-grid physics (disabled by default)
    PulseConfig pulse;

    // Ensemble stochastic physics (SPPT / SKEB / SPP)
    bool enable_sppt = false;
    double sppt_stddev = 0.25;       // SPPT tendency perturbation std dev
    double sppt_tau = 3600.0;        // Temporal AR(1) decorrelation timescale [s]
    bool enable_skeb = false;
    double skeb_amp = 0.002;         // SKEB kinetic energy backscatter amplitude [m s^-2]
    bool enable_spp = false;         // W4.2 Stochastically Perturbed Parameterizations (bounded log-normal; 0 B when OFF)
    uint64_t rng_seed = 424242ULL;
};

}  // namespace echo
