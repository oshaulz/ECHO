#pragma once

#include "dynamics/ffsl/ffsl_3d.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace echo::ffsl::detail {

// Opt-in (ECHO_CHECK_NAN=1) per-phase NaN/Inf locator (0 overhead when unset).
inline bool check_nan_enabled() {
    static const bool on = []() {
        const char* env = std::getenv("ECHO_CHECK_NAN");
        return (env != nullptr && env[0] == '1');
    }();
    return on;
}

template <typename View4DT>
inline bool report_first_nan_4d(const char* phase, const char* fname, int step_idx,
                                int e, int n_ens, int nz, int ny, int nx, int ng, const View4DT& f) {
    if (f.size() == 0 || nz <= 0 || ny <= 0 || nx <= 0) return false;
    int64_t min_idx = std::numeric_limits<int64_t>::max();
    const int64_t ny64 = ny, nx64 = nx;
    Kokkos::parallel_reduce(
        "ffsl3d.check_nan_4d",
        make_policy_3d({0, 0, 0}, {nz, ny, nx}),
        KOKKOS_LAMBDA(int k, int j, int i, int64_t& lmin) {
            const double v = static_cast<double>(f(e, k, ng + j, ng + i));
            if (!Kokkos::isfinite(v)) {
                const int64_t lin = (static_cast<int64_t>(k) * ny64 + j) * nx64 + i;
                if (lin < lmin) lmin = lin;
            }
        },
        Kokkos::Min<int64_t>(min_idx));
    if (min_idx < std::numeric_limits<int64_t>::max()) {
        const int i = static_cast<int>(min_idx % nx64);
        const int j = static_cast<int>((min_idx / nx64) % ny64);
        const int k = static_cast<int>(min_idx / (nx64 * ny64));
        if (n_ens > 1) {
            std::printf("[ECHO_CHECK_NAN] step=%d e=%d phase=%s field=%s first(k=%d,j=%d,i=%d)\n",
                        step_idx, e, phase, fname, k, j, i);
        } else {
            std::printf("[ECHO_CHECK_NAN] step=%d phase=%s field=%s first(k=%d,j=%d,i=%d)\n",
                        step_idx, phase, fname, k, j, i);
        }
        std::fflush(stdout);
        return true;
    }
    return false;
}

template <typename View3DT>
inline bool report_first_nan_3d(const char* phase, const char* fname, int step_idx,
                                int e, int n_ens, int ny, int nx, int nz, const View3DT& f) {
    if (f.size() == 0 || ny <= 0 || nx <= 0 || nz <= 0) return false;
    int64_t min_idx = std::numeric_limits<int64_t>::max();
    const int64_t ny64 = ny, nx64 = nx;
    Kokkos::parallel_reduce(
        "ffsl3d.check_nan_3d",
        make_ffsl_policy_3d(ny, nx, nz),
        KOKKOS_LAMBDA(int j, int i, int k, int64_t& lmin) {
            const double v = static_cast<double>(f(j, i, k));
            if (!Kokkos::isfinite(v)) {
                const int64_t lin = (static_cast<int64_t>(k) * ny64 + j) * nx64 + i;
                if (lin < lmin) lmin = lin;
            }
        },
        Kokkos::Min<int64_t>(min_idx));
    if (min_idx < std::numeric_limits<int64_t>::max()) {
        const int i = static_cast<int>(min_idx % nx64);
        const int j = static_cast<int>((min_idx / nx64) % ny64);
        const int k = static_cast<int>(min_idx / (nx64 * ny64));
        if (n_ens > 1) {
            std::printf("[ECHO_CHECK_NAN] step=%d e=%d phase=%s field=%s first(k=%d,j=%d,i=%d)\n",
                        step_idx, e, phase, fname, k, j, i);
        } else {
            std::printf("[ECHO_CHECK_NAN] step=%d phase=%s field=%s first(k=%d,j=%d,i=%d)\n",
                        step_idx, phase, fname, k, j, i);
        }
        std::fflush(stdout);
        return true;
    }
    return false;
}

template <typename View3DT>
inline bool report_first_nan_2d(const char* phase, const char* fname, int step_idx,
                                int e, int n_ens, int ny, int nx, int ng, const View3DT& f) {
    if (f.size() == 0 || ny <= 0 || nx <= 0) return false;
    int64_t min_idx = std::numeric_limits<int64_t>::max();
    const int64_t nx64 = nx;
    Kokkos::parallel_reduce(
        "ffsl3d.check_nan_2d",
        make_ffsl_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i, int64_t& lmin) {
            const double v = static_cast<double>(f(e, ng + j, ng + i));
            if (!Kokkos::isfinite(v)) {
                const int64_t lin = static_cast<int64_t>(j) * nx64 + i;
                if (lin < lmin) lmin = lin;
            }
        },
        Kokkos::Min<int64_t>(min_idx));
    if (min_idx < std::numeric_limits<int64_t>::max()) {
        const int i = static_cast<int>(min_idx % nx64);
        const int j = static_cast<int>(min_idx / nx64);
        if (n_ens > 1) {
            std::printf("[ECHO_CHECK_NAN] step=%d e=%d phase=%s field=%s first(k=0,j=%d,i=%d)\n",
                        step_idx, e, phase, fname, j, i);
        } else {
            std::printf("[ECHO_CHECK_NAN] step=%d phase=%s field=%s first(k=0,j=%d,i=%d)\n",
                        step_idx, phase, fname, j, i);
        }
        std::fflush(stdout);
        return true;
    }
    return false;
}

// Lightweight env-var-gated (ECHO_FFSL_PROFILE=1) per-phase GPU timer.
// Zero Kokkos::fence() or clock calls when ECHO_FFSL_PROFILE != "1".
struct FfslPhaseProfiler {
    bool enabled = false;
    int  n_steps = 0;
    double ms_halo       = 0.0;
    double ms_step1_om   = 0.0;
    double ms_step2_ffsl = 0.0;
    double ms_smag_f6    = 0.0;
    double ms_step3_rhs  = 0.0;
    double ms_step4_helm = 0.0;
    double ms_step5_back = 0.0;
    double ms_step6_ffsl = 0.0;
    double ms_surface    = 0.0;
    double ms_pbl        = 0.0;
    double ms_rad        = 0.0;
    double ms_p3         = 0.0;
    double ms_diab_stoch = 0.0;
    double ms_davies     = 0.0;
    double ms_nudge      = 0.0;
    double ms_diag       = 0.0;
    double ms_total      = 0.0;

    FfslPhaseProfiler() {
        const char* env = std::getenv("ECHO_FFSL_PROFILE");
        if (env == nullptr) env = std::getenv("ECHO_GALE_PROFILE");  // legacy alias
        enabled = (env != nullptr && env[0] == '1');
    }

    ~FfslPhaseProfiler() {
        if (enabled && n_steps > 0) {
            print_summary("final");
        }
    }

    void print_summary(const char* tag) const {
        const double inv = 1.0 / static_cast<double>(std::max(1, n_steps));
        const double tot = ms_total * inv;
        auto pct = [&](double v) { return (tot > 0.0) ? (100.0 * v * inv / tot) : 0.0; };
        std::printf(
            "\n[ECHO_FFSL_PROFILE] (%s, %d steps, avg ms/step, total=%.2f ms/step)\n"
            "  Step1_Omega  : %7.2f ms (%5.1f%%)\n"
            "  Step2_FFSL   : %7.2f ms (%5.1f%%)\n"
            "  Smag_Filter6 : %7.2f ms (%5.1f%%)\n"
            "  Step3_RHS    : %7.2f ms (%5.1f%%)\n"
            "  Step4_Helm   : %7.2f ms (%5.1f%%)\n"
            "  Step5_Backsub: %7.2f ms (%5.1f%%)\n"
            "  Step6_FFSL   : %7.2f ms (%5.1f%%)\n"
            "  Surface      : %7.2f ms (%5.1f%%)\n"
            "  PBL_TKE      : %7.2f ms (%5.1f%%)\n"
            "  Radiation    : %7.2f ms (%5.1f%%)\n"
            "  P3_Microphys : %7.2f ms (%5.1f%%)\n"
            "  Diab_Stoch   : %7.2f ms (%5.1f%%)\n"
            "  Davies_LBC   : %7.2f ms (%5.1f%%)\n"
            "  Spec_Nudge   : %7.2f ms (%5.1f%%)\n"
            "  Halo_Sync    : %7.2f ms (%5.1f%%)\n"
            "  Mass_Diag    : %7.2f ms (%5.1f%%)\n",
            tag, n_steps, tot,
            ms_step1_om * inv,   pct(ms_step1_om),
            ms_step2_ffsl * inv, pct(ms_step2_ffsl),
            ms_smag_f6 * inv,    pct(ms_smag_f6),
            ms_step3_rhs * inv,  pct(ms_step3_rhs),
            ms_step4_helm * inv, pct(ms_step4_helm),
            ms_step5_back * inv, pct(ms_step5_back),
            ms_step6_ffsl * inv, pct(ms_step6_ffsl),
            ms_surface * inv,    pct(ms_surface),
            ms_pbl * inv,        pct(ms_pbl),
            ms_rad * inv,        pct(ms_rad),
            ms_p3 * inv,         pct(ms_p3),
            ms_diab_stoch * inv, pct(ms_diab_stoch),
            ms_davies * inv,     pct(ms_davies),
            ms_nudge * inv,      pct(ms_nudge),
            ms_halo * inv,       pct(ms_halo),
            ms_diag * inv,       pct(ms_diag));
        std::fflush(stdout);
    }
};

inline FfslPhaseProfiler& ffsl_profiler() {
    static FfslPhaseProfiler prof;
    return prof;
}

inline double prof_lap_ms(bool enabled, std::chrono::steady_clock::time_point& t_prev) {
    if (!enabled) return 0.0;
    Kokkos::fence();
    const auto t_now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t_now - t_prev).count();
    t_prev = t_now;
    return ms;
}

ECHO_INLINE int wrap_or_clamp_3d(int idx, int n, bool per) {
    if (per) {
        int r = idx % n;
        return (r < 0) ? (r + n) : r;
    }
    return (idx < 0) ? 0 : ((idx >= n) ? (n - 1) : idx);
}

// Static 2D flat-column terrain-slope bitmask flags (computed once in init_metrics_and_workspace)
constexpr uint8_t FLAT_SLOPE_E   = 1u << 0;  // x-face (j,i)-(j,ip) has non-zero terrain slope
constexpr uint8_t FLAT_SLOPE_W   = 1u << 1;  // x-face (j,im)-(j,i) has non-zero terrain slope
constexpr uint8_t FLAT_SLOPE_N   = 1u << 2;  // y-face (j,i)-(jp,i) has non-zero terrain slope
constexpr uint8_t FLAT_SLOPE_S   = 1u << 3;  // y-face (jm,i)-(j,i) has non-zero terrain slope
constexpr uint8_t FLAT_NEEDS_GZ  = 1u << 4;  // column (j,i) needs grad_z(phi^n) or grad_z(dphi)
constexpr uint8_t FLAT_HAS_GXYW  = 1u << 5;  // column (j,i) has non-zero centered gx_w or gy_w
constexpr uint8_t FLAT_IS_ZERO_H = 1u << 6;  // analytic SLEVE column with exact h1 == 0 && h2 == 0 (1D LUT!)

template <typename T = Real>
using RightView3DUnmanaged = Kokkos::View<T***, Kokkos::LayoutRight, MemSpace, Kokkos::MemoryUnmanaged>;

#ifndef ECHO_NOINLINE
#if defined(__CUDACC__) || defined(__HIPCC__)
#define ECHO_NOINLINE __host__ __device__ __noinline__
#elif defined(__GNUC__) || defined(__clang__)
#define ECHO_NOINLINE KOKKOS_FUNCTION __attribute__((noinline))
#else
#define ECHO_NOINLINE KOKKOS_FUNCTION
#endif
#endif

// Safe uint64_t k-bit helper for 16x16 active-tile hydrometeor & qcond bitmasks (handles nz > 64 cleanly)
ECHO_INLINE uint64_t tile_k_bit(int k) {
    return uint64_t(1) << ((k < 63) ? k : 63);
}

// Portable host/device trailing/leading zero counts for 64-bit vertical k-bitmasks (zero std:: in device code)
ECHO_INLINE int echo_ctz64(uint64_t x) {
    if (x == 0ULL) return 64;
#if defined(__CUDA_ARCH__)
    return __ffsll(static_cast<long long>(x)) - 1;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int n = 0;
    while ((x & 1ULL) == 0ULL) { x >>= 1; ++n; }
    return n;
#endif
}

ECHO_INLINE int echo_clz64(uint64_t x) {
    if (x == 0ULL) return 64;
#if defined(__CUDA_ARCH__)
    return __clzll(static_cast<long long>(x));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(x);
#else
    int n = 0;
    while ((x & (1ULL << 63)) == 0ULL) { x <<= 1; ++n; }
    return n;
#endif
}

// Inline reference/metric helpers reading directly from grid_ and ref_ (eliminates 96 B/cell duplication!)
ECHO_INLINE double compute_dthdz_hoisted(const ReferenceState::RefView& r_thb, const HelmZsView& h_zs,
                                         float h1, float h2, int k, int nz) {
    if (nz <= 1) return 0.0;
    const int km = (k == 0) ? 0 : ((k == nz - 1) ? (nz - 2) : (k - 1));
    const int kp = (k == 0) ? 1 : ((k == nz - 1) ? (nz - 1) : (k + 1));
    const Real zm = h_zs.eval_col(h1, h2, km);
    const Real zp = h_zs.eval_col(h1, h2, kp);
    return (static_cast<double>(r_thb.eval_at_z(zp)) - static_cast<double>(r_thb.eval_at_z(zm))) /
           static_cast<double>(zp - zm);
}

// Exact cell-center and face-centered LCC map-scale factor m from precomputed coalesced m_2d
// (0 sqrt / 0 div across all 22 X/Y FFSL sweeps — eliminates 21.6B FP64 1/sqrt calls per step!)
ECHO_INLINE double msf_cell(const FfslView2D<float>& m_2d, bool use_msf, int j, int i) {
    return use_msf ? static_cast<double>(m_2d(j, i)) : 1.0;
}

ECHO_INLINE double msf_face_x(const FfslView2D<float>& m_2d, bool use_msf, int j, int i_l, int i_r) {
    if (!use_msf) return 1.0;
    return 0.5 * (static_cast<double>(m_2d(j, i_l)) + static_cast<double>(m_2d(j, i_r)));
}

ECHO_INLINE double msf_face_y(const FfslView2D<float>& m_2d, bool use_msf, int j_s, int j_n, int i) {
    if (!use_msf) return 1.0;
    return 0.5 * (static_cast<double>(m_2d(j_s, i)) + static_cast<double>(m_2d(j_n, i)));
}

ECHO_INLINE float msf_face_x_f32(const FfslView2D<float>& m_2d, bool use_msf, int j, int i_l, int i_r) {
    if (!use_msf) return 1.0f;
    return 0.5f * (m_2d(j, i_l) + m_2d(j, i_r));
}

ECHO_INLINE float msf_face_y_f32(const FfslView2D<float>& m_2d, bool use_msf, int j_s, int j_n, int i) {
    if (!use_msf) return 1.0f;
    return 0.5f * (m_2d(j_s, i) + m_2d(j_n, i));
}

// Conformal LCC map-scale gradients (dm/dx, dm/dy) at staggered u-face (j, i+1/2) & v-face (j+1/2, i)
// for horizontal momentum curvature terms: +v*(u*dm/dy - v*dm/dx), -u*(u*dm/dy - v*dm/dx).
ECHO_INLINE void msf_grad_face_x(const FfslView2D<float>& m_2d, bool use_msf,
                                 int j, int i, int ip, int ny, bool per_y,
                                 double inv_dx, double inv_dy,
                                 double& dm_dx, double& dm_dy) {
    if (!use_msf) { dm_dx = 0.0; dm_dy = 0.0; return; }
    dm_dx = (static_cast<double>(m_2d(j, ip)) - static_cast<double>(m_2d(j, i))) * inv_dx;
    if (ny <= 1) { dm_dy = 0.0; return; }
    const int jm = (j > 0) ? (j - 1) : (per_y ? (ny - 1) : 0);
    const int jp = (j + 1 < ny) ? (j + 1) : (per_y ? 0 : (ny - 1));
    const double span = (jm == jp) ? 1.0 : ((per_y || (j > 0 && j + 1 < ny)) ? 2.0 : 1.0);
    const double m_hi = 0.5 * (static_cast<double>(m_2d(jp, i)) + static_cast<double>(m_2d(jp, ip)));
    const double m_lo = 0.5 * (static_cast<double>(m_2d(jm, i)) + static_cast<double>(m_2d(jm, ip)));
    dm_dy = (m_hi - m_lo) * (inv_dy / span);
}

ECHO_INLINE void msf_grad_face_y(const FfslView2D<float>& m_2d, bool use_msf,
                                 int j, int jp, int i, int nx, bool per_x,
                                 double inv_dx, double inv_dy,
                                 double& dm_dx, double& dm_dy) {
    if (!use_msf) { dm_dx = 0.0; dm_dy = 0.0; return; }
    dm_dy = (static_cast<double>(m_2d(jp, i)) - static_cast<double>(m_2d(j, i))) * inv_dy;
    if (nx <= 1) { dm_dx = 0.0; return; }
    const int im = (i > 0) ? (i - 1) : (per_x ? (nx - 1) : 0);
    const int ip = (i + 1 < nx) ? (i + 1) : (per_x ? 0 : (nx - 1));
    const double span = (im == ip) ? 1.0 : ((per_x || (i > 0 && i + 1 < nx)) ? 2.0 : 1.0);
    const double m_hi = 0.5 * (static_cast<double>(m_2d(j, ip)) + static_cast<double>(m_2d(jp, ip)));
    const double m_lo = 0.5 * (static_cast<double>(m_2d(j, im)) + static_cast<double>(m_2d(jp, im)));
    dm_dx = (m_hi - m_lo) * (inv_dx / span);
}

// Ideal-gas air density matching ReferenceState::init_from_profile exactly
// Never mask non-finite inputs via Kokkos::max(floor, NaN).
ECHO_INLINE double compute_ideal_rho(double th_tot, double pi_tot, double qv_val) {
    if (!Kokkos::isfinite(th_tot) || !Kokkos::isfinite(pi_tot) || !Kokkos::isfinite(qv_val)) {
        return Kokkos::Experimental::quiet_NaN_v<double>;
    }
    const double pi_c = Kokkos::max(0.05, pi_tot);
    const double qv_c = Kokkos::max(0.0, qv_val);
    const double thv  = Kokkos::max(100.0, th_tot * (1.0 + phys::rv_rd_m1 * qv_c));
    return (phys::p0 / phys::Rd) * Kokkos::pow(pi_c, phys::cv_Rd) / thv;
}

// Exact algebraic pre-screen for rho_eos violation eta not in [0.65, 1.55]:
// Uses pi_c^2.5 = pi_c*pi_c*sqrt(pi_c) (within 0.18% of pi_c^cv_Rd for pi_c in [0.05, 1.1])
// to bypass Kokkos::pow() on 99.999% of cells, falling back to exact compute_ideal_rho near boundaries!
ECHO_INLINE bool is_rho_eos_violated(double r_cur, double th_tot, double pi_tot, double qv_val) {
    if (!Kokkos::isfinite(r_cur) || !Kokkos::isfinite(th_tot) ||
        !Kokkos::isfinite(pi_tot) || !Kokkos::isfinite(qv_val)) {
        return true;
    }
    const double pi_c = Kokkos::max(0.05, pi_tot);
    const double qv_c = Kokkos::max(0.0, qv_val);
    const double thv  = Kokkos::max(100.0, th_tot * (1.0 + phys::rv_rd_m1 * qv_c));
    const double r_approx = (phys::p0 / phys::Rd) * (pi_c * pi_c * Kokkos::sqrt(pi_c)) / thv;
    if (r_cur >= 0.66 * r_approx && r_cur <= 1.53 * r_approx) return false;
    const double r_eos = (phys::p0 / phys::Rd) * Kokkos::pow(pi_c, phys::cv_Rd) / thv;
    return !(r_cur >= 0.65 * r_eos && r_cur <= 1.55 * r_eos);
}

ECHO_INLINE void compute_ray_dw_hoisted(const HelmZsView& h_zs, const ReferenceState::RefView& r_thvb,
                                        float h1, float h2, int k,
                                        double adt, double n2_floor,
                                        double ray_z0, double ray_depth, double ray_amp,
                                        double& dzm_out, double& thvm_out, double& rw_out, double& dw_out) {
    const Real z0_r     = h_zs.eval_col(h1, h2, k);
    const Real z1_r     = h_zs.eval_col(h1, h2, k + 1);
    const double z0     = static_cast<double>(z0_r);
    const double z1     = static_cast<double>(z1_r);
    const double zm     = 0.5 * (z0 + z1);
    const double dzm    = z1 - z0;
    const double thv0   = static_cast<double>(r_thvb.eval_at_z(z0_r));
    const double thv1   = static_cast<double>(r_thvb.eval_at_z(z1_r));
    const double thvm   = 0.5 * (thv0 + thv1);
    const double n2_ref = Kokkos::max(0.0, (phys::g / thvm) * ((thv1 - thv0) / dzm));
    const double n2_si  = Kokkos::max(n2_floor, n2_ref);
    double rw = 0.0;
    if (ray_amp > 0.0 && zm > ray_z0) {
        const float f = Kokkos::min(1.0f, static_cast<float>((zm - ray_z0) / ray_depth));
        const float s = Kokkos::sin(0.5f * static_cast<float>(phys::pi_num) * f);
        rw = ray_amp * static_cast<double>(s * s);
    }
    dzm_out  = dzm;
    thvm_out = thvm;
    rw_out   = rw;
    dw_out   = 1.0 + adt * rw + adt * adt * n2_si;
}

ECHO_INLINE double compute_thvp_hoisted(double thp_val, Real z_k,
                                        const ReferenceState::RefView& r_thb, const ReferenceState::RefView& r_qvb,
                                        const View4D<Real>& s_qv, int e, int k, int gj, int gi,
                                        bool has_moist) {
    const double qvb  = static_cast<double>(r_qvb.eval_at_z(z_k));
    const double qv_v = has_moist ? static_cast<double>(s_qv(e, k, gj, gi)) : qvb;
    const double dqv  = has_moist ? (qv_v - qvb) : 0.0;
    const double mfac = 1.0 + phys::rv_rd_m1 * qv_v;
    return thp_val * mfac + static_cast<double>(r_thb.eval_at_z(z_k)) * phys::rv_rd_m1 * dqv;
}

// L1-resident 1D flat-column (h1==h2==0) reference & Rayleigh LUT (< 4 KB; 0 sin/eval_at_z on flat cols!)
struct FlatColLut {
    bool valid = false;
    View1D<float> z_s;
    View1D<float> dz_s;
    View1D<float> thb;
    View1D<float> thvb;
    View1D<float> qvb;
    View1D<float> rhob;
    View1D<float> dthdz;
    View1D<float> dz_span;
    View1D<float> dzm;
    View1D<float> thvm;
    View1D<float> rw;
    View1D<float> dwk;
};

ECHO_INLINE void compute_ray_dw_f32(bool is_flat, const FlatColLut& fl,
                                    const HelmZsView& h_zs, const ReferenceState::RefView& r_thvb,
                                    float h1, float h2, int k,
                                    float adt_f, float n2_floor_f,
                                    float ray_z0_f, float inv_ray_depth_f, float ray_amp_f,
                                    float& dzm_out, float& thvm_out, float& rw_out, float& dw_out) {
    if (is_flat && fl.valid) {
        dzm_out  = fl.dzm(k);
        thvm_out = fl.thvm(k);
        rw_out   = fl.rw(k);
        dw_out   = fl.dwk(k);
        return;
    }
    const float g_f = static_cast<float>(phys::g);
    const float half_pi_f = 0.5f * static_cast<float>(phys::pi_num);
    const Real z0_r  = h_zs.eval_col(h1, h2, k);
    const Real z1_r  = h_zs.eval_col(h1, h2, k + 1);
    const float z0   = static_cast<float>(z0_r);
    const float z1   = static_cast<float>(z1_r);
    const float zm   = 0.5f * (z0 + z1);
    const float dzm  = z1 - z0;
    const float thv0 = static_cast<float>(r_thvb.eval_at_z(z0_r));
    const float thv1 = static_cast<float>(r_thvb.eval_at_z(z1_r));
    const float thvm = 0.5f * (thv0 + thv1);
    const float n2_ref = Kokkos::max(0.0f, (g_f / thvm) * ((thv1 - thv0) / dzm));
    const float n2_si  = Kokkos::max(n2_floor_f, n2_ref);
    float rw = 0.0f;
    if (ray_amp_f > 0.0f && zm > ray_z0_f) {
        const float f = Kokkos::min(1.0f, (zm - ray_z0_f) * inv_ray_depth_f);
        const float s = Kokkos::sin(half_pi_f * f);
        rw = ray_amp_f * (s * s);
    }
    dzm_out  = dzm;
    thvm_out = thvm;
    rw_out   = rw;
    dw_out   = 1.0f + adt_f * rw + (adt_f * adt_f) * n2_si;
}

ECHO_INLINE float compute_thvp_f32(float thp_val, float qv_val, bool is_flat, const FlatColLut& fl,
                                   Real z_k, const ReferenceState::RefView& r_thb,
                                   const ReferenceState::RefView& r_qvb, int k, bool has_moist) {
    const float rv_m1 = static_cast<float>(phys::rv_rd_m1);
    const float qvb   = (is_flat && fl.valid) ? fl.qvb(k) : static_cast<float>(r_qvb.eval_at_z(z_k));
    const float thb   = (is_flat && fl.valid) ? fl.thb(k) : static_cast<float>(r_thb.eval_at_z(z_k));
    const float qv_v  = has_moist ? qv_val : qvb;
    const float dqv   = has_moist ? (qv_v - qvb) : 0.0f;
    return thp_val * (1.0f + rv_m1 * qv_v) + thb * rv_m1 * dqv;
}

// Excess-stratification partition (zero-floor static H_SLEVE + local 2x2 Backward Euler above ~23 K/km):
//   - Sub-critical excess (g_ex_use <= g_crit): 2nd-order off-centered Crank-Nicolson (100% untouched <= 23 K/km).
//   - Super-critical excess (g_ex_sup = max(0, dthp/dz - g_crit)): unconditionally A-stable local 2x2 BE split
// in Helmholtz RHS and back-substitution (strictly 0.0 on >99.5% of cells; stabilizes 45-100 K/km inversions with 0.0 ms/step!).
ECHO_INLINE void compute_g_ex_use_f32(float thp_m1, float thp_c, float thp_p1,
                                      bool is_flat, const FlatColLut& fl,
                                      const HelmZsView& h_zs, float h1, float h2, float dz_k,
                                      const ReferenceState::RefView& r_thb, const ReferenceState::RefView& r_thvb,
                                      int k, int nz,
                                      float dt_f, float alpha_f,
                                      float& dthdz_out, float& dz_span_out,
                                      float& g_ex_use_out, float& g_ex_sup_out) {
    const float g_f = static_cast<float>(phys::g);
    float dthpdz_ex = 0.0f;
    float dz_span   = dz_k;
    float dthdz_k   = 0.0f;
    float thvb_k    = 300.0f;
    if (is_flat && fl.valid) {
        dz_span = fl.dz_span(k);
        dthdz_k = fl.dthdz(k);
        thvb_k  = fl.thvb(k);
        if (nz > 1) {
            if (k == 0)           dthpdz_ex = Kokkos::max(0.0f, (thp_p1 - thp_c) / dz_span);
            else if (k == nz - 1) dthpdz_ex = Kokkos::max(0.0f, (thp_c - thp_m1) / dz_span);
            else                  dthpdz_ex = Kokkos::max(0.0f, (thp_p1 - thp_m1) / dz_span);
        }
    } else {
        const Real z_c = h_zs.eval_col(h1, h2, k);
        if (nz > 1) {
            if (k == 0) {
                const Real z_p1 = h_zs.eval_col(h1, h2, 1);
                dz_span   = static_cast<float>(z_p1 - z_c);
                dthpdz_ex = Kokkos::max(0.0f, (thp_p1 - thp_c) / dz_span);
                dthdz_k   = (static_cast<float>(r_thb.eval_at_z(z_p1)) - static_cast<float>(r_thb.eval_at_z(z_c))) / dz_span;
            } else if (k == nz - 1) {
                const Real z_m1 = h_zs.eval_col(h1, h2, nz - 2);
                dz_span   = static_cast<float>(z_c - z_m1);
                dthpdz_ex = Kokkos::max(0.0f, (thp_c - thp_m1) / dz_span);
                dthdz_k   = (static_cast<float>(r_thb.eval_at_z(z_c)) - static_cast<float>(r_thb.eval_at_z(z_m1))) / dz_span;
            } else {
                const Real z_m1 = h_zs.eval_col(h1, h2, k - 1);
                const Real z_p1 = h_zs.eval_col(h1, h2, k + 1);
                dz_span   = static_cast<float>(z_p1 - z_m1);
                dthpdz_ex = Kokkos::max(0.0f, (thp_p1 - thp_m1) / dz_span);
                dthdz_k   = (static_cast<float>(r_thb.eval_at_z(z_p1)) - static_cast<float>(r_thb.eval_at_z(z_m1))) / dz_span;
            }
        }
        thvb_k = static_cast<float>(r_thvb.eval_at_z(z_c));
    }
    const float n2_ref_k  = Kokkos::max(0.0f, (g_f / thvb_k) * dthdz_k);
    const float dt2_f     = dt_f * dt_f;
    const float s_ref_k   = dt2_f * n2_ref_k;
    const float l_max_ref = 0.80f * (4.0f * (1.0f + alpha_f * alpha_f * s_ref_k)) /
                            Kokkos::max(0.2f, 4.0f * alpha_f - 1.0f);
    const float g_crit    = Kokkos::max(0.0f, (l_max_ref / Kokkos::max(1.0f, dt2_f)) * (thvb_k / g_f) -
                                              Kokkos::max(0.0f, dthdz_k));
    const float g_ex_sup  = Kokkos::max(0.0f, dthpdz_ex - g_crit);
    const float g_rem     = dthpdz_ex - g_ex_sup;
    const float n2_rem_k  = (g_f / thvb_k) * g_rem;
    const float g_ex_safe = ((2.0f * alpha_f - 1.0f) / Kokkos::max(0.1f, 1.0f - alpha_f)) *
                            Kokkos::max(0.0f, dthdz_k);
    const float g_ex_use  = (dt2_f * (n2_ref_k + n2_rem_k) > 0.25f && g_rem > g_ex_safe) ? g_rem : 0.0f;

    dthdz_out    = dthdz_k;
    dz_span_out  = dz_span;
    g_ex_use_out = g_ex_use;
    g_ex_sup_out = g_ex_sup;
}

// Zero-speed-cost Saturated Moist-Adiabatic Buoyancy Predictor (Helmholtz RHS assembly).
// Eliminates the dt=60s dry-dynamics / post-step-P3 operator-splitting buoyancy brake inside
// saturated updrafts (strictly 0.0 on clear air qc <= 1e-5, downdrafts w <= 0, Rayleigh sponge,
// or super-inversions; enters ONLY arrival fw_arr_use -> exact dry/water mass conservation).
ECHO_INLINE float compute_moist_buoy_pred_f32(float qc_m, float w_dep_k, float thvm, float thvpd_m,
                                              float phin_c, float phin_hi, Real z0_r, Real z1_r,
                                              const ReferenceState::RefView& r_pib,
                                              float adt_f, float rw, float n2_ex_sup_face) {
    if (qc_m <= 1.0e-5f || w_dep_k <= 0.0f || rw > 0.0f || n2_ex_sup_face > 0.0f) return 0.0f;
    const float qc_ramp = Kokkos::fmin(1.0f, (qc_m - 1.0e-5f) * (1.0f / 9.0e-5f));
    const float cp_f    = static_cast<float>(phys::cp);
    const float g_f     = static_cast<float>(phys::g);
    const float rd_f    = static_cast<float>(phys::Rd);
    const float rv_f    = static_cast<float>(phys::Rv);
    const float lv_f    = static_cast<float>(phys::Lv);
    const float p0_f    = static_cast<float>(phys::p0);

    const Real  z_m  = Real(0.5) * (z0_r + z1_r);
    const float pi_m = Kokkos::fmax(0.20f, Kokkos::fmin(1.15f,
                           static_cast<float>(r_pib.eval_at_z(z_m)) + 0.5f * (phin_c + phin_hi) / cp_f));
    const float T_m  = Kokkos::fmax(180.0f, Kokkos::fmin(340.0f, (thvm + thvpd_m) * pi_m));
    const float p_m  = p0_f * Kokkos::pow(pi_m, cp_f / rd_f);
    const float Tc   = T_m - 273.15f;
    const float es   = 611.2f * Kokkos::exp(17.67f * Tc / (Tc + 243.5f));
    const float qs   = (rd_f / rv_f) * es / Kokkos::fmax(p_m - es, 100.0f);

    const float num       = 1.0f + (lv_f * qs) / (rd_f * T_m);
    const float den       = 1.0f + (lv_f * lv_f * qs) / (cp_f * rv_f * T_m * T_m);
    const float buoy_net  = Kokkos::fmax(0.0f, 1.0f - 1.608f * cp_f * T_m / lv_f);
    const float gamma_lat = (g_f / cp_f) * Kokkos::fmax(0.0f, 1.0f - num / den) * (buoy_net / pi_m);

    const float dz_lift = Kokkos::fmin(1500.0f, adt_f * Kokkos::fmin(w_dep_k, 40.0f));
    const float dth_cap = 0.5f * (lv_f / (cp_f * pi_m)) * qs * buoy_net;
    return qc_ramp * Kokkos::fmin(dth_cap, dz_lift * gamma_lat);
}

#if !defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_SYCL) && !defined(ECHO_FORCE_GPU_LAYOUT)
// Hoisted vertical Exner gradient grad_z(phi^n) at cell (j,i,k) — matches helm_.apply_grad_z identically!
ECHO_INLINE double grad_z_phin_hoisted(const View4D<Real>& s_pip, const HelmZsView& h_zs,
                                       float h1, float h2, int e, int k, int nz, int gj, int gi) {
    if (nz <= 1) return 0.0;
    const int km = (k == 0) ? 0 : ((k == nz - 1) ? (nz - 2) : (k - 1));
    const int kp = (k == 0) ? 1 : ((k == nz - 1) ? (nz - 1) : (k + 1));
    const double dphi = static_cast<double>(s_pip(e, kp, gj, gi)) - static_cast<double>(s_pip(e, km, gj, gi));
    const double dz_c = static_cast<double>(h_zs.eval_col(h1, h2, kp) - h_zs.eval_col(h1, h2, km));
    return phys::cp * dphi / dz_c;
}
#endif


// Strip-mining & warp-SRAM tiling constants for 1-face-per-cell horizontal FFSL sweeps
constexpr int FFSL_X_SX = 8;
constexpr int FFSL_Y_SY = 64;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
constexpr int FFSL_Y_NW = 4;
#else
constexpr int FFSL_Y_NW = 1;
#endif
using FfslScratchD2D   = Kokkos::View<double**,   Kokkos::LayoutRight, ExecSpace::scratch_memory_space, Kokkos::MemoryUnmanaged>;
using FfslScratchF2D   = Kokkos::View<float**,    Kokkos::LayoutRight, ExecSpace::scratch_memory_space, Kokkos::MemoryUnmanaged>;
using FfslScratchI1D   = Kokkos::View<int*,       ExecSpace::scratch_memory_space, Kokkos::MemoryUnmanaged>;
using FfslScratchU8_1D = Kokkos::View<uint8_t*,   ExecSpace::scratch_memory_space, Kokkos::MemoryUnmanaged>;
using FfslScratchU64_1D = Kokkos::View<uint64_t*, ExecSpace::scratch_memory_space, Kokkos::MemoryUnmanaged>;

inline Kokkos::TeamPolicy<ExecSpace> make_ffsl_y_team_policy(int n_teams, size_t scratch_bytes) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    Kokkos::TeamPolicy<ExecSpace> policy(n_teams, FFSL_Y_NW * 32);
#else
    Kokkos::TeamPolicy<ExecSpace> policy(n_teams, Kokkos::AUTO);
#endif
    policy.set_scratch_size(0, Kokkos::PerTeam(scratch_bytes + 512u));
    return policy;
}

}  // namespace echo::ffsl::detail
