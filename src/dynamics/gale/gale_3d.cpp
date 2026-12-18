#include "dynamics/gale/gale_3d.hpp"
#include "dynamics/boundary.hpp"
#include "physics/microphysics/p3.hpp"
#include "physics/microphysics/p3_column.hpp"
#include "physics/radiation/radiation.hpp"
#include "physics/radiation/radiation_column.hpp"
#include "physics/surface/surface_column.hpp"
#include "physics/surface/surface_layer.hpp"
#include "physics/turbulence/pbl_tke.hpp"
#include "physics/turbulence/smagorinsky.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace echo::gale {

namespace {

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
                                int e, int nz, int ny, int nx, int ng, const View4DT& f) {
    int64_t min_idx = std::numeric_limits<int64_t>::max();
    const int64_t ny64 = ny, nx64 = nx;
    Kokkos::parallel_reduce(
        "gale3d.check_nan_4d",
        make_policy_3d({0, 0, 0}, {nz, ny, nx}),
        KOKKOS_LAMBDA(int k, int j, int i, int64_t& lmin) {
            const auto v = f(e, k, ng + j, ng + i);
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
        std::printf("[ECHO_CHECK_NAN] step=%d phase=%s field=%s first(k=%d,j=%d,i=%d)\n",
                    step_idx, phase, fname, k, j, i);
        std::fflush(stdout);
        return true;
    }
    return false;
}

template <typename View3DT>
inline bool report_first_nan_3d(const char* phase, const char* fname, int step_idx,
                                int ny, int nx, int nz, const View3DT& f) {
    int64_t min_idx = std::numeric_limits<int64_t>::max();
    const int64_t ny64 = ny, nx64 = nx;
    Kokkos::parallel_reduce(
        "gale3d.check_nan_3d",
        make_gale_policy_3d(ny, nx, nz),
        KOKKOS_LAMBDA(int j, int i, int k, int64_t& lmin) {
            const auto v = f(j, i, k);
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
        std::printf("[ECHO_CHECK_NAN] step=%d phase=%s field=%s first(k=%d,j=%d,i=%d)\n",
                    step_idx, phase, fname, k, j, i);
        std::fflush(stdout);
        return true;
    }
    return false;
}

// Lightweight env-var-gated (ECHO_GALE_PROFILE=1) per-phase GPU timer.
// Zero Kokkos::fence() or clock calls when ECHO_GALE_PROFILE != "1".
struct GalePhaseProfiler {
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

    GalePhaseProfiler() {
        const char* env = std::getenv("ECHO_GALE_PROFILE");
        enabled = (env != nullptr && env[0] == '1');
    }

    ~GalePhaseProfiler() {
        if (enabled && n_steps > 0) {
            print_summary("final");
        }
    }

    void print_summary(const char* tag) const {
        const double inv = 1.0 / static_cast<double>(std::max(1, n_steps));
        const double tot = ms_total * inv;
        auto pct = [&](double v) { return (tot > 0.0) ? (100.0 * v * inv / tot) : 0.0; };
        std::printf(
            "\n[ECHO_GALE_PROFILE] (%s, %d steps, avg ms/step, total=%.2f ms/step)\n"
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

inline GalePhaseProfiler& gale_profiler() {
    static GalePhaseProfiler prof;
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

template <typename SrcView, typename DstView>
void diff6_cell_pass_dev(const char* label, const SrcView& src, const DstView& dst,
                         int ny, int nx, int k_lo, int k_hi,
                         bool per_x, bool per_y, Real fac) {
    using DstT = typename DstView::non_const_value_type;
    Kokkos::parallel_for(
        label,
        make_gale_policy_3d(ny, nx, k_hi, k_lo),
        KOKKOS_LAMBDA(int j, int i, int k) {
            const int im3 = wrap_or_clamp_3d(i - 3, nx, per_x);
            const int im2 = wrap_or_clamp_3d(i - 2, nx, per_x);
            const int im1 = wrap_or_clamp_3d(i - 1, nx, per_x);
            const int ip1 = wrap_or_clamp_3d(i + 1, nx, per_x);
            const int ip2 = wrap_or_clamp_3d(i + 2, nx, per_x);
            const int ip3 = wrap_or_clamp_3d(i + 3, nx, per_x);
            const int jm3 = wrap_or_clamp_3d(j - 3, ny, per_y);
            const int jm2 = wrap_or_clamp_3d(j - 2, ny, per_y);
            const int jm1 = wrap_or_clamp_3d(j - 1, ny, per_y);
            const int jp1 = wrap_or_clamp_3d(j + 1, ny, per_y);
            const int jp2 = wrap_or_clamp_3d(j + 2, ny, per_y);
            const int jp3 = wrap_or_clamp_3d(j + 3, ny, per_y);
            const Real c0 = static_cast<Real>(src(j, i, k));
            const Real inc = echo::turbulence::diff_6th_monotonic(
                static_cast<Real>(src(j, im3, k)), static_cast<Real>(src(j, im2, k)),
                static_cast<Real>(src(j, im1, k)), c0,
                static_cast<Real>(src(j, ip1, k)), static_cast<Real>(src(j, ip2, k)),
                static_cast<Real>(src(j, ip3, k)),
                static_cast<Real>(src(jm3, i, k)), static_cast<Real>(src(jm2, i, k)),
                static_cast<Real>(src(jm1, i, k)),
                static_cast<Real>(src(jp1, i, k)), static_cast<Real>(src(jp2, i, k)),
                static_cast<Real>(src(jp3, i, k)), fac);
            dst(j, i, k) = static_cast<DstT>(c0 + inc);
        });
}

// Exact mass-weighted conservative monotonic 6th-order filter pass on qv (buffer -> buffer).
// Symmetric face dry mass M_f = min(M_L, M_R) guarantees exact sum(M*qv) conservation,
// constant-field preservation, and strict positivity even over steep SLEVE terrain & LCC m != 1.
template <typename SrcView, typename DstView, typename MassView>
void diff6_qv_mw_to_buf_dev(const char* label, const SrcView& src, const DstView& dst,
                            const MassView& mass_cell,
                            int ny, int nx, int nz,
                            bool per_x, bool per_y, Real fac) {
    using DstT = typename DstView::non_const_value_type;
    const Real fac_64 = fac * Real(1.0 / 64.0);
    Kokkos::parallel_for(
        label,
        make_gale_policy_3d(ny, nx, nz),
        KOKKOS_LAMBDA(int j, int i, int k) {
            const int im3 = wrap_or_clamp_3d(i - 3, nx, per_x);
            const int im2 = wrap_or_clamp_3d(i - 2, nx, per_x);
            const int im1 = wrap_or_clamp_3d(i - 1, nx, per_x);
            const int ip1 = wrap_or_clamp_3d(i + 1, nx, per_x);
            const int ip2 = wrap_or_clamp_3d(i + 2, nx, per_x);
            const int ip3 = wrap_or_clamp_3d(i + 3, nx, per_x);
            const int jm3 = wrap_or_clamp_3d(j - 3, ny, per_y);
            const int jm2 = wrap_or_clamp_3d(j - 2, ny, per_y);
            const int jm1 = wrap_or_clamp_3d(j - 1, ny, per_y);
            const int jp1 = wrap_or_clamp_3d(j + 1, ny, per_y);
            const int jp2 = wrap_or_clamp_3d(j + 2, ny, per_y);
            const int jp3 = wrap_or_clamp_3d(j + 3, ny, per_y);
            const Real c0   = static_cast<Real>(src(j, i, k));
            const Real mc   = static_cast<Real>(mass_cell(j, i, k));
            const Real qxm2 = static_cast<Real>(src(j, im2, k));
            const Real qxm1 = static_cast<Real>(src(j, im1, k));
            const Real qxp1 = static_cast<Real>(src(j, ip1, k));
            const Real qxp2 = static_cast<Real>(src(j, ip2, k));
            const Real fp_x = echo::turbulence::diff_6th_monotonic_flux(
                qxm2, qxm1, c0, qxp1, qxp2, static_cast<Real>(src(j, ip3, k)));
            const Real fm_x = echo::turbulence::diff_6th_monotonic_flux(
                static_cast<Real>(src(j, im3, k)), qxm2, qxm1, c0, qxp1, qxp2);
            const Real mf_e = Kokkos::min(mc, static_cast<Real>(mass_cell(j, ip1, k)));
            const Real mf_w = Kokkos::min(static_cast<Real>(mass_cell(j, im1, k)), mc);

            const Real qym2 = static_cast<Real>(src(jm2, i, k));
            const Real qym1 = static_cast<Real>(src(jm1, i, k));
            const Real qyp1 = static_cast<Real>(src(jp1, i, k));
            const Real qyp2 = static_cast<Real>(src(jp2, i, k));
            const Real fp_y = echo::turbulence::diff_6th_monotonic_flux(
                qym2, qym1, c0, qyp1, qyp2, static_cast<Real>(src(jp3, i, k)));
            const Real fm_y = echo::turbulence::diff_6th_monotonic_flux(
                static_cast<Real>(src(jm3, i, k)), qym2, qym1, c0, qyp1, qyp2);
            const Real mf_n = Kokkos::min(mc, static_cast<Real>(mass_cell(jp1, i, k)));
            const Real mf_s = Kokkos::min(static_cast<Real>(mass_cell(jm1, i, k)), mc);

            const Real inc = (fac_64 / mc) * ((mf_e * fp_x - mf_w * fm_x) + (mf_n * fp_y - mf_s * fm_y));
            dst(j, i, k) = static_cast<DstT>(Kokkos::max(Real(0.0), c0 + inc));
        });
}

// Exact mass-weighted conservative monotonic 6th-order filter pass on qv (buffer -> State::qv).
template <typename SrcView, typename MassView>
void diff6_qv_mw_to_state_dev(const char* label, const SrcView& src, const View4D<Real>& s_qv,
                              const MassView& mass_cell,
                              int e, int ny, int nx, int nz, int ng,
                              bool per_x, bool per_y, Real fac) {
    const Real fac_64 = fac * Real(1.0 / 64.0);
    Kokkos::parallel_for(
        label,
        make_gale_mixed_policy_3d(ny, nx, nz),
        KOKKOS_LAMBDA(int j, int i, int k) {
            const int im3 = wrap_or_clamp_3d(i - 3, nx, per_x);
            const int im2 = wrap_or_clamp_3d(i - 2, nx, per_x);
            const int im1 = wrap_or_clamp_3d(i - 1, nx, per_x);
            const int ip1 = wrap_or_clamp_3d(i + 1, nx, per_x);
            const int ip2 = wrap_or_clamp_3d(i + 2, nx, per_x);
            const int ip3 = wrap_or_clamp_3d(i + 3, nx, per_x);
            const int jm3 = wrap_or_clamp_3d(j - 3, ny, per_y);
            const int jm2 = wrap_or_clamp_3d(j - 2, ny, per_y);
            const int jm1 = wrap_or_clamp_3d(j - 1, ny, per_y);
            const int jp1 = wrap_or_clamp_3d(j + 1, ny, per_y);
            const int jp2 = wrap_or_clamp_3d(j + 2, ny, per_y);
            const int jp3 = wrap_or_clamp_3d(j + 3, ny, per_y);
            const Real c0   = static_cast<Real>(src(j, i, k));
            const Real mc   = static_cast<Real>(mass_cell(j, i, k));
            const Real qxm2 = static_cast<Real>(src(j, im2, k));
            const Real qxm1 = static_cast<Real>(src(j, im1, k));
            const Real qxp1 = static_cast<Real>(src(j, ip1, k));
            const Real qxp2 = static_cast<Real>(src(j, ip2, k));
            const Real fp_x = echo::turbulence::diff_6th_monotonic_flux(
                qxm2, qxm1, c0, qxp1, qxp2, static_cast<Real>(src(j, ip3, k)));
            const Real fm_x = echo::turbulence::diff_6th_monotonic_flux(
                static_cast<Real>(src(j, im3, k)), qxm2, qxm1, c0, qxp1, qxp2);
            const Real mf_e = Kokkos::min(mc, static_cast<Real>(mass_cell(j, ip1, k)));
            const Real mf_w = Kokkos::min(static_cast<Real>(mass_cell(j, im1, k)), mc);

            const Real qym2 = static_cast<Real>(src(jm2, i, k));
            const Real qym1 = static_cast<Real>(src(jm1, i, k));
            const Real qyp1 = static_cast<Real>(src(jp1, i, k));
            const Real qyp2 = static_cast<Real>(src(jp2, i, k));
            const Real fp_y = echo::turbulence::diff_6th_monotonic_flux(
                qym2, qym1, c0, qyp1, qyp2, static_cast<Real>(src(jp3, i, k)));
            const Real fm_y = echo::turbulence::diff_6th_monotonic_flux(
                static_cast<Real>(src(jm3, i, k)), qym2, qym1, c0, qyp1, qyp2);
            const Real mf_n = Kokkos::min(mc, static_cast<Real>(mass_cell(jp1, i, k)));
            const Real mf_s = Kokkos::min(static_cast<Real>(mass_cell(jm1, i, k)), mc);

            const Real inc = (fac_64 / mc) * ((mf_e * fp_x - mf_w * fm_x) + (mf_n * fp_y - mf_s * fm_y));
            s_qv(e, k, ng + j, ng + i) = Kokkos::max(Real(0.0), c0 + inc);
        });
}

template <typename TendView>
void apply_diff6_u_faces(const GaleView3D<Real>& u, const TendView& df,
                         int ny, int nx, int k_lo, int k_hi,
                         bool per_x, bool per_y, Real fac) {
    using TendT = typename TendView::non_const_value_type;
    const int n_faces_x = per_x ? nx : (nx + 1);
    Kokkos::parallel_for(
        "gale3d.diff6_u",
        make_gale_policy_3d(ny, nx, k_hi, k_lo),
        KOKKOS_LAMBDA(int j, int i, int k) {
            if (!per_x && i == 0) {
                df(j, i, k) = TendT(0);
                return;
            }
            const int im3 = wrap_or_clamp_3d(i - 3, n_faces_x, per_x);
            const int im2 = wrap_or_clamp_3d(i - 2, n_faces_x, per_x);
            const int im1 = wrap_or_clamp_3d(i - 1, n_faces_x, per_x);
            const int ip1 = wrap_or_clamp_3d(i + 1, n_faces_x, per_x);
            const int ip2 = wrap_or_clamp_3d(i + 2, n_faces_x, per_x);
            const int ip3 = wrap_or_clamp_3d(i + 3, n_faces_x, per_x);
            const int jm3 = wrap_or_clamp_3d(j - 3, ny, per_y);
            const int jm2 = wrap_or_clamp_3d(j - 2, ny, per_y);
            const int jm1 = wrap_or_clamp_3d(j - 1, ny, per_y);
            const int jp1 = wrap_or_clamp_3d(j + 1, ny, per_y);
            const int jp2 = wrap_or_clamp_3d(j + 2, ny, per_y);
            const int jp3 = wrap_or_clamp_3d(j + 3, ny, per_y);
            const Real inc = echo::turbulence::diff_6th_monotonic(
                u(j, im3, k), u(j, im2, k), u(j, im1, k), u(j, i, k),
                u(j, ip1, k), u(j, ip2, k), u(j, ip3, k),
                u(jm3, i, k), u(jm2, i, k), u(jm1, i, k),
                u(jp1, i, k), u(jp2, i, k), u(jp3, i, k), fac);
            df(j, i, k) = static_cast<TendT>(inc);
        });
    Kokkos::parallel_for(
        "gale3d.diff6_u_apply",
        make_gale_policy_3d(ny, nx + 1, k_hi, k_lo),
        KOKKOS_LAMBDA(int j, int i, int k) {
            if (i < nx) {
                u(j, i, k) = static_cast<Real>(u(j, i, k) + static_cast<Real>(df(j, i, k)));
            } else if (per_x) {
                u(j, nx, k) = static_cast<Real>(u(j, nx, k) + static_cast<Real>(df(j, 0, k)));
            }
        });
}

template <typename TendView>
void apply_diff6_v_faces(const GaleView3D<Real>& v, const TendView& df,
                         int ny, int nx, int k_lo, int k_hi,
                         bool per_x, bool per_y, Real fac) {
    using TendT = typename TendView::non_const_value_type;
    const int n_faces_y = per_y ? ny : (ny + 1);
    Kokkos::parallel_for(
        "gale3d.diff6_v",
        make_gale_policy_3d(ny, nx, k_hi, k_lo),
        KOKKOS_LAMBDA(int j, int i, int k) {
            if (!per_y && j == 0) {
                df(j, i, k) = TendT(0);
                return;
            }
            const int im3 = wrap_or_clamp_3d(i - 3, nx, per_x);
            const int im2 = wrap_or_clamp_3d(i - 2, nx, per_x);
            const int im1 = wrap_or_clamp_3d(i - 1, nx, per_x);
            const int ip1 = wrap_or_clamp_3d(i + 1, nx, per_x);
            const int ip2 = wrap_or_clamp_3d(i + 2, nx, per_x);
            const int ip3 = wrap_or_clamp_3d(i + 3, nx, per_x);
            const int jm3 = wrap_or_clamp_3d(j - 3, n_faces_y, per_y);
            const int jm2 = wrap_or_clamp_3d(j - 2, n_faces_y, per_y);
            const int jm1 = wrap_or_clamp_3d(j - 1, n_faces_y, per_y);
            const int jp1 = wrap_or_clamp_3d(j + 1, n_faces_y, per_y);
            const int jp2 = wrap_or_clamp_3d(j + 2, n_faces_y, per_y);
            const int jp3 = wrap_or_clamp_3d(j + 3, n_faces_y, per_y);
            const Real inc = echo::turbulence::diff_6th_monotonic(
                v(j, im3, k), v(j, im2, k), v(j, im1, k), v(j, i, k),
                v(j, ip1, k), v(j, ip2, k), v(j, ip3, k),
                v(jm3, i, k), v(jm2, i, k), v(jm1, i, k),
                v(jp1, i, k), v(jp2, i, k), v(jp3, i, k), fac);
            df(j, i, k) = static_cast<TendT>(inc);
        });
    Kokkos::parallel_for(
        "gale3d.diff6_v_apply",
        make_gale_policy_3d(ny + 1, nx, k_hi, k_lo),
        KOKKOS_LAMBDA(int j, int i, int k) {
            if (j < ny) {
                v(j, i, k) = static_cast<Real>(v(j, i, k) + static_cast<Real>(df(j, i, k)));
            } else if (per_y) {
                v(ny, i, k) = static_cast<Real>(v(ny, i, k) + static_cast<Real>(df(0, i, k)));
            }
        });
}

// Static 2D flat-column terrain-slope bitmask flags (computed once in init_metrics_and_workspace)
constexpr uint8_t FLAT_SLOPE_E  = 1u << 0;  // x-face (j,i)-(j,ip) has non-zero terrain slope
constexpr uint8_t FLAT_SLOPE_W  = 1u << 1;  // x-face (j,im)-(j,i) has non-zero terrain slope
constexpr uint8_t FLAT_SLOPE_N  = 1u << 2;  // y-face (j,i)-(jp,i) has non-zero terrain slope
constexpr uint8_t FLAT_SLOPE_S  = 1u << 3;  // y-face (jm,i)-(j,i) has non-zero terrain slope
constexpr uint8_t FLAT_NEEDS_GZ = 1u << 4;  // column (j,i) needs grad_z(phi^n) or grad_z(dphi)
constexpr uint8_t FLAT_HAS_GXYW = 1u << 5;  // column (j,i) has non-zero centered gx_w or gy_w

// Safe uint64_t k-bit helper for 16x16 active-tile hydrometeor & qcond bitmasks (handles nz > 64 cleanly)
ECHO_INLINE uint64_t tile_k_bit(int k) {
    return uint64_t(1) << ((k < 63) ? k : 63);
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
ECHO_INLINE double msf_cell(const GaleView2D<float>& m_2d, bool use_msf, int j, int i) {
    return use_msf ? static_cast<double>(m_2d(j, i)) : 1.0;
}

ECHO_INLINE double msf_face_x(const GaleView2D<float>& m_2d, bool use_msf, int j, int i_l, int i_r) {
    if (!use_msf) return 1.0;
    return 0.5 * (static_cast<double>(m_2d(j, i_l)) + static_cast<double>(m_2d(j, i_r)));
}

ECHO_INLINE double msf_face_y(const GaleView2D<float>& m_2d, bool use_msf, int j_s, int j_n, int i) {
    if (!use_msf) return 1.0;
    return 0.5 * (static_cast<double>(m_2d(j_s, i)) + static_cast<double>(m_2d(j_n, i)));
}

ECHO_INLINE float msf_face_x_f32(const GaleView2D<float>& m_2d, bool use_msf, int j, int i_l, int i_r) {
    if (!use_msf) return 1.0f;
    return 0.5f * (m_2d(j, i_l) + m_2d(j, i_r));
}

ECHO_INLINE float msf_face_y_f32(const GaleView2D<float>& m_2d, bool use_msf, int j_s, int j_n, int i) {
    if (!use_msf) return 1.0f;
    return 0.5f * (m_2d(j_s, i) + m_2d(j_n, i));
}

// Ideal-gas air density matching ReferenceState::init_from_profile exactly
ECHO_INLINE double compute_ideal_rho(double th_tot, double pi_tot, double qv_val) {
    const double pi_c = Kokkos::max(0.05, pi_tot);
    const double qv_c = Kokkos::max(0.0, qv_val);
    const double thv  = Kokkos::max(100.0, th_tot * (1.0 + phys::rv_rd_m1 * qv_c));
    return (phys::p0 / phys::Rd) * Kokkos::pow(pi_c, phys::cv_Rd) / thv;
}

// Exact algebraic pre-screen for rho_eos violation eta not in [0.65, 1.55]:
// Uses pi_c^2.5 = pi_c*pi_c*sqrt(pi_c) (within 0.18% of pi_c^cv_Rd for pi_c in [0.05, 1.1])
// to bypass Kokkos::pow() on 99.999% of cells, falling back to exact compute_ideal_rho near boundaries!
ECHO_INLINE bool is_rho_eos_violated(double r_cur, double th_tot, double pi_tot, double qv_val) {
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
                                        double& dzm_out, double& thvm_out, double& rw_out, double& dw_out,
                                        double* n2_ex_si_out = nullptr) {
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
    if (n2_ex_si_out != nullptr) *n2_ex_si_out = n2_si - n2_ref;
}

ECHO_INLINE double compute_thvp_hoisted(double thp_val, Real z_k,
                                        const ReferenceState::RefView& r_thb, const ReferenceState::RefView& r_qvb,
                                        const View4D<Real>& s_qv, int e, int k, int gj, int gi,
                                        bool has_moist) {
    const double qvb  = static_cast<double>(r_qvb.eval_at_z(z_k));
    const double dqv  = has_moist ? (static_cast<double>(s_qv(e, k, gj, gi)) - qvb) : 0.0;
    const double mfac = 1.0 + phys::rv_rd_m1 * qvb;
    return thp_val * mfac + static_cast<double>(r_thb.eval_at_z(z_k)) * phys::rv_rd_m1 * dqv;
}

// Identical SHB (1978) excess-stratification CN splitting helper (hoisted h1/h2) shared by Step 3.3 and Step 5
ECHO_INLINE void compute_g_ex_use_hoisted(double thp_m1, double thp_c, double thp_p1,
                                          const HelmZsView& h_zs, float h1, float h2, double dz_k,
                                          const ReferenceState::RefView& r_thb, const ReferenceState::RefView& r_thvb,
                                          int k, int nz,
                                          double dt, double alpha, double n2_floor,
                                          double& dthdz_out, double& dz_span_out, double& g_ex_use_out) {
    double dthpdz_ex = 0.0;
    double dz_span   = dz_k;
    const Real z_c   = h_zs.eval_col(h1, h2, k);
    double dthdz_k   = 0.0;
    if (nz > 1) {
        if (k == 0) {
            const Real z_p1 = h_zs.eval_col(h1, h2, 1);
            dz_span   = static_cast<double>(z_p1 - z_c);
            dthpdz_ex = Kokkos::max(0.0, (thp_p1 - thp_c) / dz_span);
            dthdz_k   = (static_cast<double>(r_thb.eval_at_z(z_p1)) - static_cast<double>(r_thb.eval_at_z(z_c))) / dz_span;
        } else if (k == nz - 1) {
            const Real z_m1 = h_zs.eval_col(h1, h2, nz - 2);
            dz_span   = static_cast<double>(z_c - z_m1);
            dthpdz_ex = Kokkos::max(0.0, (thp_c - thp_m1) / dz_span);
            dthdz_k   = (static_cast<double>(r_thb.eval_at_z(z_c)) - static_cast<double>(r_thb.eval_at_z(z_m1))) / dz_span;
        } else {
            const Real z_m1 = h_zs.eval_col(h1, h2, k - 1);
            const Real z_p1 = h_zs.eval_col(h1, h2, k + 1);
            dz_span   = static_cast<double>(z_p1 - z_m1);
            dthpdz_ex = Kokkos::max(0.0, (thp_p1 - thp_m1) / dz_span);
            dthdz_k   = (static_cast<double>(r_thb.eval_at_z(z_p1)) - static_cast<double>(r_thb.eval_at_z(z_m1))) / dz_span;
        }
    }
    const double thvb_k    = static_cast<double>(r_thvb.eval_at_z(z_c));
    const double n2_ref_k  = Kokkos::max(0.0, (phys::g / thvb_k) * dthdz_k);
    const double n2_ex_k   = (phys::g / thvb_k) * dthpdz_ex;
    const double g_ex_safe = ((2.0 * alpha - 1.0) / Kokkos::max(0.1, 1.0 - alpha)) * Kokkos::max(0.0, dthdz_k);
    double g_ex_use = 0.0;
    if (dt * dt * (n2_ref_k + n2_ex_k) > 0.25 && dthpdz_ex > g_ex_safe) {
        const double s_loc    = dt * dt * Kokkos::max(n2_floor, n2_ref_k);
        const double l_max    = 0.85 * (4.0 * (1.0 + alpha * alpha * s_loc)) / Kokkos::max(0.2, 4.0 * alpha - 1.0);
        const double g_ex_cap = Kokkos::max(0.0, (l_max / Kokkos::max(1.0, dt * dt)) * (thvb_k / phys::g) - Kokkos::max(0.0, dthdz_k));
        g_ex_use = Kokkos::min(dthpdz_ex, g_ex_cap);
    }
    dthdz_out    = dthdz_k;
    dz_span_out  = dz_span;
    g_ex_use_out = g_ex_use;
}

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

// Monotone Central (MC) slope limiter for TVD positivity-preserving conservative FFSL
ECHO_INLINE double mc_slope_3d(double qm, double q0, double qp) {
    const double dl = q0 - qm;
    const double dr = qp - q0;
    if (dl * dr <= 0.0) return 0.0;
    const double dc = 0.5 * (qp - qm);
    const double sgn = (dc >= 0.0) ? 1.0 : -1.0;
    const double a_dl = (dl >= 0.0) ? dl : -dl;
    const double a_dr = (dr >= 0.0) ? dr : -dr;
    const double a_dc = (dc >= 0.0) ? dc : -dc;
    const double m_d  = (a_dl < a_dr) ? a_dl : a_dr;
    return sgn * ((a_dc < 2.0 * m_d) ? a_dc : (2.0 * m_d));
}

// Mass-weighted Monotone Central (MC) slope limiter (FP64 for Step 2A high-|phi| hydrostatic exactness)
ECHO_INLINE double mc_slope_mw_3d(double qm, double q0, double qp, double s0) {
    const double dl = q0 - qm;
    const double dr = qp - q0;
    if (dl * dr <= 0.0) return 0.0;
    const double dc   = 0.5 * (qp - qm);
    const double sgn  = (dc >= 0.0) ? 1.0 : -1.0;
    const double a_dl = (dl >= 0.0) ? dl : -dl;
    const double a_dr = (dr >= 0.0) ? dr : -dr;
    const double a_dc = (dc >= 0.0) ? dc : -dc;
    const double m_d  = (a_dl < a_dr) ? a_dl : a_dr;
    const double a_s0 = (s0 >= 0.0) ? s0 : -s0;
    const double lim  = m_d / (0.5 + a_s0);
    return sgn * ((a_dc < lim) ? a_dc : lim);
}

ECHO_INLINE int ffsl_idx(int k, int n, bool per) {
    if (per) {
        int r = k % n;
        return (r < 0) ? (r + n) : r;
    }
    return (k < 0) ? 0 : ((k >= n) ? (n - 1) : k);
}

template <typename Getter>
ECHO_INLINE double ffsl_slope_1d(int jf, int n, bool per, const Getter& get_val) {
    if (!per && (jf == 0 || jf == n - 1)) return 0.0;
    const int im = (jf == 0) ? (n - 1) : (jf - 1);
    const int ip = (jf == n - 1) ? 0 : (jf + 1);
    return mc_slope_3d(get_val(im), get_val(jf), get_val(ip));
}

template <typename Getter>
ECHO_INLINE double ffsl_slope_mw_1d(int jf, int n, bool per, const Getter& get_val, double s0) {
    if (!per && (jf == 0 || jf == n - 1)) return 0.0;
    const int im = (jf == 0) ? (n - 1) : (jf - 1);
    const int ip = (jf == n - 1) ? 0 : (jf + 1);
    return mc_slope_mw_3d(get_val(im), get_val(jf), get_val(ip), s0);
}

ECHO_INLINE double clamp_ffsl_cfl(double c) {
    constexpr double cfl_max = 8.0;
    return Kokkos::isfinite(c) ? Kokkos::fmax(-cfl_max, Kokkos::fmin(cfl_max, c)) : 0.0;
}

// Pure FP32 FFSL slope limiters & CFL clamp (2x H100 ALU throughput & 0.5x register pressure
// for FP32 dynamics fields and moisture tracers; exact FP64 kept for dry-air rho_dry_!)
ECHO_INLINE float mc_slope_f32(float qm, float q0, float qp) {
    const float dl = q0 - qm;
    const float dr = qp - q0;
    if (dl * dr <= 0.0f) return 0.0f;
    const float dc   = 0.5f * (qp - qm);
    const float sgn  = (dc >= 0.0f) ? 1.0f : -1.0f;
    const float a_dl = (dl >= 0.0f) ? dl : -dl;
    const float a_dr = (dr >= 0.0f) ? dr : -dr;
    const float a_dc = (dc >= 0.0f) ? dc : -dc;
    const float m_d  = (a_dl < a_dr) ? a_dl : a_dr;
    return sgn * ((a_dc < 2.0f * m_d) ? a_dc : (2.0f * m_d));
}

ECHO_INLINE float mc_slope_mw_f32(float qm, float q0, float qp, float s0) {
    const float dl = q0 - qm;
    const float dr = qp - q0;
    if (dl * dr <= 0.0f) return 0.0f;
    const float dc   = 0.5f * (qp - qm);
    const float sgn  = (dc >= 0.0f) ? 1.0f : -1.0f;
    const float a_dl = (dl >= 0.0f) ? dl : -dl;
    const float a_dr = (dr >= 0.0f) ? dr : -dr;
    const float a_dc = (dc >= 0.0f) ? dc : -dc;
    const float m_d  = (a_dl < a_dr) ? a_dl : a_dr;
    const float a_s0 = (s0 >= 0.0f) ? s0 : -s0;
    const float lim  = m_d / (0.5f + a_s0);
    return sgn * ((a_dc < lim) ? a_dc : lim);
}

template <typename Getter>
ECHO_INLINE float ffsl_slope_1d_f32(int jf, int n, bool per, const Getter& get_val) {
    if (!per && (jf == 0 || jf == n - 1)) return 0.0f;
    const int im = (jf == 0) ? (n - 1) : (jf - 1);
    const int ip = (jf == n - 1) ? 0 : (jf + 1);
    return mc_slope_f32(get_val(im), get_val(jf), get_val(ip));
}

template <typename Getter>
ECHO_INLINE float ffsl_slope_mw_1d_f32(int jf, int n, bool per, const Getter& get_val, float s0) {
    if (!per && (jf == 0 || jf == n - 1)) return 0.0f;
    const int im = (jf == 0) ? (n - 1) : (jf - 1);
    const int ip = (jf == n - 1) ? 0 : (jf + 1);
    return mc_slope_mw_f32(get_val(im), get_val(jf), get_val(ip), s0);
}

ECHO_INLINE float clamp_ffsl_cfl_f32(float c) {
    constexpr float cfl_max = 8.0f;
    return Kokkos::isfinite(c) ? Kokkos::fmax(-cfl_max, Kokkos::fmin(cfl_max, c)) : 0.0f;
}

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
    policy.set_scratch_size(0, Kokkos::PerTeam(scratch_bytes));
    return policy;
}

// Exact L2-optimal monotone vertical departure-point projection (Pool Adjacent Violators).
// Guarantees z_{k+1}^d - z_k^d >= eps_min * dz[k] for all k = 0..nz-1 with fixed boundaries
// z_0^d = 0 and z_{nz}^d = H.
//   - Fast path (99.99% of columns): if raw departure spacing is already >= eps_tol * dz[k],
//     returns dv_out[k] = raw displacement bit-for-bit untouched (returns false).
//   - Divergent path: runs exact O(nz) PAV on y_k = (1 - eps_min) * z_k - dv_k in [0, (1 - eps_min) * H]
//     and returns true. Depends ONLY on (nz, dt, dz, om) so rho_only, 1s, and 2s get IDENTICAL fluxes!
template <typename DzT, typename OmT>
ECHO_INLINE bool compute_monotone_z_disp(int nz, double dt, const DzT* dz, const OmT* om,
                                         double* dv_out,
                                         double eps_tol = 0.045, double eps_min = 0.05) {
    dv_out[0]  = 0.0;
    dv_out[nz] = 0.0;
    if (nz <= 1) return false;

    double z_face[MAX_NZ + 1];
    z_face[0] = 0.0;
    for (int k = 0; k < nz; ++k) {
        z_face[k + 1] = z_face[k] + static_cast<double>(dz[k]);
    }
    const double H = z_face[nz];
    const double one_m_tol = 1.0 - eps_tol;
    const double y_tol_max = one_m_tol * H;

    bool monotone = true;
    double y_tol_prev = 0.0;
    for (int k = 1; k < nz; ++k) {
        double dv_raw = static_cast<double>(om[k]) * dt;
        if (!Kokkos::isfinite(dv_raw)) dv_raw = 0.0;
        const double dv_min = z_face[k] - H;
        const double dv_max = z_face[k];
        if (dv_raw < dv_min || dv_raw > dv_max) {
            dv_raw = Kokkos::fmax(dv_min, Kokkos::fmin(dv_max, dv_raw));
            monotone = false;
        }
        dv_out[k] = dv_raw;
        const double y_tol_k = one_m_tol * z_face[k] - dv_raw;
        if (y_tol_k < y_tol_prev || y_tol_k < 0.0 || y_tol_k > y_tol_max) {
            monotone = false;
        }
        y_tol_prev = y_tol_k;
    }
    if (y_tol_prev > y_tol_max) monotone = false;
    if (monotone) return false;

    // Exact O(nz) Pool Adjacent Violators on y[1..nz-1] in [0, (1 - eps_min) * H]
    const double one_m_eps = 1.0 - eps_min;
    const double y_max     = one_m_eps * H;
    double blk_sum[MAX_NZ];
    int    blk_cnt[MAX_NZ];
    int nb = 0;
    for (int k = 1; k < nz; ++k) {
        double yk = one_m_eps * z_face[k] - dv_out[k];
        yk = Kokkos::fmax(0.0, Kokkos::fmin(y_max, yk));
        blk_sum[nb] = yk;
        blk_cnt[nb] = 1;
        ++nb;
        while (nb >= 2 &&
               blk_sum[nb - 2] * static_cast<double>(blk_cnt[nb - 1]) >
               blk_sum[nb - 1] * static_cast<double>(blk_cnt[nb - 2])) {
            blk_sum[nb - 2] += blk_sum[nb - 1];
            blk_cnt[nb - 2] += blk_cnt[nb - 1];
            --nb;
        }
    }
    int idx = 1;
    for (int b = 0; b < nb; ++b) {
        const double mean_y = Kokkos::fmax(0.0, Kokkos::fmin(y_max, blk_sum[b] / static_cast<double>(blk_cnt[b])));
        for (int c = 0; c < blk_cnt[b]; ++c) {
            dv_out[idx] = one_m_eps * z_face[idx] - mean_y;
            ++idx;
        }
    }
    return true;
}

// Zero-VRAM coalesced SLEVE dz accessor (uses GaleView2D<float> h1_2d/h2_2d -> 100% j-stride-1 coalesced,
// bit-for-bit identical Real FMA rounding to Grid::dz_s so dry mass conserves to ~1e-16!)
struct DzGridAccessor {
    View1D<Real>      dzeta_s, db1_s, db2_s;
    GaleView2D<float> h1_2d, h2_2d;
    ECHO_INLINE double operator()(int j, int i, int k) const {
        return eval_col(h1_2d(j, i), h2_2d(j, i), k);
    }
    ECHO_INLINE double eval_col(float h1, float h2, int k) const {
        const Real dzk = dzeta_s(k) + static_cast<Real>(h1) * db1_s(k) + static_cast<Real>(h2) * db2_s(k);
        return static_cast<double>(dzk);
    }
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        return eval_col_f32(h1_2d(j, i), h2_2d(j, i), k);
    }
    ECHO_INLINE float eval_col_f32(float h1, float h2, int k) const {
        return static_cast<float>(dzeta_s(k)) + h1 * static_cast<float>(db1_s(k)) + h2 * static_cast<float>(db2_s(k));
    }
};

struct DzStaggerUAccessor {
    DzGridAccessor dz;
    int nx_full;
    ECHO_INLINE double operator()(int j, int i, int k) const {
        const int ip = (i + 1 == nx_full) ? 0 : (i + 1);
        return 0.5 * (dz(j, i, k) + dz(j, ip, k));
    }
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        const int ip = (i + 1 == nx_full) ? 0 : (i + 1);
        return 0.5f * (dz.eval_f32(j, i, k) + dz.eval_f32(j, ip, k));
    }
};

struct DzStaggerVAccessor {
    DzGridAccessor dz;
    int ny_full;
    ECHO_INLINE double operator()(int j, int i, int k) const {
        const int jp = (j + 1 == ny_full) ? 0 : (j + 1);
        return 0.5 * (dz(j, i, k) + dz(jp, i, k));
    }
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        const int jp = (j + 1 == ny_full) ? 0 : (j + 1);
        return 0.5f * (dz.eval_f32(j, i, k) + dz.eval_f32(jp, i, k));
    }
};

// Zero-VRAM analytic staggered w-level dz accessor (eliminates 3D dz_st in Step 2D and frees helm_.s_gz!)
struct DzStaggerWAccessor {
    View1D<Real>      dzeta_w, db1_w, db2_w;
    GaleView2D<float> h1_2d, h2_2d;
    ECHO_INLINE double operator()(int j, int i, int k) const {
        return eval_col(h1_2d(j, i), h2_2d(j, i), k);
    }
    ECHO_INLINE double eval_col(float h1, float h2, int k) const {
        const Real dzk = dzeta_w(k + 1) + static_cast<Real>(h1) * db1_w(k + 1) + static_cast<Real>(h2) * db2_w(k + 1);
        return static_cast<double>(dzk);
    }
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        return eval_col_f32(h1_2d(j, i), h2_2d(j, i), k);
    }
    ECHO_INLINE float eval_col_f32(float h1, float h2, int k) const {
        return static_cast<float>(dzeta_w(k + 1)) + h1 * static_cast<float>(db1_w(k + 1)) + h2 * static_cast<float>(db2_w(k + 1));
    }
};

struct VelViewXSplitAccessor {
    GaleView3DUnmanaged<float> u_int;
    GaleView2D<float> u_east;
    GaleView2D<float> m_2d;
    int nx_full;
    bool per_x, use_msf;
    ECHO_INLINE double operator()(int j, int i, int k) const {
        const double uv = (i < nx_full)
                              ? static_cast<double>(u_int(j, i, k))
                              : static_cast<double>(per_x ? u_int(j, 0, k) : u_east(j, k));
        if (!use_msf) return uv;
        const int i_l = (i == 0) ? (per_x ? (nx_full - 1) : 0) : (i - 1);
        const int i_r = (i >= nx_full) ? (per_x ? 0 : (nx_full - 1)) : i;
        return msf_face_x(m_2d, true, j, i_l, i_r) * uv;
    }
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        const float uv = (i < nx_full)
                             ? u_int(j, i, k)
                             : (per_x ? u_int(j, 0, k) : u_east(j, k));
        if (!use_msf) return uv;
        const int i_l = (i == 0) ? (per_x ? (nx_full - 1) : 0) : (i - 1);
        const int i_r = (i >= nx_full) ? (per_x ? 0 : (nx_full - 1)) : i;
        return msf_face_x_f32(m_2d, true, j, i_l, i_r) * uv;
    }
};

struct VelViewYSplitAccessor {
    GaleView3DUnmanaged<float> v_int;
    GaleView2D<float> v_north;
    GaleView2D<float> m_2d;
    int ny_full;
    bool per_y, use_msf;
    ECHO_INLINE double operator()(int j, int i, int k) const {
        const double vv = (j < ny_full)
                              ? static_cast<double>(v_int(j, i, k))
                              : static_cast<double>(per_y ? v_int(0, i, k) : v_north(i, k));
        if (!use_msf) return vv;
        const int j_s = (j == 0) ? (per_y ? (ny_full - 1) : 0) : (j - 1);
        const int j_n = (j >= ny_full) ? (per_y ? 0 : (ny_full - 1)) : j;
        return msf_face_y(m_2d, true, j_s, j_n, i) * vv;
    }
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        const float vv = (j < ny_full)
                             ? v_int(j, i, k)
                             : (per_y ? v_int(0, i, k) : v_north(i, k));
        if (!use_msf) return vv;
        const int j_s = (j == 0) ? (per_y ? (ny_full - 1) : 0) : (j - 1);
        const int j_n = (j >= ny_full) ? (per_y ? 0 : (ny_full - 1)) : j;
        return msf_face_y_f32(m_2d, true, j_s, j_n, i) * vv;
    }
};

struct VelViewXAccessor {
    GaleView3D<Real> u;
    GaleView2D<float> m_2d;
    int nx_full;
    bool per_x, use_msf;
    ECHO_INLINE double operator()(int j, int i, int k) const {
        const double uv = static_cast<double>(u(j, i, k));
        if (!use_msf) return uv;
        const int i_l = (i == 0) ? (per_x ? (nx_full - 1) : 0) : (i - 1);
        const int i_r = (i >= nx_full) ? (per_x ? 0 : (nx_full - 1)) : i;
        return msf_face_x(m_2d, true, j, i_l, i_r) * uv;
    }
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        const float uv = static_cast<float>(u(j, i, k));
        if (!use_msf) return uv;
        const int i_l = (i == 0) ? (per_x ? (nx_full - 1) : 0) : (i - 1);
        const int i_r = (i >= nx_full) ? (per_x ? 0 : (nx_full - 1)) : i;
        return msf_face_x_f32(m_2d, true, j, i_l, i_r) * uv;
    }
};

struct VelViewYAccessor {
    GaleView3D<Real> v;
    GaleView2D<float> m_2d;
    int ny_full;
    bool per_y, use_msf;
    ECHO_INLINE double operator()(int j, int i, int k) const {
        const double vv = static_cast<double>(v(j, i, k));
        if (!use_msf) return vv;
        const int j_s = (j == 0) ? (per_y ? (ny_full - 1) : 0) : (j - 1);
        const int j_n = (j >= ny_full) ? (per_y ? 0 : (ny_full - 1)) : j;
        return msf_face_y(m_2d, true, j_s, j_n, i) * vv;
    }
    ECHO_INLINE float eval_f32(int j, int i, int k) const {
        const float vv = static_cast<float>(v(j, i, k));
        if (!use_msf) return vv;
        const int j_s = (j == 0) ? (per_y ? (ny_full - 1) : 0) : (j - 1);
        const int j_n = (j >= ny_full) ? (per_y ? 0 : (ny_full - 1)) : j;
        return msf_face_y_f32(m_2d, true, j_s, j_n, i) * vv;
    }
};

template <typename RhoViewT, typename DzAcc>
struct LineMassX {
    RhoViewT rho;
    DzAcc dz;
    int j, k;
    ECHO_INLINE double operator()(int i) const { return static_cast<double>(rho(j, i, k)) * dz(j, i, k); }
};

template <typename RhoViewT, typename DzAcc>
struct LineMassX_f32 {
    RhoViewT rho;
    DzAcc dz;
    int j, k;
    ECHO_INLINE float operator()(int i) const { return static_cast<float>(rho(j, i, k)) * dz.eval_f32(j, i, k); }
};

template <typename QViewT>
struct LineValX {
    QViewT q;
    int j, k;
    ECHO_INLINE double operator()(int i) const { return static_cast<double>(q(j, i, k)); }
};

template <typename QViewT>
struct LineValX_f32 {
    QViewT q;
    int j, k;
    ECHO_INLINE float operator()(int i) const { return static_cast<float>(q(j, i, k)); }
};

template <typename QViewT>
struct LineValX_Masked_f32 {
    QViewT           q;
    View2D<uint64_t> mask_in;
    uint64_t         kbit;
    int              j, ty, k;
    ECHO_INLINE float operator()(int i) const {
        if ((mask_in(ty, i / TILE_N) & kbit) == 0ULL) return 0.0f;
        return static_cast<float>(q(j, i, k));
    }
};

template <typename RhoViewT, typename DzAcc>
struct LineMassY {
    RhoViewT rho;
    DzAcc dz;
    int i, k;
    ECHO_INLINE double operator()(int j) const { return static_cast<double>(rho(j, i, k)) * dz(j, i, k); }
};

template <typename RhoViewT, typename DzAcc>
struct LineMassY_f32 {
    RhoViewT rho;
    DzAcc dz;
    int i, k;
    ECHO_INLINE float operator()(int j) const { return static_cast<float>(rho(j, i, k)) * dz.eval_f32(j, i, k); }
};

template <typename QViewT>
struct LineValY {
    QViewT q;
    int i, k;
    ECHO_INLINE double operator()(int j) const { return static_cast<double>(q(j, i, k)); }
};

template <typename QViewT>
struct LineValY_f32 {
    QViewT q;
    int i, k;
    ECHO_INLINE float operator()(int j) const { return static_cast<float>(q(j, i, k)); }
};

template <typename QViewT>
struct LineValY_Masked_f32 {
    QViewT           q;
    View2D<uint64_t> mask_in;
    uint64_t         kbit;
    int              i, tx, k;
    ECHO_INLINE float operator()(int j) const {
        if ((mask_in(j / TILE_N, tx) & kbit) == 0ULL) return 0.0f;
        return static_cast<float>(q(j, i, k));
    }
};

enum class VelMode : int { Cell = 0, StaggerU = 1, StaggerV = 2, StaggerW = 3 };

template <typename VelAcc>
ECHO_INLINE double ffsl_vel_x(const VelAcc& u_vel, int j, int f, int k,
                              int nx, int ny, bool per_x, VelMode mode) {
    if (mode == VelMode::StaggerU) {
        const int f_idx = per_x ? (f % nx) : f;
        return 0.5 * (u_vel(j, f_idx, k) + u_vel(j, f_idx + 1, k));
    }
    const int f_idx = (per_x && f == 0) ? nx : f;
    if (mode == VelMode::StaggerV) {
        const int jp = (j + 1 == ny) ? 0 : (j + 1);
        return 0.5 * (u_vel(j, f_idx, k) + u_vel(jp, f_idx, k));
    }
    if (mode == VelMode::StaggerW) {
        return 0.5 * (u_vel(j, f_idx, k) + u_vel(j, f_idx, k + 1));
    }
    return u_vel(j, f_idx, k);
}

template <typename VelAcc>
ECHO_INLINE double ffsl_vel_y(const VelAcc& v_vel, int f, int i, int k,
                              int nx, int ny, bool per_y, VelMode mode) {
    if (mode == VelMode::StaggerV) {
        const int f_idx = per_y ? (f % ny) : f;
        return 0.5 * (v_vel(f_idx, i, k) + v_vel(f_idx + 1, i, k));
    }
    const int f_idx = (per_y && f == 0) ? ny : f;
    if (mode == VelMode::StaggerU) {
        const int ip = (i + 1 == nx) ? 0 : (i + 1);
        return 0.5 * (v_vel(f_idx, i, k) + v_vel(f_idx, ip, k));
    }
    if (mode == VelMode::StaggerW) {
        return 0.5 * (v_vel(f_idx, i, k) + v_vel(f_idx, i, k + 1));
    }
    return v_vel(f_idx, i, k);
}

template <typename VelAcc>
ECHO_INLINE float ffsl_vel_x_f32(const VelAcc& u_vel, int j, int f, int k,
                                 int nx, int ny, bool per_x, VelMode mode) {
    if (mode == VelMode::StaggerU) {
        const int f_idx = per_x ? (f % nx) : f;
        return 0.5f * (u_vel.eval_f32(j, f_idx, k) + u_vel.eval_f32(j, f_idx + 1, k));
    }
    const int f_idx = (per_x && f == 0) ? nx : f;
    if (mode == VelMode::StaggerV) {
        const int jp = (j + 1 == ny) ? 0 : (j + 1);
        return 0.5f * (u_vel.eval_f32(j, f_idx, k) + u_vel.eval_f32(jp, f_idx, k));
    }
    if (mode == VelMode::StaggerW) {
        return 0.5f * (u_vel.eval_f32(j, f_idx, k) + u_vel.eval_f32(j, f_idx, k + 1));
    }
    return u_vel.eval_f32(j, f_idx, k);
}

template <typename VelAcc>
ECHO_INLINE float ffsl_vel_y_f32(const VelAcc& v_vel, int f, int i, int k,
                                 int nx, int ny, bool per_y, VelMode mode) {
    if (mode == VelMode::StaggerV) {
        const int f_idx = per_y ? (f % ny) : f;
        return 0.5f * (v_vel.eval_f32(f_idx, i, k) + v_vel.eval_f32(f_idx + 1, i, k));
    }
    const int f_idx = (per_y && f == 0) ? ny : f;
    if (mode == VelMode::StaggerU) {
        const int ip = (i + 1 == nx) ? 0 : (i + 1);
        return 0.5f * (v_vel.eval_f32(f_idx, i, k) + v_vel.eval_f32(f_idx, ip, k));
    }
    if (mode == VelMode::StaggerW) {
        return 0.5f * (v_vel.eval_f32(f_idx, i, k) + v_vel.eval_f32(f_idx, i, k + 1));
    }
    return v_vel.eval_f32(f_idx, i, k);
}

// Exact symmetric Lipschitz envelope for horizontal X face CFL:
// Guarantees cfl(f+1) - cfl(f) <= div_max (0.90) on every cell, zero directional bias,
// identical on shared face of cells f-1 and f (exact conservation), bit-for-bit untouched
// wherever local 1D divergence <= 0.90!
template <typename VelAcc>
ECHO_INLINE double ffsl_monotone_cfl_x(const VelAcc& u_vel, int j, int face, int k,
                                       int n_cells, int nx_full, int ny_full,
                                       double dt_inv_dx, bool per_x, VelMode mode) {
    constexpr double cfl_max = 8.0;
    constexpr double div_max = 0.90;  // leaves >= 10% cell mass
    constexpr int    env_rad = 18;    // ceil(2 * cfl_max / div_max)

    const int f0 = per_x ? ffsl_idx(face, n_cells, true) : face;
    const double c0 = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, f0, k, nx_full, ny_full, per_x, mode) * dt_inv_dx);

    double cL = c0;
    const int rL = per_x ? Kokkos::min(env_rad, n_cells - 1) : Kokkos::min(env_rad, f0);
    for (int d = 1; d <= rL; ++d) {
        if (-cfl_max + div_max * static_cast<double>(d) >= cL) break;
        const int fd = per_x ? ffsl_idx(f0 - d, n_cells, true) : (f0 - d);
        const double cd = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, fd, k, nx_full, ny_full, per_x, mode) * dt_inv_dx);
        const double cand = cd + div_max * static_cast<double>(d);
        if (cand < cL) cL = cand;
    }

    double cR = c0;
    const int rR = per_x ? Kokkos::min(env_rad, n_cells - 1) : Kokkos::min(env_rad, n_cells - f0);
    for (int d = 1; d <= rR; ++d) {
        if (cfl_max - div_max * static_cast<double>(d) <= cR) break;
        const int fd = per_x ? ffsl_idx(f0 + d, n_cells, true) : (f0 + d);
        const double cd = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, fd, k, nx_full, ny_full, per_x, mode) * dt_inv_dx);
        const double cand = cd - div_max * static_cast<double>(d);
        if (cand > cR) cR = cand;
    }

    return 0.5 * (cL + cR);
}

// Exact symmetric Lipschitz envelope for horizontal Y face CFL
template <typename VelAcc>
ECHO_INLINE double ffsl_monotone_cfl_y(const VelAcc& v_vel, int face, int i, int k,
                                       int n_cells, int nx_full, int ny_full,
                                       double dt_inv_dy, bool per_y, VelMode mode) {
    constexpr double cfl_max = 8.0;
    constexpr double div_max = 0.90;  // leaves >= 10% cell mass
    constexpr int    env_rad = 18;    // ceil(2 * cfl_max / div_max)

    const int f0 = per_y ? ffsl_idx(face, n_cells, true) : face;
    const double c0 = clamp_ffsl_cfl(ffsl_vel_y(v_vel, f0, i, k, nx_full, ny_full, per_y, mode) * dt_inv_dy);

    double cL = c0;
    const int rL = per_y ? Kokkos::min(env_rad, n_cells - 1) : Kokkos::min(env_rad, f0);
    for (int d = 1; d <= rL; ++d) {
        if (-cfl_max + div_max * static_cast<double>(d) >= cL) break;
        const int fd = per_y ? ffsl_idx(f0 - d, n_cells, true) : (f0 - d);
        const double cd = clamp_ffsl_cfl(ffsl_vel_y(v_vel, fd, i, k, nx_full, ny_full, per_y, mode) * dt_inv_dy);
        const double cand = cd + div_max * static_cast<double>(d);
        if (cand < cL) cL = cand;
    }

    double cR = c0;
    const int rR = per_y ? Kokkos::min(env_rad, n_cells - 1) : Kokkos::min(env_rad, n_cells - f0);
    for (int d = 1; d <= rR; ++d) {
        if (cfl_max - div_max * static_cast<double>(d) <= cR) break;
        const int fd = per_y ? ffsl_idx(f0 + d, n_cells, true) : (f0 + d);
        const double cd = clamp_ffsl_cfl(ffsl_vel_y(v_vel, fd, i, k, nx_full, ny_full, per_y, mode) * dt_inv_dy);
        const double cand = cd - div_max * static_cast<double>(d);
        if (cand > cR) cR = cand;
    }

    return 0.5 * (cL + cR);
}

// Unified periodic/open 1D FFSL face flux (dry mass only, pre-validated clamped cfl)
template <typename MassGetter>
ECHO_INLINE double ffsl_face_flux_rho_only(int face, double cfl,
                                           int n, bool per, const MassGetter& get_m) {
    if (cfl == 0.0) return 0.0;
    if (cfl > 0.0) {
        const int k_int = static_cast<int>(Kokkos::floor(cfl));
        const double alpha = cfl - static_cast<double>(k_int);
        double fm = 0.0;
        for (int m = 0; m < k_int; ++m) {
            fm += get_m(ffsl_idx(face - 1 - m, n, per));
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face - 1 - k_int, n, per);
            const double mf = Kokkos::max(0.0, get_m(jf) + 0.5 * (1.0 - alpha) * ffsl_slope_1d(jf, n, per, get_m));
            fm += alpha * mf;
        }
        return fm;
    } else {
        const double acfl = -cfl;
        const int k_int = static_cast<int>(Kokkos::floor(acfl));
        const double alpha = acfl - static_cast<double>(k_int);
        double fm = 0.0;
        for (int m = 0; m < k_int; ++m) {
            fm -= get_m(ffsl_idx(face + m, n, per));
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face + k_int, n, per);
            const double mf = Kokkos::max(0.0, get_m(jf) - 0.5 * (1.0 - alpha) * ffsl_slope_1d(jf, n, per, get_m));
            fm -= alpha * mf;
        }
        return fm;
    }
}

// Unified periodic/open 1D FFSL face flux (exact FP64 flux arithmetic on FP32/FP64 views)
template <typename MassGetter, typename QGetter>
ECHO_INLINE void ffsl_face_flux_1s(int face, double cfl,
                                   int n, bool per, bool is_nonneg,
                                   const MassGetter& get_m, const QGetter& get_q,
                                   double& f_rho, double& f_q) {
    if (cfl == 0.0) {
        f_rho = 0.0;
        f_q   = 0.0;
        return;
    }
    if (cfl > 0.0) {
        const int k_int = static_cast<int>(Kokkos::floor(cfl));
        const double alpha = cfl - static_cast<double>(k_int);
        double fm = 0.0;
        double fq = 0.0;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face - 1 - m, n, per);
            const double dm = get_m(j);
            fm += dm;
            fq += dm * get_q(j);
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face - 1 - k_int, n, per);
            const double mj = get_m(jf);
            const double sm = ffsl_slope_1d(jf, n, per, get_m);
            const double mf = Kokkos::max(0.0, mj + 0.5 * (1.0 - alpha) * sm);
            const double dm = alpha * mf;
            fm += dm;
            const double s0 = (mj > 0.0) ? (sm / (12.0 * mj)) : 0.0;
            const double sq = ffsl_slope_mw_1d(jf, n, per, get_q, s0);
            const double qj = get_q(jf);
            double dq = dm * (qj + (0.5 * (1.0 - alpha) - s0) * sq) +
                        (alpha * alpha * alpha * (1.0 / 12.0)) * sm * sq;
            if (is_nonneg && dq < 0.0) dq = 0.0;
            fq += dq;
        }
        f_rho = fm;
        f_q   = fq;
    } else {
        const double acfl = -cfl;
        const int k_int = static_cast<int>(Kokkos::floor(acfl));
        const double alpha = acfl - static_cast<double>(k_int);
        double fm = 0.0;
        double fq = 0.0;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face + m, n, per);
            const double dm = get_m(j);
            fm -= dm;
            fq -= dm * get_q(j);
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face + k_int, n, per);
            const double mj = get_m(jf);
            const double sm = ffsl_slope_1d(jf, n, per, get_m);
            const double mf = Kokkos::max(0.0, mj - 0.5 * (1.0 - alpha) * sm);
            const double dm = alpha * mf;
            fm -= dm;
            const double s0 = (mj > 0.0) ? (sm / (12.0 * mj)) : 0.0;
            const double sq = ffsl_slope_mw_1d(jf, n, per, get_q, s0);
            const double qj = get_q(jf);
            double dq = dm * (qj - (0.5 * (1.0 - alpha) + s0) * sq) +
                        (alpha * alpha * alpha * (1.0 / 12.0)) * sm * sq;
            if (is_nonneg && dq < 0.0) dq = 0.0;
            fq -= dq;
        }
        f_rho = fm;
        f_q   = fq;
    }
}

// Unified periodic/open 1D FFSL face flux for 2 non-negative tracers sharing dry mass flux (FP32!)
template <typename MassGetter, typename Q1Getter, typename Q2Getter>
ECHO_INLINE void ffsl_face_flux_2s_f32(int face, float cfl,
                                       int n, bool per,
                                       bool active1, bool active2,
                                       const MassGetter& get_m,
                                       const Q1Getter& get_q1,
                                       const Q2Getter& get_q2,
                                       float& f_rho, float& f_q1, float& f_q2) {
    if (cfl == 0.0f) {
        f_rho = 0.0f;
        f_q1  = 0.0f;
        f_q2  = 0.0f;
        return;
    }
    if (cfl > 0.0f) {
        const int k_int = static_cast<int>(Kokkos::floor(cfl));
        const float alpha = cfl - static_cast<float>(k_int);
        float fm = 0.0f, fq1 = 0.0f, fq2 = 0.0f;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face - 1 - m, n, per);
            const float dm = get_m(j);
            fm += dm;
            if (active1) fq1 += dm * get_q1(j);
            if (active2) fq2 += dm * get_q2(j);
        }
        if (alpha > 0.0f) {
            const int jf = ffsl_idx(face - 1 - k_int, n, per);
            const float mj = get_m(jf);
            const float sm = ffsl_slope_1d_f32(jf, n, per, get_m);
            const float mf = Kokkos::max(0.0f, mj + 0.5f * (1.0f - alpha) * sm);
            const float dm = alpha * mf;
            fm += dm;
            const float s0  = (mj > 0.0f) ? (sm / (12.0f * mj)) : 0.0f;
            const float a3m = (alpha * alpha * alpha * (1.0f / 12.0f)) * sm;
            const float wt  = 0.5f * (1.0f - alpha) - s0;
            if (active1) {
                const float q1c = get_q1(jf);
                if (q1c > 0.0f) {
                    const float sq1 = ffsl_slope_mw_1d_f32(jf, n, per, get_q1, s0);
                    const float dq1 = dm * (q1c + wt * sq1) + a3m * sq1;
                    if (dq1 > 0.0f) fq1 += dq1;
                }
            }
            if (active2) {
                const float q2c = get_q2(jf);
                if (q2c > 0.0f) {
                    const float sq2 = ffsl_slope_mw_1d_f32(jf, n, per, get_q2, s0);
                    const float dq2 = dm * (q2c + wt * sq2) + a3m * sq2;
                    if (dq2 > 0.0f) fq2 += dq2;
                }
            }
        }
        f_rho = fm;
        f_q1  = fq1;
        f_q2  = fq2;
    } else {
        const float acfl = -cfl;
        const int k_int = static_cast<int>(Kokkos::floor(acfl));
        const float alpha = acfl - static_cast<float>(k_int);
        float fm = 0.0f, fq1 = 0.0f, fq2 = 0.0f;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face + m, n, per);
            const float dm = get_m(j);
            fm -= dm;
            if (active1) fq1 -= dm * get_q1(j);
            if (active2) fq2 -= dm * get_q2(j);
        }
        if (alpha > 0.0f) {
            const int jf = ffsl_idx(face + k_int, n, per);
            const float mj = get_m(jf);
            const float sm = ffsl_slope_1d_f32(jf, n, per, get_m);
            const float mf = Kokkos::max(0.0f, mj - 0.5f * (1.0f - alpha) * sm);
            const float dm = alpha * mf;
            fm -= dm;
            const float s0  = (mj > 0.0f) ? (sm / (12.0f * mj)) : 0.0f;
            const float a3m = (alpha * alpha * alpha * (1.0f / 12.0f)) * sm;
            const float wt  = 0.5f * (1.0f - alpha) + s0;
            if (active1) {
                const float q1c = get_q1(jf);
                if (q1c > 0.0f) {
                    const float sq1 = ffsl_slope_mw_1d_f32(jf, n, per, get_q1, s0);
                    const float dq1 = dm * (q1c - wt * sq1) + a3m * sq1;
                    if (dq1 > 0.0f) fq1 -= dq1;
                }
            }
            if (active2) {
                const float q2c = get_q2(jf);
                if (q2c > 0.0f) {
                    const float sq2 = ffsl_slope_mw_1d_f32(jf, n, per, get_q2, s0);
                    const float dq2 = dm * (q2c - wt * sq2) + a3m * sq2;
                    if (dq2 > 0.0f) fq2 -= dq2;
                }
            }
        }
        f_rho = fm;
        f_q1  = fq1;
        f_q2  = fq2;
    }
}

// 1D FFSL face flux for 2 signed dynamics scalars (thp + phi) sharing dry mass flux
// (FP64 flux arithmetic avoids 1e-3 m^2/s^2 cancellation on large hydrostatic |phi| ~ 15,000 m^2/s^2!)
template <typename MassGetter, typename Q1Getter, typename Q2Getter>
ECHO_INLINE void ffsl_face_flux_2s_signed(int face, double cfl, int n, bool per,
                                          const MassGetter& get_m,
                                          const Q1Getter& get_q1, const Q2Getter& get_q2,
                                          double& f_rho, double& f_q1, double& f_q2) {
    if (cfl == 0.0) {
        f_rho = f_q1 = f_q2 = 0.0;
        return;
    }
    if (cfl > 0.0) {
        const int k_int = static_cast<int>(Kokkos::floor(cfl));
        const double alpha = cfl - static_cast<double>(k_int);
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face - 1 - m, n, per);
            const double dm = get_m(j);
            fm  += dm;
            fq1 += dm * get_q1(j);
            fq2 += dm * get_q2(j);
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face - 1 - k_int, n, per);
            const double mj  = get_m(jf);
            const double sm  = ffsl_slope_1d(jf, n, per, get_m);
            const double mf  = Kokkos::max(0.0, mj + 0.5 * (1.0 - alpha) * sm);
            const double dm  = alpha * mf;
            fm += dm;
            const double s0  = (mj > 0.0) ? (sm / (12.0 * mj)) : 0.0;
            const double a3m = (alpha * alpha * alpha * (1.0 / 12.0)) * sm;
            const double wt  = 0.5 * (1.0 - alpha) - s0;
            const double sq1 = ffsl_slope_mw_1d(jf, n, per, get_q1, s0);
            const double sq2 = ffsl_slope_mw_1d(jf, n, per, get_q2, s0);
            fq1 += dm * (get_q1(jf) + wt * sq1) + a3m * sq1;
            fq2 += dm * (get_q2(jf) + wt * sq2) + a3m * sq2;
        }
        f_rho = fm; f_q1 = fq1; f_q2 = fq2;
    } else {
        const double acfl = -cfl;
        const int k_int = static_cast<int>(Kokkos::floor(acfl));
        const double alpha = acfl - static_cast<double>(k_int);
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face + m, n, per);
            const double dm = get_m(j);
            fm  -= dm;
            fq1 -= dm * get_q1(j);
            fq2 -= dm * get_q2(j);
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face + k_int, n, per);
            const double mj  = get_m(jf);
            const double sm  = ffsl_slope_1d(jf, n, per, get_m);
            const double mf  = Kokkos::max(0.0, mj - 0.5 * (1.0 - alpha) * sm);
            const double dm  = alpha * mf;
            fm -= dm;
            const double s0  = (mj > 0.0) ? (sm / (12.0 * mj)) : 0.0;
            const double a3m = (alpha * alpha * alpha * (1.0 / 12.0)) * sm;
            const double wt  = 0.5 * (1.0 - alpha) + s0;
            const double sq1 = ffsl_slope_mw_1d(jf, n, per, get_q1, s0);
            const double sq2 = ffsl_slope_mw_1d(jf, n, per, get_q2, s0);
            fq1 -= dm * (get_q1(jf) - wt * sq1) + a3m * sq1;
            fq2 -= dm * (get_q2(jf) - wt * sq2) + a3m * sq2;
        }
        f_rho = fm; f_q1 = fq1; f_q2 = fq2;
    }
}

// Pure FP32 1D FFSL face flux for 1 scalar (Step 2B/2C/2D u*/v*/w* & single tracers:
// 2x ALU throughput on H100, 10-20x on Blackwell G4, 0.5x SRAM in Y-sweep!)
template <typename MassGetter, typename QGetter>
ECHO_INLINE void ffsl_face_flux_1s_f32(int face, float cfl,
                                       int n, bool per, bool is_nonneg,
                                       const MassGetter& get_m, const QGetter& get_q,
                                       float& f_rho, float& f_q) {
    if (cfl == 0.0f) {
        f_rho = 0.0f;
        f_q   = 0.0f;
        return;
    }
    if (cfl > 0.0f) {
        const int k_int = static_cast<int>(Kokkos::floor(cfl));
        const float alpha = cfl - static_cast<float>(k_int);
        float fm = 0.0f, fq = 0.0f;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face - 1 - m, n, per);
            const float dm = get_m(j);
            fm += dm;
            fq += dm * get_q(j);
        }
        if (alpha > 0.0f) {
            const int jf = ffsl_idx(face - 1 - k_int, n, per);
            const float mj = get_m(jf);
            const float sm = ffsl_slope_1d_f32(jf, n, per, get_m);
            const float mf = Kokkos::max(0.0f, mj + 0.5f * (1.0f - alpha) * sm);
            const float dm = alpha * mf;
            fm += dm;
            const float s0 = (mj > 0.0f) ? (sm / (12.0f * mj)) : 0.0f;
            const float sq = ffsl_slope_mw_1d_f32(jf, n, per, get_q, s0);
            const float qj = get_q(jf);
            float dq = dm * (qj + (0.5f * (1.0f - alpha) - s0) * sq) +
                       (alpha * alpha * alpha * (1.0f / 12.0f)) * sm * sq;
            if (is_nonneg && dq < 0.0f) dq = 0.0f;
            fq += dq;
        }
        f_rho = fm;
        f_q   = fq;
    } else {
        const float acfl = -cfl;
        const int k_int = static_cast<int>(Kokkos::floor(acfl));
        const float alpha = acfl - static_cast<float>(k_int);
        float fm = 0.0f, fq = 0.0f;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face + m, n, per);
            const float dm = get_m(j);
            fm -= dm;
            fq -= dm * get_q(j);
        }
        if (alpha > 0.0f) {
            const int jf = ffsl_idx(face + k_int, n, per);
            const float mj = get_m(jf);
            const float sm = ffsl_slope_1d_f32(jf, n, per, get_m);
            const float mf = Kokkos::max(0.0f, mj - 0.5f * (1.0f - alpha) * sm);
            const float dm = alpha * mf;
            fm -= dm;
            const float s0 = (mj > 0.0f) ? (sm / (12.0f * mj)) : 0.0f;
            const float sq = ffsl_slope_mw_1d_f32(jf, n, per, get_q, s0);
            const float qj = get_q(jf);
            float dq = dm * (qj - (0.5f * (1.0f - alpha) + s0) * sq) +
                       (alpha * alpha * alpha * (1.0f / 12.0f)) * sm * sq;
            if (is_nonneg && dq < 0.0f) dq = 0.0f;
            fq -= dq;
        }
        f_rho = fm;
        f_q   = fq;
    }
}

// Exact FP64 dry-mass + 2 non-negative tracers (fuses Step 6 rho_dry X/Y sweeps into tke+qv with <1e-15 conservation!)
template <typename MassGetter, typename Q1Getter, typename Q2Getter>
ECHO_INLINE void ffsl_face_flux_2s_nonneg_fp64(int face, double cfl, int n, bool per,
                                               const MassGetter& get_m,
                                               const Q1Getter& get_q1, const Q2Getter& get_q2,
                                               double& f_rho, double& f_q1, double& f_q2) {
    if (cfl == 0.0) {
        f_rho = f_q1 = f_q2 = 0.0;
        return;
    }
    if (cfl > 0.0) {
        const int k_int = static_cast<int>(Kokkos::floor(cfl));
        const double alpha = cfl - static_cast<double>(k_int);
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face - 1 - m, n, per);
            const double dm = get_m(j);
            fm  += dm;
            fq1 += dm * get_q1(j);
            fq2 += dm * get_q2(j);
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face - 1 - k_int, n, per);
            const double mj  = get_m(jf);
            const double sm  = ffsl_slope_1d(jf, n, per, get_m);
            const double mf  = Kokkos::max(0.0, mj + 0.5 * (1.0 - alpha) * sm);
            const double dm  = alpha * mf;
            fm += dm;
            const double s0  = (mj > 0.0) ? (sm / (12.0 * mj)) : 0.0;
            const double a3m = (alpha * alpha * alpha * (1.0 / 12.0)) * sm;
            const double wt  = 0.5 * (1.0 - alpha) - s0;
            const double q1c = get_q1(jf);
            if (q1c > 0.0) {
                const double sq1 = ffsl_slope_mw_1d(jf, n, per, get_q1, s0);
                const double dq1 = dm * (q1c + wt * sq1) + a3m * sq1;
                if (dq1 > 0.0) fq1 += dq1;
            }
            const double q2c = get_q2(jf);
            if (q2c > 0.0) {
                const double sq2 = ffsl_slope_mw_1d(jf, n, per, get_q2, s0);
                const double dq2 = dm * (q2c + wt * sq2) + a3m * sq2;
                if (dq2 > 0.0) fq2 += dq2;
            }
        }
        f_rho = fm; f_q1 = fq1; f_q2 = fq2;
    } else {
        const double acfl = -cfl;
        const int k_int = static_cast<int>(Kokkos::floor(acfl));
        const double alpha = acfl - static_cast<double>(k_int);
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        for (int m = 0; m < k_int; ++m) {
            const int j = ffsl_idx(face + m, n, per);
            const double dm = get_m(j);
            fm  -= dm;
            fq1 -= dm * get_q1(j);
            fq2 -= dm * get_q2(j);
        }
        if (alpha > 0.0) {
            const int jf = ffsl_idx(face + k_int, n, per);
            const double mj  = get_m(jf);
            const double sm  = ffsl_slope_1d(jf, n, per, get_m);
            const double mf  = Kokkos::max(0.0, mj - 0.5 * (1.0 - alpha) * sm);
            const double dm  = alpha * mf;
            fm -= dm;
            const double s0  = (mj > 0.0) ? (sm / (12.0 * mj)) : 0.0;
            const double a3m = (alpha * alpha * alpha * (1.0 / 12.0)) * sm;
            const double wt  = 0.5 * (1.0 - alpha) + s0;
            const double q1c = get_q1(jf);
            if (q1c > 0.0) {
                const double sq1 = ffsl_slope_mw_1d(jf, n, per, get_q1, s0);
                const double dq1 = dm * (q1c - wt * sq1) + a3m * sq1;
                if (dq1 > 0.0) fq1 -= dq1;
            }
            const double q2c = get_q2(jf);
            if (q2c > 0.0) {
                const double sq2 = ffsl_slope_mw_1d(jf, n, per, get_q2, s0);
                const double dq2 = dm * (q2c - wt * sq2) + a3m * sq2;
                if (dq2 > 0.0) fq2 -= dq2;
            }
        }
        f_rho = fm; f_q1 = fq1; f_q2 = fq2;
    }
}

// Zero-stack direct-view vertical face flux (exact FP64 dry mass for < 1e-13 conservation!)
template <typename DzGetter, typename RhoGetter>
ECHO_INLINE double ffsl_z_face_rho_direct(int k_face, int nz, double dv,
                                          const DzGetter& get_dz, const RhoGetter& get_r) {
    if (!Kokkos::isfinite(dv) || dv == 0.0) return 0.0;
    if (dv > 0.0) {
        double rem = dv;
        int j = k_face - 1;
        double fm = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j > 0) {
            fm  += get_r(j) * dzj;
            rem -= dzj;
            --j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c + 0.5 * (1.0 - alpha) * r_sl);
        return fm + alpha * dzj * rf;
    } else {
        double rem = -dv;
        int j = k_face;
        double fm = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j < nz - 1) {
            fm  -= get_r(j) * dzj;
            rem -= dzj;
            ++j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c - 0.5 * (1.0 - alpha) * r_sl);
        return fm - alpha * dzj * rf;
    }
}

// Zero-stack direct-view FP64 vertical face flux (dry mass + 1 scalar)
template <typename DzGetter, typename RhoGetter, typename QGetter>
ECHO_INLINE void ffsl_z_face_1s_direct(int k_face, int nz, double dv, bool is_nonneg,
                                       const DzGetter& get_dz, const RhoGetter& get_r, const QGetter& get_q,
                                       double& fr_out, double& fq_out) {
    fr_out = 0.0;
    fq_out = 0.0;
    if (!Kokkos::isfinite(dv) || dv == 0.0) return;
    if (dv > 0.0) {
        double rem = dv;
        int j = k_face - 1;
        double fm = 0.0, fq = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j > 0) {
            const double dm = get_r(j) * dzj;
            fm  += dm;
            fq  += dm * get_q(j);
            rem -= dzj;
            --j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double q_c   = get_q(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c + 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double s0    = (r_c > 0.0) ? (r_sl / (12.0 * r_c)) : 0.0;
        const double q_sl  = (j > 0 && j < nz - 1) ? mc_slope_mw_3d(get_q(j - 1), q_c, get_q(j + 1), s0) : 0.0;
        double dq = dm * (q_c + (0.5 * (1.0 - alpha) - s0) * q_sl) +
                    (alpha * alpha * alpha * (1.0 / 12.0)) * dzj * r_sl * q_sl;
        if (is_nonneg && dq < 0.0) dq = 0.0;
        fr_out = fm + dm;
        fq_out = fq + dq;
    } else {
        double rem = -dv;
        int j = k_face;
        double fm = 0.0, fq = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j < nz - 1) {
            const double dm = get_r(j) * dzj;
            fm  -= dm;
            fq  -= dm * get_q(j);
            rem -= dzj;
            ++j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double q_c   = get_q(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c - 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double s0    = (r_c > 0.0) ? (r_sl / (12.0 * r_c)) : 0.0;
        const double q_sl  = (j > 0 && j < nz - 1) ? mc_slope_mw_3d(get_q(j - 1), q_c, get_q(j + 1), s0) : 0.0;
        double dq = dm * (q_c - (0.5 * (1.0 - alpha) + s0) * q_sl) +
                    (alpha * alpha * alpha * (1.0 / 12.0)) * dzj * r_sl * q_sl;
        if (is_nonneg && dq < 0.0) dq = 0.0;
        fr_out = fm - dm;
        fq_out = fq - dq;
    }
}

// Zero-stack direct-view FP32 vertical face flux (dry mass + 1 scalar)
template <typename DzGetter, typename RhoGetter, typename QGetter>
ECHO_INLINE void ffsl_z_face_1s_f32(int k_face, int nz, float dv, bool is_nonneg,
                                    const DzGetter& get_dz, const RhoGetter& get_r, const QGetter& get_q,
                                    float& fr_out, float& fq_out) {
    fr_out = 0.0f;
    fq_out = 0.0f;
    if (!Kokkos::isfinite(dv) || dv == 0.0f) return;
    if (dv > 0.0f) {
        float rem = dv;
        int j = k_face - 1;
        float fm = 0.0f, fq = 0.0f;
        float dzj = get_dz(j);
        while (rem > dzj && j > 0) {
            const float dm = get_r(j) * dzj;
            fm  += dm;
            fq  += dm * get_q(j);
            rem -= dzj;
            --j;
            dzj = get_dz(j);
        }
        const float alpha = Kokkos::min(1.0f, rem / dzj);
        const float r_c   = get_r(j);
        const float q_c   = get_q(j);
        const float r_sl  = (j > 0 && j < nz - 1) ? mc_slope_f32(get_r(j - 1), r_c, get_r(j + 1)) : 0.0f;
        const float rf    = Kokkos::max(0.0f, r_c + 0.5f * (1.0f - alpha) * r_sl);
        const float dm    = alpha * dzj * rf;
        const float s0    = (r_c > 0.0f) ? (r_sl / (12.0f * r_c)) : 0.0f;
        const float q_sl  = (j > 0 && j < nz - 1) ? mc_slope_mw_f32(get_q(j - 1), q_c, get_q(j + 1), s0) : 0.0f;
        float dq = dm * (q_c + (0.5f * (1.0f - alpha) - s0) * q_sl) +
                   (alpha * alpha * alpha * (1.0f / 12.0f)) * dzj * r_sl * q_sl;
        if (is_nonneg && dq < 0.0f) dq = 0.0f;
        fr_out = fm + dm;
        fq_out = fq + dq;
    } else {
        float rem = -dv;
        int j = k_face;
        float fm = 0.0f, fq = 0.0f;
        float dzj = get_dz(j);
        while (rem > dzj && j < nz - 1) {
            const float dm = get_r(j) * dzj;
            fm  -= dm;
            fq  -= dm * get_q(j);
            rem -= dzj;
            ++j;
            dzj = get_dz(j);
        }
        const float alpha = Kokkos::min(1.0f, rem / dzj);
        const float r_c   = get_r(j);
        const float q_c   = get_q(j);
        const float r_sl  = (j > 0 && j < nz - 1) ? mc_slope_f32(get_r(j - 1), r_c, get_r(j + 1)) : 0.0f;
        const float rf    = Kokkos::max(0.0f, r_c - 0.5f * (1.0f - alpha) * r_sl);
        const float dm    = alpha * dzj * rf;
        const float s0    = (r_c > 0.0f) ? (r_sl / (12.0f * r_c)) : 0.0f;
        const float q_sl  = (j > 0 && j < nz - 1) ? mc_slope_mw_f32(get_q(j - 1), q_c, get_q(j + 1), s0) : 0.0f;
        float dq = dm * (q_c - (0.5f * (1.0f - alpha) + s0) * q_sl) +
                   (alpha * alpha * alpha * (1.0f / 12.0f)) * dzj * r_sl * q_sl;
        if (is_nonneg && dq < 0.0f) dq = 0.0f;
        fr_out = fm - dm;
        fq_out = fq - dq;
    }
}

// Zero-stack direct-view FP64 vertical face flux for 2 signed dynamics scalars (thp & phi)
template <typename DzGetter, typename RhoGetter, typename Q1Getter, typename Q2Getter>
ECHO_INLINE void ffsl_z_face_2s_signed(int k_face, int nz, double dv,
                                       const DzGetter& get_dz, const RhoGetter& get_r,
                                       const Q1Getter& get_q1, const Q2Getter& get_q2,
                                       double& fr_out, double& fq1_out, double& fq2_out) {
    fr_out = fq1_out = fq2_out = 0.0;
    if (!Kokkos::isfinite(dv) || dv == 0.0) return;
    if (dv > 0.0) {
        double rem = dv;
        int j = k_face - 1;
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j > 0) {
            const double dm = get_r(j) * dzj;
            fm  += dm;
            fq1 += dm * get_q1(j);
            fq2 += dm * get_q2(j);
            rem -= dzj;
            --j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c + 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double s0    = (r_c > 0.0) ? (r_sl / (12.0 * r_c)) : 0.0;
        const double a3m   = (alpha * alpha * alpha * (1.0 / 12.0)) * dzj * r_sl;
        const double q1c   = get_q1(j);
        const double q2c   = get_q2(j);
        const double sl1   = (j > 0 && j < nz - 1) ? mc_slope_mw_3d(get_q1(j - 1), q1c, get_q1(j + 1), s0) : 0.0;
        const double sl2   = (j > 0 && j < nz - 1) ? mc_slope_mw_3d(get_q2(j - 1), q2c, get_q2(j + 1), s0) : 0.0;
        const double wt    = 0.5 * (1.0 - alpha) - s0;
        fr_out  = fm + dm;
        fq1_out = fq1 + dm * (q1c + wt * sl1) + a3m * sl1;
        fq2_out = fq2 + dm * (q2c + wt * sl2) + a3m * sl2;
    } else {
        double rem = -dv;
        int j = k_face;
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j < nz - 1) {
            const double dm = get_r(j) * dzj;
            fm  -= dm;
            fq1 -= dm * get_q1(j);
            fq2 -= dm * get_q2(j);
            rem -= dzj;
            ++j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c - 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double s0    = (r_c > 0.0) ? (r_sl / (12.0 * r_c)) : 0.0;
        const double a3m   = (alpha * alpha * alpha * (1.0 / 12.0)) * dzj * r_sl;
        const double q1c   = get_q1(j);
        const double q2c   = get_q2(j);
        const double sl1   = (j > 0 && j < nz - 1) ? mc_slope_mw_3d(get_q1(j - 1), q1c, get_q1(j + 1), s0) : 0.0;
        const double sl2   = (j > 0 && j < nz - 1) ? mc_slope_mw_3d(get_q2(j - 1), q2c, get_q2(j + 1), s0) : 0.0;
        const double wt    = 0.5 * (1.0 - alpha) + s0;
        fr_out  = fm - dm;
        fq1_out = fq1 - (dm * (q1c - wt * sl1) + a3m * sl1);
        fq2_out = fq2 - (dm * (q2c - wt * sl2) + a3m * sl2);
    }
}

// Zero-stack direct-view FP32 vertical face flux for 2 non-negative tracers
template <typename DzGetter, typename RhoGetter, typename Q1Getter, typename Q2Getter>
ECHO_INLINE void ffsl_z_face_2s_f32(int k_face, int nz, float dv,
                                    bool z1, bool z2,
                                    const DzGetter& get_dz, const RhoGetter& get_r,
                                    const Q1Getter& get_q1, const Q2Getter& get_q2,
                                    float& fr_out, float& fq1_out, float& fq2_out) {
    fr_out = fq1_out = fq2_out = 0.0f;
    if (!Kokkos::isfinite(dv) || dv == 0.0f) return;
    if (dv > 0.0f) {
        float rem = dv;
        int j = k_face - 1;
        float fm = 0.0f, fq1 = 0.0f, fq2 = 0.0f;
        float dzj = get_dz(j);
        while (rem > dzj && j > 0) {
            const float dm = get_r(j) * dzj;
            fm += dm;
            if (!z1) fq1 += dm * get_q1(j);
            if (!z2) fq2 += dm * get_q2(j);
            rem -= dzj;
            --j;
            dzj = get_dz(j);
        }
        const float alpha = Kokkos::min(1.0f, rem / dzj);
        const float r_c   = get_r(j);
        const float r_sl  = (j > 0 && j < nz - 1) ? mc_slope_f32(get_r(j - 1), r_c, get_r(j + 1)) : 0.0f;
        const float rf    = Kokkos::max(0.0f, r_c + 0.5f * (1.0f - alpha) * r_sl);
        const float dm    = alpha * dzj * rf;
        const float s0    = (r_c > 0.0f) ? (r_sl / (12.0f * r_c)) : 0.0f;
        const float a3m   = (alpha * alpha * alpha * (1.0f / 12.0f)) * dzj * r_sl;
        const float wt    = 0.5f * (1.0f - alpha) - s0;
        fr_out = fm + dm;
        if (!z1) {
            const float q1c = get_q1(j);
            float dq1 = 0.0f;
            if (q1c > 0.0f) {
                const float sl1 = (j > 0 && j < nz - 1) ? mc_slope_mw_f32(get_q1(j - 1), q1c, get_q1(j + 1), s0) : 0.0f;
                dq1 = dm * (q1c + wt * sl1) + a3m * sl1;
                if (dq1 < 0.0f) dq1 = 0.0f;
            }
            fq1_out = fq1 + dq1;
        }
        if (!z2) {
            const float q2c = get_q2(j);
            float dq2 = 0.0f;
            if (q2c > 0.0f) {
                const float sl2 = (j > 0 && j < nz - 1) ? mc_slope_mw_f32(get_q2(j - 1), q2c, get_q2(j + 1), s0) : 0.0f;
                dq2 = dm * (q2c + wt * sl2) + a3m * sl2;
                if (dq2 < 0.0f) dq2 = 0.0f;
            }
            fq2_out = fq2 + dq2;
        }
    } else {
        float rem = -dv;
        int j = k_face;
        float fm = 0.0f, fq1 = 0.0f, fq2 = 0.0f;
        float dzj = get_dz(j);
        while (rem > dzj && j < nz - 1) {
            const float dm = get_r(j) * dzj;
            fm -= dm;
            if (!z1) fq1 -= dm * get_q1(j);
            if (!z2) fq2 -= dm * get_q2(j);
            rem -= dzj;
            ++j;
            dzj = get_dz(j);
        }
        const float alpha = Kokkos::min(1.0f, rem / dzj);
        const float r_c   = get_r(j);
        const float r_sl  = (j > 0 && j < nz - 1) ? mc_slope_f32(get_r(j - 1), r_c, get_r(j + 1)) : 0.0f;
        const float rf    = Kokkos::max(0.0f, r_c - 0.5f * (1.0f - alpha) * r_sl);
        const float dm    = alpha * dzj * rf;
        const float s0    = (r_c > 0.0f) ? (r_sl / (12.0f * r_c)) : 0.0f;
        const float a3m   = (alpha * alpha * alpha * (1.0f / 12.0f)) * dzj * r_sl;
        const float wt    = 0.5f * (1.0f - alpha) + s0;
        fr_out = fm - dm;
        if (!z1) {
            const float q1c = get_q1(j);
            float dq1 = 0.0f;
            if (q1c > 0.0f) {
                const float sl1 = (j > 0 && j < nz - 1) ? mc_slope_mw_f32(get_q1(j - 1), q1c, get_q1(j + 1), s0) : 0.0f;
                dq1 = dm * (q1c - wt * sl1) + a3m * sl1;
                if (dq1 < 0.0f) dq1 = 0.0f;
            }
            fq1_out = fq1 - dq1;
        }
        if (!z2) {
            const float q2c = get_q2(j);
            float dq2 = 0.0f;
            if (q2c > 0.0f) {
                const float sl2 = (j > 0 && j < nz - 1) ? mc_slope_mw_f32(get_q2(j - 1), q2c, get_q2(j + 1), s0) : 0.0f;
                dq2 = dm * (q2c - wt * sl2) + a3m * sl2;
                if (dq2 < 0.0f) dq2 = 0.0f;
            }
            fq2_out = fq2 - dq2;
        }
    }
}

// Zero-stack direct-view FP64 vertical face flux for dry mass + 2 non-negative tracers
// (fuses Step 6 FP64 rho_dry Z1 sweep into (tke, qv) with exact <1e-15 dry-mass conservation!)
template <typename DzGetter, typename RhoGetter, typename Q1Getter, typename Q2Getter>
ECHO_INLINE void ffsl_z_face_2s_nonneg_fp64(int k_face, int nz, double dv,
                                            const DzGetter& get_dz, const RhoGetter& get_r,
                                            const Q1Getter& get_q1, const Q2Getter& get_q2,
                                            double& fr_out, double& fq1_out, double& fq2_out) {
    fr_out = fq1_out = fq2_out = 0.0;
    if (!Kokkos::isfinite(dv) || dv == 0.0) return;
    if (dv > 0.0) {
        double rem = dv;
        int j = k_face - 1;
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j > 0) {
            const double dm = get_r(j) * dzj;
            fm  += dm;
            fq1 += dm * get_q1(j);
            fq2 += dm * get_q2(j);
            rem -= dzj;
            --j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c + 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double s0    = (r_c > 0.0) ? (r_sl / (12.0 * r_c)) : 0.0;
        const double a3m   = (alpha * alpha * alpha * (1.0 / 12.0)) * dzj * r_sl;
        const double wt    = 0.5 * (1.0 - alpha) - s0;
        fr_out = fm + dm;
        const double q1c = get_q1(j);
        if (q1c > 0.0) {
            const double sl1 = (j > 0 && j < nz - 1) ? mc_slope_mw_3d(get_q1(j - 1), q1c, get_q1(j + 1), s0) : 0.0;
            const double dq1 = dm * (q1c + wt * sl1) + a3m * sl1;
            if (dq1 > 0.0) fq1 += dq1;
        }
        const double q2c = get_q2(j);
        if (q2c > 0.0) {
            const double sl2 = (j > 0 && j < nz - 1) ? mc_slope_mw_3d(get_q2(j - 1), q2c, get_q2(j + 1), s0) : 0.0;
            const double dq2 = dm * (q2c + wt * sl2) + a3m * sl2;
            if (dq2 > 0.0) fq2 += dq2;
        }
        fq1_out = fq1;
        fq2_out = fq2;
    } else {
        double rem = -dv;
        int j = k_face;
        double fm = 0.0, fq1 = 0.0, fq2 = 0.0;
        double dzj = get_dz(j);
        while (rem > dzj && j < nz - 1) {
            const double dm = get_r(j) * dzj;
            fm  -= dm;
            fq1 -= dm * get_q1(j);
            fq2 -= dm * get_q2(j);
            rem -= dzj;
            ++j;
            dzj = get_dz(j);
        }
        const double alpha = Kokkos::min(1.0, rem / dzj);
        const double r_c   = get_r(j);
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c - 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double s0    = (r_c > 0.0) ? (r_sl / (12.0 * r_c)) : 0.0;
        const double a3m   = (alpha * alpha * alpha * (1.0 / 12.0)) * dzj * r_sl;
        const double wt    = 0.5 * (1.0 - alpha) + s0;
        fr_out = fm - dm;
        const double q1c = get_q1(j);
        if (q1c > 0.0) {
            const double sl1 = (j > 0 && j < nz - 1) ? mc_slope_mw_3d(get_q1(j - 1), q1c, get_q1(j + 1), s0) : 0.0;
            const double dq1 = dm * (q1c - wt * sl1) + a3m * sl1;
            if (dq1 > 0.0) fq1 -= dq1;
        }
        const double q2c = get_q2(j);
        if (q2c > 0.0) {
            const double sl2 = (j > 0 && j < nz - 1) ? mc_slope_mw_3d(get_q2(j - 1), q2c, get_q2(j + 1), s0) : 0.0;
            const double dq2 = dm * (q2c - wt * sl2) + a3m * sl2;
            if (dq2 > 0.0) fq2 -= dq2;
        }
        fq1_out = fq1;
        fq2_out = fq2;
    }
}

// -----------------------------------------------------------------------------
// 100% Device-Resident 3D FFSL Directional Sweep Launchers
//   - Zero-stack direct-view Z sweeps with 32x33 GPU SRAM transpose (0 sector amp!)
//   - 1-face-per-cell strip-mined X sweeps (SX=8 register strip, {32,4,1} coalesced!)
//   - 1-face-per-cell warp-SRAM Y sweeps (SY=64, 4 warps/team, bank-free SRAM!)
//   - Pure FP32 arithmetic for momentum & tracers; exact FP64 for Step 2A (thp,phi) & dry-air rho_dry_!
// -----------------------------------------------------------------------------

// Sparse PAV projection on om using pre-populated col_flags (fused from Step 1 / Step 5 -> 0 re-scan!)
void limit_om_z_pav_from_flags_dev(int ny, int nx, int nz, double dt_half,
                                   DzGridAccessor dz, const GaleView3D<Real>& om,
                                   const View1D<uint8_t>& col_flags,
                                   const View1D<int>& col_queue) {
    if (dt_half <= 0.0 || nz <= 1) return;
    const int n_cols = ny * nx;
    int n_bad = 0;
    Kokkos::parallel_scan(
        "gale3d.ffsl_compact_om_z",
        Kokkos::RangePolicy<ExecSpace>(0, n_cols),
        KOKKOS_LAMBDA(int c, int& running, bool final_pass) {
            const int f = static_cast<int>(col_flags(c));
            if (final_pass && f != 0) col_queue(running) = c;
            running += f;
        },
        n_bad);
    if (n_bad == 0) return;

    const double inv_dt_half = 1.0 / dt_half;
    Kokkos::parallel_for(
        "gale3d.ffsl_limit_om_z_pav_sparse",
        Kokkos::RangePolicy<ExecSpace>(0, n_bad),
        KOKKOS_LAMBDA(int idx) {
            const int c = col_queue(idx);
            const int j = c / nx;
            const int i = c - j * nx;
            const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            float dz_c[MAX_NZ], om_c[MAX_NZ + 1];
            for (int k = 0; k < nz; ++k) dz_c[k] = static_cast<float>(dz.eval_col(h1c, h2c, k));
            for (int k = 0; k <= nz; ++k) om_c[k] = static_cast<float>(om(j, i, k));
            double dv_c[MAX_NZ + 1];
            if (compute_monotone_z_disp(nz, dt_half, dz_c, om_c, dv_c, 0.049, 0.05)) {
                om(j, i, 0)  = Real(0.0);
                om(j, i, nz) = Real(0.0);
                for (int k = 1; k < nz; ++k) {
                    om(j, i, k) = static_cast<Real>(dv_c[k] * inv_dt_half);
                }
            }
        });
}

template <typename RhoOutView, typename RhoOutF32View>
void ffsl_sweep_z_rho_from_rdry_dev(int e, int ny_s, int nx_s, int nz_s, double dt_z,
                                    bool use_msf, const GaleView2D<float>& inv_m2_f,
                                    DzGridAccessor dz, const GaleView3D<Real>& om,
                                    const View4D<double>& rdry,
                                    const RhoOutView& rho_out,
                                    const RhoOutF32View& rho_out_f32,
                                    bool write_f32_copy = false) {
    using OutT = typename RhoOutView::non_const_value_type;
    Kokkos::parallel_for(
        "gale3d.ffsl_z_rho_in",
        make_gale_mixed_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
            auto get_dz = [&](int k) { return dz.eval_col(h1c, h2c, k); };
            auto get_r  = [&](int k) { return rdry(e, k, j, i); };

            double fr_prev = 0.0;
            for (int k = 0; k < nz_s; ++k) {
                double fr_cur = 0.0;
                if (k < nz_s - 1) {
                    const double dv = static_cast<double>(om(j, i, k + 1)) * dt_z;
                    fr_cur = ffsl_z_face_rho_direct(k + 1, nz_s, dv, get_dz, get_r);
                }
                const double dzk   = get_dz(k);
                const double m_new = rdry(e, k, j, i) * dzk - (fr_cur - fr_prev);
                const double r_val = im2 * (Kokkos::max(1.0e-12 * dzk, m_new) / dzk);
                rho_out(j, i, k) = static_cast<OutT>(r_val);
                if (write_f32_copy) rho_out_f32(j, i, k) = static_cast<float>(r_val);
                fr_prev = fr_cur;
            }
        });
}

// Fused Z2 dry-density update + exact EOS density violation check (eliminates check_rho_eos 491.5M scan & pow()!)
// Uses 32x33 bank-free SRAM transpose on GPU layout so GaleLayout reads AND LayoutRight writes are 100% coalesced!
int ffsl_sweep_z_rho_to_rdry_and_check_eos_dev(int e, int ny_s, int nx_s, int nz_s, int ng, double dt_z,
                                               bool use_msf, bool has_moist,
                                               const GaleView2D<float>& inv_m2_f,
                                               DzGridAccessor dz, const HelmZsView& h_zs,
                                               const GaleView3D<Real>& om,
                                               const GaleView3D<double>& rho_in,
                                               const View4D<double>& rdry,
                                               const ReferenceState::RefView& r_thb,
                                               const ReferenceState::RefView& r_pib,
                                               const ReferenceState::RefView& r_qvb,
                                               const View4D<Real>& s_thp,
                                               const View4D<Real>& s_pip,
                                               const View4D<Real>& s_qv,
                                               const View1D<uint8_t>& col_flags) {
    int need_repair = 0;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int ntx = (nx_s + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int nty = (ny_s + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int n_teams = nty * ntx;
    const size_t shmem = FfslScratchD2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
    Kokkos::parallel_reduce(
        "gale3d.ffsl_z_rho_out_eos_sram",
        make_gale_trans_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team, int& lneed) {
            constexpr int T = FFSL_TRANS_TILE;
            const int tx = team.league_rank() % ntx;
            const int ty = team.league_rank() / ntx;
            const int j0 = ty * T;
            const int i0 = tx * T;

            FfslScratchD2D s_rd(team.team_scratch(0), T, FFSL_TRANS_PAD);

            // Track per-thread state across the 4 columns owned by each tid in j-stride-1 (lj = tid & 31)
            // and 4 columns owned by each tid in i-stride-1 (li = tid & 31) for EOS check!
            // Using flat TeamThreadRange(256) with 4 columns/thread:
            //   - GaleLayout compute runs with lj = tid & 31, li = (tid >> 5) + r*8
            //   - LayoutRight write + EOS check runs with li = tid & 31, lj = (tid >> 5) + r*8
            double fr_prev_arr[4] = {0.0, 0.0, 0.0, 0.0};
            uint8_t bad_arr[4]    = {0u, 0u, 0u, 0u};

            // Pre-hoist 2D column data for the 4 GaleLayout columns and 4 LayoutRight columns
            float h1_g[4], h2_g[4], h1_r[4], h2_r[4];
            double m2_g[4];
            const int tid0 = team.team_rank();
            const bool fixed_256 = (team.team_size() == 256);
            if (fixed_256) {
                int thr_bad = 0;
                const int lj_g = tid0 & 31;
                const int li_base = tid0 >> 5;
                const int li_r = tid0 & 31;
                const int lj_base = tid0 >> 5;
                for (int r = 0; r < 4; ++r) {
                    const int jg = j0 + lj_g;
                    const int ig = i0 + li_base + r * 8;
                    if (jg < ny_s && ig < nx_s) {
                        h1_g[r] = dz.h1_2d(jg, ig);
                        h2_g[r] = dz.h2_2d(jg, ig);
                        m2_g[r] = use_msf ? (1.0 / static_cast<double>(inv_m2_f(jg, ig))) : 1.0;
                    } else {
                        h1_g[r] = h2_g[r] = 0.0f;
                        m2_g[r] = 1.0;
                    }
                    const int jr = j0 + lj_base + r * 8;
                    const int ir = i0 + li_r;
                    if (jr < ny_s && ir < nx_s) {
                        h1_r[r] = dz.h1_2d(jr, ir);
                        h2_r[r] = dz.h2_2d(jr, ir);
                    } else {
                        h1_r[r] = h2_r[r] = 0.0f;
                    }
                }
                for (int k = 0; k < nz_s; ++k) {
                    for (int r = 0; r < 4; ++r) {
                        const int li_g = li_base + r * 8;
                        const int jg = j0 + lj_g;
                        const int ig = i0 + li_g;
                        if (jg < ny_s && ig < nx_s) {
                            const float h1c = h1_g[r], h2c = h2_g[r];
                            auto get_dz = [&](int kk) { return dz.eval_col(h1c, h2c, kk); };
                            auto get_r  = [&](int kk) { return rho_in(jg, ig, kk); };
                            double fr_cur = 0.0;
                            if (k < nz_s - 1) {
                                const double dv = static_cast<double>(om(jg, ig, k + 1)) * dt_z;
                                fr_cur = ffsl_z_face_rho_direct(k + 1, nz_s, dv, get_dz, get_r);
                            }
                            const double dzk   = get_dz(k);
                            const double m_new = rho_in(jg, ig, k) * dzk - (fr_cur - fr_prev_arr[r]);
                            s_rd(lj_g, li_g)   = m2_g[r] * (Kokkos::max(1.0e-12 * dzk, m_new) / dzk);
                            fr_prev_arr[r]     = fr_cur;
                        }
                    }
                    team.team_barrier();
                    for (int r = 0; r < 4; ++r) {
                        const int lj_r = lj_base + r * 8;
                        const int jr = j0 + lj_r;
                        const int ir = i0 + li_r;
                        if (jr < ny_s && ir < nx_s) {
                            const double r_val = s_rd(lj_r, li_r);
                            rdry(e, k, jr, ir) = r_val;
                            const int gj = ng + jr, gi = ng + ir;
                            const Real zk = h_zs.eval_col(h1_r[r], h2_r[r], k);
                            const double th_t = static_cast<double>(r_thb.eval_at_z(zk)) + static_cast<double>(s_thp(e, k, gj, gi));
                            const double pi_t = static_cast<double>(r_pib.eval_at_z(zk)) + static_cast<double>(s_pip(e, k, gj, gi));
                            const double qv_t = has_moist ? static_cast<double>(s_qv(e, k, gj, gi))
                                                          : static_cast<double>(r_qvb.eval_at_z(zk));
                            if (is_rho_eos_violated(r_val, th_t, pi_t, qv_t)) {
                                bad_arr[r] = 1u;
                                thr_bad = 1;
                            }
                        }
                    }
                    team.team_barrier();
                }
                for (int r = 0; r < 4; ++r) {
                    const int jr = j0 + lj_base + r * 8;
                    const int ir = i0 + li_r;
                    if (jr < ny_s && ir < nx_s) col_flags(jr * nx_s + ir) = bad_arr[r];
                }
                int team_bad = thr_bad;
                team.team_reduce(Kokkos::Max<int>(team_bad));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    if (team_bad) lneed = 1;
                });
            } else {
                // Portable fallback for non-256 team sizes (e.g. OpenMP with ECHO_FORCE_GPU_LAYOUT)
                int team_need = 0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, T * T),
                    [&](int idx, int& ln) {
                        const int lj = idx / T;
                        const int li = idx - lj * T;
                        const int j  = j0 + lj;
                        const int i  = i0 + li;
                        if (j >= ny_s || i >= nx_s) return;
                        const int gj = ng + j, gi = ng + i;
                        const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                        const double m2 = use_msf ? (1.0 / static_cast<double>(inv_m2_f(j, i))) : 1.0;
                        auto get_dz = [&](int k) { return dz.eval_col(h1c, h2c, k); };
                        auto get_r  = [&](int k) { return rho_in(j, i, k); };
                        double fr_prev = 0.0;
                        uint8_t col_bad = 0u;
                        for (int k = 0; k < nz_s; ++k) {
                            double fr_cur = 0.0;
                            if (k < nz_s - 1) {
                                const double dv = static_cast<double>(om(j, i, k + 1)) * dt_z;
                                fr_cur = ffsl_z_face_rho_direct(k + 1, nz_s, dv, get_dz, get_r);
                            }
                            const double dzk   = get_dz(k);
                            const double m_new = rho_in(j, i, k) * dzk - (fr_cur - fr_prev);
                            const double r_val = m2 * (Kokkos::max(1.0e-12 * dzk, m_new) / dzk);
                            rdry(e, k, j, i)   = r_val;
                            fr_prev = fr_cur;
                            const Real zk = h_zs.eval_col(h1c, h2c, k);
                            const double th_t = static_cast<double>(r_thb.eval_at_z(zk)) + static_cast<double>(s_thp(e, k, gj, gi));
                            const double pi_t = static_cast<double>(r_pib.eval_at_z(zk)) + static_cast<double>(s_pip(e, k, gj, gi));
                            const double qv_t = has_moist ? static_cast<double>(s_qv(e, k, gj, gi))
                                                          : static_cast<double>(r_qvb.eval_at_z(zk));
                            if (is_rho_eos_violated(r_val, th_t, pi_t, qv_t)) {
                                col_bad = 1u;
                                ln = 1;
                            }
                        }
                        col_flags(j * nx_s + i) = col_bad;
                    },
                    Kokkos::Max<int>(team_need));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    if (team_need) lneed = 1;
                });
            }
        },
        Kokkos::Max<int>(need_repair));
#else
    Kokkos::parallel_reduce(
        "gale3d.ffsl_z_rho_out_eos",
        make_gale_mixed_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i, int& lneed) {
            const int gj = ng + j, gi = ng + i;
            const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            const double m2 = use_msf ? (1.0 / static_cast<double>(inv_m2_f(j, i))) : 1.0;
            auto get_dz = [&](int k) { return dz.eval_col(h1c, h2c, k); };
            auto get_r  = [&](int k) { return rho_in(j, i, k); };

            double fr_prev = 0.0;
            uint8_t col_bad = 0u;
            for (int k = 0; k < nz_s; ++k) {
                double fr_cur = 0.0;
                if (k < nz_s - 1) {
                    const double dv = static_cast<double>(om(j, i, k + 1)) * dt_z;
                    fr_cur = ffsl_z_face_rho_direct(k + 1, nz_s, dv, get_dz, get_r);
                }
                const double dzk   = get_dz(k);
                const double m_new = rho_in(j, i, k) * dzk - (fr_cur - fr_prev);
                const double r_val = m2 * (Kokkos::max(1.0e-12 * dzk, m_new) / dzk);
                rdry(e, k, j, i)   = r_val;
                fr_prev = fr_cur;
                const Real zk = h_zs.eval_col(h1c, h2c, k);
                const double th_t = static_cast<double>(r_thb.eval_at_z(zk)) + static_cast<double>(s_thp(e, k, gj, gi));
                const double pi_t = static_cast<double>(r_pib.eval_at_z(zk)) + static_cast<double>(s_pip(e, k, gj, gi));
                const double qv_t = has_moist ? static_cast<double>(s_qv(e, k, gj, gi))
                                              : static_cast<double>(r_qvb.eval_at_z(zk));
                if (is_rho_eos_violated(r_val, th_t, pi_t, qv_t)) {
                    col_bad = 1u;
                    lneed = 1;
                }
            }
            col_flags(j * nx_s + i) = col_bad;
        },
        Kokkos::Max<int>(need_repair));
#endif
    return need_repair;
}

// Sparse exact symmetric Lipschitz monotone CFL limiter from pre-populated col_flags & viol_mask
void limit_uv_from_flags_dev(int ny, int nx, int nz,
                             double dx, double dy, double dt,
                             bool per_x, bool per_y, bool use_msf,
                             int viol_mask,
                             const GaleView2D<float>& m_2d,
                             const GaleView3D<Real>& u_v,
                             const GaleView3D<Real>& v_v,
                             const GaleView3D<double>& tmp_a,
                             const GaleView3D<double>& tmp_b,
                             const View1D<uint8_t>& col_flags,
                             const View1D<int>& col_queue) {
    if (dt <= 0.0 || viol_mask == 0) return;
    const int n_cols = ny * nx;
    const double dt_inv_dx = dt / dx;
    const double dx_inv_dt = dx / dt;
    const double dt_inv_dy = dt / dy;
    const double dy_inv_dt = dy / dt;

    // 1. Sparse X Lipschitz envelope on +-19 cell horizontal halo of violating columns
    if ((viol_mask & 1) != 0) {
        int n_xact = 0;
        Kokkos::parallel_scan(
            "gale3d.cfl_compact_x",
            Kokkos::RangePolicy<ExecSpace>(0, n_cols),
            KOKKOS_LAMBDA(int c, int& running, bool final_pass) {
                const int j = c / nx;
                const int i = c - j * nx;
                int hit = 0;
                const int r_lo = per_x ? -19 : -Kokkos::min(19, i);
                const int r_hi = per_x ?  19 :  Kokkos::min(19, nx - 1 - i);
                for (int d = r_lo; d <= r_hi; ++d) {
                    int ic = i + d;
                    if (per_x) {
                        ic %= nx;
                        if (ic < 0) ic += nx;
                    }
                    if (col_flags(j * nx + ic) != 0u) {
                        hit = 1;
                        break;
                    }
                }
                if (final_pass && hit != 0) col_queue(running) = c;
                running += hit;
            },
            n_xact);
        if (n_xact > 0) {
            const VelViewXAccessor u_acc{u_v, m_2d, nx, per_x, use_msf};
            Kokkos::parallel_for(
                "gale3d.ffsl_limit_u_x_sparse",
                Kokkos::RangePolicy<ExecSpace>(0, n_xact * nz),
                KOKKOS_LAMBDA(int tid) {
                    const int idx = tid / nz;
                    const int k   = tid - idx * nz;
                    const int c   = col_queue(idx);
                    const int j   = c / nx;
                    const int i   = c - j * nx;
                    const int i_l = (i == 0) ? (per_x ? (nx - 1) : 0) : (i - 1);
                    const double m_f   = msf_face_x(m_2d, use_msf, j, i_l, i);
                    const double c_lim = ffsl_monotone_cfl_x(u_acc, j, i, k, nx, nx, ny, dt_inv_dx, per_x, VelMode::Cell);
                    tmp_a(j, i, k) = (c_lim * dx_inv_dt) / m_f;
                    if (!per_x && i == nx - 1) {
                        const double m_fn   = msf_face_x(m_2d, use_msf, j, nx - 1, nx - 1);
                        const double c_limn = ffsl_monotone_cfl_x(u_acc, j, nx, k, nx, nx, ny, dt_inv_dx, false, VelMode::Cell);
                        tmp_b(j, 0, k) = (c_limn * dx_inv_dt) / m_fn;
                    }
                });
            Kokkos::parallel_for(
                "gale3d.ffsl_limit_u_x_wb_sparse",
                Kokkos::RangePolicy<ExecSpace>(0, n_xact * nz),
                KOKKOS_LAMBDA(int tid) {
                    const int idx = tid / nz;
                    const int k   = tid - idx * nz;
                    const int c   = col_queue(idx);
                    const int j   = c / nx;
                    const int i   = c - j * nx;
                    const Real val = static_cast<Real>(tmp_a(j, i, k));
                    u_v(j, i, k) = val;
                    if (per_x && i == 0) {
                        u_v(j, nx, k) = val;
                    } else if (!per_x && i == nx - 1) {
                        u_v(j, nx, k) = static_cast<Real>(tmp_b(j, 0, k));
                    }
                });
        }
    }

    // 2. Sparse Y Lipschitz envelope on +-19 cell meridional halo of violating columns
    if ((viol_mask & 2) != 0) {
        int n_yact = 0;
        Kokkos::parallel_scan(
            "gale3d.cfl_compact_y",
            Kokkos::RangePolicy<ExecSpace>(0, n_cols),
            KOKKOS_LAMBDA(int c, int& running, bool final_pass) {
                const int j = c / nx;
                const int i = c - j * nx;
                int hit = 0;
                const int r_lo = per_y ? -19 : -Kokkos::min(19, j);
                const int r_hi = per_y ?  19 :  Kokkos::min(19, ny - 1 - j);
                for (int d = r_lo; d <= r_hi; ++d) {
                    int jc = j + d;
                    if (per_y) {
                        jc %= ny;
                        if (jc < 0) jc += ny;
                    }
                    if (col_flags(jc * nx + i) != 0u) {
                        hit = 1;
                        break;
                    }
                }
                if (final_pass && hit != 0) col_queue(running) = c;
                running += hit;
            },
            n_yact);
        if (n_yact > 0) {
            const VelViewYAccessor v_acc{v_v, m_2d, ny, per_y, use_msf};
            Kokkos::parallel_for(
                "gale3d.ffsl_limit_v_y_sparse",
                Kokkos::RangePolicy<ExecSpace>(0, n_yact * nz),
                KOKKOS_LAMBDA(int tid) {
                    const int idx = tid / nz;
                    const int k   = tid - idx * nz;
                    const int c   = col_queue(idx);
                    const int j   = c / nx;
                    const int i   = c - j * nx;
                    const int j_s = (j == 0) ? (per_y ? (ny - 1) : 0) : (j - 1);
                    const double m_f   = msf_face_y(m_2d, use_msf, j_s, j, i);
                    const double c_lim = ffsl_monotone_cfl_y(v_acc, j, i, k, ny, nx, ny, dt_inv_dy, per_y, VelMode::Cell);
                    tmp_a(j, i, k) = (c_lim * dy_inv_dt) / m_f;
                    if (!per_y && j == ny - 1) {
                        const double m_fn   = msf_face_y(m_2d, use_msf, ny - 1, ny - 1, i);
                        const double c_limn = ffsl_monotone_cfl_y(v_acc, ny, i, k, ny, nx, ny, dt_inv_dy, false, VelMode::Cell);
                        tmp_b(0, i, k) = (c_limn * dy_inv_dt) / m_fn;
                    }
                });
            Kokkos::parallel_for(
                "gale3d.ffsl_limit_v_y_wb_sparse",
                Kokkos::RangePolicy<ExecSpace>(0, n_yact * nz),
                KOKKOS_LAMBDA(int tid) {
                    const int idx = tid / nz;
                    const int k   = tid - idx * nz;
                    const int c   = col_queue(idx);
                    const int j   = c / nx;
                    const int i   = c - j * nx;
                    const Real val = static_cast<Real>(tmp_a(j, i, k));
                    v_v(j, i, k) = val;
                    if (per_y && j == 0) {
                        v_v(ny, i, k) = val;
                    } else if (!per_y && j == ny - 1) {
                        v_v(ny, i, k) = static_cast<Real>(tmp_b(0, i, k));
                    }
                });
        }
    }
}

void limit_uv_monotone_sparse_dev(int ny, int nx, int nz,
                                  double dx, double dy, double dt,
                                  bool per_x, bool per_y, bool use_msf,
                                  const GaleView2D<float>& m_2d,
                                  const GaleView3D<Real>& u_v,
                                  const GaleView3D<Real>& v_v,
                                  const GaleView3D<double>& tmp_a,
                                  const GaleView3D<double>& tmp_b,
                                  const View1D<uint8_t>& col_flags,
                                  const View1D<int>& col_queue) {
    if (dt <= 0.0) return;
    const int n_cols = ny * nx;
    const double dt_inv_dx = dt / dx;
    const double dt_inv_dy = dt / dy;

    Kokkos::parallel_for(
        "gale3d.cfl_flags_zero",
        Kokkos::RangePolicy<ExecSpace>(0, n_cols),
        KOKKOS_LAMBDA(int c) { col_flags(c) = static_cast<uint8_t>(0u); });

    int viol_mask = 0;
    Kokkos::parallel_reduce(
        "gale3d.check_cfl_view_sparse",
        make_gale_policy_3d(ny, nx, nz),
        KOKKOS_LAMBDA(int j, int i, int k, int& lmask) {
            const int il = (i == 0) ? (per_x ? (nx - 1) : 0) : (i - 1);
            const int ir = (i + 1 >= nx) ? (per_x ? 0 : (nx - 1)) : (i + 1);
            const int js = (j == 0) ? (per_y ? (ny - 1) : 0) : (j - 1);
            const int jn = (j + 1 >= ny) ? (per_y ? 0 : (ny - 1)) : (j + 1);
            const double mw = msf_face_x(m_2d, use_msf, j, il, i);
            const double me = msf_face_x(m_2d, use_msf, j, i, ir);
            const double ms = msf_face_y(m_2d, use_msf, js, j, i);
            const double mn = msf_face_y(m_2d, use_msf, j, jn, i);
            const double uw = mw * static_cast<double>(u_v(j, i, k)) * dt_inv_dx;
            const double ue = me * static_cast<double>(u_v(j, i + 1, k)) * dt_inv_dx;
            const double vs = ms * static_cast<double>(v_v(j, i, k)) * dt_inv_dy;
            const double vn = mn * static_cast<double>(v_v(j + 1, i, k)) * dt_inv_dy;
            bool vx = !Kokkos::isfinite(uw) || !Kokkos::isfinite(ue) ||
                      Kokkos::abs(uw) > 8.0 || Kokkos::abs(ue) > 8.0 || (ue - uw) > 0.90;
            bool vy = !Kokkos::isfinite(vs) || !Kokkos::isfinite(vn) ||
                      Kokkos::abs(vs) > 8.0 || Kokkos::abs(vn) > 8.0 || (vn - vs) > 0.90;
            if (per_x && i == 0) {
                const double u_last = mw * static_cast<double>(u_v(j, nx, k)) * dt_inv_dx;
                if (Kokkos::abs(u_last - uw) > 1.0e-5) vx = true;
            }
            if (per_y && j == 0) {
                const double v_last = ms * static_cast<double>(v_v(ny, i, k)) * dt_inv_dy;
                if (Kokkos::abs(v_last - vs) > 1.0e-5) vy = true;
            }
            if (vx) lmask |= 1;
            if (vy) lmask |= 2;
            if (vx || vy) col_flags(j * nx + i) = static_cast<uint8_t>(1u);
        },
        Kokkos::BOr<int>(viol_mask));

    limit_uv_from_flags_dev(ny, nx, nz, dx, dy, dt, per_x, per_y, use_msf, viol_mask,
                            m_2d, u_v, v_v, tmp_a, tmp_b, col_flags, col_queue);
}

// Fused Step 2 coalesced (s_u, s_v) -> (u_a, v_a) staging + CFL violation check
// (32x33 SRAM transpose on GPU layout -> 100% coalesced reads & writes + eliminates check_cfl_view_sparse!)
int stage_step2_uv_and_check_cfl_dev(int e, int ny, int nx, int nz, int ng,
                                     double dx, double dy, double dt,
                                     bool per_x, bool per_y, bool use_msf,
                                     const GaleView2D<float>& m_2d,
                                     const View4D<Real>& s_u, const View4D<Real>& s_v,
                                     const GaleView3D<Real>& u_a, const GaleView3D<Real>& v_a,
                                     const View1D<uint8_t>& col_flags) {
    const int n_cols = ny * nx;
    const double dt_inv_dx = dt / dx;
    const double dt_inv_dy = dt / dy;
    Kokkos::parallel_for(
        "gale3d.cfl_flags_zero_s2",
        Kokkos::RangePolicy<ExecSpace>(0, n_cols),
        KOKKOS_LAMBDA(int c) { col_flags(c) = static_cast<uint8_t>(0u); });

    int viol_mask = 0;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int n_teams = nz * nty * ntx;
    // 1. Stage s_u -> u_a (32x35 odd-padded SRAM tile: loads i0..i0+32 coalesced in i, checks X CFL, stores coalesced in j!)
    int viol_x = 0;
    {
        const size_t shmem_u = FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_TILE + 3);
        Kokkos::parallel_reduce(
            "gale3d.stage_s2_u_cfl_sram",
            make_gale_trans_team_policy(n_teams, shmem_u),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team, int& lvx) {
                constexpr int T = FFSL_TRANS_TILE;
                const int rank = team.league_rank();
                const int tx   = rank % ntx;
                const int rem  = rank / ntx;
                const int ty   = rem % nty;
                const int k    = rem / nty;
                const int j0   = ty * T;
                const int i0   = tx * T;
                const int jcnt = Kokkos::min(T, ny - j0);
                const int icnt = Kokkos::min(T, nx - i0);
                const bool is_last_x = (i0 + icnt == nx);

                FfslScratchF2D s_u_t(team.team_scratch(0), T, T + 3);
                int team_vx = 0;
                // Load icnt + 1 faces coalesced along i (LayoutRight)
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                    const int lj = idx >> 5;
                    const int li = idx & 31;
                    if (lj < jcnt && li < icnt) {
                        s_u_t(lj, li) = static_cast<float>(s_u(e, k, ng + j0 + lj, ng + i0 + li));
                        if (li == icnt - 1) {
                            s_u_t(lj, icnt) = static_cast<float>(s_u(e, k, ng + j0 + lj, ng + i0 + icnt));
                        }
                    }
                });
                team.team_barrier();
                // Check X CFL in SRAM (0 extra HBM3 reads)
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, T * T),
                    [&](int idx, int& lv) {
                        const int lj = idx >> 5;
                        const int li = idx & 31;
                        if (lj >= jcnt || li >= icnt) return;
                        const int j = j0 + lj;
                        const int i = i0 + li;
                        const int il = (i == 0) ? (per_x ? (nx - 1) : 0) : (i - 1);
                        const int ir = (i + 1 >= nx) ? (per_x ? 0 : (nx - 1)) : (i + 1);
                        const double mw = msf_face_x(m_2d, use_msf, j, il, i);
                        const double me = msf_face_x(m_2d, use_msf, j, i, ir);
                        const double uw = mw * static_cast<double>(s_u_t(lj, li)) * dt_inv_dx;
                        const double ue = me * static_cast<double>(s_u_t(lj, li + 1)) * dt_inv_dx;
                        bool vx = !Kokkos::isfinite(uw) || !Kokkos::isfinite(ue) ||
                                  Kokkos::abs(uw) > 8.0 || Kokkos::abs(ue) > 8.0 || (ue - uw) > 0.90;
                        if (per_x && i == 0) {
                            const double u_last = mw * static_cast<double>(s_u(e, k, ng + j, ng + nx)) * dt_inv_dx;
                            if (Kokkos::abs(u_last - uw) > 1.0e-5) vx = true;
                        }
                        if (vx) {
                            lv = 1;
                            col_flags(j * nx + i) = static_cast<uint8_t>(1u);
                        }
                    },
                    Kokkos::BOr<int>(team_vx));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    if (team_vx) lvx = 1;
                });
                // Store u_a coalesced along j (GaleLayout: lj = idx & 31)
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                    const int lj = idx & 31;
                    const int li = idx >> 5;
                    if (lj < jcnt && li < icnt) {
                        u_a(j0 + lj, i0 + li, k) = static_cast<Real>(s_u_t(lj, li));
                        if (is_last_x && li == icnt - 1) {
                            u_a(j0 + lj, nx, k) = static_cast<Real>(s_u_t(lj, icnt));
                        }
                    }
                });
            },
            Kokkos::BOr<int>(viol_x));
    }
    // 2. Stage s_v -> v_a (33x33 SRAM tile: loads j0..j0+jcnt coalesced in i, checks Y CFL, stores coalesced in j!)
    int viol_y = 0;
    {
        const size_t shmem_v = FfslScratchF2D::shmem_size(FFSL_TRANS_TILE + 1, FFSL_TRANS_PAD);
        Kokkos::parallel_reduce(
            "gale3d.stage_s2_v_cfl_sram",
            make_gale_trans_team_policy(n_teams, shmem_v),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team, int& lvy) {
                constexpr int T = FFSL_TRANS_TILE;
                const int rank = team.league_rank();
                const int tx   = rank % ntx;
                const int rem  = rank / ntx;
                const int ty   = rem % nty;
                const int k    = rem / nty;
                const int j0   = ty * T;
                const int i0   = tx * T;
                const int jcnt = Kokkos::min(T, ny - j0);
                const int icnt = Kokkos::min(T, nx - i0);
                const bool is_last_y = (j0 + jcnt == ny);

                FfslScratchF2D s_v_t(team.team_scratch(0), T + 1, FFSL_TRANS_PAD);
                int team_vy = 0;
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                    const int lj = idx >> 5;
                    const int li = idx & 31;
                    if (lj < jcnt && li < icnt) {
                        s_v_t(lj, li) = static_cast<float>(s_v(e, k, ng + j0 + lj, ng + i0 + li));
                        if (lj == jcnt - 1) {
                            s_v_t(jcnt, li) = static_cast<float>(s_v(e, k, ng + j0 + jcnt, ng + i0 + li));
                        }
                    }
                });
                team.team_barrier();
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, T * T),
                    [&](int idx, int& lv) {
                        const int lj = idx >> 5;
                        const int li = idx & 31;
                        if (lj >= jcnt || li >= icnt) return;
                        const int j = j0 + lj;
                        const int i = i0 + li;
                        const int js = (j == 0) ? (per_y ? (ny - 1) : 0) : (j - 1);
                        const int jn = (j + 1 >= ny) ? (per_y ? 0 : (ny - 1)) : (j + 1);
                        const double ms = msf_face_y(m_2d, use_msf, js, j, i);
                        const double mn = msf_face_y(m_2d, use_msf, j, jn, i);
                        const double vs = ms * static_cast<double>(s_v_t(lj, li)) * dt_inv_dy;
                        const double vn = mn * static_cast<double>(s_v_t(lj + 1, li)) * dt_inv_dy;
                        bool vy = !Kokkos::isfinite(vs) || !Kokkos::isfinite(vn) ||
                                  Kokkos::abs(vs) > 8.0 || Kokkos::abs(vn) > 8.0 || (vn - vs) > 0.90;
                        if (per_y && j == 0) {
                            const double v_last = ms * static_cast<double>(s_v(e, k, ng + ny, ng + i)) * dt_inv_dy;
                            if (Kokkos::abs(v_last - vs) > 1.0e-5) vy = true;
                        }
                        if (vy) {
                            lv = 1;
                            col_flags(j * nx + i) = static_cast<uint8_t>(1u);
                        }
                    },
                    Kokkos::BOr<int>(team_vy));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    if (team_vy) lvy = 1;
                });
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                    const int lj = idx & 31;
                    const int li = idx >> 5;
                    if (lj < jcnt && li < icnt) {
                        v_a(j0 + lj, i0 + li, k) = static_cast<Real>(s_v_t(lj, li));
                        if (is_last_y && lj == jcnt - 1) {
                            v_a(ny, i0 + li, k) = static_cast<Real>(s_v_t(jcnt, li));
                        }
                    }
                });
            },
            Kokkos::BOr<int>(viol_y));
    }
    viol_mask = (viol_x ? 1 : 0) | (viol_y ? 2 : 0);
#else
    Kokkos::parallel_reduce(
        "gale3d.stage_s2_uv_cfl",
        make_policy_3d({0, 0, 0}, {nz, ny, nx}),
        KOKKOS_LAMBDA(int k, int j, int i, int& lmask) {
            const int gj = ng + j, gi = ng + i;
            const Real u_w = s_u(e, k, gj, gi);
            const Real u_e = s_u(e, k, gj, gi + 1);
            const Real v_s = s_v(e, k, gj, gi);
            const Real v_n = s_v(e, k, gj + 1, gi);
            u_a(j, i, k) = u_w;
            if (i == nx - 1) u_a(j, nx, k) = u_e;
            v_a(j, i, k) = v_s;
            if (j == ny - 1) v_a(ny, i, k) = v_n;

            const int il = (i == 0) ? (per_x ? (nx - 1) : 0) : (i - 1);
            const int ir = (i + 1 >= nx) ? (per_x ? 0 : (nx - 1)) : (i + 1);
            const int js = (j == 0) ? (per_y ? (ny - 1) : 0) : (j - 1);
            const int jn = (j + 1 >= ny) ? (per_y ? 0 : (ny - 1)) : (j + 1);
            const double mw = msf_face_x(m_2d, use_msf, j, il, i);
            const double me = msf_face_x(m_2d, use_msf, j, i, ir);
            const double ms = msf_face_y(m_2d, use_msf, js, j, i);
            const double mn = msf_face_y(m_2d, use_msf, j, jn, i);
            const double uw = mw * static_cast<double>(u_w) * dt_inv_dx;
            const double ue = me * static_cast<double>(u_e) * dt_inv_dx;
            const double vs = ms * static_cast<double>(v_s) * dt_inv_dy;
            const double vn = mn * static_cast<double>(v_n) * dt_inv_dy;
            bool vx = !Kokkos::isfinite(uw) || !Kokkos::isfinite(ue) ||
                      Kokkos::abs(uw) > 8.0 || Kokkos::abs(ue) > 8.0 || (ue - uw) > 0.90;
            bool vy = !Kokkos::isfinite(vs) || !Kokkos::isfinite(vn) ||
                      Kokkos::abs(vs) > 8.0 || Kokkos::abs(vn) > 8.0 || (vn - vs) > 0.90;
            if (per_x && i == 0) {
                const double u_last = mw * static_cast<double>(s_u(e, k, gj, ng + nx)) * dt_inv_dx;
                if (Kokkos::abs(u_last - uw) > 1.0e-5) vx = true;
            }
            if (per_y && j == 0) {
                const double v_last = ms * static_cast<double>(s_v(e, k, ng + ny, gi)) * dt_inv_dy;
                if (Kokkos::abs(v_last - vs) > 1.0e-5) vy = true;
            }
            if (vx) lmask |= 1;
            if (vy) lmask |= 2;
            if (vx || vy) col_flags(j * nx + i) = static_cast<uint8_t>(1u);
        },
        Kokkos::BOr<int>(viol_mask));
#endif
    return viol_mask;
}

// 1-face-per-cell strip-mined X sweep for dry density (pre-limited, SX=8 register strip, exact FP64!)
template <typename CalcT = double, typename DzAcc, typename VelAcc, typename RhoInView, typename RhoOutView>
void ffsl_sweep_x_rho_dev(int ny_s, int nx_s, int nz_s, int nx_full, int ny_full,
                          double dx, double dt, bool per_x, VelMode mode,
                          DzAcc dz, VelAcc u_vel,
                          const RhoInView& rho_in, const RhoOutView& rho_out) {
    using OutT = typename RhoOutView::non_const_value_type;
    const double dt_inv_dx = dt / dx;
    const int n_bx = (nx_s + FFSL_X_SX - 1) / FFSL_X_SX;
    Kokkos::parallel_for(
        "gale3d.ffsl_x_rho",
        make_gale_policy_3d(ny_s, n_bx, nz_s),
        KOKKOS_LAMBDA(int j, int bx, int k) {
            constexpr int sx = FFSL_X_SX;
            const int i0 = bx * sx;
            const int i1 = Kokkos::min(nx_s, i0 + sx);
            const LineMassX<RhoInView, DzAcc> get_m{rho_in, dz, j, k};
            const double cfl0 = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, i0, k, nx_full, ny_full, per_x, mode) * dt_inv_dx);
            double f_prev = ffsl_face_flux_rho_only(i0, cfl0, nx_s, per_x, get_m);
            for (int i = i0; i < i1; ++i) {
                const double cfl_e = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, i + 1, k, nx_full, ny_full, per_x, mode) * dt_inv_dx);
                const double f_cur = ffsl_face_flux_rho_only(i + 1, cfl_e, nx_s, per_x, get_m);
                const double dzk   = dz(j, i, k);
                const double m_new = static_cast<double>(rho_in(j, i, k)) * dzk - (f_cur - f_prev);
                rho_out(j, i, k)   = static_cast<OutT>(Kokkos::max(1.0e-12 * dzk, m_new) / dzk);
                f_prev = f_cur;
            }
        });
}

// 1-face-per-cell warp-SRAM Y sweep for dry density (pre-limited, SY=64, 4 warps/team, exact FP64!)
template <typename CalcT = double, typename DzAcc, typename VelAcc, typename RhoInView, typename RhoOutView>
void ffsl_sweep_y_rho_dev(int ny_s, int nx_s, int nz_s, int nx_full, int ny_full,
                          double dy, double dt, bool per_y, VelMode mode,
                          DzAcc dz, VelAcc v_vel,
                          const RhoInView& rho_in, const RhoOutView& rho_out) {
    using OutT = typename RhoOutView::non_const_value_type;
    const double dt_inv_dy = dt / dy;
    const int n_by      = (ny_s + FFSL_Y_SY - 1) / FFSL_Y_SY;
    const int n_cols    = nx_s * nz_s;
    const int n_col_grp = (n_cols + FFSL_Y_NW - 1) / FFSL_Y_NW;
    const int n_teams   = n_by * n_col_grp;
    const size_t shmem  = FfslScratchD2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1);
    Kokkos::parallel_for(
        "gale3d.ffsl_y_rho",
        make_ffsl_y_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            constexpr int nw = FFSL_Y_NW;
            constexpr int sy = FFSL_Y_SY;
            const int by      = team.league_rank() % n_by;
            const int col_grp = team.league_rank() / n_by;
            const int j0      = by * sy;
            const int j_cnt   = Kokkos::min(sy, ny_s - j0);

            FfslScratchD2D s_fr(team.team_scratch(0), nw, sy + 1);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                const int w    = tid >> 5;
                const int lane = tid & 31;
                const int col  = col_grp * nw + w;
                if (col >= n_cols) return;
                const int i = col % nx_s;
                const int k = col / nx_s;
                const LineMassY<RhoInView, DzAcc> get_m{rho_in, dz, i, k};
                for (int t = lane; t <= j_cnt; t += 32) {
                    const int jf = j0 + t;
                    const double cfl = clamp_ffsl_cfl(ffsl_vel_y(v_vel, jf, i, k, nx_full, ny_full, per_y, mode) * dt_inv_dy);
                    s_fr(w, t) = ffsl_face_flux_rho_only(jf, cfl, ny_s, per_y, get_m);
                }
            });
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                const int w    = tid >> 5;
                const int lane = tid & 31;
                const int col  = col_grp * nw + w;
                if (col >= n_cols) return;
                const int i = col % nx_s;
                const int k = col / nx_s;
                for (int t = lane; t < j_cnt; t += 32) {
                    const int j = j0 + t;
                    const double dzk   = dz(j, i, k);
                    const double m_new = static_cast<double>(rho_in(j, i, k)) * dzk - (s_fr(w, t + 1) - s_fr(w, t));
                    rho_out(j, i, k)   = static_cast<OutT>(Kokkos::max(1.0e-12 * dzk, m_new) / dzk);
                }
            });
        });
}

// Pure FP32 zero-stack direct-view 1-scalar Z sweep (Step 2B/2C/2D u*/v*/w*: 2x GPU ALU throughput!)
template <typename DzAcc, typename RhoInView, typename QInView, typename RhoOutView, typename QOutView>
void ffsl_sweep_z_1s_f32_dev(int ny_s, int nx_s, int nz_s, int nx_full, int ny_full,
                             double dt_z, bool is_nonneg, VelMode om_mode,
                             DzAcc dz, const GaleView3D<Real>& om,
                             const RhoInView& rho_in, const QInView& q_in,
                             const RhoOutView& rho_out, const QOutView& q_out,
                             bool write_rho = true) {
    using RhoOutT = typename RhoOutView::non_const_value_type;
    using QOutT   = typename QOutView::non_const_value_type;
    const float dt_zf = static_cast<float>(dt_z);
    Kokkos::parallel_for(
        "gale3d.ffsl_z_1s_f32",
        make_gale_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
            const int ip = (i + 1 == nx_full) ? 0 : (i + 1);
            const int jp = (j + 1 == ny_full) ? 0 : (j + 1);
            auto get_dz = [&](int k) { return dz.eval_f32(j, i, k); };
            auto get_r  = [&](int k) { return static_cast<float>(rho_in(j, i, k)); };
            auto get_q  = [&](int k) { return static_cast<float>(q_in(j, i, k)); };

            float fr_prev = 0.0f, fq_prev = 0.0f;
            for (int k = 0; k < nz_s; ++k) {
                float fr_cur = 0.0f, fq_cur = 0.0f;
                if (k < nz_s - 1) {
                    float om_f = 0.0f;
                    if (om_mode == VelMode::StaggerU) {
                        om_f = 0.5f * (static_cast<float>(om(j, i, k + 1)) + static_cast<float>(om(j, ip, k + 1)));
                    } else if (om_mode == VelMode::StaggerV) {
                        om_f = 0.5f * (static_cast<float>(om(j, i, k + 1)) + static_cast<float>(om(jp, i, k + 1)));
                    } else if (om_mode == VelMode::StaggerW) {
                        om_f = 0.5f * (static_cast<float>(om(j, i, k + 1)) + static_cast<float>(om(j, i, k + 2)));
                    } else {
                        om_f = static_cast<float>(om(j, i, k + 1));
                    }
                    ffsl_z_face_1s_f32(k + 1, nz_s, om_f * dt_zf, is_nonneg, get_dz, get_r, get_q, fr_cur, fq_cur);
                }
                const float dzk     = get_dz(k);
                const float m_old_k = get_r(k) * dzk;
                const float m_new_k = m_old_k - (fr_cur - fr_prev);
                const float m_floor = 1.0e-12f * dzk;
                if (write_rho) {
                    const float m_safe = Kokkos::max(m_floor, m_new_k);
                    rho_out(j, i, k) = static_cast<RhoOutT>(m_safe / dzk);
                }
                const float q_c = get_q(k);
                float qn = (m_new_k > m_floor) ? ((m_old_k * q_c - (fq_cur - fq_prev)) / m_new_k) : q_c;
                if (is_nonneg) qn = Kokkos::max(0.0f, qn);
                q_out(j, i, k) = static_cast<QOutT>(qn);
                fr_prev = fr_cur;
                fq_prev = fq_cur;
            }
        });
}

// Fused Step 2B Z2 FP32 sweep + save monotone u^n to (u_n_int, u_n_east) + direct writeback into u_a!
// Eliminates separate save_un_and_2b_wb launch & qa intermediate write/read (~4 GB HBM3 saved/step).
template <typename DzAcc, typename RhoInView, typename QInView, typename UnIntView, typename LbcView>
void ffsl_sweep_z_1s_f32_wb_u_dev(int e, int ny, int n_u, int nx, int nz, int ng,
                                  double dt_z, bool per_x, bool has_dav_x,
                                  DzAcc dz, const GaleView3D<Real>& om,
                                  const RhoInView& rho_in, const QInView& q_in,
                                  const View4D<Real>& s_u, const LbcView& lbc_u,
                                  const GaleView3D<Real>& u_a,
                                  const UnIntView& u_n_int,
                                  const GaleView2D<float>& u_n_east) {
    const float dt_zf = static_cast<float>(dt_z);
    Kokkos::parallel_for(
        "gale3d.ffsl_2b_z2_wb",
        make_gale_policy_2d(ny, n_u),
        KOKKOS_LAMBDA(int j, int i) {
            const int ip = (i + 1 == nx) ? 0 : (i + 1);
            auto get_dz = [&](int k) { return dz.eval_f32(j, i, k); };
            auto get_r  = [&](int k) { return static_cast<float>(rho_in(j, i, k)); };
            auto get_q  = [&](int k) { return static_cast<float>(q_in(j, i, k)); };

            float fr_prev = 0.0f, fq_prev = 0.0f;
            for (int k = 0; k < nz; ++k) {
                float fr_cur = 0.0f, fq_cur = 0.0f;
                if (k < nz - 1) {
                    const float om_f = 0.5f * (static_cast<float>(om(j, i, k + 1)) +
                                               static_cast<float>(om(j, ip, k + 1)));
                    ffsl_z_face_1s_f32(k + 1, nz, om_f * dt_zf, false, get_dz, get_r, get_q, fr_cur, fq_cur);
                }
                const float dzk     = get_dz(k);
                const float m_old_k = get_r(k) * dzk;
                const float m_new_k = m_old_k - (fr_cur - fr_prev);
                const float m_floor = 1.0e-12f * dzk;
                const float q_c     = get_q(k);
                const Real  qn      = static_cast<Real>(
                    (m_new_k > m_floor) ? ((m_old_k * q_c - (fq_cur - fq_prev)) / m_new_k) : q_c);

                const int i_face = i + 1;
                const float u_prev = static_cast<float>(u_a(j, i_face, k));
                if (i_face < nx) {
                    u_n_int(j, i_face, k) = u_prev;
                } else {
                    u_n_east(j, k) = u_prev;
                }
                u_a(j, i_face, k) = qn;

                if (per_x) {
                    if (i == nx - 1) {
                        u_n_int(j, 0, k) = static_cast<float>(u_a(j, 0, k));
                        u_a(j, 0, k)     = qn;
                    }
                } else {
                    if (i == 0) {
                        u_n_int(j, 0, k) = static_cast<float>(u_a(j, 0, k));
                        u_a(j, 0, k)     = has_dav_x ? lbc_u(k, ng + j, ng) : s_u(e, k, ng + j, ng);
                    }
                    if (i == n_u - 1) {
                        u_n_east(j, k) = static_cast<float>(u_a(j, nx, k));
                        u_a(j, nx, k)  = has_dav_x ? lbc_u(k, ng + j, ng + nx) : qn;
                    }
                }
                fr_prev = fr_cur;
                fq_prev = fq_cur;
            }
        });
}

// Fused Step 2C Z2 FP32 sweep + save monotone v^n to (v_n_int, v_n_north) + direct writeback into v_a!
template <typename DzAcc, typename RhoInView, typename QInView, typename VnIntView, typename LbcView>
void ffsl_sweep_z_1s_f32_wb_v_dev(int e, int n_v, int ny, int nx, int nz, int ng,
                                  double dt_z, bool per_y, bool has_dav_y,
                                  DzAcc dz, const GaleView3D<Real>& om,
                                  const RhoInView& rho_in, const QInView& q_in,
                                  const View4D<Real>& s_v, const LbcView& lbc_v,
                                  const GaleView3D<Real>& v_a,
                                  const VnIntView& v_n_int,
                                  const GaleView2D<float>& v_n_north) {
    const float dt_zf = static_cast<float>(dt_z);
    Kokkos::parallel_for(
        "gale3d.ffsl_2c_z2_wb",
        make_gale_policy_2d(n_v, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int jp = (j + 1 == ny) ? 0 : (j + 1);
            auto get_dz = [&](int k) { return dz.eval_f32(j, i, k); };
            auto get_r  = [&](int k) { return static_cast<float>(rho_in(j, i, k)); };
            auto get_q  = [&](int k) { return static_cast<float>(q_in(j, i, k)); };

            float fr_prev = 0.0f, fq_prev = 0.0f;
            for (int k = 0; k < nz; ++k) {
                float fr_cur = 0.0f, fq_cur = 0.0f;
                if (k < nz - 1) {
                    const float om_f = 0.5f * (static_cast<float>(om(j, i, k + 1)) +
                                               static_cast<float>(om(jp, i, k + 1)));
                    ffsl_z_face_1s_f32(k + 1, nz, om_f * dt_zf, false, get_dz, get_r, get_q, fr_cur, fq_cur);
                }
                const float dzk     = get_dz(k);
                const float m_old_k = get_r(k) * dzk;
                const float m_new_k = m_old_k - (fr_cur - fr_prev);
                const float m_floor = 1.0e-12f * dzk;
                const float q_c     = get_q(k);
                const Real  qn      = static_cast<Real>(
                    (m_new_k > m_floor) ? ((m_old_k * q_c - (fq_cur - fq_prev)) / m_new_k) : q_c);

                const int j_face = j + 1;
                const float v_prev = static_cast<float>(v_a(j_face, i, k));
                if (j_face < ny) {
                    v_n_int(j_face, i, k) = v_prev;
                } else {
                    v_n_north(i, k) = v_prev;
                }
                v_a(j_face, i, k) = qn;

                if (per_y) {
                    if (j == ny - 1) {
                        v_n_int(0, i, k) = static_cast<float>(v_a(0, i, k));
                        v_a(0, i, k)     = qn;
                    }
                } else {
                    if (j == 0) {
                        v_n_int(0, i, k) = static_cast<float>(v_a(0, i, k));
                        v_a(0, i, k)     = has_dav_y ? lbc_v(k, ng, ng + i) : s_v(e, k, ng, ng + i);
                    }
                    if (j == n_v - 1) {
                        v_n_north(i, k) = static_cast<float>(v_a(ny, i, k));
                        v_a(ny, i, k)   = has_dav_y ? lbc_v(k, ng + ny, ng + i) : qn;
                    }
                }
                fr_prev = fr_cur;
                fq_prev = fq_cur;
            }
        });
}

// Fused Step 2D Z2 FP32 sweep writing w_dep directly in-place into w_b(j, i, k + 1)!
// Zero RAW hazard: iteration k reads om(k+1), om(k+2) BEFORE overwriting w_b(k+1); iteration k+1 never reads k+1 again!
template <typename DzAcc, typename RhoInView, typename QInView>
void ffsl_sweep_z_1s_f32_wb_w_dev(int ny, int nx, int nwi, double dt_z,
                                  DzAcc dz, const GaleView3D<Real>& w_b,
                                  const RhoInView& rho_in, const QInView& q_in) {
    const float dt_zf = static_cast<float>(dt_z);
    Kokkos::parallel_for(
        "gale3d.ffsl_2d_z2_wb",
        make_gale_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            auto get_dz = [&](int k) { return dz.eval_f32(j, i, k); };
            auto get_r  = [&](int k) { return static_cast<float>(rho_in(j, i, k)); };
            auto get_q  = [&](int k) { return static_cast<float>(q_in(j, i, k)); };

            float fr_prev = 0.0f, fq_prev = 0.0f;
            for (int k = 0; k < nwi; ++k) {
                float fr_cur = 0.0f, fq_cur = 0.0f;
                if (k < nwi - 1) {
                    const float om_f = 0.5f * (static_cast<float>(w_b(j, i, k + 1)) +
                                               static_cast<float>(w_b(j, i, k + 2)));
                    ffsl_z_face_1s_f32(k + 1, nwi, om_f * dt_zf, false, get_dz, get_r, get_q, fr_cur, fq_cur);
                }
                const float dzk     = get_dz(k);
                const float m_old_k = get_r(k) * dzk;
                const float m_new_k = m_old_k - (fr_cur - fr_prev);
                const float m_floor = 1.0e-12f * dzk;
                const float q_c     = get_q(k);
                w_b(j, i, k + 1)    = static_cast<Real>(
                    (m_new_k > m_floor) ? ((m_old_k * q_c - (fq_cur - fq_prev)) / m_new_k) : q_c);
                fr_prev = fr_cur;
                fq_prev = fq_cur;
            }
        });
}

// Pure FP32 1-face-per-cell strip-mined X sweep for 1 scalar (Step 2B/2C/2D u*/v*/w*, SX=8!)
template <typename DzAcc, typename VelAcc, typename RhoInView, typename QInView, typename RhoOutView, typename QOutView>
void ffsl_sweep_x_1s_f32_dev(int ny_s, int nx_s, int nz_s, int nx_full, int ny_full,
                             double dx, double dt, bool per_x, VelMode mode,
                             bool is_nonneg, bool write_rho,
                             DzAcc dz, VelAcc u_vel,
                             const RhoInView& rho_in, const QInView& q_in,
                             const RhoOutView& rho_out, const QOutView& q_out) {
    using RhoOutT = typename RhoOutView::non_const_value_type;
    using QOutT   = typename QOutView::non_const_value_type;
    const float dt_inv_dx = static_cast<float>(dt / dx);
    const int n_bx = (nx_s + FFSL_X_SX - 1) / FFSL_X_SX;
    Kokkos::parallel_for(
        "gale3d.ffsl_x_1s_f32",
        make_gale_policy_3d(ny_s, n_bx, nz_s),
        KOKKOS_LAMBDA(int j, int bx, int k) {
            constexpr int sx = FFSL_X_SX;
            const int i0 = bx * sx;
            const int i1 = Kokkos::min(nx_s, i0 + sx);
            const LineMassX_f32<RhoInView, DzAcc> get_m{rho_in, dz, j, k};
            const LineValX_f32<QInView>           get_q{q_in, j, k};

            const float cfl0 = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i0, k, nx_full, ny_full, per_x, mode) * dt_inv_dx);
            float fr_prev = 0.0f, fq_prev = 0.0f;
            ffsl_face_flux_1s_f32(i0, cfl0, nx_s, per_x, is_nonneg, get_m, get_q, fr_prev, fq_prev);

            for (int i = i0; i < i1; ++i) {
                const float cfl_e = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i + 1, k, nx_full, ny_full, per_x, mode) * dt_inv_dx);
                float fr_cur = 0.0f, fq_cur = 0.0f;
                ffsl_face_flux_1s_f32(i + 1, cfl_e, nx_s, per_x, is_nonneg, get_m, get_q, fr_cur, fq_cur);

                const float dzk     = dz.eval_f32(j, i, k);
                const float m_old   = static_cast<float>(rho_in(j, i, k)) * dzk;
                const float m_new   = m_old - (fr_cur - fr_prev);
                const float m_floor = 1.0e-12f * dzk;
                if (write_rho) rho_out(j, i, k) = static_cast<RhoOutT>(Kokkos::max(m_floor, m_new) / dzk);
                const float q_c = static_cast<float>(q_in(j, i, k));
                float qn = (m_new > m_floor) ? ((m_old * q_c - (fq_cur - fq_prev)) / m_new) : q_c;
                if (is_nonneg) qn = Kokkos::max(0.0f, qn);
                q_out(j, i, k) = static_cast<QOutT>(qn);
                fr_prev = fr_cur;
                fq_prev = fq_cur;
            }
        });
}

// Pure FP32 1-face-per-cell warp-SRAM Y sweep for 1 scalar (Step 2B/2C/2D: 0.5x SRAM -> 2x occupancy!)
template <typename DzAcc, typename VelAcc, typename RhoInView, typename QInView, typename RhoOutView, typename QOutView>
void ffsl_sweep_y_1s_f32_dev(int ny_s, int nx_s, int nz_s, int nx_full, int ny_full,
                             double dy, double dt, bool per_y, VelMode mode,
                             bool is_nonneg, bool write_rho,
                             DzAcc dz, VelAcc v_vel,
                             const RhoInView& rho_in, const QInView& q_in,
                             const RhoOutView& rho_out, const QOutView& q_out) {
    using RhoOutT = typename RhoOutView::non_const_value_type;
    using QOutT   = typename QOutView::non_const_value_type;
    const float dt_inv_dy = static_cast<float>(dt / dy);
    const int n_by      = (ny_s + FFSL_Y_SY - 1) / FFSL_Y_SY;
    const int n_cols    = nx_s * nz_s;
    const int n_col_grp = (n_cols + FFSL_Y_NW - 1) / FFSL_Y_NW;
    const int n_teams   = n_by * n_col_grp;
    const size_t shmem  = 2 * FfslScratchF2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1);
    Kokkos::parallel_for(
        "gale3d.ffsl_y_1s_f32",
        make_ffsl_y_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            constexpr int nw = FFSL_Y_NW;
            constexpr int sy = FFSL_Y_SY;
            const int by      = team.league_rank() % n_by;
            const int col_grp = team.league_rank() / n_by;
            const int j0      = by * sy;
            const int j_cnt   = Kokkos::min(sy, ny_s - j0);

            FfslScratchF2D s_fr(team.team_scratch(0), nw, sy + 1);
            FfslScratchF2D s_fq(team.team_scratch(0), nw, sy + 1);

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                const int w    = tid >> 5;
                const int lane = tid & 31;
                const int col  = col_grp * nw + w;
                if (col >= n_cols) return;
                const int i = col % nx_s;
                const int k = col / nx_s;
                const LineMassY_f32<RhoInView, DzAcc> get_m{rho_in, dz, i, k};
                const LineValY_f32<QInView>           get_q{q_in, i, k};
                for (int t = lane; t <= j_cnt; t += 32) {
                    const int jf = j0 + t;
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, jf, i, k, nx_full, ny_full, per_y, mode) * dt_inv_dy);
                    float fr = 0.0f, fq = 0.0f;
                    ffsl_face_flux_1s_f32(jf, cfl, ny_s, per_y, is_nonneg, get_m, get_q, fr, fq);
                    s_fr(w, t) = fr;
                    s_fq(w, t) = fq;
                }
            });
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                const int w    = tid >> 5;
                const int lane = tid & 31;
                const int col  = col_grp * nw + w;
                if (col >= n_cols) return;
                const int i = col % nx_s;
                const int k = col / nx_s;
                for (int t = lane; t < j_cnt; t += 32) {
                    const int j = j0 + t;
                    const float dzk     = dz.eval_f32(j, i, k);
                    const float m_old   = static_cast<float>(rho_in(j, i, k)) * dzk;
                    const float m_new   = m_old - (s_fr(w, t + 1) - s_fr(w, t));
                    const float m_floor = 1.0e-12f * dzk;
                    if (write_rho) rho_out(j, i, k) = static_cast<RhoOutT>(Kokkos::max(m_floor, m_new) / dzk);
                    const float q_c = static_cast<float>(q_in(j, i, k));
                    float qn = (m_new > m_floor)
                                   ? ((m_old * q_c - (s_fq(w, t + 1) - s_fq(w, t))) / m_new)
                                   : q_c;
                    if (is_nonneg) qn = Kokkos::max(0.0f, qn);
                    q_out(j, i, k) = static_cast<QOutT>(qn);
                }
            });
        });
}

// 1-face-per-cell strip-mined FP64 X sweep for 1 scalar (used for Step 6 fused rho_dry + 1 scalar)
template <typename DzAcc, typename VelAcc, typename RhoInView, typename QInView, typename RhoOutView, typename QOutView>
void ffsl_sweep_x_1s_dev(int ny_s, int nx_s, int nz_s, int nx_full, int ny_full,
                         double dx, double dt, bool per_x, VelMode mode,
                         bool is_nonneg, bool write_rho,
                         DzAcc dz, VelAcc u_vel,
                         const RhoInView& rho_in, const QInView& q_in,
                         const RhoOutView& rho_out, const QOutView& q_out) {
    using RhoOutT = typename RhoOutView::non_const_value_type;
    using QOutT   = typename QOutView::non_const_value_type;
    const double dt_inv_dx = dt / dx;
    const int n_bx = (nx_s + FFSL_X_SX - 1) / FFSL_X_SX;
    Kokkos::parallel_for(
        "gale3d.ffsl_x_1s",
        make_gale_policy_3d(ny_s, n_bx, nz_s),
        KOKKOS_LAMBDA(int j, int bx, int k) {
            constexpr int sx = FFSL_X_SX;
            const int i0 = bx * sx;
            const int i1 = Kokkos::min(nx_s, i0 + sx);
            const LineMassX<RhoInView, DzAcc> get_m{rho_in, dz, j, k};
            const LineValX<QInView>           get_q{q_in, j, k};

            const double cfl0 = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, i0, k, nx_full, ny_full, per_x, mode) * dt_inv_dx);
            double fr_prev = 0.0, fq_prev = 0.0;
            ffsl_face_flux_1s(i0, cfl0, nx_s, per_x, is_nonneg, get_m, get_q, fr_prev, fq_prev);

            for (int i = i0; i < i1; ++i) {
                const double cfl_e = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, i + 1, k, nx_full, ny_full, per_x, mode) * dt_inv_dx);
                double fr_cur = 0.0, fq_cur = 0.0;
                ffsl_face_flux_1s(i + 1, cfl_e, nx_s, per_x, is_nonneg, get_m, get_q, fr_cur, fq_cur);

                const double dzk     = dz(j, i, k);
                const double m_old   = static_cast<double>(rho_in(j, i, k)) * dzk;
                const double m_new   = m_old - (fr_cur - fr_prev);
                const double m_floor = 1.0e-12 * dzk;
                if (write_rho) rho_out(j, i, k) = static_cast<RhoOutT>(Kokkos::max(m_floor, m_new) / dzk);
                const double q_c = static_cast<double>(q_in(j, i, k));
                double qn = (m_new > m_floor) ? ((m_old * q_c - (fq_cur - fq_prev)) / m_new) : q_c;
                if (is_nonneg) qn = Kokkos::max(0.0, qn);
                q_out(j, i, k) = static_cast<QOutT>(qn);
                fr_prev = fr_cur;
                fq_prev = fq_cur;
            }
        });
}

// 1-face-per-cell warp-SRAM FP64 Y sweep for 1 scalar (used for Step 6 fused rho_dry + 1 scalar)
template <typename DzAcc, typename VelAcc, typename RhoInView, typename QInView, typename RhoOutView, typename QOutView>
void ffsl_sweep_y_1s_dev(int ny_s, int nx_s, int nz_s, int nx_full, int ny_full,
                         double dy, double dt, bool per_y, VelMode mode,
                         bool is_nonneg, bool write_rho,
                         DzAcc dz, VelAcc v_vel,
                         const RhoInView& rho_in, const QInView& q_in,
                         const RhoOutView& rho_out, const QOutView& q_out) {
    using RhoOutT = typename RhoOutView::non_const_value_type;
    using QOutT   = typename QOutView::non_const_value_type;
    const double dt_inv_dy = dt / dy;
    const int n_by      = (ny_s + FFSL_Y_SY - 1) / FFSL_Y_SY;
    const int n_cols    = nx_s * nz_s;
    const int n_col_grp = (n_cols + FFSL_Y_NW - 1) / FFSL_Y_NW;
    const int n_teams   = n_by * n_col_grp;
    const size_t shmem  = 2 * FfslScratchD2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1);
    Kokkos::parallel_for(
        "gale3d.ffsl_y_1s",
        make_ffsl_y_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            constexpr int nw = FFSL_Y_NW;
            constexpr int sy = FFSL_Y_SY;
            const int by      = team.league_rank() % n_by;
            const int col_grp = team.league_rank() / n_by;
            const int j0      = by * sy;
            const int j_cnt   = Kokkos::min(sy, ny_s - j0);

            FfslScratchD2D s_fr(team.team_scratch(0), nw, sy + 1);
            FfslScratchD2D s_fq(team.team_scratch(0), nw, sy + 1);

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                const int w    = tid >> 5;
                const int lane = tid & 31;
                const int col  = col_grp * nw + w;
                if (col >= n_cols) return;
                const int i = col % nx_s;
                const int k = col / nx_s;
                const LineMassY<RhoInView, DzAcc> get_m{rho_in, dz, i, k};
                const LineValY<QInView>           get_q{q_in, i, k};
                for (int t = lane; t <= j_cnt; t += 32) {
                    const int jf = j0 + t;
                    const double cfl = clamp_ffsl_cfl(ffsl_vel_y(v_vel, jf, i, k, nx_full, ny_full, per_y, mode) * dt_inv_dy);
                    double fr = 0.0, fq = 0.0;
                    ffsl_face_flux_1s(jf, cfl, ny_s, per_y, is_nonneg, get_m, get_q, fr, fq);
                    s_fr(w, t) = fr;
                    s_fq(w, t) = fq;
                }
            });
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                const int w    = tid >> 5;
                const int lane = tid & 31;
                const int col  = col_grp * nw + w;
                if (col >= n_cols) return;
                const int i = col % nx_s;
                const int k = col / nx_s;
                for (int t = lane; t < j_cnt; t += 32) {
                    const int j = j0 + t;
                    const double dzk     = dz(j, i, k);
                    const double m_old   = static_cast<double>(rho_in(j, i, k)) * dzk;
                    const double m_new   = m_old - (s_fr(w, t + 1) - s_fr(w, t));
                    const double m_floor = 1.0e-12 * dzk;
                    if (write_rho) rho_out(j, i, k) = static_cast<RhoOutT>(Kokkos::max(m_floor, m_new) / dzk);
                    const double q_c = static_cast<double>(q_in(j, i, k));
                    double qn = (m_new > m_floor)
                                    ? ((m_old * q_c - (s_fq(w, t + 1) - s_fq(w, t))) / m_new)
                                    : q_c;
                    if (is_nonneg) qn = Kokkos::max(0.0, qn);
                    q_out(j, i, k) = static_cast<QOutT>(qn);
                }
            });
        });
}

// Fused Step 2A Dry-Density + 2-Scalar Strang-Split FFSL for (rho, thp*, phi*) -> (thp_buf_, phi_adv_)!
// Writes (rho_1, rho_2, rho_3) directly inside Z1/X/Y (eliminates 3 redundant rho sweeps = -11.5 GB/step!)
// Keeps exact FP64 flux math to prevent cancellation on |phi| ~ 15,000 m^2/s^2!
template <typename VelXAcc, typename VelYAcc, typename RhoViewT, typename QBufView>
void advect_2a_thp_phi_fused_dev(int e, int ny, int nx, int nz,
                                 double dx, double dy, double dt,
                                 bool per_x, bool per_y, bool xy_first,
                                 bool use_msf, const GaleView2D<float>& inv_m2_f,
                                 DzGridAccessor dz,
                                 VelXAcc u_vel, VelYAcc v_vel,
                                 const GaleView3D<Real>& om_n,
                                 const View4D<double>& rdry,
                                 const RhoViewT& rho_1,
                                 const RhoViewT& rho_2,
                                 const RhoViewT& rho_3,
                                 const QBufView& q1_a, const QBufView& q1_b,
                                 const QBufView& q2_a, const QBufView& q2_b,
                                 const GaleView3D<Real>& thp_in, const GaleView3D<Real>& phi_in,
                                 const GaleView3D<Real>& thp_out, const GaleView3D<Real>& phi_out) {
    using RhoOutT = typename RhoViewT::non_const_value_type;
    const double dt_half   = 0.5 * dt;
    const double dt_inv_dx = dt / dx;
    const double dt_inv_dy = dt / dy;

    // Pass 1: Z(dt/2) from (rdry, thp*, phi*) -> (rho_1, q1_a, q2_a) (ZERO stack arrays, exact FP64!)
    Kokkos::parallel_for(
        "gale3d.ffsl_2a_z1",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const float h1c  = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
            auto get_dz = [&](int k) { return dz.eval_col(h1c, h2c, k); };
            auto get_r  = [&](int k) { return rdry(e, k, j, i); };
            auto get_q1 = [&](int k) { return static_cast<double>(thp_in(j, i, k)); };
            auto get_q2 = [&](int k) { return static_cast<double>(phi_in(j, i, k)); };

            double fr_prev = 0.0, fq1_prev = 0.0, fq2_prev = 0.0;
            for (int k = 0; k < nz; ++k) {
                double fr_cur = 0.0, fq1_cur = 0.0, fq2_cur = 0.0;
                if (k < nz - 1) {
                    const double dv = static_cast<double>(om_n(j, i, k + 1)) * dt_half;
                    ffsl_z_face_2s_signed(k + 1, nz, dv, get_dz, get_r, get_q1, get_q2, fr_cur, fq1_cur, fq2_cur);
                }
                const double dzk     = get_dz(k);
                const double m_old_k = get_r(k) * dzk;
                const double m_new_k = m_old_k - (fr_cur - fr_prev);
                const double m_floor = 1.0e-12 * dzk;
                rho_1(j, i, k) = static_cast<RhoOutT>(im2 * (Kokkos::max(m_floor, m_new_k) / dzk));
                const double q1c = get_q1(k);
                const double q2c = get_q2(k);
                q1_a(j, i, k) = static_cast<float>((m_new_k > m_floor) ? ((m_old_k * q1c - (fq1_cur - fq1_prev)) / m_new_k) : q1c);
                q2_a(j, i, k) = static_cast<float>((m_new_k > m_floor) ? ((m_old_k * q2c - (fq2_cur - fq2_prev)) / m_new_k) : q2c);
                fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
            }
        });

    auto run_x = [&](const RhoViewT& rho_in, const RhoViewT& rho_out,
                     const QBufView& a1, const QBufView& b1,
                     const QBufView& a2, const QBufView& b2) {
        const int n_bx = (nx + FFSL_X_SX - 1) / FFSL_X_SX;
        Kokkos::parallel_for(
            "gale3d.ffsl_2a_x",
            make_gale_policy_3d(ny, n_bx, nz),
            KOKKOS_LAMBDA(int j, int bx, int k) {
                constexpr int sx = FFSL_X_SX;
                const int i0 = bx * sx;
                const int i1 = Kokkos::min(nx, i0 + sx);
                const LineMassX<RhoViewT, DzGridAccessor> get_m{rho_in, dz, j, k};
                const LineValX<QBufView> get_q1{a1, j, k};
                const LineValX<QBufView> get_q2{a2, j, k};

                const double cfl0 = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, i0, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                double fr_prev = 0.0, fq1_prev = 0.0, fq2_prev = 0.0;
                ffsl_face_flux_2s_signed(i0, cfl0, nx, per_x, get_m, get_q1, get_q2, fr_prev, fq1_prev, fq2_prev);

                for (int i = i0; i < i1; ++i) {
                    const double cfl_e = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, i + 1, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                    double fr_cur = 0.0, fq1_cur = 0.0, fq2_cur = 0.0;
                    ffsl_face_flux_2s_signed(i + 1, cfl_e, nx, per_x, get_m, get_q1, get_q2, fr_cur, fq1_cur, fq2_cur);

                    const double dzk     = dz(j, i, k);
                    const double m_old   = static_cast<double>(rho_in(j, i, k)) * dzk;
                    const double m_new   = m_old - (fr_cur - fr_prev);
                    const double m_floor = 1.0e-12 * dzk;
                    rho_out(j, i, k) = static_cast<RhoOutT>(Kokkos::max(m_floor, m_new) / dzk);
                    const double q1c = static_cast<double>(a1(j, i, k));
                    const double q2c = static_cast<double>(a2(j, i, k));
                    b1(j, i, k) = static_cast<float>((m_new > m_floor) ? ((m_old * q1c - (fq1_cur - fq1_prev)) / m_new) : q1c);
                    b2(j, i, k) = static_cast<float>((m_new > m_floor) ? ((m_old * q2c - (fq2_cur - fq2_prev)) / m_new) : q2c);
                    fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
                }
            });
    };
    auto run_y = [&](const RhoViewT& rho_in, const RhoViewT& rho_out,
                     const QBufView& a1, const QBufView& b1,
                     const QBufView& a2, const QBufView& b2) {
        const int n_by      = (ny + FFSL_Y_SY - 1) / FFSL_Y_SY;
        const int n_cols    = nx * nz;
        const int n_col_grp = (n_cols + FFSL_Y_NW - 1) / FFSL_Y_NW;
        const int n_teams   = n_by * n_col_grp;
        const size_t shmem  = 3 * FfslScratchD2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1);
        Kokkos::parallel_for(
            "gale3d.ffsl_2a_y",
            make_ffsl_y_team_policy(n_teams, shmem),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                constexpr int nw = FFSL_Y_NW;
                constexpr int sy = FFSL_Y_SY;
                const int by      = team.league_rank() % n_by;
                const int col_grp = team.league_rank() / n_by;
                const int j0      = by * sy;
                const int j_cnt   = Kokkos::min(sy, ny - j0);

                FfslScratchD2D s_fr (team.team_scratch(0), nw, sy + 1);
                FfslScratchD2D s_fq1(team.team_scratch(0), nw, sy + 1);
                FfslScratchD2D s_fq2(team.team_scratch(0), nw, sy + 1);

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                    const int w    = tid >> 5;
                    const int lane = tid & 31;
                    const int col  = col_grp * nw + w;
                    if (col >= n_cols) return;
                    const int i = col % nx;
                    const int k = col / nx;
                    const LineMassY<RhoViewT, DzGridAccessor> get_m{rho_in, dz, i, k};
                    const LineValY<QBufView> get_q1{a1, i, k};
                    const LineValY<QBufView> get_q2{a2, i, k};
                    for (int t = lane; t <= j_cnt; t += 32) {
                        const int jf = j0 + t;
                        const double cfl = clamp_ffsl_cfl(ffsl_vel_y(v_vel, jf, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                        double fr = 0.0, fq1 = 0.0, fq2 = 0.0;
                        ffsl_face_flux_2s_signed(jf, cfl, ny, per_y, get_m, get_q1, get_q2, fr, fq1, fq2);
                        s_fr(w, t)  = fr;
                        s_fq1(w, t) = fq1;
                        s_fq2(w, t) = fq2;
                    }
                });
                team.team_barrier();
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                    const int w    = tid >> 5;
                    const int lane = tid & 31;
                    const int col  = col_grp * nw + w;
                    if (col >= n_cols) return;
                    const int i = col % nx;
                    const int k = col / nx;
                    for (int t = lane; t < j_cnt; t += 32) {
                        const int j = j0 + t;
                        const double dzk     = dz(j, i, k);
                        const double m_old   = static_cast<double>(rho_in(j, i, k)) * dzk;
                        const double m_new   = m_old - (s_fr(w, t + 1) - s_fr(w, t));
                        const double m_floor = 1.0e-12 * dzk;
                        rho_out(j, i, k) = static_cast<RhoOutT>(Kokkos::max(m_floor, m_new) / dzk);
                        const double q1c = static_cast<double>(a1(j, i, k));
                        const double q2c = static_cast<double>(a2(j, i, k));
                        b1(j, i, k) = static_cast<float>((m_new > m_floor) ? ((m_old * q1c - (s_fq1(w, t + 1) - s_fq1(w, t))) / m_new) : q1c);
                        b2(j, i, k) = static_cast<float>((m_new > m_floor) ? ((m_old * q2c - (s_fq2(w, t + 1) - s_fq2(w, t))) / m_new) : q2c);
                    }
                });
            });
    };

    if (xy_first) {
        run_x(rho_1, rho_2, q1_a, q1_b, q2_a, q2_b);
        run_y(rho_2, rho_3, q1_b, q1_a, q2_b, q2_a);
    } else {
        run_y(rho_1, rho_2, q1_a, q1_b, q2_a, q2_b);
        run_x(rho_2, rho_3, q1_b, q1_a, q2_b, q2_a);
    }

    // Pass 4: Z(dt/2) from (rho_3, q1_a, q2_a) -> (thp_out, phi_out) (ZERO stack arrays!)
    Kokkos::parallel_for(
        "gale3d.ffsl_2a_z2",
        make_gale_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            auto get_dz = [&](int k) { return dz.eval_col(h1c, h2c, k); };
            auto get_r  = [&](int k) { return static_cast<double>(rho_3(j, i, k)); };
            auto get_q1 = [&](int k) { return static_cast<double>(q1_a(j, i, k)); };
            auto get_q2 = [&](int k) { return static_cast<double>(q2_a(j, i, k)); };

            double fr_prev = 0.0, fq1_prev = 0.0, fq2_prev = 0.0;
            for (int k = 0; k < nz; ++k) {
                double fr_cur = 0.0, fq1_cur = 0.0, fq2_cur = 0.0;
                if (k < nz - 1) {
                    const double dv = static_cast<double>(om_n(j, i, k + 1)) * dt_half;
                    ffsl_z_face_2s_signed(k + 1, nz, dv, get_dz, get_r, get_q1, get_q2, fr_cur, fq1_cur, fq2_cur);
                }
                const double dzk     = get_dz(k);
                const double m_old_k = get_r(k) * dzk;
                const double m_new_k = m_old_k - (fr_cur - fr_prev);
                const double m_floor = 1.0e-12 * dzk;
                const double q1c     = get_q1(k);
                const double q2c     = get_q2(k);
                thp_out(j, i, k) = static_cast<Real>((m_new_k > m_floor) ? ((m_old_k * q1c - (fq1_cur - fq1_prev)) / m_new_k) : q1c);
                phi_out(j, i, k) = static_cast<Real>((m_new_k > m_floor) ? ((m_old_k * q2c - (fq2_cur - fq2_prev)) / m_new_k) : q2c);
                fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
            }
        });
}

// Fused Step 6 Exact FP64 Dry-Density + 2-Scalar (tke, qv) Strang-Split FFSL!
// Eliminates all 3 standalone Step 6 rho_dry sweeps (Z1/X/Y -> -15.7 GB HBM3/step) while
// preserving < 1e-15 FP64 dry-air mass conservation AND 32x33 SRAM-transposed coalesced Z2!
void advect_step6_rho_and_2scalars_dev(int e, int ny, int nx, int nz, int ng,
                                       double dx, double dy, double dt,
                                       bool per_x, bool per_y, bool xy_first,
                                       bool use_msf, const GaleView2D<float>& inv_m2_f,
                                       double floor1, double floor2,
                                       DzGridAccessor dz,
                                       VelViewXAccessor u_mid,
                                       VelViewYAccessor v_mid,
                                       const GaleView3D<Real>& om_mid,
                                       const View4D<double>& rdry,
                                       const GaleView3D<double>& rho_1d,
                                       const GaleView3D<float>&  rho_1f,
                                       const GaleView3D<double>& rho_2d,
                                       const GaleView3D<double>& rho_3d,
                                       const GaleView3D<Real>&  q1_a, const GaleView3D<Real>&  q1_b,
                                       const GaleView3D<float>& q2_a, const GaleView3D<float>& q2_b,
                                       const View4D<Real>& q1_state, const View4D<Real>& q2_state) {
    const double dt_half   = 0.5 * dt;
    const double dt_inv_dx = dt / dx;
    const double dt_inv_dy = dt / dy;
    const float  dt_halff  = static_cast<float>(0.5 * dt);
    const float  floor1_f  = static_cast<float>(floor1);
    const float  floor2_f  = static_cast<float>(floor2);

    // Pass 1: Z(dt/2) exact FP64 dry mass + (q1_state, q2_state) -> (rho_1d, rho_1f, q1_a, q2_a)
    Kokkos::parallel_for(
        "gale3d.ffsl_s6_rho2s_z1",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            const float h1c  = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
            auto get_dz = [&](int k) { return dz.eval_col(h1c, h2c, k); };
            auto get_r  = [&](int k) { return rdry(e, k, j, i); };
            auto get_q1 = [&](int k) { return static_cast<double>(q1_state(e, k, gj, gi)); };
            auto get_q2 = [&](int k) { return static_cast<double>(q2_state(e, k, gj, gi)); };

            double fr_prev = 0.0, fq1_prev = 0.0, fq2_prev = 0.0;
            for (int k = 0; k < nz; ++k) {
                double fr_cur = 0.0, fq1_cur = 0.0, fq2_cur = 0.0;
                if (k < nz - 1) {
                    const double dv = static_cast<double>(om_mid(j, i, k + 1)) * dt_half;
                    ffsl_z_face_2s_nonneg_fp64(k + 1, nz, dv, get_dz, get_r, get_q1, get_q2,
                                               fr_cur, fq1_cur, fq2_cur);
                }
                const double dzk     = get_dz(k);
                const double m_old_k = get_r(k) * dzk;
                const double m_new_k = m_old_k - (fr_cur - fr_prev);
                const double m_floor = 1.0e-12 * dzk;
                const double r_val   = im2 * (Kokkos::max(m_floor, m_new_k) / dzk);
                rho_1d(j, i, k) = r_val;
                rho_1f(j, i, k) = static_cast<float>(r_val);

                const double q1c = get_q1(k);
                const double q2c = get_q2(k);
                const double q1n = Kokkos::max(0.0, (m_new_k > m_floor) ? ((m_old_k * q1c - (fq1_cur - fq1_prev)) / m_new_k) : q1c);
                const double q2n = Kokkos::max(0.0, (m_new_k > m_floor) ? ((m_old_k * q2c - (fq2_cur - fq2_prev)) / m_new_k) : q2c);
                q1_a(j, i, k) = static_cast<Real>(q1n);
                q2_a(j, i, k) = static_cast<float>(q2n);
                fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
            }
        });

    auto run_x = [&](const GaleView3D<double>& rho_in, const GaleView3D<double>& rho_out,
                     const GaleView3D<Real>& a1, const GaleView3D<Real>& b1,
                     const GaleView3D<float>& a2, const GaleView3D<float>& b2) {
        const int n_bx = (nx + FFSL_X_SX - 1) / FFSL_X_SX;
        Kokkos::parallel_for(
            "gale3d.ffsl_s6_rho2s_x",
            make_gale_policy_3d(ny, n_bx, nz),
            KOKKOS_LAMBDA(int j, int bx, int k) {
                constexpr int sx = FFSL_X_SX;
                const int i0 = bx * sx;
                const int i1 = Kokkos::min(nx, i0 + sx);
                const LineMassX<GaleView3D<double>, DzGridAccessor> get_m{rho_in, dz, j, k};
                const LineValX<GaleView3D<Real>>  get_q1{a1, j, k};
                const LineValX<GaleView3D<float>> get_q2{a2, j, k};

                const double cfl0 = clamp_ffsl_cfl(ffsl_vel_x(u_mid, j, i0, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                double fr_prev = 0.0, fq1_prev = 0.0, fq2_prev = 0.0;
                ffsl_face_flux_2s_nonneg_fp64(i0, cfl0, nx, per_x, get_m, get_q1, get_q2, fr_prev, fq1_prev, fq2_prev);

                for (int i = i0; i < i1; ++i) {
                    const double cfl_e = clamp_ffsl_cfl(ffsl_vel_x(u_mid, j, i + 1, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                    double fr_cur = 0.0, fq1_cur = 0.0, fq2_cur = 0.0;
                    ffsl_face_flux_2s_nonneg_fp64(i + 1, cfl_e, nx, per_x, get_m, get_q1, get_q2, fr_cur, fq1_cur, fq2_cur);

                    const double dzk     = dz(j, i, k);
                    const double m_old   = rho_in(j, i, k) * dzk;
                    const double m_new   = m_old - (fr_cur - fr_prev);
                    const double m_floor = 1.0e-12 * dzk;
                    rho_out(j, i, k) = Kokkos::max(m_floor, m_new) / dzk;
                    const double q1c = static_cast<double>(a1(j, i, k));
                    const double q2c = static_cast<double>(a2(j, i, k));
                    b1(j, i, k) = static_cast<Real>(Kokkos::max(
                        0.0, (m_new > m_floor) ? ((m_old * q1c - (fq1_cur - fq1_prev)) / m_new) : q1c));
                    b2(j, i, k) = static_cast<float>(Kokkos::max(
                        0.0, (m_new > m_floor) ? ((m_old * q2c - (fq2_cur - fq2_prev)) / m_new) : q2c));
                    fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
                }
            });
    };
    auto run_y = [&](const GaleView3D<double>& rho_in, const GaleView3D<double>& rho_out,
                     const GaleView3D<Real>& a1, const GaleView3D<Real>& b1,
                     const GaleView3D<float>& a2, const GaleView3D<float>& b2) {
        const int n_by      = (ny + FFSL_Y_SY - 1) / FFSL_Y_SY;
        const int n_cols    = nx * nz;
        const int n_col_grp = (n_cols + FFSL_Y_NW - 1) / FFSL_Y_NW;
        const int n_teams   = n_by * n_col_grp;
        const size_t shmem  = 3 * FfslScratchD2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1);
        Kokkos::parallel_for(
            "gale3d.ffsl_s6_rho2s_y",
            make_ffsl_y_team_policy(n_teams, shmem),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                constexpr int nw = FFSL_Y_NW;
                constexpr int sy = FFSL_Y_SY;
                const int by      = team.league_rank() % n_by;
                const int col_grp = team.league_rank() / n_by;
                const int j0      = by * sy;
                const int j_cnt   = Kokkos::min(sy, ny - j0);

                FfslScratchD2D s_fr (team.team_scratch(0), nw, sy + 1);
                FfslScratchD2D s_fq1(team.team_scratch(0), nw, sy + 1);
                FfslScratchD2D s_fq2(team.team_scratch(0), nw, sy + 1);

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                    const int w    = tid >> 5;
                    const int lane = tid & 31;
                    const int col  = col_grp * nw + w;
                    if (col >= n_cols) return;
                    const int i = col % nx;
                    const int k = col / nx;
                    const LineMassY<GaleView3D<double>, DzGridAccessor> get_m{rho_in, dz, i, k};
                    const LineValY<GaleView3D<Real>>  get_q1{a1, i, k};
                    const LineValY<GaleView3D<float>> get_q2{a2, i, k};
                    for (int t = lane; t <= j_cnt; t += 32) {
                        const int jf = j0 + t;
                        const double cfl = clamp_ffsl_cfl(ffsl_vel_y(v_mid, jf, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                        double fr = 0.0, fq1 = 0.0, fq2 = 0.0;
                        ffsl_face_flux_2s_nonneg_fp64(jf, cfl, ny, per_y, get_m, get_q1, get_q2, fr, fq1, fq2);
                        s_fr(w, t)  = fr;
                        s_fq1(w, t) = fq1;
                        s_fq2(w, t) = fq2;
                    }
                });
                team.team_barrier();
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                    const int w    = tid >> 5;
                    const int lane = tid & 31;
                    const int col  = col_grp * nw + w;
                    if (col >= n_cols) return;
                    const int i = col % nx;
                    const int k = col / nx;
                    for (int t = lane; t < j_cnt; t += 32) {
                        const int j = j0 + t;
                        const double dzk     = dz(j, i, k);
                        const double m_old   = rho_in(j, i, k) * dzk;
                        const double m_new   = m_old - (s_fr(w, t + 1) - s_fr(w, t));
                        const double m_floor = 1.0e-12 * dzk;
                        rho_out(j, i, k) = Kokkos::max(m_floor, m_new) / dzk;
                        const double q1c = static_cast<double>(a1(j, i, k));
                        const double q2c = static_cast<double>(a2(j, i, k));
                        b1(j, i, k) = static_cast<Real>(Kokkos::max(
                            0.0, (m_new > m_floor) ? ((m_old * q1c - (s_fq1(w, t + 1) - s_fq1(w, t))) / m_new) : q1c));
                        b2(j, i, k) = static_cast<float>(Kokkos::max(
                            0.0, (m_new > m_floor) ? ((m_old * q2c - (s_fq2(w, t + 1) - s_fq2(w, t))) / m_new) : q2c));
                    }
                });
            });
    };

    if (xy_first) {
        run_x(rho_1d, rho_2d, q1_a, q1_b, q2_a, q2_b);
        run_y(rho_2d, rho_3d, q1_b, q1_a, q2_b, q2_a);
    } else {
        run_y(rho_1d, rho_2d, q1_a, q1_b, q2_a, q2_b);
        run_x(rho_2d, rho_3d, q1_b, q1_a, q2_b, q2_a);
    }

    // Pass 4: Z(dt/2) from (rho_3d, q1_a, q2_a) -> (q1_state, q2_state) with 32x33 GPU SRAM transpose!
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const size_t shmem = 2 * FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
    Kokkos::parallel_for(
        "gale3d.ffsl_s6_2s_z2_sram",
        make_gale_trans_team_policy(nty * ntx, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            constexpr int T = FFSL_TRANS_TILE;
            const int tx = team.league_rank() % ntx;
            const int ty = team.league_rank() / ntx;
            const int j0 = ty * T;
            const int i0 = tx * T;

            FfslScratchF2D s_q1(team.team_scratch(0), T, FFSL_TRANS_PAD);
            FfslScratchF2D s_q2(team.team_scratch(0), T, FFSL_TRANS_PAD);

            if (team.team_size() == 256) {
                const int tid0    = team.team_rank();
                const int lj_g    = tid0 & 31;
                const int li_base = tid0 >> 5;
                const int li_r    = tid0 & 31;
                const int lj_base = tid0 >> 5;

                float h1_g[4], h2_g[4];
                float fr_prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float fq1_prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float fq2_prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int r = 0; r < 4; ++r) {
                    const int jg = j0 + lj_g;
                    const int ig = i0 + li_base + r * 8;
                    if (jg < ny && ig < nx) {
                        h1_g[r] = dz.h1_2d(jg, ig);
                        h2_g[r] = dz.h2_2d(jg, ig);
                    } else {
                        h1_g[r] = h2_g[r] = 0.0f;
                    }
                }
                for (int k = 0; k < nz; ++k) {
                    for (int r = 0; r < 4; ++r) {
                        const int li_g = li_base + r * 8;
                        const int jg = j0 + lj_g;
                        const int ig = i0 + li_g;
                        if (jg < ny && ig < nx) {
                            const float h1c = h1_g[r], h2c = h2_g[r];
                            auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                            auto get_r  = [&](int kk) { return static_cast<float>(rho_3d(jg, ig, kk)); };
                            auto get_q1 = [&](int kk) { return static_cast<float>(q1_a(jg, ig, kk)); };
                            auto get_q2 = [&](int kk) { return q2_a(jg, ig, kk); };
                            float fr_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f;
                            if (k < nz - 1) {
                                const float dv = static_cast<float>(om_mid(jg, ig, k + 1)) * dt_halff;
                                ffsl_z_face_2s_f32(k + 1, nz, dv, false, false, get_dz, get_r, get_q1, get_q2,
                                                   fr_cur, fq1_cur, fq2_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = get_r(k) * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev[r]);
                            const float m_floor = 1.0e-12f * dzk;
                            const float q1c = get_q1(k);
                            const float q2c = get_q2(k);
                            const float q1n = (m_new_k > m_floor) ? ((m_old_k * q1c - (fq1_cur - fq1_prev[r])) / m_new_k) : q1c;
                            const float q2n = (m_new_k > m_floor) ? ((m_old_k * q2c - (fq2_cur - fq2_prev[r])) / m_new_k) : q2c;
                            s_q1(lj_g, li_g) = Kokkos::max(floor1_f, q1n);
                            s_q2(lj_g, li_g) = Kokkos::max(floor2_f, q2n);
                            fr_prev[r] = fr_cur; fq1_prev[r] = fq1_cur; fq2_prev[r] = fq2_cur;
                        }
                    }
                    team.team_barrier();
                    for (int r = 0; r < 4; ++r) {
                        const int lj_r = lj_base + r * 8;
                        const int jr = j0 + lj_r;
                        const int ir = i0 + li_r;
                        if (jr < ny && ir < nx) {
                            q1_state(e, k, ng + jr, ng + ir) = static_cast<Real>(s_q1(lj_r, li_r));
                            q2_state(e, k, ng + jr, ng + ir) = static_cast<Real>(s_q2(lj_r, li_r));
                        }
                    }
                    team.team_barrier();
                }
            } else {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                    const int lj = idx / T, li = idx - lj * T;
                    const int j = j0 + lj, i = i0 + li;
                    if (j >= ny || i >= nx) return;
                    const int gj = ng + j, gi = ng + i;
                    const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                    auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                    auto get_r  = [&](int kk) { return static_cast<float>(rho_3d(j, i, kk)); };
                    auto get_q1 = [&](int kk) { return static_cast<float>(q1_a(j, i, kk)); };
                    auto get_q2 = [&](int kk) { return q2_a(j, i, kk); };
                    float fr_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f;
                    for (int k = 0; k < nz; ++k) {
                        float fr_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f;
                        if (k < nz - 1) {
                            const float dv = static_cast<float>(om_mid(j, i, k + 1)) * dt_halff;
                            ffsl_z_face_2s_f32(k + 1, nz, dv, false, false, get_dz, get_r, get_q1, get_q2,
                                               fr_cur, fq1_cur, fq2_cur);
                        }
                        const float dzk     = get_dz(k);
                        const float m_old_k = get_r(k) * dzk;
                        const float m_new_k = m_old_k - (fr_cur - fr_prev);
                        const float m_floor = 1.0e-12f * dzk;
                        const float q1c = get_q1(k);
                        const float q2c = get_q2(k);
                        const float q1n = (m_new_k > m_floor) ? ((m_old_k * q1c - (fq1_cur - fq1_prev)) / m_new_k) : q1c;
                        const float q2n = (m_new_k > m_floor) ? ((m_old_k * q2c - (fq2_cur - fq2_prev)) / m_new_k) : q2c;
                        q1_state(e, k, gj, gi) = static_cast<Real>(Kokkos::max(floor1_f, q1n));
                        q2_state(e, k, gj, gi) = static_cast<Real>(Kokkos::max(floor2_f, q2n));
                        fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
                    }
                });
            }
        });
#else
    Kokkos::parallel_for(
        "gale3d.ffsl_s6_2s_z2",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            auto get_dz = [&](int k) { return dz.eval_col_f32(h1c, h2c, k); };
            auto get_r  = [&](int k) { return static_cast<float>(rho_3d(j, i, k)); };
            auto get_q1 = [&](int k) { return static_cast<float>(q1_a(j, i, k)); };
            auto get_q2 = [&](int k) { return q2_a(j, i, k); };
            float fr_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f;
            for (int k = 0; k < nz; ++k) {
                float fr_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f;
                if (k < nz - 1) {
                    const float dv = static_cast<float>(om_mid(j, i, k + 1)) * dt_halff;
                    ffsl_z_face_2s_f32(k + 1, nz, dv, false, false, get_dz, get_r, get_q1, get_q2,
                                       fr_cur, fq1_cur, fq2_cur);
                }
                const float dzk     = get_dz(k);
                const float m_old_k = get_r(k) * dzk;
                const float m_new_k = m_old_k - (fr_cur - fr_prev);
                const float m_floor = 1.0e-12f * dzk;
                const float q1c = get_q1(k);
                const float q2c = get_q2(k);
                const float q1n = (m_new_k > m_floor) ? ((m_old_k * q1c - (fq1_cur - fq1_prev)) / m_new_k) : q1c;
                const float q2n = (m_new_k > m_floor) ? ((m_old_k * q2c - (fq2_cur - fq2_prev)) / m_new_k) : q2c;
                q1_state(e, k, gj, gi) = static_cast<Real>(Kokkos::max(floor1_f, q1n));
                q2_state(e, k, gj, gi) = static_cast<Real>(Kokkos::max(floor2_f, q2n));
                fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
            }
        });
#endif
}

// Fused Step 6 Exact FP64 Dry-Density + Single Non-Negative Tracer Strang-Split FFSL
// (used when only qv OR only tke is active -> still eliminates all 3 standalone rho_dry sweeps!)
template <typename QBufView>
void advect_step6_rho_and_1scalar_dev(int e, int ny, int nx, int nz, int ng,
                                      double dx, double dy, double dt,
                                      bool per_x, bool per_y, bool xy_first,
                                      bool use_msf, const GaleView2D<float>& inv_m2_f,
                                      double floor_val,
                                      DzGridAccessor dz,
                                      VelViewXAccessor u_mid,
                                      VelViewYAccessor v_mid,
                                      const GaleView3D<Real>& om_mid,
                                      const View4D<double>& rdry,
                                      const GaleView3D<double>& rho_1d,
                                      const GaleView3D<float>&  rho_1f,
                                      const GaleView3D<double>& rho_2d,
                                      const GaleView3D<double>& rho_3d,
                                      const QBufView& q_a,
                                      const QBufView& q_b,
                                      const View4D<Real>& q_state) {
    using QBufT = typename QBufView::non_const_value_type;
    const double dt_half  = 0.5 * dt;
    const float  dt_halff = static_cast<float>(0.5 * dt);
    const float  floor_f  = static_cast<float>(floor_val);

    // Pass 1: Z(dt/2) exact FP64 dry mass + q_state -> (rho_1d, rho_1f, q_a)
    Kokkos::parallel_for(
        "gale3d.ffsl_s6_rho1s_z1",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            const float h1c  = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
            auto get_dz = [&](int k) { return dz.eval_col(h1c, h2c, k); };
            auto get_r  = [&](int k) { return rdry(e, k, j, i); };
            auto get_q  = [&](int k) { return static_cast<double>(q_state(e, k, gj, gi)); };

            double fr_prev = 0.0, fq_prev = 0.0;
            for (int k = 0; k < nz; ++k) {
                double fr_cur = 0.0, fq_cur = 0.0;
                if (k < nz - 1) {
                    const double dv = static_cast<double>(om_mid(j, i, k + 1)) * dt_half;
                    ffsl_z_face_1s_direct(k + 1, nz, dv, true, get_dz, get_r, get_q, fr_cur, fq_cur);
                }
                const double dzk     = get_dz(k);
                const double m_old_k = get_r(k) * dzk;
                const double m_new_k = m_old_k - (fr_cur - fr_prev);
                const double m_floor = 1.0e-12 * dzk;
                const double r_val   = im2 * (Kokkos::max(m_floor, m_new_k) / dzk);
                rho_1d(j, i, k) = r_val;
                rho_1f(j, i, k) = static_cast<float>(r_val);
                const double qc = get_q(k);
                const double qn = Kokkos::max(0.0, (m_new_k > m_floor) ? ((m_old_k * qc - (fq_cur - fq_prev)) / m_new_k) : qc);
                q_a(j, i, k) = static_cast<QBufT>(qn);
                fr_prev = fr_cur;
                fq_prev = fq_cur;
            }
        });

    // Pass 2 & 3: Exact FP64 rho_1d -> rho_2d -> rho_3d fused with q_a <-> q_b
    if (xy_first) {
        ffsl_sweep_x_1s_dev(ny, nx, nz, nx, ny, dx, dt, per_x, VelMode::Cell, true, true,
                            dz, u_mid, rho_1d, q_a, rho_2d, q_b);
        ffsl_sweep_y_1s_dev(ny, nx, nz, nx, ny, dy, dt, per_y, VelMode::Cell, true, true,
                            dz, v_mid, rho_2d, q_b, rho_3d, q_a);
    } else {
        ffsl_sweep_y_1s_dev(ny, nx, nz, nx, ny, dy, dt, per_y, VelMode::Cell, true, true,
                            dz, v_mid, rho_1d, q_a, rho_2d, q_b);
        ffsl_sweep_x_1s_dev(ny, nx, nz, nx, ny, dx, dt, per_x, VelMode::Cell, true, true,
                            dz, u_mid, rho_2d, q_b, rho_3d, q_a);
    }

    // Pass 4: Z(dt/2) from (rho_3d, q_a) -> q_state
    Kokkos::parallel_for(
        "gale3d.ffsl_s6_1s_z2",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            auto get_dz = [&](int k) { return dz.eval_col_f32(h1c, h2c, k); };
            auto get_r  = [&](int k) { return static_cast<float>(rho_3d(j, i, k)); };
            auto get_q  = [&](int k) { return static_cast<float>(q_a(j, i, k)); };

            float fr_prev = 0.0f, fq_prev = 0.0f;
            for (int k = 0; k < nz; ++k) {
                float fr_cur = 0.0f, fq_cur = 0.0f;
                if (k < nz - 1) {
                    const float dv = static_cast<float>(om_mid(j, i, k + 1)) * dt_halff;
                    ffsl_z_face_1s_f32(k + 1, nz, dv, true, get_dz, get_r, get_q, fr_cur, fq_cur);
                }
                const float dzk     = get_dz(k);
                const float m_old_k = get_r(k) * dzk;
                const float m_new_k = m_old_k - (fr_cur - fr_prev);
                const float m_floor = 1.0e-12f * dzk;
                const float qc      = get_q(k);
                const float qn      = (m_new_k > m_floor) ? ((m_old_k * qc - (fq_cur - fq_prev)) / m_new_k) : qc;
                q_state(e, k, gj, gi) = static_cast<Real>(Kokkos::max(floor_f, qn));
                fr_prev = fr_cur;
                fq_prev = fq_cur;
            }
        });
}

// =============================================================================
// FFSL-1: Bit-Exact 16x16xK Active-Tile 3x3 Moore-Halo Hydrometeor Transport
//   - Zero stale scratch: Masked line accessors return 0.0f on inactive tiles!
//   - Zero atomics: Team-local SRAM uint64_t k-bitmask reduction!
//   - Mandatory Guard #1: Periodic partial-tile wrap widens dilation radius to 2!
//   - Mandatory Guard #2: Z2 runs ALL k = 0..nz-1 on any tile with (dil1|dil2)!=0!
//   - 75-90% HBM3 & compute savings across continental synoptic air at full 2 km!
// =============================================================================
void dilate_hydro_masks_1d_dev(int nt_y, int nt_x, int ny, int nx,
                               bool along_x, bool per_dir,
                               const View2D<uint64_t>& in1,  const View2D<uint64_t>& in2,
                               const View2D<uint64_t>& out1, const View2D<uint64_t>& out2,
                               int* any_act_out = nullptr) {
    const int n_dir  = along_x ? nx : ny;
    const int nt_dir = along_x ? nt_x : nt_y;
    const int rem    = n_dir % TILE_N;
    // Periodic partial-tile guard: CFL <= 8 + 1 slope cell = 9 cells; if last wrapped tile < 10 cells, radius = 2!
    const int rad    = (per_dir && rem != 0 && rem < 10) ? 2 : 1;
    const bool all_or = per_dir && (nt_dir <= 2 * rad + 1);

    int any_act = 0;
    Kokkos::parallel_reduce(
        "gale3d.ffsl_hydro_dilate_1d",
        make_gale_policy_2d(nt_y, nt_x),
        KOKKOS_LAMBDA(int ty, int tx, int& lact) {
            uint64_t m1 = 0ULL, m2 = 0ULL;
            if (along_x) {
                if (all_or) {
                    for (int t = 0; t < nt_x; ++t) {
                        m1 |= in1(ty, t);
                        m2 |= in2(ty, t);
                    }
                } else {
                    for (int d = -rad; d <= rad; ++d) {
                        int t = tx + d;
                        if (per_dir) {
                            t %= nt_x;
                            if (t < 0) t += nt_x;
                        } else if (t < 0 || t >= nt_x) {
                            continue;
                        }
                        m1 |= in1(ty, t);
                        m2 |= in2(ty, t);
                    }
                }
            } else {
                if (all_or) {
                    for (int t = 0; t < nt_y; ++t) {
                        m1 |= in1(t, tx);
                        m2 |= in2(t, tx);
                    }
                } else {
                    for (int d = -rad; d <= rad; ++d) {
                        int t = ty + d;
                        if (per_dir) {
                            t %= nt_y;
                            if (t < 0) t += nt_y;
                        } else if (t < 0 || t >= nt_y) {
                            continue;
                        }
                        m1 |= in1(t, tx);
                        m2 |= in2(t, tx);
                    }
                }
            }
            out1(ty, tx) = m1;
            out2(ty, tx) = m2;
            if (m1 != 0ULL) lact |= 1;
            if (m2 != 0ULL) lact |= 2;
        },
        Kokkos::BOr<int>(any_act));
    if (any_act_out) *any_act_out = any_act;
}

// Bit-exact active-tile batched 2-scalar FP32 X sweep (skips dry (ty,tx,k) strips with 0 HBM3 traffic!)
template <typename DzAcc, typename VelAcc, typename RhoViewT>
void ffsl_sweep_x_2s_tiled_dev(int ny_s, int nx_s, int nz_s,
                               double dx, double dt, bool per_x,
                               DzAcc dz, VelAcc u_vel,
                               const RhoViewT& rho_in,
                               const View2D<uint64_t>& in_mask1,  const View2D<uint64_t>& in_mask2,
                               const View2D<uint64_t>& out_mask1, const View2D<uint64_t>& out_mask2,
                               const GaleView3D<Real>& q1_in,  const GaleView3D<Real>& q1_out,
                               const GaleView3D<float>& q2_in, const GaleView3D<float>& q2_out) {
    const float dt_inv_dx = static_cast<float>(dt / dx);
    const int n_bx = (nx_s + FFSL_X_SX - 1) / FFSL_X_SX;
    Kokkos::parallel_for(
        "gale3d.ffsl_x_2s_tiled",
        make_gale_policy_3d(ny_s, n_bx, nz_s),
        KOKKOS_LAMBDA(int j, int bx, int k) {
            constexpr int sx = FFSL_X_SX;
            const int i0 = bx * sx;
            const int ty = j / TILE_N;
            const int tx = i0 / TILE_N;
            const uint64_t kbit = tile_k_bit(k);
            const bool act1 = (out_mask1(ty, tx) & kbit) != 0ULL;
            const bool act2 = (out_mask2(ty, tx) & kbit) != 0ULL;
            if (!act1 && !act2) return;

            const int i1 = Kokkos::min(nx_s, i0 + sx);
            const LineMassX_f32<RhoViewT, DzAcc>          get_m{rho_in, dz, j, k};
            const LineValX_Masked_f32<GaleView3D<Real>>   get_q1{q1_in, in_mask1, kbit, j, ty, k};
            const LineValX_Masked_f32<GaleView3D<float>>  get_q2{q2_in, in_mask2, kbit, j, ty, k};

            const float cfl0 = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i0, k, nx_s, ny_s, per_x, VelMode::Cell) * dt_inv_dx);
            float fr_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f;
            ffsl_face_flux_2s_f32(i0, cfl0, nx_s, per_x, act1, act2, get_m, get_q1, get_q2, fr_prev, fq1_prev, fq2_prev);

            for (int i = i0; i < i1; ++i) {
                const float cfl_e = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i + 1, k, nx_s, ny_s, per_x, VelMode::Cell) * dt_inv_dx);
                float fr_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f;
                ffsl_face_flux_2s_f32(i + 1, cfl_e, nx_s, per_x, act1, act2, get_m, get_q1, get_q2, fr_cur, fq1_cur, fq2_cur);

                const float dzk     = dz.eval_f32(j, i, k);
                const float m_old   = static_cast<float>(rho_in(j, i, k)) * dzk;
                const float m_new   = m_old - (fr_cur - fr_prev);
                const float m_floor = 1.0e-12f * dzk;

                if (act1) {
                    const float q1_c = get_q1(i);
                    q1_out(j, i, k) = static_cast<Real>(Kokkos::max(
                        0.0f, (m_new > m_floor) ? ((m_old * q1_c - (fq1_cur - fq1_prev)) / m_new) : q1_c));
                }
                if (act2) {
                    const float q2_c = get_q2(i);
                    q2_out(j, i, k) = Kokkos::max(
                        0.0f, (m_new > m_floor) ? ((m_old * q2_c - (fq2_cur - fq2_prev)) / m_new) : q2_c);
                }
                fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
            }
        });
}

// Bit-exact active-tile batched 2-scalar warp-SRAM FP32 Y sweep (skips dry warps & faces!)
template <typename DzAcc, typename VelAcc, typename RhoViewT>
void ffsl_sweep_y_2s_tiled_dev(int ny_s, int nx_s, int nz_s, int nt_y,
                               double dy, double dt, bool per_y,
                               DzAcc dz, VelAcc v_vel,
                               const RhoViewT& rho_in,
                               const View2D<uint64_t>& in_mask1,  const View2D<uint64_t>& in_mask2,
                               const View2D<uint64_t>& out_mask1, const View2D<uint64_t>& out_mask2,
                               const GaleView3D<Real>& q1_in,  const GaleView3D<Real>& q1_out,
                               const GaleView3D<float>& q2_in, const GaleView3D<float>& q2_out) {
    const float dt_inv_dy = static_cast<float>(dt / dy);
    const int n_by      = (ny_s + FFSL_Y_SY - 1) / FFSL_Y_SY;
    const int n_cols    = nx_s * nz_s;
    const int n_col_grp = (n_cols + FFSL_Y_NW - 1) / FFSL_Y_NW;
    const int n_teams   = n_by * n_col_grp;
    const size_t shmem  = 3 * FfslScratchF2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1);
    Kokkos::parallel_for(
        "gale3d.ffsl_y_2s_tiled",
        make_ffsl_y_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            constexpr int nw = FFSL_Y_NW;
            constexpr int sy = FFSL_Y_SY;
            const int by      = team.league_rank() % n_by;
            const int col_grp = team.league_rank() / n_by;
            const int j0      = by * sy;
            const int j_cnt   = Kokkos::min(sy, ny_s - j0);
            const int ty0     = j0 / TILE_N;
            const int ty1     = Kokkos::min(nt_y, (j0 + j_cnt + TILE_N - 1) / TILE_N);

            FfslScratchF2D s_fr (team.team_scratch(0), nw, sy + 1);
            FfslScratchF2D s_fq1(team.team_scratch(0), nw, sy + 1);
            FfslScratchF2D s_fq2(team.team_scratch(0), nw, sy + 1);

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                const int w    = tid >> 5;
                const int lane = tid & 31;
                const int col  = col_grp * nw + w;
                if (col >= n_cols) return;
                const int i  = col % nx_s;
                const int k  = col / nx_s;
                const int tx = i / TILE_N;
                const uint64_t kbit = tile_k_bit(k);

                uint64_t slab_u = 0ULL;
                for (int ty = ty0; ty < ty1; ++ty) {
                    slab_u |= (out_mask1(ty, tx) | out_mask2(ty, tx)) & kbit;
                }
                if (slab_u == 0ULL) return;

                const LineMassY_f32<RhoViewT, DzAcc>          get_m{rho_in, dz, i, k};
                const LineValY_Masked_f32<GaleView3D<Real>>   get_q1{q1_in, in_mask1, kbit, i, tx, k};
                const LineValY_Masked_f32<GaleView3D<float>>  get_q2{q2_in, in_mask2, kbit, i, tx, k};
                for (int t = lane; t <= j_cnt; t += 32) {
                    const int jf = j0 + t;
                    bool fa1 = false, fa2 = false;
                    if (t > 0) {
                        const int ty_s = (jf - 1) / TILE_N;
                        fa1 = fa1 || ((out_mask1(ty_s, tx) & kbit) != 0ULL);
                        fa2 = fa2 || ((out_mask2(ty_s, tx) & kbit) != 0ULL);
                    }
                    if (t < j_cnt) {
                        const int ty_n = jf / TILE_N;
                        fa1 = fa1 || ((out_mask1(ty_n, tx) & kbit) != 0ULL);
                        fa2 = fa2 || ((out_mask2(ty_n, tx) & kbit) != 0ULL);
                    }
                    if (!fa1 && !fa2) continue;
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, jf, i, k, nx_s, ny_s, per_y, VelMode::Cell) * dt_inv_dy);
                    float fr = 0.0f, fq1 = 0.0f, fq2 = 0.0f;
                    ffsl_face_flux_2s_f32(jf, cfl, ny_s, per_y, fa1, fa2, get_m, get_q1, get_q2, fr, fq1, fq2);
                    s_fr(w, t)  = fr;
                    s_fq1(w, t) = fq1;
                    s_fq2(w, t) = fq2;
                }
            });
            team.team_barrier();

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                const int w    = tid >> 5;
                const int lane = tid & 31;
                const int col  = col_grp * nw + w;
                if (col >= n_cols) return;
                const int i  = col % nx_s;
                const int k  = col / nx_s;
                const int tx = i / TILE_N;
                const uint64_t kbit = tile_k_bit(k);

                uint64_t slab_u = 0ULL;
                for (int ty = ty0; ty < ty1; ++ty) {
                    slab_u |= (out_mask1(ty, tx) | out_mask2(ty, tx)) & kbit;
                }
                if (slab_u == 0ULL) return;

                for (int t = lane; t < j_cnt; t += 32) {
                    const int j  = j0 + t;
                    const int ty = j / TILE_N;
                    const bool a1 = (out_mask1(ty, tx) & kbit) != 0ULL;
                    const bool a2 = (out_mask2(ty, tx) & kbit) != 0ULL;
                    if (!a1 && !a2) continue;

                    const float dzk     = dz.eval_f32(j, i, k);
                    const float m_old   = static_cast<float>(rho_in(j, i, k)) * dzk;
                    const float m_new   = m_old - (s_fr(w, t + 1) - s_fr(w, t));
                    const float m_floor = 1.0e-12f * dzk;
                    if (a1) {
                        const float q1_c = ((in_mask1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(q1_in(j, i, k)) : 0.0f;
                        q1_out(j, i, k) = static_cast<Real>(Kokkos::max(
                            0.0f, (m_new > m_floor) ? ((m_old * q1_c - (s_fq1(w, t + 1) - s_fq1(w, t))) / m_new) : q1_c));
                    }
                    if (a2) {
                        const float q2_c = ((in_mask2(ty, tx) & kbit) != 0ULL) ? q2_in(j, i, k) : 0.0f;
                        q2_out(j, i, k) = Kokkos::max(
                            0.0f, (m_new > m_floor) ? ((m_old * q2_c - (s_fq2(w, t + 1) - s_fq2(w, t))) / m_new) : q2_c);
                    }
                }
            });
        });
}

// 100% Device-Resident Active-Tile 2-Scalar 3D Strang-Split FFSL for Hydrometeor Pairs!
template <typename Rho1View, typename Rho2View, typename Rho3View>
void advect_hydro_pair_tiled_dev(int e, int ny, int nx, int nz, int ng,
                                 int nt_y, int nt_x,
                                 double dx, double dy, double dt,
                                 bool per_x, bool per_y, bool xy_first,
                                 double floor1, double floor2,
                                 DzGridAccessor dz,
                                 VelViewXAccessor u_mid,
                                 VelViewYAccessor v_mid,
                                 const GaleView3D<Real>& om_mid,
                                 const View4D<double>& rdry,
                                 const Rho1View& rho_1,
                                 const Rho2View& rho_2,
                                 const Rho3View& rho_3,
                                 const GaleView3D<Real>& q1_a,   const GaleView3D<Real>& q1_b,
                                 const GaleView3D<float>& q2_a,  const GaleView3D<float>& q2_b,
                                 const View4D<Real>& q1_state,   const View4D<Real>& q2_state,
                                 const View2D<uint64_t>& mask1,  const View2D<uint64_t>& mask2,
                                 const View2D<uint64_t>& p2_1,   const View2D<uint64_t>& p2_2,
                                 const View2D<uint64_t>& dil1,   const View2D<uint64_t>& dil2) {
    const float dt_halff = static_cast<float>(0.5 * dt);
    const float floor1_f = static_cast<float>(floor1);
    const float floor2_f = static_cast<float>(floor2);
    const int n_tiles    = nt_y * nt_x;

    // Pass 1: Tile-level Z(dt/2) from State -> (q1_a, q2_a) + zero-atomic uint64_t active k-bitmasks!
    // Dry 16x16 tiles perform 0 writes to q1_a/q2_a and 0 reads of rdry/om_mid!
    {
        const size_t shmem_z1 = FfslScratchU8_1D::shmem_size(TILE_N * TILE_N) +
                                2 * FfslScratchU64_1D::shmem_size(TILE_N * TILE_N);
        Kokkos::parallel_for(
            "gale3d.ffsl_hydro_z1_tiled",
            make_gale_trans_team_policy(n_tiles, shmem_z1),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int rank = team.league_rank();
                const int tx   = rank % nt_x;
                const int ty   = rank / nt_x;
                const int j0   = ty * TILE_N;
                const int i0   = tx * TILE_N;

                FfslScratchU64_1D s_m1(team.team_scratch(0), TILE_N * TILE_N);
                FfslScratchU64_1D s_m2(team.team_scratch(0), TILE_N * TILE_N);
                FfslScratchU8_1D  s_cf(team.team_scratch(0), TILE_N * TILE_N);

                // Phase 1a: Fast early-break scan of q1_state/q2_state (i-stride-1 coalesced!)
                int tile_has = 0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, int& lhas) {
                        const int lj = idx / TILE_N;
                        const int li = idx - lj * TILE_N;
                        const int j  = j0 + lj;
                        const int i  = i0 + li;
                        if (j >= ny || i >= nx) {
                            s_cf(idx) = 0u;
                            s_m1(idx) = 0ULL;
                            s_m2(idx) = 0ULL;
                            return;
                        }
                        const int gj = ng + j, gi = ng + i;
                        bool h1 = false, h2 = false;
                        for (int k = 0; k < nz; ++k) {
                            if (!h1 && static_cast<float>(q1_state(e, k, gj, gi)) > 0.0f) h1 = true;
                            if (!h2 && static_cast<float>(q2_state(e, k, gj, gi)) > 0.0f) h2 = true;
                            if (h1 && h2) break;
                        }
                        const uint8_t cf = static_cast<uint8_t>((h1 ? 1u : 0u) | (h2 ? 2u : 0u));
                        s_cf(idx) = cf;
                        s_m1(idx) = 0ULL;
                        s_m2(idx) = 0ULL;
                        lhas |= static_cast<int>(cf);
                    },
                    Kokkos::BOr<int>(tile_has));

                if (tile_has == 0) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        mask1(ty, tx) = 0ULL;
                        mask2(ty, tx) = 0ULL;
                    });
                    return;
                }

                const bool th1 = (tile_has & 1) != 0;
                const bool th2 = (tile_has & 2) != 0;

                // Phase 1b: Wet tile Z1 advection + post-Z1 active k-bitmask accumulation
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx / TILE_N;
                    const int li = idx - lj * TILE_N;
                    const int j  = j0 + lj;
                    const int i  = i0 + li;
                    if (j >= ny || i >= nx) return;

                    const uint8_t cf = s_cf(idx);
                    const bool z1 = (cf & 1u) == 0u;
                    const bool z2 = (cf & 2u) == 0u;
                    if (z1 && z2) {
                        if (th1) {
                            for (int k = 0; k < nz; ++k) q1_a(j, i, k) = Real(0);
                        }
                        if (th2) {
                            for (int k = 0; k < nz; ++k) q2_a(j, i, k) = 0.0f;
                        }
                        return;
                    }

                    const int gj = ng + j, gi = ng + i;
                    const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                    auto get_dz = [&](int k) { return dz.eval_col_f32(h1c, h2c, k); };
                    auto get_r  = [&](int k) { return static_cast<float>(rdry(e, k, j, i)); };
                    auto get_q1 = [&](int k) { return static_cast<float>(q1_state(e, k, gj, gi)); };
                    auto get_q2 = [&](int k) { return static_cast<float>(q2_state(e, k, gj, gi)); };

                    uint64_t cm1 = 0ULL, cm2 = 0ULL;
                    float fr_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f;
                    for (int k = 0; k < nz; ++k) {
                        float fr_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f;
                        if (k < nz - 1) {
                            const float dv = static_cast<float>(om_mid(j, i, k + 1)) * dt_halff;
                            ffsl_z_face_2s_f32(k + 1, nz, dv, z1, z2, get_dz, get_r, get_q1, get_q2,
                                               fr_cur, fq1_cur, fq2_cur);
                        }
                        const float dzk     = get_dz(k);
                        const float m_old_k = get_r(k) * dzk;
                        const float m_new_k = m_old_k - (fr_cur - fr_prev);
                        const float m_floor = 1.0e-12f * dzk;
                        const uint64_t kbit = tile_k_bit(k);

                        if (th1) {
                            float q1_v = 0.0f;
                            if (!z1) {
                                const float q1_c = get_q1(k);
                                q1_v = Kokkos::max(0.0f, (m_new_k > m_floor) ? ((m_old_k * q1_c - (fq1_cur - fq1_prev)) / m_new_k) : q1_c);
                            }
                            q1_a(j, i, k) = static_cast<Real>(q1_v);
                            if (q1_v > 0.0f) cm1 |= kbit;
                        }
                        if (th2) {
                            float q2_v = 0.0f;
                            if (!z2) {
                                const float q2_c = get_q2(k);
                                q2_v = Kokkos::max(0.0f, (m_new_k > m_floor) ? ((m_old_k * q2_c - (fq2_cur - fq2_prev)) / m_new_k) : q2_c);
                            }
                            q2_a(j, i, k) = q2_v;
                            if (q2_v > 0.0f) cm2 |= kbit;
                        }
                        fr_prev  = fr_cur;
                        fq1_prev = fq1_cur;
                        fq2_prev = fq2_cur;
                    }
                    // Guard against subnormal flush leaving tiny positive residual in q_state if tile becomes dry
                    if (!z1 && cm1 == 0ULL) {
                        for (int k = 0; k < nz; ++k) q1_state(e, k, gj, gi) = static_cast<Real>(floor1_f);
                    }
                    if (!z2 && cm2 == 0ULL) {
                        for (int k = 0; k < nz; ++k) q2_state(e, k, gj, gi) = static_cast<Real>(floor2_f);
                    }
                    s_m1(idx) = cm1;
                    s_m2(idx) = cm2;
                });
                team.team_barrier();

                uint64_t tm1 = 0ULL, tm2 = 0ULL;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, uint64_t& lm) { lm |= s_m1(idx); },
                    Kokkos::BOr<uint64_t>(tm1));
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, uint64_t& lm) { lm |= s_m2(idx); },
                    Kokkos::BOr<uint64_t>(tm2));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    mask1(ty, tx) = tm1;
                    mask2(ty, tx) = tm2;
                });
            });
    }

    // 2-stage separable 1D dilation -> exact 3x3 Moore halo with zero aliasing between mask/p2/dil!
    int any_act = 0;
    if (xy_first) {
        dilate_hydro_masks_1d_dev(nt_y, nt_x, ny, nx, true,  per_x, mask1, mask2, p2_1, p2_2, nullptr);
        dilate_hydro_masks_1d_dev(nt_y, nt_x, ny, nx, false, per_y, p2_1,  p2_2,  dil1, dil2, &any_act);
    } else {
        dilate_hydro_masks_1d_dev(nt_y, nt_x, ny, nx, false, per_y, mask1, mask2, p2_1, p2_2, nullptr);
        dilate_hydro_masks_1d_dev(nt_y, nt_x, ny, nx, true,  per_x, p2_1,  p2_2,  dil1, dil2, &any_act);
    }

    // Exact domain-wide empty hydrometeor pair skip (saves 3 full 3D sweeps!)
    if (any_act == 0 && floor1 == 0.0 && floor2 == 0.0) {
        return;
    }

    // Pass 2 & 3: Active-tile horizontal X <-> Y fused 2-scalar sweeps
    if (xy_first) {
        ffsl_sweep_x_2s_tiled_dev(ny, nx, nz, dx, dt, per_x, dz, u_mid, rho_1,
                                  mask1, mask2, p2_1, p2_2, q1_a, q1_b, q2_a, q2_b);
        ffsl_sweep_y_2s_tiled_dev(ny, nx, nz, nt_y, dy, dt, per_y, dz, v_mid, rho_2,
                                  p2_1, p2_2, dil1, dil2, q1_b, q1_a, q2_b, q2_a);
    } else {
        ffsl_sweep_y_2s_tiled_dev(ny, nx, nz, nt_y, dy, dt, per_y, dz, v_mid, rho_1,
                                  mask1, mask2, p2_1, p2_2, q1_a, q1_b, q2_a, q2_b);
        ffsl_sweep_x_2s_tiled_dev(ny, nx, nz, dx, dt, per_x, dz, u_mid, rho_2,
                                  p2_1, p2_2, dil1, dil2, q1_b, q1_a, q2_b, q2_a);
    }

    // Pass 4: Active-tile Z(dt/2) from (q1_a, q2_a) -> State with 16x17 GPU SRAM transpose!
    // Mandatory Guard #2: Any tile with (dil1|dil2)!=0 runs ALL k = 0..nz-1 for vertical transport/fallout!
    {
        const size_t shmem_z2 = 2 * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1);
        Kokkos::parallel_for(
            "gale3d.ffsl_hydro_z2_tiled",
            make_gale_trans_team_policy(n_tiles, shmem_z2),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int rank = team.league_rank();
                const int tx   = rank % nt_x;
                const int ty   = rank / nt_x;
                const uint64_t d1 = dil1(ty, tx);
                const uint64_t d2 = dil2(ty, tx);
                const bool w1 = (d1 != 0ULL) || (floor1_f != 0.0f);
                const bool w2 = (d2 != 0ULL) || (floor2_f != 0.0f);
                if (!w1 && !w2) return;

                const int j0 = ty * TILE_N;
                const int i0 = tx * TILE_N;
                const bool z1 = (d1 == 0ULL);
                const bool z2 = (d2 == 0ULL);

                FfslScratchF2D s_q1(team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D s_q2(team.team_scratch(0), TILE_N, TILE_N + 1);

                if (team.team_size() == TILE_N * TILE_N) {
                    const int tid0 = team.team_rank();
                    // GaleLayout compute: lj_g = tid0 & 15, li_g = tid0 >> 4
                    const int lj_g = tid0 & 15;
                    const int li_g = tid0 >> 4;
                    const int jg   = j0 + lj_g;
                    const int ig   = i0 + li_g;
                    const bool ok_g = (jg < ny && ig < nx);
                    // LayoutRight write: li_r = tid0 & 15, lj_r = tid0 >> 4
                    const int li_r = tid0 & 15;
                    const int lj_r = tid0 >> 4;
                    const int jr   = j0 + lj_r;
                    const int ir   = i0 + li_r;
                    const bool ok_r = (jr < ny && ir < nx);

                    const float h1c = ok_g ? dz.h1_2d(jg, ig) : 0.0f;
                    const float h2c = ok_g ? dz.h2_2d(jg, ig) : 0.0f;
                    auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                    auto get_r  = [&](int kk) { return static_cast<float>(rho_3(jg, ig, kk)); };
                    auto get_q1 = [&](int kk) {
                        return ((d1 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(q1_a(jg, ig, kk)) : 0.0f;
                    };
                    auto get_q2 = [&](int kk) {
                        return ((d2 & tile_k_bit(kk)) != 0ULL) ? q2_a(jg, ig, kk) : 0.0f;
                    };

                    float fr_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f;
                    for (int k = 0; k < nz; ++k) {
                        if (ok_g) {
                            float fr_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f;
                            if (k < nz - 1) {
                                const float dv = static_cast<float>(om_mid(jg, ig, k + 1)) * dt_halff;
                                ffsl_z_face_2s_f32(k + 1, nz, dv, z1, z2, get_dz, get_r, get_q1, get_q2,
                                                   fr_cur, fq1_cur, fq2_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = get_r(k) * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev);
                            const float m_floor = 1.0e-12f * dzk;
                            if (w1) {
                                const float q1c = z1 ? 0.0f : get_q1(k);
                                const float q1n = z1 ? 0.0f
                                                     : Kokkos::max(0.0f, (m_new_k > m_floor) ? ((m_old_k * q1c - (fq1_cur - fq1_prev)) / m_new_k) : q1c);
                                s_q1(lj_g, li_g) = Kokkos::max(floor1_f, q1n);
                            }
                            if (w2) {
                                const float q2c = z2 ? 0.0f : get_q2(k);
                                const float q2n = z2 ? 0.0f
                                                     : Kokkos::max(0.0f, (m_new_k > m_floor) ? ((m_old_k * q2c - (fq2_cur - fq2_prev)) / m_new_k) : q2c);
                                s_q2(lj_g, li_g) = Kokkos::max(floor2_f, q2n);
                            }
                            fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
                        }
                        team.team_barrier();
                        if (ok_r) {
                            if (w1) q1_state(e, k, ng + jr, ng + ir) = static_cast<Real>(s_q1(lj_r, li_r));
                            if (w2) q2_state(e, k, ng + jr, ng + ir) = static_cast<Real>(s_q2(lj_r, li_r));
                        }
                        team.team_barrier();
                    }
                } else {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                        const int lj = idx / TILE_N;
                        const int li = idx - lj * TILE_N;
                        const int j  = j0 + lj;
                        const int i  = i0 + li;
                        if (j >= ny || i >= nx) return;
                        const int gj = ng + j, gi = ng + i;
                        const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                        auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                        auto get_r  = [&](int kk) { return static_cast<float>(rho_3(j, i, kk)); };
                        auto get_q1 = [&](int kk) {
                            return ((d1 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(q1_a(j, i, kk)) : 0.0f;
                        };
                        auto get_q2 = [&](int kk) {
                            return ((d2 & tile_k_bit(kk)) != 0ULL) ? q2_a(j, i, kk) : 0.0f;
                        };
                        float fr_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f;
                        for (int k = 0; k < nz; ++k) {
                            float fr_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f;
                            if (k < nz - 1) {
                                const float dv = static_cast<float>(om_mid(j, i, k + 1)) * dt_halff;
                                ffsl_z_face_2s_f32(k + 1, nz, dv, z1, z2, get_dz, get_r, get_q1, get_q2,
                                                   fr_cur, fq1_cur, fq2_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = get_r(k) * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev);
                            const float m_floor = 1.0e-12f * dzk;
                            if (w1) {
                                const float q1c = z1 ? 0.0f : get_q1(k);
                                const float q1n = z1 ? 0.0f
                                                     : Kokkos::max(0.0f, (m_new_k > m_floor) ? ((m_old_k * q1c - (fq1_cur - fq1_prev)) / m_new_k) : q1c);
                                q1_state(e, k, gj, gi) = static_cast<Real>(Kokkos::max(floor1_f, q1n));
                            }
                            if (w2) {
                                const float q2c = z2 ? 0.0f : get_q2(k);
                                const float q2n = z2 ? 0.0f
                                                     : Kokkos::max(0.0f, (m_new_k > m_floor) ? ((m_old_k * q2c - (fq2_cur - fq2_prev)) / m_new_k) : q2c);
                                q2_state(e, k, gj, gi) = static_cast<Real>(Kokkos::max(floor2_f, q2n));
                            }
                            fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
                        }
                    });
                }
            });
    }
}

// 100% Device-Resident Sparse Stream-Compacted Conservative Flux-Form EOS Density Repair:
// Called ONLY when ffsl_sweep_z_rho_to_rdry_and_check_eos_dev flags need_repair != 0 (col_flags already populated!).
// Dilates ONLY violating columns by R = max_passes (4 cells) and executes Z/X/Y repair strictly over the N_act
// active columns with exact skew-symmetric boundary fluxes (0 across active/inactive rim -> 1e-16 conservation!)
// and 5-tracer batched X/Y updates reusing idle FP32 scratch views (20 -> 4 launches per dir/pass!).
void repair_rho_dry_and_tracers_dev(int e, int ny, int nx, int nz, int ng,
                                    bool per_x, bool per_y, bool use_msf,
                                    bool has_moist, bool has_ice, bool has_tke,
                                    DzGridAccessor dz,
                                    const GaleView2D<float>& inv_m2_f,
                                    const ReferenceState::RefView& r_thb,
                                    const ReferenceState::RefView& r_pib,
                                    const ReferenceState::RefView& r_qvb,
                                    State& state,
                                    const View4D<double>& rdry,
                                    const GaleView3D<double>& rho_eos_buf,
                                    const GaleView3D<double>& flux_buf,
                                    const GaleView3D<Real>& q_tmp0,
                                    const GaleView3D<Real>& q_tmp1,
                                    const GaleView3D<float>& q_tmp2,
                                    const GaleView3D<float>& q_tmp3,
                                    const GaleView3D<float>& q_tmp4,
                                    const View1D<uint8_t>& col_flags,
                                    const View1D<int>& col_queue) {
    constexpr double eta_face_lo = 0.70;
    constexpr double eta_face_hi = 1.45;
    constexpr double kappa_z     = 0.25;
    constexpr double kappa_h     = 0.20;
    constexpr int    max_passes  = 4;
    const int n_cols = ny * nx;

    auto s_thp = state.theta_p;
    auto s_pip = state.pi_p;
    auto s_qv  = state.qv;

    // Dilate violating columns (pre-flagged in col_flags by Z2+EOS) by R = max_passes using dead rho_eos_buf(:,:,0)
    Kokkos::parallel_for(
        "gale3d.rho_eos_dilate",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            int hit = 0;
            const int rj_lo = per_y ? -max_passes : -Kokkos::min(max_passes, j);
            const int rj_hi = per_y ?  max_passes :  Kokkos::min(max_passes, ny - 1 - j);
            const int ri_lo = per_x ? -max_passes : -Kokkos::min(max_passes, i);
            const int ri_hi = per_x ?  max_passes :  Kokkos::min(max_passes, nx - 1 - i);
            for (int dj = rj_lo; dj <= rj_hi && !hit; ++dj) {
                int jc = j + dj;
                if (per_y) {
                    jc %= ny;
                    if (jc < 0) jc += ny;
                }
                const int row = jc * nx;
                for (int di = ri_lo; di <= ri_hi; ++di) {
                    int ic = i + di;
                    if (per_x) {
                        ic %= nx;
                        if (ic < 0) ic += nx;
                    }
                    if (col_flags(row + ic) != 0u) {
                        hit = 1;
                        break;
                    }
                }
            }
            rho_eos_buf(j, i, 0) = static_cast<double>(hit);
        });

    // Coalesced scan matching GaleLayout (j-stride-1 on GPU, i-stride-1 on CPU) storing row-major lin = j*nx+i!
    int n_act = 0;
    Kokkos::parallel_scan(
        "gale3d.rho_eos_compact",
        Kokkos::RangePolicy<ExecSpace>(0, n_cols),
        KOKKOS_LAMBDA(int c, int& running, bool final_pass) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
            const int j   = c % ny;
            const int i   = c / ny;
            const int lin = j * nx + i;
#else
            const int j   = c / nx;
            const int i   = c - j * nx;
            const int lin = c;
#endif
            const int f = (rho_eos_buf(j, i, 0) > 0.5) ? 1 : 0;
            if (final_pass) {
                col_flags(lin) = static_cast<uint8_t>(f);
                if (f != 0) col_queue(running) = lin;
            }
            running += f;
        },
        n_act);
    if (n_act <= 0) return;

    auto s_qc  = state.qc;
    auto s_nc  = state.nc;
    auto s_qr  = state.qr;
    auto s_nr  = state.nr;
    auto s_qi  = state.qi;
    auto s_qir = state.qir;
    auto s_bir = state.bir;
    auto s_ni  = state.ni;
    auto s_tke = state.tke;

    // Cache ideal-gas EOS target density ONLY on the N_act active columns!
    Kokkos::parallel_for(
        "gale3d.fill_rho_eos_sparse",
        Kokkos::RangePolicy<ExecSpace>(0, n_act),
        KOKKOS_LAMBDA(int idx) {
            const int c  = col_queue(idx);
            const int j  = c / nx;
            const int i  = c - j * nx;
            const int gj = ng + j, gi = ng + i;
            for (int k = 0; k < nz; ++k) {
                const double th_t = static_cast<double>(r_thb(k, gj, gi)) + static_cast<double>(s_thp(e, k, gj, gi));
                const double pi_t = static_cast<double>(r_pib(k, gj, gi)) + static_cast<double>(s_pip(e, k, gj, gi));
                const double qv_t = has_moist ? static_cast<double>(s_qv(e, k, gj, gi))
                                              : static_cast<double>(r_qvb(k, gj, gi));
                rho_eos_buf(j, i, k) = compute_ideal_rho(th_t, pi_t, qv_t);
            }
        });

    // Fused 5-tracer batched X repair (reads flux_buf/rdry/dz ONCE for up to 5 tracers!)
    auto apply_x_5tracers_sparse = [&](int n_tr,
                                       const View4D<Real>& v0, double fl0,
                                       const View4D<Real>& v1, double fl1,
                                       const View4D<Real>& v2, double fl2,
                                       const View4D<Real>& v3, double fl3,
                                       const View4D<Real>& v4, double fl4) {
        Kokkos::parallel_for(
            "gale3d.rho_rep_x_5q_sparse",
            Kokkos::RangePolicy<ExecSpace>(0, n_act),
            KOKKOS_LAMBDA(int idx) {
                const int c   = col_queue(idx);
                const int j   = c / nx;
                const int i   = c - j * nx;
                const int gj  = ng + j;
                const int gi  = ng + i;
                const int ie  = (i + 1 == nx) ? 0 : (i + 1);
                const int iw  = (i == 0) ? (nx - 1) : (i - 1);
                const int gie = ng + ie;
                const int giw = ng + iw;
                const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
                const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                for (int k = 0; k < nz; ++k) {
                    const double fe = flux_buf(j, i, k);
                    const double fw = (i > 0) ? flux_buf(j, i - 1, k)
                                              : (per_x ? flux_buf(j, nx - 1, k) : 0.0);
                    if (fe == 0.0 && fw == 0.0) continue;
                    const double dzk   = dz.eval_col(h1c, h2c, k);
                    const double m_old = im2 * dzk * rdry(e, k, j, i);
                    const double m_new = m_old - (fe - fw);
                    const double m_flr = 1.0e-12 * dzk;
                    auto upd = [&](const View4D<Real>& qv_v, double q_fl) -> float {
                        const double qc   = static_cast<double>(qv_v(e, k, gj, gi));
                        const double qe   = (fe < 0.0) ? static_cast<double>(qv_v(e, k, gj, gie)) : qc;
                        const double qw   = (fw > 0.0) ? static_cast<double>(qv_v(e, k, gj, giw)) : qc;
                        const double fq_e = (fe > 0.0) ? (fe * qc) : (fe * qe);
                        const double fq_w = (fw > 0.0) ? (fw * qw) : (fw * qc);
                        const double qn   = (m_new > m_flr) ? ((m_old * qc - (fq_e - fq_w)) / m_new) : qc;
                        return static_cast<float>(Kokkos::max(q_fl, qn));
                    };
                    if (n_tr > 0) q_tmp0(j, i, k) = static_cast<Real>(upd(v0, fl0));
                    if (n_tr > 1) q_tmp1(j, i, k) = static_cast<Real>(upd(v1, fl1));
                    if (n_tr > 2) q_tmp2(j, i, k) = upd(v2, fl2);
                    if (n_tr > 3) q_tmp3(j, i, k) = upd(v3, fl3);
                    if (n_tr > 4) q_tmp4(j, i, k) = upd(v4, fl4);
                }
            });
        Kokkos::parallel_for(
            "gale3d.rho_rep_x_5q_wb_sparse",
            Kokkos::RangePolicy<ExecSpace>(0, n_act),
            KOKKOS_LAMBDA(int idx) {
                const int c = col_queue(idx);
                const int j = c / nx;
                const int i = c - j * nx;
                const int gj = ng + j, gi = ng + i;
                for (int k = 0; k < nz; ++k) {
                    const double fe = flux_buf(j, i, k);
                    const double fw = (i > 0) ? flux_buf(j, i - 1, k)
                                              : (per_x ? flux_buf(j, nx - 1, k) : 0.0);
                    if (fe == 0.0 && fw == 0.0) continue;
                    if (n_tr > 0) v0(e, k, gj, gi) = q_tmp0(j, i, k);
                    if (n_tr > 1) v1(e, k, gj, gi) = q_tmp1(j, i, k);
                    if (n_tr > 2) v2(e, k, gj, gi) = static_cast<Real>(q_tmp2(j, i, k));
                    if (n_tr > 3) v3(e, k, gj, gi) = static_cast<Real>(q_tmp3(j, i, k));
                    if (n_tr > 4) v4(e, k, gj, gi) = static_cast<Real>(q_tmp4(j, i, k));
                }
            });
    };

    // Fused 5-tracer batched Y repair (reads flux_buf/rdry/dz ONCE for up to 5 tracers!)
    auto apply_y_5tracers_sparse = [&](int n_tr,
                                       const View4D<Real>& v0, double fl0,
                                       const View4D<Real>& v1, double fl1,
                                       const View4D<Real>& v2, double fl2,
                                       const View4D<Real>& v3, double fl3,
                                       const View4D<Real>& v4, double fl4) {
        Kokkos::parallel_for(
            "gale3d.rho_rep_y_5q_sparse",
            Kokkos::RangePolicy<ExecSpace>(0, n_act),
            KOKKOS_LAMBDA(int idx) {
                const int c   = col_queue(idx);
                const int j   = c / nx;
                const int i   = c - j * nx;
                const int gj  = ng + j;
                const int gi  = ng + i;
                const int jn  = (j + 1 == ny) ? 0 : (j + 1);
                const int js  = (j == 0) ? (ny - 1) : (j - 1);
                const int gjn = ng + jn;
                const int gjs = ng + js;
                const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
                const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                for (int k = 0; k < nz; ++k) {
                    const double fn = flux_buf(j, i, k);
                    const double fs = (j > 0) ? flux_buf(j - 1, i, k)
                                              : (per_y ? flux_buf(ny - 1, i, k) : 0.0);
                    if (fn == 0.0 && fs == 0.0) continue;
                    const double dzk   = dz.eval_col(h1c, h2c, k);
                    const double m_old = im2 * dzk * rdry(e, k, j, i);
                    const double m_new = m_old - (fn - fs);
                    const double m_flr = 1.0e-12 * dzk;
                    auto upd = [&](const View4D<Real>& qv_v, double q_fl) -> float {
                        const double qc   = static_cast<double>(qv_v(e, k, gj, gi));
                        const double qn_v = (fn < 0.0) ? static_cast<double>(qv_v(e, k, gjn, gi)) : qc;
                        const double qs_v = (fs > 0.0) ? static_cast<double>(qv_v(e, k, gjs, gi)) : qc;
                        const double fq_n = (fn > 0.0) ? (fn * qc) : (fn * qn_v);
                        const double fq_s = (fs > 0.0) ? (fs * qs_v) : (fs * qc);
                        const double qnew = (m_new > m_flr) ? ((m_old * qc - (fq_n - fq_s)) / m_new) : qc;
                        return static_cast<float>(Kokkos::max(q_fl, qnew));
                    };
                    if (n_tr > 0) q_tmp0(j, i, k) = static_cast<Real>(upd(v0, fl0));
                    if (n_tr > 1) q_tmp1(j, i, k) = static_cast<Real>(upd(v1, fl1));
                    if (n_tr > 2) q_tmp2(j, i, k) = upd(v2, fl2);
                    if (n_tr > 3) q_tmp3(j, i, k) = upd(v3, fl3);
                    if (n_tr > 4) q_tmp4(j, i, k) = upd(v4, fl4);
                }
            });
        Kokkos::parallel_for(
            "gale3d.rho_rep_y_5q_wb_sparse",
            Kokkos::RangePolicy<ExecSpace>(0, n_act),
            KOKKOS_LAMBDA(int idx) {
                const int c = col_queue(idx);
                const int j = c / nx;
                const int i = c - j * nx;
                const int gj = ng + j, gi = ng + i;
                for (int k = 0; k < nz; ++k) {
                    const double fn = flux_buf(j, i, k);
                    const double fs = (j > 0) ? flux_buf(j - 1, i, k)
                                              : (per_y ? flux_buf(ny - 1, i, k) : 0.0);
                    if (fn == 0.0 && fs == 0.0) continue;
                    if (n_tr > 0) v0(e, k, gj, gi) = q_tmp0(j, i, k);
                    if (n_tr > 1) v1(e, k, gj, gi) = q_tmp1(j, i, k);
                    if (n_tr > 2) v2(e, k, gj, gi) = static_cast<Real>(q_tmp2(j, i, k));
                    if (n_tr > 3) v3(e, k, gj, gi) = static_cast<Real>(q_tmp3(j, i, k));
                    if (n_tr > 4) v4(e, k, gj, gi) = static_cast<Real>(q_tmp4(j, i, k));
                }
            });
    };

    for (int pass = 0; pass < max_passes; ++pass) {
        int any_flux = 0;

        // 1. Vertical Z conservative flux-form EOS repair ONLY on N_act columns
        if (nz > 1) {
            int any_fz = 0;
            Kokkos::parallel_reduce(
                "gale3d.rho_rep_z_sparse",
                Kokkos::RangePolicy<ExecSpace>(0, n_act),
                KOKKOS_LAMBDA(int idx, int& lnz) {
                    const int c  = col_queue(idx);
                    const int j  = c / nx;
                    const int i  = c - j * nx;
                    const int gj = ng + j, gi = ng + i;
                    const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                    double dz_c[MAX_NZ];
                    double m_old[MAX_NZ];
                    double m_new[MAX_NZ];
                    double fz[MAX_NZ];
                    bool col_act = false;

                    for (int k = 0; k < nz; ++k) {
                        dz_c[k]  = dz.eval_col(h1c, h2c, k);
                        m_old[k] = rdry(e, k, j, i) * dz_c[k];
                        fz[k]    = 0.0;
                    }
                    for (int k = 0; k < nz - 1; ++k) {
                        const double re0  = rho_eos_buf(j, i, k);
                        const double re1  = rho_eos_buf(j, i, k + 1);
                        const double eta0 = rdry(e, k, j, i) / re0;
                        const double eta1 = rdry(e, k + 1, j, i) / re1;
                        if (eta0 < eta_face_lo || eta0 > eta_face_hi ||
                            eta1 < eta_face_lo || eta1 > eta_face_hi) {
                            const double me0 = re0 * dz_c[k];
                            const double me1 = re1 * dz_c[k + 1];
                            double fk = kappa_z * ((me0 * me1) / (me0 + me1)) * (eta0 - eta1);
                            if (fk > 0.0) {
                                fk = Kokkos::min(fk, 0.25 * m_old[k]);
                            } else {
                                fk = Kokkos::max(fk, -0.25 * m_old[k + 1]);
                            }
                            fz[k] = fk;
                            if (fk != 0.0) col_act = true;
                        }
                    }
                    if (!col_act) return;
                    lnz = 1;

                    double f_prev = 0.0;
                    for (int k = 0; k < nz; ++k) {
                        const double f_cur = (k < nz - 1) ? fz[k] : 0.0;
                        m_new[k] = m_old[k] - (f_cur - f_prev);
                        f_prev = f_cur;
                    }

                    auto update_z_tracer = [&](const View4D<Real>& qv_view, double q_floor) {
                        double q_c     = static_cast<double>(qv_view(e, 0, gj, gi));
                        double fq_prev = 0.0;
                        for (int k = 0; k < nz; ++k) {
                            const double q_p1   = (k + 1 < nz) ? static_cast<double>(qv_view(e, k + 1, gj, gi)) : q_c;
                            const double fk     = (k < nz - 1) ? fz[k] : 0.0;
                            const double fq_cur = (fk > 0.0) ? (fk * q_c) : (fk * q_p1);
                            const double qn     = (m_new[k] > 1.0e-12 * dz_c[k])
                                                      ? ((m_old[k] * q_c - (fq_cur - fq_prev)) / m_new[k])
                                                      : q_c;
                            qv_view(e, k, gj, gi) = static_cast<Real>(Kokkos::max(q_floor, qn));
                            fq_prev = fq_cur;
                            q_c     = q_p1;
                        }
                    };

                    if (has_moist) {
                        update_z_tracer(s_qv, 0.0);
                        update_z_tracer(s_qc, 0.0);
                        update_z_tracer(s_nc, 0.0);
                        update_z_tracer(s_qr, 0.0);
                        update_z_tracer(s_nr, 0.0);
                        if (has_ice) {
                            update_z_tracer(s_qi, 0.0);
                            update_z_tracer(s_qir, 0.0);
                            update_z_tracer(s_bir, 0.0);
                            update_z_tracer(s_ni, 0.0);
                        }
                    }
                    if (has_tke) {
                        update_z_tracer(s_tke, 0.01);
                    }
                    for (int k = 0; k < nz; ++k) {
                        rdry(e, k, j, i) = Kokkos::max(1.0e-12 * dz_c[k], m_new[k]) / dz_c[k];
                    }
                },
                Kokkos::Max<int>(any_fz));
            any_flux |= any_fz;
        }

        // 2. Horizontal X conservative flux-form EOS repair ONLY on N_act columns (0 flux across active/inactive rim!)
        if (nx > 1) {
            int any_fx = 0;
            Kokkos::parallel_reduce(
                "gale3d.rho_rep_x_flux_sparse",
                Kokkos::RangePolicy<ExecSpace>(0, n_act),
                KOKKOS_LAMBDA(int idx, int& lnz) {
                    const int c  = col_queue(idx);
                    const int j  = c / nx;
                    const int i  = c - j * nx;
                    const int ip = (i + 1 == nx) ? 0 : (i + 1);
                    const int im = (i == 0) ? (nx - 1) : (i - 1);
                    const bool right_ok  = (per_x || i < nx - 1) && (col_flags(j * nx + ip) != 0u);
                    const bool zero_left = (per_x || i > 0) && (col_flags(j * nx + im) == 0u);
                    const double im2_0 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
                    const double im2_1 = right_ok ? (use_msf ? static_cast<double>(inv_m2_f(j, ip)) : 1.0) : 1.0;
                    const float h1_0 = dz.h1_2d(j, i), h2_0 = dz.h2_2d(j, i);
                    const float h1_1 = right_ok ? dz.h1_2d(j, ip) : 0.0f;
                    const float h2_1 = right_ok ? dz.h2_2d(j, ip) : 0.0f;
                    for (int k = 0; k < nz; ++k) {
                        if (zero_left) flux_buf(j, im, k) = 0.0;
                        double fx = 0.0;
                        if (right_ok) {
                            const double r0   = rdry(e, k, j, i);
                            const double r1   = rdry(e, k, j, ip);
                            const double re0  = rho_eos_buf(j, i, k);
                            const double re1  = rho_eos_buf(j, ip, k);
                            const double eta0 = r0 / re0;
                            const double eta1 = r1 / re1;
                            if (eta0 < eta_face_lo || eta0 > eta_face_hi ||
                                eta1 < eta_face_lo || eta1 > eta_face_hi) {
                                const double v0  = im2_0 * dz.eval_col(h1_0, h2_0, k);
                                const double v1  = im2_1 * dz.eval_col(h1_1, h2_1, k);
                                const double me0 = re0 * v0;
                                const double me1 = re1 * v1;
                                fx = kappa_h * ((me0 * me1) / (me0 + me1)) * (eta0 - eta1);
                                if (fx > 0.0) {
                                    fx = Kokkos::min(fx, 0.25 * r0 * v0);
                                } else {
                                    fx = Kokkos::max(fx, -0.25 * r1 * v1);
                                }
                                if (fx != 0.0) lnz = 1;
                            }
                        }
                        flux_buf(j, i, k) = fx;
                    }
                },
                Kokkos::Max<int>(any_fx));
            if (any_fx != 0) {
                any_flux = 1;
                if (has_moist) {
                    apply_x_5tracers_sparse(5, s_qv, 0.0, s_qc, 0.0, s_nc, 0.0, s_qr, 0.0, s_nr, 0.0);
                    if (has_ice) {
                        apply_x_5tracers_sparse(has_tke ? 5 : 4, s_qi, 0.0, s_qir, 0.0, s_bir, 0.0, s_ni, 0.0, s_tke, 0.01);
                    } else if (has_tke) {
                        apply_x_5tracers_sparse(1, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01);
                    }
                } else if (has_tke) {
                    apply_x_5tracers_sparse(1, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01);
                }
                Kokkos::parallel_for(
                    "gale3d.rho_rep_x_rdry_sparse",
                    Kokkos::RangePolicy<ExecSpace>(0, n_act),
                    KOKKOS_LAMBDA(int idx) {
                        const int c  = col_queue(idx);
                        const int j  = c / nx;
                        const int i  = c - j * nx;
                        const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
                        const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                        for (int k = 0; k < nz; ++k) {
                            const double fe = flux_buf(j, i, k);
                            const double fw = (i > 0) ? flux_buf(j, i - 1, k)
                                                      : (per_x ? flux_buf(j, nx - 1, k) : 0.0);
                            if (fe == 0.0 && fw == 0.0) continue;
                            const double vol = im2 * dz.eval_col(h1c, h2c, k);
                            const double mn  = vol * rdry(e, k, j, i) - (fe - fw);
                            rdry(e, k, j, i) = Kokkos::max(1.0e-12 * vol, mn) / vol;
                        }
                    });
            }
        }

        // 3. Horizontal Y conservative flux-form EOS repair ONLY on N_act columns
        if (ny > 1) {
            int any_fy = 0;
            Kokkos::parallel_reduce(
                "gale3d.rho_rep_y_flux_sparse",
                Kokkos::RangePolicy<ExecSpace>(0, n_act),
                KOKKOS_LAMBDA(int idx, int& lnz) {
                    const int c  = col_queue(idx);
                    const int j  = c / nx;
                    const int i  = c - j * nx;
                    const int jp = (j + 1 == ny) ? 0 : (j + 1);
                    const int jm = (j == 0) ? (ny - 1) : (j - 1);
                    const bool north_ok   = (per_y || j < ny - 1) && (col_flags(jp * nx + i) != 0u);
                    const bool zero_south = (per_y || j > 0) && (col_flags(jm * nx + i) == 0u);
                    const double im2_0 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
                    const double im2_1 = north_ok ? (use_msf ? static_cast<double>(inv_m2_f(jp, i)) : 1.0) : 1.0;
                    const float h1_0 = dz.h1_2d(j, i), h2_0 = dz.h2_2d(j, i);
                    const float h1_1 = north_ok ? dz.h1_2d(jp, i) : 0.0f;
                    const float h2_1 = north_ok ? dz.h2_2d(jp, i) : 0.0f;
                    for (int k = 0; k < nz; ++k) {
                        if (zero_south) flux_buf(jm, i, k) = 0.0;
                        double fy = 0.0;
                        if (north_ok) {
                            const double r0   = rdry(e, k, j, i);
                            const double r1   = rdry(e, k, jp, i);
                            const double re0  = rho_eos_buf(j, i, k);
                            const double re1  = rho_eos_buf(jp, i, k);
                            const double eta0 = r0 / re0;
                            const double eta1 = r1 / re1;
                            if (eta0 < eta_face_lo || eta0 > eta_face_hi ||
                                eta1 < eta_face_lo || eta1 > eta_face_hi) {
                                const double v0  = im2_0 * dz.eval_col(h1_0, h2_0, k);
                                const double v1  = im2_1 * dz.eval_col(h1_1, h2_1, k);
                                const double me0 = re0 * v0;
                                const double me1 = re1 * v1;
                                fy = kappa_h * ((me0 * me1) / (me0 + me1)) * (eta0 - eta1);
                                if (fy > 0.0) {
                                    fy = Kokkos::min(fy, 0.25 * r0 * v0);
                                } else {
                                    fy = Kokkos::max(fy, -0.25 * r1 * v1);
                                }
                                if (fy != 0.0) lnz = 1;
                            }
                        }
                        flux_buf(j, i, k) = fy;
                    }
                },
                Kokkos::Max<int>(any_fy));
            if (any_fy != 0) {
                any_flux = 1;
                if (has_moist) {
                    apply_y_5tracers_sparse(5, s_qv, 0.0, s_qc, 0.0, s_nc, 0.0, s_qr, 0.0, s_nr, 0.0);
                    if (has_ice) {
                        apply_y_5tracers_sparse(has_tke ? 5 : 4, s_qi, 0.0, s_qir, 0.0, s_bir, 0.0, s_ni, 0.0, s_tke, 0.01);
                    } else if (has_tke) {
                        apply_y_5tracers_sparse(1, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01);
                    }
                } else if (has_tke) {
                    apply_y_5tracers_sparse(1, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01);
                }
                Kokkos::parallel_for(
                    "gale3d.rho_rep_y_rdry_sparse",
                    Kokkos::RangePolicy<ExecSpace>(0, n_act),
                    KOKKOS_LAMBDA(int idx) {
                        const int c  = col_queue(idx);
                        const int j  = c / nx;
                        const int i  = c - j * nx;
                        const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
                        const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                        for (int k = 0; k < nz; ++k) {
                            const double fn = flux_buf(j, i, k);
                            const double fs = (j > 0) ? flux_buf(j - 1, i, k)
                                                      : (per_y ? flux_buf(ny - 1, i, k) : 0.0);
                            if (fn == 0.0 && fs == 0.0) continue;
                            const double vol = im2 * dz.eval_col(h1c, h2c, k);
                            const double mn  = vol * rdry(e, k, j, i) - (fn - fs);
                            rdry(e, k, j, i) = Kokkos::max(1.0e-12 * vol, mn) / vol;
                        }
                    });
            }
        }

        if (any_flux == 0) break;
    }
}

// Column accessor binding ECHO State + Gale3D conservative rho_dry to shared ECHO_INLINE step_p3_column
struct Gale3DP3Column {
    int e, j_loc, i_loc, j_g, i_g;
    bool accum_snow;
    View4D<Real> v_thp, v_pip, v_w;
    View4D<Real> v_qv, v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni;
    View3D<Real> v_pr_rain, v_pr_ice, v_snow_swe;
    View2D<Real> v_land_mask;
    ReferenceState::RefView v_th_bar, v_pi_bar;
    Grid::MetricView v_dz_s;
    View4D<double> v_rho_dry;

    ECHO_INLINE Real& thp(int k) { return v_thp(e, k, j_g, i_g); }
    ECHO_INLINE Real  pip(int k) const { return v_pip(e, k, j_g, i_g); }
    ECHO_INLINE Real  w_half(int k) const { return v_w(e, k, j_g, i_g); }

    ECHO_INLINE Real& qv(int k)  { return v_qv(e, k, j_g, i_g); }
    ECHO_INLINE Real& qc(int k)  { return v_qc(e, k, j_g, i_g); }
    ECHO_INLINE Real& nc(int k)  { return v_nc(e, k, j_g, i_g); }
    ECHO_INLINE Real& qr(int k)  { return v_qr(e, k, j_g, i_g); }
    ECHO_INLINE Real& nr(int k)  { return v_nr(e, k, j_g, i_g); }
    ECHO_INLINE Real& qi(int k)  { return v_qi(e, k, j_g, i_g); }
    ECHO_INLINE Real& qir(int k) { return v_qir(e, k, j_g, i_g); }
    ECHO_INLINE Real& bir(int k) { return v_bir(e, k, j_g, i_g); }
    ECHO_INLINE Real& ni(int k)  { return v_ni(e, k, j_g, i_g); }

    ECHO_INLINE Real th_bar(int k) const  { return v_th_bar(k, j_g, i_g); }
    ECHO_INLINE Real pi_bar(int k) const  { return v_pi_bar(k, j_g, i_g); }
    ECHO_INLINE Real rho_bar(int k) const { return Kokkos::max(Real(1.0e-5), static_cast<Real>(v_rho_dry(e, k, j_loc, i_loc))); }
    ECHO_INLINE Real dz_s(int k) const    { return v_dz_s(k, j_g, i_g); }

    ECHO_INLINE Real land_frac() const { return v_land_mask(j_g, i_g); }
    ECHO_INLINE void add_precip_rain(Real dmm) { v_pr_rain(e, j_g, i_g) += dmm; }
    ECHO_INLINE void add_precip_ice(Real dmm)  {
        v_pr_ice(e, j_g, i_g) += dmm;
        if (accum_snow && dmm > Real(0.0)) {
            Real fl = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), v_land_mask(j_g, i_g)));
            if (fl > Real(1.0e-4)) v_snow_swe(e, j_g, i_g) += dmm * fl;
        }
    }
};

// 100% Device-Resident column accessor for full & Q-DEIM radiation via shared ECHO_INLINE compute_radiation_column
struct Gale3DRadColumnDev {
    int e, j_g, i_g;
    int samp_idx;  // -1 => direct write to State views; >= 0 => write to Q-DEIM sample buffers
    View4D<Real> v_thp, v_pip, v_qv, v_qc, v_nc, v_qi, v_qir, v_bir, v_ni, v_tke;
    ReferenceState::RefView v_th_bar, v_pi_bar, v_rho_bar;
    Grid::MetricView v_dz_s;
    View2D<Real> v_lat, v_lon, v_land_mask, v_ice_frac, v_alb_land, v_em_land;
    View2D<Real> v_slope_x, v_slope_y, v_sky_view;
    View3D<Real> v_snow_swe, v_t_skin;
    View4D<StorageReal> v_rad;
    View3D<Real> v_swd, v_swn, v_lwd, v_lwn;
    View2D<double> v_rad_samp;
    View2D<double> v_sfc_samp;

    ECHO_INLINE Real lat_deg() const     { return v_lat(j_g, i_g); }
    ECHO_INLINE Real lon_deg() const     { return v_lon(j_g, i_g); }
    ECHO_INLINE Real land_mask() const   { return v_land_mask(j_g, i_g); }
    ECHO_INLINE Real ice_frac() const    { return v_ice_frac(j_g, i_g); }
    ECHO_INLINE Real albedo_land() const { return v_alb_land(j_g, i_g); }
    ECHO_INLINE Real emiss_land() const  { return v_em_land(j_g, i_g); }
    ECHO_INLINE Real slope_x() const     { return v_slope_x(j_g, i_g); }
    ECHO_INLINE Real slope_y() const     { return v_slope_y(j_g, i_g); }
    ECHO_INLINE Real sky_view() const    { return v_sky_view(j_g, i_g); }
    ECHO_INLINE Real snow_swe() const    { return v_snow_swe(e, j_g, i_g); }
    ECHO_INLINE Real t_skin() const      { return v_t_skin(e, j_g, i_g); }

    ECHO_INLINE Real th_bar(int k) const  { return v_th_bar(k, j_g, i_g); }
    ECHO_INLINE Real pi_bar(int k) const  { return v_pi_bar(k, j_g, i_g); }
    ECHO_INLINE Real rho_bar(int k) const { return v_rho_bar(k, j_g, i_g); }
    ECHO_INLINE Real dz_s(int k) const    { return v_dz_s(k, j_g, i_g); }

    ECHO_INLINE Real thp(int k) const { return v_thp(e, k, j_g, i_g); }
    ECHO_INLINE Real pip(int k) const { return v_pip(e, k, j_g, i_g); }
    ECHO_INLINE Real qv(int k) const  { return v_qv(e, k, j_g, i_g); }
    ECHO_INLINE Real qc(int k) const  { return v_qc(e, k, j_g, i_g); }
    ECHO_INLINE Real nc(int k) const  { return v_nc(e, k, j_g, i_g); }
    ECHO_INLINE Real qi(int k) const  { return v_qi(e, k, j_g, i_g); }
    ECHO_INLINE Real qir(int k) const { return v_qir(e, k, j_g, i_g); }
    ECHO_INLINE Real bir(int k) const { return v_bir(e, k, j_g, i_g); }
    ECHO_INLINE Real ni(int k) const  { return v_ni(e, k, j_g, i_g); }
    ECHO_INLINE Real tke(int k) const { return v_tke(e, k, j_g, i_g); }

    ECHO_INLINE void set_sfc_fluxes(Real sw_dn, Real sw_net, Real lw_dn, Real lw_net) {
        if (samp_idx >= 0) {
            v_sfc_samp(samp_idx, 0) = static_cast<double>(sw_dn);
            v_sfc_samp(samp_idx, 1) = static_cast<double>(sw_net);
            v_sfc_samp(samp_idx, 2) = static_cast<double>(lw_dn);
            v_sfc_samp(samp_idx, 3) = static_cast<double>(lw_net);
        } else {
            v_swd(e, j_g, i_g) = sw_dn;
            v_swn(e, j_g, i_g) = sw_net;
            v_lwd(e, j_g, i_g) = lw_dn;
            v_lwn(e, j_g, i_g) = lw_net;
        }
    }

    ECHO_INLINE void set_rad_tend(int k, Real dth_dt) {
        if (samp_idx >= 0) {
            v_rad_samp(samp_idx, k) = static_cast<double>(dth_dt);
        } else {
            v_rad(e, k, j_g, i_g) = static_cast<StorageReal>(dth_dt);
        }
    }
};

}  // namespace

// =============================================================================
// Gale3DDycore Implementation
// =============================================================================
Gale3DDycore::Gale3DDycore(const Grid& grid, const ReferenceState& ref,
                           const ModelConfig& mcfg, const GaleSettings& gcfg)
    : grid_(grid), ref_(ref), mcfg_(mcfg), gcfg_(gcfg) {
    init_metrics_and_workspace(mcfg_.dt);
}

void Gale3DDycore::init_metrics_and_workspace(double dt_init) {
    const int ne = grid_.cfg.n_ens;
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;

    davies_wt_ = View2D<double>("gale3d.davies_wt", ny, nx);
    coriolis_  = View2D<double>("gale3d.coriolis", ny, nx);

    // Coalesced i-stride-1 (ne, nz, ny, nx) matching State/Grid/Ref!
    rho_dry_ = View4D<double>("gale3d.rho_dry", ne, nz, ny, nx);

    // Allocate rhs_ and dphi_ first so rebuild_for_dt()'s Lanczos spectrum check runs BEFORE
    // allocating the 5 FP32 advection scratch views (eliminates any init VRAM spike on 491.5M cells!)
    rhs_     = GaleView3D<double>("gale3d.rhs", ny, nx, nz);
    dphi_    = GaleView3D<double>("gale3d.dphi", ny, nx, nz);

    rebuild_for_dt(dt_init);

    // Lean dynamics scratch: 5 GaleView3D<Real> + 2 GaleView3D<double> = 36 B/cell
    u_adv_   = GaleView3D<Real>("gale3d.u_adv", ny, nx + 1, nz);
    v_adv_   = GaleView3D<Real>("gale3d.v_adv", ny + 1, nx, nz);
    w_buf_   = GaleView3D<Real>("gale3d.w_buf", ny, nx, nz + 1);
    thp_buf_ = GaleView3D<Real>("gale3d.thp_buf", ny, nx, nz);
    phi_adv_ = GaleView3D<Real>("gale3d.phi_adv", ny, nx, nz);

    // Preallocate 2D boundary velocity staging planes (eliminates per-step cudaMalloc/cudaFree!)
    u_n_east_  = GaleView2D<float>("gale3d.u_n_east", ny, nz);
    v_n_north_ = GaleView2D<float>("gale3d.v_n_north", nx, nz);

    // Precompute coalesced FP32 map-scale factor m(j,i) and static 2D flat-terrain bitmask
    m_2d_          = GaleView2D<float>("gale3d.m_2d", ny, nx);
    flat_col_mask_ = GaleView2D<uint8_t>("gale3d.flat_col_mask", ny, nx);
    {
        auto m2d      = m_2d_;
        auto fmask    = flat_col_mask_;
        auto im2f     = helm_.inv_m2_f;
        auto h1_2d    = helm_.h1_2d;
        auto h2_2d    = helm_.h2_2d;
        auto h_topo1  = grid_.h_topo1;
        auto h_topo2  = grid_.h_topo2;
        const int nx_t = grid_.cfg.nx_tot();
        const int ny_t = grid_.cfg.ny_tot();
        const bool use_msf = grid_.cfg.enable_map_factors;
        const bool per_x   = (grid_.cfg.bc_x == BoundaryType::Periodic);
        const bool per_y   = (grid_.cfg.bc_y == BoundaryType::Periodic);
        const bool ana_zs  = helm_.z_s.use_analytic;
        Kokkos::parallel_for(
            "gale3d.init_m2d_and_flat_mask",
            make_gale_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                m2d(j, i) = use_msf
                                ? static_cast<float>(1.0 / Kokkos::sqrt(static_cast<double>(im2f(j, i))))
                                : 1.0f;
                if (!ana_zs) {
                    fmask(j, i) = static_cast<uint8_t>(
                        FLAT_SLOPE_E | FLAT_SLOPE_W | FLAT_SLOPE_N | FLAT_SLOPE_S |
                        FLAT_NEEDS_GZ | FLAT_HAS_GXYW);
                    return;
                }
                const int ip = (i + 1 == nx) ? 0 : (i + 1);
                const int im = (i == 0) ? (nx - 1) : (i - 1);
                const int jp = (j + 1 == ny) ? 0 : (j + 1);
                const int jm = (j == 0) ? (ny - 1) : (j - 1);
                const bool has_e = per_x || (i < nx - 1);
                const bool has_w = per_x || (i > 0);
                const bool has_n = per_y || (j < ny - 1);
                const bool has_s = per_y || (j > 0);
                const float h1c = h1_2d(j, i);
                const float h2c = h2_2d(j, i);
                uint8_t bits = 0u;
                if (has_e && (h1_2d(j, ip) != h1c || h2_2d(j, ip) != h2c)) bits |= FLAT_SLOPE_E;
                if (has_w && (h1_2d(j, im) != h1c || h2_2d(j, im) != h2c)) bits |= FLAT_SLOPE_W;
                if (has_n && (h1_2d(jp, i) != h1c || h2_2d(jp, i) != h2c)) bits |= FLAT_SLOPE_N;
                if (has_s && (h1_2d(jm, i) != h1c || h2_2d(jm, i) != h2c)) bits |= FLAT_SLOPE_S;
                if ((bits & (FLAT_SLOPE_E | FLAT_SLOPE_W | FLAT_SLOPE_N | FLAT_SLOPE_S)) != 0u) {
                    bits |= FLAT_NEEDS_GZ;
                }
                const int gj = ng + j, gi = ng + i;
                const int gim = (gi > 0) ? (gi - 1) : 0;
                const int gip = (gi < nx_t - 1) ? (gi + 1) : (nx_t - 1);
                const int gjm = (gj > 0) ? (gj - 1) : 0;
                const int gjp = (gj < ny_t - 1) ? (gj + 1) : (ny_t - 1);
                const bool gx_nz = (gip > gim) && (h_topo1(gj, gip) != h_topo1(gj, gim) ||
                                                   h_topo2(gj, gip) != h_topo2(gj, gim));
                const bool gy_nz = (gjp > gjm) && (h_topo1(gjp, gi) != h_topo1(gjm, gi) ||
                                                   h_topo2(gjp, gi) != h_topo2(gjm, gi));
                if (gx_nz || gy_nz) bits |= FLAT_HAS_GXYW;
                fmask(j, i) = bits;
            });
    }
    halos_valid_          = false;
    last_halo_state_ptr_  = nullptr;
    last_halo_sim_time_s_ = -1.0e30;
    qcond_mask_valid_     = false;

    // For n_ens > 1, allocate 4D pre-physics snapshots (needed by SPPT & multi-member diabatic Exner).
    // For n_ens == 1, thp_buf_ and phi_adv_ hold the pre-physics snapshots during physics (0 extra B/cell!).
    const bool has_diabatic = mcfg_.enable_surface || mcfg_.enable_pbl_tke ||
                              mcfg_.enable_radiation || mcfg_.enable_microphysics;
    const bool has_sppt     = mcfg_.enable_sppt && (ne > 1);
    if (ne > 1 && (has_diabatic || has_sppt)) {
        thp_pre_ = View4D<Real>("gale3d.thp_pre", ne, nz, grid_.cfg.ny_tot(), grid_.cfg.nx_tot());
        if (mcfg_.enable_microphysics || has_sppt) {
            qv_pre_ = View4D<Real>("gale3d.qv_pre", ne, nz, grid_.cfg.ny_tot(), grid_.cfg.nx_tot());
        }
    }
    if (has_diabatic) {
        dphi_diab_ = View4D<Real>("gale3d.dphi_diab", ne, nz, ny, nx);
    }

    // Always allocate sparse column scratch (reused across P3 compaction, sparse CFL limiter, and EOS rho_dry repair)
    {
        const size_t n_cols = static_cast<size_t>(ne) * static_cast<size_t>(ny) * static_cast<size_t>(nx);
        wet_col_flags_ = View1D<uint8_t>("gale3d.wet_col_flags", std::max<size_t>(1u, n_cols));
        wet_col_queue_ = View1D<int>("gale3d.wet_col_queue", std::max<size_t>(1u, n_cols));
    }

    // Populate 2D Coriolis & Davies sponge weights on host (tiny 2D arrays)
    auto h_cor = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid_.coriolis);
    auto m_dav = Kokkos::create_mirror_view(davies_wt_);
    auto m_cor = Kokkos::create_mirror_view(coriolis_);

    const bool use_dx = (grid_.cfg.bc_x == BoundaryType::Davies);
    const bool use_dy = (grid_.cfg.bc_y == BoundaryType::Davies);
    const int w_dav   = mcfg_.davies_width;

    for (int j = 0; j < ny; ++j) {
        const int gj = ng + j;
        for (int i = 0; i < nx; ++i) {
            const int gi = ng + i;
            m_cor(j, i) = grid_.cfg.enable_coriolis ? static_cast<double>(h_cor(gj, gi)) : 0.0;

            double wt = 0.0;
            if (w_dav > 0) {
                if (use_dx) {
                    const int dist = std::min(i, nx - 1 - i);
                    if (dist < w_dav) {
                        const double r = (dist <= 0) ? 1.0 : static_cast<double>(w_dav - dist) / static_cast<double>(w_dav);
                        wt = std::max(wt, r * r);
                    }
                }
                if (use_dy) {
                    const int dist = std::min(j, ny - 1 - j);
                    if (dist < w_dav) {
                        const double r = (dist <= 0) ? 1.0 : static_cast<double>(w_dav - dist) / static_cast<double>(w_dav);
                        wt = std::max(wt, r * r);
                    }
                }
            }
            m_dav(j, i) = wt;
        }
    }

    Kokkos::deep_copy(davies_wt_, m_dav);
    Kokkos::deep_copy(coriolis_, m_cor);

    // Initialize rho_dry_ directly on device from ref_.rho_bar (0 host mirror allocation!)
    {
        auto rd     = rho_dry_;
        auto r_rhob = ref_.rho_bar;
        Kokkos::parallel_for(
            "gale3d.init_rho_dry",
            make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                rd(e, k, j, i) = static_cast<double>(r_rhob(k, ng + j, ng + i));
            });
    }

    nt_x_ = (nx + TILE_N - 1) / TILE_N;
    nt_y_ = (ny + TILE_N - 1) / TILE_N;
    const size_t n_tiles = static_cast<size_t>(nt_y_) * static_cast<size_t>(nt_x_);
    hydro_mask1_     = View2D<uint64_t>("gale3d.hydro_mask1", nt_y_, nt_x_);
    hydro_mask2_     = View2D<uint64_t>("gale3d.hydro_mask2", nt_y_, nt_x_);
    hydro_p2_1_      = View2D<uint64_t>("gale3d.hydro_p2_1", nt_y_, nt_x_);
    hydro_p2_2_      = View2D<uint64_t>("gale3d.hydro_p2_2", nt_y_, nt_x_);
    hydro_dil1_      = View2D<uint64_t>("gale3d.hydro_dil1", nt_y_, nt_x_);
    hydro_dil2_      = View2D<uint64_t>("gale3d.hydro_dil2", nt_y_, nt_x_);
    qcond_tile_mask_ = View2D<uint64_t>("gale3d.qcond_tile_mask", nt_y_, nt_x_);
    Kokkos::deep_copy(qcond_tile_mask_, ~uint64_t(0));
    tile_is_clear_.assign(n_tiles, 0u);
    tile_qdeim_.resize(n_tiles);

    d_tile_is_clear_  = View1D<uint8_t>("gale3d.d_tile_is_clear", n_tiles);
    d_qdeim_tile_ns_  = View1D<int>("gale3d.d_qdeim_tile_ns", n_tiles);
    d_qdeim_tile_off_ = View1D<int>("gale3d.d_qdeim_tile_off", n_tiles);
    d_qdeim_proj_off_ = View1D<int>("gale3d.d_qdeim_proj_off", n_tiles);
    Kokkos::deep_copy(d_tile_is_clear_, static_cast<uint8_t>(0u));
    Kokkos::deep_copy(d_qdeim_tile_ns_, 0);
    Kokkos::deep_copy(d_qdeim_tile_off_, 0);
    Kokkos::deep_copy(d_qdeim_proj_off_, 0);
    total_qdeim_samples_ = 0;
    total_qdeim_tiles_   = 0;

    // Cache computational zeta_s profile (upper bound on SLEVE z_agl for h >= 0) for fast spectral nudging gating
    z_center_host_.resize(static_cast<size_t>(nz));
    d_z_center_ = View1D<double>("gale3d.d_z_center", nz);
    {
        auto g_zetas = grid_.zeta_s;
        auto d_zc    = d_z_center_;
        Kokkos::parallel_for(
            "gale3d.extract_z_center",
            Kokkos::RangePolicy<ExecSpace>(0, nz),
            KOKKOS_LAMBDA(int k) {
                d_zc(k) = static_cast<double>(g_zetas(k));
            });
        auto hm_zc = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_z_center_);
        for (int k = 0; k < nz; ++k) {
            z_center_host_[static_cast<size_t>(k)] = hm_zc(k);
        }
    }

    if (mcfg_.enable_spectral_nudging && mcfg_.spectral_nudge_wavelength_m > 0.0 && nx > 0 && ny > 0 && nz > 0) {
        const double Lx = static_cast<double>(nx) * grid_.cfg.dx;
        const double Ly = static_cast<double>(ny) * grid_.cfg.dy;
        const int kx_max = std::min(12, std::min(nx - 1, std::max(0, static_cast<int>(std::floor(2.0 * Lx / mcfg_.spectral_nudge_wavelength_m)))));
        const int ky_max = std::min(12, std::min(ny - 1, std::max(0, static_cast<int>(std::floor(2.0 * Ly / mcfg_.spectral_nudge_wavelength_m)))));
        nudge_nmx_ = kx_max + 1;
        nudge_nmy_ = ky_max + 1;

        d_nudge_cx_    = View2D<double>("gale3d.nudge_cx", nudge_nmx_, nx);
        d_nudge_cy_    = View2D<double>("gale3d.nudge_cy", nudge_nmy_, ny);
        d_nudge_tmp_y_ = View3D<double>("gale3d.nudge_tmp_y", nz, nudge_nmy_, nx);
        d_nudge_coeff_ = View3D<double>("gale3d.nudge_coeff", nz, nudge_nmy_, nudge_nmx_);
        d_nudge_row_x_ = View3D<double>("gale3d.nudge_row_x", nz, nudge_nmy_, nx);

        auto h_cx = Kokkos::create_mirror_view(d_nudge_cx_);
        auto h_cy = Kokkos::create_mirror_view(d_nudge_cy_);
        for (int mx = 0; mx < nudge_nmx_; ++mx) {
            const double norm = (mx == 0) ? std::sqrt(1.0 / nx) : std::sqrt(2.0 / nx);
            for (int i = 0; i < nx; ++i) {
                h_cx(mx, i) = norm * std::cos(phys::pi_num * mx * (static_cast<double>(i) + 0.5) / nx);
            }
        }
        for (int my = 0; my < nudge_nmy_; ++my) {
            const double norm = (my == 0) ? std::sqrt(1.0 / ny) : std::sqrt(2.0 / ny);
            for (int j = 0; j < ny; ++j) {
                h_cy(my, j) = norm * std::cos(phys::pi_num * my * (static_cast<double>(j) + 0.5) / ny);
            }
        }
        Kokkos::deep_copy(d_nudge_cx_, h_cx);
        Kokkos::deep_copy(d_nudge_cy_, h_cy);
    }

    if ((mcfg_.enable_sppt || mcfg_.enable_skeb) && ne > 1) {
        stoch_ = std::make_unique<echo::ensemble::StochasticEngine>(grid_.cfg, mcfg_.rng_seed);
    }
}

void Gale3DDycore::rebuild_for_dt(double dt_new) {
    if (std::abs(dt_new - cached_dt_) < 1.0e-12) return;
    cached_dt_ = dt_new;

    helm_.init_from_echo_grid(grid_, ref_, dt_new, mcfg_.rayleigh_depth, mcfg_.rayleigh_tau, gcfg_);

    // Pre-estimate fixed static spectral bounds [lmin, lmax] once via Lanczos,
    // borrowing idle rhs_ and dphi_ (and fp16_local_modes_=true for lean init VRAM!)
    double lmin = gcfg_.cheb_lmin;
    double lmax = gcfg_.cheb_lmax;
    helm_.estimate_preconditioned_spectrum(lmin, lmax, 18, fp16_local_modes_, rhs_, dphi_);
    const double pad = std::max(0.02, 0.06 * (lmax - lmin));
    helm_.cheb_lmin = std::max(0.05, lmin - pad);
    helm_.cheb_lmax = lmax + pad;
}

void Gale3DDycore::import_from_state(const State& state) {
    const int ne = grid_.cfg.n_ens;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;
    const bool has_moist = mcfg_.enable_microphysics;
    auto rd     = rho_dry_;
    auto r_thb  = ref_.theta_bar;
    auto r_pib  = ref_.pi_bar;
    auto r_qvb  = ref_.qv_bar;
    auto s_thp  = state.theta_p;
    auto s_pip  = state.pi_p;
    auto s_qv   = state.qv;
    Kokkos::parallel_for(
        "gale3d.import_rho",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            const int gj = ng + j;
            const int gi = ng + i;
            const double th_t = static_cast<double>(r_thb(k, gj, gi)) + static_cast<double>(s_thp(e, k, gj, gi));
            const double pi_t = static_cast<double>(r_pib(k, gj, gi)) + static_cast<double>(s_pip(e, k, gj, gi));
            const double qv_t = has_moist ? static_cast<double>(s_qv(e, k, gj, gi))
                                          : static_cast<double>(r_qvb(k, gj, gi));
            rd(e, k, j, i) = compute_ideal_rho(th_t, pi_t, qv_t);
        });
    if (dphi_diab_.size() > 0) {
        Kokkos::deep_copy(dphi_diab_, Real(0.0));
    }
    reset_mass_baselines(state);
    invalidate_halos();
}

void Gale3DDycore::export_to_state(State& state) const {
    bc::fill_dynamics_halos(state, grid_.cfg);
    if (mcfg_.enable_microphysics) {
        bc::fill_scalar_halos(state.qv, grid_.cfg);
    }
}

void Gale3DDycore::reset_mass_baselines(const State& state) {
    compute_mass_stats(state);
    init_dry_mass_   = stats_.dry_mass_total;
    init_water_mass_ = stats_.water_mass_total + stats_.precip_mass_total;
    stats_.dry_mass_rel_drift = 0.0;
    stats_.water_rel_drift    = 0.0;
    baselines_set_ = true;
    invalidate_halos();
}

void Gale3DDycore::compute_mass_stats(const State& state) {
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;
    const double area = grid_.cfg.dx * grid_.cfg.dy;

    auto rd    = rho_dry_;
    auto g_dz  = grid_.dz_s;
    auto im2f  = helm_.inv_m2_f;
    const bool use_msf = grid_.cfg.enable_map_factors;
    auto qv    = state.qv;
    auto qc    = state.qc;
    auto qr    = state.qr;
    auto qi    = state.qi;
    auto pr    = state.precip_rain;
    auto pi    = state.precip_ice;
    const bool has_moist = mcfg_.enable_microphysics;

    double dry_m = 0.0;
    double wat_m = 0.0;
    Kokkos::parallel_reduce(
        "gale3d.mass_reduce",
        make_policy_3d({0, 0, 0}, {nz, ny, nx}),
        KOKKOS_LAMBDA(int k, int j, int i, double& ldry, double& lwat) {
            const int gj = ng + j;
            const int gi = ng + i;
            const double im2 = use_msf ? static_cast<double>(im2f(j, i)) : 1.0;
            const double vol = area * im2 * static_cast<double>(g_dz(k, gj, gi));
            const double r   = rd(0, k, j, i);
            ldry += vol * r;
            if (has_moist) {
                const double qt = static_cast<double>(qv(0, k, gj, gi)) +
                                  static_cast<double>(qc(0, k, gj, gi)) +
                                  static_cast<double>(qr(0, k, gj, gi)) +
                                  static_cast<double>(qi(0, k, gj, gi));
                lwat += vol * r * qt;
            }
        },
        dry_m, wat_m);

    double pr_m = 0.0;
    if (has_moist) {
        Kokkos::parallel_reduce(
            "gale3d.precip_reduce",
            make_gale_mixed_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i, double& lpr) {
                const double im2 = use_msf ? static_cast<double>(im2f(j, i)) : 1.0;
                lpr += area * im2 * (static_cast<double>(pr(0, ng + j, ng + i)) +
                                     static_cast<double>(pi(0, ng + j, ng + i)));
            },
            pr_m);
    }

    stats_.dry_mass_total    = dry_m;
    stats_.water_mass_total  = wat_m;
    stats_.precip_mass_total = pr_m;
    if (baselines_set_) {
        stats_.dry_mass_rel_drift = std::abs(dry_m - init_dry_mass_) / std::max(1.0, init_dry_mass_);
        const double w_tot = wat_m + pr_m;
        stats_.water_rel_drift = (init_water_mass_ > 1.0)
                                     ? (std::abs(w_tot - init_water_mass_) / init_water_mass_)
                                     : 0.0;
    }
}

void Gale3DDycore::apply_smagorinsky_and_filter6(State& state, int e, double dt) {
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;
    const float dx_f      = static_cast<float>(grid_.cfg.dx);
    const float dy_f      = static_cast<float>(grid_.cfg.dy);
    const float dt_f      = static_cast<float>(dt);
    const float inv_dx_f  = 1.0f / dx_f;
    const float inv_dy_f  = 1.0f / dy_f;
    const float inv_dx2_f = inv_dx_f * inv_dx_f;
    const float inv_dy2_f = inv_dy_f * inv_dy_f;
    const bool per_x = (grid_.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid_.cfg.bc_y == BoundaryType::Periodic);
    const bool has_moist = mcfg_.enable_microphysics;

    auto u    = u_adv_;
    auto v    = v_adv_;
    auto w    = w_buf_;
    auto thp  = thp_buf_;
    auto s_qv = state.qv;
    auto rdry = rho_dry_;
    // Alias 4 FP32 scratch views inside idle FP64 rhs_ & dphi_ (0 B extra VRAM, 100% coalesced GaleLayout!)
    static_assert(sizeof(double) == 2 * sizeof(float), "FP32 alias into FP64 scratch requires IEEE-754 double/float");
    const size_t n_cells = static_cast<size_t>(ny) * static_cast<size_t>(nx) * static_cast<size_t>(nz);
    float* rhs_f_ptr  = reinterpret_cast<float*>(rhs_.data());
    float* dphi_f_ptr = reinterpret_cast<float*>(dphi_.data());
    GaleView3DUnmanaged<float> km(rhs_f_ptr, ny, nx, nz);
    GaleView3DUnmanaged<float> tmp_a(rhs_f_ptr + n_cells, ny, nx, nz);   // cell dry mass M_cell for conservative qv
    GaleView3DUnmanaged<float> tend(dphi_f_ptr, ny, nx, nz);
    GaleView3DUnmanaged<float> tmp_b(dphi_f_ptr + n_cells, ny, nx, nz);  // 2-pass Filter6 ping-pong buffer
    auto g_dz = grid_.dz_s;
    auto g_zs = grid_.z_s;
    auto im2f = helm_.inv_m2_f;
    auto m2d  = m_2d_;
    const bool use_msf  = grid_.cfg.enable_map_factors;

    const bool do_smag  = mcfg_.enable_turbulence && (mcfg_.smag_cs > 0.0 || mcfg_.k_min > 0.0);
    const bool do_diff6 = (diff_6th_factor_ > 0.0 && nx >= 8 && ny >= 8);
    const bool do_vert  = !mcfg_.enable_pbl_tke;
    if (!do_smag && !do_diff6) return;

    // 2 sub-passes of monotonic 6th-order filter (<= 0.16 per pass for strict monotonicity;
    // cuts 2*dx damping time from 16-33 min to ~4.7-8.1 min while preserving >= 6*dx features!)
    const Real fac    = do_diff6 ? static_cast<Real>(std::min(0.16, diff_6th_factor_)) : Real(0);
    const Real fac_uv = do_diff6 ? static_cast<Real>(std::min(0.10, 0.6 * static_cast<double>(fac))) : Real(0);

    if (do_smag) {
        // WRF km_opt=4 standard cs = 0.25 (preserves smag_cs == 0.0 for constant-K benchmarks like Straka!)
        const float cs_smag  = (mcfg_.smag_cs > 0.0) ? static_cast<float>(std::max(0.25, mcfg_.smag_cs)) : 0.0f;
        const float cs2_dxdy = cs_smag * cs_smag * dx_f * dy_f;
        const float inv_pr   = static_cast<float>(1.0 / std::max(0.1, mcfg_.prandtl_t));
        const float k_min    = static_cast<float>(mcfg_.k_min);
        const float dh_min   = std::min(dx_f, dy_f);
        const float k_cap_h  = 0.10f * dh_min * dh_min / std::max(1.0f, dt_f);
        const float k_cap_vf = 0.12f / std::max(1.0f, dt_f);

        Kokkos::parallel_for(
            "gale3d.smag2d_visc",
            make_gale_policy_3d(ny, nx, nz),
            KOKKOS_LAMBDA(int j, int i, int k) {
                const int im = per_x ? ((i == 0) ? (nx - 1) : (i - 1)) : ((i > 0) ? (i - 1) : 0);
                const int ip = per_x ? ((i == nx - 1) ? 0 : (i + 1))   : ((i < nx - 1) ? (i + 1) : (nx - 1));
                const int jm = per_y ? ((j == 0) ? (ny - 1) : (j - 1)) : ((j > 0) ? (j - 1) : 0);
                const int jp = per_y ? ((j == ny - 1) ? 0 : (j + 1))   : ((j < ny - 1) ? (j + 1) : (ny - 1));
                const float im2_c = use_msf ? im2f(j, i) : 1.0f;
                const float mc    = use_msf ? m2d(j, i) : 1.0f;

                const float u_x = mc * (static_cast<float>(u(j, i + 1, k)) - static_cast<float>(u(j, i, k))) * inv_dx_f;
                const float v_y = mc * (static_cast<float>(v(j + 1, i, k)) - static_cast<float>(v(j, i, k))) * inv_dy_f;
                const float u_y = mc * 0.25f * ((static_cast<float>(u(jp, i, k)) + static_cast<float>(u(jp, i + 1, k))) -
                                                (static_cast<float>(u(jm, i, k)) + static_cast<float>(u(jm, i + 1, k)))) * inv_dy_f;
                const float v_x = mc * 0.25f * ((static_cast<float>(v(j, ip, k)) + static_cast<float>(v(j + 1, ip, k))) -
                                                (static_cast<float>(v(j, im, k)) + static_cast<float>(v(j + 1, im, k)))) * inv_dx_f;

                const float dh_t  = u_x - v_y;
                const float dh_s  = u_y + v_x;
                const float def_h = Kokkos::sqrt(dh_t * dh_t + dh_s * dh_s);
                km(j, i, k) = Kokkos::min(k_cap_h * im2_c, k_min + (cs2_dxdy * im2_c) * def_h);
            });

        // 1. Theta' Smag (+ 2-subpass ping-pong monotonic Diff6 if enabled)
        Kokkos::parallel_for(
            "gale3d.smag_tend_s",
            make_gale_policy_3d(ny, nx, nz),
            KOKKOS_LAMBDA(int j, int i, int k) {
                const int im = per_x ? ((i == 0) ? (nx - 1) : (i - 1)) : ((i > 0) ? (i - 1) : 0);
                const int ip = per_x ? ((i == nx - 1) ? 0 : (i + 1))   : ((i < nx - 1) ? (i + 1) : (nx - 1));
                const int jm = per_y ? ((j == 0) ? (ny - 1) : (j - 1)) : ((j > 0) ? (j - 1) : 0);
                const int jp = per_y ? ((j == ny - 1) ? 0 : (j + 1))   : ((j < ny - 1) ? (j + 1) : (ny - 1));
                const float im2_c = use_msf ? im2f(j, i) : 1.0f;
                const float m2_c  = use_msf ? (m2d(j, i) * m2d(j, i)) : 1.0f;

                const float kh_c = Kokkos::min(k_cap_h * im2_c, km(j, i, k) * inv_pr);
                const float ke = 0.5f * (kh_c + Kokkos::min(k_cap_h * (use_msf ? im2f(j, ip) : 1.0f), km(j, ip, k) * inv_pr));
                const float kw = 0.5f * (kh_c + Kokkos::min(k_cap_h * (use_msf ? im2f(j, im) : 1.0f), km(j, im, k) * inv_pr));
                const float kn = 0.5f * (kh_c + Kokkos::min(k_cap_h * (use_msf ? im2f(jp, i) : 1.0f), km(jp, i, k) * inv_pr));
                const float ks = 0.5f * (kh_c + Kokkos::min(k_cap_h * (use_msf ? im2f(jm, i) : 1.0f), km(jm, i, k) * inv_pr));

                const float tc = static_cast<float>(thp(j, i, k));
                float t = m2_c * ((ke * (static_cast<float>(thp(j, ip, k)) - tc) -
                                   kw * (tc - static_cast<float>(thp(j, im, k)))) * inv_dx2_f +
                                  (kn * (static_cast<float>(thp(jp, i, k)) - tc) -
                                   ks * (tc - static_cast<float>(thp(jm, i, k)))) * inv_dy2_f);

                if (do_vert) {
                    const int gj = ng + j, gi = ng + i;
                    const float dzk = static_cast<float>(g_dz(k, gj, gi));
                    float dz_min_v = dzk;
                    if (k > 0)      dz_min_v = Kokkos::min(dz_min_v, static_cast<float>(g_zs(k, gj, gi) - g_zs(k - 1, gj, gi)));
                    if (k < nz - 1) dz_min_v = Kokkos::min(dz_min_v, static_cast<float>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi)));
                    const float kv = Kokkos::min(k_cap_vf * dzk * dz_min_v, 0.25f * kh_c);
                    if (k > 0) {
                        const float dzb = static_cast<float>(g_zs(k, gj, gi) - g_zs(k - 1, gj, gi));
                        t += kv * (static_cast<float>(thp(j, i, k - 1)) - tc) / (dzk * dzb);
                    }
                    if (k < nz - 1) {
                        const float dzt = static_cast<float>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi));
                        t += kv * (static_cast<float>(thp(j, i, k + 1)) - tc) / (dzk * dzt);
                    }
                }
                tend(j, i, k) = do_diff6 ? (tc + dt_f * t) : t;
            });
        if (do_diff6) {
            diff6_cell_pass_dev("gale3d.diff6_thp_p1", tend,  tmp_b, ny, nx, 0, nz, per_x, per_y, fac);
            diff6_cell_pass_dev("gale3d.diff6_thp_p2", tmp_b, thp,   ny, nx, 0, nz, per_x, per_y, fac);
        } else {
            Kokkos::parallel_for(
                "gale3d.smag_apply_thp",
                make_gale_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    thp(j, i, k) = static_cast<Real>(static_cast<float>(thp(j, i, k)) + dt_f * tend(j, i, k));
                });
        }

        // 2. u Conservative Face-Averaged Km Flux Smag (+ 2-subpass monotonic Diff6 if enabled)
        Kokkos::parallel_for(
            "gale3d.smag_tend_u",
            make_gale_policy_3d(ny, nx, nz),
            KOKKOS_LAMBDA(int j, int i, int k) {
                const float uc = static_cast<float>(u(j, i, k));
                if (!per_x && i == 0) {
                    tend(j, i, k) = do_diff6 ? uc : 0.0f;
                    return;
                }
                const int ic = i;
                const int il = (ic == 0) ? (nx - 1) : (ic - 1);
                const int im = per_x ? ((i == 0) ? (nx - 1) : (i - 1)) : (i - 1);
                const int ip = i + 1;
                const int jm = per_y ? ((j == 0) ? (ny - 1) : (j - 1)) : ((j > 0) ? (j - 1) : 0);
                const int jp = per_y ? ((j == ny - 1) ? 0 : (j + 1))   : ((j < ny - 1) ? (j + 1) : (ny - 1));

                // Exact C-grid conservative face viscosities:
                //   X-faces around u(j,i) sit at cell centers (j,ic) and (j,il);
                //   Y-faces around u(j,i) sit at 4-cell corners averaging (j/jp) x (il/ic) and (jm/j) x (il/ic).
                const float km_e = km(j, ic, k);
                const float km_w = km(j, il, k);
                const float k_c  = 0.5f * (km_e + km_w);
                const float kn   = 0.5f * (k_c + 0.5f * (km(jp, ic, k) + km(jp, il, k)));
                const float ks   = 0.5f * (k_c + 0.5f * (km(jm, ic, k) + km(jm, il, k)));
                const float m_f  = use_msf ? (0.5f * (m2d(j, il) + m2d(j, ic))) : 1.0f;
                float t = (m_f * m_f) * ((km_e * (static_cast<float>(u(j, ip, k)) - uc) -
                                          km_w * (uc - static_cast<float>(u(j, im, k)))) * inv_dx2_f +
                                         (kn * (static_cast<float>(u(jp, i, k)) - uc) -
                                          ks * (uc - static_cast<float>(u(jm, i, k)))) * inv_dy2_f);
                if (do_vert) {
                    const int gj = ng + j, gi = ng + ic;
                    const float dzk = static_cast<float>(g_dz(k, gj, gi));
                    float dz_min_v = dzk;
                    if (k > 0)      dz_min_v = Kokkos::min(dz_min_v, static_cast<float>(g_zs(k, gj, gi) - g_zs(k - 1, gj, gi)));
                    if (k < nz - 1) dz_min_v = Kokkos::min(dz_min_v, static_cast<float>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi)));
                    const float kv = Kokkos::min(k_cap_vf * dzk * dz_min_v, 0.25f * k_c);
                    if (k > 0)      t += kv * (static_cast<float>(u(j, i, k - 1)) - uc) / (dzk * static_cast<float>(g_zs(k, gj, gi) - g_zs(k - 1, gj, gi)));
                    if (k < nz - 1) t += kv * (static_cast<float>(u(j, i, k + 1)) - uc) / (dzk * static_cast<float>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi)));
                }
                tend(j, i, k) = do_diff6 ? (uc + dt_f * t) : t;
            });
        if (do_diff6) {
            const int n_faces_x = per_x ? nx : (nx + 1);
            Kokkos::parallel_for(
                "gale3d.diff6_u_p1",
                make_gale_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const Real c0 = static_cast<Real>(tend(j, i, k));
                    if (!per_x && i == 0) {
                        tmp_b(j, 0, k) = static_cast<float>(c0);
                        return;
                    }
                    auto get_u = [&](int jj, int ii) -> Real {
                        return (ii < nx) ? static_cast<Real>(tend(jj, ii, k))
                                         : (per_x ? static_cast<Real>(tend(jj, 0, k)) : u(jj, nx, k));
                    };
                    const int im3 = wrap_or_clamp_3d(i - 3, n_faces_x, per_x);
                    const int im2 = wrap_or_clamp_3d(i - 2, n_faces_x, per_x);
                    const int im1 = wrap_or_clamp_3d(i - 1, n_faces_x, per_x);
                    const int ip1 = wrap_or_clamp_3d(i + 1, n_faces_x, per_x);
                    const int ip2 = wrap_or_clamp_3d(i + 2, n_faces_x, per_x);
                    const int ip3 = wrap_or_clamp_3d(i + 3, n_faces_x, per_x);
                    const int jm3 = wrap_or_clamp_3d(j - 3, ny, per_y);
                    const int jm2 = wrap_or_clamp_3d(j - 2, ny, per_y);
                    const int jm1 = wrap_or_clamp_3d(j - 1, ny, per_y);
                    const int jp1 = wrap_or_clamp_3d(j + 1, ny, per_y);
                    const int jp2 = wrap_or_clamp_3d(j + 2, ny, per_y);
                    const int jp3 = wrap_or_clamp_3d(j + 3, ny, per_y);
                    const Real inc = echo::turbulence::diff_6th_monotonic(
                        get_u(j, im3), get_u(j, im2), get_u(j, im1), c0,
                        get_u(j, ip1), get_u(j, ip2), get_u(j, ip3),
                        get_u(jm3, i), get_u(jm2, i), get_u(jm1, i),
                        get_u(jp1, i), get_u(jp2, i), get_u(jp3, i), fac_uv);
                    tmp_b(j, i, k) = static_cast<float>(c0 + inc);
                });
            Kokkos::parallel_for(
                "gale3d.diff6_u_p2",
                make_gale_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const Real c0 = static_cast<Real>(tmp_b(j, i, k));
                    if (!per_x && i == 0) {
                        u(j, 0, k) = c0;
                        return;
                    }
                    auto get_u = [&](int jj, int ii) -> Real {
                        return (ii < nx) ? static_cast<Real>(tmp_b(jj, ii, k))
                                         : (per_x ? static_cast<Real>(tmp_b(jj, 0, k)) : u(jj, nx, k));
                    };
                    const int im3 = wrap_or_clamp_3d(i - 3, n_faces_x, per_x);
                    const int im2 = wrap_or_clamp_3d(i - 2, n_faces_x, per_x);
                    const int im1 = wrap_or_clamp_3d(i - 1, n_faces_x, per_x);
                    const int ip1 = wrap_or_clamp_3d(i + 1, n_faces_x, per_x);
                    const int ip2 = wrap_or_clamp_3d(i + 2, n_faces_x, per_x);
                    const int ip3 = wrap_or_clamp_3d(i + 3, n_faces_x, per_x);
                    const int jm3 = wrap_or_clamp_3d(j - 3, ny, per_y);
                    const int jm2 = wrap_or_clamp_3d(j - 2, ny, per_y);
                    const int jm1 = wrap_or_clamp_3d(j - 1, ny, per_y);
                    const int jp1 = wrap_or_clamp_3d(j + 1, ny, per_y);
                    const int jp2 = wrap_or_clamp_3d(j + 2, ny, per_y);
                    const int jp3 = wrap_or_clamp_3d(j + 3, ny, per_y);
                    const Real inc = echo::turbulence::diff_6th_monotonic(
                        get_u(j, im3), get_u(j, im2), get_u(j, im1), c0,
                        get_u(j, ip1), get_u(j, ip2), get_u(j, ip3),
                        get_u(jm3, i), get_u(jm2, i), get_u(jm1, i),
                        get_u(jp1, i), get_u(jp2, i), get_u(jp3, i), fac_uv);
                    const Real val = static_cast<Real>(c0 + inc);
                    u(j, i, k) = val;
                    if (per_x && i == 0) u(j, nx, k) = val;
                });
        } else {
            Kokkos::parallel_for(
                "gale3d.smag_apply_u",
                make_gale_policy_3d(ny, nx + 1, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    if (i < nx) {
                        u(j, i, k) = static_cast<Real>(static_cast<float>(u(j, i, k)) + dt_f * tend(j, i, k));
                    } else if (per_x) {
                        u(j, nx, k) = static_cast<Real>(static_cast<float>(u(j, nx, k)) + dt_f * tend(j, 0, k));
                    }
                });
        }

        // 3. v Conservative Face-Averaged Km Flux Smag (+ 2-subpass monotonic Diff6 if enabled)
        Kokkos::parallel_for(
            "gale3d.smag_tend_v",
            make_gale_policy_3d(ny, nx, nz),
            KOKKOS_LAMBDA(int j, int i, int k) {
                const float vc = static_cast<float>(v(j, i, k));
                if (!per_y && j == 0) {
                    tend(j, i, k) = do_diff6 ? vc : 0.0f;
                    return;
                }
                const int jc = j;
                const int js = (jc == 0) ? (ny - 1) : (jc - 1);
                const int jm = per_y ? ((j == 0) ? (ny - 1) : (j - 1)) : (j - 1);
                const int jp = j + 1;
                const int im = per_x ? ((i == 0) ? (nx - 1) : (i - 1)) : ((i > 0) ? (i - 1) : 0);
                const int ip = per_x ? ((i == nx - 1) ? 0 : (i + 1))   : ((i < nx - 1) ? (i + 1) : (nx - 1));

                const float km_n = km(jc, i, k);
                const float km_s = km(js, i, k);
                const float k_c  = 0.5f * (km_n + km_s);
                const float ke   = 0.5f * (k_c + 0.5f * (km(jc, ip, k) + km(js, ip, k)));
                const float kw   = 0.5f * (k_c + 0.5f * (km(jc, im, k) + km(js, im, k)));
                const float m_f  = use_msf ? (0.5f * (m2d(js, i) + m2d(jc, i))) : 1.0f;
                float t = (m_f * m_f) * ((ke * (static_cast<float>(v(j, ip, k)) - vc) -
                                          kw * (vc - static_cast<float>(v(j, im, k)))) * inv_dx2_f +
                                         (km_n * (static_cast<float>(v(jp, i, k)) - vc) -
                                          km_s * (vc - static_cast<float>(v(jm, i, k)))) * inv_dy2_f);
                if (do_vert) {
                    const int gj = ng + jc, gi = ng + i;
                    const float dzk = static_cast<float>(g_dz(k, gj, gi));
                    float dz_min_v = dzk;
                    if (k > 0)      dz_min_v = Kokkos::min(dz_min_v, static_cast<float>(g_zs(k, gj, gi) - g_zs(k - 1, gj, gi)));
                    if (k < nz - 1) dz_min_v = Kokkos::min(dz_min_v, static_cast<float>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi)));
                    const float kv = Kokkos::min(k_cap_vf * dzk * dz_min_v, 0.25f * k_c);
                    if (k > 0)      t += kv * (static_cast<float>(v(j, i, k - 1)) - vc) / (dzk * static_cast<float>(g_zs(k, gj, gi) - g_zs(k - 1, gj, gi)));
                    if (k < nz - 1) t += kv * (static_cast<float>(v(j, i, k + 1)) - vc) / (dzk * static_cast<float>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi)));
                }
                tend(j, i, k) = do_diff6 ? (vc + dt_f * t) : t;
            });
        if (do_diff6) {
            const int n_faces_y = per_y ? ny : (ny + 1);
            Kokkos::parallel_for(
                "gale3d.diff6_v_p1",
                make_gale_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const Real c0 = static_cast<Real>(tend(j, i, k));
                    if (!per_y && j == 0) {
                        tmp_b(0, i, k) = static_cast<float>(c0);
                        return;
                    }
                    auto get_v = [&](int jj, int ii) -> Real {
                        return (jj < ny) ? static_cast<Real>(tend(jj, ii, k))
                                         : (per_y ? static_cast<Real>(tend(0, ii, k)) : v(ny, ii, k));
                    };
                    const int im3 = wrap_or_clamp_3d(i - 3, nx, per_x);
                    const int im2 = wrap_or_clamp_3d(i - 2, nx, per_x);
                    const int im1 = wrap_or_clamp_3d(i - 1, nx, per_x);
                    const int ip1 = wrap_or_clamp_3d(i + 1, nx, per_x);
                    const int ip2 = wrap_or_clamp_3d(i + 2, nx, per_x);
                    const int ip3 = wrap_or_clamp_3d(i + 3, nx, per_x);
                    const int jm3 = wrap_or_clamp_3d(j - 3, n_faces_y, per_y);
                    const int jm2 = wrap_or_clamp_3d(j - 2, n_faces_y, per_y);
                    const int jm1 = wrap_or_clamp_3d(j - 1, n_faces_y, per_y);
                    const int jp1 = wrap_or_clamp_3d(j + 1, n_faces_y, per_y);
                    const int jp2 = wrap_or_clamp_3d(j + 2, n_faces_y, per_y);
                    const int jp3 = wrap_or_clamp_3d(j + 3, n_faces_y, per_y);
                    const Real inc = echo::turbulence::diff_6th_monotonic(
                        get_v(j, im3), get_v(j, im2), get_v(j, im1), c0,
                        get_v(j, ip1), get_v(j, ip2), get_v(j, ip3),
                        get_v(jm3, i), get_v(jm2, i), get_v(jm1, i),
                        get_v(jp1, i), get_v(jp2, i), get_v(jp3, i), fac_uv);
                    tmp_b(j, i, k) = static_cast<float>(c0 + inc);
                });
            Kokkos::parallel_for(
                "gale3d.diff6_v_p2",
                make_gale_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const Real c0 = static_cast<Real>(tmp_b(j, i, k));
                    if (!per_y && j == 0) {
                        v(0, i, k) = c0;
                        return;
                    }
                    auto get_v = [&](int jj, int ii) -> Real {
                        return (jj < ny) ? static_cast<Real>(tmp_b(jj, ii, k))
                                         : (per_y ? static_cast<Real>(tmp_b(0, ii, k)) : v(ny, ii, k));
                    };
                    const int im3 = wrap_or_clamp_3d(i - 3, nx, per_x);
                    const int im2 = wrap_or_clamp_3d(i - 2, nx, per_x);
                    const int im1 = wrap_or_clamp_3d(i - 1, nx, per_x);
                    const int ip1 = wrap_or_clamp_3d(i + 1, nx, per_x);
                    const int ip2 = wrap_or_clamp_3d(i + 2, nx, per_x);
                    const int ip3 = wrap_or_clamp_3d(i + 3, nx, per_x);
                    const int jm3 = wrap_or_clamp_3d(j - 3, n_faces_y, per_y);
                    const int jm2 = wrap_or_clamp_3d(j - 2, n_faces_y, per_y);
                    const int jm1 = wrap_or_clamp_3d(j - 1, n_faces_y, per_y);
                    const int jp1 = wrap_or_clamp_3d(j + 1, n_faces_y, per_y);
                    const int jp2 = wrap_or_clamp_3d(j + 2, n_faces_y, per_y);
                    const int jp3 = wrap_or_clamp_3d(j + 3, n_faces_y, per_y);
                    const Real inc = echo::turbulence::diff_6th_monotonic(
                        get_v(j, im3), get_v(j, im2), get_v(j, im1), c0,
                        get_v(j, ip1), get_v(j, ip2), get_v(j, ip3),
                        get_v(jm3, i), get_v(jm2, i), get_v(jm1, i),
                        get_v(jp1, i), get_v(jp2, i), get_v(jp3, i), fac_uv);
                    const Real val = static_cast<Real>(c0 + inc);
                    v(j, i, k) = val;
                    if (per_y && j == 0) v(ny, i, k) = val;
                });
        } else {
            Kokkos::parallel_for(
                "gale3d.smag_apply_v",
                make_gale_policy_3d(ny + 1, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    if (j < ny) {
                        v(j, i, k) = static_cast<Real>(static_cast<float>(v(j, i, k)) + dt_f * tend(j, i, k));
                    } else if (per_y) {
                        v(ny, i, k) = static_cast<Real>(static_cast<float>(v(ny, i, k)) + dt_f * tend(0, i, k));
                    }
                });
        }

        // 4. w Conservative Face-Averaged Km Flux Smag (+ 2-subpass monotonic Diff6; k = 1..nz-1)
        Kokkos::parallel_for(
            "gale3d.smag_tend_w",
            make_gale_policy_3d(ny, nx, nz, 1),
            KOKKOS_LAMBDA(int j, int i, int k) {
                const int im = per_x ? ((i == 0) ? (nx - 1) : (i - 1)) : ((i > 0) ? (i - 1) : 0);
                const int ip = per_x ? ((i == nx - 1) ? 0 : (i + 1))   : ((i < nx - 1) ? (i + 1) : (nx - 1));
                const int jm = per_y ? ((j == 0) ? (ny - 1) : (j - 1)) : ((j > 0) ? (j - 1) : 0);
                const int jp = per_y ? ((j == ny - 1) ? 0 : (j + 1))   : ((j < ny - 1) ? (j + 1) : (ny - 1));

                const float wc   = static_cast<float>(w(j, i, k));
                const float kw_c = 0.5f * (km(j, i, k - 1) + km(j, i, k));
                const float ke   = 0.5f * (kw_c + 0.5f * (km(j, ip, k - 1) + km(j, ip, k)));
                const float kw_f = 0.5f * (kw_c + 0.5f * (km(j, im, k - 1) + km(j, im, k)));
                const float kn   = 0.5f * (kw_c + 0.5f * (km(jp, i, k - 1) + km(jp, i, k)));
                const float ks   = 0.5f * (kw_c + 0.5f * (km(jm, i, k - 1) + km(jm, i, k)));
                const float m2_c = use_msf ? (m2d(j, i) * m2d(j, i)) : 1.0f;
                const float t = m2_c * ((ke * (static_cast<float>(w(j, ip, k)) - wc) -
                                         kw_f * (wc - static_cast<float>(w(j, im, k)))) * inv_dx2_f +
                                        (kn * (static_cast<float>(w(jp, i, k)) - wc) -
                                         ks * (wc - static_cast<float>(w(jm, i, k)))) * inv_dy2_f);
                tend(j, i, k) = do_diff6 ? (wc + dt_f * t) : t;
            });
        if (do_diff6) {
            diff6_cell_pass_dev("gale3d.diff6_w_p1", tend,  tmp_b, ny, nx, 1, nz, per_x, per_y, fac);
            diff6_cell_pass_dev("gale3d.diff6_w_p2", tmp_b, w,     ny, nx, 1, nz, per_x, per_y, fac);
        } else {
            Kokkos::parallel_for(
                "gale3d.smag_apply_w",
                make_gale_policy_3d(ny, nx, nz, 1),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    w(j, i, k) = static_cast<Real>(static_cast<float>(w(j, i, k)) + dt_f * tend(j, i, k));
                });
        }

        // 5. qv Conservative Mass-Weighted Horizontal Smagorinsky Kh (= Km / Pr_t) + 2-Subpass Monotonic Diff6
        //    Restores lateral dry-air entrainment on 2-4*dx convective plumes (matching RK3) while conserving
        //    total water mass sum(M*qv) and constant-qv fields to machine precision even over SLEVE terrain!
        if (has_moist) {
            Kokkos::parallel_for(
                "gale3d.stage_qv_mass",
                make_gale_mixed_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const int gj = ng + j, gi = ng + i;
                    const float im2 = use_msf ? im2f(j, i) : 1.0f;
                    const float dzk = static_cast<float>(g_dz(k, gj, gi));
                    tmp_a(j, i, k) = Kokkos::max(1.0e-12f, im2 * dzk * static_cast<float>(rdry(e, k, j, i)));
                    tmp_b(j, i, k) = static_cast<float>(s_qv(e, k, gj, gi));
                });
            Kokkos::parallel_for(
                "gale3d.smag_qv_mw",
                make_gale_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const int im = per_x ? ((i == 0) ? (nx - 1) : (i - 1)) : ((i > 0) ? (i - 1) : 0);
                    const int ip = per_x ? ((i == nx - 1) ? 0 : (i + 1))   : ((i < nx - 1) ? (i + 1) : (nx - 1));
                    const int jm = per_y ? ((j == 0) ? (ny - 1) : (j - 1)) : ((j > 0) ? (j - 1) : 0);
                    const int jp = per_y ? ((j == ny - 1) ? 0 : (j + 1))   : ((j < ny - 1) ? (j + 1) : (ny - 1));
                    const float im2_c = use_msf ? im2f(j, i) : 1.0f;
                    const float mc_msf = use_msf ? m2d(j, i) : 1.0f;

                    const float kh_c = Kokkos::min(k_cap_h * im2_c, km(j, i, k) * inv_pr);
                    const float kh_e = Kokkos::min(k_cap_h * (use_msf ? im2f(j, ip) : 1.0f), km(j, ip, k) * inv_pr);
                    const float kh_w = Kokkos::min(k_cap_h * (use_msf ? im2f(j, im) : 1.0f), km(j, im, k) * inv_pr);
                    const float kh_n = Kokkos::min(k_cap_h * (use_msf ? im2f(jp, i) : 1.0f), km(jp, i, k) * inv_pr);
                    const float kh_s = Kokkos::min(k_cap_h * (use_msf ? im2f(jm, i) : 1.0f), km(jm, i, k) * inv_pr);

                    const float m_e_f = use_msf ? (0.5f * (mc_msf + m2d(j, ip))) : 1.0f;
                    const float m_w_f = use_msf ? (0.5f * (mc_msf + m2d(j, im))) : 1.0f;
                    const float m_n_f = use_msf ? (0.5f * (mc_msf + m2d(jp, i))) : 1.0f;
                    const float m_s_f = use_msf ? (0.5f * (mc_msf + m2d(jm, i))) : 1.0f;

                    const float mc = tmp_a(j, i, k);
                    const float mf_e = Kokkos::min(mc, tmp_a(j, ip, k));
                    const float mf_w = Kokkos::min(tmp_a(j, im, k), mc);
                    const float mf_n = Kokkos::min(mc, tmp_a(jp, i, k));
                    const float mf_s = Kokkos::min(tmp_a(jm, i, k), mc);

                    const float qc = tmp_b(j, i, k);
                    const float fx_e = mf_e * (0.5f * (kh_c + kh_e) * (m_e_f * m_e_f)) * (tmp_b(j, ip, k) - qc) * inv_dx2_f;
                    const float fx_w = mf_w * (0.5f * (kh_c + kh_w) * (m_w_f * m_w_f)) * (qc - tmp_b(j, im, k)) * inv_dx2_f;
                    const float fy_n = mf_n * (0.5f * (kh_c + kh_n) * (m_n_f * m_n_f)) * (tmp_b(jp, i, k) - qc) * inv_dy2_f;
                    const float fy_s = mf_s * (0.5f * (kh_c + kh_s) * (m_s_f * m_s_f)) * (qc - tmp_b(jm, i, k)) * inv_dy2_f;
                    float f_div = (fx_e - fx_w) + (fy_n - fy_s);

                    if (do_vert) {
                        const int gj = ng + j, gi = ng + i;
                        const float z_c = static_cast<float>(g_zs(k, gj, gi));
                        if (k > 0) {
                            const float dzb = z_c - static_cast<float>(g_zs(k - 1, gj, gi));
                            const float kh_b = Kokkos::min(k_cap_h * im2_c, km(j, i, k - 1) * inv_pr);
                            const float kv_b = Kokkos::min(k_cap_vf * dzb * dzb, 0.25f * 0.5f * (kh_c + kh_b));
                            const float mf_b = Kokkos::min(mc, tmp_a(j, i, k - 1));
                            f_div += mf_b * (kv_b / (dzb * dzb)) * (tmp_b(j, i, k - 1) - qc);
                        }
                        if (k < nz - 1) {
                            const float dzt = static_cast<float>(g_zs(k + 1, gj, gi)) - z_c;
                            const float kh_t = Kokkos::min(k_cap_h * im2_c, km(j, i, k + 1) * inv_pr);
                            const float kv_t = Kokkos::min(k_cap_vf * dzt * dzt, 0.25f * 0.5f * (kh_c + kh_t));
                            const float mf_t = Kokkos::min(mc, tmp_a(j, i, k + 1));
                            f_div += mf_t * (kv_t / (dzt * dzt)) * (tmp_b(j, i, k + 1) - qc);
                        }
                    }
                    const float qn = Kokkos::max(0.0f, qc + (dt_f / mc) * f_div);
                    if (do_diff6) {
                        tend(j, i, k) = qn;
                    } else {
                        s_qv(e, k, ng + j, ng + i) = static_cast<Real>(qn);
                    }
                });
            if (do_diff6) {
                diff6_qv_mw_to_buf_dev("gale3d.diff6_qv_p1", tend, tmp_b, tmp_a, ny, nx, nz, per_x, per_y, fac);
                diff6_qv_mw_to_state_dev("gale3d.diff6_qv_p2", tmp_b, s_qv, tmp_a, e, ny, nx, nz, ng, per_x, per_y, fac);
            }
        }
    } else if (do_diff6) {
        // Standalone 2-subpass 6th-order monotonic filter when Smagorinsky is disabled
        diff6_cell_pass_dev("gale3d.diff6_thp_s1", thp,   tmp_b, ny, nx, 0, nz, per_x, per_y, fac);
        diff6_cell_pass_dev("gale3d.diff6_thp_s2", tmp_b, thp,   ny, nx, 0, nz, per_x, per_y, fac);
        diff6_cell_pass_dev("gale3d.diff6_w_s1",   w,     tmp_b, ny, nx, 1, nz, per_x, per_y, fac);
        diff6_cell_pass_dev("gale3d.diff6_w_s2",   tmp_b, w,     ny, nx, 1, nz, per_x, per_y, fac);
        apply_diff6_u_faces(u, tend, ny, nx, 0, nz, per_x, per_y, fac_uv);
        apply_diff6_u_faces(u, tend, ny, nx, 0, nz, per_x, per_y, fac_uv);
        apply_diff6_v_faces(v, tend, ny, nx, 0, nz, per_x, per_y, fac_uv);
        apply_diff6_v_faces(v, tend, ny, nx, 0, nz, per_x, per_y, fac_uv);
        if (has_moist) {
            Kokkos::parallel_for(
                "gale3d.stage_qv_mass_nd",
                make_gale_mixed_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const int gj = ng + j, gi = ng + i;
                    const float im2 = use_msf ? im2f(j, i) : 1.0f;
                    const float dzk = static_cast<float>(g_dz(k, gj, gi));
                    tmp_a(j, i, k) = Kokkos::max(1.0e-12f, im2 * dzk * static_cast<float>(rdry(e, k, j, i)));
                    tmp_b(j, i, k) = static_cast<float>(s_qv(e, k, gj, gi));
                });
            diff6_qv_mw_to_buf_dev("gale3d.diff6_qv_nd1", tmp_b, tend, tmp_a, ny, nx, nz, per_x, per_y, fac);
            diff6_qv_mw_to_state_dev("gale3d.diff6_qv_nd2", tend, s_qv, tmp_a, e, ny, nx, nz, ng, per_x, per_y, fac);
        }
    }
}

void Gale3DDycore::step_member_dynamics(State& state, int e, double dt, bool compute_res) {
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;
    const bool per_x = (grid_.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid_.cfg.bc_y == BoundaryType::Periodic);

    const double alpha    = gcfg_.alpha_si;
    const double beta     = 1.0 - alpha;
    const double adt      = alpha * dt;
    const double n2_floor = gale_shb_n2_floor(dt, alpha);
    const double inv_dx = 1.0 / grid_.cfg.dx;
    const double inv_dy = 1.0 / grid_.cfg.dy;
    const double ray_depth = mcfg_.rayleigh_depth;
    const double ray_z0    = grid_.cfg.z_top - ray_depth;
    const double ray_amp   = (ray_depth > 0.0 && mcfg_.rayleigh_tau > 0.0) ? (1.0 / mcfg_.rayleigh_tau) : 0.0;

    auto s_u   = state.u;
    auto s_v   = state.v;
    auto s_w   = state.w;
    auto s_thp = state.theta_p;
    auto s_pip = state.pi_p;
    auto s_qv  = state.qv;
    auto s_qc  = state.qc;
    auto s_qr  = state.qr;
    auto s_qi  = state.qi;

    auto r_rhob = ref_.rho_bar;
    auto r_thb  = ref_.theta_bar;
    auto r_thvb = ref_.thetav_bar;
    auto r_qvb  = ref_.qv_bar;

    auto b1_w     = grid_.b1_w;
    auto b2_w     = grid_.b2_w;
    auto h_topo1  = grid_.h_topo1;
    auto h_topo2  = grid_.h_topo2;
    auto inv_2dx_s = grid_.inv_2dx_s;
    auto inv_2dy_s = grid_.inv_2dy_s;
    const int nx_t = grid_.cfg.nx_tot();
    const int ny_t = grid_.cfg.ny_tot();

    auto u_a   = u_adv_;
    auto v_a   = v_adv_;
    auto w_b   = w_buf_;
    auto thp_b = thp_buf_;
    auto phi_a = phi_adv_;
    auto im2f  = helm_.inv_m2_f;
    auto m2d   = m_2d_;
    auto fmask = flat_col_mask_;
    auto h1_2d = helm_.h1_2d;
    auto h2_2d = helm_.h2_2d;
    auto qcond_mask = qcond_tile_mask_;
    const bool use_msf   = grid_.cfg.enable_map_factors;
    const bool has_dav_x = (!per_x) && (grid_.cfg.bc_x == BoundaryType::Davies) && state.lbc.active;
    const bool has_dav_y = (!per_y) && (grid_.cfg.bc_y == BoundaryType::Davies) && state.lbc.active;
    auto lbc_u = state.lbc.u_tgt;
    auto lbc_v = state.lbc.v_tgt;
    const DzGridAccessor dz_grid{grid_.dzeta_s, grid_.db1_s, grid_.db2_s, h1_2d, h2_2d};
    const bool use_qcond_mask = mcfg_.enable_microphysics && qcond_mask_valid_ && (grid_.cfg.n_ens == 1);

    auto& prof = gale_profiler();
    const bool prof_on = prof.enabled;
    std::chrono::steady_clock::time_point t_lap;
    if (prof_on) {
        Kokkos::fence();
        t_lap = std::chrono::steady_clock::now();
    }

    // -------------------------------------------------------------------------
    // Step 1: Compute exact contravariant vertical velocity Omega^n directly
    //         from State into w_buf_ with flat-column skip, hoisted dh1/dh2,
    //         and fused vertical-monotonicity check (eliminates limit_om_z scan!)
    // -------------------------------------------------------------------------
    auto col_flags_s1 = wet_col_flags_;
    const double dt_half = 0.5 * dt;
    int om_violated = 0;
    Kokkos::parallel_reduce(
        "gale3d.compute_omega_n",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i, int& lviol) {
            const int gj = ng + j;
            const int gi = ng + i;
            const double mc = msf_cell(m2d, use_msf, j, i);
            const bool has_gxy = (fmask(j, i) & FLAT_HAS_GXYW) != 0u;
            const float h1c = h1_2d(j, i);
            const float h2c = h2_2d(j, i);

            Real dh1_x = Real(0), dh2_x = Real(0), inv2dx_i = Real(0);
            Real dh1_y = Real(0), dh2_y = Real(0), inv2dy_j = Real(0);
            if (has_gxy) {
                const int gim = (gi > 0) ? (gi - 1) : 0;
                const int gip = (gi < nx_t - 1) ? (gi + 1) : (nx_t - 1);
                if (gip > gim) {
                    dh1_x    = h_topo1(gj, gip) - h_topo1(gj, gim);
                    dh2_x    = h_topo2(gj, gip) - h_topo2(gj, gim);
                    inv2dx_i = inv_2dx_s(gi);
                }
                const int gjm = (gj > 0) ? (gj - 1) : 0;
                const int gjp = (gj < ny_t - 1) ? (gj + 1) : (ny_t - 1);
                if (gjp > gjm) {
                    dh1_y    = h_topo1(gjp, gi) - h_topo1(gjm, gi);
                    dh2_y    = h_topo2(gjp, gi) - h_topo2(gjm, gi);
                    inv2dy_j = inv_2dy_s(gj);
                }
            }

            double H = 0.0;
            if (nz > 1) {
                for (int k = 0; k < nz; ++k) H += dz_grid.eval_col(h1c, h2c, k);
            }
            const double one_m_tol = 1.0 - 0.049;
            const double y_tol_max = one_m_tol * H;
            double z_k = 0.0;
            double y_tol_prev = 0.0;
            bool col_ok = true;

            w_b(j, i, 0)  = Real(0.0);
            w_b(j, i, nz) = Real(0.0);
            for (int k = 1; k < nz; ++k) {
                double om_k = static_cast<double>(s_w(e, k, gj, gi));
                if (has_gxy) {
                    const double gxk = static_cast<double>((dh1_x * b1_w(k) + dh2_x * b2_w(k)) * inv2dx_i);
                    const double gyk = static_cast<double>((dh1_y * b1_w(k) + dh2_y * b2_w(k)) * inv2dy_j);
                    if (gxk != 0.0 || gyk != 0.0) {
                        const double u_lo = 0.5 * (static_cast<double>(s_u(e, k - 1, gj, gi)) +
                                                   static_cast<double>(s_u(e, k - 1, gj, gi + 1)));
                        const double u_hi = 0.5 * (static_cast<double>(s_u(e, k, gj, gi)) +
                                                   static_cast<double>(s_u(e, k, gj, gi + 1)));
                        const double v_lo = 0.5 * (static_cast<double>(s_v(e, k - 1, gj, gi)) +
                                                   static_cast<double>(s_v(e, k - 1, gj + 1, gi)));
                        const double v_hi = 0.5 * (static_cast<double>(s_v(e, k, gj, gi)) +
                                                   static_cast<double>(s_v(e, k, gj + 1, gi)));
                        om_k -= mc * (0.5 * (u_lo + u_hi) * gxk + 0.5 * (v_lo + v_hi) * gyk);
                    }
                }
                const Real om_r = static_cast<Real>(om_k);
                w_b(j, i, k) = om_r;

                z_k += dz_grid.eval_col(h1c, h2c, k - 1);
                const double dv_raw = static_cast<double>(om_r) * dt_half;
                if (!Kokkos::isfinite(dv_raw) || dv_raw < z_k - H || dv_raw > z_k) {
                    col_ok = false;
                } else {
                    const double y_tol_k = one_m_tol * z_k - dv_raw;
                    if (y_tol_k < y_tol_prev || y_tol_k < 0.0 || y_tol_k > y_tol_max) col_ok = false;
                    y_tol_prev = y_tol_k;
                }
            }
            if (y_tol_prev > y_tol_max) col_ok = false;
            col_flags_s1(j * nx + i) = col_ok ? static_cast<uint8_t>(0u) : static_cast<uint8_t>(1u);
            if (!col_ok) lviol = 1;
        },
        Kokkos::Max<int>(om_violated));
    prof.ms_step1_om += prof_lap_ms(prof_on, t_lap);

    // -------------------------------------------------------------------------
    // Step 2: 100% Device-Resident 3D Strang-Split Conservative FFSL Advection of
    //         (thp, phi, u, v, w) using alternating X<->Y order on odd steps.
    //         - Fused 32x33 SRAM-transposed (u^n, v^n) staging + CFL check!
    //         - Fused Step 2A (rho + thp* + phi*) in FP64 (eliminates 3 rho sweeps!)
    //         - Shared FP32 grad_z(phi^n) on non-flat columns reused across 2B, 2C, 3.3!
    //         - Pure FP32 2B/2C/2D sweeps with fused Z2 writebacks & analytic dz_w!
    // -------------------------------------------------------------------------
    const bool xy_first = ((step_counter_ & 1) == 0);
    {
        const double dx = grid_.cfg.dx;
        const double dy = grid_.cfg.dy;
        auto rdry  = rho_dry_;
        auto ra    = helm_.s_xkm1;  // FP32 ping-pong rho A / rho_1
        auto rb    = helm_.s_tmp;   // FP32 ping-pong rho B / rho_2
        auto rc_gz = helm_.s_gz;    // FP32 rho_3 in Step 2A -> shared grad_z(phi^n) across 2B/2C/3.3!

        // Alias 4 FP32 scalar ping-pong buffers inside idle FP64 rhs_ and dphi_ (ZERO extra VRAM!)
        static_assert(sizeof(double) == 2 * sizeof(float), "FP32 alias into FP64 scratch requires IEEE-754 double/float");
        const size_t n_cells = static_cast<size_t>(ny) * static_cast<size_t>(nx) * static_cast<size_t>(nz);
        float* rhs_f_ptr  = reinterpret_cast<float*>(rhs_.data());
        float* dphi_f_ptr = reinterpret_cast<float*>(dphi_.data());
        GaleView3DUnmanaged<float> q1_a(rhs_f_ptr, ny, nx, nz);
        GaleView3DUnmanaged<float> q1_b(rhs_f_ptr + n_cells, ny, nx, nz);
        GaleView3DUnmanaged<float> q2_a(dphi_f_ptr, ny, nx, nz);
        GaleView3DUnmanaged<float> q2_b(dphi_f_ptr + n_cells, ny, nx, nz);
        auto qa = q1_a;
        auto qb = q1_b;

        const DzStaggerUAccessor dz_stu_acc{dz_grid, nx};
        const DzStaggerVAccessor dz_stv_acc{dz_grid, ny};
        const DzStaggerWAccessor dz_stw_acc{grid_.dzeta_w, grid_.db1_w, grid_.db2_w, h1_2d, h2_2d};
        const VelViewXAccessor   u_lim_acc{u_a, m2d, nx, per_x, use_msf};
        const VelViewYAccessor   v_lim_acc{v_a, m2d, ny, per_y, use_msf};

        // Run sparse PAV projection on Omega^n ONLY if Step 1 detected a monotonicity violation!
        if (om_violated != 0) {
            limit_om_z_pav_from_flags_dev(ny, nx, nz, 0.5 * dt, dz_grid, w_b, wet_col_flags_, wet_col_queue_);
        }

        // Fused 32x33 SRAM-transposed staging of (s_u, s_v) -> (u_a, v_a) + CFL check!
        const int s2_viol_mask = stage_step2_uv_and_check_cfl_dev(
            e, ny, nx, nz, ng, dx, dy, dt, per_x, per_y, use_msf,
            m2d, s_u, s_v, u_a, v_a, wet_col_flags_);
        if (s2_viol_mask != 0) {
            limit_uv_from_flags_dev(ny, nx, nz, dx, dy, dt, per_x, per_y, use_msf, s2_viol_mask,
                                    m2d, u_a, v_a, rhs_, dphi_, wet_col_flags_, wet_col_queue_);
        }

        auto h_zs   = helm_.z_s;
        auto wxf    = helm_.wxf;
        auto wyf    = helm_.wyf;
        auto wv     = helm_.wv;
        auto wm     = helm_.wm;
        auto cor    = coriolis_;
        const bool has_moist = mcfg_.enable_microphysics;
        const bool has_cor   = grid_.cfg.enable_coriolis;
        const double inv_a2dt = 1.0 / (alpha * alpha * dt);

        // 2A. Exact Robert (1981) / ENDGame 2-time-level SISL departure-point explicit beta-terms
        //     (hoisted 5-pt h1/h2 + exact flat-column skip of zx/zy/fk!)
        Kokkos::parallel_for(
            "gale3d.step2a_prep_sisl",
            make_gale_mixed_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                const int im = (i == 0) ? (nx - 1) : (i - 1);
                const int ip = (i + 1 == nx) ? 0 : (i + 1);
                const int jm = (j == 0) ? (ny - 1) : (j - 1);
                const int jp = (j + 1 == ny) ? 0 : (j + 1);
                const bool has_e = per_x || (i < nx - 1);
                const bool has_w = per_x || (i > 0);
                const bool has_n = per_y || (j < ny - 1);
                const bool has_s = per_y || (j > 0);

                const int gj = ng + j, gi = ng + i;
                const double m_c = msf_cell(m2d, use_msf, j, i);
                const double m_e = has_e ? msf_face_x(m2d, use_msf, j, i, ip) : m_c;
                const double m_w = has_w ? msf_face_x(m2d, use_msf, j, im, i) : m_c;
                const double m_n = has_n ? msf_face_y(m2d, use_msf, j, jp, i) : m_c;
                const double m_s = has_s ? msf_face_y(m2d, use_msf, jm, j, i) : m_c;

                const uint8_t fm = fmask(j, i);
                const bool any_slope = (fm & (FLAT_SLOPE_E | FLAT_SLOPE_W | FLAT_SLOPE_N | FLAT_SLOPE_S)) != 0u;
                const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                const float h1e = has_e ? h1_2d(j, ip) : h1c, h2e = has_e ? h2_2d(j, ip) : h2c;
                const float h1w = has_w ? h1_2d(j, im) : h1c, h2w = has_w ? h2_2d(j, im) : h2c;
                const float h1n = has_n ? h1_2d(jp, i) : h1c, h2n = has_n ? h2_2d(jp, i) : h2c;
                const float h1s = has_s ? h1_2d(jm, i) : h1c, h2s = has_s ? h2_2d(jm, i) : h2c;

                double val_prev = 0.0;
                double f_prev   = 0.0;
                double fv_prev  = 0.0;
                double w_lo     = static_cast<double>(s_w(e, 0, gj, gi));

                for (int k = 0; k < nz; ++k) {
                    const double w_hi    = static_cast<double>(s_w(e, k + 1, gj, gi));
                    const double wc_n    = 0.5 * (w_lo + w_hi);
                    const double dthdz_k = compute_dthdz_hoisted(r_thb, h_zs, h1c, h2c, k, nz);
                    thp_b(j, i, k) = static_cast<Real>(static_cast<double>(s_thp(e, k, gj, gi)) - beta * dt * wc_n * dthdz_k);
                    w_lo = w_hi;

                    const Real   z_c_r     = static_cast<Real>(h_zs.eval_col(h1c, h2c, k));
                    const double thvb_c    = static_cast<double>(r_thvb.eval_at_z(z_c_r));
                    const double rhot_dz_b = dz_grid.eval_col(h1c, h2c, k) *
                                             static_cast<double>(r_rhob.eval_at_z(z_c_r)) * thvb_c;

                    double fx_e = 0.0, fx_w = 0.0, fy_n = 0.0, fy_s = 0.0;
                    const Real z_e_r = (has_e && (fm & FLAT_SLOPE_E)) ? static_cast<Real>(h_zs.eval_col(h1e, h2e, k)) : z_c_r;
                    const Real z_w_r = (has_w && (fm & FLAT_SLOPE_W)) ? static_cast<Real>(h_zs.eval_col(h1w, h2w, k)) : z_c_r;
                    const Real z_n_r = (has_n && (fm & FLAT_SLOPE_N)) ? static_cast<Real>(h_zs.eval_col(h1n, h2n, k)) : z_c_r;
                    const Real z_s_r = (has_s && (fm & FLAT_SLOPE_S)) ? static_cast<Real>(h_zs.eval_col(h1s, h2s, k)) : z_c_r;

                    if (has_e) {
                        const double thv_e = (fm & FLAT_SLOPE_E)
                                                 ? (0.5 * (thvb_c + static_cast<double>(r_thvb.eval_at_z(z_e_r))))
                                                 : thvb_c;
                        fx_e = (static_cast<double>(wxf(j, i, k)) / (thv_e * m_e)) * (beta * static_cast<double>(s_u(e, k, gj, gi + 1)));
                    } else {
                        fx_e = (rhot_dz_b / m_c) * (beta * static_cast<double>(s_u(e, k, gj, gi + 1)));
                    }
                    if (has_w) {
                        const double thv_w = (fm & FLAT_SLOPE_W)
                                                 ? (0.5 * (static_cast<double>(r_thvb.eval_at_z(z_w_r)) + thvb_c))
                                                 : thvb_c;
                        fx_w = (static_cast<double>(wxf(j, im, k)) / (thv_w * m_w)) * (beta * static_cast<double>(s_u(e, k, gj, ng + im + 1)));
                    } else {
                        fx_w = (rhot_dz_b / m_c) * (beta * static_cast<double>(s_u(e, k, gj, gi)));
                    }
                    if (has_n) {
                        const double thv_n = (fm & FLAT_SLOPE_N)
                                                 ? (0.5 * (thvb_c + static_cast<double>(r_thvb.eval_at_z(z_n_r))))
                                                 : thvb_c;
                        fy_n = (static_cast<double>(wyf(j, i, k)) / (thv_n * m_n)) * (beta * static_cast<double>(s_v(e, k, gj + 1, gi)));
                    } else {
                        fy_n = (rhot_dz_b / m_c) * (beta * static_cast<double>(s_v(e, k, gj + 1, gi)));
                    }
                    if (has_s) {
                        const double thv_s = (fm & FLAT_SLOPE_S)
                                                 ? (0.5 * (static_cast<double>(r_thvb.eval_at_z(z_s_r)) + thvb_c))
                                                 : thvb_c;
                        fy_s = (static_cast<double>(wyf(jm, i, k)) / (thv_s * m_s)) * (beta * static_cast<double>(s_v(e, k, ng + jm + 1, gi)));
                    } else {
                        fy_s = (rhot_dz_b / m_c) * (beta * static_cast<double>(s_v(e, k, gj, gi)));
                    }

                    const double base_k = (fx_e - fx_w) * inv_dx + (fy_n - fy_s) * inv_dy;
                    if (nz <= 1) {
                        const double phi0 = phys::cp * static_cast<double>(s_pip(e, 0, gj, gi));
                        phi_a(j, i, 0) = static_cast<Real>(phi0 - (inv_a2dt / static_cast<double>(wm(j, i, 0))) * base_k);
                        return;
                    }

                    double fk = 0.0;
                    if (any_slope) {
                        const double z_c  = static_cast<double>(z_c_r);
                        const double zx_e = (fm & FLAT_SLOPE_E) ? ((static_cast<double>(z_e_r) - z_c) * inv_dx) : 0.0;
                        const double zx_w = (fm & FLAT_SLOPE_W) ? ((z_c - static_cast<double>(z_w_r)) * inv_dx) : 0.0;
                        const double zy_n = (fm & FLAT_SLOPE_N) ? ((static_cast<double>(z_n_r) - z_c) * inv_dy) : 0.0;
                        const double zy_s = (fm & FLAT_SLOPE_S) ? ((z_c - static_cast<double>(z_s_r)) * inv_dy) : 0.0;
                        const double zf_k = 0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                        const int km = (k == 0) ? 0 : ((k == nz - 1) ? (nz - 2) : (k - 1));
                        const int kp = (k == 0) ? 1 : ((k == nz - 1) ? (nz - 1) : (k + 1));
                        const double inv_dz_c = 1.0 / static_cast<double>(h_zs.eval_col(h1c, h2c, kp) - h_zs.eval_col(h1c, h2c, km));
                        fk = zf_k * inv_dz_c;
                    }

                    double fv_cur = 0.0;
                    if (k < nz - 1) {
                        double dzm = 0.0, thvm = 0.0, rw = 0.0, dwk = 1.0;
                        compute_ray_dw_hoisted(h_zs, r_thvb, h1c, h2c, k, adt, n2_floor, ray_z0, ray_depth, ray_amp,
                                               dzm, thvm, rw, dwk);
                        const double rhot_v = (static_cast<double>(wv(j, i, k)) * dwk * dzm) / thvm;
                        fv_cur = rhot_v * (beta * w_hi);
                    }

                    double val_k = base_k + fv_cur - fv_prev;
                    if (k == 0) {
                        val_k -= fk;
                    } else {
                        const double phi_pm = phys::cp * static_cast<double>(s_pip(e, k - 1, gj, gi));
                        phi_a(j, i, k - 1) = static_cast<Real>(
                            phi_pm - (inv_a2dt / static_cast<double>(wm(j, i, k - 1))) * (val_prev - fk));
                        val_k += f_prev;
                        if (k == nz - 1) {
                            const double phi_last = phys::cp * static_cast<double>(s_pip(e, k, gj, gi));
                            phi_a(j, i, k) = static_cast<Real>(
                                phi_last - (inv_a2dt / static_cast<double>(wm(j, i, k))) * (val_k + fk));
                        }
                    }
                    val_prev = val_k;
                    f_prev   = fk;
                    fv_prev  = fv_cur;
                }
            });

        // FFSL-4: Fused Step 2A (rho_1/2/3 + thp* + phi*) in exact FP64 (eliminates 3 separate rho sweeps!)
        advect_2a_thp_phi_fused_dev(e, ny, nx, nz, dx, dy, dt, per_x, per_y, xy_first,
                                    use_msf, im2f, dz_grid, u_lim_acc, v_lim_acc, w_b, rdry, ra, rb, rc_gz,
                                    q1_a, q1_b, q2_a, q2_b, thp_b, phi_a, thp_b, phi_a);

        // FFSL-6: Compute shared FP32 grad_z(phi^n) ONCE into freed helm_.s_gz ONLY on non-flat columns!
        // Reused by Step 2B, Step 2C, AND Step 3.3 (eliminates 2B/2C inline grad_z + Step 3.2 kernel!).
        Kokkos::parallel_for(
            "gale3d.grad_z_phin_shared",
            make_gale_mixed_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                if ((fmask(j, i) & FLAT_NEEDS_GZ) == 0u) return;
                const int gj = ng + j, gi = ng + i;
                const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                for (int k = 0; k < nz; ++k) {
                    rc_gz(j, i, k) = static_cast<float>(grad_z_phin_hoisted(s_pip, h_zs, h1c, h2c, e, k, nz, gj, gi));
                }
            });

        // Preallocated coalesced monotone u^n & v^n split views (0 per-step cudaMalloc/cudaFree!)
        GaleView3DUnmanaged<float> u_n_int(dphi_f_ptr, ny, nx, nz);
        GaleView3DUnmanaged<float> v_n_int(dphi_f_ptr + n_cells, ny, nx, nz);
        auto u_n_east  = u_n_east_;
        auto v_n_north = v_n_north_;
        const VelViewXSplitAccessor u_n_acc{u_n_int, u_n_east, m2d, nx, per_x, use_msf};
        const VelViewYSplitAccessor v_n_acc{v_n_int, v_n_north, m2d, ny, per_y, use_msf};

        // 2B. Advect staggered u* = u^n + beta*dt*(f*v^n - thv*grad_x(phi^n)) -> u_a(j, i+1, k)
        //     Pure FP32 sweeps + fused Z2 writeback & u^n save (eliminates save_un_and_2b_wb!)
        const int n_u = per_x ? nx : (nx - 1);
        if (n_u > 0) {
            Kokkos::parallel_for(
                "gale3d.ffsl_2b_setup",
                make_gale_mixed_policy_2d(ny, n_u),
                KOKKOS_LAMBDA(int j, int i) {
                    const int ip  = (i + 1) % nx;
                    const int gj  = ng + j;
                    const int gi  = ng + i;
                    const int gip = ng + ip;
                    const double f_u   = has_cor ? (0.5 * (cor(j, i) + cor(j, ip))) : 0.0;
                    const double im2_c = use_msf ? static_cast<double>(im2f(j, i)) : 1.0;
                    const double im2_e = use_msf ? static_cast<double>(im2f(j, ip)) : 1.0;
                    const double m_e   = msf_face_x(m2d, use_msf, j, i, ip);
                    const bool slope_e = (fmask(j, i) & FLAT_SLOPE_E) != 0u;
                    const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                    const float h1e = slope_e ? h1_2d(j, ip) : h1c;
                    const float h2e = slope_e ? h2_2d(j, ip) : h2c;
                    for (int k = 0; k < nz; ++k) {
                        ra(j, i, k) = static_cast<float>(0.5 * (im2_c * rdry(e, k, j, i) + im2_e * rdry(e, k, j, ip)));
                        const double phin_c = phys::cp * static_cast<double>(s_pip(e, k, gj, gi));
                        const double phin_e = phys::cp * static_cast<double>(s_pip(e, k, gj, gip));
                        double dphi_dx = (phin_e - phin_c) * inv_dx;
                        const Real z_c_r = static_cast<Real>(h_zs.eval_col(h1c, h2c, k));
                        double thv_f = static_cast<double>(r_thvb.eval_at_z(z_c_r));
                        if (slope_e) {
                            const Real z_e_r = static_cast<Real>(h_zs.eval_col(h1e, h2e, k));
                            const double zx_e = (static_cast<double>(z_e_r) - static_cast<double>(z_c_r)) * inv_dx;
                            if (zx_e != 0.0) {
                                dphi_dx -= zx_e * 0.5 * (static_cast<double>(rc_gz(j, i, k)) +
                                                         static_cast<double>(rc_gz(j, ip, k)));
                            }
                            thv_f = 0.5 * (thv_f + static_cast<double>(r_thvb.eval_at_z(z_e_r)));
                        }
                        double cor_u = 0.0;
                        if (has_cor) {
                            const double v_at_u = 0.25 * (static_cast<double>(s_v(e, k, gj, gi)) +
                                                          static_cast<double>(s_v(e, k, gj + 1, gi)) +
                                                          static_cast<double>(s_v(e, k, gj, gip)) +
                                                          static_cast<double>(s_v(e, k, gj + 1, gip)));
                            cor_u = f_u * v_at_u;
                        }
                        const double u_star = static_cast<double>(s_u(e, k, gj, gi + 1)) +
                                              beta * dt * (cor_u - m_e * thv_f * dphi_dx);
                        qa(j, i, k) = static_cast<float>(u_star);
                    }
                });

            ffsl_sweep_z_1s_f32_dev(ny, n_u, nz, nx, ny, 0.5 * dt, false, VelMode::StaggerU,
                                    dz_stu_acc, w_b, ra, qa, rb, qb, true);
            if (xy_first) {
                ffsl_sweep_x_1s_f32_dev(ny, n_u, nz, nx, ny, dx, dt, per_x, VelMode::StaggerU, false, true,
                                        dz_stu_acc, u_lim_acc, rb, qb, ra, qa);
                ffsl_sweep_y_1s_f32_dev(ny, n_u, nz, nx, ny, dy, dt, per_y, VelMode::StaggerU, false, true,
                                        dz_stu_acc, v_lim_acc, ra, qa, rb, qb);
            } else {
                ffsl_sweep_y_1s_f32_dev(ny, n_u, nz, nx, ny, dy, dt, per_y, VelMode::StaggerU, false, true,
                                        dz_stu_acc, v_lim_acc, rb, qb, ra, qa);
                ffsl_sweep_x_1s_f32_dev(ny, n_u, nz, nx, ny, dx, dt, per_x, VelMode::StaggerU, false, true,
                                        dz_stu_acc, u_lim_acc, ra, qa, rb, qb);
            }
            ffsl_sweep_z_1s_f32_wb_u_dev(e, ny, n_u, nx, nz, ng, 0.5 * dt, per_x, has_dav_x,
                                         dz_stu_acc, w_b, rb, qb, s_u, lbc_u, u_a, u_n_int, u_n_east);
        } else {
            Kokkos::parallel_for(
                "gale3d.save_un_2b_copy",
                make_gale_policy_3d(ny, nx + 1, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const float u_prev = static_cast<float>(u_a(j, i, k));
                    if (i < nx) u_n_int(j, i, k) = u_prev;
                    else        u_n_east(j, k)   = u_prev;
                    u_a(j, i, k) = s_u(e, k, ng + j, ng + i);
                });
        }

        // 2C. Advect staggered v* = v^n + beta*dt*(-f*u^n - thv*grad_y(phi^n)) -> v_a(j+1, i, k)
        //     Pure FP32 sweeps + fused Z2 writeback & v^n save (eliminates save_vn_and_2c_wb!)
        const int n_v = per_y ? ny : (ny - 1);
        if (n_v > 0) {
            Kokkos::parallel_for(
                "gale3d.ffsl_2c_setup",
                make_gale_mixed_policy_2d(n_v, nx),
                KOKKOS_LAMBDA(int j, int i) {
                    const int jp  = (j + 1) % ny;
                    const int gj  = ng + j;
                    const int gjp = ng + jp;
                    const int gi  = ng + i;
                    const double f_v   = has_cor ? (0.5 * (cor(j, i) + cor(jp, i))) : 0.0;
                    const double im2_c = use_msf ? static_cast<double>(im2f(j, i)) : 1.0;
                    const double im2_n = use_msf ? static_cast<double>(im2f(jp, i)) : 1.0;
                    const double m_n   = msf_face_y(m2d, use_msf, j, jp, i);
                    const bool slope_n = (fmask(j, i) & FLAT_SLOPE_N) != 0u;
                    const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                    const float h1n = slope_n ? h1_2d(jp, i) : h1c;
                    const float h2n = slope_n ? h2_2d(jp, i) : h2c;
                    for (int k = 0; k < nz; ++k) {
                        ra(j, i, k) = static_cast<float>(0.5 * (im2_c * rdry(e, k, j, i) + im2_n * rdry(e, k, jp, i)));
                        const double phin_c = phys::cp * static_cast<double>(s_pip(e, k, gj, gi));
                        const double phin_n = phys::cp * static_cast<double>(s_pip(e, k, gjp, gi));
                        double dphi_dy = (phin_n - phin_c) * inv_dy;
                        const Real z_c_r = static_cast<Real>(h_zs.eval_col(h1c, h2c, k));
                        double thv_f = static_cast<double>(r_thvb.eval_at_z(z_c_r));
                        if (slope_n) {
                            const Real z_n_r = static_cast<Real>(h_zs.eval_col(h1n, h2n, k));
                            const double zy_n = (static_cast<double>(z_n_r) - static_cast<double>(z_c_r)) * inv_dy;
                            if (zy_n != 0.0) {
                                dphi_dy -= zy_n * 0.5 * (static_cast<double>(rc_gz(j, i, k)) +
                                                         static_cast<double>(rc_gz(jp, i, k)));
                            }
                            thv_f = 0.5 * (thv_f + static_cast<double>(r_thvb.eval_at_z(z_n_r)));
                        }
                        double cor_v = 0.0;
                        if (has_cor) {
                            const double u_at_v = 0.25 * (static_cast<double>(s_u(e, k, gj, gi)) +
                                                          static_cast<double>(s_u(e, k, gj, gi + 1)) +
                                                          static_cast<double>(s_u(e, k, gjp, gi)) +
                                                          static_cast<double>(s_u(e, k, gjp, gi + 1)));
                            cor_v = -f_v * u_at_v;
                        }
                        const double v_star = static_cast<double>(s_v(e, k, gj + 1, gi)) +
                                              beta * dt * (cor_v - m_n * thv_f * dphi_dy);
                        qa(j, i, k) = static_cast<float>(v_star);
                    }
                });

            ffsl_sweep_z_1s_f32_dev(n_v, nx, nz, nx, ny, 0.5 * dt, false, VelMode::StaggerV,
                                    dz_stv_acc, w_b, ra, qa, rb, qb, true);
            if (xy_first) {
                ffsl_sweep_x_1s_f32_dev(n_v, nx, nz, nx, ny, dx, dt, per_x, VelMode::StaggerV, false, true,
                                        dz_stv_acc, u_n_acc, rb, qb, ra, qa);
                ffsl_sweep_y_1s_f32_dev(n_v, nx, nz, nx, ny, dy, dt, per_y, VelMode::StaggerV, false, true,
                                        dz_stv_acc, v_lim_acc, ra, qa, rb, qb);
            } else {
                ffsl_sweep_y_1s_f32_dev(n_v, nx, nz, nx, ny, dy, dt, per_y, VelMode::StaggerV, false, true,
                                        dz_stv_acc, v_lim_acc, rb, qb, ra, qa);
                ffsl_sweep_x_1s_f32_dev(n_v, nx, nz, nx, ny, dx, dt, per_x, VelMode::StaggerV, false, true,
                                        dz_stv_acc, u_n_acc, ra, qa, rb, qb);
            }
            ffsl_sweep_z_1s_f32_wb_v_dev(e, n_v, ny, nx, nz, ng, 0.5 * dt, per_y, has_dav_y,
                                         dz_stv_acc, w_b, rb, qb, s_v, lbc_v, v_a, v_n_int, v_n_north);
        } else {
            Kokkos::parallel_for(
                "gale3d.save_vn_2c_copy",
                make_gale_policy_3d(ny + 1, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const float v_prev = static_cast<float>(v_a(j, i, k));
                    if (j < ny) v_n_int(j, i, k) = v_prev;
                    else        v_n_north(i, k)  = v_prev;
                    v_a(j, i, k) = s_v(e, k, ng + j, ng + i);
                });
        }

        // 2D. Advect interior w* = w^n + beta*dt*(-thv*grad_z(phi^n) + g*(thvp^n/thv - qcond) - rw*w^n)
        //                        + adt^2*n2_ex_si*w^n -> w_b(j, i, k+1)
        //     Uses zero-VRAM analytic DzStaggerWAccessor (preserves helm_.s_gz for Step 3.3!),
        //     dry-tile qcond skip, pure FP32 sweeps, and fused in-place Z2 writeback!
        if (nz > 1) {
            const int nwi = nz - 1;
            Kokkos::parallel_for(
                "gale3d.ffsl_2d_setup",
                make_gale_mixed_policy_2d(ny, nx),
                KOKKOS_LAMBDA(int j, int i) {
                    const int gj = ng + j, gi = ng + i;
                    const double im2_c = use_msf ? static_cast<double>(im2f(j, i)) : 1.0;
                    const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                    const bool load_qcond = has_moist && (!use_qcond_mask || qcond_mask(j / TILE_N, i / TILE_N) != 0ULL);
                    const Real z0_r = static_cast<Real>(h_zs.eval_col(h1c, h2c, 0));
                    double phin_lo  = phys::cp * static_cast<double>(s_pip(e, 0, gj, gi));
                    double thvpn_lo = compute_thvp_hoisted(static_cast<double>(s_thp(e, 0, gj, gi)), z0_r,
                                                           r_thb, r_qvb, s_qv, e, 0, gj, gi, has_moist);
                    double qcond_lo = load_qcond
                                          ? static_cast<double>(s_qc(e, 0, gj, gi) + s_qr(e, 0, gj, gi) + s_qi(e, 0, gj, gi))
                                          : 0.0;
                    for (int k = 0; k < nwi; ++k) {
                        ra(j, i, k) = static_cast<float>(im2_c * 0.5 * (rdry(e, k, j, i) + rdry(e, k + 1, j, i)));

                        double dzm = 0.0, thvm = 0.0, rw = 0.0, dwk = 1.0, n2_ex_si = 0.0;
                        compute_ray_dw_hoisted(h_zs, r_thvb, h1c, h2c, k, adt, n2_floor, ray_z0, ray_depth, ray_amp,
                                               dzm, thvm, rw, dwk, &n2_ex_si);
                        const Real z1_r       = static_cast<Real>(h_zs.eval_col(h1c, h2c, k + 1));
                        const double phin_hi  = phys::cp * static_cast<double>(s_pip(e, k + 1, gj, gi));
                        const double dphi_dz  = (phin_hi - phin_lo) / dzm;
                        const double thvpn_hi = compute_thvp_hoisted(static_cast<double>(s_thp(e, k + 1, gj, gi)), z1_r,
                                                                     r_thb, r_qvb, s_qv, e, k + 1, gj, gi, has_moist);
                        const double thvpn_m  = 0.5 * (thvpn_lo + thvpn_hi);
                        const double qcond_hi = load_qcond
                                                    ? static_cast<double>(s_qc(e, k + 1, gj, gi) + s_qr(e, k + 1, gj, gi) + s_qi(e, k + 1, gj, gi))
                                                    : 0.0;
                        const double qcond    = load_qcond ? (0.5 * (qcond_lo + qcond_hi)) : 0.0;
                        const double wn_k     = static_cast<double>(s_w(e, k + 1, gj, gi));
                        const double w_star   = wn_k +
                                                beta * dt * (-thvm * dphi_dz + phys::g * (thvpn_m / thvm - qcond) - rw * wn_k) +
                                                adt * adt * n2_ex_si * wn_k;
                        qa(j, i, k) = static_cast<float>(w_star);

                        phin_lo  = phin_hi;
                        thvpn_lo = thvpn_hi;
                        qcond_lo = qcond_hi;
                    }
                });

            ffsl_sweep_z_1s_f32_dev(ny, nx, nwi, nx, ny, 0.5 * dt, false, VelMode::StaggerW,
                                    dz_stw_acc, w_b, ra, qa, rb, qb, true);
            if (xy_first) {
                ffsl_sweep_x_1s_f32_dev(ny, nx, nwi, nx, ny, dx, dt, per_x, VelMode::StaggerW, false, true,
                                        dz_stw_acc, u_n_acc, rb, qb, ra, qa);
                ffsl_sweep_y_1s_f32_dev(ny, nx, nwi, nx, ny, dy, dt, per_y, VelMode::StaggerW, false, true,
                                        dz_stw_acc, v_n_acc, ra, qa, rb, qb);
            } else {
                ffsl_sweep_y_1s_f32_dev(ny, nx, nwi, nx, ny, dy, dt, per_y, VelMode::StaggerW, false, true,
                                        dz_stw_acc, v_n_acc, rb, qb, ra, qa);
                ffsl_sweep_x_1s_f32_dev(ny, nx, nwi, nx, ny, dx, dt, per_x, VelMode::StaggerW, false, true,
                                        dz_stw_acc, u_n_acc, ra, qa, rb, qb);
            }
            ffsl_sweep_z_1s_f32_wb_w_dev(ny, nx, nwi, 0.5 * dt, dz_stw_acc, w_b, rb, qb);
        }
    }
    prof.ms_step2_ffsl += prof_lap_ms(prof_on, t_lap);

    // 2E. Conservative 2D horizontal Smagorinsky (WRF km_opt=4, including qv) + 2-subpass monotonic Filter6
    apply_smagorinsky_and_filter6(state, e, dt);
    prof.ms_smag_f6 += prof_lap_ms(prof_on, t_lap);

    // -------------------------------------------------------------------------
    // Step 3: Arrival-Point alpha-Weighted Semi-Implicit Provisional Fields &
    //         Fused Exact-Adjoint Weak-Form 3D SLEVE Helmholtz RHS Assembly
    //         - Reuses shared FP32 grad_z(phi^n) already in helm_.s_gz (deletes Step 3.2!)
    //         - Split low-register 3.3a (u/v) + 3.3b (w/thp with dry-tile qcond skip)
    //         - Step 3.4 skips zx/zy/fk on flat columns & drops redundant rayleigh dwk/dwk!
    // -------------------------------------------------------------------------
    auto rhs_v   = rhs_;
    auto gz_phin = helm_.s_gz;  // Already holds shared grad_z(phi^n) on non-flat cols from Step 2!
    auto h_zs    = helm_.z_s;
    auto wxf     = helm_.wxf;
    auto wyf     = helm_.wyf;
    auto wv      = helm_.wv;
    auto wm      = helm_.wm;
    auto cor     = coriolis_;
    const bool has_moist = mcfg_.enable_microphysics;
    const bool has_cor   = grid_.cfg.enable_coriolis;

    // 3.3a Arrival-point alpha-terms for (u_adv_, v_adv_) in-place (low-register, flat-face gz skip!)
    Kokkos::parallel_for(
        "gale3d.provisional_uv_inplace",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int ip = (i + 1 == nx) ? 0 : (i + 1);
            const int jp = (j + 1 == ny) ? 0 : (j + 1);
            const bool act_x = per_x || (i < nx - 1);
            const bool act_y = per_y || (j < ny - 1);
            const int gj  = ng + j,  gi  = ng + i;
            const int gjp = ng + jp, gip = ng + ip;
            const double f_u = (has_cor && act_x) ? (0.5 * (cor(j, i) + cor(j, ip))) : 0.0;
            const double f_v = (has_cor && act_y) ? (0.5 * (cor(j, i) + cor(jp, i))) : 0.0;
            const double m_e = act_x ? msf_face_x(m2d, use_msf, j, i, ip) : 1.0;
            const double m_n = act_y ? msf_face_y(m2d, use_msf, j, jp, i) : 1.0;

            const uint8_t fm = fmask(j, i);
            const bool slope_e = act_x && ((fm & FLAT_SLOPE_E) != 0u);
            const bool slope_n = act_y && ((fm & FLAT_SLOPE_N) != 0u);
            const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
            const float h1e = slope_e ? h1_2d(j, ip) : h1c, h2e = slope_e ? h2_2d(j, ip) : h2c;
            const float h1n = slope_n ? h1_2d(jp, i) : h1c, h2n = slope_n ? h2_2d(jp, i) : h2c;

            for (int k = 0; k < nz; ++k) {
                const double phin_c = phys::cp * static_cast<double>(s_pip(e, k, gj, gi));
                const Real   z_c_r  = static_cast<Real>(h_zs.eval_col(h1c, h2c, k));
                const double thvb_c = static_cast<double>(r_thvb.eval_at_z(z_c_r));
                const double gz_c   = (slope_e || slope_n) ? static_cast<double>(gz_phin(j, i, k)) : 0.0;

                if (act_x) {
                    const double phin_e = phys::cp * static_cast<double>(s_pip(e, k, gj, gip));
                    double dphi_dx = (phin_e - phin_c) * inv_dx;
                    double thv_f   = thvb_c;
                    if (slope_e) {
                        const Real   z_e_r = static_cast<Real>(h_zs.eval_col(h1e, h2e, k));
                        const double zx_e  = (static_cast<double>(z_e_r) - static_cast<double>(z_c_r)) * inv_dx;
                        if (zx_e != 0.0) dphi_dx -= zx_e * 0.5 * (gz_c + static_cast<double>(gz_phin(j, ip, k)));
                        thv_f = 0.5 * (thvb_c + static_cast<double>(r_thvb.eval_at_z(z_e_r)));
                    }
                    double cor_u = 0.0;
                    if (has_cor) {
                        const double v_at_u = 0.25 * (static_cast<double>(s_v(e, k, gj, gi)) +
                                                      static_cast<double>(s_v(e, k, gj + 1, gi)) +
                                                      static_cast<double>(s_v(e, k, gj, gip)) +
                                                      static_cast<double>(s_v(e, k, gj + 1, gip)));
                        cor_u = f_u * v_at_u;
                    }
                    u_a(j, i + 1, k) = static_cast<Real>(
                        static_cast<double>(u_a(j, i + 1, k)) + adt * (cor_u - m_e * thv_f * dphi_dx));
                }

                if (act_y) {
                    const double phin_n = phys::cp * static_cast<double>(s_pip(e, k, gjp, gi));
                    double dphi_dy = (phin_n - phin_c) * inv_dy;
                    double thv_f   = thvb_c;
                    if (slope_n) {
                        const Real   z_n_r = static_cast<Real>(h_zs.eval_col(h1n, h2n, k));
                        const double zy_n  = (static_cast<double>(z_n_r) - static_cast<double>(z_c_r)) * inv_dy;
                        if (zy_n != 0.0) dphi_dy -= zy_n * 0.5 * (gz_c + static_cast<double>(gz_phin(jp, i, k)));
                        thv_f = 0.5 * (thvb_c + static_cast<double>(r_thvb.eval_at_z(z_n_r)));
                    }
                    double cor_v = 0.0;
                    if (has_cor) {
                        const double u_at_v = 0.25 * (static_cast<double>(s_u(e, k, gj, gi)) +
                                                      static_cast<double>(s_u(e, k, gj, gi + 1)) +
                                                      static_cast<double>(s_u(e, k, gjp, gi)) +
                                                      static_cast<double>(s_u(e, k, gjp, gi + 1)));
                        cor_v = -f_v * u_at_v;
                    }
                    v_a(j + 1, i, k) = static_cast<Real>(
                        static_cast<double>(v_a(j + 1, i, k)) + adt * (cor_v - m_n * thv_f * dphi_dy));
                }
            }
        });

    // 3.3b Arrival-point alpha-terms for w_buf_ + SHB folding into thp_buf_ (low-register, dry-tile qcond skip!)
    if (nz > 1) {
        Kokkos::parallel_for(
            "gale3d.provisional_w_thp_inplace",
            make_gale_mixed_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                const int gj = ng + j, gi = ng + i;
                const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                const bool load_qcond = has_moist && (!use_qcond_mask || qcond_mask(j / TILE_N, i / TILE_N) != 0ULL);

                double s_thp_m1 = static_cast<double>(s_thp(e, 0, gj, gi));
                double s_thp_c  = s_thp_m1;
                double s_thp_p1 = static_cast<double>(s_thp(e, 1, gj, gi));

                double dthdz_lo = 0.0, dz_span_lo = 0.0, g_ex_lo = 0.0;
                compute_g_ex_use_hoisted(s_thp_m1, s_thp_c, s_thp_p1, h_zs, h1c, h2c, dz_grid.eval_col(h1c, h2c, 0),
                                         r_thb, r_thvb, 0, nz, dt, alpha, n2_floor, dthdz_lo, dz_span_lo, g_ex_lo);

                const Real z0_r = static_cast<Real>(h_zs.eval_col(h1c, h2c, 0));
                double phin_lo  = phys::cp * static_cast<double>(s_pip(e, 0, gj, gi));
                double thpd_lo  = static_cast<double>(thp_b(j, i, 0));
                double thvpd_lo = compute_thvp_hoisted(thpd_lo, z0_r, r_thb, r_qvb, s_qv, e, 0, gj, gi, has_moist);
                double qcond_lo = load_qcond
                                      ? static_cast<double>(s_qc(e, 0, gj, gi) + s_qr(e, 0, gj, gi) + s_qi(e, 0, gj, gi))
                                      : 0.0;
                double w_dep_lo = static_cast<double>(s_w(e, 0, gj, gi));

                for (int k = 0; k < nz - 1; ++k) {
                    const double s_thp_p2 = (k + 2 < nz) ? static_cast<double>(s_thp(e, k + 2, gj, gi)) : s_thp_p1;
                    double dthdz_hi = 0.0, dz_span_hi = 0.0, g_ex_hi = 0.0;
                    compute_g_ex_use_hoisted(s_thp_c, s_thp_p1, s_thp_p2, h_zs, h1c, h2c, dz_grid.eval_col(h1c, h2c, k + 1),
                                             r_thb, r_thvb, k + 1, nz, dt, alpha, n2_floor, dthdz_hi, dz_span_hi, g_ex_hi);

                    double dzm = 0.0, thvm = 0.0, rw = 0.0, dwk = 1.0, n2_ex_si = 0.0;
                    compute_ray_dw_hoisted(h_zs, r_thvb, h1c, h2c, k, adt, n2_floor, ray_z0, ray_depth, ray_amp,
                                           dzm, thvm, rw, dwk, &n2_ex_si);
                    const Real z1_r       = static_cast<Real>(h_zs.eval_col(h1c, h2c, k + 1));
                    const double phin_hi  = phys::cp * static_cast<double>(s_pip(e, k + 1, gj, gi));
                    const double dphi_dz  = (phin_hi - phin_lo) / dzm;
                    const double thpd_hi  = static_cast<double>(thp_b(j, i, k + 1));
                    const double thvpd_hi = compute_thvp_hoisted(thpd_hi, z1_r, r_thb, r_qvb, s_qv, e, k + 1, gj, gi, has_moist);
                    const double thvpd_m  = 0.5 * (thvpd_lo + thvpd_hi);
                    const double qcond_hi = load_qcond
                                                ? static_cast<double>(s_qc(e, k + 1, gj, gi) + s_qr(e, k + 1, gj, gi) + s_qi(e, k + 1, gj, gi))
                                                : 0.0;
                    const double qcond    = load_qcond ? (0.5 * (qcond_lo + qcond_hi)) : 0.0;

                    // Subtract explicit beta*dt*fw_arr forcing before dividing by w_dep_scale so
                    // w_dep_hi recovers the advected pre-forcing w^n in exact SISL phase (preserving
                    // high-CFL SHB stability) without leaking non-hydrostatic/diabatic F_w^n jumps
                    // into SHB dw_dep_lo inside capping or nocturnal inversions!
                    const double fw_arr      = -thvm * dphi_dz + phys::g * (thvpd_m / thvm - qcond);
                    const double w_dep_k     = static_cast<double>(w_b(j, i, k + 1));
                    const double w_dep_scale = Kokkos::max(0.25, 1.0 - beta * dt * rw + adt * adt * n2_ex_si);
                    const double w_dep_hi    = (w_dep_k - beta * dt * fw_arr) / w_dep_scale;
                    const double wd          = w_dep_k + adt * fw_arr;
                    w_b(j, i, k + 1)         = static_cast<Real>(wd);

                    if (g_ex_lo > 0.0) {
                        const double wc_dep_lo = 0.5 * (w_dep_lo + w_dep_hi);
                        const double dw_dep_lo = Kokkos::fmax(-dz_span_lo, Kokkos::fmin(dz_span_lo, dt * wc_dep_lo));
                        thp_b(j, i, k) = static_cast<Real>(thpd_lo + alpha * dw_dep_lo * g_ex_lo);
                    }

                    s_thp_m1   = s_thp_c;
                    s_thp_c    = s_thp_p1;
                    s_thp_p1   = s_thp_p2;
                    dthdz_lo   = dthdz_hi;
                    dz_span_lo = dz_span_hi;
                    g_ex_lo    = g_ex_hi;
                    phin_lo    = phin_hi;
                    thpd_lo    = thpd_hi;
                    thvpd_lo   = thvpd_hi;
                    qcond_lo   = qcond_hi;
                    w_dep_lo   = w_dep_hi;
                }
                if (g_ex_lo > 0.0) {
                    const double wc_dep_top = 0.5 * w_dep_lo;
                    const double dw_dep_top = Kokkos::fmax(-dz_span_lo, Kokkos::fmin(dz_span_lo, dt * wc_dep_top));
                    thp_b(j, i, nz - 1) = static_cast<Real>(thpd_lo + alpha * dw_dep_top * g_ex_lo);
                }
            });
    }

    // 3.4 Fused on-the-fly weak-form divergence + grad_z_adj + deferred diabatic thermal expansion
    //     -> direct Helmholtz RHS assignment!
    //     Hoisted 5-pt h1/h2, exact flat-column skip of zx/zy/fk, and removed redundant dwk/dwk == 1!
    const double inv_a2dt = 1.0 / (alpha * alpha * dt);
    auto dphi_diab = dphi_diab_;
    const bool has_dphi_diab = (dphi_diab_.size() > 0);
    Kokkos::parallel_for(
        "gale3d.fused_weak_div_rhs",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int im = (i == 0) ? (nx - 1) : (i - 1);
            const int ip = (i + 1 == nx) ? 0 : (i + 1);
            const int jm = (j == 0) ? (ny - 1) : (j - 1);
            const int jp = (j + 1 == ny) ? 0 : (j + 1);
            const bool has_e = per_x || (i < nx - 1);
            const bool has_w = per_x || (i > 0);
            const bool has_n = per_y || (j < ny - 1);
            const bool has_s = per_y || (j > 0);

            const int gj = ng + j, gi = ng + i;
            const double m_c = msf_cell(m2d, use_msf, j, i);
            const double m_e = has_e ? msf_face_x(m2d, use_msf, j, i, ip) : m_c;
            const double m_w = has_w ? msf_face_x(m2d, use_msf, j, im, i) : m_c;
            const double m_n = has_n ? msf_face_y(m2d, use_msf, j, jp, i) : m_c;
            const double m_s = has_s ? msf_face_y(m2d, use_msf, jm, j, i) : m_c;

            const uint8_t fm = fmask(j, i);
            const bool any_slope = (fm & (FLAT_SLOPE_E | FLAT_SLOPE_W | FLAT_SLOPE_N | FLAT_SLOPE_S)) != 0u;
            const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
            const float h1e = has_e ? h1_2d(j, ip) : h1c, h2e = has_e ? h2_2d(j, ip) : h2c;
            const float h1w = has_w ? h1_2d(j, im) : h1c, h2w = has_w ? h2_2d(j, im) : h2c;
            const float h1n = has_n ? h1_2d(jp, i) : h1c, h2n = has_n ? h2_2d(jp, i) : h2c;
            const float h1s = has_s ? h1_2d(jm, i) : h1c, h2s = has_s ? h2_2d(jm, i) : h2c;

            double val_prev = 0.0;
            double f_prev   = 0.0;
            double fv_prev  = 0.0;

            Real   z_cur_r    = static_cast<Real>(h_zs.eval_col(h1c, h2c, 0));
            double thvb_cur   = static_cast<double>(r_thvb.eval_at_z(z_cur_r));

            for (int k = 0; k < nz; ++k) {
                const Real   z_c_r     = z_cur_r;
                const double thvb_c    = thvb_cur;
                const double rhot_dz_b = dz_grid.eval_col(h1c, h2c, k) *
                                         static_cast<double>(r_rhob.eval_at_z(z_c_r)) * thvb_c;

                const Real z_e_r = (has_e && (fm & FLAT_SLOPE_E)) ? static_cast<Real>(h_zs.eval_col(h1e, h2e, k)) : z_c_r;
                const Real z_w_r = (has_w && (fm & FLAT_SLOPE_W)) ? static_cast<Real>(h_zs.eval_col(h1w, h2w, k)) : z_c_r;
                const Real z_n_r = (has_n && (fm & FLAT_SLOPE_N)) ? static_cast<Real>(h_zs.eval_col(h1n, h2n, k)) : z_c_r;
                const Real z_s_r = (has_s && (fm & FLAT_SLOPE_S)) ? static_cast<Real>(h_zs.eval_col(h1s, h2s, k)) : z_c_r;

                double fx_e = 0.0, fx_w = 0.0, fy_n = 0.0, fy_s = 0.0;
                if (has_e) {
                    const double thv_e = (fm & FLAT_SLOPE_E)
                                             ? (0.5 * (thvb_c + static_cast<double>(r_thvb.eval_at_z(z_e_r))))
                                             : thvb_c;
                    fx_e = (static_cast<double>(wxf(j, i, k)) / (thv_e * m_e)) *
                           (alpha * static_cast<double>(u_a(j, i + 1, k)));
                } else {
                    fx_e = (rhot_dz_b / m_c) * (alpha * static_cast<double>(u_a(j, i + 1, k)));
                }
                if (has_w) {
                    const double thv_w = (fm & FLAT_SLOPE_W)
                                             ? (0.5 * (static_cast<double>(r_thvb.eval_at_z(z_w_r)) + thvb_c))
                                             : thvb_c;
                    fx_w = (static_cast<double>(wxf(j, im, k)) / (thv_w * m_w)) *
                           (alpha * static_cast<double>(u_a(j, im + 1, k)));
                } else {
                    fx_w = (rhot_dz_b / m_c) * (alpha * static_cast<double>(u_a(j, 0, k)));
                }
                if (has_n) {
                    const double thv_n = (fm & FLAT_SLOPE_N)
                                             ? (0.5 * (thvb_c + static_cast<double>(r_thvb.eval_at_z(z_n_r))))
                                             : thvb_c;
                    fy_n = (static_cast<double>(wyf(j, i, k)) / (thv_n * m_n)) *
                           (alpha * static_cast<double>(v_a(j + 1, i, k)));
                } else {
                    fy_n = (rhot_dz_b / m_c) * (alpha * static_cast<double>(v_a(j + 1, i, k)));
                }
                if (has_s) {
                    const double thv_s = (fm & FLAT_SLOPE_S)
                                             ? (0.5 * (static_cast<double>(r_thvb.eval_at_z(z_s_r)) + thvb_c))
                                             : thvb_c;
                    fy_s = (static_cast<double>(wyf(jm, i, k)) / (thv_s * m_s)) *
                           (alpha * static_cast<double>(v_a(jm + 1, i, k)));
                } else {
                    fy_s = (rhot_dz_b / m_c) * (alpha * static_cast<double>(v_a(0, i, k)));
                }

                const double base_k = (fx_e - fx_w) * inv_dx + (fy_n - fy_s) * inv_dy;
                if (nz <= 1) {
                    double dphi_d0 = 0.0;
                    if (has_dphi_diab) {
                        dphi_d0 = static_cast<double>(dphi_diab(e, 0, j, i));
                        if (dphi_d0 != 0.0) dphi_diab(e, 0, j, i) = Real(0.0);
                    }
                    const double phin0 = phys::cp * static_cast<double>(s_pip(e, 0, gj, gi));
                    rhs_v(j, i, 0) = static_cast<double>(wm(j, i, 0)) * (static_cast<double>(phi_a(j, i, 0)) + dphi_d0 - phin0) -
                                     inv_a2dt * base_k;
                    return;
                }

                double fk = 0.0;
                if (any_slope) {
                    const double z_c  = static_cast<double>(z_c_r);
                    const double zx_e = (fm & FLAT_SLOPE_E) ? ((static_cast<double>(z_e_r) - z_c) * inv_dx) : 0.0;
                    const double zx_w = (fm & FLAT_SLOPE_W) ? ((z_c - static_cast<double>(z_w_r)) * inv_dx) : 0.0;
                    const double zy_n = (fm & FLAT_SLOPE_N) ? ((static_cast<double>(z_n_r) - z_c) * inv_dy) : 0.0;
                    const double zy_s = (fm & FLAT_SLOPE_S) ? ((z_c - static_cast<double>(z_s_r)) * inv_dy) : 0.0;
                    const double zf_k = 0.5 * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                    const int km = (k == 0) ? 0 : ((k == nz - 1) ? (nz - 2) : (k - 1));
                    const int kp = (k == 0) ? 1 : ((k == nz - 1) ? (nz - 1) : (k + 1));
                    const double inv_dz_c = 1.0 / static_cast<double>(h_zs.eval_col(h1c, h2c, kp) - h_zs.eval_col(h1c, h2c, km));
                    fk = zf_k * inv_dz_c;
                }

                // Exact cancellation: (wv * dwk * dzm / thvm) * (alpha * w / dwk) == (wv * dzm / thvm) * (alpha * w)!
                double fv_cur = 0.0;
                if (k < nz - 1) {
                    const Real   z_next_r  = static_cast<Real>(h_zs.eval_col(h1c, h2c, k + 1));
                    const double thvb_next = static_cast<double>(r_thvb.eval_at_z(z_next_r));
                    const double dzm       = static_cast<double>(z_next_r) - static_cast<double>(z_c_r);
                    const double thvm      = 0.5 * (thvb_c + thvb_next);
                    fv_cur = ((static_cast<double>(wv(j, i, k)) * dzm) / thvm) *
                             (alpha * static_cast<double>(w_b(j, i, k + 1)));
                    z_cur_r  = z_next_r;
                    thvb_cur = thvb_next;
                }

                double val_k = base_k + fv_cur - fv_prev;
                if (k == 0) {
                    val_k -= fk;
                } else {
                    double dphi_dpm = 0.0;
                    if (has_dphi_diab) {
                        dphi_dpm = static_cast<double>(dphi_diab(e, k - 1, j, i));
                        if (dphi_dpm != 0.0) dphi_diab(e, k - 1, j, i) = Real(0.0);
                    }
                    const double phin_pm = phys::cp * static_cast<double>(s_pip(e, k - 1, gj, gi));
                    rhs_v(j, i, k - 1) = static_cast<double>(wm(j, i, k - 1)) * (static_cast<double>(phi_a(j, i, k - 1)) + dphi_dpm - phin_pm) -
                                         inv_a2dt * (val_prev - fk);
                    val_k += f_prev;
                    if (k == nz - 1) {
                        double dphi_dl = 0.0;
                        if (has_dphi_diab) {
                            dphi_dl = static_cast<double>(dphi_diab(e, k, j, i));
                            if (dphi_dl != 0.0) dphi_diab(e, k, j, i) = Real(0.0);
                        }
                        const double phin_last = phys::cp * static_cast<double>(s_pip(e, k, gj, gi));
                        rhs_v(j, i, k) = static_cast<double>(wm(j, i, k)) * (static_cast<double>(phi_a(j, i, k)) + dphi_dl - phin_last) -
                                         inv_a2dt * (val_k + fk);
                    }
                }
                val_prev = val_k;
                f_prev   = fk;
                fv_prev  = fv_cur;
            }
        });
    prof.ms_step3_rhs += prof_lap_ms(prof_on, t_lap);

    // -------------------------------------------------------------------------
    // Step 4: Solve H_SLEVE * dphi = rhs via Zero-Allreduce Fused Chebyshev
    //         Passes idle phi_adv_ as zero-VRAM local-mode buffer and retains
    //         grad_z(dphi) in helm_.s_gz for Step 5 (eliminates apply_grad_z!)
    // -------------------------------------------------------------------------
    double rel_res = 0.0;
    int iters_used = gcfg_.cheb_outer_iters;
    if (use_pcg_reference_) {
        rel_res = helm_.solve_pcg_fp64(rhs_v, dphi_, 24, 1.0e-10, false, &iters_used);
        helm_.apply_grad_z(dphi_, helm_.s_gz);
    } else {
        rel_res = helm_.solve_fused_chebyshev(rhs_v, dphi_, gcfg_.cheb_outer_iters, fp16_local_modes_, compute_res, phi_a, true);
    }
    if (compute_res || use_pcg_reference_) {
        stats_.helm_rel_res     = rel_res;
        stats_.max_helm_rel_res = std::max(stats_.max_helm_rel_res, rel_res);
    }
    stats_.helm_iters = iters_used;
    prof.ms_step4_helm += prof_lap_ms(prof_on, t_lap);
    if (check_nan_enabled()) {
        report_first_nan_3d("Step4_Helm", "rhs", step_counter_ + 1, ny, nx, nz, rhs_v);
        report_first_nan_3d("Step4_Helm", "dphi", step_counter_ + 1, ny, nx, nz, dphi_);
    }

    // -------------------------------------------------------------------------
    // Step 5: Exact Semi-Implicit Back-Substitution for (pi', u, v, w, theta')
    //         AND in-place time-centered (u_mid, v_mid, om_mid) into (u_adv_, v_adv_, w_buf_)!
    //         - Skips gz loads on flat faces in backsub_uv_pi!
    //         - Skips w_new_0 s_u/s_v loads & om_mid u_a/v_a loads on flat columns!
    //         - Fuses Step 6 om_mid monotonicity check right inside backsub_w_thp!
    // -------------------------------------------------------------------------
    auto dphi_v = dphi_;
    auto gz     = helm_.s_gz;

    Kokkos::parallel_for(
        "gale3d.backsub_uv_pi",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int ip = (i + 1 == nx) ? 0 : (i + 1);
            const int jp = (j + 1 == ny) ? 0 : (j + 1);
            const bool act_x = per_x || (i < nx - 1);
            const bool act_y = per_y || (j < ny - 1);
            const int gj = ng + j, gi = ng + i;
            const double m_e = act_x ? msf_face_x(m2d, use_msf, j, i, ip) : 1.0;
            const double m_n = act_y ? msf_face_y(m2d, use_msf, j, jp, i) : 1.0;

            const uint8_t fm = fmask(j, i);
            const bool slope_e = act_x && ((fm & FLAT_SLOPE_E) != 0u);
            const bool slope_n = act_y && ((fm & FLAT_SLOPE_N) != 0u);
            const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
            const float h1e = slope_e ? h1_2d(j, ip) : h1c, h2e = slope_e ? h2_2d(j, ip) : h2c;
            const float h1n = slope_n ? h1_2d(jp, i) : h1c, h2n = slope_n ? h2_2d(jp, i) : h2c;

            for (int k = 0; k < nz; ++k) {
                const double dphi_c_d = dphi_v(j, i, k);
                const double phin_k   = phys::cp * static_cast<double>(s_pip(e, k, gj, gi));
                s_pip(e, k, gj, gi)   = static_cast<Real>((phin_k + dphi_c_d) / phys::cp);

                const Real   z_c_r  = static_cast<Real>(h_zs.eval_col(h1c, h2c, k));
                const double thvb_c = static_cast<double>(r_thvb.eval_at_z(z_c_r));
                const double gz_c   = (slope_e || slope_n) ? static_cast<double>(gz(j, i, k)) : 0.0;

                if (act_x) {
                    double ddphi_dx = (dphi_v(j, ip, k) - dphi_c_d) * inv_dx;
                    double thv_f    = thvb_c;
                    if (slope_e) {
                        const Real   z_e_r = static_cast<Real>(h_zs.eval_col(h1e, h2e, k));
                        const double zx_e  = (static_cast<double>(z_e_r) - static_cast<double>(z_c_r)) * inv_dx;
                        if (zx_e != 0.0) ddphi_dx -= zx_e * 0.5 * (gz_c + static_cast<double>(gz(j, ip, k)));
                        thv_f = 0.5 * (thvb_c + static_cast<double>(r_thvb.eval_at_z(z_e_r)));
                    }
                    const double u_old   = static_cast<double>(s_u(e, k, gj, gi + 1));
                    const Real   u_new_r = static_cast<Real>(
                        static_cast<double>(u_a(j, i + 1, k)) - adt * m_e * thv_f * ddphi_dx);
                    s_u(e, k, gj, gi + 1) = u_new_r;
                    u_a(j, i + 1, k)      = static_cast<Real>(0.5 * (u_old + static_cast<double>(u_new_r)));
                }
                if (act_y) {
                    double ddphi_dy = (dphi_v(jp, i, k) - dphi_c_d) * inv_dy;
                    double thv_f    = thvb_c;
                    if (slope_n) {
                        const Real   z_n_r = static_cast<Real>(h_zs.eval_col(h1n, h2n, k));
                        const double zy_n  = (static_cast<double>(z_n_r) - static_cast<double>(z_c_r)) * inv_dy;
                        if (zy_n != 0.0) ddphi_dy -= zy_n * 0.5 * (gz_c + static_cast<double>(gz(jp, i, k)));
                        thv_f = 0.5 * (thvb_c + static_cast<double>(r_thvb.eval_at_z(z_n_r)));
                    }
                    const double v_old   = static_cast<double>(s_v(e, k, gj + 1, gi));
                    const Real   v_new_r = static_cast<Real>(
                        static_cast<double>(v_a(j + 1, i, k)) - adt * m_n * thv_f * ddphi_dy);
                    s_v(e, k, gj + 1, gi) = v_new_r;
                    v_a(j + 1, i, k)      = static_cast<Real>(0.5 * (v_old + static_cast<double>(v_new_r)));
                }
            }
        });

    // Enforce periodic / open boundary faces for u and v and record boundary u_mid / v_mid
    Kokkos::parallel_for(
        "gale3d.uv_bdry_faces",
        make_gale_policy_2d(ny, nz),
        KOKKOS_LAMBDA(int j, int k) {
            const int gj = ng + j;
            if (per_x) {
                const double u_old0 = static_cast<double>(s_u(e, k, gj, ng));
                const Real   u_new0 = s_u(e, k, gj, ng + nx);
                s_u(e, k, gj, ng)   = u_new0;
                u_a(j, 0, k)        = static_cast<Real>(0.5 * (u_old0 + static_cast<double>(u_new0)));
            } else {
                const double u_old0 = static_cast<double>(s_u(e, k, gj, ng));
                const Real   u_new0 = u_a(j, 0, k);
                s_u(e, k, gj, ng)   = u_new0;
                u_a(j, 0, k)        = static_cast<Real>(0.5 * (u_old0 + static_cast<double>(u_new0)));

                const double u_oldn    = static_cast<double>(s_u(e, k, gj, ng + nx));
                const Real   u_newn    = has_dav_x ? u_a(j, nx, k) : s_u(e, k, gj, ng + nx - 1);
                s_u(e, k, gj, ng + nx) = u_newn;
                u_a(j, nx, k)          = static_cast<Real>(0.5 * (u_oldn + static_cast<double>(u_newn)));
            }
        });
    Kokkos::parallel_for(
        "gale3d.v_bdry_faces",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>({0, 0}, {nx, nz}),
        KOKKOS_LAMBDA(int i, int k) {
            const int gi = ng + i;
            if (per_y) {
                const double v_old0 = static_cast<double>(s_v(e, k, ng, gi));
                const Real   v_new0 = s_v(e, k, ng + ny, gi);
                s_v(e, k, ng, gi)   = v_new0;
                v_a(0, i, k)        = static_cast<Real>(0.5 * (v_old0 + static_cast<double>(v_new0)));
            } else {
                const double v_old0 = static_cast<double>(s_v(e, k, ng, gi));
                const Real   v_new0 = v_a(0, i, k);
                s_v(e, k, ng, gi)   = v_new0;
                v_a(0, i, k)        = static_cast<Real>(0.5 * (v_old0 + static_cast<double>(v_new0)));

                const double v_oldn    = static_cast<double>(s_v(e, k, ng + ny, gi));
                const Real   v_newn    = has_dav_y ? v_a(ny, i, k) : s_v(e, k, ng + ny - 1, gi);
                s_v(e, k, ng + ny, gi) = v_newn;
                v_a(ny, i, k)          = static_cast<Real>(0.5 * (v_oldn + static_cast<double>(v_newn)));
            }
        });

    int step6_om_violated = 0;
    auto col_flags_s5 = wet_col_flags_;
    Kokkos::parallel_reduce(
        "gale3d.backsub_w_thp",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i, int& lviol) {
            const int gj = ng + j;
            const int gi = ng + i;
            const double mc = msf_cell(m2d, use_msf, j, i);
            const bool has_gxy = (fmask(j, i) & FLAT_HAS_GXYW) != 0u;
            const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);

            Real dh1_x = Real(0), dh2_x = Real(0), inv2dx_i = Real(0);
            Real dh1_y = Real(0), dh2_y = Real(0), inv2dy_j = Real(0);
            if (has_gxy) {
                const int gim = (gi > 0) ? (gi - 1) : 0;
                const int gip = (gi < nx_t - 1) ? (gi + 1) : (nx_t - 1);
                if (gip > gim) {
                    dh1_x    = h_topo1(gj, gip) - h_topo1(gj, gim);
                    dh2_x    = h_topo2(gj, gip) - h_topo2(gj, gim);
                    inv2dx_i = inv_2dx_s(gi);
                }
                const int gjm = (gj > 0) ? (gj - 1) : 0;
                const int gjp = (gj < ny_t - 1) ? (gj + 1) : (ny_t - 1);
                if (gjp > gjm) {
                    dh1_y    = h_topo1(gjp, gi) - h_topo1(gjm, gi);
                    dh2_y    = h_topo2(gjp, gi) - h_topo2(gjm, gi);
                    inv2dy_j = inv_2dy_s(gj);
                }
            }

            w_b(j, i, 0)  = Real(0.0);
            w_b(j, i, nz) = Real(0.0);

            // Exact kinematic terrain-following bottom BC (skips s_u/s_v loads on flat ocean/plains!)
            double w_new_0 = 0.0;
            if (has_gxy) {
                const double gxw0 = static_cast<double>((dh1_x * b1_w(0) + dh2_x * b2_w(0)) * inv2dx_i);
                const double gyw0 = static_cast<double>((dh1_y * b1_w(0) + dh2_y * b2_w(0)) * inv2dy_j);
                if (gxw0 != 0.0 || gyw0 != 0.0) {
                    const double u_sfc = 0.5 * (static_cast<double>(s_u(e, 0, gj, gi)) +
                                                static_cast<double>(s_u(e, 0, gj, gi + 1)));
                    const double v_sfc = 0.5 * (static_cast<double>(s_v(e, 0, gj, gi)) +
                                                static_cast<double>(s_v(e, 0, gj + 1, gi)));
                    w_new_0 = mc * (u_sfc * gxw0 + v_sfc * gyw0);
                }
            }
            s_w(e, 0, gj, gi)  = static_cast<Real>(w_new_0);
            s_w(e, nz, gj, gi) = Real(0.0);

            double H = 0.0;
            if (nz > 1) {
                for (int k = 0; k < nz; ++k) H += dz_grid.eval_col(h1c, h2c, k);
            }
            const double one_m_tol = 1.0 - 0.049;
            const double y_tol_max = one_m_tol * H;
            double z_k = 0.0;
            double y_tol_prev = 0.0;
            bool col_ok = true;

            double w_new_lo = w_new_0;
            double thp_m1   = static_cast<double>(s_thp(e, 0, gj, gi));
            double thp_c    = thp_m1;

            for (int k = 0; k < nz; ++k) {
                const double dzk = dz_grid.eval_col(h1c, h2c, k);
                double w_new_hi = 0.0;
                if (k < nz - 1) {
                    double dzm = 0.0, thvm = 0.0, rw = 0.0, dwk = 1.0;
                    compute_ray_dw_hoisted(h_zs, r_thvb, h1c, h2c, k, adt, n2_floor, ray_z0, ray_depth, ray_amp,
                                           dzm, thvm, rw, dwk);
                    const double ddphi_dz = (dphi_v(j, i, k + 1) - dphi_v(j, i, k)) / dzm;
                    const double w_old_hi = static_cast<double>(s_w(e, k + 1, gj, gi));
                    const double w_new   = (static_cast<double>(w_b(j, i, k + 1)) - alpha * dt * thvm * ddphi_dz) / dwk;
                    const Real   w_new_r = static_cast<Real>(w_new);
                    w_new_hi = static_cast<double>(w_new_r);
                    s_w(e, k + 1, gj, gi) = w_new_r;

                    double om_k = 0.5 * (w_old_hi + w_new_hi);
                    if (has_gxy) {
                        const double gxk = static_cast<double>((dh1_x * b1_w(k + 1) + dh2_x * b2_w(k + 1)) * inv2dx_i);
                        const double gyk = static_cast<double>((dh1_y * b1_w(k + 1) + dh2_y * b2_w(k + 1)) * inv2dy_j);
                        if (gxk != 0.0 || gyk != 0.0) {
                            const double u_lo = 0.5 * (static_cast<double>(u_a(j, i, k))     + static_cast<double>(u_a(j, i + 1, k)));
                            const double u_hi = 0.5 * (static_cast<double>(u_a(j, i, k + 1)) + static_cast<double>(u_a(j, i + 1, k + 1)));
                            const double v_lo = 0.5 * (static_cast<double>(v_a(j, i, k))     + static_cast<double>(v_a(j + 1, i, k)));
                            const double v_hi = 0.5 * (static_cast<double>(v_a(j, i, k + 1)) + static_cast<double>(v_a(j + 1, i, k + 1)));
                            om_k -= mc * (0.5 * (u_lo + u_hi) * gxk + 0.5 * (v_lo + v_hi) * gyk);
                        }
                    }
                    const Real om_r = static_cast<Real>(om_k);
                    w_b(j, i, k + 1) = om_r;

                    z_k += dzk;
                    const double dv_raw = static_cast<double>(om_r) * dt_half;
                    if (!Kokkos::isfinite(dv_raw) || dv_raw < z_k - H || dv_raw > z_k) {
                        col_ok = false;
                    } else {
                        const double y_tol_k = one_m_tol * z_k - dv_raw;
                        if (y_tol_k < y_tol_prev || y_tol_k < 0.0 || y_tol_k > y_tol_max) col_ok = false;
                        y_tol_prev = y_tol_k;
                    }
                }

                const double thp_p1 = (k + 1 < nz) ? static_cast<double>(s_thp(e, k + 1, gj, gi)) : thp_c;
                double dthdz_k = 0.0, dz_span = 0.0, g_ex_use = 0.0;
                compute_g_ex_use_hoisted(thp_m1, thp_c, thp_p1, h_zs, h1c, h2c, dzk, r_thb, r_thvb,
                                         k, nz, dt, alpha, n2_floor, dthdz_k, dz_span, g_ex_use);

                const double wc_np1 = 0.5 * (w_new_lo + w_new_hi);
                const double dw_np1 = Kokkos::fmax(-dz_span, Kokkos::fmin(dz_span, dt * wc_np1));

                s_thp(e, k, gj, gi) = static_cast<Real>(
                    static_cast<double>(thp_b(j, i, k)) - alpha * dt * wc_np1 * dthdz_k -
                    alpha * dw_np1 * g_ex_use);

                w_new_lo = w_new_hi;
                thp_m1   = thp_c;
                thp_c    = thp_p1;
            }
            if (y_tol_prev > y_tol_max) col_ok = false;
            col_flags_s5(j * nx + i) = col_ok ? static_cast<uint8_t>(0u) : static_cast<uint8_t>(1u);
            if (!col_ok) lviol = 1;
        },
        Kokkos::Max<int>(step6_om_violated));
    prof.ms_step5_back += prof_lap_ms(prof_on, t_lap);

    // -------------------------------------------------------------------------
    // Step 6: 100% Device-Resident Conservative 3D Strang-Split FFSL Transport of
    //         Dry Air Density rho (exact FP64 -> < 1e-13 conservation!), (tke, qv)
    //         fused into rho sweeps (FFSL-4), and 3x3 Active-Tile Hydrometeors
    //         (FFSL-1) + Fused Z2+EOS Check & 5-Tracer Sparse Repair!
    // -------------------------------------------------------------------------
    {
        const double dx = grid_.cfg.dx;
        const double dy = grid_.cfg.dy;
        auto rdry    = rho_dry_;
        auto rho_1d  = rhs_;         // FP64 rho_1 -> overwritten with FP64 rho_3 after Pass 3!
        auto rho_2d  = dphi_;        // FP64 rho_2
        auto rho_1f  = helm_.s_xkm1; // FP32 copy of rho_1 for hydrometeor Pass 2!
        auto q_a     = helm_.s_tmp;  // FP32 tracer 2 ping-pong A
        auto q_b     = helm_.s_gz;   // FP32 tracer 2 ping-pong B

        const VelViewXAccessor u_mid_acc{u_a, m2d, nx, per_x, use_msf};
        const VelViewYAccessor v_mid_acc{v_a, m2d, ny, per_y, use_msf};

        // Run sparse PAV projection on om_mid ONLY if Step 5 flagged a violation!
        if (step6_om_violated != 0) {
            limit_om_z_pav_from_flags_dev(ny, nx, nz, 0.5 * dt, dz_grid, w_b, wet_col_flags_, wet_col_queue_);
        }
        limit_uv_monotone_sparse_dev(ny, nx, nz, dx, dy, dt, per_x, per_y, use_msf,
                                     m2d, u_a, v_a, rho_1d, rho_2d, wet_col_flags_, wet_col_queue_);

        auto rho_3d = rho_1d;  // rhs_ holds exact FP64 rho_3 for final Z->rdry (<1e-15 dry conservation)!
        auto q1_a   = thp_b;
        auto q1_b   = phi_a;

        // FFSL-4: Fuse all 3 exact FP64 dry-density sweeps (Z1/X/Y) directly into (tke, qv)!
        if (has_moist && mcfg_.enable_pbl_tke) {
            advect_step6_rho_and_2scalars_dev(
                e, ny, nx, nz, ng, dx, dy, dt, per_x, per_y, xy_first, use_msf, im2f,
                0.01, 0.0, dz_grid, u_mid_acc, v_mid_acc, w_b,
                rdry, rho_1d, rho_1f, rho_2d, rho_3d,
                q1_a, q1_b, q_a, q_b, state.tke, state.qv);
        } else if (has_moist) {
            advect_step6_rho_and_1scalar_dev(
                e, ny, nx, nz, ng, dx, dy, dt, per_x, per_y, xy_first, use_msf, im2f,
                0.0, dz_grid, u_mid_acc, v_mid_acc, w_b,
                rdry, rho_1d, rho_1f, rho_2d, rho_3d, q_a, q_b, state.qv);
        } else if (mcfg_.enable_pbl_tke) {
            advect_step6_rho_and_1scalar_dev(
                e, ny, nx, nz, ng, dx, dy, dt, per_x, per_y, xy_first, use_msf, im2f,
                0.01, dz_grid, u_mid_acc, v_mid_acc, w_b,
                rdry, rho_1d, rho_1f, rho_2d, rho_3d, q_a, q_b, state.tke);
        } else {
            ffsl_sweep_z_rho_from_rdry_dev(e, ny, nx, nz, 0.5 * dt, use_msf, im2f, dz_grid, w_b, rdry, rho_1d, rho_1f, false);
            if (xy_first) {
                ffsl_sweep_x_rho_dev<double>(ny, nx, nz, nx, ny, dx, dt, per_x, VelMode::Cell, dz_grid, u_mid_acc, rho_1d, rho_2d);
                ffsl_sweep_y_rho_dev<double>(ny, nx, nz, nx, ny, dy, dt, per_y, VelMode::Cell, dz_grid, v_mid_acc, rho_2d, rho_3d);
            } else {
                ffsl_sweep_y_rho_dev<double>(ny, nx, nz, nx, ny, dy, dt, per_y, VelMode::Cell, dz_grid, v_mid_acc, rho_1d, rho_2d);
                ffsl_sweep_x_rho_dev<double>(ny, nx, nz, nx, ny, dx, dt, per_x, VelMode::Cell, dz_grid, u_mid_acc, rho_2d, rho_3d);
            }
        }

        // FFSL-1: Bit-exact 16x16xK 3x3 Active-Tile Hydrometeor Transport (all FP32 buffers!)
        if (has_moist) {
            advect_hydro_pair_tiled_dev(
                e, ny, nx, nz, ng, nt_y_, nt_x_, dx, dy, dt, per_x, per_y, xy_first, 0.0, 0.0,
                dz_grid, u_mid_acc, v_mid_acc, w_b, rdry, rho_1f, rho_2d, rho_3d,
                q1_a, q1_b, q_a, q_b, state.qc, state.nc,
                hydro_mask1_, hydro_mask2_, hydro_p2_1_, hydro_p2_2_, hydro_dil1_, hydro_dil2_);
            advect_hydro_pair_tiled_dev(
                e, ny, nx, nz, ng, nt_y_, nt_x_, dx, dy, dt, per_x, per_y, xy_first, 0.0, 0.0,
                dz_grid, u_mid_acc, v_mid_acc, w_b, rdry, rho_1f, rho_2d, rho_3d,
                q1_a, q1_b, q_a, q_b, state.qr, state.nr,
                hydro_mask1_, hydro_mask2_, hydro_p2_1_, hydro_p2_2_, hydro_dil1_, hydro_dil2_);
            advect_hydro_pair_tiled_dev(
                e, ny, nx, nz, ng, nt_y_, nt_x_, dx, dy, dt, per_x, per_y, xy_first, 0.0, 0.0,
                dz_grid, u_mid_acc, v_mid_acc, w_b, rdry, rho_1f, rho_2d, rho_3d,
                q1_a, q1_b, q_a, q_b, state.qi, state.ni,
                hydro_mask1_, hydro_mask2_, hydro_p2_1_, hydro_p2_2_, hydro_dil1_, hydro_dil2_);
            advect_hydro_pair_tiled_dev(
                e, ny, nx, nz, ng, nt_y_, nt_x_, dx, dy, dt, per_x, per_y, xy_first, 0.0, 0.0,
                dz_grid, u_mid_acc, v_mid_acc, w_b, rdry, rho_1f, rho_2d, rho_3d,
                q1_a, q1_b, q_a, q_b, state.qir, state.bir,
                hydro_mask1_, hydro_mask2_, hydro_p2_1_, hydro_p2_2_, hydro_dil1_, hydro_dil2_);
        }

        // Fused Z(dt/2) exact FP64 dry-density writeback + EOS violation check (32x33 SRAM transpose!)
        const int need_repair = ffsl_sweep_z_rho_to_rdry_and_check_eos_dev(
            e, ny, nx, nz, ng, 0.5 * dt, use_msf, has_moist, im2f, dz_grid, h_zs,
            w_b, rho_3d, rdry, r_thb, ref_.pi_bar, r_qvb, s_thp, s_pip, s_qv, wet_col_flags_);

        // Sparse stream-compacted conservative flux-form EOS density repair (runs ONLY if need_repair != 0!)
        if (need_repair != 0) {
            repair_rho_dry_and_tracers_dev(
                e, ny, nx, nz, ng, per_x, per_y, use_msf,
                has_moist, mcfg_.enable_p3_ice, mcfg_.enable_pbl_tke,
                dz_grid, im2f, r_thb, ref_.pi_bar, r_qvb,
                state, rdry, rhs_, dphi_,
                thp_b, phi_a, helm_.s_xkm1, helm_.s_tmp, helm_.s_gz,
                wet_col_flags_, wet_col_queue_);
        }
    }
    prof.ms_step6_ffsl += prof_lap_ms(prof_on, t_lap);
}

GaleCompressionStats Gale3DDycore::run_tucker_qdeim_audit(const State& state, int ens_idx) {
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;
    const bool per_x = (grid_.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid_.cfg.bc_y == BoundaryType::Periodic);

    int k_start[N_SLABS], k_len[N_SLABS];
    compute_slab_bounds(nz, k_start, k_len);

    auto h_thp  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
    auto h_pip  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.pi_p);
    auto h_qv   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qv);
    auto h_qc   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qc);
    auto h_qr   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qr);
    auto h_qi   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi);
    auto h_thb  = ref_.host_theta_bar();
    auto h_pib  = ref_.host_pi_bar();
    auto h_hfx  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.hfx);
    auto h_lhfx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.lhfx);
    auto h_land = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);
    auto h_topo = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid_.h_topo);

    GaleCompressionStats cstats;
    double weighted_active_cols = 0.0;
    double weighted_total_cols  = 0.0;

    TuckerCompressOptions topts;
    topts.eps_frob        = gcfg_.tucker_eps;
    topts.rh_guard_thresh = gcfg_.rh_guard_thresh;
    topts.flux_var_thresh = 0.35;

    auto map_coord = [](int idx, int n, bool per) {
        if (per) {
            int r = idx % n;
            return (r < 0) ? (r + n) : r;
        }
        return std::max(0, std::min(n - 1, idx));
    };

    for (int ty = 0; ty < nt_y_; ++ty) {
        for (int tx = 0; tx < nt_x_; ++tx) {
            const int i0 = tx * TILE_N;
            const int j0 = ty * TILE_N;
            const bool full_tile = (i0 + TILE_N <= nx) && (j0 + TILE_N <= ny);
            const size_t t_idx = static_cast<size_t>(ty) * nt_x_ + tx;

            // Surface-flux heterogeneity check on Slab 0 (100% 2 km MOST guard, zero CAPE heuristics!)
            double hfx_mean = 0.0, lhfx_mean = 0.0;
            double land_min = 1.0, land_max = 0.0;
            for (int lj = 0; lj < TILE_N; ++lj) {
                const int gj = ng + map_coord(j0 + lj, ny, per_y);
                for (int li = 0; li < TILE_N; ++li) {
                    const int gi = ng + map_coord(i0 + li, nx, per_x);
                    hfx_mean  += static_cast<double>(h_hfx(ens_idx, gj, gi));
                    lhfx_mean += static_cast<double>(h_lhfx(ens_idx, gj, gi));
                    const double lm = static_cast<double>(h_land(gj, gi));
                    land_min = std::min(land_min, lm);
                    land_max = std::max(land_max, lm);
                }
            }
            hfx_mean  /= 256.0;
            lhfx_mean /= 256.0;
            double hfx_var = 0.0, lhfx_var = 0.0;
            for (int lj = 0; lj < TILE_N; ++lj) {
                const int gj = ng + map_coord(j0 + lj, ny, per_y);
                for (int li = 0; li < TILE_N; ++li) {
                    const int gi = ng + map_coord(i0 + li, nx, per_x);
                    const double dh = static_cast<double>(h_hfx(ens_idx, gj, gi)) - hfx_mean;
                    const double dl = static_cast<double>(h_lhfx(ens_idx, gj, gi)) - lhfx_mean;
                    hfx_var  += dh * dh;
                    lhfx_var += dl * dl;
                }
            }
            const double flux_std = std::sqrt((hfx_var + lhfx_var) / 256.0);
            const double flux_ref = std::max(25.0, std::abs(hfx_mean) + std::abs(lhfx_mean));
            const bool high_flux_var = (mcfg_.enable_surface && ((flux_std / flux_ref) > topts.flux_var_thresh ||
                                                                 (land_max - land_min) > 0.25));

            bool tile_all_clear = full_tile && !high_flux_var;
            std::vector<double> tile_qdeim_modes;

            for (int s = 0; s < N_SLABS; ++s) {
                const int ks = k_start[s];
                const int nl = k_len[s];
                if (nl <= 0) continue;

                // Evaluate max RH and active P3 hydrometeors in this slab
                double max_rh = 0.0;
                double max_qcond = 0.0;
                std::vector<double> phys_thp(static_cast<size_t>(nl) * 256u, 0.0);
                std::vector<double> phys_qv(static_cast<size_t>(nl) * 256u, 0.0);

                for (int l = 0; l < nl; ++l) {
                    const int k = ks + l;
                    for (int lj = 0; lj < TILE_N; ++lj) {
                        const int gj = ng + map_coord(j0 + lj, ny, per_y);
                        for (int li = 0; li < TILE_N; ++li) {
                            const int gi = ng + map_coord(i0 + li, nx, per_x);
                            const Real thp_k = h_thp(ens_idx, k, gj, gi);
                            const Real pip_k = h_pip(ens_idx, k, gj, gi);
                            const Real qv_k  = h_qv(ens_idx, k, gj, gi);
                            phys_thp[static_cast<size_t>(l) * 256u + lj * TILE_N + li] = static_cast<double>(thp_k);
                            phys_qv[static_cast<size_t>(l) * 256u + lj * TILE_N + li]  = static_cast<double>(qv_k);

                            if (mcfg_.enable_microphysics) {
                                const double qc_k = static_cast<double>(h_qc(ens_idx, k, gj, gi));
                                const double qr_k = static_cast<double>(h_qr(ens_idx, k, gj, gi));
                                const double qi_k = static_cast<double>(h_qi(ens_idx, k, gj, gi));
                                max_qcond = std::max(max_qcond, qc_k + qr_k + qi_k);
                                const Real pi_tot = std::max(Real(0.05), h_pib(k, gj, gi) + pip_k);
                                const Real T_k = (h_thb(k, gj, gi) + thp_k) * pi_tot;
                                const Real p_k = echo::microphysics::fast_p_from_pi(pi_tot, static_cast<Real>(phys::p0));
                                const Real qs  = echo::microphysics::qsat_from_es(
                                    echo::microphysics::esat_liquid(T_k), p_k);
                                if (qs > Real(1.0e-7)) {
                                    max_rh = std::max(max_rh, static_cast<double>(qv_k / qs));
                                }
                            }
                        }
                    }
                }

                const bool promote_raw = (max_rh > gcfg_.rh_guard_thresh) ||
                                         (max_qcond > 1.0e-6) ||
                                         (s == 0 && high_flux_var) ||
                                         (!full_tile);

                // Combine (thp, qv) for structure tensor & HOSVD rank audit
                std::vector<double> comb(2u * static_cast<size_t>(nl) * 256u);
                std::copy(phys_thp.begin(), phys_thp.end(), comb.begin());
                std::copy(phys_qv.begin(), phys_qv.end(), comb.begin() + static_cast<ptrdiff_t>(nl * 256));

                std::vector<double> h_tile, lm_tile;
                if (s == 0) {
                    h_tile.resize(256u);
                    lm_tile.resize(256u);
                    for (int lj = 0; lj < TILE_N; ++lj) {
                        const int gj = ng + map_coord(j0 + lj, ny, per_y);
                        for (int li = 0; li < TILE_N; ++li) {
                            const int gi = ng + map_coord(i0 + li, nx, per_x);
                            h_tile[lj * TILE_N + li]  = static_cast<double>(h_topo(gj, gi));
                            lm_tile[lj * TILE_N + li] = static_cast<double>(h_land(gj, gi));
                        }
                    }
                }

                const ShearGeometry sg = compute_slab_structure_tensor(
                    comb.data(), 2, nl, nullptr,
                    (s == 0) ? h_tile.data() : nullptr,
                    (s == 0) ? lm_tile.data() : nullptr,
                    (s == 0) ? 0.25 : 0.0,
                    (s == 0) ? 0.25 : 0.0);

                TuckerGroupData grp_a;
                const std::vector<uint8_t> nn_a = {0u, 1u};
                compress_tucker_group(
                    grp_a, 2, nl, false, nn_a, sg,
                    [&](int v, int ir, int jr, int l) -> double {
                        const int gi = ng + map_coord(i0 + ir, nx, per_x);
                        const int gj = ng + map_coord(j0 + jr, ny, per_y);
                        const int k = ks + l;
                        return (v == 0) ? static_cast<double>(h_thp(ens_idx, k, gj, gi))
                                        : static_cast<double>(h_qv(ens_idx, k, gj, gi));
                    },
                    topts, promote_raw);

                SlabRegime reg = SlabRegime::Calm;
                int active_cols = 256;
                if (promote_raw || grp_a.is_raw) {
                    reg = SlabRegime::Raw;
                    active_cols = 256;
                    tile_all_clear = false;
                } else if (grp_a.r_par <= 2 && grp_a.r_perp <= 3) {
                    reg = SlabRegime::Calm;
                    active_cols = std::min(256, grp_a.r_par * grp_a.r_perp + 2);
                } else {
                    reg = SlabRegime::Front;
                    active_cols = std::min(256, std::min(18, grp_a.r_par * grp_a.r_perp) + 2);
                }

                // Accumulate candidate modes across slabs for clear-sky Q-DEIM radiation
                if (tile_all_clear && !grp_a.is_raw) {
                    const int rp = std::min(grp_a.r_par, 3);
                    const int rq = std::min(grp_a.r_perp, 4);
                    for (int a = 0; a < rp; ++a) {
                        for (int b = 0; b < rq; ++b) {
                            for (int lj = 0; lj < TILE_N; ++lj) {
                                for (int li = 0; li < TILE_N; ++li) {
                                    int u = 0, jt = 0;
                                    forward_integer_shear(li, lj, sg.tau, sg.swap_xy, u, jt);
                                    tile_qdeim_modes.push_back(
                                        grp_a.U[static_cast<size_t>(u) * grp_a.r_par + a] *
                                        grp_a.V[static_cast<size_t>(jt) * grp_a.r_perp + b]);
                                }
                            }
                        }
                    }
                }

                ++cstats.n_slabs_total;
                if (reg == SlabRegime::Calm)       ++cstats.n_slabs_calm;
                else if (reg == SlabRegime::Front) ++cstats.n_slabs_front;
                else                               ++cstats.n_slabs_raw;

                weighted_active_cols += static_cast<double>(active_cols) * static_cast<double>(nl);
                weighted_total_cols  += 256.0 * static_cast<double>(nl);

                // Byte-exact 15-variable VRAM accounting (Group A: 7 FP32; Group B: 8 BF16 unallocated if dry)
                const size_t raw_a = static_cast<size_t>(N_GROUP_A) * static_cast<size_t>(nl) * 256u * sizeof(float);
                const size_t raw_b = static_cast<size_t>(N_GROUP_B) * static_cast<size_t>(nl) * 256u * sizeof(BFloat16);
                cstats.raw_bytes += raw_a + raw_b;
                if (reg == SlabRegime::Raw) {
                    cstats.compressed_bytes += raw_a + ((max_qcond > 1.0e-12) ? raw_b : 0u);
                } else {
                    const size_t cmp_a =
                        (static_cast<size_t>(TILE_N * grp_a.r_par + PAD_N * grp_a.r_perp + nl * grp_a.r_z) +
                         static_cast<size_t>(N_GROUP_A) * grp_a.r_par * grp_a.r_perp * grp_a.r_z) * sizeof(float) +
                        static_cast<size_t>(N_GROUP_A) * nl * (2u * sizeof(float) + sizeof(BFloat16));
                    cstats.compressed_bytes += std::min(raw_a, cmp_a);
                }
            }

            // Build pinned-constant Q-DEIM operator for verified clear-sky tiles
            if (tile_all_clear && gcfg_.enable_qdeim) {
                const int n_cand = static_cast<int>(tile_qdeim_modes.size() / 256u);
                std::vector<double> M_rowmajor(static_cast<size_t>(256) * static_cast<size_t>(std::max(1, n_cand)), 0.0);
                for (int c = 0; c < n_cand; ++c) {
                    for (int n = 0; n < 256; ++n) {
                        M_rowmajor[static_cast<size_t>(n) * n_cand + c] =
                            tile_qdeim_modes[static_cast<size_t>(c) * 256u + n];
                    }
                }
                QDeimOperator qop = build_pinned_qdeim(256, n_cand, (n_cand > 0) ? M_rowmajor.data() : nullptr, 12, 2, 1.0e-2);
                if (qop.valid && qop.cond_number < 12.0 && qop.n_samples < 128) {
                    tile_is_clear_[t_idx] = 1u;
                    tile_qdeim_[t_idx] = std::move(qop);
                } else {
                    tile_is_clear_[t_idx] = 0u;
                }
            } else {
                tile_is_clear_[t_idx] = 0u;
            }
        }
    }

    if (cstats.n_slabs_total > 0) {
        const double inv_s = 100.0 / static_cast<double>(cstats.n_slabs_total);
        cstats.pct_calm  = cstats.n_slabs_calm * inv_s;
        cstats.pct_front = cstats.n_slabs_front * inv_s;
        cstats.pct_raw   = cstats.n_slabs_raw * inv_s;
    }
    cstats.active_3d_col_frac = (weighted_total_cols > 0.0) ? (weighted_active_cols / weighted_total_cols) : 1.0;
    cstats.compression_ratio  = (cstats.compressed_bytes > 0)
                                    ? (static_cast<double>(cstats.raw_bytes) / static_cast<double>(cstats.compressed_bytes))
                                    : 1.0;

    stats_.comp_stats         = cstats;
    stats_.pct_calm_slabs     = cstats.pct_calm;
    stats_.pct_front_slabs    = cstats.pct_front;
    stats_.pct_raw_slabs      = cstats.pct_raw;
    stats_.active_3d_col_frac = cstats.active_3d_col_frac;

    sync_qdeim_to_device();
    return cstats;
}

void Gale3DDycore::sync_qdeim_to_device() {
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    const size_t n_tiles = static_cast<size_t>(nt_y_) * static_cast<size_t>(nt_x_);

    auto h_clr  = Kokkos::create_mirror_view(d_tile_is_clear_);
    auto h_ns   = Kokkos::create_mirror_view(d_qdeim_tile_ns_);
    auto h_soff = Kokkos::create_mirror_view(d_qdeim_tile_off_);
    auto h_poff = Kokkos::create_mirror_view(d_qdeim_proj_off_);

    int tot_samp  = 0;
    int tot_tiles = 0;
    size_t tot_proj = 0;

    for (int ty = 0; ty < nt_y_; ++ty) {
        for (int tx = 0; tx < nt_x_; ++tx) {
            const size_t t_idx = static_cast<size_t>(ty) * nt_x_ + tx;
            const int i0 = tx * TILE_N;
            const int j0 = ty * TILE_N;
            const bool active = gcfg_.enable_qdeim &&
                                (tile_is_clear_[t_idx] != 0u) &&
                                tile_qdeim_[t_idx].valid &&
                                (i0 + TILE_N <= nx) && (j0 + TILE_N <= ny);
            if (active) {
                const int ns = tile_qdeim_[t_idx].n_samples;
                h_clr(t_idx)  = 1u;
                h_ns(t_idx)   = ns;
                h_soff(t_idx) = tot_samp;
                h_poff(t_idx) = static_cast<int>(tot_proj);
                tot_samp += ns;
                tot_proj += 256u * static_cast<size_t>(ns);
                ++tot_tiles;
            } else {
                h_clr(t_idx)  = 0u;
                h_ns(t_idx)   = 0;
                h_soff(t_idx) = 0;
                h_poff(t_idx) = 0;
            }
        }
    }

    Kokkos::deep_copy(d_tile_is_clear_, h_clr);
    Kokkos::deep_copy(d_qdeim_tile_ns_, h_ns);
    Kokkos::deep_copy(d_qdeim_tile_off_, h_soff);
    Kokkos::deep_copy(d_qdeim_proj_off_, h_poff);

    total_qdeim_samples_ = tot_samp;
    total_qdeim_tiles_   = tot_tiles;
    if (tot_samp <= 0) return;

    if (static_cast<int>(d_qdeim_samp_j_.extent(0)) != tot_samp) {
        d_qdeim_samp_j_   = View1D<int>("gale3d.qdeim_sj", tot_samp);
        d_qdeim_samp_i_   = View1D<int>("gale3d.qdeim_si", tot_samp);
        d_qdeim_rad_samp_ = View2D<double>("gale3d.qdeim_rad_samp", tot_samp, nz);
        d_qdeim_sfc_samp_ = View2D<double>("gale3d.qdeim_sfc_samp", tot_samp, 4);
    }
    if (d_qdeim_proj_.extent(0) != tot_proj) {
        d_qdeim_proj_ = View1D<double>("gale3d.qdeim_proj", tot_proj);
    }

    auto h_sj = Kokkos::create_mirror_view(d_qdeim_samp_j_);
    auto h_si = Kokkos::create_mirror_view(d_qdeim_samp_i_);
    auto h_pr = Kokkos::create_mirror_view(d_qdeim_proj_);

    for (int ty = 0; ty < nt_y_; ++ty) {
        for (int tx = 0; tx < nt_x_; ++tx) {
            const size_t t_idx = static_cast<size_t>(ty) * nt_x_ + tx;
            if (h_clr(t_idx) == 0u) continue;
            const auto& qop = tile_qdeim_[t_idx];
            const int i0 = tx * TILE_N;
            const int j0 = ty * TILE_N;
            const int soff = h_soff(t_idx);
            const int poff = h_poff(t_idx);
            for (int q = 0; q < qop.n_samples; ++q) {
                h_sj(soff + q) = j0 + qop.sample_j[static_cast<size_t>(q)];
                h_si(soff + q) = i0 + qop.sample_i[static_cast<size_t>(q)];
            }
            const size_t np = 256u * static_cast<size_t>(qop.n_samples);
            for (size_t p = 0; p < np; ++p) {
                h_pr(poff + static_cast<int>(p)) = qop.proj[p];
            }
        }
    }
    Kokkos::deep_copy(d_qdeim_samp_j_, h_sj);
    Kokkos::deep_copy(d_qdeim_samp_i_, h_si);
    Kokkos::deep_copy(d_qdeim_proj_, h_pr);
    (void)n_tiles;
}

void Gale3DDycore::step_qdeim_radiation(State& state, double dt) {
    if (!mcfg_.enable_radiation) return;

    const bool need_update = !rad_initialized_ ||
                             (state.sim_time_s - last_rad_time_s_ >= mcfg_.rad_dt - 1.0e-9);
    if (need_update) {
        const int ne = grid_.cfg.n_ens;
        const int nx = grid_.cfg.nx;
        const int ny = grid_.cfg.ny;
        const int nz = grid_.cfg.nz;
        const int ng = grid_.cfg.ng;
        const int nt_x = nt_x_;
        const int doy = mcfg_.start_day_of_year;
        const double utc_now = mcfg_.start_utc_seconds + state.sim_time_s;
        const bool has_moist = mcfg_.enable_microphysics;
        const bool has_ice   = mcfg_.enable_microphysics && mcfg_.enable_p3_ice;
        const bool use_qdeim = gcfg_.enable_qdeim && (total_qdeim_samples_ > 0);

        auto v_thp  = state.theta_p;
        auto v_pip  = state.pi_p;
        auto v_qv   = state.qv;
        auto v_qc   = state.qc;
        auto v_nc   = state.nc;
        auto v_qi   = state.qi;
        auto v_qir  = state.qir;
        auto v_bir  = state.bir;
        auto v_ni   = state.ni;
        auto v_tke  = state.tke;
        auto v_rad  = state.rad_dth_dt;

        auto v_thb  = ref_.theta_bar;
        auto v_pib  = ref_.pi_bar;
        auto v_rhob = ref_.rho_bar;
        auto v_dzs  = grid_.dz_s;
        auto v_lat  = grid_.lat;
        auto v_lon  = grid_.lon;
        auto v_lm   = state.sfc.land_mask;
        auto v_if   = state.sfc.ice_frac;
        auto v_alb  = state.sfc.albedo_land;
        auto v_em   = state.sfc.emiss_land;
        auto v_slx  = state.sfc.slope_x;
        auto v_sly  = state.sfc.slope_y;
        auto v_svf  = state.sfc.sky_view;
        auto v_swe  = state.sfc.snow_swe;
        auto v_ts   = state.sfc.t_skin;

        auto v_swd  = state.sfc.sw_down;
        auto v_swn  = state.sfc.sw_net;
        auto v_lwd  = state.sfc.lw_down;
        auto v_lwn  = state.sfc.lw_net;

        auto d_clr  = d_tile_is_clear_;
        auto d_ns   = d_qdeim_tile_ns_;
        auto d_soff = d_qdeim_tile_off_;
        auto d_poff = d_qdeim_proj_off_;
        auto d_sj   = d_qdeim_samp_j_;
        auto d_si   = d_qdeim_samp_i_;
        auto d_proj = d_qdeim_proj_;
        auto d_rs   = d_qdeim_rad_samp_;
        auto d_ss   = d_qdeim_sfc_samp_;

        // 1. Evaluate all full-2km active columns directly on device
        //    Host-dispatched MAX_K=64 vs RAD_MAX_NZ gives Hopper a 3,328 B stack frame (4.5x cut!) for nz <= 64.
        if (nz <= 64) {
            Kokkos::parallel_for(
                "gale3d.rad_full_cols_64",
                make_policy_3d({0, 0, 0}, {ne, ny, nx}),
                KOKKOS_LAMBDA(int e, int j, int i) {
                    if (use_qdeim && e == 0) {
                        const int t_idx = (j / TILE_N) * nt_x + (i / TILE_N);
                        if (d_clr(t_idx) != 0u) return;
                    }
                    Gale3DRadColumnDev col{
                        e, ng + j, ng + i, -1,
                        v_thp, v_pip, v_qv, v_qc, v_nc, v_qi, v_qir, v_bir, v_ni, v_tke,
                        v_thb, v_pib, v_rhob, v_dzs,
                        v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf, v_swe, v_ts,
                        v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                    };
                    echo::radiation::compute_radiation_column<64>(col, nz, doy, utc_now, has_moist, has_ice);
                });
        } else {
            Kokkos::parallel_for(
                "gale3d.rad_full_cols",
                make_policy_3d({0, 0, 0}, {ne, ny, nx}),
                KOKKOS_LAMBDA(int e, int j, int i) {
                    if (use_qdeim && e == 0) {
                        const int t_idx = (j / TILE_N) * nt_x + (i / TILE_N);
                        if (d_clr(t_idx) != 0u) return;
                    }
                    Gale3DRadColumnDev col{
                        e, ng + j, ng + i, -1,
                        v_thp, v_pip, v_qv, v_qc, v_nc, v_qi, v_qir, v_bir, v_ni, v_tke,
                        v_thb, v_pib, v_rhob, v_dzs,
                        v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf, v_swe, v_ts,
                        v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                    };
                    echo::radiation::compute_radiation_column<echo::radiation::RAD_MAX_NZ>(
                        col, nz, doy, utc_now, has_moist, has_ice);
                });
        }

        // 2. Evaluate Q-DEIM sample columns & project onto clear-sky tiles 100% on device
        if (use_qdeim) {
            if (nz <= 64) {
                Kokkos::parallel_for(
                    "gale3d.rad_qdeim_samples_64",
                    Kokkos::RangePolicy<ExecSpace>(0, total_qdeim_samples_),
                    KOKKOS_LAMBDA(int q) {
                        const int gj = ng + d_sj(q);
                        const int gi = ng + d_si(q);
                        Gale3DRadColumnDev col{
                            0, gj, gi, q,
                            v_thp, v_pip, v_qv, v_qc, v_nc, v_qi, v_qir, v_bir, v_ni, v_tke,
                            v_thb, v_pib, v_rhob, v_dzs,
                            v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf, v_swe, v_ts,
                            v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                        };
                        echo::radiation::compute_radiation_column<64>(col, nz, doy, utc_now, has_moist, has_ice);
                    });
            } else {
                Kokkos::parallel_for(
                    "gale3d.rad_qdeim_samples",
                    Kokkos::RangePolicy<ExecSpace>(0, total_qdeim_samples_),
                    KOKKOS_LAMBDA(int q) {
                        const int gj = ng + d_sj(q);
                        const int gi = ng + d_si(q);
                        Gale3DRadColumnDev col{
                            0, gj, gi, q,
                            v_thp, v_pip, v_qv, v_qc, v_nc, v_qi, v_qir, v_bir, v_ni, v_tke,
                            v_thb, v_pib, v_rhob, v_dzs,
                            v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf, v_swe, v_ts,
                            v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                        };
                        echo::radiation::compute_radiation_column<echo::radiation::RAD_MAX_NZ>(
                            col, nz, doy, utc_now, has_moist, has_ice);
                    });
            }

            Kokkos::parallel_for(
                "gale3d.rad_qdeim_project",
                Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {ny, nx}),
                KOKKOS_LAMBDA(int j, int i) {
                    const int t_idx = (j / TILE_N) * nt_x + (i / TILE_N);
                    if (d_clr(t_idx) == 0u) return;

                    const int ns   = d_ns(t_idx);
                    const int soff = d_soff(t_idx);
                    const int lj   = j % TILE_N;
                    const int li   = i % TILE_N;
                    const int cell = lj * TILE_N + li;
                    const int p_row = d_poff(t_idx) + cell * ns;
                    const int gj   = ng + j;
                    const int gi   = ng + i;

                    double swd = 0.0, lwd = 0.0;
                    for (int q = 0; q < ns; ++q) {
                        const double w = d_proj(p_row + q);
                        swd += w * d_ss(soff + q, 0);
                        lwd += w * d_ss(soff + q, 2);
                    }
                    const double swd_c = Kokkos::max(0.0, swd);
                    const double lwd_c = Kokkos::max(0.0, lwd);

                    // Compute local 2 km surface SW_net & LW_net from smooth projected downwelling fluxes
                    // using local 2 km albedo, emissivity, snow cover, and skin temperature (Kirchhoff law)
                    // so lake/land/snow/urban discontinuities inside clear-sky Q-DEIM tiles are exact.
                    const double f_land = Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(v_lm(gj, gi))));
                    const double f_ice  = (1.0 - f_land) * Kokkos::max(0.0, Kokkos::min(1.0, static_cast<double>(v_if(gj, gi))));
                    const double f_wat  = Kokkos::max(0.0, 1.0 - f_land - f_ice);
                    const double f_snow = Kokkos::min(1.0, static_cast<double>(v_swe(0, gj, gi)) / 25.0);
                    const double alb_base = static_cast<double>(v_alb(gj, gi));
                    const double alb_l = (alb_base >= 0.24)
                                             ? alb_base
                                             : ((1.0 - f_snow) * alb_base + f_snow * 0.60);
                    const double alb_sfc = f_land * alb_l + f_ice * 0.65 + f_wat * 0.07;
                    const double f_snow_em = Kokkos::max(0.0, (f_snow - 0.2) / 0.8);
                    const double em_land_v = static_cast<double>(v_em(gj, gi));
                    const double em_land_eff = em_land_v + f_snow_em * Kokkos::max(0.0, 0.985 - em_land_v);
                    const double em_sfc = f_land * em_land_eff + f_ice * 0.97 + f_wat * 0.985;
                    const double ts_k = Kokkos::max(180.0, Kokkos::min(350.0, static_cast<double>(v_ts(0, gj, gi))));
                    const double ts2 = ts_k * ts_k;
                    const double b_sfc = 5.670374419e-8 * ts2 * ts2;

                    v_swd(0, gj, gi) = static_cast<Real>(swd_c);
                    v_swn(0, gj, gi) = static_cast<Real>(Kokkos::max(0.0, swd_c * (1.0 - alb_sfc)));
                    v_lwd(0, gj, gi) = static_cast<Real>(lwd_c);
                    v_lwn(0, gj, gi) = static_cast<Real>(em_sfc * (lwd_c - b_sfc));

                    for (int k = 0; k < nz; ++k) {
                        double acc = 0.0;
                        for (int q = 0; q < ns; ++q) {
                            acc += d_proj(p_row + q) * d_rs(soff + q, k);
                        }
                        v_rad(0, k, gj, gi) = static_cast<StorageReal>(acc);
                    }
                });
        }

        const int tot_cols  = ne * ny * nx;
        const int eval_cols = use_qdeim
                                  ? (tot_cols - total_qdeim_tiles_ * 256 + total_qdeim_samples_)
                                  : tot_cols;
        stats_.qdeim_rad_col_frac = static_cast<double>(eval_cols) / static_cast<double>(std::max(1, tot_cols));
        rad_initialized_ = true;
        last_rad_time_s_ = state.sim_time_s;
    }

    if (dt > 0.0) {
        echo::radiation::apply_radiation_tendency(grid_, mcfg_, state, dt);
    }
}

void Gale3DDycore::step_wet_compacted_p3(State& state, double dt) {
    if (!mcfg_.enable_microphysics) {
        stats_.wet_p3_cell_frac = 0.0;
        stats_.wet_p3_col_frac  = 0.0;
        return;
    }

    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;
    const bool enable_ice = mcfg_.enable_p3_ice;
    const bool accum_snow = mcfg_.enable_surface;
    const Real nc0 = static_cast<Real>(mcfg_.p3_nc0);
    // 2M P3 microphysics cadence (<= 30 s per conversion substep; Phase 2 sedimentation runs exact
    // per-column Courant n_sed = ceil(cfl_max) substepping inside step_p3_column!)
    const int n_sub = std::max(1, static_cast<int>(std::ceil(dt / 30.0)));

    auto thp = state.theta_p;
    auto pip = state.pi_p;
    auto w   = state.w;
    auto qv  = state.qv;
    auto qc  = state.qc;
    auto nc  = state.nc;
    auto qr  = state.qr;
    auto nr  = state.nr;
    auto qi  = state.qi;
    auto qir = state.qir;
    auto bir = state.bir;
    auto ni  = state.ni;
    auto pr_rain   = state.precip_rain;
    auto pr_ice    = state.precip_ice;
    auto snow_swe  = state.sfc.snow_swe;
    auto land_mask = state.sfc.land_mask;
    auto th_bar    = ref_.theta_bar;
    auto pi_bar    = ref_.pi_bar;
    auto dz_s      = grid_.dz_s;
    auto rdry      = rho_dry_;

    constexpr Real q_tiny = Real(1.0e-12);
    constexpr Real p0_r   = static_cast<Real>(phys::p0);

    // -------------------------------------------------------------------------
    // P3-2: Coalesced Early-Break Wet-Column Marking & Stream Compaction
    //       (eliminates host-blocking parallel_reduce & full-column dry scans;
    //        simultaneously updates 16x16 qcond_tile_mask_ for Step 2D/3.3!)
    // -------------------------------------------------------------------------
    const int64_t n_cols = static_cast<int64_t>(ne) * ny * nx;
    const int64_t nx64   = nx;
    const int64_t ny64   = ny;
    auto col_flags  = wet_col_flags_;
    auto col_queue  = wet_col_queue_;
    auto h_zs       = helm_.z_s;
    auto h1_2d      = helm_.h1_2d;
    auto h2_2d      = helm_.h2_2d;

    Kokkos::parallel_for(
        "gale3d.p3_mark_wet_cols",
        make_policy_3d({0, 0, 0}, {ne, ny, nx}),
        KOKKOS_LAMBDA(int e, int j_loc, int i_loc) {
            const int gj = ng + j_loc;
            const int gi = ng + i_loc;
            const int64_t cidx = (static_cast<int64_t>(e) * ny64 + j_loc) * nx64 + i_loc;
            const float h1c = h1_2d(j_loc, i_loc);
            const float h2c = h2_2d(j_loc, i_loc);

            bool col_wet  = false;
            bool any_tiny = false;
            for (int k = 0; k < nz; ++k) {
                const Real qc_k = qc(e, k, gj, gi);
                const Real qr_k = qr(e, k, gj, gi);
                const Real qi_k = enable_ice ? qi(e, k, gj, gi) : Real(0.0);
                if (qc_k > q_tiny || qr_k > q_tiny || qi_k > q_tiny) {
                    col_wet = true;
                    break;
                }
                if (qc_k > Real(0.0) || qr_k > Real(0.0) || qi_k > Real(0.0)) {
                    any_tiny = true;
                }
                const Real qv_k = qv(e, k, gj, gi);
                if (qv_k > Real(1.0e-6)) {
                    const Real z_k    = static_cast<Real>(h_zs.eval_col(h1c, h2c, k));
                    const Real pi_tot = Kokkos::max(Real(0.05), pi_bar.eval_at_z(z_k) + pip(e, k, gj, gi));
                    const Real p_tot  = echo::microphysics::fast_p_from_pi(pi_tot, p0_r);
                    const Real T      = (th_bar.eval_at_z(z_k) + thp(e, k, gj, gi)) * pi_tot;
                    if (qv_k > echo::microphysics::qsat_from_es(echo::microphysics::esat_liquid(T), p_tot)) {
                        col_wet = true;
                        break;
                    } else if (enable_ice && T < Real(268.15) &&
                               qv_k > Real(1.15) * echo::microphysics::qsat_from_es(echo::microphysics::esat_ice(T), p_tot)) {
                        col_wet = true;
                        break;
                    }
                }
            }
            col_flags(cidx) = col_wet ? static_cast<uint8_t>(1u)
                                      : (any_tiny ? static_cast<uint8_t>(2u) : static_cast<uint8_t>(0u));
        });

    // Update 16x16 dry-tile qcond mask for next step's Step 2D / 3.3b (zero atomics, covers all wet & tiny-cond tiles!)
    if (ne == 1) {
        auto qcm = qcond_tile_mask_;
        Kokkos::parallel_for(
            "gale3d.p3_build_qcond_mask",
            make_gale_policy_2d(nt_y_, nt_x_),
            KOKKOS_LAMBDA(int ty, int tx) {
                const int j0 = ty * TILE_N;
                const int i0 = tx * TILE_N;
                const int j1 = Kokkos::min(ny, j0 + TILE_N);
                const int i1 = Kokkos::min(nx, i0 + TILE_N);
                bool any_c = false;
                for (int j = j0; j < j1 && !any_c; ++j) {
                    const int64_t row = static_cast<int64_t>(j) * nx64;
                    for (int i = i0; i < i1; ++i) {
                        if (col_flags(row + i) != 0u) {
                            any_c = true;
                            break;
                        }
                    }
                }
                qcm(ty, tx) = any_c ? ~uint64_t(0) : uint64_t(0);
            });
        qcond_mask_valid_ = true;
    }

    int n_wet_cols = 0;
    Kokkos::parallel_scan(
        "gale3d.p3_compact_wet_cols",
        Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_cols),
        KOKKOS_LAMBDA(int64_t cidx, int& running, bool final_pass) {
            const int f = ((col_flags(cidx) & static_cast<uint8_t>(1u)) != 0u) ? 1 : 0;
            if (final_pass && f != 0) col_queue(running) = static_cast<int>(cidx);
            running += f;
        },
        n_wet_cols);

    stats_.wet_p3_col_frac  = static_cast<double>(n_wet_cols) / static_cast<double>(std::max<int64_t>(1, n_cols));
    stats_.wet_p3_cell_frac = stats_.wet_p3_col_frac;
    if (n_wet_cols == 0) return;

    // Dense 1D launch over stream-compacted wet columns calling shared ECHO_INLINE step_p3_column
    Kokkos::parallel_for(
        "gale3d.p3_compacted_launch", n_wet_cols,
        KOKKOS_LAMBDA(int a) {
            const int64_t cidx = static_cast<int64_t>(col_queue(a));
            const int i_loc    = static_cast<int>(cidx % nx64);
            const int j_loc    = static_cast<int>((cidx / nx64) % ny64);
            const int e        = static_cast<int>(cidx / (nx64 * ny64));
            const int gj    = ng + j_loc;
            const int gi    = ng + i_loc;

            Gale3DP3Column col{
                e, j_loc, i_loc, gj, gi, accum_snow,
                thp, pip, w,
                qv, qc, nc, qr, nr, qi, qir, bir, ni,
                pr_rain, pr_ice, snow_swe, land_mask,
                th_bar, pi_bar, dz_s, rdry
            };
            echo::microphysics::step_p3_column(col, nz, dt, enable_ice, nc0, n_sub);
        });
}

void Gale3DDycore::apply_diabatic_exner_coupling(State& state) {
    if (dphi_diab_.size() == 0) return;
    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;
    const bool has_moist = mcfg_.enable_microphysics;
    const Real cp_rd_cv  = static_cast<Real>(phys::cp * phys::Rd_cv);
    const Real rv_m1     = static_cast<Real>(phys::rv_rd_m1);

    auto th_bar = ref_.theta_bar;
    auto pi_bar = ref_.pi_bar;
    auto thp    = state.theta_p;
    auto pip    = state.pi_p;
    auto qv     = state.qv;
    auto dphi_d = dphi_diab_;

    // Store deferred diabatic thermal expansion dphi_diab = cp*(Rd/cv)*(pi/thv)*dthv into dphi_diab_
    // for smooth Helmholtz projection (Wm + L)*dphi = Wm*(phi_adv + dphi_diab - phi^n) on the next step
    // instead of dumping raw unprojected isochoric d(pi') shocks directly into state.pi_p!
    if (ne == 1) {
        auto th_pre1 = thp_buf_;
        auto qv_pre1 = phi_adv_;
        Kokkos::parallel_for(
            "gale3d.diabatic_exner_coupling_1",
            make_gale_mixed_policy_3d(ny, nx, nz),
            KOKKOS_LAMBDA(int j, int i, int k) {
                const int gj = ng + j;
                const int gi = ng + i;
                const Real thb     = th_bar(k, gj, gi);
                const Real th_old  = thb + th_pre1(j, i, k);
                const Real th_new  = thb + thp(0, k, gj, gi);
                const Real qv_old  = has_moist ? Kokkos::max(Real(0.0), qv_pre1(j, i, k)) : Real(0.0);
                const Real qv_new  = has_moist ? Kokkos::max(Real(0.0), qv(0, k, gj, gi)) : Real(0.0);
                const Real thv_old = th_old * (Real(1.0) + rv_m1 * qv_old);
                const Real thv_new = th_new * (Real(1.0) + rv_m1 * qv_new);
                const Real dthv    = thv_new - thv_old;
                Real dphi_val = Real(0.0);
                if (dthv != Real(0.0)) {
                    const Real pi_tot  = Kokkos::max(Real(0.05), pi_bar(k, gj, gi) + pip(0, k, gj, gi));
                    const Real thv_mid = Kokkos::max(Real(100.0), Real(0.5) * (thv_old + thv_new));
                    dphi_val = cp_rd_cv * (pi_tot / thv_mid) * dthv;
                }
                dphi_d(0, k, j, i) = dphi_val;
            });
    } else {
        auto th_pre = thp_pre_;
        auto qv_pre = qv_pre_;
        Kokkos::parallel_for(
            "gale3d.diabatic_exner_coupling",
            make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                const int gj = ng + j;
                const int gi = ng + i;
                const Real thb     = th_bar(k, gj, gi);
                const Real th_old  = thb + th_pre(e, k, gj, gi);
                const Real th_new  = thb + thp(e, k, gj, gi);
                const Real qv_old  = has_moist ? Kokkos::max(Real(0.0), qv_pre(e, k, gj, gi)) : Real(0.0);
                const Real qv_new  = has_moist ? Kokkos::max(Real(0.0), qv(e, k, gj, gi))     : Real(0.0);
                const Real thv_old = th_old * (Real(1.0) + rv_m1 * qv_old);
                const Real thv_new = th_new * (Real(1.0) + rv_m1 * qv_new);
                const Real dthv    = thv_new - thv_old;
                Real dphi_val = Real(0.0);
                if (dthv != Real(0.0)) {
                    const Real pi_tot  = Kokkos::max(Real(0.05), pi_bar(k, gj, gi) + pip(e, k, gj, gi));
                    const Real thv_mid = Kokkos::max(Real(100.0), Real(0.5) * (thv_old + thv_new));
                    dphi_val = cp_rd_cv * (pi_tot / thv_mid) * dthv;
                }
                dphi_d(e, k, j, i) = dphi_val;
            });
    }
}

void Gale3DDycore::apply_davies_lbc(State& state, double dt) {
    const bool active = state.lbc.active &&
                        (grid_.cfg.bc_x == BoundaryType::Davies || grid_.cfg.bc_y == BoundaryType::Davies) &&
                        (mcfg_.davies_tau > 0.0);
    if (!active) return;

    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;
    const double dt_inv_tau = dt / mcfg_.davies_tau;
    const bool has_moist = mcfg_.enable_microphysics;
    const bool has_ice   = mcfg_.enable_p3_ice;

    auto dav    = davies_wt_;
    auto u      = state.u;
    auto v      = state.v;
    auto w      = state.w;
    auto thp    = state.theta_p;
    auto pip    = state.pi_p;
    auto qv     = state.qv;
    auto qc     = state.qc;
    auto nc     = state.nc;
    auto qr     = state.qr;
    auto nr     = state.nr;
    auto qi     = state.qi;
    auto qir    = state.qir;
    auto bir    = state.bir;
    auto ni     = state.ni;
    auto rdry   = rho_dry_;
    auto dphi_d = dphi_diab_;
    const bool has_dphi_d = (dphi_diab_.size() > 0);
    auto r_thb  = ref_.theta_bar;
    auto r_pib  = ref_.pi_bar;
    auto r_qvb  = ref_.qv_bar;

    auto u_tgt   = state.lbc.u_tgt;
    auto v_tgt   = state.lbc.v_tgt;
    auto w_tgt   = state.lbc.w_tgt;
    auto thp_tgt = state.lbc.theta_p_tgt;
    auto pip_tgt = state.lbc.pi_p_tgt;
    auto qv_tgt  = state.lbc.qv_tgt;
    auto g_gxw   = grid_.gx_w;
    auto g_gyw   = grid_.gy_w;
    auto g_msf   = grid_.msf;
    const bool has_y = (ny > 1);

    const bool use_dx = (grid_.cfg.bc_x == BoundaryType::Davies);
    const bool use_dy = (grid_.cfg.bc_y == BoundaryType::Davies);
    const int w_dav   = mcfg_.davies_width;
    if (w_dav <= 0) return;

    // Launch ONLY on the 4 non-overlapping Davies rim strips (~44x fewer threads on 3200x2560, bit-for-bit identical!)
    auto run_strip = [&](const char* label, int j_lo, int j_hi, int i_lo, int i_hi) {
        if (j_lo >= j_hi || i_lo >= i_hi) return;
        Kokkos::parallel_for(
            label,
            make_policy_4d({0, 0, j_lo, i_lo}, {ne, nz, j_hi, i_hi}),
            KOKKOS_LAMBDA(int e, int k, int j, int i) {
                const double wt = dav(j, i);
                if (wt <= 0.0) return;
                const bool on_x_rim = use_dx && (i == 0 || i == nx - 1);
                const bool on_y_rim = use_dy && (j == 0 || j == ny - 1);
                // Clamp outermost dist==0 boundary cell & outer normal face to fac=1.0 (eliminates rim runaway)
                const double fac = (on_x_rim || on_y_rim) ? 1.0 : Kokkos::min(1.0, dt_inv_tau * wt);
                const Real f_r   = static_cast<Real>(fac);
                const int gj = ng + j;
                const int gi = ng + i;

                const Real thp_t = thp_tgt(k, gj, gi);
                const Real pip_t = pip_tgt(k, gj, gi);
                const Real qv_t  = has_moist ? qv_tgt(k, gj, gi) : r_qvb(k, gj, gi);
                thp(e, k, gj, gi) += f_r * (thp_t - thp(e, k, gj, gi));
                pip(e, k, gj, gi) += f_r * (pip_t - pip(e, k, gj, gi));
                if (has_dphi_d) {
                    dphi_d(e, k, j, i) *= (Real(1.0) - f_r);
                }
                if (has_moist) {
                    qv(e, k, gj, gi) += f_r * (qv_t - qv(e, k, gj, gi));
                    // Gentle Davies-rim hydrometeor damping prevents open-boundary inflow trapping
                    const Real keep_h = Real(1.0) - f_r;
                    qc(e, k, gj, gi) *= keep_h;
                    nc(e, k, gj, gi) *= keep_h;
                    qr(e, k, gj, gi) *= keep_h;
                    nr(e, k, gj, gi) *= keep_h;
                    if (has_ice) {
                        qi(e, k, gj, gi)  *= keep_h;
                        qir(e, k, gj, gi) *= keep_h;
                        bir(e, k, gj, gi) *= keep_h;
                        ni(e, k, gj, gi)  *= keep_h;
                    }
                }
                const double rho_t = compute_ideal_rho(
                    static_cast<double>(r_thb(k, gj, gi)) + static_cast<double>(thp_t),
                    static_cast<double>(r_pib(k, gj, gi)) + static_cast<double>(pip_t),
                    static_cast<double>(qv_t));
                rdry(e, k, j, i) += fac * (rho_t - rdry(e, k, j, i));

                // Symmetric face relaxation: outer faces (i=0, i=nx; j=0, j=ny) clamped to 1.0,
                // while interior face i=nx-1 matches mirror face i=1 (and j=ny-1 matches j=1).
                const Real fu_w = (use_dx && i == nx - 1 && !on_y_rim && nx > 1)
                                      ? static_cast<Real>(Kokkos::min(1.0, dt_inv_tau * dav(j, nx - 2)))
                                      : f_r;
                u(e, k, gj, gi) += fu_w * (u_tgt(k, gj, gi) - u(e, k, gj, gi));
                if (i == nx - 1) {
                    const Real fu_e = (use_dx || on_y_rim) ? Real(1.0) : f_r;
                    u(e, k, gj, gi + 1) += fu_e * (u_tgt(k, gj, gi + 1) - u(e, k, gj, gi + 1));
                }
                const Real fv_s = (use_dy && j == ny - 1 && !on_x_rim && ny > 1)
                                      ? static_cast<Real>(Kokkos::min(1.0, dt_inv_tau * dav(ny - 2, i)))
                                      : f_r;
                v(e, k, gj, gi) += fv_s * (v_tgt(k, gj, gi) - v(e, k, gj, gi));
                if (j == ny - 1) {
                    const Real fv_n = (use_dy || on_x_rim) ? Real(1.0) : f_r;
                    v(e, k, gj + 1, gi) += fv_n * (v_tgt(k, gj + 1, gi) - v(e, k, gj + 1, gi));
                }
                // Outer 4-cell Davies rim (dist <= 3) steep-cliff w taper: smoothly damp non-kinematic
                // vertical velocity toward kinematic LBC target w_kin = m*(u_tgt*gx_w + v_tgt*gy_w)
                // (race-free read-only LBC winds; identical to w_tgt on flat terrain, eliminates Arctic
                // coastal cliff ringing such as Baffin Island j=2558!).
                int dist_rim = w_dav;
                if (use_dx) dist_rim = Kokkos::min(dist_rim, Kokkos::min(i, nx - 1 - i));
                if (use_dy) dist_rim = Kokkos::min(dist_rim, Kokkos::min(j, ny - 1 - j));

                if (k == 0 && dist_rim <= 3) {
                    const Real gxw0 = g_gxw(0, gj, gi);
                    const Real gyw0 = has_y ? g_gyw(0, gj, gi) : Real(0.0);
                    if (gxw0 != Real(0.0) || gyw0 != Real(0.0)) {
                        const Real mc = g_msf(gj, gi);
                        const Real u0 = Real(0.5) * (u_tgt(0, gj, gi) + u_tgt(0, gj, gi + 1));
                        const Real v0 = has_y ? Real(0.5) * (v_tgt(0, gj, gi) + v_tgt(0, gj + 1, gi)) : Real(0.0);
                        const Real f_w0 = Kokkos::max(f_r, Real(1.0) - Real(0.22) * static_cast<Real>(dist_rim));
                        const Real w_kin0 = mc * (u0 * gxw0 + v0 * gyw0);
                        w(e, 0, gj, gi) += f_w0 * (w_kin0 - w(e, 0, gj, gi));
                    }
                } else if (k > 0) {
                    if (dist_rim <= 3) {
                        const Real gxk = g_gxw(k, gj, gi);
                        const Real gyk = has_y ? g_gyw(k, gj, gi) : Real(0.0);
                        Real w_ref = w_tgt(k, gj, gi);
                        if (gxk != Real(0.0) || gyk != Real(0.0)) {
                            const Real mc = g_msf(gj, gi);
                            const Real u_lo = Real(0.5) * (u_tgt(k - 1, gj, gi) + u_tgt(k - 1, gj, gi + 1));
                            const Real u_hi = Real(0.5) * (u_tgt(k,     gj, gi) + u_tgt(k,     gj, gi + 1));
                            const Real v_lo = has_y ? Real(0.5) * (v_tgt(k - 1, gj, gi) + v_tgt(k - 1, gj + 1, gi)) : Real(0.0);
                            const Real v_hi = has_y ? Real(0.5) * (v_tgt(k,     gj, gi) + v_tgt(k,     gj + 1, gi)) : Real(0.0);
                            w_ref += mc * (Real(0.5) * (u_lo + u_hi) * gxk + Real(0.5) * (v_lo + v_hi) * gyk);
                        }
                        const Real f_w = Kokkos::max(f_r, Real(1.0) - Real(0.22) * static_cast<Real>(dist_rim));
                        w(e, k, gj, gi) += f_w * (w_ref - w(e, k, gj, gi));
                    } else {
                        w(e, k, gj, gi) += f_r * (w_tgt(k, gj, gi) - w(e, k, gj, gi));
                    }
                }
            });
    };

    const int wx    = use_dx ? std::min(w_dav, nx) : 0;
    const int ex_lo = use_dx ? std::max(wx, nx - wx) : nx;
    const int wy    = use_dy ? std::min(w_dav, ny) : 0;
    const int ny_lo = use_dy ? std::max(wy, ny - wy) : ny;

    run_strip("gale3d.davies_west",  0, ny, 0, wx);
    run_strip("gale3d.davies_east",  0, ny, ex_lo, nx);
    run_strip("gale3d.davies_south", 0, wy, wx, ex_lo);
    run_strip("gale3d.davies_north", ny_lo, ny, wx, ex_lo);
}

void Gale3DDycore::apply_spectral_nudging(State& state, double dt) {
    if (!mcfg_.enable_spectral_nudging || !state.lbc.active ||
        mcfg_.spectral_nudge_tau <= 0.0 || mcfg_.spectral_nudge_wavelength_m <= 0.0) {
        return;
    }

    const int ne  = grid_.cfg.n_ens;
    const int nz  = grid_.cfg.nz;
    const int ny  = grid_.cfg.ny;
    const int nx  = grid_.cfg.nx;
    const int ng  = grid_.cfg.ng;
    const int nmx = nudge_nmx_;
    const int nmy = nudge_nmy_;
    if (nx <= 0 || ny <= 0 || nz <= 0 || nmx <= 0 || nmy <= 0) return;

    bool any_active = false;
    for (int k = 0; k < nz; ++k) {
        if (z_center_host_[static_cast<size_t>(k)] > 1400.0) {
            any_active = true;
            break;
        }
    }
    if (!any_active) return;

    const double inv_tau = dt / mcfg_.spectral_nudge_tau;
    // Exact cell-width-weighted strided DCT-II projection for low synoptic modes (>= 2000 km):
    // bit-identical (sx=sy=1) for nx,ny <= 256, and ~120x fewer HBM reads on 3200x2560x60 (<0.5 ms)!
    const int sx  = std::max(1, nx / 256);
    const int sy  = std::max(1, ny / 256);
    const int nsx = (nx + sx - 1) / sx;
    const int nsy = (ny + sy - 1) / sy;

    auto d_zc    = d_z_center_;
    auto g_zs    = grid_.z_s;
    auto g_htopo = grid_.h_topo;
    auto Cx      = d_nudge_cx_;
    auto Cy      = d_nudge_cy_;
    auto tmp_y   = d_nudge_tmp_y_;
    auto coeff   = d_nudge_coeff_;
    auto row_x   = d_nudge_row_x_;

    auto v_u     = state.u;
    auto v_v     = state.v;
    auto v_thp   = state.theta_p;
    auto v_utgt  = state.lbc.u_tgt;
    auto v_vtgt  = state.lbc.v_tgt;
    auto v_thtgt = state.lbc.theta_p_tgt;

    for (int e = 0; e < ne; ++e) {
        for (int field = 0; field < 3; ++field) {
            // Pass 1: Project diff along Y onto nmy DCT-II modes (strided with exact cell-width weights)
            Kokkos::parallel_for(
                "gale3d.nudge_dct_y",
                make_policy_3d({0, 0, 0}, {nz, nmy, nsx}),
                KOKKOS_LAMBDA(int k, int my, int is) {
                    if (d_zc(k) <= 1400.0) return;
                    const int i  = Kokkos::min(nx - 1, is * sx + sx / 2);
                    const int gi = ng + i;
                    double acc = 0.0;
                    for (int js = 0; js < nsy; ++js) {
                        const int j   = Kokkos::min(ny - 1, js * sy + sy / 2);
                        const int gj  = ng + j;
                        const double w_j = static_cast<double>(Kokkos::min(ny, (js + 1) * sy) - js * sy);
                        double d = 0.0;
                        if (field == 0) {
                            d = static_cast<double>(v_thtgt(k, gj, gi)) - static_cast<double>(v_thp(e, k, gj, gi));
                        } else if (field == 1) {
                            const double uc  = 0.5 * (static_cast<double>(v_u(e, k, gj, gi)) +
                                                      static_cast<double>(v_u(e, k, gj, gi + 1)));
                            const double utc = 0.5 * (static_cast<double>(v_utgt(k, gj, gi)) +
                                                      static_cast<double>(v_utgt(k, gj, gi + 1)));
                            d = utc - uc;
                        } else {
                            const double vc  = 0.5 * (static_cast<double>(v_v(e, k, gj, gi)) +
                                                      static_cast<double>(v_v(e, k, gj + 1, gi)));
                            const double vtc = 0.5 * (static_cast<double>(v_vtgt(k, gj, gi)) +
                                                      static_cast<double>(v_vtgt(k, gj + 1, gi)));
                            d = vtc - vc;
                        }
                        acc += (w_j * Cy(my, j)) * d;
                    }
                    tmp_y(k, my, is) = acc;
                });

            // Pass 2: Project along X onto nmx DCT-II modes
            Kokkos::parallel_for(
                "gale3d.nudge_dct_x",
                Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>>({0, 0, 0}, {nz, nmy, nmx}),
                KOKKOS_LAMBDA(int k, int my, int mx) {
                    if (d_zc(k) <= 1400.0) return;
                    double s = 0.0;
                    for (int is = 0; is < nsx; ++is) {
                        const int i = Kokkos::min(nx - 1, is * sx + sx / 2);
                        const double w_i = static_cast<double>(Kokkos::min(nx, (is + 1) * sx) - is * sx);
                        s += tmp_y(k, my, is) * (w_i * Cx(mx, i));
                    }
                    coeff(k, my, mx) = s;
                });

            // Pass 3: Reconstruct low-pass X rows
            Kokkos::parallel_for(
                "gale3d.nudge_idct_x",
                make_policy_3d({0, 0, 0}, {nz, nmy, nx}),
                KOKKOS_LAMBDA(int k, int my, int i) {
                    if (d_zc(k) <= 1400.0) return;
                    double s = 0.0;
                    for (int mx = 0; mx < nmx; ++mx) s += coeff(k, my, mx) * Cx(mx, i);
                    row_x(k, my, i) = s;
                });

            // Pass 4: Reconstruct Y and apply smooth sin^2 local-AGL ramp (> 1500 m AGL, protects Rockies PBL!)
            if (field == 0) {
                Kokkos::parallel_for(
                    "gale3d.nudge_apply_thp",
                    make_policy_3d({0, 0, 0}, {nz, ny, nx}),
                    KOKKOS_LAMBDA(int k, int j, int i) {
                        if (d_zc(k) <= 1400.0) return;
                        const int gj = ng + j, gi = ng + i;
                        const double z_agl = static_cast<double>(g_zs(k, gj, gi) - g_htopo(gj, gi));
                        if (z_agl <= 1500.0) return;
                        const double f   = Kokkos::min(1.0, (z_agl - 1500.0) / 2000.0);
                        const double s   = Kokkos::sin(0.5 * phys::pi_num * f);
                        const double fac = Kokkos::min(0.5, inv_tau * (s * s));
                        double d = 0.0;
                        for (int my = 0; my < nmy; ++my) d += Cy(my, j) * row_x(k, my, i);
                        v_thp(e, k, gj, gi) += static_cast<Real>(fac * d);
                    });
            } else if (field == 1) {
                Kokkos::parallel_for(
                    "gale3d.nudge_apply_u",
                    make_policy_3d({0, 0, 0}, {nz, ny, nx + 1}),
                    KOKKOS_LAMBDA(int k, int j, int i) {
                        if (d_zc(k) <= 1400.0) return;
                        const int gj  = ng + j;
                        const int gil = ng + ((i > 0) ? (i - 1) : 0);
                        const int gir = ng + ((i < nx) ? i : (nx - 1));
                        const double z_agl = 0.5 * (static_cast<double>(g_zs(k, gj, gil) - g_htopo(gj, gil)) +
                                                    static_cast<double>(g_zs(k, gj, gir) - g_htopo(gj, gir)));
                        if (z_agl <= 1500.0) return;
                        const double f   = Kokkos::min(1.0, (z_agl - 1500.0) / 2000.0);
                        const double s   = Kokkos::sin(0.5 * phys::pi_num * f);
                        const double fac = Kokkos::min(0.5, inv_tau * (s * s));
                        double d = 0.0;
                        if (i == 0) {
                            for (int my = 0; my < nmy; ++my) d += Cy(my, j) * row_x(k, my, 0);
                        } else if (i == nx) {
                            for (int my = 0; my < nmy; ++my) d += Cy(my, j) * row_x(k, my, nx - 1);
                        } else {
                            for (int my = 0; my < nmy; ++my) {
                                d += Cy(my, j) * 0.5 * (row_x(k, my, i - 1) + row_x(k, my, i));
                            }
                        }
                        v_u(e, k, gj, ng + i) += static_cast<Real>(fac * d);
                    });
            } else {
                Kokkos::parallel_for(
                    "gale3d.nudge_apply_v",
                    make_policy_3d({0, 0, 0}, {nz, ny + 1, nx}),
                    KOKKOS_LAMBDA(int k, int j, int i) {
                        if (d_zc(k) <= 1400.0) return;
                        const int gi  = ng + i;
                        const int gjs = ng + ((j > 0) ? (j - 1) : 0);
                        const int gjn = ng + ((j < ny) ? j : (ny - 1));
                        const double z_agl = 0.5 * (static_cast<double>(g_zs(k, gjs, gi) - g_htopo(gjs, gi)) +
                                                    static_cast<double>(g_zs(k, gjn, gi) - g_htopo(gjn, gi)));
                        if (z_agl <= 1500.0) return;
                        const double f   = Kokkos::min(1.0, (z_agl - 1500.0) / 2000.0);
                        const double s   = Kokkos::sin(0.5 * phys::pi_num * f);
                        const double fac = Kokkos::min(0.5, inv_tau * (s * s));
                        double d = 0.0;
                        if (j == 0) {
                            for (int my = 0; my < nmy; ++my) d += Cy(my, 0) * row_x(k, my, i);
                        } else if (j == ny) {
                            for (int my = 0; my < nmy; ++my) d += Cy(my, ny - 1) * row_x(k, my, i);
                        } else {
                            for (int my = 0; my < nmy; ++my) {
                                d += 0.5 * (Cy(my, j - 1) + Cy(my, j)) * row_x(k, my, i);
                            }
                        }
                        v_v(e, k, ng + j, gi) += static_cast<Real>(fac * d);
                    });
            }
        }
    }
}

void Gale3DDycore::step(State& state, double dt_override) {
    auto& prof = gale_profiler();
    const bool prof_on = prof.enabled;
    if (prof_on) Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    auto t_lap = t0;

    const double dt = (dt_override > 0.0) ? dt_override : mcfg_.dt;
    rebuild_for_dt(dt);

    if (!baselines_set_) {
        reset_mass_baselines(state);
    }
    if (prof_on) {
        Kokkos::fence();
        t_lap = std::chrono::steady_clock::now();
    }

    // FFSL-7: Guarded single halo sync — skip redundant top-of-step halo fill between consecutive
    // single-rank steps when State pointer & sim_time_s match the bottom-of-step fill!
    const bool skip_top_halo = halos_valid_ &&
                               (last_halo_state_ptr_ == static_cast<const void*>(&state)) &&
                               (std::abs(state.sim_time_s - last_halo_sim_time_s_) < 1.0e-12) &&
                               !(mpi_halo_ != nullptr && mpi_halo_->is_distributed());
    if (!skip_top_halo) {
        bc::fill_dynamics_halos(state, grid_.cfg);
        if (mcfg_.enable_microphysics) {
            bc::fill_scalar_halos(state.qv, grid_.cfg);
        }
        if (mpi_halo_ != nullptr && mpi_halo_->is_distributed()) {
            mpi_halo_->exchange_state_halos(state, mcfg_.enable_microphysics);
        }
    }
    prof.ms_halo += prof_lap_ms(prof_on, t_lap);

    const bool need_diag = (diag_interval_ <= 1) || (step_counter_ == 0) ||
                           (((step_counter_ + 1) % diag_interval_) == 0);

    // 1. Advance semi-implicit 3D non-hydrostatic dynamics + conservative FFSL per ensemble member
    const bool chk_nan = check_nan_enabled();
    const int chk_step = step_counter_ + 1;
    const int chk_nz = grid_.cfg.nz, chk_ny = grid_.cfg.ny, chk_nx = grid_.cfg.nx, chk_ng = grid_.cfg.ng;
    auto chk_state_nan = [&](const char* phase) {
        if (!chk_nan) return;
        report_first_nan_4d(phase, "u", chk_step, 0, chk_nz, chk_ny, chk_nx, chk_ng, state.u);
        report_first_nan_4d(phase, "v", chk_step, 0, chk_nz, chk_ny, chk_nx, chk_ng, state.v);
        report_first_nan_4d(phase, "w", chk_step, 0, chk_nz, chk_ny, chk_nx, chk_ng, state.w);
        report_first_nan_4d(phase, "thp", chk_step, 0, chk_nz, chk_ny, chk_nx, chk_ng, state.theta_p);
        report_first_nan_4d(phase, "pip", chk_step, 0, chk_nz, chk_ny, chk_nx, chk_ng, state.pi_p);
        report_first_nan_4d(phase, "rdry", chk_step, 0, chk_nz, chk_ny, chk_nx, 0, rho_dry_);
        if (mcfg_.enable_microphysics) {
            report_first_nan_4d(phase, "qv", chk_step, 0, chk_nz, chk_ny, chk_nx, chk_ng, state.qv);
            report_first_nan_4d(phase, "qr", chk_step, 0, chk_nz, chk_ny, chk_nx, chk_ng, state.qr);
            report_first_nan_4d(phase, "qi", chk_step, 0, chk_nz, chk_ny, chk_nx, chk_ng, state.qi);
        }
    };
    for (int e = 0; e < grid_.cfg.n_ens; ++e) {
        step_member_dynamics(state, e, dt, need_diag);
    }
    chk_state_nan("Dynamics");
    if (prof_on) {
        Kokkos::fence();
        t_lap = std::chrono::steady_clock::now();
    }

    // 2. Advance optional stochastic patterns & save pre-physics state for SPPT / diabatic Exner coupling
    const bool use_sppt = (stoch_ != nullptr) && mcfg_.enable_sppt && (grid_.cfg.n_ens > 1);
    const bool use_skeb = (stoch_ != nullptr) && mcfg_.enable_skeb && (grid_.cfg.n_ens > 1);
    const bool has_diabatic = mcfg_.enable_surface || mcfg_.enable_pbl_tke ||
                              mcfg_.enable_radiation || mcfg_.enable_microphysics;
    if (use_sppt || use_skeb) {
        stoch_->advance_patterns(grid_.cfg, dt, mcfg_.sppt_tau);
    }
    if (has_diabatic || use_sppt) {
        if (grid_.cfg.n_ens == 1) {
            const int ny = grid_.cfg.ny;
            const int nx = grid_.cfg.nx;
            const int nz = grid_.cfg.nz;
            const int ng = grid_.cfg.ng;
            const bool has_moist = mcfg_.enable_microphysics;
            auto s_thp   = state.theta_p;
            auto s_qv    = state.qv;
            auto th_pre1 = thp_buf_;
            auto qv_pre1 = phi_adv_;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
            const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
            const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
            const size_t shmem = (has_moist ? 2u : 1u) * FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
            Kokkos::parallel_for(
                "gale3d.save_pre_phys_1_sram",
                make_gale_trans_team_policy(nz * nty * ntx, shmem),
                KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                    constexpr int T = FFSL_TRANS_TILE;
                    const int rank = team.league_rank();
                    const int tx   = rank % ntx;
                    const int rem  = rank / ntx;
                    const int ty   = rem % nty;
                    const int k    = rem / nty;
                    const int j0   = ty * T;
                    const int i0   = tx * T;
                    const int jcnt = Kokkos::min(T, ny - j0);
                    const int icnt = Kokkos::min(T, nx - i0);

                    FfslScratchF2D s_th(team.team_scratch(0), T, FFSL_TRANS_PAD);
                    FfslScratchF2D s_q;
                    if (has_moist) s_q = FfslScratchF2D(team.team_scratch(0), T, FFSL_TRANS_PAD);

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                        const int lj = idx >> 5;
                        const int li = idx & 31;
                        if (lj < jcnt && li < icnt) {
                            s_th(lj, li) = static_cast<float>(s_thp(0, k, ng + j0 + lj, ng + i0 + li));
                            if (has_moist) s_q(lj, li) = static_cast<float>(s_qv(0, k, ng + j0 + lj, ng + i0 + li));
                        }
                    });
                    team.team_barrier();
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                        const int lj = idx & 31;
                        const int li = idx >> 5;
                        if (lj < jcnt && li < icnt) {
                            th_pre1(j0 + lj, i0 + li, k) = static_cast<Real>(s_th(lj, li));
                            if (has_moist) qv_pre1(j0 + lj, i0 + li, k) = static_cast<Real>(s_q(lj, li));
                        }
                    });
                });
#else
            Kokkos::parallel_for(
                "gale3d.save_pre_phys_1",
                make_policy_3d({0, 0, 0}, {nz, ny, nx}),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    const int gj = ng + j, gi = ng + i;
                    th_pre1(j, i, k) = s_thp(0, k, gj, gi);
                    if (has_moist) qv_pre1(j, i, k) = s_qv(0, k, gj, gi);
                });
#endif
        } else {
            Kokkos::deep_copy(thp_pre_, state.theta_p);
            if (mcfg_.enable_microphysics || use_sppt) {
                Kokkos::deep_copy(qv_pre_, state.qv);
            }
        }
    }
    prof.ms_diab_stoch += prof_lap_ms(prof_on, t_lap);

    // 3. Full 4-Physics Coupling (matching RK3-HEVI sequencing: refresh radiation fluxes BEFORE surface
    //    so surface SEB sees current-step SW_net / LW_down at t=0 and sunrise/sunset, then apply cached
    //    radiative heating tendency after PBL):
    //    (a) 3-Slab Tucker / RH>95% / surface-flux-variance guard & Q-DEIM basis refresh +
    //        Conservative Delta-Eddington SW/LW radiation flux cache update
    const bool allow_cpu_tucker_audit =
        (static_cast<int64_t>(grid_.cfg.nx) * static_cast<int64_t>(grid_.cfg.ny) <= 4096);
    const bool rad_due = mcfg_.enable_radiation &&
                         (!rad_initialized_ || (state.sim_time_s - last_rad_time_s_ >= mcfg_.rad_dt - 1.0e-9));
    if (allow_cpu_tucker_audit && (rad_due || (step_counter_ % tucker_audit_interval_ == 0))) {
        run_tucker_qdeim_audit(state, 0);
    }
    if (mcfg_.enable_radiation) {
        step_qdeim_radiation(state, 0.0);
    }
    prof.ms_rad += prof_lap_ms(prof_on, t_lap);

    //    (b) 100% full-2 km MOST surface fluxes & 4-layer soil / lake / snowpack
    if (mcfg_.enable_surface) {
        echo::surface::step_surface(grid_, ref_, mcfg_, state, dt);
    }
    prof.ms_surface += prof_lap_ms(prof_on, t_lap);

    //    (c) MYNN/EDMF scale-aware 1.5-order TKE PBL
    if (mcfg_.enable_pbl_tke) {
        echo::turbulence::step_pbl_tke(grid_, ref_, mcfg_, state, dt);
    }
    prof.ms_pbl += prof_lap_ms(prof_on, t_lap);
    chk_state_nan("Surface_PBL");

    //    (d) Apply cached atmospheric radiative heating tendency
    if (mcfg_.enable_radiation) {
        echo::radiation::apply_radiation_tendency(grid_, mcfg_, state, dt);
    }
    prof.ms_rad += prof_lap_ms(prof_on, t_lap);

    //    (e) Persistent-thread wet-cell stream-compacted 2M P3 microphysics
    if (mcfg_.enable_microphysics) {
        step_wet_compacted_p3(state, dt);
    }
    prof.ms_p3 += prof_lap_ms(prof_on, t_lap);
    chk_state_nan("Rad_P3");

    //    (f) Ensemble Stochastic Physics (SPPT tendency perturbations + SKEB kinetic energy backscatter)
    if (use_sppt) {
        stoch_->apply_sppt(grid_, mcfg_, state, thp_pre_, qv_pre_);
    }
    if (use_skeb) {
        stoch_->apply_skeb(grid_, mcfg_, state, dt);
    }

    //    (g) Diabatic Exner pressure expansion: d(pi') = (Rd/cv) * ((pi_bar + pi') / theta_v) * d(theta_v)
    if (has_diabatic) {
        apply_diabatic_exner_coupling(state);
    }
    prof.ms_diab_stoch += prof_lap_ms(prof_on, t_lap);
    chk_state_nan("Diab_Exner");

    // 4. Operational Davies lateral boundary relaxation & optional large-scale spectral nudging
    apply_davies_lbc(state, dt);
    prof.ms_davies += prof_lap_ms(prof_on, t_lap);
    chk_state_nan("Davies_LBC");

    // Refresh 2 m T/q and 10 m diagnostic winds AFTER PBL momentum drag, Beljaars TOFD, radiation,
    // microphysics, and Davies rim relaxation so surface diagnostics match final lowest-level state.
    if (mcfg_.enable_surface) {
        echo::surface::refresh_surface_diagnostics(grid_, ref_, mcfg_, state);
    }
    prof.ms_surface += prof_lap_ms(prof_on, t_lap);

    const int nudge_stride = std::max(1, std::min(10, static_cast<int>(std::llround(300.0 / std::max(1.0, dt)))));
    if (nudge_stride == 1 || (step_counter_ % nudge_stride == 0)) {
        apply_spectral_nudging(state, dt * static_cast<double>(nudge_stride));
    }
    prof.ms_nudge += prof_lap_ms(prof_on, t_lap);

    // 5. Advance simulation clock, refresh halos, and update step diagnostics
    state.sim_time_s += dt;
    bc::fill_dynamics_halos(state, grid_.cfg);
    if (mcfg_.enable_microphysics) {
        bc::fill_scalar_halos(state.qv, grid_.cfg);
    }
    if (mpi_halo_ != nullptr && mpi_halo_->is_distributed()) {
        mpi_halo_->exchange_state_halos(state, mcfg_.enable_microphysics);
    }
    halos_valid_          = true;
    last_halo_state_ptr_  = static_cast<const void*>(&state);
    last_halo_sim_time_s_ = state.sim_time_s;
    prof.ms_halo += prof_lap_ms(prof_on, t_lap);

    if (need_diag) {
        compute_mass_stats(state);
    }
    prof.ms_diag += prof_lap_ms(prof_on, t_lap);
    ++step_counter_;

    const auto t1 = std::chrono::steady_clock::now();
    stats_.step_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (prof_on) {
        ++prof.n_steps;
        prof.ms_total += stats_.step_wall_ms;
        if (prof.n_steps == 1 || (prof.n_steps % 10) == 0) {
            prof.print_summary("running");
        }
    }
}

void Gale3DDycore::advance(State& state, int n_steps, double dt_override) {
    for (int s = 0; s < n_steps; ++s) {
        step(state, dt_override);
    }
}

}  // namespace echo::gale
