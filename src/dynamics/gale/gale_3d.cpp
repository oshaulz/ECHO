#include "dynamics/gale/gale_3d.hpp"
#include "dynamics/gale/gale_da.hpp"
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

// Smooth isotropic raised-cosine spectral low-pass weight H(K) in [0, 1] for 2D DCT-II modes:
//   H = 1 for wavelength lambda >= lambda_hi (K <= k_hi),
//   H = 0 for wavelength lambda <= lambda_lo (K >= k_lo),
//   C^1 raised-cosine transition on (k_hi, k_lo) -> zero Gibbs ringing!
ECHO_INLINE double dct2_cosine_weight(int mx, int my, double inv_2lx, double inv_2ly,
                                      double k_lo, double k_hi) {
    const double kx = static_cast<double>(mx) * inv_2lx;
    const double ky = static_cast<double>(my) * inv_2ly;
    const double kh = Kokkos::sqrt(kx * kx + ky * ky);
    if (kh <= k_hi) return 1.0;
    if (kh >= k_lo) return 0.0;
    const double t = (kh - k_hi) / Kokkos::max(1.0e-30, k_lo - k_hi);
    return 0.5 * (1.0 + Kokkos::cos(phys::pi_num * t));
}

// Shared Pass 2 (X DCT-II projection with raised-cosine rolloff) + Pass 3 (X IDCT reconstruction)
// into row_x(field, k, my, i) — shared by both apply_spectral_nudging & apply_large_scale_blend.
inline void dct2_project_x_and_reconstruct(
    int field, int k_start, int nz, int nx, int nmx, int nmy, int sx, int nsx,
    double inv_2lx, double inv_2ly, double k_lo, double k_hi,
    const View2D<double>& Cx, const View3D<double>& tmp_y,
    const View3D<double>& coeff, const View4D<float>& row_x) {
    Kokkos::parallel_for(
        "gale3d.dct2_x",
        make_policy_3d({k_start, 0, 0}, {nz, nmy, nmx}),
        KOKKOS_LAMBDA(int k, int my, int mx) {
            const double h_k = dct2_cosine_weight(mx, my, inv_2lx, inv_2ly, k_lo, k_hi);
            if (h_k <= 0.0) {
                coeff(k, my, mx) = 0.0;
                return;
            }
            double s = 0.0;
            for (int is = 0; is < nsx; ++is) {
                const int i = Kokkos::min(nx - 1, is * sx + sx / 2);
                const double w_i = static_cast<double>(Kokkos::min(nx, (is + 1) * sx) - is * sx);
                s += tmp_y(k, my, is) * (w_i * Cx(mx, i));
            }
            coeff(k, my, mx) = s * h_k;
        });

    Kokkos::parallel_for(
        "gale3d.idct2_x",
        make_policy_3d({k_start, 0, 0}, {nz, nmy, nx}),
        KOKKOS_LAMBDA(int k, int my, int i) {
            double s = 0.0;
            for (int mx = 0; mx < nmx; ++mx) s += coeff(k, my, mx) * Cx(mx, i);
            row_x(field, k, my, i) = static_cast<float>(s);
        });
}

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
        "gale3d.check_nan_4d",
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
        "gale3d.check_nan_3d",
        make_gale_policy_3d(ny, nx, nz),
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
        "gale3d.check_nan_2d",
        make_gale_mixed_policy_2d(ny, nx),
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

// Exact mass-weighted conservative monotonic 6th-order filter pass on qv (buffer -> State::qv).
// Symmetric face dry mass M_f = min(M_L, M_R) guarantees exact sum(M*qv) conservation,
// constant-field preservation, and strict positivity even over steep SLEVE terrain & LCC m != 1.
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
constexpr uint8_t FLAT_SLOPE_E   = 1u << 0;  // x-face (j,i)-(j,ip) has non-zero terrain slope
constexpr uint8_t FLAT_SLOPE_W   = 1u << 1;  // x-face (j,im)-(j,i) has non-zero terrain slope
constexpr uint8_t FLAT_SLOPE_N   = 1u << 2;  // y-face (j,i)-(jp,i) has non-zero terrain slope
constexpr uint8_t FLAT_SLOPE_S   = 1u << 3;  // y-face (jm,i)-(j,i) has non-zero terrain slope
constexpr uint8_t FLAT_NEEDS_GZ  = 1u << 4;  // column (j,i) needs grad_z(phi^n) or grad_z(dphi)
constexpr uint8_t FLAT_HAS_GXYW  = 1u << 5;  // column (j,i) has non-zero centered gx_w or gy_w
constexpr uint8_t FLAT_IS_ZERO_H = 1u << 6;  // analytic SLEVE column with exact h1 == 0 && h2 == 0 (1D LUT!)

template <typename T = Real>
using RightView3DUnmanaged = Kokkos::View<T***, Kokkos::LayoutRight, MemSpace, Kokkos::MemoryUnmanaged>;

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
    const double dqv  = has_moist ? (static_cast<double>(s_qv(e, k, gj, gi)) - qvb) : 0.0;
    const double mfac = 1.0 + phys::rv_rd_m1 * qvb;
    return thp_val * mfac + static_cast<double>(r_thb.eval_at_z(z_k)) * phys::rv_rd_m1 * dqv;
}

// S35-P2: L1-resident 1D flat-column (h1==h2==0) reference & Rayleigh LUT (< 4 KB; 0 sin()/eval_at_z() on flat cols!)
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
    const float dqv   = has_moist ? (qv_val - qvb) : 0.0f;
    return thp_val * (1.0f + rv_m1 * qvb) + thb * rv_m1 * dqv;
}

// B6-Gated-BE Stratification Partition (zero-floor static H_SLEVE + local 2x2 Backward Euler > ~23 K/km):
//   - Sub-critical excess (g_ex_use <= g_crit): 2nd-order off-centered Crank-Nicolson (100% untouched <= 23 K/km).
//   - Super-critical excess (g_ex_sup = max(0, dthp/dz - g_crit)): unconditionally A-stable local 2x2 BE split
//     in Steps 3.3 & 5b (strictly 0.0 on >99.5% of cells; stabilizes 45-100 K/km inversions with 0.0 ms/step!).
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

// Track 3 Exp B: Zero-speed-cost Saturated Moist-Adiabatic Buoyancy Predictor (Step 3.3b).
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

template <typename Getter>
ECHO_INLINE float ffsl_slope_1d_f32(int jf, int n, bool per, const Getter& get_val) {
    if (!per && (jf == 0 || jf == n - 1)) return 0.0f;
    const int im = (jf == 0) ? (n - 1) : (jf - 1);
    const int ip = (jf == n - 1) ? 0 : (jf + 1);
    return mc_slope_f32(get_val(im), get_val(jf), get_val(ip));
}

ECHO_INLINE float clamp_ffsl_cfl_f32(float c) {
    constexpr float cfl_max = 8.0f;
    return Kokkos::isfinite(c) ? Kokkos::fmax(-cfl_max, Kokkos::fmin(cfl_max, c)) : 0.0f;
}

// Track 3 CS08-PPM: Colella & Sekora (2008) / McCorquodale & Colella (2011) 4th-order
// extremum-preserving Piecewise Parabolic Method (C = 1.25) with exact positivity floor!
//   - Preserves smooth convective updraft peaks, cold-pool noses, and 2-3*dx squall lines
//     without 1st-order MC peak clipping, while staying 100% oscillation-free at shocks
//     and strictly positive-definite (q(xi) >= 0 everywhere on [0,1]) when is_nonneg == true.
//   - Exact constant-field preservation: q === C => q_bar === C to machine precision.
ECHO_INLINE double cs08_ppm_qbar_f64(double qm2, double qm1, double q0, double qp1, double qp2,
                                     double alpha, bool pos, bool is_nonneg) {
    if (is_nonneg && q0 <= 0.0) return 0.0;
    constexpr double C = 1.25;
    double qR = (7.0 / 12.0) * (q0 + qp1) - (1.0 / 12.0) * (qm1 + qp2);
    double qL = (7.0 / 12.0) * (qm1 + q0) - (1.0 / 12.0) * (qm2 + qp1);

    // CS08 Eq. 18-20: curvature-aware interface limiter (exact 1/6 factor!)
    if ((qR - q0) * (qp1 - qR) < 0.0) {
        const double d2f = 3.0 * (q0 - 2.0 * qR + qp1);
        const double d2L = qm1 - 2.0 * q0 + qp1;
        const double d2R = q0 - 2.0 * qp1 + qp2;
        double d2lim = 0.0;
        if ((d2f > 0.0 && d2L > 0.0 && d2R > 0.0) || (d2f < 0.0 && d2L < 0.0 && d2R < 0.0)) {
            const double sgn = (d2f > 0.0) ? 1.0 : -1.0;
            const double m1  = Kokkos::fabs(d2f);
            const double m2  = C * Kokkos::fabs(d2L);
            const double m3  = C * Kokkos::fabs(d2R);
            d2lim = sgn * Kokkos::fmin(m1, Kokkos::fmin(m2, m3));
        }
        qR = 0.5 * (q0 + qp1) - (1.0 / 6.0) * d2lim;
    }
    if ((qL - qm1) * (q0 - qL) < 0.0) {
        const double d2f = 3.0 * (qm1 - 2.0 * qL + q0);
        const double d2L = qm2 - 2.0 * qm1 + q0;
        const double d2R = qm1 - 2.0 * q0 + qp1;
        double d2lim = 0.0;
        if ((d2f > 0.0 && d2L > 0.0 && d2R > 0.0) || (d2f < 0.0 && d2L < 0.0 && d2R < 0.0)) {
            const double sgn = (d2f > 0.0) ? 1.0 : -1.0;
            const double m1  = Kokkos::fabs(d2f);
            const double m2  = C * Kokkos::fabs(d2L);
            const double m3  = C * Kokkos::fabs(d2R);
            d2lim = sgn * Kokkos::fmin(m1, Kokkos::fmin(m2, m3));
        }
        qL = 0.5 * (qm1 + q0) - (1.0 / 6.0) * d2lim;
    }

    // CS08 / MC11 Eq. 21-26: cell-interior extremum-preserving limiter
    const double dm = q0 - qL;
    const double dp = qR - q0;
    if (dm * dp <= 0.0 || (qp1 - q0) * (q0 - qm1) <= 0.0) {
        const double d2f = 6.0 * (qL - 2.0 * q0 + qR);
        const double d2c = qm1 - 2.0 * q0 + qp1;
        const double d2l = 3.0 * (qm1 - 2.0 * qL + q0);
        const double d2r = 3.0 * (q0 - 2.0 * qR + qp1);
        if ((d2c > 0.0 && d2l > 0.0 && d2r > 0.0 && d2f > 0.0) ||
            (d2c < 0.0 && d2l < 0.0 && d2r < 0.0 && d2f < 0.0)) {
            const double sgn   = (d2c > 0.0) ? 1.0 : -1.0;
            const double af    = Kokkos::fabs(d2f);
            const double ac    = C * Kokkos::fabs(d2c);
            const double al    = C * Kokkos::fabs(d2l);
            const double ar    = C * Kokkos::fabs(d2r);
            const double d2lim = sgn * Kokkos::fmin(Kokkos::fmin(af, ac), Kokkos::fmin(al, ar));
            const double rho   = (af > 1.0e-30) ? (d2lim / d2f) : 0.0;
            qL = q0 + rho * (qL - q0);
            qR = q0 + rho * (qR - q0);
        } else {
            qL = q0;
            qR = q0;
        }
    } else {
        const double adm = Kokkos::fabs(dm);
        const double adp = Kokkos::fabs(dp);
        if (adm >= 2.0 * adp || adp >= 2.0 * adm) {
            const double d2f = 6.0 * (qL - 2.0 * q0 + qR);
            const double d2c = qm1 - 2.0 * q0 + qp1;
            const double d2l = 3.0 * (qm1 - 2.0 * qL + q0);
            const double d2r = 3.0 * (q0 - 2.0 * qR + qp1);
            const bool smooth = (d2c > 0.0 && d2l > 0.0 && d2r > 0.0 && d2f > 0.0) ||
                                (d2c < 0.0 && d2l < 0.0 && d2r < 0.0 && d2f < 0.0);
            const double c_min = C * Kokkos::fmin(Kokkos::fabs(d2c), Kokkos::fmin(Kokkos::fabs(d2l), Kokkos::fabs(d2r)));
            if (!(smooth && Kokkos::fabs(d2f) <= c_min)) {
                if (adm >= 2.0 * adp) qL = q0 - 2.0 * dp;
                else                  qR = q0 + 2.0 * dm;
            }
        }
    }

    if (is_nonneg) {
        if (qL < 0.0) qL = 0.0;
        if (qR < 0.0) qR = 0.0;
        const double dq_p = qR - qL;
        const double q6_p = 6.0 * (q0 - 0.5 * (qL + qR));
        if (q6_p < 0.0 && Kokkos::fabs(dq_p) < -q6_p) {
            const double neg_q6 = -q6_p;
            const double sum_dq = dq_p + q6_p;
            const double ratio  = sum_dq / neg_q6;
            const double quad_t = sum_dq * ratio;
            if (4.0 * qL < quad_t) {
                const double q_min = qL - 0.25 * quad_t;
                if (q_min < 0.0) {
                    const double s = q0 / (q0 - q_min);
                    qL = q0 + s * (qL - q0);
                    qR = q0 + s * (qR - q0);
                }
            }
        }
    }

    const double dq = qR - qL;
    const double q6 = 6.0 * (q0 - 0.5 * (qL + qR));
    const double qb = pos ? (qR - 0.5 * alpha * (dq - q6 * (1.0 - (2.0 / 3.0) * alpha)))
                          : (qL + 0.5 * alpha * (dq + q6 * (1.0 - (2.0 / 3.0) * alpha)));
    return (is_nonneg && qb < 0.0) ? 0.0 : qb;
}

ECHO_INLINE float cs08_ppm_qbar_f32(float qm2, float qm1, float q0, float qp1, float qp2,
                                    float alpha, bool pos, bool is_nonneg) {
    if (is_nonneg && q0 <= 0.0f) return 0.0f;
    constexpr float C = 1.25f;
    float qR = (7.0f / 12.0f) * (q0 + qp1) - (1.0f / 12.0f) * (qm1 + qp2);
    float qL = (7.0f / 12.0f) * (qm1 + q0) - (1.0f / 12.0f) * (qm2 + qp1);

    if ((qR - q0) * (qp1 - qR) < 0.0f) {
        const float d2f = 3.0f * (q0 - 2.0f * qR + qp1);
        const float d2L = qm1 - 2.0f * q0 + qp1;
        const float d2R = q0 - 2.0f * qp1 + qp2;
        float d2lim = 0.0f;
        if ((d2f > 0.0f && d2L > 0.0f && d2R > 0.0f) || (d2f < 0.0f && d2L < 0.0f && d2R < 0.0f)) {
            const float sgn = (d2f > 0.0f) ? 1.0f : -1.0f;
            const float m1  = Kokkos::fabs(d2f);
            const float m2  = C * Kokkos::fabs(d2L);
            const float m3  = C * Kokkos::fabs(d2R);
            d2lim = sgn * Kokkos::fmin(m1, Kokkos::fmin(m2, m3));
        }
        qR = 0.5f * (q0 + qp1) - (1.0f / 6.0f) * d2lim;
    }
    if ((qL - qm1) * (q0 - qL) < 0.0f) {
        const float d2f = 3.0f * (qm1 - 2.0f * qL + q0);
        const float d2L = qm2 - 2.0f * qm1 + q0;
        const float d2R = qm1 - 2.0f * q0 + qp1;
        float d2lim = 0.0f;
        if ((d2f > 0.0f && d2L > 0.0f && d2R > 0.0f) || (d2f < 0.0f && d2L < 0.0f && d2R < 0.0f)) {
            const float sgn = (d2f > 0.0f) ? 1.0f : -1.0f;
            const float m1  = Kokkos::fabs(d2f);
            const float m2  = C * Kokkos::fabs(d2L);
            const float m3  = C * Kokkos::fabs(d2R);
            d2lim = sgn * Kokkos::fmin(m1, Kokkos::fmin(m2, m3));
        }
        qL = 0.5f * (qm1 + q0) - (1.0f / 6.0f) * d2lim;
    }

    const float dm = q0 - qL;
    const float dp = qR - q0;
    if (dm * dp <= 0.0f || (qp1 - q0) * (q0 - qm1) <= 0.0f) {
        const float d2f = 6.0f * (qL - 2.0f * q0 + qR);
        const float d2c = qm1 - 2.0f * q0 + qp1;
        const float d2l = 3.0f * (qm1 - 2.0f * qL + q0);
        const float d2r = 3.0f * (q0 - 2.0f * qR + qp1);
        if ((d2c > 0.0f && d2l > 0.0f && d2r > 0.0f && d2f > 0.0f) ||
            (d2c < 0.0f && d2l < 0.0f && d2r < 0.0f && d2f < 0.0f)) {
            const float sgn   = (d2c > 0.0f) ? 1.0f : -1.0f;
            const float af    = Kokkos::fabs(d2f);
            const float ac    = C * Kokkos::fabs(d2c);
            const float al    = C * Kokkos::fabs(d2l);
            const float ar    = C * Kokkos::fabs(d2r);
            const float d2lim = sgn * Kokkos::fmin(Kokkos::fmin(af, ac), Kokkos::fmin(al, ar));
            const float rho   = (af > 1.0e-30f) ? (d2lim / d2f) : 0.0f;
            qL = q0 + rho * (qL - q0);
            qR = q0 + rho * (qR - q0);
        } else {
            qL = q0;
            qR = q0;
        }
    } else {
        const float adm = Kokkos::fabs(dm);
        const float adp = Kokkos::fabs(dp);
        if (adm >= 2.0f * adp || adp >= 2.0f * adm) {
            const float d2f = 6.0f * (qL - 2.0f * q0 + qR);
            const float d2c = qm1 - 2.0f * q0 + qp1;
            const float d2l = 3.0f * (qm1 - 2.0f * qL + q0);
            const float d2r = 3.0f * (q0 - 2.0f * qR + qp1);
            const bool smooth = (d2c > 0.0f && d2l > 0.0f && d2r > 0.0f && d2f > 0.0f) ||
                                (d2c < 0.0f && d2l < 0.0f && d2r < 0.0f && d2f < 0.0f);
            const float c_min = C * Kokkos::fmin(Kokkos::fabs(d2c), Kokkos::fmin(Kokkos::fabs(d2l), Kokkos::fabs(d2r)));
            if (!(smooth && Kokkos::fabs(d2f) <= c_min)) {
                if (adm >= 2.0f * adp) qL = q0 - 2.0f * dp;
                else                   qR = q0 + 2.0f * dm;
            }
        }
    }

    if (is_nonneg) {
        if (qL < 0.0f) qL = 0.0f;
        if (qR < 0.0f) qR = 0.0f;
        const float dq_p = qR - qL;
        const float q6_p = 6.0f * (q0 - 0.5f * (qL + qR));
        if (q6_p < 0.0f && Kokkos::fabs(dq_p) < -q6_p) {
            // Divide before squaring so |sum_dq| > 1.84e19 (e.g., high nc/ni) never overflows FP32!
            const float neg_q6 = -q6_p;
            const float sum_dq = dq_p + q6_p;
            const float ratio  = sum_dq / neg_q6;
            const float quad_t = sum_dq * ratio;
            if (4.0f * qL < quad_t) {
                const float q_min = qL - 0.25f * quad_t;
                if (q_min < 0.0f) {
                    const float s = q0 / (q0 - q_min);
                    qL = q0 + s * (qL - q0);
                    qR = q0 + s * (qR - q0);
                }
            }
        }
    }

    const float dq = qR - qL;
    const float q6 = 6.0f * (q0 - 0.5f * (qL + qR));
    const float qb = pos ? (qR - 0.5f * alpha * (dq - q6 * (1.0f - (2.0f / 3.0f) * alpha)))
                         : (qL + 0.5f * alpha * (dq + q6 * (1.0f - (2.0f / 3.0f) * alpha)));
    return (is_nonneg && qb < 0.0f) ? 0.0f : qb;
}

template <typename Getter>
ECHO_INLINE double ffsl_cs08_qbar_1d_f64(int jf, int n, bool per, const Getter& get_q,
                                         double alpha, bool pos, bool is_nonneg) {
    const double q0 = get_q(jf);
    if (is_nonneg && q0 <= 0.0) return 0.0;
    if (!per) {
        if (jf <= 0 || jf >= n - 1) return q0;
        if (jf == 1 || jf == n - 2) {
            const double sq = mc_slope_3d(get_q(jf - 1), q0, get_q(jf + 1));
            const double qb = q0 + (pos ? 1.0 : -1.0) * 0.5 * (1.0 - alpha) * sq;
            return (is_nonneg && qb < 0.0) ? 0.0 : qb;
        }
        return cs08_ppm_qbar_f64(get_q(jf - 2), get_q(jf - 1), q0, get_q(jf + 1), get_q(jf + 2),
                                 alpha, pos, is_nonneg);
    }
    const int im2 = (jf >= 2) ? (jf - 2) : (jf - 2 + n);
    const int im1 = (jf >= 1) ? (jf - 1) : (n - 1);
    const int ip1 = (jf + 1 < n) ? (jf + 1) : 0;
    const int ip2 = (jf + 2 < n) ? (jf + 2) : (jf + 2 - n);
    return cs08_ppm_qbar_f64(get_q(im2), get_q(im1), q0, get_q(ip1), get_q(ip2),
                             alpha, pos, is_nonneg);
}

template <typename Getter>
ECHO_INLINE float ffsl_cs08_qbar_1d_f32(int jf, int n, bool per, const Getter& get_q,
                                        float alpha, bool pos, bool is_nonneg) {
    const float q0 = get_q(jf);
    if (is_nonneg && q0 <= 0.0f) return 0.0f;
    if (!per) {
        if (jf <= 0 || jf >= n - 1) return q0;
        if (jf == 1 || jf == n - 2) {
            const float sq = mc_slope_f32(get_q(jf - 1), q0, get_q(jf + 1));
            const float qb = q0 + (pos ? 1.0f : -1.0f) * 0.5f * (1.0f - alpha) * sq;
            return (is_nonneg && qb < 0.0f) ? 0.0f : qb;
        }
        return cs08_ppm_qbar_f32(get_q(jf - 2), get_q(jf - 1), q0, get_q(jf + 1), get_q(jf + 2),
                                 alpha, pos, is_nonneg);
    }
    const int im2 = (jf >= 2) ? (jf - 2) : (jf - 2 + n);
    const int im1 = (jf >= 1) ? (jf - 1) : (n - 1);
    const int ip1 = (jf + 1 < n) ? (jf + 1) : 0;
    const int ip2 = (jf + 2 < n) ? (jf + 2) : (jf + 2 - n);
    return cs08_ppm_qbar_f32(get_q(im2), get_q(im1), q0, get_q(ip1), get_q(ip2),
                             alpha, pos, is_nonneg);
}

template <typename Getter>
ECHO_INLINE double ffsl_cs08_z_qbar_f64(int j, int nz, const Getter& get_q,
                                        double alpha, bool pos, bool is_nonneg) {
    const double q0 = get_q(j);
    if (is_nonneg && q0 <= 0.0) return 0.0;
    if (j <= 0 || j >= nz - 1) return q0;
    if (j == 1 || j == nz - 2) {
        const double sq = mc_slope_3d(get_q(j - 1), q0, get_q(j + 1));
        const double qb = q0 + (pos ? 1.0 : -1.0) * 0.5 * (1.0 - alpha) * sq;
        return (is_nonneg && qb < 0.0) ? 0.0 : qb;
    }
    return cs08_ppm_qbar_f64(get_q(j - 2), get_q(j - 1), q0, get_q(j + 1), get_q(j + 2),
                             alpha, pos, is_nonneg);
}

template <typename Getter>
ECHO_INLINE float ffsl_cs08_z_qbar_f32(int j, int nz, const Getter& get_q,
                                       float alpha, bool pos, bool is_nonneg) {
    const float q0 = get_q(j);
    if (is_nonneg && q0 <= 0.0f) return 0.0f;
    if (j <= 0 || j >= nz - 1) return q0;
    if (j == 1 || j == nz - 2) {
        const float sq = mc_slope_f32(get_q(j - 1), q0, get_q(j + 1));
        const float qb = q0 + (pos ? 1.0f : -1.0f) * 0.5f * (1.0f - alpha) * sq;
        return (is_nonneg && qb < 0.0f) ? 0.0f : qb;
    }
    return cs08_ppm_qbar_f32(get_q(j - 2), get_q(j - 1), q0, get_q(j + 1), get_q(j + 2),
                             alpha, pos, is_nonneg);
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
    policy.set_scratch_size(0, Kokkos::PerTeam(scratch_bytes + 512u));
    return policy;
}

// =============================================================================
// Guarded Single-Pass SRAM Monotonic 6th-Order Filter Helpers (1x0.10 scalar / 1x0.06 UV)
//   - Doubles 4*dx convective core retention (tau: 40 -> 80 min) while keeping 2*dx damping tight (9.5 min)
//   - 3-cell halo (38x22) cuts SMEM ~2.5x, eliminates 1 team_barrier + Pass-1 ALU, 100% bit-exact Periodic & Open!
// =============================================================================
template <typename SrcView, typename DstView>
void diff6_cell_1pass_sram_dev(const char* label, const SrcView& src, const DstView& dst,
                               int ny, int nx, int k_lo, int k_hi,
                               bool per_x, bool per_y, Real fac) {
    using DstT = typename DstView::non_const_value_type;
    constexpr int TY = 32;
    constexpr int TX = 16;
    constexpr int SY = TY + 6;  // 38 (3-cell halo for 1 pass)
    constexpr int SX = TX + 6;  // 22
    const int nty = (ny + TY - 1) / TY;
    const int ntx = (nx + TX - 1) / TX;
    const int n_k = k_hi - k_lo;
    if (n_k <= 0 || ny <= 0 || nx <= 0) return;
    const size_t shmem = FfslScratchF2D::shmem_size(SY, SX);
    Kokkos::parallel_for(
        label,
        make_gale_trans_team_policy(n_k * nty * ntx, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            const int rank = team.league_rank();
            const int tx   = rank % ntx;
            const int rem  = rank / ntx;
            const int ty   = rem % nty;
            const int k    = k_lo + rem / nty;
            const int j0   = ty * TY;
            const int i0   = tx * TX;
            const int jcnt = Kokkos::min(int(TY), ny - j0);
            const int icnt = Kokkos::min(int(TX), nx - i0);

            FfslScratchF2D s_src(team.team_scratch(0), SY, SX);

            // Phase 1: Coalesced j-stride-1 load of 38x22 haloed tile
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, SY * SX), [&](int idx) {
                const int sy = idx % SY;
                const int sx = idx / SY;
                const int jg = wrap_or_clamp_3d(j0 + sy - 3, ny, per_y);
                const int ig = wrap_or_clamp_3d(i0 + sx - 3, nx, per_x);
                s_src(sy, sx) = static_cast<float>(src(jg, ig, k));
            });
            team.team_barrier();

            // Phase 2: Single monotonic pass over 32x16 interior tile -> coalesced j-stride-1 write
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TY * TX), [&](int idx) {
                const int lj = idx & 31;
                const int li = idx >> 5;
                if (lj >= jcnt || li >= icnt) return;
                const int sy = lj + 3;
                const int sx = li + 3;
                const Real c0 = static_cast<Real>(s_src(sy, sx));
                const Real inc = echo::turbulence::diff_6th_monotonic(
                    static_cast<Real>(s_src(sy, sx - 3)), static_cast<Real>(s_src(sy, sx - 2)),
                    static_cast<Real>(s_src(sy, sx - 1)), c0,
                    static_cast<Real>(s_src(sy, sx + 1)), static_cast<Real>(s_src(sy, sx + 2)),
                    static_cast<Real>(s_src(sy, sx + 3)),
                    static_cast<Real>(s_src(sy - 3, sx)), static_cast<Real>(s_src(sy - 2, sx)),
                    static_cast<Real>(s_src(sy - 1, sx)),
                    static_cast<Real>(s_src(sy + 1, sx)), static_cast<Real>(s_src(sy + 2, sx)),
                    static_cast<Real>(s_src(sy + 3, sx)), fac);
                dst(j0 + lj, i0 + li, k) = static_cast<DstT>(c0 + inc);
            });
        });
}

template <typename SrcView>
void diff6_u_1pass_sram_dev(const char* label, const SrcView& src, const GaleView3D<Real>& u_dst,
                            int ny, int nx, int nz,
                            bool per_x, bool per_y, Real fac_uv) {
    constexpr int TY = 32;
    constexpr int TX = 16;
    constexpr int SY = TY + 6;
    constexpr int SX = TX + 6;
    const int nty = (ny + TY - 1) / TY;
    const int ntx = (nx + TX - 1) / TX;
    const int n_faces_x = per_x ? nx : (nx + 1);
    const size_t shmem = FfslScratchF2D::shmem_size(SY, SX);
    Kokkos::parallel_for(
        label,
        make_gale_trans_team_policy(nz * nty * ntx, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            const int rank = team.league_rank();
            const int tx   = rank % ntx;
            const int rem  = rank / ntx;
            const int ty   = rem % nty;
            const int k    = rem / nty;
            const int j0   = ty * TY;
            const int i0   = tx * TX;
            const int jcnt = Kokkos::min(int(TY), ny - j0);
            const int icnt = Kokkos::min(int(TX), nx - i0);

            FfslScratchF2D s_src(team.team_scratch(0), SY, SX);

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, SY * SX), [&](int idx) {
                const int sy = idx % SY;
                const int sx = idx / SY;
                const int jj = wrap_or_clamp_3d(j0 + sy - 3, ny, per_y);
                const int ii = wrap_or_clamp_3d(i0 + sx - 3, n_faces_x, per_x);
                const float val = (ii < nx) ? static_cast<float>(src(jj, ii, k))
                                            : (per_x ? static_cast<float>(src(jj, 0, k))
                                                     : static_cast<float>(u_dst(jj, nx, k)));
                s_src(sy, sx) = val;
            });
            team.team_barrier();

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TY * TX), [&](int idx) {
                const int lj = idx & 31;
                const int li = idx >> 5;
                if (lj >= jcnt || li >= icnt) return;
                const int j = j0 + lj;
                const int i = i0 + li;
                const int sy = lj + 3;
                const int sx = li + 3;
                const Real c0 = static_cast<Real>(s_src(sy, sx));
                if (!per_x && i == 0) {
                    u_dst(j, 0, k) = c0;
                    return;
                }
                const Real inc = echo::turbulence::diff_6th_monotonic(
                    static_cast<Real>(s_src(sy, sx - 3)), static_cast<Real>(s_src(sy, sx - 2)),
                    static_cast<Real>(s_src(sy, sx - 1)), c0,
                    static_cast<Real>(s_src(sy, sx + 1)), static_cast<Real>(s_src(sy, sx + 2)),
                    static_cast<Real>(s_src(sy, sx + 3)),
                    static_cast<Real>(s_src(sy - 3, sx)), static_cast<Real>(s_src(sy - 2, sx)),
                    static_cast<Real>(s_src(sy - 1, sx)),
                    static_cast<Real>(s_src(sy + 1, sx)), static_cast<Real>(s_src(sy + 2, sx)),
                    static_cast<Real>(s_src(sy + 3, sx)), fac_uv);
                const Real val = static_cast<Real>(c0 + inc);
                u_dst(j, i, k) = val;
                if (per_x && i == 0) u_dst(j, nx, k) = val;
            });
        });
}

template <typename SrcView>
void diff6_v_1pass_sram_dev(const char* label, const SrcView& src, const GaleView3D<Real>& v_dst,
                            int ny, int nx, int nz,
                            bool per_x, bool per_y, Real fac_uv) {
    constexpr int TY = 32;
    constexpr int TX = 16;
    constexpr int SY = TY + 6;
    constexpr int SX = TX + 6;
    const int nty = (ny + TY - 1) / TY;
    const int ntx = (nx + TX - 1) / TX;
    const int n_faces_y = per_y ? ny : (ny + 1);
    const size_t shmem = FfslScratchF2D::shmem_size(SY, SX);
    Kokkos::parallel_for(
        label,
        make_gale_trans_team_policy(nz * nty * ntx, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            const int rank = team.league_rank();
            const int tx   = rank % ntx;
            const int rem  = rank / ntx;
            const int ty   = rem % nty;
            const int k    = rem / nty;
            const int j0   = ty * TY;
            const int i0   = tx * TX;
            const int jcnt = Kokkos::min(int(TY), ny - j0);
            const int icnt = Kokkos::min(int(TX), nx - i0);

            FfslScratchF2D s_src(team.team_scratch(0), SY, SX);

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, SY * SX), [&](int idx) {
                const int sy = idx % SY;
                const int sx = idx / SY;
                const int jj = wrap_or_clamp_3d(j0 + sy - 3, n_faces_y, per_y);
                const int ii = wrap_or_clamp_3d(i0 + sx - 3, nx, per_x);
                const float val = (jj < ny) ? static_cast<float>(src(jj, ii, k))
                                            : (per_y ? static_cast<float>(src(0, ii, k))
                                                     : static_cast<float>(v_dst(ny, ii, k)));
                s_src(sy, sx) = val;
            });
            team.team_barrier();

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TY * TX), [&](int idx) {
                const int lj = idx & 31;
                const int li = idx >> 5;
                if (lj >= jcnt || li >= icnt) return;
                const int j = j0 + lj;
                const int i = i0 + li;
                const int sy = lj + 3;
                const int sx = li + 3;
                const Real c0 = static_cast<Real>(s_src(sy, sx));
                if (!per_y && j == 0) {
                    v_dst(0, i, k) = c0;
                    return;
                }
                const Real inc = echo::turbulence::diff_6th_monotonic(
                    static_cast<Real>(s_src(sy, sx - 3)), static_cast<Real>(s_src(sy, sx - 2)),
                    static_cast<Real>(s_src(sy, sx - 1)), c0,
                    static_cast<Real>(s_src(sy, sx + 1)), static_cast<Real>(s_src(sy, sx + 2)),
                    static_cast<Real>(s_src(sy, sx + 3)),
                    static_cast<Real>(s_src(sy - 3, sx)), static_cast<Real>(s_src(sy - 2, sx)),
                    static_cast<Real>(s_src(sy - 1, sx)),
                    static_cast<Real>(s_src(sy + 1, sx)), static_cast<Real>(s_src(sy + 2, sx)),
                    static_cast<Real>(s_src(sy + 3, sx)), fac_uv);
                const Real val = static_cast<Real>(c0 + inc);
                v_dst(j, i, k) = val;
                if (per_y && j == 0) v_dst(ny, i, k) = val;
            });
        });
}

// SRAM-fused single-pass exact dry-mass-weighted conservative monotonic Filter6 on qv -> State::qv
// (32x32 tile gives 100% coalesced GaleLayout reads AND 100% coalesced LayoutRight writes into State::qv!)
template <typename SrcView, typename MassView>
void diff6_qv_mw_1pass_sram_dev(const char* label, const SrcView& src, const View4D<Real>& s_qv,
                                const MassView& mass_cell,
                                int e, int ny, int nx, int nz, int ng,
                                bool per_x, bool per_y, Real fac) {
    constexpr int T  = 32;
    constexpr int S  = T + 6;   // 38 (3-cell halo for 1 pass)
    constexpr int M  = T + 2;   // 34 (1-cell halo around 32x32 interior for mf_e/w/n/s)
    const int nty = (ny + T - 1) / T;
    const int ntx = (nx + T - 1) / T;
    const Real fac_64 = fac * Real(1.0 / 64.0);
    const size_t shmem = FfslScratchF2D::shmem_size(S, S) +
                         FfslScratchF2D::shmem_size(M, M) +
                         FfslScratchF2D::shmem_size(T, T + 1);
    Kokkos::parallel_for(
        label,
        make_gale_trans_team_policy(nz * nty * ntx, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            const int rank = team.league_rank();
            const int tx   = rank % ntx;
            const int rem  = rank / ntx;
            const int ty   = rem % nty;
            const int k    = rem / nty;
            const int j0   = ty * T;
            const int i0   = tx * T;
            const int jcnt = Kokkos::min(int(T), ny - j0);
            const int icnt = Kokkos::min(int(T), nx - i0);

            FfslScratchF2D s_src(team.team_scratch(0), S, S);
            FfslScratchF2D s_mc (team.team_scratch(0), M, M);
            FfslScratchF2D s_out(team.team_scratch(0), T, T + 1);

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, S * S), [&](int idx) {
                const int sy = idx % S;
                const int sx = idx / S;
                const int jg = wrap_or_clamp_3d(j0 + sy - 3, ny, per_y);
                const int ig = wrap_or_clamp_3d(i0 + sx - 3, nx, per_x);
                s_src(sy, sx) = static_cast<float>(src(jg, ig, k));
            });
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, M * M), [&](int idx) {
                const int my = idx % M;
                const int mx = idx / M;
                const int jg = wrap_or_clamp_3d(j0 + my - 1, ny, per_y);
                const int ig = wrap_or_clamp_3d(i0 + mx - 1, nx, per_x);
                s_mc(my, mx) = static_cast<float>(mass_cell(jg, ig, k));
            });
            team.team_barrier();

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                const int lj = idx & 31;
                const int li = idx >> 5;
                if (lj >= jcnt || li >= icnt) return;
                const int sy = lj + 3;
                const int sx = li + 3;
                const int my = lj + 1;
                const int mx = li + 1;
                const Real c0   = static_cast<Real>(s_src(sy, sx));
                const Real mc   = static_cast<Real>(s_mc(my, mx));
                const Real qxm2 = static_cast<Real>(s_src(sy, sx - 2));
                const Real qxm1 = static_cast<Real>(s_src(sy, sx - 1));
                const Real qxp1 = static_cast<Real>(s_src(sy, sx + 1));
                const Real qxp2 = static_cast<Real>(s_src(sy, sx + 2));
                const Real fp_x = echo::turbulence::diff_6th_monotonic_flux(
                    qxm2, qxm1, c0, qxp1, qxp2, static_cast<Real>(s_src(sy, sx + 3)));
                const Real fm_x = echo::turbulence::diff_6th_monotonic_flux(
                    static_cast<Real>(s_src(sy, sx - 3)), qxm2, qxm1, c0, qxp1, qxp2);
                const Real mf_e = Kokkos::min(mc, static_cast<Real>(s_mc(my, mx + 1)));
                const Real mf_w = Kokkos::min(static_cast<Real>(s_mc(my, mx - 1)), mc);

                const Real qym2 = static_cast<Real>(s_src(sy - 2, sx));
                const Real qym1 = static_cast<Real>(s_src(sy - 1, sx));
                const Real qyp1 = static_cast<Real>(s_src(sy + 1, sx));
                const Real qyp2 = static_cast<Real>(s_src(sy + 2, sx));
                const Real fp_y = echo::turbulence::diff_6th_monotonic_flux(
                    qym2, qym1, c0, qyp1, qyp2, static_cast<Real>(s_src(sy + 3, sx)));
                const Real fm_y = echo::turbulence::diff_6th_monotonic_flux(
                    static_cast<Real>(s_src(sy - 3, sx)), qym2, qym1, c0, qyp1, qyp2);
                const Real mf_n = Kokkos::min(mc, static_cast<Real>(s_mc(my + 1, mx)));
                const Real mf_s = Kokkos::min(static_cast<Real>(s_mc(my - 1, mx)), mc);

                const Real inc = (fac_64 / mc) * ((mf_e * fp_x - mf_w * fm_x) + (mf_n * fp_y - mf_s * fm_y));
                s_out(lj, li) = static_cast<float>(Kokkos::max(Real(0.0), c0 + inc));
            });
            team.team_barrier();

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                const int lj = idx >> 5;
                const int li = idx & 31;
                if (lj < jcnt && li < icnt) {
                    s_qv(e, k, ng + j0 + lj, ng + i0 + li) = static_cast<Real>(s_out(lj, li));
                }
            });
        });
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
        if (!Kokkos::isfinite(dv_raw)) {
            dv_raw = 0.0;
            monotone = false;
        }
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
            const double am = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
            double dq = dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q, am, true, is_nonneg);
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
            const double am = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
            double dq = dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q, am, false, is_nonneg);
            if (is_nonneg && dq < 0.0) dq = 0.0;
            fq -= dq;
        }
        f_rho = fm;
        f_q   = fq;
    }
}

// Unified periodic/open 1D FFSL face flux for 2 non-negative tracers sharing dry mass flux (FP32!)
// FFSL-3: Branchless |cfl| < 1.0 fast-path avoids floor() & integer loop on 99%+ of cells!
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
    const float acfl = (cfl > 0.0f) ? cfl : -cfl;
    if (acfl < 1.0f) {
        const bool  pos = (cfl > 0.0f);
        const float sgn = pos ? 1.0f : -1.0f;
        const int   jf  = ffsl_idx(pos ? (face - 1) : face, n, per);
        const float mj  = get_m(jf);
        const float sm  = ffsl_slope_1d_f32(jf, n, per, get_m);
        const float h1a = 0.5f * (1.0f - acfl);
        const float mf  = Kokkos::max(0.0f, mj + sgn * h1a * sm);
        const float dm  = acfl * mf;
        f_rho           = sgn * dm;
        const float am  = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : acfl;
        float fq1 = 0.0f, fq2 = 0.0f;
        if (active1) {
            const float dq1 = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, am, pos, true);
            if (dq1 > 0.0f) fq1 = sgn * dq1;
        }
        if (active2) {
            const float dq2 = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q2, am, pos, true);
            if (dq2 > 0.0f) fq2 = sgn * dq2;
        }
        f_q1 = fq1;
        f_q2 = fq2;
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
            const float am = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : alpha;
            if (active1) {
                const float dq1 = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, am, true, true);
                if (dq1 > 0.0f) fq1 += dq1;
            }
            if (active2) {
                const float dq2 = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q2, am, true, true);
                if (dq2 > 0.0f) fq2 += dq2;
            }
        }
        f_rho = fm;
        f_q1  = fq1;
        f_q2  = fq2;
    } else {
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
            const float am = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : alpha;
            if (active1) {
                const float dq1 = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, am, false, true);
                if (dq1 > 0.0f) fq1 -= dq1;
            }
            if (active2) {
                const float dq2 = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q2, am, false, true);
                if (dq2 > 0.0f) fq2 -= dq2;
            }
        }
        f_rho = fm;
        f_q1  = fq1;
        f_q2  = fq2;
    }
}

// FFSL-1: Unified periodic/open 1D FFSL face flux for 4 non-negative FP32 hydrometeors
// sharing ONE dry-mass flux evaluation & branchless |cfl| < 1.0 fast-path!
template <typename MassGetter, typename Q0Getter, typename Q1Getter, typename Q2Getter, typename Q3Getter>
ECHO_INLINE void ffsl_face_flux_4s_f32(int face, float cfl, int n, bool per,
                                       bool a0, bool a1, bool a2, bool a3,
                                       const MassGetter& get_m,
                                       const Q0Getter& get_q0, const Q1Getter& get_q1,
                                       const Q2Getter& get_q2, const Q3Getter& get_q3,
                                       float& f_rho,
                                       float& f_q0, float& f_q1, float& f_q2, float& f_q3) {
    if (cfl == 0.0f) {
        f_rho = f_q0 = f_q1 = f_q2 = f_q3 = 0.0f;
        return;
    }
    const float acfl = (cfl > 0.0f) ? cfl : -cfl;
    if (acfl < 1.0f) {
        const bool  pos = (cfl > 0.0f);
        const float sgn = pos ? 1.0f : -1.0f;
        const int   jf  = ffsl_idx(pos ? (face - 1) : face, n, per);
        const float mj  = get_m(jf);
        const float sm  = ffsl_slope_1d_f32(jf, n, per, get_m);
        const float h1a = 0.5f * (1.0f - acfl);
        const float mf  = Kokkos::max(0.0f, mj + sgn * h1a * sm);
        const float dm  = acfl * mf;
        f_rho           = sgn * dm;
        const float am  = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : acfl;
        f_q0 = f_q1 = f_q2 = f_q3 = 0.0f;
        if (a0) {
            const float dq = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q0, am, pos, true);
            if (dq > 0.0f) f_q0 = sgn * dq;
        }
        if (a1) {
            const float dq = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, am, pos, true);
            if (dq > 0.0f) f_q1 = sgn * dq;
        }
        if (a2) {
            const float dq = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q2, am, pos, true);
            if (dq > 0.0f) f_q2 = sgn * dq;
        }
        if (a3) {
            const float dq = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q3, am, pos, true);
            if (dq > 0.0f) f_q3 = sgn * dq;
        }
        return;
    }
    const bool  pos   = (cfl > 0.0f);
    const float sgn   = pos ? 1.0f : -1.0f;
    const int   k_int = static_cast<int>(Kokkos::floor(acfl));
    const float alpha = acfl - static_cast<float>(k_int);
    float fm = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
    for (int m = 0; m < k_int; ++m) {
        const int   j  = ffsl_idx(pos ? (face - 1 - m) : (face + m), n, per);
        const float dm = get_m(j);
        fm += dm;
        if (a0) fq0 += dm * get_q0(j);
        if (a1) fq1 += dm * get_q1(j);
        if (a2) fq2 += dm * get_q2(j);
        if (a3) fq3 += dm * get_q3(j);
    }
    if (alpha > 0.0f) {
        const int   jf  = ffsl_idx(pos ? (face - 1 - k_int) : (face + k_int), n, per);
        const float mj  = get_m(jf);
        const float sm  = ffsl_slope_1d_f32(jf, n, per, get_m);
        const float h1a = 0.5f * (1.0f - alpha);
        const float mf  = Kokkos::max(0.0f, mj + sgn * h1a * sm);
        const float dm  = alpha * mf;
        fm += dm;
        const float am  = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : alpha;
        if (a0) {
            const float dq = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q0, am, pos, true);
            if (dq > 0.0f) fq0 += dq;
        }
        if (a1) {
            const float dq = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, am, pos, true);
            if (dq > 0.0f) fq1 += dq;
        }
        if (a2) {
            const float dq = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q2, am, pos, true);
            if (dq > 0.0f) fq2 += dq;
        }
        if (a3) {
            const float dq = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q3, am, pos, true);
            if (dq > 0.0f) fq3 += dq;
        }
    }
    f_rho = sgn * fm;
    f_q0  = sgn * fq0;
    f_q1  = sgn * fq1;
    f_q2  = sgn * fq2;
    f_q3  = sgn * fq3;
}

// FFSL-3: Mixed-precision Step 2A signed flux: exact FP64 (rho, phi) + FP32 thp with |cfl| < 1 fast-path!
template <typename MassGetter, typename Q1GetterF32, typename Q2Getter>
ECHO_INLINE void ffsl_face_flux_2s_signed_rho64_q1f32_q2f64(int face, double cfl, int n, bool per,
                                                            const MassGetter& get_m,
                                                            const Q1GetterF32& get_q1, const Q2Getter& get_q2,
                                                            double& f_rho, float& f_q1, double& f_q2) {
    if (cfl == 0.0) {
        f_rho = 0.0;
        f_q1  = 0.0f;
        f_q2  = 0.0;
        return;
    }
    const double acfl = (cfl > 0.0) ? cfl : -cfl;
    if (acfl < 1.0) {
        const bool   pos  = (cfl > 0.0);
        const double sgn  = pos ? 1.0 : -1.0;
        const float  sgnf = pos ? 1.0f : -1.0f;
        const int    jf   = ffsl_idx(pos ? (face - 1) : face, n, per);
        const double mj   = get_m(jf);
        const double sm   = ffsl_slope_1d(jf, n, per, get_m);
        const double h1a  = 0.5 * (1.0 - acfl);
        const double mf   = Kokkos::max(0.0, mj + sgn * h1a * sm);
        const double dm   = acfl * mf;
        f_rho             = sgn * dm;
        const double am   = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : acfl;
        f_q1 = sgnf * static_cast<float>(dm) * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, static_cast<float>(am), pos, false);
        f_q2 = sgn * dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q2, am, pos, false);
        return;
    }
    const bool   pos   = (cfl > 0.0);
    const double sgn   = pos ? 1.0 : -1.0;
    const int    k_int = static_cast<int>(Kokkos::floor(acfl));
    const double alpha = acfl - static_cast<double>(k_int);
    double fm = 0.0, fq2 = 0.0;
    float  fq1 = 0.0f;
    for (int m = 0; m < k_int; ++m) {
        const int    j  = ffsl_idx(pos ? (face - 1 - m) : (face + m), n, per);
        const double dm = get_m(j);
        fm  += dm;
        fq1 += static_cast<float>(dm) * get_q1(j);
        fq2 += dm * get_q2(j);
    }
    if (alpha > 0.0) {
        const int    jf  = ffsl_idx(pos ? (face - 1 - k_int) : (face + k_int), n, per);
        const double mj  = get_m(jf);
        const double sm  = ffsl_slope_1d(jf, n, per, get_m);
        const double h1a = 0.5 * (1.0 - alpha);
        const double mf  = Kokkos::max(0.0, mj + sgn * h1a * sm);
        const double dm  = alpha * mf;
        fm += dm;
        const double am  = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
        fq1 += static_cast<float>(dm) * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, static_cast<float>(am), pos, false);
        fq2 += dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q2, am, pos, false);
    }
    f_rho = sgn * fm;
    f_q1  = (pos ? 1.0f : -1.0f) * fq1;
    f_q2  = sgn * fq2;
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
            const double am  = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
            fq1 += dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q1, am, true, false);
            fq2 += dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q2, am, true, false);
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
            const double am  = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
            fq1 -= dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q1, am, false, false);
            fq2 -= dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q2, am, false, false);
        }
        f_rho = fm; f_q1 = fq1; f_q2 = fq2;
    }
}

// Pure FP32 1D FFSL face flux for 1 scalar (Step 2B/2C/2D u*/v*/w* & single tracers:
// FFSL-3: Branchless |cfl| < 1.0 fast-path + 2x GPU ALU throughput & 0.5x Y-SRAM!)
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
    const float acfl = (cfl > 0.0f) ? cfl : -cfl;
    if (acfl < 1.0f) {
        const bool  pos = (cfl > 0.0f);
        const float sgn = pos ? 1.0f : -1.0f;
        const int   jf  = ffsl_idx(pos ? (face - 1) : face, n, per);
        const float mj  = get_m(jf);
        const float sm  = ffsl_slope_1d_f32(jf, n, per, get_m);
        const float h1a = 0.5f * (1.0f - acfl);
        const float mf  = Kokkos::max(0.0f, mj + sgn * h1a * sm);
        const float dm  = acfl * mf;
        f_rho           = sgn * dm;
        const float am  = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : acfl;
        float dq = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q, am, pos, is_nonneg);
        if (is_nonneg && dq < 0.0f) dq = 0.0f;
        f_q = sgn * dq;
        return;
    }
    const bool  pos   = (cfl > 0.0f);
    const float sgn   = pos ? 1.0f : -1.0f;
    const int   k_int = static_cast<int>(Kokkos::floor(acfl));
    const float alpha = acfl - static_cast<float>(k_int);
    float fm = 0.0f, fq = 0.0f;
    for (int m = 0; m < k_int; ++m) {
        const int   j  = ffsl_idx(pos ? (face - 1 - m) : (face + m), n, per);
        const float dm = get_m(j);
        fm += dm;
        fq += dm * get_q(j);
    }
    if (alpha > 0.0f) {
        const int   jf  = ffsl_idx(pos ? (face - 1 - k_int) : (face + k_int), n, per);
        const float mj  = get_m(jf);
        const float sm  = ffsl_slope_1d_f32(jf, n, per, get_m);
        const float h1a = 0.5f * (1.0f - alpha);
        const float mf  = Kokkos::max(0.0f, mj + sgn * h1a * sm);
        const float dm  = alpha * mf;
        fm += dm;
        const float am  = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : alpha;
        float dq = dm * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q, am, pos, is_nonneg);
        if (is_nonneg && dq < 0.0f) dq = 0.0f;
        fq += dq;
    }
    f_rho = sgn * fm;
    f_q   = sgn * fq;
}

// FFSL-3: Mixed-precision Step 6 flux: exact FP64 dry-mass (<1e-15 conservation!) + 2 FP32 nonneg tracers (tke, qv)!
template <typename MassGetter, typename Q1GetterF32, typename Q2GetterF32>
ECHO_INLINE void ffsl_face_flux_rho64_2s32_nonneg(int face, double cfl, int n, bool per,
                                                  const MassGetter& get_m,
                                                  const Q1GetterF32& get_q1, const Q2GetterF32& get_q2,
                                                  double& f_rho, float& f_q1, float& f_q2) {
    if (cfl == 0.0) {
        f_rho = 0.0;
        f_q1  = 0.0f;
        f_q2  = 0.0f;
        return;
    }
    const double acfl = (cfl > 0.0) ? cfl : -cfl;
    if (acfl < 1.0) {
        const bool   pos  = (cfl > 0.0);
        const double sgn  = pos ? 1.0 : -1.0;
        const float  sgnf = pos ? 1.0f : -1.0f;
        const int    jf   = ffsl_idx(pos ? (face - 1) : face, n, per);
        const double mj   = get_m(jf);
        const double sm   = ffsl_slope_1d(jf, n, per, get_m);
        const double h1a  = 0.5 * (1.0 - acfl);
        const double mf   = Kokkos::max(0.0, mj + sgn * h1a * sm);
        const double dm   = acfl * mf;
        f_rho             = sgn * dm;
        const float  dm_f = static_cast<float>(dm);
        const float  af   = (mj > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, dm / mj)) : static_cast<float>(acfl);
        float fq1 = 0.0f, fq2 = 0.0f;
        {
            const float dq1 = dm_f * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, af, pos, true);
            if (dq1 > 0.0f) fq1 = sgnf * dq1;
        }
        {
            const float dq2 = dm_f * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q2, af, pos, true);
            if (dq2 > 0.0f) fq2 = sgnf * dq2;
        }
        f_q1 = fq1;
        f_q2 = fq2;
        return;
    }
    const bool   pos   = (cfl > 0.0);
    const double sgn   = pos ? 1.0 : -1.0;
    const float  sgnf  = pos ? 1.0f : -1.0f;
    const int    k_int = static_cast<int>(Kokkos::floor(acfl));
    const double alpha = acfl - static_cast<double>(k_int);
    double fm = 0.0;
    float  fq1 = 0.0f, fq2 = 0.0f;
    for (int m = 0; m < k_int; ++m) {
        const int    j    = ffsl_idx(pos ? (face - 1 - m) : (face + m), n, per);
        const double dm   = get_m(j);
        const float  dm_f = static_cast<float>(dm);
        fm  += dm;
        fq1 += dm_f * get_q1(j);
        fq2 += dm_f * get_q2(j);
    }
    if (alpha > 0.0) {
        const int    jf   = ffsl_idx(pos ? (face - 1 - k_int) : (face + k_int), n, per);
        const double mj   = get_m(jf);
        const double sm   = ffsl_slope_1d(jf, n, per, get_m);
        const double h1a  = 0.5 * (1.0 - alpha);
        const double mf   = Kokkos::max(0.0, mj + sgn * h1a * sm);
        const double dm   = alpha * mf;
        fm += dm;
        const float  dm_f = static_cast<float>(dm);
        const float  af   = (mj > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, dm / mj)) : static_cast<float>(alpha);
        const float dq1 = dm_f * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q1, af, pos, true);
        if (dq1 > 0.0f) fq1 += dq1;
        const float dq2 = dm_f * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q2, af, pos, true);
        if (dq2 > 0.0f) fq2 += dq2;
    }
    f_rho = sgn * fm;
    f_q1  = sgnf * fq1;
    f_q2  = sgnf * fq2;
}

// FFSL-3: Mixed-precision Step 6 flux: exact FP64 dry-mass + 1 FP32 nonneg tracer (qv OR tke)!
template <typename MassGetter, typename QGetterF32>
ECHO_INLINE void ffsl_face_flux_rho64_1s32_nonneg(int face, double cfl, int n, bool per,
                                                  const MassGetter& get_m, const QGetterF32& get_q,
                                                  double& f_rho, float& f_q) {
    if (cfl == 0.0) {
        f_rho = 0.0;
        f_q   = 0.0f;
        return;
    }
    const double acfl = (cfl > 0.0) ? cfl : -cfl;
    if (acfl < 1.0) {
        const bool   pos  = (cfl > 0.0);
        const double sgn  = pos ? 1.0 : -1.0;
        const float  sgnf = pos ? 1.0f : -1.0f;
        const int    jf   = ffsl_idx(pos ? (face - 1) : face, n, per);
        const double mj   = get_m(jf);
        const double sm   = ffsl_slope_1d(jf, n, per, get_m);
        const double h1a  = 0.5 * (1.0 - acfl);
        const double mf   = Kokkos::max(0.0, mj + sgn * h1a * sm);
        const double dm   = acfl * mf;
        f_rho             = sgn * dm;
        const float  dm_f = static_cast<float>(dm);
        const float  af   = (mj > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, dm / mj)) : static_cast<float>(acfl);
        const float  dq   = dm_f * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q, af, pos, true);
        f_q = (dq > 0.0f) ? (sgnf * dq) : 0.0f;
        return;
    }
    const bool   pos   = (cfl > 0.0);
    const double sgn   = pos ? 1.0 : -1.0;
    const float  sgnf  = pos ? 1.0f : -1.0f;
    const int    k_int = static_cast<int>(Kokkos::floor(acfl));
    const double alpha = acfl - static_cast<double>(k_int);
    double fm = 0.0;
    float  fq = 0.0f;
    for (int m = 0; m < k_int; ++m) {
        const int    j  = ffsl_idx(pos ? (face - 1 - m) : (face + m), n, per);
        const double dm = get_m(j);
        fm += dm;
        fq += static_cast<float>(dm) * get_q(j);
    }
    if (alpha > 0.0) {
        const int    jf   = ffsl_idx(pos ? (face - 1 - k_int) : (face + k_int), n, per);
        const double mj   = get_m(jf);
        const double sm   = ffsl_slope_1d(jf, n, per, get_m);
        const double h1a  = 0.5 * (1.0 - alpha);
        const double mf   = Kokkos::max(0.0, mj + sgn * h1a * sm);
        const double dm   = alpha * mf;
        fm += dm;
        const float  dm_f = static_cast<float>(dm);
        const float  af   = (mj > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, dm / mj)) : static_cast<float>(alpha);
        const float  dq   = dm_f * ffsl_cs08_qbar_1d_f32(jf, n, per, get_q, af, pos, true);
        if (dq > 0.0f) fq += dq;
    }
    f_rho = sgn * fm;
    f_q   = sgnf * fq;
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
            const double am  = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
            const double dq1 = dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q1, am, true, true);
            if (dq1 > 0.0) fq1 += dq1;
            const double dq2 = dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q2, am, true, true);
            if (dq2 > 0.0) fq2 += dq2;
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
            const double am  = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : alpha;
            const double dq1 = dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q1, am, false, true);
            if (dq1 > 0.0) fq1 -= dq1;
            const double dq2 = dm * ffsl_cs08_qbar_1d_f64(jf, n, per, get_q2, am, false, true);
            if (dq2 > 0.0) fq2 -= dq2;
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
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c + 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double am    = (r_c > 0.0) ? Kokkos::fmin(1.0, alpha * (rf / r_c)) : alpha;
        double dq = dm * ffsl_cs08_z_qbar_f64(j, nz, get_q, am, true, is_nonneg);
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
        const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
        const double rf    = Kokkos::max(0.0, r_c - 0.5 * (1.0 - alpha) * r_sl);
        const double dm    = alpha * dzj * rf;
        const double am    = (r_c > 0.0) ? Kokkos::fmin(1.0, alpha * (rf / r_c)) : alpha;
        double dq = dm * ffsl_cs08_z_qbar_f64(j, nz, get_q, am, false, is_nonneg);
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
        const float r_sl  = (j > 0 && j < nz - 1) ? mc_slope_f32(get_r(j - 1), r_c, get_r(j + 1)) : 0.0f;
        const float rf    = Kokkos::max(0.0f, r_c + 0.5f * (1.0f - alpha) * r_sl);
        const float dm    = alpha * dzj * rf;
        const float am    = (r_c > 0.0f) ? Kokkos::fmin(1.0f, alpha * (rf / r_c)) : alpha;
        float dq = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q, am, true, is_nonneg);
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
        const float r_sl  = (j > 0 && j < nz - 1) ? mc_slope_f32(get_r(j - 1), r_c, get_r(j + 1)) : 0.0f;
        const float rf    = Kokkos::max(0.0f, r_c - 0.5f * (1.0f - alpha) * r_sl);
        const float dm    = alpha * dzj * rf;
        const float am    = (r_c > 0.0f) ? Kokkos::fmin(1.0f, alpha * (rf / r_c)) : alpha;
        float dq = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q, am, false, is_nonneg);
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
        const double am    = (r_c > 0.0) ? Kokkos::fmin(1.0, (alpha * rf) / r_c) : alpha;
        fr_out  = fm + dm;
        fq1_out = fq1 + dm * ffsl_cs08_z_qbar_f64(j, nz, get_q1, am, true, false);
        fq2_out = fq2 + dm * ffsl_cs08_z_qbar_f64(j, nz, get_q2, am, true, false);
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
        const double am    = (r_c > 0.0) ? Kokkos::fmin(1.0, (alpha * rf) / r_c) : alpha;
        fr_out  = fm - dm;
        fq1_out = fq1 - dm * ffsl_cs08_z_qbar_f64(j, nz, get_q1, am, false, false);
        fq2_out = fq2 - dm * ffsl_cs08_z_qbar_f64(j, nz, get_q2, am, false, false);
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
        const float am    = (r_c > 0.0f) ? Kokkos::fmin(1.0f, alpha * (rf / r_c)) : alpha;
        fr_out = fm + dm;
        if (!z1) {
            const float dq1 = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q1, am, true, true);
            fq1_out = fq1 + ((dq1 > 0.0f) ? dq1 : 0.0f);
        }
        if (!z2) {
            const float dq2 = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q2, am, true, true);
            fq2_out = fq2 + ((dq2 > 0.0f) ? dq2 : 0.0f);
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
        const float am    = (r_c > 0.0f) ? Kokkos::fmin(1.0f, alpha * (rf / r_c)) : alpha;
        fr_out = fm - dm;
        if (!z1) {
            const float dq1 = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q1, am, false, true);
            fq1_out = fq1 - ((dq1 > 0.0f) ? dq1 : 0.0f);
        }
        if (!z2) {
            const float dq2 = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q2, am, false, true);
            fq2_out = fq2 - ((dq2 > 0.0f) ? dq2 : 0.0f);
        }
    }
}

// Zero-stack direct-view FP32 vertical face flux for 4 non-negative hydrometeors (FFSL-1!)
template <typename DzGetter, typename RhoGetter,
          typename Q0Getter, typename Q1Getter, typename Q2Getter, typename Q3Getter>
ECHO_INLINE void ffsl_z_face_4s_f32(int k_face, int nz, float dv,
                                    bool z0, bool z1, bool z2, bool z3,
                                    const DzGetter& get_dz, const RhoGetter& get_r,
                                    const Q0Getter& get_q0, const Q1Getter& get_q1,
                                    const Q2Getter& get_q2, const Q3Getter& get_q3,
                                    float& fr_out,
                                    float& fq0_out, float& fq1_out, float& fq2_out, float& fq3_out) {
    fr_out = fq0_out = fq1_out = fq2_out = fq3_out = 0.0f;
    if (!Kokkos::isfinite(dv) || dv == 0.0f) return;
    const bool  pos = (dv > 0.0f);
    const float sgn = pos ? 1.0f : -1.0f;
    float rem = pos ? dv : -dv;
    int   j   = pos ? (k_face - 1) : k_face;
    float fm = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
    float dzj = get_dz(j);
    while (rem > dzj && (pos ? (j > 0) : (j < nz - 1))) {
        const float dm = get_r(j) * dzj;
        fm += dm;
        if (!z0) fq0 += dm * get_q0(j);
        if (!z1) fq1 += dm * get_q1(j);
        if (!z2) fq2 += dm * get_q2(j);
        if (!z3) fq3 += dm * get_q3(j);
        rem -= dzj;
        j += pos ? -1 : 1;
        dzj = get_dz(j);
    }
    const float alpha = Kokkos::min(1.0f, rem / dzj);
    const float r_c   = get_r(j);
    const float r_sl  = (j > 0 && j < nz - 1) ? mc_slope_f32(get_r(j - 1), r_c, get_r(j + 1)) : 0.0f;
    const float h1a   = 0.5f * (1.0f - alpha);
    const float rf    = Kokkos::max(0.0f, r_c + sgn * h1a * r_sl);
    const float dm    = alpha * dzj * rf;
    const float am    = (r_c > 0.0f) ? Kokkos::fmin(1.0f, alpha * (rf / r_c)) : alpha;
    fr_out = sgn * (fm + dm);
    if (!z0) {
        const float dq = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q0, am, pos, true);
        fq0_out = sgn * (fq0 + ((dq > 0.0f) ? dq : 0.0f));
    }
    if (!z1) {
        const float dq = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q1, am, pos, true);
        fq1_out = sgn * (fq1 + ((dq > 0.0f) ? dq : 0.0f));
    }
    if (!z2) {
        const float dq = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q2, am, pos, true);
        fq2_out = sgn * (fq2 + ((dq > 0.0f) ? dq : 0.0f));
    }
    if (!z3) {
        const float dq = dm * ffsl_cs08_z_qbar_f32(j, nz, get_q3, am, pos, true);
        fq3_out = sgn * (fq3 + ((dq > 0.0f) ? dq : 0.0f));
    }
}

// Mixed-precision vertical face flux for exact FP64 dry mass + 2 FP32 nonneg tracers (Step 6 Z1 & Z2!)
template <typename DzGetter, typename RhoGetter, typename Q1GetterF32, typename Q2GetterF32>
ECHO_INLINE void ffsl_z_face_rho64_2s32_nonneg(int k_face, int nz, double dv,
                                               const DzGetter& get_dz, const RhoGetter& get_r,
                                               const Q1GetterF32& get_q1, const Q2GetterF32& get_q2,
                                               double& fr_out, float& fq1_out, float& fq2_out) {
    fr_out = 0.0;
    fq1_out = fq2_out = 0.0f;
    if (!Kokkos::isfinite(dv) || dv == 0.0) return;
    const bool   pos  = (dv > 0.0);
    const double sgn  = pos ? 1.0 : -1.0;
    const float  sgnf = pos ? 1.0f : -1.0f;
    double rem = pos ? dv : -dv;
    int    j   = pos ? (k_face - 1) : k_face;
    double fm  = 0.0;
    float  fq1 = 0.0f, fq2 = 0.0f;
    double dzj = get_dz(j);
    while (rem > dzj && (pos ? (j > 0) : (j < nz - 1))) {
        const double dm   = get_r(j) * dzj;
        const float  dm_f = static_cast<float>(dm);
        fm  += dm;
        fq1 += dm_f * get_q1(j);
        fq2 += dm_f * get_q2(j);
        rem -= dzj;
        j += pos ? -1 : 1;
        dzj = get_dz(j);
    }
    const double alpha = Kokkos::min(1.0, rem / dzj);
    const double r_c   = get_r(j);
    const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
    const double h1a   = 0.5 * (1.0 - alpha);
    const double rf    = Kokkos::max(0.0, r_c + sgn * h1a * r_sl);
    const double dm    = alpha * dzj * rf;
    const float  dm_f  = static_cast<float>(dm);
    const float  af    = (r_c > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, alpha * (rf / r_c))) : static_cast<float>(alpha);
    fr_out = sgn * (fm + dm);
    const float dq1 = dm_f * ffsl_cs08_z_qbar_f32(j, nz, get_q1, af, pos, true);
    if (dq1 > 0.0f) fq1 += dq1;
    const float dq2 = dm_f * ffsl_cs08_z_qbar_f32(j, nz, get_q2, af, pos, true);
    if (dq2 > 0.0f) fq2 += dq2;
    fq1_out = sgnf * fq1;
    fq2_out = sgnf * fq2;
}

// Mixed-precision vertical face flux for exact FP64 dry mass + 1 FP32 nonneg tracer (Step 6 Z1 & Z2!)
template <typename DzGetter, typename RhoGetter, typename QGetterF32>
ECHO_INLINE void ffsl_z_face_rho64_1s32_nonneg(int k_face, int nz, double dv,
                                               const DzGetter& get_dz, const RhoGetter& get_r,
                                               const QGetterF32& get_q,
                                               double& fr_out, float& fq_out) {
    fr_out = 0.0;
    fq_out = 0.0f;
    if (!Kokkos::isfinite(dv) || dv == 0.0) return;
    const bool   pos  = (dv > 0.0);
    const double sgn  = pos ? 1.0 : -1.0;
    const float  sgnf = pos ? 1.0f : -1.0f;
    double rem = pos ? dv : -dv;
    int    j   = pos ? (k_face - 1) : k_face;
    double fm  = 0.0;
    float  fq  = 0.0f;
    double dzj = get_dz(j);
    while (rem > dzj && (pos ? (j > 0) : (j < nz - 1))) {
        const double dm = get_r(j) * dzj;
        fm += dm;
        fq += static_cast<float>(dm) * get_q(j);
        rem -= dzj;
        j += pos ? -1 : 1;
        dzj = get_dz(j);
    }
    const double alpha = Kokkos::min(1.0, rem / dzj);
    const double r_c   = get_r(j);
    const double r_sl  = (j > 0 && j < nz - 1) ? mc_slope_3d(get_r(j - 1), r_c, get_r(j + 1)) : 0.0;
    const double h1a   = 0.5 * (1.0 - alpha);
    const double rf    = Kokkos::max(0.0, r_c + sgn * h1a * r_sl);
    const double dm    = alpha * dzj * rf;
    const float  dm_f  = static_cast<float>(dm);
    const float  af    = (r_c > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, alpha * (rf / r_c))) : static_cast<float>(alpha);
    fr_out = sgn * (fm + dm);
    const float dq = dm_f * ffsl_cs08_z_qbar_f32(j, nz, get_q, af, pos, true);
    if (dq > 0.0f) fq += dq;
    fq_out = sgnf * fq;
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
        const double am    = (r_c > 0.0) ? Kokkos::fmin(1.0, alpha * (rf / r_c)) : alpha;
        fr_out = fm + dm;
        const double dq1 = dm * ffsl_cs08_z_qbar_f64(j, nz, get_q1, am, true, true);
        if (dq1 > 0.0) fq1 += dq1;
        const double dq2 = dm * ffsl_cs08_z_qbar_f64(j, nz, get_q2, am, true, true);
        if (dq2 > 0.0) fq2 += dq2;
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
        const double am    = (r_c > 0.0) ? Kokkos::fmin(1.0, alpha * (rf / r_c)) : alpha;
        fr_out = fm - dm;
        const double dq1 = dm * ffsl_cs08_z_qbar_f64(j, nz, get_q1, am, false, true);
        if (dq1 > 0.0) fq1 -= dq1;
        const double dq2 = dm * ffsl_cs08_z_qbar_f64(j, nz, get_q2, am, false, true);
        if (dq2 > 0.0) fq2 -= dq2;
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
                    Kokkos::BOr<int>(team_need));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    if (team_need != 0) lneed = 1;
                });
            }
        },
        Kokkos::BOr<int>(need_repair));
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
        Kokkos::BOr<int>(need_repair));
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
            const int64_t n_xwork = static_cast<int64_t>(n_xact) * static_cast<int64_t>(nz);
            const int64_t nz64    = static_cast<int64_t>(nz);
            const VelViewXAccessor u_acc{u_v, m_2d, nx, per_x, use_msf};
            Kokkos::parallel_for(
                "gale3d.ffsl_limit_u_x_sparse",
                Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_xwork),
                KOKKOS_LAMBDA(int64_t tid) {
                    const int idx = static_cast<int>(tid / nz64);
                    const int k   = static_cast<int>(tid - static_cast<int64_t>(idx) * nz64);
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
                Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_xwork),
                KOKKOS_LAMBDA(int64_t tid) {
                    const int idx = static_cast<int>(tid / nz64);
                    const int k   = static_cast<int>(tid - static_cast<int64_t>(idx) * nz64);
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
            const int64_t n_ywork = static_cast<int64_t>(n_yact) * static_cast<int64_t>(nz);
            const int64_t nz64    = static_cast<int64_t>(nz);
            const VelViewYAccessor v_acc{v_v, m_2d, ny, per_y, use_msf};
            Kokkos::parallel_for(
                "gale3d.ffsl_limit_v_y_sparse",
                Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_ywork),
                KOKKOS_LAMBDA(int64_t tid) {
                    const int idx = static_cast<int>(tid / nz64);
                    const int k   = static_cast<int>(tid - static_cast<int64_t>(idx) * nz64);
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
                Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_ywork),
                KOKKOS_LAMBDA(int64_t tid) {
                    const int idx = static_cast<int>(tid / nz64);
                    const int k   = static_cast<int>(tid - static_cast<int64_t>(idx) * nz64);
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

// Device-safe AB2 horizontal face extrapolation helpers:
//   u_a = u^n + g_eff * (u^n - u^{n-1})
// where g_eff = ab2_gamma * min(ab2_col_scale_L, ab2_col_scale_R) uses a VERTICALLY CONSTANT
// 2D column stability factor ab2_col_scale(j, i) in [0, 1] (zero artificial vertical shear
// d(g_eff)/dz === 0!) combining:
//   1. Davies rim smooth taper: max(0, 1 - davies_wt(j, i))
//   2. Steep-terrain slope taper (0 work on flat cells via fmask): 1 / (1 + (|grad h| / 0.05)^2)
//   3. Extreme super-inversion Nyquist gravity-wave taper (C^1 Hermite rolloff to 0 over
//      (N_loc*dt)^2 in [4.0, 8.0], i.e. dtheta/dz in [34, 68] K/km at dt=60 s; identically
//      1.000 across the entire troposphere & standard stratosphere <= 34 K/km!).
using Ab2ColScaleView = Kokkos::View<float**, Kokkos::LayoutRight, MemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

struct Ab2FaceParams {
    int e, ny, nx, ng;
    float gamma_f;
    bool per_x, per_y, use_ab2;
};

ECHO_INLINE float eval_ab2_u_face(const View4D<Real>& s_u, const View4D<StorageReal>& u_prev_post,
                                  const Ab2ColScaleView& col_scale,
                                  const Ab2FaceParams& p,
                                  int k, int j, int i_f) {
    const float u_cur = static_cast<float>(s_u(p.e, k, p.ng + j, p.ng + i_f));
    if (!p.use_ab2 || (!p.per_x && (i_f == 0 || i_f == p.nx))) return u_cur;
    const int il = (i_f == 0) ? (p.nx - 1) : (i_f - 1);
    const int ir = (i_f == p.nx) ? 0 : i_f;
    const float g_eff = p.gamma_f * Kokkos::fmin(col_scale(j, il), col_scale(j, ir));
    if (g_eff <= 0.0f) return u_cur;
    const float u_prev = static_cast<float>(u_prev_post(p.e, k, j, i_f));
    if (!Kokkos::isfinite(u_prev)) return u_cur;
    return (1.0f + g_eff) * u_cur - g_eff * u_prev;
}

ECHO_INLINE float eval_ab2_v_face(const View4D<Real>& s_v, const View4D<StorageReal>& v_prev_post,
                                  const Ab2ColScaleView& col_scale,
                                  const Ab2FaceParams& p,
                                  int k, int j_f, int i) {
    const float v_cur = static_cast<float>(s_v(p.e, k, p.ng + j_f, p.ng + i));
    if (!p.use_ab2 || (!p.per_y && (j_f == 0 || j_f == p.ny))) return v_cur;
    const int js = (j_f == 0) ? (p.ny - 1) : (j_f - 1);
    const int jn = (j_f == p.ny) ? 0 : j_f;
    const float g_eff = p.gamma_f * Kokkos::fmin(col_scale(js, i), col_scale(jn, i));
    if (g_eff <= 0.0f) return v_cur;
    const float v_prev = static_cast<float>(v_prev_post(p.e, k, j_f, i));
    if (!Kokkos::isfinite(v_prev)) return v_cur;
    return (1.0f + g_eff) * v_cur - g_eff * v_prev;
}

// Fused Step 2 coalesced (s_u, s_v) -> (u_a, v_a) staging with optional 2nd-order AB2 horizontal
// extrapolation (column-uniform Davies, steep-terrain, and super-inversion tapered) + post-AB2 CFL check
// (32x33 SRAM transpose on GPU layout -> 100% coalesced reads & writes + eliminates check_cfl_view_sparse!)
int stage_step2_uv_and_check_cfl_dev(int e, int ny, int nx, int nz, int ng,
                                     double dx, double dy, double dt,
                                     bool per_x, bool per_y, bool use_msf,
                                     double ab2_gamma, bool use_dav_rim, int dav_width,
                                     const View2D<double>& davies_wt,
                                     const View4D<StorageReal>& u_prev_post,
                                     const View4D<StorageReal>& v_prev_post,
                                     const View4D<Real>& s_thp,
                                     const ReferenceState::RefView& r_thb,
                                     const HelmZsView& z_s,
                                     const GaleView2D<float>& h1_2d,
                                     const GaleView2D<float>& h2_2d,
                                     const GaleView2D<uint8_t>& fmask,
                                     const Ab2ColScaleView& col_scale,
                                     const GaleView2D<float>& m_2d,
                                     const View4D<Real>& s_u, const View4D<Real>& s_v,
                                     const GaleView3D<Real>& u_a, const GaleView3D<Real>& v_a,
                                     const View1D<uint8_t>& col_flags) {
    const int n_cols = ny * nx;
    const double dt_inv_dx = dt / dx;
    const double dt_inv_dy = dt / dy;
    const bool use_ab2 = (ab2_gamma > 0.0) && (u_prev_post.size() > 0) && (v_prev_post.size() > 0);
    const bool dav_taper = use_ab2 && use_dav_rim && (dav_width > 0) && (davies_wt.size() > 0);
    const Ab2FaceParams ab2_p{e, ny, nx, ng, static_cast<float>(ab2_gamma), per_x, per_y, use_ab2};

    if (use_ab2) {
        const float inv_dx_f = static_cast<float>(1.0 / dx);
        const float inv_dy_f = static_cast<float>(1.0 / dy);
        const float g_dt2_f  = static_cast<float>(phys::g * dt * dt);
        Kokkos::parallel_for(
            "gale3d.ab2_col_scale",
            make_gale_mixed_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                float sc = 1.0f;
                if (dav_taper && (i < dav_width || i >= nx - dav_width ||
                                  j < dav_width || j >= ny - dav_width)) {
                    sc *= Kokkos::fmax(0.0f, 1.0f - static_cast<float>(davies_wt(j, i)));
                }
                if (sc <= 0.0f) {
                    col_scale(j, i) = 0.0f;
                    return;
                }
                if ((fmask(j, i) & FLAT_HAS_GXYW) != 0u) {
                    const int im = (i == 0) ? (per_x ? (nx - 1) : 0) : (i - 1);
                    const int ip = (i + 1 >= nx) ? (per_x ? 0 : (nx - 1)) : (i + 1);
                    const int jm = (j == 0) ? (per_y ? (ny - 1) : 0) : (j - 1);
                    const int jp = (j + 1 >= ny) ? (per_y ? 0 : (ny - 1)) : (j + 1);
                    const float dx_fac = (ip == im) ? 0.0f : ((!per_x && (i == 0 || i == nx - 1)) ? inv_dx_f : (0.5f * inv_dx_f));
                    const float dy_fac = (jp == jm) ? 0.0f : ((!per_y && (j == 0 || j == ny - 1)) ? inv_dy_f : (0.5f * inv_dy_f));
                    const float sx = ((h1_2d(j, ip) + h2_2d(j, ip)) - (h1_2d(j, im) + h2_2d(j, im))) * dx_fac;
                    const float sy = ((h1_2d(jp, i) + h2_2d(jp, i)) - (h1_2d(jm, i) + h2_2d(jm, i))) * dy_fac;
                    const float s2 = sx * sx + sy * sy;
                    sc /= (1.0f + s2 * 400.0f);  // (|grad h| / 0.05)^2
                }
                if (nz > 1) {
                    const int gj = ng + j, gi = ng + i;
                    const float h1 = h1_2d(j, i), h2 = h2_2d(j, i);
                    float max_n2dt2 = 0.0f;
                    Real z_prev = static_cast<Real>(z_s.eval_col(h1, h2, 0));
                    float th_prev = static_cast<float>(r_thb.eval_at_z(z_prev) + s_thp(e, 0, gj, gi));
                    bool col_finite = Kokkos::isfinite(th_prev);
                    for (int k = 1; k < nz; ++k) {
                        const Real z_cur = static_cast<Real>(z_s.eval_col(h1, h2, k));
                        const float th_cur = static_cast<float>(r_thb.eval_at_z(z_cur) + s_thp(e, k, gj, gi));
                        if (!Kokkos::isfinite(th_cur)) col_finite = false;
                        const float dz = static_cast<float>(z_cur - z_prev);
                        const float dth = th_cur - th_prev;
                        if (dz > 1.0f && dth > 0.0f) {
                            const float th_mid = Kokkos::fmax(150.0f, 0.5f * (th_prev + th_cur));
                            const float n2dt2 = (g_dt2_f / th_mid) * (dth / dz);
                            max_n2dt2 = Kokkos::fmax(max_n2dt2, n2dt2);
                        }
                        z_prev = z_cur;
                        th_prev = th_cur;
                    }
                    if (!col_finite) {
                        sc = 0.0f;
                    } else if (max_n2dt2 > 4.0f) {
                        const float t = Kokkos::fmin(1.0f, (max_n2dt2 - 4.0f) * 0.25f);
                        sc *= (1.0f - t * t * (3.0f - 2.0f * t));
                    }
                }
                col_scale(j, i) = sc;
            });
    }

    Kokkos::parallel_for(
        "gale3d.cfl_flags_zero_s2",
        Kokkos::RangePolicy<ExecSpace>(0, n_cols),
        KOKKOS_LAMBDA(int c) { col_flags(c) = static_cast<uint8_t>(0u); });

    int viol_mask = 0;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int n_teams = nz * nty * ntx;
    // 1. Stage s_u -> u_a (32x35 odd-padded SRAM tile: loads i0..i0+32 coalesced in i, checks post-AB2 X CFL, stores coalesced in j!)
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
                const int jcnt = Kokkos::min(int(T), ny - j0);
                const int icnt = Kokkos::min(int(T), nx - i0);
                const bool is_last_x = (i0 + icnt == nx);

                FfslScratchF2D s_u_t(team.team_scratch(0), T, T + 3);
                int team_vx = 0;
                // Load icnt + 1 faces coalesced along i (LayoutRight)
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                    const int lj = idx >> 5;
                    const int li = idx & 31;
                    if (lj < jcnt && li < icnt) {
                        s_u_t(lj, li) = eval_ab2_u_face(s_u, u_prev_post, col_scale, ab2_p, k, j0 + lj, i0 + li);
                        if (li == icnt - 1) {
                            s_u_t(lj, icnt) = eval_ab2_u_face(s_u, u_prev_post, col_scale, ab2_p, k, j0 + lj, i0 + icnt);
                        }
                    }
                });
                team.team_barrier();
                // Check post-AB2 X CFL in SRAM (0 extra HBM3 reads)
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
                            const double u_last = mw * static_cast<double>(eval_ab2_u_face(s_u, u_prev_post, col_scale, ab2_p, k, j, nx)) * dt_inv_dx;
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
    // 2. Stage s_v -> v_a (33x33 SRAM tile: loads j0..j0+jcnt coalesced in i, checks post-AB2 Y CFL, stores coalesced in j!)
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
                const int jcnt = Kokkos::min(int(T), ny - j0);
                const int icnt = Kokkos::min(int(T), nx - i0);
                const bool is_last_y = (j0 + jcnt == ny);

                FfslScratchF2D s_v_t(team.team_scratch(0), T + 1, FFSL_TRANS_PAD);
                int team_vy = 0;
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                    const int lj = idx >> 5;
                    const int li = idx & 31;
                    if (lj < jcnt && li < icnt) {
                        s_v_t(lj, li) = eval_ab2_v_face(s_v, v_prev_post, col_scale, ab2_p, k, j0 + lj, i0 + li);
                        if (lj == jcnt - 1) {
                            s_v_t(jcnt, li) = eval_ab2_v_face(s_v, v_prev_post, col_scale, ab2_p, k, j0 + jcnt, i0 + li);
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
                            const double v_last = ms * static_cast<double>(eval_ab2_v_face(s_v, v_prev_post, col_scale, ab2_p, k, ny, i)) * dt_inv_dy;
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
            const Real u_w = static_cast<Real>(eval_ab2_u_face(s_u, u_prev_post, col_scale, ab2_p, k, j, i));
            const Real u_e = static_cast<Real>(eval_ab2_u_face(s_u, u_prev_post, col_scale, ab2_p, k, j, i + 1));
            const Real v_s = static_cast<Real>(eval_ab2_v_face(s_v, v_prev_post, col_scale, ab2_p, k, j, i));
            const Real v_n = static_cast<Real>(eval_ab2_v_face(s_v, v_prev_post, col_scale, ab2_p, k, j + 1, i));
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
                const double u_last = mw * static_cast<double>(eval_ab2_u_face(s_u, u_prev_post, col_scale, ab2_p, k, j, nx)) * dt_inv_dx;
                if (Kokkos::abs(u_last - uw) > 1.0e-5) vx = true;
            }
            if (per_y && j == 0) {
                const double v_last = ms * static_cast<double>(eval_ab2_v_face(s_v, v_prev_post, col_scale, ab2_p, k, ny, i)) * dt_inv_dy;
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
// FFSL-3: 4-element register sliding window eliminates 3x redundant L1/L2 loads on |cfl| < 1!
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

            // 4-elem mass window {i-1..i+2} + 6-elem CS08-PPM scalar window {i-2..i+3} (0 extra loads/cell!)
            const int idx_m2 = ffsl_idx(i0 - 2, nx_s, per_x);
            const int idx_m1 = ffsl_idx(i0 - 1, nx_s, per_x);
            const int idx_p1 = ffsl_idx(i0 + 1, nx_s, per_x);
            const int idx_p2 = ffsl_idx(i0 + 2, nx_s, per_x);
            float wm0 = get_m(idx_m1), wm1 = get_m(i0), wm2 = get_m(idx_p1);
            float wq0 = get_q(idx_m2), wq1 = get_q(idx_m1), wq2 = get_q(i0), wq3 = get_q(idx_p1), wq4 = get_q(idx_p2);

            for (int i = i0; i < i1; ++i) {
                const float wm3 = get_m(ffsl_idx(i + 2, nx_s, per_x));
                const float wq5 = get_q(ffsl_idx(i + 3, nx_s, per_x));

                const float cfl_e = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i + 1, k, nx_full, ny_full, per_x, mode) * dt_inv_dx);
                float fr_cur = 0.0f, fq_cur = 0.0f;
                const float acfl = (cfl_e > 0.0f) ? cfl_e : -cfl_e;
                if (acfl > 0.0f && acfl < 1.0f) {
                    const bool  pos = (cfl_e > 0.0f);
                    const float sgn = pos ? 1.0f : -1.0f;
                    const int   jf  = ffsl_idx(pos ? i : (i + 1), nx_s, per_x);
                    const bool  hsl = per_x || (jf > 0 && jf < nx_s - 1);
                    const float ml  = pos ? wm0 : wm1;
                    const float mj  = pos ? wm1 : wm2;
                    const float mr  = pos ? wm2 : wm3;
                    const float sm  = hsl ? mc_slope_f32(ml, mj, mr) : 0.0f;
                    const float h1a = 0.5f * (1.0f - acfl);
                    const float mf  = Kokkos::max(0.0f, mj + sgn * h1a * sm);
                    const float dm  = acfl * mf;
                    fr_cur          = sgn * dm;
                    const float am  = (mj > 0.0f) ? Kokkos::fmin(1.0f, dm / mj) : acfl;
                    const float qm2 = pos ? wq0 : wq1;
                    const float qm1 = pos ? wq1 : wq2;
                    const float qj  = pos ? wq2 : wq3;
                    const float qp1 = pos ? wq3 : wq4;
                    const float qp2 = pos ? wq4 : wq5;
                    float qb = qj;
                    if (per_x || (jf >= 2 && jf <= nx_s - 3)) {
                        qb = cs08_ppm_qbar_f32(qm2, qm1, qj, qp1, qp2, am, pos, is_nonneg);
                    } else if (hsl) {
                        qb = qj + sgn * 0.5f * (1.0f - am) * mc_slope_f32(qm1, qj, qp1);
                    }
                    float dq = dm * qb;
                    if (is_nonneg && dq < 0.0f) dq = 0.0f;
                    fq_cur = sgn * dq;
                } else if (acfl >= 1.0f) {
                    ffsl_face_flux_1s_f32(i + 1, cfl_e, nx_s, per_x, is_nonneg, get_m, get_q, fr_cur, fq_cur);
                }

                const float dzk     = dz.eval_f32(j, i, k);
                const float m_old   = wm1;
                const float m_new   = m_old - (fr_cur - fr_prev);
                const float m_floor = 1.0e-12f * dzk;
                if (write_rho) rho_out(j, i, k) = static_cast<RhoOutT>(Kokkos::max(m_floor, m_new) / dzk);
                const float q_c = wq2;
                float qn = (m_new > m_floor) ? ((m_old * q_c - (fq_cur - fq_prev)) / m_new) : q_c;
                if (is_nonneg) qn = Kokkos::max(0.0f, qn);
                q_out(j, i, k) = static_cast<QOutT>(qn);
                fr_prev = fr_cur;
                fq_prev = fq_cur;
                wm0 = wm1; wm1 = wm2; wm2 = wm3;
                wq0 = wq1; wq1 = wq2; wq2 = wq3; wq3 = wq4; wq4 = wq5;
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

// FFSL-3: Free-function Step 2A X sweep (zero nested lambdas, 4-elem sliding window, FP64 rho/phi + FP32 thp!)
template <typename VelXAcc, typename RhoViewT, typename QBufView>
void ffsl_2a_x_dev(int ny, int nx, int nz, double dt_inv_dx, bool per_x,
                   DzGridAccessor dz, VelXAcc u_vel,
                   const RhoViewT& rho_in, const RhoViewT& rho_out,
                   const QBufView& a1, const QBufView& b1,
                   const QBufView& a2, const QBufView& b2) {
    using RhoOutT = typename RhoViewT::non_const_value_type;
    const int n_bx = (nx + FFSL_X_SX - 1) / FFSL_X_SX;
    Kokkos::parallel_for(
        "gale3d.ffsl_2a_x",
        make_gale_policy_3d(ny, n_bx, nz),
        KOKKOS_LAMBDA(int j, int bx, int k) {
            constexpr int sx = FFSL_X_SX;
            const int i0 = bx * sx;
            const int i1 = Kokkos::min(nx, i0 + sx);
            const LineMassX<RhoViewT, DzGridAccessor> get_m{rho_in, dz, j, k};
            const LineValX_f32<QBufView>              get_q1{a1, j, k};
            const LineValX<QBufView>                  get_q2{a2, j, k};

            const double cfl0 = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, i0, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
            double fr_prev = 0.0, fq2_prev = 0.0;
            float  fq1_prev = 0.0f;
            ffsl_face_flux_2s_signed_rho64_q1f32_q2f64(i0, cfl0, nx, per_x, get_m, get_q1, get_q2,
                                                       fr_prev, fq1_prev, fq2_prev);

            const int idx_m2 = ffsl_idx(i0 - 2, nx, per_x);
            const int idx_m1 = ffsl_idx(i0 - 1, nx, per_x);
            const int idx_p1 = ffsl_idx(i0 + 1, nx, per_x);
            const int idx_p2 = ffsl_idx(i0 + 2, nx, per_x);
            double wm0 = get_m(idx_m1), wm1 = get_m(i0), wm2 = get_m(idx_p1);
            float  wq10 = get_q1(idx_m2), wq11 = get_q1(idx_m1), wq12 = get_q1(i0), wq13 = get_q1(idx_p1), wq14 = get_q1(idx_p2);
            double wq20 = get_q2(idx_m2), wq21 = get_q2(idx_m1), wq22 = get_q2(i0), wq23 = get_q2(idx_p1), wq24 = get_q2(idx_p2);

            for (int i = i0; i < i1; ++i) {
                const int idx_p2c = ffsl_idx(i + 2, nx, per_x);
                const int idx_p3c = ffsl_idx(i + 3, nx, per_x);
                const double wm3  = get_m(idx_p2c);
                const float  wq15 = get_q1(idx_p3c);
                const double wq25 = get_q2(idx_p3c);

                const double cfl_e = clamp_ffsl_cfl(ffsl_vel_x(u_vel, j, i + 1, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                double fr_cur = 0.0, fq2_cur = 0.0;
                float  fq1_cur = 0.0f;
                const double acfl = (cfl_e > 0.0) ? cfl_e : -cfl_e;
                if (acfl > 0.0 && acfl < 1.0) {
                    const bool   pos  = (cfl_e > 0.0);
                    const double sgn  = pos ? 1.0 : -1.0;
                    const float  sgnf = pos ? 1.0f : -1.0f;
                    const int    jf   = ffsl_idx(pos ? i : (i + 1), nx, per_x);
                    const bool   hsl  = per_x || (jf > 0 && jf < nx - 1);
                    const double ml   = pos ? wm0 : wm1;
                    const double mj   = pos ? wm1 : wm2;
                    const double mr   = pos ? wm2 : wm3;
                    const double sm   = hsl ? mc_slope_3d(ml, mj, mr) : 0.0;
                    const double h1a  = 0.5 * (1.0 - acfl);
                    const double mf   = Kokkos::max(0.0, mj + sgn * h1a * sm);
                    const double dm   = acfl * mf;
                    fr_cur            = sgn * dm;
                    const double am   = (mj > 0.0) ? Kokkos::fmin(1.0, dm / mj) : acfl;
                    const double h1m  = 0.5 * (1.0 - am);
                    const float  q1m2 = pos ? wq10 : wq11, q1m1 = pos ? wq11 : wq12, q1j = pos ? wq12 : wq13, q1p1 = pos ? wq13 : wq14, q1p2 = pos ? wq14 : wq15;
                    const double q2m2 = pos ? wq20 : wq21, q2m1 = pos ? wq21 : wq22, q2j = pos ? wq22 : wq23, q2p1 = pos ? wq23 : wq24, q2p2 = pos ? wq24 : wq25;
                    float  qb1 = q1j;
                    double qb2 = q2j;
                    if (per_x || (jf >= 2 && jf <= nx - 3)) {
                        qb1 = cs08_ppm_qbar_f32(q1m2, q1m1, q1j, q1p1, q1p2, static_cast<float>(am), pos, false);
                        qb2 = cs08_ppm_qbar_f64(q2m2, q2m1, q2j, q2p1, q2p2, am, pos, false);
                    } else if (hsl) {
                        qb1 = q1j + sgnf * static_cast<float>(h1m) * mc_slope_f32(q1m1, q1j, q1p1);
                        qb2 = q2j + sgn * h1m * mc_slope_3d(q2m1, q2j, q2p1);
                    }
                    fq1_cur = sgnf * static_cast<float>(dm) * qb1;
                    fq2_cur = sgn * dm * qb2;
                } else if (acfl >= 1.0) {
                    ffsl_face_flux_2s_signed_rho64_q1f32_q2f64(i + 1, cfl_e, nx, per_x, get_m, get_q1, get_q2,
                                                               fr_cur, fq1_cur, fq2_cur);
                }

                const double dzk     = dz(j, i, k);
                const double m_old   = wm1;
                const double m_new   = m_old - (fr_cur - fr_prev);
                const double m_floor = 1.0e-12 * dzk;
                rho_out(j, i, k) = static_cast<RhoOutT>(Kokkos::max(m_floor, m_new) / dzk);
                const float  q1c = wq12;
                const double q2c = wq22;
                b1(j, i, k) = (m_new > m_floor)
                                  ? ((static_cast<float>(m_old) * q1c - (fq1_cur - fq1_prev)) / static_cast<float>(m_new))
                                  : q1c;
                b2(j, i, k) = static_cast<float>((m_new > m_floor) ? ((m_old * q2c - (fq2_cur - fq2_prev)) / m_new) : q2c);
                fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
                wm0 = wm1; wm1 = wm2; wm2 = wm3;
                wq10 = wq11; wq11 = wq12; wq12 = wq13; wq13 = wq14; wq14 = wq15;
                wq20 = wq21; wq21 = wq22; wq22 = wq23; wq23 = wq24; wq24 = wq25;
            }
        });
}

// FFSL-3: Free-function Step 2A Y sweep (zero nested lambdas, FP32 s_fq1 saves 17% SMEM, FP64 rho/phi!)
template <typename VelYAcc, typename RhoViewT, typename QBufView>
void ffsl_2a_y_dev(int ny, int nx, int nz, double dt_inv_dy, bool per_y,
                   DzGridAccessor dz, VelYAcc v_vel,
                   const RhoViewT& rho_in, const RhoViewT& rho_out,
                   const QBufView& a1, const QBufView& b1,
                   const QBufView& a2, const QBufView& b2) {
    using RhoOutT = typename RhoViewT::non_const_value_type;
    const int n_by      = (ny + FFSL_Y_SY - 1) / FFSL_Y_SY;
    const int n_cols    = nx * nz;
    const int n_col_grp = (n_cols + FFSL_Y_NW - 1) / FFSL_Y_NW;
    const int n_teams   = n_by * n_col_grp;
    const size_t shmem  = 2 * FfslScratchD2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1) +
                          FfslScratchF2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1);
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
            FfslScratchD2D s_fq2(team.team_scratch(0), nw, sy + 1);
            FfslScratchF2D s_fq1(team.team_scratch(0), nw, sy + 1);

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                const int w    = tid >> 5;
                const int lane = tid & 31;
                const int col  = col_grp * nw + w;
                if (col >= n_cols) return;
                const int i = col % nx;
                const int k = col / nx;
                const LineMassY<RhoViewT, DzGridAccessor> get_m{rho_in, dz, i, k};
                const LineValY_f32<QBufView>              get_q1{a1, i, k};
                const LineValY<QBufView>                  get_q2{a2, i, k};
                for (int t = lane; t <= j_cnt; t += 32) {
                    const int jf = j0 + t;
                    const double cfl = clamp_ffsl_cfl(ffsl_vel_y(v_vel, jf, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                    double fr = 0.0, fq2 = 0.0;
                    float  fq1 = 0.0f;
                    ffsl_face_flux_2s_signed_rho64_q1f32_q2f64(jf, cfl, ny, per_y, get_m, get_q1, get_q2,
                                                               fr, fq1, fq2);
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
                    const float  q1c = static_cast<float>(a1(j, i, k));
                    const double q2c = static_cast<double>(a2(j, i, k));
                    b1(j, i, k) = (m_new > m_floor)
                                      ? ((static_cast<float>(m_old) * q1c - (s_fq1(w, t + 1) - s_fq1(w, t))) / static_cast<float>(m_new))
                                      : q1c;
                    b2(j, i, k) = static_cast<float>((m_new > m_floor) ? ((m_old * q2c - (s_fq2(w, t + 1) - s_fq2(w, t))) / m_new) : q2c);
                }
            });
        });
}

// Fused Step 2A Dry-Density + 2-Scalar Strang-Split FFSL for (rho, thp*, phi*) -> (thp_buf_, phi_adv_)!
// Writes (rho_1, rho_2, rho_3) directly inside Z1/X/Y (eliminates 3 redundant rho sweeps = -11.5 GB/step!)
// Keeps exact FP64 flux math on (rho, phi) to prevent cancellation on |phi| ~ 15,000 m^2/s^2!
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

    if (xy_first) {
        ffsl_2a_x_dev(ny, nx, nz, dt_inv_dx, per_x, dz, u_vel, rho_1, rho_2, q1_a, q1_b, q2_a, q2_b);
        ffsl_2a_y_dev(ny, nx, nz, dt_inv_dy, per_y, dz, v_vel, rho_2, rho_3, q1_b, q1_a, q2_b, q2_a);
    } else {
        ffsl_2a_y_dev(ny, nx, nz, dt_inv_dy, per_y, dz, v_vel, rho_1, rho_2, q1_a, q1_b, q2_a, q2_b);
        ffsl_2a_x_dev(ny, nx, nz, dt_inv_dx, per_x, dz, u_vel, rho_2, rho_3, q1_b, q1_a, q2_b, q2_a);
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

// FFSL-3: Free-function Step 6 X sweep: exact FP64 rho + 2 FP32 nonneg tracers (tke, qv), 4-elem sliding window!
void ffsl_s6_rho2s_x_dev(int ny, int nx, int nz, double dt_inv_dx, bool per_x,
                         DzGridAccessor dz, VelViewXAccessor u_mid,
                         const GaleView3D<double>& rho_in, const GaleView3D<double>& rho_out,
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
            const LineValX_f32<GaleView3D<Real>>                get_q1{a1, j, k};
            const LineValX_f32<GaleView3D<float>>               get_q2{a2, j, k};

            const double cfl0 = clamp_ffsl_cfl(ffsl_vel_x(u_mid, j, i0, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
            double fr_prev = 0.0;
            float  fq1_prev = 0.0f, fq2_prev = 0.0f;
            ffsl_face_flux_rho64_2s32_nonneg(i0, cfl0, nx, per_x, get_m, get_q1, get_q2,
                                             fr_prev, fq1_prev, fq2_prev);

            const int idx_m2 = ffsl_idx(i0 - 2, nx, per_x);
            const int idx_m1 = ffsl_idx(i0 - 1, nx, per_x);
            const int idx_p1 = ffsl_idx(i0 + 1, nx, per_x);
            const int idx_p2 = ffsl_idx(i0 + 2, nx, per_x);
            double wm0 = get_m(idx_m1), wm1 = get_m(i0), wm2 = get_m(idx_p1);
            float  wq10 = get_q1(idx_m2), wq11 = get_q1(idx_m1), wq12 = get_q1(i0), wq13 = get_q1(idx_p1), wq14 = get_q1(idx_p2);
            float  wq20 = get_q2(idx_m2), wq21 = get_q2(idx_m1), wq22 = get_q2(i0), wq23 = get_q2(idx_p1), wq24 = get_q2(idx_p2);

            for (int i = i0; i < i1; ++i) {
                const int idx_p2c = ffsl_idx(i + 2, nx, per_x);
                const int idx_p3c = ffsl_idx(i + 3, nx, per_x);
                const double wm3  = get_m(idx_p2c);
                const float  wq15 = get_q1(idx_p3c);
                const float  wq25 = get_q2(idx_p3c);

                const double cfl_e = clamp_ffsl_cfl(ffsl_vel_x(u_mid, j, i + 1, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                double fr_cur = 0.0;
                float  fq1_cur = 0.0f, fq2_cur = 0.0f;
                const double acfl = (cfl_e > 0.0) ? cfl_e : -cfl_e;
                if (acfl > 0.0 && acfl < 1.0) {
                    const bool   pos  = (cfl_e > 0.0);
                    const double sgn  = pos ? 1.0 : -1.0;
                    const float  sgnf = pos ? 1.0f : -1.0f;
                    const int    jf   = ffsl_idx(pos ? i : (i + 1), nx, per_x);
                    const bool   hsl  = per_x || (jf > 0 && jf < nx - 1);
                    const bool   h5   = per_x || (jf >= 2 && jf <= nx - 3);
                    const double ml   = pos ? wm0 : wm1;
                    const double mj   = pos ? wm1 : wm2;
                    const double mr   = pos ? wm2 : wm3;
                    const double sm   = hsl ? mc_slope_3d(ml, mj, mr) : 0.0;
                    const double h1a  = 0.5 * (1.0 - acfl);
                    const double mf   = Kokkos::max(0.0, mj + sgn * h1a * sm);
                    const double dm   = acfl * mf;
                    fr_cur            = sgn * dm;
                    const float  dm_f = static_cast<float>(dm);
                    const float  af   = (mj > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, dm / mj)) : static_cast<float>(acfl);
                    const float  q1c  = pos ? wq12 : wq13;
                    if (q1c > 0.0f) {
                        const float q1m1 = pos ? wq11 : wq12, q1p1 = pos ? wq13 : wq14;
                        float qb1 = q1c;
                        if (h5) qb1 = cs08_ppm_qbar_f32(pos ? wq10 : wq11, q1m1, q1c, q1p1, pos ? wq14 : wq15, af, pos, true);
                        else if (hsl) qb1 = q1c + sgnf * 0.5f * (1.0f - af) * mc_slope_f32(q1m1, q1c, q1p1);
                        const float dq1 = dm_f * qb1;
                        if (dq1 > 0.0f) fq1_cur = sgnf * dq1;
                    }
                    const float q2c = pos ? wq22 : wq23;
                    if (q2c > 0.0f) {
                        const float q2m1 = pos ? wq21 : wq22, q2p1 = pos ? wq23 : wq24;
                        float qb2 = q2c;
                        if (h5) qb2 = cs08_ppm_qbar_f32(pos ? wq20 : wq21, q2m1, q2c, q2p1, pos ? wq24 : wq25, af, pos, true);
                        else if (hsl) qb2 = q2c + sgnf * 0.5f * (1.0f - af) * mc_slope_f32(q2m1, q2c, q2p1);
                        const float dq2 = dm_f * qb2;
                        if (dq2 > 0.0f) fq2_cur = sgnf * dq2;
                    }
                } else if (acfl >= 1.0) {
                    ffsl_face_flux_rho64_2s32_nonneg(i + 1, cfl_e, nx, per_x, get_m, get_q1, get_q2,
                                                     fr_cur, fq1_cur, fq2_cur);
                }

                const double dzk     = dz(j, i, k);
                const double m_old   = wm1;
                const double m_new   = m_old - (fr_cur - fr_prev);
                const double m_floor = 1.0e-12 * dzk;
                rho_out(j, i, k) = Kokkos::max(m_floor, m_new) / dzk;
                const float m_old_f = static_cast<float>(m_old);
                const float inv_mn  = (m_new > m_floor) ? (1.0f / static_cast<float>(m_new)) : 0.0f;
                const float q1c = wq12;
                const float q2c = wq22;
                b1(j, i, k) = static_cast<Real>(Kokkos::max(
                    0.0f, (m_new > m_floor) ? ((m_old_f * q1c - (fq1_cur - fq1_prev)) * inv_mn) : q1c));
                b2(j, i, k) = Kokkos::max(
                    0.0f, (m_new > m_floor) ? ((m_old_f * q2c - (fq2_cur - fq2_prev)) * inv_mn) : q2c);
                fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
                wm0 = wm1; wm1 = wm2; wm2 = wm3;
                wq10 = wq11; wq11 = wq12; wq12 = wq13; wq13 = wq14; wq14 = wq15;
                wq20 = wq21; wq21 = wq22; wq22 = wq23; wq23 = wq24; wq24 = wq25;
            }
        });
}

// FFSL-3: Free-function Step 6 Y sweep: exact FP64 rho + 2 FP32 nonneg tracers (33% less SMEM!)
void ffsl_s6_rho2s_y_dev(int ny, int nx, int nz, double dt_inv_dy, bool per_y,
                         DzGridAccessor dz, VelViewYAccessor v_mid,
                         const GaleView3D<double>& rho_in, const GaleView3D<double>& rho_out,
                         const GaleView3D<Real>& a1, const GaleView3D<Real>& b1,
                         const GaleView3D<float>& a2, const GaleView3D<float>& b2) {
    const int n_by      = (ny + FFSL_Y_SY - 1) / FFSL_Y_SY;
    const int n_cols    = nx * nz;
    const int n_col_grp = (n_cols + FFSL_Y_NW - 1) / FFSL_Y_NW;
    const int n_teams   = n_by * n_col_grp;
    const size_t shmem  = FfslScratchD2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1) +
                          2 * FfslScratchF2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1);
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
            FfslScratchF2D s_fq1(team.team_scratch(0), nw, sy + 1);
            FfslScratchF2D s_fq2(team.team_scratch(0), nw, sy + 1);

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                const int w    = tid >> 5;
                const int lane = tid & 31;
                const int col  = col_grp * nw + w;
                if (col >= n_cols) return;
                const int i = col % nx;
                const int k = col / nx;
                const LineMassY<GaleView3D<double>, DzGridAccessor> get_m{rho_in, dz, i, k};
                const LineValY_f32<GaleView3D<Real>>                get_q1{a1, i, k};
                const LineValY_f32<GaleView3D<float>>               get_q2{a2, i, k};
                for (int t = lane; t <= j_cnt; t += 32) {
                    const int jf = j0 + t;
                    const double cfl = clamp_ffsl_cfl(ffsl_vel_y(v_mid, jf, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                    double fr = 0.0;
                    float  fq1 = 0.0f, fq2 = 0.0f;
                    ffsl_face_flux_rho64_2s32_nonneg(jf, cfl, ny, per_y, get_m, get_q1, get_q2, fr, fq1, fq2);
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
                    const float m_old_f = static_cast<float>(m_old);
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / static_cast<float>(m_new)) : 0.0f;
                    const float q1c = static_cast<float>(a1(j, i, k));
                    const float q2c = a2(j, i, k);
                    b1(j, i, k) = static_cast<Real>(Kokkos::max(
                        0.0f, (m_new > m_floor) ? ((m_old_f * q1c - (s_fq1(w, t + 1) - s_fq1(w, t))) * inv_mn) : q1c));
                    b2(j, i, k) = Kokkos::max(
                        0.0f, (m_new > m_floor) ? ((m_old_f * q2c - (s_fq2(w, t + 1) - s_fq2(w, t))) * inv_mn) : q2c);
                }
            });
        });
}

// FFSL-2/3: Step 6 Passes 1-3 (Z1 + X + Y) for exact FP64 rho_dry + (tke, qv)!
// On GPU, Z1 uses a 32x33 SRAM transpose so ALL 9 views (rdry, q1/q2_state, rho_0f, om_mid, rho_1d/1f, q1_a/q2_a)
// are 100% coalesced AND emits FP32 rho_0f into member e's idle LayoutRight dphi_diab_ slice (0 extra reads!).
void advect_step6_rho_and_2scalars_xy_dev(int e, int ny, int nx, int nz, int ng,
                                          double dx, double dy, double dt,
                                          bool per_x, bool per_y, bool xy_first,
                                          bool use_msf, bool save_rho0f,
                                          const GaleView2D<float>& inv_m2_f,
                                          DzGridAccessor dz,
                                          VelViewXAccessor u_mid,
                                          VelViewYAccessor v_mid,
                                          const GaleView3D<Real>& om_mid,
                                          const View4D<double>& rdry,
                                          const RightView3DUnmanaged<float>& rho_0f,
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

    // Pass 1: Z(dt/2) exact FP64 dry mass + (q1_state, q2_state) -> (rho_1d, rho_1f, q1_a, q2_a, optional rho_0f)
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    {
        const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const size_t shmem_z1 = FfslScratchD2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD) +
                                3 * FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
        Kokkos::parallel_for(
            "gale3d.ffsl_s6_rho2s_z1_sram",
            make_gale_trans_team_policy(nty * ntx, shmem_z1),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                constexpr int T = FFSL_TRANS_TILE;
                const int tx = team.league_rank() % ntx;
                const int ty = team.league_rank() / ntx;
                const int j0 = ty * T;
                const int i0 = tx * T;

                FfslScratchD2D s_r1d(team.team_scratch(0), T, FFSL_TRANS_PAD);
                FfslScratchF2D s_q1 (team.team_scratch(0), T, FFSL_TRANS_PAD);
                FfslScratchF2D s_q2 (team.team_scratch(0), T, FFSL_TRANS_PAD);
                FfslScratchF2D s_om (team.team_scratch(0), T, FFSL_TRANS_PAD);

                if (team.team_size() == 256) {
                    const int tid0    = team.team_rank();
                    const int lj_g    = tid0 & 31;
                    const int li_base = tid0 >> 5;
                    const int li_r    = tid0 & 31;
                    const int lj_base = tid0 >> 5;

                    float  h1_r[4], h2_r[4];
                    double im2_r[4];
                    double fr_prev[4]  = {0.0, 0.0, 0.0, 0.0};
                    float  fq1_prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float  fq2_prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int r = 0; r < 4; ++r) {
                        const int jr = j0 + lj_base + r * 8;
                        const int ir = i0 + li_r;
                        if (jr < ny && ir < nx) {
                            h1_r[r]  = dz.h1_2d(jr, ir);
                            h2_r[r]  = dz.h2_2d(jr, ir);
                            im2_r[r] = use_msf ? static_cast<double>(inv_m2_f(jr, ir)) : 1.0;
                        } else {
                            h1_r[r] = h2_r[r] = 0.0f;
                            im2_r[r] = 1.0;
                        }
                    }

                    for (int k = 0; k < nz; ++k) {
                        if (k < nz - 1) {
                            for (int r = 0; r < 4; ++r) {
                                const int li_g = li_base + r * 8;
                                const int jg = j0 + lj_g, ig = i0 + li_g;
                                if (jg < ny && ig < nx) {
                                    s_om(lj_g, li_g) = static_cast<float>(om_mid(jg, ig, k + 1));
                                }
                            }
                            team.team_barrier();
                        }

                        for (int r = 0; r < 4; ++r) {
                            const int lj_r = lj_base + r * 8;
                            const int jr = j0 + lj_r, ir = i0 + li_r;
                            if (jr < ny && ir < nx) {
                                const int gj = ng + jr, gi = ng + ir;
                                const float h1c = h1_r[r], h2c = h2_r[r];
                                auto get_dz = [&](int kk) { return dz.eval_col(h1c, h2c, kk); };
                                auto get_r  = [&](int kk) { return rdry(e, kk, jr, ir); };
                                auto get_q1 = [&](int kk) { return static_cast<float>(q1_state(e, kk, gj, gi)); };
                                auto get_q2 = [&](int kk) { return static_cast<float>(q2_state(e, kk, gj, gi)); };

                                double fr_cur = 0.0;
                                float  fq1_cur = 0.0f, fq2_cur = 0.0f;
                                if (k < nz - 1) {
                                    const double dv = static_cast<double>(s_om(lj_r, li_r)) * dt_half;
                                    ffsl_z_face_rho64_2s32_nonneg(k + 1, nz, dv, get_dz, get_r, get_q1, get_q2,
                                                                  fr_cur, fq1_cur, fq2_cur);
                                }
                                const double dzk     = get_dz(k);
                                const double r_k     = get_r(k);
                                if (save_rho0f) rho_0f(k, jr, ir) = static_cast<float>(r_k);
                                const double m_old_k = r_k * dzk;
                                const double m_new_k = m_old_k - (fr_cur - fr_prev[r]);
                                const double m_floor = 1.0e-12 * dzk;
                                s_r1d(lj_r, li_r) = im2_r[r] * (Kokkos::max(m_floor, m_new_k) / dzk);

                                const float m_old_f = static_cast<float>(m_old_k);
                                const float inv_mn  = (m_new_k > m_floor) ? (1.0f / static_cast<float>(m_new_k)) : 0.0f;
                                const float q1c     = get_q1(k);
                                const float q2c     = get_q2(k);
                                s_q1(lj_r, li_r) = Kokkos::max(
                                    0.0f, (m_new_k > m_floor) ? ((m_old_f * q1c - (fq1_cur - fq1_prev[r])) * inv_mn) : q1c);
                                s_q2(lj_r, li_r) = Kokkos::max(
                                    0.0f, (m_new_k > m_floor) ? ((m_old_f * q2c - (fq2_cur - fq2_prev[r])) * inv_mn) : q2c);
                                fr_prev[r] = fr_cur; fq1_prev[r] = fq1_cur; fq2_prev[r] = fq2_cur;
                            }
                        }
                        team.team_barrier();

                        for (int r = 0; r < 4; ++r) {
                            const int li_g = li_base + r * 8;
                            const int jg = j0 + lj_g, ig = i0 + li_g;
                            if (jg < ny && ig < nx) {
                                const double rv = s_r1d(lj_g, li_g);
                                rho_1d(jg, ig, k) = rv;
                                rho_1f(jg, ig, k) = static_cast<float>(rv);
                                q1_a(jg, ig, k)   = static_cast<Real>(s_q1(lj_g, li_g));
                                q2_a(jg, ig, k)   = s_q2(lj_g, li_g);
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
                        const float h1c  = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                        const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
                        auto get_dz = [&](int kk) { return dz.eval_col(h1c, h2c, kk); };
                        auto get_r  = [&](int kk) { return rdry(e, kk, j, i); };
                        auto get_q1 = [&](int kk) { return static_cast<float>(q1_state(e, kk, gj, gi)); };
                        auto get_q2 = [&](int kk) { return static_cast<float>(q2_state(e, kk, gj, gi)); };
                        double fr_prev = 0.0;
                        float  fq1_prev = 0.0f, fq2_prev = 0.0f;
                        for (int k = 0; k < nz; ++k) {
                            double fr_cur = 0.0;
                            float  fq1_cur = 0.0f, fq2_cur = 0.0f;
                            if (k < nz - 1) {
                                const double dv = static_cast<double>(om_mid(j, i, k + 1)) * dt_half;
                                ffsl_z_face_rho64_2s32_nonneg(k + 1, nz, dv, get_dz, get_r, get_q1, get_q2,
                                                              fr_cur, fq1_cur, fq2_cur);
                            }
                            const double dzk     = get_dz(k);
                            const double r_k     = get_r(k);
                            if (save_rho0f) rho_0f(k, j, i) = static_cast<float>(r_k);
                            const double m_old_k = r_k * dzk;
                            const double m_new_k = m_old_k - (fr_cur - fr_prev);
                            const double m_floor = 1.0e-12 * dzk;
                            const double r_val   = im2 * (Kokkos::max(m_floor, m_new_k) / dzk);
                            rho_1d(j, i, k) = r_val;
                            rho_1f(j, i, k) = static_cast<float>(r_val);
                            const float m_old_f = static_cast<float>(m_old_k);
                            const float inv_mn  = (m_new_k > m_floor) ? (1.0f / static_cast<float>(m_new_k)) : 0.0f;
                            const float q1c     = get_q1(k);
                            const float q2c     = get_q2(k);
                            q1_a(j, i, k) = static_cast<Real>(Kokkos::max(
                                0.0f, (m_new_k > m_floor) ? ((m_old_f * q1c - (fq1_cur - fq1_prev)) * inv_mn) : q1c));
                            q2_a(j, i, k) = Kokkos::max(
                                0.0f, (m_new_k > m_floor) ? ((m_old_f * q2c - (fq2_cur - fq2_prev)) * inv_mn) : q2c);
                            fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
                        }
                    });
                }
            });
    }
#else
    Kokkos::parallel_for(
        "gale3d.ffsl_s6_rho2s_z1",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            const float h1c  = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
            auto get_dz = [&](int k) { return dz.eval_col(h1c, h2c, k); };
            auto get_r  = [&](int k) { return rdry(e, k, j, i); };
            auto get_q1 = [&](int k) { return static_cast<float>(q1_state(e, k, gj, gi)); };
            auto get_q2 = [&](int k) { return static_cast<float>(q2_state(e, k, gj, gi)); };

            double fr_prev = 0.0;
            float  fq1_prev = 0.0f, fq2_prev = 0.0f;
            for (int k = 0; k < nz; ++k) {
                double fr_cur = 0.0;
                float  fq1_cur = 0.0f, fq2_cur = 0.0f;
                if (k < nz - 1) {
                    const double dv = static_cast<double>(om_mid(j, i, k + 1)) * dt_half;
                    ffsl_z_face_rho64_2s32_nonneg(k + 1, nz, dv, get_dz, get_r, get_q1, get_q2,
                                                  fr_cur, fq1_cur, fq2_cur);
                }
                const double dzk     = get_dz(k);
                const double r_k     = get_r(k);
                if (save_rho0f) rho_0f(k, j, i) = static_cast<float>(r_k);
                const double m_old_k = r_k * dzk;
                const double m_new_k = m_old_k - (fr_cur - fr_prev);
                const double m_floor = 1.0e-12 * dzk;
                const double r_val   = im2 * (Kokkos::max(m_floor, m_new_k) / dzk);
                rho_1d(j, i, k) = r_val;
                rho_1f(j, i, k) = static_cast<float>(r_val);

                const float m_old_f = static_cast<float>(m_old_k);
                const float inv_mn  = (m_new_k > m_floor) ? (1.0f / static_cast<float>(m_new_k)) : 0.0f;
                const float q1c     = get_q1(k);
                const float q2c     = get_q2(k);
                q1_a(j, i, k) = static_cast<Real>(Kokkos::max(
                    0.0f, (m_new_k > m_floor) ? ((m_old_f * q1c - (fq1_cur - fq1_prev)) * inv_mn) : q1c));
                q2_a(j, i, k) = Kokkos::max(
                    0.0f, (m_new_k > m_floor) ? ((m_old_f * q2c - (fq2_cur - fq2_prev)) * inv_mn) : q2c);
                fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
            }
        });
#endif

    if (xy_first) {
        ffsl_s6_rho2s_x_dev(ny, nx, nz, dt_inv_dx, per_x, dz, u_mid, rho_1d, rho_2d, q1_a, q1_b, q2_a, q2_b);
        ffsl_s6_rho2s_y_dev(ny, nx, nz, dt_inv_dy, per_y, dz, v_mid, rho_2d, rho_3d, q1_b, q1_a, q2_b, q2_a);
    } else {
        ffsl_s6_rho2s_y_dev(ny, nx, nz, dt_inv_dy, per_y, dz, v_mid, rho_1d, rho_2d, q1_a, q1_b, q2_a, q2_b);
        ffsl_s6_rho2s_x_dev(ny, nx, nz, dt_inv_dx, per_x, dz, u_mid, rho_2d, rho_3d, q1_b, q1_a, q2_b, q2_a);
    }
}

// FFSL-2: Fused Step 6 Z2 (exact FP64 rdry + tke + qv + EOS violation check + FP32 rho_3f emit)!
// Eliminates separate ffsl_z_rho_out_eos_sram launch (~18 GB HBM3/step saved) and reads qv directly from SRAM!
int ffsl_sweep_z2_rho_2s_eos_sram_dev(int e, int ny, int nx, int nz, int ng, double dt_z,
                                      bool use_msf, bool save_rho3f,
                                      double floor1, double floor2,
                                      const GaleView2D<float>& inv_m2_f,
                                      const GaleView2D<uint8_t>& fmask,
                                      const FlatColLut& flut,
                                      DzGridAccessor dz, const HelmZsView& h_zs,
                                      const GaleView3D<Real>& om_mid,
                                      const GaleView3D<double>& rho_3d,
                                      const GaleView3D<Real>& rho_3f,
                                      const GaleView3D<Real>& q1_a,
                                      const GaleView3D<float>& q2_a,
                                      const View4D<double>& rdry,
                                      const View4D<Real>& q1_state,
                                      const View4D<Real>& q2_state,
                                      const ReferenceState::RefView& r_thb,
                                      const ReferenceState::RefView& r_pib,
                                      const View4D<Real>& s_thp,
                                      const View4D<Real>& s_pip,
                                      const View1D<uint8_t>& col_flags) {
    const float floor1_f = static_cast<float>(floor1);
    const float floor2_f = static_cast<float>(floor2);
    int need_repair = 0;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const size_t shmem = FfslScratchD2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD) +
                         2 * FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
    Kokkos::parallel_reduce(
        "gale3d.ffsl_s6_z2_rho2s_eos_sram",
        make_gale_trans_team_policy(nty * ntx, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team, int& lneed) {
            constexpr int T = FFSL_TRANS_TILE;
            const int tx = team.league_rank() % ntx;
            const int ty = team.league_rank() / ntx;
            const int j0 = ty * T;
            const int i0 = tx * T;

            FfslScratchD2D s_rd(team.team_scratch(0), T, FFSL_TRANS_PAD);
            FfslScratchF2D s_q1(team.team_scratch(0), T, FFSL_TRANS_PAD);
            FfslScratchF2D s_q2(team.team_scratch(0), T, FFSL_TRANS_PAD);

            if (team.team_size() == 256) {
                int thr_bad = 0;
                const int tid0    = team.team_rank();
                const int lj_g    = tid0 & 31;
                const int li_base = tid0 >> 5;
                const int li_r    = tid0 & 31;
                const int lj_base = tid0 >> 5;

                float   h1_g[4], h2_g[4], h1_r[4], h2_r[4];
                uint8_t fl_r[4], bad_arr[4] = {0u, 0u, 0u, 0u};
                double  m2_g[4];
                double  fr_prev[4]  = {0.0, 0.0, 0.0, 0.0};
                float   fq1_prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float   fq2_prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int r = 0; r < 4; ++r) {
                    const int jg = j0 + lj_g;
                    const int ig = i0 + li_base + r * 8;
                    if (jg < ny && ig < nx) {
                        h1_g[r] = dz.h1_2d(jg, ig);
                        h2_g[r] = dz.h2_2d(jg, ig);
                        m2_g[r] = use_msf ? (1.0 / static_cast<double>(inv_m2_f(jg, ig))) : 1.0;
                    } else {
                        h1_g[r] = h2_g[r] = 0.0f;
                        m2_g[r] = 1.0;
                    }
                    const int jr = j0 + lj_base + r * 8;
                    const int ir = i0 + li_r;
                    if (jr < ny && ir < nx) {
                        h1_r[r] = dz.h1_2d(jr, ir);
                        h2_r[r] = dz.h2_2d(jr, ir);
                        fl_r[r] = (fmask(jr, ir) & FLAT_IS_ZERO_H) != 0u ? 1u : 0u;
                    } else {
                        h1_r[r] = h2_r[r] = 0.0f;
                        fl_r[r] = 0u;
                    }
                }

                for (int k = 0; k < nz; ++k) {
                    for (int r = 0; r < 4; ++r) {
                        const int li_g = li_base + r * 8;
                        const int jg = j0 + lj_g, ig = i0 + li_g;
                        if (jg < ny && ig < nx) {
                            const float h1c = h1_g[r], h2c = h2_g[r];
                            auto get_dz = [&](int kk) { return dz.eval_col(h1c, h2c, kk); };
                            auto get_r  = [&](int kk) { return rho_3d(jg, ig, kk); };
                            auto get_q1 = [&](int kk) { return static_cast<float>(q1_a(jg, ig, kk)); };
                            auto get_q2 = [&](int kk) { return q2_a(jg, ig, kk); };

                            double fr_cur = 0.0;
                            float  fq1_cur = 0.0f, fq2_cur = 0.0f;
                            if (k < nz - 1) {
                                const double dv = static_cast<double>(om_mid(jg, ig, k + 1)) * dt_z;
                                ffsl_z_face_rho64_2s32_nonneg(k + 1, nz, dv, get_dz, get_r, get_q1, get_q2,
                                                              fr_cur, fq1_cur, fq2_cur);
                            }
                            const double dzk     = get_dz(k);
                            const double r3_k    = get_r(k);
                            if (save_rho3f) rho_3f(jg, ig, k) = static_cast<Real>(r3_k);
                            const double m_old_k = r3_k * dzk;
                            const double m_new_k = m_old_k - (fr_cur - fr_prev[r]);
                            const double m_floor = 1.0e-12 * dzk;
                            s_rd(lj_g, li_g) = m2_g[r] * (Kokkos::max(m_floor, m_new_k) / dzk);

                            const float m_old_f = static_cast<float>(m_old_k);
                            const float inv_mn  = (m_new_k > m_floor) ? (1.0f / static_cast<float>(m_new_k)) : 0.0f;
                            const float q1c     = get_q1(k);
                            const float q2c     = get_q2(k);
                            const float q1n     = (m_new_k > m_floor) ? ((m_old_f * q1c - (fq1_cur - fq1_prev[r])) * inv_mn) : q1c;
                            const float q2n     = (m_new_k > m_floor) ? ((m_old_f * q2c - (fq2_cur - fq2_prev[r])) * inv_mn) : q2c;
                            s_q1(lj_g, li_g) = Kokkos::max(floor1_f, q1n);
                            s_q2(lj_g, li_g) = Kokkos::max(floor2_f, q2n);
                            fr_prev[r] = fr_cur; fq1_prev[r] = fq1_cur; fq2_prev[r] = fq2_cur;
                        }
                    }
                    team.team_barrier();
                    for (int r = 0; r < 4; ++r) {
                        const int lj_r = lj_base + r * 8;
                        const int jr = j0 + lj_r, ir = i0 + li_r;
                        if (jr < ny && ir < nx) {
                            const int gj = ng + jr, gi = ng + ir;
                            const double r_val = s_rd(lj_r, li_r);
                            const float  q1_v  = s_q1(lj_r, li_r);
                            const float  q2_v  = s_q2(lj_r, li_r);
                            rdry(e, k, jr, ir)       = r_val;
                            q1_state(e, k, gj, gi)   = static_cast<Real>(q1_v);
                            q2_state(e, k, gj, gi)   = static_cast<Real>(q2_v);
                            const bool is_fl = (fl_r[r] != 0u) && flut.valid;
                            const Real zk    = is_fl ? static_cast<Real>(flut.z_s(k)) : h_zs.eval_col(h1_r[r], h2_r[r], k);
                            const double th_t = (is_fl ? static_cast<double>(flut.thb(k)) : static_cast<double>(r_thb.eval_at_z(zk))) +
                                                static_cast<double>(s_thp(e, k, gj, gi));
                            const double pi_t = static_cast<double>(r_pib.eval_at_z(zk)) + static_cast<double>(s_pip(e, k, gj, gi));
                            if (is_rho_eos_violated(r_val, th_t, pi_t, static_cast<double>(q2_v))) {
                                bad_arr[r] = 1u;
                                thr_bad    = 1;
                            }
                        }
                    }
                    team.team_barrier();
                }
                for (int r = 0; r < 4; ++r) {
                    const int jr = j0 + lj_base + r * 8;
                    const int ir = i0 + li_r;
                    if (jr < ny && ir < nx) col_flags(jr * nx + ir) = bad_arr[r];
                }
                int team_bad = thr_bad;
                team.team_reduce(Kokkos::Max<int>(team_bad));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    if (team_bad) lneed = 1;
                });
            } else {
                int team_need = 0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, T * T),
                    [&](int idx, int& ln) {
                        const int lj = idx / T, li = idx - lj * T;
                        const int j = j0 + lj, i = i0 + li;
                        if (j >= ny || i >= nx) return;
                        const int gj = ng + j, gi = ng + i;
                        const float h1c  = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                        const double m2  = use_msf ? (1.0 / static_cast<double>(inv_m2_f(j, i))) : 1.0;
                        const bool is_fl = ((fmask(j, i) & FLAT_IS_ZERO_H) != 0u) && flut.valid;
                        auto get_dz = [&](int kk) { return dz.eval_col(h1c, h2c, kk); };
                        auto get_r  = [&](int kk) { return rho_3d(j, i, kk); };
                        auto get_q1 = [&](int kk) { return static_cast<float>(q1_a(j, i, kk)); };
                        auto get_q2 = [&](int kk) { return q2_a(j, i, kk); };
                        double fr_prev = 0.0;
                        float  fq1_prev = 0.0f, fq2_prev = 0.0f;
                        uint8_t col_bad = 0u;
                        for (int k = 0; k < nz; ++k) {
                            double fr_cur = 0.0;
                            float  fq1_cur = 0.0f, fq2_cur = 0.0f;
                            if (k < nz - 1) {
                                const double dv = static_cast<double>(om_mid(j, i, k + 1)) * dt_z;
                                ffsl_z_face_rho64_2s32_nonneg(k + 1, nz, dv, get_dz, get_r, get_q1, get_q2,
                                                              fr_cur, fq1_cur, fq2_cur);
                            }
                            const double dzk     = get_dz(k);
                            const double r3_k    = get_r(k);
                            if (save_rho3f) rho_3f(j, i, k) = static_cast<Real>(r3_k);
                            const double m_old_k = r3_k * dzk;
                            const double m_new_k = m_old_k - (fr_cur - fr_prev);
                            const double m_floor = 1.0e-12 * dzk;
                            const double r_val   = m2 * (Kokkos::max(m_floor, m_new_k) / dzk);
                            rdry(e, k, j, i)     = r_val;
                            const float m_old_f = static_cast<float>(m_old_k);
                            const float inv_mn  = (m_new_k > m_floor) ? (1.0f / static_cast<float>(m_new_k)) : 0.0f;
                            const float q1c     = get_q1(k);
                            const float q2c     = get_q2(k);
                            const float q1_v    = Kokkos::max(floor1_f, (m_new_k > m_floor) ? ((m_old_f * q1c - (fq1_cur - fq1_prev)) * inv_mn) : q1c);
                            const float q2_v    = Kokkos::max(floor2_f, (m_new_k > m_floor) ? ((m_old_f * q2c - (fq2_cur - fq2_prev)) * inv_mn) : q2c);
                            q1_state(e, k, gj, gi) = static_cast<Real>(q1_v);
                            q2_state(e, k, gj, gi) = static_cast<Real>(q2_v);
                            fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;

                            const Real zk     = is_fl ? static_cast<Real>(flut.z_s(k)) : h_zs.eval_col(h1c, h2c, k);
                            const double th_t = (is_fl ? static_cast<double>(flut.thb(k)) : static_cast<double>(r_thb.eval_at_z(zk))) +
                                                static_cast<double>(s_thp(e, k, gj, gi));
                            const double pi_t = static_cast<double>(r_pib.eval_at_z(zk)) + static_cast<double>(s_pip(e, k, gj, gi));
                            if (is_rho_eos_violated(r_val, th_t, pi_t, static_cast<double>(q2_v))) {
                                col_bad = 1u;
                                ln      = 1;
                            }
                        }
                        col_flags(j * nx + i) = col_bad;
                    },
                    Kokkos::BOr<int>(team_need));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    if (team_need != 0) lneed = 1;
                });
            }
        },
        Kokkos::BOr<int>(need_repair));
#else
    Kokkos::parallel_reduce(
        "gale3d.ffsl_s6_z2_rho2s_eos",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i, int& lneed) {
            const int gj = ng + j, gi = ng + i;
            const float h1c  = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            const double m2  = use_msf ? (1.0 / static_cast<double>(inv_m2_f(j, i))) : 1.0;
            const bool is_fl = ((fmask(j, i) & FLAT_IS_ZERO_H) != 0u) && flut.valid;
            auto get_dz = [&](int k) { return dz.eval_col(h1c, h2c, k); };
            auto get_r  = [&](int k) { return rho_3d(j, i, k); };
            auto get_q1 = [&](int k) { return static_cast<float>(q1_a(j, i, k)); };
            auto get_q2 = [&](int k) { return q2_a(j, i, k); };

            double fr_prev = 0.0;
            float  fq1_prev = 0.0f, fq2_prev = 0.0f;
            uint8_t col_bad = 0u;
            for (int k = 0; k < nz; ++k) {
                double fr_cur = 0.0;
                float  fq1_cur = 0.0f, fq2_cur = 0.0f;
                if (k < nz - 1) {
                    const double dv = static_cast<double>(om_mid(j, i, k + 1)) * dt_z;
                    ffsl_z_face_rho64_2s32_nonneg(k + 1, nz, dv, get_dz, get_r, get_q1, get_q2,
                                                  fr_cur, fq1_cur, fq2_cur);
                }
                const double dzk     = get_dz(k);
                const double r3_k    = get_r(k);
                if (save_rho3f) rho_3f(j, i, k) = static_cast<Real>(r3_k);
                const double m_old_k = r3_k * dzk;
                const double m_new_k = m_old_k - (fr_cur - fr_prev);
                const double m_floor = 1.0e-12 * dzk;
                const double r_val   = m2 * (Kokkos::max(m_floor, m_new_k) / dzk);
                rdry(e, k, j, i)     = r_val;

                const float m_old_f = static_cast<float>(m_old_k);
                const float inv_mn  = (m_new_k > m_floor) ? (1.0f / static_cast<float>(m_new_k)) : 0.0f;
                const float q1c     = get_q1(k);
                const float q2c     = get_q2(k);
                const float q1_v    = Kokkos::max(floor1_f, (m_new_k > m_floor) ? ((m_old_f * q1c - (fq1_cur - fq1_prev)) * inv_mn) : q1c);
                const float q2_v    = Kokkos::max(floor2_f, (m_new_k > m_floor) ? ((m_old_f * q2c - (fq2_cur - fq2_prev)) * inv_mn) : q2c);
                q1_state(e, k, gj, gi) = static_cast<Real>(q1_v);
                q2_state(e, k, gj, gi) = static_cast<Real>(q2_v);
                fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;

                const Real zk     = is_fl ? static_cast<Real>(flut.z_s(k)) : h_zs.eval_col(h1c, h2c, k);
                const double th_t = (is_fl ? static_cast<double>(flut.thb(k)) : static_cast<double>(r_thb.eval_at_z(zk))) +
                                    static_cast<double>(s_thp(e, k, gj, gi));
                const double pi_t = static_cast<double>(r_pib.eval_at_z(zk)) + static_cast<double>(s_pip(e, k, gj, gi));
                if (is_rho_eos_violated(r_val, th_t, pi_t, static_cast<double>(q2_v))) {
                    col_bad = 1u;
                    lneed   = 1;
                }
            }
            col_flags(j * nx + i) = col_bad;
        },
        Kokkos::BOr<int>(need_repair));
#endif
    return need_repair;
}

// FFSL-3: Free-function Step 6 X sweep for exact FP64 rho + 1 FP32 nonneg tracer (qv OR tke)!
template <typename QBufView>
void ffsl_s6_rho1s_x_dev(int ny, int nx, int nz, double dt_inv_dx, bool per_x,
                         DzGridAccessor dz, VelViewXAccessor u_mid,
                         const GaleView3D<double>& rho_in, const GaleView3D<double>& rho_out,
                         const QBufView& a, const QBufView& b) {
    using QBufT = typename QBufView::non_const_value_type;
    const int n_bx = (nx + FFSL_X_SX - 1) / FFSL_X_SX;
    Kokkos::parallel_for(
        "gale3d.ffsl_s6_rho1s_x",
        make_gale_policy_3d(ny, n_bx, nz),
        KOKKOS_LAMBDA(int j, int bx, int k) {
            constexpr int sx = FFSL_X_SX;
            const int i0 = bx * sx;
            const int i1 = Kokkos::min(nx, i0 + sx);
            const LineMassX<GaleView3D<double>, DzGridAccessor> get_m{rho_in, dz, j, k};
            const LineValX_f32<QBufView>                        get_q{a, j, k};

            const double cfl0 = clamp_ffsl_cfl(ffsl_vel_x(u_mid, j, i0, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
            double fr_prev = 0.0;
            float  fq_prev = 0.0f;
            ffsl_face_flux_rho64_1s32_nonneg(i0, cfl0, nx, per_x, get_m, get_q, fr_prev, fq_prev);

            const int idx_m2 = ffsl_idx(i0 - 2, nx, per_x);
            const int idx_m1 = ffsl_idx(i0 - 1, nx, per_x);
            const int idx_p1 = ffsl_idx(i0 + 1, nx, per_x);
            const int idx_p2 = ffsl_idx(i0 + 2, nx, per_x);
            double wm0 = get_m(idx_m1), wm1 = get_m(i0), wm2 = get_m(idx_p1);
            float  wq0 = get_q(idx_m2), wq1 = get_q(idx_m1), wq2 = get_q(i0), wq3 = get_q(idx_p1), wq4 = get_q(idx_p2);

            for (int i = i0; i < i1; ++i) {
                const double wm3 = get_m(ffsl_idx(i + 2, nx, per_x));
                const float  wq5 = get_q(ffsl_idx(i + 3, nx, per_x));

                const double cfl_e = clamp_ffsl_cfl(ffsl_vel_x(u_mid, j, i + 1, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                double fr_cur = 0.0;
                float  fq_cur = 0.0f;
                const double acfl = (cfl_e > 0.0) ? cfl_e : -cfl_e;
                if (acfl > 0.0 && acfl < 1.0) {
                    const bool   pos  = (cfl_e > 0.0);
                    const double sgn  = pos ? 1.0 : -1.0;
                    const float  sgnf = pos ? 1.0f : -1.0f;
                    const int    jf   = ffsl_idx(pos ? i : (i + 1), nx, per_x);
                    const bool   hsl  = per_x || (jf > 0 && jf < nx - 1);
                    const double ml   = pos ? wm0 : wm1;
                    const double mj   = pos ? wm1 : wm2;
                    const double mr   = pos ? wm2 : wm3;
                    const double sm   = hsl ? mc_slope_3d(ml, mj, mr) : 0.0;
                    const double h1a  = 0.5 * (1.0 - acfl);
                    const double mf   = Kokkos::max(0.0, mj + sgn * h1a * sm);
                    const double dm   = acfl * mf;
                    fr_cur            = sgn * dm;
                    const float  dm_f = static_cast<float>(dm);
                    const float  af   = (mj > 0.0) ? static_cast<float>(Kokkos::fmin(1.0, dm / mj)) : static_cast<float>(acfl);
                    const float  qc   = pos ? wq2 : wq3;
                    if (qc > 0.0f) {
                        const float qm1 = pos ? wq1 : wq2, qp1 = pos ? wq3 : wq4;
                        float qb = qc;
                        if (per_x || (jf >= 2 && jf <= nx - 3)) {
                            qb = cs08_ppm_qbar_f32(pos ? wq0 : wq1, qm1, qc, qp1, pos ? wq4 : wq5, af, pos, true);
                        } else if (hsl) {
                            qb = qc + sgnf * 0.5f * (1.0f - af) * mc_slope_f32(qm1, qc, qp1);
                        }
                        const float dq = dm_f * qb;
                        if (dq > 0.0f) fq_cur = sgnf * dq;
                    }
                } else if (acfl >= 1.0) {
                    ffsl_face_flux_rho64_1s32_nonneg(i + 1, cfl_e, nx, per_x, get_m, get_q, fr_cur, fq_cur);
                }

                const double dzk     = dz(j, i, k);
                const double m_old   = wm1;
                const double m_new   = m_old - (fr_cur - fr_prev);
                const double m_floor = 1.0e-12 * dzk;
                rho_out(j, i, k) = Kokkos::max(m_floor, m_new) / dzk;
                const float m_old_f = static_cast<float>(m_old);
                const float inv_mn  = (m_new > m_floor) ? (1.0f / static_cast<float>(m_new)) : 0.0f;
                const float qc      = wq2;
                b(j, i, k) = static_cast<QBufT>(Kokkos::max(
                    0.0f, (m_new > m_floor) ? ((m_old_f * qc - (fq_cur - fq_prev)) * inv_mn) : qc));
                fr_prev = fr_cur; fq_prev = fq_cur;
                wm0 = wm1; wm1 = wm2; wm2 = wm3;
                wq0 = wq1; wq1 = wq2; wq2 = wq3; wq3 = wq4; wq4 = wq5;
            }
        });
}

// FFSL-3: Free-function Step 6 Y sweep for exact FP64 rho + 1 FP32 nonneg tracer!
template <typename QBufView>
void ffsl_s6_rho1s_y_dev(int ny, int nx, int nz, double dt_inv_dy, bool per_y,
                         DzGridAccessor dz, VelViewYAccessor v_mid,
                         const GaleView3D<double>& rho_in, const GaleView3D<double>& rho_out,
                         const QBufView& a, const QBufView& b) {
    using QBufT = typename QBufView::non_const_value_type;
    const int n_by      = (ny + FFSL_Y_SY - 1) / FFSL_Y_SY;
    const int n_cols    = nx * nz;
    const int n_col_grp = (n_cols + FFSL_Y_NW - 1) / FFSL_Y_NW;
    const int n_teams   = n_by * n_col_grp;
    const size_t shmem  = FfslScratchD2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1) +
                          FfslScratchF2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1);
    Kokkos::parallel_for(
        "gale3d.ffsl_s6_rho1s_y",
        make_ffsl_y_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            constexpr int nw = FFSL_Y_NW;
            constexpr int sy = FFSL_Y_SY;
            const int by      = team.league_rank() % n_by;
            const int col_grp = team.league_rank() / n_by;
            const int j0      = by * sy;
            const int j_cnt   = Kokkos::min(sy, ny - j0);

            FfslScratchD2D s_fr(team.team_scratch(0), nw, sy + 1);
            FfslScratchF2D s_fq(team.team_scratch(0), nw, sy + 1);

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nw * 32), [&](int tid) {
                const int w    = tid >> 5;
                const int lane = tid & 31;
                const int col  = col_grp * nw + w;
                if (col >= n_cols) return;
                const int i = col % nx;
                const int k = col / nx;
                const LineMassY<GaleView3D<double>, DzGridAccessor> get_m{rho_in, dz, i, k};
                const LineValY_f32<QBufView>                        get_q{a, i, k};
                for (int t = lane; t <= j_cnt; t += 32) {
                    const int jf = j0 + t;
                    const double cfl = clamp_ffsl_cfl(ffsl_vel_y(v_mid, jf, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                    double fr = 0.0;
                    float  fq = 0.0f;
                    ffsl_face_flux_rho64_1s32_nonneg(jf, cfl, ny, per_y, get_m, get_q, fr, fq);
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
                const int i = col % nx;
                const int k = col / nx;
                for (int t = lane; t < j_cnt; t += 32) {
                    const int j = j0 + t;
                    const double dzk     = dz(j, i, k);
                    const double m_old   = rho_in(j, i, k) * dzk;
                    const double m_new   = m_old - (s_fr(w, t + 1) - s_fr(w, t));
                    const double m_floor = 1.0e-12 * dzk;
                    rho_out(j, i, k) = Kokkos::max(m_floor, m_new) / dzk;
                    const float m_old_f = static_cast<float>(m_old);
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / static_cast<float>(m_new)) : 0.0f;
                    const float qc      = static_cast<float>(a(j, i, k));
                    b(j, i, k) = static_cast<QBufT>(Kokkos::max(
                        0.0f, (m_new > m_floor) ? ((m_old_f * qc - (s_fq(w, t + 1) - s_fq(w, t))) * inv_mn) : qc));
                }
            });
        });
}

// FFSL-2/3: Step 6 Passes 1-3 (Z1 + X + Y) for exact FP64 rho_dry + 1 nonneg tracer (qv OR tke)!
template <typename QBufView>
void advect_step6_rho_and_1scalar_xy_dev(int e, int ny, int nx, int nz, int ng,
                                         double dx, double dy, double dt,
                                         bool per_x, bool per_y, bool xy_first,
                                         bool use_msf, bool save_rho0f,
                                         const GaleView2D<float>& inv_m2_f,
                                         DzGridAccessor dz,
                                         VelViewXAccessor u_mid,
                                         VelViewYAccessor v_mid,
                                         const GaleView3D<Real>& om_mid,
                                         const View4D<double>& rdry,
                                         const RightView3DUnmanaged<float>& rho_0f,
                                         const GaleView3D<double>& rho_1d,
                                         const GaleView3D<float>&  rho_1f,
                                         const GaleView3D<double>& rho_2d,
                                         const GaleView3D<double>& rho_3d,
                                         const QBufView& q_a,
                                         const QBufView& q_b,
                                         const View4D<Real>& q_state) {
    using QBufT = typename QBufView::non_const_value_type;
    const double dt_half   = 0.5 * dt;
    const double dt_inv_dx = dt / dx;
    const double dt_inv_dy = dt / dy;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    {
        const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const size_t shmem_z1 = FfslScratchD2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD) +
                                2 * FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
        Kokkos::parallel_for(
            "gale3d.ffsl_s6_rho1s_z1_sram",
            make_gale_trans_team_policy(nty * ntx, shmem_z1),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                constexpr int T = FFSL_TRANS_TILE;
                const int tx = team.league_rank() % ntx;
                const int ty = team.league_rank() / ntx;
                const int j0 = ty * T;
                const int i0 = tx * T;

                FfslScratchD2D s_r1d(team.team_scratch(0), T, FFSL_TRANS_PAD);
                FfslScratchF2D s_q  (team.team_scratch(0), T, FFSL_TRANS_PAD);
                FfslScratchF2D s_om (team.team_scratch(0), T, FFSL_TRANS_PAD);

                if (team.team_size() == 256) {
                    const int tid0    = team.team_rank();
                    const int lj_g    = tid0 & 31;
                    const int li_base = tid0 >> 5;
                    const int li_r    = tid0 & 31;
                    const int lj_base = tid0 >> 5;

                    float  h1_r[4], h2_r[4];
                    double im2_r[4];
                    double fr_prev[4] = {0.0, 0.0, 0.0, 0.0};
                    float  fq_prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int r = 0; r < 4; ++r) {
                        const int jr = j0 + lj_base + r * 8;
                        const int ir = i0 + li_r;
                        if (jr < ny && ir < nx) {
                            h1_r[r]  = dz.h1_2d(jr, ir);
                            h2_r[r]  = dz.h2_2d(jr, ir);
                            im2_r[r] = use_msf ? static_cast<double>(inv_m2_f(jr, ir)) : 1.0;
                        } else {
                            h1_r[r] = h2_r[r] = 0.0f;
                            im2_r[r] = 1.0;
                        }
                    }

                    for (int k = 0; k < nz; ++k) {
                        if (k < nz - 1) {
                            for (int r = 0; r < 4; ++r) {
                                const int li_g = li_base + r * 8;
                                const int jg = j0 + lj_g, ig = i0 + li_g;
                                if (jg < ny && ig < nx) {
                                    s_om(lj_g, li_g) = static_cast<float>(om_mid(jg, ig, k + 1));
                                }
                            }
                            team.team_barrier();
                        }
                        for (int r = 0; r < 4; ++r) {
                            const int lj_r = lj_base + r * 8;
                            const int jr = j0 + lj_r, ir = i0 + li_r;
                            if (jr < ny && ir < nx) {
                                const int gj = ng + jr, gi = ng + ir;
                                const float h1c = h1_r[r], h2c = h2_r[r];
                                auto get_dz = [&](int kk) { return dz.eval_col(h1c, h2c, kk); };
                                auto get_r  = [&](int kk) { return rdry(e, kk, jr, ir); };
                                auto get_q  = [&](int kk) { return static_cast<float>(q_state(e, kk, gj, gi)); };
                                double fr_cur = 0.0;
                                float  fq_cur = 0.0f;
                                if (k < nz - 1) {
                                    const double dv = static_cast<double>(s_om(lj_r, li_r)) * dt_half;
                                    ffsl_z_face_rho64_1s32_nonneg(k + 1, nz, dv, get_dz, get_r, get_q, fr_cur, fq_cur);
                                }
                                const double dzk     = get_dz(k);
                                const double r_k     = get_r(k);
                                if (save_rho0f) rho_0f(k, jr, ir) = static_cast<float>(r_k);
                                const double m_old_k = r_k * dzk;
                                const double m_new_k = m_old_k - (fr_cur - fr_prev[r]);
                                const double m_floor = 1.0e-12 * dzk;
                                s_r1d(lj_r, li_r) = im2_r[r] * (Kokkos::max(m_floor, m_new_k) / dzk);
                                const float m_old_f = static_cast<float>(m_old_k);
                                const float inv_mn  = (m_new_k > m_floor) ? (1.0f / static_cast<float>(m_new_k)) : 0.0f;
                                const float qc      = get_q(k);
                                s_q(lj_r, li_r) = Kokkos::max(
                                    0.0f, (m_new_k > m_floor) ? ((m_old_f * qc - (fq_cur - fq_prev[r])) * inv_mn) : qc);
                                fr_prev[r] = fr_cur; fq_prev[r] = fq_cur;
                            }
                        }
                        team.team_barrier();
                        for (int r = 0; r < 4; ++r) {
                            const int li_g = li_base + r * 8;
                            const int jg = j0 + lj_g, ig = i0 + li_g;
                            if (jg < ny && ig < nx) {
                                const double rv = s_r1d(lj_g, li_g);
                                rho_1d(jg, ig, k) = rv;
                                rho_1f(jg, ig, k) = static_cast<float>(rv);
                                q_a(jg, ig, k)    = static_cast<QBufT>(s_q(lj_g, li_g));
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
                        const float h1c  = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                        const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
                        auto get_dz = [&](int kk) { return dz.eval_col(h1c, h2c, kk); };
                        auto get_r  = [&](int kk) { return rdry(e, kk, j, i); };
                        auto get_q  = [&](int kk) { return static_cast<float>(q_state(e, kk, gj, gi)); };
                        double fr_prev = 0.0;
                        float  fq_prev = 0.0f;
                        for (int k = 0; k < nz; ++k) {
                            double fr_cur = 0.0;
                            float  fq_cur = 0.0f;
                            if (k < nz - 1) {
                                const double dv = static_cast<double>(om_mid(j, i, k + 1)) * dt_half;
                                ffsl_z_face_rho64_1s32_nonneg(k + 1, nz, dv, get_dz, get_r, get_q, fr_cur, fq_cur);
                            }
                            const double dzk     = get_dz(k);
                            const double r_k     = get_r(k);
                            if (save_rho0f) rho_0f(k, j, i) = static_cast<float>(r_k);
                            const double m_old_k = r_k * dzk;
                            const double m_new_k = m_old_k - (fr_cur - fr_prev);
                            const double m_floor = 1.0e-12 * dzk;
                            const double r_val   = im2 * (Kokkos::max(m_floor, m_new_k) / dzk);
                            rho_1d(j, i, k) = r_val;
                            rho_1f(j, i, k) = static_cast<float>(r_val);
                            const float m_old_f = static_cast<float>(m_old_k);
                            const float inv_mn  = (m_new_k > m_floor) ? (1.0f / static_cast<float>(m_new_k)) : 0.0f;
                            const float qc      = get_q(k);
                            q_a(j, i, k) = static_cast<QBufT>(Kokkos::max(
                                0.0f, (m_new_k > m_floor) ? ((m_old_f * qc - (fq_cur - fq_prev)) * inv_mn) : qc));
                            fr_prev = fr_cur; fq_prev = fq_cur;
                        }
                    });
                }
            });
    }
#else
    Kokkos::parallel_for(
        "gale3d.ffsl_s6_rho1s_z1",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j, gi = ng + i;
            const float h1c  = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
            auto get_dz = [&](int k) { return dz.eval_col(h1c, h2c, k); };
            auto get_r  = [&](int k) { return rdry(e, k, j, i); };
            auto get_q  = [&](int k) { return static_cast<float>(q_state(e, k, gj, gi)); };

            double fr_prev = 0.0;
            float  fq_prev = 0.0f;
            for (int k = 0; k < nz; ++k) {
                double fr_cur = 0.0;
                float  fq_cur = 0.0f;
                if (k < nz - 1) {
                    const double dv = static_cast<double>(om_mid(j, i, k + 1)) * dt_half;
                    ffsl_z_face_rho64_1s32_nonneg(k + 1, nz, dv, get_dz, get_r, get_q, fr_cur, fq_cur);
                }
                const double dzk     = get_dz(k);
                const double r_k     = get_r(k);
                if (save_rho0f) rho_0f(k, j, i) = static_cast<float>(r_k);
                const double m_old_k = r_k * dzk;
                const double m_new_k = m_old_k - (fr_cur - fr_prev);
                const double m_floor = 1.0e-12 * dzk;
                const double r_val   = im2 * (Kokkos::max(m_floor, m_new_k) / dzk);
                rho_1d(j, i, k) = r_val;
                rho_1f(j, i, k) = static_cast<float>(r_val);
                const float m_old_f = static_cast<float>(m_old_k);
                const float inv_mn  = (m_new_k > m_floor) ? (1.0f / static_cast<float>(m_new_k)) : 0.0f;
                const float qc      = get_q(k);
                q_a(j, i, k) = static_cast<QBufT>(Kokkos::max(
                    0.0f, (m_new_k > m_floor) ? ((m_old_f * qc - (fq_cur - fq_prev)) * inv_mn) : qc));
                fr_prev = fr_cur;
                fq_prev = fq_cur;
            }
        });
#endif

    if (xy_first) {
        ffsl_s6_rho1s_x_dev(ny, nx, nz, dt_inv_dx, per_x, dz, u_mid, rho_1d, rho_2d, q_a, q_b);
        ffsl_s6_rho1s_y_dev(ny, nx, nz, dt_inv_dy, per_y, dz, v_mid, rho_2d, rho_3d, q_b, q_a);
    } else {
        ffsl_s6_rho1s_y_dev(ny, nx, nz, dt_inv_dy, per_y, dz, v_mid, rho_1d, rho_2d, q_a, q_b);
        ffsl_s6_rho1s_x_dev(ny, nx, nz, dt_inv_dx, per_x, dz, u_mid, rho_2d, rho_3d, q_b, q_a);
    }
}

// FFSL-2: Fused Step 6 Z2 (exact FP64 rdry + 1 scalar + EOS check + optional rho_3f emit)!
template <typename QBufView>
int ffsl_sweep_z2_rho_1s_eos_sram_dev(int e, int ny, int nx, int nz, int ng, double dt_z,
                                      bool use_msf, bool q_is_qv, bool save_rho3f,
                                      double floor_val,
                                      const GaleView2D<float>& inv_m2_f,
                                      const GaleView2D<uint8_t>& fmask,
                                      const FlatColLut& flut,
                                      DzGridAccessor dz, const HelmZsView& h_zs,
                                      const GaleView3D<Real>& om_mid,
                                      const GaleView3D<double>& rho_3d,
                                      const GaleView3D<Real>& rho_3f,
                                      const QBufView& q_a,
                                      const View4D<double>& rdry,
                                      const View4D<Real>& q_state,
                                      const ReferenceState::RefView& r_thb,
                                      const ReferenceState::RefView& r_pib,
                                      const ReferenceState::RefView& r_qvb,
                                      const View4D<Real>& s_thp,
                                      const View4D<Real>& s_pip,
                                      const View1D<uint8_t>& col_flags) {
    const float floor_f = static_cast<float>(floor_val);
    int need_repair = 0;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const size_t shmem = FfslScratchD2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD) +
                         FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
    Kokkos::parallel_reduce(
        "gale3d.ffsl_s6_z2_rho1s_eos_sram",
        make_gale_trans_team_policy(nty * ntx, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team, int& lneed) {
            constexpr int T = FFSL_TRANS_TILE;
            const int tx = team.league_rank() % ntx;
            const int ty = team.league_rank() / ntx;
            const int j0 = ty * T;
            const int i0 = tx * T;

            FfslScratchD2D s_rd(team.team_scratch(0), T, FFSL_TRANS_PAD);
            FfslScratchF2D s_q (team.team_scratch(0), T, FFSL_TRANS_PAD);

            if (team.team_size() == 256) {
                int thr_bad = 0;
                const int tid0    = team.team_rank();
                const int lj_g    = tid0 & 31;
                const int li_base = tid0 >> 5;
                const int li_r    = tid0 & 31;
                const int lj_base = tid0 >> 5;

                float   h1_g[4], h2_g[4], h1_r[4], h2_r[4];
                uint8_t fl_r[4], bad_arr[4] = {0u, 0u, 0u, 0u};
                double  m2_g[4];
                double  fr_prev[4] = {0.0, 0.0, 0.0, 0.0};
                float   fq_prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int r = 0; r < 4; ++r) {
                    const int jg = j0 + lj_g, ig = i0 + li_base + r * 8;
                    if (jg < ny && ig < nx) {
                        h1_g[r] = dz.h1_2d(jg, ig);
                        h2_g[r] = dz.h2_2d(jg, ig);
                        m2_g[r] = use_msf ? (1.0 / static_cast<double>(inv_m2_f(jg, ig))) : 1.0;
                    } else {
                        h1_g[r] = h2_g[r] = 0.0f;
                        m2_g[r] = 1.0;
                    }
                    const int jr = j0 + lj_base + r * 8, ir = i0 + li_r;
                    if (jr < ny && ir < nx) {
                        h1_r[r] = dz.h1_2d(jr, ir);
                        h2_r[r] = dz.h2_2d(jr, ir);
                        fl_r[r] = (fmask(jr, ir) & FLAT_IS_ZERO_H) != 0u ? 1u : 0u;
                    } else {
                        h1_r[r] = h2_r[r] = 0.0f;
                        fl_r[r] = 0u;
                    }
                }
                for (int k = 0; k < nz; ++k) {
                    for (int r = 0; r < 4; ++r) {
                        const int li_g = li_base + r * 8;
                        const int jg = j0 + lj_g, ig = i0 + li_g;
                        if (jg < ny && ig < nx) {
                            const float h1c = h1_g[r], h2c = h2_g[r];
                            auto get_dz = [&](int kk) { return dz.eval_col(h1c, h2c, kk); };
                            auto get_r  = [&](int kk) { return rho_3d(jg, ig, kk); };
                            auto get_q  = [&](int kk) { return static_cast<float>(q_a(jg, ig, kk)); };
                            double fr_cur = 0.0;
                            float  fq_cur = 0.0f;
                            if (k < nz - 1) {
                                const double dv = static_cast<double>(om_mid(jg, ig, k + 1)) * dt_z;
                                ffsl_z_face_rho64_1s32_nonneg(k + 1, nz, dv, get_dz, get_r, get_q, fr_cur, fq_cur);
                            }
                            const double dzk     = get_dz(k);
                            const double r3_k    = get_r(k);
                            if (save_rho3f) rho_3f(jg, ig, k) = static_cast<Real>(r3_k);
                            const double m_old_k = r3_k * dzk;
                            const double m_new_k = m_old_k - (fr_cur - fr_prev[r]);
                            const double m_floor = 1.0e-12 * dzk;
                            s_rd(lj_g, li_g) = m2_g[r] * (Kokkos::max(m_floor, m_new_k) / dzk);
                            const float m_old_f = static_cast<float>(m_old_k);
                            const float inv_mn  = (m_new_k > m_floor) ? (1.0f / static_cast<float>(m_new_k)) : 0.0f;
                            const float qc      = get_q(k);
                            s_q(lj_g, li_g) = Kokkos::max(
                                floor_f, (m_new_k > m_floor) ? ((m_old_f * qc - (fq_cur - fq_prev[r])) * inv_mn) : qc);
                            fr_prev[r] = fr_cur; fq_prev[r] = fq_cur;
                        }
                    }
                    team.team_barrier();
                    for (int r = 0; r < 4; ++r) {
                        const int lj_r = lj_base + r * 8;
                        const int jr = j0 + lj_r, ir = i0 + li_r;
                        if (jr < ny && ir < nx) {
                            const int gj = ng + jr, gi = ng + ir;
                            const double r_val = s_rd(lj_r, li_r);
                            const float  q_v   = s_q(lj_r, li_r);
                            rdry(e, k, jr, ir)    = r_val;
                            q_state(e, k, gj, gi) = static_cast<Real>(q_v);
                            const bool is_fl  = (fl_r[r] != 0u) && flut.valid;
                            const Real zk     = is_fl ? static_cast<Real>(flut.z_s(k)) : h_zs.eval_col(h1_r[r], h2_r[r], k);
                            const double th_t = (is_fl ? static_cast<double>(flut.thb(k)) : static_cast<double>(r_thb.eval_at_z(zk))) +
                                                static_cast<double>(s_thp(e, k, gj, gi));
                            const double pi_t = static_cast<double>(r_pib.eval_at_z(zk)) + static_cast<double>(s_pip(e, k, gj, gi));
                            const double qv_t = q_is_qv ? static_cast<double>(q_v)
                                                        : (is_fl ? static_cast<double>(flut.qvb(k)) : static_cast<double>(r_qvb.eval_at_z(zk)));
                            if (is_rho_eos_violated(r_val, th_t, pi_t, qv_t)) {
                                bad_arr[r] = 1u;
                                thr_bad    = 1;
                            }
                        }
                    }
                    team.team_barrier();
                }
                for (int r = 0; r < 4; ++r) {
                    const int jr = j0 + lj_base + r * 8, ir = i0 + li_r;
                    if (jr < ny && ir < nx) col_flags(jr * nx + ir) = bad_arr[r];
                }
                int team_bad = thr_bad;
                team.team_reduce(Kokkos::Max<int>(team_bad));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    if (team_bad) lneed = 1;
                });
            } else {
                int team_need = 0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, T * T),
                    [&](int idx, int& ln) {
                        const int lj = idx / T, li = idx - lj * T;
                        const int j = j0 + lj, i = i0 + li;
                        if (j >= ny || i >= nx) return;
                        const int gj = ng + j, gi = ng + i;
                        const float h1c  = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                        const double m2  = use_msf ? (1.0 / static_cast<double>(inv_m2_f(j, i))) : 1.0;
                        const bool is_fl = ((fmask(j, i) & FLAT_IS_ZERO_H) != 0u) && flut.valid;
                        auto get_dz = [&](int kk) { return dz.eval_col(h1c, h2c, kk); };
                        auto get_r  = [&](int kk) { return rho_3d(j, i, kk); };
                        auto get_q  = [&](int kk) { return static_cast<float>(q_a(j, i, kk)); };
                        double fr_prev = 0.0;
                        float  fq_prev = 0.0f;
                        uint8_t col_bad = 0u;
                        for (int k = 0; k < nz; ++k) {
                            double fr_cur = 0.0;
                            float  fq_cur = 0.0f;
                            if (k < nz - 1) {
                                const double dv = static_cast<double>(om_mid(j, i, k + 1)) * dt_z;
                                ffsl_z_face_rho64_1s32_nonneg(k + 1, nz, dv, get_dz, get_r, get_q, fr_cur, fq_cur);
                            }
                            const double dzk     = get_dz(k);
                            const double r3_k    = get_r(k);
                            if (save_rho3f) rho_3f(j, i, k) = static_cast<Real>(r3_k);
                            const double m_old_k = r3_k * dzk;
                            const double m_new_k = m_old_k - (fr_cur - fr_prev);
                            const double m_floor = 1.0e-12 * dzk;
                            const double r_val   = m2 * (Kokkos::max(m_floor, m_new_k) / dzk);
                            rdry(e, k, j, i)     = r_val;
                            const float m_old_f = static_cast<float>(m_old_k);
                            const float inv_mn  = (m_new_k > m_floor) ? (1.0f / static_cast<float>(m_new_k)) : 0.0f;
                            const float qc      = get_q(k);
                            const float q_v     = Kokkos::max(floor_f, (m_new_k > m_floor) ? ((m_old_f * qc - (fq_cur - fq_prev)) * inv_mn) : qc);
                            q_state(e, k, gj, gi) = static_cast<Real>(q_v);
                            fr_prev = fr_cur; fq_prev = fq_cur;
                            const Real zk     = is_fl ? static_cast<Real>(flut.z_s(k)) : h_zs.eval_col(h1c, h2c, k);
                            const double th_t = (is_fl ? static_cast<double>(flut.thb(k)) : static_cast<double>(r_thb.eval_at_z(zk))) +
                                                static_cast<double>(s_thp(e, k, gj, gi));
                            const double pi_t = static_cast<double>(r_pib.eval_at_z(zk)) + static_cast<double>(s_pip(e, k, gj, gi));
                            const double qv_t = q_is_qv ? static_cast<double>(q_v)
                                                        : (is_fl ? static_cast<double>(flut.qvb(k)) : static_cast<double>(r_qvb.eval_at_z(zk)));
                            if (is_rho_eos_violated(r_val, th_t, pi_t, qv_t)) {
                                col_bad = 1u;
                                ln      = 1;
                            }
                        }
                        col_flags(j * nx + i) = col_bad;
                    },
                    Kokkos::BOr<int>(team_need));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    if (team_need != 0) lneed = 1;
                });
            }
        },
        Kokkos::BOr<int>(need_repair));
#else
    Kokkos::parallel_reduce(
        "gale3d.ffsl_s6_z2_rho1s_eos",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i, int& lneed) {
            const int gj = ng + j, gi = ng + i;
            const float h1c  = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            const double m2  = use_msf ? (1.0 / static_cast<double>(inv_m2_f(j, i))) : 1.0;
            const bool is_fl = ((fmask(j, i) & FLAT_IS_ZERO_H) != 0u) && flut.valid;
            auto get_dz = [&](int k) { return dz.eval_col(h1c, h2c, k); };
            auto get_r  = [&](int k) { return rho_3d(j, i, k); };
            auto get_q  = [&](int k) { return static_cast<float>(q_a(j, i, k)); };

            double fr_prev = 0.0;
            float  fq_prev = 0.0f;
            uint8_t col_bad = 0u;
            for (int k = 0; k < nz; ++k) {
                double fr_cur = 0.0;
                float  fq_cur = 0.0f;
                if (k < nz - 1) {
                    const double dv = static_cast<double>(om_mid(j, i, k + 1)) * dt_z;
                    ffsl_z_face_rho64_1s32_nonneg(k + 1, nz, dv, get_dz, get_r, get_q, fr_cur, fq_cur);
                }
                const double dzk     = get_dz(k);
                const double r3_k    = get_r(k);
                if (save_rho3f) rho_3f(j, i, k) = static_cast<Real>(r3_k);
                const double m_old_k = r3_k * dzk;
                const double m_new_k = m_old_k - (fr_cur - fr_prev);
                const double m_floor = 1.0e-12 * dzk;
                const double r_val   = m2 * (Kokkos::max(m_floor, m_new_k) / dzk);
                rdry(e, k, j, i)     = r_val;
                const float m_old_f = static_cast<float>(m_old_k);
                const float inv_mn  = (m_new_k > m_floor) ? (1.0f / static_cast<float>(m_new_k)) : 0.0f;
                const float qc      = get_q(k);
                const float q_v     = Kokkos::max(floor_f, (m_new_k > m_floor) ? ((m_old_f * qc - (fq_cur - fq_prev)) * inv_mn) : qc);
                q_state(e, k, gj, gi) = static_cast<Real>(q_v);
                fr_prev = fr_cur; fq_prev = fq_cur;

                const Real zk     = is_fl ? static_cast<Real>(flut.z_s(k)) : h_zs.eval_col(h1c, h2c, k);
                const double th_t = (is_fl ? static_cast<double>(flut.thb(k)) : static_cast<double>(r_thb.eval_at_z(zk))) +
                                    static_cast<double>(s_thp(e, k, gj, gi));
                const double pi_t = static_cast<double>(r_pib.eval_at_z(zk)) + static_cast<double>(s_pip(e, k, gj, gi));
                const double qv_t = q_is_qv ? static_cast<double>(q_v)
                                            : (is_fl ? static_cast<double>(flut.qvb(k)) : static_cast<double>(r_qvb.eval_at_z(zk)));
                if (is_rho_eos_violated(r_val, th_t, pi_t, qv_t)) {
                    col_bad = 1u;
                    lneed   = 1;
                }
            }
            col_flags(j * nx + i) = col_bad;
        },
        Kokkos::BOr<int>(need_repair));
#endif
    return need_repair;
}

// =============================================================================
// FFSL-1: Bit-Exact 16x16xK Active-Tile 3x3 Moore-Halo 4-Scalar Batched Hydrometeors
//   - Zero extra VRAM: reuses member e's dead dphi_diab_ slice (rho_0f), s_xkm1 (rho_1f),
//     dead rhs_ half 0 (rho_2f), phi_adv_ (rho_3f), and State::q0..q3 as Pass 2->3 ping-pong!
//   - 100% coalesced GPU SRAM transposes across all 4 passes (5.8 KB SMEM, 0 bank conflicts)!
//   - Zero blocking host sync (no any_act parallel_reduce), reuses qcond_tile_mask_ in Z1!
//   - Mandatory Guard #1: Periodic partial-tile wrap widens dilation radius to 2!
//   - Mandatory Guard #2: Z2 runs ALL k = 0..nz-1 on any tile with (dil0|..|dil3)!=0!
// =============================================================================
template <typename DzAcc>
struct LineMassX_Right_f32 {
    RightView3DUnmanaged<float> rho;
    DzAcc dz;
    int j, k;
    ECHO_INLINE float operator()(int i) const { return rho(k, j, i) * dz.eval_f32(j, i, k); }
};

template <typename DzAcc>
struct LineMassY_Right_f32 {
    RightView3DUnmanaged<float> rho;
    DzAcc dz;
    int i, k;
    ECHO_INLINE float operator()(int j) const { return rho(k, j, i) * dz.eval_f32(j, i, k); }
};

template <typename QView = View4D<Real>>
struct LineValX_StateMasked_f32 {
    QView            q;
    View2D<uint64_t> mask_in;
    uint64_t         kbit;
    int              e, ng, j, ty, k;
    ECHO_INLINE float operator()(int i) const {
        if ((mask_in(ty, i / TILE_N) & kbit) == 0ULL) return 0.0f;
        return static_cast<float>(q(e, k, ng + j, ng + i));
    }
};

template <typename QView = View4D<Real>>
struct LineValY_StateMasked_f32 {
    QView            q;
    View2D<uint64_t> mask_in;
    uint64_t         kbit;
    int              e, ng, i, tx, k;
    ECHO_INLINE float operator()(int j) const {
        if ((mask_in(j / TILE_N, tx) & kbit) == 0ULL) return 0.0f;
        return static_cast<float>(q(e, k, ng + j, ng + i));
    }
};

// Coalesced 32x33 SRAM transpose: GaleLayout FP64 rho_2d -> LayoutRight FP32 rho_2f (aliased in freed rhs_!)
void transpose_rho2d_to_rho2f_right_dev(int ny, int nx, int nz,
                                        const GaleView3D<double>& rho_2d,
                                        const RightView3DUnmanaged<float>& rho_2f) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const size_t shmem = FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
    Kokkos::parallel_for(
        "gale3d.transpose_rho2d_to_f32_right",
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
            const int jcnt = Kokkos::min(int(T), ny - j0);
            const int icnt = Kokkos::min(int(T), nx - i0);
            FfslScratchF2D s_r(team.team_scratch(0), T, FFSL_TRANS_PAD);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                const int lj = idx & 31;
                const int li = idx >> 5;
                if (lj < jcnt && li < icnt) {
                    s_r(lj, li) = static_cast<float>(rho_2d(j0 + lj, i0 + li, k));
                }
            });
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                const int lj = idx >> 5;
                const int li = idx & 31;
                if (lj < jcnt && li < icnt) {
                    rho_2f(k, j0 + lj, i0 + li) = s_r(lj, li);
                }
            });
        });
#else
    Kokkos::parallel_for(
        "gale3d.transpose_rho2d_to_f32_right",
        make_policy_3d({0, 0, 0}, {nz, ny, nx}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            rho_2f(k, j, i) = static_cast<float>(rho_2d(j, i, k));
        });
#endif
}

// Separable 1D dilation for 4 hydrometeor active-tile masks (ZERO blocking host sync!)
void dilate_hydro_masks_4_1d_dev(int nt_y, int nt_x, int ny, int nx,
                                 bool along_x, bool per_dir,
                                 const View2D<uint64_t>& in0,  const View2D<uint64_t>& in1,
                                 const View2D<uint64_t>& in2,  const View2D<uint64_t>& in3,
                                 const View2D<uint64_t>& out0, const View2D<uint64_t>& out1,
                                 const View2D<uint64_t>& out2, const View2D<uint64_t>& out3) {
    const int n_dir   = along_x ? nx : ny;
    const int nt_dir  = along_x ? nt_x : nt_y;
    const int rem     = n_dir % TILE_N;
    const int rad     = (per_dir && rem != 0 && rem < 10) ? 2 : 1;
    const bool all_or = per_dir && (nt_dir <= 2 * rad + 1);

    Kokkos::parallel_for(
        "gale3d.ffsl_hydro_dilate_4_1d",
        make_gale_policy_2d(nt_y, nt_x),
        KOKKOS_LAMBDA(int ty, int tx) {
            uint64_t m0 = 0ULL, m1 = 0ULL, m2 = 0ULL, m3 = 0ULL;
            if (along_x) {
                if (all_or) {
                    for (int t = 0; t < nt_x; ++t) {
                        m0 |= in0(ty, t); m1 |= in1(ty, t);
                        m2 |= in2(ty, t); m3 |= in3(ty, t);
                    }
                } else {
                    for (int d = -rad; d <= rad; ++d) {
                        int t = tx + d;
                        if (per_dir) { t %= nt_x; if (t < 0) t += nt_x; }
                        else if (t < 0 || t >= nt_x) continue;
                        m0 |= in0(ty, t); m1 |= in1(ty, t);
                        m2 |= in2(ty, t); m3 |= in3(ty, t);
                    }
                }
            } else {
                if (all_or) {
                    for (int t = 0; t < nt_y; ++t) {
                        m0 |= in0(t, tx); m1 |= in1(t, tx);
                        m2 |= in2(t, tx); m3 |= in3(t, tx);
                    }
                } else {
                    for (int d = -rad; d <= rad; ++d) {
                        int t = ty + d;
                        if (per_dir) { t %= nt_y; if (t < 0) t += nt_y; }
                        else if (t < 0 || t >= nt_y) continue;
                        m0 |= in0(t, tx); m1 |= in1(t, tx);
                        m2 |= in2(t, tx); m3 |= in3(t, tx);
                    }
                }
            }
            out0(ty, tx) = m0; out1(ty, tx) = m1;
            out2(ty, tx) = m2; out3(ty, tx) = m3;
        });
}

template <typename QS>
KOKKOS_INLINE_FUNCTION
float bf16_ceil_cap(float x) {
    if (x <= 0.0f) return 0.0f;
    QS q(x);
    if constexpr (sizeof(QS) == sizeof(BFloat16)) {
        if (static_cast<float>(q) < x && q.bits < 0x7f7fu) {
            q.bits = static_cast<uint16_t>(q.bits + 1u);
        }
    }
    return static_cast<float>(q);
}

// Conservative 16x16 tile BF16 quantization (FFSL-6):
//   - Preserves [0, ceil_bf16(v_max)] <= M_prev (strict discrete max-principle, zero dry-cell pollution)
//   - Error-diffuses mass quantization residual across wet cells in the tile, then applies 2-pass
//     smallest-wet-cell refinement (shrinks leftover residual by ~(2^-8)^2 = 65536x -> ~1e-7!).
//   - Compiles away completely when StorageReal == float (0-ULP bit-identical BF16=OFF).
template <typename QS>
KOKKOS_INLINE_FUNCTION
float quantize_tile_bf16_conservative(int jcnt, int icnt,
                                      const FfslScratchF2D& s_q,
                                      const FfslScratchF2D& s_m,
                                      float err_in,
                                      int& out_last_lj, int& out_last_li, float& out_last_m) {
    constexpr float q_act = 1.0e-9f;
    float v_max = 0.0f;
    int n_wet = 0;
    for (int lj = 0; lj < jcnt; ++lj) {
        for (int li = 0; li < icnt; ++li) {
            const float v = s_q(lj, li);
            if (v > q_act) {
                if (v > v_max) v_max = v;
                ++n_wet;
            }
        }
    }
    if (n_wet == 0) return err_in;

    const float v_cap = bf16_ceil_cap<QS>(v_max);
    float err = err_in;
    for (int lj = 0; lj < jcnt; ++lj) {
        for (int li = 0; li < icnt; ++li) {
            const float v = s_q(lj, li);
            if (v <= q_act) continue;
            const float m = s_m(lj, li);
            const float v_hi = Kokkos::min(v_cap, 2.0f * v);
            const float v_adj = (m > 0.0f)
                ? Kokkos::min(v_hi, Kokkos::max(0.0f, v + err / m))
                : v;
            const QS qs(v_adj);
            const float qf = static_cast<float>(qs);
            s_q(lj, li) = qf;
            err += m * (v - qf);
            out_last_lj = lj;
            out_last_li = li;
            out_last_m  = m;
        }
    }

    for (int rep = 0; rep < 2 && err != 0.0f; ++rep) {
        int best_lj = -1, best_li = -1;
        float best_val = 1.0e30f;
        for (int lj = 0; lj < jcnt; ++lj) {
            for (int li = 0; li < icnt; ++li) {
                const float qf = s_q(lj, li);
                if (qf <= q_act) continue;
                const float m = s_m(lj, li);
                if (m <= 0.0f) continue;
                const float v_hi = Kokkos::min(v_cap, 2.0f * qf);
                const float v_cand = qf + err / m;
                if (v_cand >= 0.0f && v_cand <= v_hi && v_cand < best_val) {
                    best_val = v_cand;
                    best_lj  = lj;
                    best_li  = li;
                }
            }
        }
        if (best_lj < 0) break;
        const float qf_old = s_q(best_lj, best_li);
        const float m_b    = s_m(best_lj, best_li);
        const QS qs_new(best_val);
        const float qf_new = static_cast<float>(qs_new);
        if (qf_new == qf_old) break;
        s_q(best_lj, best_li) = qf_new;
        err += m_b * (qf_old - qf_new);
        out_last_lj = best_lj;
        out_last_li = best_li;
        out_last_m  = m_b;
    }
    return err;
}

// FFSL-1 Pass 2 (xy_first=true): 16x16 active-tile 4-scalar X sweep (GaleLayout b0..b3 -> LayoutRight state)
template <typename B0View, typename B1View, typename B2View, typename B3View, typename QView>
void ffsl_sweep_x_4s_g2s_tiled_dev(int e, int ny, int nx, int nz, int ng,
                                   int nt_y, int nt_x, double dx, double dt, bool per_x,
                                   bool use_msf, const GaleView2D<float>& im2f,
                                   const View4D<double>& rdry,
                                   DzGridAccessor dz, VelViewXAccessor u_vel,
                                   const GaleView3D<float>& rho_in,
                                   const View2D<uint64_t>& in_m0,  const View2D<uint64_t>& in_m1,
                                   const View2D<uint64_t>& in_m2,  const View2D<uint64_t>& in_m3,
                                   const View2D<uint64_t>& out_m0, const View2D<uint64_t>& out_m1,
                                   const View2D<uint64_t>& out_m2, const View2D<uint64_t>& out_m3,
                                   const B0View& b0, const B1View& b1, const B2View& b2, const B3View& b3,
                                   const QView& s0, const QView& s1,
                                   const QView& s2, const QView& s3,
                                   const View4D<Real>& qv_state, uint32_t mass_mask) {
    using QS = typename QView::non_const_value_type;
    const float dt_inv_dx = static_cast<float>(dt / dx);
    const int n_teams     = nz * nt_y * nt_x;
    const size_t shmem    = 5 * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1);
    Kokkos::parallel_for(
        "gale3d.ffsl_x_4s_g2s_tiled",
        make_gale_trans_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            const int rank = team.league_rank();
            const int tx   = rank % nt_x;
            const int rem  = rank / nt_x;
            const int ty   = rem % nt_y;
            const int k    = rem / nt_y;
            const uint64_t kbit = tile_k_bit(k);
            const bool a0 = (out_m0(ty, tx) & kbit) != 0ULL;
            const bool a1 = (out_m1(ty, tx) & kbit) != 0ULL;
            const bool a2 = (out_m2(ty, tx) & kbit) != 0ULL;
            const bool a3 = (out_m3(ty, tx) & kbit) != 0ULL;
            if (!a0 && !a1 && !a2 && !a3) return;

            const int j0   = ty * TILE_N;
            const int i0   = tx * TILE_N;
            const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
            const int icnt = Kokkos::min(int(TILE_N), nx - i0);

            FfslScratchF2D s_fr (team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq0(team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq1(team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq2(team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq3(team.team_scratch(0), TILE_N, TILE_N + 1);

            if (team.team_size() == TILE_N * TILE_N) {
                const int tid = team.team_rank();
                const int lj  = tid & 15;
                const int li  = tid >> 4;
                const bool ok = (lj < jcnt && li < icnt);
                if (ok) {
                    const int j = j0 + lj, i = i0 + li;
                    const LineMassX_f32<GaleView3D<float>, DzGridAccessor> get_m{rho_in, dz, j, k};
                    const LineValX_Masked_f32<B0View> get_q0{b0, in_m0, kbit, j, ty, k};
                    const LineValX_Masked_f32<B1View> get_q1{b1, in_m1, kbit, j, ty, k};
                    const LineValX_Masked_f32<B2View> get_q2{b2, in_m2, kbit, j, ty, k};
                    const LineValX_Masked_f32<B3View> get_q3{b3, in_m3, kbit, j, ty, k};
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                    float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                    ffsl_face_flux_4s_f32(i, cfl, nx, per_x, a0, a1, a2, a3,
                                          get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                    s_fr(lj, li) = fr; s_fq0(lj, li) = fq0; s_fq1(lj, li) = fq1; s_fq2(lj, li) = fq2; s_fq3(lj, li) = fq3;
                    if (li == icnt - 1) {
                        const float cfl_e = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i + 1, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                        float fre = 0.0f, fq0e = 0.0f, fq1e = 0.0f, fq2e = 0.0f, fq3e = 0.0f;
                        ffsl_face_flux_4s_f32(i + 1, cfl_e, nx, per_x, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, fre, fq0e, fq1e, fq2e, fq3e);
                        s_fr(lj, icnt) = fre; s_fq0(lj, icnt) = fq0e; s_fq1(lj, icnt) = fq1e;
                        s_fq2(lj, icnt) = fq2e; s_fq3(lj, icnt) = fq3e;
                    }
                }
                team.team_barrier();

                float qn0 = 0.0f, qn1 = 0.0f, qn2 = 0.0f, qn3 = 0.0f;
                float m_cell_c = 0.0f;
                if (ok) {
                    const int j = j0 + lj, i = i0 + li;
                    const float dzk     = dz.eval_f32(j, i, k);
                    const float m_old   = rho_in(j, i, k) * dzk;
                    const float m_new   = m_old - (s_fr(lj, li + 1) - s_fr(lj, li));
                    const float m_floor = 1.0e-12f * dzk;
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                    const bool  use_inv = (m_new > m_floor);
                    m_cell_c = Kokkos::max(m_floor, m_new);
                    if (a0) {
                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b0(j, i, k)) : 0.0f;
                        qn0 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj, li + 1) - s_fq0(lj, li))) * inv_mn) : qc);
                    }
                    if (a1) {
                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b1(j, i, k)) : 0.0f;
                        qn1 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj, li + 1) - s_fq1(lj, li))) * inv_mn) : qc);
                    }
                    if (a2) {
                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b2(j, i, k)) : 0.0f;
                        qn2 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj, li + 1) - s_fq2(lj, li))) * inv_mn) : qc);
                    }
                    if (a3) {
                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b3(j, i, k)) : 0.0f;
                        qn3 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj, li + 1) - s_fq3(lj, li))) * inv_mn) : qc);
                    }
                }
                team.team_barrier();
                if (ok) {
                    s_fr(lj, li) = m_cell_c;
                    if (a0) s_fq0(lj, li) = qn0;
                    if (a1) s_fq1(lj, li) = qn1;
                    if (a2) s_fq2(lj, li) = qn2;
                    if (a3) s_fq3(lj, li) = qn3;
                }
                team.team_barrier();
                {
                    const auto& qv_s   = qv_state;
                    const auto& rd_v   = rdry;
                    const auto& im2_v  = im2f;
                    const bool  msf_on = use_msf;
                    const uint32_t mm  = mass_mask;
                    (void)qv_s; (void)rd_v; (void)im2_v; (void)msf_on; (void)mm;
                    if constexpr (sizeof(QS) < sizeof(float)) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            if (a0 && (mm & 1u)) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f;
                                const float err = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_fq0, s_fr, 0.0f, lj_l, li_l, m_l);
                                if (err != 0.0f && lj_l >= 0) {
                                    const int jw = j0 + lj_l, iw = i0 + li_l;
                                    const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                                    if (m_fin > 1.0e-12f) {
                                        const float qv_old = static_cast<float>(qv_s(e, k, ng + jw, ng + iw));
                                        const float dq_v = err / m_fin;
                                        if (qv_old + dq_v >= 0.0f) qv_s(e, k, ng + jw, ng + iw) = static_cast<Real>(qv_old + dq_v);
                                    }
                                }
                            }
                            if (a2 && (mm & 4u)) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f;
                                const float err = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_fq2, s_fr, 0.0f, lj_l, li_l, m_l);
                                if (err != 0.0f && lj_l >= 0) {
                                    const int jw = j0 + lj_l, iw = i0 + li_l;
                                    const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                                    if (m_fin > 1.0e-12f) {
                                        const float qv_old = static_cast<float>(qv_s(e, k, ng + jw, ng + iw));
                                        const float dq_v = err / m_fin;
                                        if (qv_old + dq_v >= 0.0f) qv_s(e, k, ng + jw, ng + iw) = static_cast<Real>(qv_old + dq_v);
                                    }
                                }
                            }
                        });
                        team.team_barrier();
                    }
                }
                const int li_w = tid & 15;
                const int lj_w = tid >> 4;
                if (lj_w < jcnt && li_w < icnt) {
                    const int gj = ng + j0 + lj_w, gi = ng + i0 + li_w;
                    if (a0) s0(e, k, gj, gi) = QS(s_fq0(lj_w, li_w));
                    if (a1) s1(e, k, gj, gi) = QS(s_fq1(lj_w, li_w));
                    if (a2) s2(e, k, gj, gi) = QS(s_fq2(lj_w, li_w));
                    if (a3) s3(e, k, gj, gi) = QS(s_fq3(lj_w, li_w));
                }
            } else {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx >> 4, li = idx & 15;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j = j0 + lj, i = i0 + li;
                    const LineMassX_f32<GaleView3D<float>, DzGridAccessor> get_m{rho_in, dz, j, k};
                    const LineValX_Masked_f32<B0View> get_q0{b0, in_m0, kbit, j, ty, k};
                    const LineValX_Masked_f32<B1View> get_q1{b1, in_m1, kbit, j, ty, k};
                    const LineValX_Masked_f32<B2View> get_q2{b2, in_m2, kbit, j, ty, k};
                    const LineValX_Masked_f32<B3View> get_q3{b3, in_m3, kbit, j, ty, k};
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                    float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                    ffsl_face_flux_4s_f32(i, cfl, nx, per_x, a0, a1, a2, a3,
                                          get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                    s_fr(lj, li) = fr; s_fq0(lj, li) = fq0; s_fq1(lj, li) = fq1; s_fq2(lj, li) = fq2; s_fq3(lj, li) = fq3;
                    if (li == icnt - 1) {
                        const float cfl_e = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i + 1, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                        float fre = 0.0f, fq0e = 0.0f, fq1e = 0.0f, fq2e = 0.0f, fq3e = 0.0f;
                        ffsl_face_flux_4s_f32(i + 1, cfl_e, nx, per_x, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, fre, fq0e, fq1e, fq2e, fq3e);
                        s_fr(lj, icnt) = fre; s_fq0(lj, icnt) = fq0e; s_fq1(lj, icnt) = fq1e;
                        s_fq2(lj, icnt) = fq2e; s_fq3(lj, icnt) = fq3e;
                    }
                });
                team.team_barrier();
                {
                    const auto& qv_s   = qv_state;
                    const auto& rd_v   = rdry;
                    const auto& im2_v  = im2f;
                    const bool  msf_on = use_msf;
                    const uint32_t mm  = mass_mask;
                    (void)qv_s; (void)rd_v; (void)im2_v; (void)msf_on; (void)mm;
                    if constexpr (sizeof(QS) < sizeof(float)) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            // Forward li = 0..icnt-1 updates s_fr/s_fq0..3 in-place safely (reads li+1 before overwriting li)
                            for (int lj = 0; lj < jcnt; ++lj) {
                                const int j = j0 + lj;
                                for (int li = 0; li < icnt; ++li) {
                                    const int i = i0 + li;
                                    const float dzk     = dz.eval_f32(j, i, k);
                                    const float m_old   = rho_in(j, i, k) * dzk;
                                    const float m_new   = m_old - (s_fr(lj, li + 1) - s_fr(lj, li));
                                    const float m_floor = 1.0e-12f * dzk;
                                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                                    const bool  use_inv = (m_new > m_floor);
                                    s_fr(lj, li) = Kokkos::max(m_floor, m_new);
                                    if (a0) {
                                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b0(j, i, k)) : 0.0f;
                                        s_fq0(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj, li + 1) - s_fq0(lj, li))) * inv_mn) : qc);
                                    }
                                    if (a1) {
                                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b1(j, i, k)) : 0.0f;
                                        s_fq1(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj, li + 1) - s_fq1(lj, li))) * inv_mn) : qc);
                                    }
                                    if (a2) {
                                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b2(j, i, k)) : 0.0f;
                                        s_fq2(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj, li + 1) - s_fq2(lj, li))) * inv_mn) : qc);
                                    }
                                    if (a3) {
                                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b3(j, i, k)) : 0.0f;
                                        s_fq3(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj, li + 1) - s_fq3(lj, li))) * inv_mn) : qc);
                                    }
                                }
                            }
                            if (a0 && (mm & 1u)) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f;
                                const float err = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_fq0, s_fr, 0.0f, lj_l, li_l, m_l);
                                if (err != 0.0f && lj_l >= 0) {
                                    const int jw = j0 + lj_l, iw = i0 + li_l;
                                    const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                                    if (m_fin > 1.0e-12f) {
                                        const float qv_old = static_cast<float>(qv_s(e, k, ng + jw, ng + iw));
                                        const float dq_v = err / m_fin;
                                        if (qv_old + dq_v >= 0.0f) qv_s(e, k, ng + jw, ng + iw) = static_cast<Real>(qv_old + dq_v);
                                    }
                                }
                            }
                            if (a2 && (mm & 4u)) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f;
                                const float err = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_fq2, s_fr, 0.0f, lj_l, li_l, m_l);
                                if (err != 0.0f && lj_l >= 0) {
                                    const int jw = j0 + lj_l, iw = i0 + li_l;
                                    const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                                    if (m_fin > 1.0e-12f) {
                                        const float qv_old = static_cast<float>(qv_s(e, k, ng + jw, ng + iw));
                                        const float dq_v = err / m_fin;
                                        if (qv_old + dq_v >= 0.0f) qv_s(e, k, ng + jw, ng + iw) = static_cast<Real>(qv_old + dq_v);
                                    }
                                }
                            }
                        });
                        team.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                            const int lj = idx >> 4, li = idx & 15;
                            if (lj >= jcnt || li >= icnt) return;
                            const int gj = ng + j0 + lj, gi = ng + i0 + li;
                            if (a0) s0(e, k, gj, gi) = QS(s_fq0(lj, li));
                            if (a1) s1(e, k, gj, gi) = QS(s_fq1(lj, li));
                            if (a2) s2(e, k, gj, gi) = QS(s_fq2(lj, li));
                            if (a3) s3(e, k, gj, gi) = QS(s_fq3(lj, li));
                        });
                    } else {
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                            const int lj = idx >> 4, li = idx & 15;
                            if (lj >= jcnt || li >= icnt) return;
                            const int j = j0 + lj, i = i0 + li;
                            const int gj = ng + j, gi = ng + i;
                            const float dzk     = dz.eval_f32(j, i, k);
                            const float m_old   = rho_in(j, i, k) * dzk;
                            const float m_new   = m_old - (s_fr(lj, li + 1) - s_fr(lj, li));
                            const float m_floor = 1.0e-12f * dzk;
                            const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                            const bool  use_inv = (m_new > m_floor);
                            if (a0) {
                                const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b0(j, i, k)) : 0.0f;
                                s0(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj, li + 1) - s_fq0(lj, li))) * inv_mn) : qc));
                            }
                            if (a1) {
                                const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b1(j, i, k)) : 0.0f;
                                s1(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj, li + 1) - s_fq1(lj, li))) * inv_mn) : qc));
                            }
                            if (a2) {
                                const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b2(j, i, k)) : 0.0f;
                                s2(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj, li + 1) - s_fq2(lj, li))) * inv_mn) : qc));
                            }
                            if (a3) {
                                const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b3(j, i, k)) : 0.0f;
                                s3(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj, li + 1) - s_fq3(lj, li))) * inv_mn) : qc));
                            }
                        });
                    }
                }
            }
        });
}

// FFSL-1 Pass 3 (xy_first=false): 16x16 active-tile 4-scalar X sweep (LayoutRight state -> GaleLayout b0..b3)
template <typename B0View, typename B1View, typename B2View, typename B3View, typename QView>
void ffsl_sweep_x_4s_s2g_tiled_dev(int e, int ny, int nx, int nz, int ng,
                                   int nt_y, int nt_x, double dx, double dt, bool per_x,
                                   DzGridAccessor dz, VelViewXAccessor u_vel,
                                   const RightView3DUnmanaged<float>& rho_in,
                                   const View2D<uint64_t>& in_m0,  const View2D<uint64_t>& in_m1,
                                   const View2D<uint64_t>& in_m2,  const View2D<uint64_t>& in_m3,
                                   const View2D<uint64_t>& out_m0, const View2D<uint64_t>& out_m1,
                                   const View2D<uint64_t>& out_m2, const View2D<uint64_t>& out_m3,
                                   const QView& s0, const QView& s1,
                                   const QView& s2, const QView& s3,
                                   const B0View& b0, const B1View& b1, const B2View& b2, const B3View& b3) {
    using B0T = typename B0View::non_const_value_type;
    using B1T = typename B1View::non_const_value_type;
    using B2T = typename B2View::non_const_value_type;
    using B3T = typename B3View::non_const_value_type;
    const float dt_inv_dx = static_cast<float>(dt / dx);
    const int n_teams     = nz * nt_y * nt_x;
    const size_t shmem    = 5 * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1);
    Kokkos::parallel_for(
        "gale3d.ffsl_x_4s_s2g_tiled",
        make_gale_trans_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            const int rank = team.league_rank();
            const int tx   = rank % nt_x;
            const int rem  = rank / nt_x;
            const int ty   = rem % nt_y;
            const int k    = rem / nt_y;
            const uint64_t kbit = tile_k_bit(k);
            const bool a0 = (out_m0(ty, tx) & kbit) != 0ULL;
            const bool a1 = (out_m1(ty, tx) & kbit) != 0ULL;
            const bool a2 = (out_m2(ty, tx) & kbit) != 0ULL;
            const bool a3 = (out_m3(ty, tx) & kbit) != 0ULL;
            if (!a0 && !a1 && !a2 && !a3) return;

            const int j0   = ty * TILE_N;
            const int i0   = tx * TILE_N;
            const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
            const int icnt = Kokkos::min(int(TILE_N), nx - i0);

            FfslScratchF2D s_fr (team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq0(team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq1(team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq2(team.team_scratch(0), TILE_N, TILE_N + 1);
            FfslScratchF2D s_fq3(team.team_scratch(0), TILE_N, TILE_N + 1);

            if (team.team_size() == TILE_N * TILE_N) {
                const int tid = team.team_rank();
                const int li  = tid & 15;
                const int lj  = tid >> 4;
                const bool ok = (lj < jcnt && li < icnt);
                if (ok) {
                    const int j = j0 + lj, i = i0 + li;
                    const LineMassX_Right_f32<DzGridAccessor> get_m{rho_in, dz, j, k};
                    const LineValX_StateMasked_f32<QView> get_q0{s0, in_m0, kbit, e, ng, j, ty, k};
                    const LineValX_StateMasked_f32<QView> get_q1{s1, in_m1, kbit, e, ng, j, ty, k};
                    const LineValX_StateMasked_f32<QView> get_q2{s2, in_m2, kbit, e, ng, j, ty, k};
                    const LineValX_StateMasked_f32<QView> get_q3{s3, in_m3, kbit, e, ng, j, ty, k};
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                    float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                    ffsl_face_flux_4s_f32(i, cfl, nx, per_x, a0, a1, a2, a3,
                                          get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                    s_fr(lj, li) = fr; s_fq0(lj, li) = fq0; s_fq1(lj, li) = fq1; s_fq2(lj, li) = fq2; s_fq3(lj, li) = fq3;
                    if (li == icnt - 1) {
                        const float cfl_e = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i + 1, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                        float fre = 0.0f, fq0e = 0.0f, fq1e = 0.0f, fq2e = 0.0f, fq3e = 0.0f;
                        ffsl_face_flux_4s_f32(i + 1, cfl_e, nx, per_x, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, fre, fq0e, fq1e, fq2e, fq3e);
                        s_fr(lj, icnt) = fre; s_fq0(lj, icnt) = fq0e; s_fq1(lj, icnt) = fq1e;
                        s_fq2(lj, icnt) = fq2e; s_fq3(lj, icnt) = fq3e;
                    }
                }
                team.team_barrier();

                float qn0 = 0.0f, qn1 = 0.0f, qn2 = 0.0f, qn3 = 0.0f;
                if (ok) {
                    const int j = j0 + lj, i = i0 + li;
                    const int gj = ng + j, gi = ng + i;
                    const float dzk     = dz.eval_f32(j, i, k);
                    const float m_old   = rho_in(k, j, i) * dzk;
                    const float m_new   = m_old - (s_fr(lj, li + 1) - s_fr(lj, li));
                    const float m_floor = 1.0e-12f * dzk;
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                    const bool  use_inv = (m_new > m_floor);
                    if (a0) {
                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s0(e, k, gj, gi)) : 0.0f;
                        qn0 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj, li + 1) - s_fq0(lj, li))) * inv_mn) : qc);
                    }
                    if (a1) {
                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s1(e, k, gj, gi)) : 0.0f;
                        qn1 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj, li + 1) - s_fq1(lj, li))) * inv_mn) : qc);
                    }
                    if (a2) {
                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s2(e, k, gj, gi)) : 0.0f;
                        qn2 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj, li + 1) - s_fq2(lj, li))) * inv_mn) : qc);
                    }
                    if (a3) {
                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s3(e, k, gj, gi)) : 0.0f;
                        qn3 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj, li + 1) - s_fq3(lj, li))) * inv_mn) : qc);
                    }
                }
                team.team_barrier();
                if (ok) {
                    if (a0) s_fq0(lj, li) = qn0;
                    if (a1) s_fq1(lj, li) = qn1;
                    if (a2) s_fq2(lj, li) = qn2;
                    if (a3) s_fq3(lj, li) = qn3;
                }
                team.team_barrier();
                const int lj_w = tid & 15;
                const int li_w = tid >> 4;
                if (lj_w < jcnt && li_w < icnt) {
                    const int jw = j0 + lj_w, iw = i0 + li_w;
                    if (a0) b0(jw, iw, k) = static_cast<B0T>(s_fq0(lj_w, li_w));
                    if (a1) b1(jw, iw, k) = static_cast<B1T>(s_fq1(lj_w, li_w));
                    if (a2) b2(jw, iw, k) = static_cast<B2T>(s_fq2(lj_w, li_w));
                    if (a3) b3(jw, iw, k) = static_cast<B3T>(s_fq3(lj_w, li_w));
                }
            } else {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx >> 4, li = idx & 15;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j = j0 + lj, i = i0 + li;
                    const LineMassX_Right_f32<DzGridAccessor> get_m{rho_in, dz, j, k};
                    const LineValX_StateMasked_f32<QView> get_q0{s0, in_m0, kbit, e, ng, j, ty, k};
                    const LineValX_StateMasked_f32<QView> get_q1{s1, in_m1, kbit, e, ng, j, ty, k};
                    const LineValX_StateMasked_f32<QView> get_q2{s2, in_m2, kbit, e, ng, j, ty, k};
                    const LineValX_StateMasked_f32<QView> get_q3{s3, in_m3, kbit, e, ng, j, ty, k};
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                    float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                    ffsl_face_flux_4s_f32(i, cfl, nx, per_x, a0, a1, a2, a3,
                                          get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                    s_fr(lj, li) = fr; s_fq0(lj, li) = fq0; s_fq1(lj, li) = fq1; s_fq2(lj, li) = fq2; s_fq3(lj, li) = fq3;
                    if (li == icnt - 1) {
                        const float cfl_e = clamp_ffsl_cfl_f32(ffsl_vel_x_f32(u_vel, j, i + 1, k, nx, ny, per_x, VelMode::Cell) * dt_inv_dx);
                        float fre = 0.0f, fq0e = 0.0f, fq1e = 0.0f, fq2e = 0.0f, fq3e = 0.0f;
                        ffsl_face_flux_4s_f32(i + 1, cfl_e, nx, per_x, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, fre, fq0e, fq1e, fq2e, fq3e);
                        s_fr(lj, icnt) = fre; s_fq0(lj, icnt) = fq0e; s_fq1(lj, icnt) = fq1e;
                        s_fq2(lj, icnt) = fq2e; s_fq3(lj, icnt) = fq3e;
                    }
                });
                team.team_barrier();
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx >> 4, li = idx & 15;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j = j0 + lj, i = i0 + li;
                    const int gj = ng + j, gi = ng + i;
                    const float dzk     = dz.eval_f32(j, i, k);
                    const float m_old   = rho_in(k, j, i) * dzk;
                    const float m_new   = m_old - (s_fr(lj, li + 1) - s_fr(lj, li));
                    const float m_floor = 1.0e-12f * dzk;
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                    const bool  use_inv = (m_new > m_floor);
                    if (a0) {
                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s0(e, k, gj, gi)) : 0.0f;
                        b0(j, i, k) = static_cast<B0T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj, li + 1) - s_fq0(lj, li))) * inv_mn) : qc));
                    }
                    if (a1) {
                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s1(e, k, gj, gi)) : 0.0f;
                        b1(j, i, k) = static_cast<B1T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj, li + 1) - s_fq1(lj, li))) * inv_mn) : qc));
                    }
                    if (a2) {
                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s2(e, k, gj, gi)) : 0.0f;
                        b2(j, i, k) = static_cast<B2T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj, li + 1) - s_fq2(lj, li))) * inv_mn) : qc));
                    }
                    if (a3) {
                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s3(e, k, gj, gi)) : 0.0f;
                        b3(j, i, k) = static_cast<B3T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj, li + 1) - s_fq3(lj, li))) * inv_mn) : qc));
                    }
                });
            }
        });
}

// FFSL-1 Pass 2 (xy_first=false): 16x16 active-tile 4-scalar Y sweep (GaleLayout b0..b3 -> LayoutRight state)
template <typename B0View, typename B1View, typename B2View, typename B3View, typename QView>
void ffsl_sweep_y_4s_g2s_tiled_dev(int e, int ny, int nx, int nz, int ng,
                                   int nt_y, int nt_x, double dy, double dt, bool per_y,
                                   bool use_msf, const GaleView2D<float>& im2f,
                                   const View4D<double>& rdry,
                                   DzGridAccessor dz, VelViewYAccessor v_vel,
                                   const GaleView3D<float>& rho_in,
                                   const View2D<uint64_t>& in_m0,  const View2D<uint64_t>& in_m1,
                                   const View2D<uint64_t>& in_m2,  const View2D<uint64_t>& in_m3,
                                   const View2D<uint64_t>& out_m0, const View2D<uint64_t>& out_m1,
                                   const View2D<uint64_t>& out_m2, const View2D<uint64_t>& out_m3,
                                   const B0View& b0, const B1View& b1, const B2View& b2, const B3View& b3,
                                   const QView& s0, const QView& s1,
                                   const QView& s2, const QView& s3,
                                   const View4D<Real>& qv_state, uint32_t mass_mask) {
    using QS = typename QView::non_const_value_type;
    const float dt_inv_dy = static_cast<float>(dt / dy);
    const int n_teams     = nz * nt_y * nt_x;
    const size_t shmem    = 5 * FfslScratchF2D::shmem_size(TILE_N + 1, TILE_N + 1);
    Kokkos::parallel_for(
        "gale3d.ffsl_y_4s_g2s_tiled",
        make_gale_trans_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            const int rank = team.league_rank();
            const int tx   = rank % nt_x;
            const int rem  = rank / nt_x;
            const int ty   = rem % nt_y;
            const int k    = rem / nt_y;
            const uint64_t kbit = tile_k_bit(k);
            const bool a0 = (out_m0(ty, tx) & kbit) != 0ULL;
            const bool a1 = (out_m1(ty, tx) & kbit) != 0ULL;
            const bool a2 = (out_m2(ty, tx) & kbit) != 0ULL;
            const bool a3 = (out_m3(ty, tx) & kbit) != 0ULL;
            if (!a0 && !a1 && !a2 && !a3) return;

            const int j0   = ty * TILE_N;
            const int i0   = tx * TILE_N;
            const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
            const int icnt = Kokkos::min(int(TILE_N), nx - i0);

            FfslScratchF2D s_fr (team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq0(team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq1(team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq2(team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq3(team.team_scratch(0), TILE_N + 1, TILE_N + 1);

            if (team.team_size() == TILE_N * TILE_N) {
                const int tid = team.team_rank();
                const int lj  = tid & 15;
                const int li  = tid >> 4;
                const bool ok = (lj < jcnt && li < icnt);
                if (ok) {
                    const int j = j0 + lj, i = i0 + li;
                    const LineMassY_f32<GaleView3D<float>, DzGridAccessor> get_m{rho_in, dz, i, k};
                    const LineValY_Masked_f32<B0View> get_q0{b0, in_m0, kbit, i, tx, k};
                    const LineValY_Masked_f32<B1View> get_q1{b1, in_m1, kbit, i, tx, k};
                    const LineValY_Masked_f32<B2View> get_q2{b2, in_m2, kbit, i, tx, k};
                    const LineValY_Masked_f32<B3View> get_q3{b3, in_m3, kbit, i, tx, k};
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                    float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                    ffsl_face_flux_4s_f32(j, cfl, ny, per_y, a0, a1, a2, a3,
                                          get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                    s_fr(lj, li) = fr; s_fq0(lj, li) = fq0; s_fq1(lj, li) = fq1; s_fq2(lj, li) = fq2; s_fq3(lj, li) = fq3;
                    if (lj == jcnt - 1) {
                        const float cfl_n = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j + 1, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                        float frn = 0.0f, fq0n = 0.0f, fq1n = 0.0f, fq2n = 0.0f, fq3n = 0.0f;
                        ffsl_face_flux_4s_f32(j + 1, cfl_n, ny, per_y, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, frn, fq0n, fq1n, fq2n, fq3n);
                        s_fr(jcnt, li) = frn; s_fq0(jcnt, li) = fq0n; s_fq1(jcnt, li) = fq1n;
                        s_fq2(jcnt, li) = fq2n; s_fq3(jcnt, li) = fq3n;
                    }
                }
                team.team_barrier();

                float qn0 = 0.0f, qn1 = 0.0f, qn2 = 0.0f, qn3 = 0.0f;
                float m_cell_c = 0.0f;
                if (ok) {
                    const int j = j0 + lj, i = i0 + li;
                    const float dzk     = dz.eval_f32(j, i, k);
                    const float m_old   = rho_in(j, i, k) * dzk;
                    const float m_new   = m_old - (s_fr(lj + 1, li) - s_fr(lj, li));
                    const float m_floor = 1.0e-12f * dzk;
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                    const bool  use_inv = (m_new > m_floor);
                    m_cell_c = Kokkos::max(m_floor, m_new);
                    if (a0) {
                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b0(j, i, k)) : 0.0f;
                        qn0 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj + 1, li) - s_fq0(lj, li))) * inv_mn) : qc);
                    }
                    if (a1) {
                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b1(j, i, k)) : 0.0f;
                        qn1 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj + 1, li) - s_fq1(lj, li))) * inv_mn) : qc);
                    }
                    if (a2) {
                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b2(j, i, k)) : 0.0f;
                        qn2 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj + 1, li) - s_fq2(lj, li))) * inv_mn) : qc);
                    }
                    if (a3) {
                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b3(j, i, k)) : 0.0f;
                        qn3 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj + 1, li) - s_fq3(lj, li))) * inv_mn) : qc);
                    }
                }
                team.team_barrier();
                if (ok) {
                    s_fr(lj, li) = m_cell_c;
                    if (a0) s_fq0(lj, li) = qn0;
                    if (a1) s_fq1(lj, li) = qn1;
                    if (a2) s_fq2(lj, li) = qn2;
                    if (a3) s_fq3(lj, li) = qn3;
                }
                team.team_barrier();
                {
                    const auto& qv_s   = qv_state;
                    const auto& rd_v   = rdry;
                    const auto& im2_v  = im2f;
                    const bool  msf_on = use_msf;
                    const uint32_t mm  = mass_mask;
                    (void)qv_s; (void)rd_v; (void)im2_v; (void)msf_on; (void)mm;
                    if constexpr (sizeof(QS) < sizeof(float)) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            if (a0 && (mm & 1u)) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f;
                                const float err = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_fq0, s_fr, 0.0f, lj_l, li_l, m_l);
                                if (err != 0.0f && lj_l >= 0) {
                                    const int jw = j0 + lj_l, iw = i0 + li_l;
                                    const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                                    if (m_fin > 1.0e-12f) {
                                        const float qv_old = static_cast<float>(qv_s(e, k, ng + jw, ng + iw));
                                        const float dq_v = err / m_fin;
                                        if (qv_old + dq_v >= 0.0f) qv_s(e, k, ng + jw, ng + iw) = static_cast<Real>(qv_old + dq_v);
                                    }
                                }
                            }
                            if (a2 && (mm & 4u)) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f;
                                const float err = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_fq2, s_fr, 0.0f, lj_l, li_l, m_l);
                                if (err != 0.0f && lj_l >= 0) {
                                    const int jw = j0 + lj_l, iw = i0 + li_l;
                                    const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                                    if (m_fin > 1.0e-12f) {
                                        const float qv_old = static_cast<float>(qv_s(e, k, ng + jw, ng + iw));
                                        const float dq_v = err / m_fin;
                                        if (qv_old + dq_v >= 0.0f) qv_s(e, k, ng + jw, ng + iw) = static_cast<Real>(qv_old + dq_v);
                                    }
                                }
                            }
                        });
                        team.team_barrier();
                    }
                }
                const int li_w = tid & 15;
                const int lj_w = tid >> 4;
                if (lj_w < jcnt && li_w < icnt) {
                    const int gj = ng + j0 + lj_w, gi = ng + i0 + li_w;
                    if (a0) s0(e, k, gj, gi) = QS(s_fq0(lj_w, li_w));
                    if (a1) s1(e, k, gj, gi) = QS(s_fq1(lj_w, li_w));
                    if (a2) s2(e, k, gj, gi) = QS(s_fq2(lj_w, li_w));
                    if (a3) s3(e, k, gj, gi) = QS(s_fq3(lj_w, li_w));
                }
            } else {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx >> 4, li = idx & 15;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j = j0 + lj, i = i0 + li;
                    const LineMassY_f32<GaleView3D<float>, DzGridAccessor> get_m{rho_in, dz, i, k};
                    const LineValY_Masked_f32<B0View> get_q0{b0, in_m0, kbit, i, tx, k};
                    const LineValY_Masked_f32<B1View> get_q1{b1, in_m1, kbit, i, tx, k};
                    const LineValY_Masked_f32<B2View> get_q2{b2, in_m2, kbit, i, tx, k};
                    const LineValY_Masked_f32<B3View> get_q3{b3, in_m3, kbit, i, tx, k};
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                    float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                    ffsl_face_flux_4s_f32(j, cfl, ny, per_y, a0, a1, a2, a3,
                                          get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                    s_fr(lj, li) = fr; s_fq0(lj, li) = fq0; s_fq1(lj, li) = fq1; s_fq2(lj, li) = fq2; s_fq3(lj, li) = fq3;
                    if (lj == jcnt - 1) {
                        const float cfl_n = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j + 1, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                        float frn = 0.0f, fq0n = 0.0f, fq1n = 0.0f, fq2n = 0.0f, fq3n = 0.0f;
                        ffsl_face_flux_4s_f32(j + 1, cfl_n, ny, per_y, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, frn, fq0n, fq1n, fq2n, fq3n);
                        s_fr(jcnt, li) = frn; s_fq0(jcnt, li) = fq0n; s_fq1(jcnt, li) = fq1n;
                        s_fq2(jcnt, li) = fq2n; s_fq3(jcnt, li) = fq3n;
                    }
                });
                team.team_barrier();
                {
                    const auto& qv_s   = qv_state;
                    const auto& rd_v   = rdry;
                    const auto& im2_v  = im2f;
                    const bool  msf_on = use_msf;
                    const uint32_t mm  = mass_mask;
                    (void)qv_s; (void)rd_v; (void)im2_v; (void)msf_on; (void)mm;
                    if constexpr (sizeof(QS) < sizeof(float)) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            // Forward lj = 0..jcnt-1 updates s_fr/s_fq0..3 in-place safely (reads lj+1 before overwriting lj)
                            for (int li = 0; li < icnt; ++li) {
                                const int i = i0 + li;
                                for (int lj = 0; lj < jcnt; ++lj) {
                                    const int j = j0 + lj;
                                    const float dzk     = dz.eval_f32(j, i, k);
                                    const float m_old   = rho_in(j, i, k) * dzk;
                                    const float m_new   = m_old - (s_fr(lj + 1, li) - s_fr(lj, li));
                                    const float m_floor = 1.0e-12f * dzk;
                                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                                    const bool  use_inv = (m_new > m_floor);
                                    s_fr(lj, li) = Kokkos::max(m_floor, m_new);
                                    if (a0) {
                                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b0(j, i, k)) : 0.0f;
                                        s_fq0(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj + 1, li) - s_fq0(lj, li))) * inv_mn) : qc);
                                    }
                                    if (a1) {
                                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b1(j, i, k)) : 0.0f;
                                        s_fq1(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj + 1, li) - s_fq1(lj, li))) * inv_mn) : qc);
                                    }
                                    if (a2) {
                                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b2(j, i, k)) : 0.0f;
                                        s_fq2(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj + 1, li) - s_fq2(lj, li))) * inv_mn) : qc);
                                    }
                                    if (a3) {
                                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b3(j, i, k)) : 0.0f;
                                        s_fq3(lj, li) = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj + 1, li) - s_fq3(lj, li))) * inv_mn) : qc);
                                    }
                                }
                            }
                            if (a0 && (mm & 1u)) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f;
                                const float err = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_fq0, s_fr, 0.0f, lj_l, li_l, m_l);
                                if (err != 0.0f && lj_l >= 0) {
                                    const int jw = j0 + lj_l, iw = i0 + li_l;
                                    const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                                    if (m_fin > 1.0e-12f) {
                                        const float qv_old = static_cast<float>(qv_s(e, k, ng + jw, ng + iw));
                                        const float dq_v = err / m_fin;
                                        if (qv_old + dq_v >= 0.0f) qv_s(e, k, ng + jw, ng + iw) = static_cast<Real>(qv_old + dq_v);
                                    }
                                }
                            }
                            if (a2 && (mm & 4u)) {
                                int lj_l = -1, li_l = -1;
                                float m_l = 0.0f;
                                const float err = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_fq2, s_fr, 0.0f, lj_l, li_l, m_l);
                                if (err != 0.0f && lj_l >= 0) {
                                    const int jw = j0 + lj_l, iw = i0 + li_l;
                                    const float m_fin = (msf_on ? im2_v(jw, iw) : 1.0f) * static_cast<float>(rd_v(e, k, jw, iw)) * dz.eval_f32(jw, iw, k);
                                    if (m_fin > 1.0e-12f) {
                                        const float qv_old = static_cast<float>(qv_s(e, k, ng + jw, ng + iw));
                                        const float dq_v = err / m_fin;
                                        if (qv_old + dq_v >= 0.0f) qv_s(e, k, ng + jw, ng + iw) = static_cast<Real>(qv_old + dq_v);
                                    }
                                }
                            }
                        });
                        team.team_barrier();
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                            const int lj = idx >> 4, li = idx & 15;
                            if (lj >= jcnt || li >= icnt) return;
                            const int gj = ng + j0 + lj, gi = ng + i0 + li;
                            if (a0) s0(e, k, gj, gi) = QS(s_fq0(lj, li));
                            if (a1) s1(e, k, gj, gi) = QS(s_fq1(lj, li));
                            if (a2) s2(e, k, gj, gi) = QS(s_fq2(lj, li));
                            if (a3) s3(e, k, gj, gi) = QS(s_fq3(lj, li));
                        });
                    } else {
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                            const int lj = idx >> 4, li = idx & 15;
                            if (lj >= jcnt || li >= icnt) return;
                            const int j = j0 + lj, i = i0 + li;
                            const int gj = ng + j, gi = ng + i;
                            const float dzk     = dz.eval_f32(j, i, k);
                            const float m_old   = rho_in(j, i, k) * dzk;
                            const float m_new   = m_old - (s_fr(lj + 1, li) - s_fr(lj, li));
                            const float m_floor = 1.0e-12f * dzk;
                            const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                            const bool  use_inv = (m_new > m_floor);
                            if (a0) {
                                const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b0(j, i, k)) : 0.0f;
                                s0(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj + 1, li) - s_fq0(lj, li))) * inv_mn) : qc));
                            }
                            if (a1) {
                                const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b1(j, i, k)) : 0.0f;
                                s1(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj + 1, li) - s_fq1(lj, li))) * inv_mn) : qc));
                            }
                            if (a2) {
                                const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b2(j, i, k)) : 0.0f;
                                s2(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj + 1, li) - s_fq2(lj, li))) * inv_mn) : qc));
                            }
                            if (a3) {
                                const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(b3(j, i, k)) : 0.0f;
                                s3(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj + 1, li) - s_fq3(lj, li))) * inv_mn) : qc));
                            }
                        });
                    }
                }
            }
        });
}

// FFSL-1 Pass 3 (xy_first=true): 16x16 active-tile 4-scalar Y sweep (LayoutRight state -> GaleLayout b0..b3)
template <typename B0View, typename B1View, typename B2View, typename B3View, typename QView>
void ffsl_sweep_y_4s_s2g_tiled_dev(int e, int ny, int nx, int nz, int ng,
                                   int nt_y, int nt_x, double dy, double dt, bool per_y,
                                   DzGridAccessor dz, VelViewYAccessor v_vel,
                                   const RightView3DUnmanaged<float>& rho_in,
                                   const View2D<uint64_t>& in_m0,  const View2D<uint64_t>& in_m1,
                                   const View2D<uint64_t>& in_m2,  const View2D<uint64_t>& in_m3,
                                   const View2D<uint64_t>& out_m0, const View2D<uint64_t>& out_m1,
                                   const View2D<uint64_t>& out_m2, const View2D<uint64_t>& out_m3,
                                   const QView& s0, const QView& s1,
                                   const QView& s2, const QView& s3,
                                   const B0View& b0, const B1View& b1, const B2View& b2, const B3View& b3) {
    using B0T = typename B0View::non_const_value_type;
    using B1T = typename B1View::non_const_value_type;
    using B2T = typename B2View::non_const_value_type;
    using B3T = typename B3View::non_const_value_type;
    const float dt_inv_dy = static_cast<float>(dt / dy);
    const int n_teams     = nz * nt_y * nt_x;
    const size_t shmem    = 5 * FfslScratchF2D::shmem_size(TILE_N + 1, TILE_N + 1);
    Kokkos::parallel_for(
        "gale3d.ffsl_y_4s_s2g_tiled",
        make_gale_trans_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            const int rank = team.league_rank();
            const int tx   = rank % nt_x;
            const int rem  = rank / nt_x;
            const int ty   = rem % nt_y;
            const int k    = rem / nt_y;
            const uint64_t kbit = tile_k_bit(k);
            const bool a0 = (out_m0(ty, tx) & kbit) != 0ULL;
            const bool a1 = (out_m1(ty, tx) & kbit) != 0ULL;
            const bool a2 = (out_m2(ty, tx) & kbit) != 0ULL;
            const bool a3 = (out_m3(ty, tx) & kbit) != 0ULL;
            if (!a0 && !a1 && !a2 && !a3) return;

            const int j0   = ty * TILE_N;
            const int i0   = tx * TILE_N;
            const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
            const int icnt = Kokkos::min(int(TILE_N), nx - i0);

            FfslScratchF2D s_fr (team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq0(team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq1(team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq2(team.team_scratch(0), TILE_N + 1, TILE_N + 1);
            FfslScratchF2D s_fq3(team.team_scratch(0), TILE_N + 1, TILE_N + 1);

            if (team.team_size() == TILE_N * TILE_N) {
                const int tid = team.team_rank();
                const int li  = tid & 15;
                const int lj  = tid >> 4;
                const bool ok = (lj < jcnt && li < icnt);
                if (ok) {
                    const int j = j0 + lj, i = i0 + li;
                    const LineMassY_Right_f32<DzGridAccessor> get_m{rho_in, dz, i, k};
                    const LineValY_StateMasked_f32<QView> get_q0{s0, in_m0, kbit, e, ng, i, tx, k};
                    const LineValY_StateMasked_f32<QView> get_q1{s1, in_m1, kbit, e, ng, i, tx, k};
                    const LineValY_StateMasked_f32<QView> get_q2{s2, in_m2, kbit, e, ng, i, tx, k};
                    const LineValY_StateMasked_f32<QView> get_q3{s3, in_m3, kbit, e, ng, i, tx, k};
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                    float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                    ffsl_face_flux_4s_f32(j, cfl, ny, per_y, a0, a1, a2, a3,
                                          get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                    s_fr(lj, li) = fr; s_fq0(lj, li) = fq0; s_fq1(lj, li) = fq1; s_fq2(lj, li) = fq2; s_fq3(lj, li) = fq3;
                    if (lj == jcnt - 1) {
                        const float cfl_n = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j + 1, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                        float frn = 0.0f, fq0n = 0.0f, fq1n = 0.0f, fq2n = 0.0f, fq3n = 0.0f;
                        ffsl_face_flux_4s_f32(j + 1, cfl_n, ny, per_y, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, frn, fq0n, fq1n, fq2n, fq3n);
                        s_fr(jcnt, li) = frn; s_fq0(jcnt, li) = fq0n; s_fq1(jcnt, li) = fq1n;
                        s_fq2(jcnt, li) = fq2n; s_fq3(jcnt, li) = fq3n;
                    }
                }
                team.team_barrier();

                float qn0 = 0.0f, qn1 = 0.0f, qn2 = 0.0f, qn3 = 0.0f;
                if (ok) {
                    const int j = j0 + lj, i = i0 + li;
                    const int gj = ng + j, gi = ng + i;
                    const float dzk     = dz.eval_f32(j, i, k);
                    const float m_old   = rho_in(k, j, i) * dzk;
                    const float m_new   = m_old - (s_fr(lj + 1, li) - s_fr(lj, li));
                    const float m_floor = 1.0e-12f * dzk;
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                    const bool  use_inv = (m_new > m_floor);
                    if (a0) {
                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s0(e, k, gj, gi)) : 0.0f;
                        qn0 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj + 1, li) - s_fq0(lj, li))) * inv_mn) : qc);
                    }
                    if (a1) {
                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s1(e, k, gj, gi)) : 0.0f;
                        qn1 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj + 1, li) - s_fq1(lj, li))) * inv_mn) : qc);
                    }
                    if (a2) {
                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s2(e, k, gj, gi)) : 0.0f;
                        qn2 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj + 1, li) - s_fq2(lj, li))) * inv_mn) : qc);
                    }
                    if (a3) {
                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s3(e, k, gj, gi)) : 0.0f;
                        qn3 = Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj + 1, li) - s_fq3(lj, li))) * inv_mn) : qc);
                    }
                }
                team.team_barrier();
                if (ok) {
                    if (a0) s_fq0(lj, li) = qn0;
                    if (a1) s_fq1(lj, li) = qn1;
                    if (a2) s_fq2(lj, li) = qn2;
                    if (a3) s_fq3(lj, li) = qn3;
                }
                team.team_barrier();
                const int lj_w = tid & 15;
                const int li_w = tid >> 4;
                if (lj_w < jcnt && li_w < icnt) {
                    const int jw = j0 + lj_w, iw = i0 + li_w;
                    if (a0) b0(jw, iw, k) = static_cast<B0T>(s_fq0(lj_w, li_w));
                    if (a1) b1(jw, iw, k) = static_cast<B1T>(s_fq1(lj_w, li_w));
                    if (a2) b2(jw, iw, k) = static_cast<B2T>(s_fq2(lj_w, li_w));
                    if (a3) b3(jw, iw, k) = static_cast<B3T>(s_fq3(lj_w, li_w));
                }
            } else {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx >> 4, li = idx & 15;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j = j0 + lj, i = i0 + li;
                    const LineMassY_Right_f32<DzGridAccessor> get_m{rho_in, dz, i, k};
                    const LineValY_StateMasked_f32<QView> get_q0{s0, in_m0, kbit, e, ng, i, tx, k};
                    const LineValY_StateMasked_f32<QView> get_q1{s1, in_m1, kbit, e, ng, i, tx, k};
                    const LineValY_StateMasked_f32<QView> get_q2{s2, in_m2, kbit, e, ng, i, tx, k};
                    const LineValY_StateMasked_f32<QView> get_q3{s3, in_m3, kbit, e, ng, i, tx, k};
                    const float cfl = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                    float fr = 0.0f, fq0 = 0.0f, fq1 = 0.0f, fq2 = 0.0f, fq3 = 0.0f;
                    ffsl_face_flux_4s_f32(j, cfl, ny, per_y, a0, a1, a2, a3,
                                          get_m, get_q0, get_q1, get_q2, get_q3, fr, fq0, fq1, fq2, fq3);
                    s_fr(lj, li) = fr; s_fq0(lj, li) = fq0; s_fq1(lj, li) = fq1; s_fq2(lj, li) = fq2; s_fq3(lj, li) = fq3;
                    if (lj == jcnt - 1) {
                        const float cfl_n = clamp_ffsl_cfl_f32(ffsl_vel_y_f32(v_vel, j + 1, i, k, nx, ny, per_y, VelMode::Cell) * dt_inv_dy);
                        float frn = 0.0f, fq0n = 0.0f, fq1n = 0.0f, fq2n = 0.0f, fq3n = 0.0f;
                        ffsl_face_flux_4s_f32(j + 1, cfl_n, ny, per_y, a0, a1, a2, a3,
                                              get_m, get_q0, get_q1, get_q2, get_q3, frn, fq0n, fq1n, fq2n, fq3n);
                        s_fr(jcnt, li) = frn; s_fq0(jcnt, li) = fq0n; s_fq1(jcnt, li) = fq1n;
                        s_fq2(jcnt, li) = fq2n; s_fq3(jcnt, li) = fq3n;
                    }
                });
                team.team_barrier();
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                    const int lj = idx >> 4, li = idx & 15;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j = j0 + lj, i = i0 + li;
                    const int gj = ng + j, gi = ng + i;
                    const float dzk     = dz.eval_f32(j, i, k);
                    const float m_old   = rho_in(k, j, i) * dzk;
                    const float m_new   = m_old - (s_fr(lj + 1, li) - s_fr(lj, li));
                    const float m_floor = 1.0e-12f * dzk;
                    const float inv_mn  = (m_new > m_floor) ? (1.0f / m_new) : 0.0f;
                    const bool  use_inv = (m_new > m_floor);
                    if (a0) {
                        const float qc = ((in_m0(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s0(e, k, gj, gi)) : 0.0f;
                        b0(j, i, k) = static_cast<B0T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq0(lj + 1, li) - s_fq0(lj, li))) * inv_mn) : qc));
                    }
                    if (a1) {
                        const float qc = ((in_m1(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s1(e, k, gj, gi)) : 0.0f;
                        b1(j, i, k) = static_cast<B1T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq1(lj + 1, li) - s_fq1(lj, li))) * inv_mn) : qc));
                    }
                    if (a2) {
                        const float qc = ((in_m2(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s2(e, k, gj, gi)) : 0.0f;
                        b2(j, i, k) = static_cast<B2T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq2(lj + 1, li) - s_fq2(lj, li))) * inv_mn) : qc));
                    }
                    if (a3) {
                        const float qc = ((in_m3(ty, tx) & kbit) != 0ULL) ? static_cast<float>(s3(e, k, gj, gi)) : 0.0f;
                        b3(j, i, k) = static_cast<B3T>(Kokkos::max(0.0f, use_inv ? ((m_old * qc - (s_fq3(lj + 1, li) - s_fq3(lj, li))) * inv_mn) : qc));
                    }
                });
            }
        });
}

// FFSL-1: 100% Device-Resident 4-Scalar Batched Active-Tile 3D Strang-Split FFSL for Hydrometeor Quads!
// Advects (qc, nc, qr, nr), (qi, ni, qir, bir), or (qi2, ni2, qir2, bir2) in 6 launches with 0 extra VRAM & 0 host sync!
template <typename B0View, typename B1View, typename B2View, typename B3View, typename QView>
void advect_hydro_quad_tiled_dev(int e, int ny, int nx, int nz, int ng,
                                 int nt_y, int nt_x,
                                 double dx, double dy, double dt,
                                 bool per_x, bool per_y, bool xy_first,
                                 bool use_msf, const GaleView2D<float>& im2f,
                                 const View4D<double>& rdry,
                                 bool use_qcond_skip, const View2D<uint64_t>& qcond_mask,
                                 uint64_t qcond_phase_bit,
                                 DzGridAccessor dz,
                                 VelViewXAccessor u_mid,
                                 VelViewYAccessor v_mid,
                                 const GaleView3D<Real>& om_mid,
                                 const RightView3DUnmanaged<float>& rho_0f,
                                 const GaleView3D<float>&           rho_1f,
                                 const RightView3DUnmanaged<float>& rho_2f,
                                 const GaleView3D<Real>&            rho_3f,
                                 const B0View& b0, const B1View& b1, const B2View& b2, const B3View& b3,
                                 const QView& q0_state, const QView& q1_state,
                                 const QView& q2_state, const QView& q3_state,
                                 const View2D<uint64_t>& mask0, const View2D<uint64_t>& mask1,
                                 const View2D<uint64_t>& mask2, const View2D<uint64_t>& mask3,
                                 const View2D<uint64_t>& p2_0,  const View2D<uint64_t>& p2_1,
                                 const View2D<uint64_t>& p2_2,  const View2D<uint64_t>& p2_3,
                                 const View2D<uint64_t>& dil0,  const View2D<uint64_t>& dil1,
                                 const View2D<uint64_t>& dil2,  const View2D<uint64_t>& dil3,
                                 const View4D<Real>& qv_state,  uint32_t mass_mask) {
    using B0T = typename B0View::non_const_value_type;
    using B1T = typename B1View::non_const_value_type;
    using B2T = typename B2View::non_const_value_type;
    using B3T = typename B3View::non_const_value_type;
    using QS  = typename QView::non_const_value_type;
    const float dt_halff = static_cast<float>(0.5 * dt);
    const int n_tiles    = nt_y * nt_x;

    // Pass 1: 16x16 active-tile Z(dt/2) from State -> (b0..b3) + zero-atomic k-bitmasks!
    // Reuses qcond_tile_mask_ to skip 65-85% dry tiles with ZERO reads of State/rho_0f/om_mid!
    {
        const size_t shmem_z1 = 4 * FfslScratchU64_1D::shmem_size(TILE_N * TILE_N) +
                                5 * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1) +
                                FfslScratchU8_1D::shmem_size(TILE_N * TILE_N);
        Kokkos::parallel_for(
            "gale3d.ffsl_hydro_4s_z1_tiled",
            make_gale_trans_team_policy(n_tiles, shmem_z1),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int rank = team.league_rank();
                const int tx   = rank % nt_x;
                const int ty   = rank / nt_x;
                if (use_qcond_skip && (qcond_mask(ty, tx) & qcond_phase_bit) == 0ULL) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        mask0(ty, tx) = 0ULL; mask1(ty, tx) = 0ULL;
                        mask2(ty, tx) = 0ULL; mask3(ty, tx) = 0ULL;
                    });
                    return;
                }

                const int j0   = ty * TILE_N;
                const int i0   = tx * TILE_N;
                const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
                const int icnt = Kokkos::min(int(TILE_N), nx - i0);

                FfslScratchU64_1D s_m0 (team.team_scratch(0), TILE_N * TILE_N);
                FfslScratchU64_1D s_m1 (team.team_scratch(0), TILE_N * TILE_N);
                FfslScratchU64_1D s_m2 (team.team_scratch(0), TILE_N * TILE_N);
                FfslScratchU64_1D s_m3 (team.team_scratch(0), TILE_N * TILE_N);
                FfslScratchF2D    s_q0 (team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D    s_q1 (team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D    s_q2 (team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D    s_q3 (team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D    s_om (team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchU8_1D  s_cf (team.team_scratch(0), TILE_N * TILE_N);

                // Phase 1a: Coalesced i-stride-1 early-break scan of q0..q3_state
                int tile_has = 0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, int& lhas) {
                        const int lj = idx >> 4, li = idx & 15;
                        s_m0(idx) = 0ULL; s_m1(idx) = 0ULL; s_m2(idx) = 0ULL; s_m3(idx) = 0ULL;
                        if (lj >= jcnt || li >= icnt) {
                            s_cf(idx) = 0u;
                            return;
                        }
                        const int gj = ng + j0 + lj, gi = ng + i0 + li;
                        uint8_t cf = 0u;
                        for (int k = 0; k < nz; ++k) {
                            if ((cf & 1u) == 0u && static_cast<float>(q0_state(e, k, gj, gi)) > 0.0f) cf |= 1u;
                            if ((cf & 2u) == 0u && static_cast<float>(q1_state(e, k, gj, gi)) > 0.0f) cf |= 2u;
                            if ((cf & 4u) == 0u && static_cast<float>(q2_state(e, k, gj, gi)) > 0.0f) cf |= 4u;
                            if ((cf & 8u) == 0u && static_cast<float>(q3_state(e, k, gj, gi)) > 0.0f) cf |= 8u;
                            if (cf == 15u) break;
                        }
                        s_cf(idx) = cf;
                        lhas |= static_cast<int>(cf);
                    },
                    Kokkos::BOr<int>(tile_has));

                if (tile_has == 0) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        mask0(ty, tx) = 0ULL; mask1(ty, tx) = 0ULL;
                        mask2(ty, tx) = 0ULL; mask3(ty, tx) = 0ULL;
                    });
                    return;
                }

                const bool th0 = (tile_has & 1) != 0;
                const bool th1 = (tile_has & 2) != 0;
                const bool th2 = (tile_has & 4) != 0;
                const bool th3 = (tile_has & 8) != 0;

                if (team.team_size() == TILE_N * TILE_N) {
                    const int tid  = team.team_rank();
                    const int li_r = tid & 15;
                    const int lj_r = tid >> 4;
                    const int jr   = j0 + lj_r, ir = i0 + li_r;
                    const bool ok_r = (lj_r < jcnt && li_r < icnt);

                    const int lj_g = tid & 15;
                    const int li_g = tid >> 4;
                    const int jg   = j0 + lj_g, ig = i0 + li_g;
                    const bool ok_g = (lj_g < jcnt && li_g < icnt);

                    const uint8_t cf = s_cf(tid);
                    const bool z0 = (cf & 1u) == 0u;
                    const bool z1 = (cf & 2u) == 0u;
                    const bool z2 = (cf & 4u) == 0u;
                    const bool z3 = (cf & 8u) == 0u;
                    const bool all_z = (cf == 0u);

                    const float h1c = ok_r ? dz.h1_2d(jr, ir) : 0.0f;
                    const float h2c = ok_r ? dz.h2_2d(jr, ir) : 0.0f;
                    const int gj = ng + jr, gi = ng + ir;
                    auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                    auto get_r  = [&](int kk) { return rho_0f(kk, jr, ir); };
                    auto get_q0 = [&](int kk) { return static_cast<float>(q0_state(e, kk, gj, gi)); };
                    auto get_q1 = [&](int kk) { return static_cast<float>(q1_state(e, kk, gj, gi)); };
                    auto get_q2 = [&](int kk) { return static_cast<float>(q2_state(e, kk, gj, gi)); };
                    auto get_q3 = [&](int kk) { return static_cast<float>(q3_state(e, kk, gj, gi)); };

                    uint64_t cm0 = 0ULL, cm1 = 0ULL, cm2 = 0ULL, cm3 = 0ULL;
                    float fr_prev = 0.0f, fq0_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f, fq3_prev = 0.0f;
                    for (int k = 0; k < nz; ++k) {
                        if (k < nz - 1) {
                            if (ok_g) s_om(lj_g, li_g) = static_cast<float>(om_mid(jg, ig, k + 1));
                            team.team_barrier();
                        }
                        if (ok_r) {
                            if (all_z) {
                                if (th0) s_q0(lj_r, li_r) = 0.0f;
                                if (th1) s_q1(lj_r, li_r) = 0.0f;
                                if (th2) s_q2(lj_r, li_r) = 0.0f;
                                if (th3) s_q3(lj_r, li_r) = 0.0f;
                            } else {
                                float fr_cur = 0.0f, fq0_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f, fq3_cur = 0.0f;
                                if (k < nz - 1) {
                                    const float dv = s_om(lj_r, li_r) * dt_halff;
                                    ffsl_z_face_4s_f32(k + 1, nz, dv, z0, z1, z2, z3,
                                                       get_dz, get_r, get_q0, get_q1, get_q2, get_q3,
                                                       fr_cur, fq0_cur, fq1_cur, fq2_cur, fq3_cur);
                                }
                                const float dzk     = get_dz(k);
                                const float m_old_k = get_r(k) * dzk;
                                const float m_new_k = m_old_k - (fr_cur - fr_prev);
                                const float m_floor = 1.0e-12f * dzk;
                                const float inv_mn  = (m_new_k > m_floor) ? (1.0f / m_new_k) : 0.0f;
                                const bool  use_inv = (m_new_k > m_floor);
                                const uint64_t kbit = tile_k_bit(k);

                                if (th0) {
                                    float v = 0.0f;
                                    if (!z0) {
                                        const float qc = get_q0(k);
                                        v = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq0_cur - fq0_prev)) * inv_mn) : qc);
                                    }
                                    s_q0(lj_r, li_r) = v;
                                    if (v > 0.0f) cm0 |= kbit;
                                }
                                if (th1) {
                                    float v = 0.0f;
                                    if (!z1) {
                                        const float qc = get_q1(k);
                                        v = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq1_cur - fq1_prev)) * inv_mn) : qc);
                                    }
                                    s_q1(lj_r, li_r) = v;
                                    if (v > 0.0f) cm1 |= kbit;
                                }
                                if (th2) {
                                    float v = 0.0f;
                                    if (!z2) {
                                        const float qc = get_q2(k);
                                        v = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq2_cur - fq2_prev)) * inv_mn) : qc);
                                    }
                                    s_q2(lj_r, li_r) = v;
                                    if (v > 0.0f) cm2 |= kbit;
                                }
                                if (th3) {
                                    float v = 0.0f;
                                    if (!z3) {
                                        const float qc = get_q3(k);
                                        v = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq3_cur - fq3_prev)) * inv_mn) : qc);
                                    }
                                    s_q3(lj_r, li_r) = v;
                                    if (v > 0.0f) cm3 |= kbit;
                                }
                                fr_prev = fr_cur;
                                fq0_prev = fq0_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur; fq3_prev = fq3_cur;
                            }
                        }
                        team.team_barrier();
                        if (ok_g) {
                            if (th0) b0(jg, ig, k) = static_cast<B0T>(s_q0(lj_g, li_g));
                            if (th1) b1(jg, ig, k) = static_cast<B1T>(s_q1(lj_g, li_g));
                            if (th2) b2(jg, ig, k) = static_cast<B2T>(s_q2(lj_g, li_g));
                            if (th3) b3(jg, ig, k) = static_cast<B3T>(s_q3(lj_g, li_g));
                        }
                        team.team_barrier();
                    }
                    if (ok_r) {
                        if (!z0 && cm0 == 0ULL) { for (int k = 0; k < nz; ++k) q0_state(e, k, gj, gi) = QS(0.0f); }
                        if (!z1 && cm1 == 0ULL) { for (int k = 0; k < nz; ++k) q1_state(e, k, gj, gi) = QS(0.0f); }
                        if (!z2 && cm2 == 0ULL) { for (int k = 0; k < nz; ++k) q2_state(e, k, gj, gi) = QS(0.0f); }
                        if (!z3 && cm3 == 0ULL) { for (int k = 0; k < nz; ++k) q3_state(e, k, gj, gi) = QS(0.0f); }
                    }
                    s_m0(tid) = cm0; s_m1(tid) = cm1; s_m2(tid) = cm2; s_m3(tid) = cm3;
                    team.team_barrier();
                } else {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                        const int lj = idx >> 4, li = idx & 15;
                        if (lj >= jcnt || li >= icnt) return;
                        const int j = j0 + lj, i = i0 + li;
                        const uint8_t cf = s_cf(idx);
                        const bool z0 = (cf & 1u) == 0u, z1 = (cf & 2u) == 0u;
                        const bool z2 = (cf & 4u) == 0u, z3 = (cf & 8u) == 0u;
                        if (cf == 0u) {
                            if (th0) { for (int k = 0; k < nz; ++k) b0(j, i, k) = static_cast<B0T>(0); }
                            if (th1) { for (int k = 0; k < nz; ++k) b1(j, i, k) = static_cast<B1T>(0); }
                            if (th2) { for (int k = 0; k < nz; ++k) b2(j, i, k) = static_cast<B2T>(0); }
                            if (th3) { for (int k = 0; k < nz; ++k) b3(j, i, k) = static_cast<B3T>(0); }
                            return;
                        }
                        const int gj = ng + j, gi = ng + i;
                        const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                        auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                        auto get_r  = [&](int kk) { return rho_0f(kk, j, i); };
                        auto get_q0 = [&](int kk) { return static_cast<float>(q0_state(e, kk, gj, gi)); };
                        auto get_q1 = [&](int kk) { return static_cast<float>(q1_state(e, kk, gj, gi)); };
                        auto get_q2 = [&](int kk) { return static_cast<float>(q2_state(e, kk, gj, gi)); };
                        auto get_q3 = [&](int kk) { return static_cast<float>(q3_state(e, kk, gj, gi)); };

                        uint64_t cm0 = 0ULL, cm1 = 0ULL, cm2 = 0ULL, cm3 = 0ULL;
                        float fr_prev = 0.0f, fq0_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f, fq3_prev = 0.0f;
                        for (int k = 0; k < nz; ++k) {
                            float fr_cur = 0.0f, fq0_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f, fq3_cur = 0.0f;
                            if (k < nz - 1) {
                                const float dv = static_cast<float>(om_mid(j, i, k + 1)) * dt_halff;
                                ffsl_z_face_4s_f32(k + 1, nz, dv, z0, z1, z2, z3,
                                                   get_dz, get_r, get_q0, get_q1, get_q2, get_q3,
                                                   fr_cur, fq0_cur, fq1_cur, fq2_cur, fq3_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = get_r(k) * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev);
                            const float m_floor = 1.0e-12f * dzk;
                            const float inv_mn  = (m_new_k > m_floor) ? (1.0f / m_new_k) : 0.0f;
                            const bool  use_inv = (m_new_k > m_floor);
                            const uint64_t kbit = tile_k_bit(k);

                            if (th0) {
                                float v = 0.0f;
                                if (!z0) { const float qc = get_q0(k); v = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq0_cur - fq0_prev)) * inv_mn) : qc); }
                                b0(j, i, k) = static_cast<B0T>(v);
                                if (v > 0.0f) cm0 |= kbit;
                            }
                            if (th1) {
                                float v = 0.0f;
                                if (!z1) { const float qc = get_q1(k); v = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq1_cur - fq1_prev)) * inv_mn) : qc); }
                                b1(j, i, k) = static_cast<B1T>(v);
                                if (v > 0.0f) cm1 |= kbit;
                            }
                            if (th2) {
                                float v = 0.0f;
                                if (!z2) { const float qc = get_q2(k); v = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq2_cur - fq2_prev)) * inv_mn) : qc); }
                                b2(j, i, k) = static_cast<B2T>(v);
                                if (v > 0.0f) cm2 |= kbit;
                            }
                            if (th3) {
                                float v = 0.0f;
                                if (!z3) { const float qc = get_q3(k); v = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq3_cur - fq3_prev)) * inv_mn) : qc); }
                                b3(j, i, k) = static_cast<B3T>(v);
                                if (v > 0.0f) cm3 |= kbit;
                            }
                            fr_prev = fr_cur;
                            fq0_prev = fq0_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur; fq3_prev = fq3_cur;
                        }
                        if (!z0 && cm0 == 0ULL) { for (int k = 0; k < nz; ++k) q0_state(e, k, gj, gi) = QS(0.0f); }
                        if (!z1 && cm1 == 0ULL) { for (int k = 0; k < nz; ++k) q1_state(e, k, gj, gi) = QS(0.0f); }
                        if (!z2 && cm2 == 0ULL) { for (int k = 0; k < nz; ++k) q2_state(e, k, gj, gi) = QS(0.0f); }
                        if (!z3 && cm3 == 0ULL) { for (int k = 0; k < nz; ++k) q3_state(e, k, gj, gi) = QS(0.0f); }
                        s_m0(idx) = cm0; s_m1(idx) = cm1; s_m2(idx) = cm2; s_m3(idx) = cm3;
                    });
                    team.team_barrier();
                }

                uint64_t tm0 = 0ULL, tm1 = 0ULL, tm2 = 0ULL, tm3 = 0ULL;
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, uint64_t& lm) { lm |= s_m0(idx); }, Kokkos::BOr<uint64_t>(tm0));
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, uint64_t& lm) { lm |= s_m1(idx); }, Kokkos::BOr<uint64_t>(tm1));
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, uint64_t& lm) { lm |= s_m2(idx); }, Kokkos::BOr<uint64_t>(tm2));
                Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                    [&](int idx, uint64_t& lm) { lm |= s_m3(idx); }, Kokkos::BOr<uint64_t>(tm3));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    mask0(ty, tx) = tm0; mask1(ty, tx) = tm1;
                    mask2(ty, tx) = tm2; mask3(ty, tx) = tm3;
                });
            });
    }

    // Separable 1D dilation -> exact 3x3 Moore halo for all 4 masks (ZERO host sync!)
    if (xy_first) {
        dilate_hydro_masks_4_1d_dev(nt_y, nt_x, ny, nx, true,  per_x, mask0, mask1, mask2, mask3, p2_0, p2_1, p2_2, p2_3);
        dilate_hydro_masks_4_1d_dev(nt_y, nt_x, ny, nx, false, per_y, p2_0,  p2_1,  p2_2,  p2_3,  dil0, dil1, dil2, dil3);
    } else {
        dilate_hydro_masks_4_1d_dev(nt_y, nt_x, ny, nx, false, per_y, mask0, mask1, mask2, mask3, p2_0, p2_1, p2_2, p2_3);
        dilate_hydro_masks_4_1d_dev(nt_y, nt_x, ny, nx, true,  per_x, p2_0,  p2_1,  p2_2,  p2_3,  dil0, dil1, dil2, dil3);
    }

    // Pass 2 & Pass 3: 100% coalesced 4-scalar batched active-tile horizontal sweeps (b0..b3 -> state -> b0..b3!)
    if (xy_first) {
        ffsl_sweep_x_4s_g2s_tiled_dev(e, ny, nx, nz, ng, nt_y, nt_x, dx, dt, per_x,
                                      use_msf, im2f, rdry, dz, u_mid, rho_1f,
                                      mask0, mask1, mask2, mask3, p2_0, p2_1, p2_2, p2_3,
                                      b0, b1, b2, b3, q0_state, q1_state, q2_state, q3_state,
                                      qv_state, mass_mask);
        ffsl_sweep_y_4s_s2g_tiled_dev(e, ny, nx, nz, ng, nt_y, nt_x, dy, dt, per_y, dz, v_mid, rho_2f,
                                      p2_0, p2_1, p2_2, p2_3, dil0, dil1, dil2, dil3,
                                      q0_state, q1_state, q2_state, q3_state, b0, b1, b2, b3);
    } else {
        ffsl_sweep_y_4s_g2s_tiled_dev(e, ny, nx, nz, ng, nt_y, nt_x, dy, dt, per_y,
                                      use_msf, im2f, rdry, dz, v_mid, rho_1f,
                                      mask0, mask1, mask2, mask3, p2_0, p2_1, p2_2, p2_3,
                                      b0, b1, b2, b3, q0_state, q1_state, q2_state, q3_state,
                                      qv_state, mass_mask);
        ffsl_sweep_x_4s_s2g_tiled_dev(e, ny, nx, nz, ng, nt_y, nt_x, dx, dt, per_x, dz, u_mid, rho_2f,
                                      p2_0, p2_1, p2_2, p2_3, dil0, dil1, dil2, dil3,
                                      q0_state, q1_state, q2_state, q3_state, b0, b1, b2, b3);
    }

    // Pass 4: Active-tile 4-scalar Z(dt/2) from (b0..b3) -> State with 16x17 GPU SRAM transpose!
    // Mandatory Guard #2: Any tile with (dil0|dil1|dil2|dil3)!=0 runs ALL k = 0..nz-1!
    {
        const size_t shmem_z2 = 5 * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1);
        Kokkos::parallel_for(
            "gale3d.ffsl_hydro_4s_z2_tiled",
            make_gale_trans_team_policy(n_tiles, shmem_z2),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int rank = team.league_rank();
                const int tx   = rank % nt_x;
                const int ty   = rank / nt_x;
                const uint64_t d0 = dil0(ty, tx);
                const uint64_t d1 = dil1(ty, tx);
                const uint64_t d2 = dil2(ty, tx);
                const uint64_t d3 = dil3(ty, tx);
                if ((d0 | d1 | d2 | d3) == 0ULL) return;

                const int j0   = ty * TILE_N;
                const int i0   = tx * TILE_N;
                const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
                const int icnt = Kokkos::min(int(TILE_N), nx - i0);
                const bool w0 = (d0 != 0ULL), w1 = (d1 != 0ULL);
                const bool w2 = (d2 != 0ULL), w3 = (d3 != 0ULL);
                const bool z0 = !w0, z1 = !w1, z2 = !w2, z3 = !w3;

                FfslScratchF2D s_q0(team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D s_q1(team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D s_q2(team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D s_q3(team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D s_m (team.team_scratch(0), TILE_N, TILE_N + 1);

                const auto& qv_s   = qv_state;
                const auto& rd_v   = rdry;
                const auto& im2_v  = im2f;
                const bool  msf_on = use_msf;
                const uint32_t mm  = mass_mask;
                (void)qv_s; (void)rd_v; (void)im2_v; (void)msf_on; (void)mm;

                if (team.team_size() == TILE_N * TILE_N) {
                    const int tid0 = team.team_rank();
                    const int lj_g = tid0 & 15, li_g = tid0 >> 4;
                    const int jg   = j0 + lj_g, ig   = i0 + li_g;
                    const bool ok_g = (jg < ny && ig < nx);
                    const int li_r = tid0 & 15, lj_r = tid0 >> 4;
                    const int jr   = j0 + lj_r, ir   = i0 + li_r;
                    const bool ok_r = (jr < ny && ir < nx);

                    const float h1c = ok_g ? dz.h1_2d(jg, ig) : 0.0f;
                    const float h2c = ok_g ? dz.h2_2d(jg, ig) : 0.0f;
                    auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                    auto get_r  = [&](int kk) { return static_cast<float>(rho_3f(jg, ig, kk)); };
                    auto get_q0 = [&](int kk) { return ((d0 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b0(jg, ig, kk)) : 0.0f; };
                    auto get_q1 = [&](int kk) { return ((d1 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b1(jg, ig, kk)) : 0.0f; };
                    auto get_q2 = [&](int kk) { return ((d2 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b2(jg, ig, kk)) : 0.0f; };
                    auto get_q3 = [&](int kk) { return ((d3 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b3(jg, ig, kk)) : 0.0f; };

                    if constexpr (sizeof(QS) < sizeof(float)) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            // Use unused pad column TILE_N of s_m to carry per-tile BF16 residual across k=0..nz-1
                            s_m(0, TILE_N) = 0.0f; s_m(1, TILE_N) = -1.0f; s_m(2, TILE_N) = 0.0f; s_m(3, TILE_N) = 0.0f; s_m(4, TILE_N) = 0.0f;
                            s_m(5, TILE_N) = 0.0f; s_m(6, TILE_N) = -1.0f; s_m(7, TILE_N) = 0.0f; s_m(8, TILE_N) = 0.0f; s_m(9, TILE_N) = 0.0f;
                        });
                        team.team_barrier();
                    }

                    float fr_prev = 0.0f, fq0_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f, fq3_prev = 0.0f;
                    for (int k = 0; k < nz; ++k) {
                        if (ok_g) {
                            float fr_cur = 0.0f, fq0_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f, fq3_cur = 0.0f;
                            if (k < nz - 1) {
                                const float dv = static_cast<float>(om_mid(jg, ig, k + 1)) * dt_halff;
                                ffsl_z_face_4s_f32(k + 1, nz, dv, z0, z1, z2, z3,
                                                   get_dz, get_r, get_q0, get_q1, get_q2, get_q3,
                                                   fr_cur, fq0_cur, fq1_cur, fq2_cur, fq3_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = get_r(k) * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev);
                            const float m_floor = 1.0e-12f * dzk;
                            const float inv_mn  = (m_new_k > m_floor) ? (1.0f / m_new_k) : 0.0f;
                            const bool  use_inv = (m_new_k > m_floor);
                            s_m(lj_g, li_g) = Kokkos::max(m_floor, m_new_k);
                            if (w0) { const float qc = get_q0(k); s_q0(lj_g, li_g) = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq0_cur - fq0_prev)) * inv_mn) : qc); }
                            if (w1) { const float qc = get_q1(k); s_q1(lj_g, li_g) = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq1_cur - fq1_prev)) * inv_mn) : qc); }
                            if (w2) { const float qc = get_q2(k); s_q2(lj_g, li_g) = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq2_cur - fq2_prev)) * inv_mn) : qc); }
                            if (w3) { const float qc = get_q3(k); s_q3(lj_g, li_g) = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq3_cur - fq3_prev)) * inv_mn) : qc); }
                            fr_prev = fr_cur;
                            fq0_prev = fq0_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur; fq3_prev = fq3_cur;
                        }
                        team.team_barrier();
                        if constexpr (sizeof(QS) < sizeof(float)) {
                            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                                if (w0 && (mm & 1u)) {
                                    int lj_l = -1, li_l = -1;
                                    float m_l = 0.0f;
                                    s_m(0, TILE_N) = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_q0, s_m, s_m(0, TILE_N), lj_l, li_l, m_l);
                                    if (lj_l >= 0) {
                                        s_m(1, TILE_N) = static_cast<float>(k);
                                        s_m(2, TILE_N) = static_cast<float>(lj_l);
                                        s_m(3, TILE_N) = static_cast<float>(li_l);
                                        s_m(4, TILE_N) = m_l;
                                    }
                                }
                                if (w2 && (mm & 4u)) {
                                    int lj_l = -1, li_l = -1;
                                    float m_l = 0.0f;
                                    s_m(5, TILE_N) = quantize_tile_bf16_conservative<QS>(jcnt, icnt, s_q2, s_m, s_m(5, TILE_N), lj_l, li_l, m_l);
                                    if (lj_l >= 0) {
                                        s_m(6, TILE_N) = static_cast<float>(k);
                                        s_m(7, TILE_N) = static_cast<float>(lj_l);
                                        s_m(8, TILE_N) = static_cast<float>(li_l);
                                        s_m(9, TILE_N) = m_l;
                                    }
                                }
                            });
                            team.team_barrier();
                        }
                        if (ok_r) {
                            const int gj = ng + jr, gi = ng + ir;
                            if (w0) q0_state(e, k, gj, gi) = QS(s_q0(lj_r, li_r));
                            if (w1) q1_state(e, k, gj, gi) = QS(s_q1(lj_r, li_r));
                            if (w2) q2_state(e, k, gj, gi) = QS(s_q2(lj_r, li_r));
                            if (w3) q3_state(e, k, gj, gi) = QS(s_q3(lj_r, li_r));
                        }
                        team.team_barrier();
                    }
                    if constexpr (sizeof(QS) < sizeof(float)) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            if (w0 && (mm & 1u) && s_m(0, TILE_N) != 0.0f && s_m(1, TILE_N) >= 0.0f) {
                                const int kl = static_cast<int>(s_m(1, TILE_N));
                                const int gj = ng + j0 + static_cast<int>(s_m(2, TILE_N));
                                const int gi = ng + i0 + static_cast<int>(s_m(3, TILE_N));
                                const float ml = s_m(4, TILE_N);
                                if (ml > 1.0e-12f) {
                                    const float qv_old = static_cast<float>(qv_s(e, kl, gj, gi));
                                    const float dq_v = s_m(0, TILE_N) / ml;
                                    if (qv_old + dq_v >= 0.0f) qv_s(e, kl, gj, gi) = static_cast<Real>(qv_old + dq_v);
                                }
                            }
                            if (w2 && (mm & 4u) && s_m(5, TILE_N) != 0.0f && s_m(6, TILE_N) >= 0.0f) {
                                const int kl = static_cast<int>(s_m(6, TILE_N));
                                const int gj = ng + j0 + static_cast<int>(s_m(7, TILE_N));
                                const int gi = ng + i0 + static_cast<int>(s_m(8, TILE_N));
                                const float ml = s_m(9, TILE_N);
                                if (ml > 1.0e-12f) {
                                    const float qv_old = static_cast<float>(qv_s(e, kl, gj, gi));
                                    const float dq_v = s_m(5, TILE_N) / ml;
                                    if (qv_old + dq_v >= 0.0f) qv_s(e, kl, gj, gi) = static_cast<Real>(qv_old + dq_v);
                                }
                            }
                        });
                    }
                } else if constexpr (sizeof(QS) < sizeof(float)) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        float err0 = 0.0f, vmax0 = 0.0f, m_last0 = 0.0f;
                        int k_last0 = -1, j_last0 = 0, i_last0 = 0;
                        float err2 = 0.0f, vmax2 = 0.0f, m_last2 = 0.0f;
                        int k_last2 = -1, j_last2 = 0, i_last2 = 0;

                        for (int lj = 0; lj < jcnt; ++lj) {
                            const int j = j0 + lj;
                            const int gj = ng + j;
                            for (int li = 0; li < icnt; ++li) {
                                const int i = i0 + li;
                                const int gi = ng + i;
                                const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                                auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                                auto get_r  = [&](int kk) { return static_cast<float>(rho_3f(j, i, kk)); };
                                auto get_q0 = [&](int kk) { return ((d0 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b0(j, i, kk)) : 0.0f; };
                                auto get_q1 = [&](int kk) { return ((d1 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b1(j, i, kk)) : 0.0f; };
                                auto get_q2 = [&](int kk) { return ((d2 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b2(j, i, kk)) : 0.0f; };
                                auto get_q3 = [&](int kk) { return ((d3 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b3(j, i, kk)) : 0.0f; };

                                float fr_prev = 0.0f, fq0_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f, fq3_prev = 0.0f;
                                for (int k = 0; k < nz; ++k) {
                                    float fr_cur = 0.0f, fq0_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f, fq3_cur = 0.0f;
                                    if (k < nz - 1) {
                                        const float dv = static_cast<float>(om_mid(j, i, k + 1)) * dt_halff;
                                        ffsl_z_face_4s_f32(k + 1, nz, dv, z0, z1, z2, z3,
                                                           get_dz, get_r, get_q0, get_q1, get_q2, get_q3,
                                                           fr_cur, fq0_cur, fq1_cur, fq2_cur, fq3_cur);
                                    }
                                    const float dzk     = get_dz(k);
                                    const float m_old_k = get_r(k) * dzk;
                                    const float m_new_k = m_old_k - (fr_cur - fr_prev);
                                    const float m_floor = 1.0e-12f * dzk;
                                    const float inv_mn  = (m_new_k > m_floor) ? (1.0f / m_new_k) : 0.0f;
                                    const bool  use_inv = (m_new_k > m_floor);
                                    const float m_cell  = Kokkos::max(m_floor, m_new_k);

                                    if (w0) {
                                        const float qc = get_q0(k);
                                        const float v0 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq0_cur - fq0_prev)) * inv_mn) : qc);
                                        if ((mm & 1u) && v0 > 1.0e-9f) {
                                            if (v0 > vmax0) vmax0 = v0;
                                            const float v_hi = Kokkos::min(bf16_ceil_cap<QS>(vmax0), 2.0f * v0);
                                            const float v_adj = Kokkos::min(v_hi, Kokkos::max(0.0f, v0 + err0 / m_cell));
                                            const QS qs0(v_adj);
                                            q0_state(e, k, gj, gi) = qs0;
                                            err0 += m_cell * (v0 - static_cast<float>(qs0));
                                            k_last0 = k; j_last0 = j; i_last0 = i; m_last0 = m_cell;
                                        } else {
                                            q0_state(e, k, gj, gi) = QS(v0);
                                        }
                                    }
                                    if (w1) {
                                        const float qc = get_q1(k);
                                        q1_state(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq1_cur - fq1_prev)) * inv_mn) : qc));
                                    }
                                    if (w2) {
                                        const float qc = get_q2(k);
                                        const float v2 = Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq2_cur - fq2_prev)) * inv_mn) : qc);
                                        if ((mm & 4u) && v2 > 1.0e-9f) {
                                            if (v2 > vmax2) vmax2 = v2;
                                            const float v_hi = Kokkos::min(bf16_ceil_cap<QS>(vmax2), 2.0f * v2);
                                            const float v_adj = Kokkos::min(v_hi, Kokkos::max(0.0f, v2 + err2 / m_cell));
                                            const QS qs2(v_adj);
                                            q2_state(e, k, gj, gi) = qs2;
                                            err2 += m_cell * (v2 - static_cast<float>(qs2));
                                            k_last2 = k; j_last2 = j; i_last2 = i; m_last2 = m_cell;
                                        } else {
                                            q2_state(e, k, gj, gi) = QS(v2);
                                        }
                                    }
                                    if (w3) {
                                        const float qc = get_q3(k);
                                        q3_state(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq3_cur - fq3_prev)) * inv_mn) : qc));
                                    }
                                    fr_prev = fr_cur;
                                    fq0_prev = fq0_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur; fq3_prev = fq3_cur;
                                }
                            }
                        }

                        // 2-pass smallest-wet-cell 3D tile refinement (shrinks residual to ~1e-7!)
                        auto refine_3d_tile = [&](const QView& q_st, float& err_r, float vmax_r,
                                                  int& kl_r, int& jl_r, int& il_r, float& ml_r) {
                            const float v_cap = bf16_ceil_cap<QS>(vmax_r);
                            for (int rep = 0; rep < 2 && err_r != 0.0f; ++rep) {
                                int bk = -1, bj = -1, bi = -1;
                                float bval = 1.0e30f, bm = 0.0f;
                                for (int lj = 0; lj < jcnt; ++lj) {
                                    const int j = j0 + lj;
                                    const int gj = ng + j;
                                    for (int li = 0; li < icnt; ++li) {
                                        const int i = i0 + li;
                                        const int gi = ng + i;
                                        const float im2c = msf_on ? im2_v(j, i) : 1.0f;
                                        const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                                        for (int k = 0; k < nz; ++k) {
                                            const float qf = static_cast<float>(q_st(e, k, gj, gi));
                                            if (qf <= 1.0e-9f) continue;
                                            const float mc = im2c * static_cast<float>(rd_v(e, k, j, i)) * dz.eval_col_f32(h1c, h2c, k);
                                            if (mc <= 1.0e-12f) continue;
                                            const float v_hi = Kokkos::min(v_cap, 2.0f * qf);
                                            const float vc = qf + err_r / mc;
                                            if (vc >= 0.0f && vc <= v_hi && vc < bval) {
                                                bval = vc; bk = k; bj = j; bi = i; bm = mc;
                                            }
                                        }
                                    }
                                }
                                if (bk < 0) break;
                                const float q_old = static_cast<float>(q_st(e, bk, ng + bj, ng + bi));
                                const QS q_new(bval);
                                const float q_nf = static_cast<float>(q_new);
                                if (q_nf == q_old) break;
                                q_st(e, bk, ng + bj, ng + bi) = q_new;
                                err_r += bm * (q_old - q_nf);
                                kl_r = bk; jl_r = bj; il_r = bi; ml_r = bm;
                            }
                            if (err_r != 0.0f && kl_r >= 0 && ml_r > 1.0e-12f) {
                                const float qv_old = static_cast<float>(qv_s(e, kl_r, ng + jl_r, ng + il_r));
                                const float dq_v = err_r / ml_r;
                                if (qv_old + dq_v >= 0.0f) {
                                    qv_s(e, kl_r, ng + jl_r, ng + il_r) = static_cast<Real>(qv_old + dq_v);
                                    err_r = 0.0f;
                                } else {
                                    // Fallback to moistest cell in tile if cloud-top qv is too dry
                                    for (int lj = 0; lj < jcnt && err_r != 0.0f; ++lj) {
                                        const int j = j0 + lj;
                                        for (int li = 0; li < icnt && err_r != 0.0f; ++li) {
                                            const int i = i0 + li;
                                            const float im2c = msf_on ? im2_v(j, i) : 1.0f;
                                            const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                                            for (int k = 0; k < nz; ++k) {
                                                const float mc = im2c * static_cast<float>(rd_v(e, k, j, i)) * dz.eval_col_f32(h1c, h2c, k);
                                                if (mc <= 1.0e-12f) continue;
                                                const float qvo = static_cast<float>(qv_s(e, k, ng + j, ng + i));
                                                if (qvo + err_r / mc >= 0.0f) {
                                                    qv_s(e, k, ng + j, ng + i) = static_cast<Real>(qvo + err_r / mc);
                                                    err_r = 0.0f;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        };
                        if (w0 && (mm & 1u) && k_last0 >= 0) {
                            refine_3d_tile(q0_state, err0, vmax0, k_last0, j_last0, i_last0, m_last0);
                        }
                        if (w2 && (mm & 4u) && k_last2 >= 0) {
                            refine_3d_tile(q2_state, err2, vmax2, k_last2, j_last2, i_last2, m_last2);
                        }
                    });
                } else {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                        const int lj = idx >> 4, li = idx & 15;
                        const int j = j0 + lj, i = i0 + li;
                        if (j >= ny || i >= nx) return;
                        const int gj = ng + j, gi = ng + i;
                        const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                        auto get_dz = [&](int kk) { return dz.eval_col_f32(h1c, h2c, kk); };
                        auto get_r  = [&](int kk) { return static_cast<float>(rho_3f(j, i, kk)); };
                        auto get_q0 = [&](int kk) { return ((d0 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b0(j, i, kk)) : 0.0f; };
                        auto get_q1 = [&](int kk) { return ((d1 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b1(j, i, kk)) : 0.0f; };
                        auto get_q2 = [&](int kk) { return ((d2 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b2(j, i, kk)) : 0.0f; };
                        auto get_q3 = [&](int kk) { return ((d3 & tile_k_bit(kk)) != 0ULL) ? static_cast<float>(b3(j, i, kk)) : 0.0f; };

                        float fr_prev = 0.0f, fq0_prev = 0.0f, fq1_prev = 0.0f, fq2_prev = 0.0f, fq3_prev = 0.0f;
                        for (int k = 0; k < nz; ++k) {
                            float fr_cur = 0.0f, fq0_cur = 0.0f, fq1_cur = 0.0f, fq2_cur = 0.0f, fq3_cur = 0.0f;
                            if (k < nz - 1) {
                                const float dv = static_cast<float>(om_mid(j, i, k + 1)) * dt_halff;
                                ffsl_z_face_4s_f32(k + 1, nz, dv, z0, z1, z2, z3,
                                                   get_dz, get_r, get_q0, get_q1, get_q2, get_q3,
                                                   fr_cur, fq0_cur, fq1_cur, fq2_cur, fq3_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = get_r(k) * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev);
                            const float m_floor = 1.0e-12f * dzk;
                            const float inv_mn  = (m_new_k > m_floor) ? (1.0f / m_new_k) : 0.0f;
                            const bool  use_inv = (m_new_k > m_floor);
                            if (w0) { const float qc = get_q0(k); q0_state(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq0_cur - fq0_prev)) * inv_mn) : qc)); }
                            if (w1) { const float qc = get_q1(k); q1_state(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq1_cur - fq1_prev)) * inv_mn) : qc)); }
                            if (w2) { const float qc = get_q2(k); q2_state(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq2_cur - fq2_prev)) * inv_mn) : qc)); }
                            if (w3) { const float qc = get_q3(k); q3_state(e, k, gj, gi) = QS(Kokkos::max(0.0f, use_inv ? ((m_old_k * qc - (fq3_cur - fq3_prev)) * inv_mn) : qc)); }
                            fr_prev = fr_cur;
                            fq0_prev = fq0_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur; fq3_prev = fq3_cur;
                        }
                    });
                }
            });
    }
}

// =============================================================================
// FFSL-1: Bit-Exact 16x16xK Active-Tile 3x3 Moore-Halo Hydrometeor Transport (legacy 2-scalar helper)
//   - Zero stale scratch: Masked line accessors return 0.0f on inactive tiles!
//   - Zero atomics: Team-local SRAM uint64_t k-bitmask reduction!
//   - Mandatory Guard #1: Periodic partial-tile wrap widens dilation radius to 2!
//   - Mandatory Guard #2: Z2 runs ALL k = 0..nz-1 on any tile with (dil1|dil2)!=0!
//   - 75-90% HBM3 & compute savings across continental synoptic air at full 2 km!
// =============================================================================
[[maybe_unused]] void dilate_hydro_masks_1d_dev(int nt_y, int nt_x, int ny, int nx,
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

// Free-function helpers for sparse 5-tracer EOS repair (zero nested KOKKOS_LAMBDA & zero inner lambdas!)
template <typename QView>
ECHO_INLINE float repair_h_tracer_cell(const QView& qv_v, int e, int k, int gj, int gi,
                                       int gjp, int gip, int gjm, int gim,
                                       double fp, double fm, double m_old, double m_new,
                                       double m_flr, double q_fl) {
    const double qc   = static_cast<double>(qv_v(e, k, gj, gi));
    const double qp   = (fp < 0.0) ? static_cast<double>(qv_v(e, k, gjp, gip)) : qc;
    const double qm   = (fm > 0.0) ? static_cast<double>(qv_v(e, k, gjm, gim)) : qc;
    const double fq_p = (fp > 0.0) ? (fp * qc) : (fp * qp);
    const double fq_m = (fm > 0.0) ? (fm * qm) : (fm * qc);
    const double qn   = (m_new > m_flr) ? ((m_old * qc - (fq_p - fq_m)) / m_new) : qc;
    return static_cast<float>(Kokkos::max(q_fl, qn));
}

template <typename QView>
void repair_apply_x_5tracers_sparse_dev(int e, int ny, int nx, int nz, int ng, int n_act,
                                        bool per_x, bool use_msf,
                                        DzGridAccessor dz,
                                        const GaleView2D<float>& inv_m2_f,
                                        const View4D<double>& rdry,
                                        const GaleView3D<double>& flux_buf,
                                        const GaleView3D<Real>& q_tmp0,
                                        const GaleView3D<Real>& q_tmp1,
                                        const GaleView3D<float>& q_tmp2,
                                        const GaleView3D<float>& q_tmp3,
                                        const GaleView3D<float>& q_tmp4,
                                        const View1D<int>& col_queue,
                                        int n_tr,
                                        const QView& v0, double fl0,
                                        const QView& v1, double fl1,
                                        const QView& v2, double fl2,
                                        const QView& v3, double fl3,
                                        const QView& v4, double fl4) {
    using QS = typename QView::non_const_value_type;
    (void)ny;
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
                if (n_tr > 0) q_tmp0(j, i, k) = static_cast<Real>(repair_h_tracer_cell(v0, e, k, gj, gi, gj, gie, gj, giw, fe, fw, m_old, m_new, m_flr, fl0));
                if (n_tr > 1) q_tmp1(j, i, k) = static_cast<Real>(repair_h_tracer_cell(v1, e, k, gj, gi, gj, gie, gj, giw, fe, fw, m_old, m_new, m_flr, fl1));
                if (n_tr > 2) q_tmp2(j, i, k) = repair_h_tracer_cell(v2, e, k, gj, gi, gj, gie, gj, giw, fe, fw, m_old, m_new, m_flr, fl2);
                if (n_tr > 3) q_tmp3(j, i, k) = repair_h_tracer_cell(v3, e, k, gj, gi, gj, gie, gj, giw, fe, fw, m_old, m_new, m_flr, fl3);
                if (n_tr > 4) q_tmp4(j, i, k) = repair_h_tracer_cell(v4, e, k, gj, gi, gj, gie, gj, giw, fe, fw, m_old, m_new, m_flr, fl4);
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
                if (n_tr > 0) v0(e, k, gj, gi) = QS(static_cast<float>(q_tmp0(j, i, k)));
                if (n_tr > 1) v1(e, k, gj, gi) = QS(static_cast<float>(q_tmp1(j, i, k)));
                if (n_tr > 2) v2(e, k, gj, gi) = QS(q_tmp2(j, i, k));
                if (n_tr > 3) v3(e, k, gj, gi) = QS(q_tmp3(j, i, k));
                if (n_tr > 4) v4(e, k, gj, gi) = QS(q_tmp4(j, i, k));
            }
        });
}

template <typename QView>
void repair_apply_y_5tracers_sparse_dev(int e, int ny, int nx, int nz, int ng, int n_act,
                                        bool per_y, bool use_msf,
                                        DzGridAccessor dz,
                                        const GaleView2D<float>& inv_m2_f,
                                        const View4D<double>& rdry,
                                        const GaleView3D<double>& flux_buf,
                                        const GaleView3D<Real>& q_tmp0,
                                        const GaleView3D<Real>& q_tmp1,
                                        const GaleView3D<float>& q_tmp2,
                                        const GaleView3D<float>& q_tmp3,
                                        const GaleView3D<float>& q_tmp4,
                                        const View1D<int>& col_queue,
                                        int n_tr,
                                        const QView& v0, double fl0,
                                        const QView& v1, double fl1,
                                        const QView& v2, double fl2,
                                        const QView& v3, double fl3,
                                        const QView& v4, double fl4) {
    using QS = typename QView::non_const_value_type;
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
                if (n_tr > 0) q_tmp0(j, i, k) = static_cast<Real>(repair_h_tracer_cell(v0, e, k, gj, gi, gjn, gi, gjs, gi, fn, fs, m_old, m_new, m_flr, fl0));
                if (n_tr > 1) q_tmp1(j, i, k) = static_cast<Real>(repair_h_tracer_cell(v1, e, k, gj, gi, gjn, gi, gjs, gi, fn, fs, m_old, m_new, m_flr, fl1));
                if (n_tr > 2) q_tmp2(j, i, k) = repair_h_tracer_cell(v2, e, k, gj, gi, gjn, gi, gjs, gi, fn, fs, m_old, m_new, m_flr, fl2);
                if (n_tr > 3) q_tmp3(j, i, k) = repair_h_tracer_cell(v3, e, k, gj, gi, gjn, gi, gjs, gi, fn, fs, m_old, m_new, m_flr, fl3);
                if (n_tr > 4) q_tmp4(j, i, k) = repair_h_tracer_cell(v4, e, k, gj, gi, gjn, gi, gjs, gi, fn, fs, m_old, m_new, m_flr, fl4);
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
                if (n_tr > 0) v0(e, k, gj, gi) = QS(static_cast<float>(q_tmp0(j, i, k)));
                if (n_tr > 1) v1(e, k, gj, gi) = QS(static_cast<float>(q_tmp1(j, i, k)));
                if (n_tr > 2) v2(e, k, gj, gi) = QS(q_tmp2(j, i, k));
                if (n_tr > 3) v3(e, k, gj, gi) = QS(q_tmp3(j, i, k));
                if (n_tr > 4) v4(e, k, gj, gi) = QS(q_tmp4(j, i, k));
            }
        });
}

template <typename QView>
ECHO_INLINE void repair_z_tracer_col(const QView& qv_view, int e, int nz, int gj, int gi,
                                     const double* dz_c, const double* m_old, const double* m_new,
                                     const double* fz, double q_floor) {
    using QS = typename QView::non_const_value_type;
    double q_c     = static_cast<double>(qv_view(e, 0, gj, gi));
    double fq_prev = 0.0;
    for (int k = 0; k < nz; ++k) {
        const double q_p1   = (k + 1 < nz) ? static_cast<double>(qv_view(e, k + 1, gj, gi)) : q_c;
        const double fk     = (k < nz - 1) ? fz[k] : 0.0;
        const double fq_cur = (fk > 0.0) ? (fk * q_c) : (fk * q_p1);
        const double qn     = (m_new[k] > 1.0e-12 * dz_c[k])
                                  ? ((m_old[k] * q_c - (fq_cur - fq_prev)) / m_new[k])
                                  : q_c;
        qv_view(e, k, gj, gi) = QS(static_cast<float>(Kokkos::max(q_floor, qn)));
        fq_prev = fq_cur;
        q_c     = q_p1;
    }
}

[[maybe_unused]] void repair_snap_sparse_mass_dev(int e, int nx, int nz, int ng, int n_act,
                                 bool use_msf, DzGridAccessor dz,
                                 const GaleView2D<float>& inv_m2_f,
                                 const View4D<double>& rdry,
                                 const View1D<int>& col_queue,
                                 const View4D<StorageReal>& qv_s,
                                 double& m_out, float& vmax_out) {
    double m_sum = 0.0;
    float  vm    = 0.0f;
    Kokkos::parallel_reduce(
        "gale3d.rho_rep_bf16_snap",
        Kokkos::RangePolicy<ExecSpace>(0, n_act),
        KOKKOS_LAMBDA(int idx, double& lm, float& lvm) {
            const int c  = col_queue(idx);
            const int j  = c / nx;
            const int i  = c - j * nx;
            const int gj = ng + j, gi = ng + i;
            const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
            const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
            for (int k = 0; k < nz; ++k) {
                const float qf = static_cast<float>(qv_s(e, k, gj, gi));
                if (qf > lvm) lvm = qf;
                if (qf > 0.0f) {
                    lm += im2 * dz.eval_col(h1c, h2c, k) * rdry(e, k, j, i) * static_cast<double>(qf);
                }
            }
        },
        Kokkos::Sum<double>(m_sum), Kokkos::Max<float>(vm));
    m_out    = m_sum;
    vmax_out = vm;
}

[[maybe_unused]] void repair_project_sparse_mass_dev(int e, int nx, int nz, int ng, int n_act,
                                    bool use_msf, DzGridAccessor dz,
                                    const GaleView2D<float>& inv_m2_f,
                                    const View4D<double>& rdry,
                                    const View1D<int>& col_queue,
                                    const View4D<StorageReal>& qv_s,
                                    double m_target, float vmax_cap) {
    if (m_target <= 0.0 || vmax_cap <= 0.0f) return;
    double m_now = 0.0;
    float  vm_dummy = 0.0f;
    repair_snap_sparse_mass_dev(e, nx, nz, ng, n_act, use_msf, dz, inv_m2_f, rdry, col_queue, qv_s, m_now, vm_dummy);
    const double err0 = m_target - m_now;
    if (std::abs(err0) <= 1.0e-7 * m_target) return;
    const float v_cap = bf16_ceil_cap<StorageReal>(vmax_cap);
    Kokkos::parallel_for(
        "gale3d.rho_rep_bf16_proj",
        Kokkos::RangePolicy<ExecSpace>(0, 1),
        KOKKOS_LAMBDA(int) {
            double err = err0;
            for (int idx = 0; idx < n_act && Kokkos::abs(err) > 1.0e-8 * m_target; ++idx) {
                const int c  = col_queue(idx);
                const int j  = c / nx;
                const int i  = c - j * nx;
                const int gj = ng + j, gi = ng + i;
                const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
                const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                for (int k = 0; k < nz && Kokkos::abs(err) > 1.0e-8 * m_target; ++k) {
                    const float q_old = static_cast<float>(qv_s(e, k, gj, gi));
                    if (q_old <= 1.0e-9f) continue;
                    const double mc = im2 * dz.eval_col(h1c, h2c, k) * rdry(e, k, j, i);
                    if (mc <= 1.0e-12) continue;
                    const float v_hi  = Kokkos::min(v_cap, 2.0f * q_old);
                    const float v_adj = Kokkos::min(v_hi, Kokkos::max(0.0f, q_old + static_cast<float>(err / mc)));
                    const StorageReal q_new(v_adj);
                    const float q_nf = static_cast<float>(q_new);
                    if (q_nf != q_old) {
                        qv_s(e, k, gj, gi) = q_new;
                        err += mc * (static_cast<double>(q_old) - static_cast<double>(q_nf));
                    }
                }
            }
            for (int rep = 0; rep < 2 && Kokkos::abs(err) > 1.0e-8 * m_target; ++rep) {
                int bk = -1, bj = -1, bi = -1;
                float bval = 1.0e30f;
                double bm = 0.0;
                for (int idx = 0; idx < n_act; ++idx) {
                    const int c  = col_queue(idx);
                    const int j  = c / nx;
                    const int i  = c - j * nx;
                    const int gj = ng + j, gi = ng + i;
                    const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
                    const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                    for (int k = 0; k < nz; ++k) {
                        const float q_old = static_cast<float>(qv_s(e, k, gj, gi));
                        if (q_old <= 1.0e-9f) continue;
                        const double mc = im2 * dz.eval_col(h1c, h2c, k) * rdry(e, k, j, i);
                        if (mc <= 1.0e-12) continue;
                        const float v_hi = Kokkos::min(v_cap, 2.0f * q_old);
                        const float vc   = q_old + static_cast<float>(err / mc);
                        if (vc >= 0.0f && vc <= v_hi && vc < bval) {
                            bval = vc; bk = k; bj = j; bi = i; bm = mc;
                        }
                    }
                }
                if (bk < 0) break;
                const float q_old = static_cast<float>(qv_s(e, bk, ng + bj, ng + bi));
                const StorageReal q_new(bval);
                const float q_nf = static_cast<float>(q_new);
                if (q_nf == q_old) break;
                qv_s(e, bk, ng + bj, ng + bi) = q_new;
                err += bm * (static_cast<double>(q_old) - static_cast<double>(q_nf));
            }
        });
}

// 100% Device-Resident Sparse Stream-Compacted Conservative Flux-Form EOS Density Repair:
// Called ONLY when ffsl_sweep_z_rho_to_rdry_and_check_eos_dev flags need_repair != 0 (col_flags already populated!).
// Dilates ONLY violating columns by R = max_passes (4 cells) and executes Z/X/Y repair strictly over the N_act
// active columns with exact skew-symmetric boundary fluxes (0 across active/inactive rim -> 1e-16 conservation!)
// and 5-tracer batched X/Y updates reusing idle FP32 scratch views (20 -> 4 launches per dir/pass!).
void repair_rho_dry_and_tracers_dev(int e, int ny, int nx, int nz, int ng,
                                    bool per_x, bool per_y, bool use_msf,
                                    bool has_moist, bool has_ice, bool has_2cat, bool has_tke,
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
            const int rj_lo = per_y ? -max_passes : -Kokkos::min(int(max_passes), j);
            const int rj_hi = per_y ?  max_passes :  Kokkos::min(int(max_passes), ny - 1 - j);
            const int ri_lo = per_x ? -max_passes : -Kokkos::min(int(max_passes), i);
            const int ri_hi = per_x ?  max_passes :  Kokkos::min(int(max_passes), nx - 1 - i);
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
    auto s_qi2  = state.qi2;
    auto s_qir2 = state.qir2;
    auto s_bir2 = state.bir2;
    auto s_ni2  = state.ni2;
    auto s_tke = state.tke;

    // Cache ideal-gas EOS target density ONLY on the N_act active columns and detect non-finite state!
    int has_nonfinite = 0;
    Kokkos::parallel_reduce(
        "gale3d.fill_rho_eos_sparse",
        Kokkos::RangePolicy<ExecSpace>(0, n_act),
        KOKKOS_LAMBDA(int idx, int& lnf) {
            const int c  = col_queue(idx);
            const int j  = c / nx;
            const int i  = c - j * nx;
            const int gj = ng + j, gi = ng + i;
            for (int k = 0; k < nz; ++k) {
                const double th_t = static_cast<double>(r_thb(k, gj, gi)) + static_cast<double>(s_thp(e, k, gj, gi));
                const double pi_t = static_cast<double>(r_pib(k, gj, gi)) + static_cast<double>(s_pip(e, k, gj, gi));
                const double qv_t = has_moist ? static_cast<double>(s_qv(e, k, gj, gi))
                                              : static_cast<double>(r_qvb(k, gj, gi));
                const double re_k = compute_ideal_rho(th_t, pi_t, qv_t);
                rho_eos_buf(j, i, k) = re_k;
                if (!Kokkos::isfinite(rdry(e, k, j, i)) || !Kokkos::isfinite(th_t) ||
                    !Kokkos::isfinite(pi_t) || !Kokkos::isfinite(re_k)) {
                    lnf = 1;
                }
            }
        },
        Kokkos::BOr<int>(has_nonfinite));
    if (has_nonfinite > 0 && n_act > (n_cols / 2)) {
        std::cerr << "[GALE-ERR] Non-finite state detected across " << n_act << "/" << n_cols
                  << " EOS-repair columns (>50% domain); aborting global 4-pass repair.\n";
        return;
    }

    // FFSL-6: When hydrometeors are BF16, snapshot exact FP64 mass & discrete max across the
    // sparse active repair set BEFORE the multi-pass (Z/X/Y) loop so post-repair conservative
    // BF16 projection eliminates cumulative multi-pass rounding drift (< 1e-7, strict [0, vmax]).
    double init_m_qc = 0.0, init_m_qr = 0.0, init_m_qi = 0.0, init_m_qi2 = 0.0;
    float  init_v_qc = 0.0f, init_v_qr = 0.0f, init_v_qi = 0.0f, init_v_qi2 = 0.0f;
    if constexpr (sizeof(StorageReal) < sizeof(float)) {
        if (has_moist) {
            repair_snap_sparse_mass_dev(e, nx, nz, ng, n_act, use_msf, dz, inv_m2_f, rdry, col_queue, s_qc, init_m_qc, init_v_qc);
            repair_snap_sparse_mass_dev(e, nx, nz, ng, n_act, use_msf, dz, inv_m2_f, rdry, col_queue, s_qr, init_m_qr, init_v_qr);
            if (has_ice) {
                repair_snap_sparse_mass_dev(e, nx, nz, ng, n_act, use_msf, dz, inv_m2_f, rdry, col_queue, s_qi, init_m_qi, init_v_qi);
                if (has_2cat) repair_snap_sparse_mass_dev(e, nx, nz, ng, n_act, use_msf, dz, inv_m2_f, rdry, col_queue, s_qi2, init_m_qi2, init_v_qi2);
            }
        }
    }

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
                        if (Kokkos::isfinite(eta0) && Kokkos::isfinite(eta1) &&
                            (eta0 < eta_face_lo || eta0 > eta_face_hi ||
                             eta1 < eta_face_lo || eta1 > eta_face_hi)) {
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

                    if (has_moist) {
                        repair_z_tracer_col(s_qv, e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                        repair_z_tracer_col(s_qc, e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                        repair_z_tracer_col(s_nc, e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                        repair_z_tracer_col(s_qr, e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                        repair_z_tracer_col(s_nr, e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                        if (has_ice) {
                            repair_z_tracer_col(s_qi,  e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                            repair_z_tracer_col(s_qir, e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                            repair_z_tracer_col(s_bir, e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                            repair_z_tracer_col(s_ni,  e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                            if (has_2cat) {
                                repair_z_tracer_col(s_qi2,  e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                                repair_z_tracer_col(s_qir2, e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                                repair_z_tracer_col(s_bir2, e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                                repair_z_tracer_col(s_ni2,  e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                            }
                        }
                    }
                    if (has_tke) {
                        repair_z_tracer_col(s_tke, e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.01);
                    }
                    for (int k = 0; k < nz; ++k) {
                        rdry(e, k, j, i) = Kokkos::max(1.0e-12 * dz_c[k], m_new[k]) / dz_c[k];
                    }
                },
                Kokkos::BOr<int>(any_fz));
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
                            if (Kokkos::isfinite(eta0) && Kokkos::isfinite(eta1) &&
                                (eta0 < eta_face_lo || eta0 > eta_face_hi ||
                                 eta1 < eta_face_lo || eta1 > eta_face_hi)) {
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
                Kokkos::BOr<int>(any_fx));
            if (any_fx != 0) {
                any_flux = 1;
                if (has_moist) {
                    repair_apply_x_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_x, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, has_tke ? 2 : 1, s_qv, 0.0, s_tke, 0.01, s_qv, 0.0, s_qv, 0.0, s_qv, 0.0);
                    repair_apply_x_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_x, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, 4, s_qc, 0.0, s_nc, 0.0, s_qr, 0.0, s_nr, 0.0, s_nr, 0.0);
                    if (has_ice) {
                        repair_apply_x_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_x, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, 4, s_qi, 0.0, s_qir, 0.0, s_bir, 0.0, s_ni, 0.0, s_ni, 0.0);
                        if (has_2cat) {
                            repair_apply_x_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_x, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, 4, s_qi2, 0.0, s_qir2, 0.0, s_bir2, 0.0, s_ni2, 0.0, s_ni2, 0.0);
                        }
                    }
                } else if (has_tke) {
                    repair_apply_x_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_x, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, 1, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01);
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
                            if (Kokkos::isfinite(eta0) && Kokkos::isfinite(eta1) &&
                                (eta0 < eta_face_lo || eta0 > eta_face_hi ||
                                 eta1 < eta_face_lo || eta1 > eta_face_hi)) {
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
                Kokkos::BOr<int>(any_fy));
            if (any_fy != 0) {
                any_flux = 1;
                if (has_moist) {
                    repair_apply_y_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_y, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, has_tke ? 2 : 1, s_qv, 0.0, s_tke, 0.01, s_qv, 0.0, s_qv, 0.0, s_qv, 0.0);
                    repair_apply_y_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_y, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, 4, s_qc, 0.0, s_nc, 0.0, s_qr, 0.0, s_nr, 0.0, s_nr, 0.0);
                    if (has_ice) {
                        repair_apply_y_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_y, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, 4, s_qi, 0.0, s_qir, 0.0, s_bir, 0.0, s_ni, 0.0, s_ni, 0.0);
                        if (has_2cat) {
                            repair_apply_y_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_y, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, 4, s_qi2, 0.0, s_qir2, 0.0, s_bir2, 0.0, s_ni2, 0.0, s_ni2, 0.0);
                        }
                    }
                } else if (has_tke) {
                    repair_apply_y_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_y, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, 1, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01, s_tke, 0.01);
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

    // FFSL-6: Post-repair conservative BF16 mass projection on the sparse active set (zero cost when
    // need_repair == 0 or BF16=OFF; preserves [0, vmax_init] and never pollutes dry cells!).
    if constexpr (sizeof(StorageReal) < sizeof(float)) {
        if (has_moist) {
            repair_project_sparse_mass_dev(e, nx, nz, ng, n_act, use_msf, dz, inv_m2_f, rdry, col_queue, s_qc, init_m_qc, init_v_qc);
            repair_project_sparse_mass_dev(e, nx, nz, ng, n_act, use_msf, dz, inv_m2_f, rdry, col_queue, s_qr, init_m_qr, init_v_qr);
            if (has_ice) {
                repair_project_sparse_mass_dev(e, nx, nz, ng, n_act, use_msf, dz, inv_m2_f, rdry, col_queue, s_qi, init_m_qi, init_v_qi);
                if (has_2cat) repair_project_sparse_mass_dev(e, nx, nz, ng, n_act, use_msf, dz, inv_m2_f, rdry, col_queue, s_qi2, init_m_qi2, init_v_qi2);
            }
        }
    }
}

// Column accessor binding ECHO State + Gale3D conservative rho_dry to shared ECHO_INLINE step_p3_column
struct Gale3DP3Column {
    int e, j_loc, i_loc, j_g, i_g;
    bool accum_snow;
    View4D<Real> v_thp, v_pip, v_w;
    View4D<Real> v_qv;
    View4D<StorageReal> v_qc, v_nc, v_qr, v_nr, v_qi, v_qir, v_bir, v_ni;
    View4D<StorageReal> v_qi2, v_qir2, v_bir2, v_ni2;
    View3D<Real> v_pr_rain, v_pr_ice, v_snow_swe;
    View4D<Real> v_t_soil, v_q_soil;
    View2D<Real> v_land_mask;
    View2D<int>  v_soil_type;
    ReferenceState::RefView v_th_bar, v_pi_bar;
    Grid::MetricView v_dz_s;
    View4D<double> v_rho_dry;

    ECHO_INLINE Real& thp(int k) { return v_thp(e, k, j_g, i_g); }
    ECHO_INLINE Real  pip(int k) const { return v_pip(e, k, j_g, i_g); }
    ECHO_INLINE Real  w_half(int k) const { return v_w(e, k, j_g, i_g); }

    ECHO_INLINE Real& qv(int k)  { return v_qv(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& qc(int k)  { return v_qc(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& nc(int k)  { return v_nc(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& qr(int k)  { return v_qr(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& nr(int k)  { return v_nr(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& qi(int k)  { return v_qi(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& qir(int k) { return v_qir(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& bir(int k) { return v_bir(e, k, j_g, i_g); }
    ECHO_INLINE StorageReal& ni(int k)  { return v_ni(e, k, j_g, i_g); }

    ECHO_INLINE Real get_qi2(int k)  const { return static_cast<Real>(v_qi2(e, k, j_g, i_g)); }
    ECHO_INLINE Real get_qir2(int k) const { return static_cast<Real>(v_qir2(e, k, j_g, i_g)); }
    ECHO_INLINE Real get_bir2(int k) const { return static_cast<Real>(v_bir2(e, k, j_g, i_g)); }
    ECHO_INLINE Real get_ni2(int k)  const { return static_cast<Real>(v_ni2(e, k, j_g, i_g)); }
    ECHO_INLINE void set_ice2(int k, Real qi2_v, Real qir2_v, Real bir2_v, Real ni2_v) {
        v_qi2(e, k, j_g, i_g)  = StorageReal(qi2_v);
        v_qir2(e, k, j_g, i_g) = StorageReal(qir2_v);
        v_bir2(e, k, j_g, i_g) = StorageReal(bir2_v);
        v_ni2(e, k, j_g, i_g)  = StorageReal(ni2_v);
    }

    ECHO_INLINE Real th_bar(int k) const  { return v_th_bar(k, j_g, i_g); }
    ECHO_INLINE Real pi_bar(int k) const  { return v_pi_bar(k, j_g, i_g); }
    ECHO_INLINE Real rho_bar(int k) const { return Kokkos::max(Real(1.0e-5), static_cast<Real>(v_rho_dry(e, k, j_loc, i_loc))); }
    ECHO_INLINE Real dz_s(int k) const    { return v_dz_s(k, j_g, i_g); }

    ECHO_INLINE Real land_frac() const { return v_land_mask(j_g, i_g); }
    ECHO_INLINE void add_precip_rain(Real dmm) {
        v_pr_rain(e, j_g, i_g) += dmm;
        if (accum_snow && dmm > Real(0.0)) {
            const Real fl = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), v_land_mask(j_g, i_g)));
            if (fl > Real(0.01) && v_snow_swe(e, j_g, i_g) < Real(12.5) &&
                v_t_soil(e, 0, j_g, i_g) > static_cast<Real>(phys::T0) &&
                v_q_soil(e, 0, j_g, i_g) > Real(0.0)) {
                const auto sp = echo::surface::usda_soil_props(v_soil_type(j_g, i_g));
                const Real q0 = v_q_soil(e, 0, j_g, i_g);
                v_q_soil(e, 0, j_g, i_g) = Kokkos::max(Kokkos::min(q0, sp.theta_wilt),
                                                       Kokkos::min(sp.theta_sat, q0 + dmm / Real(100.0)));
            }
        }
    }
    ECHO_INLINE void add_precip_ice(Real dmm)  {
        v_pr_ice(e, j_g, i_g) += dmm;
        if (accum_snow && dmm > Real(0.0)) {
            Real fl = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), v_land_mask(j_g, i_g)));
            if (fl > Real(1.0e-4)) v_snow_swe(e, j_g, i_g) += dmm * fl;
        }
    }
};

// Exact 2 km surface albedo/emissivity & clear-sky 3D topographic solar slope/sky-view helpers
// shared by RAD-2 smooth-clear-sky 2x2 radiation interpolation (matches radiation_column.hpp bit-for-bit!)
ECHO_INLINE void rad2_eval_sfc_props(Real lm, Real icef, Real swe, Real alb_land, Real em_land,
                                     Real& alb_sfc, Real& em_sfc) {
    const Real f_land   = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), lm));
    const Real f_ice    = (Real(1.0) - f_land) * Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), icef));
    const Real f_wat    = Kokkos::max(Real(0.0), Real(1.0) - f_land - f_ice);
    const Real f_snow   = Kokkos::min(Real(1.0), Kokkos::max(Real(0.0), swe) / Real(25.0));
    const Real w_bare   = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(0.34) - alb_land) / Real(0.12)));
    const Real alb_snow = (Real(1.0) - f_snow) * alb_land + f_snow * Kokkos::max(alb_land, Real(0.55));
    const Real alb_l    = alb_land + w_bare * (alb_snow - alb_land);
    alb_sfc = f_land * alb_l + f_ice * Real(0.65) + f_wat * Real(0.07);
    const Real f_snow_em   = Kokkos::max(Real(0.0), (f_snow - Real(0.2)) / Real(0.8));
    const Real em_land_eff = em_land + f_snow_em * Kokkos::max(Real(0.0), Real(0.985) - em_land);
    em_sfc = f_land * em_land_eff + f_ice * Real(0.97) + f_wat * Real(0.985);
}

ECHO_INLINE Real rad2_clear_topo_sw_fac(Real slx_raw, Real sly_raw, Real svf_raw,
                                        Real mu0, Real s_e, Real s_n) {
    const Real slx = Kokkos::max(Real(-0.8), Kokkos::min(Real(0.8), slx_raw));
    const Real sly = Kokkos::max(Real(-0.8), Kokkos::min(Real(0.8), sly_raw));
    const Real svf = Kokkos::max(Real(0.55), Kokkos::min(Real(1.0), svf_raw));
    if (slx == Real(0.0) && sly == Real(0.0) && svf >= Real(0.999)) return Real(1.0);
    const Real inv_n   = Real(1.0) / Kokkos::sqrt(Real(1.0) + slx * slx + sly * sly);
    const Real mu_slp  = Kokkos::max(Real(0.0), (mu0 - slx * s_e - sly * s_n) * inv_n);
    const Real dir_fac = Kokkos::max(Real(0.0), Kokkos::min(Real(2.5), mu_slp / Kokkos::max(Real(0.08), mu0)));
    return Real(0.78) * dir_fac + Real(0.22) * svf;
}

// 100% Device-Resident column accessor for full & Q-DEIM radiation via shared ECHO_INLINE compute_radiation_column
struct Gale3DRadColumnDev {
    int e, j_g, i_g;
    int samp_idx;  // -1 => direct write to State views; >= 0 => write to Q-DEIM sample buffers
    bool has_2cat;
    View4D<Real> v_thp, v_pip, v_qv;
    View4D<StorageReal> v_qc, v_nc, v_qi, v_qir, v_bir, v_ni;
    View4D<Real> v_tke;
    View4D<StorageReal> v_qi2;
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
    ECHO_INLINE Real qc(int k) const  { return static_cast<Real>(v_qc(e, k, j_g, i_g)); }
    ECHO_INLINE Real nc(int k) const  { return static_cast<Real>(v_nc(e, k, j_g, i_g)); }
    ECHO_INLINE Real qi(int k) const  { return static_cast<Real>(v_qi(e, k, j_g, i_g)); }
    ECHO_INLINE Real qir(int k) const { return static_cast<Real>(v_qir(e, k, j_g, i_g)); }
    ECHO_INLINE Real bir(int k) const { return static_cast<Real>(v_bir(e, k, j_g, i_g)); }
    ECHO_INLINE Real ni(int k) const  { return static_cast<Real>(v_ni(e, k, j_g, i_g)); }
    ECHO_INLINE Real qi2(int k) const { return has_2cat ? static_cast<Real>(v_qi2(e, k, j_g, i_g)) : Real(0.0); }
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
                if (h1c == 0.0f && h2c == 0.0f) bits |= FLAT_IS_ZERO_H;
                fmask(j, i) = bits;
            });
    }
    halos_valid_          = false;
    last_halo_state_ptr_  = nullptr;
    last_halo_sim_time_s_ = -1.0e30;
    qcond_mask_valid_     = false;
    dphi_diab_pending_    = false;
    reset_ab2_history();

    // Auto-gated StorageReal post-physics wind history for 2nd-order AB2 trajectories (-1.83 GiB NA VRAM in BF16!)
    {
        const size_t ab2_req_bytes =
            static_cast<size_t>(ne) * static_cast<size_t>(nz) *
            (static_cast<size_t>(ny) * static_cast<size_t>(nx + 1) +
             static_cast<size_t>(ny + 1) * static_cast<size_t>(nx)) * sizeof(StorageReal);
        const double ab2_req_gib = static_cast<double>(ab2_req_bytes) / (1024.0 * 1024.0 * 1024.0);
        const bool cap_allows = (gcfg_.ab2_max_vram_gib < 0.0) || (ab2_req_gib <= gcfg_.ab2_max_vram_gib);
        ab2_enabled_ = gcfg_.enable_ab2_traj && cap_allows && (ne > 0) && (nz > 0) && (ny > 0) && (nx > 0);
        if (ab2_enabled_) {
            u_prev_post_ = View4D<StorageReal>("gale3d.u_prev_post", ne, nz, ny, nx + 1);
            v_prev_post_ = View4D<StorageReal>("gale3d.v_prev_post", ne, nz, ny + 1, nx);
        }
    }

    d_om_viol_ = View1D<int>("gale3d.d_om_viol", 1);
    h_om_viol_ = Kokkos::create_mirror_view(d_om_viol_);
    Kokkos::deep_copy(d_om_viol_, 0);

    // RAD-3: Cache exact domain lat/lon bounds once on device for O(1) nocturnal cadence detection
    if (grid_.lat.size() > 0 && grid_.lon.size() > 0 && ny > 0 && nx > 0) {
        auto g_lat = grid_.lat;
        auto g_lon = grid_.lon;
        double lat_min = 90.0, lat_max = -90.0;
        double lon_min = 360.0, lon_max = -360.0;
        Kokkos::parallel_reduce(
            "gale3d.latlon_bounds",
            Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>({0, 0}, {ny, nx}),
            KOKKOS_LAMBDA(int j, int i, double& lmin_la, double& lmax_la, double& lmin_lo, double& lmax_lo) {
                const double la = static_cast<double>(g_lat(ng + j, ng + i));
                const double lo = static_cast<double>(g_lon(ng + j, ng + i));
                if (la < lmin_la) lmin_la = la;
                if (la > lmax_la) lmax_la = la;
                if (lo < lmin_lo) lmin_lo = lo;
                if (lo > lmax_lo) lmax_lo = lo;
            },
            Kokkos::Min<double>(lat_min), Kokkos::Max<double>(lat_max),
            Kokkos::Min<double>(lon_min), Kokkos::Max<double>(lon_max));
        if (std::isfinite(lat_min) && std::isfinite(lat_max) &&
            std::isfinite(lon_min) && std::isfinite(lon_max) &&
            lat_min <= lat_max && lon_min <= lon_max) {
            lat_min_deg_ = lat_min;
            lat_max_deg_ = lat_max;
            lon_min_deg_ = lon_min;
            lon_max_deg_ = lon_max;
            has_latlon_bounds_ = true;
        }
    }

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

    // Always allocate sparse column & 32-col warp-coherent strip scratch (P3-A/C, sparse CFL, EOS repair)
    {
        const size_t n_cols = static_cast<size_t>(ne) * static_cast<size_t>(ny) * static_cast<size_t>(nx);
        const size_t n_strips_x = static_cast<size_t>((nx + 31) / 32);
        const size_t n_strips = static_cast<size_t>(ne) * static_cast<size_t>(ny) * n_strips_x;
        wet_col_flags_   = View1D<uint8_t>("gale3d.wet_col_flags", std::max<size_t>(1u, n_cols));
        wet_col_queue_   = View1D<int>("gale3d.wet_col_queue", std::max<size_t>(1u, n_cols));
        wet_strip_flags_ = View1D<uint8_t>("gale3d.wet_strip_flags", std::max<size_t>(1u, n_strips));
        wet_strip_queue_ = View1D<int>("gale3d.wet_strip_queue", std::max<size_t>(1u, n_strips));
        d_p3_counts_     = View1D<int>("gale3d.d_p3_counts", 2);
        h_p3_counts_     = Kokkos::create_mirror_view(d_p3_counts_);
        Kokkos::deep_copy(d_p3_counts_, 0);
        const size_t n_rad_quads = static_cast<size_t>(ne) * static_cast<size_t>(ny / 2) * static_cast<size_t>(nx / 2);
        rad_quad_smooth_ = View1D<uint8_t>("gale3d.rad_quad_smooth", std::max<size_t>(1u, n_rad_quads));
        Kokkos::deep_copy(rad_quad_smooth_, static_cast<uint8_t>(0u));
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
    hydro_mask3_     = View2D<uint64_t>("gale3d.hydro_mask3", nt_y_, nt_x_);
    hydro_mask4_     = View2D<uint64_t>("gale3d.hydro_mask4", nt_y_, nt_x_);
    hydro_p2_1_      = View2D<uint64_t>("gale3d.hydro_p2_1", nt_y_, nt_x_);
    hydro_p2_2_      = View2D<uint64_t>("gale3d.hydro_p2_2", nt_y_, nt_x_);
    hydro_p2_3_      = View2D<uint64_t>("gale3d.hydro_p2_3", nt_y_, nt_x_);
    hydro_p2_4_      = View2D<uint64_t>("gale3d.hydro_p2_4", nt_y_, nt_x_);
    hydro_dil1_      = View2D<uint64_t>("gale3d.hydro_dil1", nt_y_, nt_x_);
    hydro_dil2_      = View2D<uint64_t>("gale3d.hydro_dil2", nt_y_, nt_x_);
    hydro_dil3_      = View2D<uint64_t>("gale3d.hydro_dil3", nt_y_, nt_x_);
    hydro_dil4_      = View2D<uint64_t>("gale3d.hydro_dil4", nt_y_, nt_x_);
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
        nudge_k_start_ = nz;
        for (int k = 0; k < nz; ++k) {
            if (z_center_host_[static_cast<size_t>(k)] > 1400.0) {
                nudge_k_start_ = k;
                break;
            }
        }
    }

    if (mcfg_.enable_spectral_nudging && mcfg_.spectral_nudge_wavelength_m > 0.0 && nx > 0 && ny > 0 && nz > 0) {
        const double Lx = static_cast<double>(nx) * grid_.cfg.dx;
        const double Ly = static_cast<double>(ny) * grid_.cfg.dy;
        const int kx_max = std::min(12, std::min(nx - 1, std::max(0, static_cast<int>(std::floor(2.0 * Lx / mcfg_.spectral_nudge_wavelength_m)))));
        const int ky_max = std::min(12, std::min(ny - 1, std::max(0, static_cast<int>(std::floor(2.0 * Ly / mcfg_.spectral_nudge_wavelength_m)))));
        nudge_nmx_ = kx_max + 1;
        nudge_nmy_ = ky_max + 1;
        ensure_dct2_tables(nudge_nmx_, nudge_nmy_, 3);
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

    // S35-P2: Precompute 1D flat-column (h1==h2==0) reference & Rayleigh LUTs (< 4 KB, L1-resident; 0 sin() on flat cols!)
    const int nz = grid_.cfg.nz;
    flat_lut_valid_ = helm_.z_s.use_analytic && (nz > 0);
    if (flat_lut_valid_) {
        if (static_cast<int>(flat_z_s_.extent(0)) != nz) {
            flat_z_s_      = View1D<float>("gale3d.flat_z_s", nz);
            flat_dz_s_     = View1D<float>("gale3d.flat_dz_s", nz);
            flat_thb_      = View1D<float>("gale3d.flat_thb", nz);
            flat_thvb_     = View1D<float>("gale3d.flat_thvb", nz);
            flat_qvb_      = View1D<float>("gale3d.flat_qvb", nz);
            flat_rhob_     = View1D<float>("gale3d.flat_rhob", nz);
            flat_dthdz_    = View1D<float>("gale3d.flat_dthdz", nz);
            flat_dz_span_  = View1D<float>("gale3d.flat_dz_span", nz);
            flat_dzm_      = View1D<float>("gale3d.flat_dzm", nz);
            flat_thvm_     = View1D<float>("gale3d.flat_thvm", nz);
            flat_rw_       = View1D<float>("gale3d.flat_rw", nz);
            flat_dwk_      = View1D<float>("gale3d.flat_dwk", nz);
        }
        auto f_zs    = flat_z_s_;
        auto f_dzs   = flat_dz_s_;
        auto f_thb   = flat_thb_;
        auto f_thvb  = flat_thvb_;
        auto f_qvb   = flat_qvb_;
        auto f_rhob  = flat_rhob_;
        auto f_dthdz = flat_dthdz_;
        auto f_dzsp  = flat_dz_span_;
        auto f_dzm   = flat_dzm_;
        auto f_thvm  = flat_thvm_;
        auto f_rw    = flat_rw_;
        auto f_dwk   = flat_dwk_;
        auto h_zs    = helm_.z_s;
        auto r_thb   = ref_.theta_bar;
        auto r_thvb  = ref_.thetav_bar;
        auto r_qvb   = ref_.qv_bar;
        auto r_rhob  = ref_.rho_bar;
        const DzGridAccessor dz_grid{grid_.dzeta_s, grid_.db1_s, grid_.db2_s, helm_.h1_2d, helm_.h2_2d};
        const double alpha    = gcfg_.alpha_si;
        const double adt      = alpha * dt_new;
        const double n2_floor = gale_shb_n2_floor(dt_new, alpha);
        const double ray_depth = mcfg_.rayleigh_depth;
        const double ray_z0    = grid_.cfg.z_top - ray_depth;
        const double ray_amp   = (ray_depth > 0.0 && mcfg_.rayleigh_tau > 0.0) ? (1.0 / mcfg_.rayleigh_tau) : 0.0;
        Kokkos::parallel_for(
            "gale3d.build_flat_lut",
            Kokkos::RangePolicy<ExecSpace>(0, nz),
            KOKKOS_LAMBDA(int k) {
                const Real zk = h_zs.eval_col(0.0f, 0.0f, k);
                const float dzk = dz_grid.eval_col_f32(0.0f, 0.0f, k);
                f_zs(k)   = static_cast<float>(zk);
                f_dzs(k)  = dzk;
                f_thb(k)  = static_cast<float>(r_thb.eval_at_z(zk));
                f_thvb(k) = static_cast<float>(r_thvb.eval_at_z(zk));
                f_qvb(k)  = static_cast<float>(r_qvb.eval_at_z(zk));
                f_rhob(k) = static_cast<float>(r_rhob.eval_at_z(zk));

                double dz_sp = static_cast<double>(dzk);
                double dthdz = 0.0;
                if (nz > 1) {
                    const int km = (k == 0) ? 0 : ((k == nz - 1) ? (nz - 2) : (k - 1));
                    const int kp = (k == 0) ? 1 : ((k == nz - 1) ? (nz - 1) : (k + 1));
                    const Real zm = h_zs.eval_col(0.0f, 0.0f, km);
                    const Real zp = h_zs.eval_col(0.0f, 0.0f, kp);
                    dz_sp = static_cast<double>(zp - zm);
                    dthdz = (static_cast<double>(r_thb.eval_at_z(zp)) -
                             static_cast<double>(r_thb.eval_at_z(zm))) / dz_sp;
                }
                f_dzsp(k)  = static_cast<float>(dz_sp);
                f_dthdz(k) = static_cast<float>(dthdz);

                if (k < nz - 1) {
                    double dzm = 0.0, thvm = 0.0, rw = 0.0, dwk = 1.0;
                    compute_ray_dw_hoisted(h_zs, r_thvb, 0.0f, 0.0f, k, adt, n2_floor,
                                           ray_z0, ray_depth, ray_amp, dzm, thvm, rw, dwk);
                    f_dzm(k)  = static_cast<float>(dzm);
                    f_thvm(k) = static_cast<float>(thvm);
                    f_rw(k)   = static_cast<float>(rw);
                    f_dwk(k)  = static_cast<float>(dwk);
                } else {
                    f_dzm(k)  = 1.0f;
                    f_thvm(k) = f_thvb(k);
                    f_rw(k)   = 0.0f;
                    f_dwk(k)  = 1.0f;
                }
            });
    }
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
    dphi_diab_pending_ = false;
    qcond_mask_valid_  = false;
    reset_ab2_history();
    helm_.reset_warm_start();
    reset_mass_baselines(state);
    invalidate_halos();
}

void Gale3DDycore::sync_rho_dry_after_iau(State& state) {
    const int ne = grid_.cfg.n_ens;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;
    const bool has_moist = mcfg_.enable_microphysics;
    const bool use_msf   = grid_.cfg.enable_map_factors;
    auto rd     = rho_dry_;
    auto r_thb  = ref_.theta_bar;
    auto r_pib  = ref_.pi_bar;
    auto r_qvb  = ref_.qv_bar;
    auto g_gxw  = grid_.gx_w;
    auto g_gyw  = grid_.gy_w;
    auto g_msf  = grid_.msf;
    auto s_u    = state.u;
    auto s_v    = state.v;
    auto s_w    = state.w;
    auto s_thp  = state.theta_p;
    auto s_pip  = state.pi_p;
    auto s_qv   = state.qv;

    // Single coalesced pass: resync conservative rho_dry_ to EOS + enforce bottom terrain-slip
    // w(0) = m * (u_s * gx_w(0) + v_s * gy_w(0)) & rigid-lid w(nz) = 0 after each IAU step.
    // Strictly NO dphi_diab_ injection (IAU applies balanced dpi_p; TRAP-DA-1) and preserves
    // initial mass baselines intact.
    Kokkos::parallel_for(
        "gale3d.sync_rho_after_iau",
        make_policy_4d({0, 0, 0, 0}, {ne, nz, ny, nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            const int gj = ng + j;
            const int gi = ng + i;
            const double th_t = static_cast<double>(r_thb(k, gj, gi)) + static_cast<double>(s_thp(e, k, gj, gi));
            const double pi_t = static_cast<double>(r_pib(k, gj, gi)) + static_cast<double>(s_pip(e, k, gj, gi));
            const double qv_t = has_moist ? Kokkos::max(0.0, static_cast<double>(s_qv(e, k, gj, gi)))
                                          : static_cast<double>(r_qvb(k, gj, gi));
            rd(e, k, j, i) = compute_ideal_rho(th_t, pi_t, qv_t);
            if (k == 0) {
                const double mc = use_msf ? static_cast<double>(g_msf(gj, gi)) : 1.0;
                const double us = 0.5 * (static_cast<double>(s_u(e, 0, gj, gi)) +
                                         static_cast<double>(s_u(e, 0, gj, gi + 1)));
                const double vs = 0.5 * (static_cast<double>(s_v(e, 0, gj, gi)) +
                                         static_cast<double>(s_v(e, 0, gj + 1, gi)));
                s_w(e, 0, gj, gi)  = static_cast<Real>(mc * (us * static_cast<double>(g_gxw(0, gj, gi)) +
                                                             vs * static_cast<double>(g_gyw(0, gj, gi))));
                s_w(e, nz, gj, gi) = Real(0.0);
            }
        });
    reset_ab2_history();
    helm_.reset_warm_start();
    qcond_mask_valid_ = false;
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
    auto qi2   = state.qi2;
    auto pr    = state.precip_rain;
    auto pi    = state.precip_ice;
    const bool has_moist = mcfg_.enable_microphysics;
    const bool has_2cat  = has_moist && mcfg_.enable_p3_ice && mcfg_.enable_p3_2cat_ice && state.has_p3_2cat();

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
                double qt = static_cast<double>(qv(0, k, gj, gi)) +
                            static_cast<double>(qc(0, k, gj, gi)) +
                            static_cast<double>(qr(0, k, gj, gi)) +
                            static_cast<double>(qi(0, k, gj, gi));
                if (has_2cat) qt += static_cast<double>(qi2(0, k, gj, gi));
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
    // Alias 4 FP32 scratch views inside idle FP64 rhs_ & dphi_ + idle helm_.s_xkm1 (0 B extra VRAM!)
    static_assert(sizeof(double) == 2 * sizeof(float), "FP32 alias into FP64 scratch requires IEEE-754 double/float");
    const size_t n_cells = static_cast<size_t>(ny) * static_cast<size_t>(nx) * static_cast<size_t>(nz);
    float* rhs_f_ptr  = reinterpret_cast<float*>(rhs_.data());
    float* dphi_f_ptr = reinterpret_cast<float*>(dphi_.data());
    GaleView3DUnmanaged<float> km(rhs_f_ptr, ny, nx, nz);
    GaleView3DUnmanaged<float> tmp_a(rhs_f_ptr + n_cells, ny, nx, nz);   // cell dry mass M_cell for conservative qv
    GaleView3DUnmanaged<float> tend(dphi_f_ptr, ny, nx, nz);
    GaleView3DUnmanaged<float> tmp_b(dphi_f_ptr + n_cells, ny, nx, nz);  // fused second tendency / Filter6 scratch
    auto qv_g = helm_.s_xkm1;  // idle FP32 GaleLayout view holding staged qv for fused (thp, qv) Smag!
    auto g_dz = grid_.dz_s;
    auto g_zs = grid_.z_s;
    auto im2f = helm_.inv_m2_f;
    auto m2d  = m_2d_;
    const bool use_msf  = grid_.cfg.enable_map_factors;

    const bool do_smag  = mcfg_.enable_turbulence && (mcfg_.smag_cs > 0.0 || mcfg_.k_min > 0.0);
    const bool do_diff6 = (diff_6th_factor_ > 0.0 && nx >= 8 && ny >= 8);
    const bool do_vert  = !mcfg_.enable_pbl_tke;
    if (!do_smag && !do_diff6) return;

    // Single monotonic pass of 6th-order filter (1x0.10 scalar / 1x0.06 UV; <= 0.16 for strict monotonicity):
    // doubles 4*dx convective core retention (tau: 40 -> 80 min) while keeping 2*dx damping tight (~9.5 min)
    // and halving Filter6 bandwidth/ALU!
    const Real fac    = do_diff6 ? static_cast<Real>(std::min(0.16, diff_6th_factor_)) : Real(0);
    const Real fac_uv = do_diff6 ? static_cast<Real>(std::min(0.10, 0.6 * static_cast<double>(fac))) : Real(0);

    if (do_smag) {
        // Track 3 Exp A: HRRR v4 (km_opt=4) / ICON-D2 2D horizontal Smagorinsky:
        // honor mcfg_.smag_cs directly (default 0.20, preserves 0.0 for Straka constant-K) and use
        // horizontal scalar Pr_t_horiz = 1.0 (Kh_h = Km) while keeping vertical Pr_t (3D LES / do_vert) untouched!
        const float cs_smag  = (mcfg_.smag_cs > 0.0) ? static_cast<float>(mcfg_.smag_cs) : 0.0f;
        const float cs2_dxdy = cs_smag * cs_smag * dx_f * dy_f;
        const float inv_pr_h = static_cast<float>(1.0 / std::max(0.1, mcfg_.prandtl_t_horiz));
        const float inv_pr_v = static_cast<float>(1.0 / std::max(0.1, mcfg_.prandtl_t));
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

        // Stage M_cell -> tmp_a and qv -> qv_g with 32x33 SRAM transpose on GPU (0 sector amp!)
        if (has_moist) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
            const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
            const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
            const size_t shmem_st = 2u * FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
            Kokkos::parallel_for(
                "gale3d.stage_qv_mass_sram",
                make_gale_trans_team_policy(nz * nty * ntx, shmem_st),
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
                    FfslScratchF2D s_m(team.team_scratch(0), T, FFSL_TRANS_PAD);
                    FfslScratchF2D s_q(team.team_scratch(0), T, FFSL_TRANS_PAD);
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                        const int lj = idx >> 5;
                        const int li = idx & 31;
                        if (lj < jcnt && li < icnt) {
                            const int j = j0 + lj, i = i0 + li;
                            const int gj = ng + j, gi = ng + i;
                            s_m(lj, li) = static_cast<float>(g_dz(k, gj, gi)) * static_cast<float>(rdry(e, k, j, i));
                            s_q(lj, li) = static_cast<float>(s_qv(e, k, gj, gi));
                        }
                    });
                    team.team_barrier();
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                        const int lj = idx & 31;
                        const int li = idx >> 5;
                        if (lj < jcnt && li < icnt) {
                            const int j = j0 + lj, i = i0 + li;
                            const float im2 = use_msf ? im2f(j, i) : 1.0f;
                            tmp_a(j, i, k) = Kokkos::max(1.0e-12f, im2 * s_m(lj, li));
                            qv_g(j, i, k)  = s_q(lj, li);
                        }
                    });
                });
#else
            Kokkos::parallel_for(
                "gale3d.stage_qv_mass",
                make_gale_mixed_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const int gj = ng + j, gi = ng + i;
                    const float im2 = use_msf ? im2f(j, i) : 1.0f;
                    const float dzk = static_cast<float>(g_dz(k, gj, gi));
                    tmp_a(j, i, k) = Kokkos::max(1.0e-12f, im2 * dzk * static_cast<float>(rdry(e, k, j, i)));
                    qv_g(j, i, k)  = static_cast<float>(s_qv(e, k, gj, gi));
                });
#endif
        }

        // 1. FFSL-5: Fused (theta', qv) Smagorinsky sharing 5-pt km loads -> SRAM 2-subpass Filter6!
        Kokkos::parallel_for(
            "gale3d.smag_tend_thp_qv",
            make_gale_policy_3d(ny, nx, nz),
            KOKKOS_LAMBDA(int j, int i, int k) {
                const int im = per_x ? ((i == 0) ? (nx - 1) : (i - 1)) : ((i > 0) ? (i - 1) : 0);
                const int ip = per_x ? ((i == nx - 1) ? 0 : (i + 1))   : ((i < nx - 1) ? (i + 1) : (nx - 1));
                const int jm = per_y ? ((j == 0) ? (ny - 1) : (j - 1)) : ((j > 0) ? (j - 1) : 0);
                const int jp = per_y ? ((j == ny - 1) ? 0 : (j + 1))   : ((j < ny - 1) ? (j + 1) : (ny - 1));
                const float im2_c  = use_msf ? im2f(j, i) : 1.0f;
                const float mc_msf = use_msf ? m2d(j, i) : 1.0f;
                const float m2_c   = mc_msf * mc_msf;

                const float kh_c = Kokkos::min(k_cap_h * im2_c, km(j, i, k) * inv_pr_h);
                const float kh_e = Kokkos::min(k_cap_h * (use_msf ? im2f(j, ip) : 1.0f), km(j, ip, k) * inv_pr_h);
                const float kh_w = Kokkos::min(k_cap_h * (use_msf ? im2f(j, im) : 1.0f), km(j, im, k) * inv_pr_h);
                const float kh_n = Kokkos::min(k_cap_h * (use_msf ? im2f(jp, i) : 1.0f), km(jp, i, k) * inv_pr_h);
                const float kh_s = Kokkos::min(k_cap_h * (use_msf ? im2f(jm, i) : 1.0f), km(jm, i, k) * inv_pr_h);
                const float kh_v_c = do_vert ? Kokkos::min(k_cap_h * im2_c, km(j, i, k) * inv_pr_v) : 0.0f;
                const float ke = 0.5f * (kh_c + kh_e);
                const float kw = 0.5f * (kh_c + kh_w);
                const float kn = 0.5f * (kh_c + kh_n);
                const float ks = 0.5f * (kh_c + kh_s);

                const float tc = static_cast<float>(thp(j, i, k));
                float t_th = m2_c * ((ke * (static_cast<float>(thp(j, ip, k)) - tc) -
                                      kw * (tc - static_cast<float>(thp(j, im, k)))) * inv_dx2_f +
                                     (kn * (static_cast<float>(thp(jp, i, k)) - tc) -
                                      ks * (tc - static_cast<float>(thp(jm, i, k)))) * inv_dy2_f);

                if (do_vert) {
                    const int gj = ng + j, gi = ng + i;
                    const float dzk = static_cast<float>(g_dz(k, gj, gi));
                    float dz_min_v = dzk;
                    if (k > 0)      dz_min_v = Kokkos::min(dz_min_v, static_cast<float>(g_zs(k, gj, gi) - g_zs(k - 1, gj, gi)));
                    if (k < nz - 1) dz_min_v = Kokkos::min(dz_min_v, static_cast<float>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi)));
                    const float kv = Kokkos::min(k_cap_vf * dzk * dz_min_v, 0.25f * kh_v_c);
                    if (k > 0) {
                        const float dzb = static_cast<float>(g_zs(k, gj, gi) - g_zs(k - 1, gj, gi));
                        t_th += kv * (static_cast<float>(thp(j, i, k - 1)) - tc) / (dzk * dzb);
                    }
                    if (k < nz - 1) {
                        const float dzt = static_cast<float>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi));
                        t_th += kv * (static_cast<float>(thp(j, i, k + 1)) - tc) / (dzk * dzt);
                    }
                }
                tend(j, i, k) = do_diff6 ? (tc + dt_f * t_th) : t_th;

                if (has_moist) {
                    const float m_e_f = use_msf ? (0.5f * (mc_msf + m2d(j, ip))) : 1.0f;
                    const float m_w_f = use_msf ? (0.5f * (mc_msf + m2d(j, im))) : 1.0f;
                    const float m_n_f = use_msf ? (0.5f * (mc_msf + m2d(jp, i))) : 1.0f;
                    const float m_s_f = use_msf ? (0.5f * (mc_msf + m2d(jm, i))) : 1.0f;

                    const float mc   = tmp_a(j, i, k);
                    const float mf_e = Kokkos::min(mc, tmp_a(j, ip, k));
                    const float mf_w = Kokkos::min(tmp_a(j, im, k), mc);
                    const float mf_n = Kokkos::min(mc, tmp_a(jp, i, k));
                    const float mf_s = Kokkos::min(tmp_a(jm, i, k), mc);

                    const float qc   = qv_g(j, i, k);
                    const float fx_e = mf_e * (ke * (m_e_f * m_e_f)) * (qv_g(j, ip, k) - qc) * inv_dx2_f;
                    const float fx_w = mf_w * (kw * (m_w_f * m_w_f)) * (qc - qv_g(j, im, k)) * inv_dx2_f;
                    const float fy_n = mf_n * (kn * (m_n_f * m_n_f)) * (qv_g(jp, i, k) - qc) * inv_dy2_f;
                    const float fy_s = mf_s * (ks * (m_s_f * m_s_f)) * (qc - qv_g(jm, i, k)) * inv_dy2_f;
                    float f_div = (fx_e - fx_w) + (fy_n - fy_s);

                    if (do_vert) {
                        const int gj = ng + j, gi = ng + i;
                        const float z_c = static_cast<float>(g_zs(k, gj, gi));
                        if (k > 0) {
                            const float dzb = z_c - static_cast<float>(g_zs(k - 1, gj, gi));
                            const float kh_b = Kokkos::min(k_cap_h * im2_c, km(j, i, k - 1) * inv_pr_v);
                            const float kv_b = Kokkos::min(k_cap_vf * dzb * dzb, 0.25f * 0.5f * (kh_v_c + kh_b));
                            const float mf_b = Kokkos::min(mc, tmp_a(j, i, k - 1));
                            f_div += mf_b * (kv_b / (dzb * dzb)) * (qv_g(j, i, k - 1) - qc);
                        }
                        if (k < nz - 1) {
                            const float dzt = static_cast<float>(g_zs(k + 1, gj, gi)) - z_c;
                            const float kh_t = Kokkos::min(k_cap_h * im2_c, km(j, i, k + 1) * inv_pr_v);
                            const float kv_t = Kokkos::min(k_cap_vf * dzt * dzt, 0.25f * 0.5f * (kh_v_c + kh_t));
                            const float mf_t = Kokkos::min(mc, tmp_a(j, i, k + 1));
                            f_div += mf_t * (kv_t / (dzt * dzt)) * (qv_g(j, i, k + 1) - qc);
                        }
                    }
                    const float qn = Kokkos::max(0.0f, qc + (dt_f / mc) * f_div);
                    if (do_diff6) {
                        tmp_b(j, i, k) = qn;
                    } else {
                        s_qv(e, k, ng + j, ng + i) = static_cast<Real>(qn);
                    }
                }
            });
        if (do_diff6) {
            diff6_cell_1pass_sram_dev("gale3d.diff6_thp_1p_sram", tend, thp, ny, nx, 0, nz, per_x, per_y, fac);
            if (has_moist) {
                diff6_qv_mw_1pass_sram_dev("gale3d.diff6_qv_1p_sram", tmp_b, s_qv, tmp_a, e, ny, nx, nz, ng, per_x, per_y, fac);
            }
        } else {
            Kokkos::parallel_for(
                "gale3d.smag_apply_thp",
                make_gale_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    thp(j, i, k) = static_cast<Real>(static_cast<float>(thp(j, i, k)) + dt_f * tend(j, i, k));
                });
        }

        // 2. FFSL-5: Fused (u, v) Conservative Face-Averaged Km Flux Smag sharing km loads -> SRAM 2-subpass Filter6!
        Kokkos::parallel_for(
            "gale3d.smag_tend_uv",
            make_gale_policy_3d(ny, nx, nz),
            KOKKOS_LAMBDA(int j, int i, int k) {
                const int im = per_x ? ((i == 0) ? (nx - 1) : (i - 1)) : ((i > 0) ? (i - 1) : 0);
                const int ip = per_x ? ((i == nx - 1) ? 0 : (i + 1))   : ((i < nx - 1) ? (i + 1) : (nx - 1));
                const int jm = per_y ? ((j == 0) ? (ny - 1) : (j - 1)) : ((j > 0) ? (j - 1) : 0);
                const int jp = per_y ? ((j == ny - 1) ? 0 : (j + 1))   : ((j < ny - 1) ? (j + 1) : (ny - 1));
                const int il = (i == 0) ? (nx - 1) : (i - 1);
                const int js = (j == 0) ? (ny - 1) : (j - 1);

                const float km_c  = km(j, i, k);
                const float km_w  = km(j, il, k);
                const float km_s  = km(js, i, k);
                const float km_n  = km(jp, i, k);
                const float km_e  = km(j, ip, k);

                // u-face (j, i)
                const float uc = static_cast<float>(u(j, i, k));
                if (!per_x && i == 0) {
                    tend(j, i, k) = do_diff6 ? uc : 0.0f;
                } else {
                    const int im_u = per_x ? ((i == 0) ? (nx - 1) : (i - 1)) : (i - 1);
                    const float ku_c = 0.5f * (km_c + km_w);
                    const float ku_n = 0.5f * (ku_c + 0.5f * (km_n + km(jp, il, k)));
                    const float ku_s = 0.5f * (ku_c + 0.5f * (km(jm, i, k) + km(jm, il, k)));
                    const float m_fu = use_msf ? (0.5f * (m2d(j, il) + m2d(j, i))) : 1.0f;
                    float tu = (m_fu * m_fu) * ((km_c * (static_cast<float>(u(j, i + 1, k)) - uc) -
                                                 km_w * (uc - static_cast<float>(u(j, im_u, k)))) * inv_dx2_f +
                                                (ku_n * (static_cast<float>(u(jp, i, k)) - uc) -
                                                 ku_s * (uc - static_cast<float>(u(jm, i, k)))) * inv_dy2_f);
                    if (do_vert) {
                        const int gj = ng + j, gi = ng + i;
                        const float dzk = static_cast<float>(g_dz(k, gj, gi));
                        float dz_min_v = dzk;
                        if (k > 0)      dz_min_v = Kokkos::min(dz_min_v, static_cast<float>(g_zs(k, gj, gi) - g_zs(k - 1, gj, gi)));
                        if (k < nz - 1) dz_min_v = Kokkos::min(dz_min_v, static_cast<float>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi)));
                        const float kv = Kokkos::min(k_cap_vf * dzk * dz_min_v, 0.25f * ku_c);
                        if (k > 0)      tu += kv * (static_cast<float>(u(j, i, k - 1)) - uc) / (dzk * static_cast<float>(g_zs(k, gj, gi) - g_zs(k - 1, gj, gi)));
                        if (k < nz - 1) tu += kv * (static_cast<float>(u(j, i, k + 1)) - uc) / (dzk * static_cast<float>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi)));
                    }
                    tend(j, i, k) = do_diff6 ? (uc + dt_f * tu) : tu;
                }

                // v-face (j, i)
                const float vc = static_cast<float>(v(j, i, k));
                if (!per_y && j == 0) {
                    tmp_b(j, i, k) = do_diff6 ? vc : 0.0f;
                } else {
                    const int jm_v = per_y ? ((j == 0) ? (ny - 1) : (j - 1)) : (j - 1);
                    const float kv_c = 0.5f * (km_c + km_s);
                    const float kv_e = 0.5f * (kv_c + 0.5f * (km_e + km(js, ip, k)));
                    const float kv_w = 0.5f * (kv_c + 0.5f * (km(j, im, k) + km(js, im, k)));
                    const float m_fv = use_msf ? (0.5f * (m2d(js, i) + m2d(j, i))) : 1.0f;
                    float tv = (m_fv * m_fv) * ((kv_e * (static_cast<float>(v(j, ip, k)) - vc) -
                                                 kv_w * (vc - static_cast<float>(v(j, im, k)))) * inv_dx2_f +
                                                (km_c * (static_cast<float>(v(j + 1, i, k)) - vc) -
                                                 km_s * (vc - static_cast<float>(v(jm_v, i, k)))) * inv_dy2_f);
                    if (do_vert) {
                        const int gj = ng + j, gi = ng + i;
                        const float dzk = static_cast<float>(g_dz(k, gj, gi));
                        float dz_min_v = dzk;
                        if (k > 0)      dz_min_v = Kokkos::min(dz_min_v, static_cast<float>(g_zs(k, gj, gi) - g_zs(k - 1, gj, gi)));
                        if (k < nz - 1) dz_min_v = Kokkos::min(dz_min_v, static_cast<float>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi)));
                        const float kv = Kokkos::min(k_cap_vf * dzk * dz_min_v, 0.25f * kv_c);
                        if (k > 0)      tv += kv * (static_cast<float>(v(j, i, k - 1)) - vc) / (dzk * static_cast<float>(g_zs(k, gj, gi) - g_zs(k - 1, gj, gi)));
                        if (k < nz - 1) tv += kv * (static_cast<float>(v(j, i, k + 1)) - vc) / (dzk * static_cast<float>(g_zs(k + 1, gj, gi) - g_zs(k, gj, gi)));
                    }
                    tmp_b(j, i, k) = do_diff6 ? (vc + dt_f * tv) : tv;
                }
            });
        if (do_diff6) {
            diff6_u_1pass_sram_dev("gale3d.diff6_u_1p_sram", tend,  u, ny, nx, nz, per_x, per_y, fac_uv);
            diff6_v_1pass_sram_dev("gale3d.diff6_v_1p_sram", tmp_b, v, ny, nx, nz, per_x, per_y, fac_uv);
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
            Kokkos::parallel_for(
                "gale3d.smag_apply_v",
                make_gale_policy_3d(ny + 1, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    if (j < ny) {
                        v(j, i, k) = static_cast<Real>(static_cast<float>(v(j, i, k)) + dt_f * tmp_b(j, i, k));
                    } else if (per_y) {
                        v(ny, i, k) = static_cast<Real>(static_cast<float>(v(ny, i, k)) + dt_f * tmp_b(0, i, k));
                    }
                });
        }

        // 3. w Conservative Face-Averaged Km Flux Smag (+ SRAM 2-subpass monotonic Diff6; k = 1..nz-1)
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
            diff6_cell_1pass_sram_dev("gale3d.diff6_w_1p_sram", tend, w, ny, nx, 1, nz, per_x, per_y, fac);
        } else {
            Kokkos::parallel_for(
                "gale3d.smag_apply_w",
                make_gale_policy_3d(ny, nx, nz, 1),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    w(j, i, k) = static_cast<Real>(static_cast<float>(w(j, i, k)) + dt_f * tend(j, i, k));
                });
        }
    } else if (do_diff6) {
        // Standalone single-pass 6th-order monotonic filter when Smagorinsky is disabled
        diff6_cell_pass_dev("gale3d.diff6_thp_s1", thp, tmp_b, ny, nx, 0, nz, per_x, per_y, fac);
        Kokkos::parallel_for(
            "gale3d.diff6_thp_wb",
            make_gale_policy_3d(ny, nx, nz),
            KOKKOS_LAMBDA(int j, int i, int k) {
                thp(j, i, k) = static_cast<Real>(tmp_b(j, i, k));
            });
        diff6_cell_pass_dev("gale3d.diff6_w_s1", w, tmp_b, ny, nx, 1, nz, per_x, per_y, fac);
        Kokkos::parallel_for(
            "gale3d.diff6_w_wb",
            make_gale_policy_3d(ny, nx, nz, 1),
            KOKKOS_LAMBDA(int j, int i, int k) {
                w(j, i, k) = static_cast<Real>(tmp_b(j, i, k));
            });
        apply_diff6_u_faces(u, tend, ny, nx, 0, nz, per_x, per_y, fac_uv);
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
            diff6_qv_mw_to_state_dev("gale3d.diff6_qv_nd1", tmp_b, s_qv, tmp_a, e, ny, nx, nz, ng, per_x, per_y, fac);
        }
    }
}

void Gale3DDycore::step_member_dynamics(State& state, int e, double dt, bool compute_res, double ab2_gamma) {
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
    const bool has_2cat = mcfg_.enable_microphysics && mcfg_.enable_p3_ice &&
                          mcfg_.enable_p3_2cat_ice && state.has_p3_2cat();
    auto s_qi2 = state.qi2;

    auto r_rhob = ref_.rho_bar;
    auto r_thb  = ref_.theta_bar;
    auto r_thvb = ref_.thetav_bar;
    auto r_qvb  = ref_.qv_bar;
    auto r_pib  = ref_.pi_bar;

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
    // Step 1A: Stage horizontal advection velocities (s_u, s_v) -> (u_a, v_a)
    //          with optional AB2 temporal extrapolation + post-AB2 CFL check,
    //          save true post-physics (u^n, v^n) for next step (B1-TRAP-1),
    //          and run sparse CFL clamp BEFORE Step 1B so Omega_a uses the
    //          EXACT same horizontal velocity (u_a, v_a) as Step 2 (exact
    //          terrain-following metric cancellation over steep mountains!).
    // -------------------------------------------------------------------------
    const bool use_dav_rim = (grid_.cfg.bc_x == BoundaryType::Davies) ||
                             (grid_.cfg.bc_y == BoundaryType::Davies);
    Ab2ColScaleView ab2_col_scale(reinterpret_cast<float*>(rhs_.data()), ny, nx);
    const int s2_viol_mask = stage_step2_uv_and_check_cfl_dev(
        e, ny, nx, nz, ng, grid_.cfg.dx, grid_.cfg.dy, dt, per_x, per_y, use_msf,
        ab2_gamma, use_dav_rim, mcfg_.davies_width, davies_wt_,
        u_prev_post_, v_prev_post_,
        s_thp, r_thb, helm_.z_s, h1_2d, h2_2d, fmask, ab2_col_scale,
        m2d, s_u, s_v, u_a, v_a, wet_col_flags_);
    if (ab2_enabled_) {
        auto up = u_prev_post_;
        auto vp = v_prev_post_;
        Kokkos::parallel_for(
            "gale3d.save_ab2_prev_uv",
            make_policy_3d({0, 0, 0}, {nz, ny, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const int gj = ng + j, gi = ng + i;
                up(e, k, j, i) = StorageReal(s_u(e, k, gj, gi));
                if (i == nx - 1) up(e, k, j, nx) = StorageReal(s_u(e, k, gj, ng + nx));
                vp(e, k, j, i) = StorageReal(s_v(e, k, gj, gi));
                if (j == ny - 1) vp(e, k, ny, i) = StorageReal(s_v(e, k, ng + ny, gi));
            });
    }
    if (s2_viol_mask != 0) {
        limit_uv_from_flags_dev(ny, nx, nz, grid_.cfg.dx, grid_.cfg.dy, dt, per_x, per_y, use_msf,
                                s2_viol_mask, m2d, u_a, v_a, rhs_, dphi_, wet_col_flags_, wet_col_queue_);
    }
    const bool chk_nan = check_nan_enabled();
    const int chk_step = step_counter_ + 1;
    const int chk_ne   = grid_.cfg.n_ens;
    if (chk_nan) {
        report_first_nan_3d("Step1A_StageUV", "u_adv", chk_step, e, chk_ne, ny, nx + 1, nz, u_a);
        report_first_nan_3d("Step1A_StageUV", "v_adv", chk_step, e, chk_ne, ny + 1, nx, nz, v_a);
    }

    // -------------------------------------------------------------------------
    // Step 1B: Compute exact contravariant vertical velocity Omega_a directly
    //          from (s_w, u_a, v_a) into w_buf_ with flat-column skip, hoisted
    //          dh1/dh2, and fused vertical-monotonicity check!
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
                        const double u_lo = 0.5 * (static_cast<double>(u_a(j, i, k - 1)) +
                                                   static_cast<double>(u_a(j, i + 1, k - 1)));
                        const double u_hi = 0.5 * (static_cast<double>(u_a(j, i, k)) +
                                                   static_cast<double>(u_a(j, i + 1, k)));
                        const double v_lo = 0.5 * (static_cast<double>(v_a(j, i, k - 1)) +
                                                   static_cast<double>(v_a(j + 1, i, k - 1)));
                        const double v_hi = 0.5 * (static_cast<double>(v_a(j, i, k)) +
                                                   static_cast<double>(v_a(j + 1, i, k)));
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
        Kokkos::BOr<int>(om_violated));
    prof.ms_step1_om += prof_lap_ms(prof_on, t_lap);
    if (chk_nan) {
        report_first_nan_3d("Step1B_Omega", "omega_a", chk_step, e, chk_ne, ny, nx, nz + 1, w_b);
    }

    // -------------------------------------------------------------------------
    // Step 2: 100% Device-Resident 3D Strang-Split Conservative FFSL Advection of
    //         (thp, phi, u, v, w) using alternating X<->Y order on odd steps.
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

        // Run sparse PAV projection on Omega_a ONLY if Step 1B detected a monotonicity violation!
        if (om_violated != 0) {
            limit_om_z_pav_from_flags_dev(ny, nx, nz, 0.5 * dt, dz_grid, w_b, wet_col_flags_, wet_col_queue_);
        }

        auto h_zs   = helm_.z_s;
        auto wxf    = helm_.wxf;
        auto wyf    = helm_.wyf;
        auto wv     = helm_.wv;
        auto wm     = helm_.wm;
        auto cor    = coriolis_;
        const bool has_moist = mcfg_.enable_microphysics;
        const bool has_cor   = grid_.cfg.enable_coriolis;
        const bool has_diab  = mcfg_.enable_surface || mcfg_.enable_pbl_tke ||
                               mcfg_.enable_radiation || mcfg_.enable_microphysics;
        const bool use_dphi_diab_s2 = has_diab && dphi_diab_pending_ && (dphi_diab_.size() > 0);
        auto dphi_diab_s2 = dphi_diab_;
        const double inv_a2dt = 1.0 / (alpha * alpha * dt);

        // 2A. Exact Robert (1981) / ENDGame 2-time-level SISL departure-point explicit beta-terms
        //     (hoisted 5-pt h1/h2 + exact flat-column skip of zx/zy/fk + Lagrangian dphi_diab co-location!)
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
                        const double dd0  = use_dphi_diab_s2 ? static_cast<double>(dphi_diab_s2(e, 0, j, i)) : 0.0;
                        const double phi0 = phys::cp * static_cast<double>(s_pip(e, 0, gj, gi)) + dd0;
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
                        const double dd_pm  = use_dphi_diab_s2 ? static_cast<double>(dphi_diab_s2(e, k - 1, j, i)) : 0.0;
                        const double phi_pm = phys::cp * static_cast<double>(s_pip(e, k - 1, gj, gi)) + dd_pm;
                        phi_a(j, i, k - 1) = static_cast<Real>(
                            phi_pm - (inv_a2dt / static_cast<double>(wm(j, i, k - 1))) * (val_prev - fk));
                        val_k += f_prev;
                        if (k == nz - 1) {
                            const double dd_last  = use_dphi_diab_s2 ? static_cast<double>(dphi_diab_s2(e, k, j, i)) : 0.0;
                            const double phi_last = phys::cp * static_cast<double>(s_pip(e, k, gj, gi)) + dd_last;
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
        if (chk_nan) {
            report_first_nan_3d("Step2A_ThpPhi", "thp_adv", chk_step, e, chk_ne, ny, nx, nz, thp_b);
            report_first_nan_3d("Step2A_ThpPhi", "phi_adv", chk_step, e, chk_ne, ny, nx, nz, phi_a);
        }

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
        if (chk_nan) {
            report_first_nan_3d("Step2B_U", "u_adv", chk_step, e, chk_ne, ny, nx + 1, nz, u_a);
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
        if (chk_nan) {
            report_first_nan_3d("Step2C_V", "v_adv", chk_step, e, chk_ne, ny + 1, nx, nz, v_a);
        }

        // 2D. Advect interior w* = w^n + beta*dt*(-thv*grad_z(phi^n) + g*(thvp^n/thv - qcond) - rw*w^n)
        //     -> w_b(j, i, k+1) (B6-Gated-BE: n2_ex_si === 0; 100% physical static dw_ref!)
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
                                          ? (static_cast<double>(s_qc(e, 0, gj, gi) + s_qr(e, 0, gj, gi) + s_qi(e, 0, gj, gi)) +
                                             (has_2cat ? static_cast<double>(s_qi2(e, 0, gj, gi)) : 0.0))
                                          : 0.0;
                    for (int k = 0; k < nwi; ++k) {
                        ra(j, i, k) = static_cast<float>(im2_c * 0.5 * (rdry(e, k, j, i) + rdry(e, k + 1, j, i)));

                        double dzm = 0.0, thvm = 0.0, rw = 0.0, dwk = 1.0;
                        compute_ray_dw_hoisted(h_zs, r_thvb, h1c, h2c, k, adt, n2_floor, ray_z0, ray_depth, ray_amp,
                                               dzm, thvm, rw, dwk);
                        const Real z1_r       = static_cast<Real>(h_zs.eval_col(h1c, h2c, k + 1));
                        const double phin_hi  = phys::cp * static_cast<double>(s_pip(e, k + 1, gj, gi));
                        const double dphi_dz  = (phin_hi - phin_lo) / dzm;
                        const double thvpn_hi = compute_thvp_hoisted(static_cast<double>(s_thp(e, k + 1, gj, gi)), z1_r,
                                                                     r_thb, r_qvb, s_qv, e, k + 1, gj, gi, has_moist);
                        const double thvpn_m  = 0.5 * (thvpn_lo + thvpn_hi);
                        const double qcond_hi = load_qcond
                                                    ? (static_cast<double>(s_qc(e, k + 1, gj, gi) + s_qr(e, k + 1, gj, gi) + s_qi(e, k + 1, gj, gi)) +
                                                       (has_2cat ? static_cast<double>(s_qi2(e, k + 1, gj, gi)) : 0.0))
                                                    : 0.0;
                        const double qcond    = load_qcond ? (0.5 * (qcond_lo + qcond_hi)) : 0.0;
                        const double wn_k     = static_cast<double>(s_w(e, k + 1, gj, gi));
                        const double w_star   = wn_k +
                                                beta * dt * (-thvm * dphi_dz + phys::g * (thvpn_m / thvm - qcond) - rw * wn_k);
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
            if (chk_nan) {
                report_first_nan_3d("Step2D_W", "w_adv", chk_step, e, chk_ne, ny, nx, nz + 1, w_b);
            }
        }
    }
    prof.ms_step2_ffsl += prof_lap_ms(prof_on, t_lap);

    // 2E. Conservative 2D horizontal Smagorinsky (WRF km_opt=4, including qv) + 2-subpass monotonic Filter6
    apply_smagorinsky_and_filter6(state, e, dt);
    prof.ms_smag_f6 += prof_lap_ms(prof_on, t_lap);
    if (chk_nan) {
        report_first_nan_3d("Step2E_SmagF6", "thp_adv", chk_step, e, chk_ne, ny, nx, nz, thp_b);
        report_first_nan_3d("Step2E_SmagF6", "u_adv", chk_step, e, chk_ne, ny, nx + 1, nz, u_a);
        report_first_nan_3d("Step2E_SmagF6", "v_adv", chk_step, e, chk_ne, ny + 1, nx, nz, v_a);
        report_first_nan_3d("Step2E_SmagF6", "w_adv", chk_step, e, chk_ne, ny, nx, nz + 1, w_b);
        if (mcfg_.enable_microphysics) {
            report_first_nan_4d("Step2E_SmagF6", "qv", chk_step, e, chk_ne, nz, ny, nx, ng, s_qv);
        }
    }

    // -------------------------------------------------------------------------
    // Step 3: S35-P2 Bank-Free 32x33 SRAM Transpose + Fused 3.3a+3.3b + 1D Flat-Col LUT
    //         + FP32 Inner Math + Dead dphi_diab Writeback Removal!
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
    const int  nt_y_q    = nt_y_;
    const int  nt_x_q    = nt_x_;
    (void)nt_y_q;
    (void)nt_x_q;
    const FlatColLut flut{
        flat_lut_valid_,
        flat_z_s_, flat_dz_s_, flat_thb_, flat_thvb_, flat_qvb_, flat_rhob_,
        flat_dthdz_, flat_dz_span_,
        flat_dzm_, flat_thvm_, flat_rw_, flat_dwk_
    };
    const float alpha_f         = static_cast<float>(alpha);
    const float dt_f            = static_cast<float>(dt);
    const float adt_f           = static_cast<float>(adt);
    const float bdt_f           = static_cast<float>(beta * dt);
    const float n2_floor_f      = static_cast<float>(n2_floor);
    const float inv_dx_f        = static_cast<float>(inv_dx);
    const float inv_dy_f        = static_cast<float>(inv_dy);
    const float cp_f            = static_cast<float>(phys::cp);
    const float g_f             = static_cast<float>(phys::g);
    const float ray_z0_f        = static_cast<float>(ray_z0);
    const float inv_ray_depth_f = (ray_depth > 0.0) ? static_cast<float>(1.0 / ray_depth) : 0.0f;
    const float ray_amp_f       = static_cast<float>(ray_amp);

    // 3.3a Arrival-Point Alpha-Terms for (u_adv_, v_adv_) — Stateless (k, ty, tx) 32x32 GPU SRAM Transpose!
    //      Zero [4]-element carry arrays -> ~35 regs/thread, 0 local-memory spills, 75-100% SM90 occupancy!
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    {
        const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const size_t shmem_33a =
            FfslScratchF2D::shmem_size(FFSL_TRANS_TILE + 1, FFSL_TRANS_PAD + 1) +
            (has_cor ? 2u * FfslScratchF2D::shmem_size(FFSL_TRANS_TILE + 1, FFSL_TRANS_PAD + 1) : 0u);
        Kokkos::parallel_for(
            "gale3d.provisional_uv_sram",
            make_gale_trans_team_policy(nz * nty * ntx, shmem_33a),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                constexpr int T = FFSL_TRANS_TILE;
                const int rank = team.league_rank();
                const int tx   = rank % ntx;
                const int rem  = rank / ntx;
                const int ty   = rem % nty;
                const int k    = rem / nty;
                const int j0   = ty * T;
                const int i0   = tx * T;
                const int jcnt = Kokkos::min(int(T), ny - j0);
                const int icnt = Kokkos::min(int(T), nx - i0);

                FfslScratchF2D s_pip_t(team.team_scratch(0), T + 1, FFSL_TRANS_PAD + 1);
                FfslScratchF2D s_u_t, s_v_t;
                if (has_cor) {
                    s_u_t = FfslScratchF2D(team.team_scratch(0), T + 1, FFSL_TRANS_PAD + 1);
                    s_v_t = FfslScratchF2D(team.team_scratch(0), T + 1, FFSL_TRANS_PAD + 1);
                }

                // Coalesced i-stride-1 load of (T+1)x(T+1) haloed tile (handles periodic & open wrap cleanly!)
                const int j_north_g = (j0 + jcnt < ny) ? (j0 + jcnt) : 0;
                const int i_east_g  = (i0 + icnt < nx) ? (i0 + icnt) : 0;
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, (T + 1) * (T + 1)), [&](int idx) {
                    const int lj = idx / (T + 1);
                    const int li = idx - lj * (T + 1);
                    if (lj > jcnt || li > icnt) return;
                    const int j_cell = (lj < jcnt) ? (j0 + lj) : j_north_g;
                    const int i_cell = (li < icnt) ? (i0 + li) : i_east_g;
                    const int gj = ng + j_cell;
                    const int gi = ng + i_cell;
                    s_pip_t(lj, li) = static_cast<float>(s_pip(e, k, gj, gi));
                    if (has_cor) {
                        const int gi_u = ng + ((li < icnt) ? (i0 + li) : (i0 + icnt));
                        const int gj_v = ng + ((lj < jcnt) ? (j0 + lj) : (j0 + jcnt));
                        s_u_t(lj, li) = static_cast<float>(s_u(e, k, gj, gi_u));
                        s_v_t(lj, li) = static_cast<float>(s_v(e, k, gj_v, gi));
                    }
                });
                team.team_barrier();

                // Coalesced j-stride-1 compute & writeback into GaleLayout u_a / v_a!
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                    const int lj = idx & 31;
                    const int li = idx >> 5;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j  = j0 + lj, i  = i0 + li;
                    const int ip = (i + 1 == nx) ? 0 : (i + 1);
                    const int jp = (j + 1 == ny) ? 0 : (j + 1);
                    const bool act_x   = per_x || (i < nx - 1);
                    const bool act_y   = per_y || (j < ny - 1);
                    const uint8_t fm   = fmask(j, i);
                    const bool is_fl   = (fm & FLAT_IS_ZERO_H) != 0u;
                    const bool slope_e = act_x && ((fm & FLAT_SLOPE_E) != 0u);
                    const bool slope_n = act_y && ((fm & FLAT_SLOPE_N) != 0u);
                    const float h1c    = is_fl ? 0.0f : h1_2d(j, i);
                    const float h2c    = is_fl ? 0.0f : h2_2d(j, i);
                    const Real  z_c_r  = (is_fl && flut.valid) ? static_cast<Real>(flut.z_s(k)) : h_zs.eval_col(h1c, h2c, k);
                    const float thvb_c = (is_fl && flut.valid) ? flut.thvb(k) : static_cast<float>(r_thvb.eval_at_z(z_c_r));
                    const float gz_c   = (slope_e || slope_n) ? static_cast<float>(gz_phin(j, i, k)) : 0.0f;
                    const float phin_c = cp_f * s_pip_t(lj, li);

                    if (act_x) {
                        const float phin_e = cp_f * s_pip_t(lj, li + 1);
                        float dphi_dx = (phin_e - phin_c) * inv_dx_f;
                        float thv_f   = thvb_c;
                        if (slope_e) {
                            const Real  z_e_r = h_zs.eval_col(h1_2d(j, ip), h2_2d(j, ip), k);
                            const float zx_e  = (static_cast<float>(z_e_r) - static_cast<float>(z_c_r)) * inv_dx_f;
                            if (zx_e != 0.0f) dphi_dx -= zx_e * 0.5f * (gz_c + static_cast<float>(gz_phin(j, ip, k)));
                            thv_f = 0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_e_r)));
                        }
                        float cor_u = 0.0f;
                        if (has_cor) {
                            const float f_u    = static_cast<float>(0.5 * (cor(j, i) + cor(j, ip)));
                            const float v_at_u = 0.25f * (s_v_t(lj, li) + s_v_t(lj + 1, li) +
                                                          s_v_t(lj, li + 1) + s_v_t(lj + 1, li + 1));
                            cor_u = f_u * v_at_u;
                        }
                        const float m_e = msf_face_x_f32(m2d, use_msf, j, i, ip);
                        u_a(j, i + 1, k) = static_cast<Real>(
                            static_cast<float>(u_a(j, i + 1, k)) + adt_f * (cor_u - m_e * thv_f * dphi_dx));
                    }
                    if (act_y) {
                        const float phin_n = cp_f * s_pip_t(lj + 1, li);
                        float dphi_dy = (phin_n - phin_c) * inv_dy_f;
                        float thv_f   = thvb_c;
                        if (slope_n) {
                            const Real  z_n_r = h_zs.eval_col(h1_2d(jp, i), h2_2d(jp, i), k);
                            const float zy_n  = (static_cast<float>(z_n_r) - static_cast<float>(z_c_r)) * inv_dy_f;
                            if (zy_n != 0.0f) dphi_dy -= zy_n * 0.5f * (gz_c + static_cast<float>(gz_phin(jp, i, k)));
                            thv_f = 0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_n_r)));
                        }
                        float cor_v = 0.0f;
                        if (has_cor) {
                            const float f_v    = static_cast<float>(0.5 * (cor(j, i) + cor(jp, i)));
                            const float u_at_v = 0.25f * (s_u_t(lj, li) + s_u_t(lj, li + 1) +
                                                          s_u_t(lj + 1, li) + s_u_t(lj + 1, li + 1));
                            cor_v = -f_v * u_at_v;
                        }
                        const float m_n = msf_face_y_f32(m2d, use_msf, j, jp, i);
                        v_a(j + 1, i, k) = static_cast<Real>(
                            static_cast<float>(v_a(j + 1, i, k)) + adt_f * (cor_v - m_n * thv_f * dphi_dy));
                    }
                });
            });
    }

    // 3.3b Arrival-Point Alpha-Terms for (w_buf_, thp_buf_) — 16x16 1-Col/Thread GPU SRAM Transpose!
    //      Zero [4]-element arrays -> 5.4 KB SMEM (vs 32 KB), ~55 regs/thread (0 spills), 4x more blocks!
    //      Terrain-slip-exact B6-Gated-BE: centers excess BE/CN splitting around w_kin (om_dep = w_dep - w_kin)
    //      and clamps dw_sup_face to [-dzm, +dzm], preventing steep-terrain inversion blowups!
    if (nz > 1) {
        const int ntx16 = (nx + TILE_N - 1) / TILE_N;
        const int nty16 = (ny + TILE_N - 1) / TILE_N;
        const size_t shmem_33b =
            (3u + (has_moist ? 3u : 0u)) * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1);
        Kokkos::parallel_for(
            "gale3d.provisional_w_thp_sram",
            make_gale_trans_team_policy(nty16 * ntx16, shmem_33b),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int tx   = team.league_rank() % ntx16;
                const int ty   = team.league_rank() / ntx16;
                const int j0   = ty * TILE_N;
                const int i0   = tx * TILE_N;
                const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
                const int icnt = Kokkos::min(int(TILE_N), nx - i0);
                const bool tile_qcond = has_moist && (!use_qcond_mask || qcond_mask(ty, tx) != 0ULL);

                FfslScratchF2D s_pip0(team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D s_pip1(team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D s_th_t(team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D s_qv_t, s_qc_t, s_ql_t;
                if (has_moist) {
                    s_qv_t = FfslScratchF2D(team.team_scratch(0), TILE_N, TILE_N + 1);
                    s_qc_t = FfslScratchF2D(team.team_scratch(0), TILE_N, TILE_N + 1);
                    s_ql_t = FfslScratchF2D(team.team_scratch(0), TILE_N, TILE_N + 1);
                }

                if (team.team_size() == TILE_N * TILE_N) {
                    const int tid  = team.team_rank();
                    const int lj_g = tid & 15, li_g = tid >> 4;
                    const int jg   = j0 + lj_g, ig   = i0 + li_g;
                    const bool ok_g = (lj_g < jcnt && li_g < icnt);

                    const int li_r = tid & 15, lj_r = tid >> 4;
                    const int jr   = j0 + lj_r, ir   = i0 + li_r;
                    const bool ok_r = (lj_r < jcnt && li_r < icnt);

                    const uint8_t fm   = ok_g ? fmask(jg, ig) : 0u;
                    const bool is_fl   = (fm & FLAT_IS_ZERO_H) != 0u;
                    const bool has_gxy = (fm & FLAT_HAS_GXYW) != 0u;
                    const float h1c    = ok_g ? h1_2d(jg, ig) : 0.0f;
                    const float h2c    = ok_g ? h2_2d(jg, ig) : 0.0f;
                    const float mc     = (ok_g && use_msf) ? m2d(jg, ig) : 1.0f;

                    float dh1_x = 0.0f, dh2_x = 0.0f, inv2dx_i = 0.0f;
                    float dh1_y = 0.0f, dh2_y = 0.0f, inv2dy_j = 0.0f;
                    if (ok_g && has_gxy) {
                        const int gj_g = ng + jg, gi_g = ng + ig;
                        const int gim = (gi_g > 0) ? (gi_g - 1) : 0;
                        const int gip = (gi_g < nx_t - 1) ? (gi_g + 1) : (nx_t - 1);
                        if (gip > gim) {
                            dh1_x    = static_cast<float>(h_topo1(gj_g, gip) - h_topo1(gj_g, gim));
                            dh2_x    = static_cast<float>(h_topo2(gj_g, gip) - h_topo2(gj_g, gim));
                            inv2dx_i = static_cast<float>(inv_2dx_s(gi_g));
                        }
                        const int gjm = (gj_g > 0) ? (gj_g - 1) : 0;
                        const int gjp = (gj_g < ny_t - 1) ? (gj_g + 1) : (ny_t - 1);
                        if (gjp > gjm) {
                            dh1_y    = static_cast<float>(h_topo1(gjp, gi_g) - h_topo1(gjm, gi_g));
                            dh2_y    = static_cast<float>(h_topo2(gjp, gi_g) - h_topo2(gjm, gi_g));
                            inv2dy_j = static_cast<float>(inv_2dy_s(gj_g));
                        }
                    }

                    // Preload k=0 (s_pip, s_thp, s_qv, s_qc) coalesced in i
                    if (ok_r) {
                        const int gj = ng + jr, gi = ng + ir;
                        s_pip0(lj_r, li_r) = static_cast<float>(s_pip(e, 0, gj, gi));
                        s_th_t(lj_r, li_r) = static_cast<float>(s_thp(e, 0, gj, gi));
                        if (has_moist) {
                            s_qv_t(lj_r, li_r) = static_cast<float>(s_qv(e, 0, gj, gi));
                            if (tile_qcond) {
                                const float ql0 = static_cast<float>(s_qc(e, 0, gj, gi));
                                s_ql_t(lj_r, li_r) = ql0;
                                s_qc_t(lj_r, li_r) = ql0 + static_cast<float>(s_qr(e, 0, gj, gi) + s_qi(e, 0, gj, gi)) +
                                                     (has_2cat ? static_cast<float>(s_qi2(e, 0, gj, gi)) : 0.0f);
                            } else {
                                s_ql_t(lj_r, li_r) = 0.0f;
                                s_qc_t(lj_r, li_r) = 0.0f;
                            }
                        }
                    }
                    team.team_barrier();

                    float thp_m1 = 0.0f, thp_c = 0.0f, thp_p1 = 0.0f;
                    float thpd_lo = 0.0f, thvpd_lo = 0.0f, qcond_lo = 0.0f, ql_lo = 0.0f;
                    float dz_span_lo = 0.0f, g_ex_lo = 0.0f, g_ex_sup_lo = 0.0f;
                    float om_dep_lo = 0.0f;  // surface kinematic slip: w(0) === w_kin(0) -> om_dep(0) === 0!
                    Real  z0_r = Real(0);
                    if (ok_g) {
                        thp_m1 = thp_c = s_th_t(lj_g, li_g);
                        z0_r            = (is_fl && flut.valid) ? static_cast<Real>(flut.z_s(0)) : h_zs.eval_col(h1c, h2c, 0);
                        thpd_lo         = static_cast<float>(thp_b(jg, ig, 0));
                        const float qv0 = has_moist ? s_qv_t(lj_g, li_g) : 0.0f;
                        thvpd_lo        = compute_thvp_f32(thpd_lo, qv0, is_fl, flut, z0_r, r_thb, r_qvb, 0, has_moist);
                        qcond_lo        = tile_qcond ? s_qc_t(lj_g, li_g) : 0.0f;
                        ql_lo           = tile_qcond ? s_ql_t(lj_g, li_g) : 0.0f;
                    }
                    team.team_barrier();

                    // Preload k=1 s_thp for k=0 g_ex_lo
                    if (ok_r) {
                        s_th_t(lj_r, li_r) = static_cast<float>(s_thp(e, 1, ng + jr, ng + ir));
                    }
                    team.team_barrier();
                    if (ok_g) {
                        thp_p1 = s_th_t(lj_g, li_g);
                        const float dz0 = (is_fl && flut.valid) ? flut.dz_s(0) : dz_grid.eval_col_f32(h1c, h2c, 0);
                        float dthdz_0 = 0.0f;
                        compute_g_ex_use_f32(thp_m1, thp_c, thp_p1, is_fl, flut, h_zs, h1c, h2c,
                                             dz0, r_thb, r_thvb, 0, nz, dt_f, alpha_f,
                                             dthdz_0, dz_span_lo, g_ex_lo, g_ex_sup_lo);
                    }
                    team.team_barrier();

                    for (int k = 0; k < nz - 1; ++k) {
                        const bool cur0 = ((k & 1) == 0);
                        auto& sp_cur = cur0 ? s_pip0 : s_pip1;
                        auto& sp_nxt = cur0 ? s_pip1 : s_pip0;

                        if (ok_r) {
                            const int gj = ng + jr, gi = ng + ir;
                            sp_nxt(lj_r, li_r) = static_cast<float>(s_pip(e, k + 1, gj, gi));
                            if (k + 2 < nz) s_th_t(lj_r, li_r) = static_cast<float>(s_thp(e, k + 2, gj, gi));
                            if (has_moist) {
                                s_qv_t(lj_r, li_r) = static_cast<float>(s_qv(e, k + 1, gj, gi));
                                if (tile_qcond) {
                                    const float ql_n = static_cast<float>(s_qc(e, k + 1, gj, gi));
                                    s_ql_t(lj_r, li_r) = ql_n;
                                    s_qc_t(lj_r, li_r) = ql_n + static_cast<float>(s_qr(e, k + 1, gj, gi) + s_qi(e, k + 1, gj, gi)) +
                                                         (has_2cat ? static_cast<float>(s_qi2(e, k + 1, gj, gi)) : 0.0f);
                                }
                            }
                        }
                        team.team_barrier();

                        if (ok_g) {
                            const float s_thp_p2 = (k + 2 < nz) ? s_th_t(lj_g, li_g) : thp_p1;
                            const float dz_hi = (is_fl && flut.valid) ? flut.dz_s(k + 1) : dz_grid.eval_col_f32(h1c, h2c, k + 1);
                            float dthdz_hi = 0.0f, dz_span_hi = 0.0f, g_ex_hi = 0.0f, g_ex_sup_hi = 0.0f;
                            compute_g_ex_use_f32(thp_c, thp_p1, s_thp_p2, is_fl, flut, h_zs, h1c, h2c,
                                                 dz_hi, r_thb, r_thvb, k + 1, nz, dt_f, alpha_f,
                                                 dthdz_hi, dz_span_hi, g_ex_hi, g_ex_sup_hi);

                            float dzm = 0.0f, thvm = 0.0f, rw = 0.0f, dwk = 1.0f;
                            compute_ray_dw_f32(is_fl, flut, h_zs, r_thvb, h1c, h2c, k,
                                               adt_f, n2_floor_f, ray_z0_f, inv_ray_depth_f, ray_amp_f,
                                               dzm, thvm, rw, dwk);
                            const Real  z1_r     = (is_fl && flut.valid) ? static_cast<Real>(flut.z_s(k + 1)) : h_zs.eval_col(h1c, h2c, k + 1);
                            const float phin_c   = cp_f * sp_cur(lj_g, li_g);
                            const float phin_hi  = cp_f * sp_nxt(lj_g, li_g);
                            const float dphi_dz  = (phin_hi - phin_c) / dzm;
                            const float thpd_hi  = static_cast<float>(thp_b(jg, ig, k + 1));
                            const float qv_hi    = has_moist ? s_qv_t(lj_g, li_g) : 0.0f;
                            const float thvpd_hi = compute_thvp_f32(thpd_hi, qv_hi, is_fl, flut, z1_r, r_thb, r_qvb, k + 1, has_moist);
                            const float thvpd_m  = 0.5f * (thvpd_lo + thvpd_hi);
                            const float qcond_hi = tile_qcond ? s_qc_t(lj_g, li_g) : 0.0f;
                            const float qcond    = tile_qcond ? (0.5f * (qcond_lo + qcond_hi)) : 0.0f;
                            const float ql_hi    = tile_qcond ? s_ql_t(lj_g, li_g) : 0.0f;
                            const float qc_m     = tile_qcond ? (0.5f * (ql_lo + ql_hi)) : 0.0f;

                            const float n2_ex_sup_face = (g_f / thvm) * 0.5f * (g_ex_sup_lo + g_ex_sup_hi);
                            const float fw_arr_raw     = -thvm * dphi_dz + g_f * (thvpd_m / thvm - qcond);
                            const float w_dep_k        = static_cast<float>(w_b(jg, ig, k + 1));
                            const float dth_moist_pred = tile_qcond
                                ? compute_moist_buoy_pred_f32(qc_m, w_dep_k, thvm, thvpd_m, phin_c, phin_hi,
                                                              z0_r, z1_r, r_pib, adt_f, rw, n2_ex_sup_face)
                                : 0.0f;

                            float w_kin_hi = 0.0f;
                            if (has_gxy && (g_ex_lo > 0.0f || g_ex_hi > 0.0f || g_ex_sup_lo > 0.0f || g_ex_sup_hi > 0.0f)) {
                                const float gxk = (dh1_x * static_cast<float>(b1_w(k + 1)) + dh2_x * static_cast<float>(b2_w(k + 1))) * inv2dx_i;
                                const float gyk = (dh1_y * static_cast<float>(b1_w(k + 1)) + dh2_y * static_cast<float>(b2_w(k + 1))) * inv2dy_j;
                                if (gxk != 0.0f || gyk != 0.0f) {
                                    const float u_lo = 0.5f * (static_cast<float>(u_a(jg, ig, k))     + static_cast<float>(u_a(jg, ig + 1, k)));
                                    const float u_hi = 0.5f * (static_cast<float>(u_a(jg, ig, k + 1)) + static_cast<float>(u_a(jg, ig + 1, k + 1)));
                                    const float v_lo = 0.5f * (static_cast<float>(v_a(jg, ig, k))     + static_cast<float>(v_a(jg + 1, ig, k)));
                                    const float v_hi = 0.5f * (static_cast<float>(v_a(jg, ig, k + 1)) + static_cast<float>(v_a(jg + 1, ig, k + 1)));
                                    w_kin_hi = mc * (0.5f * (u_lo + u_hi) * gxk + 0.5f * (v_lo + v_hi) * gyk);
                                }
                            }
                            const float w_dep_scale = Kokkos::max(0.25f, 1.0f - bdt_f * rw + bdt_f * dt_f * n2_ex_sup_face);
                            const float om_dep_hi   = ((w_dep_k - bdt_f * fw_arr_raw) - (1.0f - bdt_f * rw) * w_kin_hi) / w_dep_scale;
                            const float dw_sup_face = Kokkos::fmax(-dzm, Kokkos::fmin(dzm, dt_f * om_dep_hi));
                            w_b(jg, ig, k + 1)      = static_cast<Real>(
                                w_dep_k + adt_f * (fw_arr_raw + g_f * (dth_moist_pred / thvm) + n2_ex_sup_face * dw_sup_face));

                            if (g_ex_lo > 0.0f || g_ex_sup_lo > 0.0f) {
                                const float om_c_dep  = 0.5f * (om_dep_lo + om_dep_hi);
                                const float dw_dep_lo = Kokkos::fmax(-dz_span_lo, Kokkos::fmin(dz_span_lo, dt_f * om_c_dep));
                                thp_b(jg, ig, k)      = static_cast<Real>(thpd_lo + dw_dep_lo * (alpha_f * g_ex_lo + g_ex_sup_lo));
                            }

                            thp_m1      = thp_c;
                            thp_c       = thp_p1;
                            thp_p1      = s_thp_p2;
                            dz_span_lo  = dz_span_hi;
                            g_ex_lo     = g_ex_hi;
                            g_ex_sup_lo = g_ex_sup_hi;
                            z0_r        = z1_r;
                            thpd_lo     = thpd_hi;
                            thvpd_lo    = thvpd_hi;
                            qcond_lo    = qcond_hi;
                            ql_lo       = ql_hi;
                            om_dep_lo   = om_dep_hi;
                        }
                        team.team_barrier();
                    }
                    if (ok_g && (g_ex_lo > 0.0f || g_ex_sup_lo > 0.0f)) {
                        const float om_c_top   = 0.5f * om_dep_lo;
                        const float dw_dep_top = Kokkos::fmax(-dz_span_lo, Kokkos::fmin(dz_span_lo, dt_f * om_c_top));
                        thp_b(jg, ig, nz - 1)  = static_cast<Real>(thpd_lo + dw_dep_top * (alpha_f * g_ex_lo + g_ex_sup_lo));
                    }
                } else {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                        const int lj = idx >> 4, li = idx & 15;
                        const int j = j0 + lj, i = i0 + li;
                        if (j >= ny || i >= nx) return;
                        const int gj = ng + j, gi = ng + i;
                        const uint8_t fm   = fmask(j, i);
                        const bool is_fl   = (fm & FLAT_IS_ZERO_H) != 0u;
                        const bool has_gxy = (fm & FLAT_HAS_GXYW) != 0u;
                        const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                        const float mc  = use_msf ? m2d(j, i) : 1.0f;
                        float dh1_x = 0.0f, dh2_x = 0.0f, inv2dx_i = 0.0f;
                        float dh1_y = 0.0f, dh2_y = 0.0f, inv2dy_j = 0.0f;
                        if (has_gxy) {
                            const int gim = (gi > 0) ? (gi - 1) : 0;
                            const int gip = (gi < nx_t - 1) ? (gi + 1) : (nx_t - 1);
                            if (gip > gim) {
                                dh1_x = static_cast<float>(h_topo1(gj, gip) - h_topo1(gj, gim));
                                dh2_x = static_cast<float>(h_topo2(gj, gip) - h_topo2(gj, gim));
                                inv2dx_i = static_cast<float>(inv_2dx_s(gi));
                            }
                            const int gjm = (gj > 0) ? (gj - 1) : 0;
                            const int gjp = (gj < ny_t - 1) ? (gj + 1) : (ny_t - 1);
                            if (gjp > gjm) {
                                dh1_y = static_cast<float>(h_topo1(gjp, gi) - h_topo1(gjm, gi));
                                dh2_y = static_cast<float>(h_topo2(gjp, gi) - h_topo2(gjm, gi));
                                inv2dy_j = static_cast<float>(inv_2dy_s(gj));
                            }
                        }

                        float s_thp_m1 = static_cast<float>(s_thp(e, 0, gj, gi));
                        float s_thp_c  = s_thp_m1;
                        float s_thp_p1 = static_cast<float>(s_thp(e, 1, gj, gi));
                        float dthdz_lo = 0.0f, dz_span_lo = 0.0f, g_ex_lo = 0.0f, g_ex_sup_lo = 0.0f;
                        const float dz0 = (is_fl && flut.valid) ? flut.dz_s(0) : dz_grid.eval_col_f32(h1c, h2c, 0);
                        compute_g_ex_use_f32(s_thp_m1, s_thp_c, s_thp_p1, is_fl, flut, h_zs, h1c, h2c, dz0,
                                             r_thb, r_thvb, 0, nz, dt_f, alpha_f,
                                             dthdz_lo, dz_span_lo, g_ex_lo, g_ex_sup_lo);
                        Real z0_r = (is_fl && flut.valid) ? static_cast<Real>(flut.z_s(0)) : h_zs.eval_col(h1c, h2c, 0);
                        float phin_c    = cp_f * static_cast<float>(s_pip(e, 0, gj, gi));
                        float thpd_lo   = static_cast<float>(thp_b(j, i, 0));
                        const float qv0 = has_moist ? static_cast<float>(s_qv(e, 0, gj, gi)) : 0.0f;
                        float thvpd_lo  = compute_thvp_f32(thpd_lo, qv0, is_fl, flut, z0_r, r_thb, r_qvb, 0, has_moist);
                        float ql_lo     = tile_qcond ? static_cast<float>(s_qc(e, 0, gj, gi)) : 0.0f;
                        float qcond_lo  = tile_qcond
                                              ? (ql_lo + static_cast<float>(s_qr(e, 0, gj, gi) + s_qi(e, 0, gj, gi)) +
                                                 (has_2cat ? static_cast<float>(s_qi2(e, 0, gj, gi)) : 0.0f))
                                              : 0.0f;
                        float om_dep_lo = 0.0f;

                        for (int k = 0; k < nz - 1; ++k) {
                            const float s_thp_p2 = (k + 2 < nz) ? static_cast<float>(s_thp(e, k + 2, gj, gi)) : s_thp_p1;
                            const float dz_hi = (is_fl && flut.valid) ? flut.dz_s(k + 1) : dz_grid.eval_col_f32(h1c, h2c, k + 1);
                            float dthdz_hi = 0.0f, dz_span_hi = 0.0f, g_ex_hi = 0.0f, g_ex_sup_hi = 0.0f;
                            compute_g_ex_use_f32(s_thp_c, s_thp_p1, s_thp_p2, is_fl, flut, h_zs, h1c, h2c, dz_hi,
                                                 r_thb, r_thvb, k + 1, nz, dt_f, alpha_f,
                                                 dthdz_hi, dz_span_hi, g_ex_hi, g_ex_sup_hi);
                            float dzm = 0.0f, thvm = 0.0f, rw = 0.0f, dwk = 1.0f;
                            compute_ray_dw_f32(is_fl, flut, h_zs, r_thvb, h1c, h2c, k,
                                               adt_f, n2_floor_f, ray_z0_f, inv_ray_depth_f, ray_amp_f,
                                               dzm, thvm, rw, dwk);
                            const Real  z1_r     = (is_fl && flut.valid) ? static_cast<Real>(flut.z_s(k + 1)) : h_zs.eval_col(h1c, h2c, k + 1);
                            const float phin_hi  = cp_f * static_cast<float>(s_pip(e, k + 1, gj, gi));
                            const float dphi_dz  = (phin_hi - phin_c) / dzm;
                            const float thpd_hi  = static_cast<float>(thp_b(j, i, k + 1));
                            const float qv_hi    = has_moist ? static_cast<float>(s_qv(e, k + 1, gj, gi)) : 0.0f;
                            const float thvpd_hi = compute_thvp_f32(thpd_hi, qv_hi, is_fl, flut, z1_r, r_thb, r_qvb, k + 1, has_moist);
                            const float thvpd_m  = 0.5f * (thvpd_lo + thvpd_hi);
                            const float ql_hi    = tile_qcond ? static_cast<float>(s_qc(e, k + 1, gj, gi)) : 0.0f;
                            const float qcond_hi = tile_qcond
                                                       ? (ql_hi + static_cast<float>(s_qr(e, k + 1, gj, gi) + s_qi(e, k + 1, gj, gi)) +
                                                          (has_2cat ? static_cast<float>(s_qi2(e, k + 1, gj, gi)) : 0.0f))
                                                       : 0.0f;
                            const float qcond    = tile_qcond ? (0.5f * (qcond_lo + qcond_hi)) : 0.0f;
                            const float qc_m     = tile_qcond ? (0.5f * (ql_lo + ql_hi)) : 0.0f;

                            const float n2_ex_sup_face = (g_f / thvm) * 0.5f * (g_ex_sup_lo + g_ex_sup_hi);
                            const float fw_arr_raw     = -thvm * dphi_dz + g_f * (thvpd_m / thvm - qcond);
                            const float w_dep_k        = static_cast<float>(w_b(j, i, k + 1));
                            const float dth_moist_pred = tile_qcond
                                ? compute_moist_buoy_pred_f32(qc_m, w_dep_k, thvm, thvpd_m, phin_c, phin_hi,
                                                              z0_r, z1_r, r_pib, adt_f, rw, n2_ex_sup_face)
                                : 0.0f;
                            float w_kin_hi = 0.0f;
                            if (has_gxy && (g_ex_lo > 0.0f || g_ex_hi > 0.0f || g_ex_sup_lo > 0.0f || g_ex_sup_hi > 0.0f)) {
                                const float gxk = (dh1_x * static_cast<float>(b1_w(k + 1)) + dh2_x * static_cast<float>(b2_w(k + 1))) * inv2dx_i;
                                const float gyk = (dh1_y * static_cast<float>(b1_w(k + 1)) + dh2_y * static_cast<float>(b2_w(k + 1))) * inv2dy_j;
                                if (gxk != 0.0f || gyk != 0.0f) {
                                    const float u_lo = 0.5f * (static_cast<float>(u_a(j, i, k))     + static_cast<float>(u_a(j, i + 1, k)));
                                    const float u_hi = 0.5f * (static_cast<float>(u_a(j, i, k + 1)) + static_cast<float>(u_a(j, i + 1, k + 1)));
                                    const float v_lo = 0.5f * (static_cast<float>(v_a(j, i, k))     + static_cast<float>(v_a(j + 1, i, k)));
                                    const float v_hi = 0.5f * (static_cast<float>(v_a(j, i, k + 1)) + static_cast<float>(v_a(j + 1, i, k + 1)));
                                    w_kin_hi = mc * (0.5f * (u_lo + u_hi) * gxk + 0.5f * (v_lo + v_hi) * gyk);
                                }
                            }
                            const float w_dep_scale = Kokkos::max(0.25f, 1.0f - bdt_f * rw + bdt_f * dt_f * n2_ex_sup_face);
                            const float om_dep_hi   = ((w_dep_k - bdt_f * fw_arr_raw) - (1.0f - bdt_f * rw) * w_kin_hi) / w_dep_scale;
                            const float dw_sup_face = Kokkos::fmax(-dzm, Kokkos::fmin(dzm, dt_f * om_dep_hi));
                            w_b(j, i, k + 1)        = static_cast<Real>(
                                w_dep_k + adt_f * (fw_arr_raw + g_f * (dth_moist_pred / thvm) + n2_ex_sup_face * dw_sup_face));

                            if (g_ex_lo > 0.0f || g_ex_sup_lo > 0.0f) {
                                const float om_c_dep  = 0.5f * (om_dep_lo + om_dep_hi);
                                const float dw_dep_lo = Kokkos::fmax(-dz_span_lo, Kokkos::fmin(dz_span_lo, dt_f * om_c_dep));
                                thp_b(j, i, k)        = static_cast<Real>(thpd_lo + dw_dep_lo * (alpha_f * g_ex_lo + g_ex_sup_lo));
                            }
                            s_thp_m1 = s_thp_c; s_thp_c = s_thp_p1; s_thp_p1 = s_thp_p2;
                            dthdz_lo = dthdz_hi; dz_span_lo = dz_span_hi; g_ex_lo = g_ex_hi; g_ex_sup_lo = g_ex_sup_hi;
                            z0_r = z1_r; phin_c = phin_hi; thpd_lo = thpd_hi; thvpd_lo = thvpd_hi; qcond_lo = qcond_hi; ql_lo = ql_hi; om_dep_lo = om_dep_hi;
                        }
                        if (g_ex_lo > 0.0f || g_ex_sup_lo > 0.0f) {
                            const float om_c_top   = 0.5f * om_dep_lo;
                            const float dw_dep_top = Kokkos::fmax(-dz_span_lo, Kokkos::fmin(dz_span_lo, dt_f * om_c_top));
                            thp_b(j, i, nz - 1)    = static_cast<Real>(thpd_lo + dw_dep_top * (alpha_f * g_ex_lo + g_ex_sup_lo));
                        }
                    });
                }
            });
    }
#else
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
            const float f_u = (has_cor && act_x) ? static_cast<float>(0.5 * (cor(j, i) + cor(j, ip))) : 0.0f;
            const float f_v = (has_cor && act_y) ? static_cast<float>(0.5 * (cor(j, i) + cor(jp, i))) : 0.0f;
            const float m_e = act_x ? msf_face_x_f32(m2d, use_msf, j, i, ip) : 1.0f;
            const float m_n = act_y ? msf_face_y_f32(m2d, use_msf, j, jp, i) : 1.0f;

            const uint8_t fm = fmask(j, i);
            const bool is_fl   = (fm & FLAT_IS_ZERO_H) != 0u;
            const bool slope_e = act_x && ((fm & FLAT_SLOPE_E) != 0u);
            const bool slope_n = act_y && ((fm & FLAT_SLOPE_N) != 0u);
            const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
            const float h1e = slope_e ? h1_2d(j, ip) : h1c, h2e = slope_e ? h2_2d(j, ip) : h2c;
            const float h1n = slope_n ? h1_2d(jp, i) : h1c, h2n = slope_n ? h2_2d(jp, i) : h2c;

            for (int k = 0; k < nz; ++k) {
                const float phin_c = cp_f * static_cast<float>(s_pip(e, k, gj, gi));
                const Real  z_c_r  = (is_fl && flut.valid) ? static_cast<Real>(flut.z_s(k)) : h_zs.eval_col(h1c, h2c, k);
                const float thvb_c = (is_fl && flut.valid) ? flut.thvb(k) : static_cast<float>(r_thvb.eval_at_z(z_c_r));
                const float gz_c   = (slope_e || slope_n) ? static_cast<float>(gz_phin(j, i, k)) : 0.0f;

                if (act_x) {
                    const float phin_e = cp_f * static_cast<float>(s_pip(e, k, gj, gip));
                    float dphi_dx = (phin_e - phin_c) * inv_dx_f;
                    float thv_f   = thvb_c;
                    if (slope_e) {
                        const Real z_e_r = h_zs.eval_col(h1e, h2e, k);
                        const float zx_e = (static_cast<float>(z_e_r) - static_cast<float>(z_c_r)) * inv_dx_f;
                        if (zx_e != 0.0f) dphi_dx -= zx_e * 0.5f * (gz_c + static_cast<float>(gz_phin(j, ip, k)));
                        thv_f = 0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_e_r)));
                    }
                    float cor_u = 0.0f;
                    if (has_cor) {
                        const float v_at_u = 0.25f * (static_cast<float>(s_v(e, k, gj, gi)) +
                                                      static_cast<float>(s_v(e, k, gj + 1, gi)) +
                                                      static_cast<float>(s_v(e, k, gj, gip)) +
                                                      static_cast<float>(s_v(e, k, gj + 1, gip)));
                        cor_u = f_u * v_at_u;
                    }
                    u_a(j, i + 1, k) = static_cast<Real>(
                        static_cast<float>(u_a(j, i + 1, k)) + adt_f * (cor_u - m_e * thv_f * dphi_dx));
                }
                if (act_y) {
                    const float phin_n = cp_f * static_cast<float>(s_pip(e, k, gjp, gi));
                    float dphi_dy = (phin_n - phin_c) * inv_dy_f;
                    float thv_f   = thvb_c;
                    if (slope_n) {
                        const Real z_n_r = h_zs.eval_col(h1n, h2n, k);
                        const float zy_n = (static_cast<float>(z_n_r) - static_cast<float>(z_c_r)) * inv_dy_f;
                        if (zy_n != 0.0f) dphi_dy -= zy_n * 0.5f * (gz_c + static_cast<float>(gz_phin(jp, i, k)));
                        thv_f = 0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_n_r)));
                    }
                    float cor_v = 0.0f;
                    if (has_cor) {
                        const float u_at_v = 0.25f * (static_cast<float>(s_u(e, k, gj, gi)) +
                                                      static_cast<float>(s_u(e, k, gj, gi + 1)) +
                                                      static_cast<float>(s_u(e, k, gjp, gi)) +
                                                      static_cast<float>(s_u(e, k, gjp, gi + 1)));
                        cor_v = -f_v * u_at_v;
                    }
                    v_a(j + 1, i, k) = static_cast<Real>(
                        static_cast<float>(v_a(j + 1, i, k)) + adt_f * (cor_v - m_n * thv_f * dphi_dy));
                }
            }
        });
    if (nz > 1) {
        Kokkos::parallel_for(
            "gale3d.provisional_w_thp_inplace",
            make_gale_mixed_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                const int gj = ng + j, gi = ng + i;
                const uint8_t fm   = fmask(j, i);
                const bool is_fl   = (fm & FLAT_IS_ZERO_H) != 0u;
                const bool has_gxy = (fm & FLAT_HAS_GXYW) != 0u;
                const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                const float mc  = use_msf ? m2d(j, i) : 1.0f;
                const bool load_qcond = has_moist && (!use_qcond_mask || qcond_mask(j / TILE_N, i / TILE_N) != 0ULL);

                float dh1_x = 0.0f, dh2_x = 0.0f, inv2dx_i = 0.0f;
                float dh1_y = 0.0f, dh2_y = 0.0f, inv2dy_j = 0.0f;
                if (has_gxy) {
                    const int gim = (gi > 0) ? (gi - 1) : 0;
                    const int gip = (gi < nx_t - 1) ? (gi + 1) : (nx_t - 1);
                    if (gip > gim) {
                        dh1_x    = static_cast<float>(h_topo1(gj, gip) - h_topo1(gj, gim));
                        dh2_x    = static_cast<float>(h_topo2(gj, gip) - h_topo2(gj, gim));
                        inv2dx_i = static_cast<float>(inv_2dx_s(gi));
                    }
                    const int gjm = (gj > 0) ? (gj - 1) : 0;
                    const int gjp = (gj < ny_t - 1) ? (gj + 1) : (ny_t - 1);
                    if (gjp > gjm) {
                        dh1_y    = static_cast<float>(h_topo1(gjp, gi) - h_topo1(gjm, gi));
                        dh2_y    = static_cast<float>(h_topo2(gjp, gi) - h_topo2(gjm, gi));
                        inv2dy_j = static_cast<float>(inv_2dy_s(gj));
                    }
                }

                float s_thp_m1 = static_cast<float>(s_thp(e, 0, gj, gi));
                float s_thp_c  = s_thp_m1;
                float s_thp_p1 = static_cast<float>(s_thp(e, 1, gj, gi));
                float dthdz_lo = 0.0f, dz_span_lo = 0.0f, g_ex_lo = 0.0f, g_ex_sup_lo = 0.0f;
                const float dz0 = (is_fl && flut.valid) ? flut.dz_s(0) : dz_grid.eval_col_f32(h1c, h2c, 0);
                compute_g_ex_use_f32(s_thp_m1, s_thp_c, s_thp_p1, is_fl, flut, h_zs, h1c, h2c, dz0,
                                     r_thb, r_thvb, 0, nz, dt_f, alpha_f,
                                     dthdz_lo, dz_span_lo, g_ex_lo, g_ex_sup_lo);
                Real z0_r = (is_fl && flut.valid) ? static_cast<Real>(flut.z_s(0)) : h_zs.eval_col(h1c, h2c, 0);
                float phin_c    = cp_f * static_cast<float>(s_pip(e, 0, gj, gi));
                float thpd_lo   = static_cast<float>(thp_b(j, i, 0));
                const float qv0 = has_moist ? static_cast<float>(s_qv(e, 0, gj, gi)) : 0.0f;
                float thvpd_lo  = compute_thvp_f32(thpd_lo, qv0, is_fl, flut, z0_r, r_thb, r_qvb, 0, has_moist);
                float ql_lo     = load_qcond ? static_cast<float>(s_qc(e, 0, gj, gi)) : 0.0f;
                float qcond_lo  = load_qcond
                                      ? (ql_lo + static_cast<float>(s_qr(e, 0, gj, gi) + s_qi(e, 0, gj, gi)) +
                                         (has_2cat ? static_cast<float>(s_qi2(e, 0, gj, gi)) : 0.0f))
                                      : 0.0f;
                float om_dep_lo = 0.0f;

                for (int k = 0; k < nz - 1; ++k) {
                    const float s_thp_p2 = (k + 2 < nz) ? static_cast<float>(s_thp(e, k + 2, gj, gi)) : s_thp_p1;
                    const float dz_hi = (is_fl && flut.valid) ? flut.dz_s(k + 1) : dz_grid.eval_col_f32(h1c, h2c, k + 1);
                    float dthdz_hi = 0.0f, dz_span_hi = 0.0f, g_ex_hi = 0.0f, g_ex_sup_hi = 0.0f;
                    compute_g_ex_use_f32(s_thp_c, s_thp_p1, s_thp_p2, is_fl, flut, h_zs, h1c, h2c, dz_hi,
                                         r_thb, r_thvb, k + 1, nz, dt_f, alpha_f,
                                         dthdz_hi, dz_span_hi, g_ex_hi, g_ex_sup_hi);

                    float dzm = 0.0f, thvm = 0.0f, rw = 0.0f, dwk = 1.0f;
                    compute_ray_dw_f32(is_fl, flut, h_zs, r_thvb, h1c, h2c, k,
                                       adt_f, n2_floor_f, ray_z0_f, inv_ray_depth_f, ray_amp_f,
                                       dzm, thvm, rw, dwk);
                    const Real  z1_r     = (is_fl && flut.valid) ? static_cast<Real>(flut.z_s(k + 1)) : h_zs.eval_col(h1c, h2c, k + 1);
                    const float phin_hi  = cp_f * static_cast<float>(s_pip(e, k + 1, gj, gi));
                    const float dphi_dz  = (phin_hi - phin_c) / dzm;
                    const float thpd_hi  = static_cast<float>(thp_b(j, i, k + 1));
                    const float qv_hi    = has_moist ? static_cast<float>(s_qv(e, k + 1, gj, gi)) : 0.0f;
                    const float thvpd_hi = compute_thvp_f32(thpd_hi, qv_hi, is_fl, flut, z1_r, r_thb, r_qvb, k + 1, has_moist);
                    const float thvpd_m  = 0.5f * (thvpd_lo + thvpd_hi);
                    const float ql_hi    = load_qcond ? static_cast<float>(s_qc(e, k + 1, gj, gi)) : 0.0f;
                    const float qcond_hi = load_qcond
                                               ? (ql_hi + static_cast<float>(s_qr(e, k + 1, gj, gi) + s_qi(e, k + 1, gj, gi)) +
                                                  (has_2cat ? static_cast<float>(s_qi2(e, k + 1, gj, gi)) : 0.0f))
                                               : 0.0f;
                    const float qcond    = load_qcond ? (0.5f * (qcond_lo + qcond_hi)) : 0.0f;
                    const float qc_m     = load_qcond ? (0.5f * (ql_lo + ql_hi)) : 0.0f;

                    const float n2_ex_sup_face = (g_f / thvm) * 0.5f * (g_ex_sup_lo + g_ex_sup_hi);
                    const float fw_arr_raw     = -thvm * dphi_dz + g_f * (thvpd_m / thvm - qcond);
                    const float w_dep_k        = static_cast<float>(w_b(j, i, k + 1));
                    const float dth_moist_pred = load_qcond
                        ? compute_moist_buoy_pred_f32(qc_m, w_dep_k, thvm, thvpd_m, phin_c, phin_hi,
                                                      z0_r, z1_r, r_pib, adt_f, rw, n2_ex_sup_face)
                        : 0.0f;
                    float w_kin_hi = 0.0f;
                    if (has_gxy && (g_ex_lo > 0.0f || g_ex_hi > 0.0f || g_ex_sup_lo > 0.0f || g_ex_sup_hi > 0.0f)) {
                        const float gxk = (dh1_x * static_cast<float>(b1_w(k + 1)) + dh2_x * static_cast<float>(b2_w(k + 1))) * inv2dx_i;
                        const float gyk = (dh1_y * static_cast<float>(b1_w(k + 1)) + dh2_y * static_cast<float>(b2_w(k + 1))) * inv2dy_j;
                        if (gxk != 0.0f || gyk != 0.0f) {
                            const float u_lo = 0.5f * (static_cast<float>(u_a(j, i, k))     + static_cast<float>(u_a(j, i + 1, k)));
                            const float u_hi = 0.5f * (static_cast<float>(u_a(j, i, k + 1)) + static_cast<float>(u_a(j, i + 1, k + 1)));
                            const float v_lo = 0.5f * (static_cast<float>(v_a(j, i, k))     + static_cast<float>(v_a(j + 1, i, k)));
                            const float v_hi = 0.5f * (static_cast<float>(v_a(j, i, k + 1)) + static_cast<float>(v_a(j + 1, i, k + 1)));
                            w_kin_hi = mc * (0.5f * (u_lo + u_hi) * gxk + 0.5f * (v_lo + v_hi) * gyk);
                        }
                    }
                    const float w_dep_scale = Kokkos::max(0.25f, 1.0f - bdt_f * rw + bdt_f * dt_f * n2_ex_sup_face);
                    const float om_dep_hi   = ((w_dep_k - bdt_f * fw_arr_raw) - (1.0f - bdt_f * rw) * w_kin_hi) / w_dep_scale;
                    const float dw_sup_face = Kokkos::fmax(-dzm, Kokkos::fmin(dzm, dt_f * om_dep_hi));
                    w_b(j, i, k + 1)        = static_cast<Real>(
                        w_dep_k + adt_f * (fw_arr_raw + g_f * (dth_moist_pred / thvm) + n2_ex_sup_face * dw_sup_face));

                    if (g_ex_lo > 0.0f || g_ex_sup_lo > 0.0f) {
                        const float om_c_dep  = 0.5f * (om_dep_lo + om_dep_hi);
                        const float dw_dep_lo = Kokkos::fmax(-dz_span_lo, Kokkos::fmin(dz_span_lo, dt_f * om_c_dep));
                        thp_b(j, i, k)        = static_cast<Real>(thpd_lo + dw_dep_lo * (alpha_f * g_ex_lo + g_ex_sup_lo));
                    }

                    s_thp_m1    = s_thp_c;
                    s_thp_c     = s_thp_p1;
                    s_thp_p1    = s_thp_p2;
                    dthdz_lo    = dthdz_hi;
                    dz_span_lo  = dz_span_hi;
                    g_ex_lo     = g_ex_hi;
                    g_ex_sup_lo = g_ex_sup_hi;
                    z0_r        = z1_r;
                    phin_c      = phin_hi;
                    thpd_lo     = thpd_hi;
                    thvpd_lo    = thvpd_hi;
                    qcond_lo    = qcond_hi;
                    ql_lo       = ql_hi;
                    om_dep_lo   = om_dep_hi;
                }
                if (g_ex_lo > 0.0f || g_ex_sup_lo > 0.0f) {
                    const float om_c_top   = 0.5f * om_dep_lo;
                    const float dw_dep_top = Kokkos::fmax(-dz_span_lo, Kokkos::fmin(dz_span_lo, dt_f * om_c_top));
                    thp_b(j, i, nz - 1)    = static_cast<Real>(thpd_lo + dw_dep_top * (alpha_f * g_ex_lo + g_ex_sup_lo));
                }
            });
    }
#endif

    // 3.4 Fused on-the-fly weak-form divergence + grad_z_adj + deferred diabatic thermal expansion
    //     -> direct Helmholtz RHS assignment!
    //     16x16 1-col/thread GPU SRAM transpose (2.18 KB SMEM, 0 [4]-arrays, 0 neighbor h1/h2 register spills!)
    //     (DYN-3 / X-2: dphi_diab_ is now advected inside phi_a during Step 2A — 0 extra 3D read here!)
    const double inv_a2dt = 1.0 / (alpha * alpha * dt);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    {
        const int ntx16 = (nx + TILE_N - 1) / TILE_N;
        const int nty16 = (ny + TILE_N - 1) / TILE_N;
        const size_t shmem_34 = FfslScratchD2D::shmem_size(TILE_N, TILE_N + 1);
        Kokkos::parallel_for(
            "gale3d.fused_weak_div_rhs_sram",
            make_gale_trans_team_policy(nty16 * ntx16, shmem_34),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int tx   = team.league_rank() % ntx16;
                const int ty   = team.league_rank() / ntx16;
                const int j0   = ty * TILE_N;
                const int i0   = tx * TILE_N;
                const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
                const int icnt = Kokkos::min(int(TILE_N), nx - i0);

                FfslScratchD2D s_phi_in(team.team_scratch(0), TILE_N, TILE_N + 1);

                if (team.team_size() == TILE_N * TILE_N) {
                    const int tid  = team.team_rank();
                    const int lj_g = tid & 15, li_g = tid >> 4;
                    const int jg   = j0 + lj_g, ig   = i0 + li_g;
                    const bool ok_g = (lj_g < jcnt && li_g < icnt);

                    const int li_r = tid & 15, lj_r = tid >> 4;
                    const int jr   = j0 + lj_r, ir   = i0 + li_r;
                    const bool ok_r = (lj_r < jcnt && li_r < icnt);

                    const int im = (ig == 0) ? (nx - 1) : (ig - 1);
                    const int ip = (ig + 1 == nx) ? 0 : (ig + 1);
                    const int jm = (jg == 0) ? (ny - 1) : (jg - 1);
                    const int jp = (jg + 1 == ny) ? 0 : (jg + 1);
                    const bool has_e = per_x || (ig < nx - 1);
                    const bool has_w = per_x || (ig > 0);
                    const bool has_n = per_y || (jg < ny - 1);
                    const bool has_s = per_y || (jg > 0);

                    const uint8_t fm     = ok_g ? fmask(jg, ig) : 0u;
                    const bool is_fl     = (fm & FLAT_IS_ZERO_H) != 0u;
                    const bool any_slope = (fm & (FLAT_SLOPE_E | FLAT_SLOPE_W | FLAT_SLOPE_N | FLAT_SLOPE_S)) != 0u;
                    const float h1c      = (ok_g && !is_fl) ? h1_2d(jg, ig) : 0.0f;
                    const float h2c      = (ok_g && !is_fl) ? h2_2d(jg, ig) : 0.0f;
                    const float mc       = (ok_g && use_msf) ? m2d(jg, ig) : 1.0f;
                    const float me       = (ok_g && has_e) ? msf_face_x_f32(m2d, use_msf, jg, ig, ip) : mc;
                    const float mw       = (ok_g && has_w) ? msf_face_x_f32(m2d, use_msf, jg, im, ig) : mc;
                    const float mn       = (ok_g && has_n) ? msf_face_y_f32(m2d, use_msf, jg, jp, ig) : mc;
                    const float ms       = (ok_g && has_s) ? msf_face_y_f32(m2d, use_msf, jm, jg, ig) : mc;

                    Real  z_cur_r  = ok_g ? ((is_fl && flut.valid) ? static_cast<Real>(flut.z_s(0)) : h_zs.eval_col(h1c, h2c, 0)) : Real(0);
                    float thvb_cur = ok_g ? ((is_fl && flut.valid) ? flut.thvb(0) : static_cast<float>(r_thvb.eval_at_z(z_cur_r))) : 300.0f;
                    float val_prev = 0.0f, f_prev = 0.0f, fv_prev = 0.0f;
                    double phi_in_prev = 0.0;

                    for (int k = 0; k < nz; ++k) {
                        if (ok_r) {
                            s_phi_in(lj_r, li_r) = -phys::cp * static_cast<double>(s_pip(e, k, ng + jr, ng + ir));
                        }
                        team.team_barrier();

                        if (ok_g) {
                            const Real  z_c_r  = z_cur_r;
                            const float thvb_c = thvb_cur;
                            const float rhot_dz_b = (is_fl && flut.valid)
                                ? (flut.dz_s(k) * flut.rhob(k) * thvb_c)
                                : (dz_grid.eval_col_f32(h1c, h2c, k) * static_cast<float>(r_rhob.eval_at_z(z_c_r)) * thvb_c);

                            const Real z_e_r = (has_e && (fm & FLAT_SLOPE_E)) ? h_zs.eval_col(h1_2d(jg, ip), h2_2d(jg, ip), k) : z_c_r;
                            const Real z_w_r = (has_w && (fm & FLAT_SLOPE_W)) ? h_zs.eval_col(h1_2d(jg, im), h2_2d(jg, im), k) : z_c_r;
                            const Real z_n_r = (has_n && (fm & FLAT_SLOPE_N)) ? h_zs.eval_col(h1_2d(jp, ig), h2_2d(jp, ig), k) : z_c_r;
                            const Real z_s_r = (has_s && (fm & FLAT_SLOPE_S)) ? h_zs.eval_col(h1_2d(jm, ig), h2_2d(jm, ig), k) : z_c_r;

                            float fx_e, fx_w, fy_n, fy_s;
                            if (has_e) {
                                const float thv_e = (fm & FLAT_SLOPE_E) ? (0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_e_r)))) : thvb_c;
                                fx_e = (static_cast<float>(wxf(jg, ig, k)) / (thv_e * me)) * (alpha_f * static_cast<float>(u_a(jg, ig + 1, k)));
                            } else {
                                fx_e = (rhot_dz_b / mc) * (alpha_f * static_cast<float>(u_a(jg, ig + 1, k)));
                            }
                            if (has_w) {
                                const float thv_w = (fm & FLAT_SLOPE_W) ? (0.5f * (static_cast<float>(r_thvb.eval_at_z(z_w_r)) + thvb_c)) : thvb_c;
                                fx_w = (static_cast<float>(wxf(jg, im, k)) / (thv_w * mw)) * (alpha_f * static_cast<float>(u_a(jg, im + 1, k)));
                            } else {
                                fx_w = (rhot_dz_b / mc) * (alpha_f * static_cast<float>(u_a(jg, 0, k)));
                            }
                            if (has_n) {
                                const float thv_n = (fm & FLAT_SLOPE_N) ? (0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_n_r)))) : thvb_c;
                                fy_n = (static_cast<float>(wyf(jg, ig, k)) / (thv_n * mn)) * (alpha_f * static_cast<float>(v_a(jg + 1, ig, k)));
                            } else {
                                fy_n = (rhot_dz_b / mc) * (alpha_f * static_cast<float>(v_a(jg + 1, ig, k)));
                            }
                            if (has_s) {
                                const float thv_s = (fm & FLAT_SLOPE_S) ? (0.5f * (static_cast<float>(r_thvb.eval_at_z(z_s_r)) + thvb_c)) : thvb_c;
                                fy_s = (static_cast<float>(wyf(jm, ig, k)) / (thv_s * ms)) * (alpha_f * static_cast<float>(v_a(jm + 1, ig, k)));
                            } else {
                                fy_s = (rhot_dz_b / mc) * (alpha_f * static_cast<float>(v_a(0, ig, k)));
                            }

                            const float base_k    = (fx_e - fx_w) * inv_dx_f + (fy_n - fy_s) * inv_dy_f;
                            const double phi_in_k = s_phi_in(lj_g, li_g);
                            if (nz <= 1) {
                                rhs_v(jg, ig, 0) = static_cast<double>(wm(jg, ig, 0)) * (static_cast<double>(phi_a(jg, ig, 0)) + phi_in_k) -
                                                   inv_a2dt * static_cast<double>(base_k);
                            } else {
                                float fk = 0.0f;
                                if (any_slope) {
                                    const float z_c  = static_cast<float>(z_c_r);
                                    const float zx_e = (fm & FLAT_SLOPE_E) ? ((static_cast<float>(z_e_r) - z_c) * inv_dx_f) : 0.0f;
                                    const float zx_w = (fm & FLAT_SLOPE_W) ? ((z_c - static_cast<float>(z_w_r)) * inv_dx_f) : 0.0f;
                                    const float zy_n = (fm & FLAT_SLOPE_N) ? ((static_cast<float>(z_n_r) - z_c) * inv_dy_f) : 0.0f;
                                    const float zy_s = (fm & FLAT_SLOPE_S) ? ((z_c - static_cast<float>(z_s_r)) * inv_dy_f) : 0.0f;
                                    const float zf_k = 0.5f * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                                    const int km = (k == 0) ? 0 : ((k == nz - 1) ? (nz - 2) : (k - 1));
                                    const int kp = (k == 0) ? 1 : ((k == nz - 1) ? (nz - 1) : (k + 1));
                                    const float inv_dz_c = 1.0f / static_cast<float>(h_zs.eval_col(h1c, h2c, kp) - h_zs.eval_col(h1c, h2c, km));
                                    fk = zf_k * inv_dz_c;
                                }
                                float fv_cur = 0.0f;
                                if (k < nz - 1) {
                                    float dzm, thvm;
                                    if (is_fl && flut.valid) {
                                        dzm = flut.dzm(k); thvm = flut.thvm(k);
                                        z_cur_r = static_cast<Real>(flut.z_s(k + 1)); thvb_cur = flut.thvb(k + 1);
                                    } else {
                                        const Real  z_next_r  = h_zs.eval_col(h1c, h2c, k + 1);
                                        const float thvb_next = static_cast<float>(r_thvb.eval_at_z(z_next_r));
                                        dzm  = static_cast<float>(z_next_r) - static_cast<float>(z_c_r);
                                        thvm = 0.5f * (thvb_c + thvb_next);
                                        z_cur_r = z_next_r; thvb_cur = thvb_next;
                                    }
                                    fv_cur = ((static_cast<float>(wv(jg, ig, k)) * dzm) / thvm) *
                                             (alpha_f * static_cast<float>(w_b(jg, ig, k + 1)));
                                }
                                float val_k = base_k + fv_cur - fv_prev;
                                if (k == 0) {
                                    val_k -= fk;
                                } else {
                                    rhs_v(jg, ig, k - 1) = static_cast<double>(wm(jg, ig, k - 1)) *
                                                               (static_cast<double>(phi_a(jg, ig, k - 1)) + phi_in_prev) -
                                                           inv_a2dt * static_cast<double>(val_prev - fk);
                                    val_k += f_prev;
                                    if (k == nz - 1) {
                                        rhs_v(jg, ig, k) = static_cast<double>(wm(jg, ig, k)) *
                                                               (static_cast<double>(phi_a(jg, ig, k)) + phi_in_k) -
                                                           inv_a2dt * static_cast<double>(val_k + fk);
                                    }
                                }
                                val_prev = val_k; f_prev = fk; fv_prev = fv_cur; phi_in_prev = phi_in_k;
                            }
                        }
                        team.team_barrier();
                    }
                } else {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, TILE_N * TILE_N), [&](int idx) {
                        const int lj = idx >> 4, li = idx & 15;
                        const int j = j0 + lj, i = i0 + li;
                        if (j >= ny || i >= nx) return;
                        const int im = (i == 0) ? (nx - 1) : (i - 1);
                        const int ip = (i + 1 == nx) ? 0 : (i + 1);
                        const int jm = (j == 0) ? (ny - 1) : (j - 1);
                        const int jp = (j + 1 == ny) ? 0 : (j + 1);
                        const bool has_e = per_x || (i < nx - 1);
                        const bool has_w = per_x || (i > 0);
                        const bool has_n = per_y || (j < ny - 1);
                        const bool has_s = per_y || (j > 0);
                        const int gj = ng + j, gi = ng + i;
                        const float m_c = use_msf ? m2d(j, i) : 1.0f;
                        const float m_e = has_e ? msf_face_x_f32(m2d, use_msf, j, i, ip) : m_c;
                        const float m_w = has_w ? msf_face_x_f32(m2d, use_msf, j, im, i) : m_c;
                        const float m_n = has_n ? msf_face_y_f32(m2d, use_msf, j, jp, i) : m_c;
                        const float m_s = has_s ? msf_face_y_f32(m2d, use_msf, jm, j, i) : m_c;
                        const uint8_t fm = fmask(j, i);
                        const bool is_fl = (fm & FLAT_IS_ZERO_H) != 0u;
                        const bool any_slope = (fm & (FLAT_SLOPE_E | FLAT_SLOPE_W | FLAT_SLOPE_N | FLAT_SLOPE_S)) != 0u;
                        const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                        float val_prev = 0.0f, f_prev = 0.0f, fv_prev = 0.0f;
                        Real  z_cur_r  = (is_fl && flut.valid) ? static_cast<Real>(flut.z_s(0)) : h_zs.eval_col(h1c, h2c, 0);
                        float thvb_cur = (is_fl && flut.valid) ? flut.thvb(0) : static_cast<float>(r_thvb.eval_at_z(z_cur_r));
                        for (int k = 0; k < nz; ++k) {
                            const Real z_c_r = z_cur_r;
                            const float thvb_c = thvb_cur;
                            const float rhot_dz_b = (is_fl && flut.valid)
                                ? (flut.dz_s(k) * flut.rhob(k) * thvb_c)
                                : (dz_grid.eval_col_f32(h1c, h2c, k) * static_cast<float>(r_rhob.eval_at_z(z_c_r)) * thvb_c);
                            const Real z_e_r = (has_e && (fm & FLAT_SLOPE_E)) ? h_zs.eval_col(h1_2d(j, ip), h2_2d(j, ip), k) : z_c_r;
                            const Real z_w_r = (has_w && (fm & FLAT_SLOPE_W)) ? h_zs.eval_col(h1_2d(j, im), h2_2d(j, im), k) : z_c_r;
                            const Real z_n_r = (has_n && (fm & FLAT_SLOPE_N)) ? h_zs.eval_col(h1_2d(jp, i), h2_2d(jp, i), k) : z_c_r;
                            const Real z_s_r = (has_s && (fm & FLAT_SLOPE_S)) ? h_zs.eval_col(h1_2d(jm, i), h2_2d(jm, i), k) : z_c_r;
                            const float fx_e = has_e ? ((static_cast<float>(wxf(j, i, k)) / (((fm & FLAT_SLOPE_E) ? 0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_e_r))) : thvb_c) * m_e)) * (alpha_f * static_cast<float>(u_a(j, i + 1, k))))
                                                     : ((rhot_dz_b / m_c) * (alpha_f * static_cast<float>(u_a(j, i + 1, k))));
                            const float fx_w = has_w ? ((static_cast<float>(wxf(j, im, k)) / (((fm & FLAT_SLOPE_W) ? 0.5f * (static_cast<float>(r_thvb.eval_at_z(z_w_r)) + thvb_c) : thvb_c) * m_w)) * (alpha_f * static_cast<float>(u_a(j, im + 1, k))))
                                                     : ((rhot_dz_b / m_c) * (alpha_f * static_cast<float>(u_a(j, 0, k))));
                            const float fy_n = has_n ? ((static_cast<float>(wyf(j, i, k)) / (((fm & FLAT_SLOPE_N) ? 0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_n_r))) : thvb_c) * m_n)) * (alpha_f * static_cast<float>(v_a(j + 1, i, k))))
                                                     : ((rhot_dz_b / m_c) * (alpha_f * static_cast<float>(v_a(j + 1, i, k))));
                            const float fy_s = has_s ? ((static_cast<float>(wyf(jm, i, k)) / (((fm & FLAT_SLOPE_S) ? 0.5f * (static_cast<float>(r_thvb.eval_at_z(z_s_r)) + thvb_c) : thvb_c) * m_s)) * (alpha_f * static_cast<float>(v_a(jm + 1, i, k))))
                                                     : ((rhot_dz_b / m_c) * (alpha_f * static_cast<float>(v_a(0, i, k))));
                            const float base_k = (fx_e - fx_w) * inv_dx_f + (fy_n - fy_s) * inv_dy_f;
                            if (nz <= 1) {
                                rhs_v(j, i, 0) = static_cast<double>(wm(j, i, 0)) * (static_cast<double>(phi_a(j, i, 0)) - phys::cp * static_cast<double>(s_pip(e, 0, gj, gi))) - inv_a2dt * static_cast<double>(base_k);
                                return;
                            }
                            float fk = 0.0f;
                            if (any_slope) {
                                const float z_c = static_cast<float>(z_c_r);
                                const float zx_e = (fm & FLAT_SLOPE_E) ? ((static_cast<float>(z_e_r) - z_c) * inv_dx_f) : 0.0f;
                                const float zx_w = (fm & FLAT_SLOPE_W) ? ((z_c - static_cast<float>(z_w_r)) * inv_dx_f) : 0.0f;
                                const float zy_n = (fm & FLAT_SLOPE_N) ? ((static_cast<float>(z_n_r) - z_c) * inv_dy_f) : 0.0f;
                                const float zy_s = (fm & FLAT_SLOPE_S) ? ((z_c - static_cast<float>(z_s_r)) * inv_dy_f) : 0.0f;
                                const int km = (k == 0) ? 0 : ((k == nz - 1) ? (nz - 2) : (k - 1));
                                const int kp = (k == 0) ? 1 : ((k == nz - 1) ? (nz - 1) : (k + 1));
                                fk = (0.5f * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s)) / static_cast<float>(h_zs.eval_col(h1c, h2c, kp) - h_zs.eval_col(h1c, h2c, km));
                            }
                            float fv_cur = 0.0f;
                            if (k < nz - 1) {
                                float dzm, thvm;
                                if (is_fl && flut.valid) {
                                    dzm = flut.dzm(k); thvm = flut.thvm(k);
                                    z_cur_r = static_cast<Real>(flut.z_s(k + 1)); thvb_cur = flut.thvb(k + 1);
                                } else {
                                    const Real z_next_r = h_zs.eval_col(h1c, h2c, k + 1);
                                    const float thvb_next = static_cast<float>(r_thvb.eval_at_z(z_next_r));
                                    dzm = static_cast<float>(z_next_r) - static_cast<float>(z_c_r);
                                    thvm = 0.5f * (thvb_c + thvb_next);
                                    z_cur_r = z_next_r; thvb_cur = thvb_next;
                                }
                                fv_cur = ((static_cast<float>(wv(j, i, k)) * dzm) / thvm) * (alpha_f * static_cast<float>(w_b(j, i, k + 1)));
                            }
                            float val_k = base_k + fv_cur - fv_prev;
                            if (k == 0) {
                                val_k -= fk;
                            } else {
                                rhs_v(j, i, k - 1) = static_cast<double>(wm(j, i, k - 1)) * (static_cast<double>(phi_a(j, i, k - 1)) - phys::cp * static_cast<double>(s_pip(e, k - 1, gj, gi))) - inv_a2dt * static_cast<double>(val_prev - fk);
                                val_k += f_prev;
                                if (k == nz - 1) {
                                    rhs_v(j, i, k) = static_cast<double>(wm(j, i, k)) * (static_cast<double>(phi_a(j, i, k)) - phys::cp * static_cast<double>(s_pip(e, k, gj, gi))) - inv_a2dt * static_cast<double>(val_k + fk);
                                }
                            }
                            val_prev = val_k; f_prev = fk; fv_prev = fv_cur;
                        }
                    });
                }
            });
    }
#else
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
            const float m_c = use_msf ? m2d(j, i) : 1.0f;
            const float m_e = has_e ? msf_face_x_f32(m2d, use_msf, j, i, ip) : m_c;
            const float m_w = has_w ? msf_face_x_f32(m2d, use_msf, j, im, i) : m_c;
            const float m_n = has_n ? msf_face_y_f32(m2d, use_msf, j, jp, i) : m_c;
            const float m_s = has_s ? msf_face_y_f32(m2d, use_msf, jm, j, i) : m_c;

            const uint8_t fm = fmask(j, i);
            const bool is_fl = (fm & FLAT_IS_ZERO_H) != 0u;
            const bool any_slope = (fm & (FLAT_SLOPE_E | FLAT_SLOPE_W | FLAT_SLOPE_N | FLAT_SLOPE_S)) != 0u;
            const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
            const float h1e = has_e ? h1_2d(j, ip) : h1c, h2e = has_e ? h2_2d(j, ip) : h2c;
            const float h1w = has_w ? h1_2d(j, im) : h1c, h2w = has_w ? h2_2d(j, im) : h2c;
            const float h1n = has_n ? h1_2d(jp, i) : h1c, h2n = has_n ? h2_2d(jp, i) : h2c;
            const float h1s = has_s ? h1_2d(jm, i) : h1c, h2s = has_s ? h2_2d(jm, i) : h2c;

            float val_prev = 0.0f;
            float f_prev   = 0.0f;
            float fv_prev  = 0.0f;

            Real  z_cur_r  = (is_fl && flut.valid) ? static_cast<Real>(flut.z_s(0)) : h_zs.eval_col(h1c, h2c, 0);
            float thvb_cur = (is_fl && flut.valid) ? flut.thvb(0) : static_cast<float>(r_thvb.eval_at_z(z_cur_r));

            for (int k = 0; k < nz; ++k) {
                const Real  z_c_r     = z_cur_r;
                const float thvb_c    = thvb_cur;
                const float rhot_dz_b = (is_fl && flut.valid)
                                            ? (flut.dz_s(k) * flut.rhob(k) * thvb_c)
                                            : (dz_grid.eval_col_f32(h1c, h2c, k) *
                                               static_cast<float>(r_rhob.eval_at_z(z_c_r)) * thvb_c);

                const Real z_e_r = (has_e && (fm & FLAT_SLOPE_E)) ? h_zs.eval_col(h1e, h2e, k) : z_c_r;
                const Real z_w_r = (has_w && (fm & FLAT_SLOPE_W)) ? h_zs.eval_col(h1w, h2w, k) : z_c_r;
                const Real z_n_r = (has_n && (fm & FLAT_SLOPE_N)) ? h_zs.eval_col(h1n, h2n, k) : z_c_r;
                const Real z_s_r = (has_s && (fm & FLAT_SLOPE_S)) ? h_zs.eval_col(h1s, h2s, k) : z_c_r;

                float fx_e, fx_w, fy_n, fy_s;
                if (has_e) {
                    const float thv_e = (fm & FLAT_SLOPE_E) ? (0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_e_r)))) : thvb_c;
                    fx_e = (static_cast<float>(wxf(j, i, k)) / (thv_e * m_e)) * (alpha_f * static_cast<float>(u_a(j, i + 1, k)));
                } else {
                    fx_e = (rhot_dz_b / m_c) * (alpha_f * static_cast<float>(u_a(j, i + 1, k)));
                }
                if (has_w) {
                    const float thv_w = (fm & FLAT_SLOPE_W) ? (0.5f * (static_cast<float>(r_thvb.eval_at_z(z_w_r)) + thvb_c)) : thvb_c;
                    fx_w = (static_cast<float>(wxf(j, im, k)) / (thv_w * m_w)) * (alpha_f * static_cast<float>(u_a(j, im + 1, k)));
                } else {
                    fx_w = (rhot_dz_b / m_c) * (alpha_f * static_cast<float>(u_a(j, 0, k)));
                }
                if (has_n) {
                    const float thv_n = (fm & FLAT_SLOPE_N) ? (0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_n_r)))) : thvb_c;
                    fy_n = (static_cast<float>(wyf(j, i, k)) / (thv_n * m_n)) * (alpha_f * static_cast<float>(v_a(j + 1, i, k)));
                } else {
                    fy_n = (rhot_dz_b / m_c) * (alpha_f * static_cast<float>(v_a(j + 1, i, k)));
                }
                if (has_s) {
                    const float thv_s = (fm & FLAT_SLOPE_S) ? (0.5f * (static_cast<float>(r_thvb.eval_at_z(z_s_r)) + thvb_c)) : thvb_c;
                    fy_s = (static_cast<float>(wyf(jm, i, k)) / (thv_s * m_s)) * (alpha_f * static_cast<float>(v_a(jm + 1, i, k)));
                } else {
                    fy_s = (rhot_dz_b / m_c) * (alpha_f * static_cast<float>(v_a(0, i, k)));
                }

                const float base_k = (fx_e - fx_w) * inv_dx_f + (fy_n - fy_s) * inv_dy_f;
                if (nz <= 1) {
                    const double phin0 = phys::cp * static_cast<double>(s_pip(e, 0, gj, gi));
                    rhs_v(j, i, 0) = static_cast<double>(wm(j, i, 0)) * (static_cast<double>(phi_a(j, i, 0)) - phin0) -
                                     inv_a2dt * static_cast<double>(base_k);
                    return;
                }

                float fk = 0.0f;
                if (any_slope) {
                    const float z_c  = static_cast<float>(z_c_r);
                    const float zx_e = (fm & FLAT_SLOPE_E) ? ((static_cast<float>(z_e_r) - z_c) * inv_dx_f) : 0.0f;
                    const float zx_w = (fm & FLAT_SLOPE_W) ? ((z_c - static_cast<float>(z_w_r)) * inv_dx_f) : 0.0f;
                    const float zy_n = (fm & FLAT_SLOPE_N) ? ((static_cast<float>(z_n_r) - z_c) * inv_dy_f) : 0.0f;
                    const float zy_s = (fm & FLAT_SLOPE_S) ? ((z_c - static_cast<float>(z_s_r)) * inv_dy_f) : 0.0f;
                    const float zf_k = 0.5f * (zx_e * fx_e + zx_w * fx_w + zy_n * fy_n + zy_s * fy_s);
                    const int km = (k == 0) ? 0 : ((k == nz - 1) ? (nz - 2) : (k - 1));
                    const int kp = (k == 0) ? 1 : ((k == nz - 1) ? (nz - 1) : (k + 1));
                    const float inv_dz_c = 1.0f / static_cast<float>(h_zs.eval_col(h1c, h2c, kp) - h_zs.eval_col(h1c, h2c, km));
                    fk = zf_k * inv_dz_c;
                }

                float fv_cur = 0.0f;
                if (k < nz - 1) {
                    float dzm, thvm;
                    if (is_fl && flut.valid) {
                        dzm  = flut.dzm(k);
                        thvm = flut.thvm(k);
                        z_cur_r  = static_cast<Real>(flut.z_s(k + 1));
                        thvb_cur = flut.thvb(k + 1);
                    } else {
                        const Real  z_next_r  = h_zs.eval_col(h1c, h2c, k + 1);
                        const float thvb_next = static_cast<float>(r_thvb.eval_at_z(z_next_r));
                        dzm  = static_cast<float>(z_next_r) - static_cast<float>(z_c_r);
                        thvm = 0.5f * (thvb_c + thvb_next);
                        z_cur_r  = z_next_r;
                        thvb_cur = thvb_next;
                    }
                    fv_cur = ((static_cast<float>(wv(j, i, k)) * dzm) / thvm) *
                             (alpha_f * static_cast<float>(w_b(j, i, k + 1)));
                }

                float val_k = base_k + fv_cur - fv_prev;
                if (k == 0) {
                    val_k -= fk;
                } else {
                    const double phin_pm = phys::cp * static_cast<double>(s_pip(e, k - 1, gj, gi));
                    rhs_v(j, i, k - 1) = static_cast<double>(wm(j, i, k - 1)) * (static_cast<double>(phi_a(j, i, k - 1)) - phin_pm) -
                                         inv_a2dt * static_cast<double>(val_prev - fk);
                    val_k += f_prev;
                    if (k == nz - 1) {
                        const double phin_last = phys::cp * static_cast<double>(s_pip(e, k, gj, gi));
                        rhs_v(j, i, k) = static_cast<double>(wm(j, i, k)) * (static_cast<double>(phi_a(j, i, k)) - phin_last) -
                                         inv_a2dt * static_cast<double>(val_k + fk);
                    }
                }
                val_prev = val_k;
                f_prev   = fk;
                fv_prev  = fv_cur;
            }
        });
#endif
    prof.ms_step3_rhs += prof_lap_ms(prof_on, t_lap);
    if (chk_nan) {
        report_first_nan_3d("Step3_RHS", "u_prov", chk_step, e, chk_ne, ny, nx + 1, nz, u_a);
        report_first_nan_3d("Step3_RHS", "v_prov", chk_step, e, chk_ne, ny + 1, nx, nz, v_a);
        report_first_nan_3d("Step3_RHS", "w_prov", chk_step, e, chk_ne, ny, nx, nz + 1, w_b);
        report_first_nan_3d("Step3_RHS", "thp_prov", chk_step, e, chk_ne, ny, nx, nz, thp_b);
        report_first_nan_3d("Step3_RHS", "rhs", chk_step, e, chk_ne, ny, nx, nz, rhs_v);
    }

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
        // Alias dead dphi_diab_ slice as ext_r32 (-1.83 GiB NA VRAM, zero lifetime overlap:
        // dphi_diab_ was consumed in Step 2A and is dead until Step 6 rho_0f!).
        GaleView3D<float> ext_r32;
        if (dphi_diab_.size() > 0 && sizeof(Real) == sizeof(float)) {
            ext_r32 = GaleView3D<float>(
                reinterpret_cast<float*>(dphi_diab_.data() + static_cast<size_t>(e) * nz * ny * nx),
                ny, nx, nz);
        }
        rel_res = helm_.solve_fused_chebyshev(rhs_v, dphi_, gcfg_.cheb_outer_iters, fp16_local_modes_,
                                              compute_res, phi_a, true, ext_r32);
        iters_used = helm_.last_iters_used();
    }
    if (compute_res || use_pcg_reference_) {
        stats_.helm_rel_res = rel_res;
        if (std::isfinite(rel_res)) {
            stats_.max_helm_rel_res = std::max(stats_.max_helm_rel_res, rel_res);
        } else {
            stats_.max_helm_rel_res = rel_res;
            std::cerr << "[GALE-ERR] Non-finite Helmholtz residual at step=" << (step_counter_ + 1)
                      << " ens=" << e << " (rel_res=" << rel_res << ")\n";
        }
    }
    stats_.helm_iters = iters_used;
    prof.ms_step4_helm += prof_lap_ms(prof_on, t_lap);
    if (chk_nan) {
        report_first_nan_3d("Step4_Helm", "rhs", chk_step, e, chk_ne, ny, nx, nz, rhs_v);
        report_first_nan_3d("Step4_Helm", "dphi", chk_step, e, chk_ne, ny, nx, nz, dphi_);
        report_first_nan_3d("Step4_Helm", "gz_dphi", chk_step, e, chk_ne, ny, nx, nz, helm_.s_gz);
    }

    // -------------------------------------------------------------------------
    // Step 5: S35-P2 Bank-Free 32x33 SRAM Transpose Back-Substitution for (pi', u, v, w, theta')
    //         + 1D Flat-Col LUT + FP32 Inner Math + 1-Word Device Flag (replaces parallel_reduce!)
    // -------------------------------------------------------------------------
    auto dphi_v = dphi_;
    auto gz     = helm_.s_gz;
    auto d_om_v = d_om_viol_;
    const double inv_cp_d = 1.0 / phys::cp;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    {
        const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const size_t shmem_5a = 3u * FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
        Kokkos::parallel_for(
            "gale3d.backsub_uv_pi_sram",
            make_gale_trans_team_policy(nz * nty * ntx, shmem_5a),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                constexpr int T = FFSL_TRANS_TILE;
                const int rank = team.league_rank();
                const int tx   = rank % ntx;
                const int rem  = rank / ntx;
                const int ty   = rem % nty;
                const int k    = rem / nty;
                const int j0   = ty * T;
                const int i0   = tx * T;
                const int jcnt = Kokkos::min(int(T), ny - j0);
                const int icnt = Kokkos::min(int(T), nx - i0);

                FfslScratchF2D s_pip_t(team.team_scratch(0), T, FFSL_TRANS_PAD);
                FfslScratchF2D s_u_t  (team.team_scratch(0), T, FFSL_TRANS_PAD);
                FfslScratchF2D s_v_t  (team.team_scratch(0), T, FFSL_TRANS_PAD);

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                    const int lj = idx >> 5;
                    const int li = idx & 31;
                    if (lj < jcnt && li < icnt) {
                        const int j = j0 + lj, i = i0 + li;
                        const int gj = ng + j, gi = ng + i;
                        s_pip_t(lj, li) = static_cast<float>(s_pip(e, k, gj, gi));
                        if (per_x || i < nx - 1) s_u_t(lj, li) = static_cast<float>(s_u(e, k, gj, gi + 1));
                        if (per_y || j < ny - 1) s_v_t(lj, li) = static_cast<float>(s_v(e, k, gj + 1, gi));
                    }
                });
                team.team_barrier();

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                    const int lj = idx & 31;
                    const int li = idx >> 5;
                    if (lj >= jcnt || li >= icnt) return;
                    const int j = j0 + lj, i = i0 + li;
                    const int ip = (i + 1 == nx) ? 0 : (i + 1);
                    const int jp = (j + 1 == ny) ? 0 : (j + 1);
                    const bool act_x = per_x || (i < nx - 1);
                    const bool act_y = per_y || (j < ny - 1);

                    const double dphi_c_d = dphi_v(j, i, k);
                    const double pip_old  = static_cast<double>(s_pip_t(lj, li));
                    s_pip_t(lj, li) = static_cast<float>(pip_old + dphi_c_d * inv_cp_d);

                    const uint8_t fm   = fmask(j, i);
                    const bool is_fl   = (fm & FLAT_IS_ZERO_H) != 0u;
                    const bool slope_e = act_x && ((fm & FLAT_SLOPE_E) != 0u);
                    const bool slope_n = act_y && ((fm & FLAT_SLOPE_N) != 0u);
                    const float h1c = is_fl ? 0.0f : h1_2d(j, i);
                    const float h2c = is_fl ? 0.0f : h2_2d(j, i);
                    const Real  z_c_r  = (is_fl && flut.valid) ? static_cast<Real>(flut.z_s(k)) : h_zs.eval_col(h1c, h2c, k);
                    const float thvb_c = (is_fl && flut.valid) ? flut.thvb(k) : static_cast<float>(r_thvb.eval_at_z(z_c_r));
                    const float gz_c   = (slope_e || slope_n) ? static_cast<float>(gz(j, i, k)) : 0.0f;

                    if (act_x) {
                        const float m_e = msf_face_x_f32(m2d, use_msf, j, i, ip);
                        float ddphi_dx  = static_cast<float>(dphi_v(j, ip, k) - dphi_c_d) * inv_dx_f;
                        float thv_f     = thvb_c;
                        if (slope_e) {
                            const Real z_e_r = h_zs.eval_col(h1_2d(j, ip), h2_2d(j, ip), k);
                            const float zx_e = (static_cast<float>(z_e_r) - static_cast<float>(z_c_r)) * inv_dx_f;
                            if (zx_e != 0.0f) ddphi_dx -= zx_e * 0.5f * (gz_c + static_cast<float>(gz(j, ip, k)));
                            thv_f = 0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_e_r)));
                        }
                        const float u_old = s_u_t(lj, li);
                        const float u_new = static_cast<float>(u_a(j, i + 1, k)) - adt_f * m_e * thv_f * ddphi_dx;
                        s_u_t(lj, li)     = u_new;
                        u_a(j, i + 1, k)  = static_cast<Real>(0.5f * (u_old + u_new));
                    }
                    if (act_y) {
                        const float m_n = msf_face_y_f32(m2d, use_msf, j, jp, i);
                        float ddphi_dy  = static_cast<float>(dphi_v(jp, i, k) - dphi_c_d) * inv_dy_f;
                        float thv_f     = thvb_c;
                        if (slope_n) {
                            const Real z_n_r = h_zs.eval_col(h1_2d(jp, i), h2_2d(jp, i), k);
                            const float zy_n = (static_cast<float>(z_n_r) - static_cast<float>(z_c_r)) * inv_dy_f;
                            if (zy_n != 0.0f) ddphi_dy -= zy_n * 0.5f * (gz_c + static_cast<float>(gz(jp, i, k)));
                            thv_f = 0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_n_r)));
                        }
                        const float v_old = s_v_t(lj, li);
                        const float v_new = static_cast<float>(v_a(j + 1, i, k)) - adt_f * m_n * thv_f * ddphi_dy;
                        s_v_t(lj, li)     = v_new;
                        v_a(j + 1, i, k)  = static_cast<Real>(0.5f * (v_old + v_new));
                    }
                });
                team.team_barrier();

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                    const int lj = idx >> 5;
                    const int li = idx & 31;
                    if (lj < jcnt && li < icnt) {
                        const int j = j0 + lj, i = i0 + li;
                        const int gj = ng + j, gi = ng + i;
                        s_pip(e, k, gj, gi) = static_cast<Real>(s_pip_t(lj, li));
                        if (per_x || i < nx - 1) s_u(e, k, gj, gi + 1) = static_cast<Real>(s_u_t(lj, li));
                        if (per_y || j < ny - 1) s_v(e, k, gj + 1, gi) = static_cast<Real>(s_v_t(lj, li));
                    }
                });
            });
    }
#else
    Kokkos::parallel_for(
        "gale3d.backsub_uv_pi",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int ip = (i + 1 == nx) ? 0 : (i + 1);
            const int jp = (j + 1 == ny) ? 0 : (j + 1);
            const bool act_x = per_x || (i < nx - 1);
            const bool act_y = per_y || (j < ny - 1);
            const int gj = ng + j, gi = ng + i;
            const float m_e = act_x ? msf_face_x_f32(m2d, use_msf, j, i, ip) : 1.0f;
            const float m_n = act_y ? msf_face_y_f32(m2d, use_msf, j, jp, i) : 1.0f;

            const uint8_t fm   = fmask(j, i);
            const bool is_fl   = (fm & FLAT_IS_ZERO_H) != 0u;
            const bool slope_e = act_x && ((fm & FLAT_SLOPE_E) != 0u);
            const bool slope_n = act_y && ((fm & FLAT_SLOPE_N) != 0u);
            const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
            const float h1e = slope_e ? h1_2d(j, ip) : h1c, h2e = slope_e ? h2_2d(j, ip) : h2c;
            const float h1n = slope_n ? h1_2d(jp, i) : h1c, h2n = slope_n ? h2_2d(jp, i) : h2c;

            for (int k = 0; k < nz; ++k) {
                const double dphi_c_d = dphi_v(j, i, k);
                s_pip(e, k, gj, gi)   = static_cast<Real>(static_cast<double>(s_pip(e, k, gj, gi)) + dphi_c_d * inv_cp_d);

                const Real  z_c_r  = (is_fl && flut.valid) ? static_cast<Real>(flut.z_s(k)) : h_zs.eval_col(h1c, h2c, k);
                const float thvb_c = (is_fl && flut.valid) ? flut.thvb(k) : static_cast<float>(r_thvb.eval_at_z(z_c_r));
                const float gz_c   = (slope_e || slope_n) ? static_cast<float>(gz(j, i, k)) : 0.0f;

                if (act_x) {
                    float ddphi_dx = static_cast<float>(dphi_v(j, ip, k) - dphi_c_d) * inv_dx_f;
                    float thv_f    = thvb_c;
                    if (slope_e) {
                        const Real z_e_r = h_zs.eval_col(h1e, h2e, k);
                        const float zx_e = (static_cast<float>(z_e_r) - static_cast<float>(z_c_r)) * inv_dx_f;
                        if (zx_e != 0.0f) ddphi_dx -= zx_e * 0.5f * (gz_c + static_cast<float>(gz(j, ip, k)));
                        thv_f = 0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_e_r)));
                    }
                    const float u_old   = static_cast<float>(s_u(e, k, gj, gi + 1));
                    const float u_new   = static_cast<float>(u_a(j, i + 1, k)) - adt_f * m_e * thv_f * ddphi_dx;
                    s_u(e, k, gj, gi + 1) = static_cast<Real>(u_new);
                    u_a(j, i + 1, k)      = static_cast<Real>(0.5f * (u_old + u_new));
                }
                if (act_y) {
                    float ddphi_dy = static_cast<float>(dphi_v(jp, i, k) - dphi_c_d) * inv_dy_f;
                    float thv_f    = thvb_c;
                    if (slope_n) {
                        const Real z_n_r = h_zs.eval_col(h1n, h2n, k);
                        const float zy_n = (static_cast<float>(z_n_r) - static_cast<float>(z_c_r)) * inv_dy_f;
                        if (zy_n != 0.0f) ddphi_dy -= zy_n * 0.5f * (gz_c + static_cast<float>(gz(jp, i, k)));
                        thv_f = 0.5f * (thvb_c + static_cast<float>(r_thvb.eval_at_z(z_n_r)));
                    }
                    const float v_old   = static_cast<float>(s_v(e, k, gj + 1, gi));
                    const float v_new   = static_cast<float>(v_a(j + 1, i, k)) - adt_f * m_n * thv_f * ddphi_dy;
                    s_v(e, k, gj + 1, gi) = static_cast<Real>(v_new);
                    v_a(j + 1, i, k)      = static_cast<Real>(0.5f * (v_old + v_new));
                }
            }
        });
#endif

    // Enforce periodic / open boundary faces for u and v, record boundary u_mid / v_mid,
    // and zero the 1-word device om_viol flag (0 extra kernel launch!)
    Kokkos::parallel_for(
        "gale3d.uv_bdry_faces",
        make_gale_policy_2d(ny, nz),
        KOKKOS_LAMBDA(int j, int k) {
            if (j == 0 && k == 0) d_om_v(0) = 0;
            const int gj = ng + j;
            if (per_x) {
                const float u_old0 = static_cast<float>(s_u(e, k, gj, ng));
                const Real  u_new0 = s_u(e, k, gj, ng + nx);
                s_u(e, k, gj, ng)  = u_new0;
                u_a(j, 0, k)       = static_cast<Real>(0.5f * (u_old0 + static_cast<float>(u_new0)));
            } else {
                const float u_old0 = static_cast<float>(s_u(e, k, gj, ng));
                const Real  u_new0 = u_a(j, 0, k);
                s_u(e, k, gj, ng)  = u_new0;
                u_a(j, 0, k)       = static_cast<Real>(0.5f * (u_old0 + static_cast<float>(u_new0)));

                const float u_oldn     = static_cast<float>(s_u(e, k, gj, ng + nx));
                const Real  u_newn     = has_dav_x ? u_a(j, nx, k) : s_u(e, k, gj, ng + nx - 1);
                s_u(e, k, gj, ng + nx) = u_newn;
                u_a(j, nx, k)          = static_cast<Real>(0.5f * (u_oldn + static_cast<float>(u_newn)));
            }
        });
    Kokkos::parallel_for(
        "gale3d.v_bdry_faces",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>({0, 0}, {nx, nz}),
        KOKKOS_LAMBDA(int i, int k) {
            const int gi = ng + i;
            if (per_y) {
                const float v_old0 = static_cast<float>(s_v(e, k, ng, gi));
                const Real  v_new0 = s_v(e, k, ng + ny, gi);
                s_v(e, k, ng, gi)  = v_new0;
                v_a(0, i, k)       = static_cast<Real>(0.5f * (v_old0 + static_cast<float>(v_new0)));
            } else {
                const float v_old0 = static_cast<float>(s_v(e, k, ng, gi));
                const Real  v_new0 = v_a(0, i, k);
                s_v(e, k, ng, gi)  = v_new0;
                v_a(0, i, k)       = static_cast<Real>(0.5f * (v_old0 + static_cast<float>(v_new0)));

                const float v_oldn     = static_cast<float>(s_v(e, k, ng + ny, gi));
                const Real  v_newn     = has_dav_y ? v_a(ny, i, k) : s_v(e, k, ng + ny - 1, gi);
                s_v(e, k, ng + ny, gi) = v_newn;
                v_a(ny, i, k)          = static_cast<Real>(0.5f * (v_oldn + static_cast<float>(v_newn)));
            }
        });

    auto col_flags_s5 = wet_col_flags_;
    const float dt_halff = static_cast<float>(dt_half);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    {
        // 16x16 1-col/thread GPU SRAM transpose: 3.26 KB SMEM (vs 12.7 KB), 0 [4]-arrays, 0 register spills!
        const int ntx16 = (nx + TILE_N - 1) / TILE_N;
        const int nty16 = (ny + TILE_N - 1) / TILE_N;
        const size_t shmem_5b = 3u * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1);
        Kokkos::parallel_for(
            "gale3d.backsub_w_thp_sram",
            make_gale_trans_team_policy(nty16 * ntx16, shmem_5b),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int tx   = team.league_rank() % ntx16;
                const int ty   = team.league_rank() / ntx16;
                const int j0   = ty * TILE_N;
                const int i0   = tx * TILE_N;
                const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
                const int icnt = Kokkos::min(int(TILE_N), nx - i0);

                FfslScratchF2D s_th_t (team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D s_w_t  (team.team_scratch(0), TILE_N, TILE_N + 1);
                FfslScratchF2D s_out_t(team.team_scratch(0), TILE_N, TILE_N + 1);

                if (team.team_size() == TILE_N * TILE_N) {
                    const int tid  = team.team_rank();
                    const int lj_g = tid & 15, li_g = tid >> 4;
                    const int jg   = j0 + lj_g, ig   = i0 + li_g;
                    const bool ok_g = (lj_g < jcnt && li_g < icnt);

                    const int li_r = tid & 15, lj_r = tid >> 4;
                    const int jr   = j0 + lj_r, ir   = i0 + li_r;
                    const bool ok_r = (lj_r < jcnt && li_r < icnt);

                    const uint8_t fm   = ok_g ? fmask(jg, ig) : 0u;
                    const bool is_fl   = (fm & FLAT_IS_ZERO_H) != 0u;
                    const bool has_gxy = (fm & FLAT_HAS_GXYW) != 0u;
                    const float h1c    = ok_g ? h1_2d(jg, ig) : 0.0f;
                    const float h2c    = ok_g ? h2_2d(jg, ig) : 0.0f;
                    const float mc     = (ok_g && use_msf) ? m2d(jg, ig) : 1.0f;

                    float dh1_x = 0.0f, dh2_x = 0.0f, inv2dx_i = 0.0f;
                    float dh1_y = 0.0f, dh2_y = 0.0f, inv2dy_j = 0.0f;
                    float H_col = 0.0f, y_tol_max = 0.0f, z_k = 0.0f, y_tol_prev = 0.0f;
                    float w_new_lo = 0.0f, om_new_lo = 0.0f;
                    uint8_t col_ok = 1u;
                    const float one_m_tol = 1.0f - 0.049f;

                    if (ok_g) {
                        w_b(jg, ig, 0)  = Real(0.0);
                        w_b(jg, ig, nz) = Real(0.0);
                        if (has_gxy) {
                            const int gj_g = ng + jg, gi_g = ng + ig;
                            const int gim = (gi_g > 0) ? (gi_g - 1) : 0;
                            const int gip = (gi_g < nx_t - 1) ? (gi_g + 1) : (nx_t - 1);
                            if (gip > gim) {
                                dh1_x    = static_cast<float>(h_topo1(gj_g, gip) - h_topo1(gj_g, gim));
                                dh2_x    = static_cast<float>(h_topo2(gj_g, gip) - h_topo2(gj_g, gim));
                                inv2dx_i = static_cast<float>(inv_2dx_s(gi_g));
                            }
                            const int gjm = (gj_g > 0) ? (gj_g - 1) : 0;
                            const int gjp = (gj_g < ny_t - 1) ? (gj_g + 1) : (ny_t - 1);
                            if (gjp > gjm) {
                                dh1_y    = static_cast<float>(h_topo1(gjp, gi_g) - h_topo1(gjm, gi_g));
                                dh2_y    = static_cast<float>(h_topo2(gjp, gi_g) - h_topo2(gjm, gi_g));
                                inv2dy_j = static_cast<float>(inv_2dy_s(gj_g));
                            }
                            const float gxw0 = (dh1_x * static_cast<float>(b1_w(0)) + dh2_x * static_cast<float>(b2_w(0))) * inv2dx_i;
                            const float gyw0 = (dh1_y * static_cast<float>(b1_w(0)) + dh2_y * static_cast<float>(b2_w(0))) * inv2dy_j;
                            if (gxw0 != 0.0f || gyw0 != 0.0f) {
                                const float u_sfc = 0.5f * (static_cast<float>(s_u(e, 0, gj_g, gi_g)) + static_cast<float>(s_u(e, 0, gj_g, gi_g + 1)));
                                const float v_sfc = 0.5f * (static_cast<float>(s_v(e, 0, gj_g, gi_g)) + static_cast<float>(s_v(e, 0, gj_g + 1, gi_g)));
                                w_new_lo = mc * (u_sfc * gxw0 + v_sfc * gyw0);
                            }
                        }
                        s_w_t(lj_g, li_g) = w_new_lo;
                        if (nz > 1) {
                            if (is_fl && flut.valid) { for (int kk = 0; kk < nz; ++kk) H_col += flut.dz_s(kk); }
                            else { for (int kk = 0; kk < nz; ++kk) H_col += dz_grid.eval_col_f32(h1c, h2c, kk); }
                            y_tol_max = one_m_tol * H_col;
                        }
                    }
                    team.team_barrier();
                    if (ok_r) {
                        const int gj = ng + jr, gi = ng + ir;
                        s_w(e, 0, gj, gi)  = static_cast<Real>(s_w_t(lj_r, li_r));
                        s_w(e, nz, gj, gi) = Real(0.0);
                        s_th_t(lj_r, li_r) = static_cast<float>(s_thp(e, 0, gj, gi));
                    }
                    team.team_barrier();

                    float thp_m1 = 0.0f, thp_c = 0.0f, thp_p1 = 0.0f;
                    float dthdz_lo = 0.0f, dz_span_lo = 0.0f, g_ex_lo = 0.0f, g_ex_sup_lo = 0.0f;
                    if (ok_g) thp_m1 = thp_c = thp_p1 = s_th_t(lj_g, li_g);
                    team.team_barrier();
                    if (nz > 1) {
                        if (ok_r) s_th_t(lj_r, li_r) = static_cast<float>(s_thp(e, 1, ng + jr, ng + ir));
                        team.team_barrier();
                        if (ok_g) {
                            thp_p1 = s_th_t(lj_g, li_g);
                            const float dz0 = (is_fl && flut.valid) ? flut.dz_s(0) : dz_grid.eval_col_f32(h1c, h2c, 0);
                            compute_g_ex_use_f32(thp_m1, thp_c, thp_p1, is_fl, flut, h_zs, h1c, h2c,
                                                 dz0, r_thb, r_thvb, 0, nz, dt_f, alpha_f,
                                                 dthdz_lo, dz_span_lo, g_ex_lo, g_ex_sup_lo);
                        }
                        team.team_barrier();
                    }

                    for (int k = 0; k < nz; ++k) {
                        if (k < nz - 1 && ok_r) {
                            const int gj = ng + jr, gi = ng + ir;
                            s_w_t(lj_r, li_r) = static_cast<float>(s_w(e, k + 1, gj, gi));
                            if (k + 2 < nz) s_th_t(lj_r, li_r) = static_cast<float>(s_thp(e, k + 2, gj, gi));
                        }
                        team.team_barrier();

                        if (ok_g) {
                            const float dzk = (is_fl && flut.valid) ? flut.dz_s(k) : dz_grid.eval_col_f32(h1c, h2c, k);
                            float w_new_hi = 0.0f, om_new_hi = 0.0f;
                            float s_thp_p2 = thp_p1;
                            float dthdz_hi = 0.0f, dz_span_hi = 0.0f, g_ex_hi = 0.0f, g_ex_sup_hi = 0.0f;
                            if (k < nz - 1) {
                                s_thp_p2 = (k + 2 < nz) ? s_th_t(lj_g, li_g) : thp_p1;
                                const float dz_hi = (is_fl && flut.valid) ? flut.dz_s(k + 1) : dz_grid.eval_col_f32(h1c, h2c, k + 1);
                                compute_g_ex_use_f32(thp_c, thp_p1, s_thp_p2, is_fl, flut, h_zs, h1c, h2c,
                                                     dz_hi, r_thb, r_thvb, k + 1, nz, dt_f, alpha_f,
                                                     dthdz_hi, dz_span_hi, g_ex_hi, g_ex_sup_hi);

                                float dzm = 0.0f, thvm = 0.0f, rw = 0.0f, dwk = 1.0f;
                                compute_ray_dw_f32(is_fl, flut, h_zs, r_thvb, h1c, h2c, k,
                                                   adt_f, n2_floor_f, ray_z0_f, inv_ray_depth_f, ray_amp_f,
                                                   dzm, thvm, rw, dwk);
                                const float ddphi_dz       = static_cast<float>(dphi_v(jg, ig, k + 1) - dphi_v(jg, ig, k)) / dzm;
                                const float w_old_hi       = s_w_t(lj_g, li_g);
                                const float n2_ex_sup_face = (g_f / thvm) * 0.5f * (g_ex_sup_lo + g_ex_sup_hi);

                                float w_kin = 0.0f;
                                if (has_gxy) {
                                    const float gxk = (dh1_x * static_cast<float>(b1_w(k + 1)) + dh2_x * static_cast<float>(b2_w(k + 1))) * inv2dx_i;
                                    const float gyk = (dh1_y * static_cast<float>(b1_w(k + 1)) + dh2_y * static_cast<float>(b2_w(k + 1))) * inv2dy_j;
                                    if (gxk != 0.0f || gyk != 0.0f) {
                                        const float u_lo = 0.5f * (static_cast<float>(u_a(jg, ig, k))     + static_cast<float>(u_a(jg, ig + 1, k)));
                                        const float u_hi = 0.5f * (static_cast<float>(u_a(jg, ig, k + 1)) + static_cast<float>(u_a(jg, ig + 1, k + 1)));
                                        const float v_lo = 0.5f * (static_cast<float>(v_a(jg, ig, k))     + static_cast<float>(v_a(jg + 1, ig, k)));
                                        const float v_hi = 0.5f * (static_cast<float>(v_a(jg, ig, k + 1)) + static_cast<float>(v_a(jg + 1, ig, k + 1)));
                                        w_kin = mc * (0.5f * (u_lo + u_hi) * gxk + 0.5f * (v_lo + v_hi) * gyk);
                                    }
                                }
                                const float w_ac = (static_cast<float>(w_b(jg, ig, k + 1)) - adt_f * thvm * ddphi_dz) / dwk;
                                w_new_hi = (n2_ex_sup_face > 0.0f)
                                               ? (w_kin + (w_ac - w_kin) / (1.0f + adt_f * dt_f * n2_ex_sup_face))
                                               : w_ac;
                                om_new_hi         = w_new_hi - w_kin;
                                s_w_t(lj_g, li_g) = w_new_hi;

                                const float om_k = 0.5f * (w_old_hi + w_new_hi) - w_kin;
                                w_b(jg, ig, k + 1) = static_cast<Real>(om_k);

                                z_k += dzk;
                                const float dv_raw = om_k * dt_halff;
                                if (!Kokkos::isfinite(dv_raw) || dv_raw < z_k - H_col || dv_raw > z_k) {
                                    col_ok = 0u;
                                } else {
                                    const float y_tol_k = one_m_tol * z_k - dv_raw;
                                    if (y_tol_k < y_tol_prev || y_tol_k < 0.0f || y_tol_k > y_tol_max) col_ok = 0u;
                                    y_tol_prev = y_tol_k;
                                }
                            }

                            const float wc_np1    = 0.5f * (w_new_lo + w_new_hi);
                            const float om_c_np1  = 0.5f * (om_new_lo + om_new_hi);
                            const float dw_om_np1 = Kokkos::fmax(-dz_span_lo, Kokkos::fmin(dz_span_lo, dt_f * om_c_np1));
                            s_out_t(lj_g, li_g)   = static_cast<float>(thp_b(jg, ig, k)) - adt_f * wc_np1 * dthdz_lo -
                                                    dw_om_np1 * (alpha_f * g_ex_lo + g_ex_sup_lo);

                            w_new_lo  = w_new_hi;
                            om_new_lo = om_new_hi;
                            if (k < nz - 1) {
                                thp_m1 = thp_c; thp_c = thp_p1; thp_p1 = s_thp_p2;
                                dthdz_lo = dthdz_hi; dz_span_lo = dz_span_hi; g_ex_lo = g_ex_hi; g_ex_sup_lo = g_ex_sup_hi;
                            }
                        }
                        team.team_barrier();

                        if (ok_r) {
                            const int gj = ng + jr, gi = ng + ir;
                            s_thp(e, k, gj, gi) = static_cast<Real>(s_out_t(lj_r, li_r));
                            if (k < nz - 1) s_w(e, k + 1, gj, gi) = static_cast<Real>(s_w_t(lj_r, li_r));
                        }
                        team.team_barrier();
                    }

                    int thr_viol = 0;
                    if (ok_g) {
                        if (y_tol_prev > y_tol_max) col_ok = 0u;
                        col_flags_s5(jg * nx + ig) = (col_ok != 0u) ? static_cast<uint8_t>(0u) : static_cast<uint8_t>(1u);
                        if (col_ok == 0u) thr_viol = 1;
                    }
                    int team_viol = thr_viol;
                    team.team_reduce(Kokkos::Max<int>(team_viol));
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        if (team_viol != 0) Kokkos::atomic_store(&d_om_v(0), 1);
                    });
                } else {
                    int team_viol = 0;
                    Kokkos::parallel_reduce(
                        Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                        [&](int idx, int& lv) {
                            const int lj = idx >> 4, li = idx & 15;
                            const int j = j0 + lj, i = i0 + li;
                            if (j >= ny || i >= nx) return;
                            const int gj = ng + j, gi = ng + i;
                            const float mc = use_msf ? m2d(j, i) : 1.0f;
                            const uint8_t fm = fmask(j, i);
                            const bool is_fl = (fm & FLAT_IS_ZERO_H) != 0u;
                            const bool has_gxy = (fm & FLAT_HAS_GXYW) != 0u;
                            const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                            float dh1_x = 0.0f, dh2_x = 0.0f, inv2dx_i = 0.0f;
                            float dh1_y = 0.0f, dh2_y = 0.0f, inv2dy_j = 0.0f;
                            if (has_gxy) {
                                const int gim = (gi > 0) ? (gi - 1) : 0;
                                const int gip = (gi < nx_t - 1) ? (gi + 1) : (nx_t - 1);
                                if (gip > gim) {
                                    dh1_x = static_cast<float>(h_topo1(gj, gip) - h_topo1(gj, gim));
                                    dh2_x = static_cast<float>(h_topo2(gj, gip) - h_topo2(gj, gim));
                                    inv2dx_i = static_cast<float>(inv_2dx_s(gi));
                                }
                                const int gjm = (gj > 0) ? (gj - 1) : 0;
                                const int gjp = (gj < ny_t - 1) ? (gj + 1) : (ny_t - 1);
                                if (gjp > gjm) {
                                    dh1_y = static_cast<float>(h_topo1(gjp, gi) - h_topo1(gjm, gi));
                                    dh2_y = static_cast<float>(h_topo2(gjp, gi) - h_topo2(gjm, gi));
                                    inv2dy_j = static_cast<float>(inv_2dy_s(gj));
                                }
                            }
                            w_b(j, i, 0) = Real(0.0);
                            w_b(j, i, nz) = Real(0.0);
                            float w_new_0 = 0.0f;
                            if (has_gxy) {
                                const float gxw0 = (dh1_x * static_cast<float>(b1_w(0)) + dh2_x * static_cast<float>(b2_w(0))) * inv2dx_i;
                                const float gyw0 = (dh1_y * static_cast<float>(b1_w(0)) + dh2_y * static_cast<float>(b2_w(0))) * inv2dy_j;
                                if (gxw0 != 0.0f || gyw0 != 0.0f) {
                                    const float u_sfc = 0.5f * (static_cast<float>(s_u(e, 0, gj, gi)) + static_cast<float>(s_u(e, 0, gj, gi + 1)));
                                    const float v_sfc = 0.5f * (static_cast<float>(s_v(e, 0, gj, gi)) + static_cast<float>(s_v(e, 0, gj + 1, gi)));
                                    w_new_0 = mc * (u_sfc * gxw0 + v_sfc * gyw0);
                                }
                            }
                            s_w(e, 0, gj, gi) = static_cast<Real>(w_new_0);
                            s_w(e, nz, gj, gi) = Real(0.0);
                            float H = 0.0f;
                            if (nz > 1) {
                                if (is_fl && flut.valid) { for (int k = 0; k < nz; ++k) H += flut.dz_s(k); }
                                else { for (int k = 0; k < nz; ++k) H += dz_grid.eval_col_f32(h1c, h2c, k); }
                            }
                            const float one_m_tol = 1.0f - 0.049f;
                            const float y_tol_max = one_m_tol * H;
                            float z_k = 0.0f, y_tol_prev = 0.0f;
                            bool col_ok = true;
                            float w_new_lo = w_new_0, om_new_lo = 0.0f;
                            float thp_m1 = static_cast<float>(s_thp(e, 0, gj, gi));
                            float thp_c  = thp_m1;
                            float thp_p1 = (nz > 1) ? static_cast<float>(s_thp(e, 1, gj, gi)) : thp_c;
                            float dthdz_lo = 0.0f, dz_span_lo = 0.0f, g_ex_lo = 0.0f, g_ex_sup_lo = 0.0f;
                            if (nz > 1) {
                                const float dz0 = (is_fl && flut.valid) ? flut.dz_s(0) : dz_grid.eval_col_f32(h1c, h2c, 0);
                                compute_g_ex_use_f32(thp_m1, thp_c, thp_p1, is_fl, flut, h_zs, h1c, h2c, dz0,
                                                     r_thb, r_thvb, 0, nz, dt_f, alpha_f,
                                                     dthdz_lo, dz_span_lo, g_ex_lo, g_ex_sup_lo);
                            }
                            for (int k = 0; k < nz; ++k) {
                                const float dzk = (is_fl && flut.valid) ? flut.dz_s(k) : dz_grid.eval_col_f32(h1c, h2c, k);
                                float w_new_hi = 0.0f, om_new_hi = 0.0f;
                                float thp_p2 = thp_p1;
                                float dthdz_hi = 0.0f, dz_span_hi = 0.0f, g_ex_hi = 0.0f, g_ex_sup_hi = 0.0f;
                                if (k < nz - 1) {
                                    thp_p2 = (k + 2 < nz) ? static_cast<float>(s_thp(e, k + 2, gj, gi)) : thp_p1;
                                    const float dz_hi = (is_fl && flut.valid) ? flut.dz_s(k + 1) : dz_grid.eval_col_f32(h1c, h2c, k + 1);
                                    compute_g_ex_use_f32(thp_c, thp_p1, thp_p2, is_fl, flut, h_zs, h1c, h2c, dz_hi,
                                                         r_thb, r_thvb, k + 1, nz, dt_f, alpha_f,
                                                         dthdz_hi, dz_span_hi, g_ex_hi, g_ex_sup_hi);
                                    float dzm = 0.0f, thvm = 0.0f, rw = 0.0f, dwk = 1.0f;
                                    compute_ray_dw_f32(is_fl, flut, h_zs, r_thvb, h1c, h2c, k, adt_f, n2_floor_f, ray_z0_f, inv_ray_depth_f, ray_amp_f, dzm, thvm, rw, dwk);
                                    const float ddphi_dz = static_cast<float>(dphi_v(j, i, k + 1) - dphi_v(j, i, k)) / dzm;
                                    const float w_old_hi = static_cast<float>(s_w(e, k + 1, gj, gi));
                                    const float n2_ex_sup_face = (g_f / thvm) * 0.5f * (g_ex_sup_lo + g_ex_sup_hi);
                                    float w_kin = 0.0f;
                                    if (has_gxy) {
                                        const float gxk = (dh1_x * static_cast<float>(b1_w(k + 1)) + dh2_x * static_cast<float>(b2_w(k + 1))) * inv2dx_i;
                                        const float gyk = (dh1_y * static_cast<float>(b1_w(k + 1)) + dh2_y * static_cast<float>(b2_w(k + 1))) * inv2dy_j;
                                        if (gxk != 0.0f || gyk != 0.0f) {
                                            const float u_lo = 0.5f * (static_cast<float>(u_a(j, i, k)) + static_cast<float>(u_a(j, i + 1, k)));
                                            const float u_hi = 0.5f * (static_cast<float>(u_a(j, i, k + 1)) + static_cast<float>(u_a(j, i + 1, k + 1)));
                                            const float v_lo = 0.5f * (static_cast<float>(v_a(j, i, k)) + static_cast<float>(v_a(j + 1, i, k)));
                                            const float v_hi = 0.5f * (static_cast<float>(v_a(j, i, k + 1)) + static_cast<float>(v_a(j + 1, i, k + 1)));
                                            w_kin = mc * (0.5f * (u_lo + u_hi) * gxk + 0.5f * (v_lo + v_hi) * gyk);
                                        }
                                    }
                                    const float w_ac = (static_cast<float>(w_b(j, i, k + 1)) - adt_f * thvm * ddphi_dz) / dwk;
                                    w_new_hi = (n2_ex_sup_face > 0.0f)
                                                   ? (w_kin + (w_ac - w_kin) / (1.0f + adt_f * dt_f * n2_ex_sup_face))
                                                   : w_ac;
                                    om_new_hi = w_new_hi - w_kin;
                                    s_w(e, k + 1, gj, gi) = static_cast<Real>(w_new_hi);
                                    const float om_k = 0.5f * (w_old_hi + w_new_hi) - w_kin;
                                    w_b(j, i, k + 1) = static_cast<Real>(om_k);
                                    z_k += dzk;
                                    const float dv_raw = om_k * dt_halff;
                                    if (!Kokkos::isfinite(dv_raw) || dv_raw < z_k - H || dv_raw > z_k) {
                                        col_ok = false;
                                    } else {
                                        const float y_tol_k = one_m_tol * z_k - dv_raw;
                                        if (y_tol_k < y_tol_prev || y_tol_k < 0.0f || y_tol_k > y_tol_max) col_ok = false;
                                        y_tol_prev = y_tol_k;
                                    }
                                }
                                const float wc_np1    = 0.5f * (w_new_lo + w_new_hi);
                                const float om_c_np1  = 0.5f * (om_new_lo + om_new_hi);
                                const float dw_om_np1 = Kokkos::fmax(-dz_span_lo, Kokkos::fmin(dz_span_lo, dt_f * om_c_np1));
                                s_thp(e, k, gj, gi) = static_cast<Real>(
                                    static_cast<float>(thp_b(j, i, k)) - adt_f * wc_np1 * dthdz_lo -
                                    dw_om_np1 * (alpha_f * g_ex_lo + g_ex_sup_lo));
                                w_new_lo = w_new_hi; om_new_lo = om_new_hi;
                                if (k < nz - 1) {
                                    thp_m1 = thp_c; thp_c = thp_p1; thp_p1 = thp_p2;
                                    dthdz_lo = dthdz_hi; dz_span_lo = dz_span_hi; g_ex_lo = g_ex_hi; g_ex_sup_lo = g_ex_sup_hi;
                                }
                            }
                            if (y_tol_prev > y_tol_max) col_ok = false;
                            col_flags_s5(j * nx + i) = col_ok ? static_cast<uint8_t>(0u) : static_cast<uint8_t>(1u);
                            if (!col_ok) lv = 1;
                        },
                        Kokkos::BOr<int>(team_viol));
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        if (team_viol != 0) Kokkos::atomic_store(&d_om_v(0), 1);
                    });
                }
            });
    }
#else
    Kokkos::parallel_for(
        "gale3d.backsub_w_thp",
        make_gale_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = ng + j;
            const int gi = ng + i;
            const float mc = use_msf ? m2d(j, i) : 1.0f;
            const uint8_t fm   = fmask(j, i);
            const bool is_fl   = (fm & FLAT_IS_ZERO_H) != 0u;
            const bool has_gxy = (fm & FLAT_HAS_GXYW) != 0u;
            const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);

            float dh1_x = 0.0f, dh2_x = 0.0f, inv2dx_i = 0.0f;
            float dh1_y = 0.0f, dh2_y = 0.0f, inv2dy_j = 0.0f;
            if (has_gxy) {
                const int gim = (gi > 0) ? (gi - 1) : 0;
                const int gip = (gi < nx_t - 1) ? (gi + 1) : (nx_t - 1);
                if (gip > gim) {
                    dh1_x    = static_cast<float>(h_topo1(gj, gip) - h_topo1(gj, gim));
                    dh2_x    = static_cast<float>(h_topo2(gj, gip) - h_topo2(gj, gim));
                    inv2dx_i = static_cast<float>(inv_2dx_s(gi));
                }
                const int gjm = (gj > 0) ? (gj - 1) : 0;
                const int gjp = (gj < ny_t - 1) ? (gj + 1) : (ny_t - 1);
                if (gjp > gjm) {
                    dh1_y    = static_cast<float>(h_topo1(gjp, gi) - h_topo1(gjm, gi));
                    dh2_y    = static_cast<float>(h_topo2(gjp, gi) - h_topo2(gjm, gi));
                    inv2dy_j = static_cast<float>(inv_2dy_s(gj));
                }
            }

            w_b(j, i, 0)  = Real(0.0);
            w_b(j, i, nz) = Real(0.0);

            float w_new_0 = 0.0f;
            if (has_gxy) {
                const float gxw0 = (dh1_x * static_cast<float>(b1_w(0)) + dh2_x * static_cast<float>(b2_w(0))) * inv2dx_i;
                const float gyw0 = (dh1_y * static_cast<float>(b1_w(0)) + dh2_y * static_cast<float>(b2_w(0))) * inv2dy_j;
                if (gxw0 != 0.0f || gyw0 != 0.0f) {
                    const float u_sfc = 0.5f * (static_cast<float>(s_u(e, 0, gj, gi)) +
                                                static_cast<float>(s_u(e, 0, gj, gi + 1)));
                    const float v_sfc = 0.5f * (static_cast<float>(s_v(e, 0, gj, gi)) +
                                                static_cast<float>(s_v(e, 0, gj + 1, gi)));
                    w_new_0 = mc * (u_sfc * gxw0 + v_sfc * gyw0);
                }
            }
            s_w(e, 0, gj, gi)  = static_cast<Real>(w_new_0);
            s_w(e, nz, gj, gi) = Real(0.0);

            float H = 0.0f;
            if (nz > 1) {
                if (is_fl && flut.valid) {
                    for (int k = 0; k < nz; ++k) H += flut.dz_s(k);
                } else {
                    for (int k = 0; k < nz; ++k) H += dz_grid.eval_col_f32(h1c, h2c, k);
                }
            }
            const float one_m_tol = 1.0f - 0.049f;
            const float y_tol_max = one_m_tol * H;
            float z_k = 0.0f;
            float y_tol_prev = 0.0f;
            bool col_ok = true;

            float w_new_lo  = w_new_0;
            float om_new_lo = 0.0f;
            float thp_m1    = static_cast<float>(s_thp(e, 0, gj, gi));
            float thp_c     = thp_m1;
            float thp_p1    = (nz > 1) ? static_cast<float>(s_thp(e, 1, gj, gi)) : thp_c;
            float dthdz_lo  = 0.0f, dz_span_lo = 0.0f, g_ex_lo = 0.0f, g_ex_sup_lo = 0.0f;
            if (nz > 1) {
                const float dz0 = (is_fl && flut.valid) ? flut.dz_s(0) : dz_grid.eval_col_f32(h1c, h2c, 0);
                compute_g_ex_use_f32(thp_m1, thp_c, thp_p1, is_fl, flut, h_zs, h1c, h2c, dz0,
                                     r_thb, r_thvb, 0, nz, dt_f, alpha_f,
                                     dthdz_lo, dz_span_lo, g_ex_lo, g_ex_sup_lo);
            }

            for (int k = 0; k < nz; ++k) {
                const float dzk = (is_fl && flut.valid) ? flut.dz_s(k) : dz_grid.eval_col_f32(h1c, h2c, k);
                float w_new_hi = 0.0f, om_new_hi = 0.0f;
                float thp_p2   = thp_p1;
                float dthdz_hi = 0.0f, dz_span_hi = 0.0f, g_ex_hi = 0.0f, g_ex_sup_hi = 0.0f;
                if (k < nz - 1) {
                    thp_p2 = (k + 2 < nz) ? static_cast<float>(s_thp(e, k + 2, gj, gi)) : thp_p1;
                    const float dz_hi = (is_fl && flut.valid) ? flut.dz_s(k + 1) : dz_grid.eval_col_f32(h1c, h2c, k + 1);
                    compute_g_ex_use_f32(thp_c, thp_p1, thp_p2, is_fl, flut, h_zs, h1c, h2c, dz_hi,
                                         r_thb, r_thvb, k + 1, nz, dt_f, alpha_f,
                                         dthdz_hi, dz_span_hi, g_ex_hi, g_ex_sup_hi);

                    float dzm = 0.0f, thvm = 0.0f, rw = 0.0f, dwk = 1.0f;
                    compute_ray_dw_f32(is_fl, flut, h_zs, r_thvb, h1c, h2c, k,
                                       adt_f, n2_floor_f, ray_z0_f, inv_ray_depth_f, ray_amp_f,
                                       dzm, thvm, rw, dwk);
                    const float ddphi_dz       = static_cast<float>(dphi_v(j, i, k + 1) - dphi_v(j, i, k)) / dzm;
                    const float w_old_hi       = static_cast<float>(s_w(e, k + 1, gj, gi));
                    const float n2_ex_sup_face = (g_f / thvm) * 0.5f * (g_ex_sup_lo + g_ex_sup_hi);

                    float w_kin = 0.0f;
                    if (has_gxy) {
                        const float gxk = (dh1_x * static_cast<float>(b1_w(k + 1)) + dh2_x * static_cast<float>(b2_w(k + 1))) * inv2dx_i;
                        const float gyk = (dh1_y * static_cast<float>(b1_w(k + 1)) + dh2_y * static_cast<float>(b2_w(k + 1))) * inv2dy_j;
                        if (gxk != 0.0f || gyk != 0.0f) {
                            const float u_lo = 0.5f * (static_cast<float>(u_a(j, i, k))     + static_cast<float>(u_a(j, i + 1, k)));
                            const float u_hi = 0.5f * (static_cast<float>(u_a(j, i, k + 1)) + static_cast<float>(u_a(j, i + 1, k + 1)));
                            const float v_lo = 0.5f * (static_cast<float>(v_a(j, i, k))     + static_cast<float>(v_a(j + 1, i, k)));
                            const float v_hi = 0.5f * (static_cast<float>(v_a(j, i, k + 1)) + static_cast<float>(v_a(j + 1, i, k + 1)));
                            w_kin = mc * (0.5f * (u_lo + u_hi) * gxk + 0.5f * (v_lo + v_hi) * gyk);
                        }
                    }
                    // Terrain-slip-preserving B6-Gated-BE 2x2 Backward Euler (> ~23 K/km):
                    // damps ONLY the non-kinematic vertical velocity (w_ac - w_kin) around w_kin!
                    const float w_ac = (static_cast<float>(w_b(j, i, k + 1)) - adt_f * thvm * ddphi_dz) / dwk;
                    w_new_hi = (n2_ex_sup_face > 0.0f)
                                   ? (w_kin + (w_ac - w_kin) / (1.0f + adt_f * dt_f * n2_ex_sup_face))
                                   : w_ac;
                    om_new_hi = w_new_hi - w_kin;
                    s_w(e, k + 1, gj, gi) = static_cast<Real>(w_new_hi);

                    const float om_k = 0.5f * (w_old_hi + w_new_hi) - w_kin;
                    w_b(j, i, k + 1) = static_cast<Real>(om_k);

                    z_k += dzk;
                    const float dv_raw = om_k * dt_halff;
                    if (!Kokkos::isfinite(dv_raw) || dv_raw < z_k - H || dv_raw > z_k) {
                        col_ok = false;
                    } else {
                        const float y_tol_k = one_m_tol * z_k - dv_raw;
                        if (y_tol_k < y_tol_prev || y_tol_k < 0.0f || y_tol_k > y_tol_max) col_ok = false;
                        y_tol_prev = y_tol_k;
                    }
                }

                const float wc_np1    = 0.5f * (w_new_lo + w_new_hi);
                const float om_c_np1  = 0.5f * (om_new_lo + om_new_hi);
                const float dw_om_np1 = Kokkos::fmax(-dz_span_lo, Kokkos::fmin(dz_span_lo, dt_f * om_c_np1));

                s_thp(e, k, gj, gi) = static_cast<Real>(
                    static_cast<float>(thp_b(j, i, k)) - adt_f * wc_np1 * dthdz_lo -
                    dw_om_np1 * (alpha_f * g_ex_lo + g_ex_sup_lo));

                w_new_lo  = w_new_hi;
                om_new_lo = om_new_hi;
                if (k < nz - 1) {
                    thp_m1      = thp_c;
                    thp_c       = thp_p1;
                    thp_p1      = thp_p2;
                    dthdz_lo    = dthdz_hi;
                    dz_span_lo  = dz_span_hi;
                    g_ex_lo     = g_ex_hi;
                    g_ex_sup_lo = g_ex_sup_hi;
                }
            }
            if (y_tol_prev > y_tol_max) col_ok = false;
            col_flags_s5(j * nx + i) = col_ok ? static_cast<uint8_t>(0u) : static_cast<uint8_t>(1u);
            if (!col_ok) Kokkos::atomic_store(&d_om_v(0), 1);
        });
#endif
    Kokkos::deep_copy(h_om_viol_, d_om_viol_);
    const int step6_om_violated = h_om_viol_(0);
    prof.ms_step5_back += prof_lap_ms(prof_on, t_lap);
    if (chk_nan) {
        report_first_nan_4d("Step5_Backsub", "u", chk_step, e, chk_ne, nz, ny, nx + 1, ng, s_u);
        report_first_nan_4d("Step5_Backsub", "v", chk_step, e, chk_ne, nz, ny + 1, nx, ng, s_v);
        report_first_nan_4d("Step5_Backsub", "w", chk_step, e, chk_ne, nz + 1, ny, nx, ng, s_w);
        report_first_nan_4d("Step5_Backsub", "thp", chk_step, e, chk_ne, nz, ny, nx, ng, s_thp);
        report_first_nan_4d("Step5_Backsub", "pip", chk_step, e, chk_ne, nz, ny, nx, ng, s_pip);
        report_first_nan_3d("Step5_Backsub", "u_mid", chk_step, e, chk_ne, ny, nx + 1, nz, u_a);
        report_first_nan_3d("Step5_Backsub", "v_mid", chk_step, e, chk_ne, ny + 1, nx, nz, v_a);
        report_first_nan_3d("Step5_Backsub", "om_mid", chk_step, e, chk_ne, ny, nx, nz + 1, w_b);
    }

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
        RightView3DUnmanaged<float> rho_0f;
        if (has_moist && dphi_diab_.size() > 0) {
            rho_0f = RightView3DUnmanaged<float>(
                reinterpret_cast<float*>(dphi_diab_.data() + static_cast<size_t>(e) * nz * ny * nx),
                nz, ny, nx);
        }
        const bool can_save_rho0f = has_moist && (dphi_diab_.size() > 0);
        int need_repair = 0;

        // FFSL-2/3/4: Fuse exact FP64 dry-density Z1/X/Y + Z2/EOS directly into (tke, qv),
        // emitting FP32 rho_0f (in member e's idle dphi_diab_ slice) and rho_3f (in idle phi_a)!
        if (has_moist && mcfg_.enable_pbl_tke) {
            advect_step6_rho_and_2scalars_xy_dev(
                e, ny, nx, nz, ng, dx, dy, dt, per_x, per_y, xy_first, use_msf, can_save_rho0f, im2f,
                dz_grid, u_mid_acc, v_mid_acc, w_b,
                rdry, rho_0f, rho_1d, rho_1f, rho_2d, rho_3d,
                q1_a, q1_b, q_a, q_b, state.tke, state.qv);
            need_repair = ffsl_sweep_z2_rho_2s_eos_sram_dev(
                e, ny, nx, nz, ng, 0.5 * dt, use_msf, has_moist, 0.01, 0.0,
                im2f, fmask, flut, dz_grid, h_zs, w_b, rho_3d, phi_a, q1_a, q_a,
                rdry, state.tke, state.qv, r_thb, ref_.pi_bar, s_thp, s_pip, wet_col_flags_);
        } else if (has_moist) {
            advect_step6_rho_and_1scalar_xy_dev(
                e, ny, nx, nz, ng, dx, dy, dt, per_x, per_y, xy_first, use_msf, can_save_rho0f, im2f,
                dz_grid, u_mid_acc, v_mid_acc, w_b,
                rdry, rho_0f, rho_1d, rho_1f, rho_2d, rho_3d, q_a, q_b, state.qv);
            need_repair = ffsl_sweep_z2_rho_1s_eos_sram_dev(
                e, ny, nx, nz, ng, 0.5 * dt, use_msf, true, has_moist, 0.0,
                im2f, fmask, flut, dz_grid, h_zs, w_b, rho_3d, phi_a, q_a,
                rdry, state.qv, r_thb, ref_.pi_bar, r_qvb, s_thp, s_pip, wet_col_flags_);
        } else if (mcfg_.enable_pbl_tke) {
            advect_step6_rho_and_1scalar_xy_dev(
                e, ny, nx, nz, ng, dx, dy, dt, per_x, per_y, xy_first, use_msf, false, im2f,
                dz_grid, u_mid_acc, v_mid_acc, w_b,
                rdry, rho_0f, rho_1d, rho_1f, rho_2d, rho_3d, q_a, q_b, state.tke);
            need_repair = ffsl_sweep_z2_rho_1s_eos_sram_dev(
                e, ny, nx, nz, ng, 0.5 * dt, use_msf, false, false, 0.01,
                im2f, fmask, flut, dz_grid, h_zs, w_b, rho_3d, phi_a, q_a,
                rdry, state.tke, r_thb, ref_.pi_bar, r_qvb, s_thp, s_pip, wet_col_flags_);
        } else {
            ffsl_sweep_z_rho_from_rdry_dev(e, ny, nx, nz, 0.5 * dt, use_msf, im2f, dz_grid, w_b, rdry, rho_1d, rho_1f, false);
            if (xy_first) {
                ffsl_sweep_x_rho_dev<double>(ny, nx, nz, nx, ny, dx, dt, per_x, VelMode::Cell, dz_grid, u_mid_acc, rho_1d, rho_2d);
                ffsl_sweep_y_rho_dev<double>(ny, nx, nz, nx, ny, dy, dt, per_y, VelMode::Cell, dz_grid, v_mid_acc, rho_2d, rho_3d);
            } else {
                ffsl_sweep_y_rho_dev<double>(ny, nx, nz, nx, ny, dy, dt, per_y, VelMode::Cell, dz_grid, v_mid_acc, rho_1d, rho_2d);
                ffsl_sweep_x_rho_dev<double>(ny, nx, nz, nx, ny, dx, dt, per_x, VelMode::Cell, dz_grid, u_mid_acc, rho_2d, rho_3d);
            }
            need_repair = ffsl_sweep_z_rho_to_rdry_and_check_eos_dev(
                e, ny, nx, nz, ng, 0.5 * dt, use_msf, has_moist, im2f, dz_grid, h_zs,
                w_b, rho_3d, rdry, r_thb, ref_.pi_bar, r_qvb, s_thp, s_pip, s_qv, wet_col_flags_);
        }
        if (chk_nan) {
            report_first_nan_4d("Step6_LimitUV_Rho", "rdry", chk_step, e, chk_ne, nz, ny, nx, 0, rdry);
            if (has_moist) {
                report_first_nan_4d("Step6_LimitUV_Rho", "qv", chk_step, e, chk_ne, nz, ny, nx, ng, state.qv);
            }
            if (mcfg_.enable_pbl_tke) {
                report_first_nan_4d("Step6_LimitUV_Rho", "tke", chk_step, e, chk_ne, nz, ny, nx, ng, state.tke);
            }
        }

        // FFSL-1: Zero-VRAM 4-Scalar Batched 16x16xK Active-Tile Hydrometeor Transport!
        // rhs_ (rho_3d) is now 100% free -> transpose rho_2d -> FP32 LayoutRight rho_2f in rhs_,
        // freeing dphi_ as 4th GaleLayout FP32 scratch buffer hb1!
        if (has_moist) {
            RightView3DUnmanaged<float> rho_2f(reinterpret_cast<float*>(rhs_.data()), nz, ny, nx);
            transpose_rho2d_to_rho2f_right_dev(ny, nx, nz, rho_2d, rho_2f);
            GaleView3DUnmanaged<float> hb1(reinterpret_cast<float*>(dphi_.data()), ny, nx, nz);

            advect_hydro_quad_tiled_dev(
                e, ny, nx, nz, ng, nt_y_, nt_x_, dx, dy, dt, per_x, per_y, xy_first,
                use_msf, im2f, rdry,
                use_qcond_mask, qcond_mask, 1ULL, dz_grid, u_mid_acc, v_mid_acc, w_b,
                rho_0f, rho_1f, rho_2f, phi_a,
                thp_b, hb1, q_a, q_b,
                state.qc, state.nc, state.qr, state.nr,
                hydro_mask1_, hydro_mask2_, hydro_mask3_, hydro_mask4_,
                hydro_p2_1_,  hydro_p2_2_,  hydro_p2_3_,  hydro_p2_4_,
                hydro_dil1_,  hydro_dil2_,  hydro_dil3_,  hydro_dil4_,
                state.qv, 1u | 4u);
            advect_hydro_quad_tiled_dev(
                e, ny, nx, nz, ng, nt_y_, nt_x_, dx, dy, dt, per_x, per_y, xy_first,
                use_msf, im2f, rdry,
                use_qcond_mask && mcfg_.enable_p3_ice, qcond_mask, 2ULL, dz_grid, u_mid_acc, v_mid_acc, w_b,
                rho_0f, rho_1f, rho_2f, phi_a,
                thp_b, hb1, q_a, q_b,
                state.qi, state.ni, state.qir, state.bir,
                hydro_mask1_, hydro_mask2_, hydro_mask3_, hydro_mask4_,
                hydro_p2_1_,  hydro_p2_2_,  hydro_p2_3_,  hydro_p2_4_,
                hydro_dil1_,  hydro_dil2_,  hydro_dil3_,  hydro_dil4_,
                state.qv, 1u);
            if (has_2cat) {
                advect_hydro_quad_tiled_dev(
                    e, ny, nx, nz, ng, nt_y_, nt_x_, dx, dy, dt, per_x, per_y, xy_first,
                    use_msf, im2f, rdry,
                    use_qcond_mask, qcond_mask, 4ULL, dz_grid, u_mid_acc, v_mid_acc, w_b,
                    rho_0f, rho_1f, rho_2f, phi_a,
                    thp_b, hb1, q_a, q_b,
                    state.qi2, state.ni2, state.qir2, state.bir2,
                    hydro_mask1_, hydro_mask2_, hydro_mask3_, hydro_mask4_,
                    hydro_p2_1_,  hydro_p2_2_,  hydro_p2_3_,  hydro_p2_4_,
                    hydro_dil1_,  hydro_dil2_,  hydro_dil3_,  hydro_dil4_,
                    state.qv, 1u);
            }
            if (chk_nan) {
                report_first_nan_4d("Step6_Hydros", "qc", chk_step, e, chk_ne, nz, ny, nx, ng, state.qc);
                report_first_nan_4d("Step6_Hydros", "nc", chk_step, e, chk_ne, nz, ny, nx, ng, state.nc);
                report_first_nan_4d("Step6_Hydros", "qr", chk_step, e, chk_ne, nz, ny, nx, ng, state.qr);
                report_first_nan_4d("Step6_Hydros", "nr", chk_step, e, chk_ne, nz, ny, nx, ng, state.nr);
                if (mcfg_.enable_p3_ice) {
                    report_first_nan_4d("Step6_Hydros", "qi",  chk_step, e, chk_ne, nz, ny, nx, ng, state.qi);
                    report_first_nan_4d("Step6_Hydros", "qir", chk_step, e, chk_ne, nz, ny, nx, ng, state.qir);
                    report_first_nan_4d("Step6_Hydros", "bir", chk_step, e, chk_ne, nz, ny, nx, ng, state.bir);
                    report_first_nan_4d("Step6_Hydros", "ni",  chk_step, e, chk_ne, nz, ny, nx, ng, state.ni);
                    if (has_2cat) {
                        report_first_nan_4d("Step6_Hydros", "qi2",  chk_step, e, chk_ne, nz, ny, nx, ng, state.qi2);
                        report_first_nan_4d("Step6_Hydros", "qir2", chk_step, e, chk_ne, nz, ny, nx, ng, state.qir2);
                        report_first_nan_4d("Step6_Hydros", "bir2", chk_step, e, chk_ne, nz, ny, nx, ng, state.bir2);
                        report_first_nan_4d("Step6_Hydros", "ni2",  chk_step, e, chk_ne, nz, ny, nx, ng, state.ni2);
                    }
                }
            }
        }

        // Sparse stream-compacted conservative flux-form EOS density repair (runs ONLY if need_repair != 0!)
        if (need_repair != 0) {
            repair_rho_dry_and_tracers_dev(
                e, ny, nx, nz, ng, per_x, per_y, use_msf,
                has_moist, mcfg_.enable_p3_ice, has_2cat, mcfg_.enable_pbl_tke,
                dz_grid, im2f, r_thb, ref_.pi_bar, r_qvb,
                state, rdry, rhs_, dphi_,
                thp_b, phi_a, helm_.s_xkm1, helm_.s_tmp, helm_.s_gz,
                wet_col_flags_, wet_col_queue_);
            if (chk_nan) {
                report_first_nan_4d("Step6_Repair", "rdry", chk_step, e, chk_ne, nz, ny, nx, 0, rdry);
                if (has_moist) {
                    report_first_nan_4d("Step6_Repair", "qv", chk_step, e, chk_ne, nz, ny, nx, ng, state.qv);
                    report_first_nan_4d("Step6_Repair", "qc", chk_step, e, chk_ne, nz, ny, nx, ng, state.qc);
                    report_first_nan_4d("Step6_Repair", "qr", chk_step, e, chk_ne, nz, ny, nx, ng, state.qr);
                    if (mcfg_.enable_p3_ice) {
                        report_first_nan_4d("Step6_Repair", "qi", chk_step, e, chk_ne, nz, ny, nx, ng, state.qi);
                        if (has_2cat) {
                            report_first_nan_4d("Step6_Repair", "qi2", chk_step, e, chk_ne, nz, ny, nx, ng, state.qi2);
                        }
                    }
                }
                if (mcfg_.enable_pbl_tke) {
                    report_first_nan_4d("Step6_Repair", "tke", chk_step, e, chk_ne, nz, ny, nx, ng, state.tke);
                }
            }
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
    const bool has_2cat = state.has_p3_2cat();
    View4D<StorageReal>::host_mirror_type h_qi2;
    if (has_2cat) {
        h_qi2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi2);
    }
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
                                const double qi2_k = has_2cat
                                    ? static_cast<double>(static_cast<float>(h_qi2(ens_idx, k, gj, gi)))
                                    : 0.0;
                                max_qcond = std::max(max_qcond, qc_k + qr_k + qi_k + qi2_k);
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

double Gale3DDycore::effective_rad_dt(double sim_time_s) const {
    if (!rad_initialized_ || !has_latlon_bounds_ || mcfg_.rad_dt >= 600.0) {
        return mcfg_.rad_dt;
    }
    // RAD-3: Exact O(1) analytical upper bound on max(mu0) over [lat_min, lat_max] x [lon_min, lon_max].
    // Only relaxes LW-only cadence to 600 s when 100% of the domain is strictly nocturnal (max_mu0 <= -0.02);
    // keeps full rad_dt (e.g., 300 s) whenever ANY point is in daytime or twilight!
    constexpr double deg2rad = phys::pi_num / 180.0;
    const double utc_now = mcfg_.start_utc_seconds + sim_time_s;
    const double d = static_cast<double>(mcfg_.start_day_of_year) + utc_now / 86400.0;
    const double decl = 23.44 * deg2rad * std::sin(2.0 * phys::pi_num * (d - 81.0) / 365.0);
    const double s_dec = std::sin(decl);
    const double c_dec = std::cos(decl);

    const double utc_hr = std::fmod(utc_now / 3600.0, 24.0);
    // Exact solar noon longitude in [-180, 180]
    double noon_lon = (12.0 - utc_hr) * 15.0;
    noon_lon -= 360.0 * std::floor((noon_lon - lon_min_deg_) / 360.0);
    double cos_h_max = -1.0;
    if (noon_lon >= lon_min_deg_ && noon_lon <= lon_max_deg_) {
        cos_h_max = 1.0;
    } else {
        const double h_min = (utc_hr + lon_min_deg_ / 15.0 - 12.0) * (phys::pi_num / 12.0);
        const double h_max = (utc_hr + lon_max_deg_ / 15.0 - 12.0) * (phys::pi_num / 12.0);
        cos_h_max = std::max(std::cos(h_min), std::cos(h_max));
    }

    const double phi_min = lat_min_deg_ * deg2rad;
    const double phi_max = lat_max_deg_ * deg2rad;
    auto eval_mu = [&](double phi) {
        return std::sin(phi) * s_dec + std::cos(phi) * c_dec * cos_h_max;
    };
    double max_mu0 = std::max(eval_mu(phi_min), eval_mu(phi_max));
    if (cos_h_max > 0.0) {
        const double phi_star = std::atan2(s_dec, c_dec * cos_h_max);
        if (phi_star >= phi_min && phi_star <= phi_max) {
            max_mu0 = std::max(max_mu0, eval_mu(phi_star));
        }
    }
    return (max_mu0 <= -0.02) ? 600.0 : mcfg_.rad_dt;
}

void Gale3DDycore::step_qdeim_radiation(State& state, double dt) {
    if (!mcfg_.enable_radiation) return;

    const double eff_rad_dt = effective_rad_dt(state.sim_time_s);
    const bool need_update = !rad_initialized_ ||
                             (state.sim_time_s - last_rad_time_s_ >= eff_rad_dt - 1.0e-9);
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
        const bool has_2cat  = has_ice && mcfg_.enable_p3_2cat_ice && state.has_p3_2cat();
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
        auto v_qi2  = state.qi2;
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
        auto v_htop = grid_.h_topo;
        auto v_qr   = state.qr;

        auto d_clr  = d_tile_is_clear_;
        auto d_ns   = d_qdeim_tile_ns_;
        auto d_soff = d_qdeim_tile_off_;
        auto d_poff = d_qdeim_proj_off_;
        auto d_sj   = d_qdeim_samp_j_;
        auto d_si   = d_qdeim_samp_i_;
        auto d_proj = d_qdeim_proj_;
        auto d_rs   = d_qdeim_rad_samp_;
        auto d_ss   = d_qdeim_sfc_samp_;

        // RAD-2: GPU-native, zero-host-sync 2x2 smooth-clear-sky radiation gate.
        // Evaluates 1 anchor column per 2x2 quad ONLY where all 4 columns strictly satisfy:
        //   qc+qr+qi(+qi2) == 0, dh < 25 m, dlm < 0.01, dif < 0.01, dswe < 1 mm, dalb < 0.02,
        //   dem < 0.01, dT_skin < 0.5 K, dthp < 0.5 K, dqv < 5e-4, and sub-saturation (c_tot == 0).
        // Non-smooth quads (cloudy, coastal, mountain, snow-edge, thermal-front) run 100% exact 2 km
        // with 0.000e+00 difference; smooth quads interpolate ONLY smooth flat-sky (sw_dn/mu0, lw_dn, rad)
        // and ALWAYS evaluate exact 2 km sw_net, Kirchhoff lw_net, and 3D topo slope/sky_view!
        static const bool rad_no_2x2 = []() {
            const char* env = std::getenv("ECHO_RAD_NO_2X2");
            return (env && env[0] == '1');
        }();
        const bool use_rad2 = (!rad_no_2x2) && (ny >= 2) && (nx >= 2);
        const int nq_y = ny / 2;
        const int nq_x = nx / 2;
        const int ny2  = nq_y * 2;
        const int nx2  = nq_x * 2;
        auto quad_sm   = rad_quad_smooth_;

        if (use_rad2) {
            constexpr Real p0_r = static_cast<Real>(phys::p0);
            Kokkos::parallel_for(
                "gale3d.rad_gate_2x2",
                make_policy_3d({0, 0, 0}, {ne, nq_y, nq_x}),
                KOKKOS_LAMBDA(int e, int qj, int qi) {
                    const int j0 = 2 * qj;
                    const int i0 = 2 * qi;
                    const int qidx = (e * nq_y + qj) * nq_x + qi;
                    if (use_qdeim && e == 0) {
                        const int t_idx = (j0 / TILE_N) * nt_x + (i0 / TILE_N);
                        if (d_clr(t_idx) != 0u) {
                            quad_sm(qidx) = static_cast<uint8_t>(0u);
                            return;
                        }
                    }
                    const int gj0 = ng + j0, gi0 = ng + i0;
                    const int gj1 = gj0 + 1, gi1 = gi0 + 1;

                    // O(1) 2D surface & terrain smoothness check (immediately rejects mountains, cliffs, coasts, snow edges)
                    const Real h00 = v_htop(gj0, gi0), h01 = v_htop(gj0, gi1);
                    const Real h10 = v_htop(gj1, gi0), h11 = v_htop(gj1, gi1);
                    const Real h_min = Kokkos::min(Kokkos::min(h00, h01), Kokkos::min(h10, h11));
                    const Real h_max = Kokkos::max(Kokkos::max(h00, h01), Kokkos::max(h10, h11));
                    if (h_max - h_min >= Real(25.0)) { quad_sm(qidx) = 0u; return; }
                    // Guard against mountain-flank / cliff curvature where linear 4 km interpolation errs > 0.2 W/m^2
                    if (qi + 1 < nq_x) {
                        const Real h02 = v_htop(gj0, gi0 + 2);
                        if (Kokkos::abs(h01 - Real(0.5) * (h00 + h02)) >= Real(1.5)) { quad_sm(qidx) = 0u; return; }
                    } else if (qi > 0) {
                        const Real hm2 = v_htop(gj0, gi0 - 2);
                        if (Kokkos::abs(h01 - (Real(1.5) * h00 - Real(0.5) * hm2)) >= Real(1.5)) { quad_sm(qidx) = 0u; return; }
                    } else if (Kokkos::abs(h01 - h00) >= Real(3.0)) {
                        quad_sm(qidx) = 0u; return;
                    }
                    if (qj + 1 < nq_y) {
                        const Real h20 = v_htop(gj0 + 2, gi0);
                        if (Kokkos::abs(h10 - Real(0.5) * (h00 + h20)) >= Real(1.5)) { quad_sm(qidx) = 0u; return; }
                    } else if (qj > 0) {
                        const Real hm2 = v_htop(gj0 - 2, gi0);
                        if (Kokkos::abs(h10 - (Real(1.5) * h00 - Real(0.5) * hm2)) >= Real(1.5)) { quad_sm(qidx) = 0u; return; }
                    } else if (Kokkos::abs(h10 - h00) >= Real(3.0)) {
                        quad_sm(qidx) = 0u; return;
                    }
                    // Also check bilinear residual of corner (1,1) relative to (0,1)+(1,0)-(0,0)
                    if (Kokkos::abs(h11 - (h01 + h10 - h00)) >= Real(1.5)) { quad_sm(qidx) = 0u; return; }

                    const Real lm00 = v_lm(gj0, gi0), lm01 = v_lm(gj0, gi1);
                    const Real lm10 = v_lm(gj1, gi0), lm11 = v_lm(gj1, gi1);
                    if (Kokkos::max(Kokkos::max(lm00, lm01), Kokkos::max(lm10, lm11)) -
                        Kokkos::min(Kokkos::min(lm00, lm01), Kokkos::min(lm10, lm11)) >= Real(0.01)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    const Real if00 = v_if(gj0, gi0), if01 = v_if(gj0, gi1);
                    const Real if10 = v_if(gj1, gi0), if11 = v_if(gj1, gi1);
                    if (Kokkos::max(Kokkos::max(if00, if01), Kokkos::max(if10, if11)) -
                        Kokkos::min(Kokkos::min(if00, if01), Kokkos::min(if10, if11)) >= Real(0.01)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    const Real sw00 = v_swe(e, gj0, gi0), sw01 = v_swe(e, gj0, gi1);
                    const Real sw10 = v_swe(e, gj1, gi0), sw11 = v_swe(e, gj1, gi1);
                    if (Kokkos::max(Kokkos::max(sw00, sw01), Kokkos::max(sw10, sw11)) -
                        Kokkos::min(Kokkos::min(sw00, sw01), Kokkos::min(sw10, sw11)) >= Real(1.0)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    const Real al00 = v_alb(gj0, gi0), al01 = v_alb(gj0, gi1);
                    const Real al10 = v_alb(gj1, gi0), al11 = v_alb(gj1, gi1);
                    if (Kokkos::max(Kokkos::max(al00, al01), Kokkos::max(al10, al11)) -
                        Kokkos::min(Kokkos::min(al00, al01), Kokkos::min(al10, al11)) >= Real(0.02)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    const Real em00 = v_em(gj0, gi0), em01 = v_em(gj0, gi1);
                    const Real em10 = v_em(gj1, gi0), em11 = v_em(gj1, gi1);
                    if (Kokkos::max(Kokkos::max(em00, em01), Kokkos::max(em10, em11)) -
                        Kokkos::min(Kokkos::min(em00, em01), Kokkos::min(em10, em11)) >= Real(0.01)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    const Real ts00 = v_ts(e, gj0, gi0), ts01 = v_ts(e, gj0, gi1);
                    const Real ts10 = v_ts(e, gj1, gi0), ts11 = v_ts(e, gj1, gi1);
                    if (Kokkos::max(Kokkos::max(ts00, ts01), Kokkos::max(ts10, ts11)) -
                        Kokkos::min(Kokkos::min(ts00, ts01), Kokkos::min(ts10, ts11)) >= Real(0.5)) {
                        quad_sm(qidx) = 0u; return;
                    }

                    // 3D column clear-sky (qc+qr+qi==0) & thermal/moisture smoothness + subgrid-cloud guard
                    bool ok = true;
                    for (int k = 0; k < nz; ++k) {
                        if (has_moist) {
                            const Real qh = static_cast<Real>(v_qc(e, k, gj0, gi0)) + static_cast<Real>(v_qc(e, k, gj0, gi1)) +
                                            static_cast<Real>(v_qc(e, k, gj1, gi0)) + static_cast<Real>(v_qc(e, k, gj1, gi1)) +
                                            static_cast<Real>(v_qr(e, k, gj0, gi0)) + static_cast<Real>(v_qr(e, k, gj0, gi1)) +
                                            static_cast<Real>(v_qr(e, k, gj1, gi0)) + static_cast<Real>(v_qr(e, k, gj1, gi1));
                            if (qh > Real(0.0)) { ok = false; break; }
                            if (has_ice) {
                                const Real qih = static_cast<Real>(v_qi(e, k, gj0, gi0)) + static_cast<Real>(v_qi(e, k, gj0, gi1)) +
                                                 static_cast<Real>(v_qi(e, k, gj1, gi0)) + static_cast<Real>(v_qi(e, k, gj1, gi1));
                                if (qih > Real(0.0)) { ok = false; break; }
                                if (has_2cat) {
                                    const Real qi2h = static_cast<Real>(v_qi2(e, k, gj0, gi0)) + static_cast<Real>(v_qi2(e, k, gj0, gi1)) +
                                                      static_cast<Real>(v_qi2(e, k, gj1, gi0)) + static_cast<Real>(v_qi2(e, k, gj1, gi1));
                                    if (qi2h > Real(0.0)) { ok = false; break; }
                                }
                            }
                        }
                        const Real th00 = v_thp(e, k, gj0, gi0), th01 = v_thp(e, k, gj0, gi1);
                        const Real th10 = v_thp(e, k, gj1, gi0), th11 = v_thp(e, k, gj1, gi1);
                        const Real th_min = Kokkos::min(Kokkos::min(th00, th01), Kokkos::min(th10, th11));
                        const Real th_max = Kokkos::max(Kokkos::max(th00, th01), Kokkos::max(th10, th11));
                        if (th_max - th_min >= Real(0.5)) { ok = false; break; }

                        if (has_moist) {
                            const Real qv00 = v_qv(e, k, gj0, gi0), qv01 = v_qv(e, k, gj0, gi1);
                            const Real qv10 = v_qv(e, k, gj1, gi0), qv11 = v_qv(e, k, gj1, gi1);
                            const Real qv_min = Kokkos::min(Kokkos::min(qv00, qv01), Kokkos::min(qv10, qv11));
                            const Real qv_max = Kokkos::max(Kokkos::max(qv00, qv01), Kokkos::max(qv10, qv11));
                            if (qv_max - qv_min >= Real(5.0e-4)) { ok = false; break; }
                            if (k > 0 && qv_max > Real(1.0e-6)) {
                                const Real pi_k = Kokkos::max(Real(0.05), v_pib(k, gj0, gi0) + v_pip(e, k, gj0, gi0));
                                const Real pf_k = pi_k * pi_k * pi_k * Kokkos::sqrt(pi_k);
                                const Real p_k  = p0_r * pf_k;
                                const Real T_lo = Kokkos::max(Real(170.0), Kokkos::min(Real(350.0), (v_thb(k, gj0, gi0) + th_min) * pi_k));
                                const Real qs_l = echo::radiation::qsat_liquid(T_lo, p_k);
                                if (qv_max > Real(0.75) * qs_l) { ok = false; break; }
                                if (T_lo < Real(269.15)) {
                                    const Real tc = T_lo - Real(273.15);
                                    const Real es_i = Real(611.2) * echo::radiation::rad_fast_exp(Real(21.875) * tc / Kokkos::max(Real(30.0), T_lo - Real(7.66)));
                                    const Real qs_i = static_cast<Real>(phys::eps_v) * es_i / Kokkos::max(Real(100.0), p_k - es_i);
                                    if (qv_max > Real(0.72) * qs_i) { ok = false; break; }
                                }
                            }
                        }
                    }
                    quad_sm(qidx) = ok ? static_cast<uint8_t>(1u) : static_cast<uint8_t>(0u);
                });
        }

        // 1. Evaluate all active columns directly on device (RAD-1 warp-strided SMEM on GPU/GPU-layout
        //    with 4-phase parity grouping so non-anchor warps in smooth clear-sky regions exit immediately!).
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
        const int nph_y = (ny + 1) / 2;
        const int nph_x = (nx + 1) / 2;
        const int64_t n_per_phase = static_cast<int64_t>(ne) * static_cast<int64_t>(nph_y) * static_cast<int64_t>(nph_x);
        const int64_t n_total_rad = static_cast<int64_t>(4) * n_per_phase;
        const int rad_ts = echo::radiation::rad_smem_recommended_team_size(nz);
        if (rad_ts > 0) {
            const int n_teams = static_cast<int>((n_total_rad + rad_ts - 1) / rad_ts);
            auto rad_policy = echo::radiation::make_rad_smem_team_policy(n_teams, nz, rad_ts);
            Kokkos::parallel_for(
                "gale3d.rad_full_cols_smem",
                rad_policy,
                KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                    Real* smem_ptr = static_cast<Real*>(team.team_scratch(0).get_shmem(
                        echo::radiation::rad_smem_team_bytes(nz, rad_ts)));
                    const int tid = team.team_rank();
                    const int tsz = team.team_size();
                    const int64_t base = static_cast<int64_t>(team.league_rank()) * static_cast<int64_t>(rad_ts);
                    for (int off = tid; off < rad_ts; off += tsz) {
                        const int64_t idx = base + off;
                        if (idx >= n_total_rad) break;
                        const int phase = static_cast<int>(idx / n_per_phase);
                        const int64_t rem0 = idx - static_cast<int64_t>(phase) * n_per_phase;
                        const int qi = static_cast<int>(rem0 % nph_x);
                        const int64_t rem1 = rem0 / nph_x;
                        const int qj = static_cast<int>(rem1 % nph_y);
                        const int e  = static_cast<int>(rem1 / nph_y);
                        const int j  = 2 * qj + (phase >> 1);
                        const int i  = 2 * qi + (phase & 1);
                        if (j >= ny || i >= nx) continue;
                        if (use_rad2 && phase != 0 && j < ny2 && i < nx2) {
                            const int qidx = (e * nq_y + qj) * nq_x + qi;
                            if (quad_sm(qidx) != 0u) continue;
                        }
                        if (use_qdeim && e == 0) {
                            const int t_idx = (j / TILE_N) * nt_x + (i / TILE_N);
                            if (d_clr(t_idx) != 0u) continue;
                        }
                        Gale3DRadColumnDev col{
                            e, ng + j, ng + i, -1, has_2cat,
                            v_thp, v_pip, v_qv, v_qc, v_nc, v_qi, v_qir, v_bir, v_ni, v_tke, v_qi2,
                            v_thb, v_pib, v_rhob, v_dzs,
                            v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf, v_swe, v_ts,
                            v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                        };
                        echo::radiation::compute_radiation_column_smem(
                            col, smem_ptr, tid, tsz, nz, doy, utc_now, has_moist, has_ice);
                    }
                });
        } else
#endif
        if (nz <= 64) {
            Kokkos::parallel_for(
                "gale3d.rad_full_cols_64",
                make_policy_3d({0, 0, 0}, {ne, ny, nx}),
                KOKKOS_LAMBDA(int e, int j, int i) {
                    if (use_rad2 && (((j & 1) != 0) || ((i & 1) != 0)) && j < ny2 && i < nx2) {
                        const int qidx = (e * nq_y + (j >> 1)) * nq_x + (i >> 1);
                        if (quad_sm(qidx) != 0u) return;
                    }
                    if (use_qdeim && e == 0) {
                        const int t_idx = (j / TILE_N) * nt_x + (i / TILE_N);
                        if (d_clr(t_idx) != 0u) return;
                    }
                    Gale3DRadColumnDev col{
                        e, ng + j, ng + i, -1, has_2cat,
                        v_thp, v_pip, v_qv, v_qc, v_nc, v_qi, v_qir, v_bir, v_ni, v_tke, v_qi2,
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
                    if (use_rad2 && (((j & 1) != 0) || ((i & 1) != 0)) && j < ny2 && i < nx2) {
                        const int qidx = (e * nq_y + (j >> 1)) * nq_x + (i >> 1);
                        if (quad_sm(qidx) != 0u) return;
                    }
                    if (use_qdeim && e == 0) {
                        const int t_idx = (j / TILE_N) * nt_x + (i / TILE_N);
                        if (d_clr(t_idx) != 0u) return;
                    }
                    Gale3DRadColumnDev col{
                        e, ng + j, ng + i, -1, has_2cat,
                        v_thp, v_pip, v_qv, v_qc, v_nc, v_qi, v_qir, v_bir, v_ni, v_tke, v_qi2,
                        v_thb, v_pib, v_rhob, v_dzs,
                        v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf, v_swe, v_ts,
                        v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                    };
                    echo::radiation::compute_radiation_column<echo::radiation::RAD_MAX_NZ>(
                        col, nz, doy, utc_now, has_moist, has_ice);
                });
        }

        // RAD-2 Pass 3: Bilinearly interpolate smooth flat-sky (sw_dn/mu0, lw_dn, rad_dth_dt) onto the 3
        // non-anchor columns of each smooth-clear-sky 2x2 quad, then evaluate EXACT 2 km sw_net, Kirchhoff
        // lw_net, and 3D topographic slope/sky_view (strictly 0.0 diff on non-smooth quads!).
        if (use_rad2) {
            Kokkos::parallel_for(
                "gale3d.rad_interp_2x2",
                make_policy_3d({0, 0, 0}, {ne, nq_y, nq_x}),
                KOKKOS_LAMBDA(int e, int qj, int qi) {
                    const int qidx = (e * nq_y + qj) * nq_x + qi;
                    if (quad_sm(qidx) == 0u) return;

                    const int gj0 = ng + 2 * qj;
                    const int gi0 = ng + 2 * qi;
                    const Real h00_i = v_htop(gj0, gi0);
                    const Real h01_i = v_htop(gj0, gi0 + 1);
                    const Real h10_i = v_htop(gj0 + 1, gi0);
                    const bool has_r  = (qi + 1 < nq_x) && (quad_sm(qidx + 1) != 0u) &&
                                        (Kokkos::abs(h01_i - Real(0.5) * (h00_i + v_htop(gj0, gi0 + 2))) < Real(1.5));
                    const bool has_l  = (!has_r) && (qi > 0) && (quad_sm(qidx - 1) != 0u) &&
                                        (Kokkos::abs(h01_i - (Real(1.5) * h00_i - Real(0.5) * v_htop(gj0, gi0 - 2))) < Real(1.5));
                    const bool has_u  = (qj + 1 < nq_y) && (quad_sm(qidx + nq_x) != 0u) &&
                                        (Kokkos::abs(h10_i - Real(0.5) * (h00_i + v_htop(gj0 + 2, gi0))) < Real(1.5));
                    const bool has_d  = (!has_u) && (qj > 0) && (quad_sm(qidx - nq_x) != 0u) &&
                                        (Kokkos::abs(h10_i - (Real(1.5) * h00_i - Real(0.5) * v_htop(gj0 - 2, gi0))) < Real(1.5));
                    const bool has_ru = has_r && has_u && (quad_sm(qidx + nq_x + 1) != 0u);

                    auto extract_anchor = [&](int aj, int ai, Real& sw_tr, Real& lw_fl) {
                        Real se_a = Real(0.0), sn_a = Real(0.0), mu0_a = Real(0.0);
                        echo::radiation::solar_unit_vector_enu(v_lat(aj, ai), v_lon(aj, ai), doy, utc_now, se_a, sn_a, mu0_a);
                        if (mu0_a > Real(0.01)) {
                            const Real tf_a = rad2_clear_topo_sw_fac(v_slx(aj, ai), v_sly(aj, ai), v_svf(aj, ai), mu0_a, se_a, sn_a);
                            const Real sw_flat = (tf_a > Real(0.05)) ? (v_swd(e, aj, ai) / tf_a) : v_swd(e, aj, ai);
                            sw_tr = sw_flat / mu0_a;
                        } else {
                            sw_tr = Real(0.0);
                        }
                        const Real svf_a = Kokkos::max(Real(0.55), Kokkos::min(Real(1.0), v_svf(aj, ai)));
                        if (svf_a < Real(0.999)) {
                            Real alb_a = Real(0.0), em_a = Real(0.0);
                            rad2_eval_sfc_props(v_lm(aj, ai), v_if(aj, ai), v_swe(e, aj, ai), v_alb(aj, ai), v_em(aj, ai), alb_a, em_a);
                            const Real ts_a = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), v_ts(e, aj, ai)));
                            const Real ts2_a = ts_a * ts_a;
                            const Real lw_wall = em_a * Real(5.670374419e-8) * ts2_a * ts2_a;
                            lw_fl = Kokkos::max(Real(0.0), (v_lwd(e, aj, ai) - (Real(1.0) - svf_a) * lw_wall) / svf_a);
                        } else {
                            lw_fl = v_lwd(e, aj, ai);
                        }
                    };

                    Real sw_tr00 = Real(0.0), lw_fl00 = Real(0.0);
                    Real sw_tr01 = Real(0.0), lw_fl01 = Real(0.0);
                    Real sw_tr10 = Real(0.0), lw_fl10 = Real(0.0);
                    Real sw_tr11 = Real(0.0), lw_fl11 = Real(0.0);
                    extract_anchor(gj0, gi0, sw_tr00, lw_fl00);
                    if (has_r)      extract_anchor(gj0, gi0 + 2, sw_tr01, lw_fl01);
                    else if (has_l) extract_anchor(gj0, gi0 - 2, sw_tr01, lw_fl01);
                    if (has_u)      extract_anchor(gj0 + 2, gi0, sw_tr10, lw_fl10);
                    else if (has_d) extract_anchor(gj0 - 2, gi0, sw_tr10, lw_fl10);
                    if (has_ru)     extract_anchor(gj0 + 2, gi0 + 2, sw_tr11, lw_fl11);

                    auto apply_local_2km = [&](int tj, int ti, Real sw_tr_c, Real lw_fl_c) {
                        Real se_c = Real(0.0), sn_c = Real(0.0), mu0_c = Real(0.0);
                        echo::radiation::solar_unit_vector_enu(v_lat(tj, ti), v_lon(tj, ti), doy, utc_now, se_c, sn_c, mu0_c);
                        Real sw_dn_c = Real(0.0);
                        if (mu0_c > Real(0.01) && sw_tr_c > Real(0.0)) {
                            const Real tf_c = rad2_clear_topo_sw_fac(v_slx(tj, ti), v_sly(tj, ti), v_svf(tj, ti), mu0_c, se_c, sn_c);
                            sw_dn_c = Kokkos::max(Real(0.0), sw_tr_c * mu0_c * tf_c);
                        }
                        Real alb_c = Real(0.0), em_c = Real(0.0);
                        rad2_eval_sfc_props(v_lm(tj, ti), v_if(tj, ti), v_swe(e, tj, ti), v_alb(tj, ti), v_em(tj, ti), alb_c, em_c);
                        const Real sw_net_c = sw_dn_c * (Real(1.0) - alb_c);

                        const Real ts_c  = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), v_ts(e, tj, ti)));
                        const Real ts2_c = ts_c * ts_c;
                        const Real b_c   = Real(5.670374419e-8) * ts2_c * ts2_c;
                        const Real svf_c = Kokkos::max(Real(0.55), Kokkos::min(Real(1.0), v_svf(tj, ti)));
                        const Real lw_up_c = em_c * b_c + (Real(1.0) - em_c) * lw_fl_c;
                        const Real lw_dn_eff_c = (svf_c < Real(0.999))
                                                     ? (svf_c * lw_fl_c + (Real(1.0) - svf_c) * em_c * b_c)
                                                     : lw_fl_c;
                        const Real lw_net_c = lw_dn_eff_c - lw_up_c;

                        v_swd(e, tj, ti) = Kokkos::isfinite(sw_dn_c) ? sw_dn_c : Real(0.0);
                        v_swn(e, tj, ti) = Kokkos::isfinite(sw_net_c) ? sw_net_c : Real(0.0);
                        v_lwd(e, tj, ti) = Kokkos::isfinite(lw_dn_eff_c) ? lw_dn_eff_c : Real(0.0);
                        v_lwn(e, tj, ti) = Kokkos::isfinite(lw_net_c) ? lw_net_c : Real(0.0);
                    };

                    // Corner (0, 1): 2nd-order centered interpolation (or 1-sided linear extrapolation at edge)
                    const Real sw_01 = has_r ? (Real(0.5) * (sw_tr00 + sw_tr01))
                                             : (has_l ? Kokkos::max(Real(0.0), Real(1.5) * sw_tr00 - Real(0.5) * sw_tr01) : sw_tr00);
                    const Real lw_01 = has_r ? (Real(0.5) * (lw_fl00 + lw_fl01))
                                             : (has_l ? Kokkos::max(Real(0.0), Real(1.5) * lw_fl00 - Real(0.5) * lw_fl01) : lw_fl00);
                    apply_local_2km(gj0, gi0 + 1, sw_01, lw_01);

                    // Corner (1, 0): 2nd-order centered interpolation (or 1-sided linear extrapolation at edge)
                    const Real sw_10 = has_u ? (Real(0.5) * (sw_tr00 + sw_tr10))
                                             : (has_d ? Kokkos::max(Real(0.0), Real(1.5) * sw_tr00 - Real(0.5) * sw_tr10) : sw_tr00);
                    const Real lw_10 = has_u ? (Real(0.5) * (lw_fl00 + lw_fl10))
                                             : (has_d ? Kokkos::max(Real(0.0), Real(1.5) * lw_fl00 - Real(0.5) * lw_fl10) : lw_fl00);
                    apply_local_2km(gj0 + 1, gi0, sw_10, lw_10);

                    // Corner (1, 1): bilinear interior or exact 2nd-order parallelogram (sw_01 + sw_10 - sw_00)
                    const Real sw_11 = has_ru ? (Real(0.25) * (sw_tr00 + sw_tr01 + sw_tr10 + sw_tr11))
                                              : Kokkos::max(Real(0.0), sw_01 + sw_10 - sw_tr00);
                    const Real lw_11 = has_ru ? (Real(0.25) * (lw_fl00 + lw_fl01 + lw_fl10 + lw_fl11))
                                              : Kokkos::max(Real(0.0), lw_01 + lw_10 - lw_fl00);
                    apply_local_2km(gj0 + 1, gi0 + 1, sw_11, lw_11);

                    // Interpolate smooth clear-sky vertical radiative heating profile
                    for (int k = 0; k < nz; ++k) {
                        const Real r00 = static_cast<Real>(v_rad(e, k, gj0, gi0));
                        const Real r01 = has_r  ? static_cast<Real>(v_rad(e, k, gj0, gi0 + 2))
                                                : (has_l ? static_cast<Real>(v_rad(e, k, gj0, gi0 - 2)) : r00);
                        const Real r10 = has_u  ? static_cast<Real>(v_rad(e, k, gj0 + 2, gi0))
                                                : (has_d ? static_cast<Real>(v_rad(e, k, gj0 - 2, gi0)) : r00);
                        const Real r11 = has_ru ? static_cast<Real>(v_rad(e, k, gj0 + 2, gi0 + 2)) : r00;
                        const Real out_01 = has_r ? (Real(0.5) * (r00 + r01))
                                                  : (has_l ? (Real(1.5) * r00 - Real(0.5) * r01) : r00);
                        const Real out_10 = has_u ? (Real(0.5) * (r00 + r10))
                                                  : (has_d ? (Real(1.5) * r00 - Real(0.5) * r10) : r00);
                        const Real out_11 = has_ru ? (Real(0.25) * (r00 + r01 + r10 + r11))
                                                   : (out_01 + out_10 - r00);
                        v_rad(e, k, gj0, gi0 + 1)     = static_cast<StorageReal>(out_01);
                        v_rad(e, k, gj0 + 1, gi0)     = static_cast<StorageReal>(out_10);
                        v_rad(e, k, gj0 + 1, gi0 + 1) = static_cast<StorageReal>(out_11);
                    }
                });
        }

        // 2. Evaluate Q-DEIM sample columns & project onto clear-sky tiles 100% on device
        if (use_qdeim) {
            const int n_qsamp = total_qdeim_samples_;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
            if (rad_ts > 0) {
                const int n_qteams = (n_qsamp + rad_ts - 1) / rad_ts;
                auto qrad_policy = echo::radiation::make_rad_smem_team_policy(n_qteams, nz, rad_ts);
                Kokkos::parallel_for(
                    "gale3d.rad_qdeim_samples_smem",
                    qrad_policy,
                    KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                        Real* smem_ptr = static_cast<Real*>(team.team_scratch(0).get_shmem(
                            echo::radiation::rad_smem_team_bytes(nz, rad_ts)));
                        const int tid = team.team_rank();
                        const int tsz = team.team_size();
                        const int base = team.league_rank() * rad_ts;
                        for (int off = tid; off < rad_ts; off += tsz) {
                            const int q = base + off;
                            if (q >= n_qsamp) break;
                            const int gj = ng + d_sj(q);
                            const int gi = ng + d_si(q);
                            Gale3DRadColumnDev col{
                                0, gj, gi, q, has_2cat,
                                v_thp, v_pip, v_qv, v_qc, v_nc, v_qi, v_qir, v_bir, v_ni, v_tke, v_qi2,
                                v_thb, v_pib, v_rhob, v_dzs,
                                v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf, v_swe, v_ts,
                                v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                            };
                            echo::radiation::compute_radiation_column_smem(
                                col, smem_ptr, tid, tsz, nz, doy, utc_now, has_moist, has_ice);
                        }
                    });
            } else
#endif
            if (nz <= 64) {
                Kokkos::parallel_for(
                    "gale3d.rad_qdeim_samples_64",
                    Kokkos::RangePolicy<ExecSpace>(0, n_qsamp),
                    KOKKOS_LAMBDA(int q) {
                        const int gj = ng + d_sj(q);
                        const int gi = ng + d_si(q);
                        Gale3DRadColumnDev col{
                            0, gj, gi, q, has_2cat,
                            v_thp, v_pip, v_qv, v_qc, v_nc, v_qi, v_qir, v_bir, v_ni, v_tke, v_qi2,
                            v_thb, v_pib, v_rhob, v_dzs,
                            v_lat, v_lon, v_lm, v_if, v_alb, v_em, v_slx, v_sly, v_svf, v_swe, v_ts,
                            v_rad, v_swd, v_swn, v_lwd, v_lwn, d_rs, d_ss
                        };
                        echo::radiation::compute_radiation_column<64>(col, nz, doy, utc_now, has_moist, has_ice);
                    });
            } else {
                Kokkos::parallel_for(
                    "gale3d.rad_qdeim_samples",
                    Kokkos::RangePolicy<ExecSpace>(0, n_qsamp),
                    KOKKOS_LAMBDA(int q) {
                        const int gj = ng + d_sj(q);
                        const int gi = ng + d_si(q);
                        Gale3DRadColumnDev col{
                            0, gj, gi, q, has_2cat,
                            v_thp, v_pip, v_qv, v_qc, v_nc, v_qi, v_qir, v_bir, v_ni, v_tke, v_qi2,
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
                Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>({0, 0}, {ny, nx}),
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
                    const double w_bare   = Kokkos::max(0.0, Kokkos::min(1.0, (0.34 - alb_base) / 0.12));
                    const double alb_snow = (1.0 - f_snow) * alb_base + f_snow * Kokkos::max(alb_base, 0.55);
                    const double alb_l    = alb_base + w_bare * (alb_snow - alb_base);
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

void Gale3DDycore::step_wet_compacted_p3(State& state, double dt, bool update_diag) {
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
    if (enable_ice && mcfg_.enable_p3_2cat_ice && !state.has_p3_2cat()) {
        state.enable_p3_2cat_storage();
    }
    const bool enable_2cat = enable_ice && mcfg_.enable_p3_2cat_ice && state.has_p3_2cat();
    const bool accum_snow  = mcfg_.enable_surface;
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
    auto qi2  = state.qi2;
    auto qir2 = state.qir2;
    auto bir2 = state.bir2;
    auto ni2  = state.ni2;
    auto pr_rain   = state.precip_rain;
    auto pr_ice    = state.precip_ice;
    auto snow_swe  = state.sfc.snow_swe;
    auto t_soil    = state.sfc.t_soil;
    auto q_soil    = state.sfc.q_soil;
    auto land_mask = state.sfc.land_mask;
    auto soil_type = state.sfc.soil_type;
    auto th_bar    = ref_.theta_bar;
    auto pi_bar    = ref_.pi_bar;
    auto dz_s      = grid_.dz_s;
    auto rdry      = rho_dry_;

    constexpr Real q_tiny = Real(1.0e-12);
    constexpr Real p0_r   = static_cast<Real>(phys::p0);

    // -------------------------------------------------------------------------
    // P3-2: Coalesced Early-Break Wet-Column Marking & Stream Compaction
    //       (eliminates host-blocking parallel_reduce & full-column dry scans;
    //        simultaneously updates 3-bit 16x16 qcond_tile_mask_ for Step 2D/3.3/6!)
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

            bool col_wet       = false;
            bool any_liq_tiny  = false;
            bool any_ice_tiny  = false;
            bool any_ice2_tiny = false;
            for (int k = 0; k < nz; ++k) {
                const Real qc_k  = static_cast<Real>(qc(e, k, gj, gi));
                const Real qr_k  = static_cast<Real>(qr(e, k, gj, gi));
                const Real qi_k  = enable_ice  ? static_cast<Real>(qi(e, k, gj, gi)) : Real(0.0);
                const Real qi2_k = enable_2cat ? static_cast<Real>(qi2(e, k, gj, gi)) : Real(0.0);
                if (qc_k > q_tiny || qr_k > q_tiny || qi_k > q_tiny || qi2_k > q_tiny) {
                    col_wet = true;
                    break;
                }
                if (qc_k > Real(0.0) || qr_k > Real(0.0) ||
                    static_cast<Real>(nc(e, k, gj, gi)) > Real(0.0) ||
                    static_cast<Real>(nr(e, k, gj, gi)) > Real(0.0)) {
                    any_liq_tiny = true;
                }
                if (enable_ice && (qi_k > Real(0.0) || static_cast<Real>(ni(e, k, gj, gi)) > Real(0.0) ||
                                   static_cast<Real>(qir(e, k, gj, gi)) > Real(0.0) ||
                                   static_cast<Real>(bir(e, k, gj, gi)) > Real(0.0))) {
                    any_ice_tiny = true;
                }
                if (enable_2cat && (qi2_k > Real(0.0) || static_cast<Real>(ni2(e, k, gj, gi)) > Real(0.0) ||
                                    static_cast<Real>(qir2(e, k, gj, gi)) > Real(0.0) ||
                                    static_cast<Real>(bir2(e, k, gj, gi)) > Real(0.0))) {
                    any_ice2_tiny = true;
                }
                const Real qv_k = qv(e, k, gj, gi);
                if (qv_k > Real(1.0e-6)) {
                    const Real z_k = static_cast<Real>(h_zs.eval_col(h1c, h2c, k));
                    if (z_k <= Real(18000.0)) {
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
            }
            const uint8_t phase_bits = (any_liq_tiny  ? static_cast<uint8_t>(2u) : static_cast<uint8_t>(0u)) |
                                       (any_ice_tiny  ? static_cast<uint8_t>(4u) : static_cast<uint8_t>(0u)) |
                                       (any_ice2_tiny ? static_cast<uint8_t>(8u) : static_cast<uint8_t>(0u));
            col_flags(cidx) = col_wet ? static_cast<uint8_t>(1u) : phase_bits;
        });

    // P3-A + P3-C: Zero-host-sync 32-column warp-coherent atomic strip compaction (e, j, i/32):
    //   - Eliminates blocking parallel_scan host sync completely!
    //   - Active warps load 32 contiguous i-columns -> 100% 128-B coalesced HBM3 across all 12 4D views!
    //   - P3-B: On GPU / GPU-layout, dispatches step_p3_column_smem via persistent TeamPolicy with
    //     warp-strided SMEM (0 B local-memory spill, guarded by scratch_size_max(0) with exact fallback!).
    const int n_strips_x     = (nx + 31) / 32;
    const int64_t n_strips_x64 = n_strips_x;
    const int64_t n_strips   = static_cast<int64_t>(ne) * ny64 * n_strips_x64;
    auto strip_queue = wet_strip_queue_;
    auto p3_counts   = d_p3_counts_;

    Kokkos::parallel_for(
        "gale3d.p3_zero_counts",
        Kokkos::RangePolicy<ExecSpace>(0, 2),
        KOKKOS_LAMBDA(int idx) { p3_counts(idx) = 0; });

    Kokkos::parallel_for(
        "gale3d.p3_compact_wet_strips_dev",
        Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_strips),
        KOKKOS_LAMBDA(int64_t sidx) {
            const int sx    = static_cast<int>(sidx % n_strips_x64);
            const int j_loc = static_cast<int>((sidx / n_strips_x64) % ny64);
            const int e     = static_cast<int>(sidx / (n_strips_x64 * ny64));
            const int i0    = sx * 32;
            const int i1    = Kokkos::min(nx, i0 + 32);
            const int64_t row = (static_cast<int64_t>(e) * ny64 + j_loc) * nx64;
            int cnt = 0;
            for (int i = i0; i < i1; ++i) {
                cnt += ((col_flags(row + i) & static_cast<uint8_t>(1u)) != 0u) ? 1 : 0;
            }
            if (cnt > 0) {
                const int slot = Kokkos::atomic_fetch_add(&p3_counts(0), 1);
                strip_queue(slot) = static_cast<int>(sidx);
                Kokkos::atomic_fetch_add(&p3_counts(1), cnt);
            }
        });

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    // GPU / GPU-layout: 100% zero-host-sync persistent warp-strip dispatch with P3-B SMEM!
    {
        const int max_teams = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(n_strips, 16384)));
        const size_t max_smem = static_cast<size_t>(Kokkos::TeamPolicy<ExecSpace>::scratch_size_max(0));
        const size_t bytes_per_thr = static_cast<size_t>(echo::microphysics::P3_SED_SMEM_FLOATS_PER_THREAD) * sizeof(Real);
        int p3_ts = 0;
        if (nz <= echo::microphysics::P3_SED_BUF) {
            if (32u * bytes_per_thr + 256u <= max_smem)      p3_ts = 32;
            else if (16u * bytes_per_thr + 256u <= max_smem) p3_ts = 16;
        }
        if (p3_ts > 0) {
            const size_t smem_bytes = static_cast<size_t>(p3_ts) * bytes_per_thr;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
            Kokkos::TeamPolicy<ExecSpace> p3_tpol(max_teams, p3_ts);
#else
            Kokkos::TeamPolicy<ExecSpace> p3_tpol(max_teams, Kokkos::AUTO);
#endif
            p3_tpol.set_scratch_size(0, Kokkos::PerTeam(smem_bytes + 256u));

            if (enable_2cat) {
                Kokkos::parallel_for(
                    "gale3d.p3_smem_persistent_2cat", p3_tpol,
                    KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                        const int n_ws = p3_counts(0);
                        if (team.league_rank() >= n_ws) return;
                        Real* smem_ptr = static_cast<Real*>(team.team_scratch(0).get_shmem(smem_bytes));
                        const int tid = team.team_rank();
                        const int tsz = team.team_size();
                        for (int strip = team.league_rank(); strip < n_ws; strip += team.league_size()) {
                            const int64_t sidx = static_cast<int64_t>(strip_queue(strip));
                            const int sx    = static_cast<int>(sidx % n_strips_x64);
                            const int j_loc = static_cast<int>((sidx / n_strips_x64) % ny64);
                            const int e     = static_cast<int>(sidx / (n_strips_x64 * ny64));
                            for (int lane = tid; lane < 32; lane += tsz) {
                                const int i_loc = sx * 32 + lane;
                                if (i_loc >= nx) break;
                                const int64_t cidx = (static_cast<int64_t>(e) * ny64 + j_loc) * nx64 + i_loc;
                                if ((col_flags(cidx) & static_cast<uint8_t>(1u)) == 0u) continue;
                                const int gj = ng + j_loc;
                                const int gi = ng + i_loc;
                                Gale3DP3Column col{
                                    e, j_loc, i_loc, gj, gi, accum_snow,
                                    thp, pip, w,
                                    qv, qc, nc, qr, nr, qi, qir, bir, ni,
                                    qi2, qir2, bir2, ni2,
                                    pr_rain, pr_ice, snow_swe, t_soil, q_soil, land_mask, soil_type,
                                    th_bar, pi_bar, dz_s, rdry
                                };
                                echo::microphysics::step_p3_column_smem<true>(
                                    col, smem_ptr, tid, tsz, nz, dt, enable_ice, nc0, n_sub);
                                if (ne == 1) {
                                    uint8_t pb = 0u;
                                    for (int k = 0; k < nz; ++k) {
                                        if ((pb & 2u) == 0u &&
                                            (static_cast<Real>(qc(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(qr(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(nc(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(nr(e, k, gj, gi)) > Real(0.0))) {
                                            pb |= 2u;
                                        }
                                        if ((pb & 4u) == 0u &&
                                            (static_cast<Real>(qi(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(ni(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(qir(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(bir(e, k, gj, gi)) > Real(0.0))) {
                                            pb |= 4u;
                                        }
                                        if ((pb & 8u) == 0u &&
                                            (static_cast<Real>(qi2(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(ni2(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(qir2(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(bir2(e, k, gj, gi)) > Real(0.0))) {
                                            pb |= 8u;
                                        }
                                        if (pb == 14u) break;
                                    }
                                    col_flags(cidx) = pb;
                                }
                            }
                        }
                    });
            } else {
                Kokkos::parallel_for(
                    "gale3d.p3_smem_persistent", p3_tpol,
                    KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                        const int n_ws = p3_counts(0);
                        if (team.league_rank() >= n_ws) return;
                        Real* smem_ptr = static_cast<Real*>(team.team_scratch(0).get_shmem(smem_bytes));
                        const int tid = team.team_rank();
                        const int tsz = team.team_size();
                        for (int strip = team.league_rank(); strip < n_ws; strip += team.league_size()) {
                            const int64_t sidx = static_cast<int64_t>(strip_queue(strip));
                            const int sx    = static_cast<int>(sidx % n_strips_x64);
                            const int j_loc = static_cast<int>((sidx / n_strips_x64) % ny64);
                            const int e     = static_cast<int>(sidx / (n_strips_x64 * ny64));
                            for (int lane = tid; lane < 32; lane += tsz) {
                                const int i_loc = sx * 32 + lane;
                                if (i_loc >= nx) break;
                                const int64_t cidx = (static_cast<int64_t>(e) * ny64 + j_loc) * nx64 + i_loc;
                                if ((col_flags(cidx) & static_cast<uint8_t>(1u)) == 0u) continue;
                                const int gj = ng + j_loc;
                                const int gi = ng + i_loc;
                                Gale3DP3Column col{
                                    e, j_loc, i_loc, gj, gi, accum_snow,
                                    thp, pip, w,
                                    qv, qc, nc, qr, nr, qi, qir, bir, ni,
                                    qi2, qir2, bir2, ni2,
                                    pr_rain, pr_ice, snow_swe, t_soil, q_soil, land_mask, soil_type,
                                    th_bar, pi_bar, dz_s, rdry
                                };
                                echo::microphysics::step_p3_column_smem<false>(
                                    col, smem_ptr, tid, tsz, nz, dt, enable_ice, nc0, n_sub);
                                if (ne == 1) {
                                    uint8_t pb = 0u;
                                    for (int k = 0; k < nz; ++k) {
                                        if ((pb & 2u) == 0u &&
                                            (static_cast<Real>(qc(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(qr(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(nc(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(nr(e, k, gj, gi)) > Real(0.0))) {
                                            pb |= 2u;
                                        }
                                        if (enable_ice && (pb & 4u) == 0u &&
                                            (static_cast<Real>(qi(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(ni(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(qir(e, k, gj, gi)) > Real(0.0) ||
                                             static_cast<Real>(bir(e, k, gj, gi)) > Real(0.0))) {
                                            pb |= 4u;
                                        }
                                        if (pb == (enable_ice ? 6u : 2u)) break;
                                    }
                                    col_flags(cidx) = pb;
                                }
                            }
                        }
                    });
            }
        } else {
            // Safe persistent RangePolicy fallback (nz > 64 or tiny SMEM device)
            const int64_t n_launch = static_cast<int64_t>(max_teams) * 32;
            const int stride_strips = max_teams;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
            Kokkos::RangePolicy<ExecSpace, int64_t, Kokkos::LaunchBounds<128, 4>> p3_fb_pol(0, n_launch);
#else
            Kokkos::RangePolicy<ExecSpace, int64_t> p3_fb_pol(0, n_launch);
#endif
            if (enable_2cat) {
                Kokkos::parallel_for(
                    "gale3d.p3_persistent_fb_2cat", p3_fb_pol,
                    KOKKOS_LAMBDA(int64_t t) {
                        const int n_ws = p3_counts(0);
                        const int strip0 = static_cast<int>(t >> 5);
                        if (strip0 >= n_ws) return;
                        const int lane = static_cast<int>(t & 31);
                        for (int strip = strip0; strip < n_ws; strip += stride_strips) {
                            const int64_t sidx = static_cast<int64_t>(strip_queue(strip));
                            const int sx    = static_cast<int>(sidx % n_strips_x64);
                            const int j_loc = static_cast<int>((sidx / n_strips_x64) % ny64);
                            const int e     = static_cast<int>(sidx / (n_strips_x64 * ny64));
                            const int i_loc = sx * 32 + lane;
                            if (i_loc >= nx) continue;
                            const int64_t cidx = (static_cast<int64_t>(e) * ny64 + j_loc) * nx64 + i_loc;
                            if ((col_flags(cidx) & static_cast<uint8_t>(1u)) == 0u) continue;
                            const int gj = ng + j_loc;
                            const int gi = ng + i_loc;
                            Gale3DP3Column col{
                                e, j_loc, i_loc, gj, gi, accum_snow,
                                thp, pip, w,
                                qv, qc, nc, qr, nr, qi, qir, bir, ni,
                                qi2, qir2, bir2, ni2,
                                pr_rain, pr_ice, snow_swe, t_soil, q_soil, land_mask, soil_type,
                                th_bar, pi_bar, dz_s, rdry
                            };
                            echo::microphysics::step_p3_column<true>(col, nz, dt, enable_ice, nc0, n_sub);
                            if (ne == 1) {
                                uint8_t pb = 0u;
                                for (int k = 0; k < nz; ++k) {
                                    if ((pb & 2u) == 0u &&
                                        (static_cast<Real>(qc(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(qr(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(nc(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(nr(e, k, gj, gi)) > Real(0.0))) pb |= 2u;
                                    if ((pb & 4u) == 0u &&
                                        (static_cast<Real>(qi(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(ni(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(qir(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(bir(e, k, gj, gi)) > Real(0.0))) pb |= 4u;
                                    if ((pb & 8u) == 0u &&
                                        (static_cast<Real>(qi2(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(ni2(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(qir2(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(bir2(e, k, gj, gi)) > Real(0.0))) pb |= 8u;
                                    if (pb == 14u) break;
                                }
                                col_flags(cidx) = pb;
                            }
                        }
                    });
            } else {
                Kokkos::parallel_for(
                    "gale3d.p3_persistent_fb", p3_fb_pol,
                    KOKKOS_LAMBDA(int64_t t) {
                        const int n_ws = p3_counts(0);
                        const int strip0 = static_cast<int>(t >> 5);
                        if (strip0 >= n_ws) return;
                        const int lane = static_cast<int>(t & 31);
                        for (int strip = strip0; strip < n_ws; strip += stride_strips) {
                            const int64_t sidx = static_cast<int64_t>(strip_queue(strip));
                            const int sx    = static_cast<int>(sidx % n_strips_x64);
                            const int j_loc = static_cast<int>((sidx / n_strips_x64) % ny64);
                            const int e     = static_cast<int>(sidx / (n_strips_x64 * ny64));
                            const int i_loc = sx * 32 + lane;
                            if (i_loc >= nx) continue;
                            const int64_t cidx = (static_cast<int64_t>(e) * ny64 + j_loc) * nx64 + i_loc;
                            if ((col_flags(cidx) & static_cast<uint8_t>(1u)) == 0u) continue;
                            const int gj = ng + j_loc;
                            const int gi = ng + i_loc;
                            Gale3DP3Column col{
                                e, j_loc, i_loc, gj, gi, accum_snow,
                                thp, pip, w,
                                qv, qc, nc, qr, nr, qi, qir, bir, ni,
                                qi2, qir2, bir2, ni2,
                                pr_rain, pr_ice, snow_swe, t_soil, q_soil, land_mask, soil_type,
                                th_bar, pi_bar, dz_s, rdry
                            };
                            echo::microphysics::step_p3_column<false>(col, nz, dt, enable_ice, nc0, n_sub);
                            if (ne == 1) {
                                uint8_t pb = 0u;
                                for (int k = 0; k < nz; ++k) {
                                    if ((pb & 2u) == 0u &&
                                        (static_cast<Real>(qc(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(qr(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(nc(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(nr(e, k, gj, gi)) > Real(0.0))) pb |= 2u;
                                    if (enable_ice && (pb & 4u) == 0u &&
                                        (static_cast<Real>(qi(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(ni(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(qir(e, k, gj, gi)) > Real(0.0) ||
                                         static_cast<Real>(bir(e, k, gj, gi)) > Real(0.0))) pb |= 4u;
                                    if (pb == (enable_ice ? 6u : 2u)) break;
                                }
                                col_flags(cidx) = pb;
                            }
                        }
                    });
            }
        }
        if (update_diag) {
            Kokkos::deep_copy(h_p3_counts_, d_p3_counts_);
            stats_.wet_p3_col_frac  = static_cast<double>(h_p3_counts_(1)) / static_cast<double>(std::max<int64_t>(1, n_cols));
            stats_.wet_p3_cell_frac = stats_.wet_p3_col_frac;
        }
    }
#else
    // Fast CPU OpenMP path: d_p3_counts_ is already in HostSpace (0 PCIe sync), stack buf in L1 cache!
    (void)update_diag;
    const int n_wet_strips = d_p3_counts_(0);
    const int n_wet_cols   = d_p3_counts_(1);
    stats_.wet_p3_col_frac  = static_cast<double>(n_wet_cols) / static_cast<double>(std::max<int64_t>(1, n_cols));
    stats_.wet_p3_cell_frac = stats_.wet_p3_col_frac;

    if (n_wet_strips > 0) {
        const int64_t n_launch = static_cast<int64_t>(n_wet_strips) * 32;
        Kokkos::RangePolicy<ExecSpace, int64_t> p3_policy(0, n_launch);
        if (enable_2cat) {
            Kokkos::parallel_for(
                "gale3d.p3_compacted_launch_2cat", p3_policy,
                KOKKOS_LAMBDA(int64_t t) {
                    const int strip = static_cast<int>(t >> 5);
                    const int lane  = static_cast<int>(t & 31);
                    const int64_t sidx = static_cast<int64_t>(strip_queue(strip));
                    const int sx    = static_cast<int>(sidx % n_strips_x64);
                    const int j_loc = static_cast<int>((sidx / n_strips_x64) % ny64);
                    const int e     = static_cast<int>(sidx / (n_strips_x64 * ny64));
                    const int i_loc = sx * 32 + lane;
                    if (i_loc >= nx) return;
                    const int64_t cidx = (static_cast<int64_t>(e) * ny64 + j_loc) * nx64 + i_loc;
                    if ((col_flags(cidx) & static_cast<uint8_t>(1u)) == 0u) return;

                    const int gj = ng + j_loc;
                    const int gi = ng + i_loc;
                    Gale3DP3Column col{
                        e, j_loc, i_loc, gj, gi, accum_snow,
                        thp, pip, w,
                        qv, qc, nc, qr, nr, qi, qir, bir, ni,
                        qi2, qir2, bir2, ni2,
                        pr_rain, pr_ice, snow_swe, t_soil, q_soil, land_mask, soil_type,
                        th_bar, pi_bar, dz_s, rdry
                    };
                    echo::microphysics::step_p3_column<true>(col, nz, dt, enable_ice, nc0, n_sub);

                    if (ne == 1) {
                        uint8_t pb = 0u;
                        for (int k = 0; k < nz; ++k) {
                            if ((pb & 2u) == 0u &&
                                (static_cast<Real>(qc(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(qr(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(nc(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(nr(e, k, gj, gi)) > Real(0.0))) {
                                pb |= 2u;
                            }
                            if ((pb & 4u) == 0u &&
                                (static_cast<Real>(qi(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(ni(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(qir(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(bir(e, k, gj, gi)) > Real(0.0))) {
                                pb |= 4u;
                            }
                            if ((pb & 8u) == 0u &&
                                (static_cast<Real>(qi2(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(ni2(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(qir2(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(bir2(e, k, gj, gi)) > Real(0.0))) {
                                pb |= 8u;
                            }
                            if (pb == 14u) break;
                        }
                        col_flags(cidx) = pb;
                    }
                });
        } else {
            Kokkos::parallel_for(
                "gale3d.p3_compacted_launch", p3_policy,
                KOKKOS_LAMBDA(int64_t t) {
                    const int strip = static_cast<int>(t >> 5);
                    const int lane  = static_cast<int>(t & 31);
                    const int64_t sidx = static_cast<int64_t>(strip_queue(strip));
                    const int sx    = static_cast<int>(sidx % n_strips_x64);
                    const int j_loc = static_cast<int>((sidx / n_strips_x64) % ny64);
                    const int e     = static_cast<int>(sidx / (n_strips_x64 * ny64));
                    const int i_loc = sx * 32 + lane;
                    if (i_loc >= nx) return;
                    const int64_t cidx = (static_cast<int64_t>(e) * ny64 + j_loc) * nx64 + i_loc;
                    if ((col_flags(cidx) & static_cast<uint8_t>(1u)) == 0u) return;

                    const int gj = ng + j_loc;
                    const int gi = ng + i_loc;
                    Gale3DP3Column col{
                        e, j_loc, i_loc, gj, gi, accum_snow,
                        thp, pip, w,
                        qv, qc, nc, qr, nr, qi, qir, bir, ni,
                        qi2, qir2, bir2, ni2,
                        pr_rain, pr_ice, snow_swe, t_soil, q_soil, land_mask, soil_type,
                        th_bar, pi_bar, dz_s, rdry
                    };
                    echo::microphysics::step_p3_column<false>(col, nz, dt, enable_ice, nc0, n_sub);

                    // DYN-4.2: Record exact post-P3 phase presence (bit1=liquid, bit2=ice1) while column is hot in L1!
                    if (ne == 1) {
                        uint8_t pb = 0u;
                        for (int k = 0; k < nz; ++k) {
                            if ((pb & 2u) == 0u &&
                                (static_cast<Real>(qc(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(qr(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(nc(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(nr(e, k, gj, gi)) > Real(0.0))) {
                                pb |= 2u;
                            }
                            if (enable_ice && (pb & 4u) == 0u &&
                                (static_cast<Real>(qi(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(ni(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(qir(e, k, gj, gi)) > Real(0.0) ||
                                 static_cast<Real>(bir(e, k, gj, gi)) > Real(0.0))) {
                                pb |= 4u;
                            }
                            if (pb == (enable_ice ? 6u : 2u)) break;
                        }
                        col_flags(cidx) = pb;
                    }
                });
        }
    }
#endif

    // DYN-4.2: Build 3-bit 16x16 liquid/ice1/ice2 qcond_tile_mask_ for next step's Step 2D / 3.3b / 6
    // (bit0 = liquid active, bit1 = ice1 active, bit2 = ice2 active; skips clear & single-phase tiles!)
    if (ne == 1) {
        auto qcm = qcond_tile_mask_;
        const uint8_t full_mask = enable_2cat ? static_cast<uint8_t>(14u) : static_cast<uint8_t>(6u);
        Kokkos::parallel_for(
            "gale3d.p3_build_qcond_mask",
            make_gale_policy_2d(nt_y_, nt_x_),
            KOKKOS_LAMBDA(int ty, int tx) {
                const int j0 = ty * TILE_N;
                const int i0 = tx * TILE_N;
                const int j1 = Kokkos::min(ny, j0 + TILE_N);
                const int i1 = Kokkos::min(nx, i0 + TILE_N);
                uint8_t acc = 0u;
                for (int j = j0; j < j1 && (acc & full_mask) != full_mask; ++j) {
                    const int64_t row = static_cast<int64_t>(j) * nx64;
                    for (int i = i0; i < i1; ++i) {
                        acc |= col_flags(row + i);
                        if ((acc & full_mask) == full_mask) break;
                    }
                }
                qcm(ty, tx) = (((acc & 2u) != 0u) ? 1ULL : 0ULL) |
                              (((acc & 4u) != 0u) ? 2ULL : 0ULL) |
                              (((acc & 8u) != 0u) ? 4ULL : 0ULL);
            });
        qcond_mask_valid_ = true;
    }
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
    // AUX-P8a: For n_ens == 1, thp_buf_/phi_adv_ are aliased as LayoutRight (nz, ny, nx) during physics
    // -> 100% 128-B coalesced reads/writes on ALL 8 views with ZERO SRAM transpose!
    if (ne == 1) {
        RightView3DUnmanaged<Real> th_pre1(thp_buf_.data(), nz, ny, nx);
        RightView3DUnmanaged<Real> qv_pre1(phi_adv_.data(), nz, ny, nx);
        Kokkos::parallel_for(
            "gale3d.diabatic_exner_coupling_1",
            make_policy_3d({0, 0, 0}, {nz, ny, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const int gj = ng + j;
                const int gi = ng + i;
                const Real thb     = th_bar(k, gj, gi);
                const Real th_old  = thb + th_pre1(k, j, i);
                const Real th_new  = thb + thp(0, k, gj, gi);
                const Real qv_old  = has_moist ? Kokkos::max(Real(0.0), qv_pre1(k, j, i)) : Real(0.0);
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
    dphi_diab_pending_ = true;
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
    const bool has_2cat  = has_moist && has_ice && mcfg_.enable_p3_2cat_ice && state.has_p3_2cat();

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
    auto qi2    = state.qi2;
    auto qir2   = state.qir2;
    auto bir2   = state.bir2;
    auto ni2    = state.ni2;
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

    // Launch ONLY on the 4 non-overlapping Davies rim strips (~44x fewer threads on 3200x2560, zero nested lambdas!)
    const int wx    = use_dx ? std::min(w_dav, nx) : 0;
    const int ex_lo = use_dx ? std::max(wx, nx - wx) : nx;
    const int wy    = use_dy ? std::min(w_dav, ny) : 0;
    const int ny_lo = use_dy ? std::max(wy, ny - wy) : ny;

    const char* strip_labels[4] = {
        "gale3d.davies_west", "gale3d.davies_east",
        "gale3d.davies_south", "gale3d.davies_north"
    };
    const int strip_j0[4] = {0,     0,     0,  ny_lo};
    const int strip_j1[4] = {ny,    ny,    wy, ny};
    const int strip_i0[4] = {0,     ex_lo, wx, wx};
    const int strip_i1[4] = {wx,    nx,    ex_lo, ex_lo};

    for (int st = 0; st < 4; ++st) {
        const int j_lo = strip_j0[st], j_hi = strip_j1[st];
        const int i_lo = strip_i0[st], i_hi = strip_i1[st];
        if (j_lo >= j_hi || i_lo >= i_hi) continue;
        Kokkos::parallel_for(
            strip_labels[st],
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
                const bool hard_rim = (fac >= 1.0);
                thp(e, k, gj, gi) = hard_rim ? thp_t : (thp(e, k, gj, gi) + f_r * (thp_t - thp(e, k, gj, gi)));
                pip(e, k, gj, gi) = hard_rim ? pip_t : (pip(e, k, gj, gi) + f_r * (pip_t - pip(e, k, gj, gi)));
                if (has_dphi_d) {
                    dphi_d(e, k, j, i) = hard_rim ? Real(0.0) : (dphi_d(e, k, j, i) * (Real(1.0) - f_r));
                }
                if (has_moist) {
                    qv(e, k, gj, gi) = hard_rim ? qv_t : (qv(e, k, gj, gi) + f_r * (qv_t - qv(e, k, gj, gi)));
                    // Gentle Davies-rim hydrometeor damping prevents open-boundary inflow trapping;
                    // direct zero overwrite on hard_rim avoids NaN * 0.0 == NaN.
                    if (hard_rim) {
                        qc(e, k, gj, gi) = StorageReal(0.0f);
                        nc(e, k, gj, gi) = StorageReal(0.0f);
                        qr(e, k, gj, gi) = StorageReal(0.0f);
                        nr(e, k, gj, gi) = StorageReal(0.0f);
                        if (has_ice) {
                            qi(e, k, gj, gi)  = StorageReal(0.0f);
                            qir(e, k, gj, gi) = StorageReal(0.0f);
                            bir(e, k, gj, gi) = StorageReal(0.0f);
                            ni(e, k, gj, gi)  = StorageReal(0.0f);
                            if (has_2cat) {
                                qi2(e, k, gj, gi)  = StorageReal(0.0f);
                                qir2(e, k, gj, gi) = StorageReal(0.0f);
                                bir2(e, k, gj, gi) = StorageReal(0.0f);
                                ni2(e, k, gj, gi)  = StorageReal(0.0f);
                            }
                        }
                    } else {
                        const Real keep_h = Real(1.0) - f_r;
                        qc(e, k, gj, gi)  = StorageReal(static_cast<Real>(qc(e, k, gj, gi)) * keep_h);
                        nc(e, k, gj, gi)  = StorageReal(static_cast<Real>(nc(e, k, gj, gi)) * keep_h);
                        qr(e, k, gj, gi)  = StorageReal(static_cast<Real>(qr(e, k, gj, gi)) * keep_h);
                        nr(e, k, gj, gi)  = StorageReal(static_cast<Real>(nr(e, k, gj, gi)) * keep_h);
                        if (has_ice) {
                            qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi(e, k, gj, gi)) * keep_h);
                            qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qir(e, k, gj, gi)) * keep_h);
                            bir(e, k, gj, gi) = StorageReal(static_cast<Real>(bir(e, k, gj, gi)) * keep_h);
                            ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni(e, k, gj, gi)) * keep_h);
                            if (has_2cat) {
                                qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi2(e, k, gj, gi)) * keep_h);
                                qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qir2(e, k, gj, gi)) * keep_h);
                                bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(bir2(e, k, gj, gi)) * keep_h);
                                ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni2(e, k, gj, gi)) * keep_h);
                            }
                        }
                    }
                }
                const double rho_t = compute_ideal_rho(
                    static_cast<double>(r_thb(k, gj, gi)) + static_cast<double>(thp_t),
                    static_cast<double>(r_pib(k, gj, gi)) + static_cast<double>(pip_t),
                    static_cast<double>(qv_t));
                rdry(e, k, j, i) = hard_rim ? rho_t : (rdry(e, k, j, i) + fac * (rho_t - rdry(e, k, j, i)));

                // Symmetric face relaxation: outer faces (i=0, i=nx; j=0, j=ny) clamped to 1.0,
                // while interior face i=nx-1 matches mirror face i=1 (and j=ny-1 matches j=1).
                const Real fu_w = (use_dx && i == nx - 1 && !on_y_rim && nx > 1)
                                      ? static_cast<Real>(Kokkos::min(1.0, dt_inv_tau * dav(j, nx - 2)))
                                      : f_r;
                const Real u_tw = u_tgt(k, gj, gi);
                u(e, k, gj, gi) = (fu_w >= Real(1.0)) ? u_tw : (u(e, k, gj, gi) + fu_w * (u_tw - u(e, k, gj, gi)));
                if (i == nx - 1) {
                    const Real fu_e = (use_dx || on_y_rim) ? Real(1.0) : f_r;
                    const Real u_te = u_tgt(k, gj, gi + 1);
                    u(e, k, gj, gi + 1) = (fu_e >= Real(1.0)) ? u_te : (u(e, k, gj, gi + 1) + fu_e * (u_te - u(e, k, gj, gi + 1)));
                }
                const Real fv_s = (use_dy && j == ny - 1 && !on_x_rim && ny > 1)
                                      ? static_cast<Real>(Kokkos::min(1.0, dt_inv_tau * dav(ny - 2, i)))
                                      : f_r;
                const Real v_ts = v_tgt(k, gj, gi);
                v(e, k, gj, gi) = (fv_s >= Real(1.0)) ? v_ts : (v(e, k, gj, gi) + fv_s * (v_ts - v(e, k, gj, gi)));
                if (j == ny - 1) {
                    const Real fv_n = (use_dy || on_x_rim) ? Real(1.0) : f_r;
                    const Real v_tn = v_tgt(k, gj + 1, gi);
                    v(e, k, gj + 1, gi) = (fv_n >= Real(1.0)) ? v_tn : (v(e, k, gj + 1, gi) + fv_n * (v_tn - v(e, k, gj + 1, gi)));
                }
                // Full Davies rim kinematic-slip w relaxation (DYN-1 / X-1):
                // relax w toward w_tgt + w_kin = w_tgt + m*(u_tgt*gx_w + v_tgt*gy_w) across the ENTIRE
                // sloped Davies buffer (dist_rim < w_dav), with outer 4-cell taper for steep boundary cliffs.
                // Prevents relaxing sloped dist_rim = 4..w_dav-1 toward w = 0 (which injected 78 m/s omega shocks!).
                int dist_rim = w_dav;
                if (use_dx) dist_rim = Kokkos::min(dist_rim, Kokkos::min(i, nx - 1 - i));
                if (use_dy) dist_rim = Kokkos::min(dist_rim, Kokkos::min(j, ny - 1 - j));

                if (k == 0) {
                    const Real gxw0 = g_gxw(0, gj, gi);
                    const Real gyw0 = has_y ? g_gyw(0, gj, gi) : Real(0.0);
                    const Real f_w0 = (dist_rim <= 3)
                                          ? Kokkos::max(f_r, Real(1.0) - Real(0.22) * static_cast<Real>(dist_rim))
                                          : f_r;
                    if (gxw0 != Real(0.0) || gyw0 != Real(0.0)) {
                        const Real mc = g_msf(gj, gi);
                        const Real u0 = Real(0.5) * (u_tgt(0, gj, gi) + u_tgt(0, gj, gi + 1));
                        const Real v0 = has_y ? Real(0.5) * (v_tgt(0, gj, gi) + v_tgt(0, gj + 1, gi)) : Real(0.0);
                        const Real w_kin0 = mc * (u0 * gxw0 + v0 * gyw0);
                        w(e, 0, gj, gi) = (f_w0 >= Real(1.0)) ? w_kin0 : (w(e, 0, gj, gi) + f_w0 * (w_kin0 - w(e, 0, gj, gi)));
                    } else if (f_w0 >= Real(1.0)) {
                        w(e, 0, gj, gi) = Real(0.0);
                    }
                } else {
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
                    const Real f_w = (dist_rim <= 3)
                                         ? Kokkos::max(f_r, Real(1.0) - Real(0.22) * static_cast<Real>(dist_rim))
                                         : f_r;
                    w(e, k, gj, gi) = (f_w >= Real(1.0)) ? w_ref : (w(e, k, gj, gi) + f_w * (w_ref - w(e, k, gj, gi)));
                }
            });
    }
}

void Gale3DDycore::ensure_dct2_tables(int req_nmx, int req_nmy, int req_nfields) {
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    if (nx <= 0 || ny <= 0 || nz <= 0 || req_nmx <= 0 || req_nmy <= 0 || req_nfields <= 0) return;

    const int cap_mx = std::min(nx, std::max(dct_cap_mx_, req_nmx));
    const int cap_my = std::min(ny, std::max(dct_cap_my_, req_nmy));
    const int cap_nf = std::max(dct_cap_fields_, req_nfields);
    if (cap_mx == dct_cap_mx_ && cap_my == dct_cap_my_ && cap_nf == dct_cap_fields_ &&
        d_nudge_cx_.size() > 0 && d_nudge_cy_.size() > 0) {
        return;
    }

    if (cap_mx != dct_cap_mx_ || d_nudge_cx_.size() == 0) {
        d_nudge_cx_ = View2D<double>("gale3d.nudge_cx", cap_mx, nx);
        auto h_cx = Kokkos::create_mirror_view(d_nudge_cx_);
        for (int mx = 0; mx < cap_mx; ++mx) {
            const double norm = (mx == 0) ? std::sqrt(1.0 / nx) : std::sqrt(2.0 / nx);
            for (int i = 0; i < nx; ++i) {
                h_cx(mx, i) = norm * std::cos(phys::pi_num * mx * (static_cast<double>(i) + 0.5) / nx);
            }
        }
        Kokkos::deep_copy(d_nudge_cx_, h_cx);
    }
    if (cap_my != dct_cap_my_ || d_nudge_cy_.size() == 0) {
        d_nudge_cy_ = View2D<double>("gale3d.nudge_cy", cap_my, ny);
        auto h_cy = Kokkos::create_mirror_view(d_nudge_cy_);
        for (int my = 0; my < cap_my; ++my) {
            const double norm = (my == 0) ? std::sqrt(1.0 / ny) : std::sqrt(2.0 / ny);
            for (int j = 0; j < ny; ++j) {
                h_cy(my, j) = norm * std::cos(phys::pi_num * my * (static_cast<double>(j) + 0.5) / ny);
            }
        }
        Kokkos::deep_copy(d_nudge_cy_, h_cy);
    }
    if (cap_my != dct_cap_my_ || d_nudge_tmp_y_.size() == 0) {
        d_nudge_tmp_y_ = View3D<double>("gale3d.nudge_tmp_y", nz, cap_my, nx);
    }
    if (cap_mx != dct_cap_mx_ || cap_my != dct_cap_my_ || d_nudge_coeff_.size() == 0) {
        d_nudge_coeff_ = View3D<double>("gale3d.nudge_coeff", nz, cap_my, cap_mx);
    }
    if (cap_my != dct_cap_my_ || cap_nf != dct_cap_fields_ || d_nudge_row_x_.size() == 0) {
        d_nudge_row_x_ = View4D<float>("gale3d.nudge_row_x", cap_nf, nz, cap_my, nx);
    }
    dct_cap_mx_     = cap_mx;
    dct_cap_my_     = cap_my;
    dct_cap_fields_ = cap_nf;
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

    const int k_start = nudge_k_start_;
    if (k_start >= nz) return;

    const double inv_2lx = 1.0 / (2.0 * static_cast<double>(nx) * grid_.cfg.dx);
    const double inv_2ly = 1.0 / (2.0 * static_cast<double>(ny) * grid_.cfg.dy);
    const double k_lo    = 1.0 / mcfg_.spectral_nudge_wavelength_m;
    const double k_hi    = 0.5 * k_lo; // Smooth raised-cosine rolloff over [L_c, 2*L_c] (zero Gibbs ringing!)

    const double inv_tau = dt / mcfg_.spectral_nudge_tau;
    const float  inv_tau_f = static_cast<float>(inv_tau);
    const float  half_pi_f = 0.5f * static_cast<float>(phys::pi_num);
    // Exact cell-width-weighted strided DCT-II projection for low synoptic modes (>= 2000 km):
    // bit-identical (sx=sy=1) for nx,ny <= 256, and ~120x fewer HBM reads on 3200x2560x60 (<0.5 ms)!
    const int sx  = std::max(1, nx / 256);
    const int sy  = std::max(1, ny / 256);
    const int nsx = (nx + sx - 1) / sx;
    const int nsy = (ny + sy - 1) / sy;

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
            // Pass 1: Project diff along Y onto nmy DCT-II modes (k >= k_start only!)
            Kokkos::parallel_for(
                "gale3d.nudge_dct_y",
                make_policy_3d({k_start, 0, 0}, {nz, nmy, nsx}),
                KOKKOS_LAMBDA(int k, int my, int is) {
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

            // Pass 2 & 3: Project along X with smooth raised-cosine rolloff & reconstruct X rows
            dct2_project_x_and_reconstruct(
                field, k_start, nz, nx, nmx, nmy, sx, nsx,
                inv_2lx, inv_2ly, k_lo, k_hi, Cx, tmp_y, coeff, row_x);
        }

        // AUX-P8c: Fused Pass 4 for (thp, u, v) starting at k_start (> 1400 m) with FP32 sinf!
        // Shares g_zs, g_htopo, and Cy loads across all 3 fields -> 3x fewer launches & HBM3 reads!
        Kokkos::parallel_for(
            "gale3d.nudge_apply_fused",
            make_policy_3d({k_start, 0, 0}, {nz, ny + 1, nx + 1}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const bool in_j = (j < ny);
                const bool in_i = (i < nx);
                if (!in_j && !in_i) return;

                if (in_j && in_i) {
                    const int gj = ng + j, gi = ng + i;
                    const float z_agl_c = static_cast<float>(g_zs(k, gj, gi) - g_htopo(gj, gi));
                    if (z_agl_c > 1500.0f) {
                        const float f   = Kokkos::min(1.0f, (z_agl_c - 1500.0f) * (1.0f / 2000.0f));
                        const float s   = Kokkos::sin(half_pi_f * f);
                        const float fac = Kokkos::min(0.5f, inv_tau_f * (s * s));
                        float d_th = 0.0f;
                        for (int my = 0; my < nmy; ++my) {
                            d_th += static_cast<float>(Cy(my, j)) * row_x(0, k, my, i);
                        }
                        v_thp(e, k, gj, gi) += static_cast<Real>(fac * d_th);
                    }
                }
                if (in_j) {
                    const int gj  = ng + j;
                    const int gil = ng + ((i > 0) ? (i - 1) : 0);
                    const int gir = ng + ((i < nx) ? i : (nx - 1));
                    const float z_agl_u = 0.5f * (static_cast<float>(g_zs(k, gj, gil) - g_htopo(gj, gil)) +
                                                  static_cast<float>(g_zs(k, gj, gir) - g_htopo(gj, gir)));
                    if (z_agl_u > 1500.0f) {
                        const float f   = Kokkos::min(1.0f, (z_agl_u - 1500.0f) * (1.0f / 2000.0f));
                        const float s   = Kokkos::sin(half_pi_f * f);
                        const float fac = Kokkos::min(0.5f, inv_tau_f * (s * s));
                        float d_u = 0.0f;
                        const int il = (i > 0) ? (i - 1) : 0;
                        const int ir = (i < nx) ? i : (nx - 1);
                        for (int my = 0; my < nmy; ++my) {
                            d_u += static_cast<float>(Cy(my, j)) *
                                   0.5f * (row_x(1, k, my, il) + row_x(1, k, my, ir));
                        }
                        v_u(e, k, gj, ng + i) += static_cast<Real>(fac * d_u);
                    }
                }
                if (in_i) {
                    const int gi  = ng + i;
                    const int gjs = ng + ((j > 0) ? (j - 1) : 0);
                    const int gjn = ng + ((j < ny) ? j : (ny - 1));
                    const float z_agl_v = 0.5f * (static_cast<float>(g_zs(k, gjs, gi) - g_htopo(gjs, gi)) +
                                                  static_cast<float>(g_zs(k, gjn, gi) - g_htopo(gjn, gi)));
                    if (z_agl_v > 1500.0f) {
                        const float f   = Kokkos::min(1.0f, (z_agl_v - 1500.0f) * (1.0f / 2000.0f));
                        const float s   = Kokkos::sin(half_pi_f * f);
                        const float fac = Kokkos::min(0.5f, inv_tau_f * (s * s));
                        float d_v = 0.0f;
                        const int js = (j > 0) ? (j - 1) : 0;
                        const int jn = (j < ny) ? j : (ny - 1);
                        for (int my = 0; my < nmy; ++my) {
                            d_v += 0.5f * static_cast<float>(Cy(my, js) + Cy(my, jn)) * row_x(2, k, my, i);
                        }
                        v_v(e, k, ng + j, gi) += static_cast<Real>(fac * d_v);
                    }
                }
            });
    }
}

void Gale3DDycore::apply_large_scale_blend(State& state, const State& parent,
                                           double alpha_blend,
                                           double lambda_lo_m,
                                           double lambda_hi_m) {
    const double alpha = std::max(0.0, std::min(1.0, alpha_blend));
    const int ne = grid_.cfg.n_ens;
    const int nz = grid_.cfg.nz;
    const int ny = grid_.cfg.ny;
    const int nx = grid_.cfg.nx;
    const int ng = grid_.cfg.ng;
    if (alpha <= 0.0 || ne <= 0 || nx <= 0 || ny <= 0 || nz <= 0 || parent.n_ens <= 0 ||
        parent.nz != nz || parent.ny_tot != state.ny_tot || parent.nx_tot != state.nx_tot) {
        return;
    }

    const int k_start = std::max(0, nudge_k_start_ - 1);
    if (k_start >= nz) return;

    const double Lx     = static_cast<double>(nx) * grid_.cfg.dx;
    const double Ly     = static_cast<double>(ny) * grid_.cfg.dy;
    const double lam_lo = std::max(2.0 * std::max(grid_.cfg.dx, grid_.cfg.dy), lambda_lo_m);
    const double lam_hi = std::max(lam_lo * 1.0001, lambda_hi_m);
    const double k_lo   = 1.0 / lam_lo;
    const double k_hi   = 1.0 / lam_hi;
    const double inv_2lx = 1.0 / (2.0 * Lx);
    const double inv_2ly = 1.0 / (2.0 * Ly);

    const int nmx = std::min(nx, std::min(64, std::max(0, static_cast<int>(std::floor(2.0 * Lx / lam_lo))) + 1));
    const int nmy = std::min(ny, std::min(64, std::max(0, static_cast<int>(std::floor(2.0 * Ly / lam_lo))) + 1));
    const bool has_moist = mcfg_.enable_microphysics;
    const int nfields = has_moist ? 4 : 3;
    ensure_dct2_tables(nmx, nmy, nfields);

    // Strided DCT-II projection (>= 8 samples per highest mode half-wavelength -> zero aliasing, < 0.7 ms on H100)
    const int sx  = std::max(1, std::min(nx / 256, nx / std::max(1, 8 * nmx)));
    const int sy  = std::max(1, std::min(ny / 256, ny / std::max(1, 8 * nmy)));
    const int nsx = (nx + sx - 1) / sx;
    const int nsy = (ny + sy - 1) / sy;

    const double inv_ne    = 1.0 / static_cast<double>(ne);
    const float  alpha_f   = static_cast<float>(alpha);
    const float  half_pi_f = 0.5f * static_cast<float>(phys::pi_num);
    const Real   p0_r      = static_cast<Real>(phys::p0);
    const Real   cp_rd_r   = static_cast<Real>(phys::cp / phys::Rd);
    const bool   per_x     = (grid_.cfg.bc_x == BoundaryType::Periodic);
    const bool   per_y     = (grid_.cfg.bc_y == BoundaryType::Periodic);

    auto g_zs    = grid_.z_s;
    auto g_htopo = grid_.h_topo;
    auto r_thb   = ref_.theta_bar;
    auto r_pib   = ref_.pi_bar;
    auto Cx      = d_nudge_cx_;
    auto Cy      = d_nudge_cy_;
    auto tmp_y   = d_nudge_tmp_y_;
    auto coeff   = d_nudge_coeff_;
    auto row_x   = d_nudge_row_x_;

    auto v_u     = state.u;
    auto v_v     = state.v;
    auto v_thp   = state.theta_p;
    auto v_pip   = state.pi_p;
    auto v_qv    = state.qv;
    auto p_u     = parent.u;
    auto p_v     = parent.v;
    auto p_thp   = parent.theta_p;
    auto p_qv    = parent.qv;

    // Project mean-only large-scale difference (parent - mean(fcst)) for {theta_p, u, v, [qv]}
    for (int field = 0; field < nfields; ++field) {
        Kokkos::parallel_for(
            "gale3d.blend_dct_y",
            make_policy_3d({k_start, 0, 0}, {nz, nmy, nsx}),
            KOKKOS_LAMBDA(int k, int my, int is) {
                const int i  = Kokkos::min(nx - 1, is * sx + sx / 2);
                const int gi = ng + i;
                double acc = 0.0;
                for (int js = 0; js < nsy; ++js) {
                    const int j   = Kokkos::min(ny - 1, js * sy + sy / 2);
                    const int gj  = ng + j;
                    const double w_j = static_cast<double>(Kokkos::min(ny, (js + 1) * sy) - js * sy);
                    double fc_mean = 0.0;
                    double par_val = 0.0;
                    if (field == 0) {
                        for (int e = 0; e < ne; ++e) fc_mean += static_cast<double>(v_thp(e, k, gj, gi));
                        par_val = static_cast<double>(p_thp(0, k, gj, gi));
                    } else if (field == 1) {
                        for (int e = 0; e < ne; ++e) {
                            fc_mean += 0.5 * (static_cast<double>(v_u(e, k, gj, gi)) +
                                              static_cast<double>(v_u(e, k, gj, gi + 1)));
                        }
                        par_val = 0.5 * (static_cast<double>(p_u(0, k, gj, gi)) +
                                         static_cast<double>(p_u(0, k, gj, gi + 1)));
                    } else if (field == 2) {
                        for (int e = 0; e < ne; ++e) {
                            fc_mean += 0.5 * (static_cast<double>(v_v(e, k, gj, gi)) +
                                              static_cast<double>(v_v(e, k, gj + 1, gi)));
                        }
                        par_val = 0.5 * (static_cast<double>(p_v(0, k, gj, gi)) +
                                         static_cast<double>(p_v(0, k, gj + 1, gi)));
                    } else {
                        for (int e = 0; e < ne; ++e) fc_mean += Kokkos::max(0.0, static_cast<double>(v_qv(e, k, gj, gi)));
                        par_val = Kokkos::max(0.0, static_cast<double>(p_qv(0, k, gj, gi)));
                    }
                    acc += (w_j * Cy(my, j)) * (par_val - fc_mean * inv_ne);
                }
                tmp_y(k, my, is) = acc;
            });

        dct2_project_x_and_reconstruct(
            field, k_start, nz, nx, nmx, nmy, sx, nsx,
            inv_2lx, inv_2ly, k_lo, k_hi, Cx, tmp_y, coeff, row_x);
    }

    // Apply identical mean-preserving large-scale increment to all ensemble members e = 0..ne-1
    // with vertical PBL protection W_z = 0 (z_agl <= 1.5 km) -> sin^2 -> 1.0 (z_agl >= 3.0 km)
    Kokkos::parallel_for(
        "gale3d.blend_apply_fused",
        make_policy_3d({k_start, 0, 0}, {nz, ny + 1, nx + 1}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            const bool in_j = (j < ny);
            const bool in_i = (i < nx);
            if (!in_j && !in_i) return;

            if (in_j && in_i) {
                const int gj = ng + j, gi = ng + i;
                const float z_agl_c = static_cast<float>(g_zs(k, gj, gi) - g_htopo(gj, gi));
                if (z_agl_c > 1500.0f) {
                    const float f   = Kokkos::min(1.0f, (z_agl_c - 1500.0f) * (1.0f / 1500.0f));
                    const float s   = Kokkos::sin(half_pi_f * f);
                    const float fac = alpha_f * (s * s);
                    float d_th = 0.0f;
                    float d_qv = 0.0f;
                    for (int my = 0; my < nmy; ++my) {
                        const float cy_mj = static_cast<float>(Cy(my, j));
                        d_th += cy_mj * row_x(0, k, my, i);
                        if (has_moist) d_qv += cy_mj * row_x(3, k, my, i);
                    }
                    const Real dth_r = static_cast<Real>(fac * d_th);
                    const Real dqv_r = static_cast<Real>(fac * d_qv);
                    for (int e = 0; e < ne; ++e) {
                        v_thp(e, k, gj, gi) += dth_r;
                        if (has_moist) {
                            const Real th_new = r_thb(k, gj, gi) + v_thp(e, k, gj, gi);
                            const Real pi_tot = Kokkos::max(Real(0.05), r_pib(k, gj, gi) + v_pip(e, k, gj, gi));
                            const Real T_new  = th_new * pi_tot;
                            const Real p_new  = p0_r * Kokkos::pow(pi_tot, cp_rd_r);
                            const Real qsat   = echo::microphysics::qsat_from_es(
                                echo::microphysics::esat_liquid(T_new), p_new);
                            const Real qv_old = Kokkos::max(Real(0.0), v_qv(e, k, gj, gi));
                            Real qv_new = Kokkos::max(Real(0.0), qv_old + dqv_r);
                            if (dqv_r > Real(0.0) && qv_new > qsat) qv_new = Kokkos::max(qv_old, qsat);
                            v_qv(e, k, gj, gi) = qv_new;
                        }
                    }
                }
            }
            if (in_j) {
                const int gj = ng + j;
                const int il = (i > 0) ? (i - 1) : (per_x ? (nx - 1) : 0);
                const int ir = (i < nx) ? i : (per_x ? 0 : (nx - 1));
                const int gil = ng + il, gir = ng + ir;
                const float z_agl_u = 0.5f * (static_cast<float>(g_zs(k, gj, gil) - g_htopo(gj, gil)) +
                                              static_cast<float>(g_zs(k, gj, gir) - g_htopo(gj, gir)));
                if (z_agl_u > 1500.0f) {
                    const float f   = Kokkos::min(1.0f, (z_agl_u - 1500.0f) * (1.0f / 1500.0f));
                    const float s   = Kokkos::sin(half_pi_f * f);
                    const float fac = alpha_f * (s * s);
                    float d_u = 0.0f;
                    for (int my = 0; my < nmy; ++my) {
                        d_u += static_cast<float>(Cy(my, j)) * 0.5f * (row_x(1, k, my, il) + row_x(1, k, my, ir));
                    }
                    const Real du_r = static_cast<Real>(fac * d_u);
                    for (int e = 0; e < ne; ++e) v_u(e, k, gj, ng + i) += du_r;
                }
            }
            if (in_i) {
                const int gi = ng + i;
                const int js = (j > 0) ? (j - 1) : (per_y ? (ny - 1) : 0);
                const int jn = (j < ny) ? j : (per_y ? 0 : (ny - 1));
                const int gjs = ng + js, gjn = ng + jn;
                const float z_agl_v = 0.5f * (static_cast<float>(g_zs(k, gjs, gi) - g_htopo(gjs, gi)) +
                                              static_cast<float>(g_zs(k, gjn, gi) - g_htopo(gjn, gi)));
                if (z_agl_v > 1500.0f) {
                    const float f   = Kokkos::min(1.0f, (z_agl_v - 1500.0f) * (1.0f / 1500.0f));
                    const float s   = Kokkos::sin(half_pi_f * f);
                    const float fac = alpha_f * (s * s);
                    float d_v = 0.0f;
                    for (int my = 0; my < nmy; ++my) {
                        d_v += 0.5f * static_cast<float>(Cy(my, js) + Cy(my, jn)) * row_x(2, k, my, i);
                    }
                    const Real dv_r = static_cast<Real>(fac * d_v);
                    for (int e = 0; e < ne; ++e) v_v(e, k, ng + j, gi) += dv_r;
                }
            }
        });

    // Mandatory TRAP-DA-2: re-enforce exact discrete vertical hydrostatic pi_p anchored at k=0
    // (preserving surface pressure while eliminating Step-1 Lamb waves) & resync conservative rho_dry_!
    hydrostatic_terrain_rebalance(grid_, ref_, state, has_moist, /*anchor_surface=*/true);
    sync_rho_dry_after_iau(state);
    reset_ab2_history();
    bc::fill_dynamics_halos(state, grid_.cfg);
    if (has_moist) bc::fill_scalar_halos(state.qv, grid_.cfg);
}

void Gale3DDycore::step(State& state, double dt_override) {
    step_impl(state, dt_override, false);
}

void Gale3DDycore::step_impl(State& state, double dt_override, bool force_diag) {
    auto& prof = gale_profiler();
    const bool prof_on = prof.enabled;
    if (prof_on) Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    auto t_lap = t0;

    const double dt = (dt_override > 0.0) ? dt_override : mcfg_.dt;
    rebuild_for_dt(dt);

    if (mcfg_.enable_microphysics && mcfg_.enable_p3_ice && mcfg_.enable_p3_2cat_ice && !state.has_p3_2cat()) {
        state.enable_p3_2cat_storage();
    }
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

    const bool need_diag = force_diag || (diag_interval_ <= 1) || (step_counter_ == 0) ||
                           (((step_counter_ + 1) % diag_interval_) == 0);
    const bool need_sfc_diag = need_diag || (sfc_diag_interval_ <= 1) ||
                               (((step_counter_ + 1) % sfc_diag_interval_) == 0);

    // 1. Advance semi-implicit 3D non-hydrostatic dynamics + conservative FFSL per ensemble member
    const bool chk_nan = check_nan_enabled();
    const int chk_step = step_counter_ + 1;
    const int chk_ne = grid_.cfg.n_ens;
    const int chk_nz = grid_.cfg.nz, chk_ny = grid_.cfg.ny, chk_nx = grid_.cfg.nx, chk_ng = grid_.cfg.ng;
    const bool chk_2cat = mcfg_.enable_microphysics && mcfg_.enable_p3_ice &&
                          mcfg_.enable_p3_2cat_ice && state.has_p3_2cat();
    auto chk_state_nan = [&](const char* phase) {
        if (!chk_nan) return;
        for (int e = 0; e < chk_ne; ++e) {
            report_first_nan_4d(phase, "u", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx + 1, chk_ng, state.u);
            report_first_nan_4d(phase, "v", chk_step, e, chk_ne, chk_nz, chk_ny + 1, chk_nx, chk_ng, state.v);
            report_first_nan_4d(phase, "w", chk_step, e, chk_ne, chk_nz + 1, chk_ny, chk_nx, chk_ng, state.w);
            report_first_nan_4d(phase, "thp", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.theta_p);
            report_first_nan_4d(phase, "pip", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.pi_p);
            report_first_nan_4d(phase, "rdry", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, 0, rho_dry_);
            if (mcfg_.enable_pbl_tke) {
                report_first_nan_4d(phase, "tke", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.tke);
            }
            if (mcfg_.enable_microphysics) {
                report_first_nan_4d(phase, "qv", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qv);
                report_first_nan_4d(phase, "qc", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qc);
                report_first_nan_4d(phase, "nc", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.nc);
                report_first_nan_4d(phase, "qr", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qr);
                report_first_nan_4d(phase, "nr", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.nr);
                if (mcfg_.enable_p3_ice) {
                    report_first_nan_4d(phase, "qi",  chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qi);
                    report_first_nan_4d(phase, "qir", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qir);
                    report_first_nan_4d(phase, "bir", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.bir);
                    report_first_nan_4d(phase, "ni",  chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.ni);
                    if (chk_2cat) {
                        report_first_nan_4d(phase, "qi2",  chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qi2);
                        report_first_nan_4d(phase, "qir2", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qir2);
                        report_first_nan_4d(phase, "bir2", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.bir2);
                        report_first_nan_4d(phase, "ni2",  chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.ni2);
                    }
                }
            }
        }
    };
    // B1-TRAP-2: Compute variable-step AB2 weight ONCE before ensemble loop
    const bool ab2_ready = ab2_enabled_ && ab2_history_valid_ &&
                           (ab2_prev_state_ptr_ == static_cast<const void*>(&state)) &&
                           (std::abs(state.sim_time_s - ab2_prev_sim_time_s_) < 1.0e-6) &&
                           (ab2_prev_dt_ > 0.0) &&
                           (dt <= 2.0 * ab2_prev_dt_) && (dt >= 0.5 * ab2_prev_dt_);
    const double ab2_beta = std::clamp(1.0 - gcfg_.alpha_si, 0.0, 0.5);
    const double ab2_gamma = ab2_ready ? (ab2_beta * dt / ab2_prev_dt_) : 0.0;

    for (int e = 0; e < grid_.cfg.n_ens; ++e) {
        step_member_dynamics(state, e, dt, need_diag, ab2_gamma);
    }
    dphi_diab_pending_ = false;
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
            // AUX-P8a: Alias dead thp_buf_/phi_adv_ as LayoutRight (nz, ny, nx) -> 0 SRAM transpose, 100% coalesced!
            const int ny = grid_.cfg.ny;
            const int nx = grid_.cfg.nx;
            const int nz = grid_.cfg.nz;
            const int ng = grid_.cfg.ng;
            const bool has_moist = mcfg_.enable_microphysics;
            auto s_thp = state.theta_p;
            auto s_qv  = state.qv;
            RightView3DUnmanaged<Real> th_pre1(thp_buf_.data(), nz, ny, nx);
            RightView3DUnmanaged<Real> qv_pre1(phi_adv_.data(), nz, ny, nx);
            Kokkos::parallel_for(
                "gale3d.save_pre_phys_1",
                make_policy_3d({0, 0, 0}, {nz, ny, nx}),
                KOKKOS_LAMBDA(int k, int j, int i) {
                    const int gj = ng + j, gi = ng + i;
                    th_pre1(k, j, i) = s_thp(0, k, gj, gi);
                    if (has_moist) qv_pre1(k, j, i) = s_qv(0, k, gj, gi);
                });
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
    //    radiative heating tendency fused inside PBL (PBL-1) or standalone if PBL is off):
    const bool allow_cpu_tucker_audit =
        (static_cast<int64_t>(grid_.cfg.nx) * static_cast<int64_t>(grid_.cfg.ny) <= 4096);
    const double eff_rad_dt = mcfg_.enable_radiation ? effective_rad_dt(state.sim_time_s) : mcfg_.rad_dt;
    const bool rad_due = mcfg_.enable_radiation &&
                         (!rad_initialized_ || (state.sim_time_s - last_rad_time_s_ >= eff_rad_dt - 1.0e-9));
    if (allow_cpu_tucker_audit && (rad_due || (step_counter_ % tucker_audit_interval_ == 0))) {
        run_tucker_qdeim_audit(state, 0);
    }
    if (mcfg_.enable_radiation) {
        step_qdeim_radiation(state, 0.0);
        if (chk_nan) {
            for (int e = 0; e < chk_ne; ++e) {
                report_first_nan_4d("Radiation", "rad_dth_dt", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.rad_dth_dt);
                report_first_nan_2d("Radiation", "sw_net", chk_step, e, chk_ne, chk_ny, chk_nx, chk_ng, state.sfc.sw_net);
                report_first_nan_2d("Radiation", "lw_down", chk_step, e, chk_ne, chk_ny, chk_nx, chk_ng, state.sfc.lw_down);
            }
        }
    }
    prof.ms_rad += prof_lap_ms(prof_on, t_lap);

    //    (b) 100% full-2 km MOST surface fluxes & 4-layer soil / lake / snowpack
    if (mcfg_.enable_surface) {
        echo::surface::step_surface(grid_, ref_, mcfg_, state, dt);
        if (chk_nan) {
            for (int e = 0; e < chk_ne; ++e) {
                report_first_nan_2d("Surface", "t_skin", chk_step, e, chk_ne, chk_ny, chk_nx, chk_ng, state.sfc.t_skin);
                report_first_nan_2d("Surface", "hfx", chk_step, e, chk_ne, chk_ny, chk_nx, chk_ng, state.sfc.hfx);
                report_first_nan_2d("Surface", "lhfx", chk_step, e, chk_ne, chk_ny, chk_nx, chk_ng, state.sfc.lhfx);
                report_first_nan_4d("Surface", "t_soil", chk_step, e, chk_ne, SurfaceState::N_SOIL, chk_ny, chk_nx, chk_ng, state.sfc.t_soil);
            }
        }
    }
    prof.ms_surface += prof_lap_ms(prof_on, t_lap);

    //    (c+d) MYNN/EDMF scale-aware 1.5-order TKE PBL (+ PBL-1 fused radiative heating tendency!)
    if (mcfg_.enable_pbl_tke) {
        echo::turbulence::step_pbl_tke(grid_, ref_, mcfg_, state, dt, mcfg_.enable_radiation);
        prof.ms_pbl += prof_lap_ms(prof_on, t_lap);
    } else if (mcfg_.enable_radiation) {
        echo::radiation::apply_radiation_tendency(grid_, mcfg_, state, dt);
        prof.ms_rad += prof_lap_ms(prof_on, t_lap);
    }
    if (chk_nan) {
        for (int e = 0; e < chk_ne; ++e) {
            report_first_nan_4d("PBL_TKE", "u", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx + 1, chk_ng, state.u);
            report_first_nan_4d("PBL_TKE", "v", chk_step, e, chk_ne, chk_nz, chk_ny + 1, chk_nx, chk_ng, state.v);
            report_first_nan_4d("PBL_TKE", "thp", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.theta_p);
            if (mcfg_.enable_microphysics) {
                report_first_nan_4d("PBL_TKE", "qv", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qv);
            }
            if (mcfg_.enable_pbl_tke) {
                report_first_nan_4d("PBL_TKE", "tke", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.tke);
                report_first_nan_4d("PBL_TKE", "km", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.km);
            }
        }
    }

    //    (e) Persistent-thread 32-col warp-coherent strip-compacted 2M P3 microphysics (P3-B SMEM + P3-C zero-sync)
    if (mcfg_.enable_microphysics) {
        step_wet_compacted_p3(state, dt, need_diag);
        if (chk_nan) {
            for (int e = 0; e < chk_ne; ++e) {
                report_first_nan_4d("P3", "thp", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.theta_p);
                report_first_nan_4d("P3", "qv",  chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qv);
                report_first_nan_4d("P3", "qc",  chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qc);
                report_first_nan_4d("P3", "nc",  chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.nc);
                report_first_nan_4d("P3", "qr",  chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qr);
                report_first_nan_4d("P3", "nr",  chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.nr);
                if (mcfg_.enable_p3_ice) {
                    report_first_nan_4d("P3", "qi",  chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qi);
                    report_first_nan_4d("P3", "qir", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qir);
                    report_first_nan_4d("P3", "bir", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.bir);
                    report_first_nan_4d("P3", "ni",  chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.ni);
                    if (chk_2cat) {
                        report_first_nan_4d("P3", "qi2",  chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qi2);
                        report_first_nan_4d("P3", "qir2", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.qir2);
                        report_first_nan_4d("P3", "bir2", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.bir2);
                        report_first_nan_4d("P3", "ni2",  chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.ni2);
                    }
                }
            }
        }
    }
    prof.ms_p3 += prof_lap_ms(prof_on, t_lap);

    //    (f) Ensemble Stochastic Physics (SPPT tendency perturbations + SKEB kinetic energy backscatter)
    if (use_sppt) {
        stoch_->apply_sppt(grid_, mcfg_, state, thp_pre_, qv_pre_);
    }
    if (use_skeb) {
        stoch_->apply_skeb(grid_, mcfg_, state, dt);
    }
    if (chk_nan && (use_sppt || use_skeb)) {
        chk_state_nan("Stochastic");
    }

    //    (g) Diabatic Exner pressure expansion: d(pi') = (Rd/cv) * ((pi_bar + pi') / theta_v) * d(theta_v)
    if (has_diabatic) {
        apply_diabatic_exner_coupling(state);
    }
    prof.ms_diab_stoch += prof_lap_ms(prof_on, t_lap);
    if (chk_nan && has_diabatic && dphi_diab_.size() > 0) {
        for (int e = 0; e < chk_ne; ++e) {
            report_first_nan_4d("Diab_Exner", "dphi_diab", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, 0, dphi_diab_);
        }
    }

    // 4. Operational Davies lateral boundary relaxation & optional large-scale spectral nudging
    apply_davies_lbc(state, dt);
    prof.ms_davies += prof_lap_ms(prof_on, t_lap);
    chk_state_nan("Davies_LBC");

    // SFC-1: Gate post-PBL/Davies 2 m T/q & 10 m wind diagnostic refresh to output/swath/diag steps
    // (100% bit-exact prognostic trajectory; step_surface still runs every step!)
    if (mcfg_.enable_surface && need_sfc_diag) {
        echo::surface::refresh_surface_diagnostics(grid_, ref_, mcfg_, state);
    }
    prof.ms_surface += prof_lap_ms(prof_on, t_lap);

    const int nudge_stride = std::max(1, std::min(10, static_cast<int>(std::llround(300.0 / std::max(1.0, dt)))));
    if (nudge_stride == 1 || (step_counter_ % nudge_stride == 0)) {
        apply_spectral_nudging(state, dt * static_cast<double>(nudge_stride));
        if (chk_nan && mcfg_.enable_spectral_nudging) {
            chk_state_nan("Spectral_Nudging");
        }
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
    if (ab2_enabled_) {
        ab2_history_valid_   = true;
        ab2_prev_dt_         = dt;
        ab2_prev_state_ptr_  = static_cast<const void*>(&state);
        ab2_prev_sim_time_s_ = state.sim_time_s;
    }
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
        step_impl(state, dt_override, s == n_steps - 1);
    }
}

}  // namespace echo::gale
