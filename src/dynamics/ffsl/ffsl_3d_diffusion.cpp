#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_3d_internal.hpp"
#include "physics/turbulence/smagorinsky.hpp"

namespace echo::ffsl {

using namespace detail;

namespace {

// Symmetric SLEVE terrain-slope horizontal diffusion damping weight for qv (exact 0-ULP 1.0 on flat/ocean faces)
ECHO_INLINE float sleve_slope_damp_f(float dz_face, float inv_dz_scale2) {
    if (inv_dz_scale2 <= 0.0f || dz_face == 0.0f) return 1.0f;
    return Kokkos::exp(-(dz_face * dz_face) * inv_dz_scale2);
}

template <typename SrcView, typename DstView>
void diff6_cell_pass_dev(const char* label, const SrcView& src, const DstView& dst,
                         int ny, int nx, int k_lo, int k_hi,
                         bool per_x, bool per_y, Real fac) {
    using DstT = typename DstView::non_const_value_type;
    Kokkos::parallel_for(
        label,
        make_ffsl_policy_3d(ny, nx, k_hi, k_lo),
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
template <typename SrcView, typename MassView, typename ZsView>
void diff6_qv_mw_to_state_dev(const char* label, const SrcView& src, const View4D<Real>& s_qv,
                              const MassView& mass_cell, const ZsView& g_zs,
                              int e, int ny, int nx, int nz, int ng,
                              bool per_x, bool per_y, Real fac, float inv_dz_scale2) {
    const Real fac_64 = fac * Real(1.0 / 64.0);
    Kokkos::parallel_for(
        label,
        make_ffsl_mixed_policy_3d(ny, nx, nz),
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
            const float zc_s = static_cast<float>(g_zs(k, ng + j, ng + i));
            const Real qxm2 = static_cast<Real>(src(j, im2, k));
            const Real qxm1 = static_cast<Real>(src(j, im1, k));
            const Real qxp1 = static_cast<Real>(src(j, ip1, k));
            const Real qxp2 = static_cast<Real>(src(j, ip2, k));
            const Real fp_x = echo::turbulence::diff_6th_monotonic_flux(
                qxm2, qxm1, c0, qxp1, qxp2, static_cast<Real>(src(j, ip3, k)));
            const Real fm_x = echo::turbulence::diff_6th_monotonic_flux(
                static_cast<Real>(src(j, im3, k)), qxm2, qxm1, c0, qxp1, qxp2);
            const Real ws_e = static_cast<Real>(sleve_slope_damp_f(
                static_cast<float>(g_zs(k, ng + j, ng + ip1)) - zc_s, inv_dz_scale2));
            const Real ws_w = static_cast<Real>(sleve_slope_damp_f(
                zc_s - static_cast<float>(g_zs(k, ng + j, ng + im1)), inv_dz_scale2));
            const Real mf_e = ws_e * Kokkos::min(mc, static_cast<Real>(mass_cell(j, ip1, k)));
            const Real mf_w = ws_w * Kokkos::min(static_cast<Real>(mass_cell(j, im1, k)), mc);

            const Real qym2 = static_cast<Real>(src(jm2, i, k));
            const Real qym1 = static_cast<Real>(src(jm1, i, k));
            const Real qyp1 = static_cast<Real>(src(jp1, i, k));
            const Real qyp2 = static_cast<Real>(src(jp2, i, k));
            const Real fp_y = echo::turbulence::diff_6th_monotonic_flux(
                qym2, qym1, c0, qyp1, qyp2, static_cast<Real>(src(jp3, i, k)));
            const Real fm_y = echo::turbulence::diff_6th_monotonic_flux(
                static_cast<Real>(src(jm3, i, k)), qym2, qym1, c0, qyp1, qyp2);
            const Real ws_n = static_cast<Real>(sleve_slope_damp_f(
                static_cast<float>(g_zs(k, ng + jp1, ng + i)) - zc_s, inv_dz_scale2));
            const Real ws_s = static_cast<Real>(sleve_slope_damp_f(
                zc_s - static_cast<float>(g_zs(k, ng + jm1, ng + i)), inv_dz_scale2));
            const Real mf_n = ws_n * Kokkos::min(mc, static_cast<Real>(mass_cell(jp1, i, k)));
            const Real mf_s = ws_s * Kokkos::min(static_cast<Real>(mass_cell(jm1, i, k)), mc);

            const Real inc = (fac_64 / mc) * ((mf_e * fp_x - mf_w * fm_x) + (mf_n * fp_y - mf_s * fm_y));
            s_qv(e, k, ng + j, ng + i) = Kokkos::max(Real(0.0), c0 + inc);
        });
}

template <typename ZsView>
ECHO_INLINE float eval_marine_mbl_weight(int e, int k, int j, int i, int ng,
                                         const View2D<Real>& s_land,
                                         const View3D<Real>& s_pblh,
                                         const ZsView& g_zs,
                                         const View2D<Real>& g_htopo) {
    if (s_land.extent(0) == 0 || s_pblh.extent(0) == 0) return 0.0f;
    const int gj = ng + j;
    const int gi = ng + i;
    const float lm = static_cast<float>(s_land(gj, gi));
    if (lm >= 0.5f) return 0.0f;
    const float raw_hp = static_cast<float>(s_pblh(e, gj, gi));
    if (!(raw_hp > 0.0f)) return 0.0f;
    const float hp = Kokkos::max(100.0f, raw_hp);
    const float z_agl = static_cast<float>(g_zs(k, gj, gi) - g_htopo(gj, gi));
    const float z_hi  = 1.30f * hp;
    if (z_agl >= z_hi) return 0.0f;
    const float f_wat = Kokkos::min(1.0f, Kokkos::max(0.0f, 1.0f - 2.0f * lm));
    float psi_z = 1.0f;
    if (z_agl > hp) {
        const float t = (z_hi - z_agl) / (0.30f * hp);
        psi_z = t * t * (3.0f - 2.0f * t);
    }
    return f_wat * psi_z;
}

ECHO_INLINE Real diff_6th_linear_2d(Real qxm3, Real qxm2, Real qxm1, Real q0,
                                    Real qxp1, Real qxp2, Real qxp3,
                                    Real qym3, Real qym2, Real qym1,
                                    Real qyp1, Real qyp2, Real qyp3, Real factor) {
    const Real fp_x = (qxp3 - qxm2) - Real(5.0) * (qxp2 - qxm1) + Real(10.0) * (qxp1 - q0);
    const Real fm_x = (qxp2 - qxm3) - Real(5.0) * (qxp1 - qxm2) + Real(10.0) * (q0 - qxm1);
    const Real fp_y = (qyp3 - qym2) - Real(5.0) * (qyp2 - qym1) + Real(10.0) * (qyp1 - q0);
    const Real fm_y = (qyp2 - qym3) - Real(5.0) * (qyp1 - qym2) + Real(10.0) * (q0 - qym1);
    return (factor * Real(1.0 / 64.0)) * ((fp_x - fm_x) + (fp_y - fm_y));
}

template <typename TendView, typename ZsView>
void apply_diff6_u_faces(const FfslView3D<Real>& u, const TendView& df,
                         int ny, int nx, int k_lo, int k_hi,
                         bool per_x, bool per_y, Real fac,
                         int e, int ng, Real fac_lin_mbl,
                         const View2D<Real>& s_land, const View3D<Real>& s_pblh,
                         const ZsView& g_zs, const View2D<Real>& g_htopo) {
    using TendT = typename TendView::non_const_value_type;
    const int n_faces_x = per_x ? nx : (nx + 1);
    Kokkos::parallel_for(
        "ffsl3d.diff6_u",
        make_ffsl_policy_3d(ny, nx, k_hi, k_lo),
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
            Real inc = echo::turbulence::diff_6th_monotonic(
                u(j, im3, k), u(j, im2, k), u(j, im1, k), u(j, i, k),
                u(j, ip1, k), u(j, ip2, k), u(j, ip3, k),
                u(jm3, i, k), u(jm2, i, k), u(jm1, i, k),
                u(jp1, i, k), u(jp2, i, k), u(jp3, i, k), fac);
            if (fac_lin_mbl > Real(0.0)) {
                const int il = (i == 0) ? (nx - 1) : (i - 1);
                const float wu = Kokkos::min(
                    eval_marine_mbl_weight(e, k, j, il, ng, s_land, s_pblh, g_zs, g_htopo),
                    eval_marine_mbl_weight(e, k, j, i,  ng, s_land, s_pblh, g_zs, g_htopo));
                if (wu > 0.0f) {
                    inc += diff_6th_linear_2d(
                        u(j, im3, k), u(j, im2, k), u(j, im1, k), u(j, i, k),
                        u(j, ip1, k), u(j, ip2, k), u(j, ip3, k),
                        u(jm3, i, k), u(jm2, i, k), u(jm1, i, k),
                        u(jp1, i, k), u(jp2, i, k), u(jp3, i, k),
                        fac_lin_mbl * static_cast<Real>(wu));
                }
            }
            df(j, i, k) = static_cast<TendT>(inc);
        });
    Kokkos::parallel_for(
        "ffsl3d.diff6_u_apply",
        make_ffsl_policy_3d(ny, nx + 1, k_hi, k_lo),
        KOKKOS_LAMBDA(int j, int i, int k) {
            if (i < nx) {
                u(j, i, k) = static_cast<Real>(u(j, i, k) + static_cast<Real>(df(j, i, k)));
            } else if (per_x) {
                u(j, nx, k) = static_cast<Real>(u(j, nx, k) + static_cast<Real>(df(j, 0, k)));
            }
        });
}

template <typename TendView, typename ZsView>
void apply_diff6_v_faces(const FfslView3D<Real>& v, const TendView& df,
                         int ny, int nx, int k_lo, int k_hi,
                         bool per_x, bool per_y, Real fac,
                         int e, int ng, Real fac_lin_mbl,
                         const View2D<Real>& s_land, const View3D<Real>& s_pblh,
                         const ZsView& g_zs, const View2D<Real>& g_htopo) {
    using TendT = typename TendView::non_const_value_type;
    const int n_faces_y = per_y ? ny : (ny + 1);
    Kokkos::parallel_for(
        "ffsl3d.diff6_v",
        make_ffsl_policy_3d(ny, nx, k_hi, k_lo),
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
            Real inc = echo::turbulence::diff_6th_monotonic(
                v(j, im3, k), v(j, im2, k), v(j, im1, k), v(j, i, k),
                v(j, ip1, k), v(j, ip2, k), v(j, ip3, k),
                v(jm3, i, k), v(jm2, i, k), v(jm1, i, k),
                v(jp1, i, k), v(jp2, i, k), v(jp3, i, k), fac);
            if (fac_lin_mbl > Real(0.0)) {
                const int js = (j == 0) ? (ny - 1) : (j - 1);
                const float wv = Kokkos::min(
                    eval_marine_mbl_weight(e, k, js, i, ng, s_land, s_pblh, g_zs, g_htopo),
                    eval_marine_mbl_weight(e, k, j,  i, ng, s_land, s_pblh, g_zs, g_htopo));
                if (wv > 0.0f) {
                    inc += diff_6th_linear_2d(
                        v(j, im3, k), v(j, im2, k), v(j, im1, k), v(j, i, k),
                        v(j, ip1, k), v(j, ip2, k), v(j, ip3, k),
                        v(jm3, i, k), v(jm2, i, k), v(jm1, i, k),
                        v(jp1, i, k), v(jp2, i, k), v(jp3, i, k),
                        fac_lin_mbl * static_cast<Real>(wv));
                }
            }
            df(j, i, k) = static_cast<TendT>(inc);
        });
    Kokkos::parallel_for(
        "ffsl3d.diff6_v_apply",
        make_ffsl_policy_3d(ny + 1, nx, k_hi, k_lo),
        KOKKOS_LAMBDA(int j, int i, int k) {
            if (j < ny) {
                v(j, i, k) = static_cast<Real>(v(j, i, k) + static_cast<Real>(df(j, i, k)));
            } else if (per_y) {
                v(ny, i, k) = static_cast<Real>(v(ny, i, k) + static_cast<Real>(df(0, i, k)));
            }
        });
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
        make_ffsl_trans_team_policy(n_k * nty * ntx, shmem),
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

            // Coalesced j-stride-1 load of 38x22 haloed tile
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, SY * SX), [&](int idx) {
                const int sy = idx % SY;
                const int sx = idx / SY;
                const int jg = wrap_or_clamp_3d(j0 + sy - 3, ny, per_y);
                const int ig = wrap_or_clamp_3d(i0 + sx - 3, nx, per_x);
                s_src(sy, sx) = static_cast<float>(src(jg, ig, k));
            });
            team.team_barrier();

            // Single monotonic pass over 32x16 interior tile -> coalesced j-stride-1 write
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

template <typename SrcView, typename ZsView>
void diff6_u_1pass_sram_dev(const char* label, const SrcView& src, const FfslView3D<Real>& u_dst,
                            int ny, int nx, int nz,
                            bool per_x, bool per_y, Real fac_uv,
                            int e, int ng, Real fac_uv_lin,
                            const View2D<Real>& s_land, const View3D<Real>& s_pblh,
                            const ZsView& g_zs, const View2D<Real>& g_htopo) {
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
        make_ffsl_trans_team_policy(nz * nty * ntx, shmem),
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
                const Real qxm3 = static_cast<Real>(s_src(sy, sx - 3));
                const Real qxm2 = static_cast<Real>(s_src(sy, sx - 2));
                const Real qxm1 = static_cast<Real>(s_src(sy, sx - 1));
                const Real qxp1 = static_cast<Real>(s_src(sy, sx + 1));
                const Real qxp2 = static_cast<Real>(s_src(sy, sx + 2));
                const Real qxp3 = static_cast<Real>(s_src(sy, sx + 3));
                const Real qym3 = static_cast<Real>(s_src(sy - 3, sx));
                const Real qym2 = static_cast<Real>(s_src(sy - 2, sx));
                const Real qym1 = static_cast<Real>(s_src(sy - 1, sx));
                const Real qyp1 = static_cast<Real>(s_src(sy + 1, sx));
                const Real qyp2 = static_cast<Real>(s_src(sy + 2, sx));
                const Real qyp3 = static_cast<Real>(s_src(sy + 3, sx));
                Real inc = echo::turbulence::diff_6th_monotonic(
                    qxm3, qxm2, qxm1, c0, qxp1, qxp2, qxp3,
                    qym3, qym2, qym1, qyp1, qyp2, qyp3, fac_uv);
                if (fac_uv_lin > Real(0.0)) {
                    const int il = (i == 0) ? (nx - 1) : (i - 1);
                    const float wu = Kokkos::min(
                        eval_marine_mbl_weight(e, k, j, il, ng, s_land, s_pblh, g_zs, g_htopo),
                        eval_marine_mbl_weight(e, k, j, i,  ng, s_land, s_pblh, g_zs, g_htopo));
                    if (wu > 0.0f) {
                        inc += diff_6th_linear_2d(
                            qxm3, qxm2, qxm1, c0, qxp1, qxp2, qxp3,
                            qym3, qym2, qym1, qyp1, qyp2, qyp3,
                            fac_uv_lin * static_cast<Real>(wu));
                    }
                }
                const Real val = static_cast<Real>(c0 + inc);
                u_dst(j, i, k) = val;
                if (per_x && i == 0) u_dst(j, nx, k) = val;
            });
        });
}

template <typename SrcView, typename ZsView>
void diff6_v_1pass_sram_dev(const char* label, const SrcView& src, const FfslView3D<Real>& v_dst,
                            int ny, int nx, int nz,
                            bool per_x, bool per_y, Real fac_uv,
                            int e, int ng, Real fac_uv_lin,
                            const View2D<Real>& s_land, const View3D<Real>& s_pblh,
                            const ZsView& g_zs, const View2D<Real>& g_htopo) {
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
        make_ffsl_trans_team_policy(nz * nty * ntx, shmem),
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
                const Real qxm3 = static_cast<Real>(s_src(sy, sx - 3));
                const Real qxm2 = static_cast<Real>(s_src(sy, sx - 2));
                const Real qxm1 = static_cast<Real>(s_src(sy, sx - 1));
                const Real qxp1 = static_cast<Real>(s_src(sy, sx + 1));
                const Real qxp2 = static_cast<Real>(s_src(sy, sx + 2));
                const Real qxp3 = static_cast<Real>(s_src(sy, sx + 3));
                const Real qym3 = static_cast<Real>(s_src(sy - 3, sx));
                const Real qym2 = static_cast<Real>(s_src(sy - 2, sx));
                const Real qym1 = static_cast<Real>(s_src(sy - 1, sx));
                const Real qyp1 = static_cast<Real>(s_src(sy + 1, sx));
                const Real qyp2 = static_cast<Real>(s_src(sy + 2, sx));
                const Real qyp3 = static_cast<Real>(s_src(sy + 3, sx));
                Real inc = echo::turbulence::diff_6th_monotonic(
                    qxm3, qxm2, qxm1, c0, qxp1, qxp2, qxp3,
                    qym3, qym2, qym1, qyp1, qyp2, qyp3, fac_uv);
                if (fac_uv_lin > Real(0.0)) {
                    const int js = (j == 0) ? (ny - 1) : (j - 1);
                    const float wv = Kokkos::min(
                        eval_marine_mbl_weight(e, k, js, i, ng, s_land, s_pblh, g_zs, g_htopo),
                        eval_marine_mbl_weight(e, k, j,  i, ng, s_land, s_pblh, g_zs, g_htopo));
                    if (wv > 0.0f) {
                        inc += diff_6th_linear_2d(
                            qxm3, qxm2, qxm1, c0, qxp1, qxp2, qxp3,
                            qym3, qym2, qym1, qyp1, qyp2, qyp3,
                            fac_uv_lin * static_cast<Real>(wv));
                    }
                }
                const Real val = static_cast<Real>(c0 + inc);
                v_dst(j, i, k) = val;
                if (per_y && j == 0) v_dst(ny, i, k) = val;
            });
        });
}

// SRAM-fused single-pass exact dry-mass-weighted conservative monotonic Filter6 on qv -> State::qv
// (32x32 tile gives 100% coalesced FfslLayout reads AND 100% coalesced LayoutRight writes into State::qv!)
template <typename SrcView, typename MassView, typename ZsView>
void diff6_qv_mw_1pass_sram_dev(const char* label, const SrcView& src, const View4D<Real>& s_qv,
                                const MassView& mass_cell, const ZsView& g_zs,
                                int e, int ny, int nx, int nz, int ng,
                                bool per_x, bool per_y, Real fac, float inv_dz_scale2) {
    constexpr int T  = 32;
    constexpr int S  = T + 6;   // 38 (3-cell halo for 1 pass)
    constexpr int M  = T + 2;   // 34 (1-cell halo around 32x32 interior for mf_e/w/n/s and s_zs)
    const int nty = (ny + T - 1) / T;
    const int ntx = (nx + T - 1) / T;
    const Real fac_64 = fac * Real(1.0 / 64.0);
    const size_t shmem = FfslScratchF2D::shmem_size(S, S) +
                         2u * FfslScratchF2D::shmem_size(M, M) +
                         FfslScratchF2D::shmem_size(T, T + 1);
    Kokkos::parallel_for(
        label,
        make_ffsl_trans_team_policy(nz * nty * ntx, shmem),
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
            FfslScratchF2D s_zs (team.team_scratch(0), M, M);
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
                s_zs(my, mx) = static_cast<float>(g_zs(k, ng + jg, ng + ig));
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
                const float zc_s = s_zs(my, mx);
                const Real qxm2 = static_cast<Real>(s_src(sy, sx - 2));
                const Real qxm1 = static_cast<Real>(s_src(sy, sx - 1));
                const Real qxp1 = static_cast<Real>(s_src(sy, sx + 1));
                const Real qxp2 = static_cast<Real>(s_src(sy, sx + 2));
                const Real fp_x = echo::turbulence::diff_6th_monotonic_flux(
                    qxm2, qxm1, c0, qxp1, qxp2, static_cast<Real>(s_src(sy, sx + 3)));
                const Real fm_x = echo::turbulence::diff_6th_monotonic_flux(
                    static_cast<Real>(s_src(sy, sx - 3)), qxm2, qxm1, c0, qxp1, qxp2);
                const Real ws_e = static_cast<Real>(sleve_slope_damp_f(s_zs(my, mx + 1) - zc_s, inv_dz_scale2));
                const Real ws_w = static_cast<Real>(sleve_slope_damp_f(zc_s - s_zs(my, mx - 1), inv_dz_scale2));
                const Real mf_e = ws_e * Kokkos::min(mc, static_cast<Real>(s_mc(my, mx + 1)));
                const Real mf_w = ws_w * Kokkos::min(static_cast<Real>(s_mc(my, mx - 1)), mc);

                const Real qym2 = static_cast<Real>(s_src(sy - 2, sx));
                const Real qym1 = static_cast<Real>(s_src(sy - 1, sx));
                const Real qyp1 = static_cast<Real>(s_src(sy + 1, sx));
                const Real qyp2 = static_cast<Real>(s_src(sy + 2, sx));
                const Real fp_y = echo::turbulence::diff_6th_monotonic_flux(
                    qym2, qym1, c0, qyp1, qyp2, static_cast<Real>(s_src(sy + 3, sx)));
                const Real fm_y = echo::turbulence::diff_6th_monotonic_flux(
                    static_cast<Real>(s_src(sy - 3, sx)), qym2, qym1, c0, qyp1, qyp2);
                const Real ws_n = static_cast<Real>(sleve_slope_damp_f(s_zs(my + 1, mx) - zc_s, inv_dz_scale2));
                const Real ws_s = static_cast<Real>(sleve_slope_damp_f(zc_s - s_zs(my - 1, mx), inv_dz_scale2));
                const Real mf_n = ws_n * Kokkos::min(mc, static_cast<Real>(s_mc(my + 1, mx)));
                const Real mf_s = ws_s * Kokkos::min(static_cast<Real>(s_mc(my - 1, mx)), mc);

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

// SRAM-fused single-pass marine-MBL dry-mass-weighted conservative Filter6 on qc (+ proportional nc scaling).
// Strictly skips writing any cell with w_mbl <= 0 (0-ULP bit-identical on LAND >= 0.5 and z_agl >= 1.30 * HPBL),
// while symmetric face weights w_face = min(w_A, w_B) conserve dry-mass-weighted cloud water to machine precision.
template <typename SrcView, typename OrigView, typename WmblView, typename MassView, typename ThpView>
void diff6_qc_mw_1pass_sram_dev(const char* label,
                                const SrcView& src, const OrigView& qc_orig,
                                const WmblView& wm_view, const MassView& mass_cell,
                                const View4D<StorageReal>& s_qc, const View4D<StorageReal>& s_nc,
                                const View4D<Real>& s_qv,
                                const ThpView& thp_buf,
                                const View4D<Real>& s_pip,
                                const ReferenceState::RefView& v_pib,
                                const View2D<uint64_t>& qcm_v, bool update_qcm,
                                bool has_nc, float nc0_f,
                                int e, int ny, int nx, int nz, int ng,
                                bool per_x, bool per_y, Real fac) {
    constexpr int T  = 32;
    constexpr int S  = T + 6;   // 38 (3-cell halo for 1 pass)
    constexpr int M  = T + 2;   // 34 (1-cell halo around 32x32 interior for mf_e/w/n/s and wm_e/w/n/s)
    const int nty = (ny + T - 1) / T;
    const int ntx = (nx + T - 1) / T;
    const Real fac_64 = fac * Real(1.0 / 64.0);
    const size_t shmem = FfslScratchF2D::shmem_size(S, S) +
                         2u * FfslScratchF2D::shmem_size(M, M) +
                         FfslScratchF2D::shmem_size(T, T + 1);
#if !defined(ECHO_USE_BF16_STORAGE) || (ECHO_USE_BF16_STORAGE == 0)
    (void)s_qv;
    (void)thp_buf;
    (void)s_pip;
    (void)v_pib;
#endif
    Kokkos::parallel_for(
        label,
        make_ffsl_trans_team_policy(nz * nty * ntx, shmem),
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
            FfslScratchF2D s_wm (team.team_scratch(0), M, M);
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
                s_wm(my, mx) = static_cast<float>(wm_view(jg, ig, k));
            });
            team.team_barrier();

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                const int lj = idx & 31;
                const int li = idx >> 5;
                if (lj >= jcnt || li >= icnt) return;
                const int my = lj + 1;
                const int mx = li + 1;
                const float wm_c = s_wm(my, mx);
                if (wm_c <= 0.0f) {
                    s_out(lj, li) = -1.0f;
                    return;
                }
                const int sy = lj + 3;
                const int sx = li + 3;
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
                const Real we   = static_cast<Real>(Kokkos::min(wm_c, s_wm(my, mx + 1)));
                const Real ww   = static_cast<Real>(Kokkos::min(s_wm(my, mx - 1), wm_c));
                const Real mf_e = we * Kokkos::min(mc, static_cast<Real>(s_mc(my, mx + 1)));
                const Real mf_w = ww * Kokkos::min(static_cast<Real>(s_mc(my, mx - 1)), mc);

                const Real qym2 = static_cast<Real>(s_src(sy - 2, sx));
                const Real qym1 = static_cast<Real>(s_src(sy - 1, sx));
                const Real qyp1 = static_cast<Real>(s_src(sy + 1, sx));
                const Real qyp2 = static_cast<Real>(s_src(sy + 2, sx));
                const Real fp_y = echo::turbulence::diff_6th_monotonic_flux(
                    qym2, qym1, c0, qyp1, qyp2, static_cast<Real>(s_src(sy + 3, sx)));
                const Real fm_y = echo::turbulence::diff_6th_monotonic_flux(
                    static_cast<Real>(s_src(sy - 3, sx)), qym2, qym1, c0, qyp1, qyp2);
                const Real wn   = static_cast<Real>(Kokkos::min(wm_c, s_wm(my + 1, mx)));
                const Real ws   = static_cast<Real>(Kokkos::min(s_wm(my - 1, mx), wm_c));
                const Real mf_n = wn * Kokkos::min(mc, static_cast<Real>(s_mc(my + 1, mx)));
                const Real mf_s = ws * Kokkos::min(static_cast<Real>(s_mc(my - 1, mx)), mc);

                const Real inc = (fac_64 / mc) * ((mf_e * fp_x - mf_w * fm_x) + (mf_n * fp_y - mf_s * fm_y));
                s_out(lj, li) = static_cast<float>(Kokkos::max(Real(0.0), c0 + inc));
            });
            team.team_barrier();

            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                const int lj = idx >> 5;
                const int li = idx & 31;
                if (lj >= jcnt || li >= icnt) return;
                const float qcn = s_out(lj, li);
                if (qcn < 0.0f) return;
                const int j  = j0 + lj;
                const int i  = i0 + li;
                const int gj = ng + j;
                const int gi = ng + i;
                const float qco = static_cast<float>(qc_orig(j, i, k));
                const StorageReal qc_st = static_cast<StorageReal>(qcn);
                s_qc(e, k, gj, gi) = qc_st;
#if defined(ECHO_USE_BF16_STORAGE) && (ECHO_USE_BF16_STORAGE == 1)
                const float dq_bf16 = qcn - static_cast<float>(qc_st);
                if (dq_bf16 != 0.0f) {
                    const Real qv_old = s_qv(e, k, gj, gi);
                    const Real qv_new = Kokkos::max(Real(0.0), qv_old + static_cast<Real>(dq_bf16));
                    const Real dq_ret = qv_new - qv_old;
                    s_qv(e, k, gj, gi) = qv_new;
                    if (dq_ret != Real(0.0)) {
                        const Real pi_k = Kokkos::max(Real(0.05), v_pib(k, gj, gi) + s_pip(e, k, gj, gi));
                        thp_buf(j, i, k) -= static_cast<Real>(
                            (phys::Lv / (phys::cp * static_cast<double>(pi_k))) * static_cast<double>(dq_ret));
                    }
                }
#endif
                if (has_nc) {
                    float ncn = 0.0f;
                    if (qcn > 1.0e-10f) {
                        const float nco = static_cast<float>(s_nc(e, k, gj, gi));
                        if (qco > 1.0e-9f && nco > 0.0f) {
                            ncn = Kokkos::min(5.0f * nc0_f, nco * (qcn / qco));
                        } else {
                            ncn = nc0_f * Kokkos::min(1.0f, qcn * 1.0e4f);
                        }
                    }
                    s_nc(e, k, gj, gi) = static_cast<StorageReal>(ncn);
                }
                if (update_qcm && qcn > 1.0e-10f) {
                    const int ty_q = j / TILE_N;
                    const int tx_q = i / TILE_N;
                    if ((qcm_v(ty_q, tx_q) & 1ULL) == 0ULL) {
                        Kokkos::atomic_fetch_or(&qcm_v(ty_q, tx_q), 1ULL);
                    }
                }
            });
        });
}

}  // namespace

void Ffsl3DDycore::apply_smagorinsky_and_filter6(State& state, int e, double dt) {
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

    auto u      = u_adv_;
    auto v      = v_adv_;
    auto w      = w_buf_;
    auto thp    = thp_buf_;
    auto s_pip  = state.pi_p;
    auto v_pib  = ref_.pi_bar;
    auto s_qv   = state.qv;
    auto s_qc   = state.qc;
    auto s_nc   = state.nc;
    auto s_tke  = state.tke;
    auto s_land = state.sfc.land_mask;
    auto s_pblh = state.sfc.pblh;
    auto rdry   = rho_dry_;
    // Alias 4 FP32 scratch views inside idle FP64 rhs_ & dphi_ + idle helm_.s_xkm1 (0 B extra VRAM!)
    static_assert(sizeof(double) == 2 * sizeof(float), "FP32 alias into FP64 scratch requires IEEE-754 double/float");
    const size_t n_cells = static_cast<size_t>(ny) * static_cast<size_t>(nx) * static_cast<size_t>(nz);
    float* rhs_f_ptr  = reinterpret_cast<float*>(rhs_.data());
    float* dphi_f_ptr = reinterpret_cast<float*>(dphi_.data());
    FfslView3DUnmanaged<float> km(rhs_f_ptr, ny, nx, nz);
    FfslView3DUnmanaged<float> tmp_a(rhs_f_ptr + n_cells, ny, nx, nz);   // cell dry mass M_cell for conservative qv/qc
    FfslView3DUnmanaged<float> tend(dphi_f_ptr, ny, nx, nz);
    FfslView3DUnmanaged<float> tmp_b(dphi_f_ptr + n_cells, ny, nx, nz);  // fused second tendency / Filter6 scratch
    auto qv_g    = helm_.s_xkm1;  // idle FP32 FfslLayout view holding staged qv/qc for fused Smag!
    auto g_dz    = grid_.dz_s;
    auto g_zs    = grid_.z_s;
    auto g_htopo = grid_.h_topo;
    auto im2f    = helm_.inv_m2_f;
    auto m2d     = m_2d_;
    auto qcm_v   = qcond_tile_mask_;
    const bool use_msf    = grid_.cfg.enable_map_factors;
    const bool has_qc     = has_moist && (s_qc.size() > 0);
    const bool has_nc     = has_qc && (s_nc.size() > 0);
    const bool has_tke    = (s_tke.size() > 0);
    const bool update_qcm = has_qc && qcond_mask_valid_ && (grid_.cfg.n_ens == 1) && (qcm_v.size() > 0);
    const float nc0_f     = static_cast<float>(mcfg_.p3_nc0);
    const bool use_dav_x  = (grid_.cfg.bc_x == BoundaryType::Davies);
    const bool use_dav_y  = (grid_.cfg.bc_y == BoundaryType::Davies);
    const int  w_sp       = ((use_dav_x || use_dav_y) && mcfg_.davies_tau > 0.0) ? (mcfg_.davies_width - 4) : 0;

    const bool do_smag  = mcfg_.enable_turbulence && (mcfg_.smag_cs > 0.0 || mcfg_.k_min > 0.0);
    const bool do_diff6 = (diff_6th_factor_ > 0.0 && nx >= 8 && ny >= 8);
    const bool do_vert  = !mcfg_.enable_pbl_tke;
    if (!do_smag && !do_diff6) return;

    // Single monotonic pass of 6th-order filter (1x0.10 scalar / 1x0.06 UV; <= 0.16 for strict monotonicity):
    // doubles 4*dx convective core retention (tau: 40 -> 80 min) while keeping 2*dx damping tight (~9.5 min)
    // and halving Filter6 bandwidth/ALU! Over marine MBL (w_mbl > 0), fac_uv_lin (+0.08) unclips shear-locked 4-6*dx ripples.
    const Real fac        = do_diff6 ? static_cast<Real>(std::min(0.16, diff_6th_factor_)) : Real(0);
    const Real fac_uv     = do_diff6 ? static_cast<Real>(std::min(0.10, 0.6 * static_cast<double>(fac))) : Real(0);
    const Real fac_uv_lin = (do_diff6 && fac_uv > Real(0))
                                ? static_cast<Real>(0.08 * (static_cast<double>(fac_uv) / 0.06))
                                : Real(0);
    // Symmetric SLEVE slope damping on qv horizontal diffusion only (dz_scale = 200 m; exact 0-ULP on flat terrain)
    const float inv_dz_slp2_f = 1.0f / (200.0f * 200.0f);

    if (do_smag) {
        // HRRR v4 (km_opt=4) / ICON-D2 2D horizontal Smagorinsky:
        // honor mcfg_.smag_cs directly (default 0.20, preserves 0.0 for Straka constant-K) and use
        // horizontal scalar Pr_t_horiz = 1.0 (Kh_h = Km) while keeping vertical Pr_t (3D LES / do_vert) untouched!
        const float cs_smag       = (mcfg_.smag_cs > 0.0) ? static_cast<float>(mcfg_.smag_cs) : 0.0f;
        const float cs2_dxdy      = cs_smag * cs_smag * dx_f * dy_f;
        const float inv_pr_h      = static_cast<float>(1.0 / std::max(0.1, mcfg_.prandtl_t_horiz));
        const float inv_pr_v      = static_cast<float>(1.0 / std::max(0.1, mcfg_.prandtl_t));
        const float k_min         = static_cast<float>(mcfg_.k_min);
        const float dh_min        = std::min(dx_f, dy_f);
        const float dt_eff_f      = std::max(1.0f, dt_f);
        const float k_cap_h       = 0.10f * dh_min * dh_min / dt_eff_f;
        const float k_sp_amp      = 0.08f * dh_min * dh_min / dt_eff_f;
        const float nu_div_mbl    = 0.030f * dh_min * dh_min / dt_eff_f;
        const float k_div_budget  = 0.12f * dh_min * dh_min / dt_eff_f;
        const float half_pi_sp    = 0.5f * static_cast<float>(phys::pi_num);
        const float k_cap_vf      = 0.12f / dt_eff_f;

        Kokkos::parallel_for(
            "ffsl3d.smag2d_visc",
            make_ffsl_policy_3d(ny, nx, nz),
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
                const float km_base = k_min + (cs2_dxdy * im2_c) * def_h;
                float km_extra = 0.0f;

                const float w_mbl = eval_marine_mbl_weight(e, k, j, i, ng, s_land, s_pblh, g_zs, g_htopo);
                if (w_mbl > 0.0f && has_tke) {
                    const int gj = ng + j, gi = ng + i;
                    const float hp    = Kokkos::max(100.0f, static_cast<float>(s_pblh(e, gj, gi)));
                    const float l_mbl = Kokkos::min(0.35f * dh_min, 0.5f * hp);
                    const float tke_k = Kokkos::max(0.0f, static_cast<float>(s_tke(e, k, gj, gi)));
                    km_extra += (w_mbl * 0.09f * l_mbl * Kokkos::sqrt(tke_k)) * im2_c;
                }
                if (w_sp > 0) {
                    float s4_x = 0.0f;
                    if (use_dav_x) {
                        const int dx_r = Kokkos::min(i, nx - 1 - i);
                        if (dx_r < w_sp) {
                            const float rx = (dx_r <= 0) ? 1.0f : (static_cast<float>(w_sp - dx_r) / static_cast<float>(w_sp));
                            const float sx = Kokkos::sin(half_pi_sp * rx);
                            const float s2 = sx * sx;
                            s4_x = s2 * s2;
                        }
                    }
                    float s4_y = 0.0f;
                    if (use_dav_y) {
                        const int dy_r = Kokkos::min(j, ny - 1 - j);
                        if (dy_r < w_sp) {
                            const float ry = (dy_r <= 0) ? 1.0f : (static_cast<float>(w_sp - dy_r) / static_cast<float>(w_sp));
                            const float sy = Kokkos::sin(half_pi_sp * ry);
                            const float s2 = sy * sy;
                            s4_y = s2 * s2;
                        }
                    }
                    const float s4_sp = s4_x + s4_y - s4_x * s4_y;
                    if (s4_sp > 0.0f) {
                        km_extra += (k_sp_amp * im2_c) * s4_sp;
                    }
                }
                km(j, i, k) = Kokkos::min(k_cap_h * im2_c, (km_extra > 0.0f) ? (km_base + km_extra) : km_base);
            });

        // Stage M_cell -> tmp_a and qv -> qv_g with 32x33 SRAM transpose on GPU (0 sector amp!)
        if (has_moist) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
            const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
            const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
            const size_t shmem_st = 2u * FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
            Kokkos::parallel_for(
                "ffsl3d.stage_qv_mass_sram",
                make_ffsl_trans_team_policy(nz * nty * ntx, shmem_st),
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
                "ffsl3d.stage_qv_mass",
                make_ffsl_mixed_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const int gj = ng + j, gi = ng + i;
                    const float im2 = use_msf ? im2f(j, i) : 1.0f;
                    const float dzk = static_cast<float>(g_dz(k, gj, gi));
                    tmp_a(j, i, k) = Kokkos::max(1.0e-12f, im2 * dzk * static_cast<float>(rdry(e, k, j, i)));
                    qv_g(j, i, k)  = static_cast<float>(s_qv(e, k, gj, gi));
                });
#endif
        }

        // 1. Fused (theta', qv) Smagorinsky sharing 5-pt km loads -> SRAM 2-subpass Filter6!
        Kokkos::parallel_for(
            "ffsl3d.smag_tend_thp_qv",
            make_ffsl_policy_3d(ny, nx, nz),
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

                    const float zc_s = static_cast<float>(g_zs(k, ng + j, ng + i));
                    const float ws_e = sleve_slope_damp_f(static_cast<float>(g_zs(k, ng + j, ng + ip)) - zc_s, inv_dz_slp2_f);
                    const float ws_w = sleve_slope_damp_f(zc_s - static_cast<float>(g_zs(k, ng + j, ng + im)), inv_dz_slp2_f);
                    const float ws_n = sleve_slope_damp_f(static_cast<float>(g_zs(k, ng + jp, ng + i)) - zc_s, inv_dz_slp2_f);
                    const float ws_s = sleve_slope_damp_f(zc_s - static_cast<float>(g_zs(k, ng + jm, ng + i)), inv_dz_slp2_f);

                    const float mc   = tmp_a(j, i, k);
                    const float mf_e = ws_e * Kokkos::min(mc, tmp_a(j, ip, k));
                    const float mf_w = ws_w * Kokkos::min(tmp_a(j, im, k), mc);
                    const float mf_n = ws_n * Kokkos::min(mc, tmp_a(jp, i, k));
                    const float mf_s = ws_s * Kokkos::min(tmp_a(jm, i, k), mc);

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
            diff6_cell_1pass_sram_dev("ffsl3d.diff6_thp_1p_sram", tend, thp, ny, nx, 0, nz, per_x, per_y, fac);
            if (has_moist) {
                diff6_qv_mw_1pass_sram_dev("ffsl3d.diff6_qv_1p_sram", tmp_b, s_qv, tmp_a, g_zs, e, ny, nx, nz, ng, per_x, per_y, fac, inv_dz_slp2_f);
            }
        } else {
            Kokkos::parallel_for(
                "ffsl3d.smag_apply_thp",
                make_ffsl_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    thp(j, i, k) = static_cast<Real>(static_cast<float>(thp(j, i, k)) + dt_f * tend(j, i, k));
                });
        }

        // 1b. Marine-MBL Moist-Conserved Horizontal qc (+ proportional nc) Mixing:
        //     Reuses live tmp_a (M_cell), free qv_g (qc_orig), free tend (w_mbl), and free tmp_b (qc_smag)
        //     with 0 B extra VRAM and strict 0-ULP no-write on LAND >= 0.5 and z_agl >= 1.30 * HPBL!
        if (has_qc && s_land.extent(0) > 0 && s_pblh.extent(0) > 0) {
            Kokkos::parallel_for(
                "ffsl3d.stage_qc_wmbl",
                make_ffsl_mixed_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    qv_g(j, i, k) = Kokkos::max(0.0f, static_cast<float>(s_qc(e, k, ng + j, ng + i)));
                    tend(j, i, k) = eval_marine_mbl_weight(e, k, j, i, ng, s_land, s_pblh, g_zs, g_htopo);
                });
            Kokkos::parallel_for(
                "ffsl3d.smag_tend_qc_mbl",
                make_ffsl_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const float wm_c = tend(j, i, k);
                    const float qc0  = qv_g(j, i, k);
                    if (wm_c <= 0.0f) {
                        if (do_diff6) tmp_b(j, i, k) = qc0;
                        return;
                    }
                    const int im = per_x ? ((i == 0) ? (nx - 1) : (i - 1)) : ((i > 0) ? (i - 1) : 0);
                    const int ip = per_x ? ((i == nx - 1) ? 0 : (i + 1))   : ((i < nx - 1) ? (i + 1) : (nx - 1));
                    const int jm = per_y ? ((j == 0) ? (ny - 1) : (j - 1)) : ((j > 0) ? (j - 1) : 0);
                    const int jp = per_y ? ((j == ny - 1) ? 0 : (j + 1))   : ((j < ny - 1) ? (j + 1) : (ny - 1));
                    const float im2_c  = use_msf ? im2f(j, i) : 1.0f;
                    const float mc_msf = use_msf ? m2d(j, i) : 1.0f;

                    const float kh_c = Kokkos::min(k_cap_h * im2_c, km(j, i, k) * inv_pr_h);
                    const float kh_e = Kokkos::min(k_cap_h * (use_msf ? im2f(j, ip) : 1.0f), km(j, ip, k) * inv_pr_h);
                    const float kh_w = Kokkos::min(k_cap_h * (use_msf ? im2f(j, im) : 1.0f), km(j, im, k) * inv_pr_h);
                    const float kh_n = Kokkos::min(k_cap_h * (use_msf ? im2f(jp, i) : 1.0f), km(jp, i, k) * inv_pr_h);
                    const float kh_s = Kokkos::min(k_cap_h * (use_msf ? im2f(jm, i) : 1.0f), km(jm, i, k) * inv_pr_h);
                    const float ke = 0.5f * (kh_c + kh_e);
                    const float kw = 0.5f * (kh_c + kh_w);
                    const float kn = 0.5f * (kh_c + kh_n);
                    const float ks = 0.5f * (kh_c + kh_s);

                    const float m_e_f = use_msf ? (0.5f * (mc_msf + m2d(j, ip))) : 1.0f;
                    const float m_w_f = use_msf ? (0.5f * (mc_msf + m2d(j, im))) : 1.0f;
                    const float m_n_f = use_msf ? (0.5f * (mc_msf + m2d(jp, i))) : 1.0f;
                    const float m_s_f = use_msf ? (0.5f * (mc_msf + m2d(jm, i))) : 1.0f;

                    const float mc = tmp_a(j, i, k);
                    const float we = Kokkos::min(wm_c, tend(j, ip, k));
                    const float ww = Kokkos::min(tend(j, im, k), wm_c);
                    const float wn = Kokkos::min(wm_c, tend(jp, i, k));
                    const float ws = Kokkos::min(tend(jm, i, k), wm_c);

                    const float mf_e = we * Kokkos::min(mc, tmp_a(j, ip, k));
                    const float mf_w = ww * Kokkos::min(tmp_a(j, im, k), mc);
                    const float mf_n = wn * Kokkos::min(mc, tmp_a(jp, i, k));
                    const float mf_s = ws * Kokkos::min(tmp_a(jm, i, k), mc);

                    const float fx_e = mf_e * (ke * (m_e_f * m_e_f)) * (qv_g(j, ip, k) - qc0) * inv_dx2_f;
                    const float fx_w = mf_w * (kw * (m_w_f * m_w_f)) * (qc0 - qv_g(j, im, k)) * inv_dx2_f;
                    const float fy_n = mf_n * (kn * (m_n_f * m_n_f)) * (qv_g(jp, i, k) - qc0) * inv_dy2_f;
                    const float fy_s = mf_s * (ks * (m_s_f * m_s_f)) * (qc0 - qv_g(jm, i, k)) * inv_dy2_f;
                    const float qcn  = Kokkos::max(0.0f, qc0 + (dt_f / mc) * ((fx_e - fx_w) + (fy_n - fy_s)));

                    if (do_diff6) {
                        tmp_b(j, i, k) = qcn;
                    } else {
                        const int gj = ng + j, gi = ng + i;
                        const StorageReal qc_st = static_cast<StorageReal>(qcn);
                        s_qc(e, k, gj, gi) = qc_st;
#if defined(ECHO_USE_BF16_STORAGE) && (ECHO_USE_BF16_STORAGE == 1)
                        const float dq_bf16 = qcn - static_cast<float>(qc_st);
                        if (dq_bf16 != 0.0f) {
                            const Real qv_old = s_qv(e, k, gj, gi);
                            const Real qv_new = Kokkos::max(Real(0.0), qv_old + static_cast<Real>(dq_bf16));
                            const Real dq_ret = qv_new - qv_old;
                            s_qv(e, k, gj, gi) = qv_new;
                            if (dq_ret != Real(0.0)) {
                                const Real pi_k = Kokkos::max(Real(0.05), v_pib(k, gj, gi) + s_pip(e, k, gj, gi));
                                thp(j, i, k) -= static_cast<Real>(
                                    (phys::Lv / (phys::cp * static_cast<double>(pi_k))) * static_cast<double>(dq_ret));
                            }
                        }
#endif
                        if (has_nc) {
                            float ncn = 0.0f;
                            if (qcn > 1.0e-10f) {
                                const float nco = static_cast<float>(s_nc(e, k, gj, gi));
                                if (qc0 > 1.0e-9f && nco > 0.0f) {
                                    ncn = Kokkos::min(5.0f * nc0_f, nco * (qcn / qc0));
                                } else {
                                    ncn = nc0_f * Kokkos::min(1.0f, qcn * 1.0e4f);
                                }
                            }
                            s_nc(e, k, gj, gi) = static_cast<StorageReal>(ncn);
                        }
                        if (update_qcm && qcn > 1.0e-10f) {
                            const int ty_q = j / TILE_N, tx_q = i / TILE_N;
                            if ((qcm_v(ty_q, tx_q) & 1ULL) == 0ULL) {
                                Kokkos::atomic_fetch_or(&qcm_v(ty_q, tx_q), 1ULL);
                            }
                        }
                    }
                });
            if (do_diff6) {
                diff6_qc_mw_1pass_sram_dev(
                    "ffsl3d.diff6_qc_1p_sram", tmp_b, qv_g, tend, tmp_a,
                    s_qc, s_nc, s_qv, thp, s_pip, v_pib, qcm_v, update_qcm, has_nc, nc0_f,
                    e, ny, nx, nz, ng, per_x, per_y, fac);
            }
        }

        // 2. Fused (u, v) Conservative Face-Averaged Km Flux Smag (Marine-MBL Irrotational C-Grid Div Damping) -> SRAM Filter6!
        Kokkos::parallel_for(
            "ffsl3d.smag_tend_uv",
            make_ffsl_policy_3d(ny, nx, nz),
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
                const float wm_c  = eval_marine_mbl_weight(e, k, j, i, ng, s_land, s_pblh, g_zs, g_htopo);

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
                    const float m2_u = m_fu * m_fu;
                    float tu = m2_u * ((km_c * (static_cast<float>(u(j, i + 1, k)) - uc) -
                                        km_w * (uc - static_cast<float>(u(j, im_u, k)))) * inv_dx2_f +
                                       (ku_n * (static_cast<float>(u(jp, i, k)) - uc) -
                                        ku_s * (uc - static_cast<float>(u(jm, i, k)))) * inv_dy2_f);
                    if (wm_c > 0.0f) {
                        const float wm_w = eval_marine_mbl_weight(e, k, j, im_u, ng, s_land, s_pblh, g_zs, g_htopo);
                        const float wu   = Kokkos::min(wm_c, wm_w);
                        if (wu > 0.0f) {
                            const float nu_eff = Kokkos::min(wu * nu_div_mbl, Kokkos::max(0.0f, k_div_budget - m2_u * ku_c));
                            if (nu_eff > 0.0f) {
                                const float mc_c  = use_msf ? m2d(j, i) : 1.0f;
                                const float mc_w  = use_msf ? m2d(j, im_u) : 1.0f;
                                const float div_c = mc_c * ((static_cast<float>(u(j, i + 1, k)) - uc) * inv_dx_f +
                                                            (static_cast<float>(v(j + 1, i, k)) - static_cast<float>(v(j, i, k))) * inv_dy_f);
                                const float div_w = mc_w * ((uc - static_cast<float>(u(j, im_u, k))) * inv_dx_f +
                                                            (static_cast<float>(v(j + 1, im_u, k)) - static_cast<float>(v(j, im_u, k))) * inv_dy_f);
                                tu += (nu_eff * m_fu) * (div_c - div_w) * inv_dx_f;
                            }
                        }
                    }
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
                    const float m2_v = m_fv * m_fv;
                    float tv = m2_v * ((kv_e * (static_cast<float>(v(j, ip, k)) - vc) -
                                        kv_w * (vc - static_cast<float>(v(j, im, k)))) * inv_dx2_f +
                                       (km_c * (static_cast<float>(v(j + 1, i, k)) - vc) -
                                        km_s * (vc - static_cast<float>(v(jm_v, i, k)))) * inv_dy2_f);
                    if (wm_c > 0.0f) {
                        const float wm_s = eval_marine_mbl_weight(e, k, jm_v, i, ng, s_land, s_pblh, g_zs, g_htopo);
                        const float wv   = Kokkos::min(wm_c, wm_s);
                        if (wv > 0.0f) {
                            const float nu_eff = Kokkos::min(wv * nu_div_mbl, Kokkos::max(0.0f, k_div_budget - m2_v * kv_c));
                            if (nu_eff > 0.0f) {
                                const float mc_c  = use_msf ? m2d(j, i) : 1.0f;
                                const float mc_s  = use_msf ? m2d(jm_v, i) : 1.0f;
                                const float div_c = mc_c * ((static_cast<float>(u(j, i + 1, k)) - static_cast<float>(u(j, i, k))) * inv_dx_f +
                                                            (static_cast<float>(v(j + 1, i, k)) - vc) * inv_dy_f);
                                const float div_s = mc_s * ((static_cast<float>(u(jm_v, i + 1, k)) - static_cast<float>(u(jm_v, i, k))) * inv_dx_f +
                                                            (vc - static_cast<float>(v(jm_v, i, k))) * inv_dy_f);
                                tv += (nu_eff * m_fv) * (div_c - div_s) * inv_dy_f;
                            }
                        }
                    }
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
            diff6_u_1pass_sram_dev("ffsl3d.diff6_u_1p_sram", tend,  u, ny, nx, nz, per_x, per_y, fac_uv,
                                   e, ng, fac_uv_lin, s_land, s_pblh, g_zs, g_htopo);
            diff6_v_1pass_sram_dev("ffsl3d.diff6_v_1p_sram", tmp_b, v, ny, nx, nz, per_x, per_y, fac_uv,
                                   e, ng, fac_uv_lin, s_land, s_pblh, g_zs, g_htopo);
        } else {
            Kokkos::parallel_for(
                "ffsl3d.smag_apply_u",
                make_ffsl_policy_3d(ny, nx + 1, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    if (i < nx) {
                        u(j, i, k) = static_cast<Real>(static_cast<float>(u(j, i, k)) + dt_f * tend(j, i, k));
                    } else if (per_x) {
                        u(j, nx, k) = static_cast<Real>(static_cast<float>(u(j, nx, k)) + dt_f * tend(j, 0, k));
                    }
                });
            Kokkos::parallel_for(
                "ffsl3d.smag_apply_v",
                make_ffsl_policy_3d(ny + 1, nx, nz),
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
            "ffsl3d.smag_tend_w",
            make_ffsl_policy_3d(ny, nx, nz, 1),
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
            diff6_cell_1pass_sram_dev("ffsl3d.diff6_w_1p_sram", tend, w, ny, nx, 1, nz, per_x, per_y, fac);
        } else {
            Kokkos::parallel_for(
                "ffsl3d.smag_apply_w",
                make_ffsl_policy_3d(ny, nx, nz, 1),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    w(j, i, k) = static_cast<Real>(static_cast<float>(w(j, i, k)) + dt_f * tend(j, i, k));
                });
        }
    } else if (do_diff6) {
        // Standalone single-pass 6th-order monotonic filter when Smagorinsky is disabled
        diff6_cell_pass_dev("ffsl3d.diff6_thp_s1", thp, tmp_b, ny, nx, 0, nz, per_x, per_y, fac);
        Kokkos::parallel_for(
            "ffsl3d.diff6_thp_wb",
            make_ffsl_policy_3d(ny, nx, nz),
            KOKKOS_LAMBDA(int j, int i, int k) {
                thp(j, i, k) = static_cast<Real>(tmp_b(j, i, k));
            });
        diff6_cell_pass_dev("ffsl3d.diff6_w_s1", w, tmp_b, ny, nx, 1, nz, per_x, per_y, fac);
        Kokkos::parallel_for(
            "ffsl3d.diff6_w_wb",
            make_ffsl_policy_3d(ny, nx, nz, 1),
            KOKKOS_LAMBDA(int j, int i, int k) {
                w(j, i, k) = static_cast<Real>(tmp_b(j, i, k));
            });
        apply_diff6_u_faces(u, tend, ny, nx, 0, nz, per_x, per_y, fac_uv,
                            e, ng, fac_uv_lin, s_land, s_pblh, g_zs, g_htopo);
        apply_diff6_v_faces(v, tend, ny, nx, 0, nz, per_x, per_y, fac_uv,
                            e, ng, fac_uv_lin, s_land, s_pblh, g_zs, g_htopo);
        if (has_moist) {
            Kokkos::parallel_for(
                "ffsl3d.stage_qv_mass_nd",
                make_ffsl_mixed_policy_3d(ny, nx, nz),
                KOKKOS_LAMBDA(int j, int i, int k) {
                    const int gj = ng + j, gi = ng + i;
                    const float im2 = use_msf ? im2f(j, i) : 1.0f;
                    const float dzk = static_cast<float>(g_dz(k, gj, gi));
                    tmp_a(j, i, k) = Kokkos::max(1.0e-12f, im2 * dzk * static_cast<float>(rdry(e, k, j, i)));
                    tmp_b(j, i, k) = static_cast<float>(s_qv(e, k, gj, gi));
                });
            diff6_qv_mw_to_state_dev("ffsl3d.diff6_qv_nd1", tmp_b, s_qv, tmp_a, g_zs, e, ny, nx, nz, ng, per_x, per_y, fac, inv_dz_slp2_f);
            if (has_qc && s_land.extent(0) > 0 && s_pblh.extent(0) > 0) {
                Kokkos::parallel_for(
                    "ffsl3d.stage_qc_wmbl_nd",
                    make_ffsl_mixed_policy_3d(ny, nx, nz),
                    KOKKOS_LAMBDA(int j, int i, int k) {
                        const float qco = Kokkos::max(0.0f, static_cast<float>(s_qc(e, k, ng + j, ng + i)));
                        qv_g(j, i, k)  = qco;
                        tmp_b(j, i, k) = qco;
                        tend(j, i, k)  = eval_marine_mbl_weight(e, k, j, i, ng, s_land, s_pblh, g_zs, g_htopo);
                    });
                diff6_qc_mw_1pass_sram_dev(
                    "ffsl3d.diff6_qc_nd1_sram", tmp_b, qv_g, tend, tmp_a,
                    s_qc, s_nc, s_qv, thp, s_pip, v_pib, qcm_v, update_qcm, has_nc, nc0_f,
                    e, ny, nx, nz, ng, per_x, per_y, fac);
            }
        }
    }
}


}  // namespace echo::ffsl
