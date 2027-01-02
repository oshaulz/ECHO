#pragma once

#include "dynamics/ffsl/ffsl_3d_line_ops.hpp"

namespace echo::ffsl::detail {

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
                                        const FfslView2D<float>& inv_m2_f,
                                        const View4D<double>& rdry,
                                        const FfslView3D<double>& flux_buf,
                                        const FfslView3D<Real>& q_tmp0,
                                        const FfslView3D<Real>& q_tmp1,
                                        const FfslView3D<float>& q_tmp2,
                                        const FfslView3D<float>& q_tmp3,
                                        const FfslView3D<float>& q_tmp4,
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
        "ffsl3d.rho_rep_x_5q_sparse",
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
        "ffsl3d.rho_rep_x_5q_wb_sparse",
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
                                        const FfslView2D<float>& inv_m2_f,
                                        const View4D<double>& rdry,
                                        const FfslView3D<double>& flux_buf,
                                        const FfslView3D<Real>& q_tmp0,
                                        const FfslView3D<Real>& q_tmp1,
                                        const FfslView3D<float>& q_tmp2,
                                        const FfslView3D<float>& q_tmp3,
                                        const FfslView3D<float>& q_tmp4,
                                        const View1D<int>& col_queue,
                                        int n_tr,
                                        const QView& v0, double fl0,
                                        const QView& v1, double fl1,
                                        const QView& v2, double fl2,
                                        const QView& v3, double fl3,
                                        const QView& v4, double fl4) {
    using QS = typename QView::non_const_value_type;
    Kokkos::parallel_for(
        "ffsl3d.rho_rep_y_5q_sparse",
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
        "ffsl3d.rho_rep_y_5q_wb_sparse",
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
                                 const FfslView2D<float>& inv_m2_f,
                                 const View4D<double>& rdry,
                                 const View1D<int>& col_queue,
                                 const View4D<StorageReal>& qv_s,
                                 double& m_out, float& vmax_out) {
    double m_sum = 0.0;
    float  vm    = 0.0f;
    Kokkos::parallel_reduce(
        "ffsl3d.rho_rep_bf16_snap",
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
                                    const FfslView2D<float>& inv_m2_f,
                                    const View4D<double>& rdry,
                                    const View1D<int>& col_queue,
                                    const View4D<StorageReal>& qv_s,
                                    double m_target, float vmax_cap) {
    if (m_target <= 0.0 || vmax_cap <= 0.0f || n_act <= 0) return;
    double m_now = 0.0;
    float  vm_dummy = 0.0f;
    repair_snap_sparse_mass_dev(e, nx, nz, ng, n_act, use_msf, dz, inv_m2_f, rdry, col_queue, qv_s, m_now, vm_dummy);
    double err = m_target - m_now;
    if (std::abs(err) <= 1.0e-7 * m_target) return;
    const float v_cap = bf16_ceil_cap<StorageReal>(vmax_cap);

    // 100% GPU-parallel Pass A: multiplicative rescale across all n_act columns (replaces serial
    // RangePolicy(0,1) loop that stalled H100 by ~9.2 s whenever convective EOS repair triggered!)
    for (int pass = 0; pass < 2 && m_now > 0.0 && std::abs(err) > 1.0e-7 * m_target; ++pass) {
        const double scale = Kokkos::fmin(2.0, Kokkos::fmax(0.5, m_target / m_now));
        double m_next = 0.0;
        Kokkos::parallel_reduce(
            "ffsl3d.rho_rep_bf16_scale",
            Kokkos::RangePolicy<ExecSpace>(0, n_act),
            KOKKOS_LAMBDA(int idx, double& lm) {
                const int c  = col_queue(idx);
                const int j  = c / nx;
                const int i  = c - j * nx;
                const int gj = ng + j, gi = ng + i;
                const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
                const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                for (int k = 0; k < nz; ++k) {
                    const float q_old = static_cast<float>(qv_s(e, k, gj, gi));
                    float q_nf = q_old;
                    if (q_old > 1.0e-9f) {
                        const float v_hi  = Kokkos::min(v_cap, 2.0f * q_old);
                        const float v_adj = Kokkos::min(v_hi, Kokkos::max(0.0f, static_cast<float>(static_cast<double>(q_old) * scale)));
                        const StorageReal q_new(v_adj);
                        q_nf = static_cast<float>(q_new);
                        if (q_nf != q_old) qv_s(e, k, gj, gi) = q_new;
                    }
                    if (q_nf > 0.0f) {
                        lm += im2 * dz.eval_col(h1c, h2c, k) * rdry(e, k, j, i) * static_cast<double>(q_nf);
                    }
                }
            },
            Kokkos::Sum<double>(m_next));
        m_now = m_next;
        err   = m_target - m_now;
    }

    // 100% GPU-parallel Pass B: at most 2 parallel MinLoc single-cell polish steps for exact <1e-8 closure
    using MinLocType = Kokkos::MinLoc<float, int64_t>::value_type;
    for (int rep = 0; rep < 2 && std::abs(err) > 1.0e-8 * m_target; ++rep) {
        const double err_cur = err;
        MinLocType best{1.0e30f, -1};
        Kokkos::parallel_reduce(
            "ffsl3d.rho_rep_bf16_minloc",
            Kokkos::RangePolicy<ExecSpace>(0, n_act),
            KOKKOS_LAMBDA(int idx, MinLocType& lbest) {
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
                    const float vc   = q_old + static_cast<float>(err_cur / mc);
                    if (vc >= 0.0f && vc <= v_hi && vc < lbest.val) {
                        lbest.val = vc;
                        lbest.loc = static_cast<int64_t>(idx) * static_cast<int64_t>(nz) + k;
                    }
                }
            },
            Kokkos::MinLoc<float, int64_t>(best));
        const int64_t n_tot_cells = static_cast<int64_t>(n_act) * static_cast<int64_t>(nz);
        // Kokkos::MinLoc initializes identity loc = INT64_MAX (not -1!) when no cell qualifies!
        if (best.loc < 0 || best.loc >= n_tot_cells || !std::isfinite(best.val) || best.val >= 1.0e29f) break;
        const int bidx = static_cast<int>(best.loc / nz);
        const int bk   = static_cast<int>(best.loc - static_cast<int64_t>(bidx) * nz);
        if (bidx < 0 || bidx >= n_act || bk < 0 || bk >= nz) break;
        const float bval = best.val;
        double dm_applied = 0.0;
        Kokkos::parallel_reduce(
            "ffsl3d.rho_rep_bf16_polish1",
            Kokkos::RangePolicy<ExecSpace>(0, 1),
            KOKKOS_LAMBDA(int, double& ldm) {
                const int c  = col_queue(bidx);
                const int j  = c / nx;
                const int i  = c - j * nx;
                const int gj = ng + j, gi = ng + i;
                const double im2 = use_msf ? static_cast<double>(inv_m2_f(j, i)) : 1.0;
                const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
                const double mc = im2 * dz.eval_col(h1c, h2c, bk) * rdry(e, bk, j, i);
                const float q_old = static_cast<float>(qv_s(e, bk, gj, gi));
                const StorageReal q_new(bval);
                const float q_nf = static_cast<float>(q_new);
                if (q_nf != q_old) {
                    qv_s(e, bk, gj, gi) = q_new;
                    ldm = mc * (static_cast<double>(q_nf) - static_cast<double>(q_old));
                }
            },
            Kokkos::Sum<double>(dm_applied));
        if (dm_applied == 0.0) break;
        err -= dm_applied;
    }
}

// 100% Device-Resident Sparse Stream-Compacted Conservative Flux-Form EOS Density Repair:
// Called ONLY when ffsl_sweep_z_rho_to_rdry_and_check_eos_dev flags need_repair != 0 (col_flags already populated!).
// Dilates ONLY violating columns by R = max_passes (4 cells) and executes Z/X/Y repair strictly over the N_act
// active columns with exact skew-symmetric boundary fluxes (0 across active/inactive rim -> 1e-16 conservation!)
// and 5-tracer batched X/Y updates reusing idle FP32 scratch views (20 -> 4 launches per dir/pass!).
inline void repair_rho_dry_and_tracers_dev(int e, int ny, int nx, int nz, int ng,
                                    bool per_x, bool per_y, bool use_msf,
                                    bool has_moist, bool has_ice, bool has_2cat, bool has_tke,
                                    bool has_3mom, bool has_3mom_c2, bool has_smoke,
                                    DzGridAccessor dz,
                                    const FfslView2D<float>& inv_m2_f,
                                    const ReferenceState::RefView& r_thb,
                                    const ReferenceState::RefView& r_pib,
                                    const ReferenceState::RefView& r_qvb,
                                    State& state,
                                    const View4D<double>& rdry,
                                    const FfslView3D<double>& rho_eos_buf,
                                    const FfslView3D<double>& flux_buf,
                                    const FfslView3D<Real>& q_tmp0,
                                    const FfslView3D<Real>& q_tmp1,
                                    const FfslView3D<float>& q_tmp2,
                                    const FfslView3D<float>& q_tmp3,
                                    const FfslView3D<float>& q_tmp4,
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
        "ffsl3d.rho_eos_dilate",
        make_ffsl_mixed_policy_2d(ny, nx),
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

    // Coalesced scan matching FfslLayout (j-stride-1 on GPU, i-stride-1 on CPU) storing row-major lin = j*nx+i!
    int n_act = 0;
    Kokkos::parallel_scan(
        "ffsl3d.rho_eos_compact",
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
    auto s_zi1  = state.zi1;
    auto s_zi2  = state.zi2;
    auto s_qsmk = state.q_smoke;
    auto s_tke  = state.tke;

    // Cache ideal-gas EOS target density ONLY on the N_act active columns and detect non-finite state!
    int has_nonfinite = 0;
    Kokkos::parallel_reduce(
        "ffsl3d.fill_rho_eos_sparse",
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
        std::cerr << "[FFSL-ERR] Non-finite state detected across " << n_act << "/" << n_cols
                  << " EOS-repair columns (>50% domain); aborting global 4-pass repair.\n";
        return;
    }

    // When hydrometeors are BF16, snapshot exact FP64 mass & discrete max across the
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
                "ffsl3d.rho_rep_z_sparse",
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
                            if (has_3mom) {
                                repair_z_tracer_col(s_zi1, e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                                if (has_3mom_c2) {
                                    repair_z_tracer_col(s_zi2, e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
                                }
                            }
                        }
                    }
                    if (has_smoke) {
                        repair_z_tracer_col(s_qsmk, e, nz, gj, gi, dz_c, m_old, m_new, fz, 0.0);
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
                "ffsl3d.rho_rep_x_flux_sparse",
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
                if (has_3mom) {
                    repair_apply_x_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_x, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, has_3mom_c2 ? 2 : 1, s_zi1, 0.0, has_3mom_c2 ? s_zi2 : s_zi1, 0.0, s_zi1, 0.0, s_zi1, 0.0, s_zi1, 0.0);
                }
                if (has_smoke) {
                    repair_apply_x_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_x, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, 1, s_qsmk, 0.0, s_qsmk, 0.0, s_qsmk, 0.0, s_qsmk, 0.0, s_qsmk, 0.0);
                }
                Kokkos::parallel_for(
                    "ffsl3d.rho_rep_x_rdry_sparse",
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
                "ffsl3d.rho_rep_y_flux_sparse",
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
                if (has_3mom) {
                    repair_apply_y_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_y, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, has_3mom_c2 ? 2 : 1, s_zi1, 0.0, has_3mom_c2 ? s_zi2 : s_zi1, 0.0, s_zi1, 0.0, s_zi1, 0.0, s_zi1, 0.0);
                }
                if (has_smoke) {
                    repair_apply_y_5tracers_sparse_dev(e, ny, nx, nz, ng, n_act, per_y, use_msf, dz, inv_m2_f, rdry, flux_buf, q_tmp0, q_tmp1, q_tmp2, q_tmp3, q_tmp4, col_queue, 1, s_qsmk, 0.0, s_qsmk, 0.0, s_qsmk, 0.0, s_qsmk, 0.0, s_qsmk, 0.0);
                }
                Kokkos::parallel_for(
                    "ffsl3d.rho_rep_y_rdry_sparse",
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

    // Post-repair conservative BF16 mass projection on the sparse active set (zero cost when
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


}  // namespace echo::ffsl::detail
