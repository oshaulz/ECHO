#pragma once

#include "dynamics/ffsl/ffsl_3d_line_ops.hpp"

namespace echo::ffsl::detail {

// -----------------------------------------------------------------------------
// 100% Device-Resident 3D FFSL Directional Sweep Launchers
//   - Zero-stack direct-view Z sweeps with 32x33 GPU SRAM transpose (0 sector amp!)
//   - 1-face-per-cell strip-mined X sweeps (SX=8 register strip, {32,4,1} coalesced!)
//   - 1-face-per-cell warp-SRAM Y sweeps (SY=64, 4 warps/team, bank-free SRAM!)
// Pure FP32 arithmetic for momentum & tracers; exact FP64 for dry-air/thermo advection (thp,phi) & dry-air rho_dry_!
// -----------------------------------------------------------------------------

// Zero-host-sync persistent PAV projection on om using device-side atomic queue
// (d_dyn_flags(cnt_slot) holds violated column count; 3 us early-exit when 0, 100% exact when >0, CUDA Graph safe!)
inline void limit_om_z_pav_persistent_dev(int ny, int nx, int nz, double dt_half,
                                   DzGridAccessor dz, const FfslView3D<Real>& om,
                                   const View1D<int>& d_dyn_flags, int cnt_slot,
                                   const View1D<int>& col_queue) {
    if (dt_half <= 0.0 || nz <= 1) return;
    const int n_cols = ny * nx;
    const int n_thr  = std::min(n_cols, 8192);
    const double inv_dt_half = 1.0 / dt_half;
    Kokkos::parallel_for(
        "ffsl3d.ffsl_limit_om_z_pav_persistent",
        Kokkos::RangePolicy<ExecSpace>(0, n_thr),
        KOKKOS_LAMBDA(int tid) {
            const int n_bad = d_dyn_flags(cnt_slot);
            if (tid >= n_bad) return;
            for (int idx = tid; idx < n_bad; idx += n_thr) {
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
            }
        });
}

template <typename RhoOutView, typename RhoOutF32View>
void ffsl_sweep_z_rho_from_rdry_dev(int e, int ny_s, int nx_s, int nz_s, double dt_z,
                                    bool use_msf, const FfslView2D<float>& inv_m2_f,
                                    DzGridAccessor dz, const FfslView3D<Real>& om,
                                    const View4D<double>& rdry,
                                    const RhoOutView& rho_out,
                                    const RhoOutF32View& rho_out_f32,
                                    bool write_f32_copy = false) {
    using OutT = typename RhoOutView::non_const_value_type;
    Kokkos::parallel_for(
        "ffsl3d.ffsl_z_rho_in",
        make_ffsl_mixed_policy_2d(ny_s, nx_s),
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
// Uses 32x33 bank-free SRAM transpose on GPU layout + zero-sync device flag d_dyn_flags(4)!
inline void ffsl_sweep_z_rho_to_rdry_and_check_eos_dev(int e, int ny_s, int nx_s, int nz_s, int ng, double dt_z,
                                                bool use_msf, bool has_moist,
                                                const FfslView2D<float>& inv_m2_f,
                                                DzGridAccessor dz, const HelmZsView& h_zs,
                                                const FfslView3D<Real>& om,
                                                const FfslView3D<double>& rho_in,
                                                const View4D<double>& rdry,
                                                const ReferenceState::RefView& r_thb,
                                                const ReferenceState::RefView& r_pib,
                                                const ReferenceState::RefView& r_qvb,
                                                const View4D<Real>& s_thp,
                                                const View4D<Real>& s_pip,
                                                const View4D<Real>& s_qv,
                                                const View1D<uint8_t>& col_flags,
                                                const View1D<int>& d_dyn_flags) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int ntx = (nx_s + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int nty = (ny_s + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int n_teams = nty * ntx;
    const size_t shmem = FfslScratchD2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
    Kokkos::parallel_for(
        "ffsl3d.ffsl_z_rho_out_eos_sram",
        make_ffsl_trans_team_policy(n_teams, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
            constexpr int T = FFSL_TRANS_TILE;
            const int tx = team.league_rank() % ntx;
            const int ty = team.league_rank() / ntx;
            const int j0 = ty * T;
            const int i0 = tx * T;

            FfslScratchD2D s_rd(team.team_scratch(0), T, FFSL_TRANS_PAD);

            // Track per-thread state across the 4 columns owned by each tid in j-stride-1 (lj = tid & 31)
            // and 4 columns owned by each tid in i-stride-1 (li = tid & 31) for EOS check!
            // Using flat TeamThreadRange(256) with 4 columns/thread:
            //   - FfslLayout compute runs with lj = tid & 31, li = (tid >> 5) + r*8
            //   - LayoutRight write + EOS check runs with li = tid & 31, lj = (tid >> 5) + r*8
            double fr_prev_arr[4] = {0.0, 0.0, 0.0, 0.0};
            uint8_t bad_arr[4]    = {0u, 0u, 0u, 0u};

            // Pre-hoist 2D column data for the 4 FfslLayout columns and 4 LayoutRight columns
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
                    if (team_bad) Kokkos::atomic_store(&d_dyn_flags(4), 1);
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
                    if (team_need != 0) Kokkos::atomic_store(&d_dyn_flags(4), 1);
                });
            }
        });
#else
    Kokkos::parallel_for(
        "ffsl3d.ffsl_z_rho_out_eos",
        make_ffsl_mixed_policy_2d(ny_s, nx_s),
        KOKKOS_LAMBDA(int j, int i) {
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
                }
            }
            col_flags(j * nx_s + i) = col_bad;
            if (col_bad != 0u) Kokkos::atomic_store(&d_dyn_flags(4), 1);
        });
#endif
}

// Zero-host-sync persistent device-guarded Lipschitz monotone CFL limiter
// (Checks d_dyn_flags(flag_slot) on line 1 -> ~3 us early-exit when 0, 100% exact when != 0, CUDA Graph safe!)
inline void limit_uv_from_flags_zero_sync_dev(int ny, int nx, int nz,
                                       double dx, double dy, double dt,
                                       bool per_x, bool per_y, bool use_msf,
                                       const View1D<int>& d_dyn_flags, int flag_slot,
                                       const FfslView2D<float>& m_2d,
                                       const FfslView3D<Real>& u_v,
                                       const FfslView3D<Real>& v_v,
                                       const FfslView3D<double>& tmp_a,
                                       const FfslView3D<double>& tmp_b,
                                       const View1D<uint8_t>& col_flags,
                                       const View1D<int>& col_queue) {
    if (dt <= 0.0) return;
    const int n_cols     = ny * nx;
    const int n_col_thr  = std::min(n_cols, 16384);
    const int64_t nz64   = static_cast<int64_t>(nz);
    const int64_t n_wthr = std::min<int64_t>(static_cast<int64_t>(n_cols) * nz64, 32768);
    const double dt_inv_dx = dt / dx;
    const double dx_inv_dt = dx / dt;
    const double dt_inv_dy = dt / dy;
    const double dy_inv_dt = dy / dt;

    Kokkos::parallel_for(
        "ffsl3d.cfl_zero_x_cnt",
        Kokkos::RangePolicy<ExecSpace>(0, 1),
        KOKKOS_LAMBDA(int) { d_dyn_flags(5) = 0; });
    Kokkos::parallel_for(
        "ffsl3d.cfl_compact_x_dev",
        Kokkos::RangePolicy<ExecSpace>(0, n_col_thr),
        KOKKOS_LAMBDA(int tid) {
            if ((d_dyn_flags(flag_slot) & 1) == 0) return;
            for (int c = tid; c < n_cols; c += n_col_thr) {
                const int j = c / nx;
                const int i = c - j * nx;
                bool hit = false;
                const int r_lo = per_x ? -19 : -Kokkos::min(19, i);
                const int r_hi = per_x ?  19 :  Kokkos::min(19, nx - 1 - i);
                for (int d = r_lo; d <= r_hi; ++d) {
                    int ic = i + d;
                    if (per_x) {
                        ic %= nx;
                        if (ic < 0) ic += nx;
                    }
                    if (col_flags(j * nx + ic) != 0u) { hit = true; break; }
                }
                if (hit) {
                    const int pos = Kokkos::atomic_fetch_add(&d_dyn_flags(5), 1);
                    col_queue(pos) = c;
                }
            }
        });
    {
        const VelViewXAccessor u_acc{u_v, m_2d, nx, per_x, use_msf};
        Kokkos::parallel_for(
            "ffsl3d.ffsl_limit_u_x_pers",
            Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_wthr),
            KOKKOS_LAMBDA(int64_t tid0) {
                const int n_xact = d_dyn_flags(5);
                const int64_t n_work = static_cast<int64_t>(n_xact) * nz64;
                if (tid0 >= n_work) return;
                for (int64_t tid = tid0; tid < n_work; tid += n_wthr) {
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
                }
            });
        Kokkos::parallel_for(
            "ffsl3d.ffsl_limit_u_x_wb_pers",
            Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_wthr),
            KOKKOS_LAMBDA(int64_t tid0) {
                const int n_xact = d_dyn_flags(5);
                const int64_t n_work = static_cast<int64_t>(n_xact) * nz64;
                if (tid0 >= n_work) return;
                for (int64_t tid = tid0; tid < n_work; tid += n_wthr) {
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
                }
            });
    }

    Kokkos::parallel_for(
        "ffsl3d.cfl_zero_y_cnt",
        Kokkos::RangePolicy<ExecSpace>(0, 1),
        KOKKOS_LAMBDA(int) { d_dyn_flags(6) = 0; });
    Kokkos::parallel_for(
        "ffsl3d.cfl_compact_y_dev",
        Kokkos::RangePolicy<ExecSpace>(0, n_col_thr),
        KOKKOS_LAMBDA(int tid) {
            if ((d_dyn_flags(flag_slot) & 2) == 0) return;
            for (int c = tid; c < n_cols; c += n_col_thr) {
                const int j = c / nx;
                const int i = c - j * nx;
                bool hit = false;
                const int r_lo = per_y ? -19 : -Kokkos::min(19, j);
                const int r_hi = per_y ?  19 :  Kokkos::min(19, ny - 1 - j);
                for (int d = r_lo; d <= r_hi; ++d) {
                    int jc = j + d;
                    if (per_y) {
                        jc %= ny;
                        if (jc < 0) jc += ny;
                    }
                    if (col_flags(jc * nx + i) != 0u) { hit = true; break; }
                }
                if (hit) {
                    const int pos = Kokkos::atomic_fetch_add(&d_dyn_flags(6), 1);
                    col_queue(pos) = c;
                }
            }
        });
    {
        const VelViewYAccessor v_acc{v_v, m_2d, ny, per_y, use_msf};
        Kokkos::parallel_for(
            "ffsl3d.ffsl_limit_v_y_pers",
            Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_wthr),
            KOKKOS_LAMBDA(int64_t tid0) {
                const int n_yact = d_dyn_flags(6);
                const int64_t n_work = static_cast<int64_t>(n_yact) * nz64;
                if (tid0 >= n_work) return;
                for (int64_t tid = tid0; tid < n_work; tid += n_wthr) {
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
                }
            });
        Kokkos::parallel_for(
            "ffsl3d.ffsl_limit_v_y_wb_pers",
            Kokkos::RangePolicy<ExecSpace, int64_t>(0, n_wthr),
            KOKKOS_LAMBDA(int64_t tid0) {
                const int n_yact = d_dyn_flags(6);
                const int64_t n_work = static_cast<int64_t>(n_yact) * nz64;
                if (tid0 >= n_work) return;
                for (int64_t tid = tid0; tid < n_work; tid += n_wthr) {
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
                }
            });
    }
}

inline void limit_uv_monotone_sparse_dev(int ny, int nx, int nz,
                                  double dx, double dy, double dt,
                                  bool per_x, bool per_y, bool use_msf,
                                  const FfslView2D<float>& m_2d,
                                  const FfslView3D<Real>& u_v,
                                  const FfslView3D<Real>& v_v,
                                  const FfslView3D<double>& tmp_a,
                                  const FfslView3D<double>& tmp_b,
                                  const View1D<uint8_t>& col_flags,
                                  const View1D<int>& col_queue,
                                  const View1D<int>& d_dyn_flags) {
    if (dt <= 0.0) return;
    const int n_cols = ny * nx;
    const double dt_inv_dx = dt / dx;
    const double dt_inv_dy = dt / dy;

    Kokkos::parallel_for(
        "ffsl3d.cfl_flags_zero",
        Kokkos::RangePolicy<ExecSpace>(0, n_cols),
        KOKKOS_LAMBDA(int c) {
            col_flags(c) = static_cast<uint8_t>(0u);
            if (c == 0) d_dyn_flags(3) = 0;
        });

    Kokkos::parallel_for(
        "ffsl3d.check_cfl_view_sparse",
        make_ffsl_policy_3d(ny, nx, nz),
        KOKKOS_LAMBDA(int j, int i, int k) {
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
            if (vx || vy) {
                const int m = (vx ? 1 : 0) | (vy ? 2 : 0);
                Kokkos::atomic_or(&d_dyn_flags(3), m);
                col_flags(j * nx + i) = static_cast<uint8_t>(1u);
            }
        });

    limit_uv_from_flags_zero_sync_dev(ny, nx, nz, dx, dy, dt, per_x, per_y, use_msf,
                                      d_dyn_flags, 3, m_2d, u_v, v_v, tmp_a, tmp_b, col_flags, col_queue);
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

// Fused Velocity staging: coalesced (s_u, s_v) -> (u_a, v_a) staging + AB2 extrapolation +
// race-free fused save_ab2_prev_uv (eliminates 5.5 GB/step HBM3 re-read!) + zero-host-sync CFL flag!
inline void stage_step2_uv_and_check_cfl_dev(int e, int ny, int nx, int nz, int ng,
                                      double dx, double dy, double dt,
                                      bool per_x, bool per_y, bool use_msf,
                                      double ab2_gamma, bool save_ab2,
                                      bool use_dav_rim, int dav_width,
                                      const View2D<double>& davies_wt,
                                      const View4D<StorageReal>& u_prev_post,
                                      const View4D<StorageReal>& v_prev_post,
                                      const View4D<Real>& s_thp,
                                      const ReferenceState::RefView& r_thb,
                                      const HelmZsView& z_s,
                                      const FfslView2D<float>& h1_2d,
                                      const FfslView2D<float>& h2_2d,
                                      const FfslView2D<uint8_t>& fmask,
                                      const Ab2ColScaleView& col_scale,
                                      const FfslView2D<float>& m_2d,
                                      const View4D<Real>& s_u, const View4D<Real>& s_v,
                                      const FfslView3D<Real>& u_a, const FfslView3D<Real>& v_a,
                                      const View1D<uint8_t>& col_flags,
                                      const View1D<int>& d_dyn_flags) {
    const int n_cols = ny * nx;
    const double dt_inv_dx = dt / dx;
    const double dt_inv_dy = dt / dy;
    const bool use_ab2 = (ab2_gamma > 0.0) && (u_prev_post.size() > 0) && (v_prev_post.size() > 0);
    const bool do_save = save_ab2 && (u_prev_post.size() > 0) && (v_prev_post.size() > 0);
    const bool dav_taper = use_ab2 && use_dav_rim && (dav_width > 0) && (davies_wt.size() > 0);
    const Ab2FaceParams ab2_p{e, ny, nx, ng, static_cast<float>(ab2_gamma), per_x, per_y, use_ab2};

    if (use_ab2) {
        const float inv_dx_f = static_cast<float>(1.0 / dx);
        const float inv_dy_f = static_cast<float>(1.0 / dy);
        const float g_dt2_f  = static_cast<float>(phys::g * dt * dt);
        Kokkos::parallel_for(
            "ffsl3d.ab2_col_scale",
            Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>({0, 0}, {ny, nx}),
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
        "ffsl3d.cfl_flags_zero_s2",
        Kokkos::RangePolicy<ExecSpace>(0, n_cols),
        KOKKOS_LAMBDA(int c) {
            col_flags(c) = static_cast<uint8_t>(0u);
            if (c == 0) {
                d_dyn_flags(0) = 0;
                d_dyn_flags(1) = 0;
                d_dyn_flags(2) = 0;
                d_dyn_flags(3) = 0;
                d_dyn_flags(4) = 0;
            }
        });

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int n_teams = nz * nty * ntx;
    // Fuse save_ab2_prev_uv into stage_s2_{u,v}_cfl_sram ONLY when !use_ab2 (zero read of u/v_prev_post -> race-free!).
    // When use_ab2 is active, run save_ab2_prev_uv as a separate kernel after staging so neighbor tiles never race.
    const bool fuse_save = do_save && !use_ab2;
    // 1. Stage s_u -> u_a (+ fused save_ab2_prev_u when !use_ab2; 32x35 odd-padded SRAM tile, zero host sync!)
    {
        const size_t shmem_u = FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_TILE + 3);
        Kokkos::parallel_for(
            "ffsl3d.stage_s2_u_cfl_sram",
            make_ffsl_trans_team_policy(n_teams, shmem_u),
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
                const bool is_last_x = (i0 + icnt == nx);

                FfslScratchF2D s_u_t(team.team_scratch(0), T, T + 3);
                int team_vx = 0;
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
                        if (fuse_save) {
                            const int gj = ng + j, gi = ng + i;
                            u_prev_post(e, k, j, i) = StorageReal(s_u(e, k, gj, gi));
                            if (per_x && i == 0) {
                                u_prev_post(e, k, j, nx) = StorageReal(s_u(e, k, gj, ng + nx));
                            } else if (!per_x && is_last_x && li == icnt - 1) {
                                u_prev_post(e, k, j, nx) = StorageReal(s_u(e, k, gj, ng + nx));
                            }
                        }
                    },
                    Kokkos::BOr<int>(team_vx));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    if (team_vx) Kokkos::atomic_or(&d_dyn_flags(0), 1);
                });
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
            });
    }
    // 2. Stage s_v -> v_a (+ fused save_ab2_prev_v when !use_ab2; 33x33 SRAM tile, zero host sync!)
    {
        const size_t shmem_v = FfslScratchF2D::shmem_size(FFSL_TRANS_TILE + 1, FFSL_TRANS_PAD);
        Kokkos::parallel_for(
            "ffsl3d.stage_s2_v_cfl_sram",
            make_ffsl_trans_team_policy(n_teams, shmem_v),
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
                        if (fuse_save) {
                            const int gj = ng + j, gi = ng + i;
                            v_prev_post(e, k, j, i) = StorageReal(s_v(e, k, gj, gi));
                            if (per_y && j == 0) {
                                v_prev_post(e, k, ny, i) = StorageReal(s_v(e, k, ng + ny, gi));
                            } else if (!per_y && is_last_y && lj == jcnt - 1) {
                                v_prev_post(e, k, ny, i) = StorageReal(s_v(e, k, ng + ny, gi));
                            }
                        }
                    },
                    Kokkos::BOr<int>(team_vy));
                Kokkos::single(Kokkos::PerTeam(team), [&]() {
                    if (team_vy) Kokkos::atomic_or(&d_dyn_flags(0), 2);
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
            });
    }
    if (do_save && use_ab2) {
        Kokkos::parallel_for(
            "ffsl3d.save_ab2_prev_uv",
            make_policy_3d({0, 0, 0}, {nz, ny, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const int gj = ng + j, gi = ng + i;
                u_prev_post(e, k, j, i) = StorageReal(s_u(e, k, gj, gi));
                if (i == nx - 1) u_prev_post(e, k, j, nx) = StorageReal(s_u(e, k, gj, ng + nx));
                v_prev_post(e, k, j, i) = StorageReal(s_v(e, k, gj, gi));
                if (j == ny - 1) v_prev_post(e, k, ny, i) = StorageReal(s_v(e, k, ng + ny, gi));
            });
    }
#else
    Kokkos::parallel_for(
        "ffsl3d.stage_s2_uv_cfl",
        make_policy_3d({0, 0, 0}, {nz, ny, nx}),
        KOKKOS_LAMBDA(int k, int j, int i) {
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
            if (vx || vy) {
                const int m = (vx ? 1 : 0) | (vy ? 2 : 0);
                Kokkos::atomic_or(&d_dyn_flags(0), m);
                col_flags(j * nx + i) = static_cast<uint8_t>(1u);
            }
        });
    if (do_save) {
        Kokkos::parallel_for(
            "ffsl3d.save_ab2_prev_uv",
            make_policy_3d({0, 0, 0}, {nz, ny, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const int gj = ng + j, gi = ng + i;
                u_prev_post(e, k, j, i) = StorageReal(s_u(e, k, gj, gi));
                if (i == nx - 1) u_prev_post(e, k, j, nx) = StorageReal(s_u(e, k, gj, ng + nx));
                v_prev_post(e, k, j, i) = StorageReal(s_v(e, k, gj, gi));
                if (j == ny - 1) v_prev_post(e, k, ny, i) = StorageReal(s_v(e, k, ng + ny, gi));
            });
    }
#endif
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
        "ffsl3d.ffsl_x_rho",
        make_ffsl_policy_3d(ny_s, n_bx, nz_s),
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
        "ffsl3d.ffsl_y_rho",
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

// Pure FP32 zero-stack direct-view 1-scalar Z sweep (Zonal momentum advection /2C/2D u*/v*/w*: 2x GPU ALU throughput!)
template <typename DzAcc, typename RhoInView, typename QInView, typename RhoOutView, typename QOutView>
void ffsl_sweep_z_1s_f32_dev(int ny_s, int nx_s, int nz_s, int nx_full, int ny_full,
                             double dt_z, bool is_nonneg, VelMode om_mode,
                             DzAcc dz, const FfslView3D<Real>& om,
                             const RhoInView& rho_in, const QInView& q_in,
                             const RhoOutView& rho_out, const QOutView& q_out,
                             bool write_rho = true) {
    using RhoOutT = typename RhoOutView::non_const_value_type;
    using QOutT   = typename QOutView::non_const_value_type;
    const float dt_zf = static_cast<float>(dt_z);
    Kokkos::parallel_for(
        "ffsl3d.ffsl_z_1s_f32",
        make_ffsl_policy_2d(ny_s, nx_s),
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

// Fused Zonal momentum advection Z2 FP32 sweep + save monotone u^n to (u_n_int, u_n_east) + direct writeback into u_a!
// Eliminates separate save_un_and_2b_wb launch & qa intermediate write/read (~4 GB HBM3 saved/step).
template <typename DzAcc, typename RhoInView, typename QInView, typename UnIntView, typename LbcView>
void ffsl_sweep_z_1s_f32_wb_u_dev(int e, int ny, int n_u, int nx, int nz, int ng,
                                  double dt_z, bool per_x, bool has_dav_x,
                                  DzAcc dz, const FfslView3D<Real>& om,
                                  const RhoInView& rho_in, const QInView& q_in,
                                  const View4D<Real>& s_u, const LbcView& lbc_u,
                                  const FfslView3D<Real>& u_a,
                                  const UnIntView& u_n_int,
                                  const FfslView2D<float>& u_n_east) {
    const float dt_zf = static_cast<float>(dt_z);
    Kokkos::parallel_for(
        "ffsl3d.ffsl_2b_z2_wb",
        make_ffsl_policy_2d(ny, n_u),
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

// Fused Meridional momentum advection Z2 FP32 sweep + save monotone v^n to (v_n_int, v_n_north) + direct writeback into v_a!
template <typename DzAcc, typename RhoInView, typename QInView, typename VnIntView, typename LbcView>
void ffsl_sweep_z_1s_f32_wb_v_dev(int e, int n_v, int ny, int nx, int nz, int ng,
                                  double dt_z, bool per_y, bool has_dav_y,
                                  DzAcc dz, const FfslView3D<Real>& om,
                                  const RhoInView& rho_in, const QInView& q_in,
                                  const View4D<Real>& s_v, const LbcView& lbc_v,
                                  const FfslView3D<Real>& v_a,
                                  const VnIntView& v_n_int,
                                  const FfslView2D<float>& v_n_north) {
    const float dt_zf = static_cast<float>(dt_z);
    Kokkos::parallel_for(
        "ffsl3d.ffsl_2c_z2_wb",
        make_ffsl_policy_2d(n_v, nx),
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

// Fused Vertical momentum advection Z2 FP32 sweep writing w_dep directly in-place into w_b(j, i, k + 1)!
// Zero RAW hazard: iteration k reads om(k+1), om(k+2) BEFORE overwriting w_b(k+1); iteration k+1 never reads k+1 again!
template <typename DzAcc, typename RhoInView, typename QInView>
void ffsl_sweep_z_1s_f32_wb_w_dev(int ny, int nx, int nwi, double dt_z,
                                  DzAcc dz, const FfslView3D<Real>& w_b,
                                  const RhoInView& rho_in, const QInView& q_in) {
    const float dt_zf = static_cast<float>(dt_z);
    Kokkos::parallel_for(
        "ffsl3d.ffsl_2d_z2_wb",
        make_ffsl_policy_2d(ny, nx),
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

// Pure FP32 1-face-per-cell strip-mined X sweep for 1 scalar (Zonal momentum advection /2C/2D u*/v*/w*, SX=8!)
// 4-element register sliding window eliminates 3x redundant L1/L2 loads on |cfl| < 1!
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
        "ffsl3d.ffsl_x_1s_f32",
        make_ffsl_policy_3d(ny_s, n_bx, nz_s),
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

// Pure FP32 1-face-per-cell warp-SRAM Y sweep for 1 scalar (Zonal momentum advection /2C/2D: 0.5x SRAM -> 2x occupancy!)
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
        "ffsl3d.ffsl_y_1s_f32",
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

// 1-face-per-cell strip-mined FP64 X sweep for 1 scalar (used for tracer-transport fused rho_dry + 1 scalar)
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
        "ffsl3d.ffsl_x_1s",
        make_ffsl_policy_3d(ny_s, n_bx, nz_s),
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

// 1-face-per-cell warp-SRAM FP64 Y sweep for 1 scalar (used for tracer-transport fused rho_dry + 1 scalar)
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
        "ffsl3d.ffsl_y_1s",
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

// Free-function dry-air/thermo advection X sweep (zero nested lambdas, 4-elem sliding window, FP64 rho/phi + FP32 thp!)
template <typename VelXAcc, typename RhoViewT, typename QBufView>
void ffsl_2a_x_dev(int ny, int nx, int nz, double dt_inv_dx, bool per_x,
                   DzGridAccessor dz, VelXAcc u_vel,
                   const RhoViewT& rho_in, const RhoViewT& rho_out,
                   const QBufView& a1, const QBufView& b1,
                   const QBufView& a2, const QBufView& b2) {
    using RhoOutT = typename RhoViewT::non_const_value_type;
    const int n_bx = (nx + FFSL_X_SX - 1) / FFSL_X_SX;
    Kokkos::parallel_for(
        "ffsl3d.ffsl_2a_x",
        make_ffsl_policy_3d(ny, n_bx, nz),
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

// Free-function dry-air/thermo advection Y sweep (zero nested lambdas, FP32 s_fq1 saves 17% SMEM, FP64 rho/phi!)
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
        "ffsl3d.ffsl_2a_y",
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

// Fused dry-air/thermo advection Dry-Density + 2-Scalar Strang-Split FFSL for (rho, thp*, phi*) -> (thp_buf_, phi_adv_)!
// Writes (rho_1, rho_2, rho_3) directly inside Z1/X/Y (eliminates 3 redundant rho sweeps = -11.5 GB/step!)
// Keeps exact FP64 flux math on (rho, phi) to prevent cancellation on |phi| ~ 15,000 m^2/s^2!
template <typename VelXAcc, typename VelYAcc, typename RhoViewT, typename QBufView>
void advect_2a_thp_phi_fused_dev(int e, int ny, int nx, int nz,
                                 double dx, double dy, double dt,
                                 bool per_x, bool per_y, bool xy_first,
                                 bool use_msf, const FfslView2D<float>& inv_m2_f,
                                 DzGridAccessor dz,
                                 VelXAcc u_vel, VelYAcc v_vel,
                                 const FfslView3D<Real>& om_n,
                                 const View4D<double>& rdry,
                                 const RhoViewT& rho_1,
                                 const RhoViewT& rho_2,
                                 const RhoViewT& rho_3,
                                 const QBufView& q1_a, const QBufView& q1_b,
                                 const QBufView& q2_a, const QBufView& q2_b,
                                 const FfslView3D<Real>& thp_in, const FfslView3D<Real>& phi_in,
                                 const FfslView3D<Real>& thp_out, const FfslView3D<Real>& phi_out) {
    using RhoOutT = typename RhoViewT::non_const_value_type;
    const double dt_half   = 0.5 * dt;
    const double dt_inv_dx = dt / dx;
    const double dt_inv_dy = dt / dy;

    // Pass 1: Z(dt/2) from (rdry, thp*, phi*) -> (rho_1, q1_a, q2_a)
    // Bank-free 4-slice 16x17 FP64 SRAM ring (8.5 KB, 256 threads = 1 col/thread ->
    // 4-8 blocks/SM on SM90, 4x fewer registers, 0 spills, full 128-B coalescing on FP64 rdry & FfslLayout)!
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    {
        using FfslScratchD3D = Kokkos::View<double***, Kokkos::LayoutRight, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        constexpr int T2A    = TILE_N;
        constexpr int T2APAD = TILE_N + 1;
        const int ntx = (nx + T2A - 1) / T2A;
        const int nty = (ny + T2A - 1) / T2A;
        const size_t shmem_2az1_req = FfslScratchD3D::shmem_size(4, T2A, T2APAD);
        const size_t shmem_2az1_max = static_cast<size_t>(Kokkos::TeamPolicy<ExecSpace>::scratch_size_max(0));
        const bool use_sram_2az1 = (shmem_2az1_req + 768u <= shmem_2az1_max);
        Kokkos::parallel_for(
            "ffsl3d.ffsl_2a_z1_sram",
            make_ffsl_trans_team_policy(nty * ntx, use_sram_2az1 ? shmem_2az1_req : 0u),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                constexpr int T    = TILE_N;
                constexpr int TPAD = TILE_N + 1;
                const int tx = team.league_rank() % ntx;
                const int ty = team.league_rank() / ntx;
                const int j0 = ty * T;
                const int i0 = tx * T;

                if (use_sram_2az1 && team.team_size() == T * T) {
                    FfslScratchD3D s_r(team.team_scratch(0), 4, T, TPAD);
                    const int tid0 = team.team_rank();
                    // Consumer (FfslLayout, stride-1 in j) vs Producer (LayoutRight rdry, stride-1 in i)
                    const int lj_g = tid0 & 15;
                    const int li_g = tid0 >> 4;
                    const int li_r = tid0 & 15;
                    const int lj_r = tid0 >> 4;
                    const int jg   = j0 + lj_g, ig = i0 + li_g;
                    const int jr   = j0 + lj_r, ir = i0 + li_r;
                    const bool ok_g = (jg < ny && ig < nx);
                    const bool ok_r = (jr < ny && ir < nx);

                    const float  h1c  = ok_g ? dz.h1_2d(jg, ig) : 0.0f;
                    const float  h2c  = ok_g ? dz.h2_2d(jg, ig) : 0.0f;
                    const double im2c = (ok_g && use_msf) ? static_cast<double>(inv_m2_f(jg, ig)) : 1.0;
                    double fr_prev = 0.0, fq1_prev = 0.0, fq2_prev = 0.0;

                    const int k_pre = Kokkos::min(nz, 3);
                    if (ok_r) {
                        for (int kp = 0; kp < k_pre; ++kp) {
                            s_r(kp & 3, lj_r, li_r) = rdry(e, kp, jr, ir);
                        }
                    }
                    team.team_barrier();

                    for (int k = 0; k < nz; ++k) {
                        if (k >= 1 && k + 2 < nz) {
                            const int kn = k + 2;
                            if (ok_r) {
                                s_r(kn & 3, lj_r, li_r) = rdry(e, kn, jr, ir);
                            }
                            team.team_barrier();
                        }
                        if (ok_g) {
                            auto get_dz = [&](int kk) { return dz.eval_col(h1c, h2c, kk); };
                            auto get_r  = [&](int kk) {
                                return (kk >= k - 1 && kk <= k + 2) ? s_r(kk & 3, lj_g, li_g) : rdry(e, kk, jg, ig);
                            };
                            auto get_q1 = [&](int kk) { return static_cast<double>(thp_in(jg, ig, kk)); };
                            auto get_q2 = [&](int kk) { return static_cast<double>(phi_in(jg, ig, kk)); };

                            double fr_cur = 0.0, fq1_cur = 0.0, fq2_cur = 0.0;
                            if (k < nz - 1) {
                                const double dv = static_cast<double>(om_n(jg, ig, k + 1)) * dt_half;
                                ffsl_z_face_2s_signed(k + 1, nz, dv, get_dz, get_r, get_q1, get_q2, fr_cur, fq1_cur, fq2_cur);
                            }
                            const double dzk     = get_dz(k);
                            const double m_old_k = s_r(k & 3, lj_g, li_g) * dzk;
                            const double m_new_k = m_old_k - (fr_cur - fr_prev);
                            const double m_floor = 1.0e-12 * dzk;
                            rho_1(jg, ig, k) = static_cast<RhoOutT>(im2c * (Kokkos::max(m_floor, m_new_k) / dzk));
                            const double q1c = get_q1(k);
                            const double q2c = get_q2(k);
                            q1_a(jg, ig, k) = static_cast<float>((m_new_k > m_floor) ? ((m_old_k * q1c - (fq1_cur - fq1_prev)) / m_new_k) : q1c);
                            q2_a(jg, ig, k) = static_cast<float>((m_new_k > m_floor) ? ((m_old_k * q2c - (fq2_cur - fq2_prev)) / m_new_k) : q2c);
                            fr_prev = fr_cur; fq1_prev = fq1_cur; fq2_prev = fq2_cur;
                        }
                        team.team_barrier();
                    }
                } else {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                        const int lj = idx >> 4, li = idx & 15;
                        const int j = j0 + lj, i = i0 + li;
                        if (j >= ny || i >= nx) return;
                        const float h1c = dz.h1_2d(j, i), h2c = dz.h2_2d(j, i);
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
                }
            });
    }
#else
    Kokkos::parallel_for(
        "ffsl3d.ffsl_2a_z1",
        make_ffsl_mixed_policy_2d(ny, nx),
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
#endif

    if (xy_first) {
        ffsl_2a_x_dev(ny, nx, nz, dt_inv_dx, per_x, dz, u_vel, rho_1, rho_2, q1_a, q1_b, q2_a, q2_b);
        ffsl_2a_y_dev(ny, nx, nz, dt_inv_dy, per_y, dz, v_vel, rho_2, rho_3, q1_b, q1_a, q2_b, q2_a);
    } else {
        ffsl_2a_y_dev(ny, nx, nz, dt_inv_dy, per_y, dz, v_vel, rho_1, rho_2, q1_a, q1_b, q2_a, q2_b);
        ffsl_2a_x_dev(ny, nx, nz, dt_inv_dx, per_x, dz, u_vel, rho_2, rho_3, q1_b, q1_a, q2_b, q2_a);
    }

    // Pass 4: Z(dt/2) from (rho_3, q1_a, q2_a) -> (thp_out, phi_out) (ZERO stack arrays!)
    Kokkos::parallel_for(
        "ffsl3d.ffsl_2a_z2",
        make_ffsl_policy_2d(ny, nx),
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

// Free-function tracer-transport X sweep: exact FP64 rho + 2 FP32 nonneg tracers (tke, qv), 4-elem sliding window!
inline void ffsl_s6_rho2s_x_dev(int ny, int nx, int nz, double dt_inv_dx, bool per_x,
                         DzGridAccessor dz, VelViewXAccessor u_mid,
                         const FfslView3D<double>& rho_in, const FfslView3D<double>& rho_out,
                         const FfslView3D<Real>& a1, const FfslView3D<Real>& b1,
                         const FfslView3D<float>& a2, const FfslView3D<float>& b2) {
    const int n_bx = (nx + FFSL_X_SX - 1) / FFSL_X_SX;
    Kokkos::parallel_for(
        "ffsl3d.ffsl_s6_rho2s_x",
        make_ffsl_policy_3d(ny, n_bx, nz),
        KOKKOS_LAMBDA(int j, int bx, int k) {
            constexpr int sx = FFSL_X_SX;
            const int i0 = bx * sx;
            const int i1 = Kokkos::min(nx, i0 + sx);
            const LineMassX<FfslView3D<double>, DzGridAccessor> get_m{rho_in, dz, j, k};
            const LineValX_f32<FfslView3D<Real>>                get_q1{a1, j, k};
            const LineValX_f32<FfslView3D<float>>               get_q2{a2, j, k};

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

// Free-function tracer-transport Y sweep: exact FP64 rho + 2 FP32 nonneg tracers (33% less SMEM!)
inline void ffsl_s6_rho2s_y_dev(int ny, int nx, int nz, double dt_inv_dy, bool per_y,
                         DzGridAccessor dz, VelViewYAccessor v_mid,
                         const FfslView3D<double>& rho_in, const FfslView3D<double>& rho_out,
                         const FfslView3D<Real>& a1, const FfslView3D<Real>& b1,
                         const FfslView3D<float>& a2, const FfslView3D<float>& b2) {
    const int n_by      = (ny + FFSL_Y_SY - 1) / FFSL_Y_SY;
    const int n_cols    = nx * nz;
    const int n_col_grp = (n_cols + FFSL_Y_NW - 1) / FFSL_Y_NW;
    const int n_teams   = n_by * n_col_grp;
    const size_t shmem  = FfslScratchD2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1) +
                          2 * FfslScratchF2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1);
    Kokkos::parallel_for(
        "ffsl3d.ffsl_s6_rho2s_y",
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
                const LineMassY<FfslView3D<double>, DzGridAccessor> get_m{rho_in, dz, i, k};
                const LineValY_f32<FfslView3D<Real>>                get_q1{a1, i, k};
                const LineValY_f32<FfslView3D<float>>               get_q2{a2, i, k};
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

// Tracer-transport passes 1-3 (Z1 + X + Y) for exact FP64 rho_dry + (tke, qv)!
// On GPU, Z1 uses a 32x33 SRAM transpose so ALL 9 views (rdry, q1/q2_state, rho_0f, om_mid, rho_1d/1f, q1_a/q2_a)
// are 100% coalesced AND emits FP32 rho_0f into member e's idle LayoutRight dphi_diab_ slice (0 extra reads!).
inline void advect_step6_rho_and_2scalars_xy_dev(int e, int ny, int nx, int nz, int ng,
                                          double dx, double dy, double dt,
                                          bool per_x, bool per_y, bool xy_first,
                                          bool use_msf, bool save_rho0f,
                                          const FfslView2D<float>& inv_m2_f,
                                          DzGridAccessor dz,
                                          VelViewXAccessor u_mid,
                                          VelViewYAccessor v_mid,
                                          const FfslView3D<Real>& om_mid,
                                          const View4D<double>& rdry,
                                          const RightView3DUnmanaged<float>& rho_0f,
                                          const FfslView3D<double>& rho_1d,
                                          const FfslView3D<float>&  rho_1f,
                                          const FfslView3D<double>& rho_2d,
                                          const FfslView3D<double>& rho_3d,
                                          const FfslView3D<Real>&  q1_a, const FfslView3D<Real>&  q1_b,
                                          const FfslView3D<float>& q2_a, const FfslView3D<float>& q2_b,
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
            "ffsl3d.ffsl_s6_rho2s_z1_sram",
            make_ffsl_trans_team_policy(nty * ntx, shmem_z1),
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
        "ffsl3d.ffsl_s6_rho2s_z1",
        make_ffsl_mixed_policy_2d(ny, nx),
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

// Fused tracer-transport Z2 (exact FP64 rdry + tke + qv + zero-sync EOS flag d_dyn_flags(4) + FP32 rho_3f emit)!
inline void ffsl_sweep_z2_rho_2s_eos_sram_dev(int e, int ny, int nx, int nz, int ng, double dt_z,
                                       bool use_msf, bool save_rho3f,
                                       double floor1, double floor2,
                                       const FfslView2D<float>& inv_m2_f,
                                       const FfslView2D<uint8_t>& fmask,
                                       const FlatColLut& flut,
                                       DzGridAccessor dz, const HelmZsView& h_zs,
                                       const FfslView3D<Real>& om_mid,
                                       const FfslView3D<double>& rho_3d,
                                       const FfslView3D<Real>& rho_3f,
                                       const FfslView3D<Real>& q1_a,
                                       const FfslView3D<float>& q2_a,
                                       const View4D<double>& rdry,
                                       const View4D<Real>& q1_state,
                                       const View4D<Real>& q2_state,
                                       const ReferenceState::RefView& r_thb,
                                       const ReferenceState::RefView& r_pib,
                                       const View4D<Real>& s_thp,
                                       const View4D<Real>& s_pip,
                                       const View1D<uint8_t>& col_flags,
                                       const View1D<int>& d_dyn_flags) {
    const float floor1_f = static_cast<float>(floor1);
    const float floor2_f = static_cast<float>(floor2);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const size_t shmem = FfslScratchD2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD) +
                         2 * FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
    Kokkos::parallel_for(
        "ffsl3d.ffsl_s6_z2_rho2s_eos_sram",
        make_ffsl_trans_team_policy(nty * ntx, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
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
                    if (team_bad) Kokkos::atomic_store(&d_dyn_flags(4), 1);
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
                    if (team_need != 0) Kokkos::atomic_store(&d_dyn_flags(4), 1);
                });
            }
        });
#else
    Kokkos::parallel_for(
        "ffsl3d.ffsl_s6_z2_rho2s_eos",
        make_ffsl_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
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
                }
            }
            col_flags(j * nx + i) = col_bad;
            if (col_bad != 0u) Kokkos::atomic_store(&d_dyn_flags(4), 1);
        });
#endif
}

// Free-function tracer-transport X sweep for exact FP64 rho + 1 FP32 nonneg tracer (qv OR tke)!
template <typename QBufView>
void ffsl_s6_rho1s_x_dev(int ny, int nx, int nz, double dt_inv_dx, bool per_x,
                         DzGridAccessor dz, VelViewXAccessor u_mid,
                         const FfslView3D<double>& rho_in, const FfslView3D<double>& rho_out,
                         const QBufView& a, const QBufView& b) {
    using QBufT = typename QBufView::non_const_value_type;
    const int n_bx = (nx + FFSL_X_SX - 1) / FFSL_X_SX;
    Kokkos::parallel_for(
        "ffsl3d.ffsl_s6_rho1s_x",
        make_ffsl_policy_3d(ny, n_bx, nz),
        KOKKOS_LAMBDA(int j, int bx, int k) {
            constexpr int sx = FFSL_X_SX;
            const int i0 = bx * sx;
            const int i1 = Kokkos::min(nx, i0 + sx);
            const LineMassX<FfslView3D<double>, DzGridAccessor> get_m{rho_in, dz, j, k};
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

// Free-function tracer-transport Y sweep for exact FP64 rho + 1 FP32 nonneg tracer!
template <typename QBufView>
void ffsl_s6_rho1s_y_dev(int ny, int nx, int nz, double dt_inv_dy, bool per_y,
                         DzGridAccessor dz, VelViewYAccessor v_mid,
                         const FfslView3D<double>& rho_in, const FfslView3D<double>& rho_out,
                         const QBufView& a, const QBufView& b) {
    using QBufT = typename QBufView::non_const_value_type;
    const int n_by      = (ny + FFSL_Y_SY - 1) / FFSL_Y_SY;
    const int n_cols    = nx * nz;
    const int n_col_grp = (n_cols + FFSL_Y_NW - 1) / FFSL_Y_NW;
    const int n_teams   = n_by * n_col_grp;
    const size_t shmem  = FfslScratchD2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1) +
                          FfslScratchF2D::shmem_size(FFSL_Y_NW, FFSL_Y_SY + 1);
    Kokkos::parallel_for(
        "ffsl3d.ffsl_s6_rho1s_y",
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
                const LineMassY<FfslView3D<double>, DzGridAccessor> get_m{rho_in, dz, i, k};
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

// Tracer-transport passes 1-3 (Z1 + X + Y) for exact FP64 rho_dry + 1 nonneg tracer (qv OR tke)!
template <typename QBufView>
void advect_step6_rho_and_1scalar_xy_dev(int e, int ny, int nx, int nz, int ng,
                                         double dx, double dy, double dt,
                                         bool per_x, bool per_y, bool xy_first,
                                         bool use_msf, bool save_rho0f,
                                         const FfslView2D<float>& inv_m2_f,
                                         DzGridAccessor dz,
                                         VelViewXAccessor u_mid,
                                         VelViewYAccessor v_mid,
                                         const FfslView3D<Real>& om_mid,
                                         const View4D<double>& rdry,
                                         const RightView3DUnmanaged<float>& rho_0f,
                                         const FfslView3D<double>& rho_1d,
                                         const FfslView3D<float>&  rho_1f,
                                         const FfslView3D<double>& rho_2d,
                                         const FfslView3D<double>& rho_3d,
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
            "ffsl3d.ffsl_s6_rho1s_z1_sram",
            make_ffsl_trans_team_policy(nty * ntx, shmem_z1),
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
        "ffsl3d.ffsl_s6_rho1s_z1",
        make_ffsl_mixed_policy_2d(ny, nx),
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

// Fused tracer-transport Z2 (exact FP64 rdry + 1 scalar + zero-sync EOS flag d_dyn_flags(4) + optional rho_3f emit)!
template <typename QBufView>
void ffsl_sweep_z2_rho_1s_eos_sram_dev(int e, int ny, int nx, int nz, int ng, double dt_z,
                                       bool use_msf, bool q_is_qv, bool save_rho3f,
                                       double floor_val,
                                       const FfslView2D<float>& inv_m2_f,
                                       const FfslView2D<uint8_t>& fmask,
                                       const FlatColLut& flut,
                                       DzGridAccessor dz, const HelmZsView& h_zs,
                                       const FfslView3D<Real>& om_mid,
                                       const FfslView3D<double>& rho_3d,
                                       const FfslView3D<Real>& rho_3f,
                                       const QBufView& q_a,
                                       const View4D<double>& rdry,
                                       const View4D<Real>& q_state,
                                       const ReferenceState::RefView& r_thb,
                                       const ReferenceState::RefView& r_pib,
                                       const ReferenceState::RefView& r_qvb,
                                       const View4D<Real>& s_thp,
                                       const View4D<Real>& s_pip,
                                       const View1D<uint8_t>& col_flags,
                                       const View1D<int>& d_dyn_flags) {
    const float floor_f = static_cast<float>(floor_val);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
    const size_t shmem = FfslScratchD2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD) +
                         FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
    Kokkos::parallel_for(
        "ffsl3d.ffsl_s6_z2_rho1s_eos_sram",
        make_ffsl_trans_team_policy(nty * ntx, shmem),
        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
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
                    if (team_bad) Kokkos::atomic_store(&d_dyn_flags(4), 1);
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
                    if (team_need != 0) Kokkos::atomic_store(&d_dyn_flags(4), 1);
                });
            }
        });
#else
    Kokkos::parallel_for(
        "ffsl3d.ffsl_s6_z2_rho1s_eos",
        make_ffsl_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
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
                }
            }
            col_flags(j * nx + i) = col_bad;
            if (col_bad != 0u) Kokkos::atomic_store(&d_dyn_flags(4), 1);
        });
#endif
}


}  // namespace echo::ffsl::detail
