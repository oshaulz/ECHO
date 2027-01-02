#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_3d_line_ops.hpp"

namespace echo::ffsl {

using namespace detail;

void Ffsl3DDycore::step_member_implicit_solve(State& state, int e, double dt, bool compute_res) {
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;
    const bool per_x = (grid_.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid_.cfg.bc_y == BoundaryType::Periodic);

    const double alpha    = gcfg_.alpha_si;
    const double beta     = 1.0 - alpha;
    const double adt      = alpha * dt;
    const double dt_half  = 0.5 * dt;
    const double n2_floor = ffsl_shb_n2_floor(dt, alpha);
    const double inv_dx   = 1.0 / grid_.cfg.dx;
    const double inv_dy   = 1.0 / grid_.cfg.dy;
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

    const bool chk_nan = check_nan_enabled();
    const int chk_step = step_counter_ + 1;
    const int chk_ne   = grid_.cfg.n_ens;

    auto& prof = ffsl_profiler();
    const bool prof_on = prof.enabled;
    std::chrono::steady_clock::time_point t_lap;
    if (prof_on) {
        Kokkos::fence();
        t_lap = std::chrono::steady_clock::now();
    }

    // -------------------------------------------------------------------------
    // Helmholtz RHS assembly: bank-free 32x33 SRAM transpose, arrival-point alpha terms,
    // 1D flat-column LUT, FP32 inner math, and fused weak-form divergence.
    // -------------------------------------------------------------------------
    auto rhs_v   = rhs_;
    auto gz_phin = helm_.s_gz;  // Holds shared grad_z(phi^n) on non-flat cols from explicit FFSL advection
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

    // Arrival-point alpha terms for (u_adv_, v_adv_) — stateless (k, ty, tx) 32x32 GPU SRAM transpose.
    //      Zero [4]-element carry arrays -> ~35 regs/thread, 0 local-memory spills, 75-100% SM90 occupancy!
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    {
        const bool need_uv_sram = has_cor || use_msf;
        const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const size_t shmem_33a =
            FfslScratchF2D::shmem_size(FFSL_TRANS_TILE + 1, FFSL_TRANS_PAD + 1) +
            (need_uv_sram ? 2u * FfslScratchF2D::shmem_size(FFSL_TRANS_TILE + 1, FFSL_TRANS_PAD + 1) : 0u);
        Kokkos::parallel_for(
            "ffsl3d.provisional_uv_sram",
            make_ffsl_trans_team_policy(nz * nty * ntx, shmem_33a),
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
                if (need_uv_sram) {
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
                    if (need_uv_sram) {
                        const int gi_u = ng + ((li < icnt) ? (i0 + li) : (i0 + icnt));
                        const int gj_v = ng + ((lj < jcnt) ? (j0 + lj) : (j0 + jcnt));
                        s_u_t(lj, li) = static_cast<float>(s_u(e, k, gj, gi_u));
                        s_v_t(lj, li) = static_cast<float>(s_v(e, k, gj_v, gi));
                    }
                });
                team.team_barrier();

                // Coalesced j-stride-1 compute & writeback into FfslLayout u_a / v_a!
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
                        if (has_cor || use_msf) {
                            const float v_at_u = 0.25f * (s_v_t(lj, li) + s_v_t(lj + 1, li) +
                                                          s_v_t(lj, li + 1) + s_v_t(lj + 1, li + 1));
                            if (has_cor) {
                                const float f_u = static_cast<float>(0.5 * (cor(j, i) + cor(j, ip)));
                                cor_u = f_u * v_at_u;
                            }
                            if (use_msf) {
                                double dm_dx_u = 0.0, dm_dy_u = 0.0;
                                msf_grad_face_x(m2d, true, j, i, ip, ny, per_y, inv_dx, inv_dy, dm_dx_u, dm_dy_u);
                                const float u_cur = s_u_t(lj, li + 1);
                                cor_u += v_at_u * (u_cur * static_cast<float>(dm_dy_u) - v_at_u * static_cast<float>(dm_dx_u));
                            }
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
                        if (has_cor || use_msf) {
                            const float u_at_v = 0.25f * (s_u_t(lj, li) + s_u_t(lj, li + 1) +
                                                          s_u_t(lj + 1, li) + s_u_t(lj + 1, li + 1));
                            if (has_cor) {
                                const float f_v = static_cast<float>(0.5 * (cor(j, i) + cor(jp, i)));
                                cor_v = -f_v * u_at_v;
                            }
                            if (use_msf) {
                                double dm_dx_v = 0.0, dm_dy_v = 0.0;
                                msf_grad_face_y(m2d, true, j, jp, i, nx, per_x, inv_dx, inv_dy, dm_dx_v, dm_dy_v);
                                const float v_cur = s_v_t(lj + 1, li);
                                cor_v -= u_at_v * (u_at_v * static_cast<float>(dm_dy_v) - v_cur * static_cast<float>(dm_dx_v));
                            }
                        }
                        const float m_n = msf_face_y_f32(m2d, use_msf, j, jp, i);
                        v_a(j + 1, i, k) = static_cast<Real>(
                            static_cast<float>(v_a(j + 1, i, k)) + adt_f * (cor_v - m_n * thv_f * dphi_dy));
                    }
                });
            });
    }

    // Arrival-point alpha terms for (w_buf_, thp_buf_) — 16x16 1-col/thread GPU SRAM transpose.
    //      Zero [4]-element arrays -> 5.4 KB SMEM (vs 32 KB), ~55 regs/thread (0 spills), 4x more blocks!
    // Terrain-slip-exact excess-stratification local BE: centers excess BE/CN splitting around w_kin (om_dep = w_dep - w_kin)
    //      and clamps dw_sup_face to [-dzm, +dzm], preventing steep-terrain inversion blowups!
    if (nz > 1) {
        const int ntx16 = (nx + TILE_N - 1) / TILE_N;
        const int nty16 = (ny + TILE_N - 1) / TILE_N;
        const size_t shmem_33b =
            (3u + (has_moist ? 3u : 0u)) * FfslScratchF2D::shmem_size(TILE_N, TILE_N + 1);
        Kokkos::parallel_for(
            "ffsl3d.provisional_w_thp_sram",
            make_ffsl_trans_team_policy(nty16 * ntx16, shmem_33b),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int tx   = team.league_rank() % ntx16;
                const int ty   = team.league_rank() / ntx16;
                const int j0   = ty * TILE_N;
                const int i0   = tx * TILE_N;
                const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
                const int icnt = Kokkos::min(int(TILE_N), nx - i0);
                (void)jcnt; (void)icnt;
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
                            const float fw_arr_raw     = -thvm * dphi_dz + g_f * ((thvpd_m - thvm * qcond) / Kokkos::max(100.0f, thvm + thvpd_m));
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
                                w_dep_k + adt_f * (fw_arr_raw + g_f * (dth_moist_pred / Kokkos::max(100.0f, thvm + thvpd_m)) + n2_ex_sup_face * dw_sup_face));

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
                            const float fw_arr_raw     = -thvm * dphi_dz + g_f * ((thvpd_m - thvm * qcond) / Kokkos::max(100.0f, thvm + thvpd_m));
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
                                w_dep_k + adt_f * (fw_arr_raw + g_f * (dth_moist_pred / Kokkos::max(100.0f, thvm + thvpd_m)) + n2_ex_sup_face * dw_sup_face));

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
        "ffsl3d.provisional_uv_inplace",
        make_ffsl_mixed_policy_2d(ny, nx),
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
            double dm_dx_u_d = 0.0, dm_dy_u_d = 0.0, dm_dx_v_d = 0.0, dm_dy_v_d = 0.0;
            if (use_msf && act_x) msf_grad_face_x(m2d, true, j, i, ip, ny, per_y, inv_dx, inv_dy, dm_dx_u_d, dm_dy_u_d);
            if (use_msf && act_y) msf_grad_face_y(m2d, true, j, jp, i, nx, per_x, inv_dx, inv_dy, dm_dx_v_d, dm_dy_v_d);
            const float dm_dx_u_f = static_cast<float>(dm_dx_u_d);
            const float dm_dy_u_f = static_cast<float>(dm_dy_u_d);
            const float dm_dx_v_f = static_cast<float>(dm_dx_v_d);
            const float dm_dy_v_f = static_cast<float>(dm_dy_v_d);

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
                    if (has_cor || use_msf) {
                        const float v_at_u = 0.25f * (static_cast<float>(s_v(e, k, gj, gi)) +
                                                      static_cast<float>(s_v(e, k, gj + 1, gi)) +
                                                      static_cast<float>(s_v(e, k, gj, gip)) +
                                                      static_cast<float>(s_v(e, k, gj + 1, gip)));
                        if (has_cor) cor_u = f_u * v_at_u;
                        if (use_msf) {
                            const float u_cur = static_cast<float>(s_u(e, k, gj, gi + 1));
                            cor_u += v_at_u * (u_cur * dm_dy_u_f - v_at_u * dm_dx_u_f);
                        }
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
                    if (has_cor || use_msf) {
                        const float u_at_v = 0.25f * (static_cast<float>(s_u(e, k, gj, gi)) +
                                                      static_cast<float>(s_u(e, k, gj, gi + 1)) +
                                                      static_cast<float>(s_u(e, k, gjp, gi)) +
                                                      static_cast<float>(s_u(e, k, gjp, gi + 1)));
                        if (has_cor) cor_v = -f_v * u_at_v;
                        if (use_msf) {
                            const float v_cur = static_cast<float>(s_v(e, k, gj + 1, gi));
                            cor_v -= u_at_v * (u_at_v * dm_dy_v_f - v_cur * dm_dx_v_f);
                        }
                    }
                    v_a(j + 1, i, k) = static_cast<Real>(
                        static_cast<float>(v_a(j + 1, i, k)) + adt_f * (cor_v - m_n * thv_f * dphi_dy));
                }
            }
        });
    if (nz > 1) {
        Kokkos::parallel_for(
            "ffsl3d.provisional_w_thp_inplace",
            make_ffsl_mixed_policy_2d(ny, nx),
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
                    const float fw_arr_raw     = -thvm * dphi_dz + g_f * ((thvpd_m - thvm * qcond) / Kokkos::max(100.0f, thvm + thvpd_m));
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
                        w_dep_k + adt_f * (fw_arr_raw + g_f * (dth_moist_pred / Kokkos::max(100.0f, thvm + thvpd_m)) + n2_ex_sup_face * dw_sup_face));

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

    // Fused on-the-fly weak-form divergence + grad_z_adj + deferred diabatic thermal expansion
    // -> direct Helmholtz RHS assignment (16x16 1-col/thread GPU SRAM transpose, 2.18 KB SMEM;
    // dphi_diab_ is already advected inside phi_a during thermo advection, so zero extra 3D read here).
    const double inv_a2dt = 1.0 / (alpha * alpha * dt);
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    {
        const int ntx16 = (nx + TILE_N - 1) / TILE_N;
        const int nty16 = (ny + TILE_N - 1) / TILE_N;
        const size_t shmem_34 = FfslScratchD2D::shmem_size(TILE_N, TILE_N + 1);
        Kokkos::parallel_for(
            "ffsl3d.fused_weak_div_rhs_sram",
            make_ffsl_trans_team_policy(nty16 * ntx16, shmem_34),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int tx   = team.league_rank() % ntx16;
                const int ty   = team.league_rank() / ntx16;
                const int j0   = ty * TILE_N;
                const int i0   = tx * TILE_N;
                const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
                const int icnt = Kokkos::min(int(TILE_N), nx - i0);
                (void)jcnt; (void)icnt;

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
        "ffsl3d.fused_weak_div_rhs",
        make_ffsl_mixed_policy_2d(ny, nx),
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
    // Helmholtz solve: Solve H_SLEVE * dphi = rhs via Zero-Allreduce Fused Chebyshev
    //         Passes idle phi_adv_ as zero-VRAM local-mode buffer and retains
    // grad_z(dphi) in helm_.s_gz is reused by semi-implicit back-substitution (eliminates apply_grad_z)
    // -------------------------------------------------------------------------
    double rel_res = 0.0;
    int iters_used = gcfg_.cheb_outer_iters;
    if (use_pcg_reference_) {
        rel_res = helm_.solve_pcg_fp64(rhs_v, dphi_, 24, 1.0e-10, false, &iters_used);
        helm_.apply_grad_z(dphi_, helm_.s_gz);
    } else {
        // Alias dead dphi_diab_ slice as ext_r32 (-1.83 GiB NA VRAM; consumed in thermo advection, unused until tracer transport).
        FfslView3D<float> ext_r32;
        if (dphi_diab_.size() > 0 && sizeof(Real) == sizeof(float)) {
            ext_r32 = FfslView3D<float>(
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
            std::cerr << "[FFSL-ERR] Non-finite Helmholtz residual at step=" << (step_counter_ + 1)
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
    // Semi-implicit back-substitution: Bank-Free 32x33 SRAM Transpose Back-Substitution for (pi', u, v, w, theta')
    //         + 1D Flat-Col LUT + FP32 Inner Math + 1-Word Device Flag (replaces parallel_reduce!)
    // -------------------------------------------------------------------------
    auto dphi_v = dphi_;
    auto gz     = helm_.s_gz;
    auto d_dyn5 = d_dyn_flags_;
    auto col_q5 = wet_col_queue_;
    const double inv_cp_d = 1.0 / phys::cp;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    {
        const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const size_t shmem_5a = 3u * FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
        Kokkos::parallel_for(
            "ffsl3d.backsub_uv_pi_sram",
            make_ffsl_trans_team_policy(nz * nty * ntx, shmem_5a),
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
        "ffsl3d.backsub_uv_pi",
        make_ffsl_mixed_policy_2d(ny, nx),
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
        "ffsl3d.uv_bdry_faces",
        make_ffsl_policy_2d(ny, nz),
        KOKKOS_LAMBDA(int j, int k) {
            if (j == 0 && k == 0) d_dyn5(2) = 0;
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
        "ffsl3d.v_bdry_faces",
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
            "ffsl3d.backsub_w_thp_sram",
            make_ffsl_trans_team_policy(nty16 * ntx16, shmem_5b),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                const int tx   = team.league_rank() % ntx16;
                const int ty   = team.league_rank() / ntx16;
                const int j0   = ty * TILE_N;
                const int i0   = tx * TILE_N;
                const int jcnt = Kokkos::min(int(TILE_N), ny - j0);
                const int icnt = Kokkos::min(int(TILE_N), nx - i0);
                (void)jcnt; (void)icnt;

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

                    if (ok_g) {
                        if (y_tol_prev > y_tol_max) col_ok = 0u;
                        col_flags_s5(jg * nx + ig) = (col_ok != 0u) ? static_cast<uint8_t>(0u) : static_cast<uint8_t>(1u);
                        if (col_ok == 0u) {
                            const int pos = Kokkos::atomic_fetch_add(&d_dyn5(2), 1);
                            col_q5(pos) = jg * nx + ig;
                        }
                    }
                } else {
                    Kokkos::parallel_for(
                        Kokkos::TeamThreadRange(team, TILE_N * TILE_N),
                        [&](int idx) {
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
                            if (!col_ok) {
                                const int pos = Kokkos::atomic_fetch_add(&d_dyn5(2), 1);
                                col_q5(pos) = j * nx + i;
                            }
                        });
                }
            });
    }
#else
    Kokkos::parallel_for(
        "ffsl3d.backsub_w_thp",
        make_ffsl_mixed_policy_2d(ny, nx),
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
                    // Terrain-slip-preserving excess-stratification local BE 2x2 Backward Euler (> ~23 K/km):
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
            if (!col_ok) {
                const int pos = Kokkos::atomic_fetch_add(&d_dyn5(2), 1);
                col_q5(pos) = j * nx + i;
            }
        });
#endif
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
}

}  // namespace echo::ffsl
