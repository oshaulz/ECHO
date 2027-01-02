#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_3d_hydro_tiled.hpp"
#include "dynamics/ffsl/ffsl_3d_repair.hpp"

#include <algorithm>
#include <cstdlib>
#include <memory>

namespace echo::ffsl {

using namespace detail;

void Ffsl3DDycore::step_member_dynamics(State& state, int e, double dt, bool compute_res, double ab2_gamma) {
#if defined(KOKKOS_ENABLE_CUDA)
    static const bool dyn_graph_enabled = []() {
        const char* env = std::getenv("ECHO_FFSL_NO_DYN_GRAPH");
        if (env == nullptr) env = std::getenv("ECHO_GALE_NO_DYN_GRAPH");  // legacy alias
        return !(env && env[0] == '1');
    }();
    const bool chk_nan = check_nan_enabled();
    const bool prof_on = ffsl_profiler().enabled;
    const bool xy_first = ((step_counter_ & 1) == 0);
    const bool helm_warm_ok = (!gcfg_.helm_warm_start) || (grid_.cfg.n_ens > 1) || helm_.helm_warm_ready();
    const bool can_graph = dyn_graph_enabled && dyn_graph_cache_ && !dyn_graph_cache_->disabled &&
                           !compute_res && !chk_nan && !use_pcg_reference_ && !prof_on &&
                           fp16_local_modes_ && helm_warm_ok;
    if (can_graph) {
        cudaStream_t stream = ExecSpace().cuda_stream();
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool already_capturing =
            (stream != nullptr) &&
            (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess) &&
            (cap_st != cudaStreamCaptureStatusNone);
        if (stream != nullptr && !already_capturing) {
            const size_t slot_idx = static_cast<size_t>(e) * 2u + (xy_first ? 1u : 0u);
            const size_t need_slots = static_cast<size_t>(std::max(grid_.cfg.n_ens, e + 1)) * 2u;
            if (dyn_graph_cache_->slots.size() < need_slots) {
                dyn_graph_cache_->slots.resize(need_slots);
            }
            if (!dyn_graph_cache_->slots[slot_idx]) {
                dyn_graph_cache_->slots[slot_idx] = std::make_unique<DynCudaGraphCache::Slot>();
            }
            auto& sl = *dyn_graph_cache_->slots[slot_idx];
            const bool has_diab = mcfg_.enable_surface || mcfg_.enable_pbl_tke ||
                                  mcfg_.enable_radiation || mcfg_.enable_microphysics ||
                                  mcfg_.enable_spectral_nudging;
            const bool use_diab = has_diab && dphi_diab_pending_ && (dphi_diab_.size() > 0);
            const bool use_qcm  = mcfg_.enable_microphysics && qcond_mask_valid_ && (grid_.cfg.n_ens == 1);
            const bool has_2cat = mcfg_.enable_microphysics && mcfg_.enable_p3_ice &&
                                  mcfg_.enable_p3_2cat_ice && state.has_p3_2cat();
            const bool has_3mom = mcfg_.enable_microphysics && mcfg_.enable_p3_ice &&
                                  mcfg_.enable_p3_3mom_ice && state.has_p3_3mom();
            const bool has_3m2  = has_3mom && has_2cat && state.has_p3_3mom_cat2();
            const bool has_smk  = mcfg_.enable_smoke_tracer && state.has_smoke();
            const bool hwarm    = helm_.helm_warm_ready();
            const bool lbc_act  = state.lbc.active;
            const bool lbc_uc   = state.lbc.u_tgt.use_const;
            const bool lbc_vc   = state.lbc.v_tgt.use_const;
            const Real lbc_uv   = state.lbc.u_tgt.const_val;
            const Real lbc_vv   = state.lbc.v_tgt.const_val;
            const void* p_u     = static_cast<const void*>(state.u.data());
            const void* p_v     = static_cast<const void*>(state.v.data());
            const void* p_w     = static_cast<const void*>(state.w.data());
            const void* p_thp   = static_cast<const void*>(state.theta_p.data());
            const void* p_pip   = static_cast<const void*>(state.pi_p.data());
            const void* p_qv    = static_cast<const void*>(state.qv.data());
            const void* p_tke   = static_cast<const void*>(state.tke.data());
            const void* p_qc    = static_cast<const void*>(state.qc.data());
            const void* p_qi    = static_cast<const void*>(state.qi.data());
            const void* p_qi2   = static_cast<const void*>(state.qi2.data());
            const void* p_zi1   = static_cast<const void*>(state.zi1.data());
            const void* p_zi2   = static_cast<const void*>(state.zi2.data());
            const void* p_qsmk  = static_cast<const void*>(state.q_smoke.data());
            const void* p_rdry  = static_cast<const void*>(rho_dry_.data());
            const void* p_diab  = static_cast<const void*>(dphi_diab_.data());
            const void* p_lbc_u = static_cast<const void*>(state.lbc.u_tgt.west.data());
            const void* p_lbc_v = static_cast<const void*>(state.lbc.v_tgt.west.data());

            const bool match = sl.captured &&
                               sl.e == e && sl.dt == dt && sl.ab2_gamma == ab2_gamma &&
                               sl.use_diab == use_diab && sl.use_qcm == use_qcm &&
                               sl.has_2cat == has_2cat && sl.has_3mom == has_3mom &&
                               sl.has_3mom_c2 == has_3m2 && sl.has_smoke == has_smk &&
                               sl.ab2_on == ab2_enabled_ &&
                               sl.helm_warm == hwarm && sl.lbc_active == lbc_act &&
                               sl.lbc_u_const == lbc_uc && sl.lbc_v_const == lbc_vc &&
                               sl.lbc_u_val == lbc_uv && sl.lbc_v_val == lbc_vv &&
                               sl.p_u == p_u && sl.p_v == p_v && sl.p_w == p_w &&
                               sl.p_thp == p_thp && sl.p_pip == p_pip && sl.p_qv == p_qv &&
                               sl.p_tke == p_tke && sl.p_qc == p_qc && sl.p_qi == p_qi &&
                               sl.p_qi2 == p_qi2 && sl.p_zi1 == p_zi1 && sl.p_zi2 == p_zi2 &&
                               sl.p_qsmoke == p_qsmk && sl.p_rdry == p_rdry && sl.p_diab == p_diab &&
                               sl.p_lbc_u == p_lbc_u && sl.p_lbc_v == p_lbc_v;
            bool launched = false;
            if (match) {
                if (cudaGraphLaunch(sl.exec, stream) == cudaSuccess) {
                    launched = true;
                } else {
                    cudaGetLastError();
                    sl.reset();
                    dyn_graph_cache_->disabled = true;
                }
            } else if (!sl.warmed_up) {
                // Warm up Kokkos TeamPolicy attributes & scratch pools for this (e, xy_first) parity before capture
                step_member_dynamics_body(state, e, dt, false, ab2_gamma, /*defer_eos_repair=*/false);
                sl.warmed_up = true;
                return;
            } else {
                sl.reset();
                Kokkos::fence();
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    step_member_dynamics_body(state, e, dt, false, ab2_gamma, /*defer_eos_repair=*/true);
                    cudaError_t end_err = cudaStreamEndCapture(stream, &sl.graph);
                    if (end_err == cudaSuccess && sl.graph != nullptr) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                        cudaError_t inst_err = cudaGraphInstantiate(&sl.exec, sl.graph, 0);
#else
                        cudaError_t inst_err = cudaGraphInstantiate(&sl.exec, sl.graph, nullptr, nullptr, 0);
#endif
                        if (inst_err == cudaSuccess && sl.exec != nullptr) {
                            sl.e = e; sl.dt = dt; sl.ab2_gamma = ab2_gamma;
                            sl.use_diab = use_diab; sl.use_qcm = use_qcm;
                            sl.has_2cat = has_2cat; sl.has_3mom = has_3mom;
                            sl.has_3mom_c2 = has_3m2; sl.has_smoke = has_smk;
                            sl.ab2_on = ab2_enabled_;
                            sl.helm_warm = hwarm; sl.lbc_active = lbc_act;
                            sl.lbc_u_const = lbc_uc; sl.lbc_v_const = lbc_vc;
                            sl.lbc_u_val = lbc_uv; sl.lbc_v_val = lbc_vv;
                            sl.p_u = p_u; sl.p_v = p_v; sl.p_w = p_w;
                            sl.p_thp = p_thp; sl.p_pip = p_pip; sl.p_qv = p_qv;
                            sl.p_tke = p_tke; sl.p_qc = p_qc; sl.p_qi = p_qi;
                            sl.p_qi2 = p_qi2; sl.p_zi1 = p_zi1; sl.p_zi2 = p_zi2;
                            sl.p_qsmoke = p_qsmk; sl.p_rdry = p_rdry; sl.p_diab = p_diab;
                            sl.p_lbc_u = p_lbc_u; sl.p_lbc_v = p_lbc_v;
                            sl.captured = true;
                            if (cudaGraphLaunch(sl.exec, stream) == cudaSuccess) {
                                launched = true;
                            }
                        }
                    }
                    if (!launched) {
                        cudaGetLastError();
                        sl.reset();
                        dyn_graph_cache_->disabled = true;
                    }
                } else {
                    cudaGetLastError();
                    dyn_graph_cache_->disabled = true;
                }
            }
            if (launched) {
                // Single 4-byte post-graph check for rare extreme EOS density repair
                auto d_eos_sub = Kokkos::subview(d_dyn_flags_, std::make_pair(4, 5));
                auto h_eos_sub = Kokkos::subview(h_dyn_flags_, std::make_pair(4, 5));
                Kokkos::deep_copy(h_eos_sub, d_eos_sub);
                if (h_dyn_flags_(4) != 0) {
                    const DzGridAccessor dz_g{grid_.dzeta_s, grid_.db1_s, grid_.db2_s, helm_.h1_2d, helm_.h2_2d};
                    const bool per_x = (grid_.cfg.bc_x == BoundaryType::Periodic);
                    const bool per_y = (grid_.cfg.bc_y == BoundaryType::Periodic);
                    repair_rho_dry_and_tracers_dev(
                        e, grid_.cfg.ny, grid_.cfg.nx, grid_.cfg.nz, grid_.cfg.ng,
                        per_x, per_y, grid_.cfg.enable_map_factors,
                        mcfg_.enable_microphysics, mcfg_.enable_p3_ice, has_2cat, mcfg_.enable_pbl_tke,
                        has_3mom, has_3m2, has_smk,
                        dz_g, helm_.inv_m2_f, ref_.theta_bar, ref_.pi_bar, ref_.qv_bar,
                        state, rho_dry_, rhs_, dphi_,
                        thp_buf_, phi_adv_, helm_.s_xkm1, helm_.s_tmp, helm_.s_gz,
                        wet_col_flags_, wet_col_queue_);
                }
                return;
            }
        }
    }
#endif
    step_member_dynamics_body(state, e, dt, compute_res, ab2_gamma, /*defer_eos_repair=*/false);
}

void Ffsl3DDycore::step_member_dynamics_body(State& state, int e, double dt, bool compute_res, double ab2_gamma, bool defer_eos_repair) {
    step_member_advect_core(state, e, dt, ab2_gamma);
    step_member_implicit_solve(state, e, dt, compute_res);
    step_member_transport_tracers(state, e, dt, defer_eos_repair);
}

void Ffsl3DDycore::step_member_advect_core(State& state, int e, double dt, double ab2_gamma) {
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;
    const bool per_x = (grid_.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid_.cfg.bc_y == BoundaryType::Periodic);

    const double alpha    = gcfg_.alpha_si;
    const double beta     = 1.0 - alpha;
    const double adt      = alpha * dt;
    const double n2_floor = ffsl_shb_n2_floor(dt, alpha);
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

    auto& prof = ffsl_profiler();
    const bool prof_on = prof.enabled;
    std::chrono::steady_clock::time_point t_lap;
    if (prof_on) {
        Kokkos::fence();
        t_lap = std::chrono::steady_clock::now();
    }

    // -------------------------------------------------------------------------
    // Velocity staging: Fused staging (s_u, s_v) -> (u_a, v_a) + AB2 extrapolation +
    //          race-free fused save_ab2_prev_uv + zero-host-sync CFL limiter!
    // -------------------------------------------------------------------------
    const bool use_dav_rim = (grid_.cfg.bc_x == BoundaryType::Davies) ||
                             (grid_.cfg.bc_y == BoundaryType::Davies);
    Ab2ColScaleView ab2_col_scale(reinterpret_cast<float*>(rhs_.data()), ny, nx);
    stage_step2_uv_and_check_cfl_dev(
        e, ny, nx, nz, ng, grid_.cfg.dx, grid_.cfg.dy, dt, per_x, per_y, use_msf,
        ab2_gamma, ab2_enabled_, use_dav_rim, mcfg_.davies_width, davies_wt_,
        u_prev_post_, v_prev_post_,
        s_thp, r_thb, helm_.z_s, h1_2d, h2_2d, fmask, ab2_col_scale,
        m2d, s_u, s_v, u_a, v_a, wet_col_flags_, d_dyn_flags_);
    limit_uv_from_flags_zero_sync_dev(
        ny, nx, nz, grid_.cfg.dx, grid_.cfg.dy, dt, per_x, per_y, use_msf,
        d_dyn_flags_, 0, m2d, u_a, v_a, rhs_, dphi_, wet_col_flags_, wet_col_queue_);
    const bool chk_nan = check_nan_enabled();
    const int chk_step = step_counter_ + 1;
    const int chk_ne   = grid_.cfg.n_ens;
    if (chk_nan) {
        report_first_nan_3d("Step1A_StageUV", "u_adv", chk_step, e, chk_ne, ny, nx + 1, nz, u_a);
        report_first_nan_3d("Step1A_StageUV", "v_adv", chk_step, e, chk_ne, ny + 1, nx, nz, v_a);
    }

    // -------------------------------------------------------------------------
    // Contravariant vertical velocity: Coalesced 32x33 SRAM Transpose Contravariant Omega_a +
    //          Zero-Host-Sync Atomic Queue + Persistent PAV Monotonicity Limiter!
    // -------------------------------------------------------------------------
    auto col_flags_s1 = wet_col_flags_;
    auto col_queue_s1 = wet_col_queue_;
    auto dyn_flags_s1 = d_dyn_flags_;
    const double dt_half = 0.5 * dt;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    {
        const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
        const size_t shmem_om = FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD);
        Kokkos::parallel_for(
            "ffsl3d.compute_omega_n_sram",
            make_ffsl_trans_team_policy(nty * ntx, shmem_om),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                constexpr int T = FFSL_TRANS_TILE;
                const int tx = team.league_rank() % ntx;
                const int ty = team.league_rank() / ntx;
                const int j0 = ty * T;
                const int i0 = tx * T;
                FfslScratchF2D s_w_t(team.team_scratch(0), T, FFSL_TRANS_PAD);

                if (team.team_size() == 256) {
                    const int tid0    = team.team_rank();
                    const int lj_g    = tid0 & 31;
                    const int li_base = tid0 >> 5;
                    const int li_r    = tid0 & 31;
                    const int lj_base = tid0 >> 5;

                    float  h1_g[4], h2_g[4];
                    double mc_g[4], H_g[4], z_k[4], y_tol_prev[4], y_tol_max[4];
                    Real   dh1_x[4], dh2_x[4], inv2dx_i[4], dh1_y[4], dh2_y[4], inv2dy_j[4];
                    uint8_t has_gxy_g[4], col_ok_g[4];
                    const double one_m_tol = 1.0 - 0.049;

                    for (int r = 0; r < 4; ++r) {
                        const int li_g = li_base + r * 8;
                        const int j = j0 + lj_g, i = i0 + li_g;
                        has_gxy_g[r] = 0u;
                        col_ok_g[r]  = 1u;
                        h1_g[r] = h2_g[r] = 0.0f;
                        mc_g[r] = 1.0; H_g[r] = 0.0; z_k[r] = 0.0; y_tol_prev[r] = 0.0; y_tol_max[r] = 0.0;
                        dh1_x[r] = dh2_x[r] = inv2dx_i[r] = Real(0);
                        dh1_y[r] = dh2_y[r] = inv2dy_j[r] = Real(0);
                        if (j < ny && i < nx) {
                            const int gj = ng + j, gi = ng + i;
                            mc_g[r] = msf_cell(m2d, use_msf, j, i);
                            has_gxy_g[r] = ((fmask(j, i) & FLAT_HAS_GXYW) != 0u) ? 1u : 0u;
                            h1_g[r] = h1_2d(j, i);
                            h2_g[r] = h2_2d(j, i);
                            if (has_gxy_g[r] != 0u) {
                                const int gim = (gi > 0) ? (gi - 1) : 0;
                                const int gip = (gi < nx_t - 1) ? (gi + 1) : (nx_t - 1);
                                if (gip > gim) {
                                    dh1_x[r]    = h_topo1(gj, gip) - h_topo1(gj, gim);
                                    dh2_x[r]    = h_topo2(gj, gip) - h_topo2(gj, gim);
                                    inv2dx_i[r] = inv_2dx_s(gi);
                                }
                                const int gjm = (gj > 0) ? (gj - 1) : 0;
                                const int gjp = (gj < ny_t - 1) ? (gj + 1) : (ny_t - 1);
                                if (gjp > gjm) {
                                    dh1_y[r]    = h_topo1(gjp, gi) - h_topo1(gjm, gi);
                                    dh2_y[r]    = h_topo2(gjp, gi) - h_topo2(gjm, gi);
                                    inv2dy_j[r] = inv_2dy_s(gj);
                                }
                            }
                            if (nz > 1) {
                                double Hs = 0.0;
                                for (int kk = 0; kk < nz; ++kk) Hs += dz_grid.eval_col(h1_g[r], h2_g[r], kk);
                                H_g[r] = Hs;
                                y_tol_max[r] = one_m_tol * Hs;
                            }
                            w_b(j, i, 0)  = Real(0.0);
                            w_b(j, i, nz) = Real(0.0);
                        }
                    }

                    for (int k = 1; k < nz; ++k) {
                        for (int r = 0; r < 4; ++r) {
                            const int lj_r = lj_base + r * 8;
                            const int jr = j0 + lj_r, ir = i0 + li_r;
                            if (jr < ny && ir < nx) {
                                s_w_t(lj_r, li_r) = static_cast<float>(s_w(e, k, ng + jr, ng + ir));
                            }
                        }
                        team.team_barrier();
                        for (int r = 0; r < 4; ++r) {
                            const int li_g = li_base + r * 8;
                            const int j = j0 + lj_g, i = i0 + li_g;
                            if (j < ny && i < nx) {
                                double om_k = static_cast<double>(s_w_t(lj_g, li_g));
                                if (has_gxy_g[r] != 0u) {
                                    const double gxk = static_cast<double>((dh1_x[r] * b1_w(k) + dh2_x[r] * b2_w(k)) * inv2dx_i[r]);
                                    const double gyk = static_cast<double>((dh1_y[r] * b1_w(k) + dh2_y[r] * b2_w(k)) * inv2dy_j[r]);
                                    if (gxk != 0.0 || gyk != 0.0) {
                                        const double u_lo = 0.5 * (static_cast<double>(u_a(j, i, k - 1)) + static_cast<double>(u_a(j, i + 1, k - 1)));
                                        const double u_hi = 0.5 * (static_cast<double>(u_a(j, i, k))     + static_cast<double>(u_a(j, i + 1, k)));
                                        const double v_lo = 0.5 * (static_cast<double>(v_a(j, i, k - 1)) + static_cast<double>(v_a(j + 1, i, k - 1)));
                                        const double v_hi = 0.5 * (static_cast<double>(v_a(j, i, k))     + static_cast<double>(v_a(j + 1, i, k)));
                                        om_k -= mc_g[r] * (0.5 * (u_lo + u_hi) * gxk + 0.5 * (v_lo + v_hi) * gyk);
                                    }
                                }
                                const Real om_r = static_cast<Real>(om_k);
                                w_b(j, i, k) = om_r;
                                z_k[r] += dz_grid.eval_col(h1_g[r], h2_g[r], k - 1);
                                const double dv_raw = static_cast<double>(om_r) * dt_half;
                                if (!Kokkos::isfinite(dv_raw) || dv_raw < z_k[r] - H_g[r] || dv_raw > z_k[r]) {
                                    col_ok_g[r] = 0u;
                                } else {
                                    const double y_tol_k = one_m_tol * z_k[r] - dv_raw;
                                    if (y_tol_k < y_tol_prev[r] || y_tol_k < 0.0 || y_tol_k > y_tol_max[r]) col_ok_g[r] = 0u;
                                    y_tol_prev[r] = y_tol_k;
                                }
                            }
                        }
                        team.team_barrier();
                    }

                    for (int r = 0; r < 4; ++r) {
                        const int li_g = li_base + r * 8;
                        const int j = j0 + lj_g, i = i0 + li_g;
                        if (j < ny && i < nx) {
                            if (y_tol_prev[r] > y_tol_max[r]) col_ok_g[r] = 0u;
                            col_flags_s1(j * nx + i) = (col_ok_g[r] != 0u) ? static_cast<uint8_t>(0u) : static_cast<uint8_t>(1u);
                            if (col_ok_g[r] == 0u) {
                                const int pos = Kokkos::atomic_fetch_add(&dyn_flags_s1(1), 1);
                                col_queue_s1(pos) = j * nx + i;
                            }
                        }
                    }
                } else {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                        const int lj = idx / T, li = idx - lj * T;
                        const int j = j0 + lj, i = i0 + li;
                        if (j >= ny || i >= nx) return;
                        const int gj = ng + j, gi = ng + i;
                        const double mc = msf_cell(m2d, use_msf, j, i);
                        const bool has_gxy = (fmask(j, i) & FLAT_HAS_GXYW) != 0u;
                        const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                        Real dh1_x = Real(0), dh2_x = Real(0), inv2dx_i = Real(0);
                        Real dh1_y = Real(0), dh2_y = Real(0), inv2dy_j = Real(0);
                        if (has_gxy) {
                            const int gim = (gi > 0) ? (gi - 1) : 0;
                            const int gip = (gi < nx_t - 1) ? (gi + 1) : (nx_t - 1);
                            if (gip > gim) { dh1_x = h_topo1(gj, gip) - h_topo1(gj, gim); dh2_x = h_topo2(gj, gip) - h_topo2(gj, gim); inv2dx_i = inv_2dx_s(gi); }
                            const int gjm = (gj > 0) ? (gj - 1) : 0;
                            const int gjp = (gj < ny_t - 1) ? (gj + 1) : (ny_t - 1);
                            if (gjp > gjm) { dh1_y = h_topo1(gjp, gi) - h_topo1(gjm, gi); dh2_y = h_topo2(gjp, gi) - h_topo2(gjm, gi); inv2dy_j = inv_2dy_s(gj); }
                        }
                        double H = 0.0;
                        if (nz > 1) { for (int k = 0; k < nz; ++k) H += dz_grid.eval_col(h1c, h2c, k); }
                        const double one_m_tol = 1.0 - 0.049;
                        const double y_tol_max = one_m_tol * H;
                        double z_k = 0.0, y_tol_prev = 0.0;
                        bool col_ok = true;
                        w_b(j, i, 0) = Real(0.0); w_b(j, i, nz) = Real(0.0);
                        for (int k = 1; k < nz; ++k) {
                            double om_k = static_cast<double>(s_w(e, k, gj, gi));
                            if (has_gxy) {
                                const double gxk = static_cast<double>((dh1_x * b1_w(k) + dh2_x * b2_w(k)) * inv2dx_i);
                                const double gyk = static_cast<double>((dh1_y * b1_w(k) + dh2_y * b2_w(k)) * inv2dy_j);
                                if (gxk != 0.0 || gyk != 0.0) {
                                    const double u_lo = 0.5 * (static_cast<double>(u_a(j, i, k - 1)) + static_cast<double>(u_a(j, i + 1, k - 1)));
                                    const double u_hi = 0.5 * (static_cast<double>(u_a(j, i, k))     + static_cast<double>(u_a(j, i + 1, k)));
                                    const double v_lo = 0.5 * (static_cast<double>(v_a(j, i, k - 1)) + static_cast<double>(v_a(j + 1, i, k - 1)));
                                    const double v_hi = 0.5 * (static_cast<double>(v_a(j, i, k))     + static_cast<double>(v_a(j + 1, i, k)));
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
                        if (!col_ok) {
                            const int pos = Kokkos::atomic_fetch_add(&dyn_flags_s1(1), 1);
                            col_queue_s1(pos) = j * nx + i;
                        }
                    });
                }
            });
    }
#else
    Kokkos::parallel_for(
        "ffsl3d.compute_omega_n",
        make_ffsl_mixed_policy_2d(ny, nx),
        KOKKOS_LAMBDA(int j, int i) {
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
            if (!col_ok) {
                const int pos = Kokkos::atomic_fetch_add(&dyn_flags_s1(1), 1);
                col_queue_s1(pos) = j * nx + i;
            }
        });
#endif
    prof.ms_step1_om += prof_lap_ms(prof_on, t_lap);
    if (chk_nan) {
        report_first_nan_3d("Step1B_Omega", "omega_a", chk_step, e, chk_ne, ny, nx, nz + 1, w_b);
    }

    // -------------------------------------------------------------------------
    // Explicit FFSL advection: device-resident 3D Strang-split conservative FFSL advection of
    // (thp, phi, u, v, w) using alternating X<->Y order on odd steps.
    // Fused dry-air/thermo advection (rho + thp* + phi*) in FP64 (eliminates 3 rho sweeps).
    // Shared FP32 grad_z(phi^n) on non-flat columns reused across u/v advection and Helmholtz RHS.
    // Pure FP32 momentum sweeps with fused Z2 writebacks and analytic dz_w.
    // -------------------------------------------------------------------------
    const bool xy_first = ((step_counter_ & 1) == 0);
    {
        const double dx = grid_.cfg.dx;
        const double dy = grid_.cfg.dy;
        auto rdry  = rho_dry_;
        auto ra    = helm_.s_xkm1;  // FP32 ping-pong rho A / rho_1
        auto rb    = helm_.s_tmp;   // FP32 ping-pong rho B / rho_2
        auto rc_gz = helm_.s_gz;    // FP32 rho_3 during thermo advection -> shared grad_z(phi^n) for u/v and RHS

        // Alias 4 FP32 scalar ping-pong buffers inside idle FP64 rhs_ and dphi_ (ZERO extra VRAM!)
        static_assert(sizeof(double) == 2 * sizeof(float), "FP32 alias into FP64 scratch requires IEEE-754 double/float");
        const size_t n_cells = static_cast<size_t>(ny) * static_cast<size_t>(nx) * static_cast<size_t>(nz);
        float* rhs_f_ptr  = reinterpret_cast<float*>(rhs_.data());
        float* dphi_f_ptr = reinterpret_cast<float*>(dphi_.data());
        FfslView3DUnmanaged<float> q1_a(rhs_f_ptr, ny, nx, nz);
        FfslView3DUnmanaged<float> q1_b(rhs_f_ptr + n_cells, ny, nx, nz);
        FfslView3DUnmanaged<float> q2_a(dphi_f_ptr, ny, nx, nz);
        FfslView3DUnmanaged<float> q2_b(dphi_f_ptr + n_cells, ny, nx, nz);
        auto qa = q1_a;
        auto qb = q1_b;

        const DzStaggerUAccessor dz_stu_acc{dz_grid, nx};
        const DzStaggerVAccessor dz_stv_acc{dz_grid, ny};
        const DzStaggerWAccessor dz_stw_acc{grid_.dzeta_w, grid_.db1_w, grid_.db2_w, h1_2d, h2_2d};
        const VelViewXAccessor   u_lim_acc{u_a, m2d, nx, per_x, use_msf};
        const VelViewYAccessor   v_lim_acc{v_a, m2d, ny, per_y, use_msf};

        // Zero-host-sync persistent PAV projection on Omega_a (3 us when 0 violations, exact when >0!)
        limit_om_z_pav_persistent_dev(ny, nx, nz, 0.5 * dt, dz_grid, w_b, d_dyn_flags_, 1, wet_col_queue_);

        auto h_zs   = helm_.z_s;
        auto wxf    = helm_.wxf;
        auto wyf    = helm_.wyf;
        auto wv     = helm_.wv;
        auto wm     = helm_.wm;
        auto cor    = coriolis_;
        const bool has_moist = mcfg_.enable_microphysics;
        const bool has_cor   = grid_.cfg.enable_coriolis;
        const bool has_diab  = mcfg_.enable_surface || mcfg_.enable_pbl_tke ||
                               mcfg_.enable_radiation || mcfg_.enable_microphysics ||
                               mcfg_.enable_spectral_nudging;
        const bool use_dphi_diab_s2 = has_diab && dphi_diab_pending_ && (dphi_diab_.size() > 0);
        auto dphi_diab_s2 = dphi_diab_;
        const double inv_a2dt = 1.0 / (alpha * alpha * dt);

        // 2A. Exact Robert (1981) / ENDGame 2-time-level SISL departure-point explicit beta-terms
        // (bank-free 32x33 SRAM transpose on GPU/GPU-layout so ALL 4D State & FfslLayout views are coalesced!)
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
        {
            const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
            const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
            const size_t shmem_2a_req =
                3u * FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD) +
                (use_dphi_diab_s2 ? FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD) : 0u) +
                FfslScratchF2D::shmem_size(FFSL_TRANS_TILE, FFSL_TRANS_PAD + 2) +
                FfslScratchF2D::shmem_size(FFSL_TRANS_TILE + 1, FFSL_TRANS_PAD);
            const size_t shmem_2a_max = static_cast<size_t>(Kokkos::TeamPolicy<ExecSpace>::scratch_size_max(0));
            const bool use_sram_2a = (shmem_2a_req + 768u <= shmem_2a_max);
            Kokkos::parallel_for(
                "ffsl3d.step2a_prep_sisl_sram",
                make_ffsl_trans_team_policy(nty * ntx, use_sram_2a ? shmem_2a_req : 0u),
                KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                    constexpr int T = FFSL_TRANS_TILE;
                    const int tx   = team.league_rank() % ntx;
                    const int ty   = team.league_rank() / ntx;
                    const int j0   = ty * T;
                    const int i0   = tx * T;
                    const int jcnt = Kokkos::min(int(T), ny - j0);
                    const int icnt = Kokkos::min(int(T), nx - i0);

                    if (use_sram_2a && team.team_size() == 256) {
                        FfslScratchF2D s_w_hi(team.team_scratch(0), T, FFSL_TRANS_PAD);
                        FfslScratchF2D s_thp_t(team.team_scratch(0), T, FFSL_TRANS_PAD);
                        FfslScratchF2D s_pip_t(team.team_scratch(0), T, FFSL_TRANS_PAD);
                        FfslScratchF2D s_dd_t;
                        if (use_dphi_diab_s2) {
                            s_dd_t = FfslScratchF2D(team.team_scratch(0), T, FFSL_TRANS_PAD);
                        }
                        FfslScratchF2D s_u_t(team.team_scratch(0), T, FFSL_TRANS_PAD + 2);
                        FfslScratchF2D s_v_t(team.team_scratch(0), T + 1, FFSL_TRANS_PAD);
                        const int tid0    = team.team_rank();
                        const int lj_g    = tid0 & 31;
                        const int li_base = tid0 >> 5;
                        const int li_r    = tid0 & 31;
                        const int lj_base = tid0 >> 5;

                        // Preload s_w(k=0) coalesced in i
                        for (int r = 0; r < 4; ++r) {
                            const int lj_r = lj_base + r * 8;
                            if (lj_r < jcnt && li_r < icnt) {
                                s_w_hi(lj_r, li_r) = static_cast<float>(s_w(e, 0, ng + j0 + lj_r, ng + i0 + li_r));
                            }
                        }
                        team.team_barrier();

                        double w_lo_g[4], val_prev_g[4], f_prev_g[4], fv_prev_g[4], phi_prev_g[4];
                        for (int r = 0; r < 4; ++r) {
                            const int li_g = li_base + r * 8;
                            w_lo_g[r]     = (lj_g < jcnt && li_g < icnt) ? static_cast<double>(s_w_hi(lj_g, li_g)) : 0.0;
                            val_prev_g[r] = 0.0;
                            f_prev_g[r]   = 0.0;
                            fv_prev_g[r]  = 0.0;
                            phi_prev_g[r] = 0.0;
                        }
                        team.team_barrier();

                        const int i_west0  = (i0 > 0) ? i0 : (per_x ? nx : 0);
                        const int j_south0 = (j0 > 0) ? j0 : (per_y ? ny : 0);

                        for (int k = 0; k < nz; ++k) {
                            // Coalesced i-stride-1 loads for level k
                            for (int r = 0; r < 4; ++r) {
                                const int lj_r = lj_base + r * 8;
                                if (lj_r < jcnt && li_r < icnt) {
                                    const int jr = j0 + lj_r, ir = i0 + li_r;
                                    const int gj = ng + jr, gi = ng + ir;
                                    s_w_hi(lj_r, li_r)  = static_cast<float>(s_w(e, k + 1, gj, gi));
                                    s_thp_t(lj_r, li_r) = static_cast<float>(s_thp(e, k, gj, gi));
                                    s_pip_t(lj_r, li_r) = static_cast<float>(s_pip(e, k, gj, gi));
                                    if (use_dphi_diab_s2) {
                                        s_dd_t(lj_r, li_r) = static_cast<float>(dphi_diab_s2(e, k, jr, ir));
                                    }
                                    s_u_t(lj_r, li_r + 1) = static_cast<float>(s_u(e, k, gj, gi + 1));
                                    if (li_r == 0) {
                                        s_u_t(lj_r, 0) = static_cast<float>(s_u(e, k, gj, ng + i_west0));
                                    }
                                    s_v_t(lj_r + 1, li_r) = static_cast<float>(s_v(e, k, gj + 1, gi));
                                    if (lj_r == 0) {
                                        s_v_t(0, li_r) = static_cast<float>(s_v(e, k, ng + j_south0, gi));
                                    }
                                }
                            }
                            team.team_barrier();

                            // Coalesced j-stride-1 compute & writeback into FfslLayout thp_b / phi_a
                            for (int r = 0; r < 4; ++r) {
                                const int li_g = li_base + r * 8;
                                if (lj_g < jcnt && li_g < icnt) {
                                    const int j  = j0 + lj_g, i = i0 + li_g;
                                    const int im = (i == 0) ? (nx - 1) : (i - 1);
                                    const int ip = (i + 1 == nx) ? 0 : (i + 1);
                                    const int jm = (j == 0) ? (ny - 1) : (j - 1);
                                    const int jp = (j + 1 == ny) ? 0 : (j + 1);
                                    const bool has_e = per_x || (i < nx - 1);
                                    const bool has_w = per_x || (i > 0);
                                    const bool has_n = per_y || (j < ny - 1);
                                    const bool has_s = per_y || (j > 0);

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

                                    const double w_hi    = static_cast<double>(s_w_hi(lj_g, li_g));
                                    const double wc_n    = 0.5 * (w_lo_g[r] + w_hi);
                                    const double dthdz_k = compute_dthdz_hoisted(r_thb, h_zs, h1c, h2c, k, nz);
                                    thp_b(j, i, k) = static_cast<Real>(
                                        static_cast<double>(s_thp_t(lj_g, li_g)) - beta * dt * wc_n * dthdz_k);
                                    w_lo_g[r] = w_hi;

                                    const Real   z_c_r     = static_cast<Real>(h_zs.eval_col(h1c, h2c, k));
                                    const double thvb_c    = static_cast<double>(r_thvb.eval_at_z(z_c_r));
                                    const double rhot_dz_b = dz_grid.eval_col(h1c, h2c, k) *
                                                             static_cast<double>(r_rhob.eval_at_z(z_c_r)) * thvb_c;

                                    const Real z_e_r = (has_e && (fm & FLAT_SLOPE_E)) ? static_cast<Real>(h_zs.eval_col(h1e, h2e, k)) : z_c_r;
                                    const Real z_w_r = (has_w && (fm & FLAT_SLOPE_W)) ? static_cast<Real>(h_zs.eval_col(h1w, h2w, k)) : z_c_r;
                                    const Real z_n_r = (has_n && (fm & FLAT_SLOPE_N)) ? static_cast<Real>(h_zs.eval_col(h1n, h2n, k)) : z_c_r;
                                    const Real z_s_r = (has_s && (fm & FLAT_SLOPE_S)) ? static_cast<Real>(h_zs.eval_col(h1s, h2s, k)) : z_c_r;

                                    const double ue_val = static_cast<double>(s_u_t(lj_g, li_g + 1));
                                    const double uw_val = static_cast<double>(s_u_t(lj_g, li_g));
                                    const double vn_val = static_cast<double>(s_v_t(lj_g + 1, li_g));
                                    const double vs_val = static_cast<double>(s_v_t(lj_g, li_g));

                                    double fx_e = 0.0, fx_w = 0.0, fy_n = 0.0, fy_s = 0.0;
                                    if (has_e) {
                                        const double thv_e = (fm & FLAT_SLOPE_E)
                                                                 ? (0.5 * (thvb_c + static_cast<double>(r_thvb.eval_at_z(z_e_r))))
                                                                 : thvb_c;
                                        fx_e = (static_cast<double>(wxf(j, i, k)) / (thv_e * m_e)) * (beta * ue_val);
                                    } else {
                                        fx_e = (rhot_dz_b / m_c) * (beta * ue_val);
                                    }
                                    if (has_w) {
                                        const double thv_w = (fm & FLAT_SLOPE_W)
                                                                 ? (0.5 * (static_cast<double>(r_thvb.eval_at_z(z_w_r)) + thvb_c))
                                                                 : thvb_c;
                                        fx_w = (static_cast<double>(wxf(j, im, k)) / (thv_w * m_w)) * (beta * uw_val);
                                    } else {
                                        fx_w = (rhot_dz_b / m_c) * (beta * uw_val);
                                    }
                                    if (has_n) {
                                        const double thv_n = (fm & FLAT_SLOPE_N)
                                                                 ? (0.5 * (thvb_c + static_cast<double>(r_thvb.eval_at_z(z_n_r))))
                                                                 : thvb_c;
                                        fy_n = (static_cast<double>(wyf(j, i, k)) / (thv_n * m_n)) * (beta * vn_val);
                                    } else {
                                        fy_n = (rhot_dz_b / m_c) * (beta * vn_val);
                                    }
                                    if (has_s) {
                                        const double thv_s = (fm & FLAT_SLOPE_S)
                                                                 ? (0.5 * (static_cast<double>(r_thvb.eval_at_z(z_s_r)) + thvb_c))
                                                                 : thvb_c;
                                        fy_s = (static_cast<double>(wyf(jm, i, k)) / (thv_s * m_s)) * (beta * vs_val);
                                    } else {
                                        fy_s = (rhot_dz_b / m_c) * (beta * vs_val);
                                    }

                                    const double base_k  = (fx_e - fx_w) * inv_dx + (fy_n - fy_s) * inv_dy;
                                    const double dd_cur  = use_dphi_diab_s2 ? static_cast<double>(s_dd_t(lj_g, li_g)) : 0.0;
                                    const double phi_cur = phys::cp * static_cast<double>(s_pip_t(lj_g, li_g)) + dd_cur;

                                    if (nz <= 1) {
                                        phi_a(j, i, 0) = static_cast<Real>(
                                            phi_cur - (inv_a2dt / static_cast<double>(wm(j, i, 0))) * base_k);
                                    } else {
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
                                        double val_k = base_k + fv_cur - fv_prev_g[r];
                                        if (k == 0) {
                                            val_k -= fk;
                                        } else {
                                            phi_a(j, i, k - 1) = static_cast<Real>(
                                                phi_prev_g[r] - (inv_a2dt / static_cast<double>(wm(j, i, k - 1))) * (val_prev_g[r] - fk));
                                            val_k += f_prev_g[r];
                                            if (k == nz - 1) {
                                                phi_a(j, i, k) = static_cast<Real>(
                                                    phi_cur - (inv_a2dt / static_cast<double>(wm(j, i, k))) * (val_k + fk));
                                            }
                                        }
                                        val_prev_g[r] = val_k;
                                        f_prev_g[r]   = fk;
                                        fv_prev_g[r]  = fv_cur;
                                        phi_prev_g[r] = phi_cur;
                                    }
                                }
                            }
                            team.team_barrier();
                        }
                    } else {
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                            const int lj = idx / T, li = idx - lj * T;
                            if (lj >= jcnt || li >= icnt) return;
                            const int j  = j0 + lj, i = i0 + li;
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
                            double val_prev = 0.0, f_prev = 0.0, fv_prev = 0.0;
                            double w_lo = static_cast<double>(s_w(e, 0, gj, gi));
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
                                    const double thv_e = (fm & FLAT_SLOPE_E) ? (0.5 * (thvb_c + static_cast<double>(r_thvb.eval_at_z(z_e_r)))) : thvb_c;
                                    fx_e = (static_cast<double>(wxf(j, i, k)) / (thv_e * m_e)) * (beta * static_cast<double>(s_u(e, k, gj, gi + 1)));
                                } else {
                                    fx_e = (rhot_dz_b / m_c) * (beta * static_cast<double>(s_u(e, k, gj, gi + 1)));
                                }
                                if (has_w) {
                                    const double thv_w = (fm & FLAT_SLOPE_W) ? (0.5 * (static_cast<double>(r_thvb.eval_at_z(z_w_r)) + thvb_c)) : thvb_c;
                                    fx_w = (static_cast<double>(wxf(j, im, k)) / (thv_w * m_w)) * (beta * static_cast<double>(s_u(e, k, gj, ng + im + 1)));
                                } else {
                                    fx_w = (rhot_dz_b / m_c) * (beta * static_cast<double>(s_u(e, k, gj, gi)));
                                }
                                if (has_n) {
                                    const double thv_n = (fm & FLAT_SLOPE_N) ? (0.5 * (thvb_c + static_cast<double>(r_thvb.eval_at_z(z_n_r)))) : thvb_c;
                                    fy_n = (static_cast<double>(wyf(j, i, k)) / (thv_n * m_n)) * (beta * static_cast<double>(s_v(e, k, gj + 1, gi)));
                                } else {
                                    fy_n = (rhot_dz_b / m_c) * (beta * static_cast<double>(s_v(e, k, gj + 1, gi)));
                                }
                                if (has_s) {
                                    const double thv_s = (fm & FLAT_SLOPE_S) ? (0.5 * (static_cast<double>(r_thvb.eval_at_z(z_s_r)) + thvb_c)) : thvb_c;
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
                                val_prev = val_k; f_prev = fk; fv_prev = fv_cur;
                            }
                        });
                    }
                });
        }
#else
        Kokkos::parallel_for(
            "ffsl3d.step2a_prep_sisl",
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
#endif

        // Fused Dry-air/thermo advection (rho_1/2/3 + thp* + phi*) in exact FP64 (eliminates 3 separate rho sweeps!)
        advect_2a_thp_phi_fused_dev(e, ny, nx, nz, dx, dy, dt, per_x, per_y, xy_first,
                                    use_msf, im2f, dz_grid, u_lim_acc, v_lim_acc, w_b, rdry, ra, rb, rc_gz,
                                    q1_a, q1_b, q2_a, q2_b, thp_b, phi_a, thp_b, phi_a);
        if (chk_nan) {
            report_first_nan_3d("Step2A_ThpPhi", "thp_adv", chk_step, e, chk_ne, ny, nx, nz, thp_b);
            report_first_nan_3d("Step2A_ThpPhi", "phi_adv", chk_step, e, chk_ne, ny, nx, nz, phi_a);
        }

        // Compute shared FP32 grad_z(phi^n) ONCE into freed helm_.s_gz ONLY on non-flat columns!
        // GPU/GPU-layout uses bank-free 3-slice 32x33 SRAM ring + 1-int flat-tile skip (0 reads on flat/ocean tiles!).
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
        {
            using FfslScratchF3D = Kokkos::View<float***, Kokkos::LayoutRight, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            const int ntx = (nx + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
            const int nty = (ny + FFSL_TRANS_TILE - 1) / FFSL_TRANS_TILE;
            const size_t shmem_gz =
                FfslScratchF3D::shmem_size(3, FFSL_TRANS_TILE, FFSL_TRANS_PAD) +
                FfslScratchI1D::shmem_size(1);
            Kokkos::parallel_for(
                "ffsl3d.grad_z_phin_shared_sram",
                make_ffsl_trans_team_policy(nty * ntx, shmem_gz),
                KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                    constexpr int T = FFSL_TRANS_TILE;
                    const int tx   = team.league_rank() % ntx;
                    const int ty   = team.league_rank() / ntx;
                    const int j0   = ty * T;
                    const int i0   = tx * T;
                    const int jcnt = Kokkos::min(int(T), ny - j0);
                    const int icnt = Kokkos::min(int(T), nx - i0);
                    FfslScratchF3D s_pip_r(team.team_scratch(0), 3, T, FFSL_TRANS_PAD);
                    FfslScratchI1D s_any(team.team_scratch(0), 1);

                    int tile_needs = 0;
                    Kokkos::parallel_reduce(
                        Kokkos::TeamThreadRange(team, T * T),
                        [&](int idx, int& loc) {
                            const int lj = idx & 31;
                            const int li = idx >> 5;
                            if (lj < jcnt && li < icnt) {
                                if ((fmask(j0 + lj, i0 + li) & FLAT_NEEDS_GZ) != 0u) loc = 1;
                            }
                        },
                        Kokkos::BOr<int>(tile_needs));
                    Kokkos::single(Kokkos::PerTeam(team), [&]() { s_any(0) = tile_needs; });
                    team.team_barrier();
                    if (s_any(0) == 0) return;

                    if (nz <= 1) {
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                            const int lj = idx & 31, li = idx >> 5;
                            if (lj < jcnt && li < icnt) {
                                const int j = j0 + lj, i = i0 + li;
                                if ((fmask(j, i) & FLAT_NEEDS_GZ) != 0u) rc_gz(j, i, 0) = 0.0f;
                            }
                        });
                        return;
                    }

                    // Preload k = 0 and k = 1 coalesced in i
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                        const int lj = idx >> 5, li = idx & 31;
                        if (lj < jcnt && li < icnt) {
                            const int gj = ng + j0 + lj, gi = ng + i0 + li;
                            s_pip_r(0, lj, li) = static_cast<float>(s_pip(e, 0, gj, gi));
                            s_pip_r(1, lj, li) = static_cast<float>(s_pip(e, 1, gj, gi));
                        }
                    });
                    team.team_barrier();

                    for (int k = 0; k < nz; ++k) {
                        if (k >= 1 && k + 1 < nz) {
                            const int kn = k + 1;
                            const int slot = kn % 3;
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                                const int lj = idx >> 5, li = idx & 31;
                                if (lj < jcnt && li < icnt) {
                                    s_pip_r(slot, lj, li) = static_cast<float>(s_pip(e, kn, ng + j0 + lj, ng + i0 + li));
                                }
                            });
                            team.team_barrier();
                        }
                        const int km = (k == 0) ? 0 : ((k == nz - 1) ? (nz - 2) : (k - 1));
                        const int kp = (k == 0) ? 1 : ((k == nz - 1) ? (nz - 1) : (k + 1));
                        const int sm = km % 3;
                        const int sp = kp % 3;
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                            const int lj = idx & 31, li = idx >> 5;
                            if (lj < jcnt && li < icnt) {
                                const int j = j0 + lj, i = i0 + li;
                                if ((fmask(j, i) & FLAT_NEEDS_GZ) != 0u) {
                                    const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                                    const double dphi = static_cast<double>(s_pip_r(sp, lj, li)) -
                                                        static_cast<double>(s_pip_r(sm, lj, li));
                                    const double dz_c = static_cast<double>(h_zs.eval_col(h1c, h2c, kp) -
                                                                            h_zs.eval_col(h1c, h2c, km));
                                    rc_gz(j, i, k) = static_cast<float>(phys::cp * dphi / dz_c);
                                }
                            }
                        });
                        team.team_barrier();
                    }
                });
        }
#else
        Kokkos::parallel_for(
            "ffsl3d.grad_z_phin_shared",
            make_ffsl_mixed_policy_2d(ny, nx),
            KOKKOS_LAMBDA(int j, int i) {
                if ((fmask(j, i) & FLAT_NEEDS_GZ) == 0u) return;
                const int gj = ng + j, gi = ng + i;
                const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                for (int k = 0; k < nz; ++k) {
                    rc_gz(j, i, k) = static_cast<float>(grad_z_phin_hoisted(s_pip, h_zs, h1c, h2c, e, k, nz, gj, gi));
                }
            });
#endif

        // Preallocated coalesced monotone u^n & v^n split views (0 per-step cudaMalloc/cudaFree!)
        FfslView3DUnmanaged<float> u_n_int(dphi_f_ptr, ny, nx, nz);
        FfslView3DUnmanaged<float> v_n_int(dphi_f_ptr + n_cells, ny, nx, nz);
        auto u_n_east  = u_n_east_;
        auto v_n_north = v_n_north_;
        const VelViewXSplitAccessor u_n_acc{u_n_int, u_n_east, m2d, nx, per_x, use_msf};
        const VelViewYSplitAccessor v_n_acc{v_n_int, v_n_north, m2d, ny, per_y, use_msf};
        const float dt_half_f = static_cast<float>(0.5 * dt);
        const bool use_flat_lut_s2 = flat_lut_valid_;
        auto f2_zs   = flat_z_s_;
        auto f2_thvb = flat_thvb_;
        auto f2_rw   = flat_rw_;

        // 2B. Fused Zonal momentum advection setup + Z1 sweep for staggered u* -> (rb, qb)
        //     16x17 bank-free 5+6 slice SRAM ring (11.7 KB, 256 threads = 1 col/thread -> 4-8 blocks/SM on SM90,
        //     4x fewer registers, hoisted 2D invariants + flat-LUT fast path, full 64-128 B coalescing)!
        const int n_u = per_x ? nx : (nx - 1);
        if (n_u > 0) {
            if (nz <= MAX_NZ) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                {
                    using FfslScratchF3D = Kokkos::View<float***, Kokkos::LayoutRight, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                    constexpr int T2M    = TILE_N;
                    constexpr int T2MPAD = TILE_N + 1;
                    const int ntx = (n_u + T2M - 1) / T2M;
                    const int nty = (ny  + T2M - 1) / T2M;
                    const size_t shmem_2b_req =
                        FfslScratchF3D::shmem_size(5, T2M, T2MPAD) +
                        FfslScratchF3D::shmem_size(6, T2M, T2MPAD);
                    const size_t shmem_2b_max = static_cast<size_t>(Kokkos::TeamPolicy<ExecSpace>::scratch_size_max(0));
                    const bool use_sram_2b = (shmem_2b_req + 768u <= shmem_2b_max);
                    Kokkos::parallel_for(
                        "ffsl3d.ffsl_2b_setup_z1_sram",
                        make_ffsl_trans_team_policy(nty * ntx, use_sram_2b ? shmem_2b_req : 0u),
                        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                            constexpr int T    = TILE_N;
                            constexpr int TPAD = TILE_N + 1;
                            const int tx   = team.league_rank() % ntx;
                            const int ty   = team.league_rank() / ntx;
                            const int j0   = ty * T;
                            const int i0   = tx * T;
                            const int jcnt = Kokkos::min(int(T), ny - j0);
                            const int icnt = Kokkos::min(int(T), n_u - i0);

                            auto eval_2b_r_col = [&](int j, int i, int ip, double im2_c, double im2_e, int kk) -> float {
                                return static_cast<float>(0.5 * (im2_c * rdry(e, kk, j, i) + im2_e * rdry(e, kk, j, ip)));
                            };
                            auto eval_2b_q_col = [&](int j, int i, int ip, int gj, int gi, int gip,
                                                     double f_u, double m_e, double dm_dx_u, double dm_dy_u,
                                                     bool slope_e, bool flat0_e,
                                                     float h1c, float h2c, float h1e, float h2e, int kk) -> float {
                                const double phin_c = phys::cp * static_cast<double>(s_pip(e, kk, gj, gi));
                                const double phin_e = phys::cp * static_cast<double>(s_pip(e, kk, gj, gip));
                                double dphi_dx = (phin_e - phin_c) * inv_dx;
                                double thv_f;
                                if (flat0_e) {
                                    thv_f = static_cast<double>(f2_thvb(kk));
                                } else {
                                    const Real z_c_r = static_cast<Real>(h_zs.eval_col(h1c, h2c, kk));
                                    thv_f = static_cast<double>(r_thvb.eval_at_z(z_c_r));
                                    if (slope_e) {
                                        const Real z_e_r = static_cast<Real>(h_zs.eval_col(h1e, h2e, kk));
                                        const double zx_e = (static_cast<double>(z_e_r) - static_cast<double>(z_c_r)) * inv_dx;
                                        if (zx_e != 0.0) {
                                            dphi_dx -= zx_e * 0.5 * (static_cast<double>(rc_gz(j, i, kk)) +
                                                                     static_cast<double>(rc_gz(j, ip, kk)));
                                        }
                                        thv_f = 0.5 * (thv_f + static_cast<double>(r_thvb.eval_at_z(z_e_r)));
                                    }
                                }
                                double cor_u = 0.0;
                                const double u_cur = static_cast<double>(s_u(e, kk, gj, gi + 1));
                                if (has_cor || use_msf) {
                                    const double v_at_u = 0.25 * (static_cast<double>(s_v(e, kk, gj, gi)) +
                                                                  static_cast<double>(s_v(e, kk, gj + 1, gi)) +
                                                                  static_cast<double>(s_v(e, kk, gj, gip)) +
                                                                  static_cast<double>(s_v(e, kk, gj + 1, gip)));
                                    if (has_cor) cor_u = f_u * v_at_u;
                                    if (use_msf) cor_u += v_at_u * (u_cur * dm_dy_u - v_at_u * dm_dx_u);
                                }
                                return static_cast<float>(u_cur +
                                                          beta * dt * (cor_u - m_e * thv_f * dphi_dx));
                            };

                            if (use_sram_2b && team.team_size() == T * T) {
                                FfslScratchF3D s_r(team.team_scratch(0), 5, T, TPAD);
                                FfslScratchF3D s_q(team.team_scratch(0), 6, T, TPAD);
                                const int tid0 = team.team_rank();
                                const int lj_g = tid0 & 15;
                                const int li_g = tid0 >> 4;
                                const int li_r = tid0 & 15;
                                const int lj_r = tid0 >> 4;
                                const bool ok_g = (lj_g < jcnt && li_g < icnt);
                                const bool ok_r = (lj_r < jcnt && li_r < icnt);

                                // Producer 2D column invariants (hoisted ONCE per column!)
                                const int jr   = j0 + lj_r, ir = i0 + li_r;
                                const int ip_r = ok_r ? ((ir + 1 == nx) ? 0 : (ir + 1)) : 0;
                                const int gj_r = ng + jr, gi_r = ng + ir, gip_r = ng + ip_r;
                                const double im2_c_r = (ok_r && use_msf) ? static_cast<double>(im2f(jr, ir))   : 1.0;
                                const double im2_e_r = (ok_r && use_msf) ? static_cast<double>(im2f(jr, ip_r)) : 1.0;
                                const double f_u_r   = (ok_r && has_cor) ? (0.5 * (cor(jr, ir) + cor(jr, ip_r))) : 0.0;
                                const double m_e_r   = ok_r ? msf_face_x(m2d, use_msf, jr, ir, ip_r) : 1.0;
                                double dm_dx_r = 0.0, dm_dy_r = 0.0;
                                if (ok_r && use_msf) {
                                    msf_grad_face_x(m2d, true, jr, ir, ip_r, ny, per_y, inv_dx, inv_dy, dm_dx_r, dm_dy_r);
                                }
                                const bool slope_e_r = ok_r ? ((fmask(jr, ir) & FLAT_SLOPE_E) != 0u) : false;
                                const float h1c_r    = ok_r ? h1_2d(jr, ir) : 0.0f;
                                const float h2c_r    = ok_r ? h2_2d(jr, ir) : 0.0f;
                                const float h1e_r    = (ok_r && slope_e_r) ? h1_2d(jr, ip_r) : h1c_r;
                                const float h2e_r    = (ok_r && slope_e_r) ? h2_2d(jr, ip_r) : h2c_r;
                                const bool flat0_e_r = use_flat_lut_s2 && !slope_e_r && (h1c_r == 0.0f) && (h2c_r == 0.0f);

                                // Consumer 2D column invariants (hoisted ONCE per column — 0 h1/h2 loads in k loop!)
                                const int jg   = j0 + lj_g, ig = i0 + li_g;
                                const int ip_g = ok_g ? ((ig + 1 == nx) ? 0 : (ig + 1)) : 0;
                                const int gj_g = ng + jg, gi_g = ng + ig, gip_g = ng + ip_g;
                                const double im2_c_g = (ok_g && use_msf) ? static_cast<double>(im2f(jg, ig))   : 1.0;
                                const double im2_e_g = (ok_g && use_msf) ? static_cast<double>(im2f(jg, ip_g)) : 1.0;
                                const double f_u_g   = (ok_g && has_cor) ? (0.5 * (cor(jg, ig) + cor(jg, ip_g))) : 0.0;
                                const double m_e_g   = ok_g ? msf_face_x(m2d, use_msf, jg, ig, ip_g) : 1.0;
                                double dm_dx_g = 0.0, dm_dy_g = 0.0;
                                if (ok_g && use_msf) {
                                    msf_grad_face_x(m2d, true, jg, ig, ip_g, ny, per_y, inv_dx, inv_dy, dm_dx_g, dm_dy_g);
                                }
                                const bool slope_e_g = ok_g ? ((fmask(jg, ig) & FLAT_SLOPE_E) != 0u) : false;
                                const float h1c_g    = ok_g ? h1_2d(jg, ig) : 0.0f;
                                const float h2c_g    = ok_g ? h2_2d(jg, ig) : 0.0f;
                                const float h1e_g    = (ok_g && slope_e_g) ? h1_2d(jg, ip_g) : h1c_g;
                                const float h2e_g    = (ok_g && slope_e_g) ? h2_2d(jg, ip_g) : h2c_g;
                                const bool flat0_e_g = use_flat_lut_s2 && !slope_e_g && (h1c_g == 0.0f) && (h2c_g == 0.0f);

                                float fr_prev = 0.0f, fq_prev = 0.0f;

                                const int k_pre = Kokkos::min(nz, 4);
                                if (ok_r) {
                                    for (int kp = 0; kp < k_pre; ++kp) {
                                        s_r(kp % 5, lj_r, li_r) = eval_2b_r_col(jr, ir, ip_r, im2_c_r, im2_e_r, kp);
                                        s_q(kp % 6, lj_r, li_r) = eval_2b_q_col(jr, ir, ip_r, gj_r, gi_r, gip_r,
                                                                                f_u_r, m_e_r, dm_dx_r, dm_dy_r,
                                                                                slope_e_r, flat0_e_r,
                                                                                h1c_r, h2c_r, h1e_r, h2e_r, kp);
                                    }
                                }
                                team.team_barrier();

                                for (int k = 0; k < nz; ++k) {
                                    if (k >= 1 && k + 3 < nz) {
                                        const int kn = k + 3;
                                        if (ok_r) {
                                            s_r(kn % 5, lj_r, li_r) = eval_2b_r_col(jr, ir, ip_r, im2_c_r, im2_e_r, kn);
                                            s_q(kn % 6, lj_r, li_r) = eval_2b_q_col(jr, ir, ip_r, gj_r, gi_r, gip_r,
                                                                                    f_u_r, m_e_r, dm_dx_r, dm_dy_r,
                                                                                    slope_e_r, flat0_e_r,
                                                                                    h1c_r, h2c_r, h1e_r, h2e_r, kn);
                                        }
                                        team.team_barrier();
                                    }
                                    if (ok_g) {
                                        auto get_dz = [&](int kk) {
                                            return slope_e_g
                                                ? (0.5f * (dz_grid.eval_col_f32(h1c_g, h2c_g, kk) + dz_grid.eval_col_f32(h1e_g, h2e_g, kk)))
                                                : dz_grid.eval_col_f32(h1c_g, h2c_g, kk);
                                        };
                                        auto get_r = [&](int kk) {
                                            return (kk >= k - 1 && kk <= k + 3)
                                                ? s_r(kk % 5, lj_g, li_g)
                                                : eval_2b_r_col(jg, ig, ip_g, im2_c_g, im2_e_g, kk);
                                        };
                                        auto get_q = [&](int kk) {
                                            return (kk >= k - 2 && kk <= k + 3)
                                                ? s_q(kk % 6, lj_g, li_g)
                                                : eval_2b_q_col(jg, ig, ip_g, gj_g, gi_g, gip_g,
                                                                f_u_g, m_e_g, dm_dx_g, dm_dy_g,
                                                                slope_e_g, flat0_e_g,
                                                                h1c_g, h2c_g, h1e_g, h2e_g, kk);
                                        };
                                        float fr_cur = 0.0f, fq_cur = 0.0f;
                                        if (k < nz - 1) {
                                            const float om_f = 0.5f * (static_cast<float>(w_b(jg, ig, k + 1)) +
                                                                       static_cast<float>(w_b(jg, ip_g, k + 1)));
                                            ffsl_z_face_1s_f32(k + 1, nz, om_f * dt_half_f, false, get_dz, get_r, get_q, fr_cur, fq_cur);
                                        }
                                        const float dzk     = get_dz(k);
                                        const float m_old_k = s_r(k % 5, lj_g, li_g) * dzk;
                                        const float m_new_k = m_old_k - (fr_cur - fr_prev);
                                        const float m_floor = 1.0e-12f * dzk;
                                        rb(jg, ig, k) = Kokkos::max(m_floor, m_new_k) / dzk;
                                        const float q_c = s_q(k % 6, lj_g, li_g);
                                        qb(jg, ig, k) = (m_new_k > m_floor) ? ((m_old_k * q_c - (fq_cur - fq_prev)) / m_new_k) : q_c;
                                        fr_prev = fr_cur;
                                        fq_prev = fq_cur;
                                    }
                                    team.team_barrier();
                                }
                            } else {
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                                    const int lj = idx >> 4, li = idx & 15;
                                    if (lj >= jcnt || li >= icnt) return;
                                    const int j  = j0 + lj, i = i0 + li;
                                    const int ip = (i + 1 == nx) ? 0 : (i + 1);
                                    const int gj = ng + j, gi = ng + i, gip = ng + ip;
                                    const double im2_c = use_msf ? static_cast<double>(im2f(j, i))  : 1.0;
                                    const double im2_e = use_msf ? static_cast<double>(im2f(j, ip)) : 1.0;
                                    const double f_u   = has_cor ? (0.5 * (cor(j, i) + cor(j, ip))) : 0.0;
                                    const double m_e   = msf_face_x(m2d, use_msf, j, i, ip);
                                    double dm_dx_u = 0.0, dm_dy_u = 0.0;
                                    msf_grad_face_x(m2d, use_msf, j, i, ip, ny, per_y, inv_dx, inv_dy, dm_dx_u, dm_dy_u);
                                    const bool slope_e = (fmask(j, i) & FLAT_SLOPE_E) != 0u;
                                    const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                                    const float h1e = slope_e ? h1_2d(j, ip) : h1c;
                                    const float h2e = slope_e ? h2_2d(j, ip) : h2c;
                                    const bool flat0_e = use_flat_lut_s2 && !slope_e && (h1c == 0.0f) && (h2c == 0.0f);
                                    float r_col[MAX_NZ], q_col[MAX_NZ];
                                    for (int k = 0; k < nz; ++k) {
                                        r_col[k] = eval_2b_r_col(j, i, ip, im2_c, im2_e, k);
                                        q_col[k] = eval_2b_q_col(j, i, ip, gj, gi, gip, f_u, m_e, dm_dx_u, dm_dy_u,
                                                                 slope_e, flat0_e,
                                                                 h1c, h2c, h1e, h2e, k);
                                    }
                                    auto get_dz = [&](int k) {
                                        return slope_e
                                            ? (0.5f * (dz_grid.eval_col_f32(h1c, h2c, k) + dz_grid.eval_col_f32(h1e, h2e, k)))
                                            : dz_grid.eval_col_f32(h1c, h2c, k);
                                    };
                                    auto get_r  = [&](int k) { return r_col[k]; };
                                    auto get_q  = [&](int k) { return q_col[k]; };
                                    float fr_prev = 0.0f, fq_prev = 0.0f;
                                    for (int k = 0; k < nz; ++k) {
                                        float fr_cur = 0.0f, fq_cur = 0.0f;
                                        if (k < nz - 1) {
                                            const float om_f = 0.5f * (static_cast<float>(w_b(j, i, k + 1)) +
                                                                       static_cast<float>(w_b(j, ip, k + 1)));
                                            ffsl_z_face_1s_f32(k + 1, nz, om_f * dt_half_f, false, get_dz, get_r, get_q, fr_cur, fq_cur);
                                        }
                                        const float dzk     = get_dz(k);
                                        const float m_old_k = r_col[k] * dzk;
                                        const float m_new_k = m_old_k - (fr_cur - fr_prev);
                                        const float m_floor = 1.0e-12f * dzk;
                                        rb(j, i, k) = Kokkos::max(m_floor, m_new_k) / dzk;
                                        const float q_c = q_col[k];
                                        qb(j, i, k) = (m_new_k > m_floor) ? ((m_old_k * q_c - (fq_cur - fq_prev)) / m_new_k) : q_c;
                                        fr_prev = fr_cur; fq_prev = fq_cur;
                                    }
                                });
                            }
                        });
                }
#else
                Kokkos::parallel_for(
                    "ffsl3d.ffsl_2b_setup_z1",
                    make_ffsl_mixed_policy_2d(ny, n_u),
                    KOKKOS_LAMBDA(int j, int i) {
                        const int ip  = (i + 1) % nx;
                        const int gj  = ng + j, gi = ng + i, gip = ng + ip;
                        const double f_u   = has_cor ? (0.5 * (cor(j, i) + cor(j, ip))) : 0.0;
                        const double im2_c = use_msf ? static_cast<double>(im2f(j, i)) : 1.0;
                        const double im2_e = use_msf ? static_cast<double>(im2f(j, ip)) : 1.0;
                        const double m_e   = msf_face_x(m2d, use_msf, j, i, ip);
                        double dm_dx_u = 0.0, dm_dy_u = 0.0;
                        msf_grad_face_x(m2d, use_msf, j, i, ip, ny, per_y, inv_dx, inv_dy, dm_dx_u, dm_dy_u);
                        const bool slope_e = (fmask(j, i) & FLAT_SLOPE_E) != 0u;
                        const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                        const float h1e = slope_e ? h1_2d(j, ip) : h1c;
                        const float h2e = slope_e ? h2_2d(j, ip) : h2c;
                        const bool flat0_e = use_flat_lut_s2 && !slope_e && (h1c == 0.0f) && (h2c == 0.0f);
                        float r_col[MAX_NZ], q_col[MAX_NZ];
                        for (int k = 0; k < nz; ++k) {
                            r_col[k] = static_cast<float>(0.5 * (im2_c * rdry(e, k, j, i) + im2_e * rdry(e, k, j, ip)));
                            const double phin_c = phys::cp * static_cast<double>(s_pip(e, k, gj, gi));
                            const double phin_e = phys::cp * static_cast<double>(s_pip(e, k, gj, gip));
                            double dphi_dx = (phin_e - phin_c) * inv_dx;
                            double thv_f;
                            if (flat0_e) {
                                thv_f = static_cast<double>(f2_thvb(k));
                            } else {
                                const Real z_c_r = static_cast<Real>(h_zs.eval_col(h1c, h2c, k));
                                thv_f = static_cast<double>(r_thvb.eval_at_z(z_c_r));
                                if (slope_e) {
                                    const Real z_e_r = static_cast<Real>(h_zs.eval_col(h1e, h2e, k));
                                    const double zx_e = (static_cast<double>(z_e_r) - static_cast<double>(z_c_r)) * inv_dx;
                                    if (zx_e != 0.0) {
                                        dphi_dx -= zx_e * 0.5 * (static_cast<double>(rc_gz(j, i, k)) +
                                                                 static_cast<double>(rc_gz(j, ip, k)));
                                    }
                                    thv_f = 0.5 * (thv_f + static_cast<double>(r_thvb.eval_at_z(z_e_r)));
                                }
                            }
                            double cor_u = 0.0;
                            const double u_cur = static_cast<double>(s_u(e, k, gj, gi + 1));
                            if (has_cor || use_msf) {
                                const double v_at_u = 0.25 * (static_cast<double>(s_v(e, k, gj, gi)) +
                                                              static_cast<double>(s_v(e, k, gj + 1, gi)) +
                                                              static_cast<double>(s_v(e, k, gj, gip)) +
                                                              static_cast<double>(s_v(e, k, gj + 1, gip)));
                                if (has_cor) cor_u = f_u * v_at_u;
                                if (use_msf) cor_u += v_at_u * (u_cur * dm_dy_u - v_at_u * dm_dx_u);
                            }
                            q_col[k] = static_cast<float>(u_cur +
                                                          beta * dt * (cor_u - m_e * thv_f * dphi_dx));
                        }
                        auto get_dz = [&](int k) {
                            return slope_e
                                ? (0.5f * (dz_grid.eval_col_f32(h1c, h2c, k) + dz_grid.eval_col_f32(h1e, h2e, k)))
                                : dz_grid.eval_col_f32(h1c, h2c, k);
                        };
                        auto get_r  = [&](int k) { return r_col[k]; };
                        auto get_q  = [&](int k) { return q_col[k]; };
                        float fr_prev = 0.0f, fq_prev = 0.0f;
                        for (int k = 0; k < nz; ++k) {
                            float fr_cur = 0.0f, fq_cur = 0.0f;
                            if (k < nz - 1) {
                                const float om_f = 0.5f * (static_cast<float>(w_b(j, i, k + 1)) +
                                                           static_cast<float>(w_b(j, ip, k + 1)));
                                ffsl_z_face_1s_f32(k + 1, nz, om_f * dt_half_f, false, get_dz, get_r, get_q, fr_cur, fq_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = r_col[k] * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev);
                            const float m_floor = 1.0e-12f * dzk;
                            rb(j, i, k) = Kokkos::max(m_floor, m_new_k) / dzk;
                            const float q_c = q_col[k];
                            qb(j, i, k) = (m_new_k > m_floor) ? ((m_old_k * q_c - (fq_cur - fq_prev)) / m_new_k) : q_c;
                            fr_prev = fr_cur; fq_prev = fq_cur;
                        }
                    });
#endif
            } else {
                Kokkos::parallel_for(
                    "ffsl3d.ffsl_2b_setup",
                    make_ffsl_mixed_policy_2d(ny, n_u),
                    KOKKOS_LAMBDA(int j, int i) {
                        const int ip  = (i + 1) % nx;
                        const int gj  = ng + j, gi = ng + i, gip = ng + ip;
                        const double f_u   = has_cor ? (0.5 * (cor(j, i) + cor(j, ip))) : 0.0;
                        const double im2_c = use_msf ? static_cast<double>(im2f(j, i)) : 1.0;
                        const double im2_e = use_msf ? static_cast<double>(im2f(j, ip)) : 1.0;
                        const double m_e   = msf_face_x(m2d, use_msf, j, i, ip);
                        double dm_dx_u = 0.0, dm_dy_u = 0.0;
                        msf_grad_face_x(m2d, use_msf, j, i, ip, ny, per_y, inv_dx, inv_dy, dm_dx_u, dm_dy_u);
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
                            const double u_cur = static_cast<double>(s_u(e, k, gj, gi + 1));
                            if (has_cor || use_msf) {
                                const double v_at_u = 0.25 * (static_cast<double>(s_v(e, k, gj, gi)) +
                                                              static_cast<double>(s_v(e, k, gj + 1, gi)) +
                                                              static_cast<double>(s_v(e, k, gj, gip)) +
                                                              static_cast<double>(s_v(e, k, gj + 1, gip)));
                                if (has_cor) cor_u = f_u * v_at_u;
                                if (use_msf) cor_u += v_at_u * (u_cur * dm_dy_u - v_at_u * dm_dx_u);
                            }
                            qa(j, i, k) = static_cast<float>(u_cur +
                                                             beta * dt * (cor_u - m_e * thv_f * dphi_dx));
                        }
                    });
                ffsl_sweep_z_1s_f32_dev(ny, n_u, nz, nx, ny, 0.5 * dt, false, VelMode::StaggerU,
                                        dz_stu_acc, w_b, ra, qa, rb, qb, true);
            }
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
                "ffsl3d.save_un_2b_copy",
                make_ffsl_policy_3d(ny, nx + 1, nz),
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

        // 2C. Fused Meridional momentum advection setup + Z1 sweep for staggered v* -> (rb, qb)
        //     16x17 bank-free 5+6 slice SRAM ring (11.7 KB, 256 threads = 1 col/thread -> 4-8 blocks/SM on SM90,
        //     4x fewer registers, hoisted 2D invariants + flat-LUT fast path, full 64-128 B coalescing)!
        const int n_v = per_y ? ny : (ny - 1);
        if (n_v > 0) {
            if (nz <= MAX_NZ) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                {
                    using FfslScratchF3D = Kokkos::View<float***, Kokkos::LayoutRight, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                    constexpr int T2M    = TILE_N;
                    constexpr int T2MPAD = TILE_N + 1;
                    const int ntx = (nx  + T2M - 1) / T2M;
                    const int nty = (n_v + T2M - 1) / T2M;
                    const size_t shmem_2c_req =
                        FfslScratchF3D::shmem_size(5, T2M, T2MPAD) +
                        FfslScratchF3D::shmem_size(6, T2M, T2MPAD);
                    const size_t shmem_2c_max = static_cast<size_t>(Kokkos::TeamPolicy<ExecSpace>::scratch_size_max(0));
                    const bool use_sram_2c = (shmem_2c_req + 768u <= shmem_2c_max);
                    Kokkos::parallel_for(
                        "ffsl3d.ffsl_2c_setup_z1_sram",
                        make_ffsl_trans_team_policy(nty * ntx, use_sram_2c ? shmem_2c_req : 0u),
                        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                            constexpr int T    = TILE_N;
                            constexpr int TPAD = TILE_N + 1;
                            const int tx   = team.league_rank() % ntx;
                            const int ty   = team.league_rank() / ntx;
                            const int j0   = ty * T;
                            const int i0   = tx * T;
                            const int jcnt = Kokkos::min(int(T), n_v - j0);
                            const int icnt = Kokkos::min(int(T), nx - i0);

                            auto eval_2c_r_col = [&](int j, int jp, int i, double im2_c, double im2_n, int kk) -> float {
                                return static_cast<float>(0.5 * (im2_c * rdry(e, kk, j, i) + im2_n * rdry(e, kk, jp, i)));
                            };
                            auto eval_2c_q_col = [&](int j, int jp, int i, int gj, int gjp, int gi,
                                                     double f_v, double m_n, double dm_dx_v, double dm_dy_v,
                                                     bool slope_n, bool flat0_n,
                                                     float h1c, float h2c, float h1n, float h2n, int kk) -> float {
                                const double phin_c = phys::cp * static_cast<double>(s_pip(e, kk, gj, gi));
                                const double phin_n = phys::cp * static_cast<double>(s_pip(e, kk, gjp, gi));
                                double dphi_dy = (phin_n - phin_c) * inv_dy;
                                double thv_f;
                                if (flat0_n) {
                                    thv_f = static_cast<double>(f2_thvb(kk));
                                } else {
                                    const Real z_c_r = static_cast<Real>(h_zs.eval_col(h1c, h2c, kk));
                                    thv_f = static_cast<double>(r_thvb.eval_at_z(z_c_r));
                                    if (slope_n) {
                                        const Real z_n_r = static_cast<Real>(h_zs.eval_col(h1n, h2n, kk));
                                        const double zy_n = (static_cast<double>(z_n_r) - static_cast<double>(z_c_r)) * inv_dy;
                                        if (zy_n != 0.0) {
                                            dphi_dy -= zy_n * 0.5 * (static_cast<double>(rc_gz(j, i, kk)) +
                                                                     static_cast<double>(rc_gz(jp, i, kk)));
                                        }
                                        thv_f = 0.5 * (thv_f + static_cast<double>(r_thvb.eval_at_z(z_n_r)));
                                    }
                                }
                                double cor_v = 0.0;
                                const double v_cur = static_cast<double>(s_v(e, kk, gj + 1, gi));
                                if (has_cor || use_msf) {
                                    const double u_at_v = 0.25 * (static_cast<double>(s_u(e, kk, gj, gi)) +
                                                                  static_cast<double>(s_u(e, kk, gj, gi + 1)) +
                                                                  static_cast<double>(s_u(e, kk, gjp, gi)) +
                                                                  static_cast<double>(s_u(e, kk, gjp, gi + 1)));
                                    if (has_cor) cor_v = -f_v * u_at_v;
                                    if (use_msf) cor_v -= u_at_v * (u_at_v * dm_dy_v - v_cur * dm_dx_v);
                                }
                                return static_cast<float>(v_cur +
                                                          beta * dt * (cor_v - m_n * thv_f * dphi_dy));
                            };

                            if (use_sram_2c && team.team_size() == T * T) {
                                FfslScratchF3D s_r(team.team_scratch(0), 5, T, TPAD);
                                FfslScratchF3D s_q(team.team_scratch(0), 6, T, TPAD);
                                const int tid0 = team.team_rank();
                                const int lj_g = tid0 & 15;
                                const int li_g = tid0 >> 4;
                                const int li_r = tid0 & 15;
                                const int lj_r = tid0 >> 4;
                                const bool ok_g = (lj_g < jcnt && li_g < icnt);
                                const bool ok_r = (lj_r < jcnt && li_r < icnt);

                                // Producer 2D column invariants (hoisted ONCE per column!)
                                const int jr   = j0 + lj_r, ir = i0 + li_r;
                                const int jp_r = ok_r ? ((jr + 1 == ny) ? 0 : (jr + 1)) : 0;
                                const int gj_r = ng + jr, gjp_r = ng + jp_r, gi_r = ng + ir;
                                const double im2_c_r = (ok_r && use_msf) ? static_cast<double>(im2f(jr, ir))   : 1.0;
                                const double im2_n_r = (ok_r && use_msf) ? static_cast<double>(im2f(jp_r, ir)) : 1.0;
                                const double f_v_r   = (ok_r && has_cor) ? (0.5 * (cor(jr, ir) + cor(jp_r, ir))) : 0.0;
                                const double m_n_r   = ok_r ? msf_face_y(m2d, use_msf, jr, jp_r, ir) : 1.0;
                                double dm_dx_r = 0.0, dm_dy_r = 0.0;
                                if (ok_r && use_msf) {
                                    msf_grad_face_y(m2d, true, jr, jp_r, ir, nx, per_x, inv_dx, inv_dy, dm_dx_r, dm_dy_r);
                                }
                                const bool slope_n_r = ok_r ? ((fmask(jr, ir) & FLAT_SLOPE_N) != 0u) : false;
                                const float h1c_r    = ok_r ? h1_2d(jr, ir) : 0.0f;
                                const float h2c_r    = ok_r ? h2_2d(jr, ir) : 0.0f;
                                const float h1n_r    = (ok_r && slope_n_r) ? h1_2d(jp_r, ir) : h1c_r;
                                const float h2n_r    = (ok_r && slope_n_r) ? h2_2d(jp_r, ir) : h2c_r;
                                const bool flat0_n_r = use_flat_lut_s2 && !slope_n_r && (h1c_r == 0.0f) && (h2c_r == 0.0f);

                                // Consumer 2D column invariants (hoisted ONCE per column!)
                                const int jg   = j0 + lj_g, ig = i0 + li_g;
                                const int jp_g = ok_g ? ((jg + 1 == ny) ? 0 : (jg + 1)) : 0;
                                const int gj_g = ng + jg, gjp_g = ng + jp_g, gi_g = ng + ig;
                                const double im2_c_g = (ok_g && use_msf) ? static_cast<double>(im2f(jg, ig))   : 1.0;
                                const double im2_n_g = (ok_g && use_msf) ? static_cast<double>(im2f(jp_g, ig)) : 1.0;
                                const double f_v_g   = (ok_g && has_cor) ? (0.5 * (cor(jg, ig) + cor(jp_g, ig))) : 0.0;
                                const double m_n_g   = ok_g ? msf_face_y(m2d, use_msf, jg, jp_g, ig) : 1.0;
                                double dm_dx_g = 0.0, dm_dy_g = 0.0;
                                if (ok_g && use_msf) {
                                    msf_grad_face_y(m2d, true, jg, jp_g, ig, nx, per_x, inv_dx, inv_dy, dm_dx_g, dm_dy_g);
                                }
                                const bool slope_n_g = ok_g ? ((fmask(jg, ig) & FLAT_SLOPE_N) != 0u) : false;
                                const float h1c_g    = ok_g ? h1_2d(jg, ig) : 0.0f;
                                const float h2c_g    = ok_g ? h2_2d(jg, ig) : 0.0f;
                                const float h1n_g    = (ok_g && slope_n_g) ? h1_2d(jp_g, ig) : h1c_g;
                                const float h2n_g    = (ok_g && slope_n_g) ? h2_2d(jp_g, ig) : h2c_g;
                                const bool flat0_n_g = use_flat_lut_s2 && !slope_n_g && (h1c_g == 0.0f) && (h2c_g == 0.0f);

                                float fr_prev = 0.0f, fq_prev = 0.0f;

                                const int k_pre = Kokkos::min(nz, 4);
                                if (ok_r) {
                                    for (int kp = 0; kp < k_pre; ++kp) {
                                        s_r(kp % 5, lj_r, li_r) = eval_2c_r_col(jr, jp_r, ir, im2_c_r, im2_n_r, kp);
                                        s_q(kp % 6, lj_r, li_r) = eval_2c_q_col(jr, jp_r, ir, gj_r, gjp_r, gi_r,
                                                                                f_v_r, m_n_r, dm_dx_r, dm_dy_r,
                                                                                slope_n_r, flat0_n_r,
                                                                                h1c_r, h2c_r, h1n_r, h2n_r, kp);
                                    }
                                }
                                team.team_barrier();

                                for (int k = 0; k < nz; ++k) {
                                    if (k >= 1 && k + 3 < nz) {
                                        const int kn = k + 3;
                                        if (ok_r) {
                                            s_r(kn % 5, lj_r, li_r) = eval_2c_r_col(jr, jp_r, ir, im2_c_r, im2_n_r, kn);
                                            s_q(kn % 6, lj_r, li_r) = eval_2c_q_col(jr, jp_r, ir, gj_r, gjp_r, gi_r,
                                                                                    f_v_r, m_n_r, dm_dx_r, dm_dy_r,
                                                                                    slope_n_r, flat0_n_r,
                                                                                    h1c_r, h2c_r, h1n_r, h2n_r, kn);
                                        }
                                        team.team_barrier();
                                    }
                                    if (ok_g) {
                                        auto get_dz = [&](int kk) {
                                            return slope_n_g
                                                ? (0.5f * (dz_grid.eval_col_f32(h1c_g, h2c_g, kk) + dz_grid.eval_col_f32(h1n_g, h2n_g, kk)))
                                                : dz_grid.eval_col_f32(h1c_g, h2c_g, kk);
                                        };
                                        auto get_r = [&](int kk) {
                                            return (kk >= k - 1 && kk <= k + 3)
                                                ? s_r(kk % 5, lj_g, li_g)
                                                : eval_2c_r_col(jg, jp_g, ig, im2_c_g, im2_n_g, kk);
                                        };
                                        auto get_q = [&](int kk) {
                                            return (kk >= k - 2 && kk <= k + 3)
                                                ? s_q(kk % 6, lj_g, li_g)
                                                : eval_2c_q_col(jg, jp_g, ig, gj_g, gjp_g, gi_g,
                                                                f_v_g, m_n_g, dm_dx_g, dm_dy_g,
                                                                slope_n_g, flat0_n_g,
                                                                h1c_g, h2c_g, h1n_g, h2n_g, kk);
                                        };
                                        float fr_cur = 0.0f, fq_cur = 0.0f;
                                        if (k < nz - 1) {
                                            const float om_f = 0.5f * (static_cast<float>(w_b(jg, ig, k + 1)) +
                                                                       static_cast<float>(w_b(jp_g, ig, k + 1)));
                                            ffsl_z_face_1s_f32(k + 1, nz, om_f * dt_half_f, false, get_dz, get_r, get_q, fr_cur, fq_cur);
                                        }
                                        const float dzk     = get_dz(k);
                                        const float m_old_k = s_r(k % 5, lj_g, li_g) * dzk;
                                        const float m_new_k = m_old_k - (fr_cur - fr_prev);
                                        const float m_floor = 1.0e-12f * dzk;
                                        rb(jg, ig, k) = Kokkos::max(m_floor, m_new_k) / dzk;
                                        const float q_c = s_q(k % 6, lj_g, li_g);
                                        qb(jg, ig, k) = (m_new_k > m_floor) ? ((m_old_k * q_c - (fq_cur - fq_prev)) / m_new_k) : q_c;
                                        fr_prev = fr_cur;
                                        fq_prev = fq_cur;
                                    }
                                    team.team_barrier();
                                }
                            } else {
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                                    const int lj = idx >> 4, li = idx & 15;
                                    if (lj >= jcnt || li >= icnt) return;
                                    const int j  = j0 + lj, i = i0 + li;
                                    const int jp = (j + 1 == ny) ? 0 : (j + 1);
                                    const int gj = ng + j, gjp = ng + jp, gi = ng + i;
                                    const double im2_c = use_msf ? static_cast<double>(im2f(j, i))  : 1.0;
                                    const double im2_n = use_msf ? static_cast<double>(im2f(jp, i)) : 1.0;
                                    const double f_v   = has_cor ? (0.5 * (cor(j, i) + cor(jp, i))) : 0.0;
                                    const double m_n   = msf_face_y(m2d, use_msf, j, jp, i);
                                    double dm_dx_v = 0.0, dm_dy_v = 0.0;
                                    msf_grad_face_y(m2d, use_msf, j, jp, i, nx, per_x, inv_dx, inv_dy, dm_dx_v, dm_dy_v);
                                    const bool slope_n = (fmask(j, i) & FLAT_SLOPE_N) != 0u;
                                    const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                                    const float h1n = slope_n ? h1_2d(jp, i) : h1c;
                                    const float h2n = slope_n ? h2_2d(jp, i) : h2c;
                                    const bool flat0_n = use_flat_lut_s2 && !slope_n && (h1c == 0.0f) && (h2c == 0.0f);
                                    float r_col[MAX_NZ], q_col[MAX_NZ];
                                    for (int k = 0; k < nz; ++k) {
                                        r_col[k] = eval_2c_r_col(j, jp, i, im2_c, im2_n, k);
                                        q_col[k] = eval_2c_q_col(j, jp, i, gj, gjp, gi, f_v, m_n, dm_dx_v, dm_dy_v,
                                                                 slope_n, flat0_n,
                                                                 h1c, h2c, h1n, h2n, k);
                                    }
                                    auto get_dz = [&](int k) {
                                        return slope_n
                                            ? (0.5f * (dz_grid.eval_col_f32(h1c, h2c, k) + dz_grid.eval_col_f32(h1n, h2n, k)))
                                            : dz_grid.eval_col_f32(h1c, h2c, k);
                                    };
                                    auto get_r  = [&](int k) { return r_col[k]; };
                                    auto get_q  = [&](int k) { return q_col[k]; };
                                    float fr_prev = 0.0f, fq_prev = 0.0f;
                                    for (int k = 0; k < nz; ++k) {
                                        float fr_cur = 0.0f, fq_cur = 0.0f;
                                        if (k < nz - 1) {
                                            const float om_f = 0.5f * (static_cast<float>(w_b(j, i, k + 1)) +
                                                                       static_cast<float>(w_b(jp, i, k + 1)));
                                            ffsl_z_face_1s_f32(k + 1, nz, om_f * dt_half_f, false, get_dz, get_r, get_q, fr_cur, fq_cur);
                                        }
                                        const float dzk     = get_dz(k);
                                        const float m_old_k = r_col[k] * dzk;
                                        const float m_new_k = m_old_k - (fr_cur - fr_prev);
                                        const float m_floor = 1.0e-12f * dzk;
                                        rb(j, i, k) = Kokkos::max(m_floor, m_new_k) / dzk;
                                        const float q_c = q_col[k];
                                        qb(j, i, k) = (m_new_k > m_floor) ? ((m_old_k * q_c - (fq_cur - fq_prev)) / m_new_k) : q_c;
                                        fr_prev = fr_cur; fq_prev = fq_cur;
                                    }
                                });
                            }
                        });
                }
#else
                Kokkos::parallel_for(
                    "ffsl3d.ffsl_2c_setup_z1",
                    make_ffsl_mixed_policy_2d(n_v, nx),
                    KOKKOS_LAMBDA(int j, int i) {
                        const int jp  = (j + 1) % ny;
                        const int gj  = ng + j, gjp = ng + jp, gi = ng + i;
                        const double f_v   = has_cor ? (0.5 * (cor(j, i) + cor(jp, i))) : 0.0;
                        const double im2_c = use_msf ? static_cast<double>(im2f(j, i)) : 1.0;
                        const double im2_n = use_msf ? static_cast<double>(im2f(jp, i)) : 1.0;
                        const double m_n   = msf_face_y(m2d, use_msf, j, jp, i);
                        double dm_dx_v = 0.0, dm_dy_v = 0.0;
                        msf_grad_face_y(m2d, use_msf, j, jp, i, nx, per_x, inv_dx, inv_dy, dm_dx_v, dm_dy_v);
                        const bool slope_n = (fmask(j, i) & FLAT_SLOPE_N) != 0u;
                        const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                        const float h1n = slope_n ? h1_2d(jp, i) : h1c;
                        const float h2n = slope_n ? h2_2d(jp, i) : h2c;
                        const bool flat0_n = use_flat_lut_s2 && !slope_n && (h1c == 0.0f) && (h2c == 0.0f);
                        float r_col[MAX_NZ], q_col[MAX_NZ];
                        for (int k = 0; k < nz; ++k) {
                            r_col[k] = static_cast<float>(0.5 * (im2_c * rdry(e, k, j, i) + im2_n * rdry(e, k, jp, i)));
                            const double phin_c = phys::cp * static_cast<double>(s_pip(e, k, gj, gi));
                            const double phin_n = phys::cp * static_cast<double>(s_pip(e, k, gjp, gi));
                            double dphi_dy = (phin_n - phin_c) * inv_dy;
                            double thv_f;
                            if (flat0_n) {
                                thv_f = static_cast<double>(f2_thvb(k));
                            } else {
                                const Real z_c_r = static_cast<Real>(h_zs.eval_col(h1c, h2c, k));
                                thv_f = static_cast<double>(r_thvb.eval_at_z(z_c_r));
                                if (slope_n) {
                                    const Real z_n_r = static_cast<Real>(h_zs.eval_col(h1n, h2n, k));
                                    const double zy_n = (static_cast<double>(z_n_r) - static_cast<double>(z_c_r)) * inv_dy;
                                    if (zy_n != 0.0) {
                                        dphi_dy -= zy_n * 0.5 * (static_cast<double>(rc_gz(j, i, k)) +
                                                                 static_cast<double>(rc_gz(jp, i, k)));
                                    }
                                    thv_f = 0.5 * (thv_f + static_cast<double>(r_thvb.eval_at_z(z_n_r)));
                                }
                            }
                            double cor_v = 0.0;
                            const double v_cur = static_cast<double>(s_v(e, k, gj + 1, gi));
                            if (has_cor || use_msf) {
                                const double u_at_v = 0.25 * (static_cast<double>(s_u(e, k, gj, gi)) +
                                                              static_cast<double>(s_u(e, k, gj, gi + 1)) +
                                                              static_cast<double>(s_u(e, k, gjp, gi)) +
                                                              static_cast<double>(s_u(e, k, gjp, gi + 1)));
                                if (has_cor) cor_v = -f_v * u_at_v;
                                if (use_msf) cor_v -= u_at_v * (u_at_v * dm_dy_v - v_cur * dm_dx_v);
                            }
                            q_col[k] = static_cast<float>(v_cur +
                                                          beta * dt * (cor_v - m_n * thv_f * dphi_dy));
                        }
                        auto get_dz = [&](int k) {
                            return slope_n
                                ? (0.5f * (dz_grid.eval_col_f32(h1c, h2c, k) + dz_grid.eval_col_f32(h1n, h2n, k)))
                                : dz_grid.eval_col_f32(h1c, h2c, k);
                        };
                        auto get_r  = [&](int k) { return r_col[k]; };
                        auto get_q  = [&](int k) { return q_col[k]; };
                        float fr_prev = 0.0f, fq_prev = 0.0f;
                        for (int k = 0; k < nz; ++k) {
                            float fr_cur = 0.0f, fq_cur = 0.0f;
                            if (k < nz - 1) {
                                const float om_f = 0.5f * (static_cast<float>(w_b(j, i, k + 1)) +
                                                           static_cast<float>(w_b(jp, i, k + 1)));
                                ffsl_z_face_1s_f32(k + 1, nz, om_f * dt_half_f, false, get_dz, get_r, get_q, fr_cur, fq_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = r_col[k] * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev);
                            const float m_floor = 1.0e-12f * dzk;
                            rb(j, i, k) = Kokkos::max(m_floor, m_new_k) / dzk;
                            const float q_c = q_col[k];
                            qb(j, i, k) = (m_new_k > m_floor) ? ((m_old_k * q_c - (fq_cur - fq_prev)) / m_new_k) : q_c;
                            fr_prev = fr_cur; fq_prev = fq_cur;
                        }
                    });
#endif
            } else {
                Kokkos::parallel_for(
                    "ffsl3d.ffsl_2c_setup",
                    make_ffsl_mixed_policy_2d(n_v, nx),
                    KOKKOS_LAMBDA(int j, int i) {
                        const int jp  = (j + 1) % ny;
                        const int gj  = ng + j, gjp = ng + jp, gi = ng + i;
                        const double f_v   = has_cor ? (0.5 * (cor(j, i) + cor(jp, i))) : 0.0;
                        const double im2_c = use_msf ? static_cast<double>(im2f(j, i)) : 1.0;
                        const double im2_n = use_msf ? static_cast<double>(im2f(jp, i)) : 1.0;
                        const double m_n   = msf_face_y(m2d, use_msf, j, jp, i);
                        double dm_dx_v = 0.0, dm_dy_v = 0.0;
                        msf_grad_face_y(m2d, use_msf, j, jp, i, nx, per_x, inv_dx, inv_dy, dm_dx_v, dm_dy_v);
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
                            const double v_cur = static_cast<double>(s_v(e, k, gj + 1, gi));
                            if (has_cor || use_msf) {
                                const double u_at_v = 0.25 * (static_cast<double>(s_u(e, k, gj, gi)) +
                                                              static_cast<double>(s_u(e, k, gj, gi + 1)) +
                                                              static_cast<double>(s_u(e, k, gjp, gi)) +
                                                              static_cast<double>(s_u(e, k, gjp, gi + 1)));
                                if (has_cor) cor_v = -f_v * u_at_v;
                                if (use_msf) cor_v -= u_at_v * (u_at_v * dm_dy_v - v_cur * dm_dx_v);
                            }
                            qa(j, i, k) = static_cast<float>(v_cur +
                                                             beta * dt * (cor_v - m_n * thv_f * dphi_dy));
                        }
                    });
                ffsl_sweep_z_1s_f32_dev(n_v, nx, nz, nx, ny, 0.5 * dt, false, VelMode::StaggerV,
                                        dz_stv_acc, w_b, ra, qa, rb, qb, true);
            }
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
                "ffsl3d.save_vn_2c_copy",
                make_ffsl_policy_3d(ny + 1, nx, nz),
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

        // Fused vertical momentum advection setup + Z1 sweep for interior w* -> (rb, qb)
        // 16x17 bank-free 5+6 slice SRAM ring (11.7 KB, 256 threads = 1 col/thread,
        // hoisted 2D invariants + flat-LUT fast path eliminating sin() on flat columns).
        if (nz > 1) {
            const int nwi = nz - 1;
            if (nwi <= MAX_NZ) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                {
                    using FfslScratchF3D = Kokkos::View<float***, Kokkos::LayoutRight, ExecSpace::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                    constexpr int T2M    = TILE_N;
                    constexpr int T2MPAD = TILE_N + 1;
                    const int ntx = (nx + T2M - 1) / T2M;
                    const int nty = (ny + T2M - 1) / T2M;
                    const size_t shmem_2d_req =
                        FfslScratchF3D::shmem_size(5, T2M, T2MPAD) +
                        FfslScratchF3D::shmem_size(6, T2M, T2MPAD);
                    const size_t shmem_2d_max = static_cast<size_t>(Kokkos::TeamPolicy<ExecSpace>::scratch_size_max(0));
                    const bool use_sram_2d = (shmem_2d_req + 768u <= shmem_2d_max);
                    Kokkos::parallel_for(
                        "ffsl3d.ffsl_2d_setup_z1_sram",
                        make_ffsl_trans_team_policy(nty * ntx, use_sram_2d ? shmem_2d_req : 0u),
                        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<ExecSpace>::member_type& team) {
                            constexpr int T    = TILE_N;
                            constexpr int TPAD = TILE_N + 1;
                            const int tx   = team.league_rank() % ntx;
                            const int ty   = team.league_rank() / ntx;
                            const int j0   = ty * T;
                            const int i0   = tx * T;
                            const int jcnt = Kokkos::min(int(T), ny - j0);
                            const int icnt = Kokkos::min(int(T), nx - i0);

                            auto eval_2d_r_col = [&](int j, int i, double im2_c, int kk) -> float {
                                return static_cast<float>(im2_c * 0.5 * (rdry(e, kk, j, i) + rdry(e, kk + 1, j, i)));
                            };
                            auto eval_2d_q_col = [&](int gj, int gi, float h1c, float h2c,
                                                     bool flat0, bool load_qcond, int kk) -> float {
                                double dzm = 0.0, thvm = 0.0, rw = 0.0, dwk = 1.0;
                                Real z0_r, z1_r;
                                if (flat0) {
                                    z0_r = static_cast<Real>(f2_zs(kk));
                                    z1_r = static_cast<Real>(f2_zs(kk + 1));
                                    dzm  = static_cast<double>(z1_r) - static_cast<double>(z0_r);
                                    thvm = 0.5 * (static_cast<double>(f2_thvb(kk)) + static_cast<double>(f2_thvb(kk + 1)));
                                    rw   = static_cast<double>(f2_rw(kk));
                                } else {
                                    compute_ray_dw_hoisted(h_zs, r_thvb, h1c, h2c, kk, adt, n2_floor, ray_z0, ray_depth, ray_amp,
                                                           dzm, thvm, rw, dwk);
                                    z0_r = static_cast<Real>(h_zs.eval_col(h1c, h2c, kk));
                                    z1_r = static_cast<Real>(h_zs.eval_col(h1c, h2c, kk + 1));
                                }
                                const double phin_lo = phys::cp * static_cast<double>(s_pip(e, kk, gj, gi));
                                const double phin_hi = phys::cp * static_cast<double>(s_pip(e, kk + 1, gj, gi));
                                const double dphi_dz = (phin_hi - phin_lo) / dzm;
                                const double thvpn_lo = compute_thvp_hoisted(static_cast<double>(s_thp(e, kk, gj, gi)), z0_r,
                                                                             r_thb, r_qvb, s_qv, e, kk, gj, gi, has_moist);
                                const double thvpn_hi = compute_thvp_hoisted(static_cast<double>(s_thp(e, kk + 1, gj, gi)), z1_r,
                                                                             r_thb, r_qvb, s_qv, e, kk + 1, gj, gi, has_moist);
                                const double thvpn_m  = 0.5 * (thvpn_lo + thvpn_hi);
                                double qcond = 0.0;
                                if (load_qcond) {
                                    const double qc_lo = static_cast<double>(s_qc(e, kk, gj, gi) + s_qr(e, kk, gj, gi) + s_qi(e, kk, gj, gi)) +
                                                         (has_2cat ? static_cast<double>(s_qi2(e, kk, gj, gi)) : 0.0);
                                    const double qc_hi = static_cast<double>(s_qc(e, kk + 1, gj, gi) + s_qr(e, kk + 1, gj, gi) + s_qi(e, kk + 1, gj, gi)) +
                                                         (has_2cat ? static_cast<double>(s_qi2(e, kk + 1, gj, gi)) : 0.0);
                                    qcond = 0.5 * (qc_lo + qc_hi);
                                }
                                const double wn_k = static_cast<double>(s_w(e, kk + 1, gj, gi));
                                return static_cast<float>(wn_k + beta * dt * (-thvm * dphi_dz + phys::g * ((thvpn_m - thvm * qcond) / Kokkos::max(100.0, thvm + thvpn_m)) - rw * wn_k));
                            };

                            if (use_sram_2d && team.team_size() == T * T) {
                                FfslScratchF3D s_r(team.team_scratch(0), 5, T, TPAD);
                                FfslScratchF3D s_q(team.team_scratch(0), 6, T, TPAD);
                                const int tid0 = team.team_rank();
                                const int lj_g = tid0 & 15;
                                const int li_g = tid0 >> 4;
                                const int li_r = tid0 & 15;
                                const int lj_r = tid0 >> 4;
                                const bool ok_g = (lj_g < jcnt && li_g < icnt);
                                const bool ok_r = (lj_r < jcnt && li_r < icnt);

                                // Producer 2D column invariants (1 col/thread — hoisted ONCE!)
                                const int jr   = j0 + lj_r, ir = i0 + li_r;
                                const int gj_r = ng + jr, gi_r = ng + ir;
                                const double im2_c_r   = (ok_r && use_msf) ? static_cast<double>(im2f(jr, ir)) : 1.0;
                                const float h1c_r      = ok_r ? h1_2d(jr, ir) : 0.0f;
                                const float h2c_r      = ok_r ? h2_2d(jr, ir) : 0.0f;
                                const bool flat0_r     = use_flat_lut_s2 && (h1c_r == 0.0f) && (h2c_r == 0.0f);
                                const bool load_qc_r   = ok_r && has_moist && (!use_qcond_mask || qcond_mask(jr / TILE_N, ir / TILE_N) != 0ULL);

                                // Consumer 2D column invariants (1 col/thread — hoisted ONCE!)
                                const int jg   = j0 + lj_g, ig = i0 + li_g;
                                const int gj_g = ng + jg, gi_g = ng + ig;
                                const double im2_c_g   = (ok_g && use_msf) ? static_cast<double>(im2f(jg, ig)) : 1.0;
                                const float h1c_g      = ok_g ? h1_2d(jg, ig) : 0.0f;
                                const float h2c_g      = ok_g ? h2_2d(jg, ig) : 0.0f;
                                const bool flat0_g     = use_flat_lut_s2 && (h1c_g == 0.0f) && (h2c_g == 0.0f);
                                const bool load_qc_g   = ok_g && has_moist && (!use_qcond_mask || qcond_mask(jg / TILE_N, ig / TILE_N) != 0ULL);

                                // Producer carries level-k values across kn = 0..nwi-1 (scalar registers, 4x fewer regs!)
                                double r_lo_p = 0.0, phin_lo_p = 0.0, thvpn_lo_p = 0.0, qcond_lo_p = 0.0;
                                if (ok_r) {
                                    const Real z0_r = flat0_r ? static_cast<Real>(f2_zs(0)) : static_cast<Real>(h_zs.eval_col(h1c_r, h2c_r, 0));
                                    r_lo_p     = rdry(e, 0, jr, ir);
                                    phin_lo_p  = phys::cp * static_cast<double>(s_pip(e, 0, gj_r, gi_r));
                                    thvpn_lo_p = compute_thvp_hoisted(static_cast<double>(s_thp(e, 0, gj_r, gi_r)), z0_r,
                                                                      r_thb, r_qvb, s_qv, e, 0, gj_r, gi_r, has_moist);
                                    qcond_lo_p = load_qc_r
                                                     ? (static_cast<double>(s_qc(e, 0, gj_r, gi_r) + s_qr(e, 0, gj_r, gi_r) + s_qi(e, 0, gj_r, gi_r)) +
                                                        (has_2cat ? static_cast<double>(s_qi2(e, 0, gj_r, gi_r)) : 0.0))
                                                     : 0.0;
                                }
                                auto produce_2d_level = [&](int kn) {
                                    if (!ok_r) return;
                                    const double r_hi = rdry(e, kn + 1, jr, ir);
                                    s_r(kn % 5, lj_r, li_r) = static_cast<float>(im2_c_r * 0.5 * (r_lo_p + r_hi));
                                    double dzm = 0.0, thvm = 0.0, rw = 0.0, dwk = 1.0;
                                    Real z1_r;
                                    if (flat0_r) {
                                        z1_r = static_cast<Real>(f2_zs(kn + 1));
                                        dzm  = static_cast<double>(z1_r) - static_cast<double>(f2_zs(kn));
                                        thvm = 0.5 * (static_cast<double>(f2_thvb(kn)) + static_cast<double>(f2_thvb(kn + 1)));
                                        rw   = static_cast<double>(f2_rw(kn));
                                    } else {
                                        compute_ray_dw_hoisted(h_zs, r_thvb, h1c_r, h2c_r, kn, adt, n2_floor, ray_z0, ray_depth, ray_amp,
                                                               dzm, thvm, rw, dwk);
                                        z1_r = static_cast<Real>(h_zs.eval_col(h1c_r, h2c_r, kn + 1));
                                    }
                                    const double phin_hi  = phys::cp * static_cast<double>(s_pip(e, kn + 1, gj_r, gi_r));
                                    const double dphi_dz  = (phin_hi - phin_lo_p) / dzm;
                                    const double thvpn_hi = compute_thvp_hoisted(static_cast<double>(s_thp(e, kn + 1, gj_r, gi_r)), z1_r,
                                                                                 r_thb, r_qvb, s_qv, e, kn + 1, gj_r, gi_r, has_moist);
                                    const double thvpn_m  = 0.5 * (thvpn_lo_p + thvpn_hi);
                                    const double qcond_hi = load_qc_r
                                                                ? (static_cast<double>(s_qc(e, kn + 1, gj_r, gi_r) + s_qr(e, kn + 1, gj_r, gi_r) + s_qi(e, kn + 1, gj_r, gi_r)) +
                                                                   (has_2cat ? static_cast<double>(s_qi2(e, kn + 1, gj_r, gi_r)) : 0.0))
                                                                : 0.0;
                                    const double qcond = load_qc_r ? (0.5 * (qcond_lo_p + qcond_hi)) : 0.0;
                                    const double wn_k  = static_cast<double>(s_w(e, kn + 1, gj_r, gi_r));
                                    s_q(kn % 6, lj_r, li_r) = static_cast<float>(
                                        wn_k + beta * dt * (-thvm * dphi_dz + phys::g * ((thvpn_m - thvm * qcond) / Kokkos::max(100.0, thvm + thvpn_m)) - rw * wn_k));
                                    r_lo_p     = r_hi;
                                    phin_lo_p  = phin_hi;
                                    thvpn_lo_p = thvpn_hi;
                                    qcond_lo_p = qcond_hi;
                                };

                                float fr_prev = 0.0f, fq_prev = 0.0f;

                                const int k_pre = Kokkos::min(nwi, 4);
                                for (int kp = 0; kp < k_pre; ++kp) {
                                    produce_2d_level(kp);
                                }
                                team.team_barrier();

                                for (int k = 0; k < nwi; ++k) {
                                    if (k >= 1 && k + 3 < nwi) {
                                        produce_2d_level(k + 3);
                                        team.team_barrier();
                                    }
                                    if (ok_g) {
                                        auto get_dz = [&](int kk) { return dz_stw_acc.eval_col_f32(h1c_g, h2c_g, kk); };
                                        auto get_r  = [&](int kk) {
                                            return (kk >= k - 1 && kk <= k + 3)
                                                ? s_r(kk % 5, lj_g, li_g)
                                                : eval_2d_r_col(jg, ig, im2_c_g, kk);
                                        };
                                        auto get_q  = [&](int kk) {
                                            return (kk >= k - 2 && kk <= k + 3)
                                                ? s_q(kk % 6, lj_g, li_g)
                                                : eval_2d_q_col(gj_g, gi_g, h1c_g, h2c_g, flat0_g, load_qc_g, kk);
                                        };
                                        float fr_cur = 0.0f, fq_cur = 0.0f;
                                        if (k < nwi - 1) {
                                            const float om_f = 0.5f * (static_cast<float>(w_b(jg, ig, k + 1)) +
                                                                       static_cast<float>(w_b(jg, ig, k + 2)));
                                            ffsl_z_face_1s_f32(k + 1, nwi, om_f * dt_half_f, false, get_dz, get_r, get_q, fr_cur, fq_cur);
                                        }
                                        const float dzk     = get_dz(k);
                                        const float m_old_k = s_r(k % 5, lj_g, li_g) * dzk;
                                        const float m_new_k = m_old_k - (fr_cur - fr_prev);
                                        const float m_floor = 1.0e-12f * dzk;
                                        rb(jg, ig, k) = Kokkos::max(m_floor, m_new_k) / dzk;
                                        const float q_c = s_q(k % 6, lj_g, li_g);
                                        qb(jg, ig, k) = (m_new_k > m_floor) ? ((m_old_k * q_c - (fq_cur - fq_prev)) / m_new_k) : q_c;
                                        fr_prev = fr_cur;
                                        fq_prev = fq_cur;
                                    }
                                    team.team_barrier();
                                }
                            } else {
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T * T), [&](int idx) {
                                    const int lj = idx >> 4, li = idx & 15;
                                    if (lj >= jcnt || li >= icnt) return;
                                    const int j = j0 + lj, i = i0 + li;
                                    const int gj = ng + j, gi = ng + i;
                                    const double im2_c = use_msf ? static_cast<double>(im2f(j, i)) : 1.0;
                                    const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                                    const bool flat0 = use_flat_lut_s2 && (h1c == 0.0f) && (h2c == 0.0f);
                                    const bool load_qcond = has_moist && (!use_qcond_mask || qcond_mask(j / TILE_N, i / TILE_N) != 0ULL);
                                    const Real z0_r = flat0 ? static_cast<Real>(f2_zs(0)) : static_cast<Real>(h_zs.eval_col(h1c, h2c, 0));
                                    double r_lo     = rdry(e, 0, j, i);
                                    double phin_lo  = phys::cp * static_cast<double>(s_pip(e, 0, gj, gi));
                                    double thvpn_lo = compute_thvp_hoisted(static_cast<double>(s_thp(e, 0, gj, gi)), z0_r,
                                                                           r_thb, r_qvb, s_qv, e, 0, gj, gi, has_moist);
                                    double qcond_lo = load_qcond
                                                          ? (static_cast<double>(s_qc(e, 0, gj, gi) + s_qr(e, 0, gj, gi) + s_qi(e, 0, gj, gi)) +
                                                             (has_2cat ? static_cast<double>(s_qi2(e, 0, gj, gi)) : 0.0))
                                                          : 0.0;
                                    float r_col[MAX_NZ], q_col[MAX_NZ];
                                    for (int k = 0; k < nwi; ++k) {
                                        const double r_hi = rdry(e, k + 1, j, i);
                                        r_col[k] = static_cast<float>(im2_c * 0.5 * (r_lo + r_hi));
                                        double dzm = 0.0, thvm = 0.0, rw = 0.0, dwk = 1.0;
                                        Real z1_r;
                                        if (flat0) {
                                            z1_r = static_cast<Real>(f2_zs(k + 1));
                                            dzm  = static_cast<double>(z1_r) - static_cast<double>(f2_zs(k));
                                            thvm = 0.5 * (static_cast<double>(f2_thvb(k)) + static_cast<double>(f2_thvb(k + 1)));
                                            rw   = static_cast<double>(f2_rw(k));
                                        } else {
                                            compute_ray_dw_hoisted(h_zs, r_thvb, h1c, h2c, k, adt, n2_floor, ray_z0, ray_depth, ray_amp,
                                                                   dzm, thvm, rw, dwk);
                                            z1_r = static_cast<Real>(h_zs.eval_col(h1c, h2c, k + 1));
                                        }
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
                                        q_col[k] = static_cast<float>(wn_k + beta * dt * (-thvm * dphi_dz + phys::g * ((thvpn_m - thvm * qcond) / Kokkos::max(100.0, thvm + thvpn_m)) - rw * wn_k));
                                        r_lo = r_hi; phin_lo = phin_hi; thvpn_lo = thvpn_hi; qcond_lo = qcond_hi;
                                    }
                                    auto get_dz = [&](int k) { return dz_stw_acc.eval_col_f32(h1c, h2c, k); };
                                    auto get_r  = [&](int k) { return r_col[k]; };
                                    auto get_q  = [&](int k) { return q_col[k]; };
                                    float fr_prev = 0.0f, fq_prev = 0.0f;
                                    for (int k = 0; k < nwi; ++k) {
                                        float fr_cur = 0.0f, fq_cur = 0.0f;
                                        if (k < nwi - 1) {
                                            const float om_f = 0.5f * (static_cast<float>(w_b(j, i, k + 1)) +
                                                                       static_cast<float>(w_b(j, i, k + 2)));
                                            ffsl_z_face_1s_f32(k + 1, nwi, om_f * dt_half_f, false, get_dz, get_r, get_q, fr_cur, fq_cur);
                                        }
                                        const float dzk     = get_dz(k);
                                        const float m_old_k = r_col[k] * dzk;
                                        const float m_new_k = m_old_k - (fr_cur - fr_prev);
                                        const float m_floor = 1.0e-12f * dzk;
                                        rb(j, i, k) = Kokkos::max(m_floor, m_new_k) / dzk;
                                        const float q_c = q_col[k];
                                        qb(j, i, k) = (m_new_k > m_floor) ? ((m_old_k * q_c - (fq_cur - fq_prev)) / m_new_k) : q_c;
                                        fr_prev = fr_cur; fq_prev = fq_cur;
                                    }
                                });
                            }
                        });
                }
#else
                Kokkos::parallel_for(
                    "ffsl3d.ffsl_2d_setup_z1",
                    make_ffsl_mixed_policy_2d(ny, nx),
                    KOKKOS_LAMBDA(int j, int i) {
                        const int gj = ng + j, gi = ng + i;
                        const double im2_c = use_msf ? static_cast<double>(im2f(j, i)) : 1.0;
                        const float h1c = h1_2d(j, i), h2c = h2_2d(j, i);
                        const bool flat0 = use_flat_lut_s2 && (h1c == 0.0f) && (h2c == 0.0f);
                        const bool load_qcond = has_moist && (!use_qcond_mask || qcond_mask(j / TILE_N, i / TILE_N) != 0ULL);
                        const Real z0_r = flat0 ? static_cast<Real>(f2_zs(0)) : static_cast<Real>(h_zs.eval_col(h1c, h2c, 0));
                        double r_lo     = rdry(e, 0, j, i);
                        double phin_lo  = phys::cp * static_cast<double>(s_pip(e, 0, gj, gi));
                        double thvpn_lo = compute_thvp_hoisted(static_cast<double>(s_thp(e, 0, gj, gi)), z0_r,
                                                               r_thb, r_qvb, s_qv, e, 0, gj, gi, has_moist);
                        double qcond_lo = load_qcond
                                              ? (static_cast<double>(s_qc(e, 0, gj, gi) + s_qr(e, 0, gj, gi) + s_qi(e, 0, gj, gi)) +
                                                 (has_2cat ? static_cast<double>(s_qi2(e, 0, gj, gi)) : 0.0))
                                              : 0.0;
                        float r_col[MAX_NZ], q_col[MAX_NZ];
                        for (int k = 0; k < nwi; ++k) {
                            const double r_hi = rdry(e, k + 1, j, i);
                            r_col[k] = static_cast<float>(im2_c * 0.5 * (r_lo + r_hi));
                            double dzm = 0.0, thvm = 0.0, rw = 0.0, dwk = 1.0;
                            Real z1_r;
                            if (flat0) {
                                z1_r = static_cast<Real>(f2_zs(k + 1));
                                dzm  = static_cast<double>(z1_r) - static_cast<double>(f2_zs(k));
                                thvm = 0.5 * (static_cast<double>(f2_thvb(k)) + static_cast<double>(f2_thvb(k + 1)));
                                rw   = static_cast<double>(f2_rw(k));
                            } else {
                                compute_ray_dw_hoisted(h_zs, r_thvb, h1c, h2c, k, adt, n2_floor, ray_z0, ray_depth, ray_amp,
                                                       dzm, thvm, rw, dwk);
                                z1_r = static_cast<Real>(h_zs.eval_col(h1c, h2c, k + 1));
                            }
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
                            q_col[k] = static_cast<float>(wn_k + beta * dt * (-thvm * dphi_dz + phys::g * ((thvpn_m - thvm * qcond) / Kokkos::max(100.0, thvm + thvpn_m)) - rw * wn_k));
                            r_lo     = r_hi;
                            phin_lo  = phin_hi;
                            thvpn_lo = thvpn_hi;
                            qcond_lo = qcond_hi;
                        }
                        auto get_dz = [&](int k) { return dz_stw_acc.eval_col_f32(h1c, h2c, k); };
                        auto get_r  = [&](int k) { return r_col[k]; };
                        auto get_q  = [&](int k) { return q_col[k]; };
                        float fr_prev = 0.0f, fq_prev = 0.0f;
                        for (int k = 0; k < nwi; ++k) {
                            float fr_cur = 0.0f, fq_cur = 0.0f;
                            if (k < nwi - 1) {
                                const float om_f = 0.5f * (static_cast<float>(w_b(j, i, k + 1)) +
                                                           static_cast<float>(w_b(j, i, k + 2)));
                                ffsl_z_face_1s_f32(k + 1, nwi, om_f * dt_half_f, false, get_dz, get_r, get_q, fr_cur, fq_cur);
                            }
                            const float dzk     = get_dz(k);
                            const float m_old_k = r_col[k] * dzk;
                            const float m_new_k = m_old_k - (fr_cur - fr_prev);
                            const float m_floor = 1.0e-12f * dzk;
                            rb(j, i, k) = Kokkos::max(m_floor, m_new_k) / dzk;
                            const float q_c = q_col[k];
                            qb(j, i, k) = (m_new_k > m_floor) ? ((m_old_k * q_c - (fq_cur - fq_prev)) / m_new_k) : q_c;
                            fr_prev = fr_cur; fq_prev = fq_cur;
                        }
                    });
#endif
            } else {
                Kokkos::parallel_for(
                    "ffsl3d.ffsl_2d_setup",
                    make_ffsl_mixed_policy_2d(ny, nx),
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
                            qa(j, i, k) = static_cast<float>(wn_k + beta * dt * (-thvm * dphi_dz + phys::g * ((thvpn_m - thvm * qcond) / Kokkos::max(100.0, thvm + thvpn_m)) - rw * wn_k));
                            phin_lo  = phin_hi;
                            thvpn_lo = thvpn_hi;
                            qcond_lo = qcond_hi;
                        }
                    });
                ffsl_sweep_z_1s_f32_dev(ny, nx, nwi, nx, ny, 0.5 * dt, false, VelMode::StaggerW,
                                        dz_stw_acc, w_b, ra, qa, rb, qb, true);
            }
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
}

void Ffsl3DDycore::step_member_transport_tracers(State& state, int e, double dt, bool defer_eos_repair) {
    const int nx = grid_.cfg.nx;
    const int ny = grid_.cfg.ny;
    const int nz = grid_.cfg.nz;
    const int ng = grid_.cfg.ng;
    const bool per_x = (grid_.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid_.cfg.bc_y == BoundaryType::Periodic);

    auto s_thp = state.theta_p;
    auto s_pip = state.pi_p;
    auto s_qv  = state.qv;
    auto s_qc  = state.qc;
    auto s_qr  = state.qr;
    auto s_qi  = state.qi;
    const bool has_moist = mcfg_.enable_microphysics;
    const bool has_2cat = has_moist && mcfg_.enable_p3_ice &&
                          mcfg_.enable_p3_2cat_ice && state.has_p3_2cat();
    auto s_qi2 = state.qi2;

    auto r_thb  = ref_.theta_bar;
    auto r_pib  = ref_.pi_bar;
    auto r_qvb  = ref_.qv_bar;

    auto u_a   = u_adv_;
    auto v_a   = v_adv_;
    auto w_b   = w_buf_;
    auto thp_b = thp_buf_;
    auto phi_a = phi_adv_;
    auto h_zs  = helm_.z_s;
    auto im2f  = helm_.inv_m2_f;
    auto m2d   = m_2d_;
    auto fmask = flat_col_mask_;
    auto h1_2d = helm_.h1_2d;
    auto h2_2d = helm_.h2_2d;
    auto qcond_mask = qcond_tile_mask_;
    const bool use_qcond_mask = mcfg_.enable_microphysics && qcond_mask_valid_ && (grid_.cfg.n_ens == 1);
    const bool use_msf = grid_.cfg.enable_map_factors;
    const DzGridAccessor dz_grid{grid_.dzeta_s, grid_.db1_s, grid_.db2_s, h1_2d, h2_2d};
    const FlatColLut flut{
        flat_lut_valid_,
        flat_z_s_, flat_dz_s_, flat_thb_, flat_thvb_, flat_qvb_, flat_rhob_,
        flat_dthdz_, flat_dz_span_,
        flat_dzm_, flat_thvm_, flat_rw_, flat_dwk_
    };
    const bool xy_first = ((step_counter_ & 1) == 0);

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
    // Conservative tracer transport: 100% Device-Resident Conservative 3D Strang-Split FFSL Transport of
    //         Dry Air Density rho (exact FP64 -> < 1e-13 conservation!), (tke, qv)
    // fused into rho sweeps, and 3x3 Active-Tile Hydrometeors
    // Fused Z2+EOS Check & 5-Tracer Sparse Repair!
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

        // Zero-host-sync persistent PAV & UV monotone CFL limiters (3-9 us when 0 violations!)
        limit_om_z_pav_persistent_dev(ny, nx, nz, 0.5 * dt, dz_grid, w_b, d_dyn_flags_, 2, wet_col_queue_);
        limit_uv_monotone_sparse_dev(ny, nx, nz, dx, dy, dt, per_x, per_y, use_msf,
                                     m2d, u_a, v_a, rho_1d, rho_2d, wet_col_flags_, wet_col_queue_, d_dyn_flags_);

        const bool has_3mom    = has_moist && mcfg_.enable_p3_ice && mcfg_.enable_p3_3mom_ice && state.has_p3_3mom();
        const bool has_3mom_c2 = has_3mom && has_2cat && state.has_p3_3mom_cat2();
        const bool has_smoke   = mcfg_.enable_smoke_tracer && state.has_smoke();
        auto rho_3d = rho_1d;  // rhs_ holds exact FP64 rho_3 for final Z->rdry (<1e-15 dry conservation)!
        auto q1_a   = thp_b;
        auto q1_b   = phi_a;
        RightView3DUnmanaged<float> rho_0f;
        if ((has_moist || has_smoke) && dphi_diab_.size() > 0) {
            rho_0f = RightView3DUnmanaged<float>(
                reinterpret_cast<float*>(dphi_diab_.data() + static_cast<size_t>(e) * nz * ny * nx),
                nz, ny, nx);
        }
        const bool can_save_rho0f = (has_moist || has_smoke) && (dphi_diab_.size() > 0);

        // Fuse exact FP64 dry-density Z1/X/Y + Z2/EOS directly into (tke, qv) with ZERO host sync!
        if (has_moist && mcfg_.enable_pbl_tke) {
            advect_step6_rho_and_2scalars_xy_dev(
                e, ny, nx, nz, ng, dx, dy, dt, per_x, per_y, xy_first, use_msf, can_save_rho0f, im2f,
                dz_grid, u_mid_acc, v_mid_acc, w_b,
                rdry, rho_0f, rho_1d, rho_1f, rho_2d, rho_3d,
                q1_a, q1_b, q_a, q_b, state.tke, state.qv);
            ffsl_sweep_z2_rho_2s_eos_sram_dev(
                e, ny, nx, nz, ng, 0.5 * dt, use_msf, has_moist, 0.01, 0.0,
                im2f, fmask, flut, dz_grid, h_zs, w_b, rho_3d, phi_a, q1_a, q_a,
                rdry, state.tke, state.qv, r_thb, ref_.pi_bar, s_thp, s_pip, wet_col_flags_, d_dyn_flags_);
        } else if (has_moist) {
            advect_step6_rho_and_1scalar_xy_dev(
                e, ny, nx, nz, ng, dx, dy, dt, per_x, per_y, xy_first, use_msf, can_save_rho0f, im2f,
                dz_grid, u_mid_acc, v_mid_acc, w_b,
                rdry, rho_0f, rho_1d, rho_1f, rho_2d, rho_3d, q_a, q_b, state.qv);
            ffsl_sweep_z2_rho_1s_eos_sram_dev(
                e, ny, nx, nz, ng, 0.5 * dt, use_msf, true, has_moist, 0.0,
                im2f, fmask, flut, dz_grid, h_zs, w_b, rho_3d, phi_a, q_a,
                rdry, state.qv, r_thb, ref_.pi_bar, r_qvb, s_thp, s_pip, wet_col_flags_, d_dyn_flags_);
        } else if (mcfg_.enable_pbl_tke) {
            advect_step6_rho_and_1scalar_xy_dev(
                e, ny, nx, nz, ng, dx, dy, dt, per_x, per_y, xy_first, use_msf, can_save_rho0f, im2f,
                dz_grid, u_mid_acc, v_mid_acc, w_b,
                rdry, rho_0f, rho_1d, rho_1f, rho_2d, rho_3d, q_a, q_b, state.tke);
            ffsl_sweep_z2_rho_1s_eos_sram_dev(
                e, ny, nx, nz, ng, 0.5 * dt, use_msf, false, has_smoke, 0.01,
                im2f, fmask, flut, dz_grid, h_zs, w_b, rho_3d, phi_a, q_a,
                rdry, state.tke, r_thb, ref_.pi_bar, r_qvb, s_thp, s_pip, wet_col_flags_, d_dyn_flags_);
        } else {
            if (can_save_rho0f) {
                Kokkos::parallel_for(
                    "ffsl3d.save_rho0f_dry_smoke",
                    make_policy_3d({0, 0, 0}, {nz, ny, nx}),
                    KOKKOS_LAMBDA(int k, int j, int i) {
                        rho_0f(k, j, i) = static_cast<float>(rdry(e, k, j, i));
                    });
            }
            ffsl_sweep_z_rho_from_rdry_dev(e, ny, nx, nz, 0.5 * dt, use_msf, im2f, dz_grid, w_b, rdry, rho_1d, rho_1f, has_smoke);
            if (xy_first) {
                ffsl_sweep_x_rho_dev<double>(ny, nx, nz, nx, ny, dx, dt, per_x, VelMode::Cell, dz_grid, u_mid_acc, rho_1d, rho_2d);
                ffsl_sweep_y_rho_dev<double>(ny, nx, nz, nx, ny, dy, dt, per_y, VelMode::Cell, dz_grid, v_mid_acc, rho_2d, rho_3d);
            } else {
                ffsl_sweep_y_rho_dev<double>(ny, nx, nz, nx, ny, dy, dt, per_y, VelMode::Cell, dz_grid, v_mid_acc, rho_1d, rho_2d);
                ffsl_sweep_x_rho_dev<double>(ny, nx, nz, nx, ny, dx, dt, per_x, VelMode::Cell, dz_grid, u_mid_acc, rho_2d, rho_3d);
            }
            if (has_smoke) {
                Kokkos::parallel_for(
                    "ffsl3d.save_rho3f_dry_smoke",
                    make_ffsl_policy_3d(ny, nx, nz),
                    KOKKOS_LAMBDA(int j, int i, int k) {
                        phi_a(j, i, k) = static_cast<Real>(rho_3d(j, i, k));
                    });
            }
            ffsl_sweep_z_rho_to_rdry_and_check_eos_dev(
                e, ny, nx, nz, ng, 0.5 * dt, use_msf, has_moist, im2f, dz_grid, h_zs,
                w_b, rho_3d, rdry, r_thb, ref_.pi_bar, r_qvb, s_thp, s_pip, s_qv, wet_col_flags_, d_dyn_flags_);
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

        // Zero-VRAM 4-Scalar Batched 16x16xK Active-Tile Hydrometeor & Optional v5 Tracer Transport!
        // rhs_ (rho_3d) is now 100% free -> transpose rho_2d -> FP32 LayoutRight rho_2f in rhs_,
        // freeing dphi_ as 4th FfslLayout FP32 scratch buffer hb1!
        if (has_moist || has_smoke) {
            RightView3DUnmanaged<float> rho_2f(reinterpret_cast<float*>(rhs_.data()), nz, ny, nx);
            transpose_rho2d_to_rho2f_right_dev(ny, nx, nz, rho_2d, rho_2f);
            FfslView3DUnmanaged<float> hb1(reinterpret_cast<float*>(dphi_.data()), ny, nx, nz);

            if (has_moist) {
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
            }
            if (has_3mom || has_smoke) {
                const uint32_t v5_slot_mask =
                    (has_3mom ? 1u : 0u) | (has_3mom_c2 ? 2u : 0u) | (has_smoke ? 4u : 0u);
                auto& v5_q0 = has_3mom    ? state.zi1     : state.q_smoke;
                auto& v5_q1 = has_3mom_c2 ? state.zi2     : v5_q0;
                auto& v5_q2 = has_smoke   ? state.q_smoke : v5_q0;
                const bool     use_v5_skip  = (!has_smoke) && use_qcond_mask && mcfg_.enable_p3_ice;
                const uint64_t v5_phase_bit = use_v5_skip ? (has_3mom_c2 ? 6ULL : 2ULL) : 0ULL;
                advect_hydro_quad_tiled_dev(
                    e, ny, nx, nz, ng, nt_y_, nt_x_, dx, dy, dt, per_x, per_y, xy_first,
                    use_msf, im2f, rdry,
                    use_v5_skip, qcond_mask, v5_phase_bit, dz_grid, u_mid_acc, v_mid_acc, w_b,
                    rho_0f, rho_1f, rho_2f, phi_a,
                    thp_b, hb1, q_a, q_b,
                    v5_q0, v5_q1, v5_q2, v5_q0,
                    hydro_mask1_, hydro_mask2_, hydro_mask3_, hydro_mask4_,
                    hydro_p2_1_,  hydro_p2_2_,  hydro_p2_3_,  hydro_p2_4_,
                    hydro_dil1_,  hydro_dil2_,  hydro_dil3_,  hydro_dil4_,
                    state.qv, 0u, v5_slot_mask);
            }
            if (chk_nan) {
                if (has_moist) {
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
                        if (has_3mom) {
                            report_first_nan_4d("Step6_Hydros", "zi1", chk_step, e, chk_ne, nz, ny, nx, ng, state.zi1);
                            if (has_3mom_c2) {
                                report_first_nan_4d("Step6_Hydros", "zi2", chk_step, e, chk_ne, nz, ny, nx, ng, state.zi2);
                            }
                        }
                    }
                }
                if (has_smoke) {
                    report_first_nan_4d("Step6_Hydros", "q_smoke", chk_step, e, chk_ne, nz, ny, nx, ng, state.q_smoke);
                }
            }
        }

        // Sparse stream-compacted conservative flux-form EOS density repair (runs ONLY if d_dyn_flags_(4) != 0;
        // deferred outside CUDA Graph capture so dynamics stages remain 100% zero-sync!)
        if (!defer_eos_repair) {
            auto d_eos_sub = Kokkos::subview(d_dyn_flags_, std::make_pair(4, 5));
            auto h_eos_sub = Kokkos::subview(h_dyn_flags_, std::make_pair(4, 5));
            Kokkos::deep_copy(h_eos_sub, d_eos_sub);
            if (h_dyn_flags_(4) != 0) {
                repair_rho_dry_and_tracers_dev(
                    e, ny, nx, nz, ng, per_x, per_y, use_msf,
                    has_moist, mcfg_.enable_p3_ice, has_2cat, mcfg_.enable_pbl_tke,
                    has_3mom, has_3mom_c2, has_smoke,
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
    }
    prof.ms_step6_ffsl += prof_lap_ms(prof_on, t_lap);
}

}  // namespace echo::ffsl
