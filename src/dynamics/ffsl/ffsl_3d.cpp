#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_3d_internal.hpp"
#include "dynamics/boundary.hpp"
#include "physics/radiation/radiation.hpp"
#include "physics/surface/surface_layer.hpp"
#include "physics/turbulence/pbl_tke.hpp"

namespace echo::ffsl {

namespace detail {
namespace {

template <typename View4DT>
bool report_first_nan_4d_impl(const char* phase, const char* fname, int step_idx,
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
bool report_first_nan_3d_impl(const char* phase, const char* fname, int step_idx,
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

}  // namespace

bool report_first_nan_4d(const char* phase, const char* fname, int step_idx,
                         int e, int n_ens, int nz, int ny, int nx, int ng, const View4D<Real>& f) {
    return report_first_nan_4d_impl(phase, fname, step_idx, e, n_ens, nz, ny, nx, ng, f);
}

bool report_first_nan_4d(const char* phase, const char* fname, int step_idx,
                         int e, int n_ens, int nz, int ny, int nx, int ng, const View4D<double>& f) {
    return report_first_nan_4d_impl(phase, fname, step_idx, e, n_ens, nz, ny, nx, ng, f);
}

#if defined(ECHO_USE_BF16_STORAGE) && (ECHO_USE_BF16_STORAGE == 1)
bool report_first_nan_4d(const char* phase, const char* fname, int step_idx,
                         int e, int n_ens, int nz, int ny, int nx, int ng, const View4D<StorageReal>& f) {
    return report_first_nan_4d_impl(phase, fname, step_idx, e, n_ens, nz, ny, nx, ng, f);
}
#endif

bool report_first_nan_3d(const char* phase, const char* fname, int step_idx,
                         int e, int n_ens, int ny, int nx, int nz, const FfslView3D<Real>& f) {
    return report_first_nan_3d_impl(phase, fname, step_idx, e, n_ens, ny, nx, nz, f);
}

bool report_first_nan_3d(const char* phase, const char* fname, int step_idx,
                         int e, int n_ens, int ny, int nx, int nz, const FfslView3D<double>& f) {
    return report_first_nan_3d_impl(phase, fname, step_idx, e, n_ens, ny, nx, nz, f);
}

bool report_first_nan_2d(const char* phase, const char* fname, int step_idx,
                         int e, int n_ens, int ny, int nx, int ng, const View3D<Real>& f) {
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

}  // namespace detail

using namespace detail;

void Ffsl3DDycore::step(State& state, double dt_override) {
    step_impl(state, dt_override, false);
}

void Ffsl3DDycore::step_impl(State& state, double dt_override, bool force_diag) {
    auto& prof = ffsl_profiler();
    const bool prof_on = prof.enabled;
    if (prof_on) Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    auto t_lap = t0;

    const double dt = (dt_override > 0.0) ? dt_override : mcfg_.dt;
    rebuild_for_dt(dt);

    if (mcfg_.enable_microphysics && mcfg_.enable_p3_ice && mcfg_.enable_p3_2cat_ice && !state.has_p3_2cat()) {
        state.enable_p3_2cat_storage();
    }
    if (mcfg_.enable_microphysics && mcfg_.enable_p3_ice && mcfg_.enable_p3_3mom_ice &&
        (!state.has_p3_3mom() || (mcfg_.enable_p3_2cat_ice && state.has_p3_2cat() && !state.has_p3_3mom_cat2()))) {
        state.allocate_p3_3mom();
    }
    if (mcfg_.enable_smoke_tracer && !state.has_smoke()) {
        state.allocate_smoke();
    }
    if (!baselines_set_) {
        reset_mass_baselines(state);
    }
    if (prof_on) {
        Kokkos::fence();
        t_lap = std::chrono::steady_clock::now();
    }

    // Guarded single halo sync — skip redundant top-of-step halo fill between consecutive
    // single-rank steps when State pointer & sim_time_s match the bottom-of-step fill!
    const bool skip_top_halo = halos_valid_ &&
                               (last_halo_state_ptr_ == static_cast<const void*>(&state)) &&
                               (std::abs(state.sim_time_s - last_halo_sim_time_s_) < 1.0e-12) &&
                               !(mpi_halo_ != nullptr && mpi_halo_->is_distributed());
    if (!skip_top_halo) {
        bc::fill_dynamics_halos(state, grid_.cfg);
        if (mcfg_.enable_microphysics) {
            bc::fill_scalar_halos(state.qv, grid_.cfg);
            if (mcfg_.enable_p3_ice && mcfg_.enable_p3_3mom_ice && state.has_p3_3mom()) {
                bc::fill_scalar_halos(state.zi1, grid_.cfg);
                if (state.has_p3_3mom_cat2()) bc::fill_scalar_halos(state.zi2, grid_.cfg);
            }
        }
        if (mcfg_.enable_smoke_tracer && state.has_smoke()) {
            bc::fill_scalar_halos(state.q_smoke, grid_.cfg);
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
    const bool chk_3mom = mcfg_.enable_microphysics && mcfg_.enable_p3_ice &&
                          mcfg_.enable_p3_3mom_ice && state.has_p3_3mom();
    const bool chk_3m2  = chk_3mom && chk_2cat && state.has_p3_3mom_cat2();
    const bool chk_smk  = mcfg_.enable_smoke_tracer && state.has_smoke();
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
                    if (chk_3mom) {
                        report_first_nan_4d(phase, "zi1", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.zi1);
                        if (chk_3m2) {
                            report_first_nan_4d(phase, "zi2", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.zi2);
                        }
                    }
                }
            }
            if (chk_smk) {
                report_first_nan_4d(phase, "q_smoke", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.q_smoke);
            }
        }
    };
    // Compute variable-step AB2 weight ONCE before ensemble loop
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

    // 2. Advance optional stochastic patterns (SPPT/SKEB/SPP) & save pre-physics state for SPPT / diabatic Exner coupling
    const bool use_sppt = (stoch_ != nullptr) && mcfg_.enable_sppt && (grid_.cfg.n_ens > 1);
    const bool use_skeb = (stoch_ != nullptr) && mcfg_.enable_skeb && (grid_.cfg.n_ens > 1);
    const bool use_spp  = (stoch_ != nullptr) && mcfg_.enable_spp  && (grid_.cfg.n_ens > 1) && stoch_->spp_enabled();
    const bool has_diabatic = mcfg_.enable_surface || mcfg_.enable_pbl_tke ||
                              mcfg_.enable_radiation || mcfg_.enable_microphysics ||
                              mcfg_.enable_spectral_nudging;
    if (use_sppt || use_skeb) {
        stoch_->advance_patterns(grid_.cfg, dt, mcfg_.sppt_tau);
    } else if (use_spp) {
        stoch_->advance_spp(grid_.cfg, dt);
    }
    const echo::ensemble::SPPFields* spp_ptr = use_spp ? &stoch_->spp_fields() : nullptr;
    if (has_diabatic || use_sppt) {
        if (grid_.cfg.n_ens == 1) {
            // Alias dead thp_buf_/phi_adv_ as LayoutRight (nz, ny, nx) -> 0 SRAM transpose, 100% coalesced!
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
                "ffsl3d.save_pre_phys_1",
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
    //    radiative heating tendency fused inside PBL or standalone if PBL is off):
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

    //    (b) 100% full-2 km MOST surface fluxes & 4-layer soil / lake / snowpack / canopy / urban
    if (mcfg_.enable_surface) {
        echo::surface::step_surface(grid_, ref_, mcfg_, state, dt, spp_ptr);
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

    //    (c+d) MYNN/EDMF scale-aware 1.5-order TKE PBL (with fused radiative heating tendency)
    if (mcfg_.enable_pbl_tke) {
        echo::turbulence::step_pbl_tke(grid_, ref_, mcfg_, state, dt, mcfg_.enable_radiation, spp_ptr);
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

    // (e) Persistent-thread 32-col warp-coherent strip-compacted 2M/3M P3 microphysics (SMEM + zero-sync)
    if (mcfg_.enable_microphysics) {
        step_wet_compacted_p3(state, dt, need_diag, spp_ptr);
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
                    if (chk_3mom) {
                        report_first_nan_4d("P3", "zi1", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.zi1);
                        if (chk_3m2) {
                            report_first_nan_4d("P3", "zi2", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.zi2);
                        }
                    }
                }
                if (chk_smk) {
                    report_first_nan_4d("P3", "q_smoke", chk_step, e, chk_ne, chk_nz, chk_ny, chk_nx, chk_ng, state.q_smoke);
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

    //    (f2) Large-scale spectral nudging strictly AFTER SPPT/SKEB and BEFORE diabatic Exner coupling
    //         & Davies LBC: couples nudged d(theta_p) into dphi_diab_ (eliminating the EOS mass/pressure
    //         ratchet) and lets Davies LBC relax the rim cleanly without hard-rim overwrites.
    const int nudge_stride = std::max(1, std::min(10, static_cast<int>(std::llround(300.0 / std::max(1.0, dt)))));
    if (nudge_stride == 1 || (step_counter_ % nudge_stride == 0)) {
        apply_spectral_nudging(state, dt * static_cast<double>(nudge_stride));
        if (chk_nan && mcfg_.enable_spectral_nudging) {
            chk_state_nan("Spectral_Nudging");
        }
    }
    prof.ms_nudge += prof_lap_ms(prof_on, t_lap);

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

    // 4. Operational Davies lateral boundary relaxation
    apply_davies_lbc(state, dt);
    prof.ms_davies += prof_lap_ms(prof_on, t_lap);
    chk_state_nan("Davies_LBC");

    // SFC-1: Gate post-PBL/Davies 2 m T/q & 10 m wind diagnostic refresh to output/swath/diag steps
    // (100% bit-exact prognostic trajectory; step_surface still runs every step!)
    if (mcfg_.enable_surface && need_sfc_diag) {
        echo::surface::refresh_surface_diagnostics(grid_, ref_, mcfg_, state);
    }
    prof.ms_surface += prof_lap_ms(prof_on, t_lap);

    // 5. Advance simulation clock, refresh halos, and update step diagnostics
    state.sim_time_s += dt;
    bc::fill_dynamics_halos(state, grid_.cfg);
    if (mcfg_.enable_microphysics) {
        bc::fill_scalar_halos(state.qv, grid_.cfg);
        if (mcfg_.enable_p3_ice && mcfg_.enable_p3_3mom_ice && state.has_p3_3mom()) {
            bc::fill_scalar_halos(state.zi1, grid_.cfg);
            if (state.has_p3_3mom_cat2()) bc::fill_scalar_halos(state.zi2, grid_.cfg);
        }
    }
    if (mcfg_.enable_smoke_tracer && state.has_smoke()) {
        bc::fill_scalar_halos(state.q_smoke, grid_.cfg);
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

void Ffsl3DDycore::advance(State& state, int n_steps, double dt_override) {
    for (int s = 0; s < n_steps; ++s) {
        step_impl(state, dt_override, s == n_steps - 1);
    }
}

}  // namespace echo::ffsl
