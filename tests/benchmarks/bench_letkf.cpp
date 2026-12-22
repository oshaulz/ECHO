#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "dynamics/boundary.hpp"
#include "dynamics/gale/gale_da.hpp"
#include "dynamics/gale/gale_helmholtz_3d.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"
#include "ensemble/stochastic.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/radiation/radiation.hpp"
#include "physics/surface/surface_layer.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

// Phase 2 Benchmark C: Custom Kokkos 16-Member Ensemble LETKF Twin Experiment
// Verifies:
//  1. 2-stream SW/LW radiation diurnal & cloud-shading physics
//  2. Gross-error QC rejects bad SWOB outlier sensor
//  3. Mask-aware LETKF reduces obs-space & 3D grid-space RMSE by >50%
//  4. Land SWOB observations do NOT smear across open Great Lakes water
//  5. RTPS preserves ensemble spread & hydrostatic rebalance prevents post-DA acoustic shockwaves
//  6. Coupled SPPT + SKEB ensemble forecast runs cleanly after LETKF analysis
int main(int argc, char* argv[]) {
    int ret = 0;
    Kokkos::initialize(argc, argv);
    {
        // =====================================================================
        // Part 1: 2-Stream SW/LW Radiation & Surface Albedo Verification
        // =====================================================================
        echo::GridConfig rcfg;
        rcfg.nx = 8;
        rcfg.ny = 8;
        rcfg.nz = 30;
        rcfg.n_ens = 1;
        rcfg.dx = 2000.0;
        rcfg.dy = 2000.0;
        rcfg.z_top = 18000.0;
        rcfg.ref_lat = 43.65;   // Toronto
        rcfg.ref_lon = -79.38;

        echo::Grid rgrid(rcfg);
        echo::ReferenceState rref(rgrid);
        rref.init_from_profile(
            rgrid,
            [](double z) { return 288.0 + 0.004 * z; },
            [](double z) { return 0.008 * std::exp(-z / 2500.0); });

        echo::ModelConfig rmcfg;
        rmcfg.enable_radiation = true;
        rmcfg.enable_microphysics = true;
        rmcfg.start_day_of_year = 172;            // Summer solstice (June 21)
        rmcfg.start_utc_seconds = 17.5 * 3600.0;  // Local solar noon over Toronto (~17:30 UTC)

        echo::State rstate(rcfg);
        rstate.init_moisture_from_ref(rref);
        rstate.sfc.init_defaults(290.0f, 290.0f);

        // Clear-sky noon
        echo::radiation::compute_radiation(rgrid, rref, rmcfg, rstate, 0.0);
        auto h_sw_clr = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rstate.sfc.sw_down);
        auto h_lw_clr = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rstate.sfc.lw_down);
        double sw_noon_clear = h_sw_clr(0, rcfg.ng, rcfg.ng);
        double lw_noon_clear = h_lw_clr(0, rcfg.ng, rcfg.ng);

        // Add thick P3 cloud deck -> should reduce SW down & increase LW down!
        Kokkos::deep_copy(rstate.qc, echo::StorageReal(0.0006f));
        echo::radiation::compute_radiation(rgrid, rref, rmcfg, rstate, 0.0);
        auto h_sw_cld = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rstate.sfc.sw_down);
        auto h_lw_cld = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rstate.sfc.lw_down);
        double sw_noon_cloudy = h_sw_cld(0, rcfg.ng, rcfg.ng);
        double lw_noon_cloudy = h_lw_cld(0, rcfg.ng, rcfg.ng);

        // Nighttime (+12 hours) -> SW down must be exactly 0
        echo::radiation::compute_radiation(rgrid, rref, rmcfg, rstate, 12.0 * 3600.0);
        auto h_sw_night = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rstate.sfc.sw_down);
        double sw_night = h_sw_night(0, rcfg.ng, rcfg.ng);

        std::cout << "=== Phase 2 Benchmark C1: 2-Stream SW/LW Radiation Physics ===\n";
        std::cout << std::fixed << std::setprecision(1)
                  << "  Clear noon SW_dn=" << sw_noon_clear << " W/m^2, LW_dn=" << lw_noon_clear << " W/m^2\n"
                  << "  Cloudy noon SW_dn=" << sw_noon_cloudy << " W/m^2, LW_dn=" << lw_noon_cloudy << " W/m^2\n"
                  << "  Night SW_dn=" << sw_night << " W/m^2\n";

        bool rad_ok = (sw_noon_clear > 500.0 && sw_noon_cloudy < 0.5 * sw_noon_clear &&
                       lw_noon_cloudy > lw_noon_clear + 20.0 && sw_night < 1.0);

        // =====================================================================
        // Part 2: 16-Member Ensemble LETKF Twin Experiment
        // =====================================================================
        echo::GridConfig cfg;
        cfg.nx = 32;
        cfg.ny = 32;
        cfg.nz = 24;
        cfg.n_ens = 16;
        cfg.dx = 2000.0;
        cfg.dy = 2000.0;
        cfg.z_top = 12000.0;
        cfg.bc_x = echo::BoundaryType::Periodic;
        cfg.bc_y = echo::BoundaryType::Periodic;

        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 285.0, 0.01);

        echo::ModelConfig mcfg;
        mcfg.dt = 8.0;
        mcfg.n_acoustic = 6;
        mcfg.enable_turbulence = true;
        mcfg.enable_surface = true;
        mcfg.enable_pbl_tke = true;
        mcfg.enable_microphysics = true;
        mcfg.enable_sppt = true;
        mcfg.enable_skeb = true;

        // Build hidden "Nature Run" truth (left half = land with +3.0 K warm anomaly, right half = open lake with 0 K anomaly)
        echo::State state(cfg);
        state.init_moisture_from_ref(ref);
        state.sfc.init_defaults(285.0f, 285.0f);

        auto h_land = Kokkos::create_mirror_view(state.sfc.land_mask);
        for (int j = 0; j < cfg.ny_tot(); ++j) {
            for (int i = 0; i < cfg.nx_tot(); ++i) {
                int ii = i - cfg.ng;
                h_land(j, i) = (ii < cfg.nx / 2) ? 1.0f : 0.0f;  // West=Land, East=Great Lake
            }
        }
        Kokkos::deep_copy(state.sfc.land_mask, h_land);

        // Prior ensemble: centered around theta_p = 0, with smooth 16-member regional forecast spread
        echo::ensemble::StochasticEngine::add_ic_perturbations(grid, state, 1.2f, 1.0f, 0.0f, 9001ULL, 10);
        echo::da::hydrostatic_rebalance(grid, ref, state);

        // Couple initial land skin/top-soil temperatures to each member's k=0 thermal perturbation
        // so ensemble T2m spread on this coarse dz=500 m, u=0 column isn't artificially suppressed
        // by a static identical T_skin = 285 K across all 16 members (leaving open lake SST untouched).
        {
            auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.theta_p);
            auto h_ts  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_skin);
            auto h_tsl = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_soil);
            for (int e = 0; e < cfg.n_ens; ++e) {
                for (int j = 0; j < cfg.ny_tot(); ++j) {
                    for (int i = 0; i < cfg.nx_tot(); ++i) {
                        if (h_land(j, i) >= 0.5f) {
                            echo::Real dth = h_thp(e, 0, j, i);
                            h_ts(e, j, i)     += dth;
                            h_tsl(e, 0, j, i) += dth;
                        }
                    }
                }
            }
            Kokkos::deep_copy(state.sfc.t_skin, h_ts);
            Kokkos::deep_copy(state.sfc.t_soil, h_tsl);
        }

        // Compute initial 2m/10m MOST diagnostics for all 16 members
        echo::surface::step_surface(grid, ref, mcfg, state, mcfg.dt);
        Kokkos::fence();

        // Measure prior ensemble mean T2m over lake (east half) before assimilation
        auto h_t2_prior = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t2m);
        double lake_t2_prior = 0.0;
        double land_t2_prior = 0.0;
        int n_lake_pts = 0, n_land_pts = 0;
        for (int j = cfg.ng + 8; j < cfg.ng + 24; ++j) {
            for (int i = cfg.ng + cfg.nx / 2 + 2; i < cfg.ng + cfg.nx - 4; ++i) {
                for (int e = 0; e < cfg.n_ens; ++e) lake_t2_prior += h_t2_prior(e, j, i);
                ++n_lake_pts;
            }
            for (int i = cfg.ng + 4; i < cfg.ng + cfg.nx / 2 - 2; ++i) {
                for (int e = 0; e < cfg.n_ens; ++e) land_t2_prior += h_t2_prior(e, j, i);
                ++n_land_pts;
            }
        }
        lake_t2_prior /= static_cast<double>(n_lake_pts * cfg.n_ens);
        land_t2_prior /= static_cast<double>(n_land_pts * cfg.n_ens);

        // Build synthetic SWOB land stations (observing +2.2 K warmer truth on land) + 1 bad outlier sensor
        std::vector<echo::da::Observation> obs;
        const double truth_t2_land = land_t2_prior + 2.2;
        const double truth_th_500m = 286.45 + 2.2;
        for (int sj = 4; sj <= 28; sj += 6) {
            for (int si = 4; si <= 14; si += 5) {
                echo::da::Observation o_t2;
                o_t2.x_m = static_cast<echo::Real>((si + 0.5) * cfg.dx);
                o_t2.y_m = static_cast<echo::Real>((sj + 0.5) * cfg.dy);
                o_t2.z_m = 2.0f;
                o_t2.value = static_cast<echo::Real>(truth_t2_land);
                o_t2.error_std = 0.5f;
                o_t2.land_mask = 1.0f;
                o_t2.type = static_cast<int>(echo::da::ObsType::T2m);
                obs.push_back(o_t2);

                echo::da::Observation o_th3d = o_t2;
                o_th3d.z_m = 500.0f;
                o_th3d.value = static_cast<echo::Real>(truth_th_500m);
                o_th3d.error_std = 0.6f;
                o_th3d.type = static_cast<int>(echo::da::ObsType::Theta3D);
                obs.push_back(o_th3d);
            }
        }
        // Intentionally inject 1 broken SWOB sensor (+50 K spike!) -> must be rejected by QC
        {
            echo::da::Observation bad;
            bad.x_m = 16000.0f;
            bad.y_m = 32000.0f;
            bad.z_m = 2.0f;
            bad.value = 340.0f;
            bad.error_std = 0.6f;
            bad.land_mask = 1.0f;
            bad.type = static_cast<int>(echo::da::ObsType::T2m);
            obs.push_back(bad);
        }

        echo::da::LETKFConfig lcfg;
        lcfg.horiz_loc_m = 20000.0;
        lcfg.vert_loc_m  = 3000.0;
        lcfg.mult_inflation = 1.08;
        lcfg.rtps_alpha = 0.70;
        lcfg.qc_sigma = 5.0;
        lcfg.mask_aware_surface = true;
        lcfg.hydrostatic_rebalance = true;

        // Save background state for IAU (Incremental Analysis Update) comparison
        echo::State bg_state(cfg);
        Kokkos::deep_copy(bg_state.u, state.u);
        Kokkos::deep_copy(bg_state.v, state.v);
        Kokkos::deep_copy(bg_state.w, state.w);
        Kokkos::deep_copy(bg_state.theta_p, state.theta_p);
        Kokkos::deep_copy(bg_state.pi_p, state.pi_p);
        Kokkos::deep_copy(bg_state.qv, state.qv);

        auto stats = echo::da::assimilate_letkf(grid, ref, lcfg, obs, state);

        // Verify land/water mask isolation over open lake
        auto h_t2_post = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t2m);
        double lake_t2_post = 0.0;
        for (int j = cfg.ng + 8; j < cfg.ng + 24; ++j) {
            for (int i = cfg.ng + cfg.nx / 2 + 2; i < cfg.ng + cfg.nx - 4; ++i) {
                for (int e = 0; e < cfg.n_ens; ++e) lake_t2_post += h_t2_post(e, j, i);
            }
        }
        lake_t2_post /= static_cast<double>(n_lake_pts * cfg.n_ens);
        double lake_leakage = std::abs(lake_t2_post - lake_t2_prior);

        // Apply LETKF increment smoothly via 10-step IAU + SPPT + SKEB to verify shock-free spin-up!
        constexpr int n_iau = 10;
        echo::da::IAUIncrement iau(cfg, n_iau);
        echo::da::compute_iau_increment(bg_state, state, iau);
        Kokkos::deep_copy(state.u, bg_state.u);
        Kokkos::deep_copy(state.v, bg_state.v);
        Kokkos::deep_copy(state.w, bg_state.w);
        Kokkos::deep_copy(state.theta_p, bg_state.theta_p);
        Kokkos::deep_copy(state.pi_p, bg_state.pi_p);
        Kokkos::deep_copy(state.qv, bg_state.qv);

        echo::Dycore dycore(grid, ref, mcfg);
        for (int s = 0; s < n_iau; ++s) {
            echo::da::apply_iau_step(grid, iau, state);
            dycore.step(state, mcfg.dt);
        }
        Kokkos::fence();
        auto post_diag = echo::io::compute_diagnostics(grid, ref, state, 0);

        std::cout << "\n=== Phase 2 Benchmark C2: 16-Member Kokkos LETKF + IAU Twin Experiment ===\n";
        std::cout << std::fixed << std::setprecision(3)
                  << "  Obs assimilated / QC rejected : " << stats.assimilated_obs << " / " << stats.rejected_qc << "\n"
                  << "  Prior -> Posterior RMSE       : " << stats.prior_rmse << " -> " << stats.posterior_rmse << " K\n"
                  << "  Prior -> Posterior Spread     : " << stats.mean_prior_spread << " -> " << stats.mean_posterior_spread << " K\n"
                  << "  Coastline lake leakage |dT2m| : " << lake_leakage << " K\n"
                  << "  Post-IAU 10-step max|w|       : " << post_diag.max_abs_w << " m/s\n";

        bool qc_ok     = (stats.rejected_qc == 1);
        bool rmse_ok   = (stats.posterior_rmse < 0.45 * stats.prior_rmse);
        bool spread_ok = (stats.mean_posterior_spread > 0.35 * stats.mean_prior_spread);
        bool mask_ok   = (lake_leakage < 0.5);
        bool shock_ok  = (post_diag.max_abs_w < 2.0 && std::isfinite(post_diag.max_abs_w));

        if (rad_ok && qc_ok && rmse_ok && spread_ok && mask_ok && shock_ok) {
            std::cout << "[PASS] Radiation + 16-member mask-aware Kokkos LETKF + SPPT/SKEB verified!\n";
        } else {
            std::cerr << "[FAIL] Phase 2 LETKF/Radiation verification missed a gate! "
                      << "(rad=" << rad_ok << " qc=" << qc_ok << " rmse=" << rmse_ok
                      << " spread=" << spread_ok << " mask=" << mask_ok << " shock=" << shock_ok << ")\n";
            ret = 1;
        }

        // =====================================================================
        // Part 3 (W2.3): Displaced Narrow Squall-Line / LES Snowband A/B Benchmark
        //   Horizontal-SO(2) Morphing LETKF vs Standard Eulerian LETKF
        // =====================================================================
        {
            echo::GridConfig mgrid_cfg;
            mgrid_cfg.nx = 40;
            mgrid_cfg.ny = 32;
            mgrid_cfg.nz = 12;
            mgrid_cfg.n_ens = 12;
            mgrid_cfg.dx = 2000.0;
            mgrid_cfg.dy = 2000.0;
            mgrid_cfg.z_top = 12000.0;
            mgrid_cfg.bc_x = echo::BoundaryType::Periodic;
            mgrid_cfg.bc_y = echo::BoundaryType::Periodic;

            echo::Grid mgrid(mgrid_cfg);
            echo::ReferenceState mref(mgrid);
            mref.init_constant_N(mgrid, 290.0, 0.01);

            echo::gale::Gale3DHelmholtz mhelm;
            echo::gale::GaleSettings hset;
            hset.cheb_outer_iters = 10;
            mhelm.init_from_echo_grid(mgrid, mref, 180.0, 0.0, 0.0, hset);

            const int nx = mgrid_cfg.nx, ny = mgrid_cfg.ny, nz = mgrid_cfg.nz, ng = mgrid_cfg.ng;
            const int ne = mgrid_cfg.n_ens;
            const double dx = mgrid_cfg.dx, dy = mgrid_cfg.dy;
            const double lx = nx * dx, ly = ny * dy;
            auto h_zs  = mgrid.host_z_s();
            auto h_rb  = mref.host_rho_bar();
            auto h_tb  = mref.host_theta_bar();
            auto h_pb  = mref.host_pi_bar();
            auto h_dz  = mgrid.host_dz_s();

            // Helper to populate a bowed narrow squall-line / LES snowband into a single member
            auto seed_band = [&](echo::State& st, int e, double x_center_m, double amp_scale, double bow_amp_m) {
                auto h_qr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qr);
                auto h_nr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.nr);
                auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
                auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
                auto h_u   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
                auto h_v   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.v);
                auto h_t2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.t2m);

                const double half_w = 3400.0;  // Narrow ~6.8 km band (classic squall line / LES snowband)
                for (int k = 0; k < nz; ++k) {
                    for (int j = 0; j < ny; ++j) {
                        const int gj = ng + j;
                        const double ym = (j + 0.5) * dy;
                        const double x_bow = x_center_m + bow_amp_m * std::sin(2.0 * echo::phys::pi_num * ym / ly);
                        for (int i = 0; i < nx; ++i) {
                            const int gi = ng + i;
                            const double xm = (i + 0.5) * dx;
                            const double zm = static_cast<double>(h_zs(k, gj, gi));
                            double dx_b = xm - x_bow;
                            if (dx_b > 0.5 * lx) dx_b -= lx;
                            if (dx_b < -0.5 * lx) dx_b += lx;
                            const double env_h = std::exp(-0.5 * (dx_b / half_w) * (dx_b / half_w));
                            const double env_z = std::exp(-0.5 * ((zm - 2800.0) / 2200.0) * ((zm - 2800.0) / 2200.0));
                            const double env   = env_h * env_z;
                            const double qr_v  = amp_scale * 2.8e-3 * env;
                            h_qr(e, k, gj, gi)  = echo::StorageReal(static_cast<echo::Real>(qr_v));
                            // Realistic Marshall-Palmer raindrop number concentration (~2e5 /kg -> ~48-52 dBZ core)
                            h_nr(e, k, gj, gi)  = echo::StorageReal(static_cast<echo::Real>((qr_v > 1.0e-7) ? (1.8e5 * std::sqrt(qr_v / 2.8e-3)) : 0.0));
                            h_qv(e, k, gj, gi)  = static_cast<echo::Real>(0.004 * std::exp(-zm / 3500.0) + amp_scale * 0.0045 * env);
                            // Leading warm inflow + trailing cold pool behind band
                            const double cp_env = std::exp(-0.5 * ((dx_b + 3000.0) / 4500.0) * ((dx_b + 3000.0) / 4500.0)) *
                                                  std::exp(-zm / 1800.0);
                            h_thp(e, k, gj, gi) = static_cast<echo::Real>(-2.5 * amp_scale * cp_env);
                            // Low-level convergence jet across band
                            const double u_conv = -6.0 * amp_scale * std::tanh(dx_b / 4500.0) * std::exp(-zm / 4000.0);
                            h_u(e, k, gj, gi)   = static_cast<echo::Real>(6.0 + u_conv);
                            h_v(e, k, gj, gi)   = static_cast<echo::Real>(4.0 + 3.0 * amp_scale * env_h * std::exp(-zm / 4500.0));
                            if (k == 0) {
                                h_t2(e, gj, gi) = static_cast<echo::Real>(289.0 - 3.2 * amp_scale * cp_env);
                            }
                        }
                        h_u(e, k, gj, ng + nx) = h_u(e, k, gj, ng);
                    }
                    for (int i = 0; i < nx; ++i) {
                        h_v(e, k, ng + ny, ng + i) = h_v(e, k, ng, ng + i);
                    }
                }
                Kokkos::deep_copy(st.qr, h_qr);
                Kokkos::deep_copy(st.nr, h_nr);
                Kokkos::deep_copy(st.qv, h_qv);
                Kokkos::deep_copy(st.theta_p, h_thp);
                Kokkos::deep_copy(st.u, h_u);
                Kokkos::deep_copy(st.v, h_v);
                Kokkos::deep_copy(st.sfc.t2m, h_t2);
            };

            // Truth state (1-member) with bowed band at x_true = 44 km (non-uniform bow = 3.2 km!)
            echo::GridConfig tcfg = mgrid_cfg;
            tcfg.n_ens = 1;
            echo::Grid tgrid(tcfg);
            echo::ReferenceState tref(tgrid);
            tref.init_constant_N(tgrid, 290.0, 0.01);
            echo::State truth_st(tcfg);
            truth_st.init_moisture_from_ref(tref);
            truth_st.sfc.init_defaults(290.0f, 290.0f);
            Kokkos::deep_copy(truth_st.sfc.land_mask, echo::Real(1.0));
            const double x_true_m = 44000.0;
            seed_band(truth_st, 0, x_true_m, 1.0, 3200.0);
            echo::gale::hydrostatic_terrain_rebalance(tgrid, tref, truth_st);

            // Compute truth 2D column-max dBZ and k=2 dBZ/u/v/T2m for scoring & synthetic obs
            auto compute_colmax_dbz_mean = [&](const echo::State& st, std::vector<double>& dbz_2d) {
                dbz_2d.assign(static_cast<size_t>(ny * nx), 0.0);
                const int ne_s = st.n_ens;
                auto h_qr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qr);
                auto h_nr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.nr);
                auto h_qi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi);
                auto h_qir = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qir);
                auto h_bir = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.bir);
                auto h_ni  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.ni);
                auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
                auto h_pip = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.pi_p);
                for (int j = 0; j < ny; ++j) {
                    const int gj = ng + j;
                    for (int i = 0; i < nx; ++i) {
                        const int gi = ng + i;
                        double sum_e = 0.0;
                        for (int e = 0; e < ne_s; ++e) {
                            double mx = 0.0;
                            for (int k = 0; k < nz; ++k) {
                                const double pi_k = std::max(0.05, static_cast<double>(h_pb(k, gj, gi) + h_pip(e, k, gj, gi)));
                                const double T_k  = static_cast<double>(h_tb(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_k;
                                const double d = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
                                    h_rb(k, gj, gi),
                                    static_cast<echo::Real>(static_cast<float>(h_qr(e, k, gj, gi))),
                                    static_cast<echo::Real>(static_cast<float>(h_nr(e, k, gj, gi))),
                                    static_cast<echo::Real>(static_cast<float>(h_qi(e, k, gj, gi))),
                                    static_cast<echo::Real>(static_cast<float>(h_qir(e, k, gj, gi))),
                                    static_cast<echo::Real>(static_cast<float>(h_bir(e, k, gj, gi))),
                                    static_cast<echo::Real>(static_cast<float>(h_ni(e, k, gj, gi))),
                                    static_cast<echo::Real>(T_k)));
                                mx = std::max(mx, d);
                            }
                            sum_e += mx;
                        }
                        dbz_2d[static_cast<size_t>(j * nx + i)] = sum_e / static_cast<double>(ne_s);
                    }
                }
            };

            std::vector<double> truth_dbz2d;
            compute_colmax_dbz_mean(truth_st, truth_dbz2d);

            // Build 12-member prior ensemble systematically displaced ~+11 km east (double-penalty zero-overlap!)
            // with member position spread (+7..+15 km), bow mismatch, and amplitude spread (+/-20%)
            echo::State ens_prior(mgrid_cfg);
            ens_prior.init_moisture_from_ref(mref);
            ens_prior.sfc.init_defaults(290.0f, 290.0f);
            Kokkos::deep_copy(ens_prior.sfc.land_mask, echo::Real(1.0));
            for (int e = 0; e < ne; ++e) {
                const double frac = (static_cast<double>(e) - 0.5 * (ne - 1)) / static_cast<double>(ne - 1);
                const double x_e  = x_true_m + 11000.0 + 7500.0 * frac;
                const double amp_e = 1.0 + 0.30 * std::sin(1.9 * (e + 1));
                const double bow_e = 2400.0 + 1200.0 * std::cos(1.3 * (e + 1));
                seed_band(ens_prior, e, x_e, amp_e, bow_e);
            }
            echo::gale::hydrostatic_terrain_rebalance(mgrid, mref, ens_prior);
            echo::bc::fill_dynamics_halos(ens_prior, mgrid_cfg);
            echo::bc::fill_moisture_halos(ens_prior, mgrid_cfg);

            // Clone prior for fair A/B comparison: Standard LETKF vs Morphing LETKF
            echo::State st_std(mgrid_cfg), st_morph(mgrid_cfg);
            auto clone_state = [](const echo::State& s, echo::State& d) {
                Kokkos::deep_copy(d.u, s.u); Kokkos::deep_copy(d.v, s.v); Kokkos::deep_copy(d.w, s.w);
                Kokkos::deep_copy(d.theta_p, s.theta_p); Kokkos::deep_copy(d.pi_p, s.pi_p);
                Kokkos::deep_copy(d.qv, s.qv); Kokkos::deep_copy(d.qc, s.qc); Kokkos::deep_copy(d.nc, s.nc);
                Kokkos::deep_copy(d.qr, s.qr); Kokkos::deep_copy(d.nr, s.nr);
                Kokkos::deep_copy(d.qi, s.qi); Kokkos::deep_copy(d.qir, s.qir);
                Kokkos::deep_copy(d.bir, s.bir); Kokkos::deep_copy(d.ni, s.ni);
                Kokkos::deep_copy(d.tke, s.tke);
                Kokkos::deep_copy(d.sfc.land_mask, s.sfc.land_mask);
                Kokkos::deep_copy(d.sfc.t2m, s.sfc.t2m); Kokkos::deep_copy(d.sfc.q2m, s.sfc.q2m);
                Kokkos::deep_copy(d.sfc.u10m, s.sfc.u10m); Kokkos::deep_copy(d.sfc.v10m, s.sfc.v10m);
                Kokkos::deep_copy(d.sfc.t_skin, s.sfc.t_skin); Kokkos::deep_copy(d.sfc.t_soil, s.sfc.t_soil);
            };
            clone_state(ens_prior, st_std);
            clone_state(ens_prior, st_morph);

            // Generate synthetic RadarDBZ + T2m observations from truth with deterministic noise
            std::vector<echo::da::Observation> sq_obs;
            {
                auto h_qr_t  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, truth_st.qr);
                auto h_nr_t  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, truth_st.nr);
                auto h_thp_t = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, truth_st.theta_p);
                auto h_pip_t = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, truth_st.pi_p);
                auto h_t2_t  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, truth_st.sfc.t2m);
                const int k_obs = 2;
                int obs_id = 0;
                for (int j = 2; j < ny; j += 4) {
                    for (int i = 2; i < nx; i += 2) {
                        const int gj = ng + j, gi = ng + i;
                        const double pi_k = std::max(0.05, static_cast<double>(h_pb(k_obs, gj, gi) + h_pip_t(0, k_obs, gj, gi)));
                        const double T_k  = static_cast<double>(h_tb(k_obs, gj, gi) + h_thp_t(0, k_obs, gj, gi)) * pi_k;
                        const double dbz_t = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
                            h_rb(k_obs, gj, gi),
                            static_cast<echo::Real>(static_cast<float>(h_qr_t(0, k_obs, gj, gi))),
                            static_cast<echo::Real>(static_cast<float>(h_nr_t(0, k_obs, gj, gi))),
                            echo::Real(0.0), echo::Real(0.0), echo::Real(0.0), echo::Real(0.0),
                            static_cast<echo::Real>(T_k)));
                        const double noise_d = 1.2 * std::sin(1.7 * (++obs_id));
                        echo::da::Observation od;
                        od.x_m = static_cast<echo::Real>((i + 0.5) * dx);
                        od.y_m = static_cast<echo::Real>((j + 0.5) * dy);
                        od.z_m = static_cast<echo::Real>(h_zs(k_obs, gj, gi));
                        od.value = static_cast<echo::Real>(std::max(0.0, dbz_t + noise_d));
                        od.error_std = echo::Real(3.0);
                        od.land_mask = echo::Real(1.0);
                        od.type = static_cast<int>(echo::da::ObsType::RadarDBZ);
                        sq_obs.push_back(od);

                        if (i % 4 == 2) {
                            echo::da::Observation ot = od;
                            ot.z_m = echo::Real(2.0);
                            ot.value = static_cast<echo::Real>(static_cast<double>(h_t2_t(0, gj, gi)) + 0.25 * std::cos(2.3 * obs_id));
                            ot.error_std = echo::Real(0.8);
                            ot.type = static_cast<int>(echo::da::ObsType::T2m);
                            sq_obs.push_back(ot);
                        }
                    }
                }
            }

            // Compute dry mass proxy before assimilation (integral of rho_bar * (1 + pi_p/...) or exact dry air mass)
            auto compute_dry_mass_proxy = [&](const echo::State& st) {
                auto h_pip = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.pi_p);
                auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
                double mass = 0.0;
                const double cp_rd_m1 = double(echo::phys::cp) / double(echo::phys::Rd) - 1.0;
                for (int e = 0; e < st.n_ens; ++e) {
                    for (int k = 0; k < nz; ++k) {
                        for (int j = 0; j < ny; ++j) {
                            const int gj = ng + j;
                            for (int i = 0; i < nx; ++i) {
                                const int gi = ng + i;
                                const double pi_k = std::max(0.05, static_cast<double>(h_pb(k, gj, gi) + h_pip(e, k, gj, gi)));
                                const double th_k = std::max(150.0, static_cast<double>(h_tb(k, gj, gi) + h_thp(e, k, gj, gi)));
                                const double rho_d = (double(echo::phys::p0) / (double(echo::phys::Rd) * th_k)) * std::pow(pi_k, cp_rd_m1);
                                mass += rho_d * static_cast<double>(h_dz(k, gj, gi)) * dx * dy;
                            }
                        }
                    }
                }
                return mass / static_cast<double>(st.n_ens);
            };
            const double dry_mass_before = compute_dry_mass_proxy(ens_prior);

            echo::gale::MorphLETKFConfig mcfg_da;
            mcfg_da.letkf_cfg.horiz_loc_m = 16000.0;
            mcfg_da.letkf_cfg.vert_loc_m  = 3500.0;
            mcfg_da.letkf_cfg.mult_inflation = 1.05;
            mcfg_da.letkf_cfg.adaptive_inflation = false;
            mcfg_da.letkf_cfg.rtps_alpha = 0.65;
            mcfg_da.letkf_cfg.qc_sigma = 8.0;
            mcfg_da.letkf_cfg.assimilate_hydrometeors = true;
            mcfg_da.max_shift_m = 18000.0;
            mcfg_da.coarse_step_m = 2000.0;
            mcfg_da.control_nx = 4;
            mcfg_da.control_ny = 4;
            mcfg_da.refine_iters = 10;
            mcfg_da.pos_kalman_gain = 0.96;
            mcfg_da.pos_spread_retain = 0.25;
            mcfg_da.projection_dt_s = 180.0;

            // (A) Standard LETKF
            echo::da::assimilate_letkf(mgrid, mref, mcfg_da.letkf_cfg, sq_obs, st_std);
            // (B) Horizontal-SO(2) Morphing LETKF + SLEVE Continuity Projection
            auto mstats = echo::gale::GaleMorphingLETKF::assimilate(mgrid, mref, mhelm, mcfg_da, sq_obs, st_morph);

            // Compute quantitative scoring metrics: Position error [km], 2D dBZ RMSE, FSS (>=25 dBZ, r=2 cells), NaN check, dry mass drift
            auto score_band = [&](const echo::State& st, double& pos_err_km, double& dbz_rmse, double& fss25, bool& all_finite) {
                std::vector<double> pred_dbz;
                compute_colmax_dbz_mean(st, pred_dbz);
                all_finite = true;
                double sum_sq = 0.0;
                double x_c_num = 0.0, x_c_den = 0.0, t_c_num = 0.0, t_c_den = 0.0;
                for (int j = 0; j < ny; ++j) {
                    for (int i = 0; i < nx; ++i) {
                        const size_t id = static_cast<size_t>(j * nx + i);
                        const double p = pred_dbz[id], t = truth_dbz2d[id];
                        if (!std::isfinite(p)) all_finite = false;
                        sum_sq += (p - t) * (p - t);
                        const double xm = (i + 0.5) * dx;
                        if (p >= 20.0) { x_c_num += xm * p; x_c_den += p; }
                        if (t >= 20.0) { t_c_num += xm * t; t_c_den += t; }
                    }
                }
                dbz_rmse = std::sqrt(sum_sq / static_cast<double>(ny * nx));
                const double xp_c = (x_c_den > 0.0) ? (x_c_num / x_c_den) : 0.0;
                const double xt_c = (t_c_den > 0.0) ? (t_c_num / t_c_den) : x_true_m;
                pos_err_km = std::abs(xp_c - xt_c) / 1000.0;

                // Fractions Skill Score (Roberts & Lean 2008) at >= 25 dBZ with 6 km neighborhood (r=1 cell -> 3x3)
                const int rad = 1;
                double num = 0.0, den = 0.0;
                for (int j = 0; j < ny; ++j) {
                    for (int i = 0; i < nx; ++i) {
                        int cp = 0, ct = 0, cnt = 0;
                        for (int dj = -rad; dj <= rad; ++dj) {
                            const int jj = (j + dj + ny) % ny;
                            for (int di = -rad; di <= rad; ++di) {
                                const int ii = (i + di + nx) % nx;
                                const size_t id = static_cast<size_t>(jj * nx + ii);
                                if (pred_dbz[id] >= 25.0) ++cp;
                                if (truth_dbz2d[id] >= 25.0) ++ct;
                                ++cnt;
                            }
                        }
                        const double fp = static_cast<double>(cp) / static_cast<double>(cnt);
                        const double ft = static_cast<double>(ct) / static_cast<double>(cnt);
                        num += (fp - ft) * (fp - ft);
                        den += fp * fp + ft * ft;
                    }
                }
                fss25 = (den > 1.0e-12) ? (1.0 - num / den) : 0.0;
            };

            double pos_pri = 0.0, rmse_pri = 0.0, fss_pri = 0.0; bool fin_pri = true;
            double pos_std = 0.0, rmse_std = 0.0, fss_std = 0.0; bool fin_std = true;
            double pos_mrp = 0.0, rmse_mrp = 0.0, fss_mrp = 0.0; bool fin_mrp = true;
            score_band(ens_prior, pos_pri, rmse_pri, fss_pri, fin_pri);
            score_band(st_std,    pos_std, rmse_std, fss_std, fin_std);
            score_band(st_morph,  pos_mrp, rmse_mrp, fss_mrp, fin_mrp);
            const double dry_mass_after = compute_dry_mass_proxy(st_morph);
            const double dry_mass_rel_drift = std::abs(dry_mass_after - dry_mass_before) / std::max(1.0, dry_mass_before);

            std::cout << "\n=== W2.3 Benchmark: Displaced Narrow Squall-Line / LES Snowband (Morphing vs Standard LETKF) ===\n";
            std::cout << std::fixed << std::setprecision(3)
                      << "  Prior        : pos_err=" << pos_pri << " km, dBZ_RMSE=" << rmse_pri << ", FSS25=" << fss_pri << "\n"
                      << "  Std LETKF    : pos_err=" << pos_std << " km, dBZ_RMSE=" << rmse_std << ", FSS25=" << fss_std << "\n"
                      << "  Morph LETKF  : pos_err=" << pos_mrp << " km, dBZ_RMSE=" << rmse_mrp << ", FSS25=" << fss_mrp << "\n"
                      << "  Morph Invar  : min_det=" << mstats.min_jacobian_det
                      << ", so2_err=" << std::scientific << std::setprecision(2) << mstats.max_so2_ortho_err
                      << ", dry_mass_drift=" << dry_mass_rel_drift
                      << ", div_ratio=" << (mstats.proj_stats.div_norm_after / std::max(1.0e-30, mstats.proj_stats.div_norm_before))
                      << ", slip_err=" << mstats.proj_stats.max_slip_err << std::fixed << "\n";

            bool morph_ok = fin_mrp &&
                            (pos_mrp < 0.45 * pos_std && pos_mrp < 2.5) &&
                            (rmse_mrp < 0.70 * rmse_std) &&
                            (fss_mrp > fss_std + 0.15 && fss_mrp > 0.75) &&
                            (mstats.min_jacobian_det > 0.25) &&
                            (mstats.max_so2_ortho_err < 1.0e-12) &&
                            (dry_mass_rel_drift < 5.0e-3) &&
                            (mstats.proj_stats.max_slip_err < 1.0e-10);
            if (morph_ok) {
                std::cout << "[PASS] W2.3 Horizontal-SO(2) Morphing LETKF beats Standard LETKF on position, RMSE, & FSS with exact invariants!\n";
            } else {
                std::cerr << "[FAIL] W2.3 Morphing LETKF benchmark missed a gate!\n";
                ret = 1;
            }
        }
    }
    Kokkos::finalize();
    return ret;
}
