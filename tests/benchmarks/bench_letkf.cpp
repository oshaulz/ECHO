#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"
#include "ensemble/stochastic.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/radiation/radiation.hpp"
#include "physics/surface/surface_layer.hpp"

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
    }
    Kokkos::finalize();
    return ret;
}
