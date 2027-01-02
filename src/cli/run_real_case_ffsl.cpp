#include "cli/real_case_helpers.hpp"
#include "dynamics/boundary.hpp"
#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_da.hpp"
#include "dynamics/ffsl/ffsl_hazards.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/stochastic.hpp"
#include "io/cloud_soil_da.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/surface/surface_layer.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>

namespace echo::cli {

int run_real_case_ffsl(const echo::RunConfig& rcfg,
                       const RealCaseCLIOptions& t1) {
    const std::string& lh_iau_radar_path     = t1.lh_iau_radar_path;
    const std::string& lh_iau_radar_end_path = t1.lh_iau_radar_end_path;
    const double       lh_iau_minutes        = t1.lh_iau_minutes;
    const std::string& obs_4d_path           = t1.obs_4d_path;
    const bool         force_det_3dvar       = t1.force_det_3dvar;
    const double       ls_blend_alpha        = t1.ls_blend_alpha;
    const bool         enable_caldas_soil_da = t1.enable_caldas_soil_da;
    const bool         enable_cloud_analysis = t1.enable_cloud_analysis;
    const std::string& init_path        = rcfg.io.init_path;
    const std::string& lbc_path         = rcfg.io.lbc_path;
    const std::string& obs_path         = rcfg.io.obs_path;
    const std::string& mrms_goes_path   = rcfg.io.mrms_goes_path;
    const std::string& fused_radar_path = rcfg.io.fused_radar_path;
    const std::string& restart_in_path  = rcfg.io.restart_in_path;
    const std::string& restart_out_path = rcfg.io.restart_out_path;
    const std::string& out_path         = rcfg.io.out_path;

    const int      n_ens              = rcfg.grid.n_ens;
    const double   duration_s         = rcfg.io.duration_s;
    const double   dt                 = rcfg.model.dt;
    const double   out_interval_s     = rcfg.io.out_interval_s;
    const int      iau_steps          = rcfg.letkf.iau_steps;
    const bool     enable_letkf       = rcfg.letkf.enabled;
    const bool     enable_radar_nudge = rcfg.io.radar_nudge;
    const echo::MembersExportMode members_mode = rcfg.io.members_mode;
    const uint64_t seed               = rcfg.model.rng_seed;

    if (init_path.empty()) {
        std::cerr << "[ECHO] --init <echo_init.nc> (or [io] init in --config) is required for 'echo run'.\n";
        print_usage();
        return 1;
    }

    // 1. Load real-case init file (Grid + SLEVE + ReferenceState + State + SurfaceState)
    echo::io::CaseMetadata meta;
    std::unique_ptr<echo::Grid> grid;
    std::unique_ptr<echo::ReferenceState> ref;
    std::unique_ptr<echo::State> state;
    if (!echo::io::load_init_netcdf(init_path, n_ens, meta, grid, ref, state)) {
        return 1;
    }
    if (rcfg.model.enable_microphysics && rcfg.model.enable_p3_ice && rcfg.model.enable_p3_2cat_ice) {
        state->enable_p3_2cat_storage();
    }
    if (rcfg.model.enable_microphysics && rcfg.model.enable_p3_ice && rcfg.model.enable_p3_3mom_ice) {
        state->allocate_p3_3mom();
    }
    if (rcfg.model.enable_smoke_tracer) {
        state->allocate_smoke();
        state->allocate_smoke_dep();
    }

    std::cout << "\n[ECHO FFSL Run] Loaded " << init_path << " (" << meta.source_model << ", valid "
              << meta.valid_time_utc << ")\n";
    std::cout << "  Grid      : " << grid->cfg.nx << " x " << grid->cfg.ny << " x " << grid->cfg.nz
              << " (dx=" << std::fixed << std::setprecision(0) << grid->cfg.dx
              << " m, z_top=" << grid->cfg.z_top << " m, n_ens=" << grid->cfg.n_ens
              << ", state=" << std::setprecision(1) << state->memory_mb() << " MB)\n";

    // 2. Optional warm-cycling restart (stash compact n_ens=1 parent IC if --ls-blend-alpha > 0)
    bool warm_started = false;
    bool restart_has_sfc_diag = false;
    std::unique_ptr<echo::State> parent_ic;
    if (!restart_in_path.empty()) {
        if (ls_blend_alpha > 0.0) {
            // Allocate ONLY the 3-4 views read by apply_large_scale_blend (7.35 GiB vs 32.5 GiB full State!)
            parent_ic = std::make_unique<echo::State>();
            parent_ic->n_ens  = 1;
            parent_ic->nz     = state->nz;
            parent_ic->ny_tot = state->ny_tot;
            parent_ic->nx_tot = state->nx_tot;
            parent_ic->u = echo::View4D<echo::Real>("parent.u", 1, state->nz, state->ny_tot, state->nx_tot + 1);
            parent_ic->v = echo::View4D<echo::Real>("parent.v", 1, state->nz, state->ny_tot + 1, state->nx_tot);
            parent_ic->theta_p = echo::View4D<echo::Real>("parent.theta_p", 1, state->nz, state->ny_tot, state->nx_tot);
            Kokkos::deep_copy(
                Kokkos::subview(parent_ic->u, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                Kokkos::subview(state->u, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL));
            Kokkos::deep_copy(
                Kokkos::subview(parent_ic->v, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                Kokkos::subview(state->v, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL));
            Kokkos::deep_copy(
                Kokkos::subview(parent_ic->theta_p, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                Kokkos::subview(state->theta_p, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL));
            if (rcfg.model.enable_microphysics) {
                parent_ic->qv = echo::View4D<echo::Real>("parent.qv", 1, state->nz, state->ny_tot, state->nx_tot);
                Kokkos::deep_copy(
                    Kokkos::subview(parent_ic->qv, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                    Kokkos::subview(state->qv, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL));
            }
        }
        if (echo::io::load_restart_netcdf(restart_in_path, *grid, *state, ref.get(), &restart_has_sfc_diag)) {
            warm_started = true;
            std::cout << "  Warm Start: Loaded restart state from " << restart_in_path
                      << " (t=" << state->sim_time_s << " s)\n";
            // Zero cycle accumulators (precip_rain/ice, smoke_*_dep) on --restart-in handoff
            state->zero_cycle_accumulators();
            state->sim_time_s = 0.0;
        } else {
            parent_ic.reset();
            std::cerr << "[ECHO] Warning: Failed to load restart " << restart_in_path
                      << "; proceeding with cold start.\n";
        }
    }

    // 3. Finalize operational ModelConfig & FfslSettings from RunConfig + init metadata
    echo::ModelConfig mcfg = rcfg.model;
    mcfg.dycore = echo::DycoreType::FFSL;
    mcfg.start_day_of_year = static_cast<int>(std::lround(meta.day_of_year));
    mcfg.start_utc_seconds = meta.utc_hour * 3600.0;
    mcfg.enable_sppt = rcfg.model.enable_sppt && (n_ens > 1);
    mcfg.enable_skeb = rcfg.model.enable_skeb && (n_ens > 1);
    mcfg.enable_spp  = (rcfg.model.enable_spp || rcfg.spp.enabled) && (n_ens > 1);

    // Clamp n_fast_modes cleanly if the loaded init file has fewer vertical levels than preset
    echo::FfslSettings gcfg = mcfg.ffsl;
    gcfg.n_fast_modes = std::max(1, std::min(grid->cfg.nz, gcfg.n_fast_modes));

    // 4. Balanced zero-mean IC perturbations for cold-started ensembles
    if (n_ens > 1 && !warm_started) {
        echo::ensemble::StochasticEngine::add_ic_perturbations(
            *grid, *state, echo::Real(0.8), echo::Real(1.2), echo::Real(0.0005), seed, 8, ref.get());
        echo::ffsl::hydrostatic_terrain_rebalance(*grid, *ref, *state, true);
        sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/true);
        std::cout << "  Ensemble  : Generated " << n_ens << " hydrostatically balanced IC members\n";
    } else if (!warm_started || !restart_has_sfc_diag) {
        sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
    }

    // 5. Load surface/upper-air obs CSV.
    //    - On cold starts (!warm_started) or deterministic runs (n_ens == 1 / --no-letkf):
    //      apply spread-preserving ensemble-mean Barnes/OI (eliminates GDPS surface bias, couples
    //      t_skin/t_soil/PBL, preserves 100% ensemble spread, and avoids redundant zero-spread cold LETKF).
    //    - On warm-started ensembles (warm_started && enable_letkf && n_ens >= 2):
    //      flow-dependent 4D-MM-LETKF runs BEFORE Gridded DA using genuine forecast error covariances.
    std::vector<echo::da::Observation> all_obs;
    int holdout_skipped = 0;
    if (!obs_path.empty()) {
        if (echo::io::load_obs_csv(obs_path, *grid, all_obs, &holdout_skipped)) {
            std::cout << "  Obs CSV   : Loaded " << all_obs.size() << " observations from " << obs_path
                      << " (" << holdout_skipped << " blind holdout stations excluded)\n";
        }
    }
    // 6. Initialize ECHO 3D semi-implicit FFSL dynamical core (with SPPT/SKEB/SPP & 3D SLEVE Helmholtz)
    echo::ffsl::Ffsl3DDycore dycore(*grid, *ref, mcfg, gcfg);
    if (mcfg.enable_spp && n_ens > 1) {
        echo::ensemble::SPPConfig spp_cfg{};
        spp_cfg.enable_spp     = true;
        spp_cfg.tau_s          = rcfg.spp.tau_s;
        spp_cfg.sigma_r_skin   = rcfg.spp.sigma_r_skin;
        spp_cfg.sigma_z0       = rcfg.spp.sigma_z0;
        spp_cfg.sigma_edmf_ent = rcfg.spp.sigma_edmf_ent;
        spp_cfg.sigma_p3_rime  = rcfg.spp.sigma_p3_rime;
        spp_cfg.sigma_p3_auto  = rcfg.spp.sigma_p3_auto;
        spp_cfg.log_cap        = rcfg.spp.log_cap;
        dycore.configure_spp(spp_cfg);
    }

    // 6a. Optional scale-selective 2D DCT-II parent large-scale blending BEFORE DA (warm cycles)
    if (warm_started && parent_ic && ls_blend_alpha > 0.0) {
        dycore.import_from_state(*state);
        dycore.apply_large_scale_blend(*state, *parent_ic, ls_blend_alpha);
        parent_ic.reset();
        std::cout << "  LS-Blend  : Applied 2D DCT-II large-scale parent blend (alpha="
                  << std::fixed << std::setprecision(2) << ls_blend_alpha << ", 600-1200 km)\n";
    } else {
        parent_ic.reset();
    }

    bool use_iau = false;
    bool caldas_iau_pending = false;
    echo::View3D<echo::Real> caldas_dt2m, caldas_dq2m;
    echo::da::IAUIncrement iau_inc;

    // Persistent Online GOES ABI VarBC state (explicit --varbc-in/--varbc-out/--varbc-file or restart sidecar)
    const std::string eff_varbc_in = !t1.varbc_in_path.empty()
                                         ? t1.varbc_in_path
                                         : (!t1.varbc_file_path.empty()
                                                ? t1.varbc_file_path
                                                : (!restart_in_path.empty() ? (restart_in_path + ".varbc.json") : ""));
    const std::string eff_varbc_out = !t1.varbc_out_path.empty()
                                          ? t1.varbc_out_path
                                          : (!t1.varbc_file_path.empty()
                                                 ? t1.varbc_file_path
                                                 : (!restart_out_path.empty() ? (restart_out_path + ".varbc.json") : ""));
    echo::io::VarBCState varbc_state{};
    varbc_state.enabled = t1.enable_varbc;
    bool varbc_loaded = false;
    bool varbc_updated = false;
    if (t1.enable_varbc && !eff_varbc_in.empty() && echo::io::load_varbc_state(eff_varbc_in, varbc_state)) {
        varbc_loaded = true;
        varbc_state.enabled = t1.enable_varbc;
        std::cout << "  VarBC     : Loaded persistent ABI bias state from " << eff_varbc_in
                  << " (c0=[" << std::fixed << std::setprecision(2)
                  << varbc_state.beta[0][0] << ", " << varbc_state.beta[1][0] << ", "
                  << varbc_state.beta[2][0] << ", " << varbc_state.beta[3][0] << "] K)\n";
    }
    auto save_varbc_now = [&](const char* tag) {
        if (!eff_varbc_out.empty() && t1.enable_varbc &&
            (varbc_updated || !t1.varbc_file_path.empty() || !t1.varbc_out_path.empty())) {
            if (echo::io::save_varbc_state(eff_varbc_out, varbc_state)) {
                std::cout << "  VarBC     : Saved ABI bias state (" << tag << ", beta0=["
                          << std::fixed << std::setprecision(2)
                          << varbc_state.beta[0][0] << ", " << varbc_state.beta[1][0] << ", "
                          << varbc_state.beta[2][0] << ", " << varbc_state.beta[3][0]
                          << "] K) -> " << eff_varbc_out << "\n";
            } else {
                std::cerr << "[ECHO] Warning: Failed to save VarBC state to " << eff_varbc_out << "\n";
            }
        }
    };

    // 6b. Open optional time-varying Davies LBC & spectral-nudging streamer early so any
    //     in-process Boost Period shares the exact same LBC stream aligned with init start time.
    echo::io::LBCStreamer lbc;
    if (!lbc_path.empty()) {
        if (!lbc.open(lbc_path, *grid, mcfg.davies_width) || !lbc.update(0.0, *ref, *state)) {
            std::cerr << "[ECHO FFSL] ERROR: Failed to load valid LBC stream from " << lbc_path << "\n";
            return 1;
        }
        std::cout << "  LBC Stream: Opened " << lbc_path << " (" << lbc.num_times() << " time levels)\n";
    }

    // 6c. Optional In-Process Causal Sub-Hourly Pre-Forecast Boost Period with FGAT (--boost-manifest)
    //     Zero restart I/O, zero extra VRAM; 0-cost no-op when --boost-manifest is omitted.
    double boost_offset_s = 0.0;
    std::string boost_last_mrms_goes;
    if (!t1.boost_manifest_path.empty()) {
        std::vector<echo::io::BoostLegConfig> boost_legs;
        echo::io::BoostManifestMeta boost_meta{};
        if (!echo::io::load_boost_manifest(t1.boost_manifest_path, boost_legs, &boost_meta)) {
            std::cerr << "[ECHO] Failed to load boost manifest: " << t1.boost_manifest_path << "\n";
            return 1;
        }
        RealCaseCLIOptions boost_t1 = t1;
        if (boost_t1.dual_res_geps_path.empty() && !boost_meta.ecmwf_ens_path.empty()) {
            boost_t1.dual_res_geps_path = boost_meta.ecmwf_ens_path;
            if (!boost_t1.dual_res_stride_explicit && boost_meta.ecmwf_ens_stride >= 2) {
                boost_t1.dual_res_stride = boost_meta.ecmwf_ens_stride;
            }
            if (!boost_t1.dual_res_members_explicit && boost_meta.ecmwf_ens_members >= 2) {
                boost_t1.dual_res_members = boost_meta.ecmwf_ens_members;
            }
        }
        std::cout << "\n[Boost Period] Running " << boost_legs.size()
                  << " causal in-process pre-forecast legs from " << t1.boost_manifest_path;
        if (boost_t1.enable_multiscale_da) {
            std::cout << " [2-Pass Multiscale Cascade"
                      << (boost_t1.cloud_before_pass2 ? " + CloudDA-before-Pass2" : "") << "]";
        }
        std::cout << "\n";
        dycore.import_from_state(*state);

        // Persist DualRes-EnVar operator, CoarseEnsembleStepper & static 2D surface norm caches
        // across boost legs (all freed before free forecast starts -> 0 B extra free-forecast VRAM).
        std::unique_ptr<echo::da::DualResEnVarOp> boost_dual_op;
        std::unique_ptr<echo::da::CoarseEnsembleStepper> boost_dual_stepper;
        echo::io::StaticSfcVarCache boost_sfc_cache;
        echo::io::StaticSfcVarCache boost_sfc_cache_p2;
        const echo::io::MultiscaleCascadeConfig cascade_cfg{};
        bool abi_varbc_started = (warm_started || varbc_loaded);
        bool mw_varbc_started  = (warm_started || varbc_loaded);

        for (size_t lidx = 0; lidx < boost_legs.size(); ++lidx) {
            const auto& leg = boost_legs[lidx];
            const auto rr = echo::io::compute_rapid_refresh_scale(leg);
            const double leg_dur_s = std::max(0.0, leg.duration_min * 60.0);
            const int leg_steps = std::max(0, static_cast<int>(std::llround(leg_dur_s / dt)));
            const double leg_start_t_s = state->sim_time_s;
            std::cout << "  [Boost Leg " << (lidx + 1) << "/" << boost_legs.size()
                      << "] duration=" << std::fixed << std::setprecision(1) << leg.duration_min
                      << " min (" << leg_steps << " steps), fgat=" << (leg.use_fgat ? "ON" : "OFF");
            if (rr.is_rapid_refresh) std::cout << ", rapid_refresh=ON";
            if (!leg.obs_csv.empty()) std::cout << ", obs=" << leg.obs_csv;
            if (!leg.mrms_goes.empty()) std::cout << ", mrms=" << leg.mrms_goes;
            if (!leg.lh_iau_radar.empty()) std::cout << ", lh_iau=" << leg.lh_iau_radar;
            std::cout << "\n" << std::flush;

            // Ensure DualRes operator is ready BEFORE leg integration so Mode B can snapshot t_start
            RealCaseCLIOptions leg_t1 = boost_t1;
            if (!leg.ecmwf_ens_path.empty()) {
                leg_t1.dual_res_geps_path = leg.ecmwf_ens_path;
            }
            if (leg_t1.enable_dual_res_envar && leg_t1.dual_res_beta > 1.0e-12) {
                const bool need_fine_refresh =
                    (boost_dual_op && !boost_dual_stepper && leg_t1.dual_res_geps_path.empty());
                if (!boost_dual_op || need_fine_refresh) {
                    init_optional_dual_res_envar(*grid, *ref, *state, leg_t1, boost_dual_op, boost_dual_stepper);
                }
                if (boost_dual_stepper && boost_dual_op && leg_dur_s > 0.0) {
                    boost_dual_op->snapshot_start_endpoint();
                }
            }

            std::vector<echo::da::Observation> leg_obs;
            echo::da::EnsembleObsTrajectory fgat_traj;
            bool fgat_end_relative = false;
            if (!leg.obs_csv.empty()) {
                int leg_ho = 0;
                if (echo::io::load_obs_csv(leg.obs_csv, *grid, leg_obs, &leg_ho) && !leg_obs.empty()) {
                    std::cout << "    Obs CSV : Loaded " << leg_obs.size() << " obs (" << leg_ho << " holdout skipped)\n";
                    if (leg.use_fgat && leg_steps > 0) {
                        echo::io::ObsPreprocessConfig pcfg{};
                        auto leg_obs_qc = echo::io::preprocess_and_qc_obs(*grid, *ref, *state, leg_obs, pcfg, nullptr);
                        if (!leg_obs_qc.empty()) {
                            double min_obs_t = 0.0;
                            for (const auto& ob : leg_obs_qc) {
                                const double ot = static_cast<double>(ob.time_s);
                                if (std::isfinite(ot)) min_obs_t = std::min(min_obs_t, ot);
                            }
                            fgat_end_relative = (min_obs_t < -0.5 * dt);
                            fgat_traj = echo::da::EnsembleObsTrajectory(leg_obs_qc, n_ens);
                            const double t_rec0 = fgat_end_relative ? (0.0 - leg_dur_s) : 0.0;
                            (void)echo::da::record_obs_slot(*grid, *ref, *state, t_rec0, 0.5 * dt, fgat_traj);
                        }
                    }
                }
            }

            echo::io::RadarLatentHeatingIAU leg_lh_iau;
            const bool has_leg_waypoints = !leg.lh_iau_radar_waypoints.empty();
            if ((!leg.lh_iau_radar.empty() || has_leg_waypoints) && leg_steps > 0) {
                echo::io::LatentHeatingIAUConfig lh_cfg;
                const bool has_moving_end = !leg.lh_iau_radar_end.empty() || (leg.lh_iau_radar_waypoints.size() >= 2u);
                const double default_lh_min = has_moving_end ? 60.0 : 15.0;
                const double req_min = (leg.lh_iau_minutes >= 0.0)
                                           ? leg.lh_iau_minutes
                                           : std::min(leg.duration_min, default_lh_min);
                lh_cfg.duration_s = std::max(0.0, std::min(60.0, req_min)) * 60.0;
                lh_cfg.end_time_s = leg_dur_s;
                // Warm-leg de-stacking: on warm Legs 3-4 (or warm-started cycles), keep moisture-only
                // sub-freezing stratiform maintenance (0 K stratiform warming, tau=3600 s, T < 0 C only)
                // and trim cumulative convective warming cap 0.95 -> 0.65 K.
                if (warm_started || lidx >= 2) {
                    lh_cfg.enable_stratiform_maint = true;
                    lh_cfg.strat_rate_scale        = 0.0;
                    lh_cfg.strat_max_cum_dth_k     = 0.0;
                    lh_cfg.strat_qv_tau_s          = 3600.0;
                    lh_cfg.strat_qv_cold_only      = true;
                    lh_cfg.max_cum_dth_k           = 0.65;
                }
                if (rr.is_rapid_refresh) {
                    lh_cfg.max_cum_dth_k *= rr.lh_iau_dth_scale;
                }
                bool loaded_end = false;
                bool lh_ok = false;
                if (has_leg_waypoints) {
                    std::vector<std::pair<double, std::string>> wp_s;
                    wp_s.reserve(leg.lh_iau_radar_waypoints.size());
                    const size_t n_wp = leg.lh_iau_radar_waypoints.size();
                    for (size_t wi = 0; wi < n_wp; ++wi) {
                        const auto& wp = leg.lh_iau_radar_waypoints[wi];
                        if (wp.path.empty()) continue;
                        const double t_s = (wp.time_min >= 0.0)
                                               ? (wp.time_min * 60.0)
                                               : ((n_wp > 1u)
                                                      ? (leg_dur_s * static_cast<double>(wi) / static_cast<double>(n_wp - 1u))
                                                      : 0.0);
                        wp_s.emplace_back(t_s, wp.path);
                    }
                    if (!wp_s.empty() && leg_lh_iau.init_waypoints(wp_s, *grid, lh_cfg)) {
                        lh_ok = true;
                        loaded_end = leg_lh_iau.has_end_reflectivity();
                    }
                }
                if (!lh_ok && !leg.lh_iau_radar.empty()) {
                    if (leg_lh_iau.init(leg.lh_iau_radar, *grid, lh_cfg)) {
                        lh_ok = true;
                        if (!leg.lh_iau_radar_end.empty()) {
                            loaded_end = leg_lh_iau.set_end_reflectivity(leg.lh_iau_radar_end, *grid);
                        }
                    }
                }
                if (lh_ok && leg_lh_iau.is_active()) {
                    std::cout << "    LH-IAU  : Active (" << std::fixed << std::setprecision(1)
                              << (leg_lh_iau.duration_s() / 60.0) << " min, echo_cells="
                              << leg_lh_iau.num_echo_cells() << ", moving_end="
                              << (loaded_end ? "ON" : "OFF");
                    if (rr.is_rapid_refresh) {
                        std::cout << ", dth_cap=" << std::setprecision(3) << lh_cfg.max_cum_dth_k << " K";
                    }
                    if (leg_lh_iau.num_waypoints() >= 3u) {
                        std::cout << ", waypoints=" << leg_lh_iau.num_waypoints();
                    }
                    std::cout << ")\n";
                }
            }

            echo::View3D<echo::Real> leg_p0_mm;
            if (enable_caldas_soil_da && mcfg.enable_surface && leg_steps > 0 && !leg.obs_csv.empty()) {
                leg_p0_mm = compute_total_precip_mm(*state);
            }

            for (int s = 1; s <= leg_steps; ++s) {
                const double leg_t_before = static_cast<double>(s - 1) * dt;
                if (lbc.is_open()) {
                    lbc.update(state->sim_time_s, *ref, *state);
                }
                if (leg_lh_iau.is_active() && leg_lh_iau.apply_step(leg_t_before, dt, *grid, *ref, *state)) {
                    dycore.invalidate_halos();
                }
                dycore.step(*state, dt);
                if (leg.use_fgat && fgat_traj.n_obs > 0) {
                    const double leg_t_after = static_cast<double>(s) * dt;
                    const double t_rec = fgat_end_relative ? (leg_t_after - leg_dur_s) : leg_t_after;
                    (void)echo::da::record_obs_slot(*grid, *ref, *state, t_rec, 0.5 * dt, fgat_traj);
                }
            }
            leg_lh_iau = echo::io::RadarLatentHeatingIAU{};  // Release LH-IAU buffers before leg-end DA
            const double leg_end_t_s = state->sim_time_s;

            // Refresh steering winds, advance CoarseEnsembleStepper & configure 4D-DualRes leg window
            if (boost_dual_stepper && boost_dual_op && leg_dur_s > 0.0) {
                boost_dual_stepper->refresh_bg_winds(*grid, *state);
                boost_dual_stepper->step(leg_dur_s);
                boost_dual_stepper->bind_to_operator(*boost_dual_op);
            }
            if (boost_dual_op) {
                boost_dual_op->set_leg_4d_window(leg_start_t_s, leg_end_t_s);
            }

            // Helper lambda for Pass-A MRMS + Pass-B GriddedDA + CloudDA (reused in both legacy & cascade ordering)
            auto run_leg_radar_and_cloud_da = [&]() {
                const bool leg_has_rad_or_cld = (!leg.mrms_goes.empty() || !leg.fused_radar.empty() ||
                                                 enable_cloud_analysis || has_cloud_obs(leg_obs));
                PreRadarScreenSnap leg_pr_snap;
                if (leg_has_rad_or_cld && mcfg.enable_surface) {
                    leg_pr_snap = snapshot_pre_radar_screen(*state);
                }
                bool leg_rad_mod = false;
                if (!leg.mrms_goes.empty()) {
                    echo::io::FusedRadarConfig mcfg_rad;
                    const bool is_warm_leg = (warm_started || lidx > 0);
                    mcfg_rad.nudge_weight =
                        (!is_warm_leg) ? 0.85
                                       : ((lidx + 1 < boost_legs.size()) ? rr.mrms_interm_weight : 0.52);
                    if (is_warm_leg) {
                        mcfg_rad.stratiform_qv_weight = 0.0;
                        mcfg_rad.core_qv_weight       = 0.25;
                    }
                    mcfg_rad.clear_air_z_min_m   = 800.0;
                    mcfg_rad.clear_air_qv_cap_rh = 0.85;
                    if (echo::io::apply_fused_radar_nudging(leg.mrms_goes, *grid, *ref, mcfg_rad, *state)) {
                        leg_rad_mod = true;
                    }
                }
                if (!leg.fused_radar.empty()) {
                    echo::io::GriddedDAConfig gda_cfg;
                    gda_cfg.projection_dt_s         = dt;
                    gda_cfg.enable_sup1_prior_blend = leg_t1.cmra_sup1_blend;
                    echo::io::GriddedDAStats gda_st;
                    if (echo::io::apply_gridded_radar_da(
                            leg.fused_radar, *grid, *ref, gda_cfg, *state, &dycore.helmholtz(), &gda_st,
                            &dycore.scratch_rhs(), &dycore.scratch_dphi())) {
                        leg_rad_mod = true;
                    }
                }
                if (run_cloud_analysis_if_enabled(*grid, *ref, leg.mrms_goes, leg.fused_radar, leg_obs,
                                                  enable_cloud_analysis, *state)) {
                    leg_rad_mod = true;
                }
                if (leg_rad_mod && mcfg.enable_surface) {
                    sync_surface_preserving_untouched(*grid, *ref, mcfg, leg_pr_snap, *state);
                }
            };

            const bool run_cascade_leg = (leg_t1.enable_multiscale_da && !leg_obs.empty());
            const bool cloud_before_p2_leg = (run_cascade_leg && leg_t1.cloud_before_pass2);

            // Leg-end balanced 3D-Var / 4D-DualRes-EnVar (1-pass legacy OR 2-Pass Multi-Scale Cascade)
            if (!leg_obs.empty()) {
                const bool use_fgat_now = (leg.use_fgat && fgat_traj.n_obs > 0 && fgat_traj.count_recorded() > 0);
                echo::View3D<echo::Real> b_t2m, b_q2m, b_thp0;
                SoilSkinSnap b_sfc_snap;
                if (enable_caldas_soil_da && mcfg.enable_surface) snapshot_screen_tq(*state, b_t2m, b_q2m);
                if (mcfg.enable_surface) {
                    b_sfc_snap = snapshot_soil0_skin(*state);
                    b_thp0 = snapshot_k0_thp(*state);
                }

                echo::io::Balanced3DVarConfig vcfg{};
                configure_3dvar_from_cli(leg_t1, vcfg, boost_dual_op.get());
                vcfg.leg_duration_s = leg_dur_s;
                if (rr.is_rapid_refresh) {
                    vcfg.fgat_syn_b_scale *= rr.fgat_b_var_scale;
                    vcfg.fgat_sfc_b_scale *= rr.fgat_b_var_scale;
                }
                const double leg_cloud_frac =
                    (!warm_started && !varbc_loaded && lidx == 0 && leg.duration_min <= 0.0)
                        ? echo::io::compute_domain_cloud_fraction(*grid, *ref, *state)
                        : 1.0;
                const auto vbc_spin = echo::io::configure_cold_varbc_spinup(
                    warm_started, varbc_loaded, lidx, leg.duration_min, leg_cloud_frac,
                    abi_varbc_started, mw_varbc_started, varbc_state, vcfg);
                if (vbc_spin.defer_abi) {
                    std::cout << "    VarBC   : Deferred cold-start ABI spin-up on cloud-free Leg 1 "
                              << "(cloud_frac=" << std::fixed << std::setprecision(2)
                              << (100.0 * leg_cloud_frac) << "%)\n";
                }
                const echo::State* ens_bg_ptr = (n_ens >= 2 && vcfg.hybrid_beta > 0.0) ? state.get() : nullptr;

                int n_ass_tot = 0;
                if (!run_cascade_leg) {
                    // Legacy 1-pass ordering (0-ULP preserved when --multiscale-da is OFF)
                    vcfg.sfc_var_cache = &boost_sfc_cache;
                    echo::io::Balanced3DVarStats vstats{};
                    n_ass_tot = echo::io::apply_balanced_3dvar_deterministic(
                        *grid, *ref, leg_obs, *state, &dycore.helmholtz(), vcfg, &vstats,
                        &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                        ens_bg_ptr, use_fgat_now ? &fgat_traj : nullptr, &varbc_state);
                    if (vbc_spin.active) echo::io::restore_default_varbc_bg_std(varbc_state);
                    if (!vbc_spin.defer_abi && vstats.n_abi_used > 0) abi_varbc_started = true;
                    if (vstats.n_mw_used > 0) mw_varbc_started = true;
                    const bool any_vbc_active = ((!vbc_spin.defer_abi && vstats.n_abi_used > 0) || vstats.n_mw_used > 0);
                    if (n_ass_tot > 0 && any_vbc_active && leg_t1.enable_varbc) {
                        varbc_updated = true;
                        save_varbc_now("boost-leg");
                    }
                } else {
                    // 2-Pass Multi-Scale Cascade:
                    //   Pass 1 (synoptic + ABI/ATMS/UA/IPW + 4D-DualRes-EnVar, variance-split)
                    //   -> optional Pass-A/B + CloudDA BEFORE Pass 2 (cloud-consistent screen state)
                    //   -> Pass 2 (native 2 km sfc + 4 km lower-trop PBL with stability-aware L_z)
                    echo::io::Balanced3DVarConfig vcfg_p1 = echo::io::make_pass1_cascade_config(vcfg, cascade_cfg);
                    vcfg_p1.sfc_var_cache = &boost_sfc_cache;

                    echo::da::EnsembleObsTrajectory eval_before_p1;
                    echo::da::EnsembleObsTrajectory fgat_traj_p1;
                    std::vector<echo::da::Observation> p1_obs;
                    if (use_fgat_now) {
                        eval_before_p1 = echo::io::evaluate_obs_trajectory_snapshot(*grid, *ref, *state, fgat_traj.obs_host);
                        fgat_traj_p1 = fgat_traj;
                        fgat_traj_p1.obs_host = echo::io::prepare_pass1_variance_split_obs(
                            *grid, *ref, *state, fgat_traj.obs_host, vcfg, cascade_cfg, /*is_fgat=*/true);
                    } else {
                        p1_obs = echo::io::prepare_pass1_variance_split_obs(
                            *grid, *ref, *state, leg_obs, vcfg, cascade_cfg, /*is_fgat=*/false);
                    }

                    echo::io::Balanced3DVarStats vstats_p1{};
                    const int n_ass_p1 = echo::io::apply_balanced_3dvar_deterministic(
                        *grid, *ref, use_fgat_now ? leg_obs : p1_obs, *state, &dycore.helmholtz(),
                        vcfg_p1, &vstats_p1, &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                        ens_bg_ptr, use_fgat_now ? &fgat_traj_p1 : nullptr, &varbc_state);
                    n_ass_tot += n_ass_p1;
                    if (vbc_spin.active) echo::io::restore_default_varbc_bg_std(varbc_state);
                    if (!vbc_spin.defer_abi && vstats_p1.n_abi_used > 0) abi_varbc_started = true;
                    if (vstats_p1.n_mw_used > 0) mw_varbc_started = true;
                    const bool any_vbc_active = ((!vbc_spin.defer_abi && vstats_p1.n_abi_used > 0) || vstats_p1.n_mw_used > 0);
                    if (n_ass_p1 > 0 && any_vbc_active && leg_t1.enable_varbc) {
                        varbc_updated = true;
                        save_varbc_now("boost-leg");
                    }
                    fgat_traj_p1 = echo::da::EnsembleObsTrajectory{};

                    // CloudDA-Before-Pass2: run Pass-A MRMS + Pass-B GriddedDA + CloudDA BEFORE Pass 2
                    // so Pass 2 T2m/Q2m is 100% self-consistent with analyzed cloud radiative state!
                    if (cloud_before_p2_leg) {
                        run_leg_radar_and_cloud_da();
                    }

                    echo::io::Balanced3DVarConfig vcfg_p2 = echo::io::make_pass2_cascade_config(vcfg, cascade_cfg);
                    vcfg_p2.sfc_var_cache = &boost_sfc_cache_p2;
                    echo::io::Balanced3DVarStats vstats_p2{};
                    int n_ass_p2 = 0;
                    if (use_fgat_now) {
                        auto eval_after_p1 = echo::io::evaluate_obs_trajectory_snapshot(*grid, *ref, *state, fgat_traj.obs_host);
                        echo::da::EnsembleObsTrajectory fgat_traj_p2;
                        if (echo::io::build_pass2_shifted_fgat_trajectory(
                                *grid, fgat_traj, eval_before_p1, eval_after_p1, fgat_traj_p2, cascade_cfg) &&
                            fgat_traj_p2.count_recorded() > 0) {
                            n_ass_p2 = echo::io::apply_balanced_3dvar_deterministic(
                                *grid, *ref, fgat_traj_p2.obs_host, *state, &dycore.helmholtz(),
                                vcfg_p2, &vstats_p2, &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                                nullptr, &fgat_traj_p2, nullptr);
                        }
                    } else {
                        auto p2_obs = echo::io::filter_pass2_mesoscale_obs(*grid, leg_obs, cascade_cfg);
                        if (!p2_obs.empty()) {
                            n_ass_p2 = echo::io::apply_balanced_3dvar_deterministic(
                                *grid, *ref, p2_obs, *state, &dycore.helmholtz(),
                                vcfg_p2, &vstats_p2, &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                                nullptr, nullptr, nullptr);
                        }
                    }
                    n_ass_tot += n_ass_p2;
                }

                if (n_ass_tot > 0 && mcfg.enable_surface) {
                    restore_soil0_skin(b_sfc_snap, *state);
                    if (enable_caldas_soil_da) {
                        echo::View3D<echo::Real> d_t2, d_q2;
                        compute_screen_inc(*grid, b_t2m, b_q2m, *state, d_t2, d_q2);
                        const double cur_utc_hr = (mcfg.start_utc_seconds + state->sim_time_s) / 3600.0;
                        auto leg_p1h = compute_precip_delta_mm(*state, leg_p0_mm);
                        auto cst = echo::io::apply_caldas_soil_moisture_feedback(
                            *grid, *ref, d_t2, d_q2, *state, leg_p1h,
                            echo::Real(0.10), echo::Real(0.36), mcfg.start_day_of_year, cur_utc_hr);
                        std::cout << "    CaLDAS  : Updated " << cst.n_thermal_cols
                                  << " thermal cols, " << cst.n_soil_cols << " q_soil cols"
                                  << " (noct=" << cst.n_noct_soil_cols << ")\n";
                    } else {
                        echo::io::couple_soil_from_bg_thp0(*grid, *ref, b_thp0, *state, 1.0);
                    }
                    sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
                }
            }
            fgat_traj = echo::da::EnsembleObsTrajectory{};

            // Legacy ordering (or cascade with --no-cloud-before-pass2): Pass-A/B radar + CloudDA after 3D-Var
            if (!cloud_before_p2_leg) {
                run_leg_radar_and_cloud_da();
            }
            dycore.import_from_state(*state);
        }

        // Release boost-period DualRes-EnVar & static surface cache buffers before free forecast (0 B free-forecast VRAM)
        boost_dual_op.reset();
        boost_dual_stepper.reset();
        boost_sfc_cache.reset();
        boost_sfc_cache_p2.reset();

        // Seamless Boost -> Free-Forecast handoff: zero forecast QPF accum, reset sim_time_s = 0,
        // keep LBC & solar clock offset aligned with init start time, advance ForecastWriter metadata,
        // and reset EnsembleDiagnostics hazard swaths at forecast t0 (step 9 below, zero extra Boost VRAM).
        boost_offset_s = state->sim_time_s;
        if (!boost_legs.empty()) boost_last_mrms_goes = boost_legs.back().mrms_goes;
        state->zero_cycle_accumulators();
        state->sim_time_s = 0.0;
        echo::io::advance_case_metadata_time(meta, boost_offset_s);
        warm_started = true;
        if (lbc.is_open()) {
            lbc.update(boost_offset_s, *ref, *state);
        }
        std::cout << "[Boost Period] Complete (" << std::fixed << std::setprecision(1)
                  << (boost_offset_s / 60.0) << " min spun up; forecast t0=" << meta.valid_time_utc
                  << ", LBC offset=" << std::setprecision(0) << boost_offset_s << " s)\n\n" << std::flush;
    }

    const bool has_radar_da = (!mrms_goes_path.empty() || (!fused_radar_path.empty() && enable_radar_nudge));
    const bool run_warm_letkf = (warm_started && enable_letkf && n_ens >= 2);
    const bool run_hybrid_envar_warm = (run_warm_letkf && t1.hybrid_envar_beta > 0.0 && !all_obs.empty());
    const bool will_run_radar_letkf = (enable_letkf && n_ens >= 2 && !fused_radar_path.empty() && !enable_radar_nudge);

    if (!run_warm_letkf && !all_obs.empty()) {
        const bool use_3dvar = should_use_det_3dvar(all_obs, force_det_3dvar);
        echo::View3D<echo::Real> bg_t2m, bg_q2m;
        if (enable_caldas_soil_da && mcfg.enable_surface) snapshot_screen_tq(*state, bg_t2m, bg_q2m);
        if (use_3dvar) {
            // Never rewind 3D-Var back to stale bg underneath Pass-A/Pass-B radar DA (avoids bg+dx_radar+dx_3dvar!).
            const bool arm_3dvar_iau = (iau_steps > 0 && !will_run_radar_letkf && !has_radar_da &&
                                        can_fit_iau_buffer(grid->cfg, 5.5));
            if (iau_steps > 0 && has_radar_da) {
                std::cout << "  DA-Order  : Radar DA active; applying balanced 3D-Var/EnVar directly before Pass A/B (no IAU rewind)\n";
            }
            echo::View3D<echo::Real> bg_thp0;
            SoilSkinSnap bg_sfc_snap;
            if (mcfg.enable_surface) bg_sfc_snap = snapshot_soil0_skin(*state);
            if (arm_3dvar_iau) {
                iau_inc = echo::da::IAUIncrement(grid->cfg, iau_steps);
                stash_iau_bg(*state, iau_inc);
            } else if (mcfg.enable_surface) {
                bg_thp0 = snapshot_k0_thp(*state);
            }
            echo::io::Balanced3DVarConfig vcfg{};
            std::unique_ptr<echo::da::DualResEnVarOp> cold_dual_op;
            std::unique_ptr<echo::da::CoarseEnsembleStepper> cold_dual_stepper;
            init_optional_dual_res_envar(*grid, *ref, *state, t1, cold_dual_op, cold_dual_stepper);
            configure_3dvar_from_cli(t1, vcfg, cold_dual_op.get());
            const double cold_cloud_frac =
                (!warm_started && !varbc_loaded)
                    ? echo::io::compute_domain_cloud_fraction(*grid, *ref, *state)
                    : 1.0;
            const auto cold_vbc_spin = echo::io::configure_cold_varbc_spinup(
                warm_started, varbc_loaded, /*lidx=*/0, /*leg_duration_min=*/0.0, cold_cloud_frac,
                /*abi_varbc_started=*/(warm_started || varbc_loaded),
                /*mw_varbc_started=*/(warm_started || varbc_loaded),
                varbc_state, vcfg);
            if (cold_vbc_spin.defer_abi) {
                std::cout << "  VarBC     : Deferred cold-start ABI spin-up on cloud-free init "
                          << "(cloud_frac=" << std::fixed << std::setprecision(2)
                          << (100.0 * cold_cloud_frac) << "%)\n";
            }
            const echo::State* ens_bg_ptr = (n_ens >= 2 && vcfg.hybrid_beta > 0.0) ? state.get() : nullptr;
            echo::io::Balanced3DVarStats vstats{};
            int n_assimilated = 0;
            if (!t1.enable_multiscale_da) {
                n_assimilated = echo::io::apply_balanced_3dvar_deterministic(
                    *grid, *ref, all_obs, *state, &dycore.helmholtz(), vcfg, &vstats,
                    &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                    ens_bg_ptr, nullptr, &varbc_state);
            } else {
                const echo::io::MultiscaleCascadeConfig cascade_cfg{};
                auto vcfg_p1 = echo::io::make_pass1_cascade_config(vcfg, cascade_cfg);
                auto p1_obs  = echo::io::prepare_pass1_variance_split_obs(
                    *grid, *ref, *state, all_obs, vcfg, cascade_cfg, /*is_fgat=*/false);
                n_assimilated = echo::io::apply_balanced_3dvar_deterministic(
                    *grid, *ref, p1_obs, *state, &dycore.helmholtz(), vcfg_p1, &vstats,
                    &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                    ens_bg_ptr, nullptr, &varbc_state);
                auto p2_obs = echo::io::filter_pass2_mesoscale_obs(*grid, all_obs, cascade_cfg);
                if (!p2_obs.empty()) {
                    auto vcfg_p2 = echo::io::make_pass2_cascade_config(vcfg, cascade_cfg);
                    echo::io::Balanced3DVarStats vstats_p2{};
                    n_assimilated += echo::io::apply_balanced_3dvar_deterministic(
                        *grid, *ref, p2_obs, *state, &dycore.helmholtz(), vcfg_p2, &vstats_p2,
                        &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                        nullptr, nullptr, nullptr);
                }
            }
            if (cold_vbc_spin.active) {
                echo::io::restore_default_varbc_bg_std(varbc_state);
            }
            cold_dual_op.reset();
            cold_dual_stepper.reset();
            if (n_assimilated > 0) {
                const bool any_vbc_active = ((!cold_vbc_spin.defer_abi && vstats.n_abi_used > 0) || vstats.n_mw_used > 0);
                if (any_vbc_active && t1.enable_varbc) varbc_updated = true;
                save_varbc_now("post-3DVar");
                if (mcfg.enable_surface) restore_soil0_skin(bg_sfc_snap, *state);
                if (arm_3dvar_iau) {
                    if (enable_caldas_soil_da && mcfg.enable_surface) {
                        compute_screen_inc(*grid, bg_t2m, bg_q2m, *state, caldas_dt2m, caldas_dq2m);
                        caldas_iau_pending = true;
                    }
                    echo::da::init_iau_from_analysis(*grid, *state, iau_inc);
                    use_iau = true;
                } else if (mcfg.enable_surface) {
                    if (enable_caldas_soil_da) {
                        compute_screen_inc(*grid, bg_t2m, bg_q2m, *state, caldas_dt2m, caldas_dq2m);
                        const double cur_utc_hr = (mcfg.start_utc_seconds + state->sim_time_s + boost_offset_s) / 3600.0;
                        auto cur_p1h = compute_total_precip_mm(*state);
                        auto cst = echo::io::apply_caldas_soil_moisture_feedback(
                            *grid, *ref, caldas_dt2m, caldas_dq2m, *state, cur_p1h,
                            echo::Real(0.10), echo::Real(0.36), mcfg.start_day_of_year, cur_utc_hr);
                        std::cout << "  CaLDAS    : Updated " << cst.n_thermal_cols
                                  << " thermal cols, " << cst.n_soil_cols
                                  << " q_soil cols (noct=" << cst.n_noct_soil_cols
                                  << ", mean|dw|=" << std::scientific << std::setprecision(2)
                                  << cst.mean_abs_dw << std::fixed << ")\n";
                    } else {
                        echo::io::couple_soil_from_bg_thp0(*grid, *ref, bg_thp0, *state, 1.0);
                    }
                }
                sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
            } else if (arm_3dvar_iau) {
                iau_inc = echo::da::IAUIncrement();
            }
        } else {
            SoilSkinSnap bg_sfc_snap;
            if (enable_caldas_soil_da && mcfg.enable_surface) bg_sfc_snap = snapshot_soil0_skin(*state);
            const int n_assimilated = echo::io::apply_surface_obs_oi(*grid, *ref, all_obs, *state);
            if (n_assimilated > 0) {
                if (enable_caldas_soil_da && mcfg.enable_surface) {
                    restore_soil0_skin(bg_sfc_snap, *state);
                    compute_screen_inc(*grid, bg_t2m, bg_q2m, *state, caldas_dt2m, caldas_dq2m);
                    const double cur_utc_hr = (mcfg.start_utc_seconds + state->sim_time_s + boost_offset_s) / 3600.0;
                    auto cur_p1h = compute_total_precip_mm(*state);
                    auto cst = echo::io::apply_caldas_soil_moisture_feedback(
                        *grid, *ref, caldas_dt2m, caldas_dq2m, *state, cur_p1h,
                        echo::Real(0.10), echo::Real(0.36), mcfg.start_day_of_year, cur_utc_hr);
                    std::cout << "  CaLDAS    : Updated " << cst.n_thermal_cols
                              << " thermal cols, " << cst.n_soil_cols
                              << " q_soil cols (noct=" << cst.n_noct_soil_cols
                              << ", mean|dw|=" << std::scientific << std::setprecision(2)
                              << cst.mean_abs_dw << std::fixed << ")\n";
                }
                sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
            }
        }
    }
    dycore.import_from_state(*state);

    // 7. Run Horizontal-SO(2) 4D-MM-LETKF (and optional Recentered Hybrid EnVar mean update)
    //    BEFORE Pass A/B radar assimilation (warm cycles, or legacy --fused-radar superob mode
    //    without --gridded-da/--radar-nudge).
    //    Always skip RadarDBZ & 3D wind superobs when Gridded DA is active so MM-LETKF never
    //    double-assimilates winds or warps radar-locked storms.
    std::vector<echo::da::Observation> letkf_obs;
    if (run_warm_letkf) {
        letkf_obs.reserve(all_obs.size());
        for (const auto& o : all_obs) {
            const auto tp = static_cast<echo::da::ObsType>(o.type);
            if (tp != echo::da::ObsType::Ceil && tp != echo::da::ObsType::ClrSky) {
                letkf_obs.push_back(o);
            }
        }
    }
    if (will_run_radar_letkf) {
        echo::io::FusedRadarConfig radar_cfg;
        size_t before = letkf_obs.size();
        if (echo::io::load_fused_radar_obs(fused_radar_path, *grid, radar_cfg, letkf_obs)) {
            std::cout << "  FusedRadar: Extracted " << (letkf_obs.size() - before)
                      << " support-weighted (u,v,w,dBZ) superobs from " << fused_radar_path << "\n";
        }
    }

    if ((enable_letkf && n_ens >= 2 && !letkf_obs.empty()) || run_hybrid_envar_warm) {
        // Never rewind LETKF/Hybrid-EnVar back to stale bg underneath Pass-A/Pass-B radar DA.
        const bool arm_letkf_iau = (iau_steps > 0 && !has_radar_da && can_fit_iau_buffer(grid->cfg, 6.0));
        if (iau_steps > 0 && has_radar_da) {
            std::cout << "  DA-Order  : Radar DA active; applying ensemble DA directly before Pass A/B (no IAU rewind)\n";
        }
        echo::View3D<echo::Real> bg_thp0, bg_t2m, bg_q2m;
        SoilSkinSnap bg_sfc_snap;
        if (enable_caldas_soil_da && mcfg.enable_surface) snapshot_screen_tq(*state, bg_t2m, bg_q2m);
        if (mcfg.enable_surface) bg_sfc_snap = snapshot_soil0_skin(*state);
        if (arm_letkf_iau) {
            iau_inc = echo::da::IAUIncrement(grid->cfg, iau_steps);
            stash_iau_bg(*state, iau_inc);
        } else if (mcfg.enable_surface) {
            bg_thp0 = snapshot_k0_thp(*state);
        }

        // 7a. Recentered Hybrid EnVar mean update on warm ensemble (beta > 0):
        //     Computes optimal balanced mean via B_hyb = (1-beta) B_s + beta P_ens (with K_bal,
        //     GPS-IPW, All-Sky GOES ABI + Online VarBC), stashes the 1-member analysis mean,
        //     then restores exact prior mean before Morphing LETKF so zero obs are double-counted!
        bool has_hybrid_mean = false;
        int hybrid_psfc_used = 0;
        int hybrid_obs_used  = 0;
        EnsembleMeanSnapshot envar_mean;
        if (run_hybrid_envar_warm) {
            const bool need_prior_restore = !letkf_obs.empty();
            EnsembleMeanSnapshot prior_mean;
            echo::View4D<echo::Real> prior_qv;
            echo::View3D<echo::Real> prior_q2m;
            if (need_prior_restore) {
                prior_mean = snapshot_ensemble_mean(*state, mcfg.enable_surface);
                // Snapshot exact member-wise qv & q2m before 3D/EnVar because apply_3dvar_increments_gpu
                // nonlinearly clamps qv in [0, 0.94*qsat] & q2m >= 0; mean-shifting cannot undo clipping.
                prior_qv = echo::View4D<echo::Real>(
                    "main.prior_qv", state->n_ens, state->nz, state->ny_tot, state->nx_tot);
                Kokkos::deep_copy(prior_qv, state->qv);
                if (mcfg.enable_surface) {
                    prior_q2m = echo::View3D<echo::Real>(
                        "main.prior_q2m", state->n_ens, state->ny_tot, state->nx_tot);
                    Kokkos::deep_copy(prior_q2m, state->sfc.q2m);
                }
            }
            echo::io::Balanced3DVarConfig vcfg{};
            std::unique_ptr<echo::da::DualResEnVarOp> warm_dual_op;
            std::unique_ptr<echo::da::CoarseEnsembleStepper> warm_dual_stepper;
            init_optional_dual_res_envar(*grid, *ref, *state, t1, warm_dual_op, warm_dual_stepper);
            configure_3dvar_from_cli(t1, vcfg, warm_dual_op.get());
            echo::io::Balanced3DVarStats vstats{};
            hybrid_obs_used = echo::io::apply_balanced_3dvar_deterministic(
                *grid, *ref, all_obs, *state, &dycore.helmholtz(), vcfg, &vstats,
                &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                state.get(), nullptr, &varbc_state);
            warm_dual_op.reset();
            warm_dual_stepper.reset();
            if (hybrid_obs_used > 0) {
                has_hybrid_mean = true;
                hybrid_psfc_used = vstats.n_psfc_used;
                if ((vstats.n_abi_used > 0 || vstats.n_mw_used > 0) && t1.enable_varbc) varbc_updated = true;
                save_varbc_now("post-HybridEnVar");
                envar_mean = snapshot_ensemble_mean(*state, mcfg.enable_surface);
                if (mcfg.enable_surface) restore_soil0_skin(bg_sfc_snap, *state);
                if (need_prior_restore) {
                    // Restore exact unclipped member moisture + linear prior means before Morphing LETKF
                    Kokkos::deep_copy(state->qv, prior_qv);
                    if (mcfg.enable_surface) Kokkos::deep_copy(state->sfc.q2m, prior_q2m);
                    recenter_ensemble_to_mean(prior_mean, *state, true, mcfg.enable_surface, /*include_q=*/false);
                }
            }
            // prior_mean, prior_qv, prior_q2m destruct immediately at block exit before LETKF allocates!
        }

        int letkf_assimilated = 0;
        int letkf_psfc_used   = 0;
        double morph_shift_m  = 0.0;
        if (enable_letkf && n_ens >= 2 && !letkf_obs.empty()) {
            echo::ffsl::MorphLETKFConfig mda_cfg;
            mda_cfg.letkf_cfg.horiz_loc_m           = rcfg.letkf.horiz_loc_m;
            mda_cfg.letkf_cfg.vert_loc_m            = rcfg.letkf.vert_loc_m;
            mda_cfg.letkf_cfg.mult_inflation        = rcfg.letkf.mult_inflation;
            mda_cfg.letkf_cfg.adaptive_inflation    = rcfg.letkf.adaptive_inflation;
            mda_cfg.letkf_cfg.rtps_alpha            = rcfg.letkf.rtps_alpha;
            mda_cfg.letkf_cfg.mask_aware_surface    = rcfg.letkf.mask_aware_surface;
            mda_cfg.letkf_cfg.hydrostatic_rebalance = rcfg.letkf.hydrostatic_rebalance;
            mda_cfg.letkf_cfg.weight_stride_xy      = rcfg.letkf.weight_stride_xy;
            mda_cfg.letkf_cfg.weight_stride_z       = rcfg.letkf.weight_stride_z;
            mda_cfg.letkf_cfg.adaptive_obs_loc      = true;
            bool has_w3d_obs = false;
            for (const auto& o : letkf_obs) {
                if (o.type == static_cast<int>(echo::da::ObsType::W3D)) { has_w3d_obs = true; break; }
            }
            mda_cfg.letkf_cfg.assimilate_w          = has_w3d_obs;
            mda_cfg.enable_hydrostatic_rebalance    = rcfg.letkf.hydrostatic_rebalance;
            mda_cfg.enable_continuity_projection    = true;
            mda_cfg.projection_dt_s                 = dt;
            if (!t1.enable_morphing_letkf) {
                mda_cfg.max_shift_m  = 0.0;
                mda_cfg.refine_iters = 0;
            }

            auto t_da0 = std::chrono::steady_clock::now();
            auto mstats = echo::ffsl::FfslMorphingLETKF::assimilate(
                *grid, *ref, dycore.helmholtz(), mda_cfg, letkf_obs, *state,
                &dycore.scratch_rhs(), &dycore.scratch_dphi());
            Kokkos::fence();
            double da_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_da0).count();

            letkf_assimilated = mstats.letkf_stats.assimilated_obs;
            letkf_psfc_used   = mstats.letkf_stats.assimilated_psfc;
            morph_shift_m     = mstats.mean_shift_mag_m;

            std::cout << "  MM-LETKF  : " << mstats.letkf_stats.assimilated_obs << "/"
                      << mstats.letkf_stats.total_obs << " assimilated ("
                      << mstats.letkf_stats.rejected_qc << " QC rejected) in "
                      << std::setprecision(2) << da_s << " s | RMSE " << std::setprecision(3)
                      << mstats.prior_obs_rmse << " -> " << mstats.posterior_obs_rmse
                      << " | shift=" << std::setprecision(0) << mstats.mean_shift_mag_m
                      << " m | min_detJ=" << std::setprecision(3) << mstats.min_jacobian_det << "\n";

            // Recenter Morphing LETKF posterior perturbations onto the balanced Hybrid EnVar mean!
            if (has_hybrid_mean) {
                recenter_ensemble_to_mean(envar_mean, *state, /*include_w=*/(morph_shift_m <= 100.0), mcfg.enable_surface);
                envar_mean = EnsembleMeanSnapshot{};
                if (rcfg.letkf.hydrostatic_rebalance) {
                    echo::ffsl::hydrostatic_terrain_rebalance(
                        *grid, *ref, *state, true, /*anchor_surface=*/(hybrid_psfc_used > 0 || letkf_psfc_used > 0));
                }
                echo::ffsl::sturm_liouville_continuity_project(
                    *grid, *ref, dycore.helmholtz(), *state, dt,
                    &dycore.scratch_rhs(), &dycore.scratch_dphi());
                echo::bc::fill_dynamics_halos(*state, grid->cfg);
                echo::bc::fill_moisture_halos(*state, grid->cfg);
                std::cout << "  HybridDA  : Recentered " << n_ens
                          << " Morphing-LETKF perturbations onto Hybrid EnVar mean (beta="
                          << std::fixed << std::setprecision(2) << t1.hybrid_envar_beta << ")\n";
            }
        }

        const bool any_ens_da = (letkf_assimilated > 0 || hybrid_obs_used > 0);
        if (arm_letkf_iau && any_ens_da) {
            if (mcfg.enable_surface) restore_soil0_skin(bg_sfc_snap, *state);
            if (enable_caldas_soil_da && mcfg.enable_surface) {
                compute_screen_inc(*grid, bg_t2m, bg_q2m, *state, caldas_dt2m, caldas_dq2m);
                caldas_iau_pending = true;
            }
            echo::da::init_iau_from_analysis(*grid, *state, iau_inc);
            use_iau = true;
            if (mcfg.enable_surface) sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
        } else if (arm_letkf_iau) {
            iau_inc = echo::da::IAUIncrement();
        } else if (any_ens_da && mcfg.enable_surface) {
            restore_soil0_skin(bg_sfc_snap, *state);
            if (enable_caldas_soil_da) {
                compute_screen_inc(*grid, bg_t2m, bg_q2m, *state, caldas_dt2m, caldas_dq2m);
                const double cur_utc_hr = (mcfg.start_utc_seconds + state->sim_time_s + boost_offset_s) / 3600.0;
                auto cur_p1h = compute_total_precip_mm(*state);
                auto cst = echo::io::apply_caldas_soil_moisture_feedback(
                    *grid, *ref, caldas_dt2m, caldas_dq2m, *state, cur_p1h,
                    echo::Real(0.10), echo::Real(0.36), mcfg.start_day_of_year, cur_utc_hr);
                std::cout << "  CaLDAS    : Updated " << cst.n_thermal_cols
                          << " thermal cols, " << cst.n_soil_cols
                          << " q_soil cols (noct=" << cst.n_noct_soil_cols
                          << ", mean|dw|=" << std::scientific << std::setprecision(2)
                          << cst.mean_abs_dw << std::fixed << ")\n";
            } else {
                echo::io::couple_soil_from_bg_thp0(*grid, *ref, bg_thp0, *state, 1.0);
            }
            sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
        }
    }

    // 7b. Pass A: Full-domain MRMS+GOES storm seeding & strictly gated aloft clear-air suppression
    //     (runs AFTER balanced 3D-Var/EnVar/MM-LETKF with zero IAU rewind underneath!)
    {
        const bool may_modify_rad_or_cld =
            (!mrms_goes_path.empty() || (!fused_radar_path.empty() && enable_radar_nudge) ||
             enable_cloud_analysis || has_cloud_obs(all_obs));
        PreRadarScreenSnap pr_snap;
        if (may_modify_rad_or_cld && mcfg.enable_surface) {
            pr_snap = snapshot_pre_radar_screen(*state);
        }
        bool radar_or_cloud_modified = false;
        if (!mrms_goes_path.empty()) {
            echo::io::FusedRadarConfig mrms_cfg;
            mrms_cfg.nudge_weight        = warm_started ? 0.52 : 0.85;
            if (warm_started) mrms_cfg.stratiform_qv_weight = 0.0;
            mrms_cfg.clear_air_z_min_m   = 800.0;
            mrms_cfg.clear_air_qv_cap_rh = 0.85;
            if (echo::io::apply_fused_radar_nudging(mrms_goes_path, *grid, *ref, mrms_cfg, *state)) {
                radar_or_cloud_modified = true;
                std::cout << "  MRMS+GOES : Applied Pass-A full-domain P3 & aloft clear-air analysis from "
                          << mrms_goes_path << "\n";
            }
        }

        // 7c. Pass B: Regional 4D multi-radar Gridded DA (3D u/v + exact P3 inverse + updraft balance + SLEVE Helmholtz)
        if (!fused_radar_path.empty() && enable_radar_nudge) {
            echo::io::GriddedDAConfig gda_cfg;
            gda_cfg.projection_dt_s         = dt;
            gda_cfg.enable_sup1_prior_blend = t1.cmra_sup1_blend;
            echo::io::GriddedDAStats gda_st;
            if (echo::io::apply_gridded_radar_da(
                    fused_radar_path, *grid, *ref, gda_cfg, *state, &dycore.helmholtz(), &gda_st,
                    &dycore.scratch_rhs(), &dycore.scratch_dphi())) {
                radar_or_cloud_modified = true;
                const bool assimilated_winds = (gda_st.n_uv_cells > 0 || gda_st.n_w_levels > 0);
                dycore.invalidate_halos();
                std::cout << "  GriddedDA : Assimilated 4D multi-radar analysis from " << fused_radar_path
                          << " (uv=" << gda_st.n_uv_cells << " [sup2=" << gda_st.n_sup2_cells
                          << ", sup1=" << gda_st.n_sup1_cells << "], w=" << gda_st.n_w_levels
                          << ", wet=" << gda_st.n_wet_cells << ", updraft=" << gda_st.n_updraft_cells;
                if (assimilated_winds) {
                    std::cout << ", helm_res=" << std::scientific << std::setprecision(2)
                              << gda_st.max_helm_rel_res << std::fixed;
                }
                std::cout << ")\n";
            }
        }
        // 7c2. GSD Cloud Analysis (based on NOAA/GSD HRRR; auto-enabled with --mrms-goes, Ceil/ClrSky obs, or --cloud-analysis)
        if (run_cloud_analysis_if_enabled(*grid, *ref, mrms_goes_path, fused_radar_path, all_obs, enable_cloud_analysis, *state)) {
            radar_or_cloud_modified = true;
        }
        // Refresh screen-level surface diagnostics AFTER Pass A/B & CloudDA while preserving 3D-Var
        // t2m/q2m/u10m/v10m analysis on every column untouched by radar or cloud modifications!
        if (radar_or_cloud_modified && mcfg.enable_surface) {
            sync_surface_preserving_untouched(*grid, *ref, mcfg, pr_snap, *state);
        }
    }
    dycore.import_from_state(*state);

    // 7d. Optional Guarded Pre-Forecast Radar Latent Heating IAU (pre-cycling only; 0 B / 0 ms when omitted)
    // After a Boost Period handoff, arm a strictly causal 20-min half-cosine t0 LH-IAU decay
    //     using ONLY boost_legs.back().mrms_goes (t0 analysis, 0 post-t0 data) and release buffers at t=20 min.
    echo::io::RadarLatentHeatingIAU lh_iau;
    if (!lh_iau_radar_path.empty()) {
        echo::io::LatentHeatingIAUConfig lh_cfg;
        const double dur_min = duration_s / 60.0;
        const double req_min = (lh_iau_minutes >= 0.0) ? lh_iau_minutes : std::min(dur_min, 15.0);
        lh_cfg.duration_s = std::max(0.0, std::min(60.0, req_min)) * 60.0;
        if (lh_iau.init(lh_iau_radar_path, *grid, lh_cfg)) {
            if (!lh_iau_radar_end_path.empty()) {
                lh_iau.set_end_reflectivity(lh_iau_radar_end_path, *grid);
            }
            std::cout << "  LH-IAU    : Guarded pre-forecast radar heating from " << lh_iau_radar_path
                      << " (window=" << std::fixed << std::setprecision(1) << lh_iau.duration_s() / 60.0
                      << " min, echo_cells=" << lh_iau.num_echo_cells()
                      << ", moving_end=" << (lh_iau.has_end_reflectivity() ? "ON" : "OFF")
                      << ", Q_max=" << std::setprecision(4) << lh_cfg.max_rate_k_s
                      << " K/s, dth_cap=" << std::setprecision(2) << lh_cfg.max_cum_dth_k << " K)\n";
        }
    } else if (boost_offset_s > 0.0 && !boost_last_mrms_goes.empty()) {
        // Post-t0 boost-handoff LH-IAU disabled (duration_s = 0.0, matching ).
        echo::io::LatentHeatingIAUConfig lh_cfg;
        lh_cfg.duration_s          = 0.0;
        lh_cfg.decay_from_t0       = true;
        lh_cfg.max_cum_dth_k       = 0.20;
        lh_cfg.strat_max_cum_dth_k = 0.07;
        if (lh_iau.init(boost_last_mrms_goes, *grid, lh_cfg)) {
            std::cout << "  LH-IAU    : Causal t0 boost-handoff decay from " << boost_last_mrms_goes
                      << " (window=" << std::fixed << std::setprecision(1) << lh_iau.duration_s() / 60.0
                      << " min, echo_cells=" << lh_iau.num_echo_cells()
                      << ", dth_cap=" << std::setprecision(2) << lh_cfg.max_cum_dth_k
                      << " K, strat_cap=" << lh_cfg.strat_max_cum_dth_k << " K)\n";
        }
    }

    // 7e. Optional opt-in 4D-LETKF asynchronous observation trajectory (recorded along forecast leg)
    echo::da::EnsembleObsTrajectory obs_4d_traj;
    if (!obs_4d_path.empty() && enable_letkf && n_ens >= 2) {
        std::vector<echo::da::Observation> obs_4d_host;
        int holdout_4d = 0;
        if (echo::io::load_obs_csv(obs_4d_path, *grid, obs_4d_host, &holdout_4d) && !obs_4d_host.empty()) {
            obs_4d_traj = echo::da::EnsembleObsTrajectory(obs_4d_host, n_ens);
            const int rec0 = echo::da::record_obs_slot(*grid, *ref, *state, 0.0, 0.5 * dt, obs_4d_traj);
            std::cout << "  4D-LETKF  : Armed async trajectory from " << obs_4d_path
                      << " (" << obs_4d_host.size() << " obs, " << holdout_4d
                      << " holdout excluded, t=0 recorded=" << rec0 << ")\n";
        }
    }

    // 8. LBC streamer already opened in step 6b; ensure it is synced at forecast t0 (boost_offset_s).
    if (lbc.is_open()) {
        lbc.update(boost_offset_s, *ref, *state);
    }

    // 9. Initialize sparse 500 m active-storm hazard canvas, P3 hail tracker, and CF-1.10 ForecastWriter
    echo::ensemble::EnsembleDiagnostics ens_diag(grid->cfg);
    if (boost_offset_s > 0.0) {
        // Explicit Boost Period -> Free Forecast handoff (sim_time_s = 0): clear swept-max hazard swaths
        // so boost-window spin-up transients never lock free-forecast swath_w_up_max / swath_hail_mm_max.
        echo::ensemble::reset_hazard_swaths(ens_diag);
    }
    echo::ffsl::FfslHailTracker hail_tracker;
    echo::ffsl::SparseHazardCanvas500m hazard_canvas;
    if (gcfg.enable_hazards) {
        hazard_canvas.init(grid->cfg.nx, grid->cfg.ny, grid->cfg.dx, grid->cfg.dy,
                           grid->cfg.bc_x == echo::BoundaryType::Periodic,
                           grid->cfg.bc_y == echo::BoundaryType::Periodic);
    }

    echo::io::ForecastWriter writer;
    echo::io::ForecastWriterOptions fw_opts;
    fw_opts.members_mode  = members_mode;
    fw_opts.compress      = rcfg.io.compress;
    fw_opts.out_profile   = rcfg.io.out_profile;
    fw_opts.sync_interval = rcfg.io.sync_interval;
    bool has_writer = writer.create(out_path, meta, *grid, *state, fw_opts);
    if (has_writer) {
        std::cout << "  ForecastIO: " << out_path << " (profile=" << echo::to_string(writer.active_out_profile())
                  << ", compress=" << echo::to_string(writer.active_compression())
                  << ", sync_interval=" << fw_opts.sync_interval
                  << ", members=" << echo::to_string(members_mode) << ")\n";
        writer.append_step(0.0, *grid, *ref, *state, ens_diag);
    }

    echo::io::ForecastWriter subhourly_writer;
    bool has_subhourly = false;
    const double subhourly_interval_s = std::max(dt, rcfg.io.subhourly_interval_s);
    const int subhourly_stride = std::max(1, static_cast<int>(std::llround(subhourly_interval_s / dt)));
    if (!rcfg.io.subhourly_out_path.empty()) {
        echo::io::ForecastWriterOptions sh_opts;
        sh_opts.members_mode  = echo::MembersExportMode::None;
        sh_opts.compress      = rcfg.io.compress;
        sh_opts.out_profile   = echo::OutputProfile::Subhourly;
        sh_opts.sync_interval = rcfg.io.sync_interval;
        has_subhourly = subhourly_writer.create(rcfg.io.subhourly_out_path, meta, *grid, *state, sh_opts);
        if (has_subhourly) {
            std::cout << "  Subhourly : " << rcfg.io.subhourly_out_path
                      << " (profile=subhourly, every " << std::setprecision(0) << std::fixed
                      << subhourly_interval_s << " s, compress=" << echo::to_string(subhourly_writer.active_compression())
                      << ")\n";
            subhourly_writer.append_step(0.0, *grid, *ref, *state, ens_diag, /*skip_diag_compute=*/has_writer);
        }
    }

    const int total_steps  = static_cast<int>(std::llround(duration_s / dt));
    const int out_stride   = std::max(1, static_cast<int>(std::llround(out_interval_s / dt)));
    const int swath_stride = std::max(1, static_cast<int>(std::llround(300.0 / dt)));
    dycore.set_diag_interval(out_stride);
    std::cout << "\nIntegrating " << total_steps << " ECHO semi-implicit FFSL steps ("
              << std::setprecision(2) << duration_s / 3600.0 << " h, dt=" << dt
              << " s, output every " << out_interval_s << " s)...\n" << std::flush;

    auto t_run0 = std::chrono::steady_clock::now();
    auto t_last_log = t_run0;
    int last_hail_step = 0;
    for (int step = 1; step <= total_steps; ++step) {
        if (use_iau && step <= iau_steps) {
            echo::da::apply_iau_step(*grid, iau_inc, *state, step);
            if (mcfg.enable_surface) {
                if (!caldas_iau_pending) {
                    const double w_iau = echo::da::iau_hann_weight(step, iau_steps);
                    echo::io::couple_soil_to_da_increment(*grid, *ref, iau_inc.dtheta_p, *state, w_iau);
                } else if (step == std::min(iau_steps, total_steps)) {
                    const double cur_utc_hr = (mcfg.start_utc_seconds + state->sim_time_s + boost_offset_s) / 3600.0;
                    auto cur_p1h = compute_total_precip_mm(*state);
                    echo::io::apply_caldas_soil_moisture_feedback(
                        *grid, *ref, caldas_dt2m, caldas_dq2m, *state, cur_p1h,
                        echo::Real(0.10), echo::Real(0.36), mcfg.start_day_of_year, cur_utc_hr);
                    caldas_dt2m = echo::View3D<echo::Real>{};
                    caldas_dq2m = echo::View3D<echo::Real>{};
                    caldas_iau_pending = false;
                }
            }
            // Note: iau_inc is already hydrostatically & Sturm-Liouville continuity balanced at t=0;
            // avoid re-running full-domain rebalance/projection at step==iau_steps against live Davies LBCs.
            dycore.sync_rho_dry_after_iau(*state);
        }
        const double abs_time_s = state->sim_time_s + boost_offset_s;
        if (lbc.is_open()) {
            lbc.update(abs_time_s, *ref, *state);
        }
        if (lh_iau.is_active()) {
            if (state->sim_time_s >= lh_iau.duration_s()) {
                lh_iau = echo::io::RadarLatentHeatingIAU{};
            } else if (lh_iau.apply_step(state->sim_time_s, dt, *grid, *ref, *state)) {
                dycore.invalidate_halos();
            }
        }

        if (boost_offset_s > 0.0) state->sim_time_s = abs_time_s;
        dycore.step(*state, dt);
        if (boost_offset_s > 0.0) state->sim_time_s -= boost_offset_s;

        if (obs_4d_traj.n_obs > 0) {
            echo::da::record_obs_slot(*grid, *ref, *state, state->sim_time_s, 0.5 * dt, obs_4d_traj);
        }

        if (step % swath_stride == 0 || step % out_stride == 0 || step == total_steps) {
            echo::ensemble::update_hazard_swaths(*grid, *ref, *state, ens_diag);
            if (gcfg.enable_hazards) {
                // Pass elapsed time (step - last_hail_step) * dt to Lagrangian hail tracker
                const double dt_hail = static_cast<double>(std::max(1, step - last_hail_step)) * dt;
                hail_tracker.seed_embryos(*grid, *ref, *state, 0);
                hail_tracker.step(*grid, *ref, *state, dt_hail, hazard_canvas, 0);
                hazard_canvas.update_convective_swaths(*grid, *ref, *state, 0);
                last_hail_step = step;
            }
        }

        const bool is_out_step = (step % out_stride == 0 || step == total_steps);
        const bool is_subhourly_step = has_subhourly && (step % subhourly_stride == 0 || step == total_steps);
        const auto t_now = std::chrono::steady_clock::now();
        const double since_log_s = std::chrono::duration<double>(t_now - t_last_log).count();
        const bool is_heartbeat = (step == 1 || since_log_s >= 5.0);

        if (is_out_step) {
            if (has_writer) {
                writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag);
            }
            if (is_subhourly_step) {
                subhourly_writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag, /*skip_diag_compute=*/has_writer);
            }
            auto d0 = echo::io::compute_diagnostics(*grid, *ref, *state, 0);
            const auto& gst = dycore.last_stats();
            const double elapsed_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_run0).count();
            const double avg_ms = (elapsed_s * 1000.0) / static_cast<double>(step);
            const double eta_s = (elapsed_s / static_cast<double>(step)) * static_cast<double>(total_steps - step);
            std::cout << "  [step " << std::setw(4) << step << "/" << total_steps
                      << " | NWP t=" << std::setw(6) << std::fixed << std::setprecision(0) << state->sim_time_s
                      << " s] max|w|=" << std::setprecision(2) << d0.max_abs_w
                      << " m/s | max|u|=" << d0.max_abs_u
                      << " m/s | max_qr=" << d0.max_qr * 1000.0
                      << " g/kg | max_qi=" << d0.max_qi * 1000.0
                      << " g/kg | helm=" << std::scientific << std::setprecision(1) << gst.helm_rel_res
                      << std::fixed << " | " << std::setprecision(0) << avg_ms << " ms/step"
                      << " (ETA " << std::setprecision(0) << eta_s << " s)";
            if (gcfg.enable_hazards) {
                std::cout << " | hail500m=" << std::setprecision(1) << hazard_canvas.max_hail_diam_mm() << " mm";
            }
            std::cout << "\n" << std::flush;
            t_last_log = std::chrono::steady_clock::now();
        } else {
            if (is_subhourly_step) {
                subhourly_writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag);
            }
            if (is_heartbeat) {
            const auto& gst = dycore.last_stats();
            const double elapsed_s = std::chrono::duration<double>(t_now - t_run0).count();
            const double avg_ms = (elapsed_s * 1000.0) / static_cast<double>(step);
            const double eta_s = (elapsed_s / static_cast<double>(step)) * static_cast<double>(total_steps - step);
            std::cout << "  [step " << std::setw(4) << step << "/" << total_steps
                      << " | NWP t=" << std::setw(6) << std::fixed << std::setprecision(0) << state->sim_time_s
                      << " s] helm=" << std::scientific << std::setprecision(1) << gst.helm_rel_res
                      << std::fixed << " | step=" << std::setprecision(0) << gst.step_wall_ms
                      << " ms (avg " << avg_ms << " ms/step, ETA " << eta_s << " s)\n" << std::flush;
            t_last_log = t_now;
            }
        }
    }
    Kokkos::fence();
    double run_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run0).count();
    writer.close();
    if (has_subhourly) subhourly_writer.close();

    if (obs_4d_traj.n_obs > 0 && obs_4d_traj.count_recorded() > 0) {
        echo::View3D<echo::Real> bg_thp0_4d;
        SoilSkinSnap bg_sfc_4d;
        if (mcfg.enable_surface) {
            bg_thp0_4d = snapshot_k0_thp(*state);
            bg_sfc_4d = snapshot_soil0_skin(*state);
        }

        // Optional 4D-EnVar mean update when --hybrid-envar <beta> > 0 (recentered onto 4D-LETKF perturbations!)
        bool has_4denvar_mean = false;
        int psfc_4denvar = 0;
        EnsembleMeanSnapshot envar4d_mean;
        if (t1.hybrid_envar_beta > 0.0) {
            EnsembleMeanSnapshot prior4d_mean = snapshot_ensemble_mean(*state, mcfg.enable_surface);
            echo::View4D<echo::Real> prior4d_qv(
                "main.prior4d_qv", state->n_ens, state->nz, state->ny_tot, state->nx_tot);
            Kokkos::deep_copy(prior4d_qv, state->qv);
            echo::View3D<echo::Real> prior4d_q2m;
            if (mcfg.enable_surface) {
                prior4d_q2m = echo::View3D<echo::Real>(
                    "main.prior4d_q2m", state->n_ens, state->ny_tot, state->nx_tot);
                Kokkos::deep_copy(prior4d_q2m, state->sfc.q2m);
            }
            echo::io::Balanced3DVarConfig vcfg_4d{};
            std::unique_ptr<echo::da::DualResEnVarOp> dual_4d_op;
            std::unique_ptr<echo::da::CoarseEnsembleStepper> dual_4d_stepper;
            init_optional_dual_res_envar(*grid, *ref, *state, t1, dual_4d_op, dual_4d_stepper);
            configure_3dvar_from_cli(t1, vcfg_4d, dual_4d_op.get());
            echo::io::Balanced3DVarStats vstats_4d{};
            const int n_4de = echo::io::apply_balanced_3dvar_deterministic(
                *grid, *ref, obs_4d_traj.obs_host, *state, &dycore.helmholtz(), vcfg_4d, &vstats_4d,
                &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                state.get(), &obs_4d_traj, &varbc_state);
            dual_4d_op.reset();
            dual_4d_stepper.reset();
            if (n_4de > 0) {
                has_4denvar_mean = true;
                psfc_4denvar = vstats_4d.n_psfc_used;
                if ((vstats_4d.n_abi_used > 0 || vstats_4d.n_mw_used > 0) && t1.enable_varbc) varbc_updated = true;
                envar4d_mean = snapshot_ensemble_mean(*state, mcfg.enable_surface);
                if (mcfg.enable_surface) restore_soil0_skin(bg_sfc_4d, *state);
                Kokkos::deep_copy(state->qv, prior4d_qv);
                if (mcfg.enable_surface) Kokkos::deep_copy(state->sfc.q2m, prior4d_q2m);
                recenter_ensemble_to_mean(prior4d_mean, *state, true, mcfg.enable_surface, /*include_q=*/false);
            }
            // prior4d_mean, prior4d_qv, prior4d_q2m destruct before assimilate_4d_letkf allocates!
        }

        echo::da::LETKFConfig lcfg_4d;
        lcfg_4d.horiz_loc_m           = rcfg.letkf.horiz_loc_m;
        lcfg_4d.vert_loc_m            = rcfg.letkf.vert_loc_m;
        lcfg_4d.mult_inflation        = rcfg.letkf.mult_inflation;
        lcfg_4d.adaptive_inflation    = rcfg.letkf.adaptive_inflation;
        lcfg_4d.rtps_alpha            = rcfg.letkf.rtps_alpha;
        lcfg_4d.mask_aware_surface    = rcfg.letkf.mask_aware_surface;
        lcfg_4d.hydrostatic_rebalance = false;
        lcfg_4d.weight_stride_xy      = rcfg.letkf.weight_stride_xy;
        lcfg_4d.weight_stride_z       = rcfg.letkf.weight_stride_z;
        lcfg_4d.adaptive_obs_loc      = true;
        lcfg_4d.assimilate_w          = false;
        for (const auto& o : obs_4d_traj.obs_host) {
            if (o.type == static_cast<int>(echo::da::ObsType::W3D)) { lcfg_4d.assimilate_w = true; break; }
        }
        auto st4d = echo::da::assimilate_4d_letkf(*grid, *ref, lcfg_4d, obs_4d_traj, *state);
        if (has_4denvar_mean) {
            recenter_ensemble_to_mean(envar4d_mean, *state, true, mcfg.enable_surface);
            envar4d_mean = EnsembleMeanSnapshot{};
            echo::bc::fill_dynamics_halos(*state, grid->cfg);
            echo::bc::fill_moisture_halos(*state, grid->cfg);
        }
        if (st4d.assimilated_obs > 0 || has_4denvar_mean) {
            if (mcfg.enable_surface) {
                restore_soil0_skin(bg_sfc_4d, *state);
                echo::io::couple_soil_from_bg_thp0(*grid, *ref, bg_thp0_4d, *state, 1.0);
                sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
            }
            if (rcfg.letkf.hydrostatic_rebalance) {
                echo::ffsl::hydrostatic_terrain_rebalance(
                    *grid, *ref, *state, true,
                    /*anchor_surface=*/(st4d.assimilated_psfc > 0 || psfc_4denvar > 0));
            }
            echo::ffsl::sturm_liouville_continuity_project(
                *grid, *ref, dycore.helmholtz(), *state, dt,
                &dycore.scratch_rhs(), &dycore.scratch_dphi());
            dycore.sync_rho_dry_after_iau(*state);
        }
        std::cout << (has_4denvar_mean ? "  4D-Hybrid : " : "  4D-LETKF  : ")
                  << "Assimilated " << st4d.assimilated_obs << "/" << st4d.total_obs
                  << " (" << st4d.rejected_qc << " QC rej) | RMSE " << std::setprecision(3)
                  << st4d.prior_rmse << " -> " << st4d.posterior_rmse
                  << " | rho=" << std::setprecision(2) << st4d.applied_inflation << "\n";
    }

    if (!eff_varbc_out.empty() && t1.enable_varbc &&
        (varbc_updated || !t1.varbc_file_path.empty() || !t1.varbc_out_path.empty())) {
        if (echo::io::save_varbc_state(eff_varbc_out, varbc_state)) {
            std::cout << "  VarBC     : Saved ABI bias state -> " << eff_varbc_out << "\n";
        } else {
            std::cerr << "[ECHO] Warning: Failed to save VarBC state to " << eff_varbc_out << "\n";
        }
    }

    if (!restart_out_path.empty()) {
        if (echo::io::save_restart_netcdf(restart_out_path, *grid, *state, ref.get())) {
            std::cout << "  Restart   : Saved warm-cycling checkpoint to " << restart_out_path << "\n";
        }
    }

    if (gcfg.enable_hazards) {
        const auto hrep = hazard_canvas.memory_report();
        std::cout << "  Hazards500: active_tiles=" << hrep.active_tiles << "/" << hrep.total_tiles
                  << " (" << std::setprecision(1) << hrep.active_fraction * 100.0
                  << "%), max_hail=" << hazard_canvas.max_hail_diam_mm()
                  << " mm, max_UH=" << hazard_canvas.max_uh_2_5() << " m^2/s^2\n";
    }

    double mcups = (run_s > 0.0)
                       ? (static_cast<double>(grid->cfg.n_ens) * grid->cfg.nx * grid->cfg.ny *
                          grid->cfg.nz * total_steps / (run_s * 1.0e6))
                       : 0.0;
    std::cout << "\nCompleted ECHO FFSL forecast in " << std::setprecision(2) << run_s
              << " s (" << mcups << " MCUPS) -> " << out_path << "\n";
    return 0;
}


}  // namespace echo::cli
